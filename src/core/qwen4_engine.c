#include "jaikooo.h"
#include "json_schema.h"
#include "jko_req_scope.h"

#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static constexpr uint32_t Q4_N_LAYERS    = 40;
static constexpr uint32_t Q4_D_MODEL     = 2048;
static constexpr uint32_t Q4_HC_DIM      = 8192;
static constexpr uint32_t Q4_HC_LR       = 256;
static constexpr uint32_t Q4_VOCAB       = 248320;
static constexpr uint32_t Q4_KV_PAGE_SIZE  = 16;     // Paged KV page = 16 tokens (matches FlashAttention Bc=16!)
static constexpr uint32_t Q4_DEFAULT_CTX   = 131072; // 128K native Paged KV context (~2.50 GiB VRAM across 10 QSA layers!)
static constexpr uint32_t Q4_MAX_CTX_LIMIT    = 262144; // Up to 256K FP16 Paged KV (~5.00 GiB VRAM!)
static constexpr uint32_t Q4_MAX_CTX_LIMIT_Q8 = 524288; // Up to 512K Q8_0 Paged KV (~5.08 GiB VRAM!)
static constexpr uint32_t Q4_MAX_CTX_LIMIT_Q4 = 1048576;// Up to 1M   Q4_0 Paged KV (~5.63 GiB VRAM!)
static constexpr uint32_t Q4_MAX_SESSIONS  = 8;      // Up to 8 isolated concurrent sessions sharing the Paged KV pool!
static constexpr uint32_t Q4_MAX_B       = 8;
static constexpr uint32_t Q4_PLU_MAX_B   = 32;     // P1/P2 (v2.8.0): Zero-VRAM strided 9-slot ring prompt-lookup verify!
static constexpr uint32_t Q4_CB_MAX_B    = 64;     // Track C: Continuous-batching max total tokens/step (S=4..8, full K=7!)
static constexpr uint32_t Q4_PREFILL_B   = 8192; // v2.9.0 Wave Q6: B=8192 cuts 15.8 GiB MoE reloads 15x -> 3x on 23K!
static constexpr uint32_t Q4_DENSE_B     = 1024; // v2.9.0 Wave Q12: 32 MB MALL sweet spot (beats both 512 and 2048!)
static constexpr uint32_t Q4_QSA_SPLITS  = 40; // Exp D1b: up to 40 splits (80 WGs = 2 WGs/CU on gfx1151!)
static constexpr uint32_t Q4_RING        = 9; // 9-slot zero-copy speculative rollback ring!
static constexpr float    Q4_RMS_EPS     = 1e-6f;
static constexpr uint32_t Q4_PLE_EOS_ID  = 248044;

static const int8_t KVALUES_IQ4NL_E[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline float fp16_to_f32_e(uint16_t h) {
    __m128i v = _mm_cvtsi32_si128((int)h);
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
}

__attribute__((optimize("O3")))
static void dequant_iq4_nl_row(const uint8_t *src, float *dst, uint32_t K) {
    uint32_t nb = K / 32;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *p = src + (size_t)b * 18;
        uint16_t dh;
        memcpy(&dh, p, 2);
        float d = fp16_to_f32_e(dh);
        const uint8_t *qs = p + 2;
        for (int i = 0; i < 16; i++) {
            dst[b * 32 + i]      = d * (float)KVALUES_IQ4NL_E[qs[i] & 0xF];
            dst[b * 32 + 16 + i] = d * (float)KVALUES_IQ4NL_E[qs[i] >> 4];
        }
    }
}

typedef struct {
    void *w;      // raw weight ptr OR .jko nibbles ptr OR FP16 ptr
    void *sc;     // .jko scales ptr (NULL if raw/F16)
    void *su;     // .jko input sign ptr (NULL if raw/F16/MoE)
    bool  is_f16; // JKO_FMT_F16 (lossless F32->FP16 routers!)
} q4_mat_t;

typedef struct {
    bool     is_recr;
    bool     is_ple;
    void    *hc_attn_norm;
    q4_mat_t hc_attn_down_inject;
    q4_mat_t hc_attn_up;
    void    *hc_ffn_norm;
    q4_mat_t hc_ffn_down_inject;
    q4_mat_t hc_ffn_up;

    // GDN (30 layers)
    q4_mat_t attn_qkv_gate;
    void    *ssm_beta_alpha;
    void    *ssm_conv1d;
    void    *ssm_dt;
    void    *ssm_a;
    void    *ssm_norm;
    q4_mat_t ssm_out;

    // QSA (10 layers)
    q4_mat_t attn_q;
    q4_mat_t attn_k;
    q4_mat_t attn_v;
    q4_mat_t attn_output;
    void    *attn_q_norm;
    void    *attn_k_norm;

    // PLE (blk.1 only)
    void *ple_key;
    void *ple_value;
    void *ple_norm_key;
    void *ple_norm_query;
    void *ple_norm_conv;
    void *ple_conv1d;

    // MoE + Shared Expert (all 40 layers)
    q4_mat_t ffn_gate_inp;
    q4_mat_t ffn_gate_exps;
    q4_mat_t ffn_up_exps;
    q4_mat_t ffn_down_exps;
    void    *ffn_experts_rot_su;
    void    *ffn_gate_exps_rot_sv;
    void    *ffn_up_exps_rot_sv;
    void    *ffn_down_exps_rot_su;
    void    *ffn_down_exps_rot_sv;
    void    *ffn_gate_inp_shexp;
    q4_mat_t ffn_gate_shexp;
    q4_mat_t ffn_up_shexp;
    q4_mat_t ffn_down_shexp;
} q4_layer_w_t;

typedef struct {
    uint32_t  num_pages;               // total physical pages in pool
    uint32_t  free_top;                // free_stack[0 .. free_top-1] are free physical page IDs
    int32_t  *free_stack;              // [num_pages]
    uint8_t  *page_owner;              // [num_pages] 0xFF = free, else session slot 0..max_sessions-1
    uint16_t *page_refcnt;             // [num_pages] Track C10: CoW reference count (0=free, 1=excl, >=2=shared RO)
    void     *k_pool[Q4_N_LAYERS];     // [num_pages * 16 * 512] FP16 or Int8 VRAM (QSA layers only)
    void     *v_pool[Q4_N_LAYERS];     // [num_pages * 16 * 512] FP16 or Int8 VRAM (QSA layers only)
    uint16_t *k_scale[Q4_N_LAYERS];    // NULL (FP16), [P*16*2] (Q8_0), or [P*16*16] (Q4_0 per-32)
    uint16_t *v_scale[Q4_N_LAYERS];    // NULL (FP16), [P*16*2] (Q8_0), or [P*16*16] (Q4_0 per-32)
    uint8_t   kv_mode;                 // 0 = FP16, 1 = Q8_0, 2 = Q4_0
} q4_kv_pool_t;

static inline void *kv_sc_arg(const q4_kv_pool_t *p, uint16_t *ptr) {
    return (p->kv_mode == 2 && ptr) ? (void *)((uintptr_t)ptr | 1ULL) : (void *)ptr;
}

typedef struct {
    bool      active;
    char      id[64];
    uint64_t  last_used_seq;
    uint32_t  pos;
    uint32_t  gdn_slot;
    uint32_t  ple_slot;
    uint32_t  ring_back;
    uint32_t  n_pages;
    int32_t  *page_table;              // [max_pages] UMA (CPU-writable, GPU-readable directly!)
    uint32_t *tok_hist;                // [max_ctx] CPU RAM
    uint8_t  *gdn_vram;                // 30L * (conv_b + ssm_b) = 32.9 MiB VRAM
    float    *ple_conv;                // 9 * 8192 floats CPU
    uint8_t  *df_kv_vram;              // DFlash2 SWA KV VRAM snapshot (optional)
    uint32_t  df_ctx_len;
    bool      prefix_cache_valid;
    bool      ckpt_valid;
    uint32_t  ckpt_pos;
    uint8_t  *ckpt_gdn_vram;           // per-session checkpoint VRAM
    float    *ckpt_ple_conv;
    uint8_t  *ckpt_df_kv_vram;
} q4_session_t;

struct jko_engine {
    uint32_t         arch_kind; // MUST be first field (0=Qwen4, 1=Inkling2)
    pthread_mutex_t  mu;
    jko_gguf_t       gguf;
    jko_file_t       jko_file;
    bool             use_jko;
    jko_gpu_t       *gpu;
    jko_tokenizer_t *tok;
    jko_dflash2_t   *dflash;
    jko_vision_t    *vision;
    float           *pending_img_embeds;
    uint32_t         pending_img_tokens;
    uint32_t         pending_img_base_pos;

    // Compiled gfx1151 Wave32 kernels
    jko_kernel_t k_q8, k_q8_wide, k_q8_sdot4_batch, k_q8_sdot4_wide_batch;
    jko_kernel_t k_q8_hc_up_mix, k_q8_hc_up_mix_sdot4_batch, k_q8_hc_up_mix_wmma;
    jko_kernel_t k_quant_q8, k_q8_wmma, k_q8_wmma_lds256, k_q8_xf16_4w, k_hc_inj4;
    jko_kernel_t k_q6k, k_q6k_sdot4_batch;
    jko_kernel_t k_f32_row1_batch, k_f16_batch, k_bf16_batch, k_bf16_wmma;
    jko_kernel_t k_exps, k_jko_exps, k_jko_exps_sdot4_gate_up, k_jko_exps_sdot4_down;
    jko_kernel_t k_moe_group, k_moe_group_compact, k_jko_exps_wmma128, k_fwht, k_fwht_q8;
    bool         use_sdot4;
    jko_kernel_t k_hc_norm_q8, k_hc_comb_norm_q8, k_hc_comb_norm_q8_bf16, k_res_f32_to_bf16, k_hc_comb_bf16_one, k_hc_lo_q8_batch, k_hc_comb_batch, k_hc_mean_batch;
    jko_kernel_t k_gdn_conv, k_gdn_step, k_gdn_ng_q8_batch;
    jko_kernel_t k_gdn_conv_ring, k_gdn_delta_ring, k_gdn_wy_prep16, k_gdn_wy_recur16;
    jko_kernel_t k_gdn_conv_par, k_gdn_conv_save;
    bool         use_wy_gdn;
    jko_kernel_t k_qsa_norm_rope, k_qsa_attn, k_qsa_flash_wmma_8w, k_qsa_flash_splitk, k_qsa_gqa8_splitk, k_qsa_reduce_batch, k_qsa_kv_copy;
    jko_kernel_t k_moe_route, k_swiglu_q8, k_moe_fwht_swiglu_fwht_q8, k_moe_red_fwht_sh;
    jko_kernel_t k_ple_gate, k_ple_conv_par, k_ple_conv_save, k_ple_conv_ring;
    jko_kernel_t k_argmax1, k_argmax2;

    // 32 GiB VRAM carveout arenas (0 bytes OS RAM stolen!)
    uint8_t *weight_arena;
    size_t   weight_arena_sz;
    uint8_t *state_vram_arena;
    size_t   state_vram_sz;
    void    *zero_stg_1mb; // 1 MiB zeroed UMA buffer for instant BF16 slot-0 reset

    // CPU-only zero-copy mmap pointers (0 bytes in GPU VRAM!)
    const uint8_t *tok_embd_mmap;
    size_t         tok_embd_bytes;
    const uint8_t *ple_table_mmap;
    size_t         ple_table_bytes;
    uint64_t       ple_table_rows;
    pthread_t      ple_warm_thr;
    bool           ple_warm_started;
    _Atomic bool   ple_warm_stop;

    // Global GPU weight pointers
    void    *output_hc_norm;
    q4_mat_t output_hc_down;
    q4_mat_t output_hc_up;
    void    *output_weight;
    q4_layer_w_t layers[Q4_N_LAYERS];

    // 9-Slot Zero-Copy Speculative State Ring (per-session resident in VRAM: ZERO 33 MB SDMA swaps!)
    float    *gdn_conv_ring_all[Q4_N_LAYERS];       // [max_sess][9] interleaved conv+ssm base
    uint16_t *gdn_ssm_ring_all[Q4_N_LAYERS];        // [max_sess][9] interleaved ssm base
    float    *gdn_conv_ring[Q4_N_LAYERS][Q4_RING];  // bound to cur_session
    uint16_t *gdn_ssm_ring[Q4_N_LAYERS][Q4_RING];   // bound to cur_session
    float    *ple_conv_ring_vram;                   // [max_sess * 9 * 9 * 8192] F32 VRAM
    float    *ple_conv_ring[Q4_RING];               // bound to cur_session
    uint32_t  gdn_slot;
    uint32_t  ple_slot;
    uint32_t  ring_back;
    uint32_t  branch_split; // Track B10: DDTree 2-branch verify split index (0 = linear)

    // Track C: Continuous-Batched Multi-Session Serving State
    int32_t  *all_page_tables; // contiguous [max_sessions * max_pages] UMA
    uint32_t *cb_meta;         // [1280] i32 UMA descriptor (supports B_tot<=512!)
    bool      cb_active;
    bool      cb_prefill;
    uint32_t  cb_S;
    uint32_t  cb_n_out;
    uint32_t  cb_out_idx[Q4_MAX_SESSIONS];
    jko_cb_gate_t cb_gate;
    struct jko_cb_req *cb_q_head;
    struct jko_cb_req *cb_q_tail;
    pthread_t cb_thr;
    bool      cb_started;

    // Stage 11A: 128K-256K Paged KV Pool (page_size=16) + Multi-Session (1..4 isolated sessions!)
    uint32_t      max_ctx;
    uint32_t      max_pages;
    uint32_t      max_sessions;
    uint32_t      cur_session;
    uint64_t      session_seq;
    size_t        kv_pool_vram_sz;
    size_t        sessions_vram_sz;
    q4_kv_pool_t  kv_pool;
    q4_session_t  sessions[Q4_MAX_SESSIONS];
    int32_t      *cur_page_table;                  // points to sessions[cur_session].page_table

    // L2-cached VRAM scratch buffers (sized for Q4_MAX_B = 8)
    float    *res_hc;        // [Q4_PREFILL_B * 8192] F32 VRAM
    uint16_t *res_hc_bf16;   // Track A6b: [Q4_PREFILL_B * 8192] BF16 VRAM (half HC combine BW!)
    bool      use_bf16_res;
    float    *res_hc_uma;    // [8 * 8192] UMA staging
    float    *res_hc_uma_bg; // Track A3: async double-buffer UMA staging for chunk c+1
    float    *ple_emb_bg;    // Track A3: async double-buffer PLE staging for chunk c+1
    bool      skip_ple_embed;
    pthread_t bg_ple_thr;
    bool      bg_ple_active;
    float    *xn;            // [Q4_DENSE_B * 8192]
    float    *lo_inj;        // [Q4_PREFILL_B * 264]
    float    *attn_lo_inj;   // [Q4_DENSE_B * 264] Wave Q6: disjoint pre-attn lo_inj during hybrid slicing
    float    *cur;           // [Q4_DENSE_B * 2048]
    float    *cur_out;       // [Q4_PREFILL_B * 2048]
    float    *cur_out_dense; // [Q4_DENSE_B * 2048] Wave Q6: MALL-hot dense attn output
    int8_t   *dense_q8_i8;   // [Q4_DENSE_B * 8192] Wave Q6: disjoint dense Q8/FP16 scratch
    float    *dense_q8_sc;   // [Q4_DENSE_B * 256]
    float    *ple_emb_vram;  // [Q4_PREFILL_B * 2048] Wave Q6a: L2-cached VRAM copy of ple_emb (-300ms!)
    float    *qkvz;          // [8 * 12288]
    float    *qkv_silu;      // [8 * 8192]
    float    *ba_64;         // [8 * 64]
    float    *gdn_out;       // [8 * 4096]
    // Stage 10A: Chunked WY-Form FP16 WMMA GDN scratch (33 MiB VRAM, B <= Q4_PREFILL_B!)
    uint16_t *gdn_wy_w;      // [(B/16) * 32 * 2048] FP16
    uint16_t *gdn_wy_q;      // [(B/16) * 32 * 2048] FP16
    uint16_t *gdn_wy_kt;     // [(B/16) * 32 * 2048] FP16
    uint16_t *gdn_wy_u;      // [(B/16) * 32 * 2048] FP16
    uint16_t *gdn_wy_a;      // [(B/16) * 32 * 256]  FP16
    float    *gdn_wy_ge;     // [(B/16) * 32]        F32
    float    *qsa_q;         // [8 * 4096]
    float    *qsa_gate;      // [8 * 4096]
    float    *qsa_k;         // [8 * 512]
    float    *qsa_v;         // [8 * 512]
    float    *qsa_attn_out;  // [8 * 4096]
    float    *ple_emb;       // [8 * 2048] UMA
    float    *ple_key;       // [8 * 8192] UMA
    float    *ple_val;       // [8 * 2048] UMA
    float    *router_logits; // [8 * 256]
    int32_t  *exp_ids;       // [8 * 8]
    float    *exp_w;         // [8 * 8]
    float    *x_rot;         // [8 * 8192] (handles K up to 8192 for hc_down!)
    // Full B=256 MoE expert scratch for 1-dispatch cross-batch WMMA deduplicated MoE!
    int32_t  *moe_uniq_eids;   // [768] (128-tok WG-parallel tiled (t_base<<8)|eid!)
    uint32_t *moe_uniq_cnts;   // [768]
    int32_t  *moe_eid_pairs;   // [256 * 2048]
    uint32_t *moe_tok_masks;   // [256 * 4]
    int32_t  *moe_slot_map;    // [256 * 32] (for B<=8 fast path)
    uint8_t  *moe_slot_map128; // [256 * 128]
    uint32_t *moe_n_uniq;      // [4]
    // Stage 3/10B: WMMA INT8 activation scratch (VRAM!)
    int8_t   *x_q8_i8;       // [Q4_PREFILL_B * Q4_HC_DIM]
    float    *x_q8_sc;       // [Q4_PREFILL_B * (Q4_HC_DIM / 32)]
    float    *qsa_pm;        // [16 * Q4_QSA_SPLITS]
    float    *qsa_pl;        // [16 * Q4_QSA_SPLITS]
    float    *qsa_po;        // [16 * Q4_QSA_SPLITS * 256]
    float    *exp_gate_rot;  // [8 * 8 * 512]
    float    *exp_gate;      // [8 * 8 * 512]
    float    *exp_up_rot;    // [8 * 8 * 512]
    float    *exp_up;        // [8 * 8 * 512]
    float    *exp_mid;       // [8 * 8 * 512]
    float    *exp_mid_rot;   // [8 * 8 * 512]
    float    *exp_down_rot;  // [8 * 8 * 2048]
    float    *exp_down;      // [8 * 8 * 2048]
    float    *sh_gate_buf;   // [8 * 512]
    float    *sh_up_buf;     // [8 * 512]
    float    *sh_mid_buf;    // [8 * 512]
    float    *sh_out_buf;    // [8 * 2048]
    float    *sh_gate_scalar;// [8 * 4]
    float    *logits;        // [8 * 248320] VRAM
    // GPU-side argmax scratch (4-32 bytes returned to CPU instead of 1-8 MB!)
    float    *am_part_vals;  // [8 * 256] VRAM
    uint32_t *am_part_idxs;  // [8 * 256] VRAM
    uint32_t *am_out_ids;    // [8] UMA!
    float    *dflash_taps;   // [8 * 5 * 2048] VRAM
    float    *m1_taps;       // [8 * 5 * 2048] VRAM (pre-allocated, 0 per-req ioctl!)

    uint32_t *tok_hist;       // points to sessions[cur_session].tok_hist
    uint32_t  pos;

    // Stage 4/11A: Per-Session VRAM Prefix State Cache (aliases active session's checkpoint)
    bool     prefix_cache_valid;
    bool     ckpt_valid;
    uint32_t ckpt_pos;
    uint8_t *ckpt_gdn_vram;   // aliases sessions[cur_session].ckpt_gdn_vram
    float   *ckpt_ple_conv;   // aliases sessions[cur_session].ckpt_ple_conv
    uint8_t *ckpt_df_kv_vram; // aliases sessions[cur_session].ckpt_df_kv_vram
    size_t   ckpt_df_kv_sz;

    pthread_mutex_t stats_mu; // Leaf mutex for deadlock-free jko_engine_get_stats() from callbacks
    jko_gen_stats_t last_stats;
    double          load_s;
    double          vram_gib;
    double          active_mb_m1;

    bool     profile_one;
    uint64_t prof_hc_ns, prof_gdn_gemv_ns, prof_gdn_core_ns, prof_qsa_gemv_ns, prof_qsa_core_ns;
    uint64_t prof_moe_route_ns, prof_moe_exps_ns, prof_moe_fwht_ns, prof_shexp_ns, prof_lmhead_ns;
    // Fix 8: Stochastic sampling state (0 B RAM when greedy default!)
    jko_sample_params_t sample_cfg;
    bool                stochastic_active;
    uint64_t            rng_state;
    float              *host_logits;
    // Exp F2: Strict OpenAI json_schema Constrained Decoding PDA (0 overhead when js_active == false)
    bool                js_active;
    jko_js_schema_t     js_schema;
    jko_js_pda_t        js_pda;
};

typedef struct {
    const uint8_t *src;
    uint8_t       *dst;
    size_t         len;
} copy_job_t;

__attribute__((noinline))
static void *plan_stage_tensor(jko_engine_t *e, const char *name, size_t *cursor, copy_job_t *jobs, size_t *n_jobs) {
    const jko_gguf_tensor_t *t = jko_gguf_find_tensor(&e->gguf, name);
    if (!t) {
        fprintf(stderr, "[jaikooo/qwen4] Missing required tensor: %s\n", name);
        return NULL;
    }
    size_t aligned = (*cursor + 63ULL) & ~63ULL;
    uint8_t *dst = e->weight_arena + aligned;
    const uint8_t *src = (const uint8_t *)e->gguf.mmap_base + e->gguf.data_offset + t->offset;
    size_t rem = t->nbytes, off = 0;
    while (rem > 0) {
        size_t chunk = rem > (32ULL << 20) ? (32ULL << 20) : rem;
        jobs[*n_jobs].src = src + off;
        jobs[*n_jobs].dst = dst + off;
        jobs[*n_jobs].len = chunk;
        (*n_jobs)++;
        off += chunk;
        rem -= chunk;
    }
    *cursor = aligned + t->nbytes;
    return dst;
}

__attribute__((noinline))
static size_t sum_tensor_bytes(const jko_gguf_t *g, const char *name) {
    const jko_gguf_tensor_t *t = jko_gguf_find_tensor(g, name);
    return t ? ((t->nbytes + 63ULL) & ~63ULL) : 0;
}

// ---------- GPU Dispatch Helpers ----------

__attribute__((noinline))
static void enq_gemv_ex(jko_gpu_t *gpu, const jko_kernel_t *k, void *w, void *x, void *y, uint32_t N, uint32_t K, bool barrier) {
    struct { void *w; void *x; void *y; uint32_t N; uint32_t K; } ka = { w, x, y, N, K };
    jko_gpu_enqueue_ex(gpu, k, &ka, sizeof(ka), ((N + 3) / 4) * 128, 128, barrier);
}

__attribute__((noinline))
static void enq_gemv_wide(jko_gpu_t *gpu, const jko_kernel_t *k, void *w, void *x, void *y, uint32_t N, uint32_t K, bool barrier) {
    struct { void *w; void *x; void *y; uint32_t N; uint32_t K; } ka = { w, x, y, N, K };
    jko_gpu_enqueue_ex(gpu, k, &ka, sizeof(ka), N * 128, 128, barrier);
}

__attribute__((noinline))
static void enq_quant_q8(jko_engine_t *e, void *x, uint32_t K, uint32_t B, bool barrier) {
    uint32_t tot_blks = B * (K / 32);
    struct { void *x; void *xi; void *xs; uint32_t tb; } ka_q = { x, e->x_q8_i8, e->x_q8_sc, tot_blks };
    jko_gpu_enqueue_ex(e->gpu, &e->k_quant_q8, &ka_q, sizeof(ka_q), tot_blks * 32, 32, barrier);
}

__attribute__((noinline))
static void enq_q8_sdot4_preq_off(jko_engine_t *e, void *w, void *xi, void *xs, void *y, uint32_t N, uint32_t K, uint32_t B, bool barrier) {
    struct { void *w; void *xi; void *xs; void *y; uint32_t N; uint32_t K; uint32_t B; } ka = {
        w, xi, xs, y, N, K, B
    };
    if (N <= 260 && K >= 2048) {
        jko_gpu_enqueue_ex(e->gpu, &e->k_q8_sdot4_wide_batch, &ka, sizeof(ka), N * 128, 128, barrier);
    } else {
        jko_gpu_enqueue_ex(e->gpu, &e->k_q8_sdot4_batch, &ka, sizeof(ka), ((N + 3) / 4) * 128, 128, barrier);
    }
}

__attribute__((noinline))
static void enq_q8_sdot4_preq_src(jko_engine_t *e, void *w, int8_t *xi, float *xs, void *y, uint32_t N, uint32_t K, uint32_t B, bool barrier) {
    for (uint32_t c = 0; c < B; c += 8) {
        uint32_t cb = (B - c > 8) ? 8 : (B - c);
        enq_q8_sdot4_preq_off(
            e, w,
            xi + (size_t)c * K,
            xs + (size_t)c * (K / 32),
            (float *)y + (size_t)c * N,
            N, K, cb, (c == 0) ? barrier : false);
    }
}

__attribute__((noinline))
static void enq_q8_sdot4_preq(jko_engine_t *e, void *w, void *y, uint32_t N, uint32_t K, uint32_t B, bool barrier) {
    enq_q8_sdot4_preq_src(e, w, e->x_q8_i8, e->x_q8_sc, y, N, K, B, barrier);
}

__attribute__((noinline))
static void enq_f32_to_f16(jko_engine_t *e, void *x_f32, void *x_f16, uint32_t K, uint32_t B, bool barrier) {
    uint32_t tot_blks = B * (K / 32);
    struct { void *x; void *xi; void *xs; uint32_t nb; } ka_q = { x_f32, x_f16, NULL, tot_blks };
    jko_gpu_enqueue_ex(e->gpu, &e->k_quant_q8, &ka_q, sizeof(ka_q), tot_blks * 32, 32, barrier);
}

__attribute__((noinline))
static void enq_q8_xf16_4w(jko_engine_t *e, void *w, void *xf16, void *y, uint32_t N, uint32_t K, uint32_t B, bool barrier) {
    struct { void *w; void *xf; void *y; uint32_t N; uint32_t K; uint32_t M; uint32_t ld; } ka = {
        w, xf16, y, N, K, B, N
    };
    uint32_t n_wg = ((N + 127) / 128) * ((B + 127) / 128);
    jko_gpu_enqueue_ex(e->gpu, &e->k_q8_xf16_4w, &ka, sizeof(ka), n_wg * 128, 128, barrier);
}

__attribute__((noinline))
static void enq_q8_wmma_preq_src(jko_engine_t *e, void *w, int8_t *xi, float *xs, void *y, uint32_t N, uint32_t K, uint32_t B, bool barrier) {
    if (!xs && B >= 64 && (N % 128 == 0) && (K % 32 == 0)) {
        enq_q8_xf16_4w(e, w, xi, y, N, K, B, barrier);
        return;
    }
    // Track C: Avoid 1..8 WG WMMA under-occupancy on small N (ssm_beta_alpha N=64, shexp N=512) at B<=32!
    if (B <= 32 && N <= 512 && e->use_sdot4) {
        enq_q8_sdot4_preq_src(e, w, xi, xs, y, N, K, B, barrier);
        return;
    }
    struct { void *w; void *xi; void *xs; void *y; uint32_t N; uint32_t K; uint32_t M; } ka_w = {
        w, xi, xs, y, N, K, B
    };
    if (B >= 48 && N >= 128) {
        struct { void *w; void *xi; void *xs; void *y; uint32_t N; uint32_t K; uint32_t M; uint32_t ld; } ka_w2 = {
            w, xi, xs, y, N, K, B, N
        };
        uint32_t n_wg = ((N + 127) / 128) * ((B + 63) / 64);
        jko_gpu_enqueue_ex(e->gpu, &e->k_q8_wmma_lds256, &ka_w2, sizeof(ka_w2), n_wg * 128, 128, barrier);
    } else {
        // Track C: 16M x 64N k_q8_wmma has 2x occupancy & 2x WGs vs wmma64 at B=9..31 (-8 ms/step!)
        uint32_t n_wg = ((N + 63) / 64) * ((B + 15) / 16);
        jko_gpu_enqueue_ex(e->gpu, &e->k_q8_wmma, &ka_w, sizeof(ka_w), n_wg * 128, 128, barrier);
    }
}

__attribute__((noinline))
static void enq_q8_wmma_preq(jko_engine_t *e, void *w, void *y, uint32_t N, uint32_t K, uint32_t B, bool barrier) {
    enq_q8_wmma_preq_src(e, w, e->x_q8_i8, e->x_q8_sc, y, N, K, B, barrier);
}

__attribute__((noinline))
static void enq_q8_batch(jko_engine_t *e, void *w, void *x, void *y, uint32_t N, uint32_t K, uint32_t B, bool barrier) {
    if (B == 1) {
        enq_gemv_ex(e->gpu, &e->k_q8, w, x, y, N, K, barrier);
    } else if (B > 8 || (B >= 4 && getenv("JKO_VERIFY_WMMA_DENSE") != NULL)) {
        enq_quant_q8(e, x, K, B, barrier);
        enq_q8_wmma_preq(e, w, y, N, K, B, true);
    } else {
        // Stage 9B: Native RDNA 3.5 v_dot4_i32_iu8 (sudot4) B=2..8 Verify GEMM (4x less L1 x traffic!)
        enq_quant_q8(e, x, K, B, barrier);
        enq_q8_sdot4_preq(e, w, y, N, K, B, true);
    }
}

__attribute__((noinline))
static void enq_router_batch(jko_engine_t *e, const q4_mat_t *m, void *x, void *y, uint32_t N, uint32_t K, uint32_t B, bool barrier) {
    if (m->is_f16 && B > 32) {
        struct { void *w; void *x; void *y; uint32_t N; uint32_t K; uint32_t M; } ka = { m->w, x, y, N | 0x80000000u, K, B };
        uint32_t n_wg = ((N + 63) / 64) * ((B + 63) / 64);
        jko_gpu_enqueue_ex(e->gpu, &e->k_bf16_wmma, &ka, sizeof(ka), n_wg * 128, 128, barrier);
        return;
    }
    uint32_t N_fl = m->is_f16 ? N : (N | 0x80000000u);
    for (uint32_t c = 0; c < B; c += 8) {
        uint32_t cb = (B - c > 8) ? 8 : (B - c);
        struct { void *w; void *x; void *y; uint32_t N; uint32_t K; uint32_t B; } ka = {
            m->w, (float *)x + (size_t)c * K, (float *)y + (size_t)c * N, N_fl, K, cb
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_f16_batch, &ka, sizeof(ka), ((N + 3) / 4) * 128, 128, (c == 0) ? barrier : false);
    }
}

__attribute__((noinline))
static void enq_dense_mat_batch_ex(jko_engine_t *e, const q4_mat_t *m, void *x, void *y, uint32_t N, uint32_t K, uint32_t B, bool wide_m1, bool barrier) {
    if (B == 1 && wide_m1) enq_gemv_wide(e->gpu, &e->k_q8_wide, m->w, x, y, N, K, barrier);
    else                   enq_q8_batch(e, m->w, x, y, N, K, B, barrier);
}

static inline void enq_dense_mat_batch(jko_engine_t *e, const q4_mat_t *m, void *x, void *y, uint32_t N, uint32_t K, uint32_t B, bool barrier) {
    enq_dense_mat_batch_ex(e, m, x, y, N, K, B, false, barrier);
}

__attribute__((noinline))
static void enq_moe_exps_one(jko_engine_t *e, const q4_mat_t *m, void *ids, void *x, void *y, uint32_t N_out, uint32_t K, uint32_t x_stride, bool barrier) {
    uint32_t grid = ((8 * N_out + 3) / 4) * 128;
    if (m->sc != NULL) {
        struct { void *wn; void *ws; void *ids; void *x; void *y; uint32_t N; uint32_t K; uint32_t xs; } ka = {
            m->w, m->sc, ids, x, y, N_out, K, x_stride
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_jko_exps, &ka, sizeof(ka), grid, 128, barrier);
    } else {
        struct { void *w; void *ids; void *x; void *y; uint32_t N; uint32_t K; uint32_t xs; } ka = {
            m->w, ids, x, y, N_out, K, x_stride
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_exps, &ka, sizeof(ka), grid, 128, barrier);
    }
}

__attribute__((noinline))
static void enq_hc_mix_batch_slice(
    jko_engine_t *e, void *w_norm, const q4_mat_t *w_down, const q4_mat_t *w_up,
    uint32_t down_N, uint32_t has_inj, uint32_t B,
    void *prev_block_out, uint32_t prev_down_N,
    float *res_f32, uint16_t *res_bf16,
    float *prev_lo_inj, float *out_lo_inj,
    int8_t *q8_i8, float *q8_sc, void *out_cur_f16) {
    bool use_hc_sdot4 = (B >= 2 && B <= 32 && e->use_sdot4 && !e->use_bf16_res);
    bool use_hc_f16   = (!use_hc_sdot4 && B >= 9 && w_down->sc == NULL && w_up->sc == NULL);
    bool use_q8_norm  = use_hc_sdot4 && (w_down->sc == NULL) && (w_up->sc == NULL);
    if (use_hc_f16) {
        // v2.9.0 Wave Q7D: Q8 xn_i8 (12 MB, 100% MALL-hot!) + 64x128 4-Wave Q8->FP16 WMMA hc_down (48 WGs = 100% CUs!) + FP16-WMMA hc_up_mix!
        void *xn_i8_ptr = (void *)e->xn;
        void *xn_sc_ptr = (void *)((uint8_t *)e->xn + (size_t)B * Q4_HC_DIM);
        if (prev_block_out != NULL) {
            if (e->use_bf16_res) {
                struct { void *r; void *c; void *li; void *w; void *oi; void *os; uint32_t dn; float eps; } ka_cnqb = {
                    res_bf16, prev_block_out, prev_lo_inj, w_norm, xn_i8_ptr, xn_sc_ptr, prev_down_N, Q4_RMS_EPS
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_hc_comb_norm_q8_bf16, &ka_cnqb, sizeof(ka_cnqb), B * 256, 256, true);
            } else {
                struct { void *r; void *c; void *li; void *w; void *o; void *oi; void *os; uint32_t dn; float eps; } ka_cnq = {
                    res_f32, prev_block_out, prev_lo_inj, w_norm, NULL, xn_i8_ptr, xn_sc_ptr, prev_down_N, Q4_RMS_EPS
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_hc_comb_norm_q8, &ka_cnq, sizeof(ka_cnq), B * 4 * 128, 128, true);
            }
        } else {
            struct { void *x; void *w; void *o; void *oi; void *os; float eps; } ka_nq = {
                res_f32, w_norm, NULL, xn_i8_ptr, xn_sc_ptr, Q4_RMS_EPS
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_hc_norm_q8, &ka_nq, sizeof(ka_nq), B * 4 * 128, 128, true);
        }

        if (B < 128) {
            struct { void *w; void *xi; void *xs; void *y; uint32_t N; uint32_t K; uint32_t M; } ka_dw = {
                w_down->w, xn_i8_ptr, xn_sc_ptr, out_lo_inj, down_N, Q4_HC_DIM, B
            };
            uint32_t n_wg = ((down_N + 63) / 64) * ((B + 15) / 16);
            jko_gpu_enqueue_ex(e->gpu, &e->k_q8_wmma, &ka_dw, sizeof(ka_dw), n_wg * 128, 128, true);
        } else if (down_N == 260) {
            struct { void *w; void *xi; void *xs; void *y; uint32_t N; uint32_t K; uint32_t M; uint32_t ld; } ka_d = {
                w_down->w, xn_i8_ptr, xn_sc_ptr, out_lo_inj, 256, Q4_HC_DIM, B, 260
            };
            uint32_t n_wg = 2u * ((B + 63) / 64);
            jko_gpu_enqueue_ex(e->gpu, &e->k_q8_wmma_lds256, &ka_d, sizeof(ka_d), n_wg * 128, 128, true);
            struct { void *wi; void *xi; void *xs; void *lo; uint32_t K; uint32_t ld; uint32_t M; } ka_i4 = {
                (uint8_t *)w_down->w + 256ULL * (Q4_HC_DIM / 32) * 34ULL, xn_i8_ptr, xn_sc_ptr, out_lo_inj, Q4_HC_DIM, 260, B
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_hc_inj4, &ka_i4, sizeof(ka_i4), B * 128, 128, false);
        } else {
            struct { void *w; void *xi; void *xs; void *y; uint32_t N; uint32_t K; uint32_t M; uint32_t ld; } ka_d = {
                w_down->w, xn_i8_ptr, xn_sc_ptr, out_lo_inj, down_N, Q4_HC_DIM, B, down_N
            };
            uint32_t n_wg = ((down_N + 127) / 128) * ((B + 63) / 64);
            jko_gpu_enqueue_ex(e->gpu, &e->k_q8_wmma_lds256, &ka_d, sizeof(ka_d), n_wg * 128, 128, true);
        }

        struct { void *p; void *oi; void *os; uint32_t dn; uint32_t has_inj; } ka_lq = {
            out_lo_inj, q8_i8, NULL, down_N, has_inj
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_hc_lo_q8_batch, &ka_lq, sizeof(ka_lq), B * 256, 256, true);

        struct { void *w; void *xi; void *yf16; void *xni; void *xns; void *y; uint32_t M; } ka_umw = {
            w_up->w, q8_i8, out_cur_f16, xn_i8_ptr, xn_sc_ptr, e->cur, B
        };
        uint32_t n_wg = (Q4_D_MODEL / 64) * ((B + 63) / 64);
        jko_gpu_enqueue_ex(e->gpu, &e->k_q8_hc_up_mix_wmma, &ka_umw, sizeof(ka_umw), n_wg * 128, 128, true);
        return;
    }

    void *xn_i8_ptr = (void *)q8_i8;
    void *xn_sc_ptr = (void *)q8_sc;
    void *xn_fp16_o = (void *)e->xn;
    if (use_q8_norm) {
        if (prev_block_out != NULL) {
            struct { void *r; void *c; void *li; void *w; void *o; void *oi; void *os; uint32_t dn; float eps; } ka_cnq = {
                res_f32, prev_block_out, prev_lo_inj, w_norm, xn_fp16_o, xn_i8_ptr, xn_sc_ptr, prev_down_N, Q4_RMS_EPS
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_hc_comb_norm_q8, &ka_cnq, sizeof(ka_cnq), B * 4 * 128, 128, true);
        } else {
            struct { void *x; void *w; void *o; void *oi; void *os; float eps; } ka_nq = {
                res_f32, w_norm, xn_fp16_o, xn_i8_ptr, xn_sc_ptr, Q4_RMS_EPS
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_hc_norm_q8, &ka_nq, sizeof(ka_nq), B * 4 * 128, 128, true);
        }
        enq_q8_sdot4_preq_src(e, w_down->w, q8_i8, q8_sc, out_lo_inj, down_N, Q4_HC_DIM, B, true);
    } else {
        if (prev_block_out != NULL) {
            // Unified HC Combine + Next-Subblock HC RMSNorm (F32 mode: out_i8=NULL, out_sc=NULL)
            struct { void *r; void *c; void *li; void *w; void *o; void *oi; void *os; uint32_t dn; float eps; } ka_cn = {
                res_f32, prev_block_out, prev_lo_inj, w_norm, e->xn, NULL, NULL, prev_down_N, Q4_RMS_EPS
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_hc_comb_norm_q8, &ka_cn, sizeof(ka_cn), B * 4 * 128, 128, true);
        } else {
            struct { void *x; void *w; void *o; void *oi; void *os; float eps; } ka_n = {
                res_f32, w_norm, e->xn, NULL, NULL, Q4_RMS_EPS
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_hc_norm_q8, &ka_n, sizeof(ka_n), B * 4 * 128, 128, true);
        }

        enq_dense_mat_batch_ex(e, w_down, e->xn, out_lo_inj, down_N, Q4_HC_DIM, B, true, true);
    }

    if (use_hc_sdot4 && w_up->sc == NULL) {
        // Stage 9B + Track C: Fused HC Lo/Inject + Q8 Quant -> Single-dispatch 512-WG Fused HC Up + Sigmoid + Mean sudot4 (reads w_up ONCE for ALL B<=32!)
        struct { void *p; void *oi; void *os; uint32_t dn; uint32_t has_inj; } ka_lq = {
            out_lo_inj, q8_i8, q8_sc, down_N, has_inj
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_hc_lo_q8_batch, &ka_lq, sizeof(ka_lq), B * 256, 256, true);
        struct { void *w; void *li; void *ls; void *xn; void *m; uint32_t B; } ka_ums = {
            w_up->w, q8_i8, q8_sc, e->xn, e->cur, B
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_q8_hc_up_mix_sdot4_batch, &ka_ums, sizeof(ka_ums), (Q4_D_MODEL / 4) * 128, 128, true);
        return;
    }

    struct { void *p; void *oi; void *os; uint32_t dn; uint32_t has_inj; } ka_l = { out_lo_inj, NULL, NULL, down_N, has_inj };
    jko_gpu_enqueue_ex(e->gpu, &e->k_hc_lo_q8_batch, &ka_l, sizeof(ka_l), 256, 256, true);
    struct { void *w; void *lo; void *xn; void *m; } ka_um = { w_up->w, out_lo_inj, e->xn, e->cur };
    jko_gpu_enqueue_ex(e->gpu, &e->k_q8_hc_up_mix, &ka_um, sizeof(ka_um), (Q4_D_MODEL / 4) * 128, 128, true);
}

static inline void enq_hc_mix_batch_ex(
    jko_engine_t *e, void *w_norm, const q4_mat_t *w_down, const q4_mat_t *w_up,
    uint32_t down_N, uint32_t has_inj, uint32_t B,
    void *prev_block_out, uint32_t prev_down_N) {
    enq_hc_mix_batch_slice(e, w_norm, w_down, w_up, down_N, has_inj, B,
        prev_block_out, prev_down_N, e->res_hc, e->res_hc_bf16,
        e->lo_inj, e->lo_inj, e->x_q8_i8, e->x_q8_sc, NULL);
}

static inline void enq_hc_mix_batch(jko_engine_t *e, void *w_norm, const q4_mat_t *w_down, const q4_mat_t *w_up, uint32_t down_N, uint32_t has_inj, uint32_t B) {
    enq_hc_mix_batch_ex(e, w_norm, w_down, w_up, down_N, has_inj, B, NULL, 0);
}

__attribute__((noinline))
static void enq_hc_combine_batch(jko_engine_t *e, void *block_out, uint32_t down_N, uint32_t B) {
    struct { void *r; void *c; void *li; uint32_t dn; } ka_cb = { e->res_hc, block_out, e->lo_inj, down_N };
    jko_gpu_enqueue_ex(e->gpu, &e->k_hc_comb_batch, &ka_cb, sizeof(ka_cb), B * Q4_D_MODEL, 256, true);
}

__attribute__((noinline))
static void prof_sync(jko_engine_t *e, uint64_t *bucket) {
    if (e->profile_one) {
        uint64_t dt = 0;
        jko_gpu_flush_sync(e->gpu, &dt);
        *bucket += dt;
    }
}

__attribute__((noinline))
static void enq_gdn_wy_core(jko_engine_t *e, const q4_layer_w_t *lw, uint32_t il, uint32_t sb, void *ng_i8, void *ng_sc) {
    uint32_t s = e->gdn_slot;
    // v2.9.0: 256-tok MALL-resident sub-slicing keeps qkv_silu(8MB)+gdn_wy(8MB)+gdn_out(4MB)=20MB 100% in 32 MB MALL!
    for (uint32_t c = 0; c < sb; c += 256u) {
        uint32_t cb = (sb - c > 256u) ? 256u : (sb - c);
        uint32_t n_cblk = (cb + 15u) / 16u;
        float *qkvz_c = e->qkvz  + (size_t)c * 12288u;
        float *ba_c   = e->ba_64 + (size_t)c * 64u;
        struct { void *in; void *si; void *w; void *out; uint32_t B; } ka_cp = {
            qkvz_c, e->gdn_conv_ring[il][s], lw->ssm_conv1d, e->qkv_silu, cb
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_gdn_conv_par, &ka_cp, sizeof(ka_cp), n_cblk * 32 * 256, 256, true);
        struct { void *in; void *so; uint32_t B; } ka_cs = {
            qkvz_c, e->gdn_conv_ring[il][s], cb
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_gdn_conv_save, &ka_cs, sizeof(ka_cs), 8192, 256, true);
        struct {
            void *qkv; void *ba; void *dt; void *a;
            void *w; void *q; void *kt; void *u; void *am; void *ge;
            uint32_t B; float eps;
        } ka_wyp = {
            e->qkv_silu, ba_c, lw->ssm_dt, lw->ssm_a,
            e->gdn_wy_w, e->gdn_wy_q, e->gdn_wy_kt, e->gdn_wy_u, e->gdn_wy_a, e->gdn_wy_ge,
            cb, Q4_RMS_EPS
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_gdn_wy_prep16, &ka_wyp, sizeof(ka_wyp), n_cblk * 32 * 32, 32, false);
        struct {
            void *w; void *q; void *kt; void *u; void *am; void *ge;
            void *si; void *so; void *out; uint32_t B;
        } ka_wyr = {
            e->gdn_wy_w, e->gdn_wy_q, e->gdn_wy_kt, e->gdn_wy_u, e->gdn_wy_a, e->gdn_wy_ge,
            e->gdn_ssm_ring[il][s], e->gdn_ssm_ring[il][s], e->gdn_out, cb
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_gdn_wy_recur16, &ka_wyr, sizeof(ka_wyr), 32 * 4 * 64, 64, true);
        void *oi_c = ng_sc ? (void *)((int8_t *)ng_i8 + (size_t)c * 4096u) : (void *)((uint16_t *)ng_i8 + (size_t)c * 4096u);
        void *os_c = ng_sc ? (void *)((float *)ng_sc + (size_t)c * 128u) : NULL;
        struct { void *o; void *z; void *w; void *oi; void *os; float eps; } ka_ngq = {
            e->gdn_out, qkvz_c, lw->ssm_norm, oi_c, os_c, Q4_RMS_EPS
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_gdn_ng_q8_batch, &ka_ngq, sizeof(ka_ngq), cb * 32 * 32, 32, true);
    }
}

__attribute__((noinline))
static void enq_gdn_ng_ring(jko_engine_t *e, const q4_layer_w_t *lw, uint32_t B) {
    bool fuse_ng_q8 = (lw->ssm_out.sc == NULL) && (B > 8 || (B >= 2 && e->use_sdot4));
    struct { void *o; void *z; void *w; void *oi; void *os; float eps; } ka_ngq = {
        e->gdn_out, e->qkvz, lw->ssm_norm,
        fuse_ng_q8 ? (void *)e->x_q8_i8 : NULL,
        fuse_ng_q8 ? (void *)e->x_q8_sc : NULL, Q4_RMS_EPS
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_gdn_ng_q8_batch, &ka_ngq, sizeof(ka_ngq), B * 32 * 32, 32, true);
}

__attribute__((noinline))
static void enq_qsa_norm_rope(jko_engine_t *e, const q4_layer_w_t *lw, uint32_t il, void *pt, void *cb_meta, uint32_t pos_or_mp, uint32_t bs, uint32_t B) {
    void *ks_a = kv_sc_arg(&e->kv_pool, e->kv_pool.k_scale[il]);
    void *vs_a = kv_sc_arg(&e->kv_pool, e->kv_pool.v_scale[il]);
    struct {
        void *qf; void *ki; void *vi; void *qn; void *kn;
        void *qo; void *go; void *kc; void *vc; void *ks; void *vs; void *pt; void *cm;
        uint32_t pos; float eps; uint32_t bs;
    } ka = {
        e->qkvz, e->qsa_k, e->qsa_v, lw->attn_q_norm, lw->attn_k_norm,
        e->qsa_q, e->qsa_gate, e->kv_pool.k_pool[il], e->kv_pool.v_pool[il],
        ks_a, vs_a, pt, cb_meta, pos_or_mp, Q4_RMS_EPS, bs
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_qsa_norm_rope, &ka, sizeof(ka), B * 18 * 32, 32, true);
}

__attribute__((noinline))
static void enq_moe_wmma128_core(jko_engine_t *e, const q4_layer_w_t *lw, uint32_t B, uint32_t max_u, bool run_compact, bool compact_bar, bool run_fwht_q8, bool fq_bar) {
    uint32_t tot_e = B * 8u;
    uint32_t tile_cap = (tot_e < 256u) ? tot_e : (256u + tot_e / 128u);
    if (tile_cap > 768u) tile_cap = 768u;
    if (max_u < tile_cap) max_u = tile_cap;
    if (run_compact) {
        struct { void *ids; void *ue; void *uc; void *ep; void *nu; uint32_t B; } ka_gc = {
            e->exp_ids, e->moe_uniq_eids, e->moe_uniq_cnts, e->moe_eid_pairs, e->moe_n_uniq, B
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_moe_group_compact, &ka_gc, sizeof(ka_gc), 256, 256, compact_bar);
    }
    if (run_fwht_q8) {
        struct { void *in; void *s; void *oi; void *os; uint32_t dim; uint32_t m128; } ka_fq = {
            e->cur, lw->ffn_experts_rot_su, e->x_q8_i8, e->x_q8_sc, Q4_D_MODEL, 1
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_fwht_q8, &ka_fq, sizeof(ka_fq), (B * (Q4_D_MODEL / 128)) * 32, 32, fq_bar);
    }
    uint32_t grid_gu = max_u * (512u / 32u) * 256u;
    struct {
        void *wn; void *ws; void *ue; void *uc; void *ep; void *nu;
        void *xi; void *xs; void *y; void *wn_u; void *ws_u; void *y_u;
        uint32_t N; uint32_t K; uint32_t is_down;
    } ka_guw = {
        lw->ffn_gate_exps.w, lw->ffn_gate_exps.sc,
        e->moe_uniq_eids, e->moe_uniq_cnts, e->moe_eid_pairs, e->moe_n_uniq,
        e->x_q8_i8, e->x_q8_sc, e->exp_gate_rot,
        lw->ffn_up_exps.w, lw->ffn_up_exps.sc, e->exp_up_rot,
        512, Q4_D_MODEL, 2
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_jko_exps_wmma128, &ka_guw, sizeof(ka_guw), grid_gu, 256, true);
    prof_sync(e, &e->prof_moe_exps_ns);

    struct { void *gr; void *ur; void *svg; void *svu; void *sud; void *oi; void *os; uint32_t m128; } ka_fsq128 = {
        e->exp_gate_rot, e->exp_up_rot,
        lw->ffn_gate_exps_rot_sv, lw->ffn_up_exps_rot_sv, lw->ffn_down_exps_rot_su,
        e->x_q8_i8, e->x_q8_sc, 1u
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_moe_fwht_swiglu_fwht_q8, &ka_fsq128, sizeof(ka_fsq128), (tot_e * (512 / 128)) * 32, 32, true);
    prof_sync(e, &e->prof_moe_fwht_ns);

    uint32_t grid_dn = max_u * (Q4_D_MODEL / 64u) * 256u;
    struct {
        void *wn; void *ws; void *ue; void *uc; void *ep; void *nu;
        void *xi; void *xs; void *y; void *wn_u; void *ws_u; void *y_u;
        uint32_t N; uint32_t K; uint32_t is_down;
    } ka_dw = {
        lw->ffn_down_exps.w, lw->ffn_down_exps.sc,
        e->moe_uniq_eids, e->moe_uniq_cnts, e->moe_eid_pairs, e->moe_n_uniq,
        e->x_q8_i8, e->x_q8_sc, e->exp_down_rot, NULL, NULL, NULL,
        Q4_D_MODEL, 512, 1
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_jko_exps_wmma128, &ka_dw, sizeof(ka_dw), grid_dn, 256, true);
    prof_sync(e, &e->prof_moe_exps_ns);

    struct { void *exr; void *ew; void *svd; void *sh; void *shg; void *out; uint32_t is_bf16; } ka_rf = {
        e->exp_down_rot, e->exp_w, lw->ffn_down_exps_rot_sv,
        e->sh_out_buf, e->sh_gate_scalar, e->cur_out, 1u
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_moe_red_fwht_sh, &ka_rf, sizeof(ka_rf), B * (Q4_D_MODEL / 128) * 32, 32, true);
    prof_sync(e, &e->prof_shexp_ns);
}

__attribute__((noinline))
static void enq_layer_batch_hybrid(jko_engine_t *e, uint32_t il, uint32_t base_pos, uint32_t B, bool capture_taps, bool fuse_prev_ffn, bool defer_post_ffn) {
    const q4_layer_w_t *lw = &e->layers[il];
    const uint32_t sb_max = Q4_DENSE_B;
    uint32_t n_sub = (B + sb_max - 1u) / sb_max;
    uint32_t sb_step = (((B + n_sub - 1u) / n_sub) + 63u) & ~63u;
    if (sb_step > Q4_DENSE_B) sb_step = Q4_DENSE_B;

    // Phase A: MALL-hot dense sub-slices (sb <= 1536) — keeps res_hc, xn, qkvz, cur inside 32 MB MALL!
    for (uint32_t off = 0; off < B; off += sb_step) {
        uint32_t sb = (B - off > sb_step) ? sb_step : (B - off);
        float    *res_f32  = e->res_hc      + (size_t)off * Q4_HC_DIM;
        uint16_t *res_bf16 = e->res_hc_bf16 + (size_t)off * Q4_HC_DIM;
        float    *ffn_li   = e->lo_inj      + (size_t)off * 260u;

        // 1. Pre-Attn HC Mix (fused with layer il-1 Post-FFN HC Combine + dual FP16 mirror into e->cur_out_dense -> 0 f32_to_f16!)
        enq_hc_mix_batch_slice(e, lw->hc_attn_norm, &lw->hc_attn_down_inject, &lw->hc_attn_up, 260, 1, sb,
            fuse_prev_ffn ? (e->cur_out + (size_t)off * Q4_D_MODEL) : NULL, 260,
            res_f32, res_bf16, ffn_li, e->attn_lo_inj, e->dense_q8_i8, e->dense_q8_sc, (void *)e->cur_out_dense);
        prof_sync(e, &e->prof_hc_ns);
        if (capture_taps && (il == 20 || il == 24 || il == 28 || il == 32 || il == 36)) {
            uint32_t tap_idx = (il - 20) / 4;
            struct { void *c; void *o; uint32_t ti; } ka_ct = {
                e->cur, e->dflash_taps + (size_t)off * (5ULL * Q4_D_MODEL), tap_idx
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_hc_mean_batch, &ka_ct, sizeof(ka_ct), sb * Q4_D_MODEL, 256, true);
        }

        // 2. Token Mixer (GDN or QSA) for [base_pos + off, base_pos + off + sb)
        if (lw->is_recr) {
            enq_q8_xf16_4w(e, lw->attn_qkv_gate.w, e->cur_out_dense, e->qkvz,  12288, Q4_D_MODEL, sb, true);
            enq_q8_xf16_4w(e, lw->ssm_beta_alpha,  e->cur_out_dense, e->ba_64, 64,    Q4_D_MODEL, sb, false);
            prof_sync(e, &e->prof_gdn_gemv_ns);
            enq_gdn_wy_core(e, lw, il, sb, e->dense_q8_i8, NULL);
            prof_sync(e, &e->prof_gdn_core_ns);
            enq_q8_xf16_4w(e, lw->ssm_out.w, e->dense_q8_i8, e->cur_out_dense, Q4_D_MODEL, 4096, sb, true);
            prof_sync(e, &e->prof_gdn_gemv_ns);
        } else {
            enq_q8_xf16_4w(e, lw->attn_q.w, e->cur_out_dense, e->qkvz,  8192, Q4_D_MODEL, sb, true);
            enq_q8_xf16_4w(e, lw->attn_k.w, e->cur_out_dense, e->qsa_k, 512,  Q4_D_MODEL, sb, false);
            enq_q8_xf16_4w(e, lw->attn_v.w, e->cur_out_dense, e->qsa_v, 512,  Q4_D_MODEL, sb, false);
            prof_sync(e, &e->prof_qsa_gemv_ns);

            void *ks_a = kv_sc_arg(&e->kv_pool, e->kv_pool.k_scale[il]);
            void *vs_a = kv_sc_arg(&e->kv_pool, e->kv_pool.v_scale[il]);
            bool use_qsa_8w = (ks_a == NULL && getenv("JKO_NO_FLASH_WMMA") == NULL);
            enq_qsa_norm_rope(e, lw, il, e->cur_page_table, NULL,
                (base_pos + off) | (use_qsa_8w ? 0x80000000u : 0u), e->branch_split, sb);

            if (use_qsa_8w) {
                uint32_t n_qt = (sb + 15u) / 16u;
                struct { void *q; void *g; void *kc; void *vc; void *ks; void *vs; void *pt; void *o; uint32_t bp; uint32_t B; } ka_fa = {
                    e->qsa_q, e->qsa_gate, e->kv_pool.k_pool[il], e->kv_pool.v_pool[il],
                    ks_a, vs_a, e->cur_page_table, (void *)e->dense_q8_i8, base_pos + off, sb | 0x80000000u
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_qsa_flash_wmma_8w, &ka_fa, sizeof(ka_fa), n_qt * 2 * 256, 256, true);
            } else {
                struct { void *q; void *g; void *kc; void *vc; void *ks; void *vs; void *pt; void *o; void *cm; uint32_t seq_len; uint32_t bs; } ka_att = {
                    e->qsa_q, e->qsa_gate, e->kv_pool.k_pool[il], e->kv_pool.v_pool[il],
                    ks_a, vs_a, e->cur_page_table, e->qsa_attn_out, NULL, base_pos + off + 1u, e->branch_split
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_qsa_attn, &ka_att, sizeof(ka_att), sb * 2 * 256, 256, true);
                enq_f32_to_f16(e, e->qsa_attn_out, e->dense_q8_i8, 4096, sb, true);
            }
            prof_sync(e, &e->prof_qsa_core_ns);
            enq_q8_xf16_4w(e, lw->attn_output.w, e->dense_q8_i8, e->cur_out_dense, Q4_D_MODEL, 4096, sb, true);
            prof_sync(e, &e->prof_qsa_gemv_ns);
        }

        // 3+4. Fused Post-Attn HC Combine + Pre-FFN HC Mix (+ dual FP16 mirror into free e->qkvz -> 0 f32_to_f16!)
        enq_hc_mix_batch_slice(e, lw->hc_ffn_norm, &lw->hc_ffn_down_inject, &lw->hc_ffn_up, 260, 1, sb,
            e->cur_out_dense, 260, res_f32, res_bf16, e->attn_lo_inj, ffn_li, e->dense_q8_i8, e->dense_q8_sc, (void *)e->qkvz);
        prof_sync(e, &e->prof_hc_ns);

        // 5. Router + Shared Expert + MoE Pre-FWHT-Q8 while e->cur[sb, 2048] is 100% MALL-hot!
        enq_router_batch(e, &lw->ffn_gate_inp, e->cur, e->router_logits, 256, Q4_D_MODEL, sb, true);
        struct { void *w; void *x; void *y; uint32_t K; } ka_shg = {
            lw->ffn_gate_inp_shexp, e->cur, e->sh_gate_scalar + (size_t)off, Q4_D_MODEL
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_f32_row1_batch, &ka_shg, sizeof(ka_shg), sb * 32, 32, false);
        enq_q8_xf16_4w(e, lw->ffn_gate_shexp.w, e->qkvz, e->sh_gate_buf, 512, Q4_D_MODEL, sb, false);
        enq_q8_xf16_4w(e, lw->ffn_up_shexp.w,   e->qkvz, e->sh_up_buf,   512, Q4_D_MODEL, sb, false);

        struct { void *l; void *ids; void *w; } ka_rt = {
            e->router_logits, e->exp_ids + (size_t)off * 8u, e->exp_w + (size_t)off * 8u
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_moe_route, &ka_rt, sizeof(ka_rt), sb * 32, 32, true);
        struct { void *g; void *u; void *oi; void *os; } ka_swq = {
            e->sh_gate_buf, e->sh_up_buf, (int8_t *)e->sh_mid_buf, NULL
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_swiglu_q8, &ka_swq, sizeof(ka_swq), (sb * (512 / 32)) * 32, 32, false);
        enq_q8_xf16_4w(e, lw->ffn_down_shexp.w, e->sh_mid_buf, e->sh_out_buf + (size_t)off * Q4_D_MODEL, Q4_D_MODEL, 512, sb, true);

        struct { void *in; void *s; void *oi; void *os; uint32_t dim; uint32_t m128; } ka_fq = {
            e->cur, lw->ffn_experts_rot_su,
            e->x_q8_i8 + (size_t)off * Q4_D_MODEL,
            e->x_q8_sc + (size_t)off * (Q4_D_MODEL / 128),
            Q4_D_MODEL, 1
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_fwht_q8, &ka_fq, sizeof(ka_fq), (sb * (Q4_D_MODEL / 128)) * 32, 32, false);
        prof_sync(e, &e->prof_moe_route_ns);
    }

    // Phase B: ONE SINGLE FULL-B (4096..8192) SPARSE MoE PASS OVER THE 15.8 GiB EXPERT WEIGHTS!
    enq_moe_wmma128_core(e, lw, B, 256u, true, true, false, false);
    if (!defer_post_ffn) {
        enq_hc_combine_batch(e, e->cur_out, 260, B);
    }
}

static void enq_layer_batch(jko_engine_t *e, uint32_t il, uint32_t base_pos, uint32_t B, bool capture_taps, bool inplace_ring, bool fuse_prev_ffn, bool defer_post_ffn) {
    const q4_layer_w_t *lw = &e->layers[il];
    if (B > Q4_DENSE_B && inplace_ring && !e->cb_active &&
        lw->ffn_gate_exps.sc != NULL && lw->attn_qkv_gate.sc == NULL &&
        lw->ssm_out.sc == NULL && lw->attn_output.sc == NULL &&
        lw->ffn_gate_shexp.sc == NULL && lw->ffn_up_shexp.sc == NULL && lw->ffn_down_shexp.sc == NULL) {
        enq_layer_batch_hybrid(e, il, base_pos, B, capture_taps, fuse_prev_ffn, defer_post_ffn);
        return;
    }

    // 1. Pre-Attn HC Mix (fused with previous layer's Post-FFN HC Combine when fuse_prev_ffn!)
    enq_hc_mix_batch_ex(e, lw->hc_attn_norm, &lw->hc_attn_down_inject, &lw->hc_attn_up, 260, 1, B,
                        fuse_prev_ffn ? e->cur_out : NULL, 260);
    if (capture_taps && (il == 20 || il == 24 || il == 28 || il == 32 || il == 36)) {
        // Stage 6: Qwen4-35B-A3B-DFlash2 uses dflash.target_feature = hc_mixed (e->cur after Pre-Attn HC Mix!)
        uint32_t tap_idx = (il - 20) / 4;
        struct { void *c; void *o; uint32_t ti; } ka_ct = { e->cur, e->dflash_taps, tap_idx };
        jko_gpu_enqueue_ex(e->gpu, &e->k_hc_mean_batch, &ka_ct, sizeof(ka_ct), B * Q4_D_MODEL, 256, true);
    }
    prof_sync(e, &e->prof_hc_ns);

    // 2. Token Mixer (GDN or QSA)
    if (lw->is_recr) {
        if (B >= 2 && B <= 8 && e->use_sdot4 && lw->attn_qkv_gate.sc == NULL) {
            enq_quant_q8(e, e->cur, Q4_D_MODEL, B, true);
            enq_q8_sdot4_preq(e, lw->attn_qkv_gate.w, e->qkvz, 12288, Q4_D_MODEL, B, true);
            enq_q8_sdot4_preq(e, lw->ssm_beta_alpha, e->ba_64, 64, Q4_D_MODEL, B, false);
        } else if (B >= 64 && lw->attn_qkv_gate.sc == NULL) {
            // v2.9.0 Wave Q2/Q6: 40 TFLOPS 4-Wave FP16-activation Q8_0 GEMM for GDN QKVZ + beta_alpha (0 extra Q8 quant!)
            enq_f32_to_f16(e, e->cur, e->xn, Q4_D_MODEL, B, true);
            enq_q8_xf16_4w(e, lw->attn_qkv_gate.w, e->xn, e->qkvz,  12288, Q4_D_MODEL, B, true);
            enq_q8_xf16_4w(e, lw->ssm_beta_alpha,  e->xn, e->ba_64, 64,    Q4_D_MODEL, B, false);
        } else if (B > 8 && lw->attn_qkv_gate.sc == NULL) {
            enq_quant_q8(e, e->cur, Q4_D_MODEL, B, true);
            enq_q8_wmma_preq(e, lw->attn_qkv_gate.w, e->qkvz, 12288, Q4_D_MODEL, B, true);
            enq_q8_wmma_preq(e, lw->ssm_beta_alpha, e->ba_64, 64, Q4_D_MODEL, B, false);
        } else {
            enq_dense_mat_batch(e, &lw->attn_qkv_gate, e->cur, e->qkvz, 12288, Q4_D_MODEL, B, true);
            enq_q8_batch(e, lw->ssm_beta_alpha, e->cur, e->ba_64, 64, Q4_D_MODEL, B, (B > 1));
        }
        prof_sync(e, &e->prof_gdn_gemv_ns);

        if (B >= 9 && inplace_ring && !e->cb_active) {
            // Stage 10A + Track A12: 100%-parallel Conv1D + Chunked WY-Form FP16 WMMA GDN (all B >= 9!)
            bool gdn_out_f16 = (B >= 64 && lw->ssm_out.sc == NULL);
            enq_gdn_wy_core(e, lw, il, B, e->x_q8_i8, gdn_out_f16 ? NULL : e->x_q8_sc);
        } else if (e->cb_active || B > 1) {
            bool cb = e->cb_active;
            uint32_t ns_g = cb ? e->cb_S : 1u, si_g = cb ? 0u : e->gdn_slot;
            uint32_t b_g = cb ? 0u : B, bs_g = cb ? 0u : e->branch_split;
            void *cm_g = cb ? e->cb_meta : NULL;
            struct { void *in; void *rb; void *w; void *out; void *cm; uint32_t si; uint32_t B; uint32_t bs; } ka_cvr = {
                e->qkvz, cb ? e->gdn_conv_ring_all[il] : e->gdn_conv_ring[il][0], lw->ssm_conv1d, e->qkv_silu, cm_g, si_g, b_g, bs_g
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_gdn_conv_ring, &ka_cvr, sizeof(ka_cvr), ns_g * 8192u, 256, true);

            struct { void *qkv; void *ba; void *dt; void *a; void *rb; void *out; void *cm; uint32_t si; uint32_t B; float eps; uint32_t bs; } ka_dsr = {
                e->qkv_silu, e->ba_64, lw->ssm_dt, lw->ssm_a,
                cb ? e->gdn_ssm_ring_all[il] : e->gdn_ssm_ring[il][0], e->gdn_out, cm_g, si_g, b_g, Q4_RMS_EPS, bs_g
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_gdn_delta_ring, &ka_dsr, sizeof(ka_dsr), ns_g * 1024u * 32u, 32, true);
            enq_gdn_ng_ring(e, lw, B);
        } else {
            uint32_t s_in  = e->gdn_slot;
            uint32_t s_out = inplace_ring ? e->gdn_slot : ((e->gdn_slot + 1u) % Q4_RING);

            struct { void *in; void *si; void *so; void *w; void *out; } ka_cv = {
                e->qkvz, e->gdn_conv_ring[il][s_in], e->gdn_conv_ring[il][s_out], lw->ssm_conv1d, e->qkv_silu
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_gdn_conv, &ka_cv, sizeof(ka_cv), 8192, 256, true);

            struct { void *qkv; void *ba; void *dt; void *a; void *si; void *so; void *out; float eps; } ka_ds = {
                e->qkv_silu, e->ba_64, lw->ssm_dt, lw->ssm_a,
                e->gdn_ssm_ring[il][s_in], e->gdn_ssm_ring[il][s_out], e->gdn_out, Q4_RMS_EPS
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_gdn_step, &ka_ds, sizeof(ka_ds), 32 * 128, 128, true);

            struct { void *o; void *z; void *w; void *oi; void *os; float eps; } ka_ng = {
                e->gdn_out, e->qkvz, lw->ssm_norm, NULL, NULL, Q4_RMS_EPS
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_gdn_ng_q8_batch, &ka_ng, sizeof(ka_ng), 32 * 32, 32, true);
        }
        prof_sync(e, &e->prof_gdn_core_ns);

        if (B >= 64 && inplace_ring && !e->cb_active && lw->ssm_out.sc == NULL) {
            enq_q8_xf16_4w(e, lw->ssm_out.w, e->x_q8_i8, e->cur_out, Q4_D_MODEL, 4096, B, true);
        } else if (B > 8 && lw->ssm_out.sc == NULL) {
            enq_q8_wmma_preq(e, lw->ssm_out.w, e->cur_out, Q4_D_MODEL, 4096, B, true);
        } else if (B >= 2 && B <= 8 && e->use_sdot4 && lw->ssm_out.sc == NULL) {
            enq_q8_sdot4_preq(e, lw->ssm_out.w, e->cur_out, Q4_D_MODEL, 4096, B, true);
        } else {
            enq_dense_mat_batch(e, &lw->ssm_out, e->gdn_out, e->cur_out, Q4_D_MODEL, 4096, B, true);
        }
        prof_sync(e, &e->prof_gdn_gemv_ns);
    } else {
        if (B > 1 && lw->attn_q.sc == NULL && lw->attn_k.sc == NULL && lw->attn_v.sc == NULL) {
            bool f16p = (B >= 64), s4p = (B <= 8 && e->use_sdot4);
            if (f16p) enq_f32_to_f16(e, e->cur, e->x_q8_i8, Q4_D_MODEL, B, true);
            else      enq_quant_q8(e, e->cur, Q4_D_MODEL, B, true);
            void *ws[3] = { lw->attn_q.w, lw->attn_k.w, lw->attn_v.w };
            void *ys[3] = { e->qkvz, e->qsa_k, e->qsa_v };
            static const uint32_t ns[3] = { 8192, 512, 512 };
            for (int i = 0; i < 3; i++) {
                if (f16p)     enq_q8_xf16_4w(e, ws[i], e->x_q8_i8, ys[i], ns[i], Q4_D_MODEL, B, i == 0);
                else if (s4p) enq_q8_sdot4_preq(e, ws[i], ys[i], ns[i], Q4_D_MODEL, B, i == 0);
                else          enq_q8_wmma_preq(e, ws[i], ys[i], ns[i], Q4_D_MODEL, B, i == 0);
            }
        } else {
            enq_dense_mat_batch(e, &lw->attn_q, e->cur, e->qkvz, 8192, Q4_D_MODEL, B, true);
            enq_dense_mat_batch(e, &lw->attn_k, e->cur, e->qsa_k, 512, Q4_D_MODEL, B, (B > 1));
            enq_dense_mat_batch(e, &lw->attn_v, e->cur, e->qsa_v, 512, Q4_D_MODEL, B, (B > 1));
        }
        prof_sync(e, &e->prof_qsa_gemv_ns);

        bool qsa_out_is_f16 = false;
        if (e->cb_active) {
            // Track C2 + Fix 7 + Wave 4: Multi-Session Batched QSA QK-Norm+RoPE + Online-Softmax Paged GQA (FP16 / Q8_0 / Q4_0!)
            void *ks_a = kv_sc_arg(&e->kv_pool, e->kv_pool.k_scale[il]);
            void *vs_a = kv_sc_arg(&e->kv_pool, e->kv_pool.v_scale[il]);
            enq_qsa_norm_rope(e, lw, il, e->all_page_tables, e->cb_meta, e->max_pages, 0, B);

            struct {
                void *q; void *g; void *kc; void *vc; void *ks; void *vs; void *apt; void *o; void *cm; uint32_t mp; uint32_t bs;
            } ka_attc = {
                e->qsa_q, e->qsa_gate, e->kv_pool.k_pool[il], e->kv_pool.v_pool[il],
                ks_a, vs_a,
                e->all_page_tables, e->qsa_attn_out, e->cb_meta, e->max_pages, 0u
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_qsa_attn, &ka_attc, sizeof(ka_attc), B * 2 * 256, 256, true);
        } else {
        void *ks_a = kv_sc_arg(&e->kv_pool, e->kv_pool.k_scale[il]);
        void *vs_a = kv_sc_arg(&e->kv_pool, e->kv_pool.v_scale[il]);
        bool use_qsa_8w = (B >= 16 && (B >= 128 || base_pos < 256) && (inplace_ring || B > 32) && ks_a == NULL && getenv("JKO_NO_FLASH_WMMA") == NULL);
        qsa_out_is_f16  = (use_qsa_8w && B >= 64 && lw->attn_output.sc == NULL);
        enq_qsa_norm_rope(e, lw, il, e->cur_page_table, NULL,
            base_pos | (use_qsa_8w ? 0x80000000u : 0u), e->branch_split, B);

        if (use_qsa_8w) {
            // v2.9.0 Wave Q2: 8-Wave All-GQA-Heads Descending-qt Paged QSA FlashAttention-2 (FP16 Q + FP16 Out!)
            struct { void *q; void *g; void *kc; void *vc; void *ks; void *vs; void *pt; void *o; uint32_t bp; uint32_t B; } ka_fa = {
                e->qsa_q, e->qsa_gate, e->kv_pool.k_pool[il], e->kv_pool.v_pool[il],
                ks_a, vs_a, e->cur_page_table,
                qsa_out_is_f16 ? (void *)e->x_q8_i8 : (void *)e->qsa_attn_out,
                base_pos, B | (qsa_out_is_f16 ? 0x80000000u : 0u)
            };
            uint32_t n_qt = (B + 15) / 16;
            jko_gpu_enqueue_ex(e->gpu, &e->k_qsa_flash_wmma_8w, &ka_fa, sizeof(ka_fa), n_qt * 2 * 256, 256, true);
        } else if (B >= 2 && B < 128 && base_pos >= 256 && getenv("JKO_NO_FLASH_SPLITK") == NULL) {
            // Split-K Flash-Decoding FP16 WMMA (chunked <=8 -> 0 extra VRAM, 160 WGs saturating all 40 CUs on warm turns!)
            uint32_t ns_use = (base_pos >= 2048) ? 20u : 10u;
            for (uint32_t c = 0; c < B; c += 8u) {
                uint32_t cb = (B - c > 8u) ? 8u : (B - c);
                struct { void *q; void *kc; void *vc; void *ks; void *vs; void *pt; void *pm; void *pl; void *po; uint32_t bsl; uint32_t ns; uint32_t bs; uint32_t B; } ka_fs = {
                    e->qsa_q + (size_t)c * 4096u, e->kv_pool.k_pool[il], e->kv_pool.v_pool[il],
                    ks_a, vs_a, e->cur_page_table,
                    e->qsa_pm, e->qsa_pl, e->qsa_po, base_pos + c + 1u, ns_use, (c == 0u) ? e->branch_split : 0u, cb
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_qsa_flash_splitk, &ka_fs, sizeof(ka_fs), ns_use * 8u * 128u, 128, true);
                struct { void *pm; void *pl; void *po; void *g; void *o; uint32_t ns; } ka_rdb = {
                    e->qsa_pm, e->qsa_pl, e->qsa_po,
                    e->qsa_gate + (size_t)c * 4096u, e->qsa_attn_out + (size_t)c * 4096u, ns_use
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_qsa_reduce_batch, &ka_rdb, sizeof(ka_rdb), cb * 16u * 32u, 32, true);
            }
        } else if (B > 8 || base_pos + B < 128) {
            // Unified 8-head GQA shared-FP16-LDS Paged Attention (8x less KV BW!)
            struct { void *q; void *g; void *kc; void *vc; void *ks; void *vs; void *pt; void *o; void *cm; uint32_t seq_len; uint32_t bs; } ka_att = {
                e->qsa_q, e->qsa_gate, e->kv_pool.k_pool[il], e->kv_pool.v_pool[il],
                ks_a, vs_a, e->cur_page_table, e->qsa_attn_out, NULL, base_pos + 1, e->branch_split
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_qsa_attn, &ka_att, sizeof(ka_att), B * 2 * 256, 256, true);
        } else {
            // Exp D1b: 8-Head GQA x 4-Token FP16-LDS Tile-16 fdot2 Flash-Decoding (M=1 & short ctx!)
            uint32_t n_bg = (B + 3) / 4;
            uint32_t ns_use = (B > 8) ? 10u : ((base_pos >= 1024 && n_bg == 1) ? Q4_QSA_SPLITS : 20u);
            struct { void *q; void *kc; void *vc; void *ks; void *vs; void *pt; void *pm; void *pl; void *po; uint32_t bsl; uint32_t ns; uint32_t bs; uint32_t B; } ka_g8 = {
                e->qsa_q, e->kv_pool.k_pool[il], e->kv_pool.v_pool[il],
                ks_a, vs_a, e->cur_page_table,
                e->qsa_pm, e->qsa_pl, e->qsa_po, base_pos + 1, ns_use, (B > 1) ? e->branch_split : 0, B
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_qsa_gqa8_splitk, &ka_g8, sizeof(ka_g8), n_bg * 2u * ns_use * 256, 256, true);
            struct { void *pm; void *pl; void *po; void *g; void *o; uint32_t ns; } ka_rdb = {
                e->qsa_pm, e->qsa_pl, e->qsa_po, e->qsa_gate, e->qsa_attn_out, ns_use
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_qsa_reduce_batch, &ka_rdb, sizeof(ka_rdb), B * 16 * 32, 32, true);
        }
        }
        prof_sync(e, &e->prof_qsa_core_ns);

        if (qsa_out_is_f16) {
            enq_q8_xf16_4w(e, lw->attn_output.w, e->x_q8_i8, e->cur_out, Q4_D_MODEL, 4096, B, true);
        } else {
            enq_dense_mat_batch(e, &lw->attn_output, e->qsa_attn_out, e->cur_out, Q4_D_MODEL, 4096, B, true);
        }
        prof_sync(e, &e->prof_qsa_gemv_ns);
    }

    // 3+4. Fused Post-Attn HC Combine + Pre-FFN HC Mix!
    enq_hc_mix_batch_ex(e, lw->hc_ffn_norm, &lw->hc_ffn_down_inject, &lw->hc_ffn_up, 260, 1, B, e->cur_out, 260);
    prof_sync(e, &e->prof_hc_ns);

    // 5. Sparse MoE Router (FP16 in .jko!) + Shared Expert
    enq_router_batch(e, &lw->ffn_gate_inp, e->cur, e->router_logits, 256, Q4_D_MODEL, B, true);
    {
        struct { void *w; void *x; void *y; uint32_t K; } ka_shg = {
            lw->ffn_gate_inp_shexp, e->cur, e->sh_gate_scalar, Q4_D_MODEL
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_f32_row1_batch, &ka_shg, sizeof(ka_shg), B * 32, 32, false);
    }

    // Shared Expert Gate + Up + SwiGLU + Down (overlap sh_gate, sh_up with router!)
    if (B >= 2 && B <= 8 && e->use_sdot4 && lw->ffn_gate_shexp.sc == NULL && lw->ffn_up_shexp.sc == NULL) {
        enq_quant_q8(e, e->cur, Q4_D_MODEL, B, false);
        enq_q8_sdot4_preq(e, lw->ffn_gate_shexp.w, e->sh_gate_buf, 512, Q4_D_MODEL, B, true);
        enq_q8_sdot4_preq(e, lw->ffn_up_shexp.w,   e->sh_up_buf,   512, Q4_D_MODEL, B, false);
    } else if (B >= 64 && lw->ffn_gate_shexp.sc == NULL && lw->ffn_up_shexp.sc == NULL) {
        enq_f32_to_f16(e, e->cur, e->x_q8_i8, Q4_D_MODEL, B, false);
        enq_q8_xf16_4w(e, lw->ffn_gate_shexp.w, e->x_q8_i8, e->sh_gate_buf, 512, Q4_D_MODEL, B, true);
        enq_q8_xf16_4w(e, lw->ffn_up_shexp.w,   e->x_q8_i8, e->sh_up_buf,   512, Q4_D_MODEL, B, false);
    } else if (B > 8 && lw->ffn_gate_shexp.sc == NULL && lw->ffn_up_shexp.sc == NULL) {
        enq_quant_q8(e, e->cur, Q4_D_MODEL, B, false);
        enq_q8_wmma_preq(e, lw->ffn_gate_shexp.w, e->sh_gate_buf, 512, Q4_D_MODEL, B, true);
        enq_q8_wmma_preq(e, lw->ffn_up_shexp.w,   e->sh_up_buf,   512, Q4_D_MODEL, B, false);
    } else {
        enq_dense_mat_batch(e, &lw->ffn_gate_shexp, e->cur, e->sh_gate_buf, 512, Q4_D_MODEL, B, (B > 1));
        enq_dense_mat_batch(e, &lw->ffn_up_shexp,   e->cur, e->sh_up_buf,   512, Q4_D_MODEL, B, (B > 1));
    }
    struct { void *l; void *ids; void *w; } ka_rt = { e->router_logits, e->exp_ids, e->exp_w };
    jko_gpu_enqueue_ex(e->gpu, &e->k_moe_route, &ka_rt, sizeof(ka_rt), B * 32, 32, true);
    uint32_t moe_wmma_b = 32;
    const char *env_mwb = getenv("JKO_MOE_WMMA_B");
    if (env_mwb) {
        int v = atoi(env_mwb);
        if (v >= 8 && v <= 32) moe_wmma_b = (uint32_t)v;
    }
    bool use_wmma_moe = (B > moe_wmma_b);
    bool pre_compacted = (use_wmma_moe && lw->ffn_gate_exps.sc != NULL);
    if (pre_compacted) {
        // Exp W1-5: Overlap k_moe_group_compact (1 WG) with k_swiglu_q8 + ffn_down_shexp!
        struct { void *ids; void *ue; void *uc; void *ep; void *nu; uint32_t B; } ka_gc = {
            e->exp_ids, e->moe_uniq_eids, e->moe_uniq_cnts, e->moe_eid_pairs, e->moe_n_uniq, B
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_moe_group_compact, &ka_gc, sizeof(ka_gc), 256, 256, true);
    }
    bool sh_q8_disjoint = (lw->ffn_down_shexp.sc == NULL && (B > 8 || (B >= 2 && e->use_sdot4)));
    if (sh_q8_disjoint) {
        // P7b (v2.8.0): Place shexp Q8 activations inside unused e->sh_mid_buf so k_fwht_q8 overlaps sh_down (-40 barriers/step!)
        int8_t *sh_i8 = (int8_t *)e->sh_mid_buf;
        float  *sh_sc = (B >= 64) ? NULL : (e->sh_mid_buf + (size_t)Q4_DENSE_B * 256u);
        struct { void *g; void *u; void *oi; void *os; } ka_swq = {
            e->sh_gate_buf, e->sh_up_buf, sh_i8, sh_sc
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_swiglu_q8, &ka_swq, sizeof(ka_swq), (B * (512 / 32)) * 32, 32, false);
        if (B > 8) enq_q8_wmma_preq_src(e, lw->ffn_down_shexp.w, sh_i8, sh_sc, e->sh_out_buf, Q4_D_MODEL, 512, B, true);
        else       enq_q8_sdot4_preq_src(e, lw->ffn_down_shexp.w, sh_i8, sh_sc, e->sh_out_buf, Q4_D_MODEL, 512, B, true);
    } else {
        struct { void *g; void *u; void *oi; void *os; } ka_ssw = { e->sh_gate_buf, e->sh_up_buf, e->sh_mid_buf, e->sh_mid_buf };
        jko_gpu_enqueue_ex(e->gpu, &e->k_swiglu_q8, &ka_ssw, sizeof(ka_ssw), (B * (512 / 32)) * 32, 32, false);
        enq_dense_mat_batch(e, &lw->ffn_down_shexp, e->sh_mid_buf, e->sh_out_buf, Q4_D_MODEL, 512, B, true);
    }
    prof_sync(e, &e->prof_moe_route_ns);

    bool use_fused_fwht_q8 = (B > 1 && lw->ffn_gate_exps.sc != NULL && (B > 8 || e->use_sdot4));
    if (!use_fused_fwht_q8) {
        // Pre-su FWHT(cur -> x_rot) for ALL B tokens (overlaps with sh_down since e->cur is read-only!)
        struct { void *in; void *s; void *out; uint32_t dim; uint32_t mode; } ka_f0 = {
            e->cur, lw->ffn_experts_rot_su, e->x_rot, Q4_D_MODEL, 0
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_fwht, &ka_f0, sizeof(ka_f0), (B * (Q4_D_MODEL / 128)) * 32, 32, false);
    }

    if (B > 1 && lw->ffn_gate_exps.sc != NULL) {
        // --- CROSS-BATCH DEDUPLICATED MoE ---
        // B > moe_wmma_b: RDNA 3.5 INT8 WMMA Matrix-Core Grouped MoE (118 TOPS, B <= 1536!)
        // B <= moe_wmma_b: Sparse sudot4 Grouped MoE (loads each active expert ONCE for B <= 32!)
        uint32_t max_u = B * 8;
        if (max_u > 256) max_u = 256;
        uint32_t tot_e = B * 8;

        if (use_wmma_moe) {
            enq_moe_wmma128_core(e, lw, B, max_u, !pre_compacted, false, true, !sh_q8_disjoint);
            goto post_ffn_hc;
        } else {
            struct { void *ids; void *ue; void *tm; void *sm; void *nu; uint32_t B; } ka_grp = {
                e->exp_ids, e->moe_uniq_eids, e->moe_tok_masks, e->moe_slot_map, e->moe_n_uniq, B
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_moe_group, &ka_grp, sizeof(ka_grp), 32, 32, false);

            uint32_t grid_gu = ((max_u * 512 + 3) / 4) * 128;
            // Track B6 + P7b: Fused Pre-su FWHT128 + Per-32 Q8 Quantize (overlaps sh_down + k_moe_group -> -40 barriers/step!)
            struct { void *in; void *s; void *oi; void *os; uint32_t dim; uint32_t m128; } ka_fq = {
                e->cur, lw->ffn_experts_rot_su, e->x_q8_i8, e->x_q8_sc, Q4_D_MODEL, 0
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_fwht_q8, &ka_fq, sizeof(ka_fq), (B * (Q4_D_MODEL / 128)) * 32, 32, !sh_q8_disjoint);
            struct {
                void *wgn; void *wgs; void *wun; void *wus;
                void *ue; void *tm; void *sm; void *nu;
                void *xi; void *xs; void *yg; void *yu;
            } ka_gus = {
                lw->ffn_gate_exps.w, lw->ffn_gate_exps.sc,
                lw->ffn_up_exps.w,   lw->ffn_up_exps.sc,
                e->moe_uniq_eids, e->moe_tok_masks, e->moe_slot_map, e->moe_n_uniq,
                e->x_q8_i8, e->x_q8_sc, e->exp_gate_rot, e->exp_up_rot
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_jko_exps_sdot4_gate_up, &ka_gus, sizeof(ka_gus), grid_gu, 128, true);
            prof_sync(e, &e->prof_moe_exps_ns);
        }

        // Stage 9A/9B: Single-dispatch Fused post-sv FWHT(gate) + post-sv FWHT(up) + SwiGLU + pre-su FWHT(mid) + Q8!
        struct { void *gr; void *ur; void *svg; void *svu; void *sud; void *oi; void *os; uint32_t m128; } ka_fsq = {
            e->exp_gate_rot, e->exp_up_rot,
            lw->ffn_gate_exps_rot_sv, lw->ffn_up_exps_rot_sv, lw->ffn_down_exps_rot_su,
            e->x_q8_i8, e->x_q8_sc, 0u
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_moe_fwht_swiglu_fwht_q8, &ka_fsq, sizeof(ka_fsq), (tot_e * (512 / 128)) * 32, 32, true);
        prof_sync(e, &e->prof_moe_fwht_ns);

        // Track B6: 4-Row-Per-Wave v_dot4_i32_iu8 (sudot4) MoE Down (4x fewer WGs + 4x less x loads!)
        uint32_t grid_dn = ((max_u * (Q4_D_MODEL / 4) + 3) / 4) * 128;
        struct {
            void *wn; void *ws; void *ue; void *tm; void *sm; void *nu;
            void *xi; void *xs; void *y;
        } ka_dns = {
            lw->ffn_down_exps.w, lw->ffn_down_exps.sc,
            e->moe_uniq_eids, e->moe_tok_masks, e->moe_slot_map, e->moe_n_uniq,
            e->x_q8_i8, e->x_q8_sc, e->exp_down_rot
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_jko_exps_sdot4_down, &ka_dns, sizeof(ka_dns), grid_dn, 128, true);
        prof_sync(e, &e->prof_moe_exps_ns);

        // Stage 9A: Linear-FWHT MoE Reduce + Shared Expert (8x fewer FWHTs, -5.12 GB/chunk exp_down!)
        struct { void *exr; void *ew; void *svd; void *sh; void *shg; void *out; uint32_t is_bf16; } ka_rf = {
            e->exp_down_rot, e->exp_w, lw->ffn_down_exps_rot_sv,
            e->sh_out_buf, e->sh_gate_scalar, e->cur_out, 0u
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_moe_red_fwht_sh, &ka_rf, sizeof(ka_rf), B * (Q4_D_MODEL / 128) * 32, 32, true);
        prof_sync(e, &e->prof_shexp_ns);
    } else {
        // M=1 fast path (or non-.jko GGUF fallback)
        for (uint32_t b = 0; b < B; b++) {
            int32_t *ids_b = e->exp_ids + (size_t)b * 8;
            float   *ew_b  = e->exp_w   + (size_t)b * 8;
            float   *xr_b  = e->x_rot   + (size_t)b * Q4_D_MODEL;

            enq_moe_exps_one(e, &lw->ffn_gate_exps, ids_b, xr_b, e->exp_gate_rot, 512, Q4_D_MODEL, 0, true);
            enq_moe_exps_one(e, &lw->ffn_up_exps,   ids_b, xr_b, e->exp_up_rot,   512, Q4_D_MODEL, 0, false);
            prof_sync(e, &e->prof_moe_exps_ns);

            struct { void *in; void *s; void *out; uint32_t dim; uint32_t mode; } ka_fg = {
                e->exp_gate_rot, lw->ffn_gate_exps_rot_sv, e->exp_gate, 512, 1
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_fwht, &ka_fg, sizeof(ka_fg), (8 * (512 / 128)) * 32, 32, true);
            struct { void *in; void *s; void *out; uint32_t dim; uint32_t mode; } ka_fu = {
                e->exp_up_rot, lw->ffn_up_exps_rot_sv, e->exp_up, 512, 1
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_fwht, &ka_fu, sizeof(ka_fu), (8 * (512 / 128)) * 32, 32, false);

            struct { void *g; void *u; void *oi; void *os; } ka_sw = { e->exp_gate, e->exp_up, e->exp_mid, e->exp_mid };
            jko_gpu_enqueue_ex(e->gpu, &e->k_swiglu_q8, &ka_sw, sizeof(ka_sw), (4096 / 32) * 32, 32, true);
            struct { void *in; void *s; void *out; uint32_t dim; uint32_t mode; } ka_fd0 = {
                e->exp_mid, lw->ffn_down_exps_rot_su, e->exp_mid_rot, 512, 0
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_fwht, &ka_fd0, sizeof(ka_fd0), (8 * (512 / 128)) * 32, 32, true);
            prof_sync(e, &e->prof_moe_fwht_ns);

            enq_moe_exps_one(e, &lw->ffn_down_exps, ids_b, e->exp_mid_rot, e->exp_down_rot, Q4_D_MODEL, 512, 512, true);
            prof_sync(e, &e->prof_moe_exps_ns);

            struct { void *exr; void *ew; void *svd; void *sh; void *shg; void *out; uint32_t is_bf16; } ka_rd = {
                e->exp_down_rot, ew_b, lw->ffn_down_exps_rot_sv,
                e->sh_out_buf + (size_t)b * Q4_D_MODEL, e->sh_gate_scalar + (size_t)b,
                e->cur_out + (size_t)b * Q4_D_MODEL, 0u
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_moe_red_fwht_sh, &ka_rd, sizeof(ka_rd), (Q4_D_MODEL / 128) * 32, 32, true);
            prof_sync(e, &e->prof_shexp_ns);
        }
    }

    // 6. Post-FFN HC Combine (deferred & fused into next layer's Pre-Attn HC Mix when defer_post_ffn!)
post_ffn_hc:
    if (!defer_post_ffn) {
        enq_hc_combine_batch(e, e->cur_out, 260, B);
        prof_sync(e, &e->prof_hc_ns);
    }
}

typedef struct {
    jko_engine_t   *e;
    const uint32_t *tokens;
    uint32_t        base_pos;
    uint32_t        b_start;
    uint32_t        b_end;
    float          *dst_res_hc;
    float          *dst_ple_emb;
} q4_ple_job_t;

static void *q4_ple_embed_worker(void *arg) {
    const q4_ple_job_t *j = (const q4_ple_job_t *)arg;
    jko_engine_t *e = j->e;
    for (uint32_t b = j->b_start; b < j->b_end; b++) {
        uint32_t pos = j->base_pos + b;
        uint32_t tok = j->tokens[b];

        float *dst_e = j->dst_res_hc + (size_t)b * Q4_D_MODEL;
        if (e->pending_img_embeds && pos >= e->pending_img_base_pos &&
            pos < e->pending_img_base_pos + e->pending_img_tokens) {
            memcpy(dst_e, e->pending_img_embeds + (size_t)(pos - e->pending_img_base_pos) * Q4_D_MODEL,
                   Q4_D_MODEL * sizeof(float));
        } else {
            dequant_iq4_nl_row(e->tok_embd_mmap + (size_t)tok * (Q4_D_MODEL / 32) * 18, dst_e, Q4_D_MODEL);
        }

        uint32_t hist3[3];
        hist3[2] = tok;
        bool cut = false;
        const uint32_t bs = e->branch_split;
        for (int s = 1; s < 3; s++) {
            uint32_t t_prev = Q4_PLE_EOS_ID;
            if (!cut) {
                if (bs > 0 && b >= bs) {
                    // Track B10: DDTree Branch B 3-gram predecessor chains from anchor (tokens[0]), not Branch A!
                    uint32_t lb = b - bs + 1;
                    if (s < (int)lb) {
                        t_prev = j->tokens[b - (uint32_t)s];
                    } else if (s == (int)lb) {
                        t_prev = j->tokens[0];
                    } else {
                        int hp = (int)j->base_pos - (s - (int)lb);
                        if (hp >= 0) t_prev = e->tok_hist[(uint32_t)hp];
                        else cut = true;
                    }
                    if (!cut && t_prev == Q4_PLE_EOS_ID) cut = true;
                } else if ((int)pos - s >= 0) {
                    uint32_t cand = e->tok_hist[pos - (uint32_t)s];
                    if (cand == Q4_PLE_EOS_ID) cut = true;
                    else t_prev = cand;
                } else {
                    cut = true;
                }
            }
            hist3[2 - s] = cut ? Q4_PLE_EOS_ID : t_prev;
        }
        jko_ple_lookup_iq4_nl_avx512(
            e->ple_table_mmap, e->ple_table_rows, hist3,
            e->gguf.ple_multipliers, e->gguf.ple_head_offsets, e->gguf.ple_head_vocab_sizes,
            e->gguf.ple_ngram_size, e->gguf.ple_heads_per_ngram,
            j->dst_ple_emb + (size_t)b * Q4_D_MODEL);
    }
    return NULL;
}

static void q4_run_ple_embed(
    jko_engine_t *e, const uint32_t *tokens, uint32_t base_pos, uint32_t B,
    float *dst_res_hc, float *dst_ple_emb) {
    if (B >= 16) {
        uint32_t n_thr = (B >= 64) ? 16 : (B / 4);
        if (n_thr > 16) n_thr = 16;
        pthread_t thrs[16];
        q4_ple_job_t jobs[16];
        uint32_t chunk = (B + n_thr - 1) / n_thr;
        uint32_t spawned = 0;
        for (uint32_t t = 0; t < n_thr; t++) {
            uint32_t bs = t * chunk;
            if (bs >= B) break;
            uint32_t be = bs + chunk;
            if (be > B) be = B;
            jobs[t] = (q4_ple_job_t){ e, tokens, base_pos, bs, be, dst_res_hc, dst_ple_emb };
            if (t == 0) continue;
            pthread_create(&thrs[t], NULL, q4_ple_embed_worker, &jobs[t]);
            spawned = t;
        }
        q4_ple_embed_worker(&jobs[0]);
        for (uint32_t t = 1; t <= spawned; t++) pthread_join(thrs[t], NULL);
    } else {
        q4_ple_job_t job0 = { e, tokens, base_pos, 0, B, dst_res_hc, dst_ple_emb };
        q4_ple_embed_worker(&job0);
    }
}

typedef struct {
    jko_engine_t   *e;
    const uint32_t *tokens;
    uint32_t        base_pos;
    uint32_t        B;
    float          *dst_res_hc;
    float          *dst_ple_emb;
} q4_bg_ple_req_t;

static void *q4_bg_ple_launcher(void *arg) {
    const q4_bg_ple_req_t *r = (const q4_bg_ple_req_t *)arg;
    q4_run_ple_embed(r->e, r->tokens, r->base_pos, r->B, r->dst_res_hc, r->dst_ple_emb);
    return NULL;
}

// ---------- Stage 11A: Paged KV Pool Allocator & Multi-Session State Manager ----------

static void kv_pool_release_page(jko_engine_t *e, int32_t pp) {
    q4_kv_pool_t *p = &e->kv_pool;
    if (pp < 0 || (uint32_t)pp >= p->num_pages || p->page_refcnt[pp] == 0) return;
    p->page_refcnt[pp]--;
    if (p->page_refcnt[pp] == 0) {
        p->page_owner[pp] = 0xFFu;
        p->free_stack[p->free_top++] = pp;
    }
}

__attribute__((noinline))
static void kv_session_free_pages(jko_engine_t *e, uint32_t s_idx) {
    q4_session_t *s = &e->sessions[s_idx];
    while (s->n_pages > 0) {
        s->n_pages--;
        kv_pool_release_page(e, s->page_table[s->n_pages]);
        s->page_table[s->n_pages] = -1;
    }
}

__attribute__((noinline))
static void kv_session_truncate_pages(jko_engine_t *e, uint32_t s_idx, uint32_t keep_toks) {
    q4_session_t *s = &e->sessions[s_idx];
    uint32_t need = (keep_toks + Q4_KV_PAGE_SIZE - 1) / Q4_KV_PAGE_SIZE;
    while (s->n_pages > need) {
        s->n_pages--;
        kv_pool_release_page(e, s->page_table[s->n_pages]);
        s->page_table[s->n_pages] = -1;
    }
}

static int32_t kv_pool_alloc_page(jko_engine_t *e, uint32_t s_idx) {
    q4_kv_pool_t *p = &e->kv_pool;
    if (p->free_top == 0) {
        int victim = -1;
        uint64_t best_seq = UINT64_MAX;
        for (uint32_t k = 0; k < e->max_sessions; k++) {
            if (k == s_idx || !e->sessions[k].active || e->sessions[k].n_pages == 0) continue;
            if (e->sessions[k].last_used_seq < best_seq) {
                best_seq = e->sessions[k].last_used_seq;
                victim = (int)k;
            }
        }
        if (victim < 0) return -1;
        kv_session_free_pages(e, (uint32_t)victim);
        e->sessions[victim].pos = 0;
        e->sessions[victim].active = false;
        e->sessions[victim].prefix_cache_valid = false;
        e->sessions[victim].ckpt_valid = false;
        e->sessions[victim].id[0] = '\0';
        if (p->free_top == 0) return -1;
    }
    int32_t pp = p->free_stack[--p->free_top];
    p->page_owner[pp]  = (uint8_t)s_idx;
    p->page_refcnt[pp] = 1;
    return pp;
}

static bool kv_session_ensure_pages(jko_engine_t *e, uint32_t s_idx, uint32_t need_toks) {
    if (need_toks > e->max_ctx) return false;
    q4_session_t *s = &e->sessions[s_idx];
    q4_kv_pool_t *p = &e->kv_pool;
    uint32_t need = (need_toks + Q4_KV_PAGE_SIZE - 1) / Q4_KV_PAGE_SIZE;
    // Track C10: Copy-on-Write split for any shared RO page that will be mutated (start_pos..need_toks-1)
    uint32_t wr_lp0 = s->pos / Q4_KV_PAGE_SIZE;
    uint32_t wr_lp1 = (need > s->n_pages) ? s->n_pages : need;
    const size_t page_b  = (size_t)Q4_KV_PAGE_SIZE * ((p->kv_mode == 2) ? 256ULL : ((p->kv_mode == 1) ? 512ULL : 1024ULL));
    const size_t sc_pg_b = (size_t)Q4_KV_PAGE_SIZE * ((p->kv_mode == 2) ? 16ULL : 2ULL) * sizeof(uint16_t);
    for (uint32_t lp = wr_lp0; lp < wr_lp1; lp++) {
        int32_t old_pp = s->page_table[lp];
        if (old_pp >= 0 && (uint32_t)old_pp < p->num_pages && p->page_refcnt[old_pp] > 1) {
            int32_t new_pp = kv_pool_alloc_page(e, s_idx);
            if (new_pp < 0) return false;
            for (uint32_t il = 0; il < Q4_N_LAYERS; il++) {
                if (!e->layers[il].is_recr) {
                    jko_gpu_copy_d2d(e->gpu,
                        (uint8_t *)p->k_pool[il] + (size_t)new_pp * page_b,
                        (uint8_t *)p->k_pool[il] + (size_t)old_pp * page_b, page_b);
                    jko_gpu_copy_d2d(e->gpu,
                        (uint8_t *)p->v_pool[il] + (size_t)new_pp * page_b,
                        (uint8_t *)p->v_pool[il] + (size_t)old_pp * page_b, page_b);
                    if (p->kv_mode > 0) {
                        jko_gpu_copy_d2d(e->gpu,
                            (uint8_t *)p->k_scale[il] + (size_t)new_pp * sc_pg_b,
                            (uint8_t *)p->k_scale[il] + (size_t)old_pp * sc_pg_b, sc_pg_b);
                        jko_gpu_copy_d2d(e->gpu,
                            (uint8_t *)p->v_scale[il] + (size_t)new_pp * sc_pg_b,
                            (uint8_t *)p->v_scale[il] + (size_t)old_pp * sc_pg_b, sc_pg_b);
                    }
                }
            }
            kv_pool_release_page(e, old_pp);
            s->page_table[lp] = new_pp;
        }
    }
    while (s->n_pages < need) {
        int32_t pp = kv_pool_alloc_page(e, s_idx);
        if (pp < 0) return false;
        s->page_table[s->n_pages++] = pp;
    }
    return true;
}

__attribute__((noinline))
static void engine_bind_session_ptrs(jko_engine_t *e, uint32_t s_idx) {
    q4_session_t *s = &e->sessions[s_idx];
    e->cur_session        = s_idx;
    e->cur_page_table     = s->page_table;
    e->tok_hist           = s->tok_hist;
    e->pos                = s->pos;
    e->gdn_slot           = s->gdn_slot;
    e->ple_slot           = s->ple_slot;
    e->ring_back          = s->ring_back;
    e->prefix_cache_valid = s->prefix_cache_valid;
    e->ckpt_valid         = s->ckpt_valid;
    e->ckpt_pos           = s->ckpt_pos;
    e->ckpt_gdn_vram      = s->ckpt_gdn_vram;
    e->ckpt_ple_conv      = s->ckpt_ple_conv;
    e->ckpt_df_kv_vram    = s->ckpt_df_kv_vram;
    const size_t conv_b = 8192ULL * 3 * sizeof(float);
    const size_t ssm_b  = 32ULL * 128 * 128 * sizeof(uint16_t);
    const size_t slot_b = conv_b + ssm_b;
    for (uint32_t il = 0; il < Q4_N_LAYERS; il++) {
        if (e->layers[il].is_recr && e->gdn_conv_ring_all[il]) {
            uint8_t *base = (uint8_t *)e->gdn_conv_ring_all[il] + (size_t)s_idx * Q4_RING * slot_b;
            for (uint32_t r = 0; r < Q4_RING; r++) {
                e->gdn_conv_ring[il][r] = (float *)(base + (size_t)r * slot_b);
                e->gdn_ssm_ring[il][r]  = (uint16_t *)(base + (size_t)r * slot_b + conv_b);
            }
        }
    }
    if (e->ple_conv_ring_vram) {
        float *pbase = e->ple_conv_ring_vram + (size_t)s_idx * Q4_RING * 9ULL * Q4_HC_DIM;
        for (uint32_t r = 0; r < Q4_RING; r++) e->ple_conv_ring[r] = pbase + (size_t)r * 9ULL * Q4_HC_DIM;
    }
    if (e->dflash && e->max_sessions > 1) jko_dflash2_select_session(e->dflash, s_idx);
}

__attribute__((noinline))
static void engine_save_active_session(jko_engine_t *e) {
    q4_session_t *s = &e->sessions[e->cur_session];
    s->pos                = e->pos;
    s->gdn_slot           = e->gdn_slot;
    s->ple_slot           = e->ple_slot;
    s->ring_back          = e->ring_back;
    s->prefix_cache_valid = e->prefix_cache_valid;
    s->ckpt_valid         = e->ckpt_valid;
    s->ckpt_pos           = e->ckpt_pos;
    if (e->max_sessions <= 1) return;
    // Track C3/C4/C6: GDN, PLE 9-slot rings & DFlash2 KV pools are permanently resident per session -> 0 B copied!
    s->df_ctx_len = e->pos;
}

static void engine_load_active_session(jko_engine_t *e, uint32_t s_idx) {
    engine_bind_session_ptrs(e, s_idx);
}

static void engine_select_session(jko_engine_t *e, const char *session_id) {
    const char *sid = (session_id && session_id[0]) ? session_id : "default";
    // 1. Check if session already exists
    for (uint32_t k = 0; k < e->max_sessions; k++) {
        if (e->sessions[k].active && strcmp(e->sessions[k].id, sid) == 0) {
            if (k != e->cur_session) {
                engine_save_active_session(e);
                engine_load_active_session(e, k);
            }
            e->sessions[k].last_used_seq = ++e->session_seq;
            return;
        }
    }
    // 2. Allocate free slot, or LRU-evict oldest slot
    uint32_t dst = 0;
    bool found_free = false;
    for (uint32_t k = 0; k < e->max_sessions; k++) {
        if (!e->sessions[k].active) { dst = k; found_free = true; break; }
    }
    if (!found_free) {
        uint64_t best_seq = UINT64_MAX;
        for (uint32_t k = 0; k < e->max_sessions; k++) {
            if (e->sessions[k].last_used_seq < best_seq) {
                best_seq = e->sessions[k].last_used_seq;
                dst = k;
            }
        }
    }
    if (dst != e->cur_session && e->sessions[e->cur_session].active) {
        engine_save_active_session(e);
    }
    kv_session_free_pages(e, dst);
    q4_session_t *s = &e->sessions[dst];
    s->active             = true;
    snprintf(s->id, sizeof(s->id), "%s", sid);
    s->last_used_seq      = ++e->session_seq;
    s->pos                = 0;
    s->df_ctx_len         = 0;
    s->prefix_cache_valid = false;
    s->ckpt_valid         = false;
    s->ckpt_pos           = 0;
    engine_bind_session_ptrs(e, dst);
    jko_engine_reset(e);
}

// Exp F2: Lazy Top-64 + Full-Vocab Fallback JSON-Schema PDA Token Selector (<0.15 ms typical on Zen 5!)
// Shared across Qwen4 & Inkling 2 Mini (single compiled copy -> zero binary bloat!)
int jko_js_compile_shared(jko_js_schema_t *sc, const char *json) { return jko_js_schema_compile(sc, json); }
int jko_validate_json_schema(const char *schema_json) {
    if (!schema_json || !schema_json[0]) return -1;
    jko_js_schema_t *sc = malloc(sizeof(*sc));
    if (!sc) return -1;
    int rc = jko_js_schema_compile(sc, schema_json);
    free(sc);
    return rc;
}
void jko_js_reset_shared(jko_js_pda_t *pda, const jko_js_schema_t *sc) { jko_js_pda_reset(pda, sc); }
bool jko_js_feed_shared(jko_js_pda_t *pda, const char *piece, size_t len) { return jko_js_pda_feed(pda, piece, len); }
bool jko_js_can_accept_shared(const jko_js_pda_t *pda, const char *piece, size_t len) { return jko_js_pda_can_accept(pda, piece, len); }

uint32_t jko_js_select_tok_shared(const jko_tokenizer_t *tok, const jko_js_pda_t *pda, const float *logits, uint32_t V) {
    uint32_t eos_id = jko_tok_eos(tok);
    if (pda->done) return eos_id;

    enum { TOPN = 64 };
    float    top_v[TOPN];
    uint32_t top_i[TOPN];
    for (int k = 0; k < TOPN; k++) { top_v[k] = -1e30f; top_i[k] = 0; }
    float min_v = -1e30f;
    int   min_k = 0;
    for (uint32_t t = 0; t < V; t++) {
        float v = logits[t];
        if (v > min_v) {
            top_v[min_k] = v;
            top_i[min_k] = t;
            min_v = top_v[0];
            min_k = 0;
            for (int k = 1; k < TOPN; k++) {
                if (top_v[k] < min_v) { min_v = top_v[k]; min_k = k; }
            }
        }
    }
    for (int i = 0; i < TOPN - 1; i++) {
        for (int j = i + 1; j < TOPN; j++) {
            if (top_v[j] > top_v[i]) {
                float tv = top_v[i]; top_v[i] = top_v[j]; top_v[j] = tv;
                uint32_t ti = top_i[i]; top_i[i] = top_i[j]; top_i[j] = ti;
            }
        }
    }
    char buf[256];
    uint32_t im_end = jko_tok_im_end(tok);
    for (int k = 0; k < TOPN; k++) {
        uint32_t tk = top_i[k];
        if (tk == eos_id || tk == im_end) continue;
        jko_tokenizer_decode(tok, tk, buf, sizeof(buf));
        size_t blen = strlen(buf);
        if (blen > 0 && jko_js_pda_can_accept(pda, buf, blen)) return tk;
    }
    uint32_t best_t = eos_id;
    float    best_v = -1e30f;
    for (uint32_t tk = 0; tk < V; tk++) {
        float v = logits[tk];
        if (v <= best_v || tk == eos_id || tk == im_end) continue;
        jko_tokenizer_decode(tok, tk, buf, sizeof(buf));
        size_t blen = strlen(buf);
        if (blen > 0 && jko_js_pda_can_accept(pda, buf, blen)) {
            best_v = v;
            best_t = tk;
        }
    }
    return best_t;
}

static inline uint32_t jko_select_schema_tok(jko_engine_t *e, const float *logits, uint32_t V) {
    return jko_js_select_tok_shared(e->tok, &e->js_pda, logits, V);
}

static void q4_forward_batch(
    jko_engine_t   *e,
    const uint32_t *tokens,
    uint32_t        B,
    bool            compute_logits,
    bool            capture_taps,
    bool            auto_commit,
    uint32_t       *out_preds,
    uint64_t       *out_gpu_ns) {

    const uint32_t base_pos = e->pos;
    const bool inplace_ring = (auto_commit && B >= 9);

    // Ensure physical KV pages are allocated for [base_pos .. base_pos + B - 1]
    if (!e->cb_active && !kv_session_ensure_pages(e, e->cur_session, base_pos + B)) {
        fprintf(stderr, "[jaikooo/kv] Paged KV pool exhausted at pos=%u+%u (max_ctx=%u)\n", base_pos, B, e->max_ctx);
        if (out_preds) memset(out_preds, 0, (size_t)B * sizeof(uint32_t));
        return;
    }

    // 1. Zen 5: Populate tok_hist, then embed + 3-gram PLE lookup (unless already async-prefetched by Track A3!)
    if (!e->skip_ple_embed) {
        uint32_t hist_lim = (e->branch_split > 0) ? e->branch_split : B;
        for (uint32_t b = 0; b < hist_lim; b++) {
            uint32_t pos = base_pos + b;
            if (pos < e->max_ctx) e->tok_hist[pos] = tokens[b];
        }
        q4_run_ple_embed(e, tokens, base_pos, B, e->res_hc_uma, e->ple_emb);
    }
    e->skip_ple_embed = false;

    if (B > 8) {
        jko_gpu_copy_h2d(e->gpu, e->ple_emb_vram, e->ple_emb, (size_t)B * Q4_D_MODEL * sizeof(float));
    }
    // Always invalidate GL2 on first packet of forward pass (CPU just wrote page_table / res_hc_uma / ple_emb / cb_meta!)
    jko_gpu_invalidate_gl2(e->gpu);
    // Broadcast 1x tok_embd [B, 2048] from UMA -> 4x VRAM res_hc [B, 4, 2048] directly on GPU (-192 MiB UMA + 0 H2D!)
    {
        struct { void *r; void *c; void *li; uint32_t dn; } ka_bc = { e->res_hc, e->res_hc_uma, NULL, 0u };
        jko_gpu_enqueue_ex(e->gpu, &e->k_hc_comb_batch, &ka_bc, sizeof(ka_bc), B * Q4_D_MODEL, 256, true);
    }

    // 2. Layer 0 + blk.1 PLE 100%-GPU (Track A1 + Wave Q6a/b: VRAM ple_emb + MALL-hot sub-sliced PLE!)
    uint64_t ns1 = 0;
    enq_layer_batch(e, 0, base_pos, B, capture_taps, inplace_ring, false, false);
    if (B > Q4_DENSE_B && inplace_ring && !e->cb_active) {
        for (uint32_t off = 0; off < B; off += Q4_DENSE_B) {
            uint32_t sb = (B - off > Q4_DENSE_B) ? Q4_DENSE_B : (B - off);
            struct { void *w; void *x; void *y; uint32_t N; uint32_t K; uint32_t M; } ka_pk = {
                e->layers[1].ple_key, e->ple_emb_vram + (size_t)off * Q4_D_MODEL, e->ple_key, Q4_HC_DIM, Q4_D_MODEL, sb
            };
            uint32_t n_wg_k = ((Q4_HC_DIM + 63) / 64) * ((sb + 63) / 64);
            jko_gpu_enqueue_ex(e->gpu, &e->k_bf16_wmma, &ka_pk, sizeof(ka_pk), n_wg_k * 128, 128, true);
            struct { void *w; void *x; void *y; uint32_t N; uint32_t K; uint32_t M; } ka_pv = {
                e->layers[1].ple_value, e->ple_emb_vram + (size_t)off * Q4_D_MODEL, e->ple_val, Q4_D_MODEL, Q4_D_MODEL, sb
            };
            uint32_t n_wg_v = ((Q4_D_MODEL + 63) / 64) * ((sb + 63) / 64);
            jko_gpu_enqueue_ex(e->gpu, &e->k_bf16_wmma, &ka_pv, sizeof(ka_pv), n_wg_v * 128, 128, false);
            struct { void *r; void *pk; void *pv; void *nk; void *nq; void *nc; void *ng; float eps; } ka_pg = {
                e->res_hc + (size_t)off * Q4_HC_DIM, e->ple_key, e->ple_val,
                e->layers[1].ple_norm_key, e->layers[1].ple_norm_query, e->layers[1].ple_norm_conv,
                e->xn, Q4_RMS_EPS
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_ple_gate, &ka_pg, sizeof(ka_pg), sb * 4 * 128, 128, true);
            uint32_t n_pblk = (sb + 15) / 16;
            struct { void *ng; void *hi; void *w; void *r; uint32_t B; } ka_pc = {
                e->xn, e->ple_conv_ring[e->ple_slot], e->layers[1].ple_conv1d, e->res_hc + (size_t)off * Q4_HC_DIM, sb
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_ple_conv_par, &ka_pc, sizeof(ka_pc), n_pblk * 32 * 256, 256, true);
            struct { void *ng; void *hi; uint32_t B; } ka_ps = {
                e->xn, e->ple_conv_ring[e->ple_slot], sb
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_ple_conv_save, &ka_ps, sizeof(ka_ps), 8192, 256, true);
        }
    } else {
    if (B > 8) {
        struct { void *w; void *x; void *y; uint32_t N; uint32_t K; uint32_t M; } ka_pk = {
            e->layers[1].ple_key, e->ple_emb_vram, e->ple_key, Q4_HC_DIM, Q4_D_MODEL, B
        };
        uint32_t n_wg_k = ((Q4_HC_DIM + 63) / 64) * ((B + 63) / 64);
        jko_gpu_enqueue_ex(e->gpu, &e->k_bf16_wmma, &ka_pk, sizeof(ka_pk), n_wg_k * 128, 128, true);
        struct { void *w; void *x; void *y; uint32_t N; uint32_t K; uint32_t M; } ka_pv = {
            e->layers[1].ple_value, e->ple_emb_vram, e->ple_val, Q4_D_MODEL, Q4_D_MODEL, B
        };
        uint32_t n_wg_v = ((Q4_D_MODEL + 63) / 64) * ((B + 63) / 64);
        jko_gpu_enqueue_ex(e->gpu, &e->k_bf16_wmma, &ka_pv, sizeof(ka_pv), n_wg_v * 128, 128, false);
    } else {
        struct { void *w; void *x; void *y; uint32_t N; uint32_t K; uint32_t B; } ka_pk = {
            e->layers[1].ple_key, e->ple_emb, e->ple_key, Q4_HC_DIM, Q4_D_MODEL, B
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_bf16_batch, &ka_pk, sizeof(ka_pk), ((Q4_HC_DIM + 3) / 4) * 128, 128, true);
        struct { void *w; void *x; void *y; uint32_t N; uint32_t K; uint32_t B; } ka_pv = {
            e->layers[1].ple_value, e->ple_emb, e->ple_val, Q4_D_MODEL, Q4_D_MODEL, B
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_bf16_batch, &ka_pv, sizeof(ka_pv), ((Q4_D_MODEL + 3) / 4) * 128, 128, false);
    }
    // 100%-GPU blk.1 PLE Gate+Norm (writes norm_g into free e->xn VRAM!) + Dilated-3 Conv1D!
    struct { void *r; void *pk; void *pv; void *nk; void *nq; void *nc; void *ng; float eps; } ka_pg = {
        e->res_hc, e->ple_key, e->ple_val,
        e->layers[1].ple_norm_key, e->layers[1].ple_norm_query, e->layers[1].ple_norm_conv,
        e->xn, Q4_RMS_EPS
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_ple_gate, &ka_pg, sizeof(ka_pg), B * 4 * 128, 128, true);
    if (inplace_ring) {
        uint32_t n_pblk = (B + 15) / 16;
        struct { void *ng; void *hi; void *w; void *r; uint32_t B; } ka_pc = {
            e->xn, e->ple_conv_ring[e->ple_slot], e->layers[1].ple_conv1d, e->res_hc, B
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_ple_conv_par, &ka_pc, sizeof(ka_pc), n_pblk * 32 * 256, 256, true);
        struct { void *ng; void *hi; uint32_t B; } ka_ps = {
            e->xn, e->ple_conv_ring[e->ple_slot], B
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_ple_conv_save, &ka_ps, sizeof(ka_ps), 8192, 256, true);
    } else {
        struct { void *ng; void *rb; void *w; void *r; void *cm; uint32_t si; uint32_t B; uint32_t bs; } ka_pr = {
            e->xn, e->cb_active ? (void *)e->ple_conv_ring_vram : (void *)e->ple_conv_ring[0],
            e->layers[1].ple_conv1d, e->res_hc, e->cb_active ? (void *)e->cb_meta : NULL,
            e->ple_slot, B, e->branch_split
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_ple_conv_ring, &ka_pr, sizeof(ka_pr), (e->cb_active ? e->cb_S : 1u) * 8192, 256, true);
    }
    }

    // 3. Enqueue ALL REMAINING 39 LAYERS + Batched LM Head + GPU Argmax in ONE UNINTERRUPTED AQL CHAIN!
    // Track A6b + Exp M2: Switch res_hc to BF16 for Layers 1..39 during prefill (B>=16, auto_commit or cb_prefill!)
    const bool bf16_pre = (B >= 16 && (auto_commit || e->cb_prefill) && getenv("JKO_NO_EXP_A6B") == NULL);
    if (bf16_pre) {
        uint32_t n_v4 = (B * Q4_HC_DIM) / 4;
        struct { void *s; void *d; uint32_t n; } ka_bf = { e->res_hc, e->res_hc_bf16, n_v4 };
        jko_gpu_enqueue_ex(e->gpu, &e->k_res_f32_to_bf16, &ka_bf, sizeof(ka_bf), ((n_v4 + 255) / 256) * 256, 256, true);
    }
    e->use_bf16_res = bf16_pre;
    const bool last_only_logits = (compute_logits && auto_commit && !e->cb_prefill && B > 1);
    // Fuse Post-FFN HC Combine of layer il with Pre-Attn HC Mix of layer il+1 for all il=1..38!
    // On il=39 when bf16_pre: skip full-batch post-FFN combine (only finishing token(s) needed if compute_logits!).
    for (uint32_t il = 1; il < Q4_N_LAYERS; il++) {
        bool defer_last = (il + 1 < Q4_N_LAYERS) || bf16_pre;
        enq_layer_batch(e, il, base_pos, B, capture_taps, inplace_ring, (il > 1), defer_last);
    }
    e->use_bf16_res = false;
    if (bf16_pre && compute_logits) {
        if (e->cb_prefill && e->cb_n_out > 0) {
            for (uint32_t k = 0; k < e->cb_n_out; k++) {
                uint32_t ti = e->cb_out_idx[k];
                struct { void *rb; void *cl; void *il; void *ro; } ka_c1 = {
                    e->res_hc_bf16 + (size_t)ti * Q4_HC_DIM,
                    e->cur_out     + (size_t)ti * Q4_D_MODEL,
                    e->lo_inj      + (size_t)ti * 260 + 256,
                    e->res_hc      + (size_t)k  * Q4_HC_DIM
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_hc_comb_bf16_one, &ka_c1, sizeof(ka_c1), Q4_D_MODEL, 256, (k == 0));
            }
        } else {
            struct { void *rb; void *cl; void *il; void *ro; } ka_c1 = {
                e->res_hc_bf16 + (size_t)(B - 1) * Q4_HC_DIM,
                e->cur_out     + (size_t)(B - 1) * Q4_D_MODEL,
                e->lo_inj      + (size_t)(B - 1) * 260 + 256,
                e->res_hc      + (size_t)(B - 1) * Q4_HC_DIM
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_hc_comb_bf16_one, &ka_c1, sizeof(ka_c1), Q4_D_MODEL, 256, true);
        }
    }

    const uint32_t lm_B = (e->cb_prefill && e->cb_n_out > 0) ? e->cb_n_out : B;
    if (compute_logits) {
        if (last_only_logits) {
            // Prefill final chunk: only compute output HC + 248K LM Head + Argmax for the LAST token (b = B - 1)!
            float *res_last = e->res_hc + (size_t)(B - 1) * Q4_HC_DIM;
            struct { void *x; void *w; void *o; void *oi; void *os; float eps; } ka_n = { res_last, e->output_hc_norm, e->xn, NULL, NULL, Q4_RMS_EPS };
            jko_gpu_enqueue_ex(e->gpu, &e->k_hc_norm_q8, &ka_n, sizeof(ka_n), 4 * 128, 128, true);
            enq_dense_mat_batch_ex(e, &e->output_hc_down, e->xn, e->lo_inj, Q4_HC_LR, Q4_HC_DIM, 1, true, true);
            struct { void *p; void *oi; void *os; uint32_t dn; uint32_t has_inj; } ka_l = { e->lo_inj, NULL, NULL, Q4_HC_LR, 0 };
            jko_gpu_enqueue_ex(e->gpu, &e->k_hc_lo_q8_batch, &ka_l, sizeof(ka_l), 256, 256, true);
            struct { void *w; void *lo; void *xn; void *m; } ka_um = { e->output_hc_up.w, e->lo_inj, e->xn, e->cur };
            jko_gpu_enqueue_ex(e->gpu, &e->k_q8_hc_up_mix, &ka_um, sizeof(ka_um), (Q4_D_MODEL / 4) * 128, 128, true);
            enq_gemv_ex(e->gpu, &e->k_q6k, e->output_weight, e->cur, e->logits, Q4_VOCAB, Q4_D_MODEL, true);
            struct { void *l; void *pv; void *pi; uint32_t V; } ka_a1 = { e->logits, e->am_part_vals, e->am_part_idxs, Q4_VOCAB };
            jko_gpu_enqueue_ex(e->gpu, &e->k_argmax1, &ka_a1, sizeof(ka_a1), 1 * 256 * 256, 256, true);
            struct { void *pv; void *pi; void *oi; } ka_a2 = { e->am_part_vals, e->am_part_idxs, e->am_out_ids };
            jko_gpu_enqueue_ex(e->gpu, &e->k_argmax2, &ka_a2, sizeof(ka_a2), 1 * 256, 256, true);
        } else {
            enq_hc_mix_batch(e, e->output_hc_norm, &e->output_hc_down, &e->output_hc_up, Q4_HC_LR, 0, lm_B);
            prof_sync(e, &e->prof_hc_ns);
            if (lm_B == 1) {
                enq_gemv_ex(e->gpu, &e->k_q6k, e->output_weight, e->cur, e->logits, Q4_VOCAB, Q4_D_MODEL, true);
            } else {
                // Stage 9B-1 + Fix 6b: Coalesced v_dot4_i32_iu8 (sudot4) Q6_K LM Head for B=2..64 (chunks of <=16 -> 2x less DRAM!)
                enq_quant_q8(e, e->cur, Q4_D_MODEL, lm_B, true);
                for (uint32_t c = 0; c < lm_B; c += 16) {
                    uint32_t cb = (lm_B - c > 16) ? 16 : (lm_B - c);
                    struct { void *w; void *xi; void *xs; void *y; uint32_t N; uint32_t K; uint32_t B; } ka = {
                        e->output_weight,
                        e->x_q8_i8 + (size_t)c * Q4_D_MODEL,
                        e->x_q8_sc + (size_t)c * (Q4_D_MODEL / 32),
                        e->logits  + (size_t)c * Q4_VOCAB,
                        Q4_VOCAB, Q4_D_MODEL, cb
                    };
                    jko_gpu_enqueue_ex(e->gpu, &e->k_q6k_sdot4_batch, &ka, sizeof(ka), ((Q4_VOCAB + 3) / 4) * 128, 128, (c == 0));
                }
            }
            struct { void *l; void *pv; void *pi; uint32_t V; } ka_a1 = { e->logits, e->am_part_vals, e->am_part_idxs, Q4_VOCAB };
            jko_gpu_enqueue_ex(e->gpu, &e->k_argmax1, &ka_a1, sizeof(ka_a1), lm_B * 256 * 256, 256, true);
            struct { void *pv; void *pi; void *oi; } ka_a2 = { e->am_part_vals, e->am_part_idxs, e->am_out_ids };
            jko_gpu_enqueue_ex(e->gpu, &e->k_argmax2, &ka_a2, sizeof(ka_a2), lm_B * 256, 256, true);
            prof_sync(e, &e->prof_lmhead_ns);
        }
    }

    jko_gpu_flush_sync(e->gpu, &ns1);
    if (out_gpu_ns) *out_gpu_ns = ns1;

    if (auto_commit) {
        e->pos += B;
        if (!inplace_ring) {
            uint32_t adv = (B > 8u) ? 8u : B;
            e->gdn_slot = (e->gdn_slot + adv) % Q4_RING;
            e->ple_slot = (e->ple_slot + adv) % Q4_RING;
            if (B <= 8u) {
                uint32_t nb = e->ring_back + B;
                e->ring_back = (nb < Q4_RING - 1u) ? nb : (Q4_RING - 1u);
            } else {
                e->ring_back = 0;
            }
        } else {
            e->ring_back = 0;
        }
    }

    if (compute_logits && out_preds) {
        if ((e->js_active || e->stochastic_active) && (B == 1 || last_only_logits)) {
            if (!e->host_logits) e->host_logits = jko_gpu_alloc_uma(e->gpu, (size_t)Q4_VOCAB * sizeof(float));
            if (e->host_logits) {
                jko_gpu_copy_d2h(e->gpu, e->host_logits, e->logits, (size_t)Q4_VOCAB * sizeof(float));
                uint32_t tok;
                if (e->js_active) {
                    tok = jko_select_schema_tok(e, e->host_logits, Q4_VOCAB);
                } else {
                    uint32_t rec_n = e->pos < 64 ? e->pos : 64;
                    const uint32_t *rec = (rec_n > 0) ? (e->tok_hist + e->pos - rec_n) : NULL;
                    tok = jko_sample_logits(e->host_logits, Q4_VOCAB, rec, rec_n, &e->sample_cfg, &e->rng_state);
                }
                if (last_only_logits) out_preds[B - 1] = tok;
                else out_preds[0] = tok;
            } else {
                uint32_t fb = e->js_active ? jko_tok_eos(e->tok) : e->am_out_ids[0];
                if (last_only_logits) out_preds[B - 1] = fb;
                else out_preds[0] = fb;
            }
        } else if (last_only_logits) out_preds[B - 1] = e->am_out_ids[0];
        else for (uint32_t b = 0; b < lm_B; b++) out_preds[b] = e->am_out_ids[b];
    }
}

bool jko_engine_is_inkling2(const jko_engine_t *eng) {
    return eng != NULL && eng->arch_kind == JKO_ARCH_INKLING2;
}

const jko_tokenizer_t *jko_engine_get_tokenizer(const jko_engine_t *e) {
    if (!e) return NULL;
    if (jko_engine_is_inkling2(e)) return jko_ink_get_tokenizer(e);
    return e->tok;
}

uint32_t jko_engine_max_ctx(const jko_engine_t *e) {
    if (!e) return 0;
    if (jko_engine_is_inkling2(e)) return jko_ink_max_ctx(e);
    return e->max_ctx;
}

void jko_engine_set_sample_params(jko_engine_t *e, const jko_sample_params_t *sp) {
    if (!e) return;
    if (jko_engine_is_inkling2(e)) { jko_ink_set_sample_params(e, sp); return; }
    pthread_mutex_lock(&e->mu);
    if (sp) e->sample_cfg = *sp;
    else    memset(&e->sample_cfg, 0, sizeof(e->sample_cfg));
    pthread_mutex_unlock(&e->mu);
}

int jko_engine_set_json_schema(jko_engine_t *e, const char *schema_json) {
    if (!e) return -1;
    if (jko_engine_is_inkling2(e)) return jko_ink_set_json_schema(e, schema_json);
    pthread_mutex_lock(&e->mu);
    int rc = 0;
    if (!schema_json || !schema_json[0]) {
        e->js_active = false;
    } else if (jko_js_schema_compile(&e->js_schema, schema_json) == 0) {
        jko_js_pda_reset(&e->js_pda, &e->js_schema);
        e->js_active = true;
    } else {
        e->js_active = false;
        rc = -1;
    }
    pthread_mutex_unlock(&e->mu);
    return rc;
}

uint32_t jko_sample_logits(float *logits, uint32_t vocab, const uint32_t *recent, uint32_t n_recent,
                           const jko_sample_params_t *sp, uint64_t *rng_state) {
    if (!logits || vocab == 0) return 0;
    float temp = (sp && sp->temperature > 0.0f) ? sp->temperature : 0.0f;
    float rpen = (sp && sp->repeat_penalty > 1.001f) ? sp->repeat_penalty : 1.0f;
    if (rpen > 1.001f && recent && n_recent > 0) {
        uint32_t seen[64];
        uint32_t n_seen = 0;
        for (uint32_t i = 0; i < n_recent && n_seen < 64; i++) {
            uint32_t t = recent[i];
            if (t >= vocab) continue;
            bool dup = false;
            for (uint32_t j = 0; j < n_seen; j++) if (seen[j] == t) { dup = true; break; }
            if (dup) continue;
            seen[n_seen++] = t;
            logits[t] = (logits[t] > 0.0f) ? (logits[t] / rpen) : (logits[t] * rpen);
        }
    }
    if (temp <= 1e-5f) {
        uint32_t best = 0;
        float bv = logits[0];
        for (uint32_t i = 1; i < vocab; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
        return best;
    }
    int K = (sp && sp->top_k > 0) ? sp->top_k : 40;
    if (K > 64) K = 64;
    if ((uint32_t)K > vocab) K = (int)vocab;
    float    kv[64];
    uint32_t ki[64];
    int n_k = 0;
    float min_v = -1e38f;
    int   min_j = 0;
    for (uint32_t i = 0; i < vocab; i++) {
        float v = logits[i];
        if (n_k < K) {
            kv[n_k] = v; ki[n_k] = i;
            if (n_k == 0 || v < min_v) { min_v = v; min_j = n_k; }
            n_k++;
        } else if (v > min_v) {
            kv[min_j] = v; ki[min_j] = i;
            min_v = kv[0]; min_j = 0;
            for (int j = 1; j < K; j++) if (kv[j] < min_v) { min_v = kv[j]; min_j = j; }
        }
    }
    // Insertion sort top-K descending
    for (int i = 1; i < n_k; i++) {
        float tv = kv[i]; uint32_t ti = ki[i];
        int j = i - 1;
        while (j >= 0 && kv[j] < tv) { kv[j + 1] = kv[j]; ki[j + 1] = ki[j]; j--; }
        kv[j + 1] = tv; ki[j + 1] = ti;
    }
    float max_l = kv[0], inv_t = 1.0f / temp, sum = 0.0f;
    for (int i = 0; i < n_k; i++) { kv[i] = expf((kv[i] - max_l) * inv_t); sum += kv[i]; }
    if (sum <= 0.0f) return ki[0];
    for (int i = 0; i < n_k; i++) kv[i] /= sum;
    float min_p = (sp && sp->min_p > 0.0f && sp->min_p < 1.0f) ? sp->min_p : 0.0f;
    float top_p = (sp && sp->top_p > 0.0f && sp->top_p < 1.0f) ? sp->top_p : 1.0f;
    float p_cut = min_p * kv[0];
    float cum = 0.0f;
    int keep = 0;
    for (int i = 0; i < n_k; i++) {
        if (i > 0 && kv[i] < p_cut) break;
        cum += kv[i];
        keep = i + 1;
        if (cum >= top_p) break;
    }
    uint64_t x = (rng_state && *rng_state) ? *rng_state : 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    if (rng_state) *rng_state = x;
    double u = (double)((x * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
    double target = u * (double)cum, acc = 0.0;
    for (int i = 0; i < keep; i++) {
        acc += (double)kv[i];
        if (acc >= target) return ki[i];
    }
    return ki[keep - 1];
}

// ---------- Public Reusable Engine API ----------

void jko_engine_reset(jko_engine_t *e) {
    if (!e) return;
    if (jko_engine_is_inkling2(e)) { jko_ink_reset(e); return; }
    kv_session_free_pages(e, e->cur_session);
    q4_session_t *s = &e->sessions[e->cur_session];
    e->pos = s->pos = e->gdn_slot = s->gdn_slot = e->ple_slot = s->ple_slot = e->ring_back = s->ring_back = e->ckpt_pos = s->ckpt_pos = 0;
    e->prefix_cache_valid = s->prefix_cache_valid = e->ckpt_valid = s->ckpt_valid = false;
    // Zero ONLY slot 0 of GDN conv+ssm rings in VRAM (~33 MB BF16 via SDMA -> ~1.5 ms!)
    const size_t conv_b = 8192ULL * 3 * sizeof(float);
    const size_t ssm_b  = 32ULL * 128 * 128 * sizeof(uint16_t);
    for (uint32_t il = 0; il < Q4_N_LAYERS; il++) {
        if (e->layers[il].is_recr) {
            jko_gpu_copy_h2d(e->gpu, e->gdn_conv_ring[il][0], e->zero_stg_1mb, conv_b);
            jko_gpu_copy_h2d(e->gpu, e->gdn_ssm_ring[il][0],  e->zero_stg_1mb, ssm_b);
        }
    }
    jko_gpu_copy_h2d(e->gpu, e->ple_conv_ring[0], e->zero_stg_1mb, 9ULL * Q4_HC_DIM * sizeof(float));
    if (e->dflash) jko_dflash2_reset(e->dflash);
}

void jko_engine_reset_session(jko_engine_t *e, const char *session_id) {
    if (!e) return;
    if (jko_engine_is_inkling2(e)) { jko_ink_reset_session(e, session_id); return; }
    if (e->cb_started) jko_cb_gate_sync_enter(&e->cb_gate);
    pthread_mutex_lock(&e->mu);
    if (!session_id || !session_id[0] || strcmp(session_id, "*") == 0) {
        for (uint32_t k = 0; k < e->max_sessions; k++) {
            kv_session_free_pages(e, k);
            e->sessions[k].active = false;
            e->sessions[k].pos = 0;
            e->sessions[k].prefix_cache_valid = false;
            e->sessions[k].ckpt_valid = false;
            e->sessions[k].id[0] = '\0';
        }
        e->sessions[0].active = true;
        snprintf(e->sessions[0].id, sizeof(e->sessions[0].id), "default");
        e->sessions[0].last_used_seq = ++e->session_seq;
        engine_bind_session_ptrs(e, 0);
        jko_engine_reset(e);
    } else {
        for (uint32_t k = 0; k < e->max_sessions; k++) {
            if (e->sessions[k].active && strcmp(e->sessions[k].id, session_id) == 0) {
                kv_session_free_pages(e, k);
                e->sessions[k].pos = 0;
                e->sessions[k].prefix_cache_valid = false;
                e->sessions[k].ckpt_valid = false;
                if (k == e->cur_session) jko_engine_reset(e);
                else { e->sessions[k].active = false; e->sessions[k].id[0] = '\0'; }
                break;
            }
        }
    }
    uint32_t used_pages = e->kv_pool.num_pages - e->kv_pool.free_top;
    pthread_mutex_lock(&e->stats_mu);
    e->last_stats.kv_pages_used = used_pages;
    pthread_mutex_unlock(&e->stats_mu);
    pthread_mutex_unlock(&e->mu);
    if (e->cb_started) jko_cb_gate_sync_exit(&e->cb_gate);
}

int jko_engine_sessions_json(jko_engine_t *e, char *out, size_t out_sz) {
    if (!e || !out || out_sz < 64) return 0;
    if (jko_engine_is_inkling2(e)) return jko_ink_sessions_json(e, out, out_sz);
    pthread_mutex_lock(&e->mu);
    e->sessions[e->cur_session].pos = e->pos;
    uint32_t used = e->kv_pool.num_pages - e->kv_pool.free_top;
    int n = snprintf(out, out_sz,
                     "{\"max_sessions\":%u,\"max_ctx\":%u,\"page_size\":%u,"
                     "\"total_pages\":%u,\"used_pages\":%u,\"free_pages\":%u,\"sessions\":[",
                     e->max_sessions, e->max_ctx, Q4_KV_PAGE_SIZE,
                     e->kv_pool.num_pages, used, e->kv_pool.free_top);
    bool first = true;
    for (uint32_t k = 0; k < e->max_sessions && (size_t)n + 160 < out_sz; k++) {
        if (!e->sessions[k].active) continue;
        n += snprintf(out + n, out_sz - (size_t)n,
                      "%s{\"slot\":%u,\"id\":\"%s\",\"pos\":%u,\"pages\":%u,\"active_gpu\":%s,\"last_used_seq\":%llu}",
                      first ? "" : ",", k, e->sessions[k].id, e->sessions[k].pos, e->sessions[k].n_pages,
                      (k == e->cur_session) ? "true" : "false",
                      (unsigned long long)e->sessions[k].last_used_seq);
        first = false;
    }
    n += snprintf(out + n, out_sz - (size_t)n, "]}");
    pthread_mutex_unlock(&e->mu);
    return n;
}

static void *ple_prewarm_worker(void *arg) {
    jko_engine_t *e = (jko_engine_t *)arg;
    uint64_t t0 = jko_now_ns();
    // Auto Full-RAM PLE Pre-Warm + mlock when ample host RAM is available (>= need + 16 GiB);
    // falls back to 128 MiB Smart-Warm on low-RAM hosts or when JKO_PLE_LOW_RAM=1.
    size_t need = e->tok_embd_bytes + e->ple_table_bytes;
    size_t avail = (size_t)sysconf(_SC_AVPHYS_PAGES) * 4096ULL;
    bool full_warm = (getenv("JKO_PLE_PREWARM_FULL") != NULL) ||
                     (getenv("JKO_PLE_LOW_RAM") == NULL && avail > need + (16ULL << 30));
    bool do_mlock  = full_warm && (getenv("JKO_PLE_NO_MLOCK") == NULL);

    volatile uint64_t sink = 0;
    const size_t CHUNK = 16ULL << 20;
    size_t tot = 0;
    bool locked = true;
    const uint8_t *ptrs[2] = { e->tok_embd_mmap, e->ple_table_mmap };
    size_t fulls[2] = { e->tok_embd_bytes, e->ple_table_bytes };
    for (int m = 0; m < 2; m++) {
        size_t cap = full_warm ? fulls[m] : (64ULL << 20);
        if (cap > fulls[m]) cap = fulls[m];
        if (!ptrs[m] || !cap) continue;
        tot += cap;
        uintptr_t base = (uintptr_t)ptrs[m] & ~(uintptr_t)4095ULL;
        size_t pad = (uintptr_t)ptrs[m] - base;
        (void)madvise((void *)base, cap + pad, full_warm ? MADV_WILLNEED : MADV_SEQUENTIAL);
        for (size_t off = 0; off < cap; off += CHUNK) {
            if (atomic_load(&e->ple_warm_stop)) return NULL;
            size_t n = (cap - off > CHUNK) ? CHUNK : (cap - off);
            uint64_t acc = 0;
            for (size_t j = 0; j < n; j += 4096) acc += ptrs[m][off + j];
            sink += acc;
        }
        if (do_mlock) {
            if (mlock((const void *)base, fulls[m] + pad) != 0) locked = false;
        } else {
            (void)madvise((void *)base, fulls[m] + pad, MADV_RANDOM);
        }
    }
    (void)sink;
    fprintf(stderr, "[jaikooo] PLE %s: %.0f MiB in %.2fs%s\n",
            full_warm ? "RAM-Warm" : "Smart-Warm", (double)tot / 1048576.0,
            (double)(jko_now_ns() - t0) / 1e9, (do_mlock && locked) ? " (mlock)" : "");
    return NULL;
}

jko_engine_t *jko_engine_open(
    const char *model_path,
    const char *draft_gguf_path,
    const void *gemv_hsaco, size_t gemv_hsaco_sz,
    const void *ops_hsaco,  size_t ops_hsaco_sz) {
    return jko_engine_open_ex(model_path, draft_gguf_path, gemv_hsaco, gemv_hsaco_sz, ops_hsaco, ops_hsaco_sz, 0, 1);
}

static void *cbatch_worker(void *arg);

__attribute__((noinline))
static void *jko_ptr_blk(jko_engine_t *e, uint32_t il, const char *suf) {
    char tn[128];
    snprintf(tn, sizeof(tn), "blk.%u.%s", il, suf);
    return e->weight_arena + jko_file_find(&e->jko_file, tn)->data_off;
}

__attribute__((noinline))
static void jko_mat_blk(jko_engine_t *e, q4_mat_t *dst, uint32_t il, const char *suf) {
    char tn[128];
    snprintf(tn, sizeof(tn), "blk.%u.%s", il, suf);
    const jko_tensor_entry_t *je = jko_file_find(&e->jko_file, tn);
    dst->w      = e->weight_arena + je->data_off;
    dst->sc     = (je->jko_fmt == JKO_FMT_I4R128_SPLIT) ? (e->weight_arena + je->scale_off) : NULL;
    dst->su     = (je->su_off != UINT64_MAX) ? (e->weight_arena + je->su_off) : NULL;
    dst->is_f16 = (je->jko_fmt == JKO_FMT_F16);
}

__attribute__((noinline))
static void *stg_ptr_blk(jko_engine_t *e, uint32_t il, const char *suf, size_t *cur, copy_job_t *jobs, size_t *n_jobs) {
    char tn[128];
    snprintf(tn, sizeof(tn), "blk.%u.%s", il, suf);
    return plan_stage_tensor(e, tn, cur, jobs, n_jobs);
}

jko_engine_t *jko_engine_open_ex(
    const char *model_path,
    const char *draft_gguf_path,
    const void *gemv_hsaco, size_t gemv_hsaco_sz,
    const void *ops_hsaco,  size_t ops_hsaco_sz,
    uint32_t    req_ctx,
    uint32_t    req_sessions) {

    jko_engine_t *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    pthread_mutex_init(&e->mu, NULL);
    pthread_mutex_init(&e->stats_mu, NULL);

    uint64_t t_open0 = jko_now_ns();
    const char *src_gguf_path = model_path;
    if (jko_file_open(model_path, &e->jko_file) == 0) {
        e->use_jko    = true;
        src_gguf_path = e->jko_file.hdr.source_gguf;
        printf("[jaikooo] Native .jko   : %s (%.2f GiB, %u tensors)\n",
               model_path, (double)e->jko_file.file_size / (1024.0*1024.0*1024.0), e->jko_file.hdr.n_tensors);
    }

    if (jko_gguf_open(src_gguf_path, &e->gguf) != 0) {
        pthread_mutex_destroy(&e->stats_mu);
        pthread_mutex_destroy(&e->mu);
        free(e);
        return NULL;
    }
    if (!e->use_jko && strcmp(e->gguf.arch, "inkling2_loop") == 0) {
        jko_gguf_close(&e->gguf);
        pthread_mutex_destroy(&e->stats_mu);
        pthread_mutex_destroy(&e->mu);
        free(e);
        return jko_ink_open_ex(model_path, draft_gguf_path, gemv_hsaco, gemv_hsaco_sz, ops_hsaco, ops_hsaco_sz, req_ctx, req_sessions);
    }
    e->tok = jko_tokenizer_load_gguf(&e->gguf);

    e->gpu = jko_gpu_init();
    if (!e->gpu) { jko_engine_close(e); return NULL; }
    jko_assets_t auto_assets = {0};
    if (!gemv_hsaco || !ops_hsaco) {
        if (jko_assets_unpack(&auto_assets) != 0) { jko_engine_close(e); return NULL; }
        gemv_hsaco = auto_assets.gemv_hsaco; gemv_hsaco_sz = auto_assets.gemv_sz;
        ops_hsaco  = auto_assets.ops_hsaco;  ops_hsaco_sz  = auto_assets.ops_sz;
    }
    int hsaco_rc = jko_gpu_load_hsaco(e->gpu, gemv_hsaco, gemv_hsaco_sz) |
                   jko_gpu_load_hsaco(e->gpu, ops_hsaco,  ops_hsaco_sz);
    jko_assets_free(&auto_assets);
    if (hsaco_rc != 0) { jko_engine_close(e); return NULL; }

    static const char q4_knames[] =
        "gemv_q8_0_w32\0" "gemv_q8_0_wide_w32\0" "quant_f32_to_q8_32_w32\0"
        "gemm_q8_0_wmma_w32\0" "gemm_q8_0_wmma_lds256_w32\0" "gemm_q8_0_xf16_4w_w32\0"
        "gemm_q8_0_hc_inj4_w32\0" "gemv_q8_0_hc_up_mix_w32\0" "gemm_q8_0_hc_up_mix_wmma_w32\0"
        "gemv_q6k_w32\0"
        "gemv_f32_row1_batch_w32\0" "gemm_f16_batch_w32\0"
        "ink_bf16_gemm_w32\0" "gemm_bf16_wmma_w32\0"
        "gemv_i4r128_exps_w32\0" "gemv_jko_i4r128_exps_w32\0"
        "gemm_jko_i4r128_exps_sdot4_gate_up_w32\0" "gemm_jko_i4r128_exps_sdot4_down_w32\0"
        "gemm_q6k_sdot4_batch_w32\0" "gemm_q8_0_sdot4_batch_w32\0"
        "gemm_q8_0_sdot4_wide_batch_w32\0" "gemm_q8_0_hc_up_mix_sdot4_batch_w32\0"
        "gemm_jko_i4r128_exps_wmma128_w32\0"
        "moe_group_batch_w32\0" "moe_group_compact_w32\0" "fwht128_batched_w32\0"
        "fwht128_pre_su_q8_w32\0" "hc_rmsnorm_q8_w32\0"
        "hc_combine_norm_q8_w32\0" "hc_combine_norm_q8_bf16_w32\0"
        "res_f32_to_bf16_w32\0" "hc_comb_bf16_to_f32_one_w32\0"
        "hc_lo_q8_batch_w32\0" "hc_combine_batch_w32\0"
        "copy_cur_to_taps_batch_w32\0" "gdn_conv_silu_w32\0" "gdn_conv_ring_w32\0"
        "gdn_delta_step_w32\0" "gdn_delta_ring_w32\0"
        "gdn_wy_prep16_w32\0" "gdn_wy_recur16_w32\0"
        "gdn_conv_chunk_par_w32\0" "gdn_conv_save_w32\0"
        "gdn_norm_gate_q8_batch_w32\0" "qsa_qk_norm_rope_w32\0"
        "qsa_gqa_attn_w32\0"
        "qsa_flash_wmma_8w_w32\0" "qsa_flash_splitk_wmma_w32\0" "qsa_gqa8_splitk_batch_w32\0"
        "qsa_gqa_attn_reduce_batch_w32\0" "qsa_kv_copy_branch_w32\0" "moe_topk8_route_w32\0"
        "swiglu_quant_q8_w32\0"
        "moe_fwht_swiglu_fwht_q8_w32\0" "moe_reduce_fwht_shexp_w32\0"
        "ple_blk1_gate_w32\0" "ple_blk1_conv_par_w32\0"
        "ple_blk1_conv_save_w32\0" "ple_blk1_conv_ring_w32\0"
        "argmax_vocab_stage1_w32\0" "argmax_vocab_stage2_w32\0";
    static const uint16_t q4_koffs[] = {
        offsetof(jko_engine_t, k_q8), offsetof(jko_engine_t, k_q8_wide),
        offsetof(jko_engine_t, k_quant_q8), offsetof(jko_engine_t, k_q8_wmma),
        offsetof(jko_engine_t, k_q8_wmma_lds256),
        offsetof(jko_engine_t, k_q8_xf16_4w),
        offsetof(jko_engine_t, k_hc_inj4), offsetof(jko_engine_t, k_q8_hc_up_mix),
        offsetof(jko_engine_t, k_q8_hc_up_mix_wmma), offsetof(jko_engine_t, k_q6k),
        offsetof(jko_engine_t, k_f32_row1_batch),
        offsetof(jko_engine_t, k_f16_batch),
        offsetof(jko_engine_t, k_bf16_batch), offsetof(jko_engine_t, k_bf16_wmma),
        offsetof(jko_engine_t, k_exps), offsetof(jko_engine_t, k_jko_exps),
        offsetof(jko_engine_t, k_jko_exps_sdot4_gate_up), offsetof(jko_engine_t, k_jko_exps_sdot4_down),
        offsetof(jko_engine_t, k_q6k_sdot4_batch), offsetof(jko_engine_t, k_q8_sdot4_batch),
        offsetof(jko_engine_t, k_q8_sdot4_wide_batch), offsetof(jko_engine_t, k_q8_hc_up_mix_sdot4_batch),
        offsetof(jko_engine_t, k_jko_exps_wmma128),
        offsetof(jko_engine_t, k_moe_group), offsetof(jko_engine_t, k_moe_group_compact),
        offsetof(jko_engine_t, k_fwht), offsetof(jko_engine_t, k_fwht_q8),
        offsetof(jko_engine_t, k_hc_norm_q8),
        offsetof(jko_engine_t, k_hc_comb_norm_q8),
        offsetof(jko_engine_t, k_hc_comb_norm_q8_bf16), offsetof(jko_engine_t, k_res_f32_to_bf16),
        offsetof(jko_engine_t, k_hc_comb_bf16_one),
        offsetof(jko_engine_t, k_hc_lo_q8_batch),
        offsetof(jko_engine_t, k_hc_comb_batch), offsetof(jko_engine_t, k_hc_mean_batch),
        offsetof(jko_engine_t, k_gdn_conv), offsetof(jko_engine_t, k_gdn_conv_ring),
        offsetof(jko_engine_t, k_gdn_step),
        offsetof(jko_engine_t, k_gdn_delta_ring),
        offsetof(jko_engine_t, k_gdn_wy_prep16), offsetof(jko_engine_t, k_gdn_wy_recur16),
        offsetof(jko_engine_t, k_gdn_conv_par), offsetof(jko_engine_t, k_gdn_conv_save),
        offsetof(jko_engine_t, k_gdn_ng_q8_batch), offsetof(jko_engine_t, k_qsa_norm_rope),
        offsetof(jko_engine_t, k_qsa_attn),
        offsetof(jko_engine_t, k_qsa_flash_wmma_8w),
        offsetof(jko_engine_t, k_qsa_flash_splitk), offsetof(jko_engine_t, k_qsa_gqa8_splitk),
        offsetof(jko_engine_t, k_qsa_reduce_batch), offsetof(jko_engine_t, k_qsa_kv_copy),
        offsetof(jko_engine_t, k_moe_route),
        offsetof(jko_engine_t, k_swiglu_q8),
        offsetof(jko_engine_t, k_moe_fwht_swiglu_fwht_q8), offsetof(jko_engine_t, k_moe_red_fwht_sh),
        offsetof(jko_engine_t, k_ple_gate),
        offsetof(jko_engine_t, k_ple_conv_par), offsetof(jko_engine_t, k_ple_conv_save),
        offsetof(jko_engine_t, k_ple_conv_ring),
        offsetof(jko_engine_t, k_argmax1), offsetof(jko_engine_t, k_argmax2),
    };
    e->use_sdot4  = true;
    e->use_wy_gdn = (getenv("JKO_NO_WY_GDN") == NULL);
    bool ok = true;
    const char *kp = q4_knames;
    for (size_t i = 0; i < sizeof(q4_koffs) / sizeof(q4_koffs[0]); i++, kp += strlen(kp) + 1)
        ok &= jko_gpu_get_kernel(e->gpu, kp, (jko_kernel_t *)((char *)e + q4_koffs[i])) == 0;
    if (!ok) { fprintf(stderr, "[jaikooo/qwen4] Failed to resolve gfx1151 kernels!\n"); jko_engine_close(e); return NULL; }

    const jko_gguf_tensor_t *t_te  = jko_gguf_find_tensor(&e->gguf, "token_embd.weight");
    const jko_gguf_tensor_t *t_ple = jko_gguf_find_tensor(&e->gguf, "per_layer_token_embd.weight");
    if (!t_te || !t_ple) { jko_engine_close(e); return NULL; }
    e->tok_embd_mmap   = (const uint8_t *)e->gguf.mmap_base + e->gguf.data_offset + t_te->offset;
    e->tok_embd_bytes  = (size_t)t_te->nbytes;
    e->ple_table_mmap  = (const uint8_t *)e->gguf.mmap_base + e->gguf.data_offset + t_ple->offset;
    e->ple_table_bytes = (size_t)t_ple->nbytes;
    e->ple_table_rows  = t_ple->dims[1];
    atomic_init(&e->ple_warm_stop, false);

    static const char q4_ltnames[] =
        "hc_attn_norm.weight\0" "hc_attn_down_inject.weight\0" "hc_attn_up.weight\0"
        "hc_ffn_norm.weight\0" "hc_ffn_down_inject.weight\0" "hc_ffn_up.weight\0"
        "ffn_gate_inp.weight\0" "ffn_gate_exps.weight\0" "ffn_up_exps.weight\0" "ffn_down_exps.weight\0"
        "ffn_experts_rot.su\0" "ffn_gate_exps_rot.sv\0" "ffn_up_exps_rot.sv\0"
        "ffn_down_exps_rot.su\0" "ffn_down_exps_rot.sv\0"
        "ffn_gate_inp_shexp.weight\0" "ffn_gate_shexp.weight\0" "ffn_up_shexp.weight\0" "ffn_down_shexp.weight\0"
        "attn_qkv_gate.weight\0" "ssm_beta_alpha.weight\0" "ssm_conv1d.weight\0"
        "ssm_dt.bias\0" "ssm_a\0" "ssm_norm.weight\0" "ssm_out.weight\0"
        "attn_q.weight\0" "attn_k.weight\0" "attn_v.weight\0"
        "attn_output.weight\0" "attn_q_norm.weight\0" "attn_k_norm.weight\0"
        "ple_key.weight\0" "ple_value.weight\0" "ple_norm_key.weight\0"
        "ple_norm_query.weight\0" "ple_norm_conv.weight\0" "ple_conv1d.weight\0";
    static const struct { uint16_t off; uint8_t is_mat; uint8_t grp; } q4_ltdesc[] = {
        { offsetof(q4_layer_w_t, hc_attn_norm),         0, 0 },
        { offsetof(q4_layer_w_t, hc_attn_down_inject),  1, 0 },
        { offsetof(q4_layer_w_t, hc_attn_up),           1, 0 },
        { offsetof(q4_layer_w_t, hc_ffn_norm),          0, 0 },
        { offsetof(q4_layer_w_t, hc_ffn_down_inject),   1, 0 },
        { offsetof(q4_layer_w_t, hc_ffn_up),            1, 0 },
        { offsetof(q4_layer_w_t, ffn_gate_inp),         1, 0 },
        { offsetof(q4_layer_w_t, ffn_gate_exps),        1, 0 },
        { offsetof(q4_layer_w_t, ffn_up_exps),          1, 0 },
        { offsetof(q4_layer_w_t, ffn_down_exps),        1, 0 },
        { offsetof(q4_layer_w_t, ffn_experts_rot_su),   0, 0 },
        { offsetof(q4_layer_w_t, ffn_gate_exps_rot_sv), 0, 0 },
        { offsetof(q4_layer_w_t, ffn_up_exps_rot_sv),   0, 0 },
        { offsetof(q4_layer_w_t, ffn_down_exps_rot_su), 0, 0 },
        { offsetof(q4_layer_w_t, ffn_down_exps_rot_sv), 0, 0 },
        { offsetof(q4_layer_w_t, ffn_gate_inp_shexp),   0, 0 },
        { offsetof(q4_layer_w_t, ffn_gate_shexp),       1, 0 },
        { offsetof(q4_layer_w_t, ffn_up_shexp),         1, 0 },
        { offsetof(q4_layer_w_t, ffn_down_shexp),       1, 0 },
        { offsetof(q4_layer_w_t, attn_qkv_gate),        1, 1 },
        { offsetof(q4_layer_w_t, ssm_beta_alpha),       0, 1 },
        { offsetof(q4_layer_w_t, ssm_conv1d),           0, 1 },
        { offsetof(q4_layer_w_t, ssm_dt),               0, 1 },
        { offsetof(q4_layer_w_t, ssm_a),                0, 1 },
        { offsetof(q4_layer_w_t, ssm_norm),             0, 1 },
        { offsetof(q4_layer_w_t, ssm_out),              1, 1 },
        { offsetof(q4_layer_w_t, attn_q),               1, 2 },
        { offsetof(q4_layer_w_t, attn_k),               1, 2 },
        { offsetof(q4_layer_w_t, attn_v),               1, 2 },
        { offsetof(q4_layer_w_t, attn_output),          1, 2 },
        { offsetof(q4_layer_w_t, attn_q_norm),          0, 2 },
        { offsetof(q4_layer_w_t, attn_k_norm),          0, 2 },
        { offsetof(q4_layer_w_t, ple_key),              0, 3 },
        { offsetof(q4_layer_w_t, ple_value),            0, 3 },
        { offsetof(q4_layer_w_t, ple_norm_key),         0, 3 },
        { offsetof(q4_layer_w_t, ple_norm_query),       0, 3 },
        { offsetof(q4_layer_w_t, ple_norm_conv),        0, 3 },
        { offsetof(q4_layer_w_t, ple_conv1d),           0, 3 },
    };
    const size_t n_ltdesc = sizeof(q4_ltdesc) / sizeof(q4_ltdesc[0]);

    char tn[128];
    if (e->use_jko) {
        size_t pay_sz = (size_t)e->jko_file.hdr.total_payload_bytes;
        e->weight_arena_sz = pay_sz + 4096;
        e->weight_arena    = jko_gpu_alloc_vram(e->gpu, e->weight_arena_sz);
        if (!e->weight_arena) { jko_engine_close(e); return NULL; }

        const uint8_t *src_pay = (const uint8_t *)e->jko_file.mmap_base + e->jko_file.hdr.data_offset;
        const size_t CHUNK = 64ULL << 20;
        uint8_t *stg = jko_gpu_alloc_uma(e->gpu, CHUNK);
        for (size_t off = 0; off < pay_sz; off += CHUNK) {
            size_t n = pay_sz - off;
            if (n > CHUNK) n = CHUNK;
            memcpy(stg, src_pay + off, n);
            jko_gpu_copy_h2d(e->gpu, e->weight_arena + off, stg, n);
        }
        jko_gpu_free(e->gpu, stg);

        #define JKO_PTR(nm) (e->weight_arena + jko_file_find(&e->jko_file, nm)->data_off)
        #define JKO_MAT(dst, nm) do { \
            const jko_tensor_entry_t *_je = jko_file_find(&e->jko_file, nm); \
            (dst).w      = e->weight_arena + _je->data_off; \
            (dst).sc     = (_je->jko_fmt == JKO_FMT_I4R128_SPLIT) ? (e->weight_arena + _je->scale_off) : NULL; \
            (dst).su     = (_je->su_off != UINT64_MAX) ? (e->weight_arena + _je->su_off) : NULL; \
            (dst).is_f16 = (_je->jko_fmt == JKO_FMT_F16); \
        } while (0)

        e->output_hc_norm = JKO_PTR("output_hc_norm.weight");
        JKO_MAT(e->output_hc_down, "output_hc_down.weight");
        JKO_MAT(e->output_hc_up,   "output_hc_up.weight");
        e->output_weight  = JKO_PTR("output.weight");

        for (uint32_t il = 0; il < Q4_N_LAYERS; il++) {
            q4_layer_w_t *lw = &e->layers[il];
            lw->is_recr = ((il + 1) % 4) != 0;
            lw->is_ple  = (il == 1);
            const char *sp = q4_ltnames;
            for (size_t i = 0; i < n_ltdesc; i++, sp += strlen(sp) + 1) {
                uint8_t g = q4_ltdesc[i].grp;
                if ((g == 1 && !lw->is_recr) || (g == 2 && lw->is_recr) || (g == 3 && !lw->is_ple)) continue;
                void *dst = (char *)lw + q4_ltdesc[i].off;
                if (q4_ltdesc[i].is_mat) jko_mat_blk(e, (q4_mat_t *)dst, il, sp);
                else                     *(void **)dst = jko_ptr_blk(e, il, sp);
            }
        }
        #undef JKO_PTR
        #undef JKO_MAT
        // Release the 17 GiB mmap immediately after SDMA streaming into 32 GiB VRAM!
        // Drops OS RAM RSS from ~17.3 GiB -> ~350 MiB so OS page cache stays 100% free for PLE!
        jko_file_close(&e->jko_file);
        (void)plan_stage_tensor; (void)sum_tensor_bytes;
        e->active_mb_m1 = (e->layers[0].attn_qkv_gate.sc != NULL) ? 3151.0 : 3750.0;
    } else {
        size_t arena_bytes = 0;
        arena_bytes += sum_tensor_bytes(&e->gguf, "output_hc_norm.weight");
        arena_bytes += sum_tensor_bytes(&e->gguf, "output_hc_down.weight");
        arena_bytes += sum_tensor_bytes(&e->gguf, "output_hc_up.weight");
        arena_bytes += sum_tensor_bytes(&e->gguf, "output.weight");
        for (uint32_t il = 0; il < Q4_N_LAYERS; il++) {
            bool recr = ((il + 1) % 4) != 0, ple = (il == 1);
            const char *sp = q4_ltnames;
            for (size_t i = 0; i < n_ltdesc; i++, sp += strlen(sp) + 1) {
                uint8_t g = q4_ltdesc[i].grp;
                if ((g == 1 && !recr) || (g == 2 && recr) || (g == 3 && !ple)) continue;
                snprintf(tn, sizeof(tn), "blk.%u.%s", il, sp);
                arena_bytes += sum_tensor_bytes(&e->gguf, tn);
            }
        }

        e->weight_arena_sz = arena_bytes + 4096;
        e->weight_arena    = jko_gpu_alloc_vram(e->gpu, e->weight_arena_sz);
        if (!e->weight_arena) { jko_engine_close(e); return NULL; }

        size_t cur = 0, n_jobs = 0;
        copy_job_t *jobs = malloc(4096 * sizeof(copy_job_t));
        e->output_hc_norm = plan_stage_tensor(e, "output_hc_norm.weight", &cur, jobs, &n_jobs);
        e->output_hc_down = (q4_mat_t){ plan_stage_tensor(e, "output_hc_down.weight", &cur, jobs, &n_jobs), NULL, NULL, false };
        e->output_hc_up   = (q4_mat_t){ plan_stage_tensor(e, "output_hc_up.weight",   &cur, jobs, &n_jobs), NULL, NULL, false };
        e->output_weight  = plan_stage_tensor(e, "output.weight",         &cur, jobs, &n_jobs);

        for (uint32_t il = 0; il < Q4_N_LAYERS; il++) {
            q4_layer_w_t *lw = &e->layers[il];
            lw->is_recr = ((il + 1) % 4) != 0;
            lw->is_ple  = (il == 1);
            const char *sp = q4_ltnames;
            for (size_t i = 0; i < n_ltdesc; i++, sp += strlen(sp) + 1) {
                uint8_t g = q4_ltdesc[i].grp;
                if ((g == 1 && !lw->is_recr) || (g == 2 && lw->is_recr) || (g == 3 && !lw->is_ple)) continue;
                void *p = stg_ptr_blk(e, il, sp, &cur, jobs, &n_jobs);
                void *dst = (char *)lw + q4_ltdesc[i].off;
                if (q4_ltdesc[i].is_mat) *(q4_mat_t *)dst = (q4_mat_t){ p, NULL, NULL, false };
                else                     *(void **)dst = p;
            }
        }

        const size_t STG_SZ = 64ULL << 20;
        uint8_t *stg = jko_gpu_alloc_uma(e->gpu, STG_SZ);
        size_t j_idx = 0;
        while (j_idx < n_jobs) {
            size_t start_off = (size_t)(jobs[j_idx].dst - e->weight_arena);
            size_t end_off   = start_off + jobs[j_idx].len;
            size_t j_end     = j_idx + 1;
            while (j_end < n_jobs) {
                size_t next_end = (size_t)(jobs[j_end].dst - e->weight_arena) + jobs[j_end].len;
                if (next_end - start_off > STG_SZ) break;
                end_off = next_end;
                j_end++;
            }
            size_t batch_len = end_off - start_off;
            for (size_t k = j_idx; k < j_end; k++) {
                size_t rel = (size_t)(jobs[k].dst - e->weight_arena) - start_off;
                memcpy(stg + rel, jobs[k].src, jobs[k].len);
            }
            jko_gpu_copy_h2d(e->gpu, e->weight_arena + start_off, stg, batch_len);
            j_idx = j_end;
        }
        jko_gpu_free(e->gpu, stg);
        free(jobs);
        e->active_mb_m1 = 3800.0;
    }

    // Stage 11A + Track C: Configure 128K-256K Paged KV Pool & Multi-Session slots!
    uint32_t cfg_ctx = req_ctx ? req_ctx : Q4_DEFAULT_CTX;
    if (getenv("JKO_KV_Q4") && getenv("JKO_KV_Q4")[0] == '1')      e->kv_pool.kv_mode = 2;
    else if (getenv("JKO_KV_Q8") && getenv("JKO_KV_Q8")[0] == '1') e->kv_pool.kv_mode = 1;
    else                                                           e->kv_pool.kv_mode = 0;
    const uint32_t ctx_cap = (e->kv_pool.kv_mode == 2) ? Q4_MAX_CTX_LIMIT_Q4 : ((e->kv_pool.kv_mode == 1) ? Q4_MAX_CTX_LIMIT_Q8 : Q4_MAX_CTX_LIMIT);
    const char *env_ctx = getenv("JKO_MAX_CTX");
    if (!req_ctx && env_ctx && env_ctx[0]) cfg_ctx = (uint32_t)atoi(env_ctx);
    if (cfg_ctx < 16384) cfg_ctx = 16384;
    if (cfg_ctx > ctx_cap) cfg_ctx = ctx_cap;
    cfg_ctx = (cfg_ctx + Q4_KV_PAGE_SIZE - 1) & ~(Q4_KV_PAGE_SIZE - 1);

    uint32_t cfg_sess = req_sessions ? req_sessions : 1;
    const char *env_sess = getenv("JKO_MAX_SESSIONS");
    if (req_sessions <= 1 && env_sess && env_sess[0]) cfg_sess = (uint32_t)atoi(env_sess);
    if (cfg_sess < 1) cfg_sess = 1;
    if (cfg_sess > Q4_MAX_SESSIONS) cfg_sess = Q4_MAX_SESSIONS;

    e->max_ctx      = cfg_ctx;
    e->max_pages    = cfg_ctx / Q4_KV_PAGE_SIZE;
    e->max_sessions = cfg_sess;

    // Allocate Per-Session Resident 9-Slot BF16 GDN State Rings inside 32 GiB VRAM (ZERO 33 MB SDMA swaps!)
    const size_t conv_b = 8192ULL * 3 * sizeof(float);
    const size_t ssm_b  = 32ULL * 128 * 128 * sizeof(uint16_t);
    e->state_vram_sz = (size_t)e->max_sessions * 30ULL * Q4_RING * (conv_b + ssm_b) + 4096;
    e->state_vram_arena = jko_gpu_alloc_vram(e->gpu, e->state_vram_sz);
    if (!e->state_vram_arena) { jko_engine_close(e); return NULL; }
    e->kv_pool.num_pages  = e->max_pages;
    e->kv_pool.free_top   = e->max_pages;
    e->kv_pool.free_stack  = malloc((size_t)e->max_pages * sizeof(int32_t));
    e->kv_pool.page_owner  = malloc((size_t)e->max_pages);
    e->kv_pool.page_refcnt = calloc((size_t)e->max_pages, sizeof(uint16_t));
    for (uint32_t p = 0; p < e->max_pages; p++) {
        e->kv_pool.free_stack[p]  = (int32_t)(e->max_pages - 1 - p);
        e->kv_pool.page_owner[p]  = 0xFFu;
        e->kv_pool.page_refcnt[p] = 0;
    }

    size_t st_off = 0;
    size_t kv_vram_tot = 0;
    const size_t qsa_layer_kv_b = (size_t)e->max_pages * Q4_KV_PAGE_SIZE * ((e->kv_pool.kv_mode == 2) ? 256ULL : ((e->kv_pool.kv_mode == 1) ? 512ULL : 1024ULL));
    const size_t qsa_layer_sc_b = (size_t)e->max_pages * Q4_KV_PAGE_SIZE * ((e->kv_pool.kv_mode == 2) ? 16ULL : 2ULL) * sizeof(uint16_t);
    for (uint32_t il = 0; il < Q4_N_LAYERS; il++) {
        if (e->layers[il].is_recr) {
            e->gdn_conv_ring_all[il] = (float *)(e->state_vram_arena + st_off);
            e->gdn_ssm_ring_all[il]  = (uint16_t *)(e->state_vram_arena + st_off + conv_b);
            for (uint32_t r = 0; r < Q4_RING; r++) {
                e->gdn_conv_ring[il][r] = (float *)(e->state_vram_arena + st_off + (size_t)r * (conv_b + ssm_b));
                e->gdn_ssm_ring[il][r]  = (uint16_t *)(e->state_vram_arena + st_off + (size_t)r * (conv_b + ssm_b) + conv_b);
            }
            st_off += (size_t)e->max_sessions * Q4_RING * (conv_b + ssm_b);
        } else {
            e->kv_pool.k_pool[il] = jko_gpu_alloc_vram(e->gpu, qsa_layer_kv_b);
            e->kv_pool.v_pool[il] = jko_gpu_alloc_vram(e->gpu, qsa_layer_kv_b);
            kv_vram_tot += 2ULL * qsa_layer_kv_b;
            if (e->kv_pool.kv_mode > 0) {
                e->kv_pool.k_scale[il] = jko_gpu_alloc_vram(e->gpu, qsa_layer_sc_b);
                e->kv_pool.v_scale[il] = jko_gpu_alloc_vram(e->gpu, qsa_layer_sc_b);
                kv_vram_tot += 2ULL * qsa_layer_sc_b;
            }
        }
    }
    e->kv_pool_vram_sz = kv_vram_tot;
    e->ple_conv_ring_vram = jko_gpu_alloc_vram(e->gpu, (size_t)e->max_sessions * Q4_RING * 9ULL * Q4_HC_DIM * sizeof(float));
    for (uint32_t r = 0; r < Q4_RING; r++) e->ple_conv_ring[r] = e->ple_conv_ring_vram + (size_t)r * 9ULL * Q4_HC_DIM;
    e->zero_stg_1mb = jko_gpu_alloc_uma(e->gpu, ssm_b);
    memset(e->zero_stg_1mb, 0, ssm_b);
    e->all_page_tables = jko_gpu_alloc_uma(e->gpu, (size_t)e->max_sessions * e->max_pages * sizeof(int32_t));
    e->cb_meta         = jko_gpu_alloc_uma(e->gpu, 1280 * sizeof(uint32_t));

    // Table-driven VRAM/UMA scratch allocation (replaces 62 inline calls -> -1.2 KB binary size!)
    static const struct { uint16_t off; uint8_t uma; uint32_t sz; } k_scr[] = {
        #define A_UMA(f, cnt, T)  { (uint16_t)offsetof(jko_engine_t, f), 1u, (uint32_t)((size_t)(cnt) * sizeof(T)) }
        #define A_VRAM(f, cnt, T) { (uint16_t)offsetof(jko_engine_t, f), 0u, (uint32_t)((size_t)(cnt) * sizeof(T)) }
        A_VRAM(res_hc,        Q4_PREFILL_B * Q4_HC_DIM, float),
        A_VRAM(res_hc_bf16,   Q4_PREFILL_B * Q4_HC_DIM, uint16_t),
        A_UMA(res_hc_uma,     Q4_PREFILL_B * Q4_D_MODEL, float),
        A_UMA(res_hc_uma_bg,  Q4_PREFILL_B * Q4_D_MODEL, float),
        A_UMA(ple_emb_bg,     (Q4_PREFILL_B + 8) * Q4_D_MODEL, float),
        A_VRAM(xn,            Q4_DENSE_B   * Q4_HC_DIM, float),
        A_VRAM(lo_inj,        Q4_PREFILL_B * 264,       float),
        A_VRAM(attn_lo_inj,   Q4_DENSE_B   * 264,       float),
        A_VRAM(cur,           Q4_DENSE_B   * Q4_D_MODEL,float),
        A_VRAM(cur_out,       Q4_PREFILL_B * Q4_D_MODEL,float),
        A_VRAM(cur_out_dense, Q4_DENSE_B   * Q4_D_MODEL,float),
        A_VRAM(dense_q8_i8,   Q4_DENSE_B   * Q4_HC_DIM, int8_t),
        A_VRAM(dense_q8_sc,   Q4_DENSE_B   * (Q4_HC_DIM / 32), float),
        A_VRAM(ple_emb_vram,  Q4_PREFILL_B * Q4_D_MODEL,float),
        A_VRAM(qkvz,          Q4_DENSE_B   * 12288,     float),
        A_VRAM(qkv_silu,      Q4_DENSE_B   * 8192,      float),
        A_VRAM(ba_64,         Q4_DENSE_B   * 64,        float),
        A_VRAM(gdn_out,       Q4_DENSE_B   * 4096,      float),
        A_VRAM(gdn_wy_w,      16 * 32ULL * 2048, uint16_t),
        A_VRAM(gdn_wy_q,      16 * 32ULL * 2048, uint16_t),
        A_VRAM(gdn_wy_kt,     16 * 32ULL * 2048, uint16_t),
        A_VRAM(gdn_wy_u,      16 * 32ULL * 2048, uint16_t),
        A_VRAM(gdn_wy_a,      16 * 32ULL * 256,  uint16_t),
        A_VRAM(gdn_wy_ge,     16 * 32ULL,        float),
        A_VRAM(qsa_q,         Q4_DENSE_B   * 4096,      float),
        A_VRAM(qsa_gate,      Q4_DENSE_B   * 4096,      float),
        A_VRAM(qsa_k,         Q4_DENSE_B   * 512,       float),
        A_VRAM(qsa_v,         Q4_DENSE_B   * 512,       float),
        A_VRAM(qsa_attn_out,  Q4_DENSE_B   * 4096,      float),
        A_UMA(ple_emb,        (Q4_PREFILL_B + 8) * Q4_D_MODEL, float),
        A_VRAM(ple_key,       Q4_DENSE_B   * Q4_HC_DIM, float),
        A_VRAM(ple_val,       Q4_DENSE_B   * Q4_D_MODEL,float),
        A_VRAM(router_logits, Q4_DENSE_B   * 256,       float),
        A_VRAM(exp_ids,       Q4_PREFILL_B * 8,         int32_t),
        A_VRAM(exp_w,         Q4_PREFILL_B * 8,         float),
        A_VRAM(x_rot,         Q4_DENSE_B   * Q4_HC_DIM, float),
        A_VRAM(moe_uniq_eids,   768,       int32_t),
        A_VRAM(moe_uniq_cnts,   768,       uint32_t),
        A_VRAM(moe_eid_pairs,   256 * Q4_PREFILL_B, int32_t),
        A_VRAM(moe_tok_masks,   256 * 4,   uint32_t),
        A_VRAM(moe_slot_map,    256 * 32,  int32_t),
        A_VRAM(moe_slot_map128, 256 * 128, uint8_t),
        A_VRAM(moe_n_uniq,      4,         uint32_t),
        A_VRAM(x_q8_i8,       Q4_PREFILL_B * 4096ULL,   int8_t),
        A_VRAM(x_q8_sc,       Q4_DENSE_B   * (Q4_HC_DIM / 32), float),
        A_VRAM(qsa_pm,        Q4_MAX_B * 16 * Q4_QSA_SPLITS,       float),
        A_VRAM(qsa_pl,        Q4_MAX_B * 16 * Q4_QSA_SPLITS,       float),
        A_VRAM(qsa_po,        Q4_MAX_B * 16 * Q4_QSA_SPLITS * 256, float),
        A_VRAM(exp_gate_rot,  Q4_PREFILL_B * 8 * 256,   float),
        A_VRAM(exp_gate,      Q4_MAX_B     * 8 * 512,   float),
        A_VRAM(exp_up_rot,    Q4_PREFILL_B * 8 * 256,   float),
        A_VRAM(exp_up,        Q4_MAX_B     * 8 * 512,   float),
        A_VRAM(exp_mid,       Q4_MAX_B     * 8 * 512,   float),
        A_VRAM(exp_mid_rot,   Q4_MAX_B     * 8 * 512,   float),
        A_VRAM(exp_down_rot,  Q4_PREFILL_B * 8 * (Q4_D_MODEL / 2), float),
        A_VRAM(exp_down,      Q4_MAX_B     * 8 * Q4_D_MODEL, float),
        A_VRAM(sh_gate_buf,   Q4_DENSE_B   * 512,       float),
        A_VRAM(sh_up_buf,     Q4_DENSE_B   * 512,       float),
        A_VRAM(sh_mid_buf,    Q4_DENSE_B   * 512,       float),
        A_VRAM(sh_out_buf,    Q4_PREFILL_B * Q4_D_MODEL,float),
        A_VRAM(sh_gate_scalar,Q4_PREFILL_B * 4,         float),
        A_VRAM(logits,        Q4_CB_MAX_B * Q4_VOCAB,   float),
        A_VRAM(am_part_vals,  Q4_CB_MAX_B * 256,        float),
        A_VRAM(am_part_idxs,  Q4_CB_MAX_B * 256,        uint32_t),
        A_UMA(am_out_ids,     Q4_CB_MAX_B,              uint32_t),
        A_VRAM(dflash_taps,   Q4_PREFILL_B * 5 * Q4_D_MODEL, float),
        A_VRAM(m1_taps,       8 * 5 * Q4_D_MODEL, float),
        #undef A_UMA
        #undef A_VRAM
    };
    for (size_t i = 0; i < sizeof(k_scr) / sizeof(k_scr[0]); i++) {
        void **dst = (void **)((uint8_t *)e + k_scr[i].off);
        *dst = k_scr[i].uma ? jko_gpu_alloc_uma(e->gpu, k_scr[i].sz) : jko_gpu_alloc_vram(e->gpu, k_scr[i].sz);
    }

    if (draft_gguf_path && draft_gguf_path[0]) {
        e->dflash = jko_dflash2_open(draft_gguf_path, e->gpu, e->tok_embd_mmap, e->output_weight);
        if (e->dflash && e->max_sessions > 1) {
            jko_dflash2_set_sessions(e->dflash, e->max_sessions);
        }
    }

    // Stage 4/11A/Track C6: Allocate per-session state + VRAM prefix checkpoints!
    if (e->dflash && jko_dflash2_kv_bytes(e->dflash) > 0) {
        e->ckpt_df_kv_sz = jko_dflash2_kv_bytes(e->dflash);
    }
    size_t sess_vram_tot = 0;
    const size_t gdn_snap_b = 30ULL * (conv_b + ssm_b);
    for (uint32_t k = 0; k < e->max_sessions; k++) {
        q4_session_t *s = &e->sessions[k];
        s->page_table = e->all_page_tables + (size_t)k * e->max_pages;
        for (uint32_t p = 0; p < e->max_pages; p++) s->page_table[p] = -1;
        s->tok_hist = calloc(e->max_ctx, sizeof(uint32_t));
        s->ckpt_gdn_vram = jko_gpu_alloc_vram(e->gpu, gdn_snap_b);
        s->ckpt_ple_conv = jko_gpu_alloc_vram(e->gpu, 9ULL * Q4_HC_DIM * sizeof(float));
        sess_vram_tot += gdn_snap_b + 9ULL * Q4_HC_DIM * sizeof(float);
        if (e->ckpt_df_kv_sz > 0) {
            s->ckpt_df_kv_vram = jko_gpu_alloc_vram(e->gpu, e->ckpt_df_kv_sz);
            sess_vram_tot += e->ckpt_df_kv_sz;
        }
    }
    e->sessions_vram_sz = sess_vram_tot;
    e->sessions[0].active = true;
    snprintf(e->sessions[0].id, sizeof(e->sessions[0].id), "default");
    e->sessions[0].last_used_seq = ++e->session_seq;
    engine_bind_session_ptrs(e, 0);

    e->load_s   = (double)(jko_now_ns() - t_open0) / 1e9;
    e->vram_gib = (double)(e->weight_arena_sz + e->state_vram_sz + e->kv_pool_vram_sz + e->sessions_vram_sz) / (1024.0 * 1024.0 * 1024.0);
    e->last_stats.load_s         = e->load_s;
    e->last_stats.vram_gib       = e->vram_gib;
    e->last_stats.max_ctx        = e->max_ctx;
    e->last_stats.max_sessions   = e->max_sessions;
    e->last_stats.kv_pages_total = e->kv_pool.num_pages;
    e->last_stats.kv_pages_used  = 0;
    e->last_stats.is_jko         = e->use_jko;
    e->last_stats.dflash2_active = (e->dflash != NULL);
    snprintf(e->last_stats.model_name, sizeof(e->last_stats.model_name), "%s",
             e->gguf.name[0] ? e->gguf.name : "Qwen4-35B-A3B");

    jko_engine_reset(e);
    printf("[jaikooo] Engine Ready  : %.2f GiB VRAM loaded in %.2f s (%uK %s Paged KV, %u session%s, 0 B KV spill to OS RAM!)\n",
           e->vram_gib, e->load_s, e->max_ctx / 1024,
           (e->kv_pool.kv_mode == 2) ? "Q4_0" : ((e->kv_pool.kv_mode == 1) ? "Q8_0" : "FP16"),
           e->max_sessions, e->max_sessions > 1 ? "s" : "");
    // Stage 5A: Start background PLE page-cache pre-warming AFTER .jko finishes loading (0 NVMe contention!)
    if (getenv("JKO_NO_PLE_PREWARM") == NULL) {
        if (pthread_create(&e->ple_warm_thr, NULL, ple_prewarm_worker, e) == 0) {
            e->ple_warm_started = true;
        }
    }
    // Track C1: Start persistent Continuous-Batching scheduler thread when max_sessions > 1!
    if (e->max_sessions > 1 && getenv("JKO_NO_CBATCH") == NULL) {
        jko_cb_gate_init(&e->cb_gate);
        e->cb_q_head = e->cb_q_tail = NULL;
        if (pthread_create(&e->cb_thr, NULL, cbatch_worker, e) == 0) {
            e->cb_started = true;
        } else {
            jko_cb_gate_destroy(&e->cb_gate);
        }
    }
    return e;
}

void jko_engine_close(jko_engine_t *e) {
    if (!e) return;
    if (jko_engine_is_inkling2(e)) { jko_ink_close(e); return; }
    if (e->cb_started) {
        pthread_mutex_lock(&e->cb_gate.mu);
        e->cb_gate.stop = true;
        pthread_cond_broadcast(&e->cb_gate.cv);
        pthread_mutex_unlock(&e->cb_gate.mu);
        pthread_join(e->cb_thr, NULL);
        e->cb_started = false;
        jko_cb_gate_destroy(&e->cb_gate);
    }
    if (e->ple_warm_started) {
        atomic_store(&e->ple_warm_stop, true);
        pthread_join(e->ple_warm_thr, NULL);
        e->ple_warm_started = false;
    }
    if (e->dflash) jko_dflash2_close(e->dflash);
    if (e->vision) jko_vision_close(e->vision);
    free(e->pending_img_embeds);
    if (e->gpu) {
        if (e->weight_arena)     jko_gpu_free(e->gpu, e->weight_arena);
        if (e->state_vram_arena)   jko_gpu_free(e->gpu, e->state_vram_arena);
        if (e->ple_conv_ring_vram) jko_gpu_free(e->gpu, e->ple_conv_ring_vram);
        if (e->res_hc_uma_bg)      jko_gpu_free(e->gpu, e->res_hc_uma_bg);
        if (e->ple_emb_bg)         jko_gpu_free(e->gpu, e->ple_emb_bg);
        if (e->zero_stg_1mb)       jko_gpu_free(e->gpu, e->zero_stg_1mb);
        if (e->all_page_tables)    jko_gpu_free(e->gpu, e->all_page_tables);
        if (e->cb_meta)            jko_gpu_free(e->gpu, e->cb_meta);
        if (e->host_logits)        jko_gpu_free(e->gpu, e->host_logits);
        for (uint32_t il = 0; il < Q4_N_LAYERS; il++) {
            if (e->kv_pool.k_pool[il])  jko_gpu_free(e->gpu, e->kv_pool.k_pool[il]);
            if (e->kv_pool.v_pool[il])  jko_gpu_free(e->gpu, e->kv_pool.v_pool[il]);
            if (e->kv_pool.k_scale[il]) jko_gpu_free(e->gpu, e->kv_pool.k_scale[il]);
            if (e->kv_pool.v_scale[il]) jko_gpu_free(e->gpu, e->kv_pool.v_scale[il]);
        }
        for (uint32_t k = 0; k < e->max_sessions; k++) {
            q4_session_t *s = &e->sessions[k];
            if (s->df_kv_vram)      jko_gpu_free(e->gpu, s->df_kv_vram);
            if (s->ckpt_gdn_vram)   jko_gpu_free(e->gpu, s->ckpt_gdn_vram);
            if (s->ckpt_ple_conv)   jko_gpu_free(e->gpu, s->ckpt_ple_conv);
            if (s->ckpt_df_kv_vram) jko_gpu_free(e->gpu, s->ckpt_df_kv_vram);
        }
        jko_gpu_shutdown(e->gpu);
    }
    free(e->kv_pool.free_stack);
    free(e->kv_pool.page_owner);
    free(e->kv_pool.page_refcnt);
    for (uint32_t k = 0; k < e->max_sessions; k++) {
        free(e->sessions[k].tok_hist);
    }
    if (e->tok) jko_tokenizer_free(e->tok);
    jko_gguf_close(&e->gguf);
    if (e->jko_file.mmap_base) jko_file_close(&e->jko_file);
    pthread_mutex_destroy(&e->stats_mu);
    pthread_mutex_destroy(&e->mu);
    free(e);
}

void jko_engine_get_stats(const jko_engine_t *e, jko_gen_stats_t *out) {
    if (!e || !out) return;
    if (jko_engine_is_inkling2(e)) { jko_ink_get_stats(e, out); return; }
    jko_engine_t *me = (jko_engine_t *)e;
    pthread_mutex_lock(&me->stats_mu);
    *out = me->last_stats;
    pthread_mutex_unlock(&me->stats_mu);
}

static uint32_t engine_verify_schema_slot(jko_engine_t *e, uint32_t slot, uint32_t raw_pred) {
    if (e->js_pda.done) return jko_tok_eos(e->tok);
    char sbuf[256];
    jko_tokenizer_decode(e->tok, raw_pred, sbuf, sizeof(sbuf));
    size_t slen = strlen(sbuf);
    if (slen > 0 && jko_js_pda_can_accept(&e->js_pda, sbuf, slen)) return raw_pred;
    if (!e->host_logits) e->host_logits = jko_gpu_alloc_uma(e->gpu, (size_t)Q4_VOCAB * sizeof(float));
    if (!e->host_logits) return jko_tok_eos(e->tok);
    jko_gpu_copy_d2h(e->gpu, e->host_logits, e->logits + (size_t)slot * Q4_VOCAB, (size_t)Q4_VOCAB * sizeof(float));
    return jko_select_schema_tok(e, e->host_logits, Q4_VOCAB);
}

static bool vis_gpu_gemm_cb(void *ctx, const void *w_ptr, bool is_f16,
                            const float *x, uint32_t M, uint32_t K, uint32_t N, float *y) {
    jko_engine_t *e = (jko_engine_t *)ctx;
    if (!e || !e->gpu || M == 0 || N == 0 || K == 0) return false;
    if (is_f16 && (K % 16) != 0) return false;
    if (!is_f16 && (K % 32) != 0) return false;
    size_t w_sz = (size_t)N * K * (is_f16 ? 2ULL : 4ULL);
    size_t x_sz = (size_t)M * K * sizeof(float);
    size_t y_sz = (size_t)M * N * sizeof(float);
    void  *dw = jko_gpu_alloc_uma(e->gpu, w_sz);
    float *dx = jko_gpu_alloc_uma(e->gpu, x_sz);
    float *dy = jko_gpu_alloc_uma(e->gpu, y_sz);
    if (!dw || !dx || !dy) {
        if (dw) jko_gpu_free(e->gpu, dw);
        if (dx) jko_gpu_free(e->gpu, dx);
        if (dy) jko_gpu_free(e->gpu, dy);
        return false;
    }
    memcpy(dw, w_ptr, w_sz);
    memcpy(dx, x, x_sz);
    if (is_f16) {
        struct { void *w; void *x; void *y; uint32_t N; uint32_t K; uint32_t M; } ka = { dw, dx, dy, N | 0x80000000u, K, M };
        uint32_t n_wg = ((N + 63) / 64) * ((M + 63) / 64);
        jko_gpu_enqueue_ex(e->gpu, &e->k_bf16_wmma, &ka, sizeof(ka), n_wg * 128, 128, true);
    } else {
        for (uint32_t c = 0; c < M; c += 8) {
            uint32_t cb = (M - c > 8) ? 8 : (M - c);
            struct { void *w; void *x; void *y; uint32_t N; uint32_t K; uint32_t B; } ka = {
                dw, dx + (size_t)c * K, dy + (size_t)c * N, N | 0x80000000u, K, cb
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_f16_batch, &ka, sizeof(ka), ((N + 3) / 4) * 128, 128, (c == 0));
        }
    }
    jko_gpu_flush_sync(e->gpu, NULL);
    memcpy(y, dy, y_sz);
    jko_gpu_free(e->gpu, dw);
    jko_gpu_free(e->gpu, dx);
    jko_gpu_free(e->gpu, dy);
    return true;
}

int jko_engine_attach_mmproj(jko_engine_t *e, const char *mmproj_gguf_path) {
    if (!e || !mmproj_gguf_path || !mmproj_gguf_path[0] || jko_engine_is_inkling2(e)) return -1;
    pthread_mutex_lock(&e->mu);
    jko_vision_t *v = jko_vision_open(mmproj_gguf_path);
    if (!v) { pthread_mutex_unlock(&e->mu); return -1; }
    jko_vision_set_gpu_gemm(v, vis_gpu_gemm_cb, e);
    if (e->vision) jko_vision_close(e->vision);
    e->vision = v;
    pthread_mutex_unlock(&e->mu);
    return 0;
}

const jko_vision_t *jko_engine_get_vision(const jko_engine_t *e) {
    return (e && !jko_engine_is_inkling2(e)) ? e->vision : NULL;
}

int jko_engine_encode_vision_rgb(jko_engine_t *e, const uint8_t *rgb, uint32_t w, uint32_t h,
                                 uint32_t *out_n_tokens, float **out_embeds) {
    if (!e || !rgb || !out_n_tokens || !out_embeds || jko_engine_is_inkling2(e)) return -1;
    pthread_mutex_lock(&e->mu);
    int rc = e->vision ? jko_vision_encode_rgb(e->vision, rgb, w, h, out_n_tokens, out_embeds) : -1;
    pthread_mutex_unlock(&e->mu);
    return rc;
}

void jko_engine_set_pending_image(jko_engine_t *e, const float *embeds, uint32_t n_tokens) {
    if (!e || jko_engine_is_inkling2(e)) return;
    pthread_mutex_lock(&e->mu);
    free(e->pending_img_embeds);
    e->pending_img_embeds = NULL;
    e->pending_img_tokens = 0;
    if (embeds && n_tokens > 0) {
        size_t nb = (size_t)n_tokens * Q4_D_MODEL * sizeof(float);
        e->pending_img_embeds = malloc(nb);
        if (e->pending_img_embeds) {
            memcpy(e->pending_img_embeds, embeds, nb);
            e->pending_img_tokens = n_tokens;
        }
    }
    uint32_t used_pages = e->kv_pool.num_pages - e->kv_pool.free_top;
    pthread_mutex_lock(&e->stats_mu);
    e->last_stats.kv_pages_used = used_pages;
    pthread_mutex_unlock(&e->stats_mu);
    pthread_mutex_unlock(&e->mu);
}

__attribute__((noinline))
static void engine_ckpt_xfer(jko_engine_t *e, bool save) {
    if (!e->ckpt_gdn_vram || !e->ckpt_ple_conv) return;
    const size_t conv_b = 8192ULL * 3 * sizeof(float);
    const size_t ssm_b  = 32ULL * 128 * 128 * sizeof(uint16_t);
    size_t off = 0;
    uint32_t gs = save ? e->gdn_slot : 0u;
    uint32_t ps = save ? e->ple_slot : 0u;
    for (uint32_t il = 0; il < Q4_N_LAYERS; il++) {
        if (e->layers[il].is_recr) {
            void *gc = e->gdn_conv_ring[il][gs], *cc = e->ckpt_gdn_vram + off; off += conv_b;
            void *gs_p = e->gdn_ssm_ring[il][gs], *cs = e->ckpt_gdn_vram + off; off += ssm_b;
            jko_gpu_copy_d2d(e->gpu, save ? cc : gc,   save ? gc : cc,   conv_b);
            jko_gpu_copy_d2d(e->gpu, save ? cs : gs_p, save ? gs_p : cs, ssm_b);
        }
    }
    void *pl = e->ple_conv_ring[ps];
    jko_gpu_copy_d2d(e->gpu, save ? e->ckpt_ple_conv : pl, save ? pl : e->ckpt_ple_conv, 9ULL * Q4_HC_DIM * sizeof(float));
    void *df_kv = (e->dflash && e->ckpt_df_kv_vram) ? jko_dflash2_kv_vram_ptr(e->dflash) : NULL;
    if (df_kv) {
        jko_gpu_copy_d2d(e->gpu, save ? e->ckpt_df_kv_vram : df_kv, save ? df_kv : e->ckpt_df_kv_vram, e->ckpt_df_kv_sz);
        if (!save) jko_dflash2_truncate(e->dflash, e->ckpt_pos);
    }
    if (save) {
        e->ckpt_pos   = e->pos;
        e->ckpt_valid = true;
    } else {
        e->pos       = e->ckpt_pos;
        e->gdn_slot  = 0;
        e->ple_slot  = 0;
        e->ring_back = 0;
        kv_session_truncate_pages(e, e->cur_session, e->ckpt_pos);
    }
}
static inline void engine_save_ckpt(jko_engine_t *e)    { engine_ckpt_xfer(e, true); }
static inline void engine_restore_ckpt(jko_engine_t *e) { engine_ckpt_xfer(e, false); }

__attribute__((noinline))
static uint32_t q4_match_live_prefix(jko_engine_t *e, uint32_t sid, const uint32_t *ptoks, int n_prompt) {
    q4_session_t *s = &e->sessions[sid];
    uint32_t max_m = (uint32_t)(n_prompt - 1);
    if (max_m > s->pos) max_m = s->pos;
    uint32_t mlen = 0;
    while (mlen < max_m && ptoks[mlen] == s->tok_hist[mlen]) mlen++;
    if (mlen == s->pos) return s->pos;
    if (mlen > 0 && s->pos - mlen <= s->ring_back) {
        uint32_t d = s->pos - mlen;
        e->gdn_slot  = s->gdn_slot  = (s->gdn_slot + Q4_RING - d) % Q4_RING;
        e->ple_slot  = s->ple_slot  = (s->ple_slot + Q4_RING - d) % Q4_RING;
        e->pos       = s->pos       = mlen;
        e->ring_back = s->ring_back = (s->ring_back > d) ? (s->ring_back - d) : 0u;
        kv_session_truncate_pages(e, sid, mlen);
        if (e->dflash) {
            if (e->max_sessions > 1) jko_dflash2_select_session(e->dflash, sid);
            jko_dflash2_truncate(e->dflash, mlen);
            s->df_ctx_len = mlen;
        }
        return mlen;
    }
    if (s->ckpt_valid && s->ckpt_pos > 0 && s->ckpt_pos <= mlen) {
        engine_restore_ckpt(e);
        s->pos = e->pos; s->gdn_slot = 0; s->ple_slot = 0; s->ring_back = 0;
        return s->ckpt_pos;
    }
    return 0;
}

// P2/P2b/P4 (v2.8.0): Shared Zero-VRAM Disambiguated Longest-Suffix Prompt Lookup (Qwen4 + Inkling 2 Mini!)
// When suf_buf == NULL, builds suffix [hist[hist_len-11..hist_len-1], suf_len(as anchor)] automatically!
__attribute__((noinline))
int jko_prompt_lookup_suf(
    const uint32_t *hist, uint32_t hist_len,
    const uint32_t *suf_buf, int suf_len,
    uint32_t eos_id, uint32_t im_end_id,
    uint32_t *out_draft, int max_draft, int l_min) {
    uint32_t tmp_suf[12];
    if (!suf_buf) {
        if (!hist || hist_len < (uint32_t)l_min) return 0;
        uint32_t anchor = (uint32_t)suf_len;
        int sl = (hist_len >= 11u) ? 12 : (int)(hist_len + 1u);
        for (int i = 0; i < sl - 1; i++) tmp_suf[i] = hist[hist_len - (uint32_t)(sl - 1 - i)];
        tmp_suf[sl - 1] = anchor;
        suf_buf = tmp_suf;
        suf_len = sl;
    }
    if (!hist || max_draft < 4 || l_min < 3 || suf_len < l_min || hist_len < (uint32_t)(l_min + 4)) return 0;
    int l_max = (suf_len < 12) ? suf_len : 12;
    if ((uint32_t)(l_max + 4) > hist_len) l_max = (int)hist_len - 4;
    uint32_t last_tok = suf_buf[suf_len - 1];
    for (int L = l_max; L >= l_min; L--) {
        uint32_t Lm1 = (uint32_t)(L - 1);
        const uint32_t *suf = suf_buf + (suf_len - L);
        size_t cmp_b = (size_t)Lm1 * sizeof(uint32_t);
        int found = -1;
        for (int m = (int)(hist_len - (uint32_t)L - 1u); m >= 0; m--) {
            if (hist[(uint32_t)m + Lm1] == last_tok && memcmp(hist + m, suf, cmp_b) == 0 && (uint32_t)m + (uint32_t)L + 4u <= hist_len) {
                found = m; break;
            }
        }
        if (found < 0) continue;
        uint32_t next0 = hist[(uint32_t)found + (uint32_t)L];
        if (next0 == eos_id || next0 == im_end_id) continue;
        // Disambiguation guard for short suffixes (L <= 7): reject if an earlier occurrence has a DIFFERENT continuation!
        if (L <= 7) {
            bool ambig = false;
            int lim_lo = (found > 6144) ? (found - 6144) : 0;
            for (int m = found - 1; m >= lim_lo; m--) {
                if (hist[(uint32_t)m + Lm1] == last_tok && memcmp(hist + m, suf, cmp_b) == 0 && hist[(uint32_t)m + (uint32_t)L] != next0) {
                    ambig = true; break;
                }
            }
            if (ambig) continue;
        }
        int nd = 0;
        uint32_t src = (uint32_t)found + (uint32_t)L;
        while (nd < max_draft && src + (uint32_t)nd < hist_len) {
            uint32_t tk = hist[src + (uint32_t)nd];
            if (tk == eos_id || tk == im_end_id) break;
            out_draft[nd++] = tk;
        }
        if (nd >= 4) return nd;
    }
    return 0;
}

__attribute__((noinline))
static int q4_try_plu_anchor(
    jko_engine_t *e, uint32_t anchor, uint32_t eos_id, uint32_t im_end_id,
    int rem, uint8_t plu_streak, uint8_t *io_cooldown,
    uint32_t *out_draft) {
    if (getenv("JKO_PLU_OFF") != NULL) return 0;
    if (*io_cooldown > 0) { (*io_cooldown)--; return 0; }
    int want_b = (plu_streak >= 3) ? 24 : ((plu_streak == 2) ? 16 : 8);
    int max_ctx_b = (int)(e->max_ctx - 1u - e->pos);
    if (want_b > max_ctx_b) want_b = max_ctx_b;
    int max_pd = rem - 1;
    if (max_pd > want_b - 1) max_pd = want_b - 1;
    if (max_pd < 4 || e->pos < 6u) return 0;
    return jko_prompt_lookup_suf(e->tok_hist, e->pos, NULL, (int)anchor, eos_id, im_end_id, out_draft, max_pd, 9);
}

// P2b/P8 (v2.8.0 + v2.11.0): Hybrid DFlash2 -> Prompt-Lookup Tail Extension (7-tok DFlash2-confirmed prefix -> B=16/24!)
__attribute__((noinline))
static uint32_t q4_try_plu_extend(
    jko_engine_t *e, uint32_t *cand, uint32_t *draft, int *io_ndraft, uint32_t B,
    uint32_t eos_id, uint32_t im_end_id, int rem, uint8_t plu_streak, uint8_t cooldown) {
    if (getenv("JKO_PLU_OFF") != NULL || cooldown > 0 || B < 5u) return B;
    int want_b = (plu_streak >= 2) ? 24 : 16;
    if ((int)B >= want_b) return B;
    int max_ctx_b = (int)(e->max_ctx - 1u - e->pos);
    if (want_b > max_ctx_b) want_b = max_ctx_b;
    if (want_b > rem) want_b = rem;
    int ext_max = want_b - (int)B;
    if (ext_max < 2) return B;
    uint32_t ext_buf[Q4_PLU_MAX_B];
    int n_ext = jko_prompt_lookup_suf(e->tok_hist, e->pos, cand, (int)B, eos_id, im_end_id, ext_buf, ext_max, 7);
    if (n_ext < 2) return B;
    for (int k = 0; k < n_ext; k++) {
        draft[*io_ndraft + k] = ext_buf[k];
        cand[B + (uint32_t)k] = ext_buf[k];
    }
    *io_ndraft += n_ext;
    return B + (uint32_t)n_ext;
}

// P1 (v2.8.0): Zero-VRAM Sparse Strided 9-Slot Ring Commit (exact O(1) for B<=8, 1, B, k*s; 1..4-tok replay otherwise!)
__attribute__((noinline))
static void q4_ring_commit_sparse(
    jko_engine_t *e, const uint32_t *cand, uint32_t base_pos,
    uint32_t B, uint32_t n_commit, uint64_t *io_gns) {
    if (B <= 8u) {
        e->gdn_slot = (e->gdn_slot + n_commit) % Q4_RING;
        e->ple_slot = (e->ple_slot + n_commit) % Q4_RING;
        e->pos      = base_pos + n_commit;
        uint32_t nb = e->ring_back + n_commit, lim = (Q4_RING - 1u) - (B - n_commit);
        e->ring_back = (nb < lim) ? nb : lim;
        return;
    }
    uint32_t s = (B + 7u) >> 3;
    uint32_t k_slot = 1u, n_ckpt = 1u;
    if (n_commit == B) {
        k_slot = 8u; n_ckpt = B;
    } else if (n_commit > 1u) {
        uint32_t q = n_commit / s;
        if (q >= 2u && q <= 7u) { k_slot = q; n_ckpt = q * s; }
    }
    e->gdn_slot  = (e->gdn_slot + k_slot) % Q4_RING;
    e->ple_slot  = (e->ple_slot + k_slot) % Q4_RING;
    e->pos       = base_pos + n_ckpt;
    e->ring_back = 0;
    if (n_ckpt < n_commit) {
        uint64_t gns_fix = 0;
        q4_forward_batch(e, cand + n_ckpt, n_commit - n_ckpt, false, false, true, NULL, &gns_fix);
        if (io_gns) *io_gns += gns_fix;
    }
}

__attribute__((noinline))
static void q4_branch_b_kv_compact(jko_engine_t *e, uint32_t base_pos, uint32_t branch_split, uint32_t n_acc) {
    bool first_qsa = true;
    for (uint32_t il = 0; il < Q4_N_LAYERS; il++) {
        if (!e->layers[il].is_recr) {
            struct { void *kc; void *vc; void *ks; void *vs; void *pt; uint32_t bp; uint32_t bs; uint32_t cnt; } ka_kv = {
                e->kv_pool.k_pool[il], e->kv_pool.v_pool[il],
                kv_sc_arg(&e->kv_pool, e->kv_pool.k_scale[il]),
                kv_sc_arg(&e->kv_pool, e->kv_pool.v_scale[il]),
                e->cur_page_table, base_pos, branch_split, n_acc
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_qsa_kv_copy, &ka_kv, sizeof(ka_kv), 128, 128, first_qsa);
            first_qsa = false;
        }
    }
}

// Wave 2 (Exp W2-2): Shared confidence-gated DDTree 2-branch batch builder (saves ~2.5 KB in libjaikooo.so!)
__attribute__((noinline))
__attribute__((noinline))
static uint32_t q4_commit_branch_b(
    jko_engine_t *e, uint32_t base_pos, uint32_t branch_split,
    const uint32_t *draft_b, uint32_t n_acc) {
    uint32_t n_commit = n_acc + 1u;
    for (uint32_t k = 0; k < n_acc; k++) {
        if (base_pos + 1u + k < e->max_ctx) e->tok_hist[base_pos + 1u + k] = draft_b[k];
    }
    e->gdn_slot  = (e->gdn_slot + branch_split + n_acc) % Q4_RING;
    e->ple_slot  = (e->ple_slot + branch_split + n_acc) % Q4_RING;
    e->pos       = base_pos + n_commit;
    e->ring_back = (n_acc > 1u) ? (n_acc - 1u) : 0u;
    q4_branch_b_kv_compact(e, base_pos, branch_split, n_acc);
    return n_commit;
}

static uint32_t engine_build_ddtree_batch(
    uint32_t anchor, const uint32_t *draft, const float *dprobs, int *io_ndraft,
    const uint32_t *draft_b, const float *dprobs_b, int n_b_raw,
    bool ddtree_on, float conf_th, float ddt_p1, float ddt_p2, int ddt_maxb, int rem,
    uint32_t *cand, uint32_t *out_bs, int *out_kb) {
    int n_draft = *io_ndraft;
    if (conf_th > 0.0f && n_draft > 1) {
        float pcum = 1.0f;
        int keep = 1;
        for (int k = 0; k < n_draft; k++) {
            pcum *= dprobs[k];
            keep = k + 1;
            if (pcum < conf_th) break;
        }
        n_draft = keep;
    }
    cand[0] = anchor;
    uint32_t branch_split = 0;
    int k_b = 0;
    if (ddtree_on && n_b_raw >= 1 && dprobs[0] < ddt_p1 && dprobs_b[0] >= ddt_p2) {
        int max_kb = ddt_maxb;
        if (max_kb > n_b_raw) max_kb = n_b_raw;
        if (max_kb > rem - 1) max_kb = rem - 1;
        if (max_kb < 1) max_kb = 1;
        k_b = 1;
        if (max_kb > 1) {
            float pcum_b = dprobs_b[0];
            for (int k = 1; k < max_kb; k++) {
                pcum_b *= dprobs_b[k];
                if (pcum_b >= conf_th * 0.45f) k_b = k + 1;
                else break;
            }
        }
        int max_ka = Q4_MAX_B - 1 - k_b;
        int k_a = (n_draft > max_ka) ? max_ka : n_draft;
        n_draft = k_a;
        for (int k = 0; k < k_a; k++) cand[1 + k] = draft[k];
        branch_split = (uint32_t)(1 + k_a);
        for (int k = 0; k < k_b; k++) cand[branch_split + k] = draft_b[k];
    } else {
        for (int k = 0; k < n_draft; k++) cand[k + 1] = draft[k];
    }
    *io_ndraft = n_draft;
    *out_bs    = branch_split;
    *out_kb    = k_b;
    return (branch_split > 0) ? (branch_split + (uint32_t)k_b) : (uint32_t)(n_draft + 1);
}

// P2/P2b/P8 (v2.8.0): Shared Hybrid PLU + DFlash2 DDTree draft builder (reused by generate_session & cbatch_worker!)
__attribute__((noinline))
static uint32_t q4_prepare_spec_batch(
    jko_engine_t *e, const float *inj_ptr, uint32_t inj_sp, uint32_t inj_b, uint32_t inj_bs,
    uint32_t anchor, uint32_t eos_id, uint32_t im_end_id, int rem, int k_want,
    bool plu_on, uint8_t plu_streak, uint8_t *io_plu_cd,
    bool ddtree_on, float ddt_p1, float ddt_p2, int ddt_maxb,
    uint32_t *cand, uint32_t *draft, uint32_t *draft_b,
    int *out_ndraft, uint32_t *out_bs, int *out_kb, bool *out_used_plu) {
    *out_bs = 0;
    *out_kb = 0;
    *out_used_plu = false;
    int n_draft = 0;
    if (plu_on) {
        n_draft = q4_try_plu_anchor(e, anchor, eos_id, im_end_id, rem, plu_streak, io_plu_cd, draft);
        if (n_draft >= 4) {
            *out_used_plu = true;
            if (inj_ptr && inj_b > 0) {
                jko_dflash2_enqueue_inject_split(e->dflash, inj_ptr, inj_sp, inj_b, inj_bs);
            }
            cand[0] = anchor;
            for (int k = 0; k < n_draft; k++) cand[1 + k] = draft[k];
            *out_ndraft = n_draft;
            return (uint32_t)(n_draft + 1);
        }
    }
    float dprobs[8], dprobs_b[4];
    int max_d = rem - 1;
    if (max_d > k_want) max_d = k_want;
    int n_b_raw = 0;
    n_draft = jko_dflash2_inject_and_draft_tree(
        e->dflash, inj_ptr, inj_sp, inj_b, inj_bs, anchor, e->pos,
        draft, dprobs, max_d,
        ddtree_on ? draft_b : NULL, ddtree_on ? dprobs_b : NULL, 3, &n_b_raw);
    float conf_th = 0.35f;
    const char *ec = getenv("JKO_CONF_K");
    if (ec && ec[0]) conf_th = (float)atof(ec);
    uint32_t B = engine_build_ddtree_batch(
        anchor, draft, dprobs, &n_draft, draft_b, dprobs_b, n_b_raw,
        ddtree_on, conf_th, ddt_p1, ddt_p2, ddt_maxb, rem,
        cand, out_bs, out_kb);
    if (plu_on && *out_bs == 0 && n_draft >= 4) {
        uint32_t B2 = q4_try_plu_extend(e, cand, draft, &n_draft, B, eos_id, im_end_id, rem, plu_streak, *io_plu_cd);
        if (B2 > B) { B = B2; *out_used_plu = true; }
    }
    *out_ndraft = n_draft;
    return B;
}

// Wave 2 (Exp S1/S2): Exact lossless stochastic sampling for speculative verify slot
static uint32_t engine_sample_spec_slot(
    jko_engine_t *e, uint32_t slot, uint32_t base_pos, uint32_t k_step,
    const uint32_t *branch_b_toks) {
    if (!e->host_logits) e->host_logits = jko_gpu_alloc_uma(e->gpu, (size_t)Q4_VOCAB * sizeof(float));
    if (!e->host_logits) return e->am_out_ids[slot];
    jko_gpu_copy_d2h(e->gpu, e->host_logits, e->logits + (size_t)slot * Q4_VOCAB, (size_t)Q4_VOCAB * sizeof(float));
    uint32_t rec_buf[64];
    const uint32_t *rec = NULL;
    uint32_t rec_n = 0;
    if (e->sample_cfg.repeat_penalty > 1.001f) {
        if (!branch_b_toks || k_step == 0) {
            uint32_t end = base_pos + 1 + k_step;
            if (end > e->max_ctx) end = e->max_ctx;
            rec_n = (end < 64) ? end : 64;
            rec   = (rec_n > 0) ? (e->tok_hist + end - rec_n) : NULL;
        } else {
            uint32_t pre_end = base_pos + 1;
            if (pre_end > e->max_ctx) pre_end = e->max_ctx;
            uint32_t take_b = (k_step < 64) ? k_step : 64;
            uint32_t take_p = (64 - take_b < pre_end) ? (64 - take_b) : pre_end;
            if (take_p > 0) memcpy(rec_buf, e->tok_hist + pre_end - take_p, (size_t)take_p * sizeof(uint32_t));
            for (uint32_t j = 0; j < take_b; j++) rec_buf[take_p + j] = branch_b_toks[k_step - take_b + j];
            rec_n = take_p + take_b;
            rec   = rec_buf;
        }
    }
    return jko_sample_logits(e->host_logits, Q4_VOCAB, rec, rec_n, &e->sample_cfg, &e->rng_state);
}

int jko_engine_generate(
    jko_engine_t    *e,
    const char      *prompt,
    int              max_tokens,
    bool             use_chat_template,
    bool             enable_thinking,
    jko_token_cb_t   cb,
    void            *cb_user,
    jko_gen_stats_t *out_stats) {
    return jko_engine_generate_session(e, NULL, prompt, max_tokens, use_chat_template, enable_thinking, cb, cb_user, out_stats);
}

__attribute__((noinline))
int jko_engine_generate_tokens_ex(
    jko_engine_t         *e,
    const char           *session_id,
    const uint32_t       *in_prompt_toks,
    int                   n_prompt,
    int                   max_tokens,
    const jko_req_opts_t *opts,
    jko_token_cb_t        cb,
    void                 *cb_user,
    jko_gen_stats_t      *out_stats) {

    if (!e || !in_prompt_toks || n_prompt <= 0 || max_tokens <= 0) return -1;
    if (jko_engine_is_inkling2(e)) {
        return jko_ink_generate_tokens_ex(e, session_id, in_prompt_toks, n_prompt, max_tokens, opts, cb, cb_user, out_stats);
    }

    // Compile any per-request JSON schema off-lock on the heap (jko_js_schema_t is ~200 KiB)
    jko_js_schema_t *req_schema = NULL;
    int sc_rc = jko_req_scope_compile_schema(opts, jko_js_compile_shared, &req_schema);
    if (sc_rc != 0) {
        return sc_rc;
    }

    int max_p = (e->max_ctx > 16) ? (int)(e->max_ctx - 16) : 1;
    if (n_prompt > max_p) n_prompt = max_p;

    uint32_t *prompt_toks = malloc((size_t)e->max_ctx * sizeof(uint32_t));
    if (!prompt_toks) {
        free(req_schema);
        return -1;
    }
    memcpy(prompt_toks, in_prompt_toks, (size_t)n_prompt * sizeof(uint32_t));

    if (e->cb_started) jko_cb_gate_sync_enter(&e->cb_gate);
    pthread_mutex_lock(&e->mu);

    jko_req_scope_t req_scope;
    jko_req_scope_enter(&req_scope, opts, req_schema, jko_js_reset_shared,
                        &e->js_active, &e->js_pda, &e->sample_cfg, &e->stochastic_active,
                        &e->rng_state, &e->pending_img_embeds, &e->pending_img_tokens, &e->pending_img_base_pos);

    if ((e->pending_img_tokens > 0 && n_prompt + (int)e->pending_img_tokens + 16 >= (int)e->max_ctx) ||
        (e->js_active && !e->host_logits &&
         (e->host_logits = jko_gpu_alloc_uma(e->gpu, (size_t)Q4_VOCAB * sizeof(float))) == NULL)) {
        jko_req_scope_leave(&req_scope, jko_js_reset_shared, &e->js_schema,
                            &e->js_active, &e->js_pda, &e->sample_cfg, &e->stochastic_active,
                            &e->rng_state, &e->pending_img_embeds, &e->pending_img_tokens, &e->pending_img_base_pos);
        pthread_mutex_unlock(&e->mu);
        if (e->cb_started) jko_cb_gate_sync_exit(&e->cb_gate);
        free(prompt_toks);
        free(req_schema);
        return -1;
    }

    engine_select_session(e, session_id);
    if (e->dflash) jko_dflash2_reset_timing(e->dflash);

    uint64_t t_pre0 = jko_now_ns();
    uint32_t next_tok = 0;
    e->stochastic_active = (e->sample_cfg.temperature > 0.0f || e->sample_cfg.repeat_penalty > 1.001f);
    e->rng_state = e->sample_cfg.seed ? e->sample_cfg.seed : (t_pre0 ^ 0x9E3779B97F4A7C15ULL);
    const bool use_spec = (e->dflash != NULL) && (!e->js_active || !e->stochastic_active) && (!e->stochastic_active || getenv("JKO_NO_STOCH_SPEC") == NULL);
    if (e->js_active && !req_schema) jko_js_pda_reset(&e->js_pda, &e->js_schema);

    // Stage 4: Zero-Copy Multi-Turn GDN+QSA+PLE+DFlash2 Prefix State Cache Lookup!
    const bool stateless = (opts && opts->stateless);
    uint32_t cached_prefix = 0;
    bool cache_enabled = !stateless && (getenv("JKO_NO_PREFIX_CACHE") == NULL) && (e->pending_img_tokens == 0);
    if (cache_enabled && e->prefix_cache_valid && e->pos > 0) {
        engine_save_active_session(e);
        cached_prefix = q4_match_live_prefix(e, e->cur_session, prompt_toks, n_prompt);
        if (cached_prefix == 0) jko_engine_reset(e);
    } else {
        jko_engine_reset(e);
    }

    if (e->pending_img_tokens > 0) {
        // Inject soft vision token placeholders right after the first user header (at pos 10 or 0)
        int ins = (n_prompt > 8) ? 8 : 0;
        memmove(prompt_toks + ins + e->pending_img_tokens, prompt_toks + ins,
                (size_t)(n_prompt - ins) * sizeof(uint32_t));
        for (uint32_t k = 0; k < e->pending_img_tokens; k++) prompt_toks[ins + (int)k] = 0;
        e->pending_img_base_pos = (uint32_t)ins;
        n_prompt += (int)e->pending_img_tokens;
    }

    uint32_t pre_cap = (e->layers[0].ffn_gate_exps.sc != NULL) ? Q4_PREFILL_B : Q4_DENSE_B;
    uint32_t prefill_b = pre_cap; // v2.9.0 Wave Q6: Hybrid B=8192 MoE + sb=1024 MALL-hot Dense!
    const char *env_pb = getenv("JKO_PREFILL_B");
    if (env_pb) {
        uint32_t v = (uint32_t)atoi(env_pb);
        if (v >= 1 && v <= pre_cap) prefill_b = v;
    }
    int idx = (int)cached_prefix;
    int df_swa_start = (n_prompt > 2048) ? (n_prompt - 2048) : 0;
    bool prof_pre = (getenv("JKO_PROF_PREFILL") != NULL);
    int  pre_chunk_i = 0;
    bool use_async_ple = (getenv("JKO_NO_EXP_A3") == NULL) && ((n_prompt - idx) > (int)prefill_b);
    if (use_async_ple) {
        for (int p = idx; p < n_prompt && p < (int)e->max_ctx; p++) e->tok_hist[p] = prompt_toks[p];
        if (!e->res_hc_uma_bg || !e->ple_emb_bg) use_async_ple = false;
    }
    q4_bg_ple_req_t bg_req;
    e->bg_ple_active = false;
    while (idx < n_prompt) {
        uint32_t chunk = (uint32_t)(n_prompt - idx);
        if (chunk > prefill_b) chunk = prefill_b;
        bool is_last = (idx + (int)chunk == n_prompt);
        bool need_df = use_spec && (idx + (int)chunk > df_swa_start);
        uint32_t preds[Q4_PREFILL_B];
        uint32_t start_pos = e->pos;
        if (e->bg_ple_active) {
            pthread_join(e->bg_ple_thr, NULL);
            e->bg_ple_active = false;
            float *tmp_r = e->res_hc_uma; e->res_hc_uma = e->res_hc_uma_bg; e->res_hc_uma_bg = tmp_r;
            float *tmp_p = e->ple_emb;    e->ple_emb    = e->ple_emb_bg;    e->ple_emb_bg    = tmp_p;
            e->skip_ple_embed = true;
        }
        // Kick off CPU PLE embed for chunk c+1 while GPU runs chunk c!
        if (use_async_ple && !is_last) {
            int next_idx = idx + (int)chunk;
            uint32_t next_chunk = (uint32_t)(n_prompt - next_idx);
            if (next_chunk > prefill_b) next_chunk = prefill_b;
            // First ensure current chunk c is embedded if c==0 before spawning bg!
            if (!e->skip_ple_embed) {
                q4_run_ple_embed(e, prompt_toks + idx, start_pos, chunk, e->res_hc_uma, e->ple_emb);
                e->skip_ple_embed = true;
            }
            bg_req = (q4_bg_ple_req_t){
                e, prompt_toks + next_idx, start_pos + chunk, next_chunk, e->res_hc_uma_bg, e->ple_emb_bg
            };
            if (pthread_create(&e->bg_ple_thr, NULL, q4_bg_ple_launcher, &bg_req) == 0) {
                e->bg_ple_active = true;
            }
        }
        bool do_p = prof_pre && ((pre_chunk_i == 0 && chunk == prefill_b) || (prof_pre && atoi(getenv("JKO_PROF_PREFILL")) >= 2));
        if (do_p) {
            e->prof_hc_ns = e->prof_gdn_gemv_ns = e->prof_gdn_core_ns = 0;
            e->prof_qsa_gemv_ns = e->prof_qsa_core_ns = e->prof_moe_route_ns = 0;
            e->prof_moe_exps_ns = e->prof_moe_fwht_ns = e->prof_shexp_ns = e->prof_lmhead_ns = 0;
            e->profile_one = true;
        }
        uint64_t tc0 = jko_now_ns();
        uint64_t cgns = 0;
        q4_forward_batch(e, prompt_toks + idx, chunk, is_last, need_df, true, preds, &cgns);
        uint64_t tc1 = jko_now_ns();
        if (do_p) {
            e->profile_one = false;
            fprintf(stderr, "[PROF B=%u] w=%.1f g=%.1f | hc=%.1f gdn=%.1f/%.1f qsa=%.1f/%.1f moe=%.1f/%.1f/%.1f/%.1f\n",
                chunk, (tc1 - tc0)/1e6, cgns/1e6, e->prof_hc_ns/1e6,
                e->prof_gdn_gemv_ns/1e6, e->prof_gdn_core_ns/1e6,
                e->prof_qsa_gemv_ns/1e6, e->prof_qsa_core_ns/1e6,
                e->prof_moe_route_ns/1e6, e->prof_moe_exps_ns/1e6,
                e->prof_moe_fwht_ns/1e6, e->prof_shexp_ns/1e6);
        }
        pre_chunk_i++;
        if (need_df) {
            uint32_t c_start = (idx < df_swa_start) ? (uint32_t)(df_swa_start - idx) : 0;
            if (c_start < chunk) {
                jko_dflash2_inject_vram(
                    e->dflash,
                    e->dflash_taps + (size_t)c_start * (5ULL * Q4_D_MODEL),
                    start_pos + c_start,
                    chunk - c_start);
            }
        }
        if (is_last) next_tok = preds[chunk - 1];
        idx += (int)chunk;
    }
    free(prompt_toks);
    if (opts) {
        e->pending_img_embeds   = NULL;
        e->pending_img_tokens   = 0;
        e->pending_img_base_pos = 0;
    } else if (e->pending_img_embeds) {
        free(e->pending_img_embeds);
        e->pending_img_embeds = NULL;
        e->pending_img_tokens = 0;
    }
    if (cache_enabled && n_prompt >= 128) {
        // Save post-prefill VRAM checkpoint for multi-turn branching/edits (~0.4 ms D2D)!
        engine_save_ckpt(e);
    }
    uint64_t t_pre1 = jko_now_ns();

    uint64_t t_dec0 = jko_now_ns();
    uint64_t gpu_dec_ns = 0;
    uint64_t spec_steps = 0, spec_committed = 0;
    int n_gen = 0;
    char dec_buf[256];
    const uint32_t eos_id    = jko_tok_eos(e->tok);
    const uint32_t im_end_id = jko_tok_im_end(e->tok);
    bool stopped = false;

    if (next_tok == eos_id || next_tok == im_end_id) {
        stopped = true;
    } else {
        jko_tokenizer_decode(e->tok, next_tok, dec_buf, sizeof(dec_buf));
        if (e->js_active) {
            jko_js_pda_feed(&e->js_pda, dec_buf, strlen(dec_buf));
            if (e->js_pda.done) stopped = true;
        }
        if (cb && !cb(dec_buf, next_tok, cb_user)) stopped = true;
        n_gen++;
    }

    // Adaptive-K Speculative Controller (Stage 2: 100% lossless, guarantees >= M=1 speed floor on hard prose!)
    double   al_ema       = 3.8;
    int      m1_cooldown  = 0;
    bool     probing      = false;
    bool     adaptive_on  = (getenv("JKO_NO_ADAPTIVE") == NULL);
    float   *m1_taps      = use_spec ? e->m1_taps : NULL;
    uint32_t m1_tap_cnt   = 0;
    uint32_t m1_tap_start = 0;
    uint32_t pend_inj_pos = 0;
    uint32_t pend_inj_cnt = 0;
    uint32_t pend_inj_bs  = 0;
    const bool ddtree_on  = (getenv("JKO_NO_DDTREE") == NULL) && !e->js_active;
    float ddt_p1 = 0.78f, ddt_p2 = 0.10f;
    int   ddt_maxb = 3;
    if (getenv("JKO_DDTREE_P1"))   ddt_p1   = (float)atof(getenv("JKO_DDTREE_P1"));
    if (getenv("JKO_DDTREE_P2"))   ddt_p2   = (float)atof(getenv("JKO_DDTREE_P2"));
    if (getenv("JKO_DDTREE_MAXB")) ddt_maxb = atoi(getenv("JKO_DDTREE_MAXB"));
    uint8_t  plu_streak   = 0;
    uint8_t  plu_cooldown = 0;
    const bool plu_on     = !e->js_active && !e->stochastic_active;

    while (!stopped && n_gen < max_tokens && e->pos + Q4_PLU_MAX_B < e->max_ctx) {
        int rem = max_tokens - n_gen;
        if (use_spec && rem >= 2 && (!adaptive_on || m1_cooldown == 0)) {
            const float *inj_ptr = NULL;
            uint32_t inj_sp = 0, inj_b = 0, inj_bs = 0;
            if (m1_tap_cnt > 0) {
                inj_ptr = m1_taps; inj_sp = m1_tap_start; inj_b = m1_tap_cnt;
                m1_tap_cnt = 0;
            } else if (pend_inj_cnt > 0) {
                inj_ptr = e->dflash_taps; inj_sp = pend_inj_pos; inj_b = pend_inj_cnt; inj_bs = pend_inj_bs;
                pend_inj_cnt = 0; pend_inj_bs = 0;
            }
            int n_draft = 0, k_b = 0;
            uint32_t cand[Q4_PLU_MAX_B], preds[Q4_PLU_MAX_B], draft[Q4_PLU_MAX_B], draft_b[4];
            uint32_t branch_split = 0;
            bool     used_plu = false;
            int      k_want = (adaptive_on && probing) ? 5 : 7;
            uint32_t B = q4_prepare_spec_batch(
                e, inj_ptr, inj_sp, inj_b, inj_bs,
                next_tok, eos_id, im_end_id, rem, k_want,
                plu_on, plu_streak, &plu_cooldown,
                ddtree_on, ddt_p1, ddt_p2, ddt_maxb,
                cand, draft, draft_b, &n_draft, &branch_split, &k_b, &used_plu);

            uint64_t gns = 0;
            uint32_t base_pos = e->pos;
            e->branch_split = branch_split;
            q4_forward_batch(e, cand, B, true, true, false, preds, &gns);
            e->branch_split = 0;
            gpu_dec_ns += gns;

            int      n_acc = 0;
            uint32_t y0 = e->js_active
                ? engine_verify_schema_slot(e, 0, preds[0])
                : (e->stochastic_active ? engine_sample_spec_slot(e, 0, base_pos, 0, NULL) : preds[0]);
            uint32_t bonus = y0;
            uint32_t n_commit = 1;
            const uint32_t *acc_toks = draft;
            bool js_finished_now = false;
            bool branch_b_won = (!e->js_active && branch_split > 0 && y0 != draft[0] && y0 == draft_b[0]);
            if (branch_b_won) {
                n_acc = 1;
                for (;;) {
                    uint32_t yk = e->stochastic_active
                        ? engine_sample_spec_slot(e, branch_split + (uint32_t)n_acc - 1, base_pos, (uint32_t)n_acc, draft_b)
                        : preds[branch_split + n_acc - 1];
                    if (n_acc < k_b && yk == draft_b[n_acc]) { n_acc++; continue; }
                    bonus = yk;
                    break;
                }
                n_commit = q4_commit_branch_b(e, base_pos, branch_split, draft_b, (uint32_t)n_acc);
                acc_toks = draft_b;
                pend_inj_pos = base_pos;
                pend_inj_cnt = n_commit;
                pend_inj_bs  = branch_split;
            } else {
                uint32_t yk = y0;
                if (e->js_active) {
                    for (;;) {
                        if (yk == eos_id || yk == im_end_id) break;
                        jko_tokenizer_decode(e->tok, yk, dec_buf, sizeof(dec_buf));
                        jko_js_pda_feed(&e->js_pda, dec_buf, strlen(dec_buf));
                        if (e->js_pda.done) { js_finished_now = true; break; }
                        if (n_acc < n_draft && yk == draft[n_acc]) {
                            n_acc++;
                            yk = engine_verify_schema_slot(e, (uint32_t)n_acc, preds[n_acc]);
                        } else {
                            break;
                        }
                    }
                } else {
                    while (n_acc < n_draft && yk == draft[n_acc]) {
                        n_acc++;
                        yk = e->stochastic_active
                            ? engine_sample_spec_slot(e, (uint32_t)n_acc, base_pos, (uint32_t)n_acc, NULL)
                            : preds[n_acc];
                    }
                }
                bonus    = yk;
                n_commit = (uint32_t)(n_acc + 1);
                q4_ring_commit_sparse(e, cand, base_pos, B, n_commit, &gpu_dec_ns);
                pend_inj_pos = base_pos;
                pend_inj_cnt = n_commit;
                pend_inj_bs  = 0;
                if (used_plu) {
                    if ((B <= 8u && n_acc >= 7) || (B > 8u && n_acc >= 12)) { if (plu_streak < 4) plu_streak++; }
                    else { plu_streak = 0; if (n_acc < 3) plu_cooldown = 2; }
                }
            }
            spec_steps++;
            spec_committed += n_commit;

            if (adaptive_on) {
                if (probing) {
                    probing = false;
                    if (n_commit >= 3) al_ema = 3.2;
                    else               m1_cooldown = 20;
                } else {
                    al_ema = 0.60 * al_ema + 0.40 * (double)n_commit;
                    double thresh = e->stochastic_active ? 1.70 : ((e->pos >= 2048) ? 2.35 : 2.15);
                    if (spec_steps >= 2 && al_ema < thresh) m1_cooldown = 16;
                }
            }

            for (int k = 0; k < n_acc && !stopped && n_gen < max_tokens; k++) {
                uint32_t tk = acc_toks[k];
                if (tk == eos_id || tk == im_end_id) { stopped = true; break; }
                jko_tokenizer_decode(e->tok, tk, dec_buf, sizeof(dec_buf));
                if (cb && !cb(dec_buf, tk, cb_user)) { stopped = true; break; }
                n_gen++;
            }
            if (!stopped && n_gen < max_tokens) {
                if (bonus == eos_id || bonus == im_end_id) {
                    stopped = true;
                } else {
                    jko_tokenizer_decode(e->tok, bonus, dec_buf, sizeof(dec_buf));
                    if (cb && !cb(dec_buf, bonus, cb_user)) stopped = true;
                    n_gen++;
                    next_tok = bonus;
                    if (js_finished_now) stopped = true;
                }
            }
        } else {
            if (use_spec && pend_inj_cnt > 0) {
                jko_dflash2_inject_vram_split(e->dflash, e->dflash_taps, pend_inj_pos, pend_inj_cnt, pend_inj_bs);
                pend_inj_cnt = 0; pend_inj_bs = 0;
            }
            uint32_t pred = 0;
            uint64_t gns  = 0;
            uint32_t cur_pos = e->pos;
            bool do_prof  = (!use_spec && n_gen == max_tokens - 1 && max_tokens >= 8);
            e->profile_one = do_prof;
            q4_forward_batch(e, &next_tok, 1, true, use_spec, true, &pred, &gns);
            e->profile_one = false;
            if (!do_prof) gpu_dec_ns += gns;

            if (use_spec && m1_taps) {
                if (m1_tap_cnt == 0) m1_tap_start = cur_pos;
                jko_gpu_copy_d2d(e->gpu, m1_taps + (size_t)m1_tap_cnt * (5ULL * Q4_D_MODEL), e->dflash_taps, 5ULL * Q4_D_MODEL * sizeof(float));
                m1_tap_cnt++;
                if (m1_tap_cnt == 8) {
                    jko_dflash2_inject_vram(e->dflash, m1_taps, m1_tap_start, 8);
                    m1_tap_cnt = 0;
                }
                if (m1_cooldown > 0) {
                    m1_cooldown--;
                    if (m1_cooldown == 0) probing = true;
                }
            }

            if (pred == eos_id || pred == im_end_id) {
                stopped = true;
            } else {
                jko_tokenizer_decode(e->tok, pred, dec_buf, sizeof(dec_buf));
                if (e->js_active) {
                    jko_js_pda_feed(&e->js_pda, dec_buf, strlen(dec_buf));
                    if (e->js_pda.done) stopped = true;
                }
                if (cb && !cb(dec_buf, pred, cb_user)) stopped = true;
                n_gen++;
                next_tok = pred;
            }
        }
    }
    if (use_spec && pend_inj_cnt > 0) {
        jko_dflash2_inject_vram_split(e->dflash, e->dflash_taps, pend_inj_pos, pend_inj_cnt, pend_inj_bs);
    }
    if (use_spec && m1_tap_cnt > 0) {
        jko_dflash2_inject_vram(e->dflash, m1_taps, m1_tap_start, m1_tap_cnt);
    }
    e->prefix_cache_valid = true;
    e->sessions[e->cur_session].pos = e->pos;
    e->sessions[e->cur_session].prefix_cache_valid = true;
    e->sessions[e->cur_session].ckpt_valid = e->ckpt_valid;
    e->sessions[e->cur_session].ckpt_pos = e->ckpt_pos;
    uint64_t t_dec1 = jko_now_ns();

    double pre_ms  = (double)(t_pre1 - t_pre0) / 1e6;
    double dec_s   = (double)(t_dec1 - t_dec0) / 1e9;
    int    dec_cnt = (n_gen > 1) ? (n_gen - 1) : 1;
    double dec_tps = (dec_s > 0.0) ? ((double)dec_cnt / dec_s) : 0.0;
    double gpu_ms  = ((double)gpu_dec_ns / 1e6) / (double)dec_cnt;
    double al      = (spec_steps > 0) ? ((double)spec_committed / (double)spec_steps) : 1.0;

    double df_draft_ms = 0.0, df_inject_ms = 0.0;
    if (e->dflash) jko_dflash2_get_timing(e->dflash, &df_draft_ms, &df_inject_ms);
    double watts = jko_sys_read_watts();

    jko_gen_stats_t st = e->last_stats;
    st.prompt_tokens      = n_prompt;
    st.generated_tokens   = n_gen;
    st.context_pos        = e->pos;
    st.context_exhausted  = !stopped && e->pos + Q4_PLU_MAX_B >= e->max_ctx;
    st.prefix_cached_toks = cached_prefix;
    st.prefill_ms         = pre_ms;
    st.ttft_ms            = pre_ms;
    st.decode_s           = dec_s;
    st.decode_tps         = dec_tps;
    st.gpu_ms_per_tok     = gpu_ms;
    st.eff_gbs            = (gpu_ms > 0.0) ? (e->active_mb_m1 / gpu_ms) : 0.0;
    st.spec_accept_len    = al;
    st.spec_verify_steps  = spec_steps;
    st.spec_accepted_toks = spec_committed;
    st.dflash_draft_ms    = df_draft_ms;
    st.dflash_inject_ms   = df_inject_ms;
    st.rss_mib            = jko_sys_read_rss_mib();
    st.watts              = (watts > 0.0) ? watts : 0.0;
    st.max_ctx            = e->max_ctx;
    st.max_sessions       = e->max_sessions;
    st.kv_pages_total     = e->kv_pool.num_pages;
    st.kv_pages_used      = e->kv_pool.num_pages - e->kv_pool.free_top;
    pthread_mutex_lock(&e->stats_mu);
    e->last_stats = st;
    pthread_mutex_unlock(&e->stats_mu);
    if (out_stats) *out_stats = st;

    if (stateless) {
        jko_engine_reset(e);
        pthread_mutex_lock(&e->stats_mu);
        e->last_stats.kv_pages_used = e->kv_pool.num_pages - e->kv_pool.free_top;
        pthread_mutex_unlock(&e->stats_mu);
    }

    jko_req_scope_leave(&req_scope, jko_js_reset_shared, &e->js_schema,
                        &e->js_active, &e->js_pda, &e->sample_cfg, &e->stochastic_active,
                        &e->rng_state, &e->pending_img_embeds, &e->pending_img_tokens, &e->pending_img_base_pos);

    pthread_mutex_unlock(&e->mu);
    if (e->cb_started) jko_cb_gate_sync_exit(&e->cb_gate);
    free(req_schema);
    return n_gen;
}

__attribute__((noinline))
static int q4_encode_prompt_alloc(const jko_engine_t *e, const char *prompt, bool use_chat_template,
                                  bool enable_thinking, uint32_t **out_toks) {
    int max_p = (e->max_ctx > 16) ? (int)(e->max_ctx - 16) : 1;
    uint32_t *pt = malloc((size_t)e->max_ctx * sizeof(uint32_t));
    if (!pt) return -1;
    int n = use_chat_template
        ? jko_tokenizer_encode_chat_prompt(e->tok, false, enable_thinking, prompt, pt, max_p)
        : jko_tokenizer_encode(e->tok, prompt, pt, max_p);
    if (n <= 0) { free(pt); return -1; }
    *out_toks = pt;
    return n;
}

int jko_engine_generate_session(
    jko_engine_t    *e,
    const char      *session_id,
    const char      *prompt,
    int              max_tokens,
    bool             use_chat_template,
    bool             enable_thinking,
    jko_token_cb_t   cb,
    void            *cb_user,
    jko_gen_stats_t *out_stats) {

    if (!e || !prompt || max_tokens <= 0) return -1;
    if (jko_engine_is_inkling2(e)) {
        return jko_ink_generate_session(e, session_id, prompt, max_tokens, use_chat_template, enable_thinking, cb, cb_user, out_stats);
    }
    uint32_t *prompt_toks = NULL;
    int n_prompt = q4_encode_prompt_alloc(e, prompt, use_chat_template, enable_thinking, &prompt_toks);
    if (n_prompt <= 0) return -1;
    int rc = jko_engine_generate_tokens_ex(e, session_id, prompt_toks, n_prompt, max_tokens, NULL, cb, cb_user, out_stats);
    free(prompt_toks);
    return rc;
}

// ============================================================================
// Track C1–C12: Continuous-Batched Multi-Session Scheduler & GPU Forward Pass
// ============================================================================

typedef struct jko_cb_req {
    char             session_id[64];
    uint32_t        *prompt_toks;
    int              n_prompt;
    int              max_tokens;
    jko_token_cb_t   cb;
    void            *cb_user;
    jko_gen_stats_t *out_stats;
    int              out_ngen;
    bool             done;
    pthread_mutex_t  done_mu;
    pthread_cond_t   done_cv;
    struct jko_cb_req *next;
} jko_cb_req_t;

typedef struct {
    bool          in_use;
    jko_cb_req_t *req;
    uint32_t      sid;
    int           prefill_idx;
    uint32_t      cached_prefix;
    bool          decoding;
    bool          stopped;
    bool          context_exhausted;
    int           n_gen;
    uint32_t      next_tok;
    uint64_t      t_start_ns;
    uint64_t      t_pre1_ns;
    uint64_t      gpu_dec_ns;
    uint64_t      spec_steps;
    uint64_t      spec_committed;
    uint32_t      pend_inj_off;
    uint32_t      pend_inj_pos;
    uint32_t      pend_inj_cnt;
    uint32_t      pend_inj_bs;
    uint32_t      sys_ckpt_target; // Track C10: page-aligned system-prompt boundary for CoW sharing
    uint8_t       plu_streak;      // P2 (v2.8.0): consecutive copy-span hits
    uint8_t       plu_cooldown;    // P2 (v2.8.0): backoff after lookup miss
    bool          df_warm;
    bool          same_sid_hit;
} cb_slot_t;

// Track C10: Cross-Session Zero-Copy CoW Radix KV Prefix Matcher!
__attribute__((noinline))
static uint32_t cb_try_cow_prefix(jko_engine_t *e, uint32_t sid, const jko_cb_req_t *r) {
    if (getenv("JKO_NO_PREFIX_CACHE") != NULL || getenv("JKO_NO_COW_PREFIX") != NULL) return 0;
    int best_donor = -1;
    uint32_t best_pos = 0;
    for (uint32_t k = 0; k < e->max_sessions; k++) {
        const q4_session_t *ds = &e->sessions[k];
        if (!ds->active || !ds->ckpt_valid || ds->ckpt_pos < 64) continue;
        if ((ds->ckpt_pos % Q4_KV_PAGE_SIZE) != 0) continue;
        if (ds->ckpt_pos >= (uint32_t)r->n_prompt) continue;
        uint32_t np = ds->ckpt_pos / Q4_KV_PAGE_SIZE;
        if (np > ds->n_pages) continue;
        if (ds->ckpt_pos > best_pos &&
            memcmp(r->prompt_toks, ds->tok_hist, (size_t)ds->ckpt_pos * sizeof(uint32_t)) == 0) {
            best_pos   = ds->ckpt_pos;
            best_donor = (int)k;
        }
    }
    if (best_donor < 0) return 0;

    q4_session_t *s  = &e->sessions[sid];
    q4_session_t *ds = &e->sessions[best_donor];
    uint32_t np = best_pos / Q4_KV_PAGE_SIZE;
    engine_bind_session_ptrs(e, sid);

    if ((uint32_t)best_donor == sid) {
        // In-place CoW reuse of this slot's own checkpoint!
        engine_restore_ckpt(e);
        s->pos      = e->pos;
        s->gdn_slot = e->gdn_slot;
        s->ple_slot = e->ple_slot;
        return best_pos;
    }

    kv_session_free_pages(e, sid);

    // 1. ZERO-COPY CoW share of all physical KV pages (increment page_refcnt, 0 bytes KV copied!)
    for (uint32_t p = 0; p < np; p++) {
        int32_t pp = ds->page_table[p];
        s->page_table[p] = pp;
        if (pp >= 0 && (uint32_t)pp < e->kv_pool.num_pages) e->kv_pool.page_refcnt[pp]++;
    }
    s->n_pages = np;
    memcpy(s->tok_hist, ds->tok_hist, (size_t)best_pos * sizeof(uint32_t));

    // 2. Copy ONLY compact 33 MB GDN + 288 KB PLE + 10 MiB DFlash2 checkpoint (~0.3 ms D2D!)
    const size_t conv_b = 8192ULL * 3 * sizeof(float);
    const size_t ssm_b  = 32ULL * 128 * 128 * sizeof(uint16_t);
    size_t off = 0;
    for (uint32_t il = 0; il < Q4_N_LAYERS; il++) {
        if (e->layers[il].is_recr) {
            jko_gpu_copy_d2d(e->gpu, e->gdn_conv_ring[il][0], ds->ckpt_gdn_vram + off, conv_b); off += conv_b;
            jko_gpu_copy_d2d(e->gpu, e->gdn_ssm_ring[il][0],  ds->ckpt_gdn_vram + off, ssm_b);  off += ssm_b;
        }
    }
    jko_gpu_copy_d2d(e->gpu, e->ple_conv_ring[0], ds->ckpt_ple_conv, 9ULL * Q4_HC_DIM * sizeof(float));
    if (e->dflash && ds->ckpt_df_kv_vram && jko_dflash2_kv_vram_ptr(e->dflash)) {
        jko_gpu_copy_d2d(e->gpu, jko_dflash2_kv_vram_ptr(e->dflash), ds->ckpt_df_kv_vram, e->ckpt_df_kv_sz);
        jko_dflash2_truncate(e->dflash, best_pos);
    }
    // Propagate donor's checkpoint metadata to this slot too so future waves still find a donor!
    if (s->ckpt_gdn_vram && ds->ckpt_gdn_vram) {
        jko_gpu_copy_d2d(e->gpu, s->ckpt_gdn_vram, ds->ckpt_gdn_vram, 30ULL * (conv_b + ssm_b));
        jko_gpu_copy_d2d(e->gpu, s->ckpt_ple_conv, ds->ckpt_ple_conv, 9ULL * Q4_HC_DIM * sizeof(float));
        if (s->ckpt_df_kv_vram && ds->ckpt_df_kv_vram && e->ckpt_df_kv_sz > 0) {
            jko_gpu_copy_d2d(e->gpu, s->ckpt_df_kv_vram, ds->ckpt_df_kv_vram, e->ckpt_df_kv_sz);
        }
        s->ckpt_pos   = best_pos;
        s->ckpt_valid = true;
    }
    s->pos       = e->pos       = best_pos;
    s->gdn_slot  = e->gdn_slot  = 0;
    s->ple_slot  = e->ple_slot  = 0;
    s->ring_back = e->ring_back = 0;
    return best_pos;
}

static void cb_flush_pending_injects(jko_engine_t *e, cb_slot_t *slots) {
    if (!e->dflash) return;
    for (uint32_t k = 0; k < e->max_sessions; k++) {
        if (slots[k].in_use && slots[k].pend_inj_cnt > 0) {
            jko_dflash2_select_session(e->dflash, k);
            jko_dflash2_inject_vram_split(
                e->dflash,
                e->dflash_taps + (size_t)slots[k].pend_inj_off * (5ULL * Q4_D_MODEL),
                slots[k].pend_inj_pos, slots[k].pend_inj_cnt, slots[k].pend_inj_bs);
            slots[k].pend_inj_cnt = 0;
            slots[k].pend_inj_bs  = 0;
            slots[k].pend_inj_off = 0;
        }
    }
}

static void q4_forward_cbatch_ex(
    jko_engine_t   *e,
    uint32_t        S,
    const uint32_t *sess_ids,
    const uint32_t *tok_offs,
    const uint32_t *sess_Bs,
    const uint32_t *tokens,
    uint32_t        B_tot,
    bool            capture_taps,
    bool            cb_prefill,
    uint32_t        n_out,
    const uint32_t *out_idx,
    uint32_t       *out_preds,
    uint64_t       *out_gpu_ns) {

    if (S == 0 || B_tot == 0) return;

    // 1. Populate cb_meta[1280] (UMA), ensure KV pages, and compute per-session 3-gram PLE embeds!
    for (uint32_t a = 0; a < S; a++) {
        uint32_t sid = sess_ids[a];
        uint32_t toff = tok_offs[a];
        uint32_t bs = sess_Bs[a];
        q4_session_t *s = &e->sessions[sid];
        uint32_t base_pos = s->pos;

        if (!kv_session_ensure_pages(e, sid, base_pos + bs)) {
            fprintf(stderr, "[jaikooo/cbatch] KV pool exhausted for session %u at pos=%u+%u\n", sid, base_pos, bs);
            return;
        }
        e->cb_meta[128 + a] = sid;
        e->cb_meta[136 + a] = toff;
        e->cb_meta[144 + a] = bs;
        e->cb_meta[152 + a] = s->gdn_slot;
        e->cb_meta[160 + a] = s->ple_slot;

        for (uint32_t lb = 0; lb < bs; lb++) {
            uint32_t gb = toff + lb;
            uint32_t pos = base_pos + lb;
            uint32_t tok = tokens[gb];
            e->cb_meta[256 + gb] = sid;
            e->cb_meta[768 + gb] = pos;
            if (pos < e->max_ctx) s->tok_hist[pos] = tok;

            dequant_iq4_nl_row(e->tok_embd_mmap + (size_t)tok * (Q4_D_MODEL / 32) * 18,
                               e->res_hc_uma + (size_t)gb * Q4_D_MODEL, Q4_D_MODEL);

            uint32_t hist3[3];
            hist3[2] = tok;
            bool cut = false;
            for (int k = 1; k < 3; k++) {
                uint32_t t_prev = Q4_PLE_EOS_ID;
                if (!cut && (int)pos - k >= 0) {
                    uint32_t cand = s->tok_hist[pos - (uint32_t)k];
                    if (cand == Q4_PLE_EOS_ID) cut = true;
                    else t_prev = cand;
                } else {
                    cut = true;
                }
                hist3[2 - k] = cut ? Q4_PLE_EOS_ID : t_prev;
            }
            jko_ple_lookup_iq4_nl_avx512(
                e->ple_table_mmap, e->ple_table_rows, hist3,
                e->gguf.ple_multipliers, e->gguf.ple_head_offsets, e->gguf.ple_head_vocab_sizes,
                e->gguf.ple_ngram_size, e->gguf.ple_heads_per_ngram,
                e->ple_emb + (size_t)gb * Q4_D_MODEL);
        }
    }

    // 2. Execute ALL 40 layers + LM Head + Argmax in ONE unified GPU continuous batch!
    e->cb_active      = true;
    e->cb_prefill     = cb_prefill;
    e->cb_S           = S;
    e->cb_n_out       = n_out;
    for (uint32_t k = 0; k < n_out && k < Q4_MAX_SESSIONS; k++) e->cb_out_idx[k] = out_idx[k];
    e->skip_ple_embed = true;
    bool need_logits  = (!cb_prefill) || (n_out > 0);
    q4_forward_batch(e, tokens, B_tot, need_logits, capture_taps, false, out_preds, out_gpu_ns);
    e->cb_active      = false;
    e->cb_prefill     = false;
    e->cb_S           = 0;
    e->cb_n_out       = 0;
}

static void q4_forward_cbatch(
    jko_engine_t   *e,
    uint32_t        S,
    const uint32_t *sess_ids,
    const uint32_t *tok_offs,
    const uint32_t *sess_Bs,
    const uint32_t *tokens,
    uint32_t        B_tot,
    bool            capture_taps,
    uint32_t       *out_preds,
    uint64_t       *out_gpu_ns) {
    q4_forward_cbatch_ex(e, S, sess_ids, tok_offs, sess_Bs, tokens, B_tot, capture_taps, false, 0, NULL, out_preds, out_gpu_ns);
}

__attribute__((noinline))
static void cb_finish_slot(jko_engine_t *e, cb_slot_t *sl) {
    jko_cb_req_t *r = sl->req;
    q4_session_t *s = &e->sessions[sl->sid];
    s->prefix_cache_valid = true;
    s->last_used_seq = ++e->session_seq;

    uint64_t t_end = jko_now_ns();
    double pre_ms  = (double)(sl->t_pre1_ns - sl->t_start_ns) / 1e6;
    double dec_s   = (double)(t_end - sl->t_pre1_ns) / 1e9;
    int    dec_cnt = (sl->n_gen > 1) ? (sl->n_gen - 1) : 1;
    double dec_tps = (dec_s > 0.0) ? ((double)dec_cnt / dec_s) : 0.0;
    double gpu_ms  = ((double)sl->gpu_dec_ns / 1e6) / (double)dec_cnt;
    double al      = (sl->spec_steps > 0) ? ((double)sl->spec_committed / (double)sl->spec_steps) : 1.0;
    double watts   = jko_sys_read_watts();

    jko_gen_stats_t st = e->last_stats;
    st.prompt_tokens      = r->n_prompt;
    st.generated_tokens   = sl->n_gen;
    st.context_pos        = s->pos;
    st.context_exhausted  = sl->context_exhausted;
    st.prefix_cached_toks = sl->cached_prefix;
    st.prefill_ms         = pre_ms;
    st.ttft_ms            = pre_ms;
    st.decode_s           = dec_s;
    st.decode_tps         = dec_tps;
    st.gpu_ms_per_tok     = gpu_ms;
    st.eff_gbs            = (gpu_ms > 0.0) ? (e->active_mb_m1 / gpu_ms) : 0.0;
    st.spec_accept_len    = al;
    st.spec_verify_steps  = sl->spec_steps;
    st.spec_accepted_toks = sl->spec_committed;
    st.rss_mib            = jko_sys_read_rss_mib();
    st.watts              = (watts > 0.0) ? watts : 0.0;
    st.max_ctx            = e->max_ctx;
    st.max_sessions       = e->max_sessions;
    st.kv_pages_total     = e->kv_pool.num_pages;
    st.kv_pages_used      = e->kv_pool.num_pages - e->kv_pool.free_top;
    pthread_mutex_lock(&e->stats_mu);
    e->last_stats = st;
    pthread_mutex_unlock(&e->stats_mu);
    if (r->out_stats) *r->out_stats = st;
    r->out_ngen = sl->n_gen;

    pthread_mutex_lock(&r->done_mu);
    r->done = true;
    pthread_cond_signal(&r->done_cv);
    pthread_mutex_unlock(&r->done_mu);

    sl->in_use = false;
    sl->req    = NULL;
}

static uint32_t cb_alloc_session_slot(jko_engine_t *e, const cb_slot_t *slots, const char *sid_str) {
    const char *key = (sid_str && sid_str[0]) ? sid_str : "default";
    // 1. Prefer idle matching session_id (zero-copy prefix cache hit!)
    for (uint32_t k = 0; k < e->max_sessions; k++) {
        if (!slots[k].in_use && e->sessions[k].active && strcmp(e->sessions[k].id, key) == 0) return k;
    }
    // 2. Any completely unused session slot
    for (uint32_t k = 0; k < e->max_sessions; k++) {
        if (!slots[k].in_use && !e->sessions[k].active) return k;
    }
    // 3. LRU idle slot
    uint32_t best = 0;
    uint64_t best_seq = UINT64_MAX;
    for (uint32_t k = 0; k < e->max_sessions; k++) {
        if (!slots[k].in_use && e->sessions[k].last_used_seq < best_seq) {
            best_seq = e->sessions[k].last_used_seq;
            best = k;
        }
    }
    return best;
}

static void *cbatch_worker(void *arg) {
    jko_engine_t *e = (jko_engine_t *)arg;
    cb_slot_t slots[Q4_MAX_SESSIONS];
    memset(slots, 0, sizeof(slots));
    const uint32_t eos_id    = jko_tok_eos(e->tok);
    const uint32_t im_end_id = jko_tok_im_end(e->tok);
    char dec_buf[256];
    uint32_t prefill_rr = 0;

    while (true) {
        // 1. Wait for work & admit queued requests into free session slots
        pthread_mutex_lock(&e->cb_gate.mu);
        uint32_t n_active = 0;
        for (uint32_t k = 0; k < e->max_sessions; k++) if (slots[k].in_use) n_active++;
        jko_cb_gate_set_active_locked(&e->cb_gate, n_active);
        while (n_active == 0 && (!e->cb_q_head || e->cb_gate.sync_waiters > 0) && !e->cb_gate.stop) {
            pthread_cond_wait(&e->cb_gate.cv, &e->cb_gate.mu);
        }
        if (e->cb_gate.stop && n_active == 0 && !e->cb_q_head) {
            pthread_mutex_unlock(&e->cb_gate.mu);
            break;
        }
        if (n_active == 0 && e->cb_gate.sync_waiters > 0) {
            pthread_mutex_unlock(&e->cb_gate.mu);
            continue;
        }
        jko_cb_req_t *admit_list[Q4_MAX_SESSIONS];
        uint32_t n_admit = 0;
        while (e->cb_gate.sync_waiters == 0 && e->cb_q_head && (n_active + n_admit) < e->max_sessions) {
            jko_cb_req_t *r = e->cb_q_head;
            e->cb_q_head = r->next;
            if (!e->cb_q_head) e->cb_q_tail = NULL;
            r->next = NULL;
            admit_list[n_admit++] = r;
        }
        jko_cb_gate_set_active_locked(&e->cb_gate, n_active + n_admit);
        bool queue_empty = (e->cb_q_head == NULL);
        pthread_mutex_unlock(&e->cb_gate.mu);

        pthread_mutex_lock(&e->mu);
        jko_cb_step_guard_t cb_guard;
        jko_cb_step_guard_enter(&cb_guard, &e->js_active, &e->stochastic_active);

        // Initialize newly admitted slots
        for (uint32_t i = 0; i < n_admit; i++) {
            jko_cb_req_t *r = admit_list[i];
            const char *req_sid = r->session_id[0] ? r->session_id : "default";
            uint32_t sid = cb_alloc_session_slot(e, slots, req_sid);
            q4_session_t *s = &e->sessions[sid];
            bool same_sid = s->active && (strcmp(s->id, req_sid) == 0);
            engine_bind_session_ptrs(e, sid);

            uint32_t cached = 0;
            if (same_sid && s->prefix_cache_valid && s->pos > 0 && getenv("JKO_NO_PREFIX_CACHE") == NULL) {
                cached = q4_match_live_prefix(e, sid, r->prompt_toks, r->n_prompt);
                if (cached == 0) {
                    cached = cb_try_cow_prefix(e, sid, r);
                    if (cached == 0) jko_engine_reset(e);
                }
            } else {
                // Check cross-session CoW donor BEFORE resetting slot sid (supports in-place reuse when sid IS the donor!)
                cached = cb_try_cow_prefix(e, sid, r);
                s->active = true;
                snprintf(s->id, sizeof(s->id), "%s", req_sid);
                if (cached == 0) jko_engine_reset(e);
            }
            s->last_used_seq = ++e->session_seq;

            // Track C10: Detect page-aligned system-prompt boundary (>=64 toks) to capture CoW donor checkpoint,
            // and advance page-aligned rolling checkpoint on multi-turn same-session continuations!
            uint32_t sys_ckpt = 0;
            if (cached == 0 && r->n_prompt > 68) {
                for (int pi = 64; pi < r->n_prompt - 4; pi++) {
                    if (r->prompt_toks[pi] == im_end_id) {
                        sys_ckpt = ((uint32_t)(pi + 1) / Q4_KV_PAGE_SIZE) * Q4_KV_PAGE_SIZE;
                        break;
                    }
                }
            } else if (same_sid && cached > 0 && r->n_prompt > (int)s->ckpt_pos + 256) {
                uint32_t roll = ((uint32_t)(r->n_prompt - 1) / Q4_KV_PAGE_SIZE) * Q4_KV_PAGE_SIZE;
                if (roll > s->ckpt_pos && roll > cached) sys_ckpt = roll;
            }

            cb_slot_t *sl = &slots[sid];
            memset(sl, 0, sizeof(*sl));
            sl->in_use          = true;
            sl->req             = r;
            sl->sid             = sid;
            sl->prefill_idx     = (int)cached;
            sl->cached_prefix   = cached;
            sl->sys_ckpt_target = sys_ckpt;
            sl->t_start_ns      = jko_now_ns();
            sl->df_warm         = (e->dflash != NULL && cached > 0);
            sl->same_sid_hit    = same_sid && (cached > 0);
            n_active++;
        }

        // Count prefilling vs decoding slots
        uint32_t n_pre = 0, n_dec = 0;
        int sole_slot = -1;
        for (uint32_t k = 0; k < e->max_sessions; k++) {
            if (!slots[k].in_use) continue;
            sole_slot = (int)k;
            if (!slots[k].decoding) n_pre++;
            else                    n_dec++;
        }

        // 2. Track C9 + Exp M2 + X11a: Unified Batched Multi-Session Prefill (packs up to 512 tokens across S_pre>=2!)
        if (n_pre > 0) {
            // X11a: Refresh cross-session CoW prefix hits BEFORE checking any_sys_ckpt so sibling tails batch together!
            for (uint32_t k = 0; k < e->max_sessions; k++) {
                if (slots[k].in_use && !slots[k].decoding &&
                    slots[k].prefill_idx == 0 && slots[k].cached_prefix == 0) {
                    uint32_t cow_c = cb_try_cow_prefix(e, k, slots[k].req);
                    if (cow_c > 0) {
                        slots[k].prefill_idx     = (int)cow_c;
                        slots[k].cached_prefix   = cow_c;
                        slots[k].sys_ckpt_target = 0;
                        slots[k].df_warm         = (e->dflash != NULL);
                    }
                }
            }
            bool any_sys_ckpt = false;
            for (uint32_t k = 0; k < e->max_sessions; k++) {
                if (slots[k].in_use && !slots[k].decoding && slots[k].sys_ckpt_target > 0 &&
                    (uint32_t)slots[k].prefill_idx < slots[k].sys_ckpt_target) {
                    any_sys_ckpt = true;
                    break;
                }
            }
            bool did_batched_pre = false;
            if (n_pre >= 2 && !any_sys_ckpt && getenv("JKO_NO_CB_PREFILL") == NULL) {
                uint32_t budget = 512u;
                uint32_t pre_sids[Q4_MAX_SESSIONS];
                uint32_t pre_toffs[Q4_MAX_SESSIONS];
                uint32_t pre_bs[Q4_MAX_SESSIONS];
                uint32_t pre_start_pos[Q4_MAX_SESSIONS];
                bool     pre_is_last[Q4_MAX_SESSIONS];
                bool     pre_need_df[Q4_MAX_SESSIONS];
                uint32_t out_idx[Q4_MAX_SESSIONS];
                uint32_t pre_toks[512];
                uint32_t S_pre = 0, B_tot = 0, n_out = 0;
                bool need_any_df = false;

                for (uint32_t tries = 0; tries < e->max_sessions && B_tot < budget; tries++) {
                    uint32_t k = (prefill_rr + tries) % e->max_sessions;
                    if (!slots[k].in_use || slots[k].decoding) continue;
                    cb_slot_t *sl = &slots[k];
                    jko_cb_req_t *r = sl->req;
                    if (sl->prefill_idx == 0 && sl->cached_prefix == 0) {
                        uint32_t cow_c = cb_try_cow_prefix(e, k, r);
                        if (cow_c > 0) {
                            sl->prefill_idx     = (int)cow_c;
                            sl->cached_prefix   = cow_c;
                            sl->sys_ckpt_target = 0;
                            sl->df_warm         = (e->dflash != NULL);
                        }
                    }
                    uint32_t rem_p = (uint32_t)(r->n_prompt - sl->prefill_idx);
                    if (rem_p == 0) continue;
                    uint32_t max_each = (budget - B_tot);
                    if (rem_p > max_each) rem_p = max_each;
                    pre_sids[S_pre]      = k;
                    pre_toffs[S_pre]     = B_tot;
                    pre_bs[S_pre]        = rem_p;
                    pre_start_pos[S_pre] = e->sessions[k].pos;
                    pre_is_last[S_pre]   = ((uint32_t)sl->prefill_idx + rem_p == (uint32_t)r->n_prompt);
                    int df_swa_start     = (r->n_prompt > 2048) ? (r->n_prompt - 2048) : 0;
                    pre_need_df[S_pre]   = (e->dflash != NULL) && (sl->prefill_idx + (int)rem_p > df_swa_start);
                    if (pre_need_df[S_pre]) need_any_df = true;
                    memcpy(pre_toks + B_tot, r->prompt_toks + sl->prefill_idx, rem_p * sizeof(uint32_t));
                    if (pre_is_last[S_pre]) out_idx[n_out++] = B_tot + rem_p - 1;
                    B_tot += rem_p;
                    S_pre++;
                }

                if (S_pre >= 2 && B_tot >= 16) {
                    if (need_any_df) cb_flush_pending_injects(e, slots);
                    if (e->dflash) {
                        for (uint32_t a = 0; a < S_pre; a++) {
                            if (slots[pre_sids[a]].prefill_idx == 0) {
                                jko_dflash2_select_session(e->dflash, pre_sids[a]);
                                jko_dflash2_reset(e->dflash);
                            }
                        }
                    }
                    uint32_t out_preds[Q4_MAX_SESSIONS];
                    q4_forward_cbatch_ex(e, S_pre, pre_sids, pre_toffs, pre_bs, pre_toks, B_tot,
                                         need_any_df, true, n_out, out_idx, out_preds, NULL);

                    uint32_t out_k = 0;
                    uint64_t t_now = jko_now_ns();
                    for (uint32_t a = 0; a < S_pre; a++) {
                        uint32_t sid = pre_sids[a];
                        cb_slot_t *sl = &slots[sid];
                        jko_cb_req_t *r = sl->req;
                        q4_session_t *s = &e->sessions[sid];
                        s->pos      += pre_bs[a];
                        uint32_t adv = (pre_bs[a] > 8u) ? 8u : pre_bs[a];
                        s->gdn_slot  = (s->gdn_slot + adv) % Q4_RING;
                        s->ple_slot  = (s->ple_slot + adv) % Q4_RING;
                        s->ring_back = 0;

                        if (pre_need_df[a]) {
                            int df_swa_start = (r->n_prompt > 2048) ? (r->n_prompt - 2048) : 0;
                            uint32_t c_start = (sl->prefill_idx < df_swa_start) ? (uint32_t)(df_swa_start - sl->prefill_idx) : 0;
                            if (c_start < pre_bs[a]) {
                                jko_dflash2_select_session(e->dflash, sid);
                                jko_dflash2_inject_vram(
                                    e->dflash,
                                    e->dflash_taps + (size_t)(pre_toffs[a] + c_start) * (5ULL * Q4_D_MODEL),
                                    pre_start_pos[a] + c_start,
                                    pre_bs[a] - c_start);
                                sl->df_warm = true;
                            }
                        }
                        sl->prefill_idx += (int)pre_bs[a];
                        if (pre_is_last[a]) {
                            sl->t_pre1_ns = t_now;
                            uint32_t tok0 = out_preds[out_k++];
                            if (tok0 == eos_id || tok0 == im_end_id || sl->n_gen >= r->max_tokens) {
                                sl->stopped = true;
                                cb_finish_slot(e, sl);
                            } else {
                                jko_tokenizer_decode(e->tok, tok0, dec_buf, sizeof(dec_buf));
                                if (r->cb && !r->cb(dec_buf, tok0, r->cb_user)) {
                                    sl->stopped = true;
                                    cb_finish_slot(e, sl);
                                } else {
                                    sl->n_gen++;
                                    sl->next_tok = tok0;
                                    sl->decoding = true;
                                }
                            }
                        }
                    }
                    prefill_rr = (pre_sids[S_pre - 1] + 1) % e->max_sessions;
                    did_batched_pre = true;
                }
            }
            if (!did_batched_pre) {
            uint32_t pick = 0;
            bool found = false;
            // Track C10: Prefer finishing a partially-prefilled CoW donor checkpoint before starting cold peers!
            for (uint32_t k = 0; k < e->max_sessions; k++) {
                if (slots[k].in_use && !slots[k].decoding && slots[k].sys_ckpt_target > 0 &&
                    slots[k].prefill_idx > 0 && (uint32_t)slots[k].prefill_idx < slots[k].sys_ckpt_target) {
                    pick = k;
                    found = true;
                    break;
                }
            }
            if (!found) {
                for (uint32_t tries = 0; tries < e->max_sessions; tries++) {
                    uint32_t k = (prefill_rr + tries) % e->max_sessions;
                    if (slots[k].in_use && !slots[k].decoding) {
                        pick = k;
                        prefill_rr = (k + 1) % e->max_sessions;
                        found = true;
                        break;
                    }
                }
            }
            if (found) {
                cb_slot_t *sl = &slots[pick];
                jko_cb_req_t *r = sl->req;
                // Track C10: Cold thundering-herd check — if an earlier slot just captured a matching CoW prefix, reuse it!
                if (sl->prefill_idx == 0 && sl->cached_prefix == 0) {
                    uint32_t cow_c = cb_try_cow_prefix(e, pick, r);
                    if (cow_c > 0) {
                        sl->prefill_idx     = (int)cow_c;
                        sl->cached_prefix   = cow_c;
                        sl->sys_ckpt_target = 0;
                        sl->df_warm         = (e->dflash != NULL);
                    }
                }
                uint32_t pre_cap = (e->layers[0].ffn_gate_exps.sc != NULL) ? Q4_PREFILL_B : Q4_DENSE_B;
                uint32_t pre_big = pre_cap;
                const char *env_pb = getenv("JKO_PREFILL_B");
                if (env_pb) {
                    uint32_t v = (uint32_t)atoi(env_pb);
                    if (v >= 256 && v <= pre_cap) pre_big = v;
                }
                uint32_t slice = (n_dec > 0) ? 256 : ((n_pre == 1 && queue_empty) ? pre_big : 512u);
                uint32_t rem_p = (uint32_t)(r->n_prompt - sl->prefill_idx);
                // Wave 7D: Overlap CPU PLE embedding for chunk c+1 with GPU prefill of chunk c in serve S=1 long-prompt mode!
                bool do_async_loop = (n_active == 1 && n_pre == 1 && queue_empty && rem_p > slice && getenv("JKO_NO_EXP_A3") == NULL);
                if (do_async_loop) {
                    engine_bind_session_ptrs(e, pick);
                    for (int p = sl->prefill_idx; p < r->n_prompt && p < (int)e->max_ctx; p++) e->tok_hist[p] = r->prompt_toks[p];
                    if (!e->res_hc_uma_bg || !e->ple_emb_bg) do_async_loop = false;
                }
                q4_bg_ple_req_t bg_req;
                e->bg_ple_active = false;
                for (;;) {
                    rem_p = (uint32_t)(r->n_prompt - sl->prefill_idx);
                    uint32_t chunk = (rem_p > slice) ? slice : rem_p;
                    bool hit_sys_ckpt = false;
                    if (sl->sys_ckpt_target > 0 && (uint32_t)sl->prefill_idx < sl->sys_ckpt_target &&
                        (uint32_t)sl->prefill_idx + chunk >= sl->sys_ckpt_target) {
                        chunk = sl->sys_ckpt_target - (uint32_t)sl->prefill_idx;
                        hit_sys_ckpt = true;
                    }
                    bool is_last = ((uint32_t)sl->prefill_idx + chunk == (uint32_t)r->n_prompt);
                    int df_swa_start = (r->n_prompt > 2048) ? (r->n_prompt - 2048) : 0;
                    bool need_df = (e->dflash != NULL) && (sl->prefill_idx + (int)chunk > df_swa_start);
                    if (need_df) cb_flush_pending_injects(e, slots);
                    engine_bind_session_ptrs(e, pick);
                    if (e->dflash && sl->prefill_idx == 0) jko_dflash2_reset(e->dflash);

                    uint32_t preds[Q4_PREFILL_B];
                    uint32_t start_pos = e->pos;
                    if (e->bg_ple_active) {
                        pthread_join(e->bg_ple_thr, NULL);
                        e->bg_ple_active = false;
                        float *tmp_r = e->res_hc_uma; e->res_hc_uma = e->res_hc_uma_bg; e->res_hc_uma_bg = tmp_r;
                        float *tmp_p = e->ple_emb;    e->ple_emb    = e->ple_emb_bg;    e->ple_emb_bg    = tmp_p;
                        e->skip_ple_embed = true;
                    }
                    if (do_async_loop && !is_last) {
                        int next_idx = sl->prefill_idx + (int)chunk;
                        uint32_t next_rem = (uint32_t)(r->n_prompt - next_idx);
                        uint32_t next_chunk = (next_rem > slice) ? slice : next_rem;
                        if (sl->sys_ckpt_target > 0 && (uint32_t)next_idx < sl->sys_ckpt_target &&
                            (uint32_t)next_idx + next_chunk >= sl->sys_ckpt_target) {
                            next_chunk = sl->sys_ckpt_target - (uint32_t)next_idx;
                        }
                        if (!e->skip_ple_embed) {
                            q4_run_ple_embed(e, r->prompt_toks + sl->prefill_idx, start_pos, chunk, e->res_hc_uma, e->ple_emb);
                            e->skip_ple_embed = true;
                        }
                        bg_req = (q4_bg_ple_req_t){
                            e, r->prompt_toks + next_idx, start_pos + chunk, next_chunk, e->res_hc_uma_bg, e->ple_emb_bg
                        };
                        if (pthread_create(&e->bg_ple_thr, NULL, q4_bg_ple_launcher, &bg_req) == 0) {
                            e->bg_ple_active = true;
                        }
                    }
                    q4_forward_batch(e, r->prompt_toks + sl->prefill_idx, chunk, is_last, need_df, true, preds, NULL);
                    e->sessions[pick].pos       = e->pos;
                    e->sessions[pick].gdn_slot  = e->gdn_slot;
                    e->sessions[pick].ple_slot  = e->ple_slot;
                    e->sessions[pick].ring_back = e->ring_back;

                    if (need_df) {
                        uint32_t c_start = (sl->prefill_idx < df_swa_start) ? (uint32_t)(df_swa_start - sl->prefill_idx) : 0;
                        if (c_start < chunk) {
                            jko_dflash2_inject_vram(
                                e->dflash,
                                e->dflash_taps + (size_t)c_start * (5ULL * Q4_D_MODEL),
                                start_pos + c_start,
                                chunk - c_start);
                            sl->df_warm = true;
                        }
                    }
                    if (hit_sys_ckpt) {
                        engine_save_ckpt(e);
                        e->sessions[pick].ckpt_pos   = e->ckpt_pos;
                        e->sessions[pick].ckpt_valid = true;
                        sl->sys_ckpt_target = 0;
                    }
                    sl->prefill_idx += (int)chunk;
                    if (is_last) {
                        sl->t_pre1_ns = jko_now_ns();
                        uint32_t tok0 = preds[chunk - 1];
                        if (tok0 == eos_id || tok0 == im_end_id || sl->n_gen >= r->max_tokens) {
                            sl->stopped = true;
                            cb_finish_slot(e, sl);
                        } else {
                            jko_tokenizer_decode(e->tok, tok0, dec_buf, sizeof(dec_buf));
                            if (r->cb && !r->cb(dec_buf, tok0, r->cb_user)) {
                                sl->stopped = true;
                                cb_finish_slot(e, sl);
                            } else {
                                sl->n_gen++;
                                sl->next_tok = tok0;
                                sl->decoding = true;
                            }
                        }
                        break;
                    }
                    if (!do_async_loop) break;
                    pthread_mutex_lock(&e->cb_gate.mu);
                    bool q_arrived = (e->cb_q_head != NULL && e->cb_gate.sync_waiters == 0);
                    pthread_mutex_unlock(&e->cb_gate.mu);
                    if (q_arrived) {
                        if (e->bg_ple_active) { pthread_join(e->bg_ple_thr, NULL); e->bg_ple_active = false; }
                        break;
                    }
                }
                if (e->bg_ple_active) { pthread_join(e->bg_ple_thr, NULL); e->bg_ple_active = false; }
            }
            }
        }

        // Recount decoding slots after prefill
        n_active = 0; n_dec = 0; sole_slot = -1;
        for (uint32_t k = 0; k < e->max_sessions; k++) {
            if (!slots[k].in_use) continue;
            n_active++;
            sole_slot = (int)k;
            if (slots[k].decoding) n_dec++;
        }

        // Check if new requests arrived during prefill
        pthread_mutex_lock(&e->cb_gate.mu);
        queue_empty = (e->cb_q_head == NULL || e->cb_gate.sync_waiters > 0);
        pthread_mutex_unlock(&e->cb_gate.mu);

        // 3. Track C12: Zero-Overhead S=1 Native DDTree Speculative Fast Path!
        if (n_active == 1 && n_dec == 1 && queue_empty && e->dflash != NULL && slots[sole_slot].df_warm) {
            cb_slot_t *sl = &slots[sole_slot];
            jko_cb_req_t *r = sl->req;
            int rem = r->max_tokens - sl->n_gen;
            if (rem >= 2 && e->sessions[sole_slot].pos + Q4_PLU_MAX_B < e->max_ctx) {
                engine_bind_session_ptrs(e, (uint32_t)sole_slot);
                const float *inj_ptr = (sl->pend_inj_cnt > 0)
                    ? (e->dflash_taps + (size_t)sl->pend_inj_off * (5ULL * Q4_D_MODEL)) : NULL;
                uint32_t inj_sp = sl->pend_inj_pos, inj_b = sl->pend_inj_cnt, inj_bs = sl->pend_inj_bs;
                sl->pend_inj_cnt = 0; sl->pend_inj_bs = 0; sl->pend_inj_off = 0;

                uint32_t cand[Q4_PLU_MAX_B], preds[Q4_PLU_MAX_B], draft[Q4_PLU_MAX_B], draft_b[4];
                uint32_t branch_split = 0;
                int k_b = 0, n_draft = 0;
                bool used_plu = false;
                uint32_t B = q4_prepare_spec_batch(
                    e, inj_ptr, inj_sp, inj_b, inj_bs,
                    sl->next_tok, eos_id, im_end_id, rem, 7,
                    true, sl->plu_streak, &sl->plu_cooldown,
                    (getenv("JKO_NO_DDTREE") == NULL), 0.78f, 0.10f, 3,
                    cand, draft, draft_b, &n_draft, &branch_split, &k_b, &used_plu);
                uint64_t gns = 0;
                uint32_t base_pos = e->pos;
                e->branch_split = branch_split;
                q4_forward_batch(e, cand, B, true, true, false, preds, &gns);
                e->branch_split = 0;
                sl->gpu_dec_ns += gns;

                int n_acc = 0;
                uint32_t bonus = preds[0], n_commit = 1;
                const uint32_t *acc_toks = draft;
                if (branch_split > 0 && preds[0] != draft[0] && preds[0] == draft_b[0]) {
                    n_acc = 1;
                    while (n_acc < k_b && preds[branch_split + n_acc - 1] == draft_b[n_acc]) n_acc++;
                    bonus = preds[branch_split + n_acc - 1];
                    n_commit = q4_commit_branch_b(e, base_pos, branch_split, draft_b, (uint32_t)n_acc);
                    acc_toks = draft_b;
                    sl->pend_inj_off = 0; sl->pend_inj_pos = base_pos; sl->pend_inj_cnt = n_commit; sl->pend_inj_bs = branch_split;
                } else {
                    while (n_acc < n_draft && preds[n_acc] == draft[n_acc]) n_acc++;
                    bonus = preds[n_acc];
                    n_commit = (uint32_t)(n_acc + 1);
                    q4_ring_commit_sparse(e, cand, base_pos, B, n_commit, &sl->gpu_dec_ns);
                    sl->pend_inj_off = 0; sl->pend_inj_pos = base_pos; sl->pend_inj_cnt = n_commit; sl->pend_inj_bs = 0;
                    if (used_plu) {
                        if ((B <= 8u && n_acc >= 7) || (B > 8u && n_acc >= 12)) { if (sl->plu_streak < 4) sl->plu_streak++; }
                        else { sl->plu_streak = 0; if (n_acc < 3) sl->plu_cooldown = 2; }
                    }
                }
                e->sessions[sole_slot].pos       = e->pos;
                e->sessions[sole_slot].gdn_slot  = e->gdn_slot;
                e->sessions[sole_slot].ple_slot  = e->ple_slot;
                e->sessions[sole_slot].ring_back = e->ring_back;
                sl->spec_steps++;
                sl->spec_committed += n_commit;

                for (int k = 0; k < n_acc && !sl->stopped && sl->n_gen < r->max_tokens; k++) {
                    uint32_t tk = acc_toks[k];
                    if (tk == eos_id || tk == im_end_id) { sl->stopped = true; break; }
                    jko_tokenizer_decode(e->tok, tk, dec_buf, sizeof(dec_buf));
                    if (r->cb && !r->cb(dec_buf, tk, r->cb_user)) { sl->stopped = true; break; }
                    sl->n_gen++;
                }
                if (!sl->stopped && sl->n_gen < r->max_tokens) {
                    if (bonus == eos_id || bonus == im_end_id) sl->stopped = true;
                    else {
                        jko_tokenizer_decode(e->tok, bonus, dec_buf, sizeof(dec_buf));
                        if (r->cb && !r->cb(dec_buf, bonus, r->cb_user)) sl->stopped = true;
                        else { sl->n_gen++; sl->next_tok = bonus; }
                    }
                }
                if (sl->stopped || sl->n_gen >= r->max_tokens) {
                    if (sl->pend_inj_cnt > 0) {
                        jko_dflash2_inject_vram_split(e->dflash, e->dflash_taps, sl->pend_inj_pos, sl->pend_inj_cnt, sl->pend_inj_bs);
                        sl->pend_inj_cnt = 0; sl->pend_inj_bs = 0;
                    }
                    cb_finish_slot(e, sl);
                }
                jko_cb_step_guard_leave(&cb_guard, &e->js_active, &e->stochastic_active);
                pthread_mutex_unlock(&e->mu);
                continue;
            }
        }

        // 4. Track C5 + C6 + C7 + C8 + C11: True Multi-Session Speculative Continuous-Batched Decode!
        if (n_dec > 0) {
            uint32_t sess_ids[Q4_MAX_SESSIONS];
            uint32_t tok_offs[Q4_MAX_SESSIONS];
            uint32_t sess_Bs[Q4_MAX_SESSIONS];
            uint32_t tokens[Q4_CB_MAX_B];
            uint32_t preds[Q4_CB_MAX_B];
            uint32_t S_dec = 0;
            for (uint32_t k = 0; k < e->max_sessions; k++) {
                if (!slots[k].in_use || !slots[k].decoding) continue;
                if (e->sessions[k].pos + 1 >= e->max_ctx) {
                    slots[k].context_exhausted = true;
                    slots[k].stopped = true;
                    cb_finish_slot(e, &slots[k]);
                    continue;
                }
                sess_ids[S_dec++] = k;
            }
            if (S_dec > 0) {
                bool use_cb_spec = (e->dflash != NULL && getenv("JKO_NO_CB_SPEC") == NULL);
                uint32_t df_sids[Q4_MAX_SESSIONS];
                uint32_t df_map[Q4_MAX_SESSIONS];
                const float *df_taps[Q4_MAX_SESSIONS];
                uint32_t df_istarts[Q4_MAX_SESSIONS];
                uint32_t df_ibs[Q4_MAX_SESSIONS];
                uint32_t df_atoks[Q4_MAX_SESSIONS];
                uint32_t df_apos[Q4_MAX_SESSIONS];
                int      df_maxd[Q4_MAX_SESSIONS];
                uint32_t df_out_toks[Q4_MAX_SESSIONS][8];
                float    df_out_probs[Q4_MAX_SESSIONS][8];
                int      df_out_nd[Q4_MAX_SESSIONS];
                uint32_t n_df = 0;

                int k_cap = (S_dec >= 6) ? 5 : ((S_dec >= 2) ? 4 : 7);
                const char *env_kmax = getenv("JKO_CB_KMAX");
                if (env_kmax && atoi(env_kmax) >= 1) {
                    k_cap = atoi(env_kmax);
                    if (k_cap > 7) k_cap = 7;
                }
                float conf_th = (S_dec <= 1) ? 0.35f : ((S_dec >= 6) ? 0.65f : 0.60f);
                const char *env_conf = getenv("JKO_CB_CONF_K");
                if (env_conf) {
                    float v = strtof(env_conf, NULL);
                    if (v >= 0.0f && v <= 1.0f) conf_th = v;
                }
                float p0_th = (S_dec <= 1) ? 0.0f : ((S_dec >= 6) ? 0.80f : 0.70f);
                const char *env_p0 = getenv("JKO_CB_P0_TH");
                if (env_p0) {
                    float v = strtof(env_p0, NULL);
                    if (v >= 0.0f && v <= 1.0f) p0_th = v;
                }

                int sess_nd[Q4_MAX_SESSIONS];
                float sess_tail_p[Q4_MAX_SESSIONS];
                uint32_t sess_drafts[Q4_MAX_SESSIONS][8];
                memset(sess_nd, 0, sizeof(sess_nd));
                memset(sess_tail_p, 0, sizeof(sess_tail_p));

                if (use_cb_spec) {
                    for (uint32_t i = 0; i < S_dec; i++) {
                        uint32_t sid = sess_ids[i];
                        cb_slot_t *sl = &slots[sid];
                        q4_session_t *s = &e->sessions[sid];
                        int rem = sl->req->max_tokens - sl->n_gen;
                        int ctx_rem = (int)(e->max_ctx - 1 - s->pos);
                        int md = rem - 1;
                        if (md > k_cap) md = k_cap;
                        if (md > ctx_rem) md = ctx_rem;
                        if (sl->df_warm && md >= 1) {
                            df_map[n_df]     = i;
                            df_sids[n_df]    = sid;
                            df_taps[n_df]    = (sl->pend_inj_cnt > 0)
                                ? (e->dflash_taps + (size_t)sl->pend_inj_off * (5ULL * Q4_D_MODEL)) : NULL;
                            df_istarts[n_df] = sl->pend_inj_pos;
                            df_ibs[n_df]     = sl->pend_inj_cnt;
                            df_atoks[n_df]   = sl->next_tok;
                            df_apos[n_df]    = s->pos;
                            df_maxd[n_df]    = md;
                            sl->pend_inj_cnt = 0;
                            sl->pend_inj_bs  = 0;
                            sl->pend_inj_off = 0;
                            n_df++;
                        }
                    }
                    if (n_df > 0) {
                        jko_dflash2_inject_and_draft_multi(
                            e->dflash, n_df, df_sids, df_taps, df_istarts, df_ibs,
                            df_atoks, df_apos, df_maxd, df_out_toks, df_out_probs, df_out_nd);
                        for (uint32_t j = 0; j < n_df; j++) {
                            uint32_t i = df_map[j];
                            int nd = df_out_nd[j];
                            if (nd > df_maxd[j]) nd = df_maxd[j];
                            // Track B5/C11: Adaptive MoE-aware confidence gate!
                            // When S>=2, skip low-confidence drafts (p0 < p0_th) to avoid wasting MoE expert DRAM bandwidth!
                            float pcum = 1.0f;
                            int keep = 0;
                            if (nd > 0 && df_out_probs[j][0] >= p0_th) {
                                for (int k = 0; k < nd; k++) {
                                    pcum *= df_out_probs[j][k];
                                    if (k > 0 && pcum < conf_th) break;
                                    sess_drafts[i][k] = df_out_toks[j][k];
                                    keep = k + 1;
                                }
                            }
                            sess_nd[i]     = keep;
                            sess_tail_p[i] = pcum;
                        }
                    }
                }

                // Track C11 + X11: Enforce total B_tot budget across all S_dec sessions!
                uint32_t max_btot = (S_dec >= 2 && S_dec <= 5) ? 16u : Q4_CB_MAX_B;
                const char *env_bt = getenv("JKO_CB_MAX_BTOT");
                if (env_bt && atoi(env_bt) >= (int)S_dec) {
                    uint32_t v = (uint32_t)atoi(env_bt);
                    if (v <= Q4_CB_MAX_B) max_btot = v;
                }
                uint32_t B_tot = 0;
                for (uint32_t i = 0; i < S_dec; i++) B_tot += (uint32_t)(1 + sess_nd[i]);
                while (B_tot > max_btot) {
                    int best_i = -1;
                    int max_nd = 0;
                    for (uint32_t i = 0; i < S_dec; i++) {
                        if (sess_nd[i] > max_nd) { max_nd = sess_nd[i]; best_i = (int)i; }
                    }
                    if (best_i < 0 || max_nd <= 0) break;
                    sess_nd[best_i]--;
                    B_tot--;
                }

                B_tot = 0;
                for (uint32_t i = 0; i < S_dec; i++) {
                    uint32_t sid = sess_ids[i];
                    tok_offs[i] = B_tot;
                    sess_Bs[i]  = (uint32_t)(1 + sess_nd[i]);
                    tokens[B_tot++] = slots[sid].next_tok;
                    for (int k = 0; k < sess_nd[i]; k++) tokens[B_tot++] = sess_drafts[i][k];
                }

                uint64_t gns = 0;
                q4_forward_cbatch(e, S_dec, sess_ids, tok_offs, sess_Bs, tokens, B_tot, use_cb_spec, preds, &gns);
                for (uint32_t i = 0; i < S_dec; i++) {
                    uint32_t sid = sess_ids[i];
                    cb_slot_t *sl = &slots[sid];
                    jko_cb_req_t *r = sl->req;
                    q4_session_t *s = &e->sessions[sid];
                    uint32_t toff = tok_offs[i];
                    int nd = sess_nd[i];
                    int n_acc = 0;
                    while (n_acc < nd && preds[toff + (uint32_t)n_acc] == sess_drafts[i][n_acc]) n_acc++;
                    uint32_t bonus    = preds[toff + (uint32_t)n_acc];
                    uint32_t n_commit = (uint32_t)(n_acc + 1);
                    uint32_t base_pos = s->pos;

                    s->gdn_slot = (s->gdn_slot + n_commit) % Q4_RING;
                    s->ple_slot = (s->ple_slot + n_commit) % Q4_RING;
                    s->pos      = base_pos + n_commit;
                    uint32_t nb = s->ring_back + n_commit, lim = (Q4_RING - 1u) - (sess_Bs[i] - n_commit);
                    s->ring_back = (nb < lim) ? nb : lim;
                    sl->gpu_dec_ns     += gns / S_dec;
                    sl->spec_steps++;
                    sl->spec_committed += n_commit;
                    if (use_cb_spec && sl->df_warm) {
                        sl->pend_inj_off = toff;
                        sl->pend_inj_pos = base_pos;
                        sl->pend_inj_cnt = n_commit;
                        sl->pend_inj_bs  = 0;
                    } else {
                        sl->df_warm = false;
                    }

                    for (int k = 0; k < n_acc && !sl->stopped && sl->n_gen < r->max_tokens; k++) {
                        uint32_t tk = sess_drafts[i][k];
                        if (tk == eos_id || tk == im_end_id) { sl->stopped = true; break; }
                        jko_tokenizer_decode(e->tok, tk, dec_buf, sizeof(dec_buf));
                        if (r->cb && !r->cb(dec_buf, tk, r->cb_user)) { sl->stopped = true; break; }
                        sl->n_gen++;
                    }
                    if (!sl->stopped && sl->n_gen < r->max_tokens) {
                        if (bonus == eos_id || bonus == im_end_id) {
                            sl->stopped = true;
                        } else {
                            jko_tokenizer_decode(e->tok, bonus, dec_buf, sizeof(dec_buf));
                            if (r->cb && !r->cb(dec_buf, bonus, r->cb_user)) sl->stopped = true;
                            else { sl->n_gen++; sl->next_tok = bonus; }
                        }
                    }
                    if (sl->stopped || sl->n_gen >= r->max_tokens) {
                        if (sl->pend_inj_cnt > 0 && e->dflash) {
                            jko_dflash2_select_session(e->dflash, sid);
                            jko_dflash2_inject_vram_split(
                                e->dflash,
                                e->dflash_taps + (size_t)sl->pend_inj_off * (5ULL * Q4_D_MODEL),
                                sl->pend_inj_pos, sl->pend_inj_cnt, sl->pend_inj_bs);
                            sl->pend_inj_cnt = 0; sl->pend_inj_bs = 0; sl->pend_inj_off = 0;
                        }
                        cb_finish_slot(e, sl);
                    }
                }
            }
        }

        jko_cb_step_guard_leave(&cb_guard, &e->js_active, &e->stochastic_active);
        pthread_mutex_unlock(&e->mu);
    }
    return NULL;
}

int jko_engine_submit_tokens_ex(
    jko_engine_t         *e,
    const char           *session_id,
    const uint32_t       *in_prompt_toks,
    int                   n_prompt,
    int                   max_tokens,
    const jko_req_opts_t *opts,
    jko_token_cb_t        cb,
    void                 *cb_user,
    jko_gen_stats_t      *out_stats) {

    if (!e || !in_prompt_toks || n_prompt <= 0 || max_tokens <= 0) return -1;
    if (jko_engine_is_inkling2(e)) {
        return jko_ink_submit_tokens_ex(e, session_id, in_prompt_toks, n_prompt, max_tokens, opts, cb, cb_user, out_stats);
    }
    const bool has_schema = (opts && opts->json_schema && opts->json_schema[0]);
    const bool has_vis    = (opts && opts->vis_embeds && opts->vis_n_tokens > 0);
    const bool stateless  = (opts && opts->stateless);
    bool is_stoch = false;
    if (opts && opts->sample_params) {
        is_stoch = (opts->sample_params->temperature > 0.0f || opts->sample_params->repeat_penalty > 1.001f);
    } else {
        pthread_mutex_lock(&e->mu);
        is_stoch = (e->sample_cfg.temperature > 0.0f || e->sample_cfg.repeat_penalty > 1.001f);
        pthread_mutex_unlock(&e->mu);
    }
    if (!e->cb_started || e->max_sessions <= 1 || has_schema || has_vis || is_stoch || stateless) {
        return jko_engine_generate_tokens_ex(e, session_id, in_prompt_toks, n_prompt, max_tokens, opts, cb, cb_user, out_stats);
    }

    int max_p = (e->max_ctx > 16) ? (int)(e->max_ctx - 16) : 1;
    if (n_prompt > max_p) n_prompt = max_p;

    uint32_t *prompt_toks = malloc((size_t)n_prompt * sizeof(uint32_t));
    if (!prompt_toks) return -1;
    memcpy(prompt_toks, in_prompt_toks, (size_t)n_prompt * sizeof(uint32_t));

    jko_cb_req_t req;
    memset(&req, 0, sizeof(req));
    if (session_id && session_id[0]) snprintf(req.session_id, sizeof(req.session_id), "%s", session_id);
    req.prompt_toks = prompt_toks;
    req.n_prompt    = n_prompt;
    req.max_tokens  = max_tokens;
    req.cb          = cb;
    req.cb_user     = cb_user;
    req.out_stats   = out_stats;
    pthread_mutex_init(&req.done_mu, NULL);
    pthread_cond_init(&req.done_cv, NULL);

    pthread_mutex_lock(&e->cb_gate.mu);
    if (e->cb_q_tail) e->cb_q_tail->next = &req;
    else              e->cb_q_head       = &req;
    e->cb_q_tail = &req;
    pthread_cond_signal(&e->cb_gate.cv);
    pthread_mutex_unlock(&e->cb_gate.mu);

    pthread_mutex_lock(&req.done_mu);
    while (!req.done) pthread_cond_wait(&req.done_cv, &req.done_mu);
    pthread_mutex_unlock(&req.done_mu);

    pthread_cond_destroy(&req.done_cv);
    pthread_mutex_destroy(&req.done_mu);
    free(prompt_toks);
    return req.out_ngen;
}

int jko_engine_submit_request(
    jko_engine_t    *e,
    const char      *session_id,
    const char      *prompt,
    int              max_tokens,
    bool             use_chat_template,
    bool             enable_thinking,
    jko_token_cb_t   cb,
    void            *cb_user,
    jko_gen_stats_t *out_stats) {

    if (!e || !prompt || max_tokens <= 0) return -1;
    if (jko_engine_is_inkling2(e)) {
        return jko_ink_submit_request(e, session_id, prompt, max_tokens, use_chat_template, enable_thinking, cb, cb_user, out_stats);
    }
    uint32_t *prompt_toks = NULL;
    int n_prompt = q4_encode_prompt_alloc(e, prompt, use_chat_template, enable_thinking, &prompt_toks);
    if (n_prompt <= 0) return -1;
    int rc = jko_engine_submit_tokens_ex(e, session_id, prompt_toks, n_prompt, max_tokens, NULL, cb, cb_user, out_stats);
    free(prompt_toks);
    return rc;
}

typedef struct {
    char stop[32];
    char tail[64];
    size_t tail_len;
} cli_stop_ctx_t;

static bool cli_print_cb(const char *piece, uint32_t tok_id, void *user) {
    (void)tok_id;
    cli_stop_ctx_t *sc = (cli_stop_ctx_t *)user;
    if (sc && sc->stop[0] && piece && piece[0]) {
        size_t plen = strlen(piece);
        if (plen >= sizeof(sc->tail) - 1) {
            memcpy(sc->tail, piece + plen - (sizeof(sc->tail) - 1), sizeof(sc->tail) - 1);
            sc->tail_len = sizeof(sc->tail) - 1;
        } else {
            if (sc->tail_len + plen >= sizeof(sc->tail)) {
                size_t keep = sizeof(sc->tail) - 1 - plen;
                memmove(sc->tail, sc->tail + (sc->tail_len - keep), keep);
                sc->tail_len = keep;
            }
            memcpy(sc->tail + sc->tail_len, piece, plen);
            sc->tail_len += plen;
        }
        sc->tail[sc->tail_len] = '\0';
        if (strstr(sc->tail, sc->stop) != NULL) return false;
    }
    fputs(piece, stdout);
    fflush(stdout);
    return true;
}

int jko_qwen4_run(
    const char *model_path,
    const char *draft_path,
    const char *prompt,
    int         max_tokens,
    bool        use_chat_template,
    bool        enable_thinking,
    const void *gemv_hsaco, size_t gemv_hsaco_sz,
    const void *ops_hsaco,  size_t ops_hsaco_sz) {

    printf("========================================================================\n");
    printf("  jaikooo Turbo — Bare-Metal Strix Halo Engine (Qwen4-35B-A3B%s)\n",
           (draft_path && draft_path[0]) ? " + GPU DFlash2" : "");
    printf("========================================================================\n");

    jko_engine_t *eng = jko_engine_open(model_path, draft_path, gemv_hsaco, gemv_hsaco_sz, ops_hsaco, ops_hsaco_sz);
    if (!eng) return 1;

    jko_sample_params_t sp = {0};
    const char *ev;
    if ((ev = getenv("JKO_TEMP")))           sp.temperature    = strtof(ev, NULL);
    if ((ev = getenv("JKO_TOP_P")))          sp.top_p          = strtof(ev, NULL);
    if ((ev = getenv("JKO_MIN_P")))          sp.min_p          = strtof(ev, NULL);
    if ((ev = getenv("JKO_TOP_K")))          sp.top_k          = atoi(ev);
    if ((ev = getenv("JKO_REPEAT_PENALTY"))) sp.repeat_penalty = strtof(ev, NULL);
    if ((ev = getenv("JKO_SEED")))           sp.seed           = strtoull(ev, NULL, 10);
    jko_engine_set_sample_params(eng, &sp);

    cli_stop_ctx_t sctx = {0};
    if ((ev = getenv("JKO_STOP"))) snprintf(sctx.stop, sizeof(sctx.stop), "%s", ev);

    printf("  Prompt        : \"%s\"\n", prompt);
    printf("------------------------------------------------------------------------\n");

    jko_gen_stats_t st = {0};
    int gen_rc = jko_engine_generate(eng, prompt, max_tokens, use_chat_template, enable_thinking, cli_print_cb, &sctx, &st);
    if (gen_rc < 0) {
        fprintf(stderr, "\n[jaikooo] Generation failed (prompt exceeds context or invalid input)\n");
        jko_engine_close(eng);
        return 1;
    }

    double watts = jko_sys_read_watts();
    printf("\n------------------------------------------------------------------------\n");
    printf("  Prefill       : %d tokens in %.1f ms (%.1f tok/s)\n",
           st.prompt_tokens, st.prefill_ms, (st.prefill_ms > 0.0) ? ((double)st.prompt_tokens / (st.prefill_ms / 1e3)) : 0.0);
    if (st.dflash2_active) {
        printf("  Decode DFlash2: %d tokens -> %.2f tok/s (AL=%.2f over %llu steps, GPU %.2f ms/tok)\n",
               st.generated_tokens, st.decode_tps, st.spec_accept_len,
               (unsigned long long)st.spec_verify_steps, st.gpu_ms_per_tok);
    } else {
        printf("  Decode (M=1)  : %d tokens -> %.2f tok/s (GPU %.2f ms/tok, ~%.1f GB/s eff)\n",
               st.generated_tokens, st.decode_tps, st.gpu_ms_per_tok, st.eff_gbs);
    }
    if (!jko_engine_is_inkling2(eng) && eng->prof_hc_ns > 0) {
        printf("  --- GPU Stage Breakdown ---\n"
               "    GDN GEMVs (30L) : %5.2f ms | GDN Core BF16 (30L) : %5.2f ms\n"
               "    QSA GEMVs (10L) : %5.2f ms | QSA Core (10L)      : %5.2f ms\n"
               "    MoE Exps (40L)  : %5.2f ms | MoE FWHT+SwiGLU     : %5.2f ms\n"
               "    MoE Route+ShExp : %5.2f ms | MoE Reduce (40L)    : %5.2f ms\n"
               "    Hyper-Conn (40L): %5.2f ms | LM Head+Argmax      : %5.2f ms\n",
               eng->prof_gdn_gemv_ns/1e6, eng->prof_gdn_core_ns/1e6,
               eng->prof_qsa_gemv_ns/1e6, eng->prof_qsa_core_ns/1e6,
               eng->prof_moe_exps_ns/1e6, eng->prof_moe_fwht_ns/1e6,
               eng->prof_moe_route_ns/1e6, eng->prof_shexp_ns/1e6,
               eng->prof_hc_ns/1e6, eng->prof_lmhead_ns/1e6);
    }
    const char *kv_str = jko_engine_is_inkling2(eng) ? "40-SWA+8-Global FP16"
                       : ((eng->kv_pool.kv_mode == 2) ? "Q4_0" : ((eng->kv_pool.kv_mode == 1) ? "Q8_0" : "FP16"));
    printf("  Memory / Pwr  : Host RSS %.1f MiB | VRAM %.2f GiB (%s KV) | %.1f W (%.2f tok/s/W)\n",
           st.rss_mib, st.vram_gib, kv_str,
           watts, (watts > 0.0) ? (st.decode_tps / watts) : 0.0);
    printf("========================================================================\n");

    jko_engine_close(eng);
    return 0;
}
