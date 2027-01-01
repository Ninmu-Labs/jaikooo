// jaikooo — Native gfx1151 (RDNA 3.5) Inkling 2 Mini (inkling2_loop) Engine
// Ninmu Labs (London, UK) — Zero-spill Wave32 + Split-Stream NVFP4 + 40x SWA / 8x Paged Global KV

#include "jaikooo.h"
#define JKO_JS_DECL_ONLY
#include "json_schema.h"
#include "jko_req_scope.h"

#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

// ---------- Fixed Inkling 2 Mini Architecture Constants ----------
static constexpr uint32_t INK_D          = 2304;
static constexpr uint32_t INK_N_KV       = 8;
static constexpr uint32_t INK_HD         = 128;
static constexpr uint32_t INK_N_EXP      = 128;
static constexpr uint32_t INK_N_USED     = 8;
static constexpr uint32_t INK_FF_EXP     = 1152;
static constexpr uint32_t INK_SWA        = 1024;
static constexpr uint32_t INK_PAGE_SIZE  = 64;
static constexpr uint32_t INK_PHYS_MAX   = 24;
static constexpr uint32_t INK_LOOP_MAX   = 12;
static constexpr uint32_t INK_SLOTS_MAX  = 48;
static constexpr uint32_t INK_SWA_SLOTS  = 40;
static constexpr uint32_t INK_GL_SLOTS   = 8;
static constexpr uint32_t INK_MAX_CHUNK  = 16384;
static constexpr uint32_t INK_MAX_SPLITS = 32;
static constexpr uint32_t INK_MAX_SESS   = 8;
static constexpr uint32_t INK_CONV_RING  = 9;

// Conv state offsets per logical layer slot (in floats, for 1 ring slot of 3*C floats):
//   k_conv (1024) + v_conv (1024) + attn_post (2304) + ffn_post (2304) = 6656 channels
//   Each conv has its own [9, 3, C] contiguous block so ink_sconv_w32 indexes slot*3*C directly!
static constexpr size_t INK_CONV_K_FLOATS = (size_t)INK_CONV_RING * 3 * 1024;
static constexpr size_t INK_CONV_V_FLOATS = (size_t)INK_CONV_RING * 3 * 1024;
static constexpr size_t INK_CONV_A_FLOATS = (size_t)INK_CONV_RING * 3 * 2304;
static constexpr size_t INK_CONV_F_FLOATS = (size_t)INK_CONV_RING * 3 * 2304;
static constexpr size_t INK_CONV_SLOT_FLOATS =
    INK_CONV_K_FLOATS + INK_CONV_V_FLOATS + INK_CONV_A_FLOATS + INK_CONV_F_FLOATS;

// ---------- Per-Physical-Layer Weights (VRAM Resident) ----------
typedef struct {
    bool  is_swa;
    bool  moe_is_nvfp4;
    void *wq, *wk, *wv, *wo, *wgate, *wrel;      // Q8_0
    void *q_clip, *r_clip, *rel_bias, *rel_bias_f16;            // F32
    void *sink_proj;                             // BF16 [24, 2304]
    void *k_conv, *v_conv, *attn_post_conv, *ffn_post_conv; // F32 [C, 4]
    void *attn_norm;                             // SWA: F32 [2304]
    void *q_inp_norm, *k_inp_norm, *v_inp_norm;  // Global: F32 [2304]
    void *k_conv_proj, *v_conv_proj;             // Global: BF16 [32, 2304]
    void *attn_res_query;                        // F32 [2304] or [3*2304] (NULL at ip==0)
    void *ffn_res_query;                         // F32 [2304]
    void *ffn_norm;                              // F32 [2304]
    void *ffn_gate_inp;                          // F32 [128, 2304]
    void *exp_probs_b;                           // F32 [128] (or zero fallback)
    bool  has_exp_bias;
    // MoE experts: NVFP4 split-stream (ip < 20) OR Q8_0 (ip >= 20)
    void *gu_nib, *gu_ue, *gu_sc;                // NVFP4 gate_up
    void *dn_nib, *dn_ue, *dn_sc;                // NVFP4 down
    void *gu_q8, *dn_q8;                         // Q8_0 gate_up / down
} ink_layer_t;

typedef struct {
    void *msg_query;                             // F32 [4, 2304]
    void *ctrl_down[4];                          // F32 [64, 4608]
    void *ctrl_gain[4];                          // F32 [2304, 64]
    void *ctrl_forget[4];                        // F32 [2304, 64]
} ink_loop_t;

// ---------- Per-Session State ----------
typedef struct {
    char      id[64];
    bool      in_use;
    bool      active;
    uint32_t  pos;
    uint32_t  conv_slot;                         // 0..8
    uint32_t  n_pages;
    int32_t  *page_table;                        // [max_pages] UMA
    uint32_t *tok_hist;                          // [max_ctx] host RAM
    void     *swa_k;                             // [40, 1024, 8, 128] FP16 VRAM (80 MiB)
    void     *swa_v;                             // [40, 1024, 8, 128] FP16 VRAM (80 MiB)
    float    *conv_vram;                         // [48 * INK_CONV_SLOT_FLOATS] F32 VRAM (32.9 MiB)
    // DSpark per-session SWA-1025 KV (3 layers = 12.6 MiB total) + anchor f_rnn
    void     *ds_k_swa[3];
    void     *ds_v_swa[3];
    float    *ds_f_rnn;                          // [2304] F32
    uint32_t  ds_ctx_len;
    uint64_t  last_used_ns;
} ink_session_t;

// ---------- Continuous Batching Metadata & Queue ----------
typedef struct {
    uint64_t conv_vram;
    uint64_t swa_k;
    uint64_t swa_v;
    uint64_t page_table;
    uint64_t pos;
    uint64_t conv_slot;
} ink_cb_tok_t; // 48 bytes (6 x u64)

typedef struct ink_cb_req {
    char             session_id[64];
    uint32_t        *prompt_toks;
    int              n_prompt;
    int              max_tokens;
    jko_token_cb_t   cb;
    void            *cb_user;
    jko_gen_stats_t *out_stats;
    uint64_t         t_submit_ns;
    int              result;
    bool             done;
    pthread_mutex_t  done_mu;
    pthread_cond_t   done_cv;
    struct ink_cb_req *next;
} ink_cb_req_t;

typedef struct {
    bool          in_use;
    bool          decoding;
    bool          stopped;
    bool          context_exhausted;
    bool          pre_init;
    ink_cb_req_t *req;
    uint32_t      cached;
    uint32_t      cur_pos;
    uint32_t      remain;
    uint32_t      ckpt_target;
    uint32_t      next_tok;
    int           n_gen;
    uint64_t      t_pre0_ns, t_pre1_ns, t_dec0_ns, t_first_tok_ns;
    uint64_t      gpu_dec_ns, ds_draft_ns, spec_steps, spec_acc;
    bool          has_pending_inj;
    uint32_t      pend_inj_pos, pend_inj_n, pend_tap_off;
    float         ema_acc;
    uint8_t       plu_cooldown;
    char          tail_buf[128];
    size_t        tail_len;
} ink_cb_slot_t;

// ---------- Main Inkling 2 Mini Engine Struct ----------
typedef struct {
    uint32_t         arch_kind;                  // MUST be first field == JKO_ARCH_INKLING2!
    pthread_mutex_t  mu;
    jko_gguf_t       gguf;
    jko_gpu_t       *gpu;
    jko_tokenizer_t *tok;

    uint32_t n_phys, loop_start, loop_end, n_passes, n_slots;
    uint32_t v_pad, v_unpad;
    uint32_t max_ctx, max_sessions;
    uint32_t max_pages, total_pages;
    uint32_t slot_swa_idx[INK_SLOTS_MAX];        // 0..39 for SWA slots
    uint32_t slot_gl_idx[INK_SLOTS_MAX];         // 0..7 for Global slots
    bool     slot_is_swa[INK_SLOTS_MAX];

    // Weights
    void       *tok_embd, *tok_norm;
    void       *output_w, *output_norm, *output_res_query;
    void       *zero_buf;                        // 4 KiB zero VRAM (fallback bias / dummy dyn_taps)
    ink_layer_t layers[INK_PHYS_MAX];
    ink_loop_t  loops[INK_LOOP_MAX];

    // Paged Global KV Pool (shared across sessions, 8 logical global slots)
    void     *gl_k_pool;                         // [8, total_pages*64, 8, 128] FP16 VRAM
    void     *gl_v_pool;                         // [8, total_pages*64, 8, 128] FP16 VRAM
    uint16_t *page_refcnt;                       // [total_pages] host
    uint32_t  pages_used;

    // Sessions + Shared-Prefix CoW Checkpoint (exact 64-tok page boundary, <1ms D2D restore!)
    ink_session_t sess[INK_MAX_SESS];
    ink_session_t ckpt;

    // Kernels
    jko_kernel_t k_q8, k_q8_wide, k_q8_sdot4_batch, k_q8_wmma, k_q8_wmma_lds256, k_q8_xf16_4w, k_quant_q8;
    jko_kernel_t k_f16_batch;
    jko_kernel_t k_am_s1, k_am_s2;
    jko_kernel_t k_embd_norm, k_attnres_rmsnorm, k_ctrl_norm, k_ctrl_down_wmma, k_ctrl_apply_wmma, k_ctrl_apply_f16;
    jko_kernel_t k_rmsnorm_q8, k_rmsnorm_f16_fast, k_bf16_gemm, k_bf16_gemm_wmma, k_sconv, k_sconv_par, k_qkvr_prep;
    jko_kernel_t k_attn_splitk, k_attn_gqa3, k_attn_flash, k_attn_flash_gl_fast, k_attn_flash_swa_8k, k_attn_reduce, k_gate_mul_q8, k_add_f32;
    jko_kernel_t k_moe_topk8, k_situ_q8, k_moe_reduce, k_moe_reduce_f16, k_softcap;
    jko_kernel_t k_moe_grp_cnt, k_moe_grp_emit, k_moe_nvfp4_grp, k_moe_q8_grp;
    jko_kernel_t k_moe_nvfp4_wmma, k_moe_nvfp4_full, k_f32_to_bf16;
    jko_kernel_t k_ds_ctx_mix, k_ds_build_inp, k_ds_qknorm_rope, k_ds_swa_attn;
    jko_kernel_t k_ds_swiglu_q8, k_ds_rnn_prep, k_ds_rnn_gate, k_ds_markov_bias;

    // Optional 100%-GPU 3-Layer DSpark Speculative Drafter (block_size=8)
    bool       ds_active;
    jko_gguf_t ds_gguf;
    void      *ds_tok_norm, *ds_mask_embd, *ds_output_norm;
    void      *ds_mk_ctx_mix, *ds_mk_ctx_norm, *ds_joint_proj, *ds_joint_bias;
    void      *ds_mk_w1, *ds_mk_w2, *ds_mk_w2_b;
    void      *ds_attn_norm[3], *ds_ffn_norm[3];
    void      *ds_wq[3], *ds_wk[3], *ds_wv[3], *ds_wo[3];
    void      *ds_q_norm[3], *ds_k_norm[3];
    void      *ds_wgate[3], *ds_wup[3], *ds_wdown[3];
    void      *ds_ctx_mix[3], *ds_ctx_norm[3], *ds_wk_ctx[3], *ds_wv_ctx[3], *ds_k_ctx_norm[3];
    float     *d_tap[4];                         // 4 * [128, 2304] target feature taps [5, 23, 41, 48]
    float     *d_ds_gate, *d_ds_up;              // [8, 9216] each
    int8_t    *d_ds_ff_i8;                       // [8, 9216]
    float     *d_ds_ff_sc;                       // [8, 288]
    float     *d_ds_hidden;                      // [8, 2304]
    float     *d_ds_rnn_st;                      // [256]
    float     *d_ds_joint_in, *d_ds_joint_out, *d_ds_markov; // [5120], [768], [256]
    float     *d_ds_step_logits;                 // [V_pad]
    uint32_t  *d_ds_anchor;                      // [1] UMA
    uint32_t  *d_ds_drafts;                      // [8] UMA

    // Static activation & block-residual VRAM buffers (for B <= INK_MAX_CHUNK = 128)
    uint32_t *d_tok_ids;                         // [128] UMA
    uint32_t *d_argmax_id;                       // [8] UMA
    uint16_t *d_b0, *d_b1, *d_b2_a, *d_b2_b, *d_b3; // BF16 AttnRes blocks
    float    *d_out_a, *d_out_b;
    float    *d_cur, *d_ffn_inp, *d_wo_out, *d_post;                    // [128, 2304] each
    float    *d_attn_in;                         // [3 * 128, 2304]
    float    *d_msgs;                            // [4 * 128, 2304]
    float    *d_ctrl_in;                         // [B, 4608]
    float    *d_ctrl_gate;                       // [B, 64]
    float    *d_ctrl_out[3];                     // 3 * [B, 2304]
    float    *d_x_f32[3];                        // 3 * [128, 2304]
    int8_t   *d_x_i8[3];                         // 3 * [128, 2304]
    float    *d_x_sc[3];                         // 3 * [128, 72]
    float    *d_Q, *d_Gate, *d_attn_out;         // [128, 3072] each
    float    *d_K, *d_V, *d_Kc, *d_Vc;           // [128, 1024] each
    float    *d_R;                               // [128, 384]
    float    *d_sinks;                           // [128, 24]
    float    *d_k_dyn, *d_v_dyn;                 // [128, 32]
    float    *d_o_f32;                           // [128, 3072]
    int8_t   *d_o_i8;                            // [128, 3072]
    float    *d_o_sc;                            // [128, 96]
    float    *d_pm, *d_pl, *d_po;                // Split-K partials [8*24*32], [8*24*32*128]
    float    *d_router;                          // [128, 128]
    uint32_t *d_exp_ids;                         // [128, 8]
    float    *d_exp_w;                           // [128, 8]
    uint32_t *d_grp_exp, *d_grp_cnt, *d_grp_tok, *d_grp_out, *d_grp_tot; // Grouped-4 MoE (max_G <= 384)
    float    *d_gu_out;                          // [128*8, 2304]
    int8_t   *d_situ_i8;                         // [128*8, 1152]
    float    *d_situ_sc;                         // [128*8, 36]
    float    *d_dn_out;                          // [128*8, 2304]
    uint16_t *d_x_f16[3], *d_o_f16;              // FP16 prefill activations for W_Q8 x X_F16!
    uint16_t *d_situ_f16;                        // [INK_MAX_CHUNK*8, 1152] FP16
    float    *d_logits;                          // [8, V_pad]
    float    *d_am_v;                            // [8, 256]
    uint32_t *d_am_i;                            // [8, 256]
    float    *h_logits;                          // [V_unpad] UMA for stochastic sampling
    uint8_t  *uma_stg;                           // Reusable UMA SDMA staging buffer
    size_t    uma_stg_sz;

    // Static device pointer tables for ink_attnres_mix_w32 (7 immutable tables in VRAM)
    void *d_ptrs_b0, *d_ptrs_b01, *d_ptrs_b012_a, *d_ptrs_b012_b, *d_ptrs_b0123;
    void *d_ptrs_bank_a, *d_ptrs_bank_b;

    // Sampling & stats
    jko_sample_params_t sp;
    uint64_t            rng_state;
    uint64_t            rng_nonce;
    bool                js_active;
    jko_js_schema_t     js_schema;
    jko_js_pda_t        js_pda;
    double              load_s;
    size_t              vram_bytes;
    char                model_name[128];
    pthread_mutex_t     stats_mu; // Leaf mutex for deadlock-free jko_ink_get_stats() from callbacks
    jko_gen_stats_t     last_stats;
    uint32_t            stats_pages_used;

    // Continuous batching worker state
    bool             cb_started;
    bool             cb_active;
    uint32_t         cb_k;       // 0/1 = 1 tok/sess, 2..4 = batched DSpark K toks/sess
    pthread_t        cb_thr;
    jko_cb_gate_t    cb_gate;
    ink_cb_req_t    *cb_head;
    ink_cb_req_t    *cb_tail;
    ink_cb_tok_t    *d_cb_meta; // [INK_MAX_SESS] UMA (384 bytes)

    // Allocation tracking for clean teardown
    void **vram_allocs;
    size_t n_vram_allocs, cap_vram_allocs;
    void **uma_allocs;
    size_t n_uma_allocs, cap_uma_allocs;
} jko_ink_t;

// ---------- Allocator Tracking Helpers ----------
static void *ink_vram(jko_ink_t *e, size_t bytes) {
    void *p = jko_gpu_alloc_vram(e->gpu, bytes);
    if (!p) return NULL;
    if (e->n_vram_allocs == e->cap_vram_allocs) {
        size_t nc = e->cap_vram_allocs ? e->cap_vram_allocs * 2 : 512;
        e->vram_allocs = realloc(e->vram_allocs, nc * sizeof(void *));
        e->cap_vram_allocs = nc;
    }
    e->vram_allocs[e->n_vram_allocs++] = p;
    e->vram_bytes += bytes;
    return p;
}

static void *ink_uma(jko_ink_t *e, size_t bytes) {
    void *p = jko_gpu_alloc_uma(e->gpu, bytes);
    if (!p) return NULL;
    if (e->n_uma_allocs == e->cap_uma_allocs) {
        size_t nc = e->cap_uma_allocs ? e->cap_uma_allocs * 2 : 64;
        e->uma_allocs = realloc(e->uma_allocs, nc * sizeof(void *));
        e->cap_uma_allocs = nc;
    }
    e->uma_allocs[e->n_uma_allocs++] = p;
    return p;
}

static int ink_h2d_host(jko_ink_t *e, void *dst_vram, const void *src_host, size_t bytes) {
    if (bytes == 0) return 0;
    const size_t chunk = e->uma_stg_sz;
    size_t off = 0;
    while (off < bytes) {
        size_t n = (bytes - off < chunk) ? (bytes - off) : chunk;
        memcpy(e->uma_stg, (const uint8_t *)src_host + off, n);
        if (jko_gpu_copy_h2d(e->gpu, (uint8_t *)dst_vram + off, e->uma_stg, n) != 0) return -1;
        off += n;
    }
    return 0;
}

static int ink_vram_zero(jko_ink_t *e, void *dst_vram, size_t bytes) {
    if (bytes == 0) return 0;
    const size_t chunk = e->uma_stg_sz;
    size_t zlen = (bytes < chunk) ? bytes : chunk;
    memset(e->uma_stg, 0, zlen);
    size_t off = 0;
    while (off < bytes) {
        size_t n = (bytes - off < zlen) ? (bytes - off) : zlen;
        if (jko_gpu_copy_h2d(e->gpu, (uint8_t *)dst_vram + off, e->uma_stg, n) != 0) return -1;
        off += n;
    }
    return 0;
}

static void *ink_upload_tensor_from(jko_ink_t *e, const jko_gguf_t *g, const char *name, bool required, uint32_t *out_type) {
    const jko_gguf_tensor_t *t = jko_gguf_find_tensor(g, name);
    if (!t) {
        if (required) fprintf(stderr, "[inkling2] missing required tensor: %s\n", name);
        return NULL;
    }
    if (out_type) *out_type = t->type;
    void *dst = ink_vram(e, (size_t)t->nbytes);
    if (!dst) return NULL;
    const uint8_t *src = (const uint8_t *)g->mmap_base + g->data_offset + t->offset;
    if (ink_h2d_host(e, dst, src, (size_t)t->nbytes) != 0) return NULL;
    return dst;
}

static void *ink_upload_tensor(jko_ink_t *e, const char *name, bool required, uint32_t *out_type) {
    return ink_upload_tensor_from(e, &e->gguf, name, required, out_type);
}

// Lossless F32 -> FP16 upload via Zen 5 F16C (2x less DRAM + enables RDNA 3.5 FP16 WMMA!)
static void *ink_upload_f32_as_f16(jko_ink_t *e, const char *name) {
    const jko_gguf_tensor_t *t = jko_gguf_find_tensor(&e->gguf, name);
    if (!t || t->type != 0) {
        fprintf(stderr, "[inkling2] expected F32 tensor for FP16 upload: %s\n", name);
        return NULL;
    }
    size_t n_el = (size_t)(t->nbytes / 4);
    size_t f16_b = n_el * 2;
    const float *src = (const float *)((const uint8_t *)e->gguf.mmap_base + e->gguf.data_offset + t->offset);
    uint16_t *tmp = malloc(f16_b);
    if (!tmp) return NULL;
    size_t i = 0;
    for (; i + 8 <= n_el; i += 8) {
        __m256 v = _mm256_loadu_ps(src + i);
        __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(tmp + i), h);
    }
    for (; i < n_el; i++) {
        __m128 v = _mm_set_ss(src[i]);
        tmp[i] = (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
    }
    void *dst = ink_vram(e, f16_b);
    if (dst && ink_h2d_host(e, dst, tmp, f16_b) != 0) dst = NULL;
    free(tmp);
    return dst;
}

// ---------- Parallel 16-Thread NVFP4 Split-Stream Unpacker ----------
// Converts GGML block_nvfp4 ({ uint8_t d[4]; uint8_t qs[32]; }, 36B / 64 elems)
// into 16B-aligned split streams: nibbles[n_rows, K/2] + ue4m3[n_rows, K/16] (0 extra bytes!).
typedef struct {
    const uint8_t *src;
    uint8_t       *dst_nib;
    uint8_t       *dst_ue;
    uint64_t       row_beg, row_end;
    uint32_t       n_blk64;
} nvfp4_job_t;

static void *nvfp4_split_worker(void *arg) {
    nvfp4_job_t *j = (nvfp4_job_t *)arg;
    const size_t src_row_b = (size_t)j->n_blk64 * 36;
    const size_t nib_row_b = (size_t)j->n_blk64 * 32;
    const size_t ue_row_b  = (size_t)j->n_blk64 * 4;
    for (uint64_t r = j->row_beg; r < j->row_end; r++) {
        const uint8_t *s  = j->src + r * src_row_b;
        uint8_t       *dn = j->dst_nib + r * nib_row_b;
        uint8_t       *du = j->dst_ue  + r * ue_row_b;
        for (uint32_t b = 0; b < j->n_blk64; b++) {
            memcpy(du + (size_t)b * 4,  s + (size_t)b * 36,     4);
            memcpy(dn + (size_t)b * 32, s + (size_t)b * 36 + 4, 32);
        }
    }
    return NULL;
}

static bool ink_upload_nvfp4_split(jko_ink_t *e, const char *name, void **out_nib, void **out_ue) {
    const jko_gguf_tensor_t *t = jko_gguf_find_tensor(&e->gguf, name);
    if (!t || t->type != 40) {
        fprintf(stderr, "[inkling2] expected NVFP4 tensor %s (got type %u)\n", name, t ? t->type : 999u);
        return false;
    }
    uint64_t K      = t->dims[0];
    uint64_t n_rows = (t->n_dims >= 3) ? t->dims[1] * t->dims[2] : t->dims[1];
    uint32_t n_blk  = (uint32_t)(K / 64);
    size_t   nib_sz = (size_t)n_rows * (K / 2);
    size_t   ue_sz  = (size_t)n_rows * (K / 16);

    uint8_t *h_nib = malloc(nib_sz);
    uint8_t *h_ue  = malloc(ue_sz);
    if (!h_nib || !h_ue) { free(h_nib); free(h_ue); return false; }

    const uint8_t *src = (const uint8_t *)e->gguf.mmap_base + e->gguf.data_offset + t->offset;
    const int n_thr = 16;
    pthread_t th[16];
    nvfp4_job_t jobs[16];
    for (int i = 0; i < n_thr; i++) {
        jobs[i] = (nvfp4_job_t){
            .src = src, .dst_nib = h_nib, .dst_ue = h_ue,
            .row_beg = (n_rows * (uint64_t)i) / (uint64_t)n_thr,
            .row_end = (n_rows * (uint64_t)(i + 1)) / (uint64_t)n_thr,
            .n_blk64 = n_blk,
        };
        pthread_create(&th[i], NULL, nvfp4_split_worker, &jobs[i]);
    }
    for (int i = 0; i < n_thr; i++) pthread_join(th[i], NULL);

    *out_nib = ink_vram(e, nib_sz);
    *out_ue  = ink_vram(e, ue_sz);
    bool ok = (*out_nib && *out_ue &&
               ink_h2d_host(e, *out_nib, h_nib, nib_sz) == 0 &&
               ink_h2d_host(e, *out_ue,  h_ue,  ue_sz)  == 0);
    free(h_nib);
    free(h_ue);
    return ok;
}

// ---------- Paged Global KV Page Allocator ----------
static int32_t ink_alloc_page(jko_ink_t *e) {
    for (uint32_t p = 0; p < e->total_pages; p++) {
        if (e->page_refcnt[p] == 0) {
            e->page_refcnt[p] = 1;
            e->pages_used++;
            return (int32_t)p;
        }
    }
    return -1;
}

static void ink_free_session_pages(jko_ink_t *e, ink_session_t *s) {
    for (uint32_t i = 0; i < s->n_pages; i++) {
        int32_t p = s->page_table[i];
        if (p >= 0 && (uint32_t)p < e->total_pages && e->page_refcnt[p] > 0) {
            e->page_refcnt[p]--;
            if (e->page_refcnt[p] == 0 && e->pages_used > 0) e->pages_used--;
        }
        s->page_table[i] = -1;
    }
    s->n_pages = 0;
}

static void ink_reset_session_locked(jko_ink_t *e, ink_session_t *s) {
    ink_free_session_pages(e, s);
    s->pos = 0;
    s->conv_slot = 0;
    s->ds_ctx_len = 0;
    size_t conv_bytes = (size_t)e->n_slots * INK_CONV_SLOT_FLOATS * sizeof(float);
    ink_vram_zero(e, s->conv_vram, conv_bytes);
}

static bool ink_ensure_pages(jko_ink_t *e, ink_session_t *s, uint32_t end_pos) {
    uint32_t need = (end_pos + INK_PAGE_SIZE - 1) / INK_PAGE_SIZE;
    if (need > e->max_pages) return false;
    while (s->n_pages < need) {
        int32_t p = ink_alloc_page(e);
        if (p < 0) {
            // Reclaim pages from LRU idle session first, then checkpoint if needed
            int victim = -1;
            uint64_t best_ts = UINT64_MAX;
            for (uint32_t i = 0; i < e->max_sessions; i++) {
                ink_session_t *cand = &e->sess[i];
                if (cand == s || cand->n_pages == 0 || cand->active) continue;
                if (cand->last_used_ns < best_ts) { best_ts = cand->last_used_ns; victim = (int)i; }
            }
            if (victim >= 0) {
                ink_reset_session_locked(e, &e->sess[victim]);
                e->sess[victim].in_use = false;
                e->sess[victim].id[0] = '\0';
                p = ink_alloc_page(e);
            }
            if (p < 0 && e->ckpt.n_pages > 0) {
                ink_reset_session_locked(e, &e->ckpt);
                p = ink_alloc_page(e);
            }
            if (p < 0) return false;
        }
        s->page_table[s->n_pages++] = p;
    }
    return true;
}

static void ink_ckpt_copy_state_locked(jko_ink_t *e, ink_session_t *dst, const ink_session_t *src) {
    ink_free_session_pages(e, dst);
    for (uint32_t i = 0; i < src->n_pages; i++) {
        int32_t p = src->page_table[i];
        dst->page_table[i] = p;
        if (p >= 0 && (uint32_t)p < e->total_pages) e->page_refcnt[p]++;
    }
    dst->n_pages    = src->n_pages;
    dst->pos        = src->pos;
    dst->conv_slot  = src->conv_slot;
    dst->ds_ctx_len = src->ds_ctx_len;
    if (src->pos > 0) memcpy(dst->tok_hist, src->tok_hist, (size_t)src->pos * sizeof(uint32_t));

    size_t swa_bytes  = (size_t)INK_SWA_SLOTS * INK_SWA * INK_N_KV * INK_HD * sizeof(uint16_t);
    size_t conv_bytes = (size_t)e->n_slots * INK_CONV_SLOT_FLOATS * sizeof(float);
    jko_gpu_copy_d2d(e->gpu, dst->swa_k,     src->swa_k,     swa_bytes);
    jko_gpu_copy_d2d(e->gpu, dst->swa_v,     src->swa_v,     swa_bytes);
    jko_gpu_copy_d2d(e->gpu, dst->conv_vram, src->conv_vram, conv_bytes);
    if (e->ds_active && dst->ds_f_rnn && src->ds_f_rnn) {
        size_t ds_kv_b = (size_t)1025 * INK_N_KV * INK_HD * sizeof(uint16_t);
        for (int l = 0; l < 3; l++) {
            jko_gpu_copy_d2d(e->gpu, dst->ds_k_swa[l], src->ds_k_swa[l], ds_kv_b);
            jko_gpu_copy_d2d(e->gpu, dst->ds_v_swa[l], src->ds_v_swa[l], ds_kv_b);
        }
        jko_gpu_copy_d2d(e->gpu, dst->ds_f_rnn, src->ds_f_rnn, (size_t)INK_D * sizeof(float));
    }
}

// ---------- GPU Enqueue Helpers ----------
__attribute__((noinline))
static void enq_q8_matmul_ex(
    jko_ink_t *e, void *w_q8, float *x_f32, int8_t *x_i8, float *x_sc, float *y,
    uint32_t N, uint32_t K, uint32_t B, bool wide_m1, bool bar) {
    if (B == 1) {
        struct { void *w, *x, *y; uint32_t N, K; } ka = { w_q8, x_f32, y, N, K };
        if (wide_m1) {
            jko_gpu_enqueue_ex(e->gpu, &e->k_q8_wide, &ka, sizeof(ka), N * 128, 128, bar);
        } else {
            jko_gpu_enqueue_ex(e->gpu, &e->k_q8, &ka, sizeof(ka), ((N + 3) / 4) * 128, 128, bar);
        }
        return;
    }
    const bool out_f16 = (N & 0x80000000u) != 0u;
    N &= 0x7FFFFFFFu;
    if (B >= 32 && (N % 128 == 0) && (K % 32 == 0)) {
        uint32_t n_wg = ((B + 127) / 128) * ((N + 127) / 128);
        if (!x_i8 && x_sc) {
            struct { void *w, *xf, *y; uint32_t N, K, M, ld; } ka = { w_q8, x_sc, y, N, K, B, N | (out_f16 ? 0x80000000u : 0u) };
            jko_gpu_enqueue_ex(e->gpu, &e->k_q8_xf16_4w, &ka, sizeof(ka), n_wg * 128, 128, bar);
            return;
        }
        uint32_t n_wg64 = ((B + 63) / 64) * ((N + 127) / 128);
        struct { void *w, *xi, *xs, *y; uint32_t N, K, M, ld; } ka = { w_q8, x_i8, x_sc, y, N, K, B, N };
        jko_gpu_enqueue_ex(e->gpu, &e->k_q8_wmma_lds256, &ka, sizeof(ka), n_wg64 * 128, 128, bar);
        return;
    }
    if (B > 8 && N >= 512 && (N % 64 == 0) && (K % 32 == 0)) {
        struct { void *w, *xi, *xs, *y; uint32_t N, K, M; } ka = { w_q8, x_i8, x_sc, y, N, K, B };
        uint32_t n_wg = ((N + 63) / 64) * ((B + 15) / 16);
        jko_gpu_enqueue_ex(e->gpu, &e->k_q8_wmma, &ka, sizeof(ka), n_wg * 128, 128, bar);
        return;
    }
    uint32_t nblk = K / 32;
    for (uint32_t off = 0; off < B; off += 8) {
        uint32_t sub = (B - off < 8) ? (B - off) : 8;
        struct { void *w, *xi, *xs, *y; uint32_t N, K, B; } ka = {
            w_q8,
            x_i8 + (size_t)off * K,
            x_sc + (size_t)off * nblk,
            y    + (size_t)off * N,
            N, K, sub
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_q8_sdot4_batch, &ka, sizeof(ka), ((N + 3) / 4) * 128, 128, (off == 0) ? bar : false);
    }
}

static inline void enq_q8_matmul(
    jko_ink_t *e, void *w_q8, float *x_f32, int8_t *x_i8, float *x_sc, float *y,
    uint32_t N, uint32_t K, uint32_t B, bool wide_m1) {
    enq_q8_matmul_ex(e, w_q8, x_f32, x_i8, x_sc, y, N, K, B, wide_m1, true);
}

__attribute__((noinline))
static void enq_f16_matmul_ex(jko_ink_t *e, void *w_f16, float *x, float *y, uint32_t N, uint32_t K, uint32_t B, bool bar) {
    if (B >= 16 && (N % 64 == 0) && (K % 32 == 0)) {
        struct { void *w, *x, *y; uint32_t N, K, M; } ka = { w_f16, x, y, N | 0x80000000u, K, B };
        uint32_t n_wg = ((B + 63) / 64) * ((N + 63) / 64);
        jko_gpu_enqueue_ex(e->gpu, &e->k_bf16_gemm_wmma, &ka, sizeof(ka), n_wg * 128, 128, bar);
        return;
    }
    for (uint32_t off = 0; off < B; off += 8) {
        uint32_t sub = (B - off < 8) ? (B - off) : 8;
        struct { void *w, *x, *y; uint32_t N, K, B; } ka = {
            w_f16, x + (size_t)off * K, y + (size_t)off * N, N, K, sub
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_f16_batch, &ka, sizeof(ka), ((N + 3) / 4) * 128, 128, (off == 0) ? bar : false);
    }
}

__attribute__((noinline))
static void enq_f16_matmul(jko_ink_t *e, void *w_f16, float *x, float *y, uint32_t N, uint32_t K, uint32_t B) {
    enq_f16_matmul_ex(e, w_f16, x, y, N, K, B, true);
}

__attribute__((noinline))
static void enq_rmsnorm_q8_ex(jko_ink_t *e, float *x, void *w, float *out_f32, int8_t *out_i8, float *out_sc, uint32_t D, uint32_t B, bool bar) {
    if ((D & 0x80000000u) && !out_f32 && !out_i8) {
        struct { void *x, *w, *o; uint32_t B; } kf = { x, w, out_sc, B };
        jko_gpu_enqueue_ex(e->gpu, &e->k_rmsnorm_f16_fast, &kf, sizeof(kf), B * 192u, 192, bar);
        return;
    }
    struct { void *x, *w, *of, *oi, *os; uint32_t D, B; } ka = { x, w, out_f32, out_i8, out_sc, D, B };
    jko_gpu_enqueue_ex(e->gpu, &e->k_rmsnorm_q8, &ka, sizeof(ka), B * 256, 256, bar);
}

__attribute__((noinline))
static void enq_rmsnorm_q8(jko_ink_t *e, float *x, void *w, float *out_f32, int8_t *out_i8, float *out_sc, uint32_t D, uint32_t B) {
    enq_rmsnorm_q8_ex(e, x, w, out_f32, out_i8, out_sc, D, B, true);
}

__attribute__((noinline))
static void enq_attnres_ex(jko_ink_t *e, void *blk_ptrs, float *cur, void *queries, void *norm_w, void *out, uint32_t n_blocks, uint32_t n_q, uint32_t B, bool bar) {
    struct { void *bp, *c, *q, *nw, *o; uint32_t nb, nq, B; } ka = { blk_ptrs, cur, queries, norm_w, out, n_blocks, n_q, B };
    jko_gpu_enqueue_ex(e->gpu, &e->k_attnres_rmsnorm, &ka, sizeof(ka), B * 192, 192, bar);
}

__attribute__((noinline))
static void enq_attnres_mix(jko_ink_t *e, void *blk_ptrs, float *cur, void *queries, float *out, uint32_t n_blocks, uint32_t n_q, uint32_t B) {
    enq_attnres_ex(e, blk_ptrs, cur, queries, NULL, out, n_blocks, n_q, B, true);
}

__attribute__((noinline))
static void enq_loop_ctrl(jko_ink_t *e, float *cur, float *msg, const ink_loop_t *lp, int c, float *out, uint32_t B) {
    const bool f16 = (B >= 32u);
    if (f16) {
        struct { void *c, *m, *w, *o; uint32_t B; } ka_d = { cur, msg, lp->ctrl_down[c], e->d_ctrl_gate, B };
        jko_gpu_enqueue(e->gpu, &e->k_ctrl_down_wmma, &ka_d, sizeof(ka_d), ((B + 31u) / 32u) * 128u, 128);
    } else {
        struct { void *c, *m, *gi; uint32_t B; } ka_n = { cur, msg, e->d_ctrl_in, B };
        jko_gpu_enqueue(e->gpu, &e->k_ctrl_norm, &ka_n, sizeof(ka_n), B * 192, 192);
        enq_f16_matmul(e, lp->ctrl_down[c], e->d_ctrl_in, e->d_ctrl_gate, 64, 4608, B);
    }
    if (B <= 8) {
        struct { void *c, *m, *g, *wg, *wf, *o; uint32_t B; } ka_f = {
            cur, msg, e->d_ctrl_gate, lp->ctrl_gain[c], lp->ctrl_forget[c], out, B
        };
        jko_gpu_enqueue(e->gpu, &e->k_ctrl_apply_f16, &ka_f, sizeof(ka_f), ((INK_D + 3) / 4) * 128, 128);
        return;
    }
    struct { void *c, *m, *g, *wg, *wf, *o; uint32_t B; } ka_w = {
        cur, msg, e->d_ctrl_gate, lp->ctrl_gain[c], lp->ctrl_forget[c], out, B | (f16 ? 0x80000000u : 0u)
    };
    uint32_t n_wg = ((B + 63u) / 64u) * (INK_D / 64u);
    jko_gpu_enqueue(e->gpu, &e->k_ctrl_apply_wmma, &ka_w, sizeof(ka_w), n_wg * 128u, 128);
}

// Concurrent 3-way Q/K/V loop controller (Wave 2Q: MALL-hot 2048-tok slice fused with RMSNorm -> 0 d_ctrl_out DRAM!)
static void enq_loop_ctrl_qkv_conc(jko_ink_t *e, float *cur_q, float *cur_k, float *cur_v, float *d_msgs, const ink_loop_t *lp, uint32_t B, void *nq, void *nk, void *nv) {
    float *curs[3] = { cur_q, cur_k, cur_v };
    void  *nws[3]  = { nq, nk, nv };
    size_t gt_stride = (size_t)B * 64u;
    if (B >= 32u) {
        // FP16 pointers (2 bytes/elem): 2048-tok slice = 28 MB -> 100% MALL-hot across ctrl_apply + RMSNorm!
        for (uint32_t off = 0; off < B; off += 2048u) {
            uint32_t sb = (B - off > 2048u) ? 2048u : (B - off);
            for (int c = 0; c < 3; c++) {
                struct { void *c, *m, *w, *o; uint32_t B; } ka_d = {
                    (uint16_t *)curs[c] + (size_t)off * INK_D,
                    (uint16_t *)d_msgs + (size_t)c * B * INK_D + (size_t)off * INK_D,
                    lp->ctrl_down[c],
                    e->d_ctrl_gate + (size_t)c * gt_stride + (size_t)off * 64u,
                    sb
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_ctrl_down_wmma, &ka_d, sizeof(ka_d), ((sb + 31u) / 32u) * 128u, 128, c == 0);
            }
            for (int c = 0; c < 3; c++) {
                struct { void *c, *m, *g, *wg, *wf, *o; uint32_t B; } ka_w = {
                    (uint16_t *)curs[c] + (size_t)off * INK_D,
                    (uint16_t *)d_msgs + (size_t)c * B * INK_D + (size_t)off * INK_D,
                    e->d_ctrl_gate + (size_t)c * gt_stride + (size_t)off * 64u,
                    lp->ctrl_gain[c], lp->ctrl_forget[c],
                    (uint16_t *)e->d_ctrl_out[c] + (size_t)off * INK_D,
                    sb | 0x80000000u
                };
                uint32_t n_wg = ((sb + 63u) / 64u) * (INK_D / 64u);
                jko_gpu_enqueue_ex(e->gpu, &e->k_ctrl_apply_wmma, &ka_w, sizeof(ka_w), n_wg * 128u, 128, c == 0);
            }
            if (nq) {
                for (int c = 0; c < 3; c++) {
                    struct { void *x, *w, *o; uint32_t B; } kf = {
                        (uint16_t *)e->d_ctrl_out[c] + (size_t)off * INK_D,
                        nws[c],
                        e->d_x_f16[c] + (size_t)off * INK_D,
                        sb
                    };
                    jko_gpu_enqueue_ex(e->gpu, &e->k_rmsnorm_f16_fast, &kf, sizeof(kf), sb * 192u, 192, c == 0);
                }
            }
        }
        return;
    }
    size_t in_stride = (size_t)B * 4608u;
    for (int c = 0; c < 3; c++) {
        struct { void *c, *m, *gi; uint32_t B; } ka_n = {
            curs[c], d_msgs + (size_t)c * B * INK_D, e->d_ctrl_in + (size_t)c * in_stride, B
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_ctrl_norm, &ka_n, sizeof(ka_n), B * 192, 192, c == 0);
    }
    for (int c = 0; c < 3; c++) {
        enq_f16_matmul_ex(e, lp->ctrl_down[c],
                          e->d_ctrl_in + (size_t)c * in_stride,
                          e->d_ctrl_gate + (size_t)c * gt_stride,
                          64, 4608, B, c == 0);
    }
    for (int c = 0; c < 3; c++) {
        if (B <= 8u) {
            struct { void *c, *m, *g, *wg, *wf, *o; uint32_t B; } ka_f = {
                curs[c], d_msgs + (size_t)c * B * INK_D,
                e->d_ctrl_gate + (size_t)c * gt_stride,
                lp->ctrl_gain[c], lp->ctrl_forget[c], e->d_ctrl_out[c], B
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_ctrl_apply_f16, &ka_f, sizeof(ka_f), ((INK_D + 3) / 4) * 128, 128, c == 0);
        } else {
            struct { void *c, *m, *g, *wg, *wf, *o; uint32_t B; } ka_w = {
                curs[c], d_msgs + (size_t)c * B * INK_D,
                e->d_ctrl_gate + (size_t)c * gt_stride,
                lp->ctrl_gain[c], lp->ctrl_forget[c], e->d_ctrl_out[c], B
            };
            uint32_t n_wg = ((B + 63u) / 64u) * (INK_D / 64u);
            jko_gpu_enqueue_ex(e->gpu, &e->k_ctrl_apply_wmma, &ka_w, sizeof(ka_w), n_wg * 128u, 128, c == 0);
        }
    }
}

__attribute__((noinline))
static void enq_sconv_add_ex(
    jko_ink_t *e, float *x, void *w_conv, float *dyn_taps, float *ring, uint64_t cb_byte_off,
    float *out, float *add_src, uint32_t C, uint32_t B, uint32_t base_slot, bool has_dyn, uint32_t save_mode, bool bar) {
    if (!e->cb_active && save_mode == 2u && B >= 32u) {
        struct { void *x, *w, *d, *r, *o, *a; uint32_t C, B, bs, hd; } ka = {
            x, w_conv, has_dyn ? (void *)dyn_taps : e->zero_buf, ring, out, add_src,
            C, B, base_slot, has_dyn ? 1u : 0u
        };
        uint32_t n_wg = ((B + 31u) / 32u) * (((C >> 2) + 127u) / 128u);
        jko_gpu_enqueue_ex(e->gpu, &e->k_sconv_par, &ka, sizeof(ka), n_wg * 128u, 128, bar);
        return;
    }
    uint32_t cb_k_eff = (e->cb_active && e->cb_k > 1u) ? e->cb_k : 1u;
    float *sc_dst = add_src ? e->d_post : out;
    struct { void *x, *w, *d, *r, *o, *cbm; uint64_t cbo; uint32_t C, B, bs, hd, sm; } ka = {
        x, w_conv, has_dyn ? (void *)dyn_taps : e->zero_buf, ring, sc_dst,
        e->cb_active ? (void *)e->d_cb_meta : NULL, cb_byte_off,
        C, B, e->cb_active ? cb_k_eff : base_slot, has_dyn ? 1u : 0u,
        e->cb_active ? ((cb_k_eff > 1u) ? 1u : 2u) : save_mode
    };
    uint32_t n_cwg = (C + 127u) / 128u;
    uint32_t n_wg  = e->cb_active ? ((B / cb_k_eff) * n_cwg) : n_cwg;
    jko_gpu_enqueue_ex(e->gpu, &e->k_sconv, &ka, sizeof(ka), n_wg * 128u, 128, bar);
    if (add_src) {
        struct { void *a, *b, *o; uint32_t N; } kadd = { add_src, e->d_post, out, B * C };
        jko_gpu_enqueue(e->gpu, &e->k_add_f32, &kadd, sizeof(kadd), ((B * C + 127u) / 128u) * 128u, 128);
    }
}

static inline void enq_sconv_ex(
    jko_ink_t *e, float *x, void *w_conv, float *dyn_taps, float *ring, uint64_t cb_byte_off, float *out,
    uint32_t C, uint32_t B, uint32_t base_slot, bool has_dyn, uint32_t save_mode, bool bar) {
    enq_sconv_add_ex(e, x, w_conv, dyn_taps, ring, cb_byte_off, out, NULL, C, B, base_slot, has_dyn, save_mode, bar);
}

static inline void enq_sconv(
    jko_ink_t *e, float *x, void *w_conv, float *dyn_taps, float *ring, uint64_t cb_byte_off, float *out,
    uint32_t C, uint32_t B, uint32_t base_slot, bool has_dyn, uint32_t save_mode) {
    enq_sconv_add_ex(e, x, w_conv, dyn_taps, ring, cb_byte_off, out, NULL, C, B, base_slot, has_dyn, save_mode, true);
}

static inline void enq_f32_to_bf16(jko_ink_t *e, float *src, uint16_t *dst, uint32_t N) {
    struct { void *s, *d; uint32_t N; } ka = { src, dst, N };
    uint32_t n4 = (N + 3u) / 4u;
    jko_gpu_enqueue(e->gpu, &e->k_f32_to_bf16, &ka, sizeof(ka), ((n4 + 255u) / 256u) * 256u, 256);
}

static void enq_add_f32(jko_ink_t *e, float *a, float *b, float *out, uint32_t N) {
    struct { void *a, *b, *o; uint32_t N; } ka = { a, b, out, N };
    jko_gpu_enqueue(e->gpu, &e->k_add_f32, &ka, sizeof(ka), ((N + 127) / 128) * 128, 128);
}

__attribute__((noinline))
static void enq_bf16_gemv_ex(jko_ink_t *e, void *w_bf16, float *x, float *y, uint32_t N_flags, uint32_t K, uint32_t B, bool bar) {
    uint32_t N = N_flags & 0x3FFFFFFFu;
    struct { void *w, *x, *y; uint32_t N, K, B; } ka = { w_bf16, x, y, N_flags, K, B };
    if (B >= 8u && (K & 31u) == 0u) {
        uint32_t n_wg = ((B + 63u) / 64u) * ((N + 63u) / 64u);
        jko_gpu_enqueue_ex(e->gpu, &e->k_bf16_gemm_wmma, &ka, sizeof(ka), n_wg * 128u, 128, bar);
    } else {
        ka.N = N;
        uint32_t n_wg = ((B + 7u) / 8u) * ((N + 3u) / 4u);
        jko_gpu_enqueue_ex(e->gpu, &e->k_bf16_gemm, &ka, sizeof(ka), n_wg * 128u, 128, bar);
    }
}

__attribute__((noinline))
static void enq_bf16_gemv(jko_ink_t *e, void *w_bf16, float *x, float *y, uint32_t N, uint32_t K, uint32_t B) {
    enq_bf16_gemv_ex(e, w_bf16, x, y, N, K, B, true);
}

__attribute__((noinline))
static void enq_ink_qkvr(
    jko_ink_t *e, void *Q, void *K, void *V, void *R, void *qc, void *rc,
    void *kc, void *vc, void *pt, void *cbm, uint64_t cbo, uint32_t bp, uint32_t swa, uint32_t B_fl) {
    struct {
        void *Q, *K, *V, *R, *qc, *rc, *kc, *vc, *pt, *cbm;
        uint64_t cbo;
        uint32_t bp, swa, B;
    } kp = { Q, K, V, R, qc, rc, kc, vc, pt, cbm, cbo, bp, swa, B_fl };
    uint32_t B = B_fl & 0x7FFFFFFFu;
    jko_gpu_enqueue(e->gpu, &e->k_qkvr_prep, &kp, sizeof(kp), B * 32u * 32u, 32);
}

__attribute__((noinline))
static void enq_ink_nvfp4_wmma(
    jko_ink_t *e, void *nib, void *ue, void *sc, void *xi, void *out,
    uint32_t N, uint32_t K, uint32_t pe, uint32_t B, uint32_t max_g128) {
    struct { void *n, *u, *es, *ge, *gc, *gt, *go, *gtot, *xi, *xs, *o; uint32_t N, K, pe; } ka = {
        nib, ue, sc,
        e->d_grp_exp, e->d_grp_cnt, e->d_grp_tok, e->d_grp_out, e->d_grp_tot,
        xi, NULL, out, N, K, pe
    };
    uint32_t g = max_g128 * ((N + 127u) / 128u) * 256u;
    if (B >= 1024u && ue != NULL) {
        jko_gpu_enqueue_ex(e->gpu, &e->k_moe_nvfp4_full, &ka, sizeof(ka), g, 256, true);
        ka.pe = pe | 4u;
        jko_gpu_enqueue_ex(e->gpu, &e->k_moe_nvfp4_wmma, &ka, sizeof(ka), g, 256, false);
    } else {
        jko_gpu_enqueue(e->gpu, &e->k_moe_nvfp4_wmma, &ka, sizeof(ka), g, 256);
    }
}

#define PROF_MARK(field) ((void)0)

// ---------- Single Logical Layer Visit (48 visits per forward pass) ----------
static void enq_ink_layer(
    jko_ink_t *e, ink_session_t *s, uint32_t il, uint32_t ip,
    float *d_cur_in, float *d_cur_out,
    void *blk_ptrs_pre, uint32_t n_blk_pre,
    void *blk_ptrs_post, uint32_t n_blk_post,
    float *d_msgs, const ink_loop_t *lp,
    uint32_t base_pos, uint32_t B, uint32_t conv_slot, uint32_t conv_save_mode) {

    const ink_layer_t *L = &e->layers[ip];
    const bool is_swa = L->is_swa;

    // Conv ring pointers & byte offsets for logical cache slot `il`
    uint64_t off_base = (uint64_t)il * INK_CONV_SLOT_FLOATS * sizeof(float);
    uint64_t off_k    = off_base;
    uint64_t off_v    = off_k + INK_CONV_K_FLOATS * sizeof(float);
    uint64_t off_a    = off_v + INK_CONV_V_FLOATS * sizeof(float);
    uint64_t off_f    = off_a + INK_CONV_A_FLOATS * sizeof(float);
    float *c_k = s ? (float *)((uint8_t *)s->conv_vram + off_k) : NULL;
    float *c_v = s ? (float *)((uint8_t *)s->conv_vram + off_v) : NULL;
    float *c_a = s ? (float *)((uint8_t *)s->conv_vram + off_a) : NULL;
    float *c_f = s ? (float *)((uint8_t *)s->conv_vram + off_f) : NULL;

    // KV cache pointers & SWA byte offset for logical cache slot `il`
    void *k_cache = NULL, *v_cache = NULL;
    uint64_t swa_byte_off = 0;
    if (is_swa) {
        size_t stride = (size_t)INK_SWA * INK_N_KV * INK_HD * sizeof(uint16_t);
        swa_byte_off  = (uint64_t)e->slot_swa_idx[il] * stride;
        if (s) {
            k_cache = (uint8_t *)s->swa_k + swa_byte_off;
            v_cache = (uint8_t *)s->swa_v + swa_byte_off;
        }
    } else {
        size_t stride = (size_t)e->total_pages * INK_PAGE_SIZE * INK_N_KV * INK_HD * sizeof(uint16_t);
        k_cache = (uint8_t *)e->gl_k_pool + (size_t)e->slot_gl_idx[il] * stride;
        v_cache = (uint8_t *)e->gl_v_pool + (size_t)e->slot_gl_idx[il] * stride;
    }

    const bool use_xf16 = (!e->cb_active && conv_save_mode == 2u && B >= 32u);
    const uint32_t ar_f16_fl = use_xf16 ? (256u | 512u) : 0u;
    const uint32_t rn_D      = INK_D | (use_xf16 ? 0x80000000u : 0u);
    const uint32_t out_f16_fl = use_xf16 ? 0x80000000u : 0u;

    // 1+2+3. AttnRes (+ optional LoopCtrl) + Input RMSNorm!
    // Fused AttnRes+RMSNorm fast-path when (use_xf16 && is_swa && !lp && L->attn_res_query): ZERO d_attn_in DRAM traffic!
    int8_t *xi0 = use_xf16 ? NULL : e->d_x_i8[0];
    int8_t *xi1 = use_xf16 ? NULL : e->d_x_i8[1];
    int8_t *xi2 = use_xf16 ? NULL : e->d_x_i8[2];
    float  *xs0 = use_xf16 ? (float *)e->d_x_f16[0] : e->d_x_sc[0];
    float  *xs1 = use_xf16 ? (float *)e->d_x_f16[1] : e->d_x_sc[1];
    float  *xs2 = use_xf16 ? (float *)e->d_x_f16[2] : e->d_x_sc[2];
    int k_idx = 0, v_idx = 0;
    if (use_xf16 && is_swa && !lp && L->attn_res_query) {
        enq_attnres_ex(e, blk_ptrs_pre, d_cur_in, L->attn_res_query, L->attn_norm, e->d_x_f16[0], n_blk_pre | 256u, 1u, B, true);
        k_idx = 0; v_idx = 0;
    } else if (use_xf16 && !is_swa && !lp && L->attn_res_query) {
        // Wave 2Q: 3 concurrent fused AttnRes+RMSNorm for Global Q/K/V (ZERO d_attn_in DRAM traffic!)
        void *nws[3] = { L->q_inp_norm, L->k_inp_norm, L->v_inp_norm };
        for (int c = 0; c < 3; c++) {
            enq_attnres_ex(e, blk_ptrs_pre, d_cur_in, (float *)L->attn_res_query + (size_t)c * INK_D, nws[c], e->d_x_f16[c], n_blk_pre | 256u, 1u, B, c == 0);
        }
        k_idx = 1; v_idx = 2;
    } else {
    float *in_q = d_cur_in, *in_k = d_cur_in, *in_v = d_cur_in;
    if (L->attn_res_query) {
        uint32_t n_q = is_swa ? 1u : 3u;
        // Overlap with preceding d_msgs AttnRes mix on looped passes!
        enq_attnres_ex(e, blk_ptrs_pre, d_cur_in, L->attn_res_query, NULL, e->d_attn_in, n_blk_pre | ar_f16_fl, n_q, B, !lp);
        in_q = e->d_attn_in;
        if (is_swa) {
            in_k = in_q;
            in_v = in_q;
        } else if (use_xf16) {
            in_k = (float *)((uint16_t *)e->d_attn_in + (size_t)B * INK_D);
            in_v = (float *)((uint16_t *)e->d_attn_in + (size_t)2 * B * INK_D);
        } else {
            in_k = e->d_attn_in + (size_t)B * INK_D;
            in_v = e->d_attn_in + (size_t)2 * B * INK_D;
        }
    }
    bool norm_done_in_ctrl = false;
    if (lp) {
        void *nq = use_xf16 ? (is_swa ? L->attn_norm : L->q_inp_norm) : NULL;
        void *nk = use_xf16 ? (is_swa ? L->attn_norm : L->k_inp_norm) : NULL;
        void *nv = use_xf16 ? (is_swa ? L->attn_norm : L->v_inp_norm) : NULL;
        enq_loop_ctrl_qkv_conc(e, in_q, in_k, in_v, d_msgs, lp, B, nq, nk, nv);
        in_q = e->d_ctrl_out[0];
        in_k = e->d_ctrl_out[1];
        in_v = e->d_ctrl_out[2];
        norm_done_in_ctrl = (nq != NULL);
    }
    if (norm_done_in_ctrl) {
        k_idx = 1; v_idx = 2;
    } else if (is_swa && !lp) {
        enq_rmsnorm_q8_ex(e, in_q, L->attn_norm, use_xf16 ? NULL : e->d_x_f32[0], xi0, xs0, rn_D, B, true);
        k_idx = 0; v_idx = 0;
    } else {
        void *ins[3] = { in_q, in_k, in_v };
        void *nws[3] = { is_swa ? L->attn_norm : L->q_inp_norm, is_swa ? L->attn_norm : L->k_inp_norm, is_swa ? L->attn_norm : L->v_inp_norm };
        int8_t *xis[3] = { xi0, xi1, xi2 };
        float  *xss[3] = { xs0, xs1, xs2 };
        for (int c = 0; c < 3; c++) {
            float *f32o = (use_xf16 || (is_swa && c > 0 && B >= 24u)) ? NULL : e->d_x_f32[c];
            enq_rmsnorm_q8_ex(e, ins[c], nws[c], f32o, xis[c], xss[c], rn_D, B, c == 0);
        }
        k_idx = 1; v_idx = 2;
    }
    }
    PROF_MARK(g_ip_ar);

    // 4. Q, K, V, Gate (ALL FP16 when use_xf16!), R, Sink, and (global) K/V dyn conv taps (ALL 8 CONCURRENT!)
    int8_t *xik = (k_idx == 0) ? xi0 : xi1;
    int8_t *xiv = (v_idx == 0) ? xi0 : xi2;
    float  *xsk = (k_idx == 0) ? xs0 : xs1;
    float  *xsv = (v_idx == 0) ? xs0 : xs2;
    enq_q8_matmul_ex(e, L->wq,    e->d_x_f32[0],     xi0, xs0, e->d_Q,    3072u | out_f16_fl, INK_D, B, false, true);
    enq_q8_matmul_ex(e, L->wk,    e->d_x_f32[k_idx], xik, xsk, e->d_K,    1024u | out_f16_fl, INK_D, B, false, false);
    enq_q8_matmul_ex(e, L->wv,    e->d_x_f32[v_idx], xiv, xsv, e->d_V,    1024u | out_f16_fl, INK_D, B, false, false);
    enq_q8_matmul_ex(e, L->wrel,  e->d_x_f32[0],     xi0, xs0, e->d_R,     384u,              INK_D, B, true,  false);
    enq_q8_matmul_ex(e, L->wgate, e->d_x_f32[0],     xi0, xs0, e->d_Gate, 3072u | out_f16_fl, INK_D, B, false, false);
    enq_bf16_gemv_ex(e, L->sink_proj, use_xf16 ? (float *)e->d_x_f16[0] : e->d_x_f32[0], e->d_sinks, 24u | (use_xf16 ? 0x40000000u : 0u), INK_D, B, false);
    if (!is_swa) {
        enq_bf16_gemv_ex(e, L->k_conv_proj, use_xf16 ? (float *)e->d_x_f16[1] : e->d_x_f32[1], e->d_k_dyn, 32u | (use_xf16 ? 0x40000000u : 0u), INK_D, B, false);
        enq_bf16_gemv_ex(e, L->v_conv_proj, use_xf16 ? (float *)e->d_x_f16[2] : e->d_x_f32[2], e->d_v_dyn, 32u | (use_xf16 ? 0x40000000u : 0u), INK_D, B, false);
    }
    PROF_MARK(g_ip_amm);

    // 5. Short convs on K & V (concurrent!)
    enq_sconv_ex(e, e->d_K, L->k_conv, e->d_k_dyn, c_k, off_k, e->d_Kc, 1024, B, conv_slot, !is_swa, conv_save_mode, true);
    enq_sconv_ex(e, e->d_V, L->v_conv, e->d_v_dyn, c_v, off_v, e->d_Vc, 1024, B, conv_slot, !is_swa, conv_save_mode, false);
    PROF_MARK(g_ip_sc);

    // 6+7. Q/R clip+tau, K/V store, & GQA-3 Attention
    if (!e->cb_active && is_swa && use_xf16 && L->rel_bias_f16) {
        // Wave 2H: 1-shot Dual-KV SWA (0 ring wrap, 100% exact chunk boundaries, 87.5% less ring writes!)
        enq_ink_qkvr(e, e->d_Q, e->d_Kc, e->d_Vc, e->d_R, L->q_clip, L->r_clip,
            e->d_Kc, e->d_Vc, NULL, NULL, 0ULL, base_pos, 2u, B | out_f16_fl);
        {
            uint32_t n_qt = (B + 63u) / 64u;
            struct {
                void *Q, *R, *sk, *rb, *kp, *vp, *kc, *vc, *gf, *of16;
                uint32_t bp, B;
            } ks = {
                e->d_Q, e->d_R, e->d_sinks, L->rel_bias_f16,
                k_cache, v_cache, e->d_Kc, e->d_Vc,
                e->d_Gate, e->d_o_f16, base_pos, B
            };
            jko_gpu_enqueue(e->gpu, &e->k_attn_flash_swa_8k, &ks, sizeof(ks), n_qt * 8u * 384u, 384);
        }
        uint32_t keep = (B > INK_SWA) ? INK_SWA : B;
        uint32_t off  = B - keep;
        enq_ink_qkvr(e, NULL, (uint16_t *)e->d_Kc + (size_t)off * 1024u,
            (uint16_t *)e->d_Vc + (size_t)off * 1024u, NULL, NULL, NULL,
            k_cache, v_cache, NULL, NULL, 0ULL, base_pos + off, 3u, keep | out_f16_fl);
    } else {
        enq_ink_qkvr(e, e->d_Q, e->d_Kc, e->d_Vc, e->d_R, L->q_clip, L->r_clip,
            k_cache, v_cache, s ? (void *)s->page_table : NULL,
            e->cb_active ? (void *)e->d_cb_meta : NULL, swa_byte_off,
            base_pos, is_swa ? 1u : 0u, B | out_f16_fl);

    if (e->cb_active && e->cb_k > 1u) {
        uint32_t n_sess = B / e->cb_k;
        uint32_t n_splits = is_swa ? 5u : 10u;
        struct {
            void *Q, *R, *sk, *rb, *kc, *vc, *pt, *pm, *pl, *po, *od, *cbm;
            uint64_t cbo;
            uint32_t bp, swa, ns, B, cbk;
        } ka = {
            e->d_Q, e->d_R, e->d_sinks, L->rel_bias, k_cache, v_cache, NULL,
            e->d_pm, e->d_pl, e->d_po, e->d_attn_out,
            (void *)e->d_cb_meta, swa_byte_off,
            0u, is_swa ? 1u : 0u, n_splits, B, e->cb_k
        };
        jko_gpu_enqueue(e->gpu, &e->k_attn_gqa3, &ka, sizeof(ka), n_sess * 8u * n_splits * 256u, 256);
        if (n_splits > 1u) {
            struct { void *pm, *pl, *po, *o; uint32_t ns, B; } kr = {
                e->d_pm, e->d_pl, e->d_po, e->d_attn_out, n_splits, B
            };
            jko_gpu_enqueue(e->gpu, &e->k_attn_reduce, &kr, sizeof(kr), B * 24 * 32, 32);
        }
    } else if (e->cb_active) {
        uint32_t n_splits = is_swa ? 5u : 15u;
        struct {
            void *Q, *R, *sk, *rb, *kc, *vc, *pt, *pm, *pl, *po, *od, *cbm;
            uint64_t cbo;
            uint32_t bp, swa, ns, B;
        } ka = {
            e->d_Q, e->d_R, e->d_sinks, L->rel_bias, k_cache, v_cache, NULL,
            e->d_pm, e->d_pl, e->d_po, e->d_attn_out,
            (void *)e->d_cb_meta, swa_byte_off,
            0u, is_swa ? 1u : 0u, n_splits, B
        };
        jko_gpu_enqueue(e->gpu, &e->k_attn_splitk, &ka, sizeof(ka), B * 8u * n_splits * 128u, 128);
        if (n_splits > 1) {
            struct { void *pm, *pl, *po, *o; uint32_t ns, B; } kr = {
                e->d_pm, e->d_pl, e->d_po, e->d_attn_out, n_splits, B
            };
            jko_gpu_enqueue(e->gpu, &e->k_attn_reduce, &kr, sizeof(kr), B * 24 * 32, 32);
        }
    } else if (use_xf16) {
        uint32_t n_qt = (B + 63u) / 64u;
        uint32_t use_gl_fast = (!is_swa && (base_pos + B) >= 1120u) ? 1u : 0u;
        if (use_gl_fast) {
            struct {
                void *Q, *sk, *kc, *vc, *pt, *od, *pm, *pl;
                uint32_t bp, B;
            } kf = {
                e->d_Q, e->d_sinks, k_cache, v_cache, s->page_table,
                e->d_attn_out, e->d_pm, e->d_pl, base_pos, B
            };
            jko_gpu_enqueue(e->gpu, &e->k_attn_flash_gl_fast, &kf, sizeof(kf), n_qt * 8u * 384u, 384);
        }
        struct {
            void *Q, *R, *sk, *rb, *kc, *vc, *pt, *od, *pm, *pl, *gf, *of16;
            uint32_t bp, swa, B, init_part;
        } ka = {
            e->d_Q, e->d_R, e->d_sinks, L->rel_bias_f16 ? L->rel_bias_f16 : L->rel_bias, k_cache, v_cache, s->page_table,
            e->d_attn_out, e->d_pm, e->d_pl,
            use_xf16 ? (uint16_t *)e->d_Gate : NULL,
            use_xf16 ? e->d_o_f16 : NULL,
            base_pos, is_swa ? 1u : 0u, B, use_gl_fast | (L->rel_bias_f16 ? 2u : 0u)
        };
        jko_gpu_enqueue(e->gpu, &e->k_attn_flash, &ka, sizeof(ka), n_qt * 8u * 384u, 384);
    } else if (B <= 8 && (base_pos + B) >= 64u) {
        uint32_t seq = base_pos + B;
        uint32_t n_splits;
        if (is_swa) {
            if (seq > INK_SWA) seq = INK_SWA;
            n_splits = (seq >= 512) ? 10u : ((seq >= 128) ? 5u : 1u);
        } else {
            n_splits = (seq >= 4096) ? 30u : ((seq >= 1024) ? 20u : ((seq >= 256) ? 10u : 5u));
        }
        struct {
            void *Q, *R, *sk, *rb, *kc, *vc, *pt, *pm, *pl, *po, *od, *cbm;
            uint64_t cbo;
            uint32_t bp, swa, ns, B, cbk;
        } ka = {
            e->d_Q, e->d_R, e->d_sinks, L->rel_bias, k_cache, v_cache, s->page_table,
            e->d_pm, e->d_pl, e->d_po, e->d_attn_out, NULL, 0ULL,
            base_pos, is_swa ? 1u : 0u, n_splits, B, 0u
        };
        jko_gpu_enqueue(e->gpu, &e->k_attn_gqa3, &ka, sizeof(ka), 8u * n_splits * 256u, 256);
        if (n_splits > 1) {
            struct { void *pm, *pl, *po, *o; uint32_t ns, B; } kr = {
                e->d_pm, e->d_pl, e->d_po, e->d_attn_out, n_splits, B
            };
            jko_gpu_enqueue(e->gpu, &e->k_attn_reduce, &kr, sizeof(kr), B * 24 * 32, 32);
        }
    } else {
        struct {
            void *Q, *R, *sk, *rb, *kc, *vc, *pt, *pm, *pl, *po, *od, *cbm;
            uint64_t cbo;
            uint32_t bp, swa, ns, B;
        } ka = {
            e->d_Q, e->d_R, e->d_sinks, L->rel_bias, k_cache, v_cache, s->page_table,
            e->d_pm, e->d_pl, e->d_po, e->d_attn_out, NULL, 0ULL,
            base_pos, is_swa ? 1u : 0u, 1u, B
        };
        jko_gpu_enqueue(e->gpu, &e->k_attn_splitk, &ka, sizeof(ka), B * 8u * 128u, 128);
    }
    }
    PROF_MARK(g_ip_ac);

    // 8. Sigmoid gate (already FUSED into FA2 epilogue when !cb_active && use_xf16!) + O-proj + fused attn_post_conv
    if (e->cb_active || !use_xf16) {
        struct { void *ao, *g, *of, *oi, *os; uint32_t B; } ka = {
            e->d_attn_out, e->d_Gate,
            use_xf16 ? NULL : e->d_o_f32,
            use_xf16 ? NULL : e->d_o_i8,
            use_xf16 ? (void *)e->d_o_f16 : (void *)e->d_o_sc,
            B
        };
        jko_gpu_enqueue(e->gpu, &e->k_gate_mul_q8, &ka, sizeof(ka), B * 256, 256);
    }
    enq_q8_matmul(e, L->wo, e->d_o_f32, use_xf16 ? NULL : e->d_o_i8,
                  use_xf16 ? (float *)e->d_o_f16 : e->d_o_sc, e->d_wo_out, INK_D | out_f16_fl, 3072, B, false);
    PROF_MARK(g_ip_amm);

    float *ffn_inp = e->d_ffn_inp;
    enq_sconv_add_ex(e, e->d_wo_out, L->attn_post_conv, NULL, c_a, off_a,
                     ffn_inp, (ip % 6 == 0) ? NULL : d_cur_in,
                     INK_D, B, conv_slot, false, conv_save_mode, true);
    PROF_MARK(g_ip_sc);

    // 9. MoE: AttnRes mix -> optional loop FFN ctrl -> RMSNorm+Q8 -> Router -> Top-8 -> Experts -> Reduce -> ffn_post_conv -> + ffn_inp
    if (use_xf16 && !lp) {
        // Fused AttnRes + RMSNorm -> d_x_f16[0] directly (ZERO d_attn_in DRAM traffic + FP32 precision!)
        enq_attnres_ex(e, blk_ptrs_post, ffn_inp, L->ffn_res_query, L->ffn_norm, e->d_x_f16[0], n_blk_post | 256u, 1u, B, true);
        enq_bf16_gemv_ex(e, L->ffn_gate_inp, (float *)e->d_x_f16[0], e->d_router, INK_N_EXP | 0xC0000000u, INK_D, B, true);
    } else if (use_xf16 && lp) {
        // Wave 2Q: MALL-hot 4096-tok slice for FFN loop ctrl + RMSNorm (ZERO d_ctrl_out DRAM!)
        enq_attnres_mix(e, blk_ptrs_post, ffn_inp, L->ffn_res_query, e->d_attn_in, n_blk_post | ar_f16_fl, 1, B);
        uint16_t *msg_ffn = (uint16_t *)d_msgs + (size_t)3 * B * INK_D;
        for (uint32_t off = 0; off < B; off += 4096u) {
            uint32_t sb = (B - off > 4096u) ? 4096u : (B - off);
            struct { void *c, *m, *w, *o; uint32_t B; } ka_d = {
                (uint16_t *)e->d_attn_in + (size_t)off * INK_D,
                msg_ffn + (size_t)off * INK_D,
                lp->ctrl_down[3], e->d_ctrl_gate + (size_t)off * 64u, sb
            };
            jko_gpu_enqueue(e->gpu, &e->k_ctrl_down_wmma, &ka_d, sizeof(ka_d), ((sb + 31u) / 32u) * 128u, 128);
            struct { void *c, *m, *g, *wg, *wf, *o; uint32_t B; } ka_w = {
                (uint16_t *)e->d_attn_in + (size_t)off * INK_D,
                msg_ffn + (size_t)off * INK_D,
                e->d_ctrl_gate + (size_t)off * 64u,
                lp->ctrl_gain[3], lp->ctrl_forget[3],
                (uint16_t *)e->d_ctrl_out[0] + (size_t)off * INK_D, sb | 0x80000000u
            };
            jko_gpu_enqueue(e->gpu, &e->k_ctrl_apply_wmma, &ka_w, sizeof(ka_w), ((sb + 63u) / 64u) * (INK_D / 64u) * 128u, 128);
            struct { void *x, *w, *o; uint32_t B; } kf = {
                (uint16_t *)e->d_ctrl_out[0] + (size_t)off * INK_D,
                L->ffn_norm, e->d_x_f16[0] + (size_t)off * INK_D, sb
            };
            jko_gpu_enqueue(e->gpu, &e->k_rmsnorm_f16_fast, &kf, sizeof(kf), sb * 192u, 192);
        }
        enq_bf16_gemv_ex(e, L->ffn_gate_inp, (float *)e->d_x_f16[0], e->d_router, INK_N_EXP | 0xC0000000u, INK_D, B, true);
    } else {
    enq_attnres_mix(e, blk_ptrs_post, ffn_inp, L->ffn_res_query, e->d_attn_in, n_blk_post | ar_f16_fl, 1, B);
    float *ffn_in = e->d_attn_in;
    if (lp) {
        float *msg_ffn = use_xf16 ? (float *)((uint16_t *)d_msgs + (size_t)3 * B * INK_D) : (d_msgs + (size_t)3 * B * INK_D);
        enq_loop_ctrl(e, ffn_in, msg_ffn, lp, 3, e->d_ctrl_out[0], B);
        ffn_in = e->d_ctrl_out[0];
    }
    if (B >= 24u) {
        enq_rmsnorm_q8(e, ffn_in, L->ffn_norm, NULL, NULL, (float *)e->d_x_f16[0], rn_D, B);
        enq_bf16_gemv_ex(e, L->ffn_gate_inp, (float *)e->d_x_f16[0], e->d_router, INK_N_EXP | 0xC0000000u, INK_D, B, true);
    } else {
        enq_rmsnorm_q8(e, ffn_in, L->ffn_norm, e->d_x_f32[0], e->d_x_i8[0], e->d_x_sc[0], INK_D, B);
        enq_f16_matmul(e, L->ffn_gate_inp, e->d_x_f32[0], e->d_router, INK_N_EXP, INK_D, B);
    }
    }
    {
        struct { void *l, *b, *id, *w; uint32_t hb, B; } ka = {
            e->d_router, L->has_exp_bias ? L->exp_probs_b : e->zero_buf,
            e->d_exp_ids, e->d_exp_w, L->has_exp_bias ? 1u : 0u, B
        };
        jko_gpu_enqueue(e->gpu, &e->k_moe_topk8, &ka, sizeof(ka), B * 32, 32);
    }
    PROF_MARK(g_ip_ar);

    if (B >= 24u) {
        // v2.9.0: 128-WG parallel MoE grouper (19.9x faster) + Fused SiTU inside NVFP4 & Q8_0 WMMA Gate+Up!
        uint32_t max_g128 = (8u * B < (B / 16u) + 128u) ? (8u * B) : ((B / 16u) + 128u);
        {
            struct { void *id, *gtot; uint32_t B; } kc = { e->d_exp_ids, e->d_grp_tot, B };
            jko_gpu_enqueue(e->gpu, &e->k_moe_grp_cnt, &kc, sizeof(kc), 128u * 256u, 256);
        }
        {
            struct { void *id, *ge, *gc, *gt, *go, *gtot; uint32_t B, gshift; } ke = {
                e->d_exp_ids, e->d_grp_exp, e->d_grp_cnt, e->d_grp_tok, e->d_grp_out, e->d_grp_tot, B, 7u
            };
            jko_gpu_enqueue(e->gpu, &e->k_moe_grp_emit, &ke, sizeof(ke), 128u * 256u, 256);
        }
        if (L->moe_is_nvfp4) {
            enq_ink_nvfp4_wmma(e, L->gu_nib, L->gu_ue, L->gu_sc, e->d_x_f16[0], e->d_situ_f16, 2 * INK_FF_EXP, INK_D, 2u, B, max_g128);
            PROF_MARK(g_ip_mgu);
            enq_ink_nvfp4_wmma(e, L->dn_nib, L->dn_ue, L->dn_sc, e->d_situ_f16, e->d_dn_out, INK_D, INK_FF_EXP, 1u, B, max_g128);
        } else {
            enq_ink_nvfp4_wmma(e, L->gu_q8, NULL, NULL, e->d_x_f16[0], e->d_situ_f16, 2 * INK_FF_EXP, INK_D, 2u, B, max_g128);
            PROF_MARK(g_ip_mgu);
            enq_ink_nvfp4_wmma(e, L->dn_q8, NULL, NULL, e->d_situ_f16, e->d_dn_out, INK_D, INK_FF_EXP, 1u, B, max_g128);
        }
    } else {
        uint32_t max_g = (8u * B < 2u * B + 128u) ? (8u * B) : (2u * B + 128u);
        {
            struct { void *id, *gtot; uint32_t B; } kc = { e->d_exp_ids, e->d_grp_tot, B };
            jko_gpu_enqueue(e->gpu, &e->k_moe_grp_cnt, &kc, sizeof(kc), 128u * 256u, 256);
        }
        {
            struct { void *id, *ge, *gc, *gt, *go, *gtot; uint32_t B, gshift; } kg = {
                e->d_exp_ids, e->d_grp_exp, e->d_grp_cnt, e->d_grp_tok, e->d_grp_out, e->d_grp_tot, B, 2u
            };
            jko_gpu_enqueue(e->gpu, &e->k_moe_grp_emit, &kg, sizeof(kg), 128u * 256u, 256);
        }
        if (L->moe_is_nvfp4) {
            struct { void *n, *u, *es, *ge, *gc, *gt, *go, *gtot, *xi, *xs, *o; uint32_t N, K, pe; } kgu = {
                L->gu_nib, L->gu_ue, L->gu_sc,
                e->d_grp_exp, e->d_grp_cnt, e->d_grp_tok, e->d_grp_out, e->d_grp_tot,
                e->d_x_i8[0], e->d_x_sc[0], e->d_gu_out, 2 * INK_FF_EXP, INK_D, 0u
            };
            jko_gpu_enqueue(e->gpu, &e->k_moe_nvfp4_grp, &kgu, sizeof(kgu), max_g * ((2 * INK_FF_EXP + 3) / 4) * 128, 128);
        } else {
            struct { void *w, *ge, *gc, *gt, *go, *gtot, *xi, *xs, *o; uint32_t N, K, pe; } kgu = {
                L->gu_q8, e->d_grp_exp, e->d_grp_cnt, e->d_grp_tok, e->d_grp_out, e->d_grp_tot,
                e->d_x_i8[0], e->d_x_sc[0], e->d_gu_out, 2 * INK_FF_EXP, INK_D, 0u
            };
            jko_gpu_enqueue(e->gpu, &e->k_moe_q8_grp, &kgu, sizeof(kgu), max_g * ((2 * INK_FF_EXP + 3) / 4) * 128, 128);
        }
        {
            struct { void *gu, *oi, *os; uint32_t B8; } ks = { e->d_gu_out, e->d_situ_i8, e->d_situ_sc, B * 8 };
            jko_gpu_enqueue(e->gpu, &e->k_situ_q8, &ks, sizeof(ks), B * 8 * 256, 256);
        }
        if (L->moe_is_nvfp4) {
            struct { void *n, *u, *es, *ge, *gc, *gt, *go, *gtot, *xi, *xs, *o; uint32_t N, K, pe; } kdn = {
                L->dn_nib, L->dn_ue, L->dn_sc,
                e->d_grp_exp, e->d_grp_cnt, e->d_grp_tok, e->d_grp_out, e->d_grp_tot,
                e->d_situ_i8, e->d_situ_sc, e->d_dn_out, INK_D, INK_FF_EXP, 1u
            };
            jko_gpu_enqueue(e->gpu, &e->k_moe_nvfp4_grp, &kdn, sizeof(kdn), max_g * ((INK_D + 3) / 4) * 128, 128);
        } else {
            struct { void *w, *ge, *gc, *gt, *go, *gtot, *xi, *xs, *o; uint32_t N, K, pe; } kdn = {
                L->dn_q8, e->d_grp_exp, e->d_grp_cnt, e->d_grp_tok, e->d_grp_out, e->d_grp_tot,
                e->d_situ_i8, e->d_situ_sc, e->d_dn_out, INK_D, INK_FF_EXP, 1u
            };
            jko_gpu_enqueue(e->gpu, &e->k_moe_q8_grp, &kdn, sizeof(kdn), max_g * ((INK_D + 3) / 4) * 128, 128);
        }
    }

    {
        struct { void *dn, *ew, *o; uint32_t B; } kr = { e->d_dn_out, e->d_exp_w, e->d_wo_out, (B >= 24u) ? (B | out_f16_fl) : B };
        if (B >= 24u) jko_gpu_enqueue(e->gpu, &e->k_moe_reduce_f16, &kr, sizeof(kr), B * 192u, 192);
        else          jko_gpu_enqueue(e->gpu, &e->k_moe_reduce,     &kr, sizeof(kr), B * 18u * 128u, 128);
    }
    PROF_MARK(g_ip_mdn);
    enq_sconv_add_ex(e, e->d_wo_out, L->ffn_post_conv, NULL, c_f, off_f,
                     d_cur_out, ffn_inp, INK_D, B, conv_slot, false, conv_save_mode, true);
    PROF_MARK(g_ip_sc);
}

// ---------- DSpark Inject & Draft (100% GPU, Zero-CPU-Wake AQL Chained!) ----------
static void ink_dspark_enqueue_inject_off(jko_ink_t *e, ink_session_t *s, uint32_t base_pos, uint32_t B, uint32_t tap_off) {
    if (!e->ds_active || B == 0) return;
    // 1. Update anchor f_rnn from the LAST committed token (row tap_off + B - 1 of d_tap[0..3])
    size_t base_off = (size_t)tap_off * INK_D;
    size_t last_off = (size_t)(tap_off + B - 1) * INK_D;
    {
        struct { void *t0, *t1, *t2, *t3, *mw, *nw, *of, *oi, *os; uint32_t B; } ka = {
            e->d_tap[0] + last_off, e->d_tap[1] + last_off, e->d_tap[2] + last_off, e->d_tap[3] + last_off,
            e->ds_mk_ctx_mix, e->ds_mk_ctx_norm, s->ds_f_rnn, e->d_x_i8[0], e->d_x_sc[0], 1u
        };
        jko_gpu_enqueue(e->gpu, &e->k_ds_ctx_mix, &ka, sizeof(ka), 256, 256);
    }
    // 2. Inject K_ctx / V_ctx into all 3 DSpark SWA-1025 KV rings
    for (int l = 0; l < 3; l++) {
        {
            struct { void *t0, *t1, *t2, *t3, *mw, *nw, *of, *oi, *os; uint32_t B; } ka = {
                e->d_tap[0] + base_off, e->d_tap[1] + base_off, e->d_tap[2] + base_off, e->d_tap[3] + base_off,
                e->ds_ctx_mix[l], e->ds_ctx_norm[l], e->d_x_f32[0], e->d_x_i8[0], e->d_x_sc[0], B
            };
            jko_gpu_enqueue(e->gpu, &e->k_ds_ctx_mix, &ka, sizeof(ka), B * 256, 256);
        }
        enq_q8_matmul(e, e->ds_wk_ctx[l], e->d_x_f32[0], e->d_x_i8[0], e->d_x_sc[0], e->d_K, 1024, INK_D, B, false);
        enq_q8_matmul(e, e->ds_wv_ctx[l], e->d_x_f32[0], e->d_x_i8[0], e->d_x_sc[0], e->d_V, 1024, INK_D, B, false);
        {
            struct { void *Q, *K, *V, *qn, *kn, *ks, *vs; uint32_t bp, inj, B; } kr = {
                e->d_Q, e->d_K, e->d_V, e->ds_k_ctx_norm[l], e->ds_k_ctx_norm[l],
                s->ds_k_swa[l], s->ds_v_swa[l], base_pos, 1u, B
            };
            jko_gpu_enqueue(e->gpu, &e->k_ds_qknorm_rope, &kr, sizeof(kr), B * 32 * 32, 32);
        }
    }
    s->ds_ctx_len = base_pos + B;
}

static inline void ink_dspark_enqueue_inject(jko_ink_t *e, ink_session_t *s, uint32_t base_pos, uint32_t B) {
    ink_dspark_enqueue_inject_off(e, s, base_pos, B, 0u);
}

// Batched 100%-GPU Multi-Session DSpark Drafter (S=1..4): reads 3 layers, 492MB output_w, & 102MB Markov head ONCE!
static void ink_dspark_enqueue_draft_batch(
    jko_ink_t *e, ink_session_t *const *ss, const uint32_t *anchor_toks, const uint32_t *anchor_pos,
    uint32_t n_sess, int n_draft) {
    const uint32_t B_ds = n_sess * 8u;
    uint32_t ctx_lens[4];
    for (uint32_t i = 0; i < n_sess; i++) {
        e->d_ds_anchor[i] = anchor_toks[i];
        uint32_t cl = (ss[i]->ds_ctx_len > 1024u) ? 1024u : ss[i]->ds_ctx_len;
        if (cl > anchor_pos[i]) cl = anchor_pos[i];
        ctx_lens[i] = cl;
    }

    // 1. Build [RMSNorm(tok_embd[anchor])*tok_norm, mask_0..mask_6] for all n_sess concurrently!
    for (uint32_t i = 0; i < n_sess; i++) {
        struct { void *emb, *tn, *me, *ap, *o; } ka = {
            e->tok_embd, e->ds_tok_norm, e->ds_mask_embd,
            &e->d_ds_anchor[i], e->d_cur + (size_t)i * 8u * INK_D
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_ds_build_inp, &ka, sizeof(ka), 8 * 256, 256, i == 0);
    }

    // 2. 3 Batched DSpark Transformer layers (B_ds = n_sess * 8; reads weights ONCE!)
    for (int l = 0; l < 3; l++) {
        enq_rmsnorm_q8(e, e->d_cur, e->ds_attn_norm[l], e->d_x_f32[0], e->d_x_i8[0], e->d_x_sc[0], INK_D, B_ds);
        enq_q8_matmul_ex(e, e->ds_wq[l], e->d_x_f32[0], e->d_x_i8[0], e->d_x_sc[0], e->d_Q, 3072, INK_D, B_ds, false, true);
        enq_q8_matmul_ex(e, e->ds_wk[l], e->d_x_f32[0], e->d_x_i8[0], e->d_x_sc[0], e->d_K, 1024, INK_D, B_ds, false, false);
        enq_q8_matmul_ex(e, e->ds_wv[l], e->d_x_f32[0], e->d_x_i8[0], e->d_x_sc[0], e->d_V, 1024, INK_D, B_ds, false, false);
        for (uint32_t i = 0; i < n_sess; i++) {
            struct { void *Q, *K, *V, *qn, *kn, *ks, *vs; uint32_t bp, inj, B; } kr = {
                e->d_Q + (size_t)i * 8u * 3072u, e->d_K + (size_t)i * 8u * 1024u, e->d_V + (size_t)i * 8u * 1024u,
                e->ds_q_norm[l], e->ds_k_norm[l], ss[i]->ds_k_swa[l], ss[i]->ds_v_swa[l], anchor_pos[i], 0u, 8u
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_ds_qknorm_rope, &kr, sizeof(kr), 8 * 32 * 32, 32, i == 0);
        }
        for (uint32_t i = 0; i < n_sess; i++) {
            struct { void *Q, *Ks, *Vs, *kw, *vw, *o; uint32_t ap, cl; } ka = {
                e->d_Q + (size_t)i * 8u * 3072u, e->d_K + (size_t)i * 8u * 1024u, e->d_V + (size_t)i * 8u * 1024u,
                ss[i]->ds_k_swa[l], ss[i]->ds_v_swa[l], e->d_attn_out + (size_t)i * 8u * 3072u, anchor_pos[i], ctx_lens[i]
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_ds_swa_attn, &ka, sizeof(ka), 8 * 24 * 32, 32, i == 0);
        }
        {
            struct { void *xf, *xi, *xs; uint32_t tb; } kq = { e->d_attn_out, e->d_o_i8, e->d_o_sc, B_ds * (3072u / 32u) };
            jko_gpu_enqueue(e->gpu, &e->k_quant_q8, &kq, sizeof(kq), B_ds * 96u * 32u, 32);
        }
        enq_q8_matmul(e, e->ds_wo[l], e->d_attn_out, e->d_o_i8, e->d_o_sc, e->d_wo_out, INK_D, 3072, B_ds, false);
        enq_add_f32(e, e->d_cur, e->d_wo_out, e->d_ffn_inp, B_ds * INK_D);

        enq_rmsnorm_q8(e, e->d_ffn_inp, e->ds_ffn_norm[l], e->d_x_f32[0], e->d_x_i8[0], e->d_x_sc[0], INK_D, B_ds);
        enq_q8_matmul_ex(e, e->ds_wgate[l], e->d_x_f32[0], e->d_x_i8[0], e->d_x_sc[0], e->d_ds_gate, 9216, INK_D, B_ds, false, true);
        enq_q8_matmul_ex(e, e->ds_wup[l],   e->d_x_f32[0], e->d_x_i8[0], e->d_x_sc[0], e->d_ds_up,   9216, INK_D, B_ds, false, false);
        {
            struct { void *g, *u, *oi, *os; uint32_t D, B; } ks = {
                e->d_ds_gate, e->d_ds_up, e->d_ds_ff_i8, e->d_ds_ff_sc, 9216u, B_ds
            };
            jko_gpu_enqueue(e->gpu, &e->k_ds_swiglu_q8, &ks, sizeof(ks), B_ds * 256, 256);
        }
        enq_q8_matmul(e, e->ds_wdown[l], e->d_ds_gate, e->d_ds_ff_i8, e->d_ds_ff_sc, e->d_wo_out, INK_D, 9216, B_ds, false);
        enq_add_f32(e, e->d_ffn_inp, e->d_wo_out, e->d_cur, B_ds * INK_D);
    }

    // 3. Final output_norm (packed [n_sess * n_draft, 2304]) + ONE single 492MB output_w LM-head matmul!
    const uint32_t B_lm = n_sess * (uint32_t)n_draft;
    for (uint32_t i = 0; i < n_sess; i++) {
        size_t off_in  = (size_t)(i * 8u + 1u) * INK_D;
        size_t off_out = (size_t)(i * (uint32_t)n_draft) * INK_D;
        enq_rmsnorm_q8_ex(e, e->d_cur + off_in, e->ds_output_norm,
                          e->d_ds_hidden + off_out, e->d_x_i8[0] + off_out,
                          e->d_x_sc[0] + (size_t)(i * (uint32_t)n_draft) * (INK_D / 32u),
                          INK_D, (uint32_t)n_draft, i == 0);
    }
    enq_q8_matmul(e, e->output_w, e->d_ds_hidden, e->d_x_i8[0], e->d_x_sc[0], e->d_logits, e->v_pad, INK_D, B_lm, false);

    // 4. Batched Chained Markov RNN head for draft positions k = 0..n_draft-1 (reads 102MB w2_bf16 ONCE per k!)
    //    Draft token k for session i is stored at e->d_ds_drafts[k * 4 + i]!
    for (int k = 0; k < n_draft; k++) {
        for (uint32_t i = 0; i < n_sess; i++) {
            uint32_t *prev_ptr = (k == 0) ? &e->d_ds_anchor[i] : &e->d_ds_drafts[(k - 1) * 4 + i];
            struct { void *st, *w1, *pt, *hi, *fr, *ji; uint32_t zs; } kp = {
                e->d_ds_rnn_st + (size_t)i * 256u, e->ds_mk_w1, prev_ptr,
                e->d_ds_hidden + (size_t)(i * (uint32_t)n_draft + (uint32_t)k) * INK_D,
                ss[i]->ds_f_rnn, e->d_ds_joint_in + (size_t)i * 5120u, (k == 0) ? 1u : 0u
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_ds_rnn_prep, &kp, sizeof(kp), 256, 256, i == 0);
        }
        enq_bf16_gemv(e, e->ds_joint_proj, e->d_ds_joint_in, e->d_ds_joint_out, 768, 5120, n_sess);
        for (uint32_t i = 0; i < n_sess; i++) {
            struct { void *jo, *jb, *st, *mk; uint32_t zs; } kg = {
                e->d_ds_joint_out + (size_t)i * 768u, e->ds_joint_bias,
                e->d_ds_rnn_st + (size_t)i * 256u, e->d_ds_markov + (size_t)i * 256u, (k == 0) ? 1u : 0u
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_ds_rnn_gate, &kg, sizeof(kg), 256, 256, i == 0);
        }
        {
            struct { void *bl, *w2, *wb, *mk, *ol; uint32_t vu, ns, bs, os; } kb = {
                e->d_logits + (size_t)k * e->v_pad, e->ds_mk_w2, e->ds_mk_w2_b,
                e->d_ds_markov, e->d_ds_step_logits, e->v_unpad,
                n_sess, (uint32_t)n_draft * e->v_pad, e->v_unpad
            };
            jko_gpu_enqueue(e->gpu, &e->k_ds_markov_bias, &kb, sizeof(kb), ((e->v_unpad + 3u) / 4u) * 128u, 128);
        }
        {
            struct { void *l, *pv, *pi; uint32_t V; } ks1 = { e->d_ds_step_logits, e->d_am_v, e->d_am_i, e->v_unpad };
            jko_gpu_enqueue(e->gpu, &e->k_am_s1, &ks1, sizeof(ks1), n_sess * 256u * 256u, 256);
            struct { void *pv, *pi, *oid; } ks2 = { e->d_am_v, e->d_am_i, &e->d_ds_drafts[k * 4] };
            jko_gpu_enqueue(e->gpu, &e->k_am_s2, &ks2, sizeof(ks2), n_sess * 256u, 256);
        }
    }
}

static inline void ink_dspark_enqueue_draft(jko_ink_t *e, ink_session_t *s, uint32_t anchor_tok, uint32_t anchor_pos, int n_draft) {
    ink_session_t *ss[1] = { s };
    uint32_t at[1] = { anchor_tok }, ap[1] = { anchor_pos };
    ink_dspark_enqueue_draft_batch(e, ss, at, ap, 1u, n_draft);
}

// ---------- Full 48-Visit Forward Pass (ONE Zero-CPU-Wake AQL Flush!) ----------
static int ink_forward_chunk(
    jko_ink_t *e, ink_session_t *s, const uint32_t *tokens, uint32_t base_pos, uint32_t B,
    uint32_t logits_B, bool do_argmax, bool auto_inject_ds, uint64_t *out_gpu_ns) {

    if (!e->cb_active && !ink_ensure_pages(e, s, base_pos + B)) return -1;
    memcpy(e->d_tok_ids, tokens, (size_t)B * sizeof(uint32_t));

    const uint32_t conv_slot      = s ? s->conv_slot : 0u;
    const uint32_t conv_save_mode = (B <= 8) ? 1u : 2u;
    const bool     cap_taps       = e->ds_active && (!e->cb_active ? (auto_inject_ds || B <= 8u) : (e->cb_k > 1u));

    const bool use_f16_pipe = (!e->cb_active && conv_save_mode == 2u && B >= 32u);
    float *tap_dst[3] = {
        use_f16_pipe ? (float *)((uint16_t *)e->d_tap[0] + (size_t)INK_MAX_CHUNK * INK_D) : e->d_tap[0],
        use_f16_pipe ? (float *)((uint16_t *)e->d_tap[1] + (size_t)INK_MAX_CHUNK * INK_D) : e->d_tap[1],
        use_f16_pipe ? (float *)((uint16_t *)e->d_tap[2] + (size_t)INK_MAX_CHUNK * INK_D) : e->d_tap[2],
    };

    // 0. Embedding + tok_norm -> directly into d_b0 (FP16 when use_f16_pipe, zero extra copy!) or d_cur (F32) + d_b0!
    {
        struct { void *emb, *nw, *tids, *out; uint32_t B; } ka = {
            e->tok_embd, e->tok_norm, e->d_tok_ids,
            use_f16_pipe ? (void *)e->d_b0 : (void *)e->d_cur,
            B | (use_f16_pipe ? 0x80000000u : 0u)
        };
        jko_gpu_enqueue(e->gpu, &e->k_embd_norm, &ka, sizeof(ka), B * 256, 256);
    }
    if (!use_f16_pipe) enq_f32_to_bf16(e, e->d_cur, e->d_b0, B * INK_D);

    // 1. Prelude: ip = 0..5 (il = 0..5)
    for (uint32_t ip = 0; ip < 6; ip++) {
        float *ci = (ip == 0 && use_f16_pipe) ? (float *)e->d_b0 : ((cap_taps && ip == 5) ? tap_dst[0] : e->d_cur);
        float *co = (ip == 5 && use_f16_pipe) ? (float *)e->d_b1 : ((cap_taps && ip == 4) ? tap_dst[0] : e->d_cur);
        enq_ink_layer(e, s, ip, ip, ci, co,
                      e->d_ptrs_b0, (ip == 0) ? 0u : 1u,
                      e->d_ptrs_b0, 1u,
                      NULL, NULL, base_pos, B, conv_slot, conv_save_mode);
        if (ip == 5 && !use_f16_pipe) enq_f32_to_bf16(e, e->d_cur, e->d_b1, B * INK_D);
    }

    // 2. Looped Core: 3 passes over ip = 6..17
    for (uint32_t pass = 0; pass < e->n_passes; pass++) {
        void     *bank_ptrs = (pass == 1) ? e->d_ptrs_bank_a : e->d_ptrs_bank_b;
        float    *bank_out  = (pass == 1) ? e->d_out_a       : e->d_out_b;
        uint16_t *b2_dst    = (pass == 1) ? e->d_b2_b        : e->d_b2_a;
        void     *p_b012    = (pass == 1) ? e->d_ptrs_b012_b : e->d_ptrs_b012_a;
        float    *end_dst   = (pass == 0) ? e->d_out_a : ((pass == 1) ? e->d_out_b : (use_f16_pipe ? (float *)e->d_b3 : e->d_cur));

        for (uint32_t ip = 6; ip < 18; ip++) {
            uint32_t il = (pass == 0) ? ip : (e->n_phys + (pass - 1) * 12u + (ip - 6u));
            const ink_loop_t *lp = (pass > 0) ? &e->loops[ip - 6] : NULL;
            if (lp) {
                enq_attnres_mix(e, bank_ptrs, bank_out, lp->msg_query, e->d_msgs,
                                1u | (use_f16_pipe ? (256u | 512u) : 0u), 4u, B);
            }

            float *ci = (ip == 6) ? (float *)e->d_b1 : ((ip == 12) ? (float *)b2_dst : e->d_cur);
            float *co = (ip == 11 && use_f16_pipe) ? (float *)b2_dst : ((ip == 17) ? end_dst : e->d_cur);
            if (cap_taps && pass == 1 && ip == 10) co = tap_dst[1];
            if (cap_taps && pass == 1 && ip == 11) ci = tap_dst[1];
            if (cap_taps && pass == 2 && ip == 16) co = tap_dst[2];
            if (cap_taps && pass == 2 && ip == 17) ci = tap_dst[2];

            void    *bp_pre, *bp_post;
            uint32_t nb_pre,  nb_post;
            if (ip == 6) {
                bp_pre = e->d_ptrs_b0;  nb_pre = 1u | 256u;
                bp_post = e->d_ptrs_b01; nb_post = 2u;
            } else if (ip < 12) {
                bp_pre = e->d_ptrs_b01; nb_pre = 2u;
                bp_post = e->d_ptrs_b01; nb_post = 2u;
            } else if (ip == 12) {
                bp_pre = e->d_ptrs_b01; nb_pre = 2u | 256u;
                bp_post = p_b012;       nb_post = 3u;
            } else {
                bp_pre = p_b012;        nb_pre = 3u;
                bp_post = p_b012;       nb_post = 3u;
            }

            enq_ink_layer(e, s, il, ip, ci, co,
                          bp_pre, nb_pre, bp_post, nb_post,
                          lp ? e->d_msgs : NULL, lp,
                          base_pos, B, conv_slot, conv_save_mode);
            if (ip == 11 && !use_f16_pipe) enq_f32_to_bf16(e, e->d_cur, b2_dst, B * INK_D);
            if (ip == 17 && pass == 2 && !use_f16_pipe) enq_f32_to_bf16(e, e->d_cur, e->d_b3, B * INK_D);
        }
    }

    // 3. Epilogue: ip = 18..23 (il = 18..23)
    for (uint32_t ip = 18; ip < 24; ip++) {
        float *ci = (ip == 18) ? (float *)e->d_b3 : e->d_cur;
        void    *bp_pre  = (ip == 18) ? e->d_ptrs_b012_a : e->d_ptrs_b0123;
        uint32_t nb_pre  = (ip == 18) ? (3u | 256u) : 4u;
        enq_ink_layer(e, s, ip, ip, ci, e->d_cur,
                      bp_pre, nb_pre, e->d_ptrs_b0123, 4u,
                      NULL, NULL, base_pos, B, conv_slot, conv_save_mode);
    }

    // 4. Output Head (outputs F32 d_attn_in for output_norm + LM head!)
    if (logits_B > 0 || cap_taps) {
        enq_attnres_mix(e, e->d_ptrs_b0123, e->d_cur, e->output_res_query, e->d_attn_in,
                        4u | (use_f16_pipe ? 256u : 0u), 1u, B);
        if (cap_taps) {
            // Compute output_norm for the last inj_n = min(B, 1025) tokens into d_tap[3][0..inj_n-1] + Q8_0 for LM head!
            uint32_t inj_n   = (B > 1025u) ? 1025u : B;
            uint32_t inj_off = B - inj_n;
            float   *tail_in = e->d_attn_in + (size_t)inj_off * INK_D;
            enq_rmsnorm_q8(e, tail_in, e->output_norm, e->d_tap[3], e->d_x_i8[0], e->d_x_sc[0], INK_D, inj_n);
            if (logits_B > 0) {
                size_t toff = (size_t)(inj_n - logits_B);
                enq_q8_matmul(e, e->output_w,
                              e->d_tap[3] + toff * INK_D,
                              e->d_x_i8[0] + toff * INK_D,
                              e->d_x_sc[0] + toff * (INK_D / 32),
                              e->d_logits, e->v_pad, INK_D, logits_B, false);
            }
        } else {
            float *tail = e->d_attn_in + (size_t)(B - logits_B) * INK_D;
            enq_rmsnorm_q8(e, tail, e->output_norm, e->d_x_f32[0], e->d_x_i8[0], e->d_x_sc[0], INK_D, logits_B);
            enq_q8_matmul(e, e->output_w, e->d_x_f32[0], e->d_x_i8[0], e->d_x_sc[0], e->d_logits, e->v_pad, INK_D, logits_B, false);
        }
        if (logits_B > 0) {
            {
                struct { void *l; uint32_t vp, vu, B; } ka = { e->d_logits, e->v_pad, e->v_unpad, logits_B };
                uint32_t tot = logits_B * e->v_pad;
                jko_gpu_enqueue(e->gpu, &e->k_softcap, &ka, sizeof(ka), ((tot + 127) / 128) * 128, 128);
            }
            if (do_argmax) {
                struct { void *l, *pv, *pi; uint32_t V; } ks1 = { e->d_logits, e->d_am_v, e->d_am_i, e->v_pad };
                jko_gpu_enqueue(e->gpu, &e->k_am_s1, &ks1, sizeof(ks1), logits_B * 256 * 256, 256);
                struct { void *pv, *pi, *oid; } ks2 = { e->d_am_v, e->d_am_i, e->d_argmax_id };
                jko_gpu_enqueue(e->gpu, &e->k_am_s2, &ks2, sizeof(ks2), logits_B * 256, 256);
            }
        }
        if (cap_taps && auto_inject_ds) {
            uint32_t inj_n   = (B > 1025u) ? 1025u : B;
            uint32_t inj_off = B - inj_n;
            if (use_f16_pipe) {
                for (int k = 0; k < 3; k++) {
                    uint16_t *src_h = (uint16_t *)tap_dst[k] + (size_t)inj_off * INK_D;
                    float    *dst_f = e->d_tap[k]; // lower half [0..1025) never overlaps upper-half tap_dst[k]!
                    uint32_t  nel   = inj_n * INK_D;
                    struct { void *s, *d; uint32_t N; } kc = { src_h, dst_f, nel | 0x80000000u };
                    uint32_t n4 = (nel + 3u) / 4u;
                    jko_gpu_enqueue(e->gpu, &e->k_f32_to_bf16, &kc, sizeof(kc), ((n4 + 255u) / 256u) * 256u, 256);
                }
                ink_dspark_enqueue_inject_off(e, s, base_pos + inj_off, inj_n, 0u);
            } else {
                ink_dspark_enqueue_inject_off(e, s, base_pos + inj_off, inj_n, inj_off);
            }
        }
    }

    int rc = jko_gpu_flush_sync(e->gpu, out_gpu_ns);
    if (rc == 0 && s) {
        s->conv_slot = (s->conv_slot + B) % INK_CONV_RING;
    }
    return rc;
}

static void *ink_cbatch_worker(void *arg);

// ---------- Open / Close / Lifecycle ----------
jko_engine_t *jko_ink_open_ex(
    const char *model_path, const char *draft_path,
    const void *gemv_hsaco, size_t gemv_sz,
    const void *ops_hsaco,  size_t ops_sz,
    uint32_t max_ctx, uint32_t max_sessions) {

    uint64_t t0 = jko_now_ns();
    jko_ink_t *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    e->arch_kind = JKO_ARCH_INKLING2;
    pthread_mutex_init(&e->mu, NULL);
    pthread_mutex_init(&e->stats_mu, NULL);
    jko_cb_gate_init(&e->cb_gate);
    e->sp = (jko_sample_params_t){ .temperature = 0.0f, .top_p = 1.0f, .min_p = 0.0f, .top_k = 40, .repeat_penalty = 1.0f };
    e->rng_state = jko_now_ns() ^ 0x9E3779B97F4A7C15ULL;

    if (jko_gguf_open(model_path, &e->gguf) != 0) {
        fprintf(stderr, "[inkling2] failed to open GGUF: %s\n", model_path);
        goto fail;
    }
    e->tok = jko_tokenizer_load_gguf(&e->gguf);
    if (!e->tok) {
        fprintf(stderr, "[inkling2] failed to load tokenizer\n");
        goto fail;
    }

    e->n_phys     = e->gguf.block_count ? e->gguf.block_count : 24u;
    e->loop_start = e->gguf.loop_start  ? e->gguf.loop_start  : 6u;
    e->loop_end   = e->gguf.loop_end    ? e->gguf.loop_end    : 18u;
    e->n_passes   = e->gguf.loop_count  ? e->gguf.loop_count  : 3u;
    e->n_slots    = e->n_phys + (e->n_passes - 1u) * (e->loop_end - e->loop_start);
    e->v_unpad    = e->gguf.vocab_unpadded ? e->gguf.vocab_unpadded : 200058u;
    const jko_gguf_tensor_t *to = jko_gguf_find_tensor(&e->gguf, "output.weight");
    e->v_pad      = (to && to->n_dims >= 2) ? (uint32_t)to->dims[1] : 201024u;
    snprintf(e->model_name, sizeof(e->model_name), "%s",
             e->gguf.name[0] ? e->gguf.name : "Inkling-2-Mini");

    e->max_ctx      = max_ctx ? max_ctx : 131072u;
    if (e->max_ctx > 262144u) e->max_ctx = 262144u;
    e->max_sessions = (max_sessions >= 1 && max_sessions <= INK_MAX_SESS) ? max_sessions : 1u;
    e->max_pages    = (e->max_ctx + INK_PAGE_SIZE - 1u) / INK_PAGE_SIZE;
    // Cap total global KV pool so 16.4 GiB weights + pool + SWA + scratch always fit cleanly in 32 GiB VRAM!
    uint32_t max_pool_pages = 3072u; // 6.0 GiB (196K tokens total across all sessions!)
    e->total_pages  = e->max_pages;
    if (e->total_pages > max_pool_pages) e->total_pages = max_pool_pages;

    uint32_t swa_i = 0, gl_i = 0;
    for (uint32_t il = 0; il < e->n_slots; il++) {
        uint32_t ip = (il < e->n_phys) ? il : (e->loop_start + (il - e->n_phys) % (e->loop_end - e->loop_start));
        e->slot_is_swa[il] = (ip % 6u != 5u);
        if (e->slot_is_swa[il]) e->slot_swa_idx[il] = swa_i++;
        else                    e->slot_gl_idx[il]  = gl_i++;
    }

    e->gpu = jko_gpu_init();
    if (!e->gpu) goto fail;

    jko_assets_t local_assets = {0};
    if (!gemv_hsaco || !ops_hsaco) {
        if (jko_assets_unpack(&local_assets) != 0) goto fail;
        gemv_hsaco = local_assets.gemv_hsaco; gemv_sz = local_assets.gemv_sz;
        ops_hsaco  = local_assets.ops_hsaco;  ops_sz  = local_assets.ops_sz;
    }
    if (jko_gpu_load_hsaco(e->gpu, gemv_hsaco, gemv_sz) != 0 ||
        jko_gpu_load_hsaco(e->gpu, ops_hsaco,  ops_sz)  != 0) {
        if (local_assets.raw_buf) jko_assets_free(&local_assets);
        goto fail;
    }
    if (local_assets.raw_buf) jko_assets_free(&local_assets);

    static const char ink_knames[] =
        "gemv_q8_0_w32\0" "gemv_q8_0_wide_w32\0" "gemm_q8_0_sdot4_batch_w32\0"
        "gemm_q8_0_wmma_w32\0" "gemm_q8_0_wmma_lds256_w32\0" "gemm_q8_0_xf16_4w_w32\0" "quant_f32_to_q8_32_w32\0"
        "gemm_f16_batch_w32\0"
        "argmax_vocab_stage1_w32\0" "argmax_vocab_stage2_w32\0" "ink_embd_norm_w32\0"
        "ink_attnres_rmsnorm_f16_w32\0" "ink_loop_ctrl_norm_w32\0" "ink_loop_ctrl_down_wmma_w32\0" "ink_loop_ctrl_apply_wmma_w32\0"
        "ink_loop_ctrl_apply_f16_w32\0" "ink_rmsnorm_q8_w32\0" "ink_rmsnorm_f16_fast_w32\0" "ink_bf16_gemm_w32\0" "gemm_bf16_wmma_w32\0"
        "ink_sconv_w32\0" "ink_sconv_par_w32\0" "ink_qkvr_prep_store_w32\0"
        "ink_attn_splitk_w32\0" "ink_attn_gqa3_splitk_w32\0" "ink_attn_flash_wmma_w32\0" "ink_attn_flash_gl_fast_w32\0" "ink_attn_flash_swa_8k_w32\0"
        "ink_attn_reduce_w32\0" "ink_gate_mul_q8_w32\0" "ink_add_f32_w32\0"
        "ink_moe_topk8_128_w32\0" "ink_situ_q8_w32\0" "ink_moe_reduce_w32\0"
        "ink_moe_reduce_f16_w32\0" "ink_softcap_mask_w32\0"
        "ink_moe_grp_cnt_w32\0" "ink_moe_grp_emit_w32\0"
        "ink_moe_nvfp4_grouped_w32\0" "ink_moe_q8_grouped_w32\0" "ink_moe_nvfp4_wmma128x64_w32\0" "ink_moe_nvfp4_full_w32\0"
        "ink_f32_to_bf16_w32\0"
        "ink_dspark_ctx_mix_norm_w32\0" "ink_dspark_build_inp_w32\0" "ink_dspark_qknorm_rope_w32\0"
        "ink_dspark_swa_attn_w32\0" "ink_dspark_swiglu_q8_w32\0" "ink_dspark_rnn_prep_w32\0"
        "ink_dspark_rnn_gate_w32\0" "ink_dspark_markov_bias_w32\0";
    static const uint16_t ink_koffs[] = {
        offsetof(jko_ink_t, k_q8), offsetof(jko_ink_t, k_q8_wide),
        offsetof(jko_ink_t, k_q8_sdot4_batch), offsetof(jko_ink_t, k_q8_wmma), offsetof(jko_ink_t, k_q8_wmma_lds256),
        offsetof(jko_ink_t, k_q8_xf16_4w), offsetof(jko_ink_t, k_quant_q8),
        offsetof(jko_ink_t, k_f16_batch),
        offsetof(jko_ink_t, k_am_s1),
        offsetof(jko_ink_t, k_am_s2), offsetof(jko_ink_t, k_embd_norm),
        offsetof(jko_ink_t, k_attnres_rmsnorm), offsetof(jko_ink_t, k_ctrl_norm),
        offsetof(jko_ink_t, k_ctrl_down_wmma), offsetof(jko_ink_t, k_ctrl_apply_wmma), offsetof(jko_ink_t, k_ctrl_apply_f16),
        offsetof(jko_ink_t, k_rmsnorm_q8), offsetof(jko_ink_t, k_rmsnorm_f16_fast), offsetof(jko_ink_t, k_bf16_gemm), offsetof(jko_ink_t, k_bf16_gemm_wmma),
        offsetof(jko_ink_t, k_sconv), offsetof(jko_ink_t, k_sconv_par),
        offsetof(jko_ink_t, k_qkvr_prep), offsetof(jko_ink_t, k_attn_splitk),
        offsetof(jko_ink_t, k_attn_gqa3), offsetof(jko_ink_t, k_attn_flash), offsetof(jko_ink_t, k_attn_flash_gl_fast), offsetof(jko_ink_t, k_attn_flash_swa_8k),
        offsetof(jko_ink_t, k_attn_reduce), offsetof(jko_ink_t, k_gate_mul_q8),
        offsetof(jko_ink_t, k_add_f32), offsetof(jko_ink_t, k_moe_topk8),
        offsetof(jko_ink_t, k_situ_q8), offsetof(jko_ink_t, k_moe_reduce),
        offsetof(jko_ink_t, k_moe_reduce_f16), offsetof(jko_ink_t, k_softcap),
        offsetof(jko_ink_t, k_moe_grp_cnt), offsetof(jko_ink_t, k_moe_grp_emit),
        offsetof(jko_ink_t, k_moe_nvfp4_grp),
        offsetof(jko_ink_t, k_moe_q8_grp), offsetof(jko_ink_t, k_moe_nvfp4_wmma), offsetof(jko_ink_t, k_moe_nvfp4_full),
        offsetof(jko_ink_t, k_f32_to_bf16), offsetof(jko_ink_t, k_ds_ctx_mix),
        offsetof(jko_ink_t, k_ds_build_inp), offsetof(jko_ink_t, k_ds_qknorm_rope),
        offsetof(jko_ink_t, k_ds_swa_attn), offsetof(jko_ink_t, k_ds_swiglu_q8),
        offsetof(jko_ink_t, k_ds_rnn_prep), offsetof(jko_ink_t, k_ds_rnn_gate),
        offsetof(jko_ink_t, k_ds_markov_bias),
    };
    const char *kp = ink_knames;
    for (size_t i = 0; i < sizeof(ink_koffs) / sizeof(ink_koffs[0]); i++, kp += strlen(kp) + 1) {
        if (jko_gpu_get_kernel(e->gpu, kp, (jko_kernel_t *)((char *)e + ink_koffs[i])) != 0) {
            fprintf(stderr, "[inkling2] failed to resolve GPU kernel %s\n", kp);
            goto fail;
        }
    }

    // Reusable 32 MiB UMA staging buffer for SDMA H2D uploads & zeroing
    e->uma_stg_sz = 32ULL * 1024 * 1024;
    e->uma_stg    = ink_uma(e, e->uma_stg_sz);
    if (!e->uma_stg) goto fail;

    // Upload global tensors
    e->zero_buf = ink_vram(e, 4096);
    if (!e->zero_buf) goto fail;
    ink_vram_zero(e, e->zero_buf, 4096);

    e->tok_embd         = ink_upload_tensor(e, "token_embd.weight",       true, NULL);
    e->tok_norm         = ink_upload_tensor(e, "token_embd_norm.weight",  true, NULL);
    e->output_w         = ink_upload_tensor(e, "output.weight",           true, NULL);
    e->output_norm      = ink_upload_tensor(e, "output_norm.weight",      true, NULL);
    e->output_res_query = ink_upload_tensor(e, "output_res_query.weight", true, NULL);
    if (!e->tok_embd || !e->tok_norm || !e->output_w || !e->output_norm || !e->output_res_query) goto fail;

    // Upload 24 physical layers
    char tn[96];
    for (uint32_t ip = 0; ip < e->n_phys; ip++) {
        ink_layer_t *L = &e->layers[ip];
        L->is_swa = (ip % 6u != 5u);

        snprintf(tn, sizeof(tn), "blk.%u.attn_q.weight",          ip); L->wq             = ink_upload_tensor(e, tn, true, NULL);
        snprintf(tn, sizeof(tn), "blk.%u.attn_k.weight",          ip); L->wk             = ink_upload_tensor(e, tn, true, NULL);
        snprintf(tn, sizeof(tn), "blk.%u.attn_v.weight",          ip); L->wv             = ink_upload_tensor(e, tn, true, NULL);
        snprintf(tn, sizeof(tn), "blk.%u.attn_output.weight",     ip); L->wo             = ink_upload_tensor(e, tn, true, NULL);
        snprintf(tn, sizeof(tn), "blk.%u.attn_gate.weight",       ip); L->wgate          = ink_upload_tensor(e, tn, true, NULL);
        snprintf(tn, sizeof(tn), "blk.%u.attn_rel.weight",        ip); L->wrel           = ink_upload_tensor(e, tn, true, NULL);
        snprintf(tn, sizeof(tn), "blk.%u.attn_q_clip.weight",     ip); L->q_clip         = ink_upload_tensor(e, tn, true, NULL);
        snprintf(tn, sizeof(tn), "blk.%u.attn_rel_clip.weight",   ip); L->r_clip         = ink_upload_tensor(e, tn, true, NULL);
        snprintf(tn, sizeof(tn), "blk.%u.attn_rel_bias.weight",   ip); L->rel_bias       = ink_upload_tensor(e, tn, true, NULL);
        {
            const jko_gguf_tensor_t *trb = jko_gguf_find_tensor(&e->gguf, tn);
            if (trb && trb->nbytes == 1024u * 16u * sizeof(float)) {
                const float *src = (const float *)((const uint8_t *)e->gguf.mmap_base + e->gguf.data_offset + trb->offset);
                uint16_t *h16 = (uint16_t *)e->uma_stg;
                for (uint32_t j = 0; j < 1024u * 16u; j++) {
                    _Float16 v = (_Float16)(src[j] * 1.4426950408889634f);
                    memcpy(&h16[j], &v, 2);
                }
                L->rel_bias_f16 = ink_vram(e, 1024u * 16u * 2u);
                if (!L->rel_bias_f16) goto fail;
                jko_gpu_copy_h2d(e->gpu, L->rel_bias_f16, h16, 1024u * 16u * 2u);
            }
        }
        snprintf(tn, sizeof(tn), "blk.%u.attn_sink_proj.weight",  ip); L->sink_proj      = ink_upload_tensor(e, tn, true, NULL);
        snprintf(tn, sizeof(tn), "blk.%u.attn_k_conv.weight",     ip); L->k_conv         = ink_upload_tensor(e, tn, true, NULL);
        snprintf(tn, sizeof(tn), "blk.%u.attn_v_conv.weight",     ip); L->v_conv         = ink_upload_tensor(e, tn, true, NULL);
        snprintf(tn, sizeof(tn), "blk.%u.attn_post_conv.weight",  ip); L->attn_post_conv = ink_upload_tensor(e, tn, true, NULL);
        snprintf(tn, sizeof(tn), "blk.%u.ffn_post_conv.weight",   ip); L->ffn_post_conv  = ink_upload_tensor(e, tn, true, NULL);
        snprintf(tn, sizeof(tn), "blk.%u.ffn_res_query.weight",   ip); L->ffn_res_query  = ink_upload_tensor(e, tn, true, NULL);
        snprintf(tn, sizeof(tn), "blk.%u.ffn_norm.weight",        ip); L->ffn_norm       = ink_upload_tensor(e, tn, true, NULL);
        snprintf(tn, sizeof(tn), "blk.%u.ffn_gate_inp.weight",    ip); L->ffn_gate_inp   = ink_upload_f32_as_f16(e, tn);

        if (ip > 0) {
            snprintf(tn, sizeof(tn), "blk.%u.attn_res_query.weight", ip);
            L->attn_res_query = ink_upload_tensor(e, tn, true, NULL);
        }
        if (L->is_swa) {
            snprintf(tn, sizeof(tn), "blk.%u.attn_norm.weight", ip);
            L->attn_norm = ink_upload_tensor(e, tn, true, NULL);
        } else {
            snprintf(tn, sizeof(tn), "blk.%u.attn_q_inp_norm.weight",  ip); L->q_inp_norm  = ink_upload_tensor(e, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%u.attn_k_inp_norm.weight",  ip); L->k_inp_norm  = ink_upload_tensor(e, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%u.attn_v_inp_norm.weight",  ip); L->v_inp_norm  = ink_upload_tensor(e, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%u.attn_k_conv_proj.weight", ip); L->k_conv_proj = ink_upload_tensor(e, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%u.attn_v_conv_proj.weight", ip); L->v_conv_proj = ink_upload_tensor(e, tn, true, NULL);
        }

        snprintf(tn, sizeof(tn), "blk.%u.exp_probs_b.bias", ip);
        L->exp_probs_b  = ink_upload_tensor(e, tn, false, NULL);
        L->has_exp_bias = (L->exp_probs_b != NULL);

        snprintf(tn, sizeof(tn), "blk.%u.ffn_gate_up_exps.weight", ip);
        const jko_gguf_tensor_t *tgu = jko_gguf_find_tensor(&e->gguf, tn);
        if (!tgu) goto fail;
        if (tgu->type == 40) {
            L->moe_is_nvfp4 = true;
            if (!ink_upload_nvfp4_split(e, tn, &L->gu_nib, &L->gu_ue)) goto fail;
            snprintf(tn, sizeof(tn), "blk.%u.ffn_gate_up_exps.scale", ip);
            L->gu_sc = ink_upload_tensor(e, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%u.ffn_down_exps.weight", ip);
            if (!ink_upload_nvfp4_split(e, tn, &L->dn_nib, &L->dn_ue)) goto fail;
            snprintf(tn, sizeof(tn), "blk.%u.ffn_down_exps.scale", ip);
            L->dn_sc = ink_upload_tensor(e, tn, true, NULL);
            if (!L->gu_sc || !L->dn_sc) goto fail;
        } else {
            L->moe_is_nvfp4 = false;
            L->gu_q8 = ink_upload_tensor(e, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%u.ffn_down_exps.weight", ip);
            L->dn_q8 = ink_upload_tensor(e, tn, true, NULL);
            if (!L->gu_q8 || !L->dn_q8) goto fail;
        }
    }

    // Upload 12 loop controller layers (blk.6..17)
    static const char *ctrl_names[4] = { "q", "k", "v", "ffn" };
    for (uint32_t ip = e->loop_start; ip < e->loop_end; ip++) {
        ink_loop_t *lp = &e->loops[ip - e->loop_start];
        snprintf(tn, sizeof(tn), "blk.%u.loop_msg_query.weight", ip);
        lp->msg_query = ink_upload_tensor(e, tn, true, NULL);
        if (!lp->msg_query) goto fail;
        for (int c = 0; c < 4; c++) {
            snprintf(tn, sizeof(tn), "blk.%u.loop_%s_ctrl_down.weight",   ip, ctrl_names[c]); lp->ctrl_down[c]   = ink_upload_f32_as_f16(e, tn);
            snprintf(tn, sizeof(tn), "blk.%u.loop_%s_ctrl_gain.weight",   ip, ctrl_names[c]); lp->ctrl_gain[c]   = ink_upload_f32_as_f16(e, tn);
            snprintf(tn, sizeof(tn), "blk.%u.loop_%s_ctrl_forget.weight", ip, ctrl_names[c]); lp->ctrl_forget[c] = ink_upload_f32_as_f16(e, tn);
            if (!lp->ctrl_down[c] || !lp->ctrl_gain[c] || !lp->ctrl_forget[c]) goto fail;
        }
    }

    // Allocate Global Paged KV Pool (8 logical global slots)
    size_t gl_bytes = (size_t)INK_GL_SLOTS * e->total_pages * INK_PAGE_SIZE * INK_N_KV * INK_HD * sizeof(uint16_t);
    e->gl_k_pool   = ink_vram(e, gl_bytes);
    e->gl_v_pool   = ink_vram(e, gl_bytes);
    e->page_refcnt = calloc(e->total_pages, sizeof(uint16_t));
    if (!e->gl_k_pool || !e->gl_v_pool || !e->page_refcnt) goto fail;

    // Allocate per-session SWA KV rings + 48-slot short-conv rings + page tables
    size_t swa_bytes  = (size_t)INK_SWA_SLOTS * INK_SWA * INK_N_KV * INK_HD * sizeof(uint16_t);
    size_t conv_bytes = (size_t)e->n_slots * INK_CONV_SLOT_FLOATS * sizeof(float);
    for (uint32_t i = 0; i < e->max_sessions; i++) {
        ink_session_t *s = &e->sess[i];
        s->swa_k      = ink_vram(e, swa_bytes);
        s->swa_v      = ink_vram(e, swa_bytes);
        s->conv_vram  = ink_vram(e, conv_bytes);
        s->page_table = ink_uma(e, (size_t)e->max_pages * sizeof(int32_t));
        s->tok_hist   = malloc((size_t)e->max_ctx * sizeof(uint32_t));
        if (!s->swa_k || !s->swa_v || !s->conv_vram || !s->page_table || !s->tok_hist) goto fail;
        for (uint32_t p = 0; p < e->max_pages; p++) s->page_table[p] = -1;
        ink_reset_session_locked(e, s);
    }
    // Shared-Prefix CoW Checkpoint slot (for instant multi-agent & rollback recovery!)
    e->ckpt.swa_k      = ink_vram(e, swa_bytes);
    e->ckpt.swa_v      = ink_vram(e, swa_bytes);
    e->ckpt.conv_vram  = ink_vram(e, conv_bytes);
    e->ckpt.page_table = ink_uma(e, (size_t)e->max_pages * sizeof(int32_t));
    e->ckpt.tok_hist   = malloc((size_t)e->max_ctx * sizeof(uint32_t));
    if (!e->ckpt.swa_k || !e->ckpt.swa_v || !e->ckpt.conv_vram || !e->ckpt.page_table || !e->ckpt.tok_hist) goto fail;
    for (uint32_t p = 0; p < e->max_pages; p++) e->ckpt.page_table[p] = -1;
    ink_reset_session_locked(e, &e->ckpt);

    // Table-driven activation scratch allocation (-1 KB binary size!)
    const size_t B = INK_MAX_CHUNK;
    static const struct { uint16_t off; uint8_t uma; uint32_t sz; } k_iscr[] = {
        #define IU(f, bytes) { (uint16_t)offsetof(jko_ink_t, f), 1u, (uint32_t)(bytes) }
        #define IV(f, bytes) { (uint16_t)offsetof(jko_ink_t, f), 0u, (uint32_t)(bytes) }
        IU(d_tok_ids,   INK_MAX_CHUNK * sizeof(uint32_t)),
        IU(d_argmax_id, 24 * sizeof(uint32_t)),
        IV(d_b0,        INK_MAX_CHUNK * INK_D * 2),
        IV(d_b1,        INK_MAX_CHUNK * INK_D * 2),
        IV(d_b2_a,      INK_MAX_CHUNK * INK_D * 2),
        IV(d_b2_b,      INK_MAX_CHUNK * INK_D * 2),
        IV(d_b3,        INK_MAX_CHUNK * INK_D * 2),
        IV(d_out_a,     INK_MAX_CHUNK * INK_D * 2),
        IV(d_out_b,     INK_MAX_CHUNK * INK_D * 2),
        IV(d_cur,       INK_MAX_CHUNK * INK_D * 2),
        IV(d_ffn_inp,   INK_MAX_CHUNK * INK_D * 2),
        IV(d_wo_out,    INK_MAX_CHUNK * INK_D * 2),
        IV(d_post,      32 * INK_D * 4),
        IV(d_attn_in,   3 * INK_MAX_CHUNK * INK_D * 2),
        IV(d_msgs,      4 * INK_MAX_CHUNK * INK_D * 2),
        IV(d_ctrl_in,   3 * 32 * 4608 * 4),
        IV(d_ctrl_gate, 3 * INK_MAX_CHUNK * 64 * 4),
        IV(d_o_f16,     INK_MAX_CHUNK * 3072 * 2),
        IV(d_Q,         INK_MAX_CHUNK * 3072 * 2),
        IV(d_Gate,      INK_MAX_CHUNK * 3072 * 2),
        IV(d_attn_out,  INK_MAX_CHUNK * 3072 * 4),
        IV(d_K,         INK_MAX_CHUNK * 1024 * 2),
        IV(d_V,         INK_MAX_CHUNK * 1024 * 2),
        IV(d_Kc,        INK_MAX_CHUNK * 1024 * 2),
        IV(d_Vc,        INK_MAX_CHUNK * 1024 * 2),
        IV(d_R,         INK_MAX_CHUNK * 384 * 4),
        IV(d_sinks,     INK_MAX_CHUNK * 24 * 4),
        IV(d_k_dyn,     INK_MAX_CHUNK * 32 * 4),
        IV(d_v_dyn,     INK_MAX_CHUNK * 32 * 4),
        IV(d_o_f32,     32 * 3072 * 4),
        IV(d_o_i8,      32 * 3072),
        IV(d_o_sc,      32 * 96 * 4),
        IV(d_pm,        INK_MAX_CHUNK * 24 * 4),
        IV(d_pl,        INK_MAX_CHUNK * 24 * 4),
        IV(d_po,        12 * 24 * INK_MAX_SPLITS * INK_HD * 4),
        IV(d_router,    INK_MAX_CHUNK * INK_N_EXP * 4),
        IV(d_exp_ids,   INK_MAX_CHUNK * INK_N_USED * 4),
        IV(d_exp_w,     INK_MAX_CHUNK * INK_N_USED * 4),
        IV(d_grp_exp,   1280 * 4),
        IV(d_grp_cnt,   1280 * 4),
        IV(d_grp_tok,   1280 * 128 * 4),
        IV(d_grp_out,   1280 * 128 * 4),
        IV(d_grp_tot,   1024),
        IV(d_gu_out,    24 * INK_N_USED * 2 * INK_FF_EXP * 4),
        IV(d_situ_i8,   24 * INK_N_USED * INK_FF_EXP),
        IV(d_situ_sc,   24 * INK_N_USED * (INK_FF_EXP / 32) * 4),
        IV(d_dn_out,    INK_MAX_CHUNK * INK_N_USED * INK_D * 2),
        IV(d_situ_f16,  INK_MAX_CHUNK * INK_N_USED * INK_FF_EXP * 2),
        IV(d_am_v,      24 * 256 * 4),
        IV(d_am_i,      24 * 256 * 4),
        #undef IU
        #undef IV
    };
    for (size_t i = 0; i < sizeof(k_iscr) / sizeof(k_iscr[0]); i++) {
        void **dst = (void **)((uint8_t *)e + k_iscr[i].off);
        *dst = k_iscr[i].uma ? ink_uma(e, k_iscr[i].sz) : ink_vram(e, k_iscr[i].sz);
    }
    for (int i = 0; i < 3; i++) {
        size_t qi_b      = (i == 0) ? 1025u : 32u;
        e->d_ctrl_out[i] = ink_vram(e, B * INK_D * 2);
        e->d_x_f32[i]    = ink_vram(e, qi_b * INK_D * 4);
        e->d_x_i8[i]     = ink_vram(e, qi_b * INK_D);
        e->d_x_sc[i]     = ink_vram(e, qi_b * (INK_D / 32) * 4);
        e->d_x_f16[i]    = ink_vram(e, B * INK_D * 2);
    }
    e->d_logits   = ink_vram(e, 24 * (size_t)e->v_pad * 4);
    e->h_logits   = ink_uma(e, (size_t)e->v_unpad * sizeof(float));
    if (!e->d_logits || !e->h_logits) goto fail;

    // Upload the 7 immutable AttnRes block-pointer tables once into VRAM
    void *t_ptrs[7][4] = {
        { e->d_b0, 0, 0, 0 },
        { e->d_b0, e->d_b1, 0, 0 },
        { e->d_b0, e->d_b1, e->d_b2_a, 0 },
        { e->d_b0, e->d_b1, e->d_b2_b, 0 },
        { e->d_b0, e->d_b1, e->d_b2_a, e->d_b3 },
        { e->d_b2_a, 0, 0, 0 },
        { e->d_b2_b, 0, 0, 0 },
    };
    static const uint16_t k_poff[7] = {
        offsetof(jko_ink_t, d_ptrs_b0), offsetof(jko_ink_t, d_ptrs_b01),
        offsetof(jko_ink_t, d_ptrs_b012_a), offsetof(jko_ink_t, d_ptrs_b012_b),
        offsetof(jko_ink_t, d_ptrs_b0123), offsetof(jko_ink_t, d_ptrs_bank_a),
        offsetof(jko_ink_t, d_ptrs_bank_b),
    };
    for (int i = 0; i < 7; i++) {
        void *p = ink_vram(e, 32);
        *(void **)((uint8_t *)e + k_poff[i]) = p;
        ink_h2d_host(e, p, t_ptrs[i], 32);
    }

    // Optional 100%-GPU 3-Layer DSpark Speculative Drafter (block_size=8)
    if (draft_path && draft_path[0] && jko_gguf_open(draft_path, &e->ds_gguf) == 0) {
        bool ds_ok = true;
        e->ds_tok_norm    = ink_upload_tensor_from(e, &e->ds_gguf, "token_embd_norm.weight", true, NULL);
        e->ds_mask_embd   = ink_upload_tensor_from(e, &e->ds_gguf, "mask_embd.weight",       true, NULL);
        e->ds_output_norm = ink_upload_tensor_from(e, &e->ds_gguf, "output_norm.weight",     true, NULL);
        e->ds_mk_ctx_mix  = ink_upload_tensor_from(e, &e->ds_gguf, "markov_ctx_mix.weight",  true, NULL);
        e->ds_mk_ctx_norm = ink_upload_tensor_from(e, &e->ds_gguf, "markov_ctx_norm.weight", true, NULL);
        e->ds_joint_proj  = ink_upload_tensor_from(e, &e->ds_gguf, "joint_proj.weight",      true, NULL);
        e->ds_joint_bias  = ink_upload_tensor_from(e, &e->ds_gguf, "joint_proj.bias",        true, NULL);
        e->ds_mk_w1       = ink_upload_tensor_from(e, &e->ds_gguf, "markov_w1.weight",       true, NULL);
        e->ds_mk_w2       = ink_upload_tensor_from(e, &e->ds_gguf, "markov_w2.weight",       true, NULL);
        e->ds_mk_w2_b     = ink_upload_tensor_from(e, &e->ds_gguf, "markov_w2.bias",         true, NULL);
        ds_ok &= (e->ds_tok_norm && e->ds_mask_embd && e->ds_output_norm && e->ds_mk_ctx_mix &&
                  e->ds_mk_ctx_norm && e->ds_joint_proj && e->ds_joint_bias && e->ds_mk_w1 && e->ds_mk_w2 && e->ds_mk_w2_b);
        for (int l = 0; l < 3 && ds_ok; l++) {
            snprintf(tn, sizeof(tn), "blk.%d.attn_norm.weight",       l); e->ds_attn_norm[l]  = ink_upload_tensor_from(e, &e->ds_gguf, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%d.ffn_norm.weight",        l); e->ds_ffn_norm[l]   = ink_upload_tensor_from(e, &e->ds_gguf, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%d.attn_q.weight",          l); e->ds_wq[l]         = ink_upload_tensor_from(e, &e->ds_gguf, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%d.attn_k.weight",          l); e->ds_wk[l]         = ink_upload_tensor_from(e, &e->ds_gguf, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%d.attn_v.weight",          l); e->ds_wv[l]         = ink_upload_tensor_from(e, &e->ds_gguf, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%d.attn_output.weight",     l); e->ds_wo[l]         = ink_upload_tensor_from(e, &e->ds_gguf, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%d.attn_q_norm.weight",     l); e->ds_q_norm[l]     = ink_upload_tensor_from(e, &e->ds_gguf, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%d.attn_k_norm.weight",     l); e->ds_k_norm[l]     = ink_upload_tensor_from(e, &e->ds_gguf, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%d.ffn_gate.weight",        l); e->ds_wgate[l]      = ink_upload_tensor_from(e, &e->ds_gguf, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%d.ffn_up.weight",          l); e->ds_wup[l]        = ink_upload_tensor_from(e, &e->ds_gguf, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%d.ffn_down.weight",        l); e->ds_wdown[l]      = ink_upload_tensor_from(e, &e->ds_gguf, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%d.ctx_mix.weight",         l); e->ds_ctx_mix[l]    = ink_upload_tensor_from(e, &e->ds_gguf, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%d.ctx_norm.weight",        l); e->ds_ctx_norm[l]   = ink_upload_tensor_from(e, &e->ds_gguf, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%d.attn_k_ctx.weight",      l); e->ds_wk_ctx[l]     = ink_upload_tensor_from(e, &e->ds_gguf, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%d.attn_v_ctx.weight",      l); e->ds_wv_ctx[l]     = ink_upload_tensor_from(e, &e->ds_gguf, tn, true, NULL);
            snprintf(tn, sizeof(tn), "blk.%d.attn_k_ctx_norm.weight", l); e->ds_k_ctx_norm[l] = ink_upload_tensor_from(e, &e->ds_gguf, tn, true, NULL);
            ds_ok &= (e->ds_attn_norm[l] && e->ds_ffn_norm[l] && e->ds_wq[l] && e->ds_wk[l] && e->ds_wv[l] && e->ds_wo[l] &&
                      e->ds_q_norm[l] && e->ds_k_norm[l] && e->ds_wgate[l] && e->ds_wup[l] && e->ds_wdown[l] &&
                      e->ds_ctx_mix[l] && e->ds_ctx_norm[l] && e->ds_wk_ctx[l] && e->ds_wv_ctx[l] && e->ds_k_ctx_norm[l]);
        }
        if (ds_ok) {
            for (int k = 0; k < 4; k++) e->d_tap[k] = ink_vram(e, B * INK_D * 4);
            e->d_ds_gate        = ink_vram(e, 32 * 9216 * 4);
            e->d_ds_up          = ink_vram(e, 32 * 9216 * 4);
            e->d_ds_ff_i8       = ink_vram(e, 32 * 9216);
            e->d_ds_ff_sc       = ink_vram(e, 32 * (9216 / 32) * 4);
            e->d_ds_hidden      = ink_vram(e, 32 * INK_D * 4);
            e->d_ds_rnn_st      = ink_vram(e, 4 * 256 * 4);
            e->d_ds_joint_in    = ink_vram(e, 4 * 5120 * 4);
            e->d_ds_joint_out   = ink_vram(e, 4 * 768 * 4);
            e->d_ds_markov      = ink_vram(e, 4 * 256 * 4);
            e->d_ds_step_logits = ink_vram(e, 4 * (size_t)e->v_pad * 4);
            e->d_ds_anchor      = ink_uma(e, 32);
            e->d_ds_drafts      = ink_uma(e, 32 * sizeof(uint32_t));
            size_t ds_kv_b = (size_t)1025 * INK_N_KV * INK_HD * sizeof(uint16_t);
            for (uint32_t si = 0; si < e->max_sessions; si++) {
                for (int l = 0; l < 3; l++) {
                    e->sess[si].ds_k_swa[l] = ink_vram(e, ds_kv_b);
                    e->sess[si].ds_v_swa[l] = ink_vram(e, ds_kv_b);
                }
                e->sess[si].ds_f_rnn = ink_vram(e, INK_D * 4);
            }
            for (int l = 0; l < 3; l++) {
                e->ckpt.ds_k_swa[l] = ink_vram(e, ds_kv_b);
                e->ckpt.ds_v_swa[l] = ink_vram(e, ds_kv_b);
            }
            e->ckpt.ds_f_rnn = ink_vram(e, INK_D * 4);
            e->ds_active = (e->d_ds_step_logits && e->d_ds_anchor && e->d_ds_drafts);
            if (e->ds_active) {
                fprintf(stderr, "[inkling2] DSpark 3-layer speculative drafter ACTIVE (block_size=8, Markov RNN, SWA-1025)\n");
            }
        }
    }

    e->d_cb_meta = ink_uma(e, 32 * sizeof(ink_cb_tok_t));
    if (e->max_sessions > 1 && e->d_cb_meta) {
        if (pthread_create(&e->cb_thr, NULL, ink_cbatch_worker, e) == 0) {
            e->cb_started = true;
        }
    }

    // Release DSpark mmap + evict 16.4 GiB tensor pages from host RSS (keep ~10 MiB GGUF header for zero-copy tokenizer!)
    if (e->ds_gguf.mmap_base) jko_gguf_close(&e->ds_gguf);
    if (e->gguf.mmap_base && e->gguf.file_size > e->gguf.data_offset + 4096u) {
        size_t p_off = (e->gguf.data_offset + 4095u) & ~(size_t)4095u;
        madvise((uint8_t *)e->gguf.mmap_base + p_off, e->gguf.file_size - p_off, MADV_DONTNEED);
    }

    e->load_s = (double)(jko_now_ns() - t0) / 1e9;
    fprintf(stderr,
            "[inkling2] loaded %s (24 phys -> %u looped visits, 40 SWA-1024 + 8 Global Paged KV, "
            "NVFP4 split-stream + WMMA/sdot4) in %.2f s | VRAM=%.2f GiB | sessions=%u | max_ctx=%u\n",
            e->model_name, e->n_slots, e->load_s, (double)e->vram_bytes / (1024.0 * 1024.0 * 1024.0),
            e->max_sessions, e->max_ctx);
    return (jko_engine_t *)e;

fail:
    jko_ink_close((jko_engine_t *)e);
    return NULL;
}

void jko_ink_close(jko_engine_t *eng) {
    if (!eng) return;
    jko_ink_t *e = (jko_ink_t *)eng;
    if (e->cb_started) {
        pthread_mutex_lock(&e->cb_gate.mu);
        e->cb_gate.stop = true;
        pthread_cond_broadcast(&e->cb_gate.cv);
        pthread_mutex_unlock(&e->cb_gate.mu);
        pthread_join(e->cb_thr, NULL);
        e->cb_started = false;
    }
    jko_cb_gate_destroy(&e->cb_gate);
    if (e->gpu) {
        for (size_t i = 0; i < e->n_vram_allocs; i++) jko_gpu_free(e->gpu, e->vram_allocs[i]);
        for (size_t i = 0; i < e->n_uma_allocs;  i++) jko_gpu_free(e->gpu, e->uma_allocs[i]);
        jko_gpu_shutdown(e->gpu);
    }
    for (uint32_t i = 0; i < e->max_sessions; i++) free(e->sess[i].tok_hist);
    free(e->ckpt.tok_hist);
    free(e->vram_allocs);
    free(e->uma_allocs);
    free(e->page_refcnt);
    if (e->tok) jko_tokenizer_free(e->tok);
    if (e->ds_gguf.mmap_base) jko_gguf_close(&e->ds_gguf);
    jko_gguf_close(&e->gguf);
    pthread_mutex_destroy(&e->stats_mu);
    pthread_mutex_destroy(&e->mu);
    free(e);
}

void jko_ink_reset(jko_engine_t *eng) {
    jko_ink_t *e = (jko_ink_t *)eng;
    if (e->cb_started) jko_cb_gate_sync_enter(&e->cb_gate);
    pthread_mutex_lock(&e->mu);
    for (uint32_t i = 0; i < e->max_sessions; i++) ink_reset_session_locked(e, &e->sess[i]);
    ink_reset_session_locked(e, &e->ckpt);
    uint32_t pu = e->pages_used;
    pthread_mutex_lock(&e->stats_mu);
    e->stats_pages_used = pu;
    pthread_mutex_unlock(&e->stats_mu);
    pthread_mutex_unlock(&e->mu);
    if (e->cb_started) jko_cb_gate_sync_exit(&e->cb_gate);
}

void jko_ink_reset_session(jko_engine_t *eng, const char *session_id) {
    jko_ink_t *e = (jko_ink_t *)eng;
    if (e->cb_started) jko_cb_gate_sync_enter(&e->cb_gate);
    pthread_mutex_lock(&e->mu);
    if (!session_id || !session_id[0] || strcmp(session_id, "*") == 0) {
        for (uint32_t i = 0; i < e->max_sessions; i++) {
            ink_reset_session_locked(e, &e->sess[i]);
            e->sess[i].in_use = false;
            e->sess[i].id[0] = '\0';
        }
        ink_reset_session_locked(e, &e->ckpt);
    } else {
        for (uint32_t i = 0; i < e->max_sessions; i++) {
            if (e->sess[i].in_use && strcmp(e->sess[i].id, session_id) == 0) {
                ink_reset_session_locked(e, &e->sess[i]);
                e->sess[i].in_use = false;
                e->sess[i].id[0] = '\0';
            }
        }
    }
    uint32_t pu = e->pages_used;
    pthread_mutex_lock(&e->stats_mu);
    e->stats_pages_used = pu;
    pthread_mutex_unlock(&e->stats_mu);
    pthread_mutex_unlock(&e->mu);
    if (e->cb_started) jko_cb_gate_sync_exit(&e->cb_gate);
}

void jko_ink_get_stats(const jko_engine_t *eng, jko_gen_stats_t *out) {
    jko_ink_t *e = (jko_ink_t *)eng;
    pthread_mutex_lock(&e->stats_mu);
    *out = e->last_stats;
    out->kv_pages_used  = e->stats_pages_used;
    pthread_mutex_unlock(&e->stats_mu);
    out->load_s         = e->load_s;
    out->vram_gib       = (double)e->vram_bytes / (1024.0 * 1024.0 * 1024.0);
    out->rss_mib        = jko_sys_read_rss_mib();
    out->watts          = jko_sys_read_watts();
    out->max_ctx        = e->max_ctx;
    out->max_sessions   = e->max_sessions;
    out->kv_pages_total = e->total_pages;
    out->is_jko         = false;
    out->dflash2_active = e->ds_active;
    out->vision_active  = false;
    snprintf(out->model_name, sizeof(out->model_name), "%s", e->model_name);
}

int jko_ink_sessions_json(jko_engine_t *eng, char *out, size_t out_sz) {
    jko_ink_t *e = (jko_ink_t *)eng;
    pthread_mutex_lock(&e->mu);
    size_t p = (size_t)snprintf(out, out_sz, "{\"max_sessions\":%u,\"kv_pages_used\":%u,\"kv_pages_total\":%u,\"sessions\":[",
                                e->max_sessions, e->pages_used, e->total_pages);
    int n = 0;
    for (uint32_t i = 0; i < e->max_sessions; i++) {
        if (!e->sess[i].in_use && e->sess[i].pos == 0) continue;
        p += (size_t)snprintf(out + p, out_sz - p, "%s{\"slot\":%u,\"id\":\"%s\",\"pos\":%u,\"pages\":%u}",
                              n++ ? "," : "", i, e->sess[i].id, e->sess[i].pos, e->sess[i].n_pages);
    }
    p += (size_t)snprintf(out + p, out_sz - p, "]}");
    pthread_mutex_unlock(&e->mu);
    return (int)p;
}

void jko_ink_set_sample_params(jko_engine_t *eng, const jko_sample_params_t *sp) {
    jko_ink_t *e = (jko_ink_t *)eng;
    pthread_mutex_lock(&e->mu);
    if (sp) {
        e->sp = *sp;
        if (sp->seed != 0) e->rng_state = sp->seed;
    }
    pthread_mutex_unlock(&e->mu);
}

static uint32_t ink_pda_select_slot(jko_ink_t *e, uint32_t slot, uint32_t raw_pred) {
    uint32_t eos_id = jko_tok_eos(e->tok);
    if (e->js_pda.done) return eos_id;
    char buf[256];
    uint32_t im_end = jko_tok_im_end(e->tok);
    if (raw_pred != eos_id && raw_pred != im_end) {
        int n = jko_tokenizer_decode(e->tok, raw_pred, buf, sizeof(buf));
        if (n > 0 && jko_js_can_accept_shared(&e->js_pda, buf, (size_t)n)) return raw_pred;
    }
    jko_gpu_copy_d2h(e->gpu, e->h_logits, e->d_logits + (size_t)slot * e->v_pad, (size_t)e->v_unpad * sizeof(float));
    return jko_js_select_tok_shared(e->tok, &e->js_pda, e->h_logits, e->v_unpad);
}

const jko_tokenizer_t *jko_ink_get_tokenizer(const jko_engine_t *eng) {
    const jko_ink_t *e = (const jko_ink_t *)eng;
    return e ? e->tok : NULL;
}

uint32_t jko_ink_max_ctx(const jko_engine_t *eng) {
    const jko_ink_t *e = (const jko_ink_t *)eng;
    return e ? e->max_ctx : 0;
}

int jko_ink_set_json_schema(jko_engine_t *eng, const char *schema_json) {
    jko_ink_t *e = (jko_ink_t *)eng;
    if (!e) return -1;
    pthread_mutex_lock(&e->mu);
    if (!schema_json || !schema_json[0]) {
        e->js_active = false;
        pthread_mutex_unlock(&e->mu);
        return 0;
    }
    int rc = (jko_js_compile_shared(&e->js_schema, schema_json) == 0) ? 0 : -1;
    e->js_active = (rc == 0);
    if (e->js_active) jko_js_reset_shared(&e->js_pda, &e->js_schema);
    pthread_mutex_unlock(&e->mu);
    return rc;
}

static ink_session_t *ink_acquire_session(jko_ink_t *e, const char *sid) {
    if (!sid || !sid[0]) {
        e->sess[0].in_use = true;
        snprintf(e->sess[0].id, sizeof(e->sess[0].id), "default");
        e->sess[0].last_used_ns = jko_now_ns();
        return &e->sess[0];
    }
    for (uint32_t i = 0; i < e->max_sessions; i++) {
        if (e->sess[i].in_use && strcmp(e->sess[i].id, sid) == 0) {
            e->sess[i].last_used_ns = jko_now_ns();
            return &e->sess[i];
        }
    }
    uint32_t pick = 0;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t i = 0; i < e->max_sessions; i++) {
        if (!e->sess[i].in_use) { pick = i; break; }
        if (e->sess[i].last_used_ns < oldest) { oldest = e->sess[i].last_used_ns; pick = i; }
    }
    ink_session_t *s = &e->sess[pick];
    ink_reset_session_locked(e, s);
    s->in_use = true;
    snprintf(s->id, sizeof(s->id), "%s", sid);
    s->last_used_ns = jko_now_ns();
    return s;
}

// ---------- Generation Entrypoint ----------
static __attribute__((noinline)) void ink_fill_stats(
    jko_ink_t *e, jko_gen_stats_t *st, int n_ptoks, int n_gen, uint32_t ctx_pos, uint32_t cached,
    double prefill_ms, double ttft_ms, double decode_s, uint64_t gpu_dec_ns,
    uint64_t spec_steps, uint64_t spec_acc, uint64_t ds_draft_ns, bool ds_on) {
    memset(st, 0, sizeof(*st));
    st->prompt_tokens      = n_ptoks;
    st->generated_tokens   = n_gen;
    st->context_pos        = ctx_pos;
    st->prefix_cached_toks = cached;
    st->prefill_ms         = prefill_ms;
    st->ttft_ms            = ttft_ms;
    st->decode_s           = decode_s;
    st->decode_tps         = (n_gen > 1 && decode_s > 1e-6) ? (double)(n_gen - 1) / decode_s
                                                            : ((decode_s > 1e-6) ? (double)n_gen / decode_s : 0.0);
    st->gpu_ms_per_tok     = (n_gen > 1) ? ((double)gpu_dec_ns / 1e6 / (double)(n_gen - 1)) : 0.0;
    st->spec_accept_len    = (spec_steps > 0) ? ((double)spec_acc / (double)spec_steps) : 1.0;
    st->spec_verify_steps  = spec_steps;
    st->spec_accepted_toks = spec_acc;
    st->dflash_draft_ms    = (spec_steps > 0) ? ((double)ds_draft_ns / 1e6 / (double)spec_steps) : 0.0;
    st->dflash2_active     = ds_on;
    st->load_s             = e->load_s;
    st->vram_gib           = (double)e->vram_bytes / (1024.0 * 1024.0 * 1024.0);
    st->rss_mib            = jko_sys_read_rss_mib();
    st->watts              = jko_sys_read_watts();
    st->max_ctx            = e->max_ctx;
    st->max_sessions       = e->max_sessions;
    st->kv_pages_used      = e->pages_used;
    st->kv_pages_total     = e->total_pages;
    snprintf(st->model_name, sizeof(st->model_name), "%s", e->model_name);
    pthread_mutex_lock(&e->stats_mu);
    e->last_stats       = *st;
    e->stats_pages_used = e->pages_used;
    pthread_mutex_unlock(&e->stats_mu);
}

static bool ink_check_stop_tail(jko_ink_t *e, char *tail_buf, size_t *tail_len, const char *piece, int plen);

__attribute__((noinline))
int jko_ink_generate_tokens_ex(
    jko_engine_t *eng, const char *session_id, const uint32_t *in_ptoks, int n_ptoks,
    int max_tokens, const jko_req_opts_t *opts,
    jko_token_cb_t cb, void *cb_user, jko_gen_stats_t *out_stats) {

    jko_ink_t *e = (jko_ink_t *)eng;
    if (!e || !in_ptoks || n_ptoks <= 0 || max_tokens <= 0) return -1;

    // Compile per-request JSON schema off-lock on the heap
    jko_js_schema_t *req_schema = NULL;
    int sc_rc = jko_req_scope_compile_schema(opts, jko_js_compile_shared, &req_schema);
    if (sc_rc != 0) {
        return sc_rc;
    }

    int max_p = (e->max_ctx > 1) ? (int)(e->max_ctx - 1) : 1;
    if (n_ptoks > max_p) n_ptoks = max_p;

    uint32_t *ptoks = malloc((size_t)n_ptoks * sizeof(uint32_t));
    if (!ptoks) { free(req_schema); return -1; }
    memcpy(ptoks, in_ptoks, (size_t)n_ptoks * sizeof(uint32_t));

    if (e->cb_started) jko_cb_gate_sync_enter(&e->cb_gate);
    pthread_mutex_lock(&e->mu);
    jko_req_scope_t req_scope;
    jko_req_scope_enter(&req_scope, opts, req_schema, jko_js_reset_shared,
                        &e->js_active, &e->js_pda, &e->sp, NULL,
                        &e->rng_state, NULL, NULL, NULL);

    uint64_t t_req0 = jko_now_ns();
    if (e->sp.seed != 0ULL) {
        e->rng_state = e->sp.seed;
    } else {
        uint64_t mix = t_req0 ^ (++e->rng_nonce * 0x9E3779B97F4A7C15ULL);
        e->rng_state = mix ? mix : 0x243F6A8885A308D3ULL;
    }
    int ret_val = -1;

    ink_session_t *s = ink_acquire_session(e, session_id);
    const bool stateless = (opts && opts->stateless);

    // Exact multi-turn prefix reuse + Shared-Prefix CoW Checkpoint recovery!
    uint32_t cached = 0;
    if (stateless) {
        ink_reset_session_locked(e, s);
    } else {
        uint32_t common = 0;
        while (common < s->pos && common < (uint32_t)n_ptoks && s->tok_hist[common] == ptoks[common]) common++;
        if (common == s->pos && common > 0 && common < (uint32_t)n_ptoks) {
            cached = common;
        } else {
            // Check Shared-Prefix CoW Checkpoint (exact 64-tok page boundary, <1ms D2D restore!)
            uint32_t c_match = 0;
            while (c_match < e->ckpt.pos && c_match < (uint32_t)n_ptoks && e->ckpt.tok_hist[c_match] == ptoks[c_match]) c_match++;
            if (c_match == e->ckpt.pos && e->ckpt.pos >= 256u && e->ckpt.pos < (uint32_t)n_ptoks) {
                ink_ckpt_copy_state_locked(e, s, &e->ckpt);
                cached = e->ckpt.pos;
            } else {
                ink_reset_session_locked(e, s);
                cached = 0;
            }
        }
    }

    // Target checkpoint position: exact 64-token page boundary >= 128 tokens before prompt end
    // (shares common system/repo prefix across S=4 concurrent agents AND guards against BPE boundary rollback!)
    uint32_t ckpt_target = 0;
    if (!stateless && n_ptoks >= 512) {
        uint32_t cand = ((uint32_t)n_ptoks >= 8192u)
            ? (((uint32_t)n_ptoks - 64u) & ~(INK_MAX_CHUNK - 1u))
            : (((uint32_t)n_ptoks - 64u) & ~(INK_PAGE_SIZE - 1u));
        if (cand >= 256u && cand > cached) {
            // Update checkpoint if it's deeper than existing ckpt OR if existing ckpt didn't match this prompt
            bool ckpt_matches_this = (e->ckpt.pos > 0 && e->ckpt.pos <= (uint32_t)n_ptoks &&
                                      memcmp(e->ckpt.tok_hist, ptoks, (size_t)e->ckpt.pos * sizeof(uint32_t)) == 0);
            if (!ckpt_matches_this || cand > e->ckpt.pos) ckpt_target = cand;
        }
    }

    bool greedy = (e->sp.temperature <= 0.0f && e->sp.repeat_penalty <= 1.0f);
    uint32_t cur_pos = cached;
    uint32_t remain  = (uint32_t)n_ptoks - cached;
    uint64_t t_pre0 = jko_now_ns();

    while (remain > 0) {
        uint32_t chunk = (remain > INK_MAX_CHUNK) ? INK_MAX_CHUNK : remain;
        bool save_ckpt_here = false;
        if (ckpt_target > cur_pos && cur_pos + chunk >= ckpt_target) {
            chunk = ckpt_target - cur_pos;
            save_ckpt_here = true;
        }
        bool is_last = (remain == chunk);
        uint32_t chunk_end = cur_pos + chunk;
        // DSpark uses SWA-1025: only inject chunks within 1025 tokens of prompt end or checkpoint!
        bool need_ds = e->ds_active && (
            chunk_end + 1025u >= (uint32_t)n_ptoks ||
            (ckpt_target > 0 && chunk_end + 1025u >= ckpt_target && cur_pos < ckpt_target));
        uint64_t gns = 0;
        if (ink_forward_chunk(e, s, ptoks + cur_pos, cur_pos, chunk, is_last ? 1u : 0u, is_last && greedy, need_ds, &gns) != 0) {
            goto unlock_cleanup;
        }
        memcpy(s->tok_hist + cur_pos, ptoks + cur_pos, (size_t)chunk * sizeof(uint32_t));
        cur_pos += chunk;
        s->pos   = cur_pos;
        remain  -= chunk;
        if (save_ckpt_here) {
            ink_ckpt_copy_state_locked(e, &e->ckpt, s);
            ckpt_target = 0;
        }
    }
    free(ptoks);
    ptoks = NULL;

    uint64_t t_pre1 = jko_now_ns();
    double prefill_ms = (double)(t_pre1 - t_pre0) / 1e6;

    // Sample first generated token (with optional strict JSON Schema PDA!)
    if (e->js_active && !req_schema) jko_js_reset_shared(&e->js_pda, &e->js_schema);
    uint32_t next_tok = 0;
    if (greedy) {
        next_tok = e->d_argmax_id[0];
        if (e->js_active) next_tok = ink_pda_select_slot(e, 0u, next_tok);
    } else {
        jko_gpu_copy_d2h(e->gpu, e->h_logits, e->d_logits, (size_t)e->v_unpad * sizeof(float));
        uint32_t n_rec = (s->pos > 64) ? 64 : s->pos;
        next_tok = jko_sample_logits(e->h_logits, e->v_unpad, s->tok_hist + s->pos - n_rec, n_rec, &e->sp, &e->rng_state);
        if (e->js_active) next_tok = ink_pda_select_slot(e, 0u, next_tok);
    }

    uint32_t eos_id    = jko_tok_eos(e->tok);
    uint32_t im_end_id = jko_tok_im_end(e->tok);
    int generated = 0;
    uint64_t t_dec0 = jko_now_ns();
    uint64_t t_first_tok = 0;
    uint64_t gpu_ns_dec = 0;
    uint64_t spec_steps = 0, spec_acc = 0;
    uint64_t ds_draft_ns = 0;
    char piece[256];
    char tail_buf[128] = {0};
    size_t tail_len = 0;

    if (e->ds_active && greedy) {
        // 100%-GPU DSpark Speculative Decode Loop (adaptive n_draft 3..7, fused inject+draft!)
        bool stop_all = false;
        bool has_pending_inj = false;
        uint32_t pend_inj_pos = 0, pend_inj_n = 0;
        float ema_acc = 4.5f;
        while (!stop_all && generated < max_tokens && s->pos < e->max_ctx - 10) {
            if (next_tok == eos_id || (im_end_id && next_tok == im_end_id)) break;
            if (generated == 0) t_first_tok = jko_now_ns();

            int plen_piece = jko_tokenizer_decode(e->tok, next_tok, piece, sizeof(piece));
            if (plen_piece < 0) plen_piece = 0;
            piece[plen_piece] = '\0';
            if (ink_check_stop_tail(e, tail_buf, &tail_len, piece, plen_piece)) break;
            if (e->js_active && plen_piece > 0) {
                jko_js_feed_shared(&e->js_pda, piece, (size_t)plen_piece);
                if (e->js_pda.done) stop_all = true;
            }
            generated++;
            if (cb && !cb(piece, next_tok, cb_user)) break;
            if (stop_all || generated >= max_tokens) break;

            int rem_gen = max_tokens - generated;
            int opt_draft = (ema_acc >= 3.6f) ? 7 : ((ema_acc >= 2.6f) ? 5 : ((ema_acc >= 1.9f) ? 4 : 3));
            int n_draft = (rem_gen < opt_draft) ? rem_gen : opt_draft;
            if (n_draft < 1) break;

            // FUSED single-flush: inject previous step's committed taps + draft next 7 tokens!
            uint64_t dns = 0;
            if (has_pending_inj) {
                ink_dspark_enqueue_inject(e, s, pend_inj_pos, pend_inj_n);
                has_pending_inj = false;
            }
            ink_dspark_enqueue_draft(e, s, next_tok, s->pos, n_draft);
            if (jko_gpu_flush_sync(e->gpu, &dns) != 0) break;
            ds_draft_ns += dns;

            uint32_t vtoks[8];
            vtoks[0] = next_tok;
            for (int k = 0; k < n_draft; k++) vtoks[1 + k] = e->d_ds_drafts[k * 4];
            uint32_t B_ver = (uint32_t)(1 + n_draft);
            uint32_t base_pos = s->pos;
            uint32_t old_conv = s->conv_slot;

            uint64_t gns = 0;
            if (ink_forward_chunk(e, s, vtoks, base_pos, B_ver, B_ver, true, false, &gns) != 0) break;
            gpu_ns_dec += gns + dns;

            // Verify & commit anchor + matched draft tokens (full DSpark speed even with JSON Schema PDA!)
            s->tok_hist[s->pos++] = next_tok;
            int n_match = 0;
            uint32_t bonus_tok = e->js_active ? ink_pda_select_slot(e, 0u, e->d_argmax_id[0]) : e->d_argmax_id[0];
            for (int k = 0; k < n_draft; k++) {
                uint32_t pred = (k == 0) ? bonus_tok
                    : (e->js_active ? ink_pda_select_slot(e, (uint32_t)k, e->d_argmax_id[k]) : e->d_argmax_id[k]);
                if (pred != vtoks[1 + k]) {
                    bonus_tok = pred;
                    break;
                }
                uint32_t dt = vtoks[1 + k];
                if (dt == eos_id || (im_end_id && dt == im_end_id)) {
                    stop_all = true;
                    break;
                }
                int dp = jko_tokenizer_decode(e->tok, dt, piece, sizeof(piece));
                if (dp < 0) dp = 0;
                piece[dp] = '\0';
                if (ink_check_stop_tail(e, tail_buf, &tail_len, piece, dp)) { stop_all = true; break; }
                if (e->js_active && dp > 0) {
                    jko_js_feed_shared(&e->js_pda, piece, (size_t)dp);
                    if (e->js_pda.done) stop_all = true;
                }
                generated++;
                s->tok_hist[s->pos++] = dt;
                n_match++;
                if (cb && !cb(piece, dt, cb_user)) { stop_all = true; break; }
                if (stop_all || generated >= max_tokens) { stop_all = true; break; }
                bonus_tok = e->js_active ? ink_pda_select_slot(e, (uint32_t)(k + 1), e->d_argmax_id[k + 1])
                                         : e->d_argmax_id[k + 1];
            }

            uint32_t n_comm = (uint32_t)(1 + n_match);
            s->conv_slot = (old_conv + n_comm) % INK_CONV_RING;
            spec_steps++;
            spec_acc += n_comm;
            ema_acc = 0.65f * ema_acc + 0.35f * (float)n_comm;

            pend_inj_pos    = base_pos;
            pend_inj_n      = n_comm;
            has_pending_inj = true;
            next_tok = bonus_tok;
        }
        if (has_pending_inj) {
            ink_dspark_enqueue_inject(e, s, pend_inj_pos, pend_inj_n);
            jko_gpu_flush_sync(e->gpu, NULL);
        }
    } else {
        while (generated < max_tokens && s->pos < e->max_ctx - 1) {
            if (next_tok == eos_id || (im_end_id && next_tok == im_end_id)) break;
            if (generated == 0) t_first_tok = jko_now_ns();

            int plen_piece = jko_tokenizer_decode(e->tok, next_tok, piece, sizeof(piece));
            if (plen_piece < 0) plen_piece = 0;
            piece[plen_piece] = '\0';

            bool hit_stop = ink_check_stop_tail(e, tail_buf, &tail_len, piece, plen_piece);
            if (hit_stop) break;
            if (e->js_active && plen_piece > 0) {
                jko_js_feed_shared(&e->js_pda, piece, (size_t)plen_piece);
                if (e->js_pda.done) hit_stop = true;
            }

            generated++;
            if (cb && !cb(piece, next_tok, cb_user)) break;
            if (hit_stop || generated >= max_tokens) break;

            s->tok_hist[s->pos] = next_tok;
            uint64_t gns = 0;
            if (ink_forward_chunk(e, s, &next_tok, s->pos, 1u, 1u, greedy, true, &gns) != 0) break;
            s->pos++;
            gpu_ns_dec += gns;

            if (greedy) {
                next_tok = e->d_argmax_id[0];
                if (e->js_active) next_tok = ink_pda_select_slot(e, 0u, next_tok);
            } else {
                jko_gpu_copy_d2h(e->gpu, e->h_logits, e->d_logits, (size_t)e->v_unpad * sizeof(float));
                uint32_t n_rec = (s->pos > 64) ? 64 : s->pos;
                next_tok = jko_sample_logits(e->h_logits, e->v_unpad, s->tok_hist + s->pos - n_rec, n_rec, &e->sp, &e->rng_state);
                if (e->js_active) next_tok = ink_pda_select_slot(e, 0u, next_tok);
            }
        }
    }

    uint64_t t_dec1 = jko_now_ns();
    double decode_s = (generated > 1) ? (double)(t_dec1 - t_first_tok) / 1e9 : (double)(t_dec1 - t_dec0) / 1e9;
    double ttft_ms  = (t_first_tok ? (double)(t_first_tok - t_req0) : (double)(t_pre1 - t_req0)) / 1e6;

    jko_gen_stats_t st;
    ink_fill_stats(e, &st, n_ptoks, generated, s->pos, cached, prefill_ms, ttft_ms, decode_s,
                   gpu_ns_dec, spec_steps, spec_acc, ds_draft_ns, (e->ds_active && greedy));
    st.context_exhausted = s->pos >= e->max_ctx - ((e->ds_active && greedy) ? 10u : 1u);
    if (out_stats) *out_stats = st;
    ret_val = generated;

unlock_cleanup:
    if (stateless) ink_reset_session_locked(e, s);
    jko_req_scope_leave(&req_scope, jko_js_reset_shared, &e->js_schema,
                        &e->js_active, &e->js_pda, &e->sp, NULL,
                        &e->rng_state, NULL, NULL, NULL);
    pthread_mutex_unlock(&e->mu);
    if (e->cb_started) jko_cb_gate_sync_exit(&e->cb_gate);
    free(ptoks);
    free(req_schema);
    return ret_val;
}

__attribute__((noinline))
static int ink_encode_prompt_alloc(const jko_ink_t *e, const char *prompt, bool use_chat_template,
                                   bool enable_thinking, uint32_t **out_toks) {
    int max_p = (e->max_ctx > 1) ? (int)(e->max_ctx - 1) : 1;
    uint32_t *pt = malloc((size_t)e->max_ctx * sizeof(uint32_t));
    if (!pt) return -1;
    int n = use_chat_template
        ? jko_tokenizer_encode_chat_prompt(e->tok, true, enable_thinking, prompt, pt, max_p)
        : jko_tokenizer_encode(e->tok, prompt, pt, max_p);
    if (n <= 0) { free(pt); return -1; }
    *out_toks = pt;
    return n;
}

int jko_ink_generate_session(
    jko_engine_t *eng, const char *session_id, const char *prompt,
    int max_tokens, bool use_chat_template, bool enable_thinking,
    jko_token_cb_t cb, void *cb_user, jko_gen_stats_t *out_stats) {

    jko_ink_t *e = (jko_ink_t *)eng;
    if (!e || !prompt || max_tokens <= 0) return -1;
    uint32_t *ptoks = NULL;
    int n_ptoks = ink_encode_prompt_alloc(e, prompt, use_chat_template, enable_thinking, &ptoks);
    if (n_ptoks <= 0) return -1;
    int rc = jko_ink_generate_tokens_ex(eng, session_id, ptoks, n_ptoks, max_tokens, NULL, cb, cb_user, out_stats);
    free(ptoks);
    return rc;
}

static bool ink_check_stop_tail(jko_ink_t *e, char *tail_buf, size_t *tail_len, const char *piece, int plen) {
    if (e->sp.n_stop <= 0 || plen <= 0) return false;
    if (*tail_len + (size_t)plen >= 128) {
        size_t keep = 64;
        memmove(tail_buf, tail_buf + *tail_len - keep, keep);
        *tail_len = keep;
    }
    memcpy(tail_buf + *tail_len, piece, (size_t)plen);
    *tail_len += (size_t)plen;
    tail_buf[*tail_len] = '\0';
    for (int si = 0; si < e->sp.n_stop; si++) {
        if (e->sp.stop[si][0] && strstr(tail_buf, e->sp.stop[si])) return true;
    }
    return false;
}

static __attribute__((noinline)) bool ink_emit_cb_tok(
    jko_ink_t *e, ink_cb_slot_t *sl, uint32_t tok, uint32_t eos_id, uint32_t im_end_id, char *piece) {
    if (tok == eos_id || (im_end_id && tok == im_end_id)) { sl->stopped = true; return false; }
    int pl = jko_tokenizer_decode(e->tok, tok, piece, 256);
    if (pl < 0) pl = 0;
    piece[pl] = '\0';
    if (ink_check_stop_tail(e, sl->tail_buf, &sl->tail_len, piece, pl)) { sl->stopped = true; return false; }
    sl->n_gen++;
    ink_cb_req_t *r = sl->req;
    if (r->cb && !r->cb(piece, tok, r->cb_user)) sl->stopped = true;
    if (sl->n_gen >= r->max_tokens) sl->stopped = true;
    return true;
}

static __attribute__((noinline)) void ink_cb_commit_spec(
    jko_ink_t *e, ink_session_t *s, ink_cb_slot_t *sl,
    const uint32_t *vtoks, const uint32_t *am_ids, int n_draft,
    uint32_t base_pos, uint32_t old_conv, uint32_t tap_off,
    uint32_t eos_id, uint32_t im_end_id, char *piece) {
    s->tok_hist[s->pos++] = sl->next_tok;
    int n_match = 0;
    uint32_t bonus_tok = am_ids[0];
    for (int k = 0; k < n_draft; k++) {
        uint32_t pred = am_ids[k];
        if (pred != vtoks[1 + k]) { bonus_tok = pred; break; }
        uint32_t dt = vtoks[1 + k];
        if (!ink_emit_cb_tok(e, sl, dt, eos_id, im_end_id, piece)) break;
        s->tok_hist[s->pos++] = dt;
        n_match++;
        bonus_tok = am_ids[k + 1];
        if (sl->stopped) break;
    }
    uint32_t n_comm = (uint32_t)(1 + n_match);
    s->conv_slot = (old_conv + n_comm) % INK_CONV_RING;
    sl->spec_steps++;
    sl->spec_acc += n_comm;
    sl->ema_acc = 0.65f * sl->ema_acc + 0.35f * (float)n_comm;
    sl->pend_inj_pos    = base_pos;
    sl->pend_inj_n      = n_comm;
    sl->pend_tap_off    = tap_off;
    sl->has_pending_inj = true;
    sl->next_tok        = bonus_tok;
    if (!sl->stopped && sl->n_gen < sl->req->max_tokens) {
        (void)ink_emit_cb_tok(e, sl, bonus_tok, eos_id, im_end_id, piece);
    }
}

static void ink_cb_finish_slot(jko_ink_t *e, uint32_t sid, ink_cb_slot_t *sl, bool failed) {
    ink_cb_req_t *r = sl->req;
    ink_session_t *s = &e->sess[sid];
    uint64_t t_dec1 = jko_now_ns();
    double prefill_ms = (sl->t_pre1_ns > sl->t_pre0_ns) ? (double)(sl->t_pre1_ns - sl->t_pre0_ns) / 1e6 : 0.0;
    double decode_s   = (sl->n_gen > 1 && sl->t_first_tok_ns)
        ? (double)(t_dec1 - sl->t_first_tok_ns) / 1e9
        : ((t_dec1 > sl->t_dec0_ns) ? (double)(t_dec1 - sl->t_dec0_ns) / 1e9 : 0.0);
    double ttft_ms    = (sl->t_first_tok_ns ? (double)(sl->t_first_tok_ns - r->t_submit_ns)
                                            : (double)(sl->t_pre1_ns - r->t_submit_ns)) / 1e6;
    jko_gen_stats_t st;
    ink_fill_stats(e, &st, r->n_prompt, sl->n_gen, s->pos, sl->cached, prefill_ms, ttft_ms, decode_s,
                   sl->gpu_dec_ns, sl->spec_steps, sl->spec_acc, sl->ds_draft_ns, (sl->spec_steps > 0));
    st.context_exhausted = sl->context_exhausted;
    if (r->out_stats) *r->out_stats = st;
    s->last_used_ns = t_dec1;
    s->active = false;

    free(r->prompt_toks);
    r->prompt_toks = NULL;
    r->result = failed ? -1 : sl->n_gen;
    memset(sl, 0, sizeof(*sl));

    pthread_mutex_lock(&r->done_mu);
    r->done = true;
    pthread_cond_signal(&r->done_cv);
    pthread_mutex_unlock(&r->done_mu);
}

static uint32_t ink_cb_pick_slot(jko_ink_t *e, ink_cb_slot_t *slots, const char *sid_str) {
    if (sid_str && sid_str[0]) {
        for (uint32_t i = 0; i < e->max_sessions; i++) {
            if (!slots[i].in_use && e->sess[i].in_use && strcmp(e->sess[i].id, sid_str) == 0) return i;
        }
    }
    for (uint32_t i = 0; i < e->max_sessions; i++) {
        if (!slots[i].in_use && !e->sess[i].in_use) return i;
    }
    uint32_t pick = UINT32_MAX;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t i = 0; i < e->max_sessions; i++) {
        if (!slots[i].in_use && e->sess[i].last_used_ns < oldest) {
            oldest = e->sess[i].last_used_ns;
            pick = i;
        }
    }
    return pick;
}

static uint32_t ink_cb_sibling_lcp(jko_ink_t *e, ink_cb_slot_t *slots, uint32_t sid, const uint32_t *ptoks, uint32_t n_ptoks) {
    uint32_t best = UINT32_MAX;
    for (uint32_t j = 0; j < e->max_sessions; j++) {
        if (j == sid || !slots[j].in_use || slots[j].decoding || !slots[j].req || !slots[j].req->prompt_toks) continue;
        const uint32_t *o = slots[j].req->prompt_toks;
        uint32_t on = (uint32_t)slots[j].req->n_prompt;
        uint32_t lim = (n_ptoks < on) ? n_ptoks : on;
        uint32_t m = 0;
        while (m < lim && ptoks[m] == o[m]) m++;
        if (m >= 256u && m < best) best = m;
    }
    return (best == UINT32_MAX) ? 0u : best;
}

static bool ink_cb_siblings_need_ckpt(jko_ink_t *e, ink_cb_slot_t *slots, uint32_t sid) {
    if (e->ckpt.pos < 256u) return false;
    for (uint32_t j = 0; j < e->max_sessions; j++) {
        if (j == sid || !slots[j].in_use || slots[j].decoding || slots[j].pre_init) continue;
        ink_cb_req_t *rj = slots[j].req;
        if (!rj || !rj->prompt_toks || (uint32_t)rj->n_prompt <= e->ckpt.pos) continue;
        if (memcmp(e->ckpt.tok_hist, rj->prompt_toks, (size_t)e->ckpt.pos * sizeof(uint32_t)) == 0) return true;
    }
    return false;
}

static void ink_cb_init_prefill_slot(jko_ink_t *e, ink_cb_slot_t *slots, uint32_t sid, ink_cb_slot_t *sl) {
    ink_session_t *s = &e->sess[sid];
    ink_cb_req_t *r = sl->req;
    uint32_t *ptoks = r->prompt_toks;
    int n_ptoks = r->n_prompt;

    uint32_t common = 0;
    while (common < s->pos && common < (uint32_t)n_ptoks && s->tok_hist[common] == ptoks[common]) common++;
    uint32_t cached = 0;
    if (common == s->pos && common > 0 && common < (uint32_t)n_ptoks) {
        cached = common;
    } else {
        uint32_t c_match = 0;
        while (c_match < e->ckpt.pos && c_match < (uint32_t)n_ptoks && e->ckpt.tok_hist[c_match] == ptoks[c_match]) c_match++;
        if (c_match == e->ckpt.pos && e->ckpt.pos >= 256u && e->ckpt.pos < (uint32_t)n_ptoks) {
            ink_ckpt_copy_state_locked(e, s, &e->ckpt);
            cached = e->ckpt.pos;
        } else {
            ink_reset_session_locked(e, s);
            cached = 0;
        }
    }
    uint32_t ckpt_target = 0;
    if (n_ptoks >= 512 && !ink_cb_siblings_need_ckpt(e, slots, sid)) {
        uint32_t sib_lcp = ink_cb_sibling_lcp(e, slots, sid, ptoks, (uint32_t)n_ptoks);
        uint32_t cand = 0;
        if (sib_lcp >= 256u) {
            uint32_t max_lim = ((uint32_t)n_ptoks > 1u) ? ((uint32_t)n_ptoks - 1u) : 0u;
            uint32_t eff = (sib_lcp <= max_lim) ? sib_lcp : max_lim;
            cand = eff & ~(INK_PAGE_SIZE - 1u);
        } else {
            cand = ((uint32_t)n_ptoks - 64u) & ~(INK_PAGE_SIZE - 1u);
        }
        if (cand >= 256u && cand > cached) {
            bool ckpt_matches_this = (e->ckpt.pos > 0 && e->ckpt.pos <= (uint32_t)n_ptoks &&
                                      memcmp(e->ckpt.tok_hist, ptoks, (size_t)e->ckpt.pos * sizeof(uint32_t)) == 0);
            if (!ckpt_matches_this || cand > e->ckpt.pos) ckpt_target = cand;
        }
    }
    sl->cached      = cached;
    sl->cur_pos     = cached;
    sl->remain      = (uint32_t)n_ptoks - cached;
    sl->ckpt_target = ckpt_target;
    sl->t_pre0_ns   = jko_now_ns();
    sl->pre_init    = true;
    s->active       = true;
}

static void *ink_cbatch_worker(void *arg) {
    jko_ink_t *e = (jko_ink_t *)arg;
    ink_cb_slot_t slots[INK_MAX_SESS];
    memset(slots, 0, sizeof(slots));
    const uint32_t eos_id    = jko_tok_eos(e->tok);
    const uint32_t im_end_id = jko_tok_im_end(e->tok);
    char piece[256];

    for (;;) {
        // 1. Wait for work under cb_gate.mu (strict lock order: e->mu -> cb_gate.mu)
        pthread_mutex_lock(&e->cb_gate.mu);
        for (;;) {
            uint32_t n_act = 0;
            for (uint32_t i = 0; i < e->max_sessions; i++) if (slots[i].in_use) n_act++;
            jko_cb_gate_set_active_locked(&e->cb_gate, n_act);
            if (e->cb_gate.stop && n_act == 0 && !e->cb_head) {
                pthread_mutex_unlock(&e->cb_gate.mu);
                return NULL;
            }
            if (n_act > 0 || (e->cb_head && e->cb_gate.sync_waiters == 0)) break;
            pthread_cond_wait(&e->cb_gate.cv, &e->cb_gate.mu);
        }
        pthread_mutex_unlock(&e->cb_gate.mu);

        // Acquire e->mu BEFORE touching e->sess[] metadata, then briefly lock cb_gate.mu to admit queued requests
        pthread_mutex_lock(&e->mu);
        pthread_mutex_lock(&e->cb_gate.mu);
        if (e->cb_gate.sync_waiters == 0) {
            ink_cb_req_t **pp = &e->cb_head;
            while (*pp) {
                ink_cb_req_t *r = *pp;
                bool sid_busy = false;
                if (r->session_id[0]) {
                    for (uint32_t i = 0; i < e->max_sessions; i++) {
                        if (slots[i].in_use && strcmp(e->sess[i].id, r->session_id) == 0) { sid_busy = true; break; }
                    }
                }
                if (sid_busy) { pp = &r->next; continue; }
                uint32_t sid = ink_cb_pick_slot(e, slots, r->session_id);
                if (sid == UINT32_MAX) break;
                *pp = r->next;
                if (!*pp) {
                    // Recompute cb_tail
                    ink_cb_req_t *t = e->cb_head;
                    while (t && t->next) t = t->next;
                    e->cb_tail = t;
                }
                r->next = NULL;

                ink_session_t *s = &e->sess[sid];
                if (r->session_id[0]) {
                    if (!s->in_use || strcmp(s->id, r->session_id) != 0) {
                        s->in_use = true;
                        snprintf(s->id, sizeof(s->id), "%s", r->session_id);
                    }
                } else {
                    s->in_use = true;
                    snprintf(s->id, sizeof(s->id), "auto_%u", sid);
                }
                memset(&slots[sid], 0, sizeof(slots[sid]));
                slots[sid].in_use  = true;
                slots[sid].req     = r;
                slots[sid].ema_acc = 4.5f;
            }
        }
        uint32_t n_act_after = 0;
        for (uint32_t i = 0; i < e->max_sessions; i++) if (slots[i].in_use) n_act_after++;
        jko_cb_gate_set_active_locked(&e->cb_gate, n_act_after);
        pthread_mutex_unlock(&e->cb_gate.mu);
        if (n_act_after == 0) {
            pthread_mutex_unlock(&e->mu);
            continue;
        }

        jko_cb_step_guard_t cb_guard;
        jko_cb_step_guard_enter(&cb_guard, &e->js_active, NULL);
        // Batched worker strictly serves greedy requests (stochastic requests route to synchronous generate)
        bool greedy = true;

        // 2. Priority Prefill: pick ONE prefilling slot (preferring one already started so its CoW checkpoint finishes FIRST!)
        int pre_sid = -1;
        for (uint32_t i = 0; i < e->max_sessions; i++) {
            if (slots[i].in_use && !slots[i].decoding && slots[i].pre_init) { pre_sid = (int)i; break; }
        }
        if (pre_sid < 0) {
            for (uint32_t i = 0; i < e->max_sessions; i++) {
                if (slots[i].in_use && !slots[i].decoding) { pre_sid = (int)i; break; }
            }
        }
        if (pre_sid >= 0) {
            uint32_t sid = (uint32_t)pre_sid;
            ink_cb_slot_t *sl = &slots[sid];
            ink_session_t *s  = &e->sess[sid];
            ink_cb_req_t  *r  = sl->req;
            if (!sl->pre_init) ink_cb_init_prefill_slot(e, slots, sid, sl);
            // Dynamically tighten ckpt_target if sibling shared-prefix agents arrived mid-prefill!
            if (sl->cur_pos < (uint32_t)r->n_prompt && !ink_cb_siblings_need_ckpt(e, slots, sid)) {
                uint32_t sib_lcp = ink_cb_sibling_lcp(e, slots, sid, r->prompt_toks, (uint32_t)r->n_prompt);
                if (sib_lcp >= 256u) {
                    uint32_t eff = (sib_lcp < (uint32_t)r->n_prompt) ? sib_lcp : ((uint32_t)r->n_prompt - 1u);
                    uint32_t cand = eff & ~(INK_PAGE_SIZE - 1u);
                    if (cand > sl->cur_pos && cand != sl->ckpt_target) sl->ckpt_target = cand;
                }
            }

            uint32_t chunk = (sl->remain > INK_MAX_CHUNK) ? INK_MAX_CHUNK : sl->remain;
            bool save_ckpt_here = false;
            if (sl->ckpt_target > sl->cur_pos && sl->cur_pos + chunk >= sl->ckpt_target) {
                chunk = sl->ckpt_target - sl->cur_pos;
                save_ckpt_here = true;
            }
            bool is_last = (sl->remain == chunk);
            uint32_t chunk_end = sl->cur_pos + chunk;
            bool need_ds = e->ds_active && (
                chunk_end + 1025u >= (uint32_t)r->n_prompt ||
                (sl->ckpt_target > 0 && chunk_end + 1025u >= sl->ckpt_target && sl->cur_pos < sl->ckpt_target));
            uint64_t gns = 0;
            // Flush any pending DSpark tap injections from active decoding slots before prefill overwrites d_tap[0..3]
            if (e->ds_active) {
                bool flushed_inj = false;
                for (uint32_t i = 0; i < e->max_sessions; i++) {
                    if (slots[i].in_use && slots[i].has_pending_inj) {
                        ink_dspark_enqueue_inject_off(e, &e->sess[i], slots[i].pend_inj_pos, slots[i].pend_inj_n, slots[i].pend_tap_off);
                        slots[i].has_pending_inj = false;
                        flushed_inj = true;
                    }
                }
                if (flushed_inj) jko_gpu_flush_sync(e->gpu, NULL);
            }
            e->cb_active = false;
            e->cb_k      = 0u;
            int rc = ink_forward_chunk(e, s, r->prompt_toks + sl->cur_pos, sl->cur_pos, chunk,
                                       is_last ? 1u : 0u, is_last && greedy, need_ds, &gns);
            if (rc != 0) {
                sl->stopped = true;
                ink_cb_finish_slot(e, sid, sl, true);
            } else {
                memcpy(s->tok_hist + sl->cur_pos, r->prompt_toks + sl->cur_pos, (size_t)chunk * sizeof(uint32_t));
                sl->cur_pos += chunk;
                s->pos       = sl->cur_pos;
                sl->remain  -= chunk;
                if (save_ckpt_here) {
                    ink_ckpt_copy_state_locked(e, &e->ckpt, s);
                    sl->ckpt_target = 0;
                }
                if (is_last) {
                    sl->t_pre1_ns = jko_now_ns();
                    sl->t_dec0_ns = sl->t_pre1_ns;
                    uint32_t nt = 0;
                    if (greedy) {
                        nt = e->d_argmax_id[0];
                    } else {
                        jko_gpu_copy_d2h(e->gpu, e->h_logits, e->d_logits, (size_t)e->v_unpad * sizeof(float));
                        uint32_t n_rec = (s->pos > 64) ? 64 : s->pos;
                        nt = jko_sample_logits(e->h_logits, e->v_unpad, s->tok_hist + s->pos - n_rec, n_rec, &e->sp, &e->rng_state);
                    }
                    sl->next_tok = nt;
                    if (nt == eos_id || (im_end_id && nt == im_end_id)) {
                        sl->stopped = true;
                        ink_cb_finish_slot(e, sid, sl, false);
                    } else {
                        sl->t_first_tok_ns = jko_now_ns();
                        int pl = jko_tokenizer_decode(e->tok, nt, piece, sizeof(piece));
                        if (pl < 0) pl = 0;
                        piece[pl] = '\0';
                        if (ink_check_stop_tail(e, sl->tail_buf, &sl->tail_len, piece, pl)) {
                            sl->stopped = true;
                            ink_cb_finish_slot(e, sid, sl, false);
                        } else {
                            sl->n_gen++;
                            bool keep_go = (!r->cb || r->cb(piece, nt, r->cb_user));
                            if (!keep_go || sl->n_gen >= r->max_tokens) {
                                sl->stopped = true;
                                ink_cb_finish_slot(e, sid, sl, false);
                            } else {
                                sl->decoding = true;
                            }
                        }
                    }
                }
            }
            jko_cb_step_guard_leave(&cb_guard, &e->js_active, NULL);
            pthread_mutex_unlock(&e->mu);
            continue;
        }

        // 3. Decode: gather all active decoding slots
        uint32_t dec_sids[INK_MAX_SESS];
        uint32_t n_dec = 0;
        for (uint32_t i = 0; i < e->max_sessions; i++) {
            if (slots[i].in_use && slots[i].decoding) {
                if (e->sess[i].pos + 10 >= e->max_ctx) {
                    slots[i].context_exhausted = true;
                    slots[i].stopped = true;
                    ink_cb_finish_slot(e, i, &slots[i], false);
                } else {
                    dec_sids[n_dec++] = i;
                }
            }
        }
        if (n_dec == 1 && e->ds_active && greedy) {
            // Single active session -> P4 Disambiguated Prompt-Lookup (skips DSpark on copy spans!) + 100%-GPU DSpark!
            uint32_t sid = dec_sids[0];
            ink_cb_slot_t *sl = &slots[sid];
            ink_session_t *s  = &e->sess[sid];
            ink_cb_req_t  *r  = sl->req;
            int rem_gen = r->max_tokens - sl->n_gen;
            int opt_draft = (sl->ema_acc >= 3.6f) ? 7 : ((sl->ema_acc >= 2.6f) ? 5 : ((sl->ema_acc >= 1.9f) ? 4 : 3));
            int n_draft = (rem_gen < opt_draft) ? rem_gen : opt_draft;
            if (n_draft < 1) {
                ink_cb_finish_slot(e, sid, sl, false);
            } else {
                uint32_t vtoks[8];
                vtoks[0] = sl->next_tok;
                uint64_t dns = 0;
                bool used_plu = false;
                bool ok_draft = true;
                int max_plu = (rem_gen < 7) ? rem_gen : 7;
                if (getenv("JKO_PLU_OFF") == NULL) {
                    if (sl->plu_cooldown > 0) {
                        sl->plu_cooldown--;
                    } else if (max_plu >= 4 && s->pos >= 6u) {
                        int np = jko_prompt_lookup_suf(s->tok_hist, s->pos, NULL, (int)sl->next_tok, eos_id, im_end_id, vtoks + 1, max_plu, 6);
                        if (np >= 4) {
                            used_plu = true;
                            n_draft = np;
                            if (sl->has_pending_inj) {
                                ink_dspark_enqueue_inject_off(e, s, sl->pend_inj_pos, sl->pend_inj_n, sl->pend_tap_off);
                                sl->has_pending_inj = false;
                            }
                        }
                    }
                }
                if (!used_plu) {
                    if (sl->has_pending_inj) {
                        ink_dspark_enqueue_inject_off(e, s, sl->pend_inj_pos, sl->pend_inj_n, sl->pend_tap_off);
                        sl->has_pending_inj = false;
                    }
                    ink_dspark_enqueue_draft(e, s, sl->next_tok, s->pos, n_draft);
                    if (jko_gpu_flush_sync(e->gpu, &dns) != 0) {
                        ok_draft = false;
                    } else {
                        sl->ds_draft_ns += dns;
                        for (int k = 0; k < n_draft; k++) vtoks[1 + k] = e->d_ds_drafts[k * 4];
                        if (getenv("JKO_PLU_OFF") == NULL && sl->plu_cooldown == 0 && n_draft < max_plu && n_draft >= 3) {
                            int ext = jko_prompt_lookup_suf(s->tok_hist, s->pos, vtoks, 1 + n_draft, eos_id, im_end_id, vtoks + 1 + n_draft, max_plu - n_draft, 6);
                            if (ext >= 2) { n_draft += ext; used_plu = true; }
                        }
                    }
                }
                if (!ok_draft) {
                    ink_cb_finish_slot(e, sid, sl, true);
                } else {
                    uint32_t B_ver = (uint32_t)(1 + n_draft);
                    uint32_t base_pos = s->pos;
                    uint32_t old_conv = s->conv_slot;
                    uint64_t gns = 0;
                    e->cb_active = false;
                    if (ink_forward_chunk(e, s, vtoks, base_pos, B_ver, B_ver, true, false, &gns) != 0) {
                        ink_cb_finish_slot(e, sid, sl, true);
                    } else {
                        sl->gpu_dec_ns += gns + dns;
                        int prev_gen = sl->n_gen;
                        ink_cb_commit_spec(e, s, sl, vtoks, e->d_argmax_id, n_draft, base_pos, old_conv, 0u, eos_id, im_end_id, piece);
                        if (used_plu && (sl->n_gen - prev_gen) < 3) sl->plu_cooldown = 2;
                        if (sl->stopped) {
                            if (sl->has_pending_inj) {
                                ink_dspark_enqueue_inject_off(e, s, sl->pend_inj_pos, sl->pend_inj_n, sl->pend_tap_off);
                                jko_gpu_flush_sync(e->gpu, NULL);
                                sl->has_pending_inj = false;
                            }
                            ink_cb_finish_slot(e, sid, sl, false);
                        }
                    }
                }
            }
        } else if (n_dec >= 2 && n_dec <= 4 && e->ds_active && greedy) {
            // Wave 7C + E6: Batched Multi-Session DSpark Speculative Decode (n_dec x 4 toks in ONE GQA-3 pass!)
            const int n_draft = 3;
            const uint32_t K  = (uint32_t)(1 + n_draft);
            bool ok_pages = true;
            for (uint32_t i = 0; i < n_dec; i++) {
                ink_session_t *s = &e->sess[dec_sids[i]];
                if (!ink_ensure_pages(e, s, s->pos + K)) { ok_pages = false; break; }
            }
            if (!ok_pages) {
                for (uint32_t i = 0; i < n_dec; i++) ink_cb_finish_slot(e, dec_sids[i], &slots[dec_sids[i]], true);
            } else {
                // 1. Chain pending DSpark inject + ONE batched multi-session DSpark draft pass (4x less DRAM!)
                ink_session_t *ds_ss[4];
                uint32_t ds_at[4], ds_ap[4];
                for (uint32_t i = 0; i < n_dec; i++) {
                    uint32_t sid = dec_sids[i];
                    ink_session_t *s = &e->sess[sid];
                    ink_cb_slot_t *sl = &slots[sid];
                    if (sl->has_pending_inj) {
                        ink_dspark_enqueue_inject_off(e, s, sl->pend_inj_pos, sl->pend_inj_n, sl->pend_tap_off);
                        sl->has_pending_inj = false;
                    }
                    ds_ss[i] = s;
                    ds_at[i] = sl->next_tok;
                    ds_ap[i] = s->pos;
                }
                ink_dspark_enqueue_draft_batch(e, ds_ss, ds_at, ds_ap, n_dec, n_draft);
                uint64_t dns = 0;
                if (jko_gpu_flush_sync(e->gpu, &dns) != 0) {
                    for (uint32_t i = 0; i < n_dec; i++) ink_cb_finish_slot(e, dec_sids[i], &slots[dec_sids[i]], true);
                } else {
                    uint32_t vtoks[24];
                    uint32_t base_pos[4], old_conv[4];
                    for (uint32_t i = 0; i < n_dec; i++) {
                        uint32_t sid = dec_sids[i];
                        ink_session_t *s  = &e->sess[sid];
                        ink_cb_slot_t *sl = &slots[sid];
                        base_pos[i] = s->pos;
                        old_conv[i] = s->conv_slot;
                        vtoks[i * K + 0] = sl->next_tok;
                        for (int k = 0; k < n_draft; k++) vtoks[i * K + 1 + k] = e->d_ds_drafts[k * 4 + i];
                        for (uint32_t k = 0; k < K; k++) {
                            uint32_t gb = i * K + k;
                            e->d_cb_meta[gb].conv_vram  = (uint64_t)(uintptr_t)s->conv_vram;
                            e->d_cb_meta[gb].swa_k      = (uint64_t)(uintptr_t)s->swa_k;
                            e->d_cb_meta[gb].swa_v      = (uint64_t)(uintptr_t)s->swa_v;
                            e->d_cb_meta[gb].page_table = (uint64_t)(uintptr_t)s->page_table;
                            e->d_cb_meta[gb].pos        = (uint64_t)(s->pos + k);
                            e->d_cb_meta[gb].conv_slot  = (uint64_t)s->conv_slot;
                        }
                    }
                    uint64_t gns = 0;
                    uint32_t B_tot = n_dec * K;
                    e->cb_active = true;
                    e->cb_k      = K;
                    int rc = ink_forward_chunk(e, NULL, vtoks, 0u, B_tot, B_tot, true, false, &gns);
                    e->cb_active = false;
                    e->cb_k      = 0u;
                    if (rc != 0) {
                        for (uint32_t i = 0; i < n_dec; i++) ink_cb_finish_slot(e, dec_sids[i], &slots[dec_sids[i]], true);
                    } else {
                        // 2. Verify & commit all n_dec sessions, then batch-inject DSpark taps from d_tap[0..3]!
                        bool any_inj = false;
                        for (uint32_t i = 0; i < n_dec; i++) {
                            uint32_t sid = dec_sids[i];
                            ink_session_t *s  = &e->sess[sid];
                            ink_cb_slot_t *sl = &slots[sid];
                            sl->gpu_dec_ns  += (gns + dns) / n_dec;
                            sl->ds_draft_ns += dns / n_dec;
                            ink_cb_commit_spec(e, s, sl, vtoks + i * K, e->d_argmax_id + i * K, n_draft, base_pos[i], old_conv[i], i * K, eos_id, im_end_id, piece);
                            if (sl->stopped && sl->has_pending_inj) {
                                ink_dspark_enqueue_inject_off(e, s, sl->pend_inj_pos, sl->pend_inj_n, sl->pend_tap_off);
                                sl->has_pending_inj = false;
                                any_inj = true;
                            }
                        }
                        if (any_inj) jko_gpu_flush_sync(e->gpu, NULL);
                        for (uint32_t i = 0; i < n_dec; i++) {
                            uint32_t sid = dec_sids[i];
                            if (slots[sid].stopped) ink_cb_finish_slot(e, sid, &slots[sid], false);
                        }
                    }
                }
            }
        } else if (n_dec >= 1) {
            // Multi-session Continuous-Batched Decode (B = n_dec in ONE single forward pass!)
            uint32_t toks[INK_MAX_SESS];
            bool ok_pages = true;
            for (uint32_t i = 0; i < n_dec; i++) {
                uint32_t sid = dec_sids[i];
                ink_session_t *s = &e->sess[sid];
                ink_cb_slot_t *sl = &slots[sid];
                if (!ink_ensure_pages(e, s, s->pos + 1)) { ok_pages = false; break; }
                toks[i] = sl->next_tok;
                e->d_cb_meta[i].conv_vram  = (uint64_t)(uintptr_t)s->conv_vram;
                e->d_cb_meta[i].swa_k      = (uint64_t)(uintptr_t)s->swa_k;
                e->d_cb_meta[i].swa_v      = (uint64_t)(uintptr_t)s->swa_v;
                e->d_cb_meta[i].page_table = (uint64_t)(uintptr_t)s->page_table;
                e->d_cb_meta[i].pos        = (uint64_t)s->pos;
                e->d_cb_meta[i].conv_slot  = (uint64_t)s->conv_slot;
                s->tok_hist[s->pos]        = sl->next_tok;
            }
            if (!ok_pages) {
                for (uint32_t i = 0; i < n_dec; i++) ink_cb_finish_slot(e, dec_sids[i], &slots[dec_sids[i]], true);
            } else {
                uint64_t gns = 0;
                e->cb_active = true;
                int rc = ink_forward_chunk(e, NULL, toks, 0u, n_dec, n_dec, greedy, false, &gns);
                e->cb_active = false;
                if (rc != 0) {
                    for (uint32_t i = 0; i < n_dec; i++) ink_cb_finish_slot(e, dec_sids[i], &slots[dec_sids[i]], true);
                } else {
                    for (uint32_t i = 0; i < n_dec; i++) {
                        uint32_t sid = dec_sids[i];
                        ink_session_t *s  = &e->sess[sid];
                        ink_cb_slot_t *sl = &slots[sid];
                        s->pos++;
                        s->conv_slot = (s->conv_slot + 1u) % INK_CONV_RING;
                        sl->gpu_dec_ns += gns / n_dec;

                        uint32_t nt = 0;
                        if (greedy) {
                            nt = e->d_argmax_id[i];
                        } else {
                            jko_gpu_copy_d2h(e->gpu, e->h_logits, e->d_logits + (size_t)i * e->v_pad, (size_t)e->v_unpad * sizeof(float));
                            uint32_t n_rec = (s->pos > 64) ? 64 : s->pos;
                            nt = jko_sample_logits(e->h_logits, e->v_unpad, s->tok_hist + s->pos - n_rec, n_rec, &e->sp, &e->rng_state);
                        }
                        sl->next_tok = nt;
                        (void)ink_emit_cb_tok(e, sl, nt, eos_id, im_end_id, piece);
                        if (sl->stopped) ink_cb_finish_slot(e, sid, sl, false);
                    }
                }
            }
        }
        jko_cb_step_guard_leave(&cb_guard, &e->js_active, NULL);
        pthread_mutex_unlock(&e->mu);
    }
    return NULL;
}

int jko_ink_submit_tokens_ex(
    jko_engine_t *eng, const char *session_id, const uint32_t *in_ptoks, int n_ptoks,
    int max_tokens, const jko_req_opts_t *opts,
    jko_token_cb_t cb, void *cb_user, jko_gen_stats_t *out_stats) {

    jko_ink_t *e = (jko_ink_t *)eng;
    if (!e || !in_ptoks || n_ptoks <= 0 || max_tokens <= 0) return -1;

    const bool has_schema = (opts && opts->json_schema && opts->json_schema[0]);
    const bool has_vis    = (opts && opts->vis_embeds && opts->vis_n_tokens > 0);
    const bool stateless  = (opts && opts->stateless);
    bool is_stoch = false;
    if (opts && opts->sample_params) {
        is_stoch = (opts->sample_params->temperature > 0.0f || opts->sample_params->repeat_penalty > 1.001f);
    } else {
        pthread_mutex_lock(&e->mu);
        is_stoch = (e->sp.temperature > 0.0f || e->sp.repeat_penalty > 1.001f);
        pthread_mutex_unlock(&e->mu);
    }
    if (!e->cb_started || e->max_sessions <= 1 || has_schema || has_vis || is_stoch || stateless) {
        return jko_ink_generate_tokens_ex(eng, session_id, in_ptoks, n_ptoks, max_tokens, opts, cb, cb_user, out_stats);
    }

    int max_p = (e->max_ctx > 1) ? (int)(e->max_ctx - 1) : 1;
    if (n_ptoks > max_p) n_ptoks = max_p;

    uint64_t t_sub0 = jko_now_ns();
    uint32_t *ptoks = malloc((size_t)n_ptoks * sizeof(uint32_t));
    if (!ptoks) return -1;
    memcpy(ptoks, in_ptoks, (size_t)n_ptoks * sizeof(uint32_t));

    ink_cb_req_t req;
    memset(&req, 0, sizeof(req));
    if (session_id && session_id[0]) snprintf(req.session_id, sizeof(req.session_id), "%s", session_id);
    req.prompt_toks = ptoks;
    req.n_prompt    = n_ptoks;
    req.max_tokens  = max_tokens;
    req.cb          = cb;
    req.cb_user     = cb_user;
    req.out_stats   = out_stats;
    req.t_submit_ns = t_sub0;
    pthread_mutex_init(&req.done_mu, NULL);
    pthread_cond_init(&req.done_cv, NULL);

    pthread_mutex_lock(&e->cb_gate.mu);
    if (e->cb_tail) e->cb_tail->next = &req;
    else            e->cb_head = &req;
    e->cb_tail = &req;
    pthread_cond_signal(&e->cb_gate.cv);
    pthread_mutex_unlock(&e->cb_gate.mu);

    pthread_mutex_lock(&req.done_mu);
    while (!req.done) pthread_cond_wait(&req.done_cv, &req.done_mu);
    pthread_mutex_unlock(&req.done_mu);
    pthread_mutex_destroy(&req.done_mu);
    pthread_cond_destroy(&req.done_cv);
    return req.result;
}

int jko_ink_submit_request(
    jko_engine_t *eng, const char *session_id, const char *prompt,
    int max_tokens, bool use_chat_template, bool enable_thinking,
    jko_token_cb_t cb, void *cb_user, jko_gen_stats_t *out_stats) {

    jko_ink_t *e = (jko_ink_t *)eng;
    if (!e || !prompt || max_tokens <= 0) return -1;
    uint32_t *ptoks = NULL;
    int n_ptoks = ink_encode_prompt_alloc(e, prompt, use_chat_template, enable_thinking, &ptoks);
    if (n_ptoks <= 0) return -1;
    int rc = jko_ink_submit_tokens_ex(eng, session_id, ptoks, n_ptoks, max_tokens, NULL, cb, cb_user, out_stats);
    free(ptoks);
    return rc;
}
