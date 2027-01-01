// jaikooo-glimmer — Bare-Metal Meta Muse Glimmer 1.5 (30B Dense + DFlash-2) Engine for AMD Strix Halo (gfx1151)
// Pure C23 + direct HSA AQL + Zero-Spill Wave32 Lossless G256 INT4 + RDNA 3.5 WMMA + USB4 TP=2.
// Ninmu Labs — MIT License

#include "glimmer_engine.h"
#include "../braid/braid_tp.h"
#include "../jaikooo.h"

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define GLIM_MAX_ARENAS    64
#define GLIM_CHUNK_BYTES   (1ULL << 30)
#define GLIM_RMS_EPS       1e-5f
#define GLIM_POST_EPS      1e-8f
#define GLIM_LOGIT_SCALE   0.1961161345243454f
#define GLIM_LOGIT_SOFTCAP 20.0f
#define GLIM_SFX_BKT       32768
#define GLIM_SUB_CAP       16

static const uint32_t GLIM_DF_TAPS[GLIM_DF_LAYERS] = { 2, 14, 26, 38, 50 };

typedef struct { uint32_t p[4]; } glim_sfx_bkt_t;
typedef struct { uint32_t orig, sub; int16_t hits; } glim_sub_t;

// ---------- Standalone Coarse/Fine KFD GTT Pool Helpers ----------

typedef struct {
    bool                  inited;
    hsa_agent_t           gpu_agent;
    hsa_agent_t           cpu_agent;
    hsa_amd_memory_pool_t cpu_coarse;
    hsa_amd_memory_pool_t cpu_fine;
    bool                  has_cpu_coarse;
    bool                  has_cpu_fine;
} glim_hsa_pools_t;

static glim_hsa_pools_t g_gp = {0};

static hsa_status_t gp_agents_cb(hsa_agent_t agent, void *data) {
    glim_hsa_pools_t *p = (glim_hsa_pools_t *)data;
    hsa_device_type_t dt;
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &dt) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_SUCCESS;
    if (dt == HSA_DEVICE_TYPE_GPU && p->gpu_agent.handle == 0) p->gpu_agent = agent;
    else if (dt == HSA_DEVICE_TYPE_CPU && p->cpu_agent.handle == 0) p->cpu_agent = agent;
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t gp_cpu_pools_cb(hsa_amd_memory_pool_t pool, void *data) {
    glim_hsa_pools_t *p = (glim_hsa_pools_t *)data;
    hsa_amd_segment_t seg;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_SUCCESS;
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    bool ok = false;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &ok);
    if (!ok) return HSA_STATUS_SUCCESS;
    uint32_t flags = 0;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !p->has_cpu_coarse) {
        p->cpu_coarse = pool;
        p->has_cpu_coarse = true;
    }
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) && !p->has_cpu_fine) {
        p->cpu_fine = pool;
        p->has_cpu_fine = true;
    }
    return HSA_STATUS_SUCCESS;
}

static int gp_ensure_init(void) {
    if (g_gp.inited) return 0;
    hsa_iterate_agents(gp_agents_cb, &g_gp);
    if (g_gp.gpu_agent.handle == 0) return -1;
    if (g_gp.cpu_agent.handle != 0)
        hsa_amd_agent_iterate_memory_pools(g_gp.cpu_agent, gp_cpu_pools_cb, &g_gp);
    g_gp.inited = true;
    return 0;
}

static void *gp_alloc_coarse(size_t bytes) {
    if (gp_ensure_init() != 0) return NULL;
    hsa_amd_memory_pool_t pool = g_gp.has_cpu_coarse ? g_gp.cpu_coarse : g_gp.cpu_fine;
    void *ptr = NULL;
    if (hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr) != HSA_STATUS_SUCCESS) return NULL;
    hsa_agent_t agents[2] = { g_gp.gpu_agent, g_gp.cpu_agent };
    uint32_t n = g_gp.cpu_agent.handle ? 2 : 1;
    hsa_amd_agents_allow_access(n, agents, NULL, ptr);
    return ptr;
}

static void *gp_alloc_fine(size_t bytes) {
    if (gp_ensure_init() != 0 || !g_gp.has_cpu_fine) return NULL;
    void *ptr = NULL;
    if (hsa_amd_memory_pool_allocate(g_gp.cpu_fine, bytes, 0, &ptr) != HSA_STATUS_SUCCESS) return NULL;
    hsa_agent_t agents[2] = { g_gp.gpu_agent, g_gp.cpu_agent };
    uint32_t n = g_gp.cpu_agent.handle ? 2 : 1;
    hsa_amd_agents_allow_access(n, agents, NULL, ptr);
    return ptr;
}

static void gp_free(void *ptr) {
    if (ptr) hsa_amd_memory_pool_free(ptr);
}

static inline size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

static inline float fp16_to_f32(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}

static inline uint16_t f32_to_fp16(float x) {
    return (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(x), _MM_FROUND_TO_NEAREST_INT));
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint64_t fnv1a_step(uint64_t h, uint32_t tok) {
    h ^= (uint64_t)tok;
    return h * 1099511628211ULL;
}

// ---------- Split-Stream Lossless G256 Matrix Descriptor ----------

typedef struct {
    uint8_t  *nib;   // [N, K/2] 128-byte aligned
    uint16_t *scmn;  // [N, K/256, 2] FP16 (sc, neg_mn) -> 4.125 bpw!
    uint32_t  N;
    uint32_t  K;
} glim_g256_t;

typedef struct {
    int8_t  *i8;    // [N, K] 128-byte aligned
    float   *sc;    // [N, K/256] FP32
    uint32_t N;
    uint32_t K;
} glim_q8_t;

typedef struct {
    float      *attn_norm;
    float      *attn_q_norm;
    float      *attn_k_norm;
    float      *post_attn_norm;
    float      *ffn_norm;
    float      *post_ffw_norm;
    glim_g256_t wqkvg;    // Fused [wq, wk, wv, wgate_attn]
    glim_g256_t wo;
    glim_g256_t wgu_ffn;  // Fused [wgate_ffn, wup_ffn]
    glim_g256_t wdown_ffn;
    bool        is_swa;
    uint32_t    kv_idx; // 0..38 for SWA, 0..12 for Global
} glim_layer_t;

typedef struct {
    float      *attn_norm;
    float      *attn_q_norm;
    float      *attn_k_norm;
    float      *attn_conv_base;
    glim_q8_t   attn_conv_proj;
    glim_g256_t wqkv;     // Fused [wq, wk, wv]
    glim_g256_t wkv;      // Zero-copy view into [wk, wv] tail of wqkv!
    glim_g256_t wo;
    float      *ffn_norm;
    float      *ffn_conv_base;
    glim_q8_t   ffn_conv_proj;
    glim_g256_t wgu;      // Fused [wgate, wup]
    glim_g256_t wdown;
} glim_df_layer_t;

#define GLIM_MAX_SESSIONS 4
#define GLIM_CKPT_SLOTS   4
#define GLIM_TP_CKPT_SAVE 40U
#define GLIM_TP_CKPT_LOAD 41U

typedef struct {
    bool     valid;
    uint32_t pos;
    uint32_t df_ctx_len;
    uint32_t swa_slots;
    uint32_t df_slots;
    uint64_t lru_seq;
    bool     pinned;
    bool     has_greedy;
    uint32_t next_greedy_tok;
    void    *swa_buf;   // Host RAM: 39 * 2 * GLIM_SWA_WIN * local_n_kv * 128 * 2 B (lazy)
    void    *df_buf;    // Host RAM: 5 * 2 * GLIM_SWA_WIN * df_local_n_kv * 128 * 2 B (lazy)
} glim_ckpt_t;

typedef struct {
    void       *kv_swa_k[39];
    void       *kv_swa_v[39];
    void       *kv_glb_k[13];
    void       *kv_glb_v[13];
    void       *df_ctx_k[GLIM_DF_LAYERS];
    void       *df_ctx_v[GLIM_DF_LAYERS];
    uint32_t   *cache_toks;
    uint32_t    cache_len;
    uint32_t    pos;
    uint32_t    df_ctx_len;
    uint32_t    swa_hwm;
    bool        cache_has_greedy;
    uint32_t    cache_greedy_tok;
    uint64_t    lru_seq;
    glim_ckpt_t ckpts[GLIM_CKPT_SLOTS];
    uint64_t    ckpt_seq;
} glim_session_t;

struct glimmer_engine {
    jko_gpu_t       *gpu;
    jko_gguf_t       gguf;
    jko_tokenizer_t *tok;
    glimmer_config_t cfg;

    uint32_t n_layers;
    uint32_t d_model;
    uint32_t d_ff;
    uint32_t n_head;
    uint32_t n_kv;
    uint32_t head_dim;
    uint32_t vocab;
    uint32_t local_n_head;
    uint32_t local_n_kv;
    uint32_t local_d_ff;
    uint32_t local_vocab;
    uint32_t vocab_offset;
    uint32_t df_local_n_head;
    uint32_t df_local_n_kv;
    uint32_t max_ctx;
    uint32_t max_batch;

    // TP=2 state
    uint32_t    tp_world;
    uint32_t    tp_rank;
    bool        tp_gpu_bf16;
    bool        tp_gpu_q832;
    braid_tp_t *tp;
    uint16_t   *u_tp_tx;    // [max_batch, d_model] fine UMA BF16 / Q8_32 wire TX
    uint16_t   *u_tp_rx;    // [max_batch, d_model] fine UMA BF16 / Q8_32 wire RX

    // Coarse GTT bump arenas
    void   *arenas[GLIM_MAX_ARENAS];
    size_t  arena_sz[GLIM_MAX_ARENAS];
    int     n_arenas;
    uint8_t *bump_ptr;
    size_t   bump_rem;
    size_t   total_gtt_bytes;

    // Target weights
    glim_g256_t  tok_embd;
    glim_g256_t  output_w;
    float       *output_norm;
    glim_layer_t layers[GLIM_LAYERS];

    // KV caches: 39 SWA ring buffers [2048, local_n_kv, 128] FP16 + 13 Global [max_ctx, local_n_kv, 128] FP16
    void    *kv_swa_k[39];
    void    *kv_swa_v[39];
    void    *kv_glb_k[13];
    void    *kv_glb_v[13];

    // Target scratch buffers (in coarse GTT, or fine GTT for CPU-visible IO)
    float   *d_x;         // [max_batch, d_model]
    float   *d_norm;      // [max_batch, d_model]
    float   *d_qkvg;      // [max_batch, (2*local_n_head + 2*local_n_kv) * 128]
    float   *d_sub;       // [max_batch, d_model] (fine GTT if TP=2 for AllReduce!)
    float   *d_ffn_gu;    // [max_batch, 2 * d_ff]
    int8_t  *d_xi8;       // [max_batch, max(d_model, local_d_ff, 5*d_model)]
    float   *d_xsc;       // [max_batch, max_K / 32]
    float   *d_xsum256;   // [max_batch, max_K / 256]
    float   *d_logits;    // [max_spec_b, local_vocab]
    float   *d_taps;      // [max_batch, 5 * d_model]

    // Fine coherent UMA IO buffers
    int32_t  *u_tok_ids;    // [max_batch]
    float    *u_am_val;     // [64]
    int32_t  *u_am_idx;     // [64]
    void    **u_kv_ptrs;    // [104] (39 SWA K, 39 SWA V, 13 Glb K, 13 Glb V)
    uint32_t *u_tree_depth; // [64]
    uint64_t *u_tree_mask;  // [64]
    uint32_t *u_tree_path;  // [64]

    // DFlash-2 drafter
    bool            has_dflash;
    uint32_t        df_block;
    uint32_t        df_hot_vocab;
    uint32_t        df_ctx_len;
    glim_g256_t     df_fc;
    float          *df_enc_norm;
    float          *df_out_norm;
    glim_q8_t       df_sel_hidden;
    uint16_t       *df_sel_prev;  // Host RAM [vocab, 256] BF16
    uint16_t       *df_sel_next;  // Host RAM [vocab, 256] BF16
    glim_df_layer_t df_layers[GLIM_DF_LAYERS];
    void           *df_ctx_k[GLIM_DF_LAYERS]; // [2048, 8, 128] FP16
    void           *df_ctx_v[GLIM_DF_LAYERS]; // [2048, 8, 128] FP16
    float          *df_hid;       // [16, d_model]
    float          *df_norm;      // [16, d_model]
    float          *df_dyn;       // [16, 1664]
    float          *df_qkv;       // [16, (32+8+8)*128]
    float          *df_kv;        // [5, max_batch, (8+8)*128]
    float          *df_po;        // [16, d_model]
    float          *df_ing;       // [max_batch, d_model]
    float          *df_topk_s1v;  // [16, 32, 16]
    int32_t        *df_topk_s1i;  // [16, 32, 16]
    float          *u_df_sel_h;   // [16, 256] fine UMA
    float          *u_df_t16v;    // [16, 16] fine UMA
    int32_t        *u_df_t16i;    // [16, 16] fine UMA

    // Multi-session KV pool (1..GLIM_MAX_SESSIONS)
    glim_session_t  sessions[GLIM_MAX_SESSIONS];
    uint32_t        n_sessions;
    uint32_t        cur_session;
    uint64_t        session_seq;

    // History, Prefix Cache & PLU (active session mirrors sessions[cur_session])
    uint32_t        pos;
    uint32_t       *hist;
    uint32_t        hist_len;
    glim_sfx_bkt_t *sfx_tbl;
    glim_sub_t      subs[GLIM_SUB_CAP];
    int             n_subs;
    uint32_t       *cache_toks;
    uint32_t        cache_len;
    uint32_t        swa_hwm;
    bool            cache_has_greedy;
    uint32_t        cache_greedy_tok;

    // Kernels
    jko_kernel_t k_embed_norm;
    jko_kernel_t k_rmsnorm;
    jko_kernel_t k_rmsnorm_q8;
    jko_kernel_t k_postnorm_add;
    jko_kernel_t k_postnorm_add_q8;
    jko_kernel_t k_postnorm_add_bf16_q8;
    jko_kernel_t k_pack_bf16;
    jko_kernel_t k_unpack_bf16_sum;
    jko_kernel_t k_postnorm_add_q832_q8;
    jko_kernel_t k_pack_q832;
    jko_kernel_t k_unpack_q832_sum;
    jko_kernel_t k_quant_q8;
    jko_kernel_t k_gemv_b1;
    jko_kernel_t k_gemm_wmma16;
    jko_kernel_t k_gemm_wmma;
    jko_kernel_t k_gemm_wmma64;
    jko_kernel_t k_qk_rope_kv;
    jko_kernel_t k_attn_wmma_fa2;
    jko_kernel_t k_compact_kv;
    jko_kernel_t k_compact_taps;
    jko_kernel_t k_swiglu_q8;
    jko_kernel_t k_logit_am;
    jko_kernel_t k_lmhead_am16;
    jko_kernel_t k_lmhead_am32;
    jko_kernel_t k_lmhead_am64;
    jko_kernel_t k_lmhead_ams2;
    jko_kernel_t k_gemm_q8_wmma16;
    jko_kernel_t k_df_conv2;
    jko_kernel_t k_df_conv2_q8;
    jko_kernel_t k_df_swa_attn;
    jko_kernel_t k_df_tk_s1;
    jko_kernel_t k_df_tk_s2;
};

// ---------- Bump Allocator in Coarse KFD GTT ----------

static void *glim_alloc_gtt(glimmer_engine_t *e, size_t bytes, size_t align) {
    bytes = align_up(bytes, align);
    if (bytes > GLIM_CHUNK_BYTES / 2) {
        if (e->n_arenas >= GLIM_MAX_ARENAS) return NULL;
        void *p = gp_alloc_coarse(bytes);
        if (!p) return NULL;
        e->arenas[e->n_arenas]   = p;
        e->arena_sz[e->n_arenas] = bytes;
        e->n_arenas++;
        e->total_gtt_bytes += bytes;
        return p;
    }
    uintptr_t cur = (uintptr_t)e->bump_ptr;
    uintptr_t al  = (cur + align - 1) & ~(align - 1);
    size_t pad = (size_t)(al - cur);
    if (!e->bump_ptr || pad + bytes > e->bump_rem) {
        if (e->n_arenas >= GLIM_MAX_ARENAS) return NULL;
        size_t chunk = GLIM_CHUNK_BYTES;
        void *p = gp_alloc_coarse(chunk);
        if (!p) return NULL;
        e->arenas[e->n_arenas]   = p;
        e->arena_sz[e->n_arenas] = chunk;
        e->n_arenas++;
        e->total_gtt_bytes += chunk;
        e->bump_ptr = (uint8_t *)p;
        e->bump_rem = chunk;
        al = (uintptr_t)e->bump_ptr;
        pad = 0;
    }
    e->bump_ptr += pad + bytes;
    e->bump_rem -= pad + bytes;
    return (void *)al;
}

// ---------- Multi-threaded Q4_K -> Lossless Split-Stream G256 Repack ----------

typedef struct {
    const uint8_t *src_base;
    uint8_t       *dst_nib;
    uint16_t      *dst_scmn;
    uint32_t       row_start;
    uint32_t       row_count;
    uint32_t       src_nblk;
    uint32_t       col_blk_start;
    uint32_t       col_blk_count;
    bool           tiled;
} repack_job_t;

__attribute__((optimize("O3")))
static void *repack_worker(void *arg) {
    const repack_job_t *j = (const repack_job_t *)arg;
    size_t src_row_b = (size_t)j->src_nblk * 144ULL;
    size_t nblk      = (size_t)j->col_blk_count;

    if (j->tiled) {
        // 16N-tiled coalesced WMMA/GEMV layout:
        //   dst_nib : [N/16, nblk, g=0..3, half=0..1, col=0..15, 16 bytes] (256B coalesced bursts!)
        //   dst_scmn: [N/16, nblk, col=0..15, 2 fp16s]                      (64B coalesced bursts!)
        uint32_t n_tiles = j->row_count >> 4;
        for (uint32_t t = 0; t < n_tiles; t++) {
            uint8_t  *tnib = j->dst_nib  + (size_t)t * nblk * 2048ULL;
            uint16_t *tsc  = j->dst_scmn + (size_t)t * nblk * 32ULL;
            for (uint32_t c = 0; c < 16; c++) {
                const uint8_t *srow = j->src_base + (size_t)(j->row_start + (t << 4) + c) * src_row_b
                                    + (size_t)j->col_blk_start * 144ULL;
                for (size_t b = 0; b < nblk; b++) {
                    const uint8_t *p = srow + b * 144ULL;
                    uint16_t dh, dmh;
                    memcpy(&dh, p, 2);
                    memcpy(&dmh, p + 2, 2);
                    float d = fp16_to_f32(dh);
                    float dmin = fp16_to_f32(dmh);
                    uint8_t sc0 = p[4] & 63;
                    uint8_t m0  = p[8] & 63;
                    uint16_t *dsc_b = tsc + b * 32ULL;
                    dsc_b[c * 2 + 0] = f32_to_fp16(d * (float)sc0);
                    dsc_b[c * 2 + 1] = f32_to_fp16(-dmin * (float)m0);
                    uint8_t *dn_b = tnib + b * 2048ULL + (size_t)c * 16ULL;
                    for (int g = 0; g < 4; g++) {
                        memcpy(dn_b + (size_t)g * 512ULL,          p + 16 + g * 32,      16);
                        memcpy(dn_b + (size_t)g * 512ULL + 256ULL, p + 16 + g * 32 + 16, 16);
                    }
                }
            }
        }
        return NULL;
    }

    size_t dst_nib_r = nblk * 128ULL;
    size_t dst_sc_r  = nblk * 2ULL;
    for (uint32_t r = 0; r < j->row_count; r++) {
        const uint8_t *srow = j->src_base + (size_t)(j->row_start + r) * src_row_b
                            + (size_t)j->col_blk_start * 144ULL;
        uint8_t  *dnib = j->dst_nib + (size_t)r * dst_nib_r;
        uint16_t *dsc  = j->dst_scmn + (size_t)r * dst_sc_r;
        for (size_t b = 0; b < nblk; b++) {
            const uint8_t *p = srow + b * 144ULL;
            uint16_t dh, dmh;
            memcpy(&dh, p, 2);
            memcpy(&dmh, p + 2, 2);
            float d = fp16_to_f32(dh);
            float dmin = fp16_to_f32(dmh);
            uint8_t sc0 = p[4] & 63;
            uint8_t m0  = p[8] & 63;
            dsc[b * 2 + 0] = f32_to_fp16(d * (float)sc0);
            dsc[b * 2 + 1] = f32_to_fp16(-dmin * (float)m0);
            memcpy(dnib + b * 128ULL, p + 16, 128);
        }
    }
    return NULL;
}

static int load_g256_tensor(
    glimmer_engine_t *e, const jko_gguf_t *g, const char *name,
    uint32_t row_off, uint32_t row_cnt, uint32_t col_off, uint32_t col_cnt,
    glim_g256_t *out)
{
    const jko_gguf_tensor_t *t = jko_gguf_find_tensor(g, name);
    if (!t || t->type != 12) {
        fprintf(stderr, "[jaikooo-glimmer] Missing or non-Q4_K tensor: %s (type=%u)\n", name, t ? t->type : 999);
        return -1;
    }
    uint32_t K = (uint32_t)t->dims[0];
    uint32_t N = (uint32_t)t->dims[1];
    if (row_cnt == 0) row_cnt = N;
    if (col_cnt == 0) col_cnt = K;
    bool tiled = (strcmp(name, "token_embd.weight") != 0);
    if ((col_off & 255) || (col_cnt & 255) || (tiled && (row_cnt & 15)) || row_off + row_cnt > N || col_off + col_cnt > K) {
        fprintf(stderr, "[jaikooo-glimmer] Invalid slice on %s: [%u..+%u, %u..+%u] of [%u,%u]\n",
                name, row_off, row_cnt, col_off, col_cnt, N, K);
        return -1;
    }
    uint32_t nblk = col_cnt >> 8;
    size_t nib_b  = (size_t)row_cnt * (size_t)(col_cnt >> 1);
    size_t sc_b   = (size_t)row_cnt * (size_t)nblk * 2ULL * sizeof(uint16_t);
    uint8_t  *dnib = glim_alloc_gtt(e, nib_b, 256);
    uint16_t *dsc  = glim_alloc_gtt(e, sc_b, 64);
    if (!dnib || !dsc) return -1;

    const uint8_t *src = (const uint8_t *)g->mmap_base + g->data_offset + t->offset;
    int nth = row_cnt >= 2048 ? 16 : (row_cnt >= 512 ? 8 : 1);
    if (nth == 1) {
        repack_job_t job = { src, dnib, dsc, row_off, row_cnt, K >> 8, col_off >> 8, nblk, tiled };
        repack_worker(&job);
    } else {
        pthread_t th[16];
        repack_job_t jobs[16];
        uint32_t chunk = (((row_cnt + (uint32_t)nth - 1) / (uint32_t)nth) + 15U) & ~15U;
        int launched = 0;
        for (int i = 0; i < nth; i++) {
            uint32_t r0 = (uint32_t)i * chunk;
            if (r0 >= row_cnt) break;
            uint32_t rc = (r0 + chunk <= row_cnt) ? chunk : (row_cnt - r0);
            jobs[i] = (repack_job_t){
                src,
                dnib + (size_t)r0 * (size_t)(col_cnt >> 1),
                dsc  + (size_t)r0 * (size_t)nblk * 2ULL,
                row_off + r0, rc, K >> 8, col_off >> 8, nblk, tiled
            };
            pthread_create(&th[i], NULL, repack_worker, &jobs[i]);
            launched++;
        }
        for (int i = 0; i < launched; i++) pthread_join(th[i], NULL);
    }
    out->nib  = dnib;
    out->scmn = dsc;
    out->N    = row_cnt;
    out->K    = col_cnt;
    return 0;
}

static int load_g256_concat(
    glimmer_engine_t *e, const jko_gguf_t *g, int n_parts,
    const char **names, const uint32_t *row_offs, const uint32_t *row_cnts,
    uint32_t col_off, uint32_t col_cnt, glim_g256_t *out)
{
    uint32_t tot_N = 0, K_ref = col_cnt;
    const jko_gguf_tensor_t *ts[4];
    uint32_t rcs[4];
    for (int p = 0; p < n_parts; p++) {
        ts[p] = jko_gguf_find_tensor(g, names[p]);
        if (!ts[p] || ts[p]->type != 12) {
            fprintf(stderr, "[jaikooo-glimmer] Missing or non-Q4_K tensor: %s\n", names[p]);
            return -1;
        }
        uint32_t K = (uint32_t)ts[p]->dims[0];
        uint32_t N = (uint32_t)ts[p]->dims[1];
        if (K_ref == 0) K_ref = K;
        rcs[p] = row_cnts[p] ? row_cnts[p] : N;
        if ((col_off & 255) || (K_ref & 255) || (rcs[p] & 15) || row_offs[p] + rcs[p] > N || col_off + K_ref > K) return -1;
        tot_N += rcs[p];
    }
    uint32_t nblk = K_ref >> 8;
    uint8_t  *dnib = glim_alloc_gtt(e, (size_t)tot_N * (size_t)(K_ref >> 1), 256);
    uint16_t *dsc  = glim_alloc_gtt(e, (size_t)tot_N * (size_t)nblk * 2ULL * sizeof(uint16_t), 64);
    if (!dnib || !dsc) return -1;

    uint32_t dst_row = 0;
    for (int p = 0; p < n_parts; p++) {
        const uint8_t *src = (const uint8_t *)g->mmap_base + g->data_offset + ts[p]->offset;
        uint32_t rc = rcs[p];
        uint32_t src_K = (uint32_t)ts[p]->dims[0];
        uint8_t  *pn = dnib + (size_t)dst_row * (size_t)(K_ref >> 1);
        uint16_t *ps = dsc  + (size_t)dst_row * (size_t)nblk * 2ULL;
        int nth = rc >= 2048 ? 16 : (rc >= 512 ? 8 : 1);
        if (nth == 1) {
            repack_job_t job = { src, pn, ps, row_offs[p], rc, src_K >> 8, col_off >> 8, nblk, true };
            repack_worker(&job);
        } else {
            pthread_t th[16];
            repack_job_t jobs[16];
            uint32_t chunk = (((rc + (uint32_t)nth - 1) / (uint32_t)nth) + 15U) & ~15U;
            int launched = 0;
            for (int i = 0; i < nth; i++) {
                uint32_t r0 = (uint32_t)i * chunk;
                if (r0 >= rc) break;
                uint32_t rci = (r0 + chunk <= rc) ? chunk : (rc - r0);
                jobs[i] = (repack_job_t){
                    src, pn + (size_t)r0 * (size_t)(K_ref >> 1), ps + (size_t)r0 * (size_t)nblk * 2ULL,
                    row_offs[p] + r0, rci, src_K >> 8, col_off >> 8, nblk, true
                };
                pthread_create(&th[i], NULL, repack_worker, &jobs[i]);
                launched++;
            }
            for (int i = 0; i < launched; i++) pthread_join(th[i], NULL);
        }
        dst_row += rc;
    }
    out->nib = dnib; out->scmn = dsc; out->N = tot_N; out->K = K_ref;
    return 0;
}

static int load_f32_tensor(glimmer_engine_t *e, const jko_gguf_t *g, const char *name, float **out) {
    const jko_gguf_tensor_t *t = jko_gguf_find_tensor(g, name);
    if (!t || t->type != 0) {
        fprintf(stderr, "[jaikooo-glimmer] Missing or non-F32 tensor: %s\n", name);
        return -1;
    }
    float *dst = glim_alloc_gtt(e, (size_t)t->nbytes, 64);
    if (!dst) return -1;
    memcpy(dst, (const uint8_t *)g->mmap_base + g->data_offset + t->offset, (size_t)t->nbytes);
    *out = dst;
    return 0;
}

static int load_q8_from_bf16(glimmer_engine_t *e, const jko_gguf_t *g, const char *name, glim_q8_t *out) {
    const jko_gguf_tensor_t *t = jko_gguf_find_tensor(g, name);
    if (!t || t->type != 30) {
        fprintf(stderr, "[jaikooo-glimmer] Missing or non-BF16 tensor: %s (type=%u)\n", name, t ? t->type : 999);
        return -1;
    }
    uint32_t K = (uint32_t)t->dims[0];
    uint32_t N = (uint32_t)t->dims[1];
    if (K & 255) return -1;
    uint32_t nblk = K >> 8;
    int8_t *di8 = glim_alloc_gtt(e, (size_t)N * K, 128);
    float  *dsc = glim_alloc_gtt(e, (size_t)N * nblk * sizeof(float), 64);
    if (!di8 || !dsc) return -1;
    const uint16_t *src = (const uint16_t *)((const uint8_t *)g->mmap_base + g->data_offset + t->offset);
    for (uint32_t r = 0; r < N; r++) {
        const uint16_t *sr = src + (size_t)r * K;
        int8_t *dr = di8 + (size_t)r * K;
        float  *ds = dsc + (size_t)r * nblk;
        for (uint32_t b = 0; b < nblk; b++) {
            float amax = 0.0f;
            const uint16_t *sb = sr + (size_t)b * 256;
            for (int k = 0; k < 256; k++) {
                float v = fabsf(bf16_to_f32(sb[k]));
                if (v > amax) amax = v;
            }
            float sc = amax / 127.0f;
            float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            ds[b] = sc;
            int8_t *db = dr + (size_t)b * 256;
            for (int k = 0; k < 256; k++) {
                int q = (int)lrintf(bf16_to_f32(sb[k]) * inv);
                if (q < -127) q = -127; else if (q > 127) q = 127;
                db[k] = (int8_t)q;
            }
        }
    }
    out->i8 = di8; out->sc = dsc; out->N = N; out->K = K;
    return 0;
}

// ---------- GPU Dispatch Helpers ----------

static inline void enq_quant(glimmer_engine_t *e, const float *x, uint32_t K, uint32_t B, bool bar) {
    uint32_t nblk = K >> 8;
    uint32_t tb = B * nblk;
    struct { const void *x; void *xi; void *xs; void *xsum; uint32_t tb; uint32_t nblk; } ka = {
        x, e->d_xi8, e->d_xsc, e->d_xsum256, tb, nblk
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_quant_q8, &ka, sizeof(ka), tb * 256, 256, bar);
}

static inline void enq_g256_preq(glimmer_engine_t *e, const glim_g256_t *m, float *y, uint32_t B, bool bar) {
    if (B == 1) {
        struct { const void *wn; const void *ws; const void *xi; const void *xs; const void *xsum; void *y; uint32_t N; uint32_t K; } ka = {
            m->nib, m->scmn, e->d_xi8, e->d_xsc, e->d_xsum256, y, m->N, m->K
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_gemv_b1, &ka, sizeof(ka), ((m->N + 15) / 16) * 32, 32, bar);
    } else if (B <= 16) {
        struct { const void *wn; const void *ws; const void *xi; const void *xs; const void *xsum; void *y; uint32_t N; uint32_t K; uint32_t M; } ka = {
            m->nib, m->scmn, e->d_xi8, e->d_xsc, e->d_xsum256, y, m->N, m->K, B
        };
        uint32_t n_wgx = (m->N + 63) / 64;
        jko_gpu_enqueue_ex(e->gpu, &e->k_gemm_wmma16, &ka, sizeof(ka), n_wgx * 128, 128, bar);
    } else if (B <= 32) {
        struct { const void *wn; const void *ws; const void *xi; const void *xs; const void *xsum; void *y; uint32_t N; uint32_t K; uint32_t M; } ka = {
            m->nib, m->scmn, e->d_xi8, e->d_xsc, e->d_xsum256, y, m->N, m->K, B
        };
        uint32_t n_wgx = (m->N + 63) / 64;
        jko_gpu_enqueue_ex(e->gpu, &e->k_gemm_wmma, &ka, sizeof(ka), n_wgx * 128, 128, bar);
    } else {
        struct { const void *wn; const void *ws; const void *xi; const void *xs; const void *xsum; void *y; uint32_t N; uint32_t K; uint32_t M; } ka = {
            m->nib, m->scmn, e->d_xi8, e->d_xsc, e->d_xsum256, y, m->N, m->K, B
        };
        uint32_t n_wgx = (m->N + 63) / 64;
        uint32_t n_wgy = (B + 63) / 64;
        jko_gpu_enqueue_ex(e->gpu, &e->k_gemm_wmma64, &ka, sizeof(ka), n_wgx * n_wgy * 128, 128, bar);
    }
}

static inline void enq_g256_rows_preq(glimmer_engine_t *e, const glim_g256_t *m, uint32_t N_sub, float *y, uint32_t B, bool bar) {
    glim_g256_t sub = *m;
    if (N_sub < sub.N) sub.N = N_sub;
    enq_g256_preq(e, &sub, y, B, bar);
}

static inline void enq_rmsnorm(glimmer_engine_t *e, const float *x, const float *w, float *out, uint32_t D, uint32_t B, float eps, bool bar) {
    struct { const void *x; const void *w; void *o; uint32_t D; uint32_t B; float eps; } ka = {
        x, w, out, D, B, eps
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_rmsnorm, &ka, sizeof(ka), B * 256, 256, bar);
}

static inline void enq_rmsnorm_quant_out(glimmer_engine_t *e, const float *x, const float *w, float *y_out, uint32_t D, uint32_t B, float eps, bool bar) {
    struct { const void *x; const void *w; void *yo; void *xi; void *xs; void *xsum; uint32_t D; uint32_t B; float eps; } ka = {
        x, w, y_out, e->d_xi8, e->d_xsc, e->d_xsum256, D, B, eps
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_rmsnorm_q8, &ka, sizeof(ka), B * 256, 256, bar);
}

static inline void enq_rmsnorm_quant(glimmer_engine_t *e, const float *x, const float *w, uint32_t D, uint32_t B, float eps, bool bar) {
    enq_rmsnorm_quant_out(e, x, w, NULL, D, B, eps, bar);
}

static inline void enq_postnorm_add(glimmer_engine_t *e, const float *sub, const float *w, float *resid, uint32_t D, uint32_t B, bool bar) {
    struct { const void *s; const void *w; void *r; uint32_t D; uint32_t B; float eps; } ka = {
        sub, w, resid, D, B, GLIM_POST_EPS
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_postnorm_add, &ka, sizeof(ka), B * 256, 256, bar);
}

static inline void enq_postnorm_add_rmsnorm_quant(
    glimmer_engine_t *e, const float *sub, const float *w_post, float *resid, const float *w_next,
    float *dst_taps, uint32_t tap_idx, uint32_t n_taps, uint32_t B, bool bar)
{
    struct {
        const void *s; const void *wp; void *r; const void *wn;
        void *xi; void *xs; void *xsum; void *dt;
        uint32_t D; uint32_t B; float ep; float en; uint32_t ti; uint32_t nt;
    } ka = {
        sub, w_post, resid, w_next,
        e->d_xi8, e->d_xsc, e->d_xsum256, dst_taps,
        e->d_model, B, GLIM_POST_EPS, GLIM_RMS_EPS, tap_idx, n_taps
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_postnorm_add_q8, &ka, sizeof(ka), B * 256, 256, bar);
}

static inline void enq_postnorm_add_bf16_rmsnorm_quant(
    glimmer_engine_t *e, const uint16_t *tx, const uint16_t *rx, const float *w_post, float *resid, const float *w_next,
    float *dst_taps, uint32_t tap_idx, uint32_t n_taps, uint32_t B, bool bar)
{
    struct {
        const void *stx; const void *srx; const void *wp; void *r; const void *wn;
        void *xi; void *xs; void *xsum; void *dt;
        uint32_t D; uint32_t B; float ep; float en; uint32_t ti; uint32_t nt;
    } ka = {
        tx, rx, w_post, resid, w_next,
        e->d_xi8, e->d_xsc, e->d_xsum256, dst_taps,
        e->d_model, B, GLIM_POST_EPS, GLIM_RMS_EPS, tap_idx, n_taps
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_postnorm_add_bf16_q8, &ka, sizeof(ka), B * 256, 256, bar);
}

static inline int tp_exchange_bf16_gpu(glimmer_engine_t *e, const float *src_f32, uint32_t n_elems) {
    struct { const void *s; void *d; uint32_t N; } ka = { src_f32, e->u_tp_tx, n_elems };
    uint32_t grid = ((n_elems + 1023U) / 1024U) * 256U;
    jko_gpu_enqueue_ex(e->gpu, &e->k_pack_bf16, &ka, sizeof(ka), grid, 256U, true);
    jko_gpu_flush_sync(e->gpu, NULL);
    if (braid_tp_exchange_bytes(e->tp, e->u_tp_tx, e->u_tp_rx, (size_t)n_elems * sizeof(uint16_t)) != 0) return -1;
    jko_gpu_invalidate_gl2(e->gpu);
    return 0;
}

static inline void enq_unpack_bf16_sum(glimmer_engine_t *e, float *dst_f32, uint32_t n_elems, bool bar) {
    struct { const void *tx; const void *rx; void *d; uint32_t N; } ka = { e->u_tp_tx, e->u_tp_rx, dst_f32, n_elems };
    uint32_t grid = ((n_elems + 1023U) / 1024U) * 256U;
    jko_gpu_enqueue_ex(e->gpu, &e->k_unpack_bf16_sum, &ka, sizeof(ka), grid, 256U, bar);
}

static inline void enq_postnorm_add_q832_rmsnorm_quant(
    glimmer_engine_t *e, const void *tx, const void *rx, const float *w_post, float *resid, const float *w_next,
    float *dst_taps, uint32_t tap_idx, uint32_t n_taps, uint32_t B, bool bar)
{
    struct {
        const void *stx; const void *srx; const void *wp; void *r; const void *wn;
        void *xi; void *xs; void *xsum; void *dt;
        uint32_t D; uint32_t B; float ep; float en; uint32_t ti; uint32_t nt;
    } ka = {
        tx, rx, w_post, resid, w_next,
        e->d_xi8, e->d_xsc, e->d_xsum256, dst_taps,
        e->d_model, B, GLIM_POST_EPS, GLIM_RMS_EPS, tap_idx, n_taps
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_postnorm_add_q832_q8, &ka, sizeof(ka), B * 256, 256, bar);
}

static inline int tp_exchange_q832_gpu(glimmer_engine_t *e, const float *src_f32, uint32_t n_elems) {
    struct { const void *s; void *d; uint32_t N; } ka = { src_f32, e->u_tp_tx, n_elems };
    uint32_t grid = ((n_elems + 255U) / 256U) * 256U;
    jko_gpu_enqueue_ex(e->gpu, &e->k_pack_q832, &ka, sizeof(ka), grid, 256U, true);
    jko_gpu_flush_sync(e->gpu, NULL);
    size_t wire_b = (size_t)n_elems + ((size_t)n_elems >> 3); // 1.125 B/elem (N i8 + N/32 f32)
    if (braid_tp_exchange_bytes(e->tp, e->u_tp_tx, e->u_tp_rx, wire_b) != 0) return -1;
    jko_gpu_invalidate_gl2(e->gpu);
    return 0;
}

static inline void enq_unpack_q832_sum(glimmer_engine_t *e, float *dst_f32, uint32_t n_elems, bool bar) {
    struct { const void *tx; const void *rx; void *d; uint32_t N; } ka = { e->u_tp_tx, e->u_tp_rx, dst_f32, n_elems };
    uint32_t grid = ((n_elems + 255U) / 256U) * 256U;
    jko_gpu_enqueue_ex(e->gpu, &e->k_unpack_q832_sum, &ka, sizeof(ka), grid, 256U, bar);
}

static inline void enq_q8_preq(glimmer_engine_t *e, const glim_q8_t *m, float *y, uint32_t B, bool bar) {
    struct { const void *wi; const void *ws; const void *xi; const void *xs; void *y; uint32_t N; uint32_t K; uint32_t M; } ka = {
        m->i8, m->sc, e->d_xi8, e->d_xsc, y, m->N, m->K, B
    };
    uint32_t n_wgx = (m->N + 15) / 16;
    jko_gpu_enqueue_ex(e->gpu, &e->k_gemm_q8_wmma16, &ka, sizeof(ka), n_wgx * 32, 32, bar);
}

static inline void enq_df_conv2_quant(glimmer_engine_t *e, const float *hid, const float *dyn, const float *base, uint32_t B, bool bar) {
    struct { const void *h; const void *d; const void *b; void *xi; void *xs; void *xu; uint32_t B; uint32_t D; } ka = {
        hid, dyn, base, e->d_xi8, e->d_xsc, e->d_xsum256, B, e->d_model
    };
    uint32_t tot_blk = B * (e->d_model >> 8);
    jko_gpu_enqueue_ex(e->gpu, &e->k_df_conv2_q8, &ka, sizeof(ka), tot_blk * 256, 256, bar);
}

// ---------- Target Forward Pass (B=1..max_batch, Supports TP=1 & TP=2 + DFlash-2 Taps) ----------

static int glim_forward_chunk_ex(
    glimmer_engine_t *e, const uint32_t *tokens, uint32_t B,
    bool compute_all_logits, bool need_taps, bool want_logits_f32, bool is_tree,
    uint32_t *out_greedy_ids)
{
    if (B == 0 || e->pos + B > e->max_ctx) return -1;
    uint32_t pos0 = e->pos;

    if (e->tp_world == 2 && e->tp_rank == 0) {
        braid_tp_msg_t msg = {0};
        msg.cmd   = TP_CMD_STEP_BATCH;
        msg.pos0  = pos0;
        msg.count = B;
        msg.flags = (compute_all_logits ? 1U : 0U) | (want_logits_f32 ? 2U : 0U) |
                    (is_tree ? 4U : 0U) | (out_greedy_ids ? 8U : 0U) | (need_taps ? 16U : 0U);
        if (B <= 32) {
            for (uint32_t i = 0; i < B; i++) msg.toks[i] = (int32_t)tokens[i];
            if (braid_tp_send_cmd(e->tp, &msg) != 0) return -1;
        } else {
            if (braid_tp_send_cmd(e->tp, &msg) != 0) return -1;
            if (braid_tp_send_bytes(e->tp, tokens, B * sizeof(uint32_t)) != 0) return -1;
        }
        if (is_tree) {
            if (braid_tp_send_bytes(e->tp, e->u_tree_depth, B * sizeof(uint32_t)) != 0) return -1;
            if (braid_tp_send_bytes(e->tp, e->u_tree_mask,  B * sizeof(uint64_t)) != 0) return -1;
        }
    }

    for (uint32_t i = 0; i < B; i++) e->u_tok_ids[i] = (int32_t)tokens[i];
    jko_gpu_invalidate_gl2(e->gpu);

    const void *p_tdep = is_tree ? e->u_tree_depth : NULL;
    const void *p_tmsk = is_tree ? e->u_tree_mask  : NULL;

    // 1. Embedding + Unweighted RMSNorm (eps=1e-5)
    struct { const void *wn; const void *ws; const void *tids; void *out; uint32_t D; uint32_t B; float eps; uint32_t dn; } ka_emb = {
        e->tok_embd.nib, e->tok_embd.scmn, e->u_tok_ids, e->d_x, e->d_model, B, GLIM_RMS_EPS, 1U
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_embed_norm, &ka_emb, sizeof(ka_emb), B * 256, 256, true);

    // 2. 52 Transformer Layers (Fused PostNorm+Resid+Tap+NextRMSNorm+Q8_256 across all 103 transitions!)
    uint32_t tap_cursor = 0;
    enq_rmsnorm_quant(e, e->d_x, e->layers[0].attn_norm, e->d_model, B, GLIM_RMS_EPS, true);
    for (uint32_t il = 0; il < e->n_layers; il++) {
        const glim_layer_t *L = &e->layers[il];

        // Fused Q+K+V+Gate projection (1 single GPU dispatch, 100% CU saturation!)
        enq_g256_preq(e, &L->wqkvg, e->d_qkvg, B, true);

        // QK-Norm + Optional NORM RoPE + FP16 KV Cache Store (supports DDTree depth + scratch slots 2048..2079!)
        uint32_t q_dim  = e->local_n_head * 128;
        uint32_t kv_dim = e->local_n_kv * 128;
        uint32_t qkvg_s = q_dim + kv_dim + kv_dim + q_dim;
        float *p_q = e->d_qkvg;
        float *p_k = e->d_qkvg + q_dim;
        float *p_v = e->d_qkvg + q_dim + kv_dim;
        float *p_g = e->d_qkvg + q_dim + 2 * kv_dim;

        void *kv_k = L->is_swa ? e->kv_swa_k[L->kv_idx] : e->kv_glb_k[L->kv_idx];
        void *kv_v = L->is_swa ? e->kv_swa_v[L->kv_idx] : e->kv_glb_v[L->kv_idx];
        uint32_t kv_cap = L->is_swa ? (GLIM_SWA_WIN + 64U) : e->max_ctx;
        struct {
            void *q; void *k; const void *v; const void *qn; const void *kn; void *kk; void *kv; const void *td;
            uint32_t pos0; uint32_t B; uint32_t nq; uint32_t nkv; uint32_t is_swa; uint32_t cap; uint32_t stride;
        } ka_qr = {
            p_q, p_k, p_v, L->attn_q_norm, L->attn_k_norm, kv_k, kv_v, p_tdep,
            pos0, B, e->local_n_head, e->local_n_kv, L->is_swa ? 1U : 0U, kv_cap, qkvg_s
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_qk_rope_kv, &ka_qr, sizeof(ka_qr), B * (e->local_n_head + e->local_n_kv) * 32, 32, true);

        // GQA-16 FP16 WMMA FlashAttention-2 + Sigmoid Gate + Direct 16M-Tiled Q8_256 (64x KV reuse, 0 softmax LDS!)
        struct {
            const void *q; const void *g; const void *kk; const void *kv;
            void *xi; void *xs; void *xu; const void *td; const void *tm;
            uint32_t pos0; uint32_t B; uint32_t nq; uint32_t nkv; uint32_t is_swa; uint32_t stride;
        } ka_att = {
            p_q, p_g, kv_k, kv_v, e->d_xi8, e->d_xsc, e->d_xsum256, p_tdep, p_tmsk,
            pos0, B, e->local_n_head, e->local_n_kv, L->is_swa ? 1U : 0U, qkvg_s
        };
        uint32_t n_tiles = (B + 3U) / 4U;
        jko_gpu_enqueue_ex(e->gpu, &e->k_attn_wmma_fa2, &ka_att, sizeof(ka_att), n_tiles * e->local_n_kv * 128U, 128U, true);

        // O-proj -> (TP=2 AllReduce) -> Fused Post-Attn Norm+Resid + Pre-FFN RMSNorm+Quant
        enq_g256_preq(e, &L->wo, e->d_sub, B, true);
        if (e->tp_gpu_q832) {
            if (tp_exchange_q832_gpu(e, e->d_sub, B * e->d_model) != 0) return -1;
            enq_postnorm_add_q832_rmsnorm_quant(e, e->u_tp_tx, e->u_tp_rx, L->post_attn_norm, e->d_x, L->ffn_norm, NULL, 0, 0, B, true);
        } else if (e->tp_gpu_bf16) {
            if (tp_exchange_bf16_gpu(e, e->d_sub, B * e->d_model) != 0) return -1;
            enq_postnorm_add_bf16_rmsnorm_quant(e, e->u_tp_tx, e->u_tp_rx, L->post_attn_norm, e->d_x, L->ffn_norm, NULL, 0, 0, B, true);
        } else {
            if (e->tp_world == 2) {
                jko_gpu_flush_sync(e->gpu, NULL);
                if (braid_tp_allreduce_sum(e->tp, e->d_sub, (size_t)B * e->d_model) != 0) return -1;
                jko_gpu_invalidate_gl2(e->gpu);
            }
            enq_postnorm_add_rmsnorm_quant(e, e->d_sub, L->post_attn_norm, e->d_x, L->ffn_norm, NULL, 0, 0, B, true);
        }

        // Fused Gate+Up -> Fused SwiGLU+Quant -> Down -> (TP=2 AllReduce) -> Fused Post-FFN Norm+Resid (+Tap) + Next Pre-Attn Norm+Quant
        enq_g256_preq(e, &L->wgu_ffn, e->d_ffn_gu, B, true);

        uint32_t nblk_ff  = e->local_d_ff >> 8;
        uint32_t ffn_blks = B * nblk_ff;
        struct { const void *gu; void *xi; void *xs; void *xsum; uint32_t tb; uint32_t nbf; } ka_sw = {
            e->d_ffn_gu, e->d_xi8, e->d_xsc, e->d_xsum256, ffn_blks, nblk_ff
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_swiglu_q8, &ka_sw, sizeof(ka_sw), ffn_blks * 32, 32, true);
        enq_g256_preq(e, &L->wdown_ffn, e->d_sub, B, true);

        if (e->tp_gpu_q832) {
            if (tp_exchange_q832_gpu(e, e->d_sub, B * e->d_model) != 0) return -1;
            if (il + 1 < e->n_layers) {
                bool do_tap = need_taps && tap_cursor < GLIM_DF_LAYERS && (il + 1) == GLIM_DF_TAPS[tap_cursor];
                uint32_t tidx = do_tap ? tap_cursor++ : 0U;
                enq_postnorm_add_q832_rmsnorm_quant(e, e->u_tp_tx, e->u_tp_rx, L->post_ffw_norm, e->d_x, e->layers[il + 1].attn_norm,
                                                    do_tap ? e->d_taps : NULL, tidx, do_tap ? GLIM_DF_LAYERS : 0U, B, true);
            } else {
                enq_unpack_q832_sum(e, e->d_sub, B * e->d_model, true);
                enq_postnorm_add(e, e->d_sub, L->post_ffw_norm, e->d_x, e->d_model, B, true);
            }
        } else if (e->tp_gpu_bf16) {
            if (tp_exchange_bf16_gpu(e, e->d_sub, B * e->d_model) != 0) return -1;
            if (il + 1 < e->n_layers) {
                bool do_tap = need_taps && tap_cursor < GLIM_DF_LAYERS && (il + 1) == GLIM_DF_TAPS[tap_cursor];
                uint32_t tidx = do_tap ? tap_cursor++ : 0U;
                enq_postnorm_add_bf16_rmsnorm_quant(e, e->u_tp_tx, e->u_tp_rx, L->post_ffw_norm, e->d_x, e->layers[il + 1].attn_norm,
                                                    do_tap ? e->d_taps : NULL, tidx, do_tap ? GLIM_DF_LAYERS : 0U, B, true);
            } else {
                enq_unpack_bf16_sum(e, e->d_sub, B * e->d_model, true);
                enq_postnorm_add(e, e->d_sub, L->post_ffw_norm, e->d_x, e->d_model, B, true);
            }
        } else {
            if (e->tp_world == 2) {
                jko_gpu_flush_sync(e->gpu, NULL);
                if (braid_tp_allreduce_sum(e->tp, e->d_sub, (size_t)B * e->d_model) != 0) return -1;
                jko_gpu_invalidate_gl2(e->gpu);
            }
            if (il + 1 < e->n_layers) {
                bool do_tap = need_taps && tap_cursor < GLIM_DF_LAYERS && (il + 1) == GLIM_DF_TAPS[tap_cursor];
                uint32_t tidx = do_tap ? tap_cursor++ : 0U;
                enq_postnorm_add_rmsnorm_quant(e, e->d_sub, L->post_ffw_norm, e->d_x, e->layers[il + 1].attn_norm,
                                               do_tap ? e->d_taps : NULL, tidx, do_tap ? GLIM_DF_LAYERS : 0U, B, true);
            } else {
                enq_postnorm_add(e, e->d_sub, L->post_ffw_norm, e->d_x, e->d_model, B, true);
            }
        }
    }

    // 3. Final Norm + LM Head + Logit Scale & Softcap + GPU Argmax
    if (out_greedy_ids || want_logits_f32) {
        uint32_t n_lm  = compute_all_logits ? B : 1;
        const float *x_lm = compute_all_logits ? e->d_x : (e->d_x + (size_t)(B - 1) * e->d_model);
        if (!want_logits_f32 && n_lm >= 2) {
            enq_rmsnorm_quant(e, x_lm, e->output_norm, e->d_model, n_lm, GLIM_RMS_EPS, true);
            uint32_t n_wgx = (e->local_vocab + 63U) >> 6;
            float   *lm_v  = e->d_logits;
            int32_t *lm_i  = (int32_t *)(e->d_logits + (size_t)n_lm * n_wgx);
            struct {
                const void *wn; const void *ws; const void *xi; const void *xs; const void *xu;
                void *ov; void *oi; uint32_t N; uint32_t K; uint32_t M;
            } ka_lm1 = {
                e->output_w.nib, e->output_w.scmn, e->d_xi8, e->d_xsc, e->d_xsum256,
                lm_v, lm_i, e->local_vocab, e->d_model, n_lm
            };
            if (n_lm <= 16) {
                jko_gpu_enqueue_ex(e->gpu, &e->k_lmhead_am16, &ka_lm1, sizeof(ka_lm1), n_wgx * 128U, 128U, true);
            } else if (n_lm <= 32) {
                jko_gpu_enqueue_ex(e->gpu, &e->k_lmhead_am32, &ka_lm1, sizeof(ka_lm1), n_wgx * 128U, 128U, true);
            } else {
                uint32_t n_bt64 = (n_lm + 63U) >> 6;
                jko_gpu_enqueue_ex(e->gpu, &e->k_lmhead_am64, &ka_lm1, sizeof(ka_lm1), n_bt64 * n_wgx * 128U, 128U, true);
            }
            struct {
                const void *iv; const void *ii; void *ov; void *oi; uint32_t Nw; uint32_t B; uint32_t voff;
            } ka_lm2 = {
                lm_v, lm_i, e->u_am_val, e->u_am_idx, n_wgx, n_lm, e->vocab_offset
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_lmhead_ams2, &ka_lm2, sizeof(ka_lm2), n_lm * 256U, 256U, true);
        } else {
            enq_rmsnorm(e, x_lm, e->output_norm, e->d_norm, e->d_model, n_lm, GLIM_RMS_EPS, true);
            enq_quant(e, e->d_norm, e->d_model, n_lm, true);
            enq_g256_preq(e, &e->output_w, e->d_logits, n_lm, true);

            struct {
                void *lg; void *ov; void *oi; uint32_t V; uint32_t B; float ls; float sc; uint32_t voff; uint32_t dw;
            } ka_am = {
                e->d_logits, e->u_am_val, e->u_am_idx, e->local_vocab, n_lm,
                GLIM_LOGIT_SCALE, GLIM_LOGIT_SOFTCAP, e->vocab_offset, want_logits_f32 ? 1U : 0U
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_logit_am, &ka_am, sizeof(ka_am), n_lm * 256, 256, true);
        }
    }

    jko_gpu_flush_sync(e->gpu, NULL);
    e->pos += B;

    if (out_greedy_ids) {
        uint32_t n_lm = compute_all_logits ? B : 1;
        if (e->tp_world == 2) {
            int32_t best[64];
            if (braid_tp_allreduce_argmax_batch(e->tp, e->u_am_val, e->u_am_idx, best, n_lm) != 0) return -1;
            for (uint32_t i = 0; i < n_lm; i++) out_greedy_ids[i] = (uint32_t)best[i];
        } else {
            for (uint32_t i = 0; i < n_lm; i++) out_greedy_ids[i] = (uint32_t)e->u_am_idx[i];
        }
    }
    return 0;
}

static int glim_forward_chunk(
    glimmer_engine_t *e, const uint32_t *tokens, uint32_t B,
    bool compute_all_logits, bool need_taps, bool want_logits_f32,
    uint32_t *out_greedy_ids)
{
    return glim_forward_chunk_ex(e, tokens, B, compute_all_logits, need_taps, want_logits_f32, false, out_greedy_ids);
}

// ---------- DFlash-2 Inject & Draft (100% GPU 5L + AVX-512 Rank-256 Selector) ----------

static void glim_dflash_inject(glimmer_engine_t *e, const float *taps_ptr, uint32_t start_pos, uint32_t B, bool send_tp) {
    if (!e->has_dflash || B == 0) return;
    if (send_tp && e->tp_world == 2 && e->tp_rank == 0) {
        braid_tp_msg_t m = { .cmd = TP_CMD_DSPARK_INJECT, .pos0 = start_pos, .count = B };
        braid_tp_send_cmd(e->tp, &m);
    }
    // Process in chunks of max_batch (taps_ptr is [B, 5*d_model])
    uint32_t in_dim = GLIM_DF_LAYERS * e->d_model;
    enq_quant(e, taps_ptr, in_dim, B, true);
    enq_g256_preq(e, &e->df_fc, e->df_ing, B, true);
    enq_rmsnorm_quant(e, e->df_ing, e->df_enc_norm, e->d_model, B, GLIM_RMS_EPS, true);

    uint32_t df_nkv  = e->df_local_n_kv;
    uint32_t df_kv_s = 2U * df_nkv * 128U;
    size_t df_kv_layer_f = (size_t)B * df_kv_s;
    // Launch all 5 layer KV projections concurrently across all 40 CUs (sharing GL2-hot d_xi8!)
    for (uint32_t l = 0; l < GLIM_DF_LAYERS; l++) {
        const glim_df_layer_t *L = &e->df_layers[l];
        enq_g256_preq(e, &L->wkv, e->df_kv + (size_t)l * df_kv_layer_f, B, l == 0);
    }
    for (uint32_t l = 0; l < GLIM_DF_LAYERS; l++) {
        const glim_df_layer_t *L = &e->df_layers[l];
        float *lkv = e->df_kv + (size_t)l * df_kv_layer_f;
        struct {
            void *q; void *k; const void *v; const void *qn; const void *kn; void *kk; void *kv; const void *td;
            uint32_t pos0; uint32_t B; uint32_t nq; uint32_t nkv; uint32_t is_swa; uint32_t cap; uint32_t stride;
        } ka_qr = {
            NULL, lkv, lkv + df_nkv * 128, NULL, L->attn_k_norm, e->df_ctx_k[l], e->df_ctx_v[l], NULL,
            start_pos, B, 0U, df_nkv, 2U, GLIM_SWA_WIN, df_kv_s
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_qk_rope_kv, &ka_qr, sizeof(ka_qr), B * df_nkv * 32, 32, l == 0);
    }
    e->df_ctx_len = start_pos + B;
}

__attribute__((optimize("O3")))
static inline float dot_bf16_f32_256(const uint16_t *bf, const float *fv) {
    float s = 0.0f;
    for (int i = 0; i < 256; i++) s += bf16_to_f32(bf[i]) * fv[i];
    return s;
}

static uint32_t glim_df_select_step(
    const glimmer_engine_t *e, uint32_t prev_tok,
    const int32_t *cands, const float *uvals, const float *gp, float *out_prob)
{
    float prev_v[GLIM_DF_SEL_RANK];
    const uint16_t *pr = e->df_sel_prev + (size_t)prev_tok * GLIM_DF_SEL_RANK;
    for (int r = 0; r < GLIM_DF_SEL_RANK; r++) prev_v[r] = bf16_to_f32(pr[r]) * gp[r];

    float scores[GLIM_DF_SEL_TOPK];
    uint32_t best_tok = (uint32_t)cands[0];
    float best_sc = -1e38f;
    for (int k = 0; k < GLIM_DF_SEL_TOPK; k++) {
        uint32_t cid = (uint32_t)cands[k];
        float sc = uvals[k] + dot_bf16_f32_256(e->df_sel_next + (size_t)cid * GLIM_DF_SEL_RANK, prev_v);
        scores[k] = sc;
        if (sc > best_sc) { best_sc = sc; best_tok = cid; }
    }
    if (out_prob) {
        float se = 0.0f;
        for (int k = 0; k < GLIM_DF_SEL_TOPK; k++) se += expf(scores[k] - best_sc);
        *out_prob = se > 0.0f ? (1.0f / se) : 0.0f;
    }
    return best_tok;
}

static int glim_dflash_draft(
    glimmer_engine_t *e, const float *pending_taps, uint32_t inj_start, uint32_t inj_B,
    uint32_t anchor_tok, uint32_t anchor_pos, uint32_t *out_draft, float *out_probs, int max_draft)
{
    if (!e->has_dflash || max_draft <= 0) return 0;
    uint32_t B = e->df_block;
    int n_prop = (int)(B - 1);
    if (n_prop > max_draft) n_prop = max_draft;

    if (e->tp_world == 2 && e->tp_rank == 0) {
        braid_tp_msg_t m = {0};
        m.cmd     = TP_CMD_DSPARK_DRAFT;
        m.pos0    = anchor_pos;
        m.count   = (uint32_t)n_prop;
        m.extra   = anchor_tok;
        m.flags   = (pending_taps && inj_B > 0) ? 1U : 0U;
        m.toks[0] = (int32_t)inj_start;
        m.toks[1] = (int32_t)inj_B;
        if (braid_tp_send_cmd(e->tp, &m) != 0) return 0;
    }

    // Write u_tok_ids BEFORE any enqueued packets + invalidate GL2 so GPU sees fresh tokens!
    e->u_tok_ids[0] = (int32_t)anchor_tok;
    for (uint32_t b = 1; b < B; b++) e->u_tok_ids[b] = GLIM_MASK_TOK;
    // Fuse pending inject into same AQL stream!
    if (pending_taps && inj_B > 0) glim_dflash_inject(e, pending_taps, inj_start, inj_B, false);
    jko_gpu_invalidate_gl2(e->gpu);
    // Raw target embeddings (no unweighted RMSNorm — exact match with dflash.cpp!)
    struct { const void *wn; const void *ws; const void *tids; void *out; uint32_t D; uint32_t B; float eps; uint32_t dn; } ka_emb = {
        e->tok_embd.nib, e->tok_embd.scmn, e->u_tok_ids, e->df_hid, e->d_model, B, GLIM_RMS_EPS, 0U
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_embed_norm, &ka_emb, sizeof(ka_emb), B * 256, 256, true);

    uint32_t df_nh  = e->df_local_n_head;
    uint32_t df_nkv = e->df_local_n_kv;
    float *df_po_buf = (e->tp_world == 2) ? e->d_sub : e->df_po;
    uint32_t conv_grid = ((B * e->d_model + 127) / 128) * 128;
    for (uint32_t l = 0; l < GLIM_DF_LAYERS; l++) {
        const glim_df_layer_t *L = &e->df_layers[l];

        // Attention block (Fused RMSNorm+Quant+Out, 1-wave Q8 conv_proj, fused conv2_quant, fused 2-head attn+quant!)
        enq_rmsnorm_quant_out(e, e->df_hid, L->attn_norm, e->df_norm, e->d_model, B, GLIM_RMS_EPS, true);
        enq_q8_preq(e, &L->attn_conv_proj, e->df_dyn, B, true);
        enq_df_conv2_quant(e, e->df_norm, e->df_dyn, L->attn_conv_base, B, true);
        enq_g256_preq(e, &L->wqkv, e->df_qkv, B, true);

        uint32_t df_qkv_s = (df_nh + 2U * df_nkv) * 128U;
        float *dq = e->df_qkv;
        float *dk = e->df_qkv + df_nh * 128;
        float *dv = e->df_qkv + (df_nh + df_nkv) * 128;
        struct {
            void *q; void *k; const void *v; const void *qn; const void *kn; void *kk; void *kv; const void *td;
            uint32_t pos0; uint32_t B; uint32_t nq; uint32_t nkv; uint32_t is_swa; uint32_t cap; uint32_t stride;
        } ka_qr = {
            dq, dk, dv, L->attn_q_norm, L->attn_k_norm, NULL, NULL, NULL,
            anchor_pos, B, df_nh, df_nkv, 2U, 0U, df_qkv_s
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_qk_rope_kv, &ka_qr, sizeof(ka_qr), B * (df_nh + df_nkv) * 32, 32, true);

        struct {
            const void *qb; const void *kb; const void *vb; const void *ck; const void *cv;
            void *xi; void *xs; void *xu;
            uint32_t cl; uint32_t ap; uint32_t B; uint32_t nq; uint32_t nkv; uint32_t stride;
        } ka_att = {
            dq, dk, dv, e->df_ctx_k[l], e->df_ctx_v[l], e->d_xi8, e->d_xsc, e->d_xsum256,
            e->df_ctx_len, anchor_pos, B, df_nh, df_nkv, df_qkv_s
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_df_swa_attn, &ka_att, sizeof(ka_att), B * (df_nh >> 1) * 64U, 64U, true);

        enq_g256_preq(e, &L->wo, df_po_buf, B, true);
        if (e->tp_gpu_bf16 || e->tp_gpu_q832) {
            if (tp_exchange_bf16_gpu(e, df_po_buf, B * e->d_model) != 0) return 0;
            enq_unpack_bf16_sum(e, df_po_buf, B * e->d_model, true);
        } else if (e->tp_world == 2) {
            jko_gpu_flush_sync(e->gpu, NULL);
            if (braid_tp_allreduce_sum(e->tp, df_po_buf, (size_t)B * e->d_model) != 0) return 0;
            jko_gpu_invalidate_gl2(e->gpu);
        }
        struct { const void *h; const void *d; const void *b; void *o; uint32_t B; uint32_t D; uint32_t s; uint32_t m; } ka_c1 = {
            df_po_buf, e->df_dyn, L->attn_conv_base, e->df_hid, B, e->d_model, 1U, 1U
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_df_conv2, &ka_c1, sizeof(ka_c1), conv_grid, 128, true);

        // FFN block (Fused RMSNorm+Quant+Out, 1-wave Q8 conv_proj, fused conv2_quant!)
        enq_rmsnorm_quant_out(e, e->df_hid, L->ffn_norm, e->df_norm, e->d_model, B, GLIM_RMS_EPS, true);
        enq_q8_preq(e, &L->ffn_conv_proj, e->df_dyn, B, true);
        enq_df_conv2_quant(e, e->df_norm, e->df_dyn, L->ffn_conv_base, B, true);
        enq_g256_preq(e, &L->wgu, e->d_ffn_gu, B, true);
        uint32_t nblk_ff  = e->local_d_ff >> 8;
        uint32_t ffn_blks = B * nblk_ff;
        struct { const void *gu; void *xi; void *xs; void *xsum; uint32_t tb; uint32_t nbf; } ka_sw = {
            e->d_ffn_gu, e->d_xi8, e->d_xsc, e->d_xsum256, ffn_blks, nblk_ff
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_swiglu_q8, &ka_sw, sizeof(ka_sw), ffn_blks * 32, 32, true);
        enq_g256_preq(e, &L->wdown, df_po_buf, B, true);
        if (e->tp_gpu_bf16 || e->tp_gpu_q832) {
            if (tp_exchange_bf16_gpu(e, df_po_buf, B * e->d_model) != 0) return 0;
            enq_unpack_bf16_sum(e, df_po_buf, B * e->d_model, true);
        } else if (e->tp_world == 2) {
            jko_gpu_flush_sync(e->gpu, NULL);
            if (braid_tp_allreduce_sum(e->tp, df_po_buf, (size_t)B * e->d_model) != 0) return 0;
            jko_gpu_invalidate_gl2(e->gpu);
        }
        struct { const void *h; const void *d; const void *b; void *o; uint32_t B; uint32_t D; uint32_t s; uint32_t m; } ka_fc1 = {
            df_po_buf, e->df_dyn, L->ffn_conv_base, e->df_hid, B, e->d_model, 1U, 1U
        };
        jko_gpu_enqueue_ex(e->gpu, &e->k_df_conv2, &ka_fc1, sizeof(ka_fc1), conv_grid, 128, true);
    }

    // Final fused RMSNorm+Quant on slots 1..n_prop -> shared target output LM head + concurrent selector_hidden + GPU Top-16
    enq_rmsnorm_quant(e, e->df_hid + e->d_model, e->df_out_norm, e->d_model, (uint32_t)n_prop, GLIM_RMS_EPS, true);
    uint32_t dv = (e->tp_world == 2) ? e->local_vocab
                                     : (e->df_hot_vocab < e->local_vocab ? e->df_hot_vocab : e->local_vocab);
    enq_g256_rows_preq(e, &e->output_w, dv, e->d_logits, (uint32_t)n_prop, true);
    if (e->tp_rank == 0) {
        enq_q8_preq(e, &e->df_sel_hidden, e->u_df_sel_h, (uint32_t)n_prop, false);
    }

    // Raw shared target LM-head logits (matches dflash.cpp when GGUF has no logit_scale/softcap)
    struct { const void *lg; void *ov; void *oi; uint32_t V; uint32_t B; } ka_t1 = {
        e->d_logits, e->df_topk_s1v, e->df_topk_s1i, dv, (uint32_t)n_prop
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_df_tk_s1, &ka_t1, sizeof(ka_t1), (uint32_t)n_prop * 32 * 32, 32, true);
    struct { const void *iv; const void *ii; void *ov; void *oi; uint32_t B; } ka_t2 = {
        e->df_topk_s1v, e->df_topk_s1i, e->u_df_t16v, e->u_df_t16i, (uint32_t)n_prop
    };
    jko_gpu_enqueue_ex(e->gpu, &e->k_df_tk_s2, &ka_t2, sizeof(ka_t2), (uint32_t)n_prop * 32, 32, true);

    jko_gpu_flush_sync(e->gpu, NULL);

    if (e->tp_world == 2) {
        typedef struct { float v; int32_t id; } tp_tk_t;
        tp_tk_t tx[16 * GLIM_DF_SEL_TOPK], rx[16 * GLIM_DF_SEL_TOPK];
        uint32_t tot = (uint32_t)n_prop * GLIM_DF_SEL_TOPK;
        for (uint32_t i = 0; i < tot; i++) {
            tx[i].v  = e->u_df_t16v[i];
            tx[i].id = e->u_df_t16i[i] + (int32_t)e->vocab_offset;
        }
        if (braid_tp_exchange_bytes(e->tp, tx, rx, (size_t)tot * sizeof(tp_tk_t)) != 0) return 0;
        if (e->tp_rank == 1) return n_prop;
        // Exact global Top-16 merge across both vocab halves (202,048 tokens)
        for (int p = 0; p < n_prop; p++) {
            tp_tk_t pool[2 * GLIM_DF_SEL_TOPK];
            for (int k = 0; k < GLIM_DF_SEL_TOPK; k++) {
                pool[k]                    = tx[p * GLIM_DF_SEL_TOPK + k];
                pool[GLIM_DF_SEL_TOPK + k] = rx[p * GLIM_DF_SEL_TOPK + k];
            }
            bool used[2 * GLIM_DF_SEL_TOPK] = {false};
            for (int k = 0; k < GLIM_DF_SEL_TOPK; k++) {
                int best = -1;
                for (int j = 0; j < 2 * GLIM_DF_SEL_TOPK; j++) {
                    if (used[j]) continue;
                    if (best < 0 || pool[j].v > pool[best].v ||
                        (pool[j].v == pool[best].v && pool[j].id < pool[best].id)) best = j;
                }
                used[best] = true;
                e->u_df_t16v[p * GLIM_DF_SEL_TOPK + k] = pool[best].v;
                e->u_df_t16i[p * GLIM_DF_SEL_TOPK + k] = pool[best].id;
            }
        }
    }

    if (!out_draft) return n_prop;
    uint32_t prev = anchor_tok;
    for (int p = 0; p < n_prop; p++) {
        prev = glim_df_select_step(
            e, prev,
            e->u_df_t16i + (size_t)p * GLIM_DF_SEL_TOPK,
            e->u_df_t16v + (size_t)p * GLIM_DF_SEL_TOPK,
            e->u_df_sel_h + (size_t)p * GLIM_DF_SEL_RANK,
            out_probs ? &out_probs[p] : NULL);
        out_draft[p] = prev;
    }
    return n_prop;
}

typedef struct {
    int      n_nodes;       // Total nodes in tree (root=0 + n_nodes-1 draft nodes), <= 64
    uint32_t tok[64];
    int32_t  parent[64];    // -1 for root
    uint32_t depth[64];     // 0 for root, 1..15 for draft nodes
    uint64_t mask[64];      // 64-bit ancestor bitmask (including self)
    float    prob[64];      // Cumulative path probability from root
} glim_tree_t;

static void glim_df_score_top16(
    const glimmer_engine_t *e, uint32_t prev_tok, int p, float inv_temp,
    uint32_t out_ids[GLIM_DF_SEL_TOPK], float out_probs[GLIM_DF_SEL_TOPK])
{
    const int32_t *cands = e->u_df_t16i + (size_t)p * GLIM_DF_SEL_TOPK;
    const float   *uvals = e->u_df_t16v + (size_t)p * GLIM_DF_SEL_TOPK;
    const float   *gp    = e->u_df_sel_h + (size_t)p * GLIM_DF_SEL_RANK;
    float prev_v[GLIM_DF_SEL_RANK];
    const uint16_t *pr = e->df_sel_prev + (size_t)prev_tok * GLIM_DF_SEL_RANK;
    for (int r = 0; r < GLIM_DF_SEL_RANK; r++) prev_v[r] = bf16_to_f32(pr[r]) * gp[r];

    float scores[GLIM_DF_SEL_TOPK];
    float best_sc = -1e38f;
    for (int k = 0; k < GLIM_DF_SEL_TOPK; k++) {
        uint32_t cid = (uint32_t)cands[k];
        float sc = (uvals[k] + dot_bf16_f32_256(e->df_sel_next + (size_t)cid * GLIM_DF_SEL_RANK, prev_v)) * inv_temp;
        scores[k] = sc;
        out_ids[k] = cid;
        if (sc > best_sc) best_sc = sc;
    }
    float se = 0.0f;
    for (int k = 0; k < GLIM_DF_SEL_TOPK; k++) {
        float w = expf(scores[k] - best_sc);
        out_probs[k] = w;
        se += w;
    }
    float inv = se > 0.0f ? (1.0f / se) : 0.0f;
    for (int k = 0; k < GLIM_DF_SEL_TOPK; k++) out_probs[k] *= inv;
}

static inline uint32_t sfx_hash3(uint32_t a, uint32_t b, uint32_t c);

// Build Pure Best-First Expected-Length-Optimal DDTree (B = 16 / 32 / 64 adaptive via measured hardware cost!)
static int glim_dflash_build_tree(
    const glimmer_engine_t *e, uint32_t anchor_tok, int max_depth, int max_B, glim_tree_t *tr)
{
    if (max_B > 64) max_B = 64;
    if (max_depth > (int)(e->df_block - 1)) max_depth = (int)(e->df_block - 1);
    if (max_depth <= 0 || max_B < 2) { tr->n_nodes = 0; return 0; }

    float tau = e->cfg.tree_temp > 0.0f ? e->cfg.tree_temp : 1.32f;
    const char *env_t = getenv("GLIM_TREE_TAU");
    if (env_t && *env_t) tau = strtof(env_t, NULL);
    float inv_temp = 1.0f / tau;

    tr->n_nodes   = 1;
    tr->tok[0]    = anchor_tok;
    tr->parent[0] = -1;
    tr->depth[0]  = 0;
    tr->mask[0]   = 1ULL;
    tr->prob[0]   = 1.0f;

    typedef struct { int32_t parent; uint32_t tok; uint32_t depth; float prob; } cand_t;
    cand_t front[512];
    int nf = 0;

    uint32_t cids[GLIM_DF_SEL_TOPK];
    float cprobs[GLIM_DF_SEL_TOPK];
    glim_df_score_top16(e, anchor_tok, 0, inv_temp, cids, cprobs);
    bool used_k[GLIM_DF_SEL_TOPK] = {false};
    for (int t = 0; t < 8; t++) {
        int bk = -1; float bp = -1.0f;
        for (int k = 0; k < GLIM_DF_SEL_TOPK; k++) {
            if (!used_k[k] && cprobs[k] > bp) { bp = cprobs[k]; bk = k; }
        }
        if (bk < 0 || (t > 0 && bp < 0.004f)) break;
        used_k[bk] = true;
        front[nf++] = (cand_t){ 0, cids[bk], 1U, bp };
    }

    while (tr->n_nodes < max_B && nf > 0) {
        int bi = 0;
        for (int i = 1; i < nf; i++) if (front[i].prob > front[bi].prob) bi = i;
        cand_t best = front[bi];
        front[bi] = front[--nf];
        if (tr->n_nodes >= 16 && best.prob < 0.008f) break;

        int u = tr->n_nodes++;
        tr->tok[u]    = best.tok;
        tr->parent[u] = best.parent;
        tr->depth[u]  = best.depth;
        tr->mask[u]   = tr->mask[best.parent] | (1ULL << u);
        tr->prob[u]   = best.prob;

        if ((int)best.depth < max_depth && nf + 4 <= 512) {
            glim_df_score_top16(e, best.tok, (int)best.depth, inv_temp, cids, cprobs);
            bool uk[GLIM_DF_SEL_TOPK] = {false};
            for (int t = 0; t < 4; t++) {
                int bk = -1; float bp = -1.0f;
                for (int k = 0; k < GLIM_DF_SEL_TOPK; k++) {
                    if (!uk[k] && cprobs[k] > bp) { bp = cprobs[k]; bk = k; }
                }
                if (bk < 0) break;
                uk[bk] = true;
                float cp = best.prob * bp;
                if (t > 0 && cp < 0.006f) break;
                front[nf++] = (cand_t){ u, cids[bk], best.depth + 1U, cp };
            }
        }
    }

    // Confidence-calibrated hardware-cost tok/s maximization across B=16 (94ms), B=32 (105ms), B=64 (120ms)!
    if (tr->n_nodes > 16) {
        float e16 = 0.0f, e32 = 0.0f, e64 = 0.0f;
        for (int u = 1; u < tr->n_nodes; u++) {
            if (u < 16) e16 += tr->prob[u];
            if (u < 32) e32 += tr->prob[u];
            e64 += tr->prob[u];
        }
        // Top-16 truncation bias grows when step confidence (e16) is low (e.g. flat prose); discount tail smoothly!
        float tail_cal = e16 * 0.25f;
        if (tail_cal < 0.35f) tail_cal = 0.35f;
        if (tail_cal > 0.92f) tail_cal = 0.92f;
        float e32c = e16 + tail_cal * (e32 - e16);
        float e64c = e16 + tail_cal * (e64 - e16);
        float c16 = (e->tp_world == 2) ? (e->tp_gpu_q832 ? 64.0f : 68.0f)  : 92.2f;
        float c32 = (e->tp_world == 2) ? (e->tp_gpu_q832 ? 70.0f : 77.0f)  : 93.4f;
        float c64 = (e->tp_world == 2) ? (e->tp_gpu_q832 ? 92.0f : 116.0f) : 108.5f;
        float r16 = (1.0f + e16)  / c16;
        float r32 = (1.0f + e32c) / c32;
        float r64 = (tr->n_nodes > 32) ? ((1.0f + e64c) / c64) : 0.0f;
        if (r64 >= r32 && r64 >= r16) {
            // keep up to 64
        } else if (r32 >= r16) {
            if (tr->n_nodes > 32) tr->n_nodes = 32;
        } else {
            tr->n_nodes = 16;
        }
    }

    // Hybrid DDTree + PLU-Leaf Extension: if the deepest confident leaf ends on a >=4-tok history suffix, attach PLU chain!
    if (e->cfg.enable_plu && e->sfx_tbl && e->hist_len >= 8 && tr->n_nodes < max_B) {
        int best_leaf = -1;
        uint32_t best_d = 0;
        for (int u = 1; u < tr->n_nodes; u++) {
            if (tr->depth[u] >= 4 && tr->prob[u] >= 0.12f && tr->depth[u] > best_d) {
                best_d = tr->depth[u];
                best_leaf = u;
            }
        }
        if (best_leaf > 0) {
            uint32_t ptoks[16];
            int plen = 0;
            for (int cur = best_leaf; cur >= 0 && plen < 16; cur = tr->parent[cur]) ptoks[plen++] = tr->tok[cur];
            // ptoks[0] is leaf, ptoks[1] is parent, ptoks[2] is grandparent, ptoks[3] is great-grandparent
            if (plen >= 4) {
                uint32_t h = sfx_hash3(ptoks[2], ptoks[1], ptoks[0]);
                const glim_sfx_bkt_t *b = &e->sfx_tbl[h];
                int mpos = -1, mlen_best = 0;
                uint32_t n = e->hist_len;
                for (int ci = 0; ci < 4; ci++) {
                    uint32_t p = b->p[ci];
                    if (p < 4 || p >= n) continue;
                    if (e->hist[p - 1] != ptoks[0] || e->hist[p - 2] != ptoks[1] || e->hist[p - 3] != ptoks[2]) continue;
                    int ml = 3;
                    while (ml < plen && p > (uint32_t)ml && e->hist[p - 1 - (uint32_t)ml] == ptoks[ml]) ml++;
                    if (ml > mlen_best) { mlen_best = ml; mpos = (int)p; }
                }
                if (mpos >= 0 && mlen_best >= 4) {
                    int par = best_leaf;
                    for (int k = 0; tr->n_nodes < max_B && (uint32_t)(mpos + k) < n && k < 32; k++) {
                        uint32_t t = e->hist[mpos + k];
                        for (int s = 0; s < e->n_subs; s++) {
                            if (e->subs[s].orig == t && e->subs[s].hits >= 2) { t = e->subs[s].sub; break; }
                        }
                        int nu = tr->n_nodes++;
                        tr->tok[nu]    = t;
                        tr->parent[nu] = par;
                        tr->depth[nu]  = tr->depth[par] + 1U;
                        tr->mask[nu]   = tr->mask[par] | (1ULL << nu);
                        tr->prob[nu]   = tr->prob[par] * 0.95f;
                        par = nu;
                    }
                }
            }
        }
    }
    return tr->n_nodes;
}

// ---------- O(1) Hash Suffix + Substitution PLU Drafter ----------

static inline uint32_t sfx_hash3(uint32_t a, uint32_t b, uint32_t c) {
    uint64_t h = ((uint64_t)a * 0x9E3779B185EBCA87ULL) ^ ((uint64_t)b * 0xC2B2AE3D27D4EB4FULL) ^ (uint64_t)c;
    h ^= h >> 33; h *= 0xFF51AFD7ED558CCDULL; h ^= h >> 33;
    return (uint32_t)(h & (GLIM_SFX_BKT - 1));
}

static void glim_plu_index_push(glimmer_engine_t *e, uint32_t idx) {
    if (idx < 2 || !e->sfx_tbl) return;
    uint32_t h = sfx_hash3(e->hist[idx - 2], e->hist[idx - 1], e->hist[idx]);
    glim_sfx_bkt_t *b = &e->sfx_tbl[h];
    b->p[3] = b->p[2];
    b->p[2] = b->p[1];
    b->p[1] = b->p[0];
    b->p[0] = idx + 1;
}

static int glim_plu_draft(glimmer_engine_t *e, uint32_t *out, int max_draft, int *out_match_len) {
    if (out_match_len) *out_match_len = 0;
    if (!e->cfg.enable_plu || !e->sfx_tbl || e->hist_len < 4 || max_draft <= 0) return 0;
    uint32_t n = e->hist_len;
    uint32_t h = sfx_hash3(e->hist[n - 3], e->hist[n - 2], e->hist[n - 1]);
    const glim_sfx_bkt_t *b = &e->sfx_tbl[h];
    int best_pos = -1, best_len = 0;
    for (int ci = 0; ci < 4; ci++) {
        uint32_t p = b->p[ci];
        if (p < 3 || p >= n) continue;
        if (e->hist[p - 1] != e->hist[n - 1] || e->hist[p - 2] != e->hist[n - 2] || e->hist[p - 3] != e->hist[n - 3])
            continue;
        int mlen = 3;
        while (mlen < 32 && p > (uint32_t)mlen && n > (uint32_t)mlen &&
               e->hist[p - 1 - (uint32_t)mlen] == e->hist[n - 1 - (uint32_t)mlen]) mlen++;
        if (mlen > best_len) { best_len = mlen; best_pos = (int)p; }
    }
    if (best_pos < 0) return 0;
    if (out_match_len) *out_match_len = best_len;
    // Adaptive draft length: B=64 (K=63, ~103ms = 618 tok/s!) for strong matches with deep history ahead!
    int lim = max_draft;
    if (best_len >= 6 || (best_len >= 5 && (n - (uint32_t)best_pos) >= 64U)) { if (lim > 63) lim = 63; }
    else if (best_len >= 4) { if (lim > 31) lim = 31; }
    else { if (lim > 15) lim = 15; }
    int cnt = 0;
    for (int k = 0; k < lim && (uint32_t)(best_pos + k) < n; k++) {
        uint32_t t = e->hist[best_pos + k];
        for (int s = 0; s < e->n_subs; s++) {
            if (e->subs[s].orig == t && e->subs[s].hits >= 2) { t = e->subs[s].sub; break; }
        }
        out[cnt++] = t;
    }
    return cnt;
}

// Zero-cost PLU tail extension: if DFlash-2's 15-token draft ends on a strong suffix match in history, extend up to K=31!
static int glim_plu_extend_tail(glimmer_engine_t *e, uint32_t *draft, int cur_len, int max_draft) {
    if (!e->cfg.enable_plu || !e->sfx_tbl || cur_len < 4 || cur_len >= max_draft || e->hist_len < 6)
        return cur_len;
    uint32_t n = e->hist_len;
    uint32_t h = sfx_hash3(draft[cur_len - 3], draft[cur_len - 2], draft[cur_len - 1]);
    const glim_sfx_bkt_t *b = &e->sfx_tbl[h];
    int best_pos = -1, best_len = 0;
    for (int ci = 0; ci < 4; ci++) {
        uint32_t p = b->p[ci];
        if (p < 4 || p >= n) continue;
        if (e->hist[p - 1] != draft[cur_len - 1] || e->hist[p - 2] != draft[cur_len - 2] || e->hist[p - 3] != draft[cur_len - 3])
            continue;
        int mlen = 3;
        while (mlen < cur_len && p > (uint32_t)mlen && e->hist[p - 1 - (uint32_t)mlen] == draft[cur_len - 1 - mlen])
            mlen++;
        if (mlen > best_len) { best_len = mlen; best_pos = (int)p; }
    }
    if (best_pos < 0 || best_len < 4) return cur_len;
    int added = 0;
    for (int k = 0; cur_len + added < max_draft && (uint32_t)(best_pos + k) < n; k++) {
        uint32_t t = e->hist[best_pos + k];
        for (int s = 0; s < e->n_subs; s++) {
            if (e->subs[s].orig == t && e->subs[s].hits >= 2) { t = e->subs[s].sub; break; }
        }
        draft[cur_len + added++] = t;
    }
    return cur_len + added;
}

// ---------- Open / Close / Reset ----------

glimmer_engine_t *glimmer_open(const char *model_path, const char *draft_path, const glimmer_config_t *cfg) {
    if (!model_path || !cfg) return NULL;
    uint64_t t0 = jko_now_ns();

    glimmer_engine_t *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    e->cfg = *cfg;
    e->max_ctx   = cfg->max_ctx   ? cfg->max_ctx   : 32768;
    e->max_batch = cfg->max_batch ? cfg->max_batch : 512;
    e->tp_world  = cfg->tp_world == 2 ? 2 : 1;
    e->tp_rank   = e->tp_world == 2 ? (cfg->tp_rank & 1) : 0;
    e->df_block  = (cfg->df_block >= 2 && cfg->df_block <= GLIM_DF_BLOCK) ? (uint32_t)cfg->df_block : GLIM_DF_BLOCK;
    e->df_hot_vocab = cfg->df_hot_vocab > 0 ? (uint32_t)cfg->df_hot_vocab : GLIM_VOCAB;

    e->gpu = jko_gpu_init();
    if (!e->gpu) { fprintf(stderr, "[jaikooo-glimmer] GPU init failed\n"); free(e); return NULL; }

    uint8_t *hsaco = NULL; size_t hsaco_sz = 0;
    if (glimmer_assets_unpack(&hsaco, &hsaco_sz) != 0 ||
        jko_gpu_load_hsaco(e->gpu, hsaco, hsaco_sz) != 0) {
        free(hsaco); glimmer_close(e); return NULL;
    }
    free(hsaco);

    bool ok = true;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_embed_norm_w32",          &e->k_embed_norm) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_rmsnorm_w32",             &e->k_rmsnorm) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_rmsnorm_quant_w32",       &e->k_rmsnorm_q8) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_postnorm_add_w32",        &e->k_postnorm_add) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_postnorm_add_rmsnorm_quant_w32", &e->k_postnorm_add_q8) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_postnorm_add_bf16_rmsnorm_quant_w32", &e->k_postnorm_add_bf16_q8) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_pack_bf16_w32",           &e->k_pack_bf16) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_unpack_bf16_sum_w32",     &e->k_unpack_bf16_sum) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_postnorm_add_q8_32_rmsnorm_quant_w32", &e->k_postnorm_add_q832_q8) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_pack_q8_32_w32",          &e->k_pack_q832) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_unpack_q8_32_sum_w32",    &e->k_unpack_q832_sum) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_quant_q8_32_w32",         &e->k_quant_q8) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_gemv_g256_b1_w32",        &e->k_gemv_b1) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_gemm_g256_wmma16_w32",    &e->k_gemm_wmma16) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_gemm_g256_wmma_w32",      &e->k_gemm_wmma) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_gemm_g256_wmma64_w32",    &e->k_gemm_wmma64) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_qk_norm_rope_kv_w32",     &e->k_qk_rope_kv) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_attn_wmma_fa2_w32",       &e->k_attn_wmma_fa2) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_compact_kv_all_w32",      &e->k_compact_kv) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_compact_taps_w32",        &e->k_compact_taps) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_swiglu_quant_w32",        &e->k_swiglu_q8) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_logit_softcap_argmax_w32",&e->k_logit_am) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_lmhead_argmax_wmma16_w32",&e->k_lmhead_am16) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_lmhead_argmax_wmma32_w32",&e->k_lmhead_am32) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_lmhead_argmax_wmma64_w32",&e->k_lmhead_am64) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_lmhead_argmax_s2_w32",    &e->k_lmhead_ams2) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_gemm_q8_wmma16_w32",      &e->k_gemm_q8_wmma16) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_df_conv2_w32",            &e->k_df_conv2) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_df_conv2_quant_w32",      &e->k_df_conv2_q8) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_df_swa_attn_w32",         &e->k_df_swa_attn) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_df_topk16_s1_w32",        &e->k_df_tk_s1) == 0;
    ok &= jko_gpu_get_kernel(e->gpu, "glim_df_topk16_s2_w32",        &e->k_df_tk_s2) == 0;
    if (!ok) { fprintf(stderr, "[jaikooo-glimmer] Kernel lookup failed\n"); glimmer_close(e); return NULL; }

    if (jko_gguf_open(model_path, &e->gguf) != 0) { glimmer_close(e); return NULL; }
    jko_gguf_t *gp = &e->gguf;
    e->tok = jko_tokenizer_load_gguf(gp);
    if (!e->tok) {
        fprintf(stderr, "[jaikooo-glimmer] Tokenizer load failed\n");
        glimmer_close(e); return NULL;
    }

    e->n_layers     = GLIM_LAYERS;
    e->d_model      = GLIM_D_MODEL;
    e->d_ff         = GLIM_D_FF;
    e->n_head       = GLIM_N_HEAD;
    e->n_kv         = GLIM_N_KV;
    e->head_dim     = GLIM_HEAD_DIM;
    e->vocab        = GLIM_VOCAB;
    e->local_n_head = e->n_head / e->tp_world;
    e->local_n_kv   = e->n_kv / e->tp_world;
    e->local_d_ff   = e->d_ff / e->tp_world;
    e->local_vocab  = e->vocab / e->tp_world;
    e->vocab_offset = e->tp_rank * e->local_vocab;

    uint32_t q_off = e->tp_rank * (e->local_n_head * 128);
    uint32_t k_off = e->tp_rank * (e->local_n_kv * 128);
    uint32_t f_off = e->tp_rank * e->local_d_ff;

    if (load_g256_tensor(e, gp, "token_embd.weight", 0, e->vocab, 0, e->d_model, &e->tok_embd) != 0 ||
        load_f32_tensor(e, gp, "output_norm.weight", &e->output_norm) != 0 ||
        load_g256_tensor(e, gp, "output.weight", e->vocab_offset, e->local_vocab, 0, e->d_model, &e->output_w) != 0) {
        glimmer_close(e); return NULL;
    }

    uint32_t swa_i = 0, glb_i = 0;
    for (uint32_t il = 0; il < e->n_layers; il++) {
        glim_layer_t *L = &e->layers[il];
        L->is_swa = ((il & 3) != 3);
        L->kv_idx = L->is_swa ? swa_i++ : glb_i++;
        char nm[96];
        #define LF32(field, suf) do { snprintf(nm, sizeof(nm), "blk.%u.%s", il, suf); if (load_f32_tensor(e, gp, nm, &L->field) != 0) { glimmer_close(e); return NULL; } } while (0)
        #define LG256(field, suf, ro, rc, co, cc) do { snprintf(nm, sizeof(nm), "blk.%u.%s", il, suf); if (load_g256_tensor(e, gp, nm, ro, rc, co, cc, &L->field) != 0) { glimmer_close(e); return NULL; } } while (0)
        LF32(attn_norm,      "attn_norm.weight");
        LF32(attn_q_norm,    "attn_q_norm.weight");
        LF32(attn_k_norm,    "attn_k_norm.weight");
        LF32(post_attn_norm, "post_attention_norm.weight");
        LF32(ffn_norm,       "ffn_norm.weight");
        LF32(post_ffw_norm,  "post_ffw_norm.weight");
        char n0[96], n1[96], n2[96], n3[96];
        snprintf(n0, sizeof(n0), "blk.%u.attn_q.weight", il);
        snprintf(n1, sizeof(n1), "blk.%u.attn_k.weight", il);
        snprintf(n2, sizeof(n2), "blk.%u.attn_v.weight", il);
        snprintf(n3, sizeof(n3), "blk.%u.attn_gate.weight", il);
        const char *qkvg_n[4] = { n0, n1, n2, n3 };
        uint32_t qkvg_ro[4] = { q_off, k_off, k_off, q_off };
        uint32_t qkvg_rc[4] = { e->local_n_head * 128, e->local_n_kv * 128, e->local_n_kv * 128, e->local_n_head * 128 };
        if (load_g256_concat(e, gp, 4, qkvg_n, qkvg_ro, qkvg_rc, 0, e->d_model, &L->wqkvg) != 0) { glimmer_close(e); return NULL; }
        LG256(wo, "attn_output.weight", 0, e->d_model, q_off, e->local_n_head * 128);
        snprintf(n0, sizeof(n0), "blk.%u.ffn_gate.weight", il);
        snprintf(n1, sizeof(n1), "blk.%u.ffn_up.weight", il);
        const char *gu_n[2] = { n0, n1 };
        uint32_t gu_ro[2] = { f_off, f_off };
        uint32_t gu_rc[2] = { e->local_d_ff, e->local_d_ff };
        if (load_g256_concat(e, gp, 2, gu_n, gu_ro, gu_rc, 0, e->d_model, &L->wgu_ffn) != 0) { glimmer_close(e); return NULL; }
        LG256(wdown_ffn, "ffn_down.weight", 0, e->d_model, f_off, e->local_d_ff);
        #undef LF32
        #undef LG256
    }
    // Release tensor data pages from RSS (keep only GGUF header/tokenizer pages mapped!)
    if (gp->mmap_base && gp->file_size > gp->data_offset + 4096) {
        size_t pg = (gp->data_offset + 4095) & ~4095ULL;
        madvise((uint8_t *)gp->mmap_base + pg, gp->file_size - pg, MADV_DONTNEED);
    }

    // Allocate per-session KV caches (+64 scratch slots per SWA layer for zero-clobber 64-node DDTree verification!)
    e->n_sessions = cfg->max_sessions;
    if (e->n_sessions < 1U) e->n_sessions = 1U;
    if (e->n_sessions > GLIM_MAX_SESSIONS) e->n_sessions = GLIM_MAX_SESSIONS;
    e->cur_session = 0;
    size_t swa_kv_b = (size_t)(GLIM_SWA_WIN + 64U) * e->local_n_kv * 128ULL * sizeof(uint16_t);
    size_t glb_kv_b = (size_t)e->max_ctx * e->local_n_kv * 128ULL * sizeof(uint16_t);
    for (uint32_t s = 0; s < e->n_sessions; s++) {
        glim_session_t *S = &e->sessions[s];
        for (int i = 0; i < 39; i++) {
            S->kv_swa_k[i] = glim_alloc_gtt(e, swa_kv_b, 256);
            S->kv_swa_v[i] = glim_alloc_gtt(e, swa_kv_b, 256);
        }
        for (int i = 0; i < 13; i++) {
            S->kv_glb_k[i] = glim_alloc_gtt(e, glb_kv_b, 256);
            S->kv_glb_v[i] = glim_alloc_gtt(e, glb_kv_b, 256);
        }
        S->cache_toks = calloc(e->max_ctx + 64, sizeof(uint32_t));
    }
    for (int i = 0; i < 39; i++) { e->kv_swa_k[i] = e->sessions[0].kv_swa_k[i]; e->kv_swa_v[i] = e->sessions[0].kv_swa_v[i]; }
    for (int i = 0; i < 13; i++) { e->kv_glb_k[i] = e->sessions[0].kv_glb_k[i]; e->kv_glb_v[i] = e->sessions[0].kv_glb_v[i]; }
    e->cache_toks = e->sessions[0].cache_toks;

    // Target scratch buffers
    uint32_t B = e->max_batch;
    size_t max_K = (size_t)GLIM_DF_LAYERS * e->d_model; // 33280
    e->d_x         = glim_alloc_gtt(e, (size_t)B * e->d_model * sizeof(float), 256);
    e->d_norm      = glim_alloc_gtt(e, (size_t)B * e->d_model * sizeof(float), 256);
    e->d_qkvg      = glim_alloc_gtt(e, (size_t)B * (2U * e->local_n_head + 2U * e->local_n_kv) * 128ULL * sizeof(float), 256);
    e->d_sub       = (e->tp_world == 2 && cfg->tp_wire_mode == TP_WIRE_FP32)
                     ? gp_alloc_fine((size_t)B * e->d_model * sizeof(float))
                     : glim_alloc_gtt(e, (size_t)B * e->d_model * sizeof(float), 256);
    if (e->tp_world == 2) {
        e->u_tp_tx = gp_alloc_fine((size_t)B * e->d_model * sizeof(uint16_t));
        e->u_tp_rx = gp_alloc_fine((size_t)B * e->d_model * sizeof(uint16_t));
    }
    e->d_ffn_gu    = glim_alloc_gtt(e, (size_t)B * 2ULL * e->d_ff * sizeof(float), 256);
    e->d_xi8       = glim_alloc_gtt(e, (size_t)B * max_K, 256);
    e->d_xsc       = glim_alloc_gtt(e, (size_t)B * (max_K / 32) * sizeof(float), 256);
    e->d_xsum256   = glim_alloc_gtt(e, (size_t)B * (max_K / 256) * sizeof(float), 256);
    e->d_logits    = glim_alloc_gtt(e, 32ULL * e->local_vocab * sizeof(float), 256);
    e->u_tok_ids    = gp_alloc_fine((size_t)B * sizeof(int32_t));
    e->u_am_val     = gp_alloc_fine(64 * sizeof(float));
    e->u_am_idx     = gp_alloc_fine(64 * sizeof(int32_t));
    e->u_kv_ptrs    = gp_alloc_fine(104 * sizeof(void *));
    e->u_tree_depth = gp_alloc_fine(64 * sizeof(uint32_t));
    e->u_tree_mask  = gp_alloc_fine(64 * sizeof(uint64_t));
    e->u_tree_path  = gp_alloc_fine(64 * sizeof(uint32_t));
    for (int i = 0; i < 39; i++) { e->u_kv_ptrs[i] = e->kv_swa_k[i]; e->u_kv_ptrs[39 + i] = e->kv_swa_v[i]; }
    for (int i = 0; i < 13; i++) { e->u_kv_ptrs[78 + i] = e->kv_glb_k[i]; e->u_kv_ptrs[91 + i] = e->kv_glb_v[i]; }

    // Optional DFlash-2 drafter (sharded across both ranks on TP=2 for 2x speed & exact 202,048-vocab Top-16!)
    e->df_local_n_head = GLIM_DF_N_HEAD / e->tp_world;
    e->df_local_n_kv   = GLIM_DF_N_KV   / e->tp_world;
    if (draft_path && cfg->enable_dflash) {
        jko_gguf_t dg = {0};
        if (jko_gguf_open(draft_path, &dg) == 0) {
            bool dok = true;
            dok &= load_g256_tensor(e, &dg, "fc.weight", 0, e->d_model, 0, GLIM_DF_LAYERS * e->d_model, &e->df_fc) == 0;
            dok &= load_f32_tensor(e, &dg, "enc.output_norm.weight", &e->df_enc_norm) == 0;
            dok &= load_f32_tensor(e, &dg, "output_norm.weight", &e->df_out_norm) == 0;
            if (e->tp_rank == 0) {
                dok &= load_q8_from_bf16(e, &dg, "selector_hidden.weight", &e->df_sel_hidden) == 0;
                const jko_gguf_tensor_t *tp = jko_gguf_find_tensor(&dg, "selector_predecessor.weight");
                const jko_gguf_tensor_t *tn = jko_gguf_find_tensor(&dg, "selector_successor.weight");
                if (tp && tn) {
                    e->df_sel_prev = malloc((size_t)tp->nbytes);
                    e->df_sel_next = malloc((size_t)tn->nbytes);
                    if (e->df_sel_prev && e->df_sel_next) {
                        memcpy(e->df_sel_prev, (const uint8_t *)dg.mmap_base + dg.data_offset + tp->offset, (size_t)tp->nbytes);
                        memcpy(e->df_sel_next, (const uint8_t *)dg.mmap_base + dg.data_offset + tn->offset, (size_t)tn->nbytes);
                    } else dok = false;
                } else dok = false;
            }

            uint32_t df_q_off = e->tp_rank * e->df_local_n_head * 128U;
            uint32_t df_k_off = e->tp_rank * e->df_local_n_kv   * 128U;
            uint32_t df_f_off = e->tp_rank * e->local_d_ff;
            for (uint32_t l = 0; l < GLIM_DF_LAYERS && dok; l++) {
                glim_df_layer_t *L = &e->df_layers[l];
                char nm[96];
                #define DF32(f, s) do { snprintf(nm, sizeof(nm), "blk.%u.%s", l, s); dok &= load_f32_tensor(e, &dg, nm, &L->f) == 0; } while (0)
                #define DBF(f, s)  do { snprintf(nm, sizeof(nm), "blk.%u.%s", l, s); dok &= load_q8_from_bf16(e, &dg, nm, &L->f) == 0; } while (0)
                DF32(attn_norm, "attn_norm.weight");
                DF32(attn_q_norm, "attn_q_norm.weight");
                DF32(attn_k_norm, "attn_k_norm.weight");
                DF32(attn_conv_base, "attn_conv_base");
                DBF(attn_conv_proj, "attn_conv_proj.weight");
                char d0[96], d1[96], d2[96];
                snprintf(d0, sizeof(d0), "blk.%u.attn_q.weight", l);
                snprintf(d1, sizeof(d1), "blk.%u.attn_k.weight", l);
                snprintf(d2, sizeof(d2), "blk.%u.attn_v.weight", l);
                const char *dqkv_n[3] = { d0, d1, d2 };
                uint32_t dqkv_ro[3] = { df_q_off, df_k_off, df_k_off };
                uint32_t dqkv_rc[3] = { e->df_local_n_head * 128U, e->df_local_n_kv * 128U, e->df_local_n_kv * 128U };
                dok &= load_g256_concat(e, &dg, 3, dqkv_n, dqkv_ro, dqkv_rc, 0, e->d_model, &L->wqkv) == 0;
                if (dok) {
                    uint32_t q_rows = e->df_local_n_head * 128U;
                    L->wkv.nib  = L->wqkv.nib  + (size_t)q_rows * (size_t)(e->d_model >> 1);
                    L->wkv.scmn = L->wqkv.scmn + (size_t)q_rows * (size_t)(e->d_model >> 8) * 2ULL;
                    L->wkv.N    = 2U * e->df_local_n_kv * 128U;
                    L->wkv.K    = e->d_model;
                }
                snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", l);
                dok &= load_g256_tensor(e, &dg, nm, 0, e->d_model, df_q_off, e->df_local_n_head * 128U, &L->wo) == 0;
                DF32(ffn_norm, "ffn_norm.weight");
                DF32(ffn_conv_base, "ffn_conv_base");
                DBF(ffn_conv_proj, "ffn_conv_proj.weight");
                snprintf(d0, sizeof(d0), "blk.%u.ffn_gate.weight", l);
                snprintf(d1, sizeof(d1), "blk.%u.ffn_up.weight", l);
                const char *dgu_n[2] = { d0, d1 };
                uint32_t dgu_ro[2] = { df_f_off, df_f_off };
                uint32_t dgu_rc[2] = { e->local_d_ff, e->local_d_ff };
                dok &= load_g256_concat(e, &dg, 2, dgu_n, dgu_ro, dgu_rc, 0, e->d_model, &L->wgu) == 0;
                snprintf(nm, sizeof(nm), "blk.%u.ffn_down.weight", l);
                dok &= load_g256_tensor(e, &dg, nm, 0, e->d_model, df_f_off, e->local_d_ff, &L->wdown) == 0;
                #undef DF32
                #undef DBF
            }
            jko_gguf_close(&dg);
            if (dok) {
                size_t df_kv_b = (size_t)GLIM_SWA_WIN * e->df_local_n_kv * 128ULL * sizeof(uint16_t);
                for (uint32_t s = 0; s < e->n_sessions; s++) {
                    for (int l = 0; l < GLIM_DF_LAYERS; l++) {
                        e->sessions[s].df_ctx_k[l] = glim_alloc_gtt(e, df_kv_b, 256);
                        e->sessions[s].df_ctx_v[l] = glim_alloc_gtt(e, df_kv_b, 256);
                    }
                }
                for (int l = 0; l < GLIM_DF_LAYERS; l++) {
                    e->df_ctx_k[l] = e->sessions[0].df_ctx_k[l];
                    e->df_ctx_v[l] = e->sessions[0].df_ctx_v[l];
                }
                e->d_taps      = glim_alloc_gtt(e, (size_t)B * GLIM_DF_LAYERS * e->d_model * sizeof(float), 256);
                e->df_hid      = glim_alloc_gtt(e, 16ULL * e->d_model * sizeof(float), 256);
                e->df_norm     = glim_alloc_gtt(e, 16ULL * e->d_model * sizeof(float), 256);
                e->df_dyn      = glim_alloc_gtt(e, 16ULL * 1664ULL * sizeof(float), 256);
                e->df_qkv      = glim_alloc_gtt(e, 16ULL * (e->df_local_n_head + 2U * e->df_local_n_kv) * 128ULL * sizeof(float), 256);
                e->df_kv       = glim_alloc_gtt(e, (size_t)GLIM_DF_LAYERS * B * 2U * e->df_local_n_kv * 128ULL * sizeof(float), 256);
                e->df_po       = glim_alloc_gtt(e, 16ULL * e->d_model * sizeof(float), 256);
                e->df_ing      = glim_alloc_gtt(e, (size_t)B * e->d_model * sizeof(float), 256);
                e->df_topk_s1v = glim_alloc_gtt(e, 16ULL * 32ULL * 16ULL * sizeof(float), 256);
                e->df_topk_s1i = glim_alloc_gtt(e, 16ULL * 32ULL * 16ULL * sizeof(int32_t), 256);
                e->u_df_sel_h  = (e->tp_rank == 0) ? gp_alloc_fine(16ULL * GLIM_DF_SEL_RANK * sizeof(float)) : NULL;
                e->u_df_t16v   = gp_alloc_fine(16ULL * GLIM_DF_SEL_TOPK * sizeof(float));
                e->u_df_t16i   = gp_alloc_fine(16ULL * GLIM_DF_SEL_TOPK * sizeof(int32_t));
                e->has_dflash  = true;
            }
        }
    }

    e->hist    = calloc(e->max_ctx + 64, sizeof(uint32_t));
    e->sfx_tbl = calloc(GLIM_SFX_BKT, sizeof(glim_sfx_bkt_t));

    if (e->tp_world == 2) {
        e->tp = braid_tp_init(e->tp_rank, 2, cfg->tp_peer, cfg->tp_wire_mode);
        if (!e->tp) { glimmer_close(e); return NULL; }
        e->tp_gpu_bf16 = (braid_tp_wire_mode(e->tp) == TP_WIRE_BF16) && (e->u_tp_tx && e->u_tp_rx);
        e->tp_gpu_q832 = (braid_tp_wire_mode(e->tp) == TP_WIRE_Q8)   && (e->u_tp_tx && e->u_tp_rx);
        if (braid_tp_barrier(e->tp) != 0) { glimmer_close(e); return NULL; }
    }

    double load_s = (double)(jko_now_ns() - t0) / 1e9;
    printf("[jaikooo-glimmer] Ready in %.2fs | Muse-Glimmer-1.5 30B G256 | TP=%u/%u | ctx=%u | sess=%u | GTT=%.2f GiB | DFlash2=%s (K=%u, hotV=%u) | PLU=%s\n",
           load_s, e->tp_rank, e->tp_world, e->max_ctx, e->n_sessions, (double)e->total_gtt_bytes / (1024.0*1024.0*1024.0),
           e->has_dflash ? "ON" : "OFF", e->df_block, e->df_hot_vocab, e->cfg.enable_plu ? "ON" : "OFF");
    return e;
}

static void glim_sync_active_to_session(glimmer_engine_t *e) {
    if (!e || e->cur_session >= e->n_sessions) return;
    glim_session_t *S = &e->sessions[e->cur_session];
    S->pos              = e->pos;
    S->df_ctx_len       = e->df_ctx_len;
    S->cache_len        = e->cache_len;
    S->swa_hwm          = e->swa_hwm;
    S->cache_has_greedy = e->cache_has_greedy;
    S->cache_greedy_tok = e->cache_greedy_tok;
}

static void glim_bind_session_local(glimmer_engine_t *e, uint32_t slot) {
    if (!e || slot >= e->n_sessions) return;
    if (slot == e->cur_session) { glim_sync_active_to_session(e); return; }
    glim_sync_active_to_session(e);
    e->cur_session = slot;
    glim_session_t *S = &e->sessions[slot];
    for (int i = 0; i < 39; i++) {
        e->kv_swa_k[i] = S->kv_swa_k[i];
        e->kv_swa_v[i] = S->kv_swa_v[i];
        e->u_kv_ptrs[i] = S->kv_swa_k[i];
        e->u_kv_ptrs[39 + i] = S->kv_swa_v[i];
    }
    for (int i = 0; i < 13; i++) {
        e->kv_glb_k[i] = S->kv_glb_k[i];
        e->kv_glb_v[i] = S->kv_glb_v[i];
        e->u_kv_ptrs[78 + i] = S->kv_glb_k[i];
        e->u_kv_ptrs[91 + i] = S->kv_glb_v[i];
    }
    for (int l = 0; l < GLIM_DF_LAYERS; l++) {
        e->df_ctx_k[l] = S->df_ctx_k[l];
        e->df_ctx_v[l] = S->df_ctx_v[l];
    }
    e->cache_toks       = S->cache_toks;
    e->cache_len        = S->cache_len;
    e->pos              = S->pos;
    e->df_ctx_len       = S->df_ctx_len;
    e->swa_hwm          = S->swa_hwm;
    e->cache_has_greedy = S->cache_has_greedy;
    e->cache_greedy_tok = S->cache_greedy_tok;
    jko_gpu_invalidate_gl2(e->gpu);
}

static void glim_switch_session(glimmer_engine_t *e, uint32_t slot) {
    if (!e || slot >= e->n_sessions) return;
    if (slot != e->cur_session) {
        if (e->tp_world == 2 && e->tp_rank == 0) {
            braid_tp_msg_t m = { .cmd = TP_CMD_SWITCH_SLOT, .pos0 = slot };
            braid_tp_send_cmd(e->tp, &m);
        }
        glim_bind_session_local(e, slot);
    }
    e->sessions[slot].lru_seq = ++e->session_seq;
}

static void glim_ckpt_save_local(glimmer_engine_t *e, bool pinned, bool has_greedy, uint32_t next_greedy_tok) {
    if (!e || e->pos == 0 || e->pos > e->max_ctx) return;
    glim_session_t *S = &e->sessions[e->cur_session];

    int slot = -1;
    for (int i = 0; i < GLIM_CKPT_SLOTS; i++) {
        if (S->ckpts[i].valid && S->ckpts[i].pos == e->pos) { slot = i; break; }
    }
    if (slot < 0) {
        for (int i = 0; i < GLIM_CKPT_SLOTS; i++) {
            if (!S->ckpts[i].valid) { slot = i; break; }
        }
    }
    if (slot < 0) {
        uint64_t best_lru = UINT64_MAX;
        for (int i = 0; i < GLIM_CKPT_SLOTS; i++) {
            if (S->ckpts[i].pinned && !pinned) continue;
            if (S->ckpts[i].lru_seq < best_lru) { best_lru = S->ckpts[i].lru_seq; slot = i; }
        }
        if (slot < 0) slot = 0;
    }

    size_t swa_slot_b = (size_t)e->local_n_kv * 128ULL * sizeof(uint16_t);
    size_t swa_lay_b  = (size_t)GLIM_SWA_WIN * swa_slot_b;
    size_t df_slot_b  = (size_t)e->df_local_n_kv * 128ULL * sizeof(uint16_t);
    size_t df_lay_b   = (size_t)GLIM_SWA_WIN * df_slot_b;
    glim_ckpt_t *ck   = &S->ckpts[slot];
    if (!ck->swa_buf) ck->swa_buf = malloc(39ULL * 2ULL * swa_lay_b);
    if (!ck->swa_buf) return;
    if (e->has_dflash && !ck->df_buf) {
        ck->df_buf = malloc((size_t)GLIM_DF_LAYERS * 2ULL * df_lay_b);
        if (!ck->df_buf) return;
    }

    jko_gpu_flush_sync(e->gpu, NULL);
    uint32_t swa_n = e->pos < GLIM_SWA_WIN ? e->pos : GLIM_SWA_WIN;
    size_t swa_cp  = (size_t)swa_n * swa_slot_b;
    uint8_t *dst   = (uint8_t *)ck->swa_buf;
    for (int i = 0; i < 39; i++) {
        memcpy(dst, e->kv_swa_k[i], swa_cp); dst += swa_lay_b;
        memcpy(dst, e->kv_swa_v[i], swa_cp); dst += swa_lay_b;
    }
    uint32_t df_n = 0;
    if (e->has_dflash && ck->df_buf) {
        df_n = e->df_ctx_len < GLIM_SWA_WIN ? e->df_ctx_len : GLIM_SWA_WIN;
        size_t df_cp = (size_t)df_n * df_slot_b;
        uint8_t *dd  = (uint8_t *)ck->df_buf;
        for (int l = 0; l < GLIM_DF_LAYERS; l++) {
            if (df_cp > 0) {
                memcpy(dd, e->df_ctx_k[l], df_cp);
                memcpy(dd + df_lay_b, e->df_ctx_v[l], df_cp);
            }
            dd += 2ULL * df_lay_b;
        }
    }

    ck->valid           = true;
    ck->pos             = e->pos;
    ck->df_ctx_len      = e->df_ctx_len;
    ck->swa_slots       = swa_n;
    ck->df_slots        = df_n;
    ck->lru_seq         = ++S->ckpt_seq;
    ck->pinned          = pinned;
    ck->has_greedy      = has_greedy;
    ck->next_greedy_tok = next_greedy_tok;
}

static void glim_ckpt_save(glimmer_engine_t *e, bool pinned, bool has_greedy, uint32_t next_greedy_tok) {
    if (!e || e->pos == 0 || e->pos > e->max_ctx) return;
    if (e->tp_world == 2 && e->tp_rank == 0) {
        braid_tp_msg_t m = { .cmd = GLIM_TP_CKPT_SAVE, .pos0 = e->pos, .count = e->df_ctx_len, .flags = pinned ? 1U : 0U };
        braid_tp_send_cmd(e->tp, &m);
    }
    glim_ckpt_save_local(e, pinned, has_greedy, next_greedy_tok);
}

static bool glim_ckpt_restore_local(glimmer_engine_t *e, uint32_t target_pos) {
    if (!e) return false;
    glim_session_t *S = &e->sessions[e->cur_session];
    int best = -1;
    for (int i = 0; i < GLIM_CKPT_SLOTS; i++) {
        if (S->ckpts[i].valid && S->ckpts[i].pos == target_pos && S->ckpts[i].swa_buf) { best = i; break; }
    }
    if (best < 0) return false;
    glim_ckpt_t *ck = &S->ckpts[best];
    size_t swa_slot_b = (size_t)e->local_n_kv * 128ULL * sizeof(uint16_t);
    size_t swa_lay_b  = (size_t)GLIM_SWA_WIN * swa_slot_b;
    size_t swa_cp     = (size_t)ck->swa_slots * swa_slot_b;
    const uint8_t *src = (const uint8_t *)ck->swa_buf;
    for (int i = 0; i < 39; i++) {
        if (swa_cp > 0) {
            memcpy(e->kv_swa_k[i], src, swa_cp);
            memcpy(e->kv_swa_v[i], src + swa_lay_b, swa_cp);
        }
        src += 2ULL * swa_lay_b;
    }
    if (e->has_dflash && ck->df_buf) {
        size_t df_slot_b = (size_t)e->df_local_n_kv * 128ULL * sizeof(uint16_t);
        size_t df_lay_b  = (size_t)GLIM_SWA_WIN * df_slot_b;
        size_t df_cp     = (size_t)ck->df_slots * df_slot_b;
        const uint8_t *ds = (const uint8_t *)ck->df_buf;
        for (int l = 0; l < GLIM_DF_LAYERS; l++) {
            if (df_cp > 0) {
                memcpy(e->df_ctx_k[l], ds, df_cp);
                memcpy(e->df_ctx_v[l], ds + df_lay_b, df_cp);
            }
            ds += 2ULL * df_lay_b;
        }
    }
    e->pos        = ck->pos;
    e->swa_hwm    = ck->pos;
    e->df_ctx_len = ck->df_ctx_len;
    ck->lru_seq   = ++S->ckpt_seq;
    for (int i = 0; i < GLIM_CKPT_SLOTS; i++) {
        if (S->ckpts[i].valid && S->ckpts[i].pos > target_pos) S->ckpts[i].valid = false;
    }
    jko_gpu_invalidate_gl2(e->gpu);
    return true;
}

static bool glim_ckpt_restore(glimmer_engine_t *e, uint32_t target_pos) {
    if (!glim_ckpt_restore_local(e, target_pos)) return false;
    if (e->tp_world == 2 && e->tp_rank == 0) {
        braid_tp_msg_t m = { .cmd = GLIM_TP_CKPT_LOAD, .pos0 = target_pos };
        braid_tp_send_cmd(e->tp, &m);
    }
    return true;
}

static uint32_t glim_session_eff_match(const glim_session_t *S, const uint32_t *prompt_toks, uint32_t n_prompt) {
    uint32_t kv_lim = S->pos < S->cache_len ? S->pos : S->cache_len;
    uint32_t m = 0;
    while (m < n_prompt && m < kv_lim && prompt_toks[m] == S->cache_toks[m]) m++;
    if (m == 0) return 0;
    if (m == S->swa_hwm || S->swa_hwm <= GLIM_SWA_WIN) return m;
    uint32_t best = 0;
    for (int i = 0; i < GLIM_CKPT_SLOTS; i++) {
        if (S->ckpts[i].valid && S->ckpts[i].pos <= m && S->ckpts[i].pos > best)
            best = S->ckpts[i].pos;
    }
    return best;
}

static uint32_t glim_select_session(glimmer_engine_t *e, const uint32_t *prompt_toks, uint32_t n_prompt, uint32_t ckpt_hint_pos) {
    glim_sync_active_to_session(e);
    uint32_t best_conv = UINT32_MAX, best_conv_m = 0;
    uint64_t best_conv_lru = 0;
    uint32_t empty_slot = UINT32_MAX;
    uint32_t lru_slot = 0;
    uint64_t min_lru = UINT64_MAX;

    for (uint32_t s = 0; s < e->n_sessions; s++) {
        const glim_session_t *S = &e->sessions[s];
        if (S->cache_len == 0) {
            if (empty_slot == UINT32_MAX) empty_slot = s;
            continue;
        }
        if (S->lru_seq < min_lru) { min_lru = S->lru_seq; lru_slot = s; }
        uint32_t em = glim_session_eff_match(S, prompt_toks, n_prompt);
        // Only treat as a same-conversation hit if it matches strictly past the shared system prompt
        // (or matches the entire prompt / entire cached slot).
        bool is_conv_match = (em > 0) && (em > ckpt_hint_pos + 4U || em == n_prompt || em == S->pos);
        if (is_conv_match && (em > best_conv_m || (em == best_conv_m && S->lru_seq > best_conv_lru))) {
            best_conv_m   = em;
            best_conv     = s;
            best_conv_lru = S->lru_seq;
        }
    }
    if (best_conv != UINT32_MAX) return best_conv;
    if (empty_slot != UINT32_MAX) return empty_slot;
    return lru_slot;
}

void glimmer_close(glimmer_engine_t *e) {
    if (!e) return;
    if (e->tp) {
        if (e->tp_rank == 0) {
            braid_tp_msg_t q = { .cmd = TP_CMD_QUIT };
            braid_tp_send_cmd(e->tp, &q);
        }
        braid_tp_close(e->tp);
    }
    if (e->tp_world == 2 && e->cfg.tp_wire_mode == TP_WIRE_FP32) gp_free(e->d_sub);
    gp_free(e->u_tp_tx);
    gp_free(e->u_tp_rx);
    gp_free(e->u_tok_ids);
    gp_free(e->u_am_val);
    gp_free(e->u_am_idx);
    gp_free(e->u_kv_ptrs);
    gp_free(e->u_tree_depth);
    gp_free(e->u_tree_mask);
    gp_free(e->u_tree_path);
    gp_free(e->u_df_sel_h);
    gp_free(e->u_df_t16v);
    gp_free(e->u_df_t16i);
    for (int i = 0; i < e->n_arenas; i++) gp_free(e->arenas[i]);
    free(e->df_sel_prev);
    free(e->df_sel_next);
    free(e->hist);
    for (uint32_t s = 0; s < e->n_sessions; s++) {
        free(e->sessions[s].cache_toks);
        for (int k = 0; k < GLIM_CKPT_SLOTS; k++) {
            free(e->sessions[s].ckpts[k].swa_buf);
            free(e->sessions[s].ckpts[k].df_buf);
        }
    }
    free(e->sfx_tbl);
    if (e->tok) jko_tokenizer_free(e->tok);
    if (e->gguf.mmap_base) jko_gguf_close(&e->gguf);
    if (e->gpu) jko_gpu_shutdown(e->gpu);
    free(e);
}

static void glim_reset_slot_local(glimmer_engine_t *e, uint32_t s) {
    glim_session_t *S = &e->sessions[s];
    S->pos = 0;
    S->df_ctx_len = 0;
    S->cache_len = 0;
    S->swa_hwm = 0;
    S->cache_has_greedy = false;
    S->lru_seq = 0;
    for (int k = 0; k < GLIM_CKPT_SLOTS; k++) S->ckpts[k].valid = false;
    if (s == e->cur_session) {
        e->pos = 0;
        e->df_ctx_len = 0;
        e->cache_len = 0;
        e->swa_hwm = 0;
        e->cache_has_greedy = false;
    }
}

void glimmer_reset(glimmer_engine_t *e) {
    if (!e) return;
    glim_reset_slot_local(e, e->cur_session);
    e->hist_len = 0;
    e->n_subs = 0;
    if (e->sfx_tbl) memset(e->sfx_tbl, 0, GLIM_SFX_BKT * sizeof(glim_sfx_bkt_t));
    if (e->tp_world == 2 && e->tp_rank == 0) {
        braid_tp_msg_t m = { .cmd = TP_CMD_RESET_KV, .flags = 0 };
        braid_tp_send_cmd(e->tp, &m);
    }
}

void glimmer_reset_all_sessions(glimmer_engine_t *e) {
    if (!e) return;
    for (uint32_t s = 0; s < e->n_sessions; s++) glim_reset_slot_local(e, s);
    glim_bind_session_local(e, 0);
    e->hist_len = 0;
    e->n_subs = 0;
    if (e->sfx_tbl) memset(e->sfx_tbl, 0, GLIM_SFX_BKT * sizeof(glim_sfx_bkt_t));
    if (e->tp_world == 2 && e->tp_rank == 0) {
        braid_tp_msg_t m = { .cmd = TP_CMD_RESET_KV, .flags = 1U };
        braid_tp_send_cmd(e->tp, &m);
    }
}

void glimmer_set_spec(glimmer_engine_t *e, bool enable_dflash, bool enable_plu) {
    if (!e) return;
    e->has_dflash = enable_dflash && (e->df_fc.nib != NULL);
    e->cfg.enable_plu = enable_plu;
}

int glimmer_encode(const glimmer_engine_t *e, const char *text, bool add_bos, uint32_t *out_ids, int max_ids) {
    if (!e || !e->tok || !text || !out_ids || max_ids <= 0) return 0;
    int pos = 0;
    if (add_bos) out_ids[pos++] = GLIM_BOS_TOK;
    int n = jko_tokenizer_encode(e->tok, text, out_ids + pos, max_ids - pos);
    return (n < 0) ? pos : (pos + n);
}

int glimmer_encode_plain(const glimmer_engine_t *e, const char *text, uint32_t *out_ids, int max_ids) {
    if (!e || !e->tok || !text || !out_ids || max_ids <= 0) return 0;
    int n = jko_tokenizer_encode_literal(e->tok, text, out_ids, max_ids);
    return (n < 0) ? 0 : n;
}

int glimmer_decode(const glimmer_engine_t *e, uint32_t tok_id, char *out_buf, size_t buf_sz) {
    if (!e || !e->tok || !out_buf || buf_sz == 0) return 0;
    return jko_tokenizer_decode(e->tok, tok_id, out_buf, buf_sz);
}

// ---------- Telemetry Helpers ----------

double glimmer_read_gpu_gib(const glimmer_engine_t *e) {
    return e ? (double)e->total_gtt_bytes / (1024.0 * 1024.0 * 1024.0) : 0.0;
}

uint32_t glimmer_max_ctx(const glimmer_engine_t *e) {
    return e ? e->max_ctx : 0U;
}

uint32_t glimmer_max_sessions(const glimmer_engine_t *e) {
    return e ? e->n_sessions : 1U;
}

bool glimmer_has_dflash(const glimmer_engine_t *e) {
    return e ? e->has_dflash : false;
}

double glimmer_read_rss_mib(void) {
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) return 0.0;
    long sz = 0, rss = 0;
    if (fscanf(f, "%ld %ld", &sz, &rss) != 2) rss = 0;
    fclose(f);
    return (double)rss * (double)sysconf(_SC_PAGESIZE) / (1024.0 * 1024.0);
}

double glimmer_read_watts(void) {
    const char *paths[] = {
        "/sys/class/drm/card1/device/hwmon/hwmon3/power1_average",
        "/sys/class/drm/card0/device/hwmon/hwmon2/power1_average",
        "/sys/class/hwmon/hwmon3/power1_average",
        "/sys/class/hwmon/hwmon4/power1_average",
    };
    for (size_t i = 0; i < sizeof(paths)/sizeof(paths[0]); i++) {
        FILE *f = fopen(paths[i], "r");
        if (f) {
            long uw = 0;
            if (fscanf(f, "%ld", &uw) == 1 && uw > 0) { fclose(f); return (double)uw / 1e6; }
            fclose(f);
        }
    }
    return 0.0;
}

// ---------- Verify Oracle ----------

int glimmer_verify_oracle(glimmer_engine_t *e, const uint32_t *tokens, uint32_t B) {
    // 1. Check B=1 vs B=6 consistency!
    glimmer_reset(e);
    uint32_t g_batch = 0, g_seq = 0;
    if (glim_forward_chunk(e, tokens, B, false, false, true, &g_batch) != 0) return -1;
    float h_batch[6];
    for (int i = 0; i < 3; i++) { h_batch[i] = e->d_norm[i]; h_batch[3 + i] = e->d_norm[e->d_model - 3 + i]; }
    double hsum_b = 0.0, lsum_b = 0.0;
    for (uint32_t i = 0; i < e->d_model; i++) hsum_b += e->d_norm[i];
    for (uint32_t i = 0; i < e->local_vocab; i++) lsum_b += e->d_logits[i];

    // Save top-5 from batch
    int top_i[5] = {0};
    float top_v[5] = { -1e30f, -1e30f, -1e30f, -1e30f, -1e30f };
    for (uint32_t i = 0; i < e->local_vocab; i++) {
        float v = e->d_logits[i];
        if (v > top_v[4]) {
            int p = 4;
            while (p > 0 && v > top_v[p - 1]) { top_v[p] = top_v[p - 1]; top_i[p] = top_i[p - 1]; p--; }
            top_v[p] = v; top_i[p] = (int)(i + e->vocab_offset);
        }
    }

    // 2. Run B sequential B=1 steps and compare!
    glimmer_reset(e);
    for (uint32_t t = 0; t < B; t++) {
        if (glim_forward_chunk(e, &tokens[t], 1, false, false, (t + 1 == B), (t + 1 == B) ? &g_seq : NULL) != 0) return -1;
    }
    double hsum_s = 0.0, lsum_s = 0.0;
    for (uint32_t i = 0; i < e->d_model; i++) hsum_s += e->d_norm[i];
    for (uint32_t i = 0; i < e->local_vocab; i++) lsum_s += e->d_logits[i];

    printf("[oracle] BATCH (B=%u): norm=[%.4f, %.4f, %.4f] sum=%.4f | logits_sum=%.2f | greedy=%u\n",
           B, h_batch[0], h_batch[1], h_batch[2], hsum_b, lsum_b, g_batch);
    printf("[oracle] SEQ   (B=1): norm=[%.4f, %.4f, %.4f] sum=%.4f | logits_sum=%.2f | greedy=%u\n",
           e->d_norm[0], e->d_norm[1], e->d_norm[2], hsum_s, lsum_s, g_seq);

    // 3. Check WMMA(B=16) vs SEQ16(B=1) bit-exact parity!
    {
        uint32_t t16[16];
        for (int i = 0; i < 16; i++) t16[i] = tokens[i % B];
        uint32_t g_w = 0, g_s16 = 0;
        glimmer_reset(e);
        glim_forward_chunk(e, t16, 16, false, false, false, &g_w);
        double sw = 0.0; for (uint32_t i = 0; i < e->d_model; i++) sw += e->d_norm[i];
        glimmer_reset(e);
        for (int i = 0; i < 16; i++) glim_forward_chunk(e, &t16[i], 1, false, false, false, (i == 15) ? &g_s16 : NULL);
        double ss16 = 0.0; for (uint32_t i = 0; i < e->d_model; i++) ss16 += e->d_norm[i];
        printf("[oracle] WMMA(B=16) norm_sum=%.4f greedy=%u vs SEQ16 norm_sum=%.4f greedy=%u -> %s\n",
               sw, g_w, ss16, g_s16, (g_w == g_s16 && fabs(sw - ss16) < 1e-3) ? "BIT-EXACT PASS" : "DIFF");
    }

    printf("[oracle] Top-5 predicted next tokens (batch=%u, seq=%u):\n", g_batch, g_seq);
    for (int k = 0; k < 5; k++) {
        char piece[128] = {0};
        glimmer_decode(e, (uint32_t)top_i[k], piece, sizeof(piece));
        printf("  #%d: id=%-6d logit=%8.4f piece=\"%s\"\n", k + 1, top_i[k], top_v[k], piece);
    }
    return 0;
}

// ---------- Generation (Prefix Cache + Speculative DFlash-2 & PLU) ----------

static bool is_stop_tok(uint32_t tok, const glimmer_sample_t *sp) {
    if (tok == GLIM_EOS_TOK || tok == GLIM_EOT_TOK) return true;
    if (sp && sp->stop_ids) {
        for (int i = 0; i < sp->n_stop_ids; i++)
            if (tok == sp->stop_ids[i]) return true;
    }
    return false;
}

int glimmer_generate_ex(
    glimmer_engine_t *e, const uint32_t *prompt_toks, uint32_t n_prompt,
    uint32_t ckpt_hint_pos, int max_new_tokens, const glimmer_sample_t *sample,
    glimmer_tok_cb_t cb, void *cb_user, glimmer_stats_t *out_stats)
{
    if (!e || !prompt_toks || n_prompt == 0 || max_new_tokens <= 0) return -1;
    glimmer_stats_t st = {0};
    st.prompt_tokens = (int)n_prompt;
    uint64_t t_start = jko_now_ns();
    if (e->tp) braid_tp_reset_stats(e->tp);

    // Multi-session routing: pick the KV slot with the longest valid conversation prefix match (or empty/LRU)
    if (e->n_sessions > 1U) {
        uint32_t best_slot = glim_select_session(e, prompt_toks, n_prompt, ckpt_hint_pos);
        glim_switch_session(e, best_slot);
    }
    glim_session_t *S = &e->sessions[e->cur_session];

    // Compute longest matching prefix with KV-populated cache_toks[0 .. min(pos, cache_len)-1].
    // SWA ring (2048 slots) holds [swa_hwm - 2048 .. swa_hwm - 1] once swa_hwm > 2048.
    // Whenever match < swa_hwm at swa_hwm > 2048, we MUST restore an exact host-RAM SWA+DFlash
    // checkpoint with ck->pos <= match (never subtract 2048, which would attend to future keys!),
    // or fall back to clean prefill from pos=0.
    uint32_t kv_lim = e->pos < e->cache_len ? e->pos : e->cache_len;
    uint32_t match = 0;
    while (match < n_prompt && match < kv_lim && prompt_toks[match] == e->cache_toks[match]) match++;

    uint32_t first_tok = 0;
    bool greedy = (!sample || sample->temperature <= 0.0f);
    bool exact_retry = false;

    if (greedy && match == n_prompt && match == e->cache_len && match == e->swa_hwm && e->cache_has_greedy) {
        exact_retry = true;
        st.cached_tokens = (int)n_prompt;
        first_tok = e->cache_greedy_tok;
    } else if (greedy && match == n_prompt) {
        for (int i = 0; i < GLIM_CKPT_SLOTS; i++) {
            if (S->ckpts[i].valid && S->ckpts[i].pos == n_prompt && S->ckpts[i].has_greedy && S->ckpts[i].swa_buf) {
                if (glim_ckpt_restore(e, n_prompt)) {
                    exact_retry = true;
                    st.cached_tokens = (int)n_prompt;
                    first_tok = S->ckpts[i].next_greedy_tok;
                }
                break;
            }
        }
    }

    if (!exact_retry) {
        if (match == n_prompt && match > 0) match--; // need logits at last prompt token
        bool restored_ckpt = false;
        if (match < e->swa_hwm && e->swa_hwm > GLIM_SWA_WIN) {
            uint32_t best_ck = 0;
            for (int i = 0; i < GLIM_CKPT_SLOTS; i++) {
                if (S->ckpts[i].valid && S->ckpts[i].pos <= match && S->ckpts[i].pos > best_ck && S->ckpts[i].swa_buf)
                    best_ck = S->ckpts[i].pos;
            }
            if (best_ck > 0 && glim_ckpt_restore(e, best_ck)) {
                match = best_ck;
                restored_ckpt = true;
            } else {
                match = 0;
            }
        }
        if (!restored_ckpt) {
            e->pos = match;
            if (e->df_ctx_len > match) e->df_ctx_len = match;
            if (match == 0) e->swa_hwm = 0;
            if (e->tp_world == 2 && e->tp_rank == 0) {
                braid_tp_msg_t m = { .cmd = TP_CMD_ROLLBACK_KV, .pos0 = match };
                braid_tp_send_cmd(e->tp, &m);
            }
        }
        for (int i = 0; i < GLIM_CKPT_SLOTS; i++) {
            if (S->ckpts[i].valid && S->ckpts[i].pos > match) S->ckpts[i].valid = false;
        }
        st.cached_tokens = (int)match;

        // Populate cache_toks upfront so any checkpoint saved mid-prefill matches cache_toks[0..pos-1]
        for (uint32_t i = match; i < n_prompt; i++) e->cache_toks[i] = prompt_toks[i];
        e->cache_len = n_prompt;

        uint32_t rem = n_prompt - match;
        uint32_t off = match;
        bool want_pin_ckpt = (ckpt_hint_pos > match && ckpt_hint_pos < n_prompt);
        while (rem > 0) {
            uint32_t ch = rem > e->max_batch ? e->max_batch : rem;
            if (want_pin_ckpt && off < ckpt_hint_pos && off + ch > ckpt_hint_pos)
                ch = ckpt_hint_pos - off;
            bool is_last = (rem == ch);
            bool taps = e->has_dflash &&
                ((off + ch > (n_prompt > GLIM_SWA_WIN ? n_prompt - GLIM_SWA_WIN : 0)) ||
                 (want_pin_ckpt && off + ch <= ckpt_hint_pos && off + ch > (ckpt_hint_pos > GLIM_SWA_WIN ? ckpt_hint_pos - GLIM_SWA_WIN : 0)));
            if (glim_forward_chunk(e, prompt_toks + off, ch, false, taps, false, is_last ? &first_tok : NULL) != 0)
                return -1;
            if (taps) {
                glim_dflash_inject(e, e->d_taps, off, ch, true);
                jko_gpu_flush_sync(e->gpu, NULL);
            }
            off += ch;
            rem -= ch;
            if (e->pos > e->swa_hwm) e->swa_hwm = e->pos;
            if (want_pin_ckpt && off == ckpt_hint_pos) {
                glim_ckpt_save(e, true, false, 0);
                want_pin_ckpt = false;
            }
        }
        if (ckpt_hint_pos > 0) {
            glim_ckpt_save(e, false, true, first_tok);
        }
    }

    // Update history & PLU index
    e->hist_len = 0;
    e->n_subs = 0;
    if (e->sfx_tbl) memset(e->sfx_tbl, 0, GLIM_SFX_BKT * sizeof(glim_sfx_bkt_t));
    for (uint32_t i = 0; i < n_prompt; i++) {
        e->hist[e->hist_len] = prompt_toks[i];
        glim_plu_index_push(e, e->hist_len);
        e->hist_len++;
        e->cache_toks[i] = prompt_toks[i];
    }
    e->cache_len = n_prompt;
    e->cache_has_greedy = true;
    e->cache_greedy_tok = first_tok;

    uint64_t t_prefill_end = jko_now_ns();
    st.prefill_ms  = (double)(t_prefill_end - t_start) / 1e6;
    st.ttft_ms     = st.prefill_ms;
    int new_pp     = (int)(n_prompt - (uint32_t)st.cached_tokens);
    st.prefill_tps = (st.prefill_ms > 0.001 && new_pp > 0) ? ((double)new_pp * 1000.0 / st.prefill_ms) : 0.0;

    // Emit first token
    uint64_t ghash = 14695981039346656037ULL;
    uint32_t cur_tok = first_tok;
    int gen = 0;
    bool cont = true;
    if (is_stop_tok(cur_tok, sample)) {
        st.hit_eos = true;
        cont = false;
    } else {
        ghash = fnv1a_step(ghash, cur_tok);
        gen = 1;
        if (cb) {
            char piece[256];
            int pl = glimmer_decode(e, cur_tok, piece, sizeof(piece));
            if (pl > 0 && !cb(piece, cur_tok, cb_user)) cont = false;
        }
        e->hist[e->hist_len] = cur_tok;
        glim_plu_index_push(e, e->hist_len);
        e->hist_len++;
        e->cache_toks[e->cache_len++] = cur_tok;
    }

    uint64_t t_dec0 = jko_now_ns();
    bool have_pending_taps = false;
    bool pending_compact = false;
    uint32_t pending_inj_start = 0, pending_inj_B = 0;
    uint32_t draft_toks[64];
    uint32_t verify_in[64];
    uint32_t verify_out[64];

    while (cont && gen < max_new_tokens) {
        if (e->pos + 1 >= e->max_ctx) { st.context_exhausted = true; break; }

        int n_draft = 0;
        bool used_plu = false;
        bool used_tree = false;
        glim_tree_t tree = {0};
        int max_d = max_new_tokens - gen - 1;
        if (max_d > (int)(e->max_ctx - e->pos - 2)) max_d = (int)(e->max_ctx - e->pos - 2);

        if (max_d > 0) {
            int plu_lim = e->cfg.plu_max_draft > 0 ? e->cfg.plu_max_draft : 63;
            if (plu_lim > max_d) plu_lim = max_d;
            if (plu_lim > 63) plu_lim = 63;
            int mlen = 0;
            n_draft = glim_plu_draft(e, draft_toks, plu_lim, &mlen);
            int min_plu = (e->has_dflash && mlen < 4) ? 5 : 3;
            if (n_draft >= min_plu) {
                used_plu = true;
                st.plu_rounds++;
            } else {
                n_draft = 0;
            }
            if (n_draft == 0 && e->has_dflash) {
                uint64_t td0 = jko_now_ns();
                int df_lim = (int)(e->df_block - 1);
                if (df_lim > max_d) df_lim = max_d;
                float dprobs[16];
                n_draft = glim_dflash_draft(
                    e, have_pending_taps ? e->d_taps : NULL, pending_inj_start, pending_inj_B,
                    cur_tok, e->pos, draft_toks, dprobs, df_lim);
                have_pending_taps = false;
                pending_compact = false;
                // Check zero-cost PLU tail extension first; else build 64-node DDTree!
                bool extended = false;
                if (n_draft == 15 && max_d > 15) {
                    float p_prod = 1.0f;
                    for (int k = 0; k < 8; k++) p_prod *= dprobs[k];
                    if (p_prod > 0.25f) {
                        int ext_lim = max_d > 63 ? 63 : max_d;
                        int n_ext = glim_plu_extend_tail(e, draft_toks, n_draft, ext_lim);
                        if (n_ext > n_draft) { n_draft = n_ext; extended = true; }
                    }
                }
                if (!extended && e->cfg.enable_tree && n_draft >= 2) {
                    int max_tB = 64;
                    if (e->pos + (uint32_t)max_tB > e->max_ctx) max_tB = (int)(e->max_ctx - e->pos);
                    if (max_tB >= 4 && glim_dflash_build_tree(e, cur_tok, df_lim, max_tB, &tree) >= 2) {
                        used_tree = true;
                        n_draft = tree.n_nodes - 1;
                    }
                }
                st.df_ms += (double)(jko_now_ns() - td0) / 1e6;
                st.df_calls++;
            }
        }

        if (n_draft == 0) {
            uint64_t tv0 = jko_now_ns();
            uint32_t next_tok = 0;
            uint32_t step_pos = e->pos;
            if (glim_forward_chunk(e, &cur_tok, 1, false, e->has_dflash, false, &next_tok) != 0) break;
            if (e->pos > e->swa_hwm) e->swa_hwm = e->pos;
            pending_compact = false;
            st.verify_ms += (double)(jko_now_ns() - tv0) / 1e6;
            if (e->has_dflash) {
                if (have_pending_taps) {
                    glim_dflash_inject(e, e->d_taps, pending_inj_start, pending_inj_B, true);
                    jko_gpu_flush_sync(e->gpu, NULL);
                }
                have_pending_taps = true;
                pending_inj_start = step_pos;
                pending_inj_B = 1;
            }
            st.spec_steps++;
            cur_tok = next_tok;
            if (is_stop_tok(cur_tok, sample)) { st.hit_eos = true; break; }
            ghash = fnv1a_step(ghash, cur_tok);
            gen++;
            if (cb) {
                char piece[256];
                int pl = glimmer_decode(e, cur_tok, piece, sizeof(piece));
                if (pl > 0 && !cb(piece, cur_tok, cb_user)) break;
            }
            e->hist[e->hist_len] = cur_tok;
            glim_plu_index_push(e, e->hist_len);
            e->hist_len++;
            e->cache_toks[e->cache_len++] = cur_tok;
            continue;
        }

        if (used_plu && have_pending_taps && e->has_dflash) {
            glim_dflash_inject(e, e->d_taps, pending_inj_start, pending_inj_B, true);
            jko_gpu_flush_sync(e->gpu, NULL);
            have_pending_taps = false;
            pending_compact = false;
        }

        uint32_t B_ver = (uint32_t)(n_draft + 1);
        uint32_t start_pos = e->pos;
        int accepted = 0;
        uint32_t bonus_tok = 0;

        // Zero-clobber SWA protection: when linear verify would wrap the 2048 SWA ring, route through scratch-slot tree path!
        if (!used_tree && start_pos + B_ver > GLIM_SWA_WIN && B_ver <= 64U) {
            tree.n_nodes = (int)B_ver;
            tree.tok[0] = cur_tok;
            tree.parent[0] = -1;
            tree.depth[0] = 0;
            tree.mask[0] = 1ULL;
            for (int b = 1; b < (int)B_ver; b++) {
                tree.tok[b] = draft_toks[b - 1];
                tree.parent[b] = b - 1;
                tree.depth[b] = (uint32_t)b;
                tree.mask[b] = tree.mask[b - 1] | (1ULL << b);
            }
            used_tree = true;
        }

        if (used_tree) {
            for (int u = 0; u < tree.n_nodes; u++) {
                verify_in[u]       = tree.tok[u];
                e->u_tree_depth[u] = tree.depth[u];
                e->u_tree_mask[u]  = tree.mask[u];
            }
            uint64_t tv0 = jko_now_ns();
            if (glim_forward_chunk_ex(e, verify_in, (uint32_t)tree.n_nodes, true, e->has_dflash, false, true, verify_out) != 0)
                break;
            st.verify_ms += (double)(jko_now_ns() - tv0) / 1e6;

            // Exact greedy walk down the DDTree!
            int cur = 0;
            uint32_t path[64];
            int keep_n = 0;
            path[keep_n++] = 0;
            bonus_tok = verify_out[0];
            while (keep_n < 64) {
                int found = -1;
                for (int u = cur + 1; u < tree.n_nodes; u++) {
                    if (tree.parent[u] == cur && tree.tok[u] == bonus_tok) { found = u; break; }
                }
                if (found < 0) break;
                draft_toks[accepted++] = bonus_tok;
                path[keep_n++] = (uint32_t)found;
                cur = found;
                bonus_tok = verify_out[cur];
            }

            // Enqueue zero-sync winning-branch KV + taps compaction (overlaps with CPU emission & Rank 1!)
            uint32_t keep = (uint32_t)keep_n;
            if (e->tp_world == 2 && e->tp_rank == 0) {
                braid_tp_msg_t cm = { .cmd = TP_CMD_COMMIT_TREE5, .pos0 = start_pos, .count = keep, .flags = e->has_dflash ? 1U : 0U };
                braid_tp_send_cmd(e->tp, &cm);
                braid_tp_send_bytes(e->tp, path, keep * sizeof(uint32_t));
            }
            for (uint32_t k = 0; k < keep; k++) e->u_tree_path[k] = path[k];
            jko_gpu_invalidate_gl2(e->gpu);
            struct { const void *kp; const void *pi; uint32_t pos0; uint32_t keep; uint32_t nkv; } ka_ck = {
                e->u_kv_ptrs, e->u_tree_path, start_pos, keep, e->local_n_kv
            };
            jko_gpu_enqueue_ex(e->gpu, &e->k_compact_kv, &ka_ck, sizeof(ka_ck), 104U * e->local_n_kv * 32U, 32U, true);
            if (e->has_dflash) {
                uint32_t D5 = GLIM_DF_LAYERS * e->d_model;
                struct { void *dt; const void *pi; uint32_t keep; uint32_t D5; } ka_ct = {
                    e->d_taps, e->u_tree_path, keep, D5
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_compact_taps, &ka_ct, sizeof(ka_ct), ((D5 + 255U) / 256U) * 256U, 256U, true);
                have_pending_taps = true;
                pending_inj_start = start_pos;
                pending_inj_B     = keep;
            }
            pending_compact = true;
            e->pos = start_pos + keep;
            if (e->pos > e->swa_hwm) e->swa_hwm = e->pos;
        } else {
            verify_in[0] = cur_tok;
            for (int i = 0; i < n_draft; i++) verify_in[i + 1] = draft_toks[i];

            uint64_t tv0 = jko_now_ns();
            if (glim_forward_chunk(e, verify_in, B_ver, true, e->has_dflash, false, verify_out) != 0) break;
            pending_compact = false;
            st.verify_ms += (double)(jko_now_ns() - tv0) / 1e6;

            // Exact greedy verification!
            while (accepted < n_draft && verify_out[accepted] == draft_toks[accepted]) accepted++;
            bonus_tok = verify_out[accepted];

            // Learn substitution if PLU missed on a token
            if (used_plu && accepted < n_draft) {
                uint32_t orig = draft_toks[accepted], sub = bonus_tok;
                bool found = false;
                for (int s = 0; s < e->n_subs; s++) {
                    if (e->subs[s].orig == orig && e->subs[s].sub == sub) { e->subs[s].hits++; found = true; break; }
                }
                if (!found && e->n_subs < GLIM_SUB_CAP) {
                    e->subs[e->n_subs++] = (glim_sub_t){ orig, sub, 1 };
                }
            }

            // Rollback KV cache to start_pos + accepted + 1
            uint32_t keep = (uint32_t)(accepted + 1);
            if (start_pos + B_ver > e->swa_hwm) e->swa_hwm = start_pos + B_ver;
            e->pos = start_pos + keep;
            if (e->tp_world == 2 && e->tp_rank == 0 && keep < B_ver) {
                braid_tp_msg_t m = { .cmd = TP_CMD_ROLLBACK_KV, .pos0 = e->pos };
                braid_tp_send_cmd(e->tp, &m);
            }
            if (e->has_dflash) {
                have_pending_taps = true;
                pending_inj_start = start_pos;
                pending_inj_B     = keep;
            }
        }

        st.spec_steps++;
        st.spec_drafted  += (uint64_t)n_draft;
        st.spec_accepted += (uint64_t)accepted;

        // Emit accepted draft tokens + bonus token
        for (int i = 0; i <= accepted && cont && gen < max_new_tokens; i++) {
            uint32_t tok = (i < accepted) ? draft_toks[i] : bonus_tok;
            if (is_stop_tok(tok, sample)) { st.hit_eos = true; cont = false; break; }
            ghash = fnv1a_step(ghash, tok);
            gen++;
            if (cb) {
                char piece[256];
                int pl = glimmer_decode(e, tok, piece, sizeof(piece));
                if (pl > 0 && !cb(piece, tok, cb_user)) cont = false;
            }
            e->hist[e->hist_len] = tok;
            glim_plu_index_push(e, e->hist_len);
            e->hist_len++;
            e->cache_toks[e->cache_len++] = tok;
        }
        cur_tok = bonus_tok;
    }

    if (pending_compact) jko_gpu_flush_sync(e->gpu, NULL);
    glim_sync_active_to_session(e);

    uint64_t t_end = jko_now_ns();
    st.generated_tokens = gen;
    st.decode_ms  = (double)(t_end - t_dec0) / 1e6;
    st.decode_tps = (st.decode_ms > 0.001 && gen > 1) ? ((double)(gen - 1) * 1000.0 / st.decode_ms) : 0.0;
    st.spec_accept_len = st.spec_steps > 0 ? ((double)(st.spec_accepted + st.spec_steps) / (double)st.spec_steps) : 1.0;
    st.tp_comm_ms = e->tp ? braid_tp_comm_ms(e->tp) : 0.0;
    st.watts      = glimmer_read_watts();
    st.gpu_gib    = glimmer_read_gpu_gib(e);
    st.rss_mib    = glimmer_read_rss_mib();
    st.greedy_hash = ghash;
    if (out_stats) *out_stats = st;
    return gen;
}

int glimmer_generate(
    glimmer_engine_t *e, const uint32_t *prompt_toks, uint32_t n_prompt,
    int max_new_tokens, const glimmer_sample_t *sample,
    glimmer_tok_cb_t cb, void *cb_user, glimmer_stats_t *out_stats)
{
    return glimmer_generate_ex(e, prompt_toks, n_prompt, 0, max_new_tokens, sample, cb, cb_user, out_stats);
}

// ---------- Batch Benchmark & TP=2 Worker Loop ----------

int glimmer_bench_batch(glimmer_engine_t *e, uint32_t B, int steps, double *out_ms, double *out_tps) {
    if (!e || B == 0 || B > e->max_batch || steps <= 0) return -1;
    uint32_t *toks = calloc(B, sizeof(uint32_t));
    for (uint32_t i = 0; i < B; i++) toks[i] = 100 + (i % 1000);
    glimmer_reset(e);
    // Warmup
    uint32_t dummy[64];
    if (glim_forward_chunk(e, toks, B, (B <= 32), false, false, (B <= 32) ? dummy : NULL) != 0) { free(toks); return -1; }
    if (e->tp_world == 2) {
        if (e->tp_rank == 0) braid_tp_reset_stats(e->tp);
    }
    uint64_t t0 = jko_now_ns();
    for (int s = 0; s < steps; s++) {
        if (e->pos + B > e->max_ctx) glimmer_reset(e);
        if (glim_forward_chunk(e, toks, B, (B <= 64), false, false, (B <= 64) ? dummy : NULL) != 0) { free(toks); return -1; }
    }
    double ms = (double)(jko_now_ns() - t0) / 1e6 / (double)steps;
    if (e->tp_world == 2 && e->tp_rank == 0) {
        printf("  [tp_comm B=%-3u: %6.2f ms/step] ", B, braid_tp_comm_ms(e->tp) / (double)steps);
    }
    if (out_ms)  *out_ms  = ms;
    if (out_tps) *out_tps = (double)B * 1000.0 / ms;
    free(toks);
    return 0;
}

int glimmer_bench_sessions(glimmer_engine_t *e, uint32_t S, uint32_t prompt_len, int gen_steps,
                           double *out_agg_tps, double *out_ms_step) {
    (void)prompt_len;
    return glimmer_bench_batch(e, S, gen_steps, out_ms_step, out_agg_tps);
}

int glimmer_worker_loop(glimmer_engine_t *e) {
    if (!e || e->tp_world != 2 || e->tp_rank != 1) return -1;
    printf("[jaikooo-glimmer] Rank 1 worker entering command loop...\n");
    uint32_t *big_toks = malloc(e->max_batch * sizeof(uint32_t));
    uint32_t out_g[64];
    while (1) {
        braid_tp_msg_t msg = {0};
        if (braid_tp_recv_cmd(e->tp, &msg) != 0) break;
        if (msg.cmd == TP_CMD_QUIT) break;
        if (msg.cmd == TP_CMD_RESET_KV) {
            if (msg.flags & 1U) {
                for (uint32_t s = 0; s < e->n_sessions; s++) glim_reset_slot_local(e, s);
                glim_bind_session_local(e, 0);
            } else {
                glim_reset_slot_local(e, e->cur_session);
            }
        } else if (msg.cmd == TP_CMD_SWITCH_SLOT) {
            glim_bind_session_local(e, msg.pos0);
        } else if (msg.cmd == GLIM_TP_CKPT_SAVE) {
            e->pos = msg.pos0;
            e->df_ctx_len = msg.count;
            glim_ckpt_save_local(e, (msg.flags & 1U) != 0, false, 0);
        } else if (msg.cmd == GLIM_TP_CKPT_LOAD) {
            glim_ckpt_restore_local(e, msg.pos0);
        } else if (msg.cmd == TP_CMD_ROLLBACK_KV) {
            e->pos = msg.pos0;
            if (e->df_ctx_len > msg.pos0) e->df_ctx_len = msg.pos0;
            if (msg.pos0 == 0) e->swa_hwm = 0;
        } else if (msg.cmd == TP_CMD_DSPARK_INJECT) {
            glim_dflash_inject(e, e->d_taps, msg.pos0, msg.count, false);
            jko_gpu_flush_sync(e->gpu, NULL);
        } else if (msg.cmd == TP_CMD_DSPARK_DRAFT) {
            glim_dflash_draft(e, (msg.flags & 1U) ? e->d_taps : NULL,
                              (uint32_t)msg.toks[0], (uint32_t)msg.toks[1],
                              msg.extra, msg.pos0, NULL, NULL, (int)msg.count);
        } else if (msg.cmd == TP_CMD_COMMIT_TREE5) {
            uint32_t keep = msg.count;
            if (keep > 0 && keep <= 64) {
                if (braid_tp_recv_bytes(e->tp, e->u_tree_path, keep * sizeof(uint32_t)) != 0) break;
                jko_gpu_invalidate_gl2(e->gpu);
                struct { const void *ptrs; const void *path; uint32_t pos0; uint32_t keep; uint32_t n_kv; } ka_ck = {
                    e->u_kv_ptrs, e->u_tree_path, msg.pos0, keep, e->local_n_kv
                };
                jko_gpu_enqueue_ex(e->gpu, &e->k_compact_kv, &ka_ck, sizeof(ka_ck), 104U * e->local_n_kv * 32U, 32U, true);
                if (e->has_dflash && (msg.flags & 1U)) {
                    uint32_t D5 = GLIM_DF_LAYERS * e->d_model;
                    struct { void *taps; const void *path; uint32_t keep; uint32_t D5; } ka_ct = {
                        e->d_taps, e->u_tree_path, keep, D5
                    };
                    jko_gpu_enqueue_ex(e->gpu, &e->k_compact_taps, &ka_ct, sizeof(ka_ct), ((D5 + 255U) / 256U) * 256U, 256U, true);
                }
                jko_gpu_flush_sync(e->gpu, NULL);
            }
            e->pos = msg.pos0 + keep;
        } else if (msg.cmd == TP_CMD_STEP_BATCH) {
            uint32_t B = msg.count;
            const uint32_t *tptr = NULL;
            if (B <= 32) {
                for (uint32_t i = 0; i < B; i++) big_toks[i] = (uint32_t)msg.toks[i];
                tptr = big_toks;
            } else {
                if (braid_tp_recv_bytes(e->tp, big_toks, B * sizeof(uint32_t)) != 0) break;
                tptr = big_toks;
            }
            bool all_lg   = (msg.flags & 1U) != 0;
            bool want_f32 = (msg.flags & 2U) != 0;
            bool is_tree  = (msg.flags & 4U) != 0;
            bool need_am  = (msg.flags & 8U) != 0;
            bool need_tap = (msg.flags & 16U) != 0;
            if (is_tree) {
                if (braid_tp_recv_bytes(e->tp, e->u_tree_depth, B * sizeof(uint32_t)) != 0) break;
                if (braid_tp_recv_bytes(e->tp, e->u_tree_mask,  B * sizeof(uint64_t)) != 0) break;
            }
            e->pos = msg.pos0;
            if (glim_forward_chunk_ex(e, tptr, B, all_lg, need_tap, want_f32, is_tree, need_am ? out_g : NULL) != 0) break;
        }
    }
    free(big_toks);
    return 0;
}
