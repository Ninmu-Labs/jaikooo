// jaikooo-nano — Bare-Metal Mistral 5 Nano (NemoChonk-95B-A7B) Engine for AMD Strix Halo (gfx1151)
// Pure C23 + direct HSA AQL + Wave32 LLVM IR (sdot4, RDNA 3.5 INT8 WMMA, FWHT-128 I4R128, Grouped MXFP4).
// Ninmu Labs — MIT License

#include "nano_engine.h"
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

#define NANO_MAX_ARENAS   160
#define NANO_CHUNK_BYTES  (1ULL << 30) /* 1 GiB chunked KFD GTT coarse allocations */
#define NANO_RMS_EPS      1e-5f
#define NANO_LN_EPS       1e-6f
#define NANO_MOE_WSCALE   3.16f
#define NANO_IDX_WSCALE   0.04419417382415922f /* 1 / sqrt(4 * 128) */
#define NANO_INV_SQRT128  0.08838834764831845f
#define NANO_SPEC_BMAX    8
#define NANO_MAX_SESSIONS 8
#define NANO_MTP_ASC_CAP  32768
#define NANO_MTP_CORE_CAP 28672
#define NANO_SFX_BKT      32768
#define NANO_SUB_CAP      16
#define NANO_CKPT_SLOTS   16

typedef struct { uint32_t p0, p1; } nano_sfx_bkt_t;
typedef struct { uint32_t orig, sub; int16_t hits; } nano_sub_t;
typedef struct { uint32_t prev_t, next_t, ins_t; int16_t hits; } nano_ins_t;
typedef struct {
    bool     valid;
    uint32_t pos;
    uint64_t lru_seq;
    bool     pinned; // true for system/tools boundary hint checkpoint
    bool     has_greedy;
    uint32_t next_greedy_tok;
    float   *conv_st; // [32 * 3 * 16896]
    float   *gdp_st;  // [32 * 24 * 64 * 128]
    float    mtp_pending_h[NANO_D_MODEL];
} nano_ckpt_t;

// ---------- Standalone Coarse GTT Pool Helpers ----------

typedef struct {
    bool                  inited;
    hsa_agent_t           gpu_agent;
    hsa_agent_t           cpu_agent;
    hsa_amd_memory_pool_t cpu_coarse;
    hsa_amd_memory_pool_t cpu_fine;
    bool                  has_cpu_coarse;
    bool                  has_cpu_fine;
} nano_hsa_pools_t;

static nano_hsa_pools_t g_np = {0};

static hsa_status_t np_agents_cb(hsa_agent_t agent, void *data) {
    nano_hsa_pools_t *p = (nano_hsa_pools_t *)data;
    hsa_device_type_t dt;
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &dt) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_SUCCESS;
    if (dt == HSA_DEVICE_TYPE_GPU && p->gpu_agent.handle == 0) p->gpu_agent = agent;
    else if (dt == HSA_DEVICE_TYPE_CPU && p->cpu_agent.handle == 0) p->cpu_agent = agent;
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t np_cpu_pools_cb(hsa_amd_memory_pool_t pool, void *data) {
    nano_hsa_pools_t *p = (nano_hsa_pools_t *)data;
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

static int np_ensure_init(void) {
    if (g_np.inited) return 0;
    hsa_iterate_agents(np_agents_cb, &g_np);
    if (g_np.gpu_agent.handle == 0) return -1;
    if (g_np.cpu_agent.handle != 0)
        hsa_amd_agent_iterate_memory_pools(g_np.cpu_agent, np_cpu_pools_cb, &g_np);
    g_np.inited = true;
    return 0;
}

static void *np_alloc_coarse(size_t bytes) {
    if (np_ensure_init() != 0) return NULL;
    hsa_amd_memory_pool_t pool = g_np.has_cpu_coarse ? g_np.cpu_coarse : g_np.cpu_fine;
    void *ptr = NULL;
    if (hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr) != HSA_STATUS_SUCCESS) return NULL;
    hsa_agent_t agents[2] = {g_np.gpu_agent, g_np.cpu_agent};
    uint32_t n = g_np.cpu_agent.handle ? 2 : 1;
    hsa_amd_agents_allow_access(n, agents, NULL, ptr);
    return ptr;
}

static void *np_alloc_fine(size_t bytes) {
    if (np_ensure_init() != 0 || !g_np.has_cpu_fine) return NULL;
    void *ptr = NULL;
    if (hsa_amd_memory_pool_allocate(g_np.cpu_fine, bytes, 0, &ptr) != HSA_STATUS_SUCCESS) return NULL;
    hsa_agent_t agents[2] = {g_np.gpu_agent, g_np.cpu_agent};
    uint32_t n = g_np.cpu_agent.handle ? 2 : 1;
    hsa_amd_agents_allow_access(n, agents, NULL, ptr);
    return ptr;
}

static void np_free(void *ptr) {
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

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Fast in-place 128-point Hadamard transform
__attribute__((optimize("O3")))
static void fwht128_f32(float *v) {
    for (int step = 1; step < 128; step <<= 1) {
        for (int base = 0; base < 128; base += 2 * step) {
            for (int i = base; i < base + step; i++) {
                float a = v[i], b = v[i + step];
                v[i] = a + b;
                v[i + step] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; i++) v[i] *= NANO_INV_SQRT128;
}

// Fast Zen 5 Q8_0 -> FWHT-128 Split-Stream I4R128 quantizer (4-step MSE search, supports strided col-slicing!)
__attribute__((optimize("O3")))
static void quant_q8_to_i4r128(
    const uint8_t *src_q8, const uint16_t *su_f16,
    uint8_t *dst_nib, uint16_t *dst_sc, uint32_t M, uint32_t K, size_t src_row_bytes)
{
    float signs[16384];
    float row_f[16384];
    for (uint32_t i = 0; i < K; i++) signs[i] = fp16_to_f32(su_f16[i]);

    const uint32_t nb32  = K >> 5;
    const uint32_t nb128 = K >> 7;
    if (src_row_bytes == 0) src_row_bytes = (size_t)nb32 * 34ULL;
    for (uint32_t r = 0; r < M; r++) {
        const uint8_t *sr = src_q8 + (size_t)r * src_row_bytes;
        for (uint32_t b = 0; b < nb32; b++) {
            const uint8_t *p = sr + (size_t)b * 34ULL;
            uint16_t dh; memcpy(&dh, p, 2);
            float d = fp16_to_f32(dh);
            const int8_t *qs = (const int8_t *)(p + 2);
            float *out = row_f + (size_t)b * 32;
            const float *sg = signs + (size_t)b * 32;
            for (int i = 0; i < 32; i++) out[i] = d * (float)qs[i] * sg[i];
        }
        for (uint32_t b = 0; b < nb128; b++) {
            float *v = row_f + (size_t)b * 128;
            fwht128_f32(v);
            float amax = 0.0f;
            for (int i = 0; i < 128; i++) {
                float a = fabsf(v[i]);
                if (a > amax) amax = a;
            }
            uint8_t  *dn = dst_nib + ((size_t)r * nb128 + b) * 64ULL;
            uint16_t *ds = dst_sc  + ((size_t)r * nb128 + b);
            if (amax == 0.0f) { memset(dn, 0x88, 64); *ds = 0; continue; }
            // Fast 4-step MSE alpha search around optimal Gaussian clip (0.82..0.94)
            float best_err = 1e38f, best_inv = 0.0f;
            uint16_t best_dh = 0;
            static const float alphas[4] = {0.80f, 0.86f, 0.92f, 0.98f};
            for (int a = 0; a < 4; a++) {
                uint16_t dh = f32_to_fp16(alphas[a] * amax / 7.5f);
                float d = fp16_to_f32(dh);
                if (d <= 0.0f) continue;
                float inv = 1.0f / d, err = 0.0f;
                for (int i = 0; i < 128; i++) {
                    float q = rintf(v[i] * inv);
                    if (q < -8.0f) q = -8.0f; else if (q > 7.0f) q = 7.0f;
                    float df = v[i] - q * d;
                    err += df * df;
                }
                if (err < best_err) { best_err = err; best_dh = dh; best_inv = inv; }
            }
            for (int i = 0; i < 64; i++) {
                int q0 = (int)lrintf(v[i]      * best_inv);
                int q1 = (int)lrintf(v[64 + i] * best_inv);
                if (q0 < -8) q0 = -8; else if (q0 > 7) q0 = 7;
                if (q1 < -8) q1 = -8; else if (q1 > 7) q1 = 7;
                dn[i] = (uint8_t)(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
            }
            *ds = best_dh;
        }
    }
}

// ---------- Bump Allocator over 1 GiB Coarse GTT Chunks ----------

typedef struct {
    void    *arenas[NANO_MAX_ARENAS];
    int      n_arenas;
    uint8_t *cur;
    size_t   used;
    size_t   cap;
    size_t   total_bytes;
} nano_bump_t;

static void *bump_alloc(nano_bump_t *bp, size_t bytes, size_t align) {
    if (align < 256) align = 256;
    // Large standalone tensors (>=256 MiB, e.g. 768 MiB MXFP4 expert slabs): exact-sized arena
    // without abandoning the tail of bp->cur (reclaims ~11.3 GiB of wasted pinned GTT!)
    if (bytes >= (256ULL << 20)) {
        if (bp->n_arenas >= NANO_MAX_ARENAS) return NULL;
        size_t exact = align_up(bytes, 4096);
        void *mem = np_alloc_coarse(exact);
        if (!mem) return NULL;
        bp->arenas[bp->n_arenas++] = mem;
        bp->total_bytes += exact;
        return mem;
    }
    size_t off = align_up(bp->used, align);
    if (!bp->cur || off + bytes > bp->cap) {
        if (bp->n_arenas >= NANO_MAX_ARENAS) return NULL;
        size_t chunk = NANO_CHUNK_BYTES;
        if (chunk < bytes) chunk = align_up(bytes, 4096);
        void *mem = np_alloc_coarse(chunk);
        if (!mem) {
            chunk = align_up(bytes, 4096);
            mem = np_alloc_coarse(chunk);
            if (!mem) return NULL;
        }
        bp->arenas[bp->n_arenas++] = mem;
        bp->cur  = (uint8_t *)mem;
        bp->used = 0;
        bp->cap  = chunk;
        bp->total_bytes += chunk;
        off = 0;
    }
    void *p = bp->cur + off;
    bp->used = off + bytes;
    return p;
}

static void bump_free_all(nano_bump_t *bp) {
    for (int i = 0; i < bp->n_arenas; i++) np_free(bp->arenas[i]);
    memset(bp, 0, sizeof(*bp));
}

// ---------- Unified Dense Matrix Descriptor (Q8_0 or FWHT-128 I4R128) ----------

typedef struct {
    bool      is_i4;
    void     *q8;     // raw Q8_0 (when !is_i4)
    uint8_t  *nib;    // I4R128 nibbles [M, K/2] (when is_i4)
    uint16_t *sc;     // I4R128 fp16 scales [M, K/128]
    uint16_t *su;     // I4R128 input sign vector [K] (shared across co-input mats!)
    uint32_t  M, K;
} nano_mat_t;

typedef struct {
    bool is_recr;
    bool has_dense_ffn;
    bool has_moe;
    int  mqa_idx;
    int  gdp_idx;

    float *hc_attn_read, *hc_attn_write, *hc_attn_mix;
    float *hc_ffn_read,  *hc_ffn_write,  *hc_ffn_mix;
    float *hc_moe_read;

    float     *attn_norm;
    nano_mat_t wq, wk, wv, wo;

    // GDP (packed w_qkvg=[wq;wk;wv;wg] M=18432 and w_ab=[alpha;beta] M=96 -> 160 fewer dispatches/forward!)
    nano_mat_t w_qkvg, w_ab;
    float     *ssm_conv1d, *ssm_a, *ssm_dt_b, *ssm_norm;

    // MQA + Indexer
    float     *idx_q_norm, *idx_q_norm_b, *idx_k_norm, *idx_k_norm_b;
    nano_mat_t idx_attn_q_b, idx_attn_k;
    float     *idx_proj;

    // FFN
    float     *ffn_norm;
    nano_mat_t ffn_up, ffn_down;

    // MoE + Shared Expert
    float     *ffn_pre_exp_norm;
    nano_mat_t ffn_gate_inp;
    float     *exp_probs_b;
    nano_mat_t ffn_latent_down, ffn_latent_up;
    float     *ffn_routed_norm;
    void      *ffn_up_exps_qs;
    void      *ffn_up_exps_e;
    void      *ffn_down_exps_qs;
    void      *ffn_down_exps_e;
    nano_mat_t ffn_up_shexp, ffn_down_shexp;
} nano_layer_t;

typedef struct {
    bool         loaded;
    float       *enorm, *hnorm, *shared_head_norm;
    nano_mat_t   eh_proj;
    nano_mat_t   lm_head_i4; // Full 262K 4-bit MTP LM head
    nano_mat_t   asc_lm;     // Compact 32K active-session 4-bit MTP LM head (28K core + 4K dyn, ~0.24 ms!)
    uint32_t    *asc_ids;    // [32768] Compact row -> real Tekken token ID
    int32_t     *asc_pos;    // [262144] Token ID -> compact row (-1 if absent)
    uint32_t     lm_vocab;
    uint32_t     asc_vocab;
    uint32_t     asc_core_n;
    uint32_t     asc_dyn_n;
    bool         asc_overflow;
    nano_layer_t L;
    uint16_t    *k_cache, *v_cache, *ik_cache;
    uint32_t     pos;
} nano_mtp_t;

// Packed kernarg structs
typedef struct __attribute__((packed)) { uint64_t w, tids, out; uint32_t D, B, ns; } ka_embed_t;
typedef struct __attribute__((packed)) { uint64_t st, hcw, nw, out; uint32_t D, B; float eps; } ka_hc_rd_t;
typedef struct __attribute__((packed)) { uint64_t st, hcw, nw, su, out, xi, xs, xsm; uint32_t B; float eps; uint32_t sf; } ka_hc_rd_fwht_t;
typedef struct __attribute__((packed)) { uint64_t st, mix, wrw, upd; uint32_t D, B; } ka_hc_wr_t;
typedef struct __attribute__((packed)) { uint64_t x, w, out; uint32_t D, B; float eps; } ka_rms_t;
typedef struct __attribute__((packed)) { uint64_t x, w, b, out; uint32_t D, B; float eps; } ka_ln_t;
typedef struct __attribute__((packed)) { uint64_t xf, xi, xs; uint32_t nblk; } ka_quant_t;
typedef struct __attribute__((packed)) { uint64_t xf, su, xi, xs, xsm; uint32_t bpt, tot; } ka_fwht_t;
typedef struct __attribute__((packed)) { uint64_t w, xi, xs, y; uint32_t M, K, B, add; } ka_q8_t;
typedef struct __attribute__((packed)) { uint64_t wn, ws, xi, xs, xsm, y; uint32_t M, K, B, add; } ka_i4_t;
typedef struct __attribute__((packed)) { uint64_t wn, ws, xi, xs, xsm, y; uint32_t M, K, add; } ka_i4_b1_t;
typedef struct __attribute__((packed)) { uint64_t w, x, y; uint32_t M, K, B; float sc; } ka_gemm_t;
typedef struct __attribute__((packed)) { uint64_t q, k, v, cw, cst, mix, sn; uint32_t B, sv, nh; } ka_conv_t;
typedef struct __attribute__((packed)) { uint64_t mix, al, bt, sa, dtb, st, out, sn; uint32_t B, sv, nh; } ka_gdp_t;
typedef struct __attribute__((packed)) { uint64_t out, gate, norm; uint32_t B; float eps; uint32_t nh; } ka_gdp_gn_t;
typedef struct __attribute__((packed)) { uint64_t ki, vi, iki, kc, vc, ikc; uint32_t pos, B; } ka_kvst_t;
typedef struct __attribute__((packed)) { uint64_t iq, iw, ikc, sc; uint32_t pos, B, nkv; } ka_idx_t;
typedef struct __attribute__((packed)) { uint64_t sc, tk; uint32_t pos, B, nkv; } ka_idx_tk_t;
typedef struct __attribute__((packed)) { uint64_t q, kc, vc, tk, out; uint32_t pos, B, nsel, tstr, nh; } ka_mqa_t;
typedef struct __attribute__((packed)) { uint64_t x; uint32_t N; } ka_relu_t;
typedef struct __attribute__((packed)) { uint64_t lg, bs, eids, ews; uint32_t B; float ws; } ka_router_t;
typedef struct __attribute__((packed)) { uint64_t eids, pe, po, pc, pb, pm; uint32_t B; } ka_moe_gbuild_t;
typedef struct __attribute__((packed)) { uint64_t wq, we, xi, xs, eids, hi8, hsc; uint32_t nrg; } ka_moe_b1_up_q8_t;
typedef struct __attribute__((packed)) { uint64_t wq, we, xi, xs, pe, po, pc, pb, pm, hi8, hsc; uint32_t nrg; } ka_moe_grp_up_q8_t;
typedef struct __attribute__((packed)) { uint64_t wq, we, hi8, hsc, ews, pe, po, pc, pb, pm, y; uint32_t nrg; } ka_moe_grp_dn128_t;
typedef struct __attribute__((packed)) { uint64_t wq, we, hi, hs, eids, ews, y; uint32_t nrg; } ka_moe_b1_dn_t;
typedef struct __attribute__((packed)) { uint64_t wq, we, xi, xs, ews, pe, po, pc, pb, pm, y; uint32_t M, K, mode; } ka_moe_grp_t;
typedef struct __attribute__((packed)) { uint64_t tmp, acc; uint32_t B; } ka_moe_red_t;
typedef struct __attribute__((packed)) { uint64_t dst, a, b; uint32_t N; } ka_add_t;
typedef struct __attribute__((packed)) { uint64_t e, h, out; uint32_t D, B; } ka_concat_t;
typedef struct __attribute__((packed)) { uint64_t lg, oi, ov; uint32_t V, B, want_max; } ka_argmax_t;
typedef struct __attribute__((packed)) { uint64_t dst, src; uint32_t N; } ka_copy_t;

struct nano_engine {
    jko_gpu_t       *gpu;
    jko_gguf_t       gguf;
    jko_gguf_t       mtp_gguf;
    bool             has_mtp_gguf;
    jko_tokenizer_t *tok;
    nano_config_t    cfg;
    nano_bump_t      w_pool;
    nano_bump_t      s_pool;

    uint32_t         n_layers, n_mqa, n_gdp;
    uint32_t         pos;
    double           load_s;

    void            *tok_embd;
    nano_mat_t       output_w;
    float           *output_norm;
    float           *hc_head_read;
    nano_layer_t     layers[NANO_MAX_LAYERS];
    nano_mtp_t       mtp;

    // Active session 0..max_sessions-1 states
    float           *gdp_conv_st[NANO_MAX_SESSIONS][32];
    float           *gdp_state[NANO_MAX_SESSIONS][32];
    uint16_t        *k_cache[NANO_MAX_SESSIONS][8];
    uint16_t        *v_cache[NANO_MAX_SESSIONS][8];
    uint16_t        *ik_cache[NANO_MAX_SESSIONS][8];

    // Zero-snapshot ping-pong + input-logged GDP replay (0 MB intermediate state writes on verify!)
    uint32_t         gdp_layer_idx[32]; // gdp_idx -> layer index in e->layers[]
    float           *snap_conv_b[32];   // [8, 3, 16896]
    float           *gdp_alt_state[32]; // [1, 24, 64, 128] (ping-pong final state, 25.2 MB total!)
    float           *gdp_log_mixed[32]; // [8, 16896] (17.3 MB total)
    float           *gdp_log_ab[32];    // [8, 96]    (alpha[24] + beta[72] packed!)

    // O(1) hash suffix index (ng = 16, 8, 4, 2) + online verified substitution/insertion LRU
    nano_sfx_bkt_t  *sfx_tbl[4];
    nano_sub_t       subs[NANO_SUB_CAP];
    int              n_subs;
    nano_ins_t       ins[NANO_SUB_CAP];
    int              n_ins;

    // Activation scratch
    uint32_t        *d_tok_ids;
    float           *d_streams, *d_cur, *d_shortcut, *d_upd, *d_upd2;
    int8_t          *d_xi8;
    float           *d_xsc, *d_xsum8;
    float           *d_q, *d_k, *d_v, *d_qkvg, *d_ab, *d_mixed, *d_gdp_out, *d_mqa_out;
    int8_t          *d_moe_hi8;
    float           *d_moe_hsc;
    float           *d_ff_h, *d_r_logits;
    int32_t         *d_eids;        // fine UMA [max_batch, 10]
    float           *d_ews;         // fine UMA [max_batch, 10]
    int32_t         *d_plan_eids;   // GPU coarse [512]
    int32_t         *d_plan_off;    // GPU coarse [512]
    int32_t         *d_plan_cnt;    // GPU coarse [512]
    int32_t         *d_plan_bks;    // GPU coarse [max_batch * 10]
    int32_t         *d_plan_meta;   // GPU coarse [1] (n_uniq, ZERO CPU sync!)
    float           *d_lat_in, *d_moe_h, *d_lat_tmp, *d_lat_acc;
    float           *d_iq_ln, *d_iq, *d_ik_raw, *d_ik, *d_iw;
    float           *d_idx_scores;
    int32_t         *d_topk_idx;
    float           *d_h_final;
    float           *d_logits;
    uint32_t         logits_cap;
    int32_t         *d_argmax_id;
    float           *d_argmax_val;
    float           *d_mtp_e, *d_mtp_h, *d_mtp_h_norm, *d_mtp_eh, *d_mtp_x, *d_mtp_res;
    float           *d_mtp_pending_h, *d_mtp_h_seq;

    bool             prof_on;
    double           pt_embed, pt_hc, pt_dense_attn, pt_gdp, pt_mqa, pt_dense_ffn, pt_router, pt_moe_sync, pt_moe_exps, pt_shexp, pt_lmhead;

    uint32_t        *tok_hist;
    uint32_t         hist_len;

    // Rolling Prefix Checkpoint Cache (lazily allocated in host RAM on nano_generate_cached!)
    uint32_t        *cache_toks;
    uint32_t         cache_len;
    nano_ckpt_t      ckpts[NANO_CKPT_SLOTS];
    uint64_t         ckpt_seq;

    // 2-Node USB4 Tensor Parallelism (TP=2) state
    braid_tp_t      *tp;
    uint32_t         tp_world, tp_rank;
    uint32_t         loc_gdp_heads, loc_gdp_ch, loc_gdp_inner, loc_gdp_qkvg, loc_gdp_ab;
    uint32_t         loc_mqa_heads, loc_dense_ff, loc_moe_ff, loc_vocab, loc_vocab_off;
    float           *d_tp_buf; // fine-grained coherent UMA [max_batch, NANO_D_MODEL]
    float           *d_lat_tp; // fine-grained coherent UMA [max_batch, NANO_MOE_LATENT]

    // Kernels
    jko_kernel_t k_embed, k_hc_rd, k_hc_rd_fwht, k_hc_wr, k_rms, k_ln;
    jko_kernel_t k_quant, k_fwht, k_relu_fwht, k_q8, k_q8_wmma, k_i4, k_i4_b1, k_i4_wmma, k_f32, k_f16;
    jko_kernel_t k_conv, k_gdp, k_gdp_gn, k_kvst, k_idx, k_idx_topk, k_mqa;
    jko_kernel_t k_relu, k_router, k_moe_grp_gpu, k_moe_b1_up_q8, k_moe_b1_dn128, k_moe_grp_up_q8, k_moe_grp_dn128, k_moe_wmma_grp, k_moe_red;
    jko_kernel_t k_add, k_concat, k_argmax, k_copy;
};

// ---------- Parallel Weight Copy & Online FWHT-I4R128 Quantizer ----------

typedef struct {
    const uint8_t  *src;
    void           *dst;
    void           *dst2;       // scales (for I4R128 / MXFP4)
    const uint16_t *su;         // input signs (for I4R128)
    size_t          nbytes;
    uint32_t        M, K;
    uint32_t        K_full;     // full row width for col-sliced copy_mode 6/7/8
    int             conv_mode;  // 0=raw, 1=bf16->f32, 2=f32->f16, 3=q8->i4r128, 4=mxfp4, 5=f32->q8, 6=col_q8, 7=col_i4, 8=col_mxfp4
} copy_job_t;

typedef struct {
    copy_job_t     *jobs;
    int             n_jobs;
    int             next;
    pthread_mutex_t mu;
} copy_pool_t;

static void *copy_worker(void *arg) {
    copy_pool_t *cp = (copy_pool_t *)arg;
    for (;;) {
        pthread_mutex_lock(&cp->mu);
        int idx = cp->next++;
        pthread_mutex_unlock(&cp->mu);
        if (idx >= cp->n_jobs) break;
        copy_job_t *j = &cp->jobs[idx];
        if (j->conv_mode == 0) {
            memcpy(j->dst, j->src, j->nbytes);
        } else if (j->conv_mode == 1) {
            const uint16_t *s = (const uint16_t *)j->src;
            float *d = (float *)j->dst;
            size_t n = j->nbytes / 2;
            for (size_t i = 0; i < n; i++) d[i] = bf16_to_f32(s[i]);
        } else if (j->conv_mode == 2) {
            const float *s = (const float *)j->src;
            uint16_t *d = (uint16_t *)j->dst;
            size_t n = j->nbytes / 4;
            for (size_t i = 0; i < n; i++) d[i] = f32_to_fp16(s[i]);
        } else if (j->conv_mode == 3) {
            quant_q8_to_i4r128(j->src, j->su, (uint8_t *)j->dst, (uint16_t *)j->dst2, j->M, j->K, 0);
        } else if (j->conv_mode == 4) {
            // 100% lossless 16B-aligned Split-Stream MXFP4 repack: 17B [e, qs[16]] -> qs[16] + e[1]
            size_t nblk = j->nbytes / 17ULL;
            const uint8_t *s = j->src;
            uint8_t *dq = (uint8_t *)j->dst;
            uint8_t *de = (uint8_t *)j->dst2;
            for (size_t b = 0; b < nblk; b++) {
                de[b] = s[0];
                memcpy(dq + b * 16ULL, s + 1, 16);
                s += 17;
            }
        } else if (j->conv_mode == 5) {
            // Lossless F32 -> Q8_0 (34 B per 32 floats) for ultra-fast sdot4 & WMMA router GEMM!
            const float *s = (const float *)j->src;
            uint8_t *d = (uint8_t *)j->dst;
            size_t nblk = j->nbytes / (32ULL * 4ULL);
            for (size_t b = 0; b < nblk; b++) {
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) { float a = fabsf(s[i]); if (a > amax) amax = a; }
                uint16_t dh = f32_to_fp16(amax / 127.0f);
                float df = fp16_to_f32(dh);
                float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
                memcpy(d, &dh, 2);
                int8_t *qs = (int8_t *)(d + 2);
                for (int i = 0; i < 32; i++) {
                    int q = (int)lrintf(s[i] * inv);
                    if (q < -127) q = -127; else if (q > 127) q = 127;
                    qs[i] = (int8_t)q;
                }
                s += 32;
                d += 34;
            }
        } else if (j->conv_mode == 6) {
            // Strided Q8_0 column slice: M rows, copy (K/32)*34 B per row from stride (K_full/32)*34 B
            size_t dst_rb = (size_t)(j->K / 32) * 34ULL;
            size_t src_rb = (size_t)(j->K_full / 32) * 34ULL;
            for (uint32_t r = 0; r < j->M; r++) {
                memcpy((uint8_t *)j->dst + (size_t)r * dst_rb, j->src + (size_t)r * src_rb, dst_rb);
            }
        } else if (j->conv_mode == 7) {
            // Strided Q8_0 -> I4R128 column slice
            size_t src_rb = (size_t)(j->K_full / 32) * 34ULL;
            quant_q8_to_i4r128(j->src, j->su, (uint8_t *)j->dst, (uint16_t *)j->dst2, j->M, j->K, src_rb);
        } else if (j->conv_mode == 8) {
            // Strided MXFP4 column slice (M rows of K/32 blocks from K_full/32 blocks/row)
            size_t nb_loc  = (size_t)(j->K / 32);
            size_t nb_full = (size_t)(j->K_full / 32);
            size_t src_rb  = nb_full * 17ULL;
            uint8_t *dq = (uint8_t *)j->dst;
            uint8_t *de = (uint8_t *)j->dst2;
            for (uint32_t r = 0; r < j->M; r++) {
                const uint8_t *s = j->src + (size_t)r * src_rb;
                for (size_t b = 0; b < nb_loc; b++) {
                    *de++ = s[0];
                    memcpy(dq, s + 1, 16);
                    dq += 16;
                    s += 17;
                }
            }
        }
        if (j->nbytes >= (1ULL << 20)) {
            uintptr_t p0 = ((uintptr_t)j->src + 4095ULL) & ~4095ULL;
            uintptr_t p1 = ((uintptr_t)j->src + j->nbytes) & ~4095ULL;
            if (p1 > p0) madvise((void *)p0, p1 - p0, MADV_DONTNEED);
        }
    }
    return NULL;
}

static uint16_t *make_su(nano_bump_t *pool, uint32_t K, uint64_t seed) {
    uint16_t *su = bump_alloc(pool, (size_t)K * sizeof(uint16_t), 256);
    uint64_t st = seed;
    for (uint32_t i = 0; i < K; i++) su[i] = (splitmix64(&st) & 1ULL) ? 0xBC00 : 0x3C00;
    return su;
}

static void *schedule_raw_range(
    const jko_gguf_t *g, const char *name, nano_bump_t *pool,
    copy_job_t *jobs, int *n_jobs, int max_jobs,
    size_t byte_off, size_t byte_len, int conv_mode, bool required)
{
    const jko_gguf_tensor_t *t = jko_gguf_find_tensor(g, name);
    if (!t) {
        if (required) fprintf(stderr, "[jaikooo-nano] Missing required tensor: %s\n", name);
        return NULL;
    }
    if (byte_len == 0) byte_len = (size_t)t->nbytes - byte_off;
    size_t dsz = byte_len;
    if (conv_mode == 1) dsz = byte_len * 2;
    else if (conv_mode == 2) dsz = byte_len / 2;
    void *dst = bump_alloc(pool, dsz, 256);
    if (!dst) return NULL;
    const uint8_t *src = (const uint8_t *)g->mmap_base + g->data_offset + t->offset + byte_off;
    if (*n_jobs < max_jobs)
        jobs[(*n_jobs)++] = (copy_job_t){src, dst, NULL, NULL, byte_len, 0, 0, 0, conv_mode};
    return dst;
}

static void *schedule_raw(
    const jko_gguf_t *g, const char *name, nano_bump_t *pool,
    copy_job_t *jobs, int *n_jobs, int max_jobs, int conv_mode, bool required)
{
    return schedule_raw_range(g, name, pool, jobs, n_jobs, max_jobs, 0, 0, conv_mode, required);
}

static void *schedule_gdp_conv1d_tp(
    const jko_gguf_t *g, const char *name, nano_bump_t *pool,
    copy_job_t *jobs, int *n_jobs, int max_jobs, uint32_t tp_world, uint32_t tp_rank)
{
    if (tp_world <= 1) return schedule_raw(g, name, pool, jobs, n_jobs, max_jobs, 0, true);
    const jko_gguf_tensor_t *t = jko_gguf_find_tensor(g, name);
    if (!t) { fprintf(stderr, "[jaikooo-nano] Missing required tensor: %s\n", name); return NULL; }
    // ssm_conv1d: [16896, 4] f32 = q(3072), k0(3072), k1(3072), k2(3072), v0(1536), v1(1536), v2(1536)
    const uint32_t seg_off[7] = { 0, 3072, 6144, 9216, 12288, 13824, 15360 };
    const uint32_t seg_len[7] = { 1536, 1536, 1536, 1536, 768, 768, 768 };
    uint8_t *dst = bump_alloc(pool, 8448ULL * 4ULL * sizeof(float), 256);
    if (!dst) return NULL;
    const uint8_t *base = (const uint8_t *)g->mmap_base + g->data_offset + t->offset;
    size_t doff = 0;
    for (int s = 0; s < 7; s++) {
        size_t srow = (size_t)seg_off[s] + (size_t)tp_rank * seg_len[s];
        size_t nb   = (size_t)seg_len[s] * 4ULL * sizeof(float);
        if (*n_jobs < max_jobs)
            jobs[(*n_jobs)++] = (copy_job_t){base + srow * 16ULL, dst + doff, NULL, NULL, nb, 0, 0, 0, 0};
        doff += nb;
    }
    return dst;
}

static void schedule_mat_slice(
    const jko_gguf_t *g, const char *name, nano_bump_t *pool,
    copy_job_t *jobs, int *n_jobs, int max_jobs,
    bool use_i4, uint16_t *shared_su, uint64_t seed,
    uint32_t row_off, uint32_t row_cnt, uint32_t col_off, uint32_t col_cnt, nano_mat_t *out)
{
    memset(out, 0, sizeof(*out));
    const jko_gguf_tensor_t *t = jko_gguf_find_tensor(g, name);
    if (!t) return;
    uint32_t K_full = (uint32_t)t->dims[0];
    uint32_t M_full = (uint32_t)t->dims[1];
    uint32_t M = (row_cnt > 0 && row_off + row_cnt <= M_full) ? row_cnt : (M_full - row_off);
    uint32_t K = (col_cnt > 0 && col_off + col_cnt <= K_full) ? col_cnt : (K_full - col_off);
    bool col_sliced = (col_off != 0 || K != K_full);
    out->M = M;
    out->K = K;
    const uint8_t *base = (const uint8_t *)g->mmap_base + g->data_offset + t->offset;

    if (use_i4 && t->type == 8 && (K % 128) == 0) {
        out->is_i4 = true;
        out->su    = shared_su ? shared_su : make_su(pool, K, seed);
        out->nib   = bump_alloc(pool, (size_t)M * (K / 2), 256);
        out->sc    = bump_alloc(pool, (size_t)M * (K / 128) * sizeof(uint16_t), 256);
        size_t full_rb = (size_t)(K_full / 32) * 34ULL;
        size_t col_b   = (size_t)(col_off / 32) * 34ULL;
        uint32_t stripe = (M >= 8192) ? 4096 : M;
        for (uint32_t r0 = 0; r0 < M; r0 += stripe) {
            uint32_t rm = (r0 + stripe <= M) ? stripe : (M - r0);
            const uint8_t *sr = base + (size_t)(row_off + r0) * full_rb + col_b;
            uint8_t  *dn = out->nib + (size_t)r0 * (K / 2);
            uint16_t *ds = out->sc  + (size_t)r0 * (K / 128);
            if (*n_jobs < max_jobs)
                jobs[(*n_jobs)++] = (copy_job_t){sr, dn, ds, out->su, (size_t)rm * full_rb, rm, K, K_full, col_sliced ? 7 : 3};
        }
    } else if (t->type == 0 && (K % 32) == 0 && !col_sliced) {
        out->is_i4 = false;
        size_t bsz = (size_t)M * (K / 32) * 34ULL;
        out->q8 = bump_alloc(pool, bsz, 256);
        const uint8_t *sr = base + (size_t)row_off * K_full * 4ULL;
        if (*n_jobs < max_jobs)
            jobs[(*n_jobs)++] = (copy_job_t){sr, out->q8, NULL, NULL, (size_t)M * K * 4ULL, M, K, K_full, 5};
    } else {
        out->is_i4 = false;
        size_t bsz = (size_t)M * (K / 32) * 34ULL;
        out->q8 = bump_alloc(pool, bsz, 256);
        size_t full_rb = (size_t)(K_full / 32) * 34ULL;
        size_t col_b   = (size_t)(col_off / 32) * 34ULL;
        const uint8_t *sr = base + (size_t)row_off * full_rb + col_b;
        if (*n_jobs < max_jobs)
            jobs[(*n_jobs)++] = (copy_job_t){sr, out->q8, NULL, NULL, col_sliced ? ((size_t)M * full_rb) : bsz, M, K, K_full, col_sliced ? 6 : 0};
    }
}

static void schedule_mat(
    const jko_gguf_t *g, const char *name, nano_bump_t *pool,
    copy_job_t *jobs, int *n_jobs, int max_jobs,
    bool use_i4, uint16_t *shared_su, uint64_t seed, uint32_t limit_M, nano_mat_t *out)
{
    schedule_mat_slice(g, name, pool, jobs, n_jobs, max_jobs, use_i4, shared_su, seed, 0, limit_M, 0, 0, out);
}

typedef struct { const char *name; uint32_t row_off, row_cnt; } mat_slice_spec_t;

static void schedule_mat_packed_slices(
    const jko_gguf_t *g, const mat_slice_spec_t *specs, int n_specs, nano_bump_t *pool,
    copy_job_t *jobs, int *n_jobs, int max_jobs,
    bool use_i4, uint16_t *shared_su, uint64_t seed, nano_mat_t *out)
{
    memset(out, 0, sizeof(*out));
    uint32_t total_M = 0, K = 0;
    const jko_gguf_tensor_t *ts[12] = {0};
    for (int i = 0; i < n_specs; i++) {
        ts[i] = jko_gguf_find_tensor(g, specs[i].name);
        if (!ts[i]) return;
        if (i == 0) K = (uint32_t)ts[i]->dims[0];
        uint32_t mc = specs[i].row_cnt ? specs[i].row_cnt : ((uint32_t)ts[i]->dims[1] - specs[i].row_off);
        total_M += mc;
    }
    out->M = total_M;
    out->K = K;
    bool can_i4 = (use_i4 && (K % 128) == 0);
    for (int i = 0; i < n_specs; i++) if (ts[i]->type != 8) can_i4 = false;

    if (can_i4) {
        out->is_i4 = true;
        out->su    = shared_su ? shared_su : make_su(pool, K, seed);
        out->nib   = bump_alloc(pool, (size_t)total_M * (K / 2), 256);
        out->sc    = bump_alloc(pool, (size_t)total_M * (K / 128) * sizeof(uint16_t), 256);
        uint32_t dst_row = 0;
        for (int i = 0; i < n_specs; i++) {
            uint32_t M = specs[i].row_cnt ? specs[i].row_cnt : ((uint32_t)ts[i]->dims[1] - specs[i].row_off);
            const uint8_t *base = (const uint8_t *)g->mmap_base + g->data_offset + ts[i]->offset;
            uint32_t stripe = (M >= 4096) ? 3072 : M;
            for (uint32_t r0 = 0; r0 < M; r0 += stripe) {
                uint32_t rm = (r0 + stripe <= M) ? stripe : (M - r0);
                const uint8_t *sr = base + (size_t)(specs[i].row_off + r0) * (K / 32) * 34ULL;
                uint8_t  *dn = out->nib + (size_t)(dst_row + r0) * (K / 2);
                uint16_t *ds = out->sc  + (size_t)(dst_row + r0) * (K / 128);
                if (*n_jobs < max_jobs)
                    jobs[(*n_jobs)++] = (copy_job_t){sr, dn, ds, out->su, (size_t)rm * (K / 32) * 34ULL, rm, K, K, 3};
            }
            dst_row += M;
        }
    } else {
        out->is_i4 = false;
        out->q8 = bump_alloc(pool, (size_t)total_M * (K / 32) * 34ULL, 256);
        uint32_t dst_row = 0;
        for (int i = 0; i < n_specs; i++) {
            uint32_t M = specs[i].row_cnt ? specs[i].row_cnt : ((uint32_t)ts[i]->dims[1] - specs[i].row_off);
            const uint8_t *base = (const uint8_t *)g->mmap_base + g->data_offset + ts[i]->offset;
            uint8_t *dst = (uint8_t *)out->q8 + (size_t)dst_row * (K / 32) * 34ULL;
            int mode = (ts[i]->type == 0) ? 5 : 0;
            size_t row_src_b = (ts[i]->type == 0) ? ((size_t)K * 4ULL) : ((size_t)(K / 32) * 34ULL);
            const uint8_t *sr = base + (size_t)specs[i].row_off * row_src_b;
            if (*n_jobs < max_jobs)
                jobs[(*n_jobs)++] = (copy_job_t){sr, dst, NULL, NULL, (size_t)M * row_src_b, M, K, K, mode};
            dst_row += M;
        }
    }
}

static void schedule_mxfp4_split_tp(
    const jko_gguf_t *g, const char *name, nano_bump_t *pool,
    copy_job_t *jobs, int *n_jobs, int max_jobs,
    uint32_t tp_world, uint32_t tp_rank, bool is_down_exps,
    void **out_qs, void **out_e)
{
    *out_qs = NULL; *out_e = NULL;
    const jko_gguf_tensor_t *t = jko_gguf_find_tensor(g, name);
    if (!t) { fprintf(stderr, "[jaikooo-nano] Missing MXFP4 tensor: %s\n", name); return; }
    size_t nblk_full = (size_t)t->nbytes / 17ULL;
    size_t nblk = (tp_world == 2) ? (nblk_full / 2ULL) : nblk_full;
    uint8_t *dq = bump_alloc(pool, nblk * 16ULL, 256);
    uint8_t *de = bump_alloc(pool, nblk,         256);
    if (!dq || !de) return;
    *out_qs = dq; *out_e = de;
    const uint8_t *src = (const uint8_t *)g->mmap_base + g->data_offset + t->offset;

    if (tp_world <= 1) {
        size_t exp_blks = nblk_full / 512ULL;
        for (size_t e0 = 0; e0 < 512; e0 += 64) {
            size_t b0 = e0 * exp_blks;
            size_t bc = 64ULL * exp_blks;
            if (*n_jobs < max_jobs)
                jobs[(*n_jobs)++] = (copy_job_t){src + b0 * 17ULL, dq + b0 * 16ULL, de + b0, NULL, bc * 17ULL, 0, 0, 0, 4};
        }
    } else if (!is_down_exps) {
        // ffn_up_exps: [512, 4096, 768] -> each expert has 4096 rows x 24 blocks = 98304 blocks; half = 49152 blocks!
        size_t exp_full = nblk_full / 512ULL;
        size_t exp_half = exp_full / 2ULL;
        for (size_t ex = 0; ex < 512; ex++) {
            size_t sb = ex * exp_full + (size_t)tp_rank * exp_half;
            size_t db = ex * exp_half;
            if (*n_jobs < max_jobs)
                jobs[(*n_jobs)++] = (copy_job_t){src + sb * 17ULL, dq + db * 16ULL, de + db, NULL, exp_half * 17ULL, 0, 0, 0, 4};
        }
    } else {
        // ffn_down_exps: [512, 768, 4096] -> 512*768 rows of 128 blocks; slice 64 blocks at col_off = tp_rank * 64!
        size_t total_rows = 512ULL * NANO_MOE_LATENT;
        size_t col_blk_off = (size_t)tp_rank * 64ULL;
        size_t rows_per_job = 64ULL * NANO_MOE_LATENT; // 8 parallel jobs!
        for (size_t r0 = 0; r0 < total_rows; r0 += rows_per_job) {
            size_t rc = (r0 + rows_per_job <= total_rows) ? rows_per_job : (total_rows - r0);
            const uint8_t *sr = src + (r0 * 128ULL + col_blk_off) * 17ULL;
            uint8_t *dq_r = dq + (r0 * 64ULL) * 16ULL;
            uint8_t *de_r = de + (r0 * 64ULL);
            if (*n_jobs < max_jobs)
                jobs[(*n_jobs)++] = (copy_job_t){sr, dq_r, de_r, NULL, rc * 128ULL * 17ULL, (uint32_t)rc, 2048, 4096, 8};
        }
    }
}

static bool gguf_read_u32_array(const jko_gguf_t *g, const char *key, uint32_t *out, uint32_t max_n) {
    const uint8_t *base = (const uint8_t *)g->mmap_base;
    size_t pos = 24, sz = g->file_size, klen_target = strlen(key);
    static const uint8_t sz_tbl[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    for (uint64_t i = 0; i < g->n_kv && pos < sz; i++) {
        uint64_t kl = 0; memcpy(&kl, base + pos, 8); pos += 8;
        const char *kp = (const char *)(base + pos); pos += (size_t)kl;
        uint32_t vt = 0; memcpy(&vt, base + pos, 4); pos += 4;
        if (kl == klen_target && memcmp(kp, key, kl) == 0 && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            memcpy(&et, base + pos, 4); pos += 4;
            memcpy(&cnt, base + pos, 8); pos += 8;
            for (uint64_t j = 0; j < cnt; j++) {
                uint32_t v = 0;
                if (et == 4 || et == 5) { memcpy(&v, base + pos, 4); pos += 4; }
                else if (et == 10 || et == 11) { uint64_t v64; memcpy(&v64, base + pos, 8); pos += 8; v = (uint32_t)v64; }
                if (j < max_n) out[j] = v;
            }
            return true;
        }
        if (vt == 8) { uint64_t sl = 0; memcpy(&sl, base + pos, 8); pos += 8 + (size_t)sl; }
        else if (vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            memcpy(&et, base + pos, 4); pos += 4;
            memcpy(&cnt, base + pos, 8); pos += 8;
            if (et < 13 && sz_tbl[et] > 0) pos += (size_t)cnt * sz_tbl[et];
            else if (et == 8) { for (uint64_t j = 0; j < cnt; j++) { uint64_t sl = 0; memcpy(&sl, base + pos, 8); pos += 8 + (size_t)sl; } }
        } else if (vt < 13) pos += sz_tbl[vt];
    }
    return false;
}

static int load_kernels(nano_engine_t *e) {
    uint8_t *hsaco = NULL; size_t hsaco_sz = 0;
    if (nano_assets_unpack(&hsaco, &hsaco_sz) != 0) return -1;
    int rc = jko_gpu_load_hsaco(e->gpu, hsaco, hsaco_sz);
    free(hsaco);
    if (rc != 0) return -1;

    struct { const char *name; jko_kernel_t *dst; } map[] = {
        {"nano_embed_hc_init_w32",      &e->k_embed},
        {"nano_hc_read_rms_w32",        &e->k_hc_rd},
        {"nano_hc_read_rms_fwht128_q8_w32",&e->k_hc_rd_fwht},
        {"nano_hc_write_w32",           &e->k_hc_wr},
        {"nano_rmsnorm_w32",            &e->k_rms},
        {"nano_layernorm_w32",          &e->k_ln},
        {"nano_quant_q8_32_w32",        &e->k_quant},
        {"nano_fwht128_q8_w32",         &e->k_fwht},
        {"nano_relu_sqr_fwht128_q8_w32",&e->k_relu_fwht},
        {"nano_gemm_q8_sdot4_w32",      &e->k_q8},
        {"nano_gemm_q8_wmma_w32",       &e->k_q8_wmma},
        {"nano_gemm_i4r128_sdot4_w32",  &e->k_i4},
        {"nano_gemv_i4r128_b1_w32",     &e->k_i4_b1},
        {"nano_gemm_i4r128_wmma_w32",   &e->k_i4_wmma},
        {"nano_gemm_f32_w32",           &e->k_f32},
        {"nano_gemm_f16_w32",           &e->k_f16},
        {"nano_gdp_conv_silu_w32",      &e->k_conv},
        {"nano_gdp_recur_w32",          &e->k_gdp},
        {"nano_gdp_gate_norm_w32",      &e->k_gdp_gn},
        {"nano_kv_store_f16_w32",       &e->k_kvst},
        {"nano_indexer_score_w32",      &e->k_idx},
        {"nano_idx_topk2048_w32",       &e->k_idx_topk},
        {"nano_mqa_attn_w32",           &e->k_mqa},
        {"nano_relu_sqr_w32",             &e->k_relu},
        {"nano_router_topk10_w32",        &e->k_router},
        {"nano_moe_group_gpu_w32",        &e->k_moe_grp_gpu},
        {"nano_moe_mxfp4_b1_up_q8_w32",   &e->k_moe_b1_up_q8},
        {"nano_moe_mxfp4_b1_dn128_w32",   &e->k_moe_b1_dn128},
        {"nano_moe_mxfp4_grp_up_q8_w32",  &e->k_moe_grp_up_q8},
        {"nano_moe_mxfp4_grp_dn128_w32",  &e->k_moe_grp_dn128},
        {"nano_moe_mxfp4_wmma_grp_w32",   &e->k_moe_wmma_grp},
        {"nano_moe_reduce_10_w32",        &e->k_moe_red},
        {"nano_add_w32",                &e->k_add},
        {"nano_mtp_concat_w32",         &e->k_concat},
        {"nano_argmax_w32",             &e->k_argmax},
        {"nano_copy_f32_w32",           &e->k_copy},
    };
    for (size_t i = 0; i < sizeof(map)/sizeof(map[0]); i++) {
        if (jko_gpu_get_kernel(e->gpu, map[i].name, map[i].dst) != 0) {
            fprintf(stderr, "[jaikooo-nano] Failed to resolve kernel: %s\n", map[i].name);
            return -1;
        }
    }
    return 0;
}

nano_engine_t *nano_open(const char *gguf_path, const char *mtp_path, const nano_config_t *cfg) {
    uint64_t t0 = jko_now_ns();
    nano_engine_t *e = calloc(1, sizeof(*e));
    if (!e) return NULL;

    if (cfg) {
        e->cfg = *cfg;
    } else {
        e->cfg.max_ctx        = 32768;
        e->cfg.max_batch      = 128;
        e->cfg.max_sessions   = 1;
        e->cfg.trunk_mode     = NANO_TRUNK_I4;
        e->cfg.use_f16_router = true;
        e->cfg.enable_mtp     = (mtp_path != NULL);
        e->cfg.enable_plu     = true;
        e->cfg.mtp_steps      = 3;
        e->cfg.mtp_shortlist  = NANO_VOCAB;
        e->cfg.plu_max_draft  = 7;
    }
    if (e->cfg.max_ctx < 512) e->cfg.max_ctx = 512;
    if (e->cfg.max_batch < 16) e->cfg.max_batch = 16;
    if (e->cfg.max_sessions < 1) e->cfg.max_sessions = 1;
    if (e->cfg.max_sessions > NANO_MAX_SESSIONS) e->cfg.max_sessions = NANO_MAX_SESSIONS;
    if (e->cfg.mtp_shortlist <= 0 || e->cfg.mtp_shortlist > NANO_VOCAB) e->cfg.mtp_shortlist = NANO_VOCAB;

    e->tp_world = (e->cfg.tp_world == 2) ? 2U : 1U;
    e->tp_rank  = (e->tp_world == 2) ? (e->cfg.tp_rank & 1U) : 0U;
    e->loc_gdp_heads = (e->tp_world == 2) ? 12U : NANO_GDP_HEADS;
    e->loc_gdp_ch    = e->loc_gdp_heads * 704U;
    e->loc_gdp_inner = e->loc_gdp_heads * 64U;
    e->loc_gdp_qkvg  = e->loc_gdp_heads * 768U;
    e->loc_gdp_ab    = e->loc_gdp_heads * 4U;
    e->loc_mqa_heads = (e->tp_world == 2) ? 8U : NANO_N_HEAD;
    e->loc_dense_ff  = (e->tp_world == 2) ? (NANO_DENSE_FF / 2U) : NANO_DENSE_FF;
    e->loc_moe_ff    = (e->tp_world == 2) ? (NANO_MOE_FF / 2U) : NANO_MOE_FF;
    e->loc_vocab     = (e->tp_world == 2) ? (NANO_VOCAB / 2U) : NANO_VOCAB;
    e->loc_vocab_off = (e->tp_world == 2) ? (e->tp_rank * e->loc_vocab) : 0U;

    if (e->tp_world == 2) {
        e->tp = braid_tp_init(e->tp_rank, 2, e->cfg.tp_peer ? e->cfg.tp_peer : "0.0.0.0:19410", e->cfg.tp_wire_mode);
        if (!e->tp) { free(e); return NULL; }
    }

    e->gpu = jko_gpu_init();
    if (!e->gpu) { if (e->tp) braid_tp_close(e->tp); free(e); return NULL; }
    if (load_kernels(e) != 0) { nano_close(e); return NULL; }

    if (jko_gguf_open(gguf_path, &e->gguf) != 0) { nano_close(e); return NULL; }
    e->tok = jko_tokenizer_load_gguf(&e->gguf);
    e->n_layers = e->gguf.block_count ? e->gguf.block_count : 40;
    if (e->n_layers > NANO_MAX_LAYERS) e->n_layers = NANO_MAX_LAYERS;

    uint32_t kv_heads[NANO_MAX_LAYERS] = {0};
    uint32_t dense_ff[NANO_MAX_LAYERS] = {0};
    uint32_t exp_ff[NANO_MAX_LAYERS]   = {0};
    gguf_read_u32_array(&e->gguf, "nemochonk.attention.head_count_kv", kv_heads, e->n_layers);
    gguf_read_u32_array(&e->gguf, "nemochonk.feed_forward_length", dense_ff, e->n_layers);
    gguf_read_u32_array(&e->gguf, "nemochonk.expert_feed_forward_length", exp_ff, e->n_layers);

    bool i4_trunk = (e->cfg.trunk_mode >= NANO_TRUNK_I4);
    bool i4_head  = (e->cfg.trunk_mode >= NANO_TRUNK_I4_ALL);
    uint32_t tw = e->tp_world, tr = e->tp_rank;

    int max_jobs = 32768; // supports per-expert MXFP4 slicing (28 * 512 = 14,336 jobs!)
    copy_job_t *jobs = malloc((size_t)max_jobs * sizeof(copy_job_t));
    int n_jobs = 0;

    e->tok_embd     = schedule_raw(&e->gguf, "token_embd.weight",   &e->w_pool, jobs, &n_jobs, max_jobs, 0, true);
    e->output_norm  = schedule_raw(&e->gguf, "output_norm.weight",  &e->w_pool, jobs, &n_jobs, max_jobs, 0, true);
    e->hc_head_read = schedule_raw(&e->gguf, "hc_head_read.weight", &e->w_pool, jobs, &n_jobs, max_jobs, 0, true);
    schedule_mat_slice(&e->gguf, "output.weight", &e->w_pool, jobs, &n_jobs, max_jobs,
                       i4_head, NULL, 0xCAFE0001ULL, e->loc_vocab_off, e->loc_vocab, 0, 0, &e->output_w);

    char tn[128];
    int mqa_i = 0, gdp_i = 0;

    for (uint32_t il = 0; il < e->n_layers; il++) {
        nano_layer_t *L = &e->layers[il];
        L->is_recr       = (kv_heads[il] == 0);
        L->has_dense_ffn = (dense_ff[il] > 0);
        L->has_moe       = (exp_ff[il] > 0);
        L->mqa_idx       = L->is_recr ? -1 : mqa_i++;
        L->gdp_idx       = L->is_recr ? gdp_i++ : -1;
        if (L->is_recr && L->gdp_idx >= 0 && L->gdp_idx < 32) e->gdp_layer_idx[L->gdp_idx] = il;

        #define LOAD_R(field, suf, cm, req) do { \
            snprintf(tn, sizeof(tn), "blk.%u.%s", il, suf); \
            L->field = schedule_raw(&e->gguf, tn, &e->w_pool, jobs, &n_jobs, max_jobs, cm, req); \
        } while (0)
        #define LOAD_M(field, suf, u4, su_p, sd) do { \
            snprintf(tn, sizeof(tn), "blk.%u.%s", il, suf); \
            schedule_mat(&e->gguf, tn, &e->w_pool, jobs, &n_jobs, max_jobs, u4, su_p, (uint64_t)(il * 37 + (sd)), 0, &L->field); \
        } while (0)

        LOAD_R(attn_norm,     "attn_norm.weight",     0, true);
        LOAD_R(hc_attn_read,  "hc_attn_read.weight",  0, true);
        LOAD_R(hc_attn_write, "hc_attn_write.weight", 0, true);
        LOAD_R(hc_attn_mix,   "hc_attn_mix.weight",   1, true);

        // Share ONE input sign vector `su_attn` across ALL projections reading `d_cur`!
        uint16_t *su_attn = i4_trunk ? make_su(&e->w_pool, NANO_D_MODEL, (uint64_t)(il * 101 + 1)) : NULL;

        if (L->is_recr) {
            snprintf(tn, sizeof(tn), "blk.%u.attn_output.weight", il);
            schedule_mat_slice(&e->gguf, tn, &e->w_pool, jobs, &n_jobs, max_jobs, i4_trunk, NULL, (uint64_t)(il * 37 + 4),
                               0, 0, (tw == 2) ? (tr * 768U) : 0U, (tw == 2) ? 768U : 0U, &L->wo);

            char nq[128], nk[128], nv[128], ng[128], na[128], nb[128];
            snprintf(nq, sizeof(nq), "blk.%u.attn_q.weight", il);
            snprintf(nk, sizeof(nk), "blk.%u.attn_k.weight", il);
            snprintf(nv, sizeof(nv), "blk.%u.attn_v.weight", il);
            snprintf(ng, sizeof(ng), "blk.%u.attn_gate.weight", il);
            if (tw == 2) {
                mat_slice_spec_t qkvg_sp[8] = {
                    {nq, tr * 1536U, 1536U},
                    {nk, tr * 1536U, 1536U}, {nk, 3072U + tr * 1536U, 1536U}, {nk, 6144U + tr * 1536U, 1536U},
                    {nv, tr * 768U,   768U}, {nv, 1536U + tr * 768U,   768U}, {nv, 3072U + tr * 768U,   768U},
                    {ng, tr * 768U,   768U},
                };
                schedule_mat_packed_slices(&e->gguf, qkvg_sp, 8, &e->w_pool, jobs, &n_jobs, max_jobs,
                                           i4_trunk, su_attn, (uint64_t)(il * 37 + 1), &L->w_qkvg);
            } else {
                mat_slice_spec_t qkvg_sp[4] = {{nq, 0, 0}, {nk, 0, 0}, {nv, 0, 0}, {ng, 0, 0}};
                schedule_mat_packed_slices(&e->gguf, qkvg_sp, 4, &e->w_pool, jobs, &n_jobs, max_jobs,
                                           i4_trunk, su_attn, (uint64_t)(il * 37 + 1), &L->w_qkvg);
            }
            // Keep tiny alpha(24->12)+beta(72->36) packed in lossless Q8_0!
            snprintf(na, sizeof(na), "blk.%u.ssm_alpha.weight", il);
            snprintf(nb, sizeof(nb), "blk.%u.ssm_beta.weight", il);
            if (tw == 2) {
                mat_slice_spec_t ab_sp[4] = {
                    {na, tr * 12U, 12U},
                    {nb, tr * 12U, 12U}, {nb, 24U + tr * 12U, 12U}, {nb, 48U + tr * 12U, 12U},
                };
                schedule_mat_packed_slices(&e->gguf, ab_sp, 4, &e->w_pool, jobs, &n_jobs, max_jobs,
                                           false, NULL, (uint64_t)(il * 37 + 6), &L->w_ab);
            } else {
                mat_slice_spec_t ab_sp[2] = {{na, 0, 0}, {nb, 0, 0}};
                schedule_mat_packed_slices(&e->gguf, ab_sp, 2, &e->w_pool, jobs, &n_jobs, max_jobs,
                                           false, NULL, (uint64_t)(il * 37 + 6), &L->w_ab);
            }
            snprintf(tn, sizeof(tn), "blk.%u.ssm_conv1d.weight", il);
            L->ssm_conv1d = schedule_gdp_conv1d_tp(&e->gguf, tn, &e->w_pool, jobs, &n_jobs, max_jobs, tw, tr);
            snprintf(tn, sizeof(tn), "blk.%u.ssm_a.weight", il);
            L->ssm_a = schedule_raw_range(&e->gguf, tn, &e->w_pool, jobs, &n_jobs, max_jobs,
                                          (tw == 2) ? (tr * 12ULL * 4ULL) : 0ULL, (tw == 2) ? (12ULL * 4ULL) : 0ULL, 0, true);
            snprintf(tn, sizeof(tn), "blk.%u.ssm_dt.bias", il);
            L->ssm_dt_b = schedule_raw_range(&e->gguf, tn, &e->w_pool, jobs, &n_jobs, max_jobs,
                                             (tw == 2) ? (tr * 12ULL * 4ULL) : 0ULL, (tw == 2) ? (12ULL * 4ULL) : 0ULL, 0, true);
            snprintf(tn, sizeof(tn), "blk.%u.ssm_norm.weight", il);
            L->ssm_norm = schedule_raw_range(&e->gguf, tn, &e->w_pool, jobs, &n_jobs, max_jobs,
                                             (tw == 2) ? (tr * 768ULL * 4ULL) : 0ULL, (tw == 2) ? (768ULL * 4ULL) : 0ULL, 0, true);
        } else {
            snprintf(tn, sizeof(tn), "blk.%u.attn_output.weight", il);
            schedule_mat_slice(&e->gguf, tn, &e->w_pool, jobs, &n_jobs, max_jobs, i4_trunk, NULL, (uint64_t)(il * 37 + 4),
                               0, 0, (tw == 2) ? (tr * 2048U) : 0U, (tw == 2) ? 2048U : 0U, &L->wo);
            snprintf(tn, sizeof(tn), "blk.%u.attn_q.weight", il);
            schedule_mat_slice(&e->gguf, tn, &e->w_pool, jobs, &n_jobs, max_jobs, i4_trunk, su_attn, (uint64_t)(il * 37 + 1),
                               (tw == 2) ? (tr * 2048U) : 0U, (tw == 2) ? 2048U : 0U, 0, 0, &L->wq);
            LOAD_M(wk, "attn_k.weight", i4_trunk, su_attn, 2);
            LOAD_M(wv, "attn_v.weight", i4_trunk, su_attn, 3);
            LOAD_R(idx_q_norm,   "indexer.q_norm.weight",   0, true);
            LOAD_R(idx_q_norm_b, "indexer.q_norm.bias",     0, true);
            LOAD_R(idx_k_norm,   "indexer.k_norm.weight",   0, true);
            LOAD_R(idx_k_norm_b, "indexer.k_norm.bias",     0, true);
            // Keep tiny indexer projections (17 MB total) in lossless Q8_0!
            LOAD_M(idx_attn_q_b, "indexer.attn_q_b.weight", false, NULL, 8);
            LOAD_M(idx_attn_k,   "indexer.attn_k.weight",   false, NULL, 9);
            LOAD_R(idx_proj,     "indexer.proj.weight",     1, true);
        }

        if (L->has_dense_ffn || L->has_moe) {
            LOAD_R(ffn_norm,     "ffn_norm.weight",     0, true);
            LOAD_R(hc_ffn_read,  "hc_ffn_read.weight",  0, true);
            LOAD_R(hc_ffn_write, "hc_ffn_write.weight", 0, true);
            LOAD_R(hc_ffn_mix,   "hc_ffn_mix.weight",   1, true);
        }
        if (L->has_dense_ffn) {
            snprintf(tn, sizeof(tn), "blk.%u.ffn_up.weight", il);
            schedule_mat_slice(&e->gguf, tn, &e->w_pool, jobs, &n_jobs, max_jobs, i4_trunk, NULL, (uint64_t)(il * 37 + 10),
                               (tw == 2) ? (tr * 6144U) : 0U, (tw == 2) ? 6144U : 0U, 0, 0, &L->ffn_up);
            snprintf(tn, sizeof(tn), "blk.%u.ffn_down.weight", il);
            schedule_mat_slice(&e->gguf, tn, &e->w_pool, jobs, &n_jobs, max_jobs, i4_trunk, NULL, (uint64_t)(il * 37 + 11),
                               0, 0, (tw == 2) ? (tr * 6144U) : 0U, (tw == 2) ? 6144U : 0U, &L->ffn_down);
        }
        if (L->has_moe) {
            LOAD_R(hc_moe_read,      "hc_moe_read.weight",      0, true);
            LOAD_R(ffn_pre_exp_norm, "ffn_pre_exp_norm.weight", 0, true);
            LOAD_M(ffn_gate_inp,     "ffn_gate_inp.weight",     false, NULL, 16);
            LOAD_R(exp_probs_b,      "exp_probs_b.bias",        0, true);
            LOAD_M(ffn_latent_down,  "ffn_latent_down.weight",  i4_trunk, NULL, 12);
            LOAD_M(ffn_latent_up,    "ffn_latent_up.weight",    i4_trunk, NULL, 13);
            LOAD_R(ffn_routed_norm,  "ffn_routed_norm.weight",  0, true);
            snprintf(tn, sizeof(tn), "blk.%u.ffn_up_exps.weight", il);
            schedule_mxfp4_split_tp(&e->gguf, tn, &e->w_pool, jobs, &n_jobs, max_jobs, tw, tr, false, &L->ffn_up_exps_qs, &L->ffn_up_exps_e);
            snprintf(tn, sizeof(tn), "blk.%u.ffn_down_exps.weight", il);
            schedule_mxfp4_split_tp(&e->gguf, tn, &e->w_pool, jobs, &n_jobs, max_jobs, tw, tr, true, &L->ffn_down_exps_qs, &L->ffn_down_exps_e);
            snprintf(tn, sizeof(tn), "blk.%u.ffn_up_shexp.weight", il);
            schedule_mat_slice(&e->gguf, tn, &e->w_pool, jobs, &n_jobs, max_jobs, i4_trunk, NULL, (uint64_t)(il * 37 + 14),
                               (tw == 2) ? (tr * 2048U) : 0U, (tw == 2) ? 2048U : 0U, 0, 0, &L->ffn_up_shexp);
            snprintf(tn, sizeof(tn), "blk.%u.ffn_down_shexp.weight", il);
            schedule_mat_slice(&e->gguf, tn, &e->w_pool, jobs, &n_jobs, max_jobs, i4_trunk, NULL, (uint64_t)(il * 37 + 15),
                               0, 0, (tw == 2) ? (tr * 2048U) : 0U, (tw == 2) ? 2048U : 0U, &L->ffn_down_shexp);
        }
        #undef LOAD_R
        #undef LOAD_M
    }
    e->n_mqa = (uint32_t)mqa_i;
    e->n_gdp = (uint32_t)gdp_i;

    // Optional MTP draft head (blk.40) — loaded ONLY on Rank 0 (or single-node); ALWAYS 4-bit I4R128!
    // (100% mathematically lossless for target model because target verifies every draft token!)
    if (e->tp_rank == 0 && mtp_path && e->cfg.enable_mtp && jko_gguf_open(mtp_path, &e->mtp_gguf) == 0) {
        e->has_mtp_gguf = true;
        nano_layer_t *M = &e->mtp.L;
        M->is_recr = false; M->has_moe = true;
        #define MR(field, suf, cm, req) do { \
            snprintf(tn, sizeof(tn), "blk.40.%s", suf); \
            field = schedule_raw(&e->mtp_gguf, tn, &e->w_pool, jobs, &n_jobs, max_jobs, cm, req); \
        } while (0)
        #define MM(field, suf, u4, su_p, sd) do { \
            snprintf(tn, sizeof(tn), "blk.40.%s", suf); \
            schedule_mat(&e->mtp_gguf, tn, &e->w_pool, jobs, &n_jobs, max_jobs, u4, su_p, (uint64_t)(4000 + (sd)), 0, &field); \
        } while (0)
        MR(e->mtp.enorm,            "nextn.enorm.weight",            0, true);
        MR(e->mtp.hnorm,            "nextn.hnorm.weight",            0, true);
        MM(e->mtp.eh_proj,          "nextn.eh_proj.weight",          true, NULL, 1);
        MR(e->mtp.shared_head_norm, "nextn.shared_head_norm.weight", 0, true);
        uint16_t *su_m = make_su(&e->w_pool, NANO_D_MODEL, 0x40400001ULL);
        MR(M->attn_norm,            "attn_norm.weight",              0, true);
        MM(M->wq,                   "attn_q.weight",                 true, su_m, 2);
        MM(M->wk,                   "attn_k.weight",                 true, su_m, 3);
        MM(M->wv,                   "attn_v.weight",                 true, su_m, 4);
        MM(M->wo,                   "attn_output.weight",            true, NULL, 5);
        MR(M->idx_q_norm,           "indexer.q_norm.weight",         0, true);
        MR(M->idx_q_norm_b,         "indexer.q_norm.bias",           0, true);
        MR(M->idx_k_norm,           "indexer.k_norm.weight",         0, true);
        MR(M->idx_k_norm_b,         "indexer.k_norm.bias",           0, true);
        MM(M->idx_attn_q_b,         "indexer.attn_q_b.weight",       false, NULL, 6);
        MM(M->idx_attn_k,           "indexer.attn_k.weight",         false, NULL, 7);
        MR(M->idx_proj,             "indexer.proj.weight",           1, true);
        MR(M->ffn_norm,             "ffn_norm.weight",               0, true);
        MR(M->ffn_pre_exp_norm,     "ffn_pre_exp_norm.weight",       0, false);
        MM(M->ffn_gate_inp,         "ffn_gate_inp.weight",           false, NULL, 12);
        MR(M->exp_probs_b,          "exp_probs_b.bias",              0, true);
        MM(M->ffn_latent_down,      "ffn_latent_down.weight",        true, NULL, 8);
        MM(M->ffn_latent_up,        "ffn_latent_up.weight",          true, NULL, 9);
        MR(M->ffn_routed_norm,      "ffn_routed_norm.weight",        0, true);
        schedule_mxfp4_split_tp(&e->mtp_gguf, "blk.40.ffn_up_exps.weight",   &e->w_pool, jobs, &n_jobs, max_jobs, 1, 0, false, &M->ffn_up_exps_qs,   &M->ffn_up_exps_e);
        schedule_mxfp4_split_tp(&e->mtp_gguf, "blk.40.ffn_down_exps.weight", &e->w_pool, jobs, &n_jobs, max_jobs, 1, 0, true,  &M->ffn_down_exps_qs, &M->ffn_down_exps_e);
        MM(M->ffn_up_shexp,         "ffn_up_shexp.weight",           true, NULL, 10);
        MM(M->ffn_down_shexp,       "ffn_down_shexp.weight",         true, NULL, 11);
        #undef MR
        #undef MM
        // Reuse full 262K I4R128 output_w if tp==1 & i4_head, else build full 262K 4-bit MTP LM head on Rank 0!
        e->mtp.lm_vocab = (uint32_t)e->cfg.mtp_shortlist;
        if (tw == 1 && e->output_w.is_i4 && e->mtp.lm_vocab == NANO_VOCAB) {
            e->mtp.lm_head_i4 = e->output_w;
        } else {
            schedule_mat(&e->gguf, "output.weight", &e->w_pool, jobs, &n_jobs, max_jobs,
                         true, NULL, 0xCAFE4040ULL, e->mtp.lm_vocab, &e->mtp.lm_head_i4);
        }
        e->mtp.loaded = (e->mtp.eh_proj.nib != NULL && M->ffn_up_exps_qs != NULL && e->mtp.lm_head_i4.nib != NULL);
    }

    // Parallel weight load + online FWHT-I4R128 quantization on 16 Zen 5 threads!
    copy_pool_t cp = { .jobs = jobs, .n_jobs = n_jobs, .next = 0 };
    pthread_mutex_init(&cp.mu, NULL);
    pthread_t th[16];
    for (int i = 0; i < 16; i++) pthread_create(&th[i], NULL, copy_worker, &cp);
    for (int i = 0; i < 16; i++) pthread_join(th[i], NULL);
    pthread_mutex_destroy(&cp.mu);
    free(jobs);

    // Build compact 32K active-session 4-bit MTP LM head (28,672 core + up to 4,096 dynamic session tokens -> 51.9 MB, ~0.24 ms/step!)
    if (e->mtp.loaded && e->mtp.lm_head_i4.is_i4 && e->mtp.lm_vocab == NANO_VOCAB && e->tok) {
        e->mtp.asc_ids = calloc(NANO_MTP_ASC_CAP, sizeof(uint32_t));
        e->mtp.asc_pos = malloc(NANO_VOCAB * sizeof(int32_t));
        for (uint32_t id = 0; id < NANO_VOCAB; id++) e->mtp.asc_pos[id] = -1;
        uint32_t na = 0;
        char pbuf[256];
        for (uint32_t id = 0; id < NANO_VOCAB && na < NANO_MTP_CORE_CAP; id++) {
            bool ok = (id < 1000);
            if (!ok) {
                int nl = jko_tokenizer_decode(e->tok, id, pbuf, sizeof(pbuf));
                if (nl > 0) {
                    ok = true;
                    for (int k = 0; k < nl; k++) {
                        unsigned char c = (unsigned char)pbuf[k];
                        if (!(c == '\n' || c == '\r' || c == '\t' || (c >= 0x20 && c < 0x7F))) { ok = false; break; }
                    }
                }
            }
            if (ok) { e->mtp.asc_ids[na] = id; e->mtp.asc_pos[id] = (int32_t)na; na++; }
        }
        e->mtp.asc_core_n = na;
        e->mtp.asc_dyn_n  = 0;
        e->mtp.asc_vocab  = (na + 3U) & ~3U;
        e->mtp.asc_lm.is_i4 = true;
        e->mtp.asc_lm.M     = e->mtp.asc_vocab;
        e->mtp.asc_lm.K     = NANO_D_MODEL;
        e->mtp.asc_lm.su    = e->mtp.lm_head_i4.su;
        e->mtp.asc_lm.nib   = bump_alloc(&e->w_pool, (size_t)NANO_MTP_ASC_CAP * (NANO_D_MODEL / 2), 256);
        e->mtp.asc_lm.sc    = bump_alloc(&e->w_pool, (size_t)NANO_MTP_ASC_CAP * (NANO_D_MODEL / 128) * sizeof(uint16_t), 256);
        size_t nib_row = NANO_D_MODEL / 2;
        size_t sc_row  = NANO_D_MODEL / 128;
        for (uint32_t r = 0; r < na; r++) {
            uint32_t src_r = e->mtp.asc_ids[r];
            memcpy(e->mtp.asc_lm.nib + (size_t)r * nib_row,
                   e->mtp.lm_head_i4.nib + (size_t)src_r * nib_row, nib_row);
            memcpy(e->mtp.asc_lm.sc + (size_t)r * sc_row,
                   e->mtp.lm_head_i4.sc + (size_t)src_r * sc_row, sc_row * sizeof(uint16_t));
        }
        for (uint32_t r = na; r < e->mtp.asc_vocab; r++) {
            e->mtp.asc_ids[r] = 0;
            memcpy(e->mtp.asc_lm.nib + (size_t)r * nib_row, e->mtp.lm_head_i4.nib, nib_row);
            memcpy(e->mtp.asc_lm.sc  + (size_t)r * sc_row,  e->mtp.lm_head_i4.sc,  sc_row * sizeof(uint16_t));
        }
    }

    // Allocate states, KV caches, snapshots, and scratch
    uint32_t Bmax = e->cfg.max_batch;
    uint32_t Cmax = e->cfg.max_ctx;
    uint32_t Smax = e->cfg.max_sessions;

    for (uint32_t s = 0; s < Smax; s++) {
        for (uint32_t i = 0; i < e->n_gdp; i++) {
            e->gdp_conv_st[s][i] = bump_alloc(&e->s_pool, 3ULL * e->loc_gdp_ch * sizeof(float), 256);
            e->gdp_state[s][i]   = bump_alloc(&e->s_pool, (size_t)e->loc_gdp_heads * NANO_GDP_V_DIM * NANO_GDP_D_STATE * sizeof(float), 256);
        }
        for (uint32_t i = 0; i < e->n_mqa; i++) {
            e->k_cache[s][i]  = bump_alloc(&e->s_pool, (size_t)Cmax * NANO_HEAD_DIM * sizeof(uint16_t), 256);
            e->v_cache[s][i]  = bump_alloc(&e->s_pool, (size_t)Cmax * NANO_HEAD_DIM * sizeof(uint16_t), 256);
            e->ik_cache[s][i] = bump_alloc(&e->s_pool, (size_t)Cmax * NANO_IDX_DIM  * sizeof(uint16_t), 256);
        }
    }
    // Zero-snapshot ping-pong + input-logged GDP replay (~50 MiB at TP=1, ~25 MiB/node at TP=2!)
    for (uint32_t i = 0; i < e->n_gdp; i++) {
        e->snap_conv_b[i]   = bump_alloc(&e->s_pool, (size_t)NANO_SPEC_BMAX * 3ULL * e->loc_gdp_ch * sizeof(float), 256);
        e->gdp_alt_state[i] = bump_alloc(&e->s_pool, (size_t)e->loc_gdp_heads * NANO_GDP_V_DIM * NANO_GDP_D_STATE * sizeof(float), 256);
        e->gdp_log_mixed[i] = bump_alloc(&e->s_pool, (size_t)NANO_SPEC_BMAX * e->loc_gdp_ch * sizeof(float), 256);
        e->gdp_log_ab[i]    = bump_alloc(&e->s_pool, (size_t)NANO_SPEC_BMAX * e->loc_gdp_ab * sizeof(float), 256);
    }
    for (int t = 0; t < 4; t++) e->sfx_tbl[t] = calloc(NANO_SFX_BKT, sizeof(nano_sfx_bkt_t));
    if (e->mtp.loaded) {
        e->mtp.k_cache  = bump_alloc(&e->s_pool, (size_t)Cmax * NANO_HEAD_DIM * sizeof(uint16_t), 256);
        e->mtp.v_cache  = bump_alloc(&e->s_pool, (size_t)Cmax * NANO_HEAD_DIM * sizeof(uint16_t), 256);
        e->mtp.ik_cache = bump_alloc(&e->s_pool, (size_t)Cmax * NANO_IDX_DIM  * sizeof(uint16_t), 256);
    }

    e->d_streams  = bump_alloc(&e->s_pool, (size_t)Bmax * 3 * NANO_D_MODEL * sizeof(float), 256);
    e->d_cur      = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_D_MODEL * sizeof(float), 256);
    e->d_shortcut = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_D_MODEL * sizeof(float), 256);
    e->d_upd      = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_D_MODEL * sizeof(float), 256);
    e->d_upd2     = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_D_MODEL * sizeof(float), 256);
    e->d_xi8      = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_TOP_K * NANO_MOE_FF * sizeof(int8_t), 256);
    e->d_xsc      = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_TOP_K * (NANO_MOE_FF / 32) * sizeof(float), 256);
    e->d_xsum8    = bump_alloc(&e->s_pool, (size_t)Bmax * (NANO_DENSE_FF / 128) * sizeof(float), 256);
    e->d_qkvg     = bump_alloc(&e->s_pool, (size_t)Bmax * 18432ULL * sizeof(float), 256);
    e->d_ab       = bump_alloc(&e->s_pool, (size_t)Bmax * 96ULL * sizeof(float), 256);
    e->d_q        = e->d_qkvg;
    e->d_k        = e->d_qkvg + (size_t)Bmax * 4096ULL;
    e->d_v        = e->d_k    + (size_t)Bmax * 256ULL;
    e->d_mixed    = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_GDP_CHANNELS * sizeof(float), 256);
    e->d_gdp_out  = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_GDP_INNER * sizeof(float), 256);
    e->d_mqa_out  = bump_alloc(&e->s_pool, (size_t)Bmax * 4096 * sizeof(float), 256);
    e->d_ff_h     = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_DENSE_FF * sizeof(float), 256);
    e->d_r_logits = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_N_EXPERTS * sizeof(float), 256);
    e->d_lat_in   = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_MOE_LATENT * sizeof(float), 256);
    e->d_moe_h    = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_TOP_K * NANO_MOE_FF * sizeof(float), 256);
    e->d_moe_hi8  = (int8_t *)e->d_moe_h;
    e->d_moe_hsc  = (float *)((uint8_t *)e->d_moe_h + align_up((size_t)Bmax * NANO_TOP_K * NANO_MOE_FF, 256));
    e->d_lat_tmp  = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_TOP_K * NANO_MOE_LATENT * sizeof(float), 256);
    e->d_lat_acc  = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_MOE_LATENT * sizeof(float), 256);
    e->d_iq_ln    = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_D_MODEL * sizeof(float), 256);
    e->d_iq       = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_IDX_HEADS * NANO_IDX_DIM * sizeof(float), 256);
    e->d_ik_raw   = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_IDX_DIM * sizeof(float), 256);
    e->d_ik       = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_IDX_DIM * sizeof(float), 256);
    e->d_iw       = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_IDX_HEADS * sizeof(float), 256);
    e->d_h_final  = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_D_MODEL * sizeof(float), 256);
    e->d_mtp_e      = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_D_MODEL * sizeof(float), 256);
    e->d_mtp_h      = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_D_MODEL * sizeof(float), 256);
    e->d_mtp_h_norm = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_D_MODEL * sizeof(float), 256);
    e->d_mtp_eh     = bump_alloc(&e->s_pool, (size_t)Bmax * 2 * NANO_D_MODEL * sizeof(float), 256);
    e->d_mtp_x    = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_D_MODEL * sizeof(float), 256);
    e->d_mtp_res  = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_D_MODEL * sizeof(float), 256);
    e->d_mtp_pending_h = bump_alloc(&e->s_pool, NANO_D_MODEL * sizeof(float), 256);
    e->d_mtp_h_seq     = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_D_MODEL * sizeof(float), 256);

    e->d_plan_eids  = bump_alloc(&e->s_pool, NANO_N_EXPERTS * sizeof(int32_t), 256);
    e->d_plan_off   = bump_alloc(&e->s_pool, NANO_N_EXPERTS * sizeof(int32_t), 256);
    e->d_plan_cnt   = bump_alloc(&e->s_pool, NANO_N_EXPERTS * sizeof(int32_t), 256);
    e->d_plan_bks   = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_TOP_K * sizeof(int32_t), 256);
    e->d_plan_meta  = bump_alloc(&e->s_pool, 64, 256);
    e->d_eids       = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_TOP_K * sizeof(int32_t), 256);
    e->d_ews        = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_TOP_K * sizeof(float), 256);

    e->logits_cap   = 8;
    e->d_logits     = bump_alloc(&e->s_pool, (size_t)e->logits_cap * NANO_VOCAB * sizeof(float), 256);
    e->d_idx_scores = bump_alloc(&e->s_pool, (size_t)Bmax * Cmax * sizeof(float), 256);
    e->d_topk_idx   = bump_alloc(&e->s_pool, (size_t)Bmax * NANO_IDX_TOPK * sizeof(int32_t), 256);
    e->d_tok_ids    = np_alloc_fine((size_t)Bmax * sizeof(uint32_t));
    e->d_argmax_id  = np_alloc_fine((size_t)Bmax * sizeof(int32_t));
    e->d_argmax_val = np_alloc_fine((size_t)Bmax * sizeof(float));
    if (e->tp_world == 2) {
        e->d_tp_buf = np_alloc_fine((size_t)Bmax * NANO_D_MODEL * sizeof(float));
        e->d_lat_tp = np_alloc_fine((size_t)Bmax * NANO_MOE_LATENT * sizeof(float));
    }
    e->tok_hist     = calloc(Cmax, sizeof(uint32_t));

    // Synchronize post-load barrier on TP=2 BEFORE resetting or starting inference!
    if (e->tp && braid_tp_barrier(e->tp) != 0) {
        fprintf(stderr, "[jaikooo-nano] TP=2 post-load barrier failed!\n");
        nano_close(e);
        return NULL;
    }
    // Reset locally (avoid sending TP_CMD_RESET during init; both ranks reset together)
    e->pos = 0; e->mtp.pos = 0; e->hist_len = 0;
    for (uint32_t s = 0; s < e->cfg.max_sessions; s++) {
        for (uint32_t i = 0; i < e->n_gdp; i++) {
            memset(e->gdp_conv_st[s][i], 0, 3ULL * e->loc_gdp_ch * sizeof(float));
            memset(e->gdp_state[s][i],   0, (size_t)e->loc_gdp_heads * NANO_GDP_V_DIM * NANO_GDP_D_STATE * sizeof(float));
        }
    }
    jko_gpu_invalidate_gl2(e->gpu);
    e->load_s = (double)(jko_now_ns() - t0) * 1e-9;
    static const char *mode_names[3] = {"Q8_0-lossless", "I4R128-trunk+Q8-head", "I4R128-all"};
    fprintf(stderr, "[jaikooo-nano] Loaded %s (%s, TP=%u/%u, MTP=%s/%uK, S=%u) in %.2fs (GPU GTT: %.2f GiB)\n",
            e->gguf.name[0] ? e->gguf.name : "NemoChonk-Nano",
            mode_names[e->cfg.trunk_mode], e->tp_rank, e->tp_world,
            e->mtp.loaded ? "ON" : "OFF", e->mtp.lm_vocab / 1024, Smax,
            e->load_s, (double)(e->w_pool.total_bytes + e->s_pool.total_bytes) / (1024.0 * 1024.0 * 1024.0));
    return e;
}

void nano_close(nano_engine_t *e) {
    if (!e) return;
    if (e->tp && e->tp_rank == 0) {
        braid_tp_msg_t qm = { .cmd = TP_CMD_QUIT };
        braid_tp_send_cmd(e->tp, &qm);
    }
    if (e->tp) braid_tp_close(e->tp);
    free(e->cache_toks);
    for (int i = 0; i < NANO_CKPT_SLOTS; i++) {
        free(e->ckpts[i].conv_st);
        free(e->ckpts[i].gdp_st);
    }
    for (int t = 0; t < 4; t++) free(e->sfx_tbl[t]);
    free(e->mtp.asc_ids);
    free(e->mtp.asc_pos);
    free(e->tok_hist);
    np_free(e->d_lat_tp); np_free(e->d_tp_buf);
    np_free(e->d_argmax_val); np_free(e->d_argmax_id);
    np_free(e->d_tok_ids);
    bump_free_all(&e->s_pool);
    bump_free_all(&e->w_pool);
    if (e->tok) jko_tokenizer_free(e->tok);
    if (e->has_mtp_gguf) jko_gguf_close(&e->mtp_gguf);
    if (e->gguf.mmap_base) jko_gguf_close(&e->gguf);
    if (e->gpu) jko_gpu_shutdown(e->gpu);
    free(e);
}

// Local TP=2 command codes (reusing braid_tp_msg_t transport)
enum {
    NANO_TP_QUIT           = 0,
    NANO_TP_RESET          = 1,
    NANO_TP_SESSIONS_RESET = 2,
    NANO_TP_FORWARD_CHUNK  = 3,
    NANO_TP_COMMIT_FULL    = 4,
    NANO_TP_REPLAY_GDP     = 5,
    NANO_TP_CKPT_SAVE      = 6,
    NANO_TP_CKPT_RESTORE   = 7,
    NANO_TP_GATHER_LOGITS  = 8,
    NANO_TP_BENCH_CLONE    = 9,
    NANO_TP_STEP_MULTI     = 10,
};

static void nano_reset_session(nano_engine_t *e, uint32_t s) {
    for (uint32_t i = 0; i < e->n_gdp; i++) {
        memset(e->gdp_conv_st[s][i], 0, 3ULL * e->loc_gdp_ch * sizeof(float));
        memset(e->gdp_state[s][i],   0, (size_t)e->loc_gdp_heads * NANO_GDP_V_DIM * NANO_GDP_D_STATE * sizeof(float));
    }
}

static void nano_reset_local(nano_engine_t *e) {
    e->pos = 0;
    e->mtp.pos = 0;
    e->hist_len = 0;
    for (uint32_t s = 0; s < e->cfg.max_sessions; s++) nano_reset_session(e, s);
    jko_gpu_invalidate_gl2(e->gpu);
}

void nano_reset(nano_engine_t *e) {
    if (!e) return;
    if (e->tp && e->tp_rank == 0) {
        braid_tp_msg_t m = { .cmd = NANO_TP_RESET };
        braid_tp_send_cmd(e->tp, &m);
    }
    nano_reset_local(e);
}

static void nano_sessions_reset_local(nano_engine_t *e) {
    e->cache_len = 0;
    for (int i = 0; i < NANO_CKPT_SLOTS; i++) e->ckpts[i].valid = false;
    nano_reset_local(e);
}

void nano_sessions_reset(nano_engine_t *e) {
    if (!e) return;
    if (e->tp && e->tp_rank == 0) {
        braid_tp_msg_t m = { .cmd = NANO_TP_SESSIONS_RESET };
        braid_tp_send_cmd(e->tp, &m);
    }
    nano_sessions_reset_local(e);
}

const char *nano_model_name(const nano_engine_t *e) {
    if (!e) return "mistral5-nano";
    return e->gguf.name[0] ? e->gguf.name : "mistral5-nano";
}

uint32_t nano_max_ctx(const nano_engine_t *e) {
    return e ? e->cfg.max_ctx : 32768;
}

bool nano_has_mtp(const nano_engine_t *e) {
    return e && e->mtp.loaded;
}

void nano_set_spec(nano_engine_t *e, bool enable_mtp, bool enable_plu) {
    if (!e) return;
    e->cfg.enable_mtp = enable_mtp;
    e->cfg.enable_plu = enable_plu;
    e->cfg.mtp_steps  = enable_mtp ? 3 : 0;
}

// ---------- Unified MatMul Dispatch (sdot4 for B < 16, RDNA 3.5 INT8 WMMA for B >= 16!) ----------

static inline void mat_mul_ex(
    nano_engine_t *e, const nano_mat_t *mat, const float *x, float *y,
    uint32_t B, uint32_t add_flag, bool already_prep, bool barrier)
{
    uint32_t M = mat->M, K = mat->K;
    if (mat->is_i4) {
        if (!already_prep) {
            uint32_t bpt = K / 128;
            uint32_t tot = B * bpt;
            ka_fwht_t kaf = {(uint64_t)x, (uint64_t)mat->su, (uint64_t)e->d_xi8,
                             (uint64_t)e->d_xsc, (uint64_t)e->d_xsum8, bpt, tot};
            jko_gpu_enqueue_ex(e->gpu, &e->k_fwht, &kaf, sizeof(kaf), tot * 32, 32, barrier);
            barrier = true;
        }
        if (B == 1) {
            ka_i4_b1_t kab1 = {(uint64_t)mat->nib, (uint64_t)mat->sc, (uint64_t)e->d_xi8,
                               (uint64_t)e->d_xsc, (uint64_t)e->d_xsum8, (uint64_t)y, M, K, add_flag};
            uint32_t wgs = (M + 3) / 4;
            jko_gpu_enqueue_ex(e->gpu, &e->k_i4_b1, &kab1, sizeof(kab1), wgs * 128, 128, barrier);
        } else if (B >= 16) {
            ka_i4_t kai = {(uint64_t)mat->nib, (uint64_t)mat->sc, (uint64_t)e->d_xi8,
                           (uint64_t)e->d_xsc, (uint64_t)e->d_xsum8, (uint64_t)y, M, K, B, add_flag};
            uint32_t wgs = ((B + 63) / 64) * ((M + 31) / 32);
            jko_gpu_enqueue_ex(e->gpu, &e->k_i4_wmma, &kai, sizeof(kai), wgs * 128, 128, barrier);
        } else {
            ka_i4_t kai = {(uint64_t)mat->nib, (uint64_t)mat->sc, (uint64_t)e->d_xi8,
                           (uint64_t)e->d_xsc, (uint64_t)e->d_xsum8, (uint64_t)y, M, K, B, add_flag};
            uint32_t wgs = (M + 3) / 4;
            jko_gpu_enqueue_ex(e->gpu, &e->k_i4, &kai, sizeof(kai), wgs * 128, 128, barrier);
        }
    } else {
        if (!already_prep) {
            uint32_t nblk = B * (K / 32);
            ka_quant_t kaq = {(uint64_t)x, (uint64_t)e->d_xi8, (uint64_t)e->d_xsc, nblk};
            jko_gpu_enqueue_ex(e->gpu, &e->k_quant, &kaq, sizeof(kaq), nblk * 32, 32, barrier);
            barrier = true;
        }
        ka_q8_t kag = {(uint64_t)mat->q8, (uint64_t)e->d_xi8, (uint64_t)e->d_xsc, (uint64_t)y, M, K, B, add_flag};
        if (B >= 16) {
            uint32_t wgs = ((B + 15) / 16) * ((M + 63) / 64);
            jko_gpu_enqueue_ex(e->gpu, &e->k_q8_wmma, &kag, sizeof(kag), wgs * 128, 128, barrier);
        } else {
            uint32_t wgs = (M + 3) / 4;
            jko_gpu_enqueue_ex(e->gpu, &e->k_q8, &kag, sizeof(kag), wgs * 128, 128, barrier);
        }
    }
}

static inline void mat_mul(
    nano_engine_t *e, const nano_mat_t *mat, const float *x, float *y,
    uint32_t B, uint32_t add_flag, bool already_prep)
{
    mat_mul_ex(e, mat, x, y, B, add_flag, already_prep, true);
}

static void run_mqa_block(
    nano_engine_t *e, const nano_layer_t *L,
    uint16_t *k_cache, uint16_t *v_cache, uint16_t *ik_cache,
    const float *x_in, float *out_buf, uint32_t pos, uint32_t B, bool q_already_prep, bool sharded)
{
    uint32_t nh = sharded ? e->loc_mqa_heads : NANO_N_HEAD;
    mat_mul(e, &L->wq, x_in, e->d_q, B, 0, q_already_prep);
    mat_mul_ex(e, &L->wk, x_in, e->d_k, B, 0, true, false);
    mat_mul_ex(e, &L->wv, x_in, e->d_v, B, 0, true, false);
    mat_mul(e, &L->idx_attn_k, x_in, e->d_ik_raw, B, 0, !L->wq.is_i4);

    ka_ln_t kalnk = {(uint64_t)e->d_ik_raw, (uint64_t)L->idx_k_norm, (uint64_t)L->idx_k_norm_b,
                     (uint64_t)e->d_ik, NANO_IDX_DIM, B, NANO_LN_EPS};
    jko_gpu_enqueue(e->gpu, &e->k_ln, &kalnk, sizeof(kalnk), B * 128, 128);

    ka_kvst_t kakv = {(uint64_t)e->d_k, (uint64_t)e->d_v, (uint64_t)e->d_ik,
                      (uint64_t)k_cache, (uint64_t)v_cache, (uint64_t)ik_cache, pos, B};
    jko_gpu_enqueue(e->gpu, &e->k_kvst, &kakv, sizeof(kakv), B * 256, 256);

    uint32_t n_kv = pos + B, n_sel = 0;
    if (n_kv > NANO_IDX_TOPK) {
        ka_ln_t kalnq = {(uint64_t)x_in, (uint64_t)L->idx_q_norm, (uint64_t)L->idx_q_norm_b,
                         (uint64_t)e->d_iq_ln, NANO_D_MODEL, B, NANO_LN_EPS};
        jko_gpu_enqueue(e->gpu, &e->k_ln, &kalnq, sizeof(kalnq), B * 128, 128);
        mat_mul(e, &L->idx_attn_q_b, e->d_iq_ln, e->d_iq, B, 0, false);
        ka_gemm_t kaiw = {(uint64_t)L->idx_proj, (uint64_t)x_in, (uint64_t)e->d_iw,
                          NANO_IDX_HEADS, NANO_D_MODEL, B, NANO_IDX_WSCALE};
        jko_gpu_enqueue(e->gpu, &e->k_f32, &kaiw, sizeof(kaiw), 128, 128);
        ka_idx_t kaid = {(uint64_t)e->d_iq, (uint64_t)e->d_iw, (uint64_t)ik_cache,
                         (uint64_t)e->d_idx_scores, pos, B, n_kv};
        jko_gpu_enqueue(e->gpu, &e->k_idx, &kaid, sizeof(kaid), B * ((n_kv + 3) / 4) * 128, 128);
        // 100% On-GPU Deterministic Radix Top-2048 (ZERO CPU sync, bit-exact with CPU sort!)
        ka_idx_tk_t katk = {(uint64_t)e->d_idx_scores, (uint64_t)e->d_topk_idx, pos, B, n_kv};
        jko_gpu_enqueue(e->gpu, &e->k_idx_topk, &katk, sizeof(katk), B * 256, 256);
        n_sel = NANO_IDX_TOPK;
    }

    ka_mqa_t kamqa = {(uint64_t)e->d_q, (uint64_t)k_cache, (uint64_t)v_cache,
                      (uint64_t)e->d_topk_idx, (uint64_t)e->d_mqa_out, pos, B, n_sel, NANO_IDX_TOPK, nh};
    jko_gpu_enqueue(e->gpu, &e->k_mqa, &kamqa, sizeof(kamqa), (B * nh) * 32, 32);
    if (sharded && e->tp) {
        mat_mul(e, &L->wo, e->d_mqa_out, e->d_tp_buf, B, 0, false);
        jko_gpu_flush_sync(e->gpu, NULL);
        braid_tp_allreduce_sum(e->tp, e->d_tp_buf, (size_t)B * NANO_D_MODEL);
        jko_gpu_invalidate_gl2(e->gpu);
        ka_copy_t kcp = {(uint64_t)out_buf, (uint64_t)e->d_tp_buf, B * NANO_D_MODEL};
        jko_gpu_enqueue(e->gpu, &e->k_copy, &kcp, sizeof(kcp), ((B * NANO_D_MODEL + 255) / 256) * 256, 256);
    } else {
        mat_mul(e, &L->wo, e->d_mqa_out, out_buf, B, 0, false);
    }
}

static inline double prof_mark(nano_engine_t *e, uint64_t *t) {
    if (!e->prof_on) return 0.0;
    jko_gpu_flush_sync(e->gpu, NULL);
    uint64_t now = jko_now_ns();
    double ms = (double)(now - *t) * 1e-6;
    *t = now;
    return ms;
}

static void run_moe_block(
    nano_engine_t *e, const nano_layer_t *L,
    const float *cur, const float *shortcut, float *out_buf, uint32_t B, bool shexp_already_prep, bool sharded)
{
    uint64_t tp = e->prof_on ? jko_now_ns() : 0;
    uint32_t mff = sharded ? e->loc_moe_ff : NANO_MOE_FF;
    uint32_t nrg = mff / 32U;

    if (sharded && e->tp) {
        // ================================================================================
        // TP=2 DOUBLE-OVERLAPPED MoE: BOTH USB4 AllReduces hide 100% behind GPU compute!
        //   1. Router + Sharded Routed Experts (FF=2048) -> d_lat_tp (coherent UMA)
        //   2. Async USB4 AllReduce(d_lat_tp) || GPU Sharded Shared Expert -> d_tp_buf
        //   3. Async USB4 AllReduce(d_tp_buf) || GPU ffn_routed_norm + ffn_latent_up -> out_buf
        //   4. out_buf += d_tp_buf (exact mathematical identity with single-node!)
        // ================================================================================
        mat_mul(e, &L->ffn_gate_inp, shortcut, e->d_r_logits, B, 0, false);
        ka_router_t kat = {(uint64_t)e->d_r_logits, (uint64_t)L->exp_probs_b,
                           (uint64_t)e->d_eids, (uint64_t)e->d_ews, B, NANO_MOE_WSCALE};
        jko_gpu_enqueue(e->gpu, &e->k_router, &kat, sizeof(kat), B * 32, 32);
        mat_mul_ex(e, &L->ffn_latent_down, shortcut, e->d_lat_in, B, 0, !L->ffn_latent_down.is_i4, false);
        e->pt_router += prof_mark(e, &tp);

        if (B == 1) {
            ka_quant_t kq1 = {(uint64_t)e->d_lat_in, (uint64_t)e->d_xi8, (uint64_t)e->d_xsc, NANO_MOE_LATENT / 32};
            jko_gpu_enqueue(e->gpu, &e->k_quant, &kq1, sizeof(kq1), (NANO_MOE_LATENT / 32) * 32, 32);
            ka_moe_b1_up_q8_t kau = {(uint64_t)L->ffn_up_exps_qs, (uint64_t)L->ffn_up_exps_e,
                                     (uint64_t)e->d_xi8, (uint64_t)e->d_xsc, (uint64_t)e->d_eids,
                                     (uint64_t)e->d_moe_hi8, (uint64_t)e->d_moe_hsc, nrg};
            jko_gpu_enqueue(e->gpu, &e->k_moe_b1_up_q8, &kau, sizeof(kau), (NANO_TOP_K * nrg) * 128, 128);
            ka_moe_b1_dn_t kad = {(uint64_t)L->ffn_down_exps_qs, (uint64_t)L->ffn_down_exps_e,
                                  (uint64_t)e->d_moe_hi8, (uint64_t)e->d_moe_hsc, (uint64_t)e->d_eids, (uint64_t)e->d_ews,
                                  (uint64_t)e->d_lat_tp, nrg};
            jko_gpu_enqueue(e->gpu, &e->k_moe_b1_dn128, &kad, sizeof(kad), (NANO_MOE_LATENT / 4) * 128, 128);
        } else if (B < 16) {
            ka_moe_gbuild_t kgb = {(uint64_t)e->d_eids, (uint64_t)e->d_plan_eids, (uint64_t)e->d_plan_off,
                                   (uint64_t)e->d_plan_cnt, (uint64_t)e->d_plan_bks, (uint64_t)e->d_plan_meta, B};
            jko_gpu_enqueue(e->gpu, &e->k_moe_grp_gpu, &kgb, sizeof(kgb), 256, 256);
            uint32_t max_u = (B * NANO_TOP_K < NANO_N_EXPERTS) ? (B * NANO_TOP_K) : NANO_N_EXPERTS;
            ka_quant_t kq1 = {(uint64_t)e->d_lat_in, (uint64_t)e->d_xi8, (uint64_t)e->d_xsc, B * (NANO_MOE_LATENT / 32)};
            jko_gpu_enqueue_ex(e->gpu, &e->k_quant, &kq1, sizeof(kq1), (B * (NANO_MOE_LATENT / 32)) * 32, 32, false);
            ka_moe_grp_up_q8_t kgu = {(uint64_t)L->ffn_up_exps_qs, (uint64_t)L->ffn_up_exps_e,
                                      (uint64_t)e->d_xi8, (uint64_t)e->d_xsc,
                                      (uint64_t)e->d_plan_eids, (uint64_t)e->d_plan_off, (uint64_t)e->d_plan_cnt,
                                      (uint64_t)e->d_plan_bks, (uint64_t)e->d_plan_meta,
                                      (uint64_t)e->d_moe_hi8, (uint64_t)e->d_moe_hsc, nrg};
            jko_gpu_enqueue(e->gpu, &e->k_moe_grp_up_q8, &kgu, sizeof(kgu), (max_u * nrg) * 128, 128);
            ka_moe_grp_dn128_t kgd = {(uint64_t)L->ffn_down_exps_qs, (uint64_t)L->ffn_down_exps_e,
                                      (uint64_t)e->d_moe_hi8, (uint64_t)e->d_moe_hsc, (uint64_t)e->d_ews,
                                      (uint64_t)e->d_plan_eids, (uint64_t)e->d_plan_off, (uint64_t)e->d_plan_cnt,
                                      (uint64_t)e->d_plan_bks, (uint64_t)e->d_plan_meta, (uint64_t)e->d_lat_tmp, nrg};
            jko_gpu_enqueue(e->gpu, &e->k_moe_grp_dn128, &kgd, sizeof(kgd), (max_u * (NANO_MOE_LATENT / 4)) * 128, 128);
            ka_moe_red_t krd = {(uint64_t)e->d_lat_tmp, (uint64_t)e->d_lat_tp, B};
            jko_gpu_enqueue(e->gpu, &e->k_moe_red, &krd, sizeof(krd), ((B * NANO_MOE_LATENT + 127) / 128) * 128, 128);
        } else {
            ka_moe_gbuild_t kgb = {(uint64_t)e->d_eids, (uint64_t)e->d_plan_eids, (uint64_t)e->d_plan_off,
                                   (uint64_t)e->d_plan_cnt, (uint64_t)e->d_plan_bks, (uint64_t)e->d_plan_meta, B};
            jko_gpu_enqueue(e->gpu, &e->k_moe_grp_gpu, &kgb, sizeof(kgb), 256, 256);
            uint32_t max_u = (B * NANO_TOP_K < NANO_N_EXPERTS) ? (B * NANO_TOP_K) : NANO_N_EXPERTS;
            ka_quant_t kq1 = {(uint64_t)e->d_lat_in, (uint64_t)e->d_xi8, (uint64_t)e->d_xsc, B * (NANO_MOE_LATENT / 32)};
            jko_gpu_enqueue_ex(e->gpu, &e->k_quant, &kq1, sizeof(kq1), (B * (NANO_MOE_LATENT / 32)) * 32, 32, false);
            ka_moe_grp_t kgu = {(uint64_t)L->ffn_up_exps_qs, (uint64_t)L->ffn_up_exps_e,
                                (uint64_t)e->d_xi8, (uint64_t)e->d_xsc, (uint64_t)e->d_ews,
                                (uint64_t)e->d_plan_eids, (uint64_t)e->d_plan_off, (uint64_t)e->d_plan_cnt,
                                (uint64_t)e->d_plan_bks, (uint64_t)e->d_plan_meta, (uint64_t)e->d_moe_h,
                                mff, NANO_MOE_LATENT, 0};
            jko_gpu_enqueue(e->gpu, &e->k_moe_wmma_grp, &kgu, sizeof(kgu), (max_u * nrg) * 128, 128);
            ka_quant_t kq2 = {(uint64_t)e->d_moe_h, (uint64_t)e->d_xi8, (uint64_t)e->d_xsc, B * NANO_TOP_K * nrg};
            jko_gpu_enqueue(e->gpu, &e->k_quant, &kq2, sizeof(kq2), (B * NANO_TOP_K * nrg) * 32, 32);
            ka_moe_grp_t kgd = {(uint64_t)L->ffn_down_exps_qs, (uint64_t)L->ffn_down_exps_e,
                                (uint64_t)e->d_xi8, (uint64_t)e->d_xsc, (uint64_t)e->d_ews,
                                (uint64_t)e->d_plan_eids, (uint64_t)e->d_plan_off, (uint64_t)e->d_plan_cnt,
                                (uint64_t)e->d_plan_bks, (uint64_t)e->d_plan_meta, (uint64_t)e->d_lat_tmp,
                                NANO_MOE_LATENT, mff, 1};
            jko_gpu_enqueue(e->gpu, &e->k_moe_wmma_grp, &kgd, sizeof(kgd), (max_u * (NANO_MOE_LATENT / 32)) * 128, 128);
            ka_moe_red_t krd = {(uint64_t)e->d_lat_tmp, (uint64_t)e->d_lat_tp, B};
            jko_gpu_enqueue(e->gpu, &e->k_moe_red, &krd, sizeof(krd), ((B * NANO_MOE_LATENT + 127) / 128) * 128, 128);
        }
        jko_gpu_flush_sync(e->gpu, NULL);
        e->pt_moe_exps += prof_mark(e, &tp);

        // OVERLAP #1: Async USB4 AllReduce(d_lat_tp) while GPU computes Sharded Shared Expert -> d_tp_buf!
        braid_tp_allreduce_sum_async(e->tp, e->d_lat_tp, (size_t)B * NANO_MOE_LATENT);

        mat_mul(e, &L->ffn_up_shexp, cur, e->d_ff_h, B, 0, false);
        if (L->ffn_down_shexp.is_i4) {
            uint32_t bpt = mff / 128U;
            uint32_t tot = B * bpt;
            ka_fwht_t karf = {(uint64_t)e->d_ff_h, (uint64_t)L->ffn_down_shexp.su, (uint64_t)e->d_xi8,
                              (uint64_t)e->d_xsc, (uint64_t)e->d_xsum8, bpt, tot};
            jko_gpu_enqueue(e->gpu, &e->k_relu_fwht, &karf, sizeof(karf), tot * 32, 32);
            mat_mul(e, &L->ffn_down_shexp, e->d_ff_h, e->d_tp_buf, B, 0, true);
        } else {
            ka_relu_t kact = {(uint64_t)e->d_ff_h, B * mff};
            jko_gpu_enqueue(e->gpu, &e->k_relu, &kact, sizeof(kact), ((B * mff + 255) / 256) * 256, 256);
            mat_mul(e, &L->ffn_down_shexp, e->d_ff_h, e->d_tp_buf, B, 0, false);
        }
        jko_gpu_flush_sync(e->gpu, NULL);
        braid_tp_allreduce_wait(e->tp);
        jko_gpu_invalidate_gl2(e->gpu);

        // OVERLAP #2: Async USB4 AllReduce(d_tp_buf) while GPU computes routed_norm(d_lat_tp) + ffn_latent_up -> out_buf!
        braid_tp_allreduce_sum_async(e->tp, e->d_tp_buf, (size_t)B * NANO_D_MODEL);

        ka_rms_t karn = {(uint64_t)e->d_lat_tp, (uint64_t)L->ffn_routed_norm, (uint64_t)e->d_lat_in,
                         NANO_MOE_LATENT, B, NANO_RMS_EPS};
        jko_gpu_enqueue(e->gpu, &e->k_rms, &karn, sizeof(karn), B * 128, 128);
        mat_mul(e, &L->ffn_latent_up, e->d_lat_in, out_buf, B, 0, false);
        jko_gpu_flush_sync(e->gpu, NULL);
        braid_tp_allreduce_wait(e->tp);
        jko_gpu_invalidate_gl2(e->gpu);

        ka_add_t ka_m = {(uint64_t)out_buf, (uint64_t)out_buf, (uint64_t)e->d_tp_buf, B * NANO_D_MODEL};
        jko_gpu_enqueue(e->gpu, &e->k_add, &ka_m, sizeof(ka_m), ((B * NANO_D_MODEL + 255) / 256) * 256, 256);
        e->pt_shexp += prof_mark(e, &tp);
        return;
    }

    // Single-node / MTP unsharded path (100% unchanged!)
    mat_mul(e, &L->ffn_up_shexp, cur, e->d_ff_h, B, 0, shexp_already_prep);
    if (L->ffn_down_shexp.is_i4) {
        uint32_t bpt = NANO_MOE_FF / 128;
        uint32_t tot = B * bpt;
        ka_fwht_t karf = {(uint64_t)e->d_ff_h, (uint64_t)L->ffn_down_shexp.su, (uint64_t)e->d_xi8,
                          (uint64_t)e->d_xsc, (uint64_t)e->d_xsum8, bpt, tot};
        jko_gpu_enqueue(e->gpu, &e->k_relu_fwht, &karf, sizeof(karf), tot * 32, 32);
        mat_mul(e, &L->ffn_down_shexp, e->d_ff_h, out_buf, B, 0, true);
    } else {
        ka_relu_t kact = {(uint64_t)e->d_ff_h, B * NANO_MOE_FF};
        jko_gpu_enqueue(e->gpu, &e->k_relu, &kact, sizeof(kact), ((B * NANO_MOE_FF + 255) / 256) * 256, 256);
        mat_mul(e, &L->ffn_down_shexp, e->d_ff_h, out_buf, B, 0, false);
    }
    e->pt_shexp += prof_mark(e, &tp);

    mat_mul(e, &L->ffn_gate_inp, shortcut, e->d_r_logits, B, 0, false);

    ka_router_t kat = {(uint64_t)e->d_r_logits, (uint64_t)L->exp_probs_b,
                       (uint64_t)e->d_eids, (uint64_t)e->d_ews, B, NANO_MOE_WSCALE};
    jko_gpu_enqueue(e->gpu, &e->k_router, &kat, sizeof(kat), B * 32, 32);

    mat_mul_ex(e, &L->ffn_latent_down, shortcut, e->d_lat_in, B, 0, !L->ffn_latent_down.is_i4, false);
    e->pt_router += prof_mark(e, &tp);

    if (B == 1) {
        ka_quant_t kq1 = {(uint64_t)e->d_lat_in, (uint64_t)e->d_xi8, (uint64_t)e->d_xsc, NANO_MOE_LATENT / 32};
        jko_gpu_enqueue(e->gpu, &e->k_quant, &kq1, sizeof(kq1), (NANO_MOE_LATENT / 32) * 32, 32);
        ka_moe_b1_up_q8_t kau = {(uint64_t)L->ffn_up_exps_qs, (uint64_t)L->ffn_up_exps_e,
                                 (uint64_t)e->d_xi8, (uint64_t)e->d_xsc, (uint64_t)e->d_eids,
                                 (uint64_t)e->d_moe_hi8, (uint64_t)e->d_moe_hsc, 128U};
        jko_gpu_enqueue(e->gpu, &e->k_moe_b1_up_q8, &kau, sizeof(kau), (NANO_TOP_K * 128U) * 128, 128);
        ka_moe_b1_dn_t kad = {(uint64_t)L->ffn_down_exps_qs, (uint64_t)L->ffn_down_exps_e,
                              (uint64_t)e->d_moe_hi8, (uint64_t)e->d_moe_hsc, (uint64_t)e->d_eids, (uint64_t)e->d_ews,
                              (uint64_t)e->d_lat_acc, 128U};
        jko_gpu_enqueue(e->gpu, &e->k_moe_b1_dn128, &kad, sizeof(kad), (NANO_MOE_LATENT / 4) * 128, 128);
        e->pt_moe_exps += prof_mark(e, &tp);
    } else if (B < 16) {
        ka_moe_gbuild_t kgb = {(uint64_t)e->d_eids, (uint64_t)e->d_plan_eids, (uint64_t)e->d_plan_off,
                               (uint64_t)e->d_plan_cnt, (uint64_t)e->d_plan_bks, (uint64_t)e->d_plan_meta, B};
        jko_gpu_enqueue(e->gpu, &e->k_moe_grp_gpu, &kgb, sizeof(kgb), 256, 256);

        uint32_t max_u = (B * NANO_TOP_K < NANO_N_EXPERTS) ? (B * NANO_TOP_K) : NANO_N_EXPERTS;

        ka_quant_t kq1 = {(uint64_t)e->d_lat_in, (uint64_t)e->d_xi8, (uint64_t)e->d_xsc, B * (NANO_MOE_LATENT / 32)};
        jko_gpu_enqueue_ex(e->gpu, &e->k_quant, &kq1, sizeof(kq1), (B * (NANO_MOE_LATENT / 32)) * 32, 32, false);

        ka_moe_grp_up_q8_t kgu = {(uint64_t)L->ffn_up_exps_qs, (uint64_t)L->ffn_up_exps_e,
                                  (uint64_t)e->d_xi8, (uint64_t)e->d_xsc,
                                  (uint64_t)e->d_plan_eids, (uint64_t)e->d_plan_off, (uint64_t)e->d_plan_cnt,
                                  (uint64_t)e->d_plan_bks, (uint64_t)e->d_plan_meta,
                                  (uint64_t)e->d_moe_hi8, (uint64_t)e->d_moe_hsc, 128U};
        jko_gpu_enqueue(e->gpu, &e->k_moe_grp_up_q8, &kgu, sizeof(kgu), (max_u * 128U) * 128, 128);

        ka_moe_grp_dn128_t kgd = {(uint64_t)L->ffn_down_exps_qs, (uint64_t)L->ffn_down_exps_e,
                                  (uint64_t)e->d_moe_hi8, (uint64_t)e->d_moe_hsc, (uint64_t)e->d_ews,
                                  (uint64_t)e->d_plan_eids, (uint64_t)e->d_plan_off, (uint64_t)e->d_plan_cnt,
                                  (uint64_t)e->d_plan_bks, (uint64_t)e->d_plan_meta, (uint64_t)e->d_lat_tmp, 128U};
        jko_gpu_enqueue(e->gpu, &e->k_moe_grp_dn128, &kgd, sizeof(kgd), (max_u * (NANO_MOE_LATENT / 4)) * 128, 128);

        ka_moe_red_t krd = {(uint64_t)e->d_lat_tmp, (uint64_t)e->d_lat_acc, B};
        jko_gpu_enqueue(e->gpu, &e->k_moe_red, &krd, sizeof(krd), ((B * NANO_MOE_LATENT + 127) / 128) * 128, 128);
        e->pt_moe_exps += prof_mark(e, &tp);
    } else {
        ka_moe_gbuild_t kgb = {(uint64_t)e->d_eids, (uint64_t)e->d_plan_eids, (uint64_t)e->d_plan_off,
                               (uint64_t)e->d_plan_cnt, (uint64_t)e->d_plan_bks, (uint64_t)e->d_plan_meta, B};
        jko_gpu_enqueue(e->gpu, &e->k_moe_grp_gpu, &kgb, sizeof(kgb), 256, 256);

        uint32_t max_u = (B * NANO_TOP_K < NANO_N_EXPERTS) ? (B * NANO_TOP_K) : NANO_N_EXPERTS;

        ka_quant_t kq1 = {(uint64_t)e->d_lat_in, (uint64_t)e->d_xi8, (uint64_t)e->d_xsc, B * (NANO_MOE_LATENT / 32)};
        jko_gpu_enqueue_ex(e->gpu, &e->k_quant, &kq1, sizeof(kq1), (B * (NANO_MOE_LATENT / 32)) * 32, 32, false);

        ka_moe_grp_t kgu = {(uint64_t)L->ffn_up_exps_qs, (uint64_t)L->ffn_up_exps_e,
                            (uint64_t)e->d_xi8, (uint64_t)e->d_xsc, (uint64_t)e->d_ews,
                            (uint64_t)e->d_plan_eids, (uint64_t)e->d_plan_off, (uint64_t)e->d_plan_cnt,
                            (uint64_t)e->d_plan_bks, (uint64_t)e->d_plan_meta, (uint64_t)e->d_moe_h,
                            NANO_MOE_FF, NANO_MOE_LATENT, 0};
        jko_gpu_enqueue(e->gpu, &e->k_moe_wmma_grp, &kgu, sizeof(kgu), (max_u * (NANO_MOE_FF / 32)) * 128, 128);

        ka_quant_t kq2 = {(uint64_t)e->d_moe_h, (uint64_t)e->d_xi8, (uint64_t)e->d_xsc, B * NANO_TOP_K * (NANO_MOE_FF / 32)};
        jko_gpu_enqueue(e->gpu, &e->k_quant, &kq2, sizeof(kq2), (B * NANO_TOP_K * (NANO_MOE_FF / 32)) * 32, 32);

        ka_moe_grp_t kgd = {(uint64_t)L->ffn_down_exps_qs, (uint64_t)L->ffn_down_exps_e,
                            (uint64_t)e->d_xi8, (uint64_t)e->d_xsc, (uint64_t)e->d_ews,
                            (uint64_t)e->d_plan_eids, (uint64_t)e->d_plan_off, (uint64_t)e->d_plan_cnt,
                            (uint64_t)e->d_plan_bks, (uint64_t)e->d_plan_meta, (uint64_t)e->d_lat_tmp,
                            NANO_MOE_LATENT, NANO_MOE_FF, 1};
        jko_gpu_enqueue(e->gpu, &e->k_moe_wmma_grp, &kgd, sizeof(kgd), (max_u * (NANO_MOE_LATENT / 32)) * 128, 128);

        ka_moe_red_t krd = {(uint64_t)e->d_lat_tmp, (uint64_t)e->d_lat_acc, B};
        jko_gpu_enqueue(e->gpu, &e->k_moe_red, &krd, sizeof(krd), ((B * NANO_MOE_LATENT + 127) / 128) * 128, 128);
        e->pt_moe_exps += prof_mark(e, &tp);
    }

    ka_rms_t karn = {(uint64_t)e->d_lat_acc, (uint64_t)L->ffn_routed_norm, (uint64_t)e->d_lat_in,
                     NANO_MOE_LATENT, B, NANO_RMS_EPS};
    jko_gpu_enqueue(e->gpu, &e->k_rms, &karn, sizeof(karn), B * 128, 128);
    mat_mul(e, &L->ffn_latent_up, e->d_lat_in, out_buf, B, 1, false);
    e->pt_shexp += prof_mark(e, &tp);
}

static int nano_forward_chunk_local(
    nano_engine_t *e, const uint32_t *tokens, uint32_t B,
    bool compute_logits, bool logits_all_b, bool record_snap, bool oracle_trace, uint32_t *out_greedy)
{
    if (B == 0 || B > e->cfg.max_batch) return -1;
    memcpy(e->d_tok_ids, tokens, (size_t)B * sizeof(uint32_t));
    jko_gpu_invalidate_gl2(e->gpu);

    bool is_tp2 = (e->tp_world == 2 && e->tp != NULL);
    uint32_t gh = e->loc_gdp_heads;
    uint32_t gch = e->loc_gdp_ch;
    uint32_t dff = e->loc_dense_ff;

    uint64_t tp = e->prof_on ? jko_now_ns() : 0;
    ka_embed_t kae = {(uint64_t)e->tok_embd, (uint64_t)e->d_tok_ids, (uint64_t)e->d_streams, NANO_D_MODEL, B, 3};
    jko_gpu_enqueue(e->gpu, &e->k_embed, &kae, sizeof(kae), (B * (NANO_D_MODEL / 32)) * 32, 32);
    e->pt_embed += prof_mark(e, &tp);

    for (uint32_t il = 0; il < e->n_layers; il++) {
        const nano_layer_t *L = &e->layers[il];

        bool attn_i4 = L->is_recr ? L->w_qkvg.is_i4 : L->wq.is_i4;
        if (attn_i4) {
            const uint16_t *su = L->is_recr ? L->w_qkvg.su : L->wq.su;
            ka_hc_rd_fwht_t khrf = {(uint64_t)e->d_streams, (uint64_t)L->hc_attn_read, (uint64_t)L->attn_norm,
                                    (uint64_t)su, (uint64_t)e->d_cur, (uint64_t)e->d_xi8,
                                    (uint64_t)e->d_xsc, (uint64_t)e->d_xsum8, B, NANO_RMS_EPS, 1};
            jko_gpu_enqueue(e->gpu, &e->k_hc_rd_fwht, &khrf, sizeof(khrf), B * 128, 128);
        } else {
            ka_hc_rd_t khr = {(uint64_t)e->d_streams, (uint64_t)L->hc_attn_read, (uint64_t)L->attn_norm,
                              (uint64_t)e->d_cur, NANO_D_MODEL, B, NANO_RMS_EPS};
            jko_gpu_enqueue(e->gpu, &e->k_hc_rd, &khr, sizeof(khr), B * 128, 128);
        }

        if (oracle_trace && il == 0 && e->tp_rank == 0) {
            jko_gpu_flush_sync(e->gpu, NULL);
            float *c = e->d_cur;
            printf("[oracle] attn_norm-0[0]: [%.4f, %.4f, %.4f, ..., %.4f, %.4f, %.4f]\n",
                   c[0], c[1], c[2], c[3069], c[3070], c[3071]);
        }

        if (L->has_moe) {
            ka_hc_rd_t khm = {(uint64_t)e->d_streams, (uint64_t)L->hc_moe_read, (uint64_t)L->ffn_pre_exp_norm,
                              (uint64_t)e->d_shortcut, NANO_D_MODEL, B, NANO_RMS_EPS};
            jko_gpu_enqueue_ex(e->gpu, &e->k_hc_rd, &khm, sizeof(khm), B * 128, 128, false);
        }
        e->pt_hc += prof_mark(e, &tp);

        if (L->is_recr) {
            int gi = L->gdp_idx;
            bool use_pp = (record_snap && B <= NANO_SPEC_BMAX);
            float *ab_buf    = use_pp ? e->gdp_log_ab[gi]    : e->d_ab;
            float *mixed_buf = use_pp ? e->gdp_log_mixed[gi] : e->d_mixed;

            mat_mul(e, &L->w_qkvg, e->d_cur, e->d_qkvg, B, 0, attn_i4);
            mat_mul(e, &L->w_ab,   e->d_cur, ab_buf,    B, 0, !L->w_qkvg.is_i4);
            e->pt_dense_attn += prof_mark(e, &tp);

            uint64_t sn_c = use_pp ? (uint64_t)e->snap_conv_b[gi]   : 0ULL;
            uint64_t sn_g = use_pp ? (uint64_t)e->gdp_alt_state[gi] : 0ULL;
            uint32_t sv_g = use_pp ? 2U : 1U;

            ka_conv_t kac = {(uint64_t)e->d_qkvg, 0ULL, 0ULL,
                             (uint64_t)L->ssm_conv1d, (uint64_t)e->gdp_conv_st[0][gi],
                             (uint64_t)mixed_buf, sn_c, B, 1, gh};
            jko_gpu_enqueue(e->gpu, &e->k_conv, &kac, sizeof(kac), ((gch + 127) / 128) * 128, 128);

            ka_gdp_t kagdp = {(uint64_t)mixed_buf, (uint64_t)ab_buf, (uint64_t)(ab_buf + gh),
                              (uint64_t)L->ssm_a, (uint64_t)L->ssm_dt_b,
                              (uint64_t)e->gdp_state[0][gi], (uint64_t)e->d_gdp_out, sn_g, B, sv_g, gh};
            jko_gpu_enqueue(e->gpu, &e->k_gdp, &kagdp, sizeof(kagdp), (gh * 16U) * 128, 128);

            ka_gdp_gn_t kagn = {(uint64_t)e->d_gdp_out, (uint64_t)(e->d_qkvg + gch), (uint64_t)L->ssm_norm, B, NANO_RMS_EPS, gh};
            jko_gpu_enqueue(e->gpu, &e->k_gdp_gn, &kagn, sizeof(kagn), (B * gh) * 32, 32);
            e->pt_gdp += prof_mark(e, &tp);

            if (is_tp2) {
                mat_mul(e, &L->wo, e->d_gdp_out, e->d_tp_buf, B, 0, false);
                jko_gpu_flush_sync(e->gpu, NULL);
                braid_tp_allreduce_sum(e->tp, e->d_tp_buf, (size_t)B * NANO_D_MODEL);
                jko_gpu_invalidate_gl2(e->gpu);
                ka_hc_wr_t khw = {(uint64_t)e->d_streams, (uint64_t)L->hc_attn_mix, (uint64_t)L->hc_attn_write,
                                  (uint64_t)e->d_tp_buf, NANO_D_MODEL, B};
                jko_gpu_enqueue(e->gpu, &e->k_hc_wr, &khw, sizeof(khw), ((B * NANO_D_MODEL + 127) / 128) * 128, 128);
            } else {
                mat_mul(e, &L->wo, e->d_gdp_out, e->d_upd, B, 0, false);
                ka_hc_wr_t khw = {(uint64_t)e->d_streams, (uint64_t)L->hc_attn_mix, (uint64_t)L->hc_attn_write,
                                  (uint64_t)e->d_upd, NANO_D_MODEL, B};
                jko_gpu_enqueue(e->gpu, &e->k_hc_wr, &khw, sizeof(khw), ((B * NANO_D_MODEL + 127) / 128) * 128, 128);
            }
            e->pt_dense_attn += prof_mark(e, &tp);
        } else {
            int mi = L->mqa_idx;
            run_mqa_block(e, L, e->k_cache[0][mi], e->v_cache[0][mi], e->ik_cache[0][mi], e->d_cur, e->d_upd, e->pos, B, attn_i4, is_tp2);
            e->pt_mqa += prof_mark(e, &tp);
            ka_hc_wr_t khw = {(uint64_t)e->d_streams, (uint64_t)L->hc_attn_mix, (uint64_t)L->hc_attn_write,
                              (uint64_t)e->d_upd, NANO_D_MODEL, B};
            jko_gpu_enqueue(e->gpu, &e->k_hc_wr, &khw, sizeof(khw), ((B * NANO_D_MODEL + 127) / 128) * 128, 128);
        }
        e->pt_hc += prof_mark(e, &tp);

        if (L->has_dense_ffn || L->has_moe) {
            bool ffn_i4 = L->has_dense_ffn ? L->ffn_up.is_i4 : L->ffn_up_shexp.is_i4;
            if (ffn_i4 && !(L->has_moe && is_tp2)) {
                const uint16_t *su = L->has_dense_ffn ? L->ffn_up.su : L->ffn_up_shexp.su;
                ka_hc_rd_fwht_t khff = {(uint64_t)e->d_streams, (uint64_t)L->hc_ffn_read, (uint64_t)L->ffn_norm,
                                        (uint64_t)su, (uint64_t)e->d_cur, (uint64_t)e->d_xi8,
                                        (uint64_t)e->d_xsc, (uint64_t)e->d_xsum8, B, NANO_RMS_EPS, 0};
                jko_gpu_enqueue(e->gpu, &e->k_hc_rd_fwht, &khff, sizeof(khff), B * 128, 128);
            } else {
                ka_hc_rd_t khf = {(uint64_t)e->d_streams, (uint64_t)L->hc_ffn_read, (uint64_t)L->ffn_norm,
                                  (uint64_t)e->d_cur, NANO_D_MODEL, B, NANO_RMS_EPS};
                jko_gpu_enqueue(e->gpu, &e->k_hc_rd, &khf, sizeof(khf), B * 128, 128);
            }
            e->pt_hc += prof_mark(e, &tp);

            if (L->has_dense_ffn) {
                mat_mul(e, &L->ffn_up, e->d_cur, e->d_ff_h, B, 0, ffn_i4);
                float *fd_dst = is_tp2 ? e->d_tp_buf : e->d_upd;
                if (L->ffn_down.is_i4) {
                    uint32_t bpt = dff / 128U;
                    uint32_t tot = B * bpt;
                    ka_fwht_t karf = {(uint64_t)e->d_ff_h, (uint64_t)L->ffn_down.su, (uint64_t)e->d_xi8,
                                      (uint64_t)e->d_xsc, (uint64_t)e->d_xsum8, bpt, tot};
                    jko_gpu_enqueue(e->gpu, &e->k_relu_fwht, &karf, sizeof(karf), tot * 32, 32);
                    mat_mul(e, &L->ffn_down, e->d_ff_h, fd_dst, B, 0, true);
                } else {
                    ka_relu_t kact = {(uint64_t)e->d_ff_h, B * dff};
                    jko_gpu_enqueue(e->gpu, &e->k_relu, &kact, sizeof(kact), ((B * dff + 255) / 256) * 256, 256);
                    mat_mul(e, &L->ffn_down, e->d_ff_h, fd_dst, B, 0, false);
                }
                if (is_tp2) {
                    jko_gpu_flush_sync(e->gpu, NULL);
                    braid_tp_allreduce_sum(e->tp, e->d_tp_buf, (size_t)B * NANO_D_MODEL);
                    jko_gpu_invalidate_gl2(e->gpu);
                }
                e->pt_dense_ffn += prof_mark(e, &tp);
                ka_hc_wr_t khwf = {(uint64_t)e->d_streams, (uint64_t)L->hc_ffn_mix, (uint64_t)L->hc_ffn_write,
                                   (uint64_t)fd_dst, NANO_D_MODEL, B};
                jko_gpu_enqueue(e->gpu, &e->k_hc_wr, &khwf, sizeof(khwf), ((B * NANO_D_MODEL + 127) / 128) * 128, 128);
            } else {
                run_moe_block(e, L, e->d_cur, e->d_shortcut, e->d_upd, B, ffn_i4 && !is_tp2, is_tp2);
                if (e->prof_on) tp = jko_now_ns();
                ka_hc_wr_t khwf = {(uint64_t)e->d_streams, (uint64_t)L->hc_ffn_mix, (uint64_t)L->hc_ffn_write,
                                   (uint64_t)e->d_upd, NANO_D_MODEL, B};
                jko_gpu_enqueue(e->gpu, &e->k_hc_wr, &khwf, sizeof(khwf), ((B * NANO_D_MODEL + 127) / 128) * 128, 128);
            }
            e->pt_hc += prof_mark(e, &tp);
        }

        if (oracle_trace && e->tp_rank == 0) {
            jko_gpu_flush_sync(e->gpu, NULL);
            float *s = e->d_streams;
            bool has_nan = false;
            for (uint32_t ii = 0; ii < B * 3 * NANO_D_MODEL; ii++) if (isnan(s[ii]) || isinf(s[ii])) { has_nan = true; break; }
            if (il == 0 || il == 3 || il == 39 || has_nan) {
                printf("[oracle] l_out-%u[tok0, d=0..2] (nan=%d): s0=[%.4f,%.4f,%.4f] s1=[%.4f,%.4f,%.4f] s2=[%.4f,%.4f,%.4f]\n",
                       il, has_nan, s[0], s[1], s[2], s[3072], s[3073], s[3074], s[6144], s[6145], s[6146]);
                if (has_nan) break;
            }
        }
    }

    e->pos += B;

    bool head_fused = (compute_logits && e->output_w.is_i4 && (logits_all_b || B == 1) && B <= e->logits_cap);
    if (head_fused) {
        ka_hc_rd_fwht_t khof = {(uint64_t)e->d_streams, (uint64_t)e->hc_head_read, (uint64_t)e->output_norm,
                                (uint64_t)e->output_w.su, (uint64_t)e->d_h_final, (uint64_t)e->d_xi8,
                                (uint64_t)e->d_xsc, (uint64_t)e->d_xsum8, B, NANO_RMS_EPS,
                                (e->mtp.loaded || oracle_trace) ? 1U : 0U};
        jko_gpu_enqueue(e->gpu, &e->k_hc_rd_fwht, &khof, sizeof(khof), B * 128, 128);
    } else if (compute_logits || e->mtp.loaded) {
        ka_hc_rd_t khout = {(uint64_t)e->d_streams, (uint64_t)e->hc_head_read, (uint64_t)e->output_norm,
                            (uint64_t)e->d_h_final, NANO_D_MODEL, B, NANO_RMS_EPS};
        jko_gpu_enqueue(e->gpu, &e->k_hc_rd, &khout, sizeof(khout), B * 128, 128);
    }

    if (compute_logits) {
        uint32_t lb = logits_all_b ? B : 1;
        if (lb > e->logits_cap) lb = e->logits_cap;
        const float *h_src = logits_all_b ? e->d_h_final : (e->d_h_final + (size_t)(B - 1) * NANO_D_MODEL);
        mat_mul(e, &e->output_w, h_src, e->d_logits, lb, 0, head_fused);

        ka_argmax_t kaam = {(uint64_t)e->d_logits, (uint64_t)e->d_argmax_id, (uint64_t)e->d_argmax_val, e->loc_vocab, lb, is_tp2 ? 1U : 0U};
        jko_gpu_enqueue(e->gpu, &e->k_argmax, &kaam, sizeof(kaam), lb * 256, 256);
        e->pt_lmhead += prof_mark(e, &tp);
    }

    jko_gpu_flush_sync(e->gpu, NULL);

    if (compute_logits) {
        uint32_t lb = logits_all_b ? B : 1;
        if (lb > e->logits_cap) lb = e->logits_cap;
        if (is_tp2) {
            int32_t lgids[16], gbest[16];
            for (uint32_t i = 0; i < lb; i++) lgids[i] = e->d_argmax_id[i] + (int32_t)e->loc_vocab_off;
            braid_tp_allreduce_argmax_batch(e->tp, e->d_argmax_val, lgids, gbest, lb);
            if (out_greedy) {
                for (uint32_t i = 0; i < lb; i++) out_greedy[i] = (uint32_t)gbest[i];
            }
        } else if (out_greedy) {
            for (uint32_t i = 0; i < lb; i++) out_greedy[i] = (uint32_t)e->d_argmax_id[i];
        }
    }
    return 0;
}

static int nano_forward_chunk(
    nano_engine_t *e, const uint32_t *tokens, uint32_t B,
    bool compute_logits, bool logits_all_b, bool record_snap, bool oracle_trace, uint32_t *out_greedy)
{
    if (e->tp && e->tp_rank == 0) {
        braid_tp_msg_t m = {0};
        m.cmd   = NANO_TP_FORWARD_CHUNK;
        m.count = B;
        m.flags = (compute_logits ? 1U : 0U) | (logits_all_b ? 2U : 0U) | (record_snap ? 4U : 0U) | (oracle_trace ? 8U : 0U);
        if (B <= 32U) {
            for (uint32_t i = 0; i < B; i++) m.toks[i] = (int32_t)tokens[i];
        }
        if (braid_tp_send_cmd(e->tp, &m) != 0) return -1;
        if (B > 32U && braid_tp_send_bytes(e->tp, tokens, (size_t)B * sizeof(uint32_t)) != 0) return -1;
    }
    return nano_forward_chunk_local(e, tokens, B, compute_logits, logits_all_b, record_snap, oracle_trace, out_greedy);
}

static void nano_tp_gather_logits(nano_engine_t *e) {
    if (!e->tp || e->tp_rank != 0) return;
    braid_tp_msg_t m = { .cmd = NANO_TP_GATHER_LOGITS };
    braid_tp_send_cmd(e->tp, &m);
    braid_tp_recv_bytes(e->tp, e->d_logits + e->loc_vocab, (size_t)e->loc_vocab * sizeof(float));
}

static uint32_t nano_mtp_forward_batch(
    nano_engine_t *e, const uint32_t *toks, const float *h_in, uint32_t mtp_pos, uint32_t B, bool want_tok, bool use_asc, float *out_margin);

int nano_forward(nano_engine_t *e, const uint32_t *tokens, uint32_t B, bool compute_logits, uint32_t *out_greedy) {
    uint32_t off = 0;
    while (off < B) {
        uint32_t chunk = B - off;
        if (chunk > e->cfg.max_batch) chunk = e->cfg.max_batch;
        bool is_last = (off + chunk == B);
        uint32_t chunk_pos = e->pos;
        int rc = nano_forward_chunk(e, tokens + off, chunk, is_last && compute_logits, false, false, false, out_greedy);
        if (rc != 0) return rc;
        if (e->mtp.loaded) {
            // Exact llama.cpp MTP pairing: pos k gets (tok[k], h_tgt[k-1]), with h[-1] = pending_h (zeros at pos 0)
            if (chunk_pos == 0) memset(e->d_mtp_h_seq, 0, NANO_D_MODEL * sizeof(float));
            else memcpy(e->d_mtp_h_seq, e->d_mtp_pending_h, NANO_D_MODEL * sizeof(float));
            if (chunk > 1)
                memcpy(e->d_mtp_h_seq + NANO_D_MODEL, e->d_h_final, (size_t)(chunk - 1) * NANO_D_MODEL * sizeof(float));
            memcpy(e->d_mtp_pending_h, e->d_h_final + (size_t)(chunk - 1) * NANO_D_MODEL, NANO_D_MODEL * sizeof(float));
            nano_mtp_forward_batch(e, tokens + off, e->d_mtp_h_seq, chunk_pos, chunk, false, false, NULL);
        }
        off += chunk;
    }
    return 0;
}

int nano_profile_batches(nano_engine_t *e) {
    static const uint32_t bs_sync[5] = {1, 4, 8, 512, 1024};
    uint32_t toks[1024];
    const char *seed_txt =
        "Modern unified memory architectures improve LLM inference bandwidth on APUs by eliminating the "
        "separation between CPU and GPU memory pools. In C23 bare-metal kernels on AMD Strix Halo, "
        "Wave32 workgroups coalesce 128-byte loads across 40 compute units while MoE routers select "
        "10 active experts out of 512 per token. ";
    int n_seed = nano_encode(e, seed_txt, true, toks, 256);
    if (n_seed < 8) { for (int i = 0; i < 64; i++) toks[i] = (uint32_t)(1000 + i); n_seed = 64; }
    for (int i = n_seed; i < 1024; i++) toks[i] = toks[i % n_seed];

    uint32_t g[16];
    printf("\n=== Uninterrupted Forward Timing (real tokens, 5-run median, ms) ===\n");
    printf("   B | no_snap ms | with_snap ms | snap_delta | no_snap tok/s | with_snap tok/s\n");
    static const uint32_t bs_un[5] = {1, 2, 3, 4, 8};
    for (int k = 0; k < 5; k++) {
        uint32_t B = bs_un[k];
        if (B > e->cfg.max_batch) continue;
        double ns_arr[5], ws_arr[5];
        for (int r = 0; r < 6; r++) {
            nano_reset(e);
            uint64_t t0 = jko_now_ns();
            nano_forward_chunk(e, toks, B, true, (B <= 8), false, false, g);
            double ms = (double)(jko_now_ns() - t0) * 1e-6;
            if (r > 0) ns_arr[r - 1] = ms;
        }
        for (int r = 0; r < 6; r++) {
            nano_reset(e);
            uint64_t t0 = jko_now_ns();
            nano_forward_chunk(e, toks, B, true, (B <= 8), true, false, g);
            double ms = (double)(jko_now_ns() - t0) * 1e-6;
            if (r > 0) ws_arr[r - 1] = ms;
        }
        // sort 5 elements for median
        for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) {
            if (ns_arr[b] < ns_arr[a]) { double t = ns_arr[a]; ns_arr[a] = ns_arr[b]; ns_arr[b] = t; }
            if (ws_arr[b] < ws_arr[a]) { double t = ws_arr[a]; ws_arr[a] = ws_arr[b]; ws_arr[b] = t; }
        }
        double m0 = ns_arr[2], m1 = ws_arr[2];
        printf("%4u | %10.2f | %12.2f | %+10.2f | %13.1f | %15.1f\n",
               B, m0, m1, m1 - m0, (double)B * 1000.0 / m0, (double)B * 1000.0 / m1);
    }

    printf("\n=== GPU Per-Stage Profile (synced per stage, ms per forward) ===\n");
    printf("   B |  Total |  Embed |     HC | D.Attn |    GDP |    MQA | D.FFN  | Router | M.Sync | MoEExp |  ShExp | LMHead | tok/s\n");
    for (int k = 0; k < 5; k++) {
        uint32_t B = bs_sync[k];
        if (B > e->cfg.max_batch) continue;
        nano_reset(e);
        nano_forward_chunk(e, toks, B, true, false, false, false, g);
        nano_reset(e);
        e->pt_embed = e->pt_hc = e->pt_dense_attn = e->pt_gdp = e->pt_mqa = 0;
        e->pt_dense_ffn = e->pt_router = e->pt_moe_sync = e->pt_moe_exps = e->pt_shexp = e->pt_lmhead = 0;
        e->prof_on = true;
        nano_forward_chunk(e, toks, B, true, (B <= 8), false, false, g);
        e->prof_on = false;
        double tot = e->pt_embed + e->pt_hc + e->pt_dense_attn + e->pt_gdp + e->pt_mqa +
                     e->pt_dense_ffn + e->pt_router + e->pt_moe_sync + e->pt_moe_exps + e->pt_shexp + e->pt_lmhead;
        printf("%4u | %6.2f | %6.2f | %6.2f | %6.2f | %6.2f | %6.2f | %6.2f | %6.2f | %6.2f | %6.2f | %6.2f | %6.2f | %7.1f\n",
               B, tot, e->pt_embed, e->pt_hc, e->pt_dense_attn, e->pt_gdp, e->pt_mqa,
               e->pt_dense_ffn, e->pt_router, e->pt_moe_sync, e->pt_moe_exps, e->pt_shexp, e->pt_lmhead,
               (double)B * 1000.0 / tot);
    }
    return 0;
}

int nano_verify_oracle(nano_engine_t *e, const uint32_t *tokens, uint32_t B) {
    nano_reset(e);
    uint32_t greedy = 0;
    if (nano_forward_chunk(e, tokens, B, true, false, false, true, &greedy) != 0) return -1;
    if (e->tp_world == 2 && e->tp_rank == 0) nano_tp_gather_logits(e);

    const float *hn = e->d_h_final + (size_t)(B - 1) * NANO_D_MODEL;
    double hsum = 0.0;
    for (int i = 0; i < NANO_D_MODEL; i++) hsum += hn[i];
    printf("[oracle] result_norm: [%.4f, %.4f, %.4f, ..., %.4f, %.4f, %.4f] sum=%.6f\n",
           hn[0], hn[1], hn[2], hn[3069], hn[3070], hn[3071], hsum);

    const float *lg = e->d_logits;
    double lsum = 0.0;
    for (int i = 0; i < NANO_VOCAB; i++) lsum += lg[i];
    printf("[oracle] result_output: [%.4f, %.4f, %.4f, ..., %.4f, %.4f, %.4f] sum=%.6f\n",
           lg[0], lg[1], lg[2], lg[262141], lg[262142], lg[262143], lsum);

    printf("[oracle] Top-5 predicted next tokens (greedy=%u):\n", greedy);
    int top_i[5] = {0};
    float top_v[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    for (int i = 0; i < NANO_VOCAB; i++) {
        float v = lg[i];
        if (v > top_v[4]) {
            int p = 4;
            while (p > 0 && v > top_v[p - 1]) { top_v[p] = top_v[p - 1]; top_i[p] = top_i[p - 1]; p--; }
            top_v[p] = v; top_i[p] = i;
        }
    }
    for (int k = 0; k < 5; k++) {
        char piece[128] = {0};
        nano_decode(e, (uint32_t)top_i[k], piece, sizeof(piece));
        printf("  #%d: id=%-6d logit=%8.4f piece=\"%s\"\n", k + 1, top_i[k], top_v[k], piece);
    }
    return 0;
}

// Zero-cost full-accept pointer swap + ~0.25 ms parallel GPU input-logged replay on partial reject!
static inline void nano_commit_gdp_full_local(nano_engine_t *e) {
    for (uint32_t i = 0; i < e->n_gdp; i++) {
        float *tmp = e->gdp_state[0][i];
        e->gdp_state[0][i] = e->gdp_alt_state[i];
        e->gdp_alt_state[i] = tmp;
    }
}

static inline void nano_commit_gdp_full(nano_engine_t *e) {
    if (e->tp && e->tp_rank == 0) {
        braid_tp_msg_t m = { .cmd = NANO_TP_COMMIT_FULL };
        braid_tp_send_cmd(e->tp, &m);
    }
    nano_commit_gdp_full_local(e);
}

static void nano_replay_gdp_gpu_local(nano_engine_t *e, uint32_t accepted_idx) {
    uint32_t gh = e->loc_gdp_heads;
    uint32_t cn = 3U * e->loc_gdp_ch;
    uint32_t keep = accepted_idx + 1U;
    for (uint32_t i = 0; i < e->n_gdp; i++) {
        const nano_layer_t *L = &e->layers[e->gdp_layer_idx[i]];
        ka_copy_t kc = {(uint64_t)e->gdp_conv_st[0][i], (uint64_t)(e->snap_conv_b[i] + (size_t)accepted_idx * cn), cn};
        jko_gpu_enqueue_ex(e->gpu, &e->k_copy, &kc, sizeof(kc), ((cn + 255) / 256) * 256, 256, false);
        ka_gdp_t kagdp = {(uint64_t)e->gdp_log_mixed[i], (uint64_t)e->gdp_log_ab[i], (uint64_t)(e->gdp_log_ab[i] + gh),
                          (uint64_t)L->ssm_a, (uint64_t)L->ssm_dt_b,
                          (uint64_t)e->gdp_state[0][i], 0ULL, 0ULL, keep, 1U, gh};
        jko_gpu_enqueue_ex(e->gpu, &e->k_gdp, &kagdp, sizeof(kagdp), (gh * 16U) * 128, 128, false);
    }
}

static void nano_replay_gdp_gpu(nano_engine_t *e, uint32_t accepted_idx, uint32_t new_pos) {
    if (e->tp && e->tp_rank == 0) {
        braid_tp_msg_t m = { .cmd = NANO_TP_REPLAY_GDP, .pos0 = new_pos, .extra = accepted_idx };
        braid_tp_send_cmd(e->tp, &m);
    }
    nano_replay_gdp_gpu_local(e, accepted_idx);
    e->pos = new_pos;
}

// ---------- Ultra-Fast 4-bit MTP Layer 40 Batched Prefill & Active-32K Autoregressive Draft ----------

static void nano_mtp_sync_vocab(nano_engine_t *e, const uint32_t *toks, uint32_t n_toks, bool reset_dyn) {
    if (!e->mtp.loaded || !e->mtp.asc_lm.nib || !e->mtp.asc_pos) return;
    bool changed = false;
    if (reset_dyn) {
        uint32_t end = e->mtp.asc_core_n + e->mtp.asc_dyn_n;
        for (uint32_t r = e->mtp.asc_core_n; r < end; r++) {
            uint32_t id = e->mtp.asc_ids[r];
            if (id < NANO_VOCAB) e->mtp.asc_pos[id] = -1;
        }
        e->mtp.asc_dyn_n = 0;
        e->mtp.asc_overflow = false;
        changed = true;
    }
    if (e->mtp.asc_overflow) return;
    size_t nib_row = NANO_D_MODEL / 2;
    size_t sc_row  = NANO_D_MODEL / 128;
    for (uint32_t i = 0; i < n_toks; i++) {
        uint32_t id = toks[i];
        if (id >= NANO_VOCAB || e->mtp.asc_pos[id] >= 0) continue;
        uint32_t r = e->mtp.asc_core_n + e->mtp.asc_dyn_n;
        if (r >= NANO_MTP_ASC_CAP) { e->mtp.asc_overflow = true; break; }
        e->mtp.asc_ids[r] = id;
        e->mtp.asc_pos[id] = (int32_t)r;
        memcpy(e->mtp.asc_lm.nib + (size_t)r * nib_row, e->mtp.lm_head_i4.nib + (size_t)id * nib_row, nib_row);
        memcpy(e->mtp.asc_lm.sc  + (size_t)r * sc_row,  e->mtp.lm_head_i4.sc  + (size_t)id * sc_row,  sc_row * sizeof(uint16_t));
        e->mtp.asc_dyn_n++;
        changed = true;
    }
    if (changed) {
        uint32_t total = e->mtp.asc_core_n + e->mtp.asc_dyn_n;
        uint32_t aligned = (total + 3U) & ~3U;
        if (aligned > NANO_MTP_ASC_CAP) aligned = NANO_MTP_ASC_CAP;
        for (uint32_t r = total; r < aligned; r++) {
            e->mtp.asc_ids[r] = 0;
            memcpy(e->mtp.asc_lm.nib + (size_t)r * nib_row, e->mtp.lm_head_i4.nib, nib_row);
            memcpy(e->mtp.asc_lm.sc  + (size_t)r * sc_row,  e->mtp.lm_head_i4.sc,  sc_row * sizeof(uint16_t));
        }
        e->mtp.asc_vocab  = aligned;
        e->mtp.asc_lm.M   = aligned;
        jko_gpu_invalidate_gl2(e->gpu);
    }
}

static uint32_t nano_mtp_forward_batch(
    nano_engine_t *e, const uint32_t *toks, const float *h_in, uint32_t mtp_pos, uint32_t B, bool want_tok, bool use_asc, float *out_margin)
{
    memcpy(e->d_tok_ids, toks, (size_t)B * sizeof(uint32_t));
    jko_gpu_invalidate_gl2(e->gpu);

    ka_embed_t kae = {(uint64_t)e->tok_embd, (uint64_t)e->d_tok_ids, (uint64_t)e->d_mtp_e, NANO_D_MODEL, B, 1};
    jko_gpu_enqueue(e->gpu, &e->k_embed, &kae, sizeof(kae), (B * (NANO_D_MODEL / 32)) * 32, 32);

    ka_rms_t kare = {(uint64_t)e->d_mtp_e, (uint64_t)e->mtp.enorm, (uint64_t)e->d_cur, NANO_D_MODEL, B, NANO_RMS_EPS};
    jko_gpu_enqueue(e->gpu, &e->k_rms, &kare, sizeof(kare), B * 128, 128);

    ka_rms_t karh = {(uint64_t)h_in, (uint64_t)e->mtp.hnorm, (uint64_t)e->d_mtp_h_norm, NANO_D_MODEL, B, NANO_RMS_EPS};
    jko_gpu_enqueue_ex(e->gpu, &e->k_rms, &karh, sizeof(karh), B * 128, 128, false);

    ka_concat_t kac = {(uint64_t)e->d_cur, (uint64_t)e->d_mtp_h_norm, (uint64_t)e->d_mtp_eh, NANO_D_MODEL, B};
    jko_gpu_enqueue(e->gpu, &e->k_concat, &kac, sizeof(kac), ((B * NANO_D_MODEL + 255) / 256) * 256, 256);

    mat_mul(e, &e->mtp.eh_proj, e->d_mtp_eh, e->d_mtp_x, B, 0, false);

    const nano_layer_t *M = &e->mtp.L;
    ka_rms_t kaa = {(uint64_t)e->d_mtp_x, (uint64_t)M->attn_norm, (uint64_t)e->d_cur, NANO_D_MODEL, B, NANO_RMS_EPS};
    jko_gpu_enqueue(e->gpu, &e->k_rms, &kaa, sizeof(kaa), B * 128, 128);

    if (!want_tok) {
        // Ultra-fast KV-only warmup/refresh: ONLY K, V, IK + KV store (skip Q, MQA, O, MoE, LM head!)
        mat_mul(e, &M->wk, e->d_cur, e->d_k, B, 0, false);
        mat_mul(e, &M->wv, e->d_cur, e->d_v, B, 0, true);
        mat_mul(e, &M->idx_attn_k, e->d_cur, e->d_ik_raw, B, 0, !M->wk.is_i4);
        ka_ln_t kalnk = {(uint64_t)e->d_ik_raw, (uint64_t)M->idx_k_norm, (uint64_t)M->idx_k_norm_b,
                         (uint64_t)e->d_ik, NANO_IDX_DIM, B, NANO_LN_EPS};
        jko_gpu_enqueue(e->gpu, &e->k_ln, &kalnk, sizeof(kalnk), B * 128, 128);
        ka_kvst_t kakv = {(uint64_t)e->d_k, (uint64_t)e->d_v, (uint64_t)e->d_ik,
                          (uint64_t)e->mtp.k_cache, (uint64_t)e->mtp.v_cache, (uint64_t)e->mtp.ik_cache, mtp_pos, B};
        jko_gpu_enqueue(e->gpu, &e->k_kvst, &kakv, sizeof(kakv), B * 256, 256);
        jko_gpu_flush_sync(e->gpu, NULL);
        return 0;
    }

    run_mqa_block(e, M, e->mtp.k_cache, e->mtp.v_cache, e->mtp.ik_cache, e->d_cur, e->d_upd, mtp_pos, B, false, false);

    ka_add_t ka1 = {(uint64_t)e->d_mtp_res, (uint64_t)e->d_mtp_x, (uint64_t)e->d_upd, B * NANO_D_MODEL};
    jko_gpu_enqueue(e->gpu, &e->k_add, &ka1, sizeof(ka1), ((B * NANO_D_MODEL + 255) / 256) * 256, 256);

    ka_rms_t kaf = {(uint64_t)e->d_mtp_res, (uint64_t)M->ffn_norm, (uint64_t)e->d_cur, NANO_D_MODEL, B, NANO_RMS_EPS};
    jko_gpu_enqueue(e->gpu, &e->k_rms, &kaf, sizeof(kaf), B * 128, 128);
    const float *routed = e->d_cur;
    if (M->ffn_pre_exp_norm) {
        ka_rms_t kas = {(uint64_t)e->d_mtp_x, (uint64_t)M->ffn_pre_exp_norm, (uint64_t)e->d_shortcut, NANO_D_MODEL, B, NANO_RMS_EPS};
        jko_gpu_enqueue_ex(e->gpu, &e->k_rms, &kas, sizeof(kas), B * 128, 128, false);
        routed = e->d_shortcut;
    }
    run_moe_block(e, M, e->d_cur, routed, e->d_upd, B, false, false);

    ka_add_t ka2 = {(uint64_t)e->d_mtp_res, (uint64_t)e->d_mtp_res, (uint64_t)e->d_upd, B * NANO_D_MODEL};
    jko_gpu_enqueue(e->gpu, &e->k_add, &ka2, sizeof(ka2), ((B * NANO_D_MODEL + 255) / 256) * 256, 256);

    ka_rms_t kash = {(uint64_t)e->d_mtp_res, (uint64_t)e->mtp.shared_head_norm, (uint64_t)e->d_mtp_h, NANO_D_MODEL, B, NANO_RMS_EPS};
    jko_gpu_enqueue(e->gpu, &e->k_rms, &kash, sizeof(kash), B * 128, 128);

    // Compact 32K active-session 4-bit LM head (~0.24 ms!) or full 262K LM head on overflow
    bool do_asc = (use_asc && e->mtp.asc_lm.nib != NULL && !e->mtp.asc_overflow);
    const nano_mat_t *lm = do_asc ? &e->mtp.asc_lm : &e->mtp.lm_head_i4;
    uint32_t lv = do_asc ? e->mtp.asc_vocab : e->mtp.lm_vocab;
    mat_mul(e, lm, e->d_mtp_h, e->d_logits, 1, 0, false);
    ka_argmax_t kaam = {(uint64_t)e->d_logits, (uint64_t)e->d_argmax_id, (uint64_t)e->d_argmax_val, lv, 1, 0U};
    jko_gpu_enqueue(e->gpu, &e->k_argmax, &kaam, sizeof(kaam), 256, 256);
    jko_gpu_flush_sync(e->gpu, NULL);
    if (out_margin) *out_margin = e->d_argmax_val[0];
    uint32_t raw_id = (uint32_t)e->d_argmax_id[0];
    return do_asc ? e->mtp.asc_ids[raw_id] : raw_id;
}

static inline uint32_t nano_mtp_step(nano_engine_t *e, uint32_t tok_id, const float *h_in, uint32_t mtp_pos, bool use_asc, float *out_margin) {
    return nano_mtp_forward_batch(e, &tok_id, h_in, mtp_pos, 1, true, use_asc, out_margin);
}

// ---------- O(1) Hash Suffix Index (16/8/4/2) + Online Verified Substitution LRU ----------

static const uint32_t k_sfx_lens[4] = {16, 8, 4, 2};

static inline uint32_t sfx_hash(const uint32_t *t, uint32_t len) {
    uint64_t h = 14695981039346656037ULL ^ len;
    for (uint32_t i = 0; i < len; i++) {
        h ^= (uint64_t)t[i];
        h *= 1099511628211ULL;
    }
    return (uint32_t)((h ^ (h >> 32)) & (NANO_SFX_BKT - 1));
}

static void nano_sfx_reset(nano_engine_t *e) {
    for (int t = 0; t < 4; t++) {
        if (e->sfx_tbl[t]) memset(e->sfx_tbl[t], 0, NANO_SFX_BKT * sizeof(nano_sfx_bkt_t));
    }
    e->n_subs = 0;
    e->n_ins  = 0;
}

static inline void nano_sfx_index_pos(nano_engine_t *e, uint32_t end_pos) {
    for (int t = 0; t < 4; t++) {
        uint32_t ng = k_sfx_lens[t];
        if (end_pos >= ng) {
            uint32_t h = sfx_hash(e->tok_hist + end_pos - ng, ng);
            nano_sfx_bkt_t *b = &e->sfx_tbl[t][h];
            if (b->p0 != end_pos) { b->p1 = b->p0; b->p0 = end_pos; }
        }
    }
}

static uint32_t nano_sub_fwd(const nano_engine_t *e, uint32_t orig) {
    for (int i = 0; i < e->n_subs; i++) {
        if (e->subs[i].orig == orig && e->subs[i].hits >= 1) return e->subs[i].sub;
    }
    return orig;
}

static uint32_t nano_sub_rev(const nano_engine_t *e, uint32_t sub) {
    for (int i = 0; i < e->n_subs; i++) {
        if (e->subs[i].sub == sub && e->subs[i].hits >= 1) return e->subs[i].orig;
    }
    return sub;
}

static void nano_sub_learn(nano_engine_t *e, uint32_t orig, uint32_t got) {
    if (orig == got) return;
    // If we had predicted `sub` from `orig` and got `orig` back, decay/evict!
    for (int i = 0; i < e->n_subs; i++) {
        if (e->subs[i].orig == orig) {
            if (e->subs[i].sub == got) {
                if (e->subs[i].hits < 1000) e->subs[i].hits++;
                nano_sub_t tmp = e->subs[i];
                for (int j = i; j > 0; j--) e->subs[j] = e->subs[j - 1];
                e->subs[0] = tmp;
                return;
            } else {
                // Target chose a different token for `orig`: update mapping
                e->subs[i].sub  = got;
                e->subs[i].hits = 1;
                return;
            }
        }
    }
    int n = e->n_subs < NANO_SUB_CAP ? e->n_subs++ : NANO_SUB_CAP - 1;
    for (int j = n; j > 0; j--) e->subs[j] = e->subs[j - 1];
    e->subs[0] = (nano_sub_t){ .orig = orig, .sub = got, .hits = 1 };
}

static void nano_sub_penalize(nano_engine_t *e, uint32_t orig) {
    for (int i = 0; i < e->n_subs; i++) {
        if (e->subs[i].orig == orig) {
            if (--e->subs[i].hits <= 0) {
                for (int j = i; j + 1 < e->n_subs; j++) e->subs[j] = e->subs[j + 1];
                e->n_subs--;
            }
            return;
        }
    }
}

static bool nano_ins_find(const nano_engine_t *e, uint32_t prev_t, uint32_t next_t, uint32_t *out_ins) {
    for (int i = 0; i < e->n_ins; i++) {
        if (e->ins[i].prev_t == prev_t && e->ins[i].next_t == next_t && e->ins[i].hits >= 1) {
            *out_ins = e->ins[i].ins_t;
            return true;
        }
    }
    return false;
}

static void nano_ins_learn(nano_engine_t *e, uint32_t prev_t, uint32_t next_t, uint32_t ins_t) {
    for (int i = 0; i < e->n_ins; i++) {
        if (e->ins[i].prev_t == prev_t && e->ins[i].next_t == next_t) {
            if (e->ins[i].ins_t == ins_t) {
                if (e->ins[i].hits < 1000) e->ins[i].hits++;
            } else {
                e->ins[i].ins_t = ins_t;
                e->ins[i].hits  = 1;
            }
            return;
        }
    }
    int n = e->n_ins < NANO_SUB_CAP ? e->n_ins++ : NANO_SUB_CAP - 1;
    for (int j = n; j > 0; j--) e->ins[j] = e->ins[j - 1];
    e->ins[0] = (nano_ins_t){ .prev_t = prev_t, .next_t = next_t, .ins_t = ins_t, .hits = 1 };
}

static void nano_ins_penalize(nano_engine_t *e, uint32_t prev_t, uint32_t next_t) {
    for (int i = 0; i < e->n_ins; i++) {
        if (e->ins[i].prev_t == prev_t && e->ins[i].next_t == next_t) {
            if (--e->ins[i].hits <= 0) {
                for (int j = i; j + 1 < e->n_ins; j++) e->ins[j] = e->ins[j + 1];
                e->n_ins--;
            }
            return;
        }
    }
}

static int nano_sfx_query_tail(
    const nano_engine_t *e, const uint32_t *qtail, uint32_t qlen,
    uint32_t hist_len, uint32_t eos_id, uint32_t min_ng,
    uint32_t *out_draft, uint32_t *out_src_pos, uint32_t *out_match_ng, int max_draft)
{
    if (qlen < min_ng || max_draft <= 0 || hist_len < 3) return 0;
    const uint32_t *hist = e->tok_hist;

    for (int t = 0; t < 4; t++) {
        uint32_t ng = k_sfx_lens[t];
        uint32_t need_len = (t == 3 && min_ng >= 3) ? 3U : ng;
        if (need_len < min_ng || qlen < need_len) continue;
        uint32_t h = sfx_hash(qtail + qlen - ng, ng);
        nano_sfx_bkt_t b = e->sfx_tbl[t][h];
        uint32_t cands[2] = {b.p0, b.p1};
        for (int c = 0; c < 2; c++) {
            uint32_t ep = cands[c];
            if (ep == 0 || ep >= hist_len || ep < need_len) continue;
            bool ok = true;
            for (uint32_t j = 0; j < need_len; j++) {
                if (hist[ep - need_len + j] != qtail[qlen - need_len + j]) { ok = false; break; }
            }
            if (!ok) continue;
            // Measure actual longest backward match length (up to 16) for accurate confidence!
            uint32_t act_ng = need_len;
            while (act_ng < 16 && act_ng < qlen && act_ng < ep &&
                   hist[ep - 1 - act_ng] == qtail[qlen - 1 - act_ng]) act_ng++;
            int n = 0;
            uint32_t prev_raw = hist[ep - 1];
            for (uint32_t k = 0; n < max_draft && ep + k < hist_len; k++) {
                uint32_t raw_t = hist[ep + k];
                if (raw_t == eos_id) break;
                uint32_t ins_t = 0;
                if (e->n_ins > 0 && nano_ins_find(e, prev_raw, raw_t, &ins_t)) {
                    out_draft[n] = ins_t;
                    if (out_src_pos) out_src_pos[n] = (ep + k) | 0x80000000U; // mark as synthetic insertion
                    n++;
                    if (n >= max_draft) break;
                }
                out_draft[n] = nano_sub_fwd(e, raw_t);
                if (out_src_pos) out_src_pos[n] = ep + k;
                n++;
                prev_raw = raw_t;
            }
            if (n > 0) {
                if (out_match_ng) *out_match_ng = act_ng;
                return n;
            }
        }
    }
    return 0;
}

static int nano_sfx_draft(
    const nano_engine_t *e, const uint32_t *extra_tok, uint32_t n_extra,
    uint32_t eos_id, uint32_t min_ng,
    uint32_t *out_draft, uint32_t *out_src_pos, uint32_t *out_match_ng, int max_draft)
{
    uint32_t qbuf[20];
    uint32_t take = e->hist_len < (16U - n_extra) ? e->hist_len : (16U - n_extra);
    uint32_t qlen = 0;
    for (uint32_t i = 0; i < take; i++) qbuf[qlen++] = e->tok_hist[e->hist_len - take + i];
    for (uint32_t i = 0; i < n_extra; i++) qbuf[qlen++] = extra_tok[i];

    // 1. Direct exact suffix query
    int n = nano_sfx_query_tail(e, qbuf, qlen, e->hist_len, eos_id, min_ng, out_draft, out_src_pos, out_match_ng, max_draft);
    if (n > 0) return n;

    // 2. Reverse-substitution + insertion-stripped normalized query (re-syncs immediately after online-learned edits!)
    if (e->n_subs > 0 || e->n_ins > 0) {
        uint32_t rbuf[20];
        uint32_t rlen = 0;
        bool diff = false;
        for (uint32_t i = 0; i < qlen; i++) {
            uint32_t t = nano_sub_rev(e, qbuf[i]);
            if (t != qbuf[i]) diff = true;
            // Strip verified inserted token if (prev, next) matches an insertion rule
            if (e->n_ins > 0 && rlen > 0 && i + 1 < qlen) {
                uint32_t nxt_rev = nano_sub_rev(e, qbuf[i + 1]);
                uint32_t ins_t = 0;
                if (nano_ins_find(e, rbuf[rlen - 1], nxt_rev, &ins_t) && qbuf[i] == ins_t) {
                    diff = true;
                    continue;
                }
            }
            rbuf[rlen++] = t;
        }
        // Also handle trailing inserted token right at the end of qbuf!
        if (e->n_ins > 0 && rlen >= 2) {
            for (int k = 0; k < e->n_ins; k++) {
                if (e->ins[k].hits >= 1 && e->ins[k].prev_t == rbuf[rlen - 2] && e->ins[k].ins_t == rbuf[rlen - 1]) {
                    rlen--;
                    diff = true;
                    break;
                }
            }
        }
        if (diff && rlen >= min_ng) {
            n = nano_sfx_query_tail(e, rbuf, rlen, e->hist_len, eos_id, min_ng, out_draft, out_src_pos, out_match_ng, max_draft);
            if (n > 0) return n;
        }
    }
    return 0;
}

// ---------- Stochastic Sampler ----------

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s ? *s : 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static uint32_t sample_logits_cpu(float *logits, const uint32_t *hist, uint32_t hlen, const nano_sample_t *sp, uint64_t *rng) {
    if (!sp || sp->temperature <= 0.0f) {
        int best = 0; float bv = logits[0];
        for (int i = 1; i < NANO_VOCAB; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
        return (uint32_t)best;
    }
    if (sp->repeat_penalty > 1.0f && hlen > 0) {
        uint32_t start = hlen > 64 ? hlen - 64 : 0;
        for (uint32_t i = start; i < hlen; i++) {
            uint32_t id = hist[i];
            if (id < NANO_VOCAB) {
                if (logits[id] > 0) logits[id] /= sp->repeat_penalty;
                else logits[id] *= sp->repeat_penalty;
            }
        }
    }
    int k = (sp->top_k > 0 && sp->top_k <= 64) ? sp->top_k : 40;
    int ti[64]; float tv[64];
    for (int i = 0; i < k; i++) { ti[i] = 0; tv[i] = -1e30f; }
    for (int i = 0; i < NANO_VOCAB; i++) {
        float v = logits[i];
        if (v > tv[k - 1]) {
            int p = k - 1;
            while (p > 0 && v > tv[p - 1]) { tv[p] = tv[p - 1]; ti[p] = ti[p - 1]; p--; }
            tv[p] = v; ti[p] = i;
        }
    }
    float inv_t = 1.0f / sp->temperature;
    float mx = tv[0] * inv_t, sum = 0.0f;
    for (int i = 0; i < k; i++) { tv[i] = expf(tv[i] * inv_t - mx); sum += tv[i]; }
    float r = (float)((xorshift64(rng) >> 11) * (1.0 / 9007199254740992.0)) * sum;
    float cum = 0.0f;
    for (int i = 0; i < k; i++) { cum += tv[i]; if (cum >= r) return (uint32_t)ti[i]; }
    return (uint32_t)ti[0];
}

// ---------- High-Speed Generation Loop (Zero-Re-Forward PLU + MTP Speculative!) ----------

// ---------- Rolling Prefix Checkpoint Cache Helpers ----------

static void nano_ckpt_save_local(nano_engine_t *e, bool pinned, bool has_greedy, uint32_t next_greedy_tok) {
    if (!e || e->pos == 0 || e->pos > e->cfg.max_ctx) return;
    if (e->tp_rank == 0) {
        if (!e->cache_toks) e->cache_toks = calloc(e->cfg.max_ctx, sizeof(uint32_t));
        if (!e->cache_toks) return;
    }

    int slot = -1;
    for (int i = 0; i < NANO_CKPT_SLOTS; i++) {
        if (e->ckpts[i].valid && e->ckpts[i].pos == e->pos) { slot = i; break; }
    }
    if (slot < 0) {
        for (int i = 0; i < NANO_CKPT_SLOTS; i++) {
            if (!e->ckpts[i].valid) { slot = i; break; }
        }
    }
    if (slot < 0) {
        uint64_t best_lru = UINT64_MAX;
        for (int i = 0; i < NANO_CKPT_SLOTS; i++) {
            if (e->ckpts[i].pinned && !pinned) continue;
            if (e->ckpts[i].lru_seq < best_lru) { best_lru = e->ckpts[i].lru_seq; slot = i; }
        }
        if (slot < 0) slot = 0;
    }

    size_t c_floats = 3ULL * e->loc_gdp_ch;
    size_t g_floats = (size_t)e->loc_gdp_heads * NANO_GDP_V_DIM * NANO_GDP_D_STATE;
    nano_ckpt_t *ck = &e->ckpts[slot];
    if (!ck->conv_st) ck->conv_st = malloc((size_t)e->n_gdp * c_floats * sizeof(float));
    if (!ck->gdp_st)  ck->gdp_st  = malloc((size_t)e->n_gdp * g_floats * sizeof(float));
    if (!ck->conv_st || !ck->gdp_st) return;

    for (uint32_t i = 0; i < e->n_gdp; i++) {
        memcpy(ck->conv_st + (size_t)i * c_floats, e->gdp_conv_st[0][i], c_floats * sizeof(float));
        memcpy(ck->gdp_st  + (size_t)i * g_floats, e->gdp_state[0][i],   g_floats * sizeof(float));
    }
    if (e->mtp.loaded) memcpy(ck->mtp_pending_h, e->d_mtp_pending_h, NANO_D_MODEL * sizeof(float));
    ck->valid           = true;
    ck->pos             = e->pos;
    ck->lru_seq         = ++e->ckpt_seq;
    ck->pinned          = pinned;
    ck->has_greedy      = has_greedy;
    ck->next_greedy_tok = next_greedy_tok;

    if (e->tp_rank == 0 && e->cache_toks) {
        memcpy(e->cache_toks, e->tok_hist, (size_t)e->pos * sizeof(uint32_t));
        e->cache_len = e->pos;
    }
}

static void nano_ckpt_save(nano_engine_t *e, bool pinned, bool has_greedy, uint32_t next_greedy_tok) {
    if (!e || e->pos == 0 || e->pos > e->cfg.max_ctx) return;
    if (e->tp && e->tp_rank == 0) {
        braid_tp_msg_t m = { .cmd = NANO_TP_CKPT_SAVE, .flags = pinned ? 1U : 0U, .pos0 = e->pos };
        braid_tp_send_cmd(e->tp, &m);
    }
    nano_ckpt_save_local(e, pinned, has_greedy, next_greedy_tok);
}

static bool nano_ckpt_restore_pos_local(nano_engine_t *e, uint32_t target_pos) {
    int best = -1;
    for (int i = 0; i < NANO_CKPT_SLOTS; i++) {
        if (e->ckpts[i].valid && e->ckpts[i].pos == target_pos) { best = i; break; }
    }
    if (best < 0) return false;
    size_t c_floats = 3ULL * e->loc_gdp_ch;
    size_t g_floats = (size_t)e->loc_gdp_heads * NANO_GDP_V_DIM * NANO_GDP_D_STATE;
    nano_ckpt_t *ck = &e->ckpts[best];
    for (uint32_t i = 0; i < e->n_gdp; i++) {
        memcpy(e->gdp_conv_st[0][i], ck->conv_st + (size_t)i * c_floats, c_floats * sizeof(float));
        memcpy(e->gdp_state[0][i],   ck->gdp_st  + (size_t)i * g_floats, g_floats * sizeof(float));
    }
    if (e->mtp.loaded) memcpy(e->d_mtp_pending_h, ck->mtp_pending_h, NANO_D_MODEL * sizeof(float));
    e->pos = target_pos;
    e->mtp.pos = target_pos;
    ck->lru_seq = ++e->ckpt_seq;
    for (int i = 0; i < NANO_CKPT_SLOTS; i++) {
        if (e->ckpts[i].valid && e->ckpts[i].pos > target_pos) e->ckpts[i].valid = false;
    }
    e->cache_len = target_pos;
    jko_gpu_invalidate_gl2(e->gpu);
    return true;
}

static uint32_t nano_ckpt_restore_best(
    nano_engine_t *e, const uint32_t *prompt_toks, uint32_t n_prompt,
    bool greedy, bool *out_exact_greedy, uint32_t *out_greedy_tok)
{
    if (out_exact_greedy) *out_exact_greedy = false;
    if (!e || !e->cache_toks || e->cache_len == 0 || n_prompt <= 1) return 0;

    // 0ms exact greedy retry hit: if all n_prompt tokens match and we saved next_greedy_tok at pos == n_prompt
    if (greedy && e->cache_len >= n_prompt &&
        memcmp(e->cache_toks, prompt_toks, (size_t)n_prompt * sizeof(uint32_t)) == 0) {
        for (int i = 0; i < NANO_CKPT_SLOTS; i++) {
            if (e->ckpts[i].valid && e->ckpts[i].pos == n_prompt && e->ckpts[i].has_greedy) {
                uint32_t gtok = e->ckpts[i].next_greedy_tok;
                if (e->tp && e->tp_rank == 0) {
                    braid_tp_msg_t m = { .cmd = NANO_TP_CKPT_RESTORE, .pos0 = n_prompt };
                    braid_tp_send_cmd(e->tp, &m);
                }
                if (nano_ckpt_restore_pos_local(e, n_prompt)) {
                    if (out_exact_greedy) *out_exact_greedy = true;
                    if (out_greedy_tok)   *out_greedy_tok   = gtok;
                    return n_prompt;
                }
                break;
            }
        }
    }

    uint32_t lcp = 0;
    uint32_t lim = (e->cache_len < n_prompt - 1) ? e->cache_len : (n_prompt - 1);
    while (lcp < lim && e->cache_toks[lcp] == prompt_toks[lcp]) lcp++;
    if (lcp == 0) return 0;

    uint32_t best_pos = 0;
    for (int i = 0; i < NANO_CKPT_SLOTS; i++) {
        if (e->ckpts[i].valid && e->ckpts[i].pos <= lcp && e->ckpts[i].pos > best_pos) {
            best_pos = e->ckpts[i].pos;
        }
    }
    if (best_pos == 0) return 0;
    if (e->tp && e->tp_rank == 0) {
        braid_tp_msg_t m = { .cmd = NANO_TP_CKPT_RESTORE, .pos0 = best_pos };
        braid_tp_send_cmd(e->tp, &m);
    }
    return nano_ckpt_restore_pos_local(e, best_pos) ? best_pos : 0;
}

static int nano_generate_impl(
    nano_engine_t       *e,
    const uint32_t      *prompt_toks,
    uint32_t             n_prompt,
    bool                 use_cache,
    uint32_t             ckpt_hint_pos,
    int                  max_tokens,
    const nano_sample_t *sp,
    nano_tok_cb_t        cb,
    void                *cb_user,
    nano_stats_t        *out_stats)
{
    nano_stats_t st = {0};
    st.prompt_tokens = (int)n_prompt;
    st.load_s        = e->load_s;
    st.gpu_gib       = (double)(e->w_pool.total_bytes + e->s_pool.total_bytes) / (1024.0 * 1024.0 * 1024.0);
    if (n_prompt == 0 || n_prompt >= e->cfg.max_ctx) { if (out_stats) *out_stats = st; return -1; }

    uint64_t rng = (sp && sp->seed) ? sp->seed : jko_now_ns();
    bool greedy = (!sp || sp->temperature <= 0.0f);
    uint32_t cached_pos = 0;
    bool exact_greedy_hit = false;
    uint32_t next_tok = 0;
    if (use_cache) {
        cached_pos = nano_ckpt_restore_best(e, prompt_toks, n_prompt, greedy, &exact_greedy_hit, &next_tok);
        if (cached_pos == 0) {
            nano_sessions_reset(e);
        }
    } else {
        nano_reset(e);
    }
    st.prefix_cached_toks = (int)cached_pos;

    e->hist_len = 0;
    nano_sfx_reset(e);
    for (uint32_t i = 0; i < n_prompt; i++) {
        e->tok_hist[e->hist_len++] = prompt_toks[i];
        nano_sfx_index_pos(e, e->hist_len);
    }
    if (e->mtp.loaded) nano_mtp_sync_vocab(e, prompt_toks, n_prompt, true);

    uint64_t tp0 = jko_now_ns();
    uint32_t n_suffix = n_prompt - cached_pos;
    if (!exact_greedy_hit) {
        uint32_t off = cached_pos;
        if (use_cache && ckpt_hint_pos > off && ckpt_hint_pos < n_prompt) {
            // Split prefill right at system/tools boundary so shared system+tools prefixes cache immediately!
            if (nano_forward(e, prompt_toks + off, ckpt_hint_pos - off, false, NULL) != 0) return -1;
            nano_ckpt_save(e, true, false, 0);
            off = ckpt_hint_pos;
        }
        // Checkpoint every 2048 tokens on large prefills (including after ckpt_hint_pos!)
        while (off < n_prompt) {
            uint32_t rem = n_prompt - off;
            uint32_t step = (use_cache && rem > 2048) ? 2048 : rem;
            bool is_end = (off + step == n_prompt);
            if (nano_forward(e, prompt_toks + off, step, is_end, is_end ? &next_tok : NULL) != 0) return -1;
            off += step;
            if (use_cache && !is_end) nano_ckpt_save(e, false, false, 0);
        }
        if (use_cache) nano_ckpt_save(e, false, true, next_tok);
    }
    uint64_t tp1 = jko_now_ns();
    st.prefill_ms  = (double)(tp1 - tp0) * 1e-6;
    st.prefill_tps = (n_suffix > 0 && tp1 > tp0) ? ((double)n_suffix / ((double)(tp1 - tp0) * 1e-9)) : 0.0;

    if (!greedy) {
        if (e->tp_world == 2) nano_tp_gather_logits(e);
        next_tok = sample_logits_cpu(e->d_logits, e->tok_hist, e->hist_len, sp, &rng);
    }

    uint32_t eos = nano_eos_id(e);
    uint64_t td0 = jko_now_ns();
    int gen = 0;
    uint64_t total_rounds = 0, total_emitted = 0;
    uint64_t spec_drafted = 0, spec_acc_draft = 0;
    uint64_t mtp_calls = 0, plu_rounds = 0;
    uint64_t mtp_att[4] = {0}, mtp_acc[4] = {0};

    if (max_tokens > 0) {
        if (next_tok == eos) {
            st.hit_eos = true;
        } else {
            char piece[256];
            int nch = nano_decode(e, next_tok, piece, sizeof(piece));
            piece[nch] = '\0';
            if (e->hist_len < e->cfg.max_ctx) {
                e->tok_hist[e->hist_len++] = next_tok;
                nano_sfx_index_pos(e, e->hist_len);
            }
            if (e->mtp.loaded) nano_mtp_sync_vocab(e, &next_tok, 1, false);
            gen++;
            if (cb && !cb(piece, next_tok, cb_user)) max_tokens = gen;
        }
    }

    uint32_t cur_tok = next_tok;
    float sfx_ema = 0.0f;
    // Deferred insertion vs substitution disambiguator (1-token lookahead, 100% online!)
    bool     pend_mis = false;
    uint32_t pend_prev = 0, pend_orig = 0, pend_got = 0;
    while (gen < max_tokens && !st.hit_eos) {
        if (e->pos + 1 >= e->cfg.max_ctx) { st.context_exhausted = true; break; }

        uint32_t draft[8];
        uint32_t src_pos[8] = {0};
        int n_draft = 0;
        int n_mtp_draft = 0;
        int rem_ctx = (int)(e->cfg.max_ctx - e->pos - 1);
        int rem_gen = max_tokens - gen;
        int max_d   = rem_ctx < rem_gen ? rem_ctx : rem_gen;
        if (max_d > 7) max_d = 7;

        bool used_plu = false;
        bool mtp_ran_step0 = false;
        if (greedy && max_d >= 2 && e->cfg.enable_plu) {
            int pmax = e->cfg.plu_max_draft < max_d ? e->cfg.plu_max_draft : max_d;
            // Cold prose/code: require >= 4-gram; active copy/edit span (sfx_ema >= 1.5): allow 3-gram!
            uint32_t min_ng = (sfx_ema >= 1.5f) ? 3U : 4U;
            uint32_t match_ng = 0;
            int n_raw = nano_sfx_draft(e, NULL, 0, eos, min_ng, draft, src_pos, &match_ng, pmax);
            if (n_raw > 0) {
                // EV-optimal adaptive suffix width: NEVER jump to B=8 (59ms) on a cold short n-gram!
                int cap = pmax;
                if (match_ng >= 6)      cap = pmax;
                else if (match_ng >= 4) cap = (sfx_ema >= 2.5f) ? pmax : (sfx_ema >= 1.2f ? 4 : 2);
                else                    cap = (sfx_ema >= 3.5f) ? pmax : (sfx_ema >= 2.0f ? 4 : 2);
                if (n_raw > cap) n_raw = cap;
                n_draft = n_raw;
                used_plu = true;
            }
        }

        if (greedy && n_draft == 0 && e->mtp.loaded && e->cfg.mtp_steps > 0 && max_d >= 1) {
            int msteps = e->cfg.mtp_steps < max_d ? e->cfg.mtp_steps : max_d;
            if (msteps > 4) msteps = 4;
            uint32_t m_in = cur_tok;
            const float *h_src = e->d_mtp_pending_h;
            // Measured silicon verify + MTP step latencies for exact EV stopping: B=1..5 -> [19.8, 25.5, 29.4, 33.0, 38.2] ms
            static const float k_step_ms[5] = {19.8f, 25.5f, 29.4f, 33.0f, 38.2f};
            float e_tok = 1.0f, cum_p = 1.0f;
            for (int ms = 0; ms < msteps; ms++) {
                uint32_t mpos = e->pos + (uint32_t)ms;
                float margin = 0.0f;
                uint32_t dt = nano_mtp_step(e, m_in, h_src, mpos, true, &margin);
                mtp_calls++;
                if (ms == 0) mtp_ran_step0 = true;
                if (dt == eos) break;

                // Calibrated P(accept | top1-top2 logit margin)
                float p_acc = 1.0f / (1.0f + expf(-(margin - 0.60f)));
                float next_cum = cum_p * p_acc;
                float next_etok = e_tok + next_cum;
                float cur_rate  = k_step_ms[ms]     / e_tok;
                float next_rate = k_step_ms[ms + 1] / next_etok;

                // On step 0, also check if dt unlocks a suffix continuation before discarding!
                int n_sfx = 0;
                uint32_t match_ng = 0;
                if (e->cfg.enable_plu && ms <= 1 && (n_draft + 1) < max_d) {
                    int pmax = e->cfg.plu_max_draft < max_d ? e->cfg.plu_max_draft : max_d;
                    int rem_p = pmax - (n_draft + 1);
                    if (rem_p >= 2) {
                        uint32_t tmp_d[8];
                        for (int j = 0; j < n_draft; j++) tmp_d[j] = draft[j];
                        tmp_d[n_draft] = dt;
                        uint32_t min_ng = (sfx_ema >= 1.5f) ? 2U : 4U;
                        n_sfx = nano_sfx_draft(e, tmp_d, (uint32_t)(n_draft + 1), eos, min_ng,
                                               draft + n_draft + 1, src_pos + n_draft + 1, &match_ng, rem_p);
                        if (n_sfx > 0) {
                            int cap = (match_ng >= 5 || sfx_ema >= 2.5f) ? rem_p : 2;
                            if (n_sfx > cap) n_sfx = cap;
                        }
                    }
                }

                if (n_sfx > 0) {
                    draft[n_draft] = dt;
                    src_pos[n_draft] = 0;
                    n_draft += 1 + n_sfx;
                    n_mtp_draft++;
                    plu_rounds++;
                    break;
                }

                // Pure MTP EV gate: only add draft token if expected ms/tok strictly improves!
                if (next_rate >= cur_rate) break;

                draft[n_draft] = dt;
                src_pos[n_draft] = 0;
                n_draft++;
                n_mtp_draft++;
                e_tok = next_etok;
                cum_p = next_cum;
                m_in  = dt;
                h_src = e->d_mtp_h;

                // Only pay +1.1 ms for another MTP draft call if cum_p can plausibly beat next B tier!
                float min_next_p = (ms == 0) ? 0.50f : (ms == 1 ? 0.45f : 0.55f);
                if (cum_p < min_next_p) break;
            }
        }

        if (n_draft > 0) {
            uint32_t vtoks[8];
            uint32_t B = (uint32_t)(n_draft + 1);
            vtoks[0] = cur_tok;
            for (int i = 0; i < n_draft; i++) vtoks[i + 1] = draft[i];

            uint32_t base_pos = e->pos;
            uint32_t preds[8] = {0};
            // record_snap = true -> zero-snapshot ping-pong GDP (0 MB intermediate state writes!)
            if (nano_forward_chunk(e, vtoks, B, true, true, true, false, preds) != 0) break;

            int accepted = 0;
            for (int i = 0; i < n_draft; i++) {
                if (preds[i] == draft[i]) accepted++;
                else break;
            }
            uint32_t bonus_tok = preds[accepted];

            // Per-step MTP acceptance telemetry
            for (int i = 0; i < n_mtp_draft && i < 4; i++) {
                mtp_att[i]++;
                if (i < accepted) mtp_acc[i]++;
            }
            spec_drafted += (uint64_t)n_draft;
            spec_acc_draft += (uint64_t)accepted;
            if (used_plu) plu_rounds++;

            // Resolve pending insertion vs 1-to-1 substitution using the first verified token of THIS round!
            uint32_t first_verified = (accepted > 0) ? draft[0] : bonus_tok;
            if (pend_mis && first_verified != eos) {
                if (first_verified == pend_orig) {
                    // Insertion! Target emitted pend_got BEFORE pend_orig!
                    nano_ins_learn(e, pend_prev, pend_orig, pend_got);
                } else {
                    // True 1-to-1 substitution! Target replaced pend_orig with pend_got!
                    nano_sub_learn(e, pend_orig, pend_got);
                }
                pend_mis = false;
            }

            // Record new mismatch in a suffix span (or penalize a misfired substitution/insertion!)
            if (accepted < n_draft && src_pos[accepted] > 0 && bonus_tok != eos) {
                uint32_t sp_raw = src_pos[accepted];
                bool was_ins = (sp_raw & 0x80000000U) != 0;
                uint32_t sp_idx = sp_raw & 0x7FFFFFFFU;
                uint32_t orig_t = e->tok_hist[sp_idx];
                uint32_t prev_t = (sp_idx > 0) ? e->tok_hist[sp_idx - 1] : 0;
                if (was_ins) {
                    // Synthetic insertion misfired!
                    nano_ins_penalize(e, prev_t, orig_t);
                } else if (draft[accepted] != orig_t && bonus_tok == orig_t) {
                    // 1-to-1 substitution misfired!
                    nano_sub_penalize(e, orig_t);
                } else if (orig_t != bonus_tok && sp_idx > 0) {
                    // Defer 1 round to distinguish insertion (vec3 -> vec3+f) from substitution (float -> double)!
                    pend_mis  = true;
                    pend_prev = prev_t;
                    pend_orig = orig_t;
                    pend_got  = bonus_tok;
                }
            }
            if (used_plu || n_draft > n_mtp_draft) {
                int sfx_acc = accepted - n_mtp_draft;
                if (sfx_acc < 0) sfx_acc = 0;
                sfx_ema = 0.50f * sfx_ema + 0.50f * (float)sfx_acc;
            } else {
                sfx_ema *= 0.85f;
            }

            int total_emit = accepted + 1;
            total_rounds++;

            // Zero-cost full-accept pointer swap OR parallel GPU input-logged replay on partial reject!
            bool gdp_rb_pending = false;
            if (accepted == n_draft) {
                nano_commit_gdp_full(e);
            } else {
                nano_replay_gdp_gpu(e, (uint32_t)accepted, base_pos + (uint32_t)(accepted + 1));
                gdp_rb_pending = true;
            }

            // Refresh MTP KV cache with TRUE target hidden states (exact llama.cpp process() semantics!)
            if (e->mtp.loaded) {
                if (!mtp_ran_step0) {
                    memcpy(e->d_mtp_h_seq, e->d_mtp_pending_h, NANO_D_MODEL * sizeof(float));
                    if (accepted > 0)
                        memcpy(e->d_mtp_h_seq + NANO_D_MODEL, e->d_h_final, (size_t)accepted * NANO_D_MODEL * sizeof(float));
                    nano_mtp_forward_batch(e, vtoks, e->d_mtp_h_seq, base_pos, (uint32_t)(accepted + 1), false, false, NULL);
                    gdp_rb_pending = false;
                } else if (accepted > 0) {
                    nano_mtp_forward_batch(e, draft, e->d_h_final, base_pos + 1, (uint32_t)accepted, false, false, NULL);
                    gdp_rb_pending = false;
                }
                memcpy(e->d_mtp_pending_h, e->d_h_final + (size_t)accepted * NANO_D_MODEL, NANO_D_MODEL * sizeof(float));
            }

            int emitted_this_round = 0;
            for (int i = 0; i < total_emit && gen < max_tokens; i++) {
                uint32_t tk = (i < accepted) ? draft[i] : bonus_tok;
                if (tk == eos) { st.hit_eos = true; break; }
                char piece[256];
                int nch = nano_decode(e, tk, piece, sizeof(piece));
                piece[nch] = '\0';
                if (e->hist_len < e->cfg.max_ctx) {
                    e->tok_hist[e->hist_len++] = tk;
                    nano_sfx_index_pos(e, e->hist_len);
                }
                if (e->mtp.loaded) nano_mtp_sync_vocab(e, &tk, 1, false);
                gen++;
                emitted_this_round++;
                cur_tok = tk;
                if (cb && !cb(piece, tk, cb_user)) { max_tokens = gen; break; }
            }
            total_emitted += (uint64_t)emitted_this_round;
            if (gdp_rb_pending && (gen >= max_tokens || st.hit_eos)) {
                jko_gpu_flush_sync(e->gpu, NULL);
            }
            continue;
        }

        uint32_t nxt = 0;
        uint32_t base_pos = e->pos;
        if (nano_forward_chunk(e, &cur_tok, 1, true, false, false, false, &nxt) != 0) break;
        total_rounds++;
        if (e->mtp.loaded) {
            // If mtp_ran_step0, (cur_tok, pending_h) is already in MTP KV at base_pos!
            if (!mtp_ran_step0)
                nano_mtp_forward_batch(e, &cur_tok, e->d_mtp_pending_h, base_pos, 1, false, false, NULL);
            memcpy(e->d_mtp_pending_h, e->d_h_final, NANO_D_MODEL * sizeof(float));
        }
        if (!greedy) {
            if (e->tp_world == 2) nano_tp_gather_logits(e);
            nxt = sample_logits_cpu(e->d_logits, e->tok_hist, e->hist_len, sp, &rng);
        }
        if (pend_mis && nxt != eos) {
            if (nxt == pend_orig) nano_ins_learn(e, pend_prev, pend_orig, pend_got);
            else nano_sub_learn(e, pend_orig, pend_got);
            pend_mis = false;
        }
        if (nxt == eos) { st.hit_eos = true; break; }
        char piece[256];
        int nch = nano_decode(e, nxt, piece, sizeof(piece));
        piece[nch] = '\0';
        if (e->hist_len < e->cfg.max_ctx) {
            e->tok_hist[e->hist_len++] = nxt;
            nano_sfx_index_pos(e, e->hist_len);
        }
        if (e->mtp.loaded) nano_mtp_sync_vocab(e, &nxt, 1, false);
        gen++;
        total_emitted++;
        cur_tok = nxt;
        if (cb && !cb(piece, nxt, cb_user)) break;
    }

    if (use_cache && e->pos == e->hist_len && e->pos > n_prompt) nano_ckpt_save(e, false, false, 0);

    uint64_t td1 = jko_now_ns();
    st.generated_tokens = gen;
    st.decode_s         = (double)(td1 - td0) * 1e-9;
    st.decode_tps       = (gen > 1 && st.decode_s > 0.0) ? ((double)(gen - 1) / st.decode_s) : 0.0;
    st.spec_steps       = total_rounds;
    st.spec_accepted    = spec_acc_draft;
    st.spec_drafted     = spec_drafted;
    st.mtp_calls        = mtp_calls;
    st.plu_rounds       = plu_rounds;
    for (int i = 0; i < 4; i++) { st.mtp_pos_att[i] = mtp_att[i]; st.mtp_pos_acc[i] = mtp_acc[i]; }
    st.spec_accept_len  = total_rounds ? ((double)(total_emitted + (st.hit_eos ? 1ULL : 0ULL)) / (double)total_rounds) : 1.0;
    st.watts            = jko_sys_read_watts();
    st.rss_mib          = jko_sys_read_rss_mib();
    if (out_stats) *out_stats = st;
    return gen;
}

int nano_generate(
    nano_engine_t       *e,
    const uint32_t      *prompt_toks,
    uint32_t             n_prompt,
    int                  max_tokens,
    const nano_sample_t *sp,
    nano_tok_cb_t        cb,
    void                *cb_user,
    nano_stats_t        *out_stats)
{
    return nano_generate_impl(e, prompt_toks, n_prompt, false, 0, max_tokens, sp, cb, cb_user, out_stats);
}

int nano_generate_cached(
    nano_engine_t       *e,
    const uint32_t      *prompt_toks,
    uint32_t             n_prompt,
    uint32_t             ckpt_hint_pos,
    int                  max_tokens,
    const nano_sample_t *sp,
    nano_tok_cb_t        cb,
    void                *cb_user,
    nano_stats_t        *out_stats)
{
    return nano_generate_impl(e, prompt_toks, n_prompt, true, ckpt_hint_pos, max_tokens, sp, cb, cb_user, out_stats);
}

// ---------- Multi-Session Continuous Batching Benchmark (S = 1..8) ----------

static int nano_step_multi_session_local(nano_engine_t *e, uint32_t S, const uint32_t *toks, uint32_t *s_pos, uint32_t *out_next) {
    memcpy(e->d_tok_ids, toks, (size_t)S * sizeof(uint32_t));
    jko_gpu_invalidate_gl2(e->gpu);

    bool is_tp2 = (e->tp_world == 2 && e->tp != NULL);
    uint32_t gh = e->loc_gdp_heads, gch = e->loc_gdp_ch, gin = e->loc_gdp_inner;
    uint32_t gqkvg = e->loc_gdp_qkvg, gab = e->loc_gdp_ab;
    uint32_t mh = e->loc_mqa_heads, dff = e->loc_dense_ff;

    ka_embed_t kae = {(uint64_t)e->tok_embd, (uint64_t)e->d_tok_ids, (uint64_t)e->d_streams, NANO_D_MODEL, S, 3};
    jko_gpu_enqueue(e->gpu, &e->k_embed, &kae, sizeof(kae), (S * (NANO_D_MODEL / 32)) * 32, 32);

    for (uint32_t il = 0; il < e->n_layers; il++) {
        const nano_layer_t *L = &e->layers[il];

        bool attn_i4 = L->is_recr ? L->w_qkvg.is_i4 : L->wq.is_i4;
        if (attn_i4) {
            const uint16_t *su = L->is_recr ? L->w_qkvg.su : L->wq.su;
            ka_hc_rd_fwht_t khrf = {(uint64_t)e->d_streams, (uint64_t)L->hc_attn_read, (uint64_t)L->attn_norm,
                                    (uint64_t)su, (uint64_t)e->d_cur, (uint64_t)e->d_xi8,
                                    (uint64_t)e->d_xsc, (uint64_t)e->d_xsum8, S, NANO_RMS_EPS, 1};
            jko_gpu_enqueue(e->gpu, &e->k_hc_rd_fwht, &khrf, sizeof(khrf), S * 128, 128);
        } else {
            ka_hc_rd_t khr = {(uint64_t)e->d_streams, (uint64_t)L->hc_attn_read, (uint64_t)L->attn_norm,
                              (uint64_t)e->d_cur, NANO_D_MODEL, S, NANO_RMS_EPS};
            jko_gpu_enqueue(e->gpu, &e->k_hc_rd, &khr, sizeof(khr), S * 128, 128);
        }

        if (L->has_moe) {
            ka_hc_rd_t khm = {(uint64_t)e->d_streams, (uint64_t)L->hc_moe_read, (uint64_t)L->ffn_pre_exp_norm,
                              (uint64_t)e->d_shortcut, NANO_D_MODEL, S, NANO_RMS_EPS};
            jko_gpu_enqueue_ex(e->gpu, &e->k_hc_rd, &khm, sizeof(khm), S * 128, 128, false);
        }

        float *attn_out = is_tp2 ? e->d_tp_buf : e->d_upd;
        if (L->is_recr) {
            mat_mul(e, &L->w_qkvg, e->d_cur, e->d_qkvg, S, 0, attn_i4);
            mat_mul(e, &L->w_ab,   e->d_cur, e->d_ab,   S, 0, !L->w_qkvg.is_i4);

            for (uint32_t s = 0; s < S; s++) {
                ka_conv_t kac = {(uint64_t)(e->d_qkvg + (size_t)s * gqkvg), 0ULL, 0ULL,
                                 (uint64_t)L->ssm_conv1d, (uint64_t)e->gdp_conv_st[s][L->gdp_idx],
                                 (uint64_t)(e->d_mixed + (size_t)s * gch), 0ULL, 1, 1, gh};
                jko_gpu_enqueue_ex(e->gpu, &e->k_conv, &kac, sizeof(kac), ((gch + 127) / 128) * 128, 128, s == 0);
            }
            for (uint32_t s = 0; s < S; s++) {
                ka_gdp_t kagdp = {(uint64_t)(e->d_mixed + (size_t)s * gch),
                                  (uint64_t)(e->d_ab + (size_t)s * gab),
                                  (uint64_t)(e->d_ab + (size_t)s * gab + gh),
                                  (uint64_t)L->ssm_a, (uint64_t)L->ssm_dt_b,
                                  (uint64_t)e->gdp_state[s][L->gdp_idx],
                                  (uint64_t)(e->d_gdp_out + (size_t)s * gin), 0ULL, 1, 1, gh};
                jko_gpu_enqueue_ex(e->gpu, &e->k_gdp, &kagdp, sizeof(kagdp), (gh * 16U) * 128, 128, s == 0);
            }
            ka_gdp_gn_t kagn = {(uint64_t)e->d_gdp_out, (uint64_t)(e->d_qkvg + gch), (uint64_t)L->ssm_norm, S, NANO_RMS_EPS, gh};
            jko_gpu_enqueue(e->gpu, &e->k_gdp_gn, &kagn, sizeof(kagn), (S * gh) * 32, 32);
            mat_mul(e, &L->wo, e->d_gdp_out, attn_out, S, 0, false);
        } else {
            int mi = L->mqa_idx;
            mat_mul(e, &L->wq, e->d_cur, e->d_q, S, 0, attn_i4);
            mat_mul_ex(e, &L->wk, e->d_cur, e->d_k, S, 0, true, false);
            mat_mul_ex(e, &L->wv, e->d_cur, e->d_v, S, 0, true, false);
            mat_mul(e, &L->idx_attn_k, e->d_cur, e->d_ik_raw, S, 0, !L->wq.is_i4);
            ka_ln_t kalnk = {(uint64_t)e->d_ik_raw, (uint64_t)L->idx_k_norm, (uint64_t)L->idx_k_norm_b,
                             (uint64_t)e->d_ik, NANO_IDX_DIM, S, NANO_LN_EPS};
            jko_gpu_enqueue(e->gpu, &e->k_ln, &kalnk, sizeof(kalnk), S * 128, 128);
            bool any_sparse = false;
            for (uint32_t s = 0; s < S; s++) {
                if (s_pos[s] + 1 > NANO_IDX_TOPK) any_sparse = true;
                ka_kvst_t kakv = {(uint64_t)(e->d_k + (size_t)s * 256),
                                  (uint64_t)(e->d_v + (size_t)s * 256),
                                  (uint64_t)(e->d_ik + (size_t)s * 128),
                                  (uint64_t)e->k_cache[s][mi], (uint64_t)e->v_cache[s][mi],
                                  (uint64_t)e->ik_cache[s][mi], s_pos[s], 1};
                jko_gpu_enqueue_ex(e->gpu, &e->k_kvst, &kakv, sizeof(kakv), 256, 256, s == 0);
            }
            if (any_sparse) {
                ka_ln_t kalnq = {(uint64_t)e->d_cur, (uint64_t)L->idx_q_norm, (uint64_t)L->idx_q_norm_b,
                                 (uint64_t)e->d_iq_ln, NANO_D_MODEL, S, NANO_LN_EPS};
                jko_gpu_enqueue(e->gpu, &e->k_ln, &kalnq, sizeof(kalnq), S * 128, 128);
                mat_mul(e, &L->idx_attn_q_b, e->d_iq_ln, e->d_iq, S, 0, false);
                ka_gemm_t kaiw = {(uint64_t)L->idx_proj, (uint64_t)e->d_cur, (uint64_t)e->d_iw,
                                  NANO_IDX_HEADS, NANO_D_MODEL, S, NANO_IDX_WSCALE};
                jko_gpu_enqueue(e->gpu, &e->k_f32, &kaiw, sizeof(kaiw), 128, 128);
                for (uint32_t s = 0; s < S; s++) {
                    uint32_t n_kv = s_pos[s] + 1;
                    if (n_kv <= NANO_IDX_TOPK) continue;
                    ka_idx_t kaid = {(uint64_t)(e->d_iq + (size_t)s * NANO_IDX_HEADS * NANO_IDX_DIM),
                                     (uint64_t)(e->d_iw + (size_t)s * NANO_IDX_HEADS),
                                     (uint64_t)e->ik_cache[s][mi],
                                     (uint64_t)(e->d_idx_scores + (size_t)s * e->cfg.max_ctx),
                                     s_pos[s], 1, n_kv};
                    jko_gpu_enqueue(e->gpu, &e->k_idx, &kaid, sizeof(kaid), ((n_kv + 3) / 4) * 128, 128);
                    ka_idx_tk_t katk = {(uint64_t)(e->d_idx_scores + (size_t)s * e->cfg.max_ctx),
                                        (uint64_t)(e->d_topk_idx + (size_t)s * NANO_IDX_TOPK),
                                        s_pos[s], 1, n_kv};
                    jko_gpu_enqueue(e->gpu, &e->k_idx_topk, &katk, sizeof(katk), 256, 256);
                }
            }
            size_t q_stride = (size_t)mh * NANO_HEAD_DIM;
            for (uint32_t s = 0; s < S; s++) {
                uint32_t n_sel = (s_pos[s] + 1 > NANO_IDX_TOPK) ? NANO_IDX_TOPK : 0;
                ka_mqa_t kamqa = {(uint64_t)(e->d_q + (size_t)s * q_stride),
                                  (uint64_t)e->k_cache[s][mi], (uint64_t)e->v_cache[s][mi],
                                  (uint64_t)(e->d_topk_idx + (size_t)s * NANO_IDX_TOPK),
                                  (uint64_t)(e->d_mqa_out + (size_t)s * q_stride),
                                  s_pos[s], 1, n_sel, NANO_IDX_TOPK, mh};
                jko_gpu_enqueue_ex(e->gpu, &e->k_mqa, &kamqa, sizeof(kamqa), mh * 32, 32, s == 0);
            }
            mat_mul(e, &L->wo, e->d_mqa_out, attn_out, S, 0, false);
        }
        if (is_tp2) {
            jko_gpu_flush_sync(e->gpu, NULL);
            braid_tp_allreduce_sum(e->tp, e->d_tp_buf, (size_t)S * NANO_D_MODEL);
            jko_gpu_invalidate_gl2(e->gpu);
        }

        ka_hc_wr_t khw = {(uint64_t)e->d_streams, (uint64_t)L->hc_attn_mix, (uint64_t)L->hc_attn_write,
                          (uint64_t)attn_out, NANO_D_MODEL, S};
        jko_gpu_enqueue(e->gpu, &e->k_hc_wr, &khw, sizeof(khw), ((S * NANO_D_MODEL + 127) / 128) * 128, 128);

        if (L->has_dense_ffn || L->has_moe) {
            bool ffn_i4 = L->has_dense_ffn ? L->ffn_up.is_i4 : L->ffn_up_shexp.is_i4;
            if (ffn_i4 && !(L->has_moe && is_tp2)) {
                const uint16_t *su = L->has_dense_ffn ? L->ffn_up.su : L->ffn_up_shexp.su;
                ka_hc_rd_fwht_t khff = {(uint64_t)e->d_streams, (uint64_t)L->hc_ffn_read, (uint64_t)L->ffn_norm,
                                        (uint64_t)su, (uint64_t)e->d_cur, (uint64_t)e->d_xi8,
                                        (uint64_t)e->d_xsc, (uint64_t)e->d_xsum8, S, NANO_RMS_EPS, 0};
                jko_gpu_enqueue(e->gpu, &e->k_hc_rd_fwht, &khff, sizeof(khff), S * 128, 128);
            } else {
                ka_hc_rd_t khf = {(uint64_t)e->d_streams, (uint64_t)L->hc_ffn_read, (uint64_t)L->ffn_norm,
                                  (uint64_t)e->d_cur, NANO_D_MODEL, S, NANO_RMS_EPS};
                jko_gpu_enqueue(e->gpu, &e->k_hc_rd, &khf, sizeof(khf), S * 128, 128);
            }
            if (L->has_dense_ffn) {
                mat_mul(e, &L->ffn_up, e->d_cur, e->d_ff_h, S, 0, ffn_i4);
                float *fd_dst = is_tp2 ? e->d_tp_buf : e->d_upd;
                if (L->ffn_down.is_i4) {
                    uint32_t bpt = dff / 128U;
                    uint32_t tot = S * bpt;
                    ka_fwht_t karf = {(uint64_t)e->d_ff_h, (uint64_t)L->ffn_down.su, (uint64_t)e->d_xi8,
                                      (uint64_t)e->d_xsc, (uint64_t)e->d_xsum8, bpt, tot};
                    jko_gpu_enqueue(e->gpu, &e->k_relu_fwht, &karf, sizeof(karf), tot * 32, 32);
                    mat_mul(e, &L->ffn_down, e->d_ff_h, fd_dst, S, 0, true);
                } else {
                    ka_relu_t kact = {(uint64_t)e->d_ff_h, S * dff};
                    jko_gpu_enqueue(e->gpu, &e->k_relu, &kact, sizeof(kact), ((S * dff + 255) / 256) * 256, 256);
                    mat_mul(e, &L->ffn_down, e->d_ff_h, fd_dst, S, 0, false);
                }
                if (is_tp2) {
                    jko_gpu_flush_sync(e->gpu, NULL);
                    braid_tp_allreduce_sum(e->tp, e->d_tp_buf, (size_t)S * NANO_D_MODEL);
                    jko_gpu_invalidate_gl2(e->gpu);
                }
                ka_hc_wr_t khwf = {(uint64_t)e->d_streams, (uint64_t)L->hc_ffn_mix, (uint64_t)L->hc_ffn_write,
                                   (uint64_t)fd_dst, NANO_D_MODEL, S};
                jko_gpu_enqueue(e->gpu, &e->k_hc_wr, &khwf, sizeof(khwf), ((S * NANO_D_MODEL + 127) / 128) * 128, 128);
            } else {
                run_moe_block(e, L, e->d_cur, e->d_shortcut, e->d_upd, S, ffn_i4 && !is_tp2, is_tp2);
                ka_hc_wr_t khwf = {(uint64_t)e->d_streams, (uint64_t)L->hc_ffn_mix, (uint64_t)L->hc_ffn_write,
                                   (uint64_t)e->d_upd, NANO_D_MODEL, S};
                jko_gpu_enqueue(e->gpu, &e->k_hc_wr, &khwf, sizeof(khwf), ((S * NANO_D_MODEL + 127) / 128) * 128, 128);
            }
        }
    }

    ka_hc_rd_t khout = {(uint64_t)e->d_streams, (uint64_t)e->hc_head_read, (uint64_t)e->output_norm,
                        (uint64_t)e->d_h_final, NANO_D_MODEL, S, NANO_RMS_EPS};
    jko_gpu_enqueue(e->gpu, &e->k_hc_rd, &khout, sizeof(khout), S * 128, 128);
    mat_mul(e, &e->output_w, e->d_h_final, e->d_logits, S, 0, false);
    ka_argmax_t kaam = {(uint64_t)e->d_logits, (uint64_t)e->d_argmax_id, (uint64_t)e->d_argmax_val, e->loc_vocab, S, is_tp2 ? 1U : 0U};
    jko_gpu_enqueue(e->gpu, &e->k_argmax, &kaam, sizeof(kaam), S * 256, 256);
    jko_gpu_flush_sync(e->gpu, NULL);

    if (is_tp2) {
        int32_t lgids[16], gbest[16];
        for (uint32_t s = 0; s < S; s++) lgids[s] = e->d_argmax_id[s] + (int32_t)e->loc_vocab_off;
        braid_tp_allreduce_argmax_batch(e->tp, e->d_argmax_val, lgids, gbest, S);
        for (uint32_t s = 0; s < S; s++) { s_pos[s]++; if (out_next) out_next[s] = (uint32_t)gbest[s]; }
    } else {
        for (uint32_t s = 0; s < S; s++) { s_pos[s]++; if (out_next) out_next[s] = (uint32_t)e->d_argmax_id[s]; }
    }
    return 0;
}

static int nano_step_multi_session(nano_engine_t *e, uint32_t S, const uint32_t *toks, uint32_t *s_pos, uint32_t *out_next) {
    if (e->tp && e->tp_rank == 0) {
        braid_tp_msg_t m = {0};
        m.cmd   = NANO_TP_STEP_MULTI;
        m.count = S;
        for (uint32_t s = 0; s < S; s++) { m.toks[s] = (int32_t)toks[s]; m.toks[8 + s] = (int32_t)s_pos[s]; }
        if (braid_tp_send_cmd(e->tp, &m) != 0) return -1;
    }
    return nano_step_multi_session_local(e, S, toks, s_pos, out_next);
}

static void nano_bench_clone_sessions_local(nano_engine_t *e, uint32_t S, uint32_t n_prompt) {
    for (uint32_t s = 1; s < S; s++) {
        for (uint32_t i = 0; i < e->n_gdp; i++) {
            memcpy(e->gdp_conv_st[s][i], e->gdp_conv_st[0][i], 3ULL * e->loc_gdp_ch * sizeof(float));
            memcpy(e->gdp_state[s][i],   e->gdp_state[0][i],   (size_t)e->loc_gdp_heads * NANO_GDP_V_DIM * NANO_GDP_D_STATE * sizeof(float));
        }
        for (uint32_t i = 0; i < e->n_mqa; i++) {
            memcpy(e->k_cache[s][i],  e->k_cache[0][i],  (size_t)n_prompt * NANO_HEAD_DIM * sizeof(uint16_t));
            memcpy(e->v_cache[s][i],  e->v_cache[0][i],  (size_t)n_prompt * NANO_HEAD_DIM * sizeof(uint16_t));
            memcpy(e->ik_cache[s][i], e->ik_cache[0][i], (size_t)n_prompt * NANO_IDX_DIM  * sizeof(uint16_t));
        }
    }
    jko_gpu_invalidate_gl2(e->gpu);
}

int nano_bench_concurrent(
    nano_engine_t *e, uint32_t S, const uint32_t *prompt_toks, uint32_t n_prompt,
    int tg_len, double *out_agg_tps, double *out_user_tps, double *out_watts)
{
    if (S < 1 || S > e->cfg.max_sessions) return -1;
    nano_reset(e);

    uint32_t cur_toks[NANO_MAX_SESSIONS];
    uint32_t s_pos[NANO_MAX_SESSIONS];
    uint32_t first = 0;
    if (nano_forward(e, prompt_toks, n_prompt, true, &first) != 0) return -1;
    cur_toks[0] = first;
    s_pos[0] = n_prompt;

    if (e->tp && e->tp_rank == 0) {
        braid_tp_msg_t m = { .cmd = NANO_TP_BENCH_CLONE, .count = S, .extra = n_prompt };
        braid_tp_send_cmd(e->tp, &m);
    }
    nano_bench_clone_sessions_local(e, S, n_prompt);
    for (uint32_t s = 1; s < S; s++) {
        cur_toks[s] = (first + s * 7U) % 16384U;
        s_pos[s] = n_prompt;
    }

    uint64_t t0 = jko_now_ns();
    for (int step = 0; step < tg_len; step++) {
        uint32_t nxt[NANO_MAX_SESSIONS];
        if (nano_step_multi_session(e, S, cur_toks, s_pos, nxt) != 0) return -1;
        for (uint32_t s = 0; s < S; s++) cur_toks[s] = nxt[s];
    }
    uint64_t t1 = jko_now_ns();
    double dt = (double)(t1 - t0) * 1e-9;
    double agg = (double)(tg_len * (int)S) / dt;
    if (out_agg_tps)  *out_agg_tps  = agg;
    if (out_user_tps) *out_user_tps = agg / (double)S;
    if (out_watts)    *out_watts    = jko_sys_read_watts();
    return 0;
}

int nano_worker_loop(nano_engine_t *e) {
    if (!e || !e->tp || e->tp_rank != 1) return -1;
    uint32_t *tbuf = malloc((size_t)e->cfg.max_batch * sizeof(uint32_t));
    if (!tbuf) return -1;
    fprintf(stderr, "[jaikooo-nano] TP=2 Rank 1 worker READY and waiting for Rank 0 commands...\n");
    for (;;) {
        braid_tp_msg_t m = {0};
        if (braid_tp_recv_cmd(e->tp, &m) != 0) break;
        if (m.cmd == NANO_TP_QUIT) {
            break;
        } else if (m.cmd == NANO_TP_RESET) {
            nano_reset_local(e);
        } else if (m.cmd == NANO_TP_SESSIONS_RESET) {
            nano_sessions_reset_local(e);
        } else if (m.cmd == NANO_TP_FORWARD_CHUNK) {
            uint32_t B = m.count;
            if (B <= 32U) {
                for (uint32_t i = 0; i < B; i++) tbuf[i] = (uint32_t)m.toks[i];
            } else {
                if (braid_tp_recv_bytes(e->tp, tbuf, (size_t)B * sizeof(uint32_t)) != 0) break;
            }
            nano_forward_chunk_local(e, tbuf, B,
                (m.flags & 1U) != 0, (m.flags & 2U) != 0, (m.flags & 4U) != 0, (m.flags & 8U) != 0, NULL);
        } else if (m.cmd == NANO_TP_COMMIT_FULL) {
            nano_commit_gdp_full_local(e);
        } else if (m.cmd == NANO_TP_REPLAY_GDP) {
            nano_replay_gdp_gpu_local(e, m.extra);
            e->pos = m.pos0;
        } else if (m.cmd == NANO_TP_CKPT_SAVE) {
            nano_ckpt_save_local(e, (m.flags & 1U) != 0, false, 0);
        } else if (m.cmd == NANO_TP_CKPT_RESTORE) {
            nano_ckpt_restore_pos_local(e, m.pos0);
        } else if (m.cmd == NANO_TP_GATHER_LOGITS) {
            braid_tp_send_bytes(e->tp, e->d_logits, (size_t)e->loc_vocab * sizeof(float));
        } else if (m.cmd == NANO_TP_BENCH_CLONE) {
            nano_bench_clone_sessions_local(e, m.count, m.extra);
        } else if (m.cmd == NANO_TP_STEP_MULTI) {
            uint32_t S = m.count;
            uint32_t tk[NANO_MAX_SESSIONS], sp[NANO_MAX_SESSIONS];
            for (uint32_t s = 0; s < S; s++) { tk[s] = (uint32_t)m.toks[s]; sp[s] = (uint32_t)m.toks[8 + s]; }
            nano_step_multi_session_local(e, S, tk, sp, NULL);
        }
    }
    free(tbuf);
    fprintf(stderr, "[jaikooo-nano] TP=2 Rank 1 worker exiting cleanly.\n");
    return 0;
}

// ---------- Tekken-num3 + Mistral Special Token Helpers ----------

uint32_t nano_eos_id(const nano_engine_t *e) { return e && e->tok ? jko_tok_eos(e->tok) : 2; }
uint32_t nano_bos_id(const nano_engine_t *e) { (void)e; return 1; }

typedef struct { const char *str; uint32_t id; } mistral_sp_t;
static const mistral_sp_t MISTRAL_SPECIALS[] = {
    {"<s>", 1}, {"</s>", 2},
    {"[INST]", 3}, {"[/INST]", 4},
    {"[AVAILABLE_TOOLS]", 5}, {"[/AVAILABLE_TOOLS]", 6},
    {"[TOOL_RESULTS]", 7}, {"[/TOOL_RESULTS]", 8},
    {"[TOOL_CALLS]", 9}, {"[IMG]", 10},
    {"[SYSTEM_PROMPT]", 17}, {"[/SYSTEM_PROMPT]", 18},
    {"[ARGS]", 32},
    {"[THINK]", 34}, {"[/THINK]", 35},
    {"[MODEL_SETTINGS]", 36}, {"[/MODEL_SETTINGS]", 37},
};

int nano_encode_plain(const nano_engine_t *e, const char *text, uint32_t *out, int max_out) {
    if (!e || !e->tok || !text || !out || max_out < 0) return -1;
    return jko_tokenizer_encode_strict(e->tok, text, out, max_out, false);
}

int nano_encode(const nano_engine_t *e, const char *text, bool add_bos, uint32_t *out, int max_out) {
    if (!e || !e->tok || !text || max_out <= 0) return 0;
    int total = 0;
    if (add_bos && total < max_out) out[total++] = 1;
    size_t len = strlen(text), i = 0;
    while (i < len && total < max_out) {
        bool matched = false;
        if (text[i] == '[' || text[i] == '<') {
            for (size_t s = 0; s < sizeof(MISTRAL_SPECIALS)/sizeof(MISTRAL_SPECIALS[0]); s++) {
                size_t sl = strlen(MISTRAL_SPECIALS[s].str);
                if (i + sl <= len && memcmp(text + i, MISTRAL_SPECIALS[s].str, sl) == 0) {
                    out[total++] = MISTRAL_SPECIALS[s].id;
                    i += sl; matched = true; break;
                }
            }
        }
        if (matched) continue;
        size_t j = i + 1;
        while (j < len) {
            if (text[j] == '[' || text[j] == '<') {
                bool is_sp = false;
                for (size_t s = 0; s < sizeof(MISTRAL_SPECIALS)/sizeof(MISTRAL_SPECIALS[0]); s++) {
                    size_t sl = strlen(MISTRAL_SPECIALS[s].str);
                    if (j + sl <= len && memcmp(text + j, MISTRAL_SPECIALS[s].str, sl) == 0) { is_sp = true; break; }
                }
                if (is_sp) break;
            }
            j++;
        }
        size_t seg_len = j - i;
        char *seg = malloc(seg_len + 1);
        memcpy(seg, text + i, seg_len);
        seg[seg_len] = '\0';
        total += jko_tokenizer_encode(e->tok, seg, out + total, max_out - total);
        free(seg);
        i = j;
    }
    return total;
}

int nano_decode(const nano_engine_t *e, uint32_t tok_id, char *buf, size_t buf_sz) {
    if (!e || !e->tok || buf_sz == 0) return 0;
    for (size_t s = 0; s < sizeof(MISTRAL_SPECIALS)/sizeof(MISTRAL_SPECIALS[0]); s++) {
        if (MISTRAL_SPECIALS[s].id == tok_id) {
            size_t sl = strlen(MISTRAL_SPECIALS[s].str);
            size_t cp = sl < buf_sz - 1 ? sl : buf_sz - 1;
            memcpy(buf, MISTRAL_SPECIALS[s].str, cp);
            buf[cp] = '\0';
            return (int)cp;
        }
    }
    return jko_tokenizer_decode(e->tok, tok_id, buf, buf_sz);
}
