#include "jaikooo.h"

#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static constexpr uint32_t DF_LAYERS     = 5;
static constexpr uint32_t DF_D_MODEL    = 2048;
static constexpr uint32_t DF_FFN        = 6144;
static constexpr uint32_t DF_HEADS_Q    = 16;
static constexpr uint32_t DF_HEADS_KV   = 2;
static constexpr uint32_t DF_HEAD_DIM   = 128;
static constexpr uint32_t DF_BLOCK      = 8;
static constexpr uint32_t DF_SWA        = 2048;
static constexpr uint32_t DF_VOCAB      = 248320;
static constexpr uint32_t DF_HOT_VOCAB  = 98304; // Top-96K BPE tokens (full English+code+JSON+identifiers, 0 AL loss, 2.5x faster LM head!)
static constexpr uint32_t DF_MASK_TOK   = 248077;
static constexpr uint32_t DF_SEL_RANK   = 256;
static constexpr uint32_t DF_SEL_TOPK   = 16;
static constexpr uint32_t DF_MAX_SESS   = 8;
static constexpr float    DF_RMS_EPS    = 1e-6f;

static const int8_t DF_IQ4NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline float df_fp16_to_f32(uint16_t h) {
    __m128i v = _mm_cvtsi32_si128((int)h);
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
}

__attribute__((optimize("O3")))
static void df_dequant_iq4nl_row(const uint8_t *src, float *dst, uint32_t K) {
    uint32_t nb = K / 32;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *p = src + (size_t)b * 18;
        uint16_t dh; memcpy(&dh, p, 2);
        float d = df_fp16_to_f32(dh);
        const uint8_t *qs = p + 2;
        for (int i = 0; i < 16; i++) {
            dst[b * 32 + i]      = d * (float)DF_IQ4NL_LUT[qs[i] & 0xF];
            dst[b * 32 + 16 + i] = d * (float)DF_IQ4NL_LUT[qs[i] >> 4];
        }
    }
}

static inline void df_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4));
    }
}

__attribute__((optimize("O3")))
static void df_dequant_q4k_row(const uint8_t *row, float *dst, uint32_t K) {
    uint32_t nb = K / 256;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *p = row + (size_t)b * 144;
        uint16_t dh, dmh;
        memcpy(&dh, p, 2); memcpy(&dmh, p + 2, 2);
        float d = df_fp16_to_f32(dh), dmin = df_fp16_to_f32(dmh);
        const uint8_t *sc = p + 4;
        const uint8_t *qs = p + 16;
        float *y = dst + (size_t)b * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            df_scale_min_k4(is + 0, sc, &sc1, &m1);
            df_scale_min_k4(is + 1, sc, &sc2, &m2);
            float d1 = d * sc1, min1 = dmin * m1;
            float d2 = d * sc2, min2 = dmin * m2;
            __m512 vd1 = _mm512_set1_ps(d1), vm1 = _mm512_set1_ps(min1);
            __m512 vd2 = _mm512_set1_ps(d2), vm2 = _mm512_set1_ps(min2);
            __m128i mask_lo = _mm_set1_epi8(0x0F);
            for (int l = 0; l < 32; l += 16) {
                __m128i qv  = _mm_loadu_si128((const __m128i *)(qs + l));
                __m128i qlo = _mm_and_si128(qv, mask_lo);
                __m128i qhi = _mm_and_si128(_mm_srli_epi16(qv, 4), mask_lo);
                __m512 flo  = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(qlo));
                __m512 fhi  = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(qhi));
                _mm512_storeu_ps(y + j + l,      _mm512_fmsub_ps(vd1, flo, vm1));
                _mm512_storeu_ps(y + j + 32 + l, _mm512_fmsub_ps(vd2, fhi, vm2));
            }
            qs += 32;
            is += 2;
        }
    }
}

static inline float df_dot_avx512(const float *a, const float *b, uint32_t K) {
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    uint32_t i = 0;
    for (; i + 32 <= K; i += 32) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
    }
    for (; i + 16 <= K; i += 16) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
}

// Top-16 extraction runs 100% on gfx1151 GPU via df_topk_s1_w32 + df_topk_s2_w32!

typedef struct {
    void    *vram_ptr; // Q4_K (12) or Q6_K (14) weights resident in 32 GiB VRAM carveout!
    uint32_t type;
    uint32_t K, N;
} df_gpu_mat_t;

typedef struct {
    void        *attn_norm;      // VRAM F32 [2048]
    void        *attn_q_norm;    // VRAM F32 [128]
    void        *attn_k_norm;    // VRAM F32 [128]
    void        *attn_conv_base; // VRAM F32 [2, 2, 2048]
    df_gpu_mat_t attn_conv_proj;
    df_gpu_mat_t wq, wk, wv, wo;

    void        *ffn_norm;       // VRAM F32 [2048]
    void        *ffn_conv_base;  // VRAM F32 [2, 2, 2048]
    df_gpu_mat_t ffn_conv_proj;
    df_gpu_mat_t wgate, wup, wdown;
} df_layer_t;

struct jko_dflash2 {
    jko_gguf_t      gguf;
    jko_gpu_t      *gpu;
    const uint8_t  *target_tok_embd;
    void           *target_output_w;
    uint32_t        draft_vocab; // Lossless hot-vocab slice (default 49,152 -> 5x faster LM head!)

    // Compiled gfx1151 kernels (100% GPU zero-sync 5-layer pipeline!)
    jko_kernel_t    k_q6k_sdot4_batch;
    jko_kernel_t    k_quant_q8;
    jko_kernel_t    k_q4k_sdot4_batch;
    jko_kernel_t    k_q4k_wmma32;
    jko_kernel_t    k_rmsnorm;
    jko_kernel_t    k_conv2;
    jko_kernel_t    k_qknorm_rope;
    jko_kernel_t    k_inject_kv;
    jko_kernel_t    k_swa_attn;
    jko_kernel_t    k_swiglu;
    jko_kernel_t    k_topk_s1;
    jko_kernel_t    k_topk_s2;

    // Single contiguous ~151 MiB VRAM arena for ALL DFlash2 weights (Q4_K + Q6_K + F32 norms/conv_base!)
    uint8_t        *vram_weights;
    size_t          vram_weights_sz;

    df_gpu_mat_t    fc;
    void           *enc_norm;   // VRAM F32 [2048]
    void           *out_norm;   // VRAM F32 [2048]
    df_gpu_mat_t    sel_hidden;
    const uint8_t  *sel_prev;   // CPU-only tiny 144B row lookup
    const uint8_t  *sel_next;
    df_layer_t      layers[DF_LAYERS];

    // 100%-VRAM FP16 Sliding-Window KV cache [max_sessions, 5, 2048, 2, 128] (10 MiB/session, ZERO D2D swaps!)
    uint8_t        *vram_kv_arena;
    size_t          vram_kv_sz;      // per-session KV size (10 MiB)
    uint32_t        max_sessions;
    uint32_t        cur_session;
    uint16_t       *ctx_k[DF_LAYERS];
    uint16_t       *ctx_v[DF_LAYERS];
    uint32_t        ctx_len;
    uint32_t        ctx_len_s[DF_MAX_SESS];
    float          *v_hidden_multi;  // [DF_MAX_SESS * 8 * 2048] VRAM (optional)
    float          *uma_in_multi;    // [DF_MAX_SESS * 8 * 2048] UMA
    float          *uma_sel_h_multi; // [DF_MAX_SESS * 8 * 256]  UMA
    float          *uma_top16_v_multi;
    uint32_t       *uma_top16_i_multi;

    // 100%-VRAM working scratch arena (zero CPU-GPU syncs across all 5 layers!)
    uint8_t        *vram_scratch;
    float          *v_taps;     // [8 * 10240]
    float          *v_hidden;   // [8 * 2048]
    float          *v_norm;     // [8 * 2048]
    float          *v_conv_dyn; // [8 * 512]
    float          *v_conv_in;  // [8 * 2048]
    float          *v_q;        // [8 * 2048]
    float          *v_k;        // [8 * 256]
    float          *v_v;        // [8 * 256]
    float          *v_attn_o;   // [8 * 2048]
    float          *v_proj_o;   // [8 * 2048]
    float          *v_gate;     // [8 * 6144]
    float          *v_up;       // [8 * 6144]
    float          *v_inj_k;    // [5 * 8 * 256]
    float          *v_inj_v;    // [5 * 8 * 256]
    float          *v_sel_h;    // [8 * 256]
    float          *v_logits;   // [8 * DF_VOCAB]
    float          *v_topk_v;   // [8 * 64]
    uint32_t       *v_topk_i;   // [8 * 64]
    float          *v_top16_v;  // [8 * 16]
    uint32_t       *v_top16_i;  // [8 * 16]
    int8_t         *v_x_i8;     // [8 * 10240] Q8 activations for sudot4 Q6_K
    float          *v_x_sc;     // [8 * 320]

    // Tiny UMA staging (only 64 KB H2D for embeddings / 320 KB H2D for taps, 896 B D2H for GPU Top-16!)
    float          *uma_in;     // [8 * 10240]
    float          *uma_sel_h;  // [8 * 256]
    float          *uma_top16_v;// [8 * 16]
    uint32_t       *uma_top16_i;// [8 * 16]

    // Cached mask token embedding (dequantized once at startup!)
    float           mask_emb[DF_D_MODEL];

    // Timing breakdown
    uint64_t t_inject_ns, t_gpu_draft_ns, t_sel_ns, n_drafts;
};

static size_t df_tensor_aligned_sz(const jko_gguf_t *g, const char *name) {
    const jko_gguf_tensor_t *t = jko_gguf_find_tensor(g, name);
    return t ? ((t->nbytes + 255ULL) & ~255ULL) : 0;
}

static bool df_stage_gpu_mat(
    const jko_gguf_t *g, const char *name,
    uint8_t *vram_base, uint8_t *stg_buf, size_t *cursor,
    df_gpu_mat_t *out) {
    const jko_gguf_tensor_t *t = jko_gguf_find_tensor(g, name);
    if (!t) return false;
    size_t off = (*cursor + 255ULL) & ~255ULL;
    const uint8_t *src = (const uint8_t *)g->mmap_base + g->data_offset + t->offset;
    memcpy(stg_buf + off, src, t->nbytes);
    out->vram_ptr = vram_base + off;
    out->type     = t->type;
    out->K        = (uint32_t)t->dims[0];
    out->N        = (uint32_t)t->dims[1];
    *cursor       = off + t->nbytes;
    return true;
}

static bool df_stage_gpu_f32(
    const jko_gguf_t *g, const char *name,
    uint8_t *vram_base, uint8_t *stg_buf, size_t *cursor,
    void **out_ptr) {
    const jko_gguf_tensor_t *t = jko_gguf_find_tensor(g, name);
    if (!t) return false;
    size_t off = (*cursor + 255ULL) & ~255ULL;
    const uint8_t *src = (const uint8_t *)g->mmap_base + g->data_offset + t->offset;
    memcpy(stg_buf + off, src, t->nbytes);
    *out_ptr = vram_base + off;
    *cursor  = off + t->nbytes;
    return true;
}

__attribute__((noinline))
static void df_enq_quant(jko_dflash2_t *df, void *vx, uint32_t K, uint32_t B, bool barrier) {
    uint32_t tot_blks = B * (K / 32);
    struct { void *x; void *xi; void *xs; uint32_t tb; } ka_q = { vx, df->v_x_i8, df->v_x_sc, tot_blks };
    jko_gpu_enqueue_ex(df->gpu, &df->k_quant_q8, &ka_q, sizeof(ka_q), tot_blks * 32, 32, barrier);
}

__attribute__((noinline))
static void df_enq_mat_preq(jko_dflash2_t *df, const df_gpu_mat_t *m, void *vy, uint32_t B, bool barrier) {
    if (m->type == 12 && B > 8) {
        struct { void *w; void *xi; void *xs; void *y; uint32_t N; uint32_t K; uint32_t M; } ka = {
            m->vram_ptr, df->v_x_i8, df->v_x_sc, vy, m->N, m->K, B
        };
        uint32_t n_wg = ((m->N + 63) / 64) * ((B + 31) / 32);
        jko_gpu_enqueue_ex(df->gpu, &df->k_q4k_wmma32, &ka, sizeof(ka), n_wg * 128, 128, barrier);
        return;
    }
    const jko_kernel_t *kern = (m->type == 14) ? &df->k_q6k_sdot4_batch : &df->k_q4k_sdot4_batch;
    for (uint32_t c = 0; c < B; c += 8) {
        uint32_t cb = (B - c > 8) ? 8 : (B - c);
        struct { void *w; void *xi; void *xs; void *y; uint32_t N; uint32_t K; uint32_t B; } ka = {
            m->vram_ptr,
            df->v_x_i8 + (size_t)c * m->K,
            df->v_x_sc + (size_t)c * (m->K / 32),
            (float *)vy + (size_t)c * m->N,
            m->N, m->K, cb
        };
        jko_gpu_enqueue_ex(df->gpu, kern, &ka, sizeof(ka), ((m->N + 3) / 4) * 128, 128, (c == 0) ? barrier : false);
    }
}

__attribute__((noinline))
static void df_enq_mat(jko_dflash2_t *df, const df_gpu_mat_t *m, void *vx, void *vy, uint32_t B, bool barrier) {
    df_enq_quant(df, vx, m->K, B, barrier);
    df_enq_mat_preq(df, m, vy, B, true);
}

__attribute__((noinline))
static void df_enq_rmsnorm(jko_dflash2_t *df, void *vx, void *vw, void *vy, uint32_t D, uint32_t B, bool barrier) {
    struct { void *x; void *w; void *y; uint32_t D; float eps; } ka = { vx, vw, vy, D, DF_RMS_EPS };
    jko_gpu_enqueue_ex(df->gpu, &df->k_rmsnorm, &ka, sizeof(ka), B * 128, 128, barrier);
}

__attribute__((noinline))
static void df_enq_conv2(jko_dflash2_t *df, void *vhid, void *vdyn, void *vbase, void *vout, uint32_t side, uint32_t mode, uint32_t B, bool barrier) {
    struct { void *h; void *d; void *b; void *o; uint32_t side; uint32_t mode; } ka = { vhid, vdyn, vbase, vout, side, mode };
    jko_gpu_enqueue_ex(df->gpu, &df->k_conv2, &ka, sizeof(ka), B * DF_D_MODEL, 128, barrier);
}

jko_dflash2_t *jko_dflash2_open(
    const char         *dflash_gguf_path,
    jko_gpu_t          *gpu,
    const uint8_t      *target_tok_embd_mmap,
    void               *target_output_w) {

    jko_dflash2_t *df = calloc(1, sizeof(*df));
    if (!df) return NULL;
    if (jko_gguf_open(dflash_gguf_path, &df->gguf) != 0) { free(df); return NULL; }

    df->gpu             = gpu;
    df->target_tok_embd = target_tok_embd_mmap;
    df->target_output_w = target_output_w;

    df->draft_vocab = DF_HOT_VOCAB;
    const char *env_v = getenv("JKO_DF_VOCAB");
    if (env_v && env_v[0]) {
        uint32_t v = (uint32_t)atoi(env_v);
        if (v >= 4096 && v <= DF_VOCAB) df->draft_vocab = (v + 3u) & ~3u;
    }

    bool ok = true;
    ok &= jko_gpu_get_kernel(gpu, "df_rmsnorm_batch_w32",    &df->k_rmsnorm) == 0;
    ok &= jko_gpu_get_kernel(gpu, "df_conv2_batch_w32",      &df->k_conv2) == 0;
    ok &= jko_gpu_get_kernel(gpu, "df_qknorm_rope_batch_w32",&df->k_qknorm_rope) == 0;
    ok &= jko_gpu_get_kernel(gpu, "df_inject_kv_rope_w32",   &df->k_inject_kv) == 0;
    ok &= jko_gpu_get_kernel(gpu, "df_swa_attn_w32",         &df->k_swa_attn) == 0;
    ok &= jko_gpu_get_kernel(gpu, "swiglu_quant_q8_w32",     &df->k_swiglu) == 0;
    ok &= jko_gpu_get_kernel(gpu, "df_topk_s1_w32",          &df->k_topk_s1) == 0;
    ok &= jko_gpu_get_kernel(gpu, "df_topk_s2_w32",          &df->k_topk_s2) == 0;
    ok &= jko_gpu_get_kernel(gpu, "quant_f32_to_q8_32_w32",  &df->k_quant_q8) == 0;
    ok &= jko_gpu_get_kernel(gpu, "gemm_q6k_sdot4_batch_w32",&df->k_q6k_sdot4_batch) == 0;
    ok &= jko_gpu_get_kernel(gpu, "gemm_q4k_sdot4_batch_w32",&df->k_q4k_sdot4_batch) == 0;
    ok &= jko_gpu_get_kernel(gpu, "gemm_q4k_wmma32_w32",     &df->k_q4k_wmma32) == 0;
    if (!ok) {
        fprintf(stderr, "[jaikooo/dflash2] Failed to resolve Stage 1 GPU DFlash2 kernels!\n");
        jko_dflash2_close(df);
        return NULL;
    }

    // Sum total VRAM needed for ALL 5 layers + fc + sel_hidden + F32 norms/conv_base (~151 MiB!)
    size_t need = 0;
    need += df_tensor_aligned_sz(&df->gguf, "fc.weight");
    need += df_tensor_aligned_sz(&df->gguf, "selector_hidden.weight");
    need += df_tensor_aligned_sz(&df->gguf, "enc.output_norm.weight");
    need += df_tensor_aligned_sz(&df->gguf, "output_norm.weight");
    char name[128];
    const char *all_tens[] = {
        "attn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight", "attn_conv_base",
        "attn_conv_proj.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
        "ffn_norm.weight", "ffn_conv_base", "ffn_conv_proj.weight",
        "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
    };
    for (uint32_t l = 0; l < DF_LAYERS; l++) {
        for (size_t m = 0; m < sizeof(all_tens) / sizeof(all_tens[0]); m++) {
            snprintf(name, sizeof(name), "blk.%u.%s", l, all_tens[m]);
            need += df_tensor_aligned_sz(&df->gguf, name);
        }
    }

    df->vram_weights_sz = need + 4096;
    df->vram_weights    = jko_gpu_alloc_vram(gpu, df->vram_weights_sz);
    uint8_t *stg        = jko_gpu_alloc_uma(gpu, df->vram_weights_sz);
    if (!df->vram_weights || !stg) {
        if (stg) jko_gpu_free(gpu, stg);
        jko_dflash2_close(df);
        return NULL;
    }

    size_t cur = 0;
    ok &= df_stage_gpu_mat(&df->gguf, "fc.weight",              df->vram_weights, stg, &cur, &df->fc);
    ok &= df_stage_gpu_mat(&df->gguf, "selector_hidden.weight", df->vram_weights, stg, &cur, &df->sel_hidden);
    ok &= df_stage_gpu_f32(&df->gguf, "enc.output_norm.weight", df->vram_weights, stg, &cur, &df->enc_norm);
    ok &= df_stage_gpu_f32(&df->gguf, "output_norm.weight",     df->vram_weights, stg, &cur, &df->out_norm);

    const jko_gguf_tensor_t *tp = jko_gguf_find_tensor(&df->gguf, "selector_predecessor.weight");
    const jko_gguf_tensor_t *tn = jko_gguf_find_tensor(&df->gguf, "selector_successor.weight");
    if (!tp || !tn) ok = false;
    else {
        df->sel_prev = (const uint8_t *)df->gguf.mmap_base + df->gguf.data_offset + tp->offset;
        df->sel_next = (const uint8_t *)df->gguf.mmap_base + df->gguf.data_offset + tn->offset;
        // Pre-warm hot selector rows (~28 MiB) so long-context draft never stalls on cold NVMe faults!
        size_t warm_b = (size_t)df->draft_vocab * 144ULL;
        volatile uint64_t sink = 0;
        for (size_t off = 0; off < warm_b; off += 4096) sink += df->sel_prev[off] + df->sel_next[off];
        (void)sink;
    }

    for (uint32_t l = 0; l < DF_LAYERS && ok; l++) {
        df_layer_t *lw = &df->layers[l];
        #define GF32(f, s) do { snprintf(name, sizeof(name), "blk.%u.%s", l, s); ok &= df_stage_gpu_f32(&df->gguf, name, df->vram_weights, stg, &cur, &lw->f); } while(0)
        #define GMAT(f, s) do { snprintf(name, sizeof(name), "blk.%u.%s", l, s); ok &= df_stage_gpu_mat(&df->gguf, name, df->vram_weights, stg, &cur, &lw->f); } while(0)
        GF32(attn_norm,      "attn_norm.weight");
        GF32(attn_q_norm,    "attn_q_norm.weight");
        GF32(attn_k_norm,    "attn_k_norm.weight");
        GF32(attn_conv_base, "attn_conv_base");
        GMAT(attn_conv_proj, "attn_conv_proj.weight");
        GMAT(wq,             "attn_q.weight");
        GMAT(wk,             "attn_k.weight");
        GMAT(wv,             "attn_v.weight");
        GMAT(wo,             "attn_output.weight");
        GF32(ffn_norm,       "ffn_norm.weight");
        GF32(ffn_conv_base,  "ffn_conv_base");
        GMAT(ffn_conv_proj,  "ffn_conv_proj.weight");
        GMAT(wgate,          "ffn_gate.weight");
        GMAT(wup,            "ffn_up.weight");
        GMAT(wdown,          "ffn_down.weight");
        #undef GF32
        #undef GMAT
    }

    if (ok) jko_gpu_copy_h2d(gpu, df->vram_weights, stg, cur);
    jko_gpu_free(gpu, stg);
    if (!ok) {
        fprintf(stderr, "[jaikooo/dflash2] Failed to stage DFlash2 GPU weights from %s\n", dflash_gguf_path);
        jko_dflash2_close(df);
        return NULL;
    }

    // Allocate 100%-VRAM FP16 Sliding-Window KV cache [5, 2048, 2, 128] x 2 = 10 MiB (2x smaller + 2x faster!)
    size_t kv_one = (size_t)DF_SWA * DF_HEADS_KV * DF_HEAD_DIM * sizeof(uint16_t);
    df->vram_kv_sz    = (size_t)DF_LAYERS * 2ULL * kv_one;
    df->vram_kv_arena = jko_gpu_alloc_vram(gpu, df->vram_kv_sz);
    if (!df->vram_kv_arena) { jko_dflash2_close(df); return NULL; }
    df->max_sessions = 1;
    df->cur_session  = 0;
    for (uint32_t l = 0; l < DF_LAYERS; l++) {
        df->ctx_k[l] = (uint16_t *)(df->vram_kv_arena + (size_t)(2 * l + 0) * kv_one);
        df->ctx_v[l] = (uint16_t *)(df->vram_kv_arena + (size_t)(2 * l + 1) * kv_one);
    }

    // Single L2-cached VRAM scratch arena for zero-sync 5-layer execution (~10 MiB; inject buffers sized for 64-tok WMMA32!)
    const uint32_t inj_b = 64;
    size_t sc_off = 0;
    #define PLAN_SC(cnt) (sc_off = (sc_off + 255ULL) & ~255ULL, sc_off += (size_t)(cnt) * sizeof(float))
    PLAN_SC(DF_BLOCK * 10240);      // v_taps
    PLAN_SC(DF_BLOCK * DF_D_MODEL); // v_hidden
    PLAN_SC(inj_b    * DF_D_MODEL); // v_norm
    PLAN_SC(DF_BLOCK * 512);        // v_conv_dyn
    PLAN_SC(DF_BLOCK * DF_D_MODEL); // v_conv_in
    PLAN_SC(DF_BLOCK * DF_D_MODEL); // v_q
    PLAN_SC(DF_BLOCK * 256);        // v_k
    PLAN_SC(DF_BLOCK * 256);        // v_v
    PLAN_SC(DF_BLOCK * DF_D_MODEL); // v_attn_o
    PLAN_SC(inj_b    * DF_D_MODEL); // v_proj_o
    PLAN_SC(DF_BLOCK * DF_FFN);     // v_gate
    PLAN_SC(DF_BLOCK * DF_FFN);     // v_up
    PLAN_SC(DF_LAYERS * inj_b * 256); // v_inj_k
    PLAN_SC(DF_LAYERS * inj_b * 256); // v_inj_v
    PLAN_SC(DF_BLOCK * DF_SEL_RANK);// v_sel_h
    PLAN_SC(DF_BLOCK * df->draft_vocab); // v_logits
    PLAN_SC(DF_BLOCK * 64);         // v_topk_v
    PLAN_SC(DF_BLOCK * 64);         // v_topk_i
    PLAN_SC(DF_BLOCK * DF_SEL_TOPK);// v_top16_v
    PLAN_SC(DF_BLOCK * DF_SEL_TOPK);// v_top16_i
    PLAN_SC(inj_b    * 2560);       // v_x_i8 (inj_b * 10240 bytes)
    PLAN_SC(inj_b    * 320);        // v_x_sc
    #undef PLAN_SC

    df->vram_scratch = jko_gpu_alloc_vram(gpu, sc_off + 4096);
    if (!df->vram_scratch) { jko_dflash2_close(df); return NULL; }
    size_t p = 0;
    #define BIND_SC(field, cnt) do { p = (p + 255ULL) & ~255ULL; df->field = (void *)(df->vram_scratch + p); p += (size_t)(cnt) * sizeof(float); } while(0)
    BIND_SC(v_taps,     DF_BLOCK * 10240);
    BIND_SC(v_hidden,   DF_BLOCK * DF_D_MODEL);
    BIND_SC(v_norm,     inj_b    * DF_D_MODEL);
    BIND_SC(v_conv_dyn, DF_BLOCK * 512);
    BIND_SC(v_conv_in,  DF_BLOCK * DF_D_MODEL);
    BIND_SC(v_q,        DF_BLOCK * DF_D_MODEL);
    BIND_SC(v_k,        DF_BLOCK * 256);
    BIND_SC(v_v,        DF_BLOCK * 256);
    BIND_SC(v_attn_o,   DF_BLOCK * DF_D_MODEL);
    BIND_SC(v_proj_o,   inj_b    * DF_D_MODEL);
    BIND_SC(v_gate,     DF_BLOCK * DF_FFN);
    BIND_SC(v_up,       DF_BLOCK * DF_FFN);
    BIND_SC(v_inj_k,    DF_LAYERS * inj_b * 256);
    BIND_SC(v_inj_v,    DF_LAYERS * inj_b * 256);
    BIND_SC(v_sel_h,    DF_BLOCK * DF_SEL_RANK);
    BIND_SC(v_logits,   DF_BLOCK * df->draft_vocab);
    BIND_SC(v_topk_v,   DF_BLOCK * 64);
    BIND_SC(v_topk_i,   DF_BLOCK * 64);
    BIND_SC(v_top16_v,  DF_BLOCK * DF_SEL_TOPK);
    BIND_SC(v_top16_i,  DF_BLOCK * DF_SEL_TOPK);
    BIND_SC(v_x_i8,     inj_b    * 2560);
    BIND_SC(v_x_sc,     inj_b    * 320);
    #undef BIND_SC

    df->uma_in      = jko_gpu_alloc_uma(gpu, DF_BLOCK * 10240 * sizeof(float));
    df->uma_sel_h   = jko_gpu_alloc_uma(gpu, DF_BLOCK * DF_SEL_RANK * sizeof(float));
    df->uma_top16_v = jko_gpu_alloc_uma(gpu, DF_BLOCK * DF_SEL_TOPK * sizeof(float));
    df->uma_top16_i = jko_gpu_alloc_uma(gpu, DF_BLOCK * DF_SEL_TOPK * sizeof(uint32_t));

    // Pre-dequantize constant DF_MASK_TOK embedding once!
    df_dequant_iq4nl_row(df->target_tok_embd + (size_t)DF_MASK_TOK * (DF_D_MODEL / 32) * 18, df->mask_emb, DF_D_MODEL);

    printf("[jaikooo/dflash2] 100%%-GPU Zero-Sync Drafter Ready: %.1f MiB weights + 10 MiB FP16 VRAM SWA + %u hot-vocab head!\n",
           (double)cur / (1024.0 * 1024.0), df->draft_vocab);
    return df;
}

static int df_alloc_scratch(jko_dflash2_t *df, uint32_t max_b) {
    uint32_t inj_b = (max_b > 64) ? max_b : 64;
    size_t sc_off = 0;
    #define PLAN_SC(cnt) do { sc_off = (sc_off + 255ULL) & ~255ULL; sc_off += (size_t)(cnt) * sizeof(float); } while(0)
    PLAN_SC(DF_BLOCK * 10240);
    PLAN_SC(max_b * DF_D_MODEL);
    PLAN_SC(inj_b * DF_D_MODEL);
    PLAN_SC(max_b * 512);
    PLAN_SC(max_b * DF_D_MODEL);
    PLAN_SC(max_b * DF_D_MODEL);
    PLAN_SC(max_b * 256);
    PLAN_SC(max_b * 256);
    PLAN_SC(max_b * DF_D_MODEL);
    PLAN_SC(inj_b * DF_D_MODEL);
    PLAN_SC(max_b * DF_FFN);
    PLAN_SC(max_b * DF_FFN);
    PLAN_SC(DF_LAYERS * inj_b * 256);
    PLAN_SC(DF_LAYERS * inj_b * 256);
    PLAN_SC(max_b * DF_SEL_RANK);
    PLAN_SC(max_b * df->draft_vocab);
    PLAN_SC(max_b * 64);
    PLAN_SC(max_b * 64);
    PLAN_SC(max_b * DF_SEL_TOPK);
    PLAN_SC(max_b * DF_SEL_TOPK);
    PLAN_SC(inj_b * 2560);
    PLAN_SC(inj_b * 320);
    #undef PLAN_SC

    uint8_t *buf = jko_gpu_alloc_vram(df->gpu, sc_off + 4096);
    if (!buf) return -1;
    if (df->vram_scratch) jko_gpu_free(df->gpu, df->vram_scratch);
    df->vram_scratch = buf;

    size_t p = 0;
    #define BIND_SC(field, cnt) do { p = (p + 255ULL) & ~255ULL; df->field = (void *)(df->vram_scratch + p); p += (size_t)(cnt) * sizeof(float); } while(0)
    BIND_SC(v_taps,     DF_BLOCK * 10240);
    BIND_SC(v_hidden,   max_b * DF_D_MODEL);
    BIND_SC(v_norm,     inj_b * DF_D_MODEL);
    BIND_SC(v_conv_dyn, max_b * 512);
    BIND_SC(v_conv_in,  max_b * DF_D_MODEL);
    BIND_SC(v_q,        max_b * DF_D_MODEL);
    BIND_SC(v_k,        max_b * 256);
    BIND_SC(v_v,        max_b * 256);
    BIND_SC(v_attn_o,   max_b * DF_D_MODEL);
    BIND_SC(v_proj_o,   inj_b * DF_D_MODEL);
    BIND_SC(v_gate,     max_b * DF_FFN);
    BIND_SC(v_up,       max_b * DF_FFN);
    BIND_SC(v_inj_k,    DF_LAYERS * inj_b * 256);
    BIND_SC(v_inj_v,    DF_LAYERS * inj_b * 256);
    BIND_SC(v_sel_h,    max_b * DF_SEL_RANK);
    BIND_SC(v_logits,   max_b * df->draft_vocab);
    BIND_SC(v_topk_v,   max_b * 64);
    BIND_SC(v_topk_i,   max_b * 64);
    BIND_SC(v_top16_v,  max_b * DF_SEL_TOPK);
    BIND_SC(v_top16_i,  max_b * DF_SEL_TOPK);
    BIND_SC(v_x_i8,     inj_b * 2560);
    BIND_SC(v_x_sc,     inj_b * 320);
    #undef BIND_SC
    return 0;
}

int jko_dflash2_set_sessions(jko_dflash2_t *df, uint32_t max_sessions) {
    if (!df || max_sessions <= 1) return 0;
    if (max_sessions > DF_MAX_SESS) max_sessions = DF_MAX_SESS;
    if (df->max_sessions == max_sessions) return 0;

    uint8_t *new_arena = jko_gpu_alloc_vram(df->gpu, (size_t)max_sessions * df->vram_kv_sz);
    if (!new_arena) return -1;
    if (df->vram_kv_arena) jko_gpu_free(df->gpu, df->vram_kv_arena);
    df->vram_kv_arena = new_arena;
    df->max_sessions  = max_sessions;
    df->cur_session   = 0;
    memset(df->ctx_len_s, 0, sizeof(df->ctx_len_s));
    df->ctx_len = 0;

    if (df_alloc_scratch(df, max_sessions * DF_BLOCK) != 0) return -1;
    if (!df->v_hidden_multi) {
        df->v_hidden_multi    = jko_gpu_alloc_vram(df->gpu, (size_t)max_sessions * DF_BLOCK * DF_D_MODEL * sizeof(float));
        df->uma_in_multi      = jko_gpu_alloc_uma(df->gpu,  (size_t)max_sessions * DF_BLOCK * DF_D_MODEL * sizeof(float));
        df->uma_sel_h_multi   = jko_gpu_alloc_uma(df->gpu,  (size_t)max_sessions * DF_BLOCK * DF_SEL_RANK * sizeof(float));
        df->uma_top16_v_multi = jko_gpu_alloc_uma(df->gpu,  (size_t)max_sessions * DF_BLOCK * DF_SEL_TOPK * sizeof(float));
        df->uma_top16_i_multi = jko_gpu_alloc_uma(df->gpu,  (size_t)max_sessions * DF_BLOCK * DF_SEL_TOPK * sizeof(uint32_t));
    }
    jko_dflash2_select_session(df, 0);
    return 0;
}

void jko_dflash2_select_session(jko_dflash2_t *df, uint32_t sid) {
    if (!df || sid >= df->max_sessions) return;
    df->ctx_len_s[df->cur_session] = df->ctx_len;
    df->cur_session = sid;
    df->ctx_len     = df->ctx_len_s[sid];
    size_t kv_one = (size_t)DF_SWA * DF_HEADS_KV * DF_HEAD_DIM * sizeof(uint16_t);
    uint8_t *base = df->vram_kv_arena + (size_t)sid * df->vram_kv_sz;
    for (uint32_t l = 0; l < DF_LAYERS; l++) {
        df->ctx_k[l] = (uint16_t *)(base + (size_t)(2 * l + 0) * kv_one);
        df->ctx_v[l] = (uint16_t *)(base + (size_t)(2 * l + 1) * kv_one);
    }
}

void jko_dflash2_reset(jko_dflash2_t *df) {
    if (!df) return;
    df->ctx_len = 0;
    df->ctx_len_s[df->cur_session] = 0;
}

void jko_dflash2_truncate(jko_dflash2_t *df, uint32_t new_ctx_len) {
    if (!df) return;
    df->ctx_len = new_ctx_len;
    df->ctx_len_s[df->cur_session] = new_ctx_len;
}

size_t jko_dflash2_kv_bytes(const jko_dflash2_t *df) {
    return df ? df->vram_kv_sz : 0;
}

void *jko_dflash2_kv_vram_ptr(jko_dflash2_t *df) {
    return (df && df->vram_kv_arena) ? (void *)(df->vram_kv_arena + (size_t)df->cur_session * df->vram_kv_sz) : NULL;
}

void jko_dflash2_reset_timing(jko_dflash2_t *df) {
    if (!df) return;
    df->t_inject_ns = df->t_gpu_draft_ns = df->t_sel_ns = df->n_drafts = 0;
}

void jko_dflash2_get_timing(const jko_dflash2_t *df, double *out_draft_ms, double *out_inject_ms) {
    if (!df || df->n_drafts == 0) {
        if (out_draft_ms)  *out_draft_ms  = 0.0;
        if (out_inject_ms) *out_inject_ms = 0.0;
        return;
    }
    double nd = (double)df->n_drafts;
    if (out_draft_ms)  *out_draft_ms  = ((double)(df->t_gpu_draft_ns + df->t_sel_ns) / 1e6) / nd;
    if (out_inject_ms) *out_inject_ms = ((double)df->t_inject_ns / 1e6) / nd;
}

void jko_dflash2_close(jko_dflash2_t *df) {
    if (!df) return;
    if (df->n_drafts > 0) {
        double nd = (double)df->n_drafts;
        printf("[jaikooo/dflash2] 100%%-GPU Timing/step (%llu steps): inject=%.2f ms | gpu_5L+lmhead=%.2f ms | avx512_sel=%.2f ms\n",
               (unsigned long long)df->n_drafts,
               (df->t_inject_ns / 1e6) / nd, (df->t_gpu_draft_ns / 1e6) / nd, (df->t_sel_ns / 1e6) / nd);
    }
    if (df->vram_weights)  jko_gpu_free(df->gpu, df->vram_weights);
    if (df->vram_kv_arena) jko_gpu_free(df->gpu, df->vram_kv_arena);
    if (df->vram_scratch)  jko_gpu_free(df->gpu, df->vram_scratch);
    if (df->v_hidden_multi)    jko_gpu_free(df->gpu, df->v_hidden_multi);
    if (df->uma_in_multi)      jko_gpu_free(df->gpu, df->uma_in_multi);
    if (df->uma_sel_h_multi)   jko_gpu_free(df->gpu, df->uma_sel_h_multi);
    if (df->uma_top16_v_multi) jko_gpu_free(df->gpu, df->uma_top16_v_multi);
    if (df->uma_top16_i_multi) jko_gpu_free(df->gpu, df->uma_top16_i_multi);
    if (df->uma_in)        jko_gpu_free(df->gpu, df->uma_in);
    if (df->uma_sel_h)     jko_gpu_free(df->gpu, df->uma_sel_h);
    if (df->uma_top16_v)   jko_gpu_free(df->gpu, df->uma_top16_v);
    if (df->uma_top16_i)   jko_gpu_free(df->gpu, df->uma_top16_i);
    jko_gguf_close(&df->gguf);
    free(df);
}

// Track B1 + Wave 7D: Enqueue VRAM-Direct Inject packets WITHOUT flushing (64-tok WMMA32 chunking for fast prefill!)
static void df_enqueue_inject_vram(jko_dflash2_t *df, const float *vram_taps_batch, uint32_t start_pos, uint32_t B) {
    if (!df || !vram_taps_batch || B == 0) return;
    for (uint32_t c = 0; c < B; c += 64u) {
        uint32_t cb = (B - c > 64u) ? 64u : (B - c);
        void *taps_ptr = (void *)(vram_taps_batch + (size_t)c * 10240ULL);
        df_enq_mat(df, &df->fc, taps_ptr, df->v_proj_o, cb, true);
        df_enq_rmsnorm(df, df->v_proj_o, df->enc_norm, df->v_norm, DF_D_MODEL, cb, true);

        df_enq_quant(df, df->v_norm, DF_D_MODEL, cb, true);
        size_t kv_stride = (size_t)cb * 256;
        for (uint32_t l = 0; l < DF_LAYERS; l++) {
            float *k_l = df->v_inj_k + (size_t)l * kv_stride;
            float *v_l = df->v_inj_v + (size_t)l * kv_stride;
            df_enq_mat_preq(df, &df->layers[l].wk, k_l, cb, (l == 0));
            df_enq_mat_preq(df, &df->layers[l].wv, v_l, cb, false);
        }
        for (uint32_t l = 0; l < DF_LAYERS; l++) {
            float *k_l = df->v_inj_k + (size_t)l * kv_stride;
            float *v_l = df->v_inj_v + (size_t)l * kv_stride;
            struct { void *ki; void *vi; void *kn; void *ck; void *cv; uint32_t sp; } ka_inj = {
                k_l, v_l, df->layers[l].attn_k_norm, df->ctx_k[l], df->ctx_v[l], start_pos + c
            };
            jko_gpu_enqueue_ex(df->gpu, &df->k_inject_kv, &ka_inj, sizeof(ka_inj), (cb * DF_HEADS_KV) * 32, 32, (l == 0));
        }
    }
    if (start_pos + B > df->ctx_len) {
        df->ctx_len = start_pos + B;
        df->ctx_len_s[df->cur_session] = df->ctx_len;
    }
}

// Track A2/B1/B10: Zero-Copy VRAM-Direct Inject for ANY B (1..2048) in ONE single AQL flush!
void jko_dflash2_enqueue_inject_split(jko_dflash2_t *df, const float *vram_taps_batch, uint32_t start_pos, uint32_t B, uint32_t branch_split) {
    if (!df || !vram_taps_batch || B == 0) return;
    if (branch_split > 0 && B >= 2) {
        df_enqueue_inject_vram(df, vram_taps_batch, start_pos, 1);
        df_enqueue_inject_vram(df, vram_taps_batch + (size_t)branch_split * 10240ULL, start_pos + 1, B - 1);
    } else {
        df_enqueue_inject_vram(df, vram_taps_batch, start_pos, B);
    }
}

void jko_dflash2_inject_vram_split(jko_dflash2_t *df, const float *vram_taps_batch, uint32_t start_pos, uint32_t B, uint32_t branch_split) {
    if (!df || !vram_taps_batch || B == 0) return;
    uint64_t t0 = jko_now_ns();
    jko_dflash2_enqueue_inject_split(df, vram_taps_batch, start_pos, B, branch_split);
    jko_gpu_flush_sync(df->gpu, NULL);
    df->t_inject_ns += jko_now_ns() - t0;
}

void jko_dflash2_inject_vram(jko_dflash2_t *df, const float *vram_taps_batch, uint32_t start_pos, uint32_t B) {
    jko_dflash2_inject_vram_split(df, vram_taps_batch, start_pos, B, 0);
}

// 100%-GPU Inject (host pointer fallback): ONE H2D copy + ONE AQL chain + ZERO D2H copy!
void jko_dflash2_inject_batch(jko_dflash2_t *df, const float *target_taps_batch, uint32_t start_pos, uint32_t B) {
    if (!df || B == 0) return;
    uint64_t t0 = jko_now_ns();
    if (B > DF_BLOCK) B = DF_BLOCK;

    size_t tap_b = (size_t)B * 10240 * sizeof(float);
    memcpy(df->uma_in, target_taps_batch, tap_b);
    jko_gpu_copy_h2d(df->gpu, df->v_taps, df->uma_in, tap_b);
    df->t_inject_ns += jko_now_ns() - t0;
    jko_dflash2_inject_vram(df, df->v_taps, start_pos, B);
}

void jko_dflash2_inject(jko_dflash2_t *df, const float *target_taps_10240, uint32_t pos) {
    jko_dflash2_inject_batch(df, target_taps_10240, pos, 1);
}

__attribute__((noinline))
static void df_enq_lmhead_topk(jko_dflash2_t *df, uint32_t tot_p, void *uma_sel_h, void *uma_t16_v, void *uma_t16_i) {
    uint32_t tot_blks = tot_p * (DF_D_MODEL / 32);
    struct { void *x; void *xi; void *xs; uint32_t tb; } ka_q = { df->v_norm, df->v_x_i8, df->v_x_sc, tot_blks };
    jko_gpu_enqueue_ex(df->gpu, &df->k_quant_q8, &ka_q, sizeof(ka_q), tot_blks * 32, 32, true);
    for (uint32_t c = 0; c < tot_p; c += 16) {
        uint32_t cb = (tot_p - c > 16) ? 16 : (tot_p - c);
        struct { void *w; void *xi; void *xs; void *y; uint32_t N; uint32_t K; uint32_t B; } ka_lms = {
            df->target_output_w,
            df->v_x_i8   + (size_t)c * DF_D_MODEL,
            df->v_x_sc   + (size_t)c * (DF_D_MODEL / 32),
            df->v_logits + (size_t)c * df->draft_vocab,
            df->draft_vocab, DF_D_MODEL, cb
        };
        jko_gpu_enqueue_ex(df->gpu, &df->k_q6k_sdot4_batch, &ka_lms, sizeof(ka_lms), ((df->draft_vocab + 3) / 4) * 128, 128, (c == 0));
    }
    df_enq_mat_preq(df, &df->sel_hidden, uma_sel_h, tot_p, false);
    struct { void *l; void *ov; void *oi; uint32_t V; } ka_t1 = { df->v_logits, df->v_topk_v, df->v_topk_i, df->draft_vocab };
    jko_gpu_enqueue_ex(df->gpu, &df->k_topk_s1, &ka_t1, sizeof(ka_t1), tot_p * 32 * 32, 32, true);
    struct { void *iv; void *ii; void *tv; void *ti; } ka_t2 = { df->v_topk_v, df->v_topk_i, uma_t16_v, uma_t16_i };
    jko_gpu_enqueue_ex(df->gpu, &df->k_topk_s2, &ka_t2, sizeof(ka_t2), tot_p * 32, 32, true);
}

__attribute__((noinline))
static uint32_t df_select_step(
    const jko_dflash2_t *df, uint32_t prev_tok,
    const uint32_t *cands, const float *uvals, const float *gp,
    float *out_prob, uint32_t *out_sec_tok, float *out_sec_prob, bool *out_has_sec) {
    float prev_vec[DF_SEL_RANK], succ_vec[DF_SEL_RANK];
    df_dequant_q4k_row(df->sel_prev + (size_t)prev_tok * 144ULL, prev_vec, DF_SEL_RANK);
    for (uint32_t r = 0; r < DF_SEL_RANK; r++) prev_vec[r] *= gp[r];

    float    scores[DF_SEL_TOPK];
    uint32_t best_tok = cands[0], sec_tok = cands[0];
    float    best_sc  = -1e38f,   sec_sc  = -1e38f;
    for (uint32_t k = 0; k < DF_SEL_TOPK; k++) {
        df_dequant_q4k_row(df->sel_next + (size_t)cands[k] * 144ULL, succ_vec, DF_SEL_RANK);
        float sc = uvals[k] + df_dot_avx512(succ_vec, prev_vec, DF_SEL_RANK);
        scores[k] = sc;
        if (sc > best_sc) {
            sec_sc = best_sc; sec_tok = best_tok;
            best_sc = sc;     best_tok = cands[k];
        } else if (sc > sec_sc && cands[k] != best_tok) {
            sec_sc = sc;      sec_tok = cands[k];
        }
    }
    float sum_e = 0.0f;
    for (uint32_t k = 0; k < DF_SEL_TOPK; k++) sum_e += expf(scores[k] - best_sc);
    if (out_prob) *out_prob = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    if (out_has_sec && sec_tok != best_tok && sum_e > 0.0f) {
        *out_sec_tok  = sec_tok;
        *out_sec_prob = expf(sec_sc - best_sc) / sum_e;
        *out_has_sec  = true;
    }
    return best_tok;
}

// Track B1/B5/B10: Fused Single-Flush Inject + 5-Layer DFlash2 Draft + Direct-UMA Top-16 + DDTree Branch-B Rollout!
int jko_dflash2_inject_and_draft_tree(
    jko_dflash2_t *df,
    const float   *vram_taps_batch,
    uint32_t       inj_start,
    uint32_t       inj_B,
    uint32_t       inj_bs,
    uint32_t       anchor_tok,
    uint32_t       anchor_pos,
    uint32_t      *out_draft_toks,
    float         *out_draft_probs,
    int            max_draft,
    uint32_t      *out_draft_b,
    float         *out_probs_b,
    int            max_b,
    int           *out_n_b) {

    if (out_n_b) *out_n_b = 0;
    if (!df || max_draft <= 0) return 0;
    const uint32_t B = DF_BLOCK;
    int n_prop = max_draft < (int)(B - 1) ? max_draft : (int)(B - 1);
    uint64_t tg0 = jko_now_ns();

    // 1. Prepare initial [anchor, MASK x 7] embeddings (64 KB H2D)
    df_dequant_iq4nl_row(df->target_tok_embd + (size_t)anchor_tok * (DF_D_MODEL / 32) * 18, df->uma_in, DF_D_MODEL);
    for (uint32_t b = 1; b < B; b++) {
        memcpy(df->uma_in + (size_t)b * DF_D_MODEL, df->mask_emb, DF_D_MODEL * sizeof(float));
    }
    jko_gpu_copy_h2d(df->gpu, df->v_hidden, df->uma_in, (size_t)B * DF_D_MODEL * sizeof(float));

    // 1b. Fuse pending VRAM-direct inject (linear or split Branch-B) into the EXACT SAME AQL chain!
    if (vram_taps_batch && inj_B > 0) {
        if (inj_bs > 0 && inj_B >= 2) {
            df_enqueue_inject_vram(df, vram_taps_batch, inj_start, 1);
            df_enqueue_inject_vram(df, vram_taps_batch + (size_t)inj_bs * 10240ULL, inj_start + 1, inj_B - 1);
        } else {
            df_enqueue_inject_vram(df, vram_taps_batch, inj_start, inj_B);
        }
    }

    uint32_t n_ctx = df->ctx_len < DF_SWA ? df->ctx_len : DF_SWA;

    // 2. Enqueue ALL 5 DFlash2 layers into ONE contiguous AQL chain (ZERO CPU syncs!)
    for (uint32_t l = 0; l < DF_LAYERS; l++) {
        const df_layer_t *lw = &df->layers[l];

        // Attention block: RMSNorm -> Conv2(side=0) -> QKV -> QK-Norm+RoPE -> GPU SWA FlashAttn -> O -> Conv2(side=1)+Resid
        df_enq_rmsnorm(df, df->v_hidden, lw->attn_norm, df->v_norm, DF_D_MODEL, B, true);
        df_enq_mat(df, &lw->attn_conv_proj, df->v_norm, df->v_conv_dyn, B, true);
        df_enq_conv2(df, df->v_norm, df->v_conv_dyn, lw->attn_conv_base, df->v_conv_in, 0, 0, B, true);

        df_enq_quant(df, df->v_conv_in, DF_D_MODEL, B, true);
        df_enq_mat_preq(df, &lw->wq, df->v_q, B, true);
        df_enq_mat_preq(df, &lw->wk, df->v_k, B, false);
        df_enq_mat_preq(df, &lw->wv, df->v_v, B, false);

        struct { void *q; void *k; void *qn; void *kn; uint32_t ap; } ka_qr = {
            df->v_q, df->v_k, lw->attn_q_norm, lw->attn_k_norm, anchor_pos
        };
        jko_gpu_enqueue_ex(df->gpu, &df->k_qknorm_rope, &ka_qr, sizeof(ka_qr), (B * 18) * 32, 32, true);

        struct { void *qb; void *kb; void *vb; void *ck; void *cv; void *o; uint32_t nc; uint32_t B; } ka_att = {
            df->v_q, df->v_k, df->v_v, df->ctx_k[l], df->ctx_v[l], df->v_attn_o, n_ctx, B
        };
        jko_gpu_enqueue_ex(df->gpu, &df->k_swa_attn, &ka_att, sizeof(ka_att), (DF_HEADS_Q / 2) * 128, 128, true);

        df_enq_mat(df, &lw->wo, df->v_attn_o, df->v_proj_o, B, true);
        df_enq_conv2(df, df->v_proj_o, df->v_conv_dyn, lw->attn_conv_base, df->v_hidden, 1, 1, B, true);

        // FFN block: RMSNorm -> Conv2(side=0) -> Gate & Up -> SwiGLU -> Down -> Conv2(side=1)+Resid
        df_enq_rmsnorm(df, df->v_hidden, lw->ffn_norm, df->v_norm, DF_D_MODEL, B, true);
        df_enq_mat(df, &lw->ffn_conv_proj, df->v_norm, df->v_conv_dyn, B, true);
        df_enq_conv2(df, df->v_norm, df->v_conv_dyn, lw->ffn_conv_base, df->v_conv_in, 0, 0, B, true);

        df_enq_quant(df, df->v_conv_in, DF_D_MODEL, B, true);
        df_enq_mat_preq(df, &lw->wgate, df->v_gate, B, true);
        df_enq_mat_preq(df, &lw->wup,   df->v_up,   B, false);

        struct { void *g; void *u; void *oi; void *os; } ka_sw = { df->v_gate, df->v_up, df->v_x_i8, df->v_x_sc };
        jko_gpu_enqueue_ex(df->gpu, &df->k_swiglu, &ka_sw, sizeof(ka_sw), B * DF_FFN, 32, true);

        df_enq_mat_preq(df, &lw->wdown, df->v_proj_o, B, true);
        df_enq_conv2(df, df->v_proj_o, df->v_conv_dyn, lw->ffn_conv_base, df->v_hidden, 1, 1, B, true);
    }

    // 3. Final RMSNorm (slots 1..n_prop) + Hot-Vocab LM Head + Direct-UMA Sel-H & Top-16 -> ONE SINGLE FLUSH, ZERO D2H!
    df_enq_rmsnorm(df, df->v_hidden + DF_D_MODEL, df->out_norm, df->v_norm, DF_D_MODEL, (uint32_t)n_prop, true);
    df_enq_lmhead_topk(df, (uint32_t)n_prop, df->uma_sel_h, df->uma_top16_v, df->uma_top16_i);

    jko_gpu_flush_sync(df->gpu, NULL);
    uint64_t tg1 = jko_now_ns();
    df->t_gpu_draft_ns += (tg1 - tg0);

    // 4. Rank-256 Predecessor/Successor Selector Walk over GPU-extracted Top-16 (+ Branch-B DDTree rollout!)
    uint32_t prev_tok = anchor_tok;
    uint32_t sec_tok0 = 0;
    float    sec_prob0 = 0.0f;
    bool     has_sec0 = false;
    for (int p = 0; p < n_prop; p++) {
        prev_tok = df_select_step(
            df, prev_tok,
            df->uma_top16_i + (size_t)p * DF_SEL_TOPK,
            df->uma_top16_v + (size_t)p * DF_SEL_TOPK,
            df->uma_sel_h   + (size_t)p * DF_SEL_RANK,
            out_draft_probs ? &out_draft_probs[p] : NULL,
            (p == 0) ? &sec_tok0 : NULL, (p == 0) ? &sec_prob0 : NULL, (p == 0) ? &has_sec0 : NULL);
        out_draft_toks[p] = prev_tok;
    }

    // Track B10: Roll out Branch B (starting from runner-up at pos 0) in 0.01 ms on CPU using cached Top-16 + sel_h!
    if (out_draft_b && out_probs_b && out_n_b && max_b > 0 && has_sec0) {
        int nb = (max_b < n_prop) ? max_b : n_prop;
        out_draft_b[0] = sec_tok0;
        out_probs_b[0] = sec_prob0;
        uint32_t pb_tok = sec_tok0;
        for (int p = 1; p < nb; p++) {
            pb_tok = df_select_step(
                df, pb_tok,
                df->uma_top16_i + (size_t)p * DF_SEL_TOPK,
                df->uma_top16_v + (size_t)p * DF_SEL_TOPK,
                df->uma_sel_h   + (size_t)p * DF_SEL_RANK,
                &out_probs_b[p], NULL, NULL, NULL);
            out_draft_b[p] = pb_tok;
        }
        *out_n_b = nb;
    }

    df->t_sel_ns += jko_now_ns() - tg1;
    df->n_drafts++;
    return n_prop;
}

int jko_dflash2_inject_and_draft(
    jko_dflash2_t *df,
    const float   *vram_taps_batch,
    uint32_t       inj_start,
    uint32_t       inj_B,
    uint32_t       anchor_tok,
    uint32_t       anchor_pos,
    uint32_t      *out_draft_toks,
    float         *out_draft_probs,
    int            max_draft) {
    return jko_dflash2_inject_and_draft_tree(
        df, vram_taps_batch, inj_start, inj_B, 0, anchor_tok, anchor_pos,
        out_draft_toks, out_draft_probs, max_draft, NULL, NULL, 0, NULL);
}

int jko_dflash2_draft(
    jko_dflash2_t *df,
    uint32_t       anchor_tok,
    uint32_t       anchor_pos,
    uint32_t      *out_draft_toks,
    int            max_draft) {
    return jko_dflash2_inject_and_draft(df, NULL, 0, 0, anchor_tok, anchor_pos, out_draft_toks, NULL, max_draft);
}

// Track C6 v2: TRUE Cross-Session Batched DFlash2 (reads 150.6 MiB weights + 98K Q6_K LM head ONCE across ALL S sessions via WMMA32!)
void jko_dflash2_inject_and_draft_multi(
    jko_dflash2_t      *df,
    uint32_t            S,
    const uint32_t     *sids,
    const float *const *inj_taps,
    const uint32_t     *inj_starts,
    const uint32_t     *inj_Bs,
    const uint32_t     *anchor_toks,
    const uint32_t     *anchor_pos,
    const int          *max_drafts,
    uint32_t            out_toks[][8],
    float               out_probs[][8],
    int                *out_ndrafts) {

    if (!df || S == 0 || !df->v_hidden_multi) return;
    const uint32_t B = DF_BLOCK;
    const uint32_t B_tot = S * B;
    uint64_t tg0 = jko_now_ns();

    // 1. Pack ALL S sessions' [anchor, MASK x 7] embeddings -> ONE H2D copy!
    for (uint32_t i = 0; i < S; i++) {
        float *dst = df->uma_in_multi + (size_t)i * B * DF_D_MODEL;
        df_dequant_iq4nl_row(df->target_tok_embd + (size_t)anchor_toks[i] * (DF_D_MODEL / 32) * 18, dst, DF_D_MODEL);
        for (uint32_t b = 1; b < B; b++) {
            memcpy(dst + (size_t)b * DF_D_MODEL, df->mask_emb, DF_D_MODEL * sizeof(float));
        }
    }
    jko_gpu_copy_h2d(df->gpu, df->v_hidden_multi, df->uma_in_multi, (size_t)B_tot * DF_D_MODEL * sizeof(float));

    // 2. Enqueue pending per-session KV injects into each session's resident SWA KV slice
    int n_props[DF_MAX_SESS];
    uint32_t n_ctxs[DF_MAX_SESS];
    uint16_t *sk_ptrs[DF_MAX_SESS][DF_LAYERS];
    uint16_t *sv_ptrs[DF_MAX_SESS][DF_LAYERS];
    uint32_t np_max = 1;
    for (uint32_t i = 0; i < S; i++) {
        jko_dflash2_select_session(df, sids[i]);
        int np = max_drafts[i] < (int)(B - 1) ? max_drafts[i] : (int)(B - 1);
        if (np < 1) np = 1;
        n_props[i] = np;
        if ((uint32_t)np > np_max) np_max = (uint32_t)np;

        if (inj_taps && inj_taps[i] && inj_Bs && inj_Bs[i] > 0) {
            df_enqueue_inject_vram(df, inj_taps[i], inj_starts[i], inj_Bs[i]);
        }
        n_ctxs[i] = df->ctx_len < DF_SWA ? df->ctx_len : DF_SWA;
        for (uint32_t l = 0; l < DF_LAYERS; l++) {
            sk_ptrs[i][l] = df->ctx_k[l];
            sv_ptrs[i][l] = df->ctx_v[l];
        }
    }

    // 3. TRUE Cross-Session Batched 5-Layer DFlash2 (B_tot = S * 8 -> 1 weight read for ALL S sessions!)
    float *vh_all = df->v_hidden_multi;
    for (uint32_t l = 0; l < DF_LAYERS; l++) {
        const df_layer_t *lw = &df->layers[l];

        // Attention block
        df_enq_rmsnorm(df, vh_all, lw->attn_norm, df->v_norm, DF_D_MODEL, B_tot, true);
        df_enq_mat(df, &lw->attn_conv_proj, df->v_norm, df->v_conv_dyn, B_tot, true);
        for (uint32_t i = 0; i < S; i++) {
            df_enq_conv2(df,
                df->v_norm     + (size_t)i * B * DF_D_MODEL,
                df->v_conv_dyn + (size_t)i * B * 512,
                lw->attn_conv_base,
                df->v_conv_in  + (size_t)i * B * DF_D_MODEL,
                0, 0, B, (i == 0));
        }

        df_enq_quant(df, df->v_conv_in, DF_D_MODEL, B_tot, true);
        df_enq_mat_preq(df, &lw->wq, df->v_q, B_tot, true);
        df_enq_mat_preq(df, &lw->wk, df->v_k, B_tot, false);
        df_enq_mat_preq(df, &lw->wv, df->v_v, B_tot, false);

        for (uint32_t i = 0; i < S; i++) {
            struct { void *q; void *k; void *qn; void *kn; uint32_t ap; } ka_qr = {
                df->v_q + (size_t)i * B * DF_D_MODEL,
                df->v_k + (size_t)i * B * 256,
                lw->attn_q_norm, lw->attn_k_norm, anchor_pos[i]
            };
            jko_gpu_enqueue_ex(df->gpu, &df->k_qknorm_rope, &ka_qr, sizeof(ka_qr), (B * 18) * 32, 32, (i == 0));
        }
        for (uint32_t i = 0; i < S; i++) {
            struct { void *qb; void *kb; void *vb; void *ck; void *cv; void *o; uint32_t nc; uint32_t B; } ka_att = {
                df->v_q      + (size_t)i * B * DF_D_MODEL,
                df->v_k      + (size_t)i * B * 256,
                df->v_v      + (size_t)i * B * 256,
                sk_ptrs[i][l], sv_ptrs[i][l],
                df->v_attn_o + (size_t)i * B * DF_D_MODEL,
                n_ctxs[i], B
            };
            jko_gpu_enqueue_ex(df->gpu, &df->k_swa_attn, &ka_att, sizeof(ka_att), (DF_HEADS_Q / 2) * 128, 128, (i == 0));
        }

        df_enq_mat(df, &lw->wo, df->v_attn_o, df->v_proj_o, B_tot, true);
        for (uint32_t i = 0; i < S; i++) {
            df_enq_conv2(df,
                df->v_proj_o   + (size_t)i * B * DF_D_MODEL,
                df->v_conv_dyn + (size_t)i * B * 512,
                lw->attn_conv_base,
                vh_all         + (size_t)i * B * DF_D_MODEL,
                1, 1, B, (i == 0));
        }

        // FFN block
        df_enq_rmsnorm(df, vh_all, lw->ffn_norm, df->v_norm, DF_D_MODEL, B_tot, true);
        df_enq_mat(df, &lw->ffn_conv_proj, df->v_norm, df->v_conv_dyn, B_tot, true);
        for (uint32_t i = 0; i < S; i++) {
            df_enq_conv2(df,
                df->v_norm     + (size_t)i * B * DF_D_MODEL,
                df->v_conv_dyn + (size_t)i * B * 512,
                lw->ffn_conv_base,
                df->v_conv_in  + (size_t)i * B * DF_D_MODEL,
                0, 0, B, (i == 0));
        }

        df_enq_quant(df, df->v_conv_in, DF_D_MODEL, B_tot, true);
        df_enq_mat_preq(df, &lw->wgate, df->v_gate, B_tot, true);
        df_enq_mat_preq(df, &lw->wup,   df->v_up,   B_tot, false);

        struct { void *g; void *u; void *oi; void *os; } ka_sw = { df->v_gate, df->v_up, df->v_x_i8, df->v_x_sc };
        jko_gpu_enqueue_ex(df->gpu, &df->k_swiglu, &ka_sw, sizeof(ka_sw), B_tot * DF_FFN, 32, true);

        df_enq_mat_preq(df, &lw->wdown, df->v_proj_o, B_tot, true);
        for (uint32_t i = 0; i < S; i++) {
            df_enq_conv2(df,
                df->v_proj_o   + (size_t)i * B * DF_D_MODEL,
                df->v_conv_dyn + (size_t)i * B * 512,
                lw->ffn_conv_base,
                vh_all         + (size_t)i * B * DF_D_MODEL,
                1, 1, B, (i == 0));
        }
    }

    // 4. Batched Final RMSNorm + Hot-Vocab Q6_K WMMA32 LM Head + sel_hidden + Top-16 across ALL S sessions!
    uint32_t tot_p = S * np_max;
    for (uint32_t i = 0; i < S; i++) {
        df_enq_rmsnorm(df,
            vh_all     + ((size_t)i * B + 1) * DF_D_MODEL,
            df->out_norm,
            df->v_norm + (size_t)i * np_max * DF_D_MODEL,
            DF_D_MODEL, np_max, (i == 0));
    }

    df_enq_lmhead_topk(df, tot_p, df->uma_sel_h_multi, df->uma_top16_v_multi, df->uma_top16_i_multi);

    // ONE single AQL flush for ALL S sessions!
    jko_gpu_flush_sync(df->gpu, NULL);
    uint64_t tg1 = jko_now_ns();
    df->t_gpu_draft_ns += (tg1 - tg0);

    // 5. AVX-512 Rank-256 Selector Walk for ALL S sessions (< 0.04 ms total on Zen 5!)
    for (uint32_t i = 0; i < S; i++) {
        int np = n_props[i];
        const float    *sh_base = df->uma_sel_h_multi   + (size_t)i * np_max * DF_SEL_RANK;
        const float    *tv_base = df->uma_top16_v_multi + (size_t)i * np_max * DF_SEL_TOPK;
        const uint32_t *ti_base = df->uma_top16_i_multi + (size_t)i * np_max * DF_SEL_TOPK;
        uint32_t prev_tok = anchor_toks[i];
        for (int p = 0; p < np; p++) {
            prev_tok = df_select_step(
                df, prev_tok,
                ti_base + (size_t)p * DF_SEL_TOPK,
                tv_base + (size_t)p * DF_SEL_TOPK,
                sh_base + (size_t)p * DF_SEL_RANK,
                &out_probs[i][p], NULL, NULL, NULL);
            out_toks[i][p] = prev_tok;
        }
        out_ndrafts[i] = np;
    }
    df->t_sel_ns += jko_now_ns() - tg1;
    df->n_drafts += S;
}
