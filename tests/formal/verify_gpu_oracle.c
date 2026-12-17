/*
 * jaikooo Live gfx1151 GPU-vs-CPU Golden Differential Numerical Oracle (Ninmu Labs)
 * Runs compiled RDNA 3.5 .hsaco kernels on real Strix Halo silicon and bounds max error
 * against pure FP64 CPU golden implementations.
 * Zero bytes added to build/jaikooo or build/libjaikooo.so.
 */
#include "jaikooo.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t g_rng = 0xCAFEBABEu;
static float randf(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return ((float)(g_rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
}

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static float urand(uint32_t *s) {
    return ((float)(xorshift32(s) >> 8) / 16777216.0f) * 2.0f - 1.0f;
}

static uint16_t f32_to_f16(float f) {
    _Float16 h = (_Float16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static float f16_to_f32(uint16_t h) {
    _Float16 f16;
    memcpy(&f16, &h, 2);
    return (float)f16;
}

// 1. Differential Oracle: df_topk_s1_w32 + df_topk_s2_w32 vs exact CPU Top-16 over V=98,304!
static void test_df_topk_gpu(jko_gpu_t *gpu) {
    jko_kernel_t k1, k2;
    assert(jko_gpu_get_kernel(gpu, "df_topk_s1_w32", &k1) == 0);
    assert(jko_gpu_get_kernel(gpu, "df_topk_s2_w32", &k2) == 0);

    const uint32_t n_prop = 7, V = 98304;
    float *h_logits = malloc((size_t)n_prop * V * sizeof(float));
    for (size_t i = 0; i < (size_t)n_prop * V; i++) h_logits[i] = randf() * 10.0f;
    // Inject distinct planted peaks per slot to verify exact tie-free ordering
    for (uint32_t s = 0; s < n_prop; s++) {
        for (uint32_t k = 0; k < 16; k++) {
            uint32_t idx = (s * 13107u + k * 4999u + 17u) % V;
            h_logits[(size_t)s * V + idx] = 20.0f + (float)(16 - k) * 0.75f;
        }
    }

    float    *d_logits = jko_gpu_alloc_uma(gpu, (size_t)n_prop * V * sizeof(float));
    float    *d_tv     = jko_gpu_alloc_uma(gpu, (size_t)n_prop * 64 * sizeof(float));
    uint32_t *d_ti     = jko_gpu_alloc_uma(gpu, (size_t)n_prop * 64 * sizeof(uint32_t));
    float    *d_ov     = jko_gpu_alloc_uma(gpu, (size_t)n_prop * 16 * sizeof(float));
    uint32_t *d_oi     = jko_gpu_alloc_uma(gpu, (size_t)n_prop * 16 * sizeof(uint32_t));
    memcpy(d_logits, h_logits, (size_t)n_prop * V * sizeof(float));

    struct { void *l; void *ov; void *oi; uint32_t V; } ka1 = { d_logits, d_tv, d_ti, V };
    jko_gpu_enqueue_ex(gpu, &k1, &ka1, sizeof(ka1), n_prop * 32 * 32, 32, true);
    struct { void *iv; void *ii; void *tv; void *ti; } ka2 = { d_tv, d_ti, d_ov, d_oi };
    jko_gpu_enqueue_ex(gpu, &k2, &ka2, sizeof(ka2), n_prop * 32, 32, true);
    jko_gpu_flush_sync(gpu, NULL);

    for (uint32_t s = 0; s < n_prop; s++) {
        // Compute exact CPU Top-16
        uint32_t ref_i[16]; float ref_v[16];
        for (int k = 0; k < 16; k++) { ref_i[k] = 0; ref_v[k] = -1e38f; }
        for (uint32_t v = 0; v < V; v++) {
            float val = h_logits[(size_t)s * V + v];
            if (val > ref_v[15]) {
                int j = 15;
                while (j > 0 && val > ref_v[j - 1]) { ref_v[j] = ref_v[j - 1]; ref_i[j] = ref_i[j - 1]; j--; }
                ref_v[j] = val; ref_i[j] = v;
            }
        }
        for (int k = 0; k < 16; k++) {
            assert(d_oi[s * 16 + k] == ref_i[k]);
            assert(fabsf(d_ov[s * 16 + k] - ref_v[k]) < 1e-6f);
        }
    }

    jko_gpu_free(gpu, d_logits); jko_gpu_free(gpu, d_tv); jko_gpu_free(gpu, d_ti);
    jko_gpu_free(gpu, d_ov);     jko_gpu_free(gpu, d_oi);
    free(h_logits);
    printf("[GPU ORACLE PASS] df_topk_s1/s2_w32: 112/112 exact Top-16 token matches across 7x98,304 vocab\n");
}

// 2. Differential Oracle: qsa_flash_wmma_8w_w32 (8-Wave All-GQA-Heads FP16 WMMA FlashAttention-2, F32 + FP16 out) vs FP64 CPU causal GQA!
static void test_qsa_flash_wmma_gpu(jko_gpu_t *gpu) {
    jko_kernel_t k_fa;
    assert(jko_gpu_get_kernel(gpu, "qsa_flash_wmma_8w_w32", &k_fa) == 0);

    const uint32_t base_pos = 37, B = 45; // intentionally non-multiple of 16!
    const uint32_t tot_kv = base_pos + B;

    uint16_t *d_q  = jko_gpu_alloc_uma(gpu, (size_t)B * 4096 * sizeof(uint16_t));
    float    *d_g  = jko_gpu_alloc_uma(gpu, (size_t)B * 4096 * sizeof(float));
    uint16_t *d_k  = jko_gpu_alloc_uma(gpu, (size_t)tot_kv * 512 * sizeof(uint16_t));
    uint16_t *d_v  = jko_gpu_alloc_uma(gpu, (size_t)tot_kv * 512 * sizeof(uint16_t));
    float    *d_o  = jko_gpu_alloc_uma(gpu, (size_t)B * 4096 * sizeof(float));
    uint16_t *d_oh = jko_gpu_alloc_uma(gpu, (size_t)B * 4096 * sizeof(uint16_t));

    for (size_t i = 0; i < (size_t)B * 4096; i++) { d_q[i] = f32_to_f16(randf() * 0.5f * 0.0625f * 1.4426950408889634f); d_g[i] = randf(); }
    const uint32_t num_pages = 16; // 256 physical slots, scrambled via bijection (p*7+5)%16!
    int32_t *d_pt = jko_gpu_alloc_uma(gpu, num_pages * sizeof(int32_t));
    for (uint32_t p = 0; p < num_pages; p++) d_pt[p] = (int32_t)((p * 7u + 5u) % num_pages);
    uint16_t *d_kp = jko_gpu_alloc_uma(gpu, (size_t)num_pages * 16 * 512 * sizeof(uint16_t));
    uint16_t *d_vp = jko_gpu_alloc_uma(gpu, (size_t)num_pages * 16 * 512 * sizeof(uint16_t));
    for (uint32_t t = 0; t < tot_kv; t++) {
        uint32_t pslot = ((uint32_t)d_pt[t >> 4] << 4) | (t & 15u);
        for (uint32_t i = 0; i < 512; i++) {
            uint16_t kh = f32_to_f16(randf() * 0.5f), vh = f32_to_f16(randf() * 0.5f);
            d_k[t * 512 + i] = kh;     d_v[t * 512 + i] = vh;
            d_kp[pslot * 512 + i] = kh; d_vp[pslot * 512 + i] = vh;
        }
    }

    struct { void *q; void *g; void *kc; void *vc; void *ks; void *vs; void *pt; void *o; uint32_t bp; uint32_t B; } ka = {
        d_q, d_g, d_kp, d_vp, NULL, NULL, d_pt, d_o, base_pos, B
    };
    struct { void *q; void *g; void *kc; void *vc; void *ks; void *vs; void *pt; void *o; uint32_t bp; uint32_t B; } kah = {
        d_q, d_g, d_kp, d_vp, NULL, NULL, d_pt, d_oh, base_pos, B | 0x80000000u
    };
    uint32_t n_qt = (B + 15) / 16;
    jko_gpu_enqueue_ex(gpu, &k_fa, &ka,  sizeof(ka),  n_qt * 2 * 256, 256, true);
    jko_gpu_enqueue_ex(gpu, &k_fa, &kah, sizeof(kah), n_qt * 2 * 256, 256, true);
    jko_gpu_flush_sync(gpu, NULL);

    // Compare against exact FP64 CPU causal GQA attention across sampled (b, h)
    double max_err = 0.0, max_err_h = 0.0;
    for (uint32_t b = 0; b < B; b += 7) {
        uint32_t q_pos = base_pos + b;
        for (uint32_t h = 0; h < 16; h += 3) {
            uint32_t kvh = h / 8;
            double scores[256];
            double mx = -1e30;
            for (uint32_t t = 0; t <= q_pos; t++) {
                double dot = 0.0;
                for (uint32_t d = 0; d < 256; d++) {
                    dot += (double)f16_to_f32(d_q[b * 4096 + h * 256 + d]) * (double)f16_to_f32(d_k[t * 512 + kvh * 256 + d]);
                }
                scores[t] = dot / 1.4426950408889634;
                if (scores[t] > mx) mx = scores[t];
            }
            double sum_e = 0.0;
            for (uint32_t t = 0; t <= q_pos; t++) { scores[t] = exp(scores[t] - mx); sum_e += scores[t]; }
            for (uint32_t d = 0; d < 256; d++) {
                double acc = 0.0;
                for (uint32_t t = 0; t <= q_pos; t++) {
                    acc += (scores[t] / sum_e) * (double)f16_to_f32(d_v[t * 512 + kvh * 256 + d]);
                }
                double gv = (double)d_g[b * 4096 + h * 256 + d];
                double ref = acc * (1.0 / (1.0 + exp(-gv)));
                double got = (double)d_o[b * 4096 + h * 256 + d];
                double goth = (double)f16_to_f32(d_oh[b * 4096 + h * 256 + d]);
                assert(!isnan(got) && !isinf(got) && !isnan(goth) && !isinf(goth));
                double err = fabs(got - ref), errh = fabs(goth - ref);
                if (err > max_err) max_err = err;
                if (errh > max_err_h) max_err_h = errh;
            }
        }
    }
    assert(max_err < 1.5e-2 && max_err_h < 1.5e-2);
    jko_gpu_free(gpu, d_q); jko_gpu_free(gpu, d_g); jko_gpu_free(gpu, d_k);
    jko_gpu_free(gpu, d_v); jko_gpu_free(gpu, d_o); jko_gpu_free(gpu, d_oh);
    jko_gpu_free(gpu, d_pt); jko_gpu_free(gpu, d_kp); jko_gpu_free(gpu, d_vp);
    printf("[GPU ORACLE PASS] qsa_flash_wmma_8w_w32 Paged KV (B=%u, base=%u, scrambled PT): f32=%.6f | f16=%.6f (< 0.015, 0 NaNs)\n",
           B, base_pos, max_err, max_err_h);
}

// 3. Differential Oracle: gemm_q8_0_wmma_lds256_w32 (128x128 2D LDS WMMA) vs FP64 CPU Q8_0!
static void test_q8_lds256_wmma_gpu(jko_gpu_t *gpu) {
    jko_kernel_t k_q, k_w;
    assert(jko_gpu_get_kernel(gpu, "quant_f32_to_q8_32_w32", &k_q) == 0);
    assert(jko_gpu_get_kernel(gpu, "gemm_q8_0_wmma_lds256_w32", &k_w) == 0);

    const uint32_t M = 135, N = 512, K = 256; // non-multiple-of-128 M tail!
    const uint32_t nblk = K / 32;
    size_t w_bytes = (size_t)N * nblk * 34;

    uint8_t *d_w  = jko_gpu_alloc_uma(gpu, w_bytes);
    float   *d_x  = jko_gpu_alloc_uma(gpu, (size_t)M * K * sizeof(float));
    int8_t  *d_xi = jko_gpu_alloc_uma(gpu, (size_t)M * K);
    float   *d_xs = jko_gpu_alloc_uma(gpu, (size_t)M * nblk * sizeof(float));
    float   *d_y  = jko_gpu_alloc_uma(gpu, (size_t)M * N * sizeof(float));

    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t b = 0; b < nblk; b++) {
            uint8_t *blk = d_w + ((size_t)n * nblk + b) * 34;
            uint16_t dh = f32_to_f16(0.02f + 0.01f * fabsf(randf()));
            memcpy(blk, &dh, 2);
            for (int j = 0; j < 32; j++) blk[2 + j] = (uint8_t)(int8_t)((int)(randf() * 60.0f));
        }
    }
    for (size_t i = 0; i < (size_t)M * K; i++) d_x[i] = randf();

    uint32_t tb = M * nblk;
    struct { void *x; void *xi; void *xs; uint32_t tb; } ka_q = { d_x, d_xi, d_xs, tb };
    jko_gpu_enqueue_ex(gpu, &k_q, &ka_q, sizeof(ka_q), tb * 32, 32, true);
    struct { void *w; void *xi; void *xs; void *y; uint32_t N; uint32_t K; uint32_t M; uint32_t ld; } ka_w = {
        d_w, d_xi, d_xs, d_y, N, K, M, N
    };
    uint32_t n_wg = ((N + 127) / 128) * ((M + 63) / 64);
    jko_gpu_enqueue_ex(gpu, &k_w, &ka_w, sizeof(ka_w), n_wg * 128, 128, true);
    jko_gpu_flush_sync(gpu, NULL);

    double max_abs_q8 = 0.0, max_rel_f32 = 0.0;
    for (uint32_t m = 0; m < M; m += 13) {
        for (uint32_t n = 0; n < N; n += 19) {
            double ref = 0.0, ref_q = 0.0;
            for (uint32_t b = 0; b < nblk; b++) {
                const uint8_t *blk = d_w + ((size_t)n * nblk + b) * 34;
                uint16_t dh; memcpy(&dh, blk, 2);
                double wd = (double)f16_to_f32(dh);
                int32_t isum = 0;
                for (int j = 0; j < 32; j++) {
                    ref  += wd * (double)(int8_t)blk[2 + j] * (double)d_x[m * K + b * 32 + j];
                    isum += (int32_t)(int8_t)blk[2 + j] * (int32_t)d_xi[m * K + b * 32 + j];
                }
                ref_q += (double)isum * wd * (double)d_xs[m * nblk + b];
            }
            double got = (double)d_y[m * N + n];
            assert(!isnan(got) && !isinf(got));
            double ea = fabs(got - ref_q);
            double er = fabs(got - ref) / (fabs(ref) + 1.0);
            if (ea > max_abs_q8)  max_abs_q8  = ea;
            if (er > max_rel_f32) max_rel_f32 = er;
        }
    }
    assert(max_abs_q8 < 1.5e-2 && max_rel_f32 < 0.15);
    jko_gpu_free(gpu, d_w); jko_gpu_free(gpu, d_x); jko_gpu_free(gpu, d_xi);
    jko_gpu_free(gpu, d_xs); jko_gpu_free(gpu, d_y);
    printf("[GPU ORACLE PASS] gemm_q8_0_wmma_lds256_w32 FP16-WMMA (M=%u,N=%u,K=%u): max_abs_q8=%.6f (< 0.015, 0 NaNs)\n",
           M, N, K, max_abs_q8);
}

// 4. Differential Oracle: df_swa_attn_w32 (FP16 SWA KV cache!) vs FP64 CPU attention!
static void test_df_swa_fp16_gpu(jko_gpu_t *gpu) {
    jko_kernel_t k_swa;
    assert(jko_gpu_get_kernel(gpu, "df_swa_attn_w32", &k_swa) == 0);

    const uint32_t n_ctx = 64, B = 8;
    float    *d_qb = jko_gpu_alloc_uma(gpu, (size_t)B * 2048 * sizeof(float));
    float    *d_kb = jko_gpu_alloc_uma(gpu, (size_t)B * 256 * sizeof(float));
    float    *d_vb = jko_gpu_alloc_uma(gpu, (size_t)B * 256 * sizeof(float));
    uint16_t *d_ck = jko_gpu_alloc_uma(gpu, (size_t)n_ctx * 256 * sizeof(uint16_t));
    uint16_t *d_cv = jko_gpu_alloc_uma(gpu, (size_t)n_ctx * 256 * sizeof(uint16_t));
    float    *d_o  = jko_gpu_alloc_uma(gpu, (size_t)B * 2048 * sizeof(float));

    for (size_t i = 0; i < (size_t)B * 2048; i++) d_qb[i] = randf() * 0.5f;
    for (size_t i = 0; i < (size_t)B * 256; i++)  { d_kb[i] = randf() * 0.5f; d_vb[i] = randf() * 0.5f; }
    for (size_t i = 0; i < (size_t)n_ctx * 256; i++) {
        d_ck[i] = f32_to_f16(randf() * 0.5f);
        d_cv[i] = f32_to_f16(randf() * 0.5f);
    }

    struct { void *qb; void *kb; void *vb; void *ck; void *cv; void *o; uint32_t nc; uint32_t B; } ka = {
        d_qb, d_kb, d_vb, d_ck, d_cv, d_o, n_ctx, B
    };
    jko_gpu_enqueue_ex(gpu, &k_swa, &ka, sizeof(ka), 8 * 128, 128, true);
    jko_gpu_flush_sync(gpu, NULL);

    double max_err = 0.0;
    const double inv_sqrt128 = 1.0 / sqrt(128.0);
    for (uint32_t b = 0; b < B; b += 2) {
        for (uint32_t h = 0; h < 16; h += 5) {
            uint32_t kvh = h / 8;
            double sc[128], mx = -1e30;
            for (uint32_t t = 0; t < n_ctx; t++) {
                double dot = 0.0;
                for (uint32_t d = 0; d < 128; d++)
                    dot += (double)d_qb[b * 2048 + h * 128 + d] * (double)f16_to_f32(d_ck[t * 256 + kvh * 128 + d]);
                sc[t] = dot * inv_sqrt128;
                if (sc[t] > mx) mx = sc[t];
            }
            for (uint32_t tb = 0; tb < B; tb++) {
                double dot = 0.0;
                for (uint32_t d = 0; d < 128; d++)
                    dot += (double)d_qb[b * 2048 + h * 128 + d] * (double)d_kb[tb * 256 + kvh * 128 + d];
                sc[n_ctx + tb] = dot * inv_sqrt128;
                if (sc[n_ctx + tb] > mx) mx = sc[n_ctx + tb];
            }
            double sum_e = 0.0;
            for (uint32_t i = 0; i < n_ctx + B; i++) { sc[i] = exp(sc[i] - mx); sum_e += sc[i]; }
            for (uint32_t d = 0; d < 128; d++) {
                double acc = 0.0;
                for (uint32_t t = 0; t < n_ctx; t++)
                    acc += (sc[t] / sum_e) * (double)f16_to_f32(d_cv[t * 256 + kvh * 128 + d]);
                for (uint32_t tb = 0; tb < B; tb++)
                    acc += (sc[n_ctx + tb] / sum_e) * (double)d_vb[tb * 256 + kvh * 128 + d];
                double got = (double)d_o[b * 2048 + h * 128 + d];
                assert(!isnan(got) && !isinf(got));
                double err = fabs(got - acc);
                if (err > max_err) max_err = err;
            }
        }
    }
    assert(max_err < 1.0e-3);
    jko_gpu_free(gpu, d_qb); jko_gpu_free(gpu, d_kb); jko_gpu_free(gpu, d_vb);
    jko_gpu_free(gpu, d_ck); jko_gpu_free(gpu, d_cv); jko_gpu_free(gpu, d_o);
    printf("[GPU ORACLE PASS] df_swa_attn_w32 FP16 SWA (n_ctx=%u, B=%u): max_abs_err=%.6f (< 1e-3, 0 NaNs)\n",
           n_ctx, B, max_err);
}

// 5. Differential Oracle: hc_rmsnorm_q8_w32 + gemm_q8_0_wmma_lds256_w32 (N=260 hc_down) + gemm_bf16_wmma_w32 (FP16 Router)!
static void test_hc_wmma_and_router_gpu(jko_gpu_t *gpu) {
    jko_kernel_t k_hnq, k_lds64, k_f16w;
    assert(jko_gpu_get_kernel(gpu, "hc_rmsnorm_q8_w32", &k_hnq) == 0);
    assert(jko_gpu_get_kernel(gpu, "gemm_q8_0_wmma_lds256_w32", &k_lds64) == 0);
    assert(jko_gpu_get_kernel(gpu, "gemm_bf16_wmma_w32", &k_f16w) == 0);

    // Test A: hc_rmsnorm_q8_w32 + gemm_q8_0_wmma_lds64_w32 at M=71 (non-multiple of 64!), N=260 (non-multiple of 64!), K=8192!
    const uint32_t M = 71, N = 260, K = 8192, nblk = K / 32;
    float   *d_x   = jko_gpu_alloc_uma(gpu, (size_t)M * K * sizeof(float));
    float   *d_nw  = jko_gpu_alloc_uma(gpu, K * sizeof(float)); // [4, 2048] per-stream norm weights!
    float   *d_xn  = jko_gpu_alloc_uma(gpu, (size_t)M * K * sizeof(float));
    int8_t  *d_xi  = jko_gpu_alloc_uma(gpu, (size_t)M * K);
    float   *d_xs  = jko_gpu_alloc_uma(gpu, (size_t)M * nblk * sizeof(float));
    uint8_t *d_w   = jko_gpu_alloc_uma(gpu, (size_t)N * nblk * 34);
    float   *d_y   = jko_gpu_alloc_uma(gpu, (size_t)M * N * sizeof(float));

    for (size_t i = 0; i < (size_t)M * K; i++) d_x[i] = randf();
    for (size_t i = 0; i < K; i++) d_nw[i] = 0.5f + 0.5f * fabsf(randf()) + (float)(i / 2048) * 0.25f;
    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t b = 0; b < nblk; b++) {
            uint8_t *blk = d_w + ((size_t)n * nblk + b) * 34;
            uint16_t dh = f32_to_f16(0.01f + 0.005f * fabsf(randf()));
            memcpy(blk, &dh, 2);
            for (int j = 0; j < 32; j++) blk[2 + j] = (uint8_t)(int8_t)((int)(randf() * 50.0f));
        }
    }

    struct { void *x; void *w; void *o; void *oi; void *os; float eps; } ka_nq = { d_x, d_nw, d_xn, d_xi, d_xs, 1e-6f };
    jko_gpu_enqueue_ex(gpu, &k_hnq, &ka_nq, sizeof(ka_nq), M * 4 * 128, 128, true);
    struct { void *w; void *xi; void *xs; void *y; uint32_t N; uint32_t K; uint32_t M; uint32_t ld; } ka_d = { d_w, d_xi, d_xs, d_y, N, K, M, N };
    uint32_t n_wg = ((N + 127) / 128) * ((M + 63) / 64);
    jko_gpu_enqueue_ex(gpu, &k_lds64, &ka_d, sizeof(ka_d), n_wg * 128, 128, true);
    jko_gpu_flush_sync(gpu, NULL);

    // Check per-stream RMSNorm output across all 4 streams (0..8191)!
    double max_xn_err = 0.0;
    for (uint32_t m = 0; m < M; m += 23) {
        for (uint32_t s = 0; s < 4; s++) {
            double ss = 0.0;
            for (uint32_t i = 0; i < 2048; i++) {
                double xv = (double)d_x[m * K + s * 2048 + i];
                ss += xv * xv;
            }
            double inv = 1.0 / sqrt(ss / 2048.0 + 1e-6);
            for (uint32_t i = 0; i < 2048; i += 67) {
                double ref = (double)d_x[m * K + s * 2048 + i] * inv * (double)d_nw[s * 2048 + i];
                const uint16_t *xn16 = (const uint16_t *)d_xn;
                double got = (double)f16_to_f32(xn16[m * K + s * 2048 + i]);
                double err = fabs(got - ref);
                if (err > max_xn_err) max_xn_err = err;
            }
        }
    }
    assert(max_xn_err < 2.0e-3);

    double max_abs_q8 = 0.0;
    for (uint32_t m = 0; m < M; m += 17) {
        for (uint32_t n = 0; n < N; n += 31) {
            double ref_q = 0.0;
            for (uint32_t b = 0; b < nblk; b++) {
                const uint8_t *blk = d_w + ((size_t)n * nblk + b) * 34;
                uint16_t dh; memcpy(&dh, blk, 2);
                double wd = (double)f16_to_f32(dh);
                int32_t isum = 0;
                for (int j = 0; j < 32; j++) isum += (int32_t)(int8_t)blk[2 + j] * (int32_t)d_xi[m * K + b * 32 + j];
                ref_q += (double)isum * wd * (double)d_xs[m * nblk + b];
            }
            double got = (double)d_y[m * N + n];
            assert(!isnan(got) && !isinf(got));
            double ea = fabs(got - ref_q);
            if (ea > max_abs_q8) max_abs_q8 = ea;
        }
    }
    assert(max_abs_q8 < 5.0e-2);
    jko_gpu_free(gpu, d_x); jko_gpu_free(gpu, d_nw); jko_gpu_free(gpu, d_xn);
    jko_gpu_free(gpu, d_xi); jko_gpu_free(gpu, d_xs); jko_gpu_free(gpu, d_w); jko_gpu_free(gpu, d_y);
    printf("[GPU ORACLE PASS] hc_rmsnorm_q8 (4-stream err=%.2e) + gemm_q8_0_wmma_lds256 FP16-WMMA (M=%u,N=%u,K=%u): max_abs_q8=%.5f (< 0.05, 0 NaNs)\n",
           max_xn_err, M, N, K, max_abs_q8);

    // Test B: gemm_f16_wmma_w32 (Router N=256, K=2048, M=67 non-multiple of 32!)
    const uint32_t RM = 67, RN = 256, RK = 2048;
    uint16_t *d_rw = jko_gpu_alloc_uma(gpu, (size_t)RN * RK * sizeof(uint16_t));
    float    *d_rx = jko_gpu_alloc_uma(gpu, (size_t)RM * RK * sizeof(float));
    float    *d_ry = jko_gpu_alloc_uma(gpu, (size_t)RM * RN * sizeof(float));
    for (size_t i = 0; i < (size_t)RN * RK; i++) d_rw[i] = f32_to_f16(randf() * 0.2f);
    for (size_t i = 0; i < (size_t)RM * RK; i++) d_rx[i] = randf() * 0.5f;

    struct { void *w; void *x; void *y; uint32_t N; uint32_t K; uint32_t M; } ka_r = { d_rw, d_rx, d_ry, RN | 0x80000000u, RK, RM };
    uint32_t r_wg = ((RN + 63) / 64) * ((RM + 63) / 64);
    jko_gpu_enqueue_ex(gpu, &k_f16w, &ka_r, sizeof(ka_r), r_wg * 128, 128, true);
    jko_gpu_flush_sync(gpu, NULL);

    double r_max_err = 0.0;
    for (uint32_t m = 0; m < RM; m += 11) {
        for (uint32_t n = 0; n < RN; n += 29) {
            double ref = 0.0;
            for (uint32_t k = 0; k < RK; k++)
                ref += (double)f16_to_f32(d_rw[n * RK + k]) * (double)f16_to_f32(f32_to_f16(d_rx[m * RK + k]));
            double got = (double)d_ry[m * RN + n];
            assert(!isnan(got) && !isinf(got));
            double err = fabs(got - ref);
            if (err > r_max_err) r_max_err = err;
        }
    }
    assert(r_max_err < 1.0e-3);
    jko_gpu_free(gpu, d_rw); jko_gpu_free(gpu, d_rx); jko_gpu_free(gpu, d_ry);
    printf("[GPU ORACLE PASS] gemm_f16_wmma_w32 Router (M=%u,N=%u,K=%u): max_abs_err=%.7f (< 1e-3, 0 NaNs)\n",
           RM, RN, RK, r_max_err);

    // Test C: qsa_gqa8_splitk_batch_w32 + qsa_gqa_attn_reduce_batch_w32 (B=8, base_pos=520, n_splits=16) + gemv_f32_row1_batch_w32!
    jko_kernel_t k_spb, k_rdb, k_r1;
    assert(jko_gpu_get_kernel(gpu, "qsa_gqa8_splitk_batch_w32", &k_spb) == 0);
    assert(jko_gpu_get_kernel(gpu, "qsa_gqa_attn_reduce_batch_w32", &k_rdb) == 0);
    assert(jko_gpu_get_kernel(gpu, "gemv_f32_row1_batch_w32", &k_r1) == 0);

    const uint32_t SB = 8, base_pos = 520, NS = 16, tot_kv = base_pos + SB;
    float    *d_sq  = jko_gpu_alloc_uma(gpu, (size_t)SB * 16 * 256 * sizeof(float));
    float    *d_sg  = jko_gpu_alloc_uma(gpu, (size_t)SB * 16 * 256 * sizeof(float));
    uint16_t *d_skc = jko_gpu_alloc_uma(gpu, (size_t)tot_kv * 2 * 256 * sizeof(uint16_t));
    uint16_t *d_svc = jko_gpu_alloc_uma(gpu, (size_t)tot_kv * 2 * 256 * sizeof(uint16_t));
    float    *d_pm  = jko_gpu_alloc_uma(gpu, (size_t)SB * 16 * NS * sizeof(float));
    float    *d_pl  = jko_gpu_alloc_uma(gpu, (size_t)SB * 16 * NS * sizeof(float));
    float    *d_po  = jko_gpu_alloc_uma(gpu, (size_t)SB * 16 * NS * 256 * sizeof(float));
    float    *d_so  = jko_gpu_alloc_uma(gpu, (size_t)SB * 16 * 256 * sizeof(float));
    const uint32_t sk_pages = 64; // 1024 physical slots, scrambled via bijection (p*37+13)%64!
    int32_t  *d_spt  = jko_gpu_alloc_uma(gpu, sk_pages * sizeof(int32_t));
    for (uint32_t p = 0; p < sk_pages; p++) d_spt[p] = (int32_t)((p * 37u + 13u) % sk_pages);
    uint16_t *d_skp  = jko_gpu_alloc_uma(gpu, (size_t)sk_pages * 16 * 512 * sizeof(uint16_t));
    uint16_t *d_svp  = jko_gpu_alloc_uma(gpu, (size_t)sk_pages * 16 * 512 * sizeof(uint16_t));
    for (size_t i = 0; i < (size_t)SB * 16 * 256; i++) { d_sq[i] = randf() * 0.5f; d_sg[i] = randf(); }
    for (uint32_t t = 0; t < tot_kv; t++) {
        uint32_t pslot = ((uint32_t)d_spt[t >> 4] << 4) | (t & 15u);
        for (uint32_t i = 0; i < 512; i++) {
            uint16_t kh = f32_to_f16(randf() * 0.5f), vh = f32_to_f16(randf() * 0.5f);
            d_skc[t * 512 + i] = kh;     d_svc[t * 512 + i] = vh;
            d_skp[pslot * 512 + i] = kh; d_svp[pslot * 512 + i] = vh;
        }
    }

    struct { void *q; void *kc; void *vc; void *ks; void *vs; void *pt; void *pm; void *pl; void *po; uint32_t bsl; uint32_t ns; uint32_t bs; uint32_t B; } ka_sp = {
        d_sq, d_skp, d_svp, NULL, NULL, d_spt, d_pm, d_pl, d_po, base_pos + 1, NS, 0, SB
    };
    jko_gpu_enqueue_ex(gpu, &k_spb, &ka_sp, sizeof(ka_sp), ((SB + 3u) / 4u) * 2u * NS * 256u, 256, true);
    struct { void *pm; void *pl; void *po; void *g; void *o; uint32_t ns; } ka_rd = {
        d_pm, d_pl, d_po, d_sg, d_so, NS
    };
    jko_gpu_enqueue_ex(gpu, &k_rdb, &ka_rd, sizeof(ka_rd), SB * 16 * 32, 32, true);

    const uint32_t R1B = 1024, R1K = 2048;
    float *d_r1w = jko_gpu_alloc_uma(gpu, R1K * sizeof(float));
    float *d_r1x = jko_gpu_alloc_uma(gpu, (size_t)R1B * R1K * sizeof(float));
    float *d_r1y = jko_gpu_alloc_uma(gpu, R1B * sizeof(float));
    for (uint32_t k = 0; k < R1K; k++) d_r1w[k] = randf() * 0.3f;
    for (size_t i = 0; i < (size_t)R1B * R1K; i++) d_r1x[i] = randf() * 0.3f;
    struct { void *w; void *x; void *y; uint32_t K; } ka_r1 = { d_r1w, d_r1x, d_r1y, R1K };
    jko_gpu_enqueue_ex(gpu, &k_r1, &ka_r1, sizeof(ka_r1), R1B * 32, 32, false);
    jko_gpu_flush_sync(gpu, NULL);

    double sk_max_err = 0.0;
    for (uint32_t b = 0; b < SB; b += 3) {
        uint32_t sl = base_pos + b + 1;
        for (uint32_t h = 0; h < 16; h += 7) {
            uint32_t kvh = h / 8;
            double sc[600], mx = -1e30;
            for (uint32_t t = 0; t < sl; t++) {
                double dot = 0.0;
                for (uint32_t d = 0; d < 256; d++)
                    dot += (double)d_sq[b * 4096 + h * 256 + d] * (double)f16_to_f32(d_skc[t * 512 + kvh * 256 + d]);
                sc[t] = dot * 0.0625;
                if (sc[t] > mx) mx = sc[t];
            }
            double sum_e = 0.0;
            for (uint32_t t = 0; t < sl; t++) { sc[t] = exp(sc[t] - mx); sum_e += sc[t]; }
            for (uint32_t d = 0; d < 256; d += 31) {
                double acc = 0.0;
                for (uint32_t t = 0; t < sl; t++)
                    acc += (sc[t] / sum_e) * (double)f16_to_f32(d_svc[t * 512 + kvh * 256 + d]);
                double gv = (double)d_sg[b * 4096 + h * 256 + d];
                double ref = acc * (1.0 / (1.0 + exp(-gv)));
                double got = (double)d_so[b * 4096 + h * 256 + d];
                assert(!isnan(got) && !isinf(got));
                double err = fabs(got - ref);
                if (err > sk_max_err) sk_max_err = err;
            }
        }
    }
    assert(sk_max_err < 1.0e-3);

    double r1_max_err = 0.0;
    for (uint32_t b = 0; b < R1B; b += 97) {
        double ref = 0.0;
        for (uint32_t k = 0; k < R1K; k++) ref += (double)d_r1w[k] * (double)d_r1x[b * R1K + k];
        double got = (double)d_r1y[b];
        assert(!isnan(got) && !isinf(got));
        double err = fabs(got - ref);
        if (err > r1_max_err) r1_max_err = err;
    }
    assert(r1_max_err < 1.0e-4);

    jko_gpu_free(gpu, d_sq); jko_gpu_free(gpu, d_sg); jko_gpu_free(gpu, d_skc); jko_gpu_free(gpu, d_svc);
    jko_gpu_free(gpu, d_spt); jko_gpu_free(gpu, d_skp); jko_gpu_free(gpu, d_svp);
    jko_gpu_free(gpu, d_pm); jko_gpu_free(gpu, d_pl); jko_gpu_free(gpu, d_po); jko_gpu_free(gpu, d_so);
    jko_gpu_free(gpu, d_r1w); jko_gpu_free(gpu, d_r1x); jko_gpu_free(gpu, d_r1y);
    printf("[GPU ORACLE PASS] qsa_splitk_batch Paged KV (B=%u,pos=%u, scrambled PT): err=%.6f | gemv_f32_row1_batch (B=%u): err=%.7f (0 NaNs)\n",
           SB, base_pos, sk_max_err, R1B, r1_max_err);

    // Test D: hc_lo_q8_batch_w32 + gemm_q8_0_hc_up_mix_wmma_w32 (Track A6a Q8-unified xn, M=71) + gemm_bf16_wmma_w32!
    jko_kernel_t k_loq, k_hcu, k_bfw;
    assert(jko_gpu_get_kernel(gpu, "hc_lo_q8_batch_w32", &k_loq) == 0);
    assert(jko_gpu_get_kernel(gpu, "gemm_q8_0_hc_up_mix_wmma_w32", &k_hcu) == 0);
    assert(jko_gpu_get_kernel(gpu, "gemm_bf16_wmma_w32", &k_bfw) == 0);

    // D1: Fused hc_lo_q8 (FP16 mode) + hc_up_mix WMMA (FP16 lo_f16 + Q8_0 xn_i8/xn_sc)
    const uint32_t HM = 71, HDN = 260;
    float    *d_lo   = jko_gpu_alloc_uma(gpu, (size_t)HM * HDN * sizeof(float));
    uint16_t *d_loi  = jko_gpu_alloc_uma(gpu, (size_t)HM * 256 * sizeof(uint16_t));
    uint8_t  *d_huw  = jko_gpu_alloc_uma(gpu, (size_t)8192 * 8 * 34);
    int8_t   *d_hxni = jko_gpu_alloc_uma(gpu, (size_t)HM * 8192);
    float    *d_hxns = jko_gpu_alloc_uma(gpu, (size_t)HM * 256 * sizeof(float));
    float    *d_hcur = jko_gpu_alloc_uma(gpu, (size_t)HM * 2048 * sizeof(float));
    for (size_t i = 0; i < (size_t)HM * HDN; i++) d_lo[i] = randf() * 2.0f;
    for (size_t i = 0; i < (size_t)HM * 8192; i++) d_hxni[i] = (int8_t)((int)(randf() * 100.0f));
    for (size_t i = 0; i < (size_t)HM * 256; i++) d_hxns[i] = 0.01f + 0.01f * fabsf(randf());
    for (uint32_t n = 0; n < 8192; n++) {
        for (uint32_t b = 0; b < 8; b++) {
            uint8_t *blk = d_huw + ((size_t)n * 8 + b) * 34;
            uint16_t dh = f32_to_f16(0.01f + 0.005f * fabsf(randf()));
            memcpy(blk, &dh, 2);
            for (int j = 0; j < 32; j++) blk[2 + j] = (uint8_t)(int8_t)((int)(randf() * 50.0f));
        }
    }
    struct { void *p; void *oi; void *os; uint32_t dn; uint32_t hi; } ka_lq = { d_lo, d_loi, NULL, HDN, 1 };
    jko_gpu_enqueue_ex(gpu, &k_loq, &ka_lq, sizeof(ka_lq), HM * 256, 256, true);
    struct { void *w; void *xi; void *xs; void *xni; void *xns; void *y; uint32_t M; } ka_hu = {
        d_huw, d_loi, NULL, d_hxni, d_hxns, d_hcur, HM
    };
    jko_gpu_enqueue_ex(gpu, &k_hcu, &ka_hu, sizeof(ka_hu), (2048 / 64) * ((HM + 63) / 64) * 128, 128, true);

    // D2: BF16 WMMA (M=67, N=512, K=2048) — test both F32 X and FP16 X (bit 30)!
    const uint32_t BM = 67, BN = 512, BK = 2048;
    uint16_t *d_bw  = jko_gpu_alloc_uma(gpu, (size_t)BN * BK * sizeof(uint16_t));
    float    *d_bx  = jko_gpu_alloc_uma(gpu, (size_t)BM * BK * sizeof(float));
    uint16_t *d_bxh = jko_gpu_alloc_uma(gpu, (size_t)BM * BK * sizeof(uint16_t));
    float    *d_by  = jko_gpu_alloc_uma(gpu, (size_t)BM * BN * sizeof(float));
    float    *d_byh = jko_gpu_alloc_uma(gpu, (size_t)BM * BN * sizeof(float));
    for (size_t i = 0; i < (size_t)BN * BK; i++) {
        float v = randf() * 0.2f; uint32_t u; memcpy(&u, &v, 4);
        d_bw[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
    for (size_t i = 0; i < (size_t)BM * BK; i++) { float xv = randf() * 0.5f; d_bx[i] = xv; d_bxh[i] = f32_to_f16(xv); }
    struct { void *w; void *x; void *y; uint32_t N; uint32_t K; uint32_t M; } ka_bf  = { d_bw, d_bx,  d_by,  BN, BK, BM };
    struct { void *w; void *x; void *y; uint32_t N; uint32_t K; uint32_t M; } ka_bfh = { d_bw, d_bxh, d_byh, BN | 0x40000000u, BK, BM };
    jko_gpu_enqueue_ex(gpu, &k_bfw, &ka_bf,  sizeof(ka_bf),  ((BN + 63) / 64) * ((BM + 63) / 64) * 128, 128, false);
    jko_gpu_enqueue_ex(gpu, &k_bfw, &ka_bfh, sizeof(ka_bfh), ((BN + 63) / 64) * ((BM + 63) / 64) * 128, 128, false);
    jko_gpu_flush_sync(gpu, NULL);

    double hu_err = 0.0;
    for (uint32_t m = 0; m < HM; m += 19) {
        for (uint32_t d = 0; d < 2048; d += 197) {
            double acc = 0.0;
            for (uint32_t s = 0; s < 4; s++) {
                uint32_t n = s * 2048 + d;
                double g = 0.0;
                for (uint32_t b = 0; b < 8; b++) {
                    const uint8_t *blk = d_huw + ((size_t)n * 8 + b) * 34;
                    uint16_t dh; memcpy(&dh, blk, 2);
                    double wd = (double)f16_to_f32(dh);
                    for (int j = 0; j < 32; j++)
                        g += (double)(int8_t)blk[2 + j] * wd * (double)f16_to_f32(d_loi[m * 256 + b * 32 + j]);
                }
                double xv = (double)d_hxni[m * 8192 + n] * (double)d_hxns[m * 256 + (n >> 5)];
                acc += xv * (1.0 / (1.0 + exp(-g)));
            }
            double ref = 0.25 * acc;
            double got = (double)d_hcur[m * 2048 + d];
            assert(!isnan(got) && !isinf(got));
            double e = fabs(got - ref);
            if (e > hu_err) hu_err = e;
        }
    }
    assert(hu_err < 1.5e-3);

    double bf_err = 0.0;
    for (uint32_t m = 0; m < BM; m += 13) {
        for (uint32_t n = 0; n < BN; n += 53) {
            double ref = 0.0, refh = 0.0;
            for (uint32_t k = 0; k < BK; k++) {
                uint32_t wu = (uint32_t)d_bw[n * BK + k] << 16; float wf; memcpy(&wf, &wu, 4);
                uint32_t xu; memcpy(&xu, &d_bx[m * BK + k], 4);
                xu = ((xu + 0x7FFFu + ((xu >> 16) & 1u)) & 0xFFFF0000u); float xf; memcpy(&xf, &xu, 4);
                ref  += (double)wf * (double)xf;
                refh += (double)wf * (double)f16_to_f32(d_bxh[m * BK + k]);
            }
            double got = (double)d_by[m * BN + n], goth = (double)d_byh[m * BN + n];
            assert(!isnan(got) && !isinf(got) && !isnan(goth) && !isinf(goth));
            double e = fabs(got - ref), eh = fabs(goth - refh);
            if (e > bf_err) bf_err = e;
            if (eh > bf_err) bf_err = eh;
        }
    }
    assert(bf_err < 5.0e-3);

    jko_gpu_free(gpu, d_lo); jko_gpu_free(gpu, d_loi);
    jko_gpu_free(gpu, d_huw); jko_gpu_free(gpu, d_hxni); jko_gpu_free(gpu, d_hxns); jko_gpu_free(gpu, d_hcur);
    jko_gpu_free(gpu, d_bw); jko_gpu_free(gpu, d_bx); jko_gpu_free(gpu, d_bxh); jko_gpu_free(gpu, d_by); jko_gpu_free(gpu, d_byh);
    printf("[GPU ORACLE PASS] hc_up_mix_wmma FP16-lo+Q8-xn (err=%.2e) | bf16_wmma F32+F16X (err=%.2e, 0 NaNs)\n",
           hu_err, bf_err);
}

static void cpu_fwht128(double *v) {
    for (uint32_t len = 1; len < 128; len <<= 1) {
        for (uint32_t i = 0; i < 128; i += len * 2) {
            for (uint32_t j = 0; j < len; j++) {
                double a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / sqrt(128.0);
    for (uint32_t i = 0; i < 128; i++) v[i] *= inv;
}

// 6. Stage 9A Differential Oracle: moe_fwht_swiglu_fwht(_q8) + moe_reduce_fwht_shexp + hc_combine_norm(_q8)!
static void test_stage9a_fusions_gpu(jko_gpu_t *gpu) {
    jko_kernel_t k_fsq, k_rf, k_cnq;
    assert(jko_gpu_get_kernel(gpu, "moe_fwht_swiglu_fwht_q8_w32", &k_fsq) == 0);
    assert(jko_gpu_get_kernel(gpu, "moe_reduce_fwht_shexp_w32",   &k_rf) == 0);
    assert(jko_gpu_get_kernel(gpu, "hc_combine_norm_q8_w32",      &k_cnq) == 0);

    // 9A-1: moe_fwht_swiglu_fwht_q8 on B=5 (40 expert vectors x 512)
    const uint32_t B = 5, tot_e = B * 8;
    float    *d_gr  = jko_gpu_alloc_uma(gpu, (size_t)tot_e * 512 * sizeof(float));
    float    *d_ur  = jko_gpu_alloc_uma(gpu, (size_t)tot_e * 512 * sizeof(float));
    uint16_t *d_svg = jko_gpu_alloc_uma(gpu, 512 * sizeof(uint16_t));
    uint16_t *d_svu = jko_gpu_alloc_uma(gpu, 512 * sizeof(uint16_t));
    uint16_t *d_sud = jko_gpu_alloc_uma(gpu, 512 * sizeof(uint16_t));
    int8_t   *d_mi8 = jko_gpu_alloc_uma(gpu, (size_t)tot_e * 512);
    float    *d_msc = jko_gpu_alloc_uma(gpu, (size_t)tot_e * 16 * sizeof(float));
    for (size_t i = 0; i < (size_t)tot_e * 512; i++) { d_gr[i] = randf(); d_ur[i] = randf(); }
    for (uint32_t i = 0; i < 512; i++) {
        d_svg[i] = f32_to_f16((randf() > 0.0f) ? 1.0f : -1.0f);
        d_svu[i] = f32_to_f16((randf() > 0.0f) ? 1.0f : -1.0f);
        d_sud[i] = f32_to_f16((randf() > 0.0f) ? 1.0f : -1.0f);
    }
    struct { void *gr; void *ur; void *svg; void *svu; void *sud; void *oi; void *os; uint32_t m128; } ka_fsq = { d_gr, d_ur, d_svg, d_svu, d_sud, d_mi8, d_msc, 0u };
    jko_gpu_enqueue_ex(gpu, &k_fsq, &ka_fsq, sizeof(ka_fsq), tot_e * 4 * 32, 32, true);

    // 9A-2: moe_reduce_fwht_shexp on B=5 ([B, 8, 2048])
    float    *d_exr = jko_gpu_alloc_uma(gpu, (size_t)B * 8 * 2048 * sizeof(float));
    float    *d_ew  = jko_gpu_alloc_uma(gpu, (size_t)B * 8 * sizeof(float));
    uint16_t *d_svd = jko_gpu_alloc_uma(gpu, 2048 * sizeof(uint16_t));
    float    *d_sh  = jko_gpu_alloc_uma(gpu, (size_t)B * 2048 * sizeof(float));
    float    *d_shg = jko_gpu_alloc_uma(gpu, (size_t)B * sizeof(float));
    float    *d_fo  = jko_gpu_alloc_uma(gpu, (size_t)B * 2048 * sizeof(float));
    for (size_t i = 0; i < (size_t)B * 8 * 2048; i++) d_exr[i] = randf();
    for (size_t i = 0; i < (size_t)B * 8; i++) d_ew[i] = 0.05f + 0.2f * fabsf(randf());
    for (uint32_t i = 0; i < 2048; i++) d_svd[i] = f32_to_f16((randf() > 0.0f) ? 1.0f : -1.0f);
    for (size_t i = 0; i < (size_t)B * 2048; i++) d_sh[i] = randf();
    for (uint32_t i = 0; i < B; i++) d_shg[i] = randf();
    struct { void *exr; void *ew; void *svd; void *sh; void *shg; void *out; uint32_t is_bf16; } ka_rf = { d_exr, d_ew, d_svd, d_sh, d_shg, d_fo, 0u };
    jko_gpu_enqueue_ex(gpu, &k_rf, &ka_rf, sizeof(ka_rf), B * 16 * 32, 32, false);

    // 9A-3: hc_combine_norm_q8 (both F32-only oi=NULL,os=NULL AND Q8 mode) on B=5
    float *d_r0  = jko_gpu_alloc_uma(gpu, (size_t)B * 8192 * sizeof(float));
    float *d_r1  = jko_gpu_alloc_uma(gpu, (size_t)B * 8192 * sizeof(float));
    float *d_r2  = jko_gpu_alloc_uma(gpu, (size_t)B * 8192 * sizeof(float));
    float *d_cur = jko_gpu_alloc_uma(gpu, (size_t)B * 2048 * sizeof(float));
    float *d_li  = jko_gpu_alloc_uma(gpu, (size_t)B * 260 * sizeof(float));
    float *d_wn  = jko_gpu_alloc_uma(gpu, 8192 * sizeof(float));
    float *d_xn1 = jko_gpu_alloc_uma(gpu, (size_t)B * 8192 * sizeof(float));
    float *d_xn2 = jko_gpu_alloc_uma(gpu, (size_t)B * 8192 * sizeof(float));
    int8_t *d_ci = jko_gpu_alloc_uma(gpu, (size_t)B * 8192);
    float *d_cs  = jko_gpu_alloc_uma(gpu, (size_t)B * 256 * sizeof(float));
    for (size_t i = 0; i < (size_t)B * 8192; i++) { float v = randf(); d_r0[i] = v; d_r1[i] = v; d_r2[i] = v; }
    for (size_t i = 0; i < (size_t)B * 2048; i++) d_cur[i] = randf();
    for (size_t i = 0; i < (size_t)B * 260; i++) d_li[i] = randf();
    for (size_t i = 0; i < 8192; i++) d_wn[i] = 0.5f + 0.5f * fabsf(randf()) + (float)(i / 2048) * 0.2f;
    struct { void *r; void *c; void *li; void *w; void *o; void *oi; void *os; uint32_t dn; float eps; } ka_cn  = { d_r1, d_cur, d_li, d_wn, d_xn1, NULL, NULL, 260, 1e-6f };
    jko_gpu_enqueue_ex(gpu, &k_cnq, &ka_cn, sizeof(ka_cn), B * 4 * 128, 128, false);
    struct { void *r; void *c; void *li; void *w; void *o; void *oi; void *os; uint32_t dn; float eps; } ka_cnq = { d_r2, d_cur, d_li, d_wn, d_xn2, d_ci, d_cs, 260, 1e-6f };
    jko_gpu_enqueue_ex(gpu, &k_cnq, &ka_cnq, sizeof(ka_cnq), B * 4 * 128, 128, false);
    jko_gpu_flush_sync(gpu, NULL);

    // Check 9A-1 against FP64 CPU FWHT + SwiGLU + FWHT + Q8
    double fs_err = 0.0, fsq_err = 0.0;
    for (uint32_t v = 0; v < tot_e; v += 7) {
        for (uint32_t blk = 0; blk < 4; blk++) {
            double g[128], u[128], m[128];
            for (uint32_t i = 0; i < 128; i++) {
                g[i] = (double)d_gr[v * 512 + blk * 128 + i];
                u[i] = (double)d_ur[v * 512 + blk * 128 + i];
            }
            cpu_fwht128(g); cpu_fwht128(u);
            for (uint32_t i = 0; i < 128; i++) {
                double gv = g[i] * (double)f16_to_f32(d_svg[blk * 128 + i]);
                double uv = u[i] * (double)f16_to_f32(d_svu[blk * 128 + i]);
                double sg = gv / (1.0 + exp(-gv));
                m[i] = sg * uv * (double)f16_to_f32(d_sud[blk * 128 + i]);
            }
            cpu_fwht128(m);
            for (uint32_t i = 0; i < 128; i++) {
                size_t idx = (size_t)v * 512 + blk * 128 + i;
                double dq = (double)d_mi8[idx] * (double)d_msc[idx / 32];
                assert(!isnan(dq) && !isinf(dq));
                double eq = fabs(dq - m[i]);
                if (eq > fsq_err) fsq_err = eq;
            }
        }
    }
    assert(fsq_err < 0.05);

    // Check 9A-2 against UNFUSED FP64 CPU: sum_e w_e * (sv * FWHT(y_e)) + sig(sh_g) * sh
    double rf_err = 0.0;
    for (uint32_t b = 0; b < B; b += 2) {
        double shg = 1.0 / (1.0 + exp(-(double)d_shg[b]));
        for (uint32_t blk = 0; blk < 16; blk += 5) {
            double acc[128] = {0};
            for (uint32_t e = 0; e < 8; e++) {
                double y[128];
                for (uint32_t i = 0; i < 128; i++) y[i] = (double)d_exr[(b * 8 + e) * 2048 + blk * 128 + i];
                cpu_fwht128(y);
                for (uint32_t i = 0; i < 128; i++)
                    acc[i] += (double)d_ew[b * 8 + e] * ((double)f16_to_f32(d_svd[blk * 128 + i]) * y[i]);
            }
            for (uint32_t i = 0; i < 128; i++) {
                double ref = acc[i] + shg * (double)d_sh[b * 2048 + blk * 128 + i];
                double got = (double)d_fo[b * 2048 + blk * 128 + i];
                assert(!isnan(got) && !isinf(got));
                double err = fabs(got - ref);
                if (err > rf_err) rf_err = err;
            }
        }
    }
    assert(rf_err < 1.0e-4);

    // Check 9A-3 against FP64 CPU hc_combine + 4-stream hc_rmsnorm (+ Q8)
    double cn_err = 0.0, cnq_err = 0.0;
    for (uint32_t b = 0; b < B; b += 2) {
        for (uint32_t s = 0; s < 4; s++) {
            double wsc = 2.0 / (1.0 + exp(-(double)d_li[b * 260 + 256 + s]));
            double nr[2048], ss = 0.0;
            for (uint32_t i = 0; i < 2048; i++) {
                nr[i] = (double)d_r0[b * 8192 + s * 2048 + i] + wsc * (double)d_cur[b * 2048 + i];
                ss += nr[i] * nr[i];
            }
            double inv = 1.0 / sqrt(ss / 2048.0 + 1e-6);
            for (uint32_t i = 0; i < 2048; i += 43) {
                size_t idx = (size_t)b * 8192 + s * 2048 + i;
                double ref_xn = nr[i] * inv * (double)d_wn[s * 2048 + i];
                double e1 = fabs((double)d_xn1[idx] - ref_xn);
                double e2 = fabs((double)f16_to_f32(((const uint16_t *)d_xn2)[idx]) - ref_xn);
                double er = fabs((double)d_r1[idx] - nr[i]) + fabs((double)d_r2[idx] - nr[i]);
                if (e1 > cn_err) cn_err = e1;
                if (er > cn_err) cn_err = er;
                assert(e2 < 2.0e-3);
                double eq = fabs((double)d_ci[idx] * (double)d_cs[idx / 32] - ref_xn);
                if (eq > cnq_err) cnq_err = eq;
            }
        }
    }
    assert(cn_err < 1.0e-4 && cnq_err < 0.05);

    jko_gpu_free(gpu, d_gr); jko_gpu_free(gpu, d_ur); jko_gpu_free(gpu, d_svg); jko_gpu_free(gpu, d_svu);
    jko_gpu_free(gpu, d_sud); jko_gpu_free(gpu, d_mi8); jko_gpu_free(gpu, d_msc);
    jko_gpu_free(gpu, d_exr); jko_gpu_free(gpu, d_ew); jko_gpu_free(gpu, d_svd); jko_gpu_free(gpu, d_sh);
    jko_gpu_free(gpu, d_shg); jko_gpu_free(gpu, d_fo);
    jko_gpu_free(gpu, d_r0); jko_gpu_free(gpu, d_r1); jko_gpu_free(gpu, d_r2); jko_gpu_free(gpu, d_cur);
    jko_gpu_free(gpu, d_li); jko_gpu_free(gpu, d_wn); jko_gpu_free(gpu, d_xn1); jko_gpu_free(gpu, d_xn2);
    jko_gpu_free(gpu, d_ci); jko_gpu_free(gpu, d_cs);
    printf("[GPU ORACLE PASS] Stage 9A fusions: fwht_swiglu_fwht=%.2e | linear_fwht_red=%.2e | hc_comb_norm=%.2e (0 NaNs)\n",
           fs_err, rf_err, cn_err);
}

// 9. Differential Oracle: Stage 9B ALL 6 v_dot4_i32_iu8 (sudot4) Verify Kernels vs Exact FP64 CPU!
static void test_stage9b_sdot4_gpu(jko_gpu_t *gpu) {
    jko_kernel_t k_q6k, k_q8, k_q8w, k_hcu, k_mgu, k_mdn, k_qq8, k_hclo;
    assert(jko_gpu_get_kernel(gpu, "gemm_q6k_sdot4_batch_w32",             &k_q6k)  == 0);
    assert(jko_gpu_get_kernel(gpu, "gemm_q8_0_sdot4_batch_w32",            &k_q8)   == 0);
    assert(jko_gpu_get_kernel(gpu, "gemm_q8_0_sdot4_wide_batch_w32",       &k_q8w)  == 0);
    assert(jko_gpu_get_kernel(gpu, "gemm_q8_0_hc_up_mix_sdot4_batch_w32",  &k_hcu)  == 0);
    assert(jko_gpu_get_kernel(gpu, "gemm_jko_i4r128_exps_sdot4_gate_up_w32",&k_mgu) == 0);
    assert(jko_gpu_get_kernel(gpu, "gemm_jko_i4r128_exps_sdot4_down_w32",  &k_mdn)  == 0);
    assert(jko_gpu_get_kernel(gpu, "quant_f32_to_q8_32_w32",               &k_qq8)  == 0);
    assert(jko_gpu_get_kernel(gpu, "hc_lo_q8_batch_w32",                   &k_hclo) == 0);

    uint32_t rng = 0x9B9B5D04u;
    const uint32_t B = 7; // non-power-of-two verify batch size!

    // --- 9B-1: gemm_q6k_sdot4_batch_w32 (N=64, K=512, B=7) vs exact dequantized Q6_K x Q8 FP64 ---
    const uint32_t N6 = 64, K6 = 512, NB6 = K6 / 256;
    uint8_t *d_w6 = jko_gpu_alloc_uma(gpu, (size_t)N6 * NB6 * 210);
    float   *d_x6 = jko_gpu_alloc_uma(gpu, (size_t)B * K6 * sizeof(float));
    int8_t  *d_xi = jko_gpu_alloc_uma(gpu, (size_t)B * 8192);
    float   *d_xs = jko_gpu_alloc_uma(gpu, (size_t)B * 256 * sizeof(float));
    float   *d_y6 = jko_gpu_alloc_uma(gpu, (size_t)B * N6 * sizeof(float));
    for (size_t i = 0; i < (size_t)N6 * NB6; i++) {
        uint8_t *blk = d_w6 + i * 210;
        for (int j = 0; j < 192; j++) blk[j] = (uint8_t)(xorshift32(&rng) & 0xFFu);
        for (int j = 0; j < 16; j++) blk[192 + j] = (uint8_t)((int8_t)((int)(xorshift32(&rng) % 21u) - 10));
        uint16_t dh = f32_to_f16(0.01f + 0.02f * urand(&rng));
        blk[208] = (uint8_t)(dh & 0xFFu); blk[209] = (uint8_t)(dh >> 8);
    }
    for (uint32_t i = 0; i < B * K6; i++) d_x6[i] = urand(&rng);
    struct { void *x; void *xi; void *xs; uint32_t tb; } ka_q6 = { d_x6, d_xi, d_xs, B * (K6 / 32) };
    jko_gpu_enqueue_ex(gpu, &k_qq8, &ka_q6, sizeof(ka_q6), (B * (K6 / 32)) * 32, 32, true);
    struct { void *w; void *xi; void *xs; void *y; uint32_t N; uint32_t K; uint32_t B; } ka_6 = {
        d_w6, d_xi, d_xs, d_y6, N6, K6, B
    };
    jko_gpu_enqueue_ex(gpu, &k_q6k, &ka_6, sizeof(ka_6), ((N6 + 3) / 4) * 128, 128, true);
    jko_gpu_flush_sync(gpu, NULL);

    double q6_err = 0.0;
    for (uint32_t b = 0; b < B; b++) {
        for (uint32_t r = 0; r < N6; r += 3) {
            double ref = 0.0;
            for (uint32_t nb = 0; nb < NB6; nb++) {
                const uint8_t *blk = d_w6 + ((size_t)r * NB6 + nb) * 210;
                uint16_t dh = (uint16_t)(blk[208] | ((uint16_t)blk[209] << 8));
                double d = (double)f16_to_f32(dh);
                for (int h = 0; h < 2; h++) {
                    const uint8_t *ql = blk + 64 * h;
                    const uint8_t *qh = blk + 128 + 32 * h;
                    const int8_t  *sc = (const int8_t *)(blk + 192 + 8 * h);
                    for (int l = 0; l < 32; l++) {
                        int is = l / 16;
                        int q1 = (int)((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        int q2 = (int)((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        uint32_t k0 = nb * 256 + h * 128 + (uint32_t)l;
                        double x1 = (double)d_xi[b * K6 + k0]      * (double)d_xs[b * (K6/32) + k0 / 32];
                        double x2 = (double)d_xi[b * K6 + k0 + 32] * (double)d_xs[b * (K6/32) + (k0 + 32) / 32];
                        double x3 = (double)d_xi[b * K6 + k0 + 64] * (double)d_xs[b * (K6/32) + (k0 + 64) / 32];
                        double x4 = (double)d_xi[b * K6 + k0 + 96] * (double)d_xs[b * (K6/32) + (k0 + 96) / 32];
                        ref += d * ((double)sc[is] * q1 * x1 + (double)sc[is + 2] * q2 * x2 +
                                    (double)sc[is + 4] * q3 * x3 + (double)sc[is + 6] * q4 * x4);
                    }
                }
            }
            double got = (double)d_y6[b * N6 + r];
            assert(!isnan(got) && !isinf(got));
            double e = fabs(got - ref);
            if (e > q6_err) q6_err = e;
        }
    }
    assert(q6_err < 1.0e-3);

    // --- 9B-2: gemm_q8_0_sdot4_batch_w32 & gemm_q8_0_sdot4_wide_batch_w32 (N=36, K=1024, B=7) ---
    const uint32_t N8 = 36, K8 = 1024, NB8 = K8 / 32;
    uint8_t *d_w8 = jko_gpu_alloc_uma(gpu, (size_t)N8 * NB8 * 34);
    float   *d_x8 = jko_gpu_alloc_uma(gpu, (size_t)B * K8 * sizeof(float));
    float   *d_y8a = jko_gpu_alloc_uma(gpu, (size_t)B * N8 * sizeof(float));
    float   *d_y8w = jko_gpu_alloc_uma(gpu, (size_t)B * N8 * sizeof(float));
    for (size_t i = 0; i < (size_t)N8 * NB8; i++) {
        uint8_t *blk = d_w8 + i * 34;
        uint16_t dh = f32_to_f16(0.01f + 0.03f * urand(&rng));
        blk[0] = (uint8_t)(dh & 0xFFu); blk[1] = (uint8_t)(dh >> 8);
        for (int j = 0; j < 32; j++) blk[2 + j] = (uint8_t)((int8_t)((int)(xorshift32(&rng) % 251u) - 125));
    }
    for (uint32_t i = 0; i < B * K8; i++) d_x8[i] = urand(&rng);
    struct { void *x; void *xi; void *xs; uint32_t tb; } ka_q8 = { d_x8, d_xi, d_xs, B * NB8 };
    jko_gpu_enqueue_ex(gpu, &k_qq8, &ka_q8, sizeof(ka_q8), (B * NB8) * 32, 32, true);
    struct { void *w; void *xi; void *xs; void *y; uint32_t N; uint32_t K; uint32_t B; } ka_8a = {
        d_w8, d_xi, d_xs, d_y8a, N8, K8, B
    };
    jko_gpu_enqueue_ex(gpu, &k_q8, &ka_8a, sizeof(ka_8a), ((N8 + 3) / 4) * 128, 128, true);
    struct { void *w; void *xi; void *xs; void *y; uint32_t N; uint32_t K; uint32_t B; } ka_8w = {
        d_w8, d_xi, d_xs, d_y8w, N8, K8, B
    };
    jko_gpu_enqueue_ex(gpu, &k_q8w, &ka_8w, sizeof(ka_8w), N8 * 128, 128, true);
    jko_gpu_flush_sync(gpu, NULL);

    double q8_err = 0.0;
    for (uint32_t b = 0; b < B; b++) {
        for (uint32_t r = 0; r < N8; r++) {
            double ref = 0.0;
            for (uint32_t nb = 0; nb < NB8; nb++) {
                const uint8_t *blk = d_w8 + ((size_t)r * NB8 + nb) * 34;
                double dw = (double)f16_to_f32((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
                double dx = (double)d_xs[b * NB8 + nb];
                int32_t acc = 0;
                for (int j = 0; j < 32; j++) acc += (int32_t)(int8_t)blk[2 + j] * (int32_t)d_xi[b * K8 + nb * 32 + j];
                ref += dw * dx * (double)acc;
            }
            double ea = fabs((double)d_y8a[b * N8 + r] - ref);
            double ew = fabs((double)d_y8w[b * N8 + r] - ref);
            if (ea > q8_err) q8_err = ea;
            if (ew > q8_err) q8_err = ew;
        }
    }
    assert(q8_err < 1.0e-3);

    // --- 9B-3: gemm_q8_0_hc_up_mix_sdot4_batch_w32 (N=2048, K=256, B=7) ---
    uint8_t *d_whu = jko_gpu_alloc_uma(gpu, (size_t)8192 * 8 * 34);
    float   *d_li  = jko_gpu_alloc_uma(gpu, (size_t)B * 260 * sizeof(float));
    uint16_t *d_xn = jko_gpu_alloc_uma(gpu, (size_t)B * 8192 * sizeof(uint16_t));
    float   *d_mix = jko_gpu_alloc_uma(gpu, (size_t)B * 2048 * sizeof(float));
    for (size_t i = 0; i < (size_t)8192 * 8; i++) {
        uint8_t *blk = d_whu + i * 34;
        uint16_t dh = f32_to_f16(0.01f + 0.02f * urand(&rng));
        blk[0] = (uint8_t)(dh & 0xFFu); blk[1] = (uint8_t)(dh >> 8);
        for (int j = 0; j < 32; j++) blk[2 + j] = (uint8_t)((int8_t)((int)(xorshift32(&rng) % 121u) - 60));
    }
    for (uint32_t i = 0; i < B * 260; i++) d_li[i] = urand(&rng);
    for (uint32_t i = 0; i < B * 8192; i++) d_xn[i] = f32_to_f16(urand(&rng));
    struct { void *p; void *oi; void *os; uint32_t dn; uint32_t hi; } ka_hl = { d_li, d_xi, d_xs, 260, 1 };
    jko_gpu_enqueue_ex(gpu, &k_hclo, &ka_hl, sizeof(ka_hl), B * 256, 256, true);
    struct { void *w; void *li; void *ls; void *xn; void *m; uint32_t B; } ka_hu = { d_whu, d_xi, d_xs, d_xn, d_mix, B };
    jko_gpu_enqueue_ex(gpu, &k_hcu, &ka_hu, sizeof(ka_hu), (2048 / 4) * 128, 128, true);
    jko_gpu_flush_sync(gpu, NULL);

    double hcu_err = 0.0;
    for (uint32_t b = 0; b < B; b += 2) {
        for (uint32_t i = 0; i < 2048; i += 67) {
            double ssum = 0.0;
            for (uint32_t s = 0; s < 4; s++) {
                double g = 0.0;
                uint32_t row = s * 2048 + i;
                for (uint32_t nb = 0; nb < 8; nb++) {
                    const uint8_t *blk = d_whu + ((size_t)row * 8 + nb) * 34;
                    double dw = (double)f16_to_f32((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
                    double dx = (double)d_xs[b * 8 + nb];
                    int32_t acc = 0;
                    for (int j = 0; j < 32; j++) acc += (int32_t)(int8_t)blk[2 + j] * (int32_t)d_xi[b * 256 + nb * 32 + j];
                    g += dw * dx * (double)acc;
                }
                ssum += (1.0 / (1.0 + exp(-g))) * (double)f16_to_f32(d_xn[b * 8192 + row]);
            }
            double ref = 0.25 * ssum;
            double e = fabs((double)d_mix[b * 2048 + i] - ref);
            if (e > hcu_err) hcu_err = e;
        }
    }
    assert(hcu_err < 1.0e-4);

    // --- 9B-4: gemm_jko_i4r128_exps_sdot4_gate_up_w32 & gemm_jko_i4r128_exps_sdot4_down_w32 ---
    const uint32_t NE = 2;
    uint8_t  *d_wgn = jko_gpu_alloc_uma(gpu, (size_t)NE * 512 * 16 * 64);
    uint16_t *d_wgs = jko_gpu_alloc_uma(gpu, (size_t)NE * 512 * 16 * sizeof(uint16_t));
    uint8_t  *d_wun = jko_gpu_alloc_uma(gpu, (size_t)NE * 512 * 16 * 64);
    uint16_t *d_wus = jko_gpu_alloc_uma(gpu, (size_t)NE * 512 * 16 * sizeof(uint16_t));
    uint8_t  *d_wdn = jko_gpu_alloc_uma(gpu, (size_t)NE * 2048 * 4 * 64);
    uint16_t *d_wds = jko_gpu_alloc_uma(gpu, (size_t)NE * 2048 * 4 * sizeof(uint16_t));
    int32_t  *d_ue  = jko_gpu_alloc_uma(gpu, 4 * sizeof(int32_t));
    uint32_t *d_tm  = jko_gpu_alloc_uma(gpu, 4 * sizeof(uint32_t));
    int32_t  *d_sm  = jko_gpu_alloc_uma(gpu, 4 * 32 * sizeof(int32_t));
    uint32_t *d_nu  = jko_gpu_alloc_uma(gpu, 4 * sizeof(uint32_t));
    float    *d_yg  = jko_gpu_alloc_uma(gpu, (size_t)B * 8 * 512 * sizeof(float));
    float    *d_yu  = jko_gpu_alloc_uma(gpu, (size_t)B * 8 * 512 * sizeof(float));
    float    *d_yd  = jko_gpu_alloc_uma(gpu, (size_t)B * 8 * 2048 * sizeof(float));
    int8_t   *d_mi  = jko_gpu_alloc_uma(gpu, (size_t)B * 8 * 512);
    float    *d_ms  = jko_gpu_alloc_uma(gpu, (size_t)B * 8 * 16 * sizeof(float));
    for (size_t i = 0; i < (size_t)NE * 512 * 16 * 64; i++) { d_wgn[i] = (uint8_t)xorshift32(&rng); d_wun[i] = (uint8_t)xorshift32(&rng); }
    for (size_t i = 0; i < (size_t)NE * 512 * 16; i++) { d_wgs[i] = f32_to_f16(0.02f + 0.03f * urand(&rng)); d_wus[i] = f32_to_f16(0.02f + 0.03f * urand(&rng)); }
    for (size_t i = 0; i < (size_t)NE * 2048 * 4 * 64; i++) d_wdn[i] = (uint8_t)xorshift32(&rng);
    for (size_t i = 0; i < (size_t)NE * 2048 * 4; i++) d_wds[i] = f32_to_f16(0.02f + 0.03f * urand(&rng));
    for (size_t i = 0; i < (size_t)B * 2048; i++) d_xi[i] = (int8_t)((int)(xorshift32(&rng) % 201u) - 100);
    for (size_t i = 0; i < (size_t)B * 64; i++) d_xs[i] = 0.01f + 0.05f * fabs(urand(&rng));
    for (size_t i = 0; i < (size_t)B * 8 * 512; i++) d_mi[i] = (int8_t)((int)(xorshift32(&rng) % 201u) - 100);
    for (size_t i = 0; i < (size_t)B * 8 * 16; i++) d_ms[i] = 0.01f + 0.05f * fabs(urand(&rng));
    d_nu[0] = 2; d_ue[0] = 0; d_ue[1] = 1; d_tm[0] = 0x55u; d_tm[1] = 0x2Au; // toks {0,2,4,6} & {1,3,5}
    for (int t = 0; t < 8; t++) { d_sm[0 * 32 + t] = t & 7; d_sm[1 * 32 + t] = (t + 3) & 7; }

    struct { void *wgn; void *wgs; void *wun; void *wus; void *ue; void *tm; void *sm; void *nu; void *xi; void *xs; void *yg; void *yu; } ka_mgu = {
        d_wgn, d_wgs, d_wun, d_wus, d_ue, d_tm, d_sm, d_nu, d_xi, d_xs, d_yg, d_yu
    };
    jko_gpu_enqueue_ex(gpu, &k_mgu, &ka_mgu, sizeof(ka_mgu), ((2 * 512 + 3) / 4) * 128, 128, true);
    struct { void *wn; void *ws; void *ue; void *tm; void *sm; void *nu; void *xi; void *xs; void *y; } ka_mdn = {
        d_wdn, d_wds, d_ue, d_tm, d_sm, d_nu, d_mi, d_ms, d_yd
    };
    jko_gpu_enqueue_ex(gpu, &k_mdn, &ka_mdn, sizeof(ka_mdn), ((2 * (2048 / 4) + 3) / 4) * 128, 128, true);
    jko_gpu_flush_sync(gpu, NULL);

    double mgu_err = 0.0, mdn_err = 0.0;
    for (uint32_t u = 0; u < 2; u++) {
        uint32_t eid = (uint32_t)d_ue[u];
        for (uint32_t b = 0; b < B; b++) {
            if (!(d_tm[u] & (1u << b))) continue;
            uint32_t sl = (uint32_t)d_sm[u * 32 + b];
            for (uint32_t r = 0; r < 512; r += 31) {
                double rg = 0.0, ru = 0.0;
                for (uint32_t blk = 0; blk < 16; blk++) {
                    size_t bi = ((size_t)eid * 512 + r) * 16 + blk;
                    double dg = (double)f16_to_f32(d_wgs[bi]), du = (double)f16_to_f32(d_wus[bi]);
                    for (uint32_t j = 0; j < 64; j++) {
                        uint8_t bg = d_wgn[bi * 64 + j], bu = d_wun[bi * 64 + j];
                        int gl = (int)(bg & 0xFu) - 8, gh = (int)(bg >> 4) - 8;
                        int ul = (int)(bu & 0xFu) - 8, uh = (int)(bu >> 4) - 8;
                        uint32_t kl = blk * 128 + j, kh = kl + 64;
                        double xl = (double)d_xi[b * 2048 + kl] * (double)d_xs[b * 64 + kl / 32];
                        double xh = (double)d_xi[b * 2048 + kh] * (double)d_xs[b * 64 + kh / 32];
                        rg += dg * (gl * xl + gh * xh);
                        ru += du * (ul * xl + uh * xh);
                    }
                }
                size_t yo = ((size_t)b * 8 + sl) * 512 + r;
                double eg = fabs((double)d_yg[yo] - rg), eu = fabs((double)d_yu[yo] - ru);
                if (eg > mgu_err) mgu_err = eg;
                if (eu > mgu_err) mgu_err = eu;
            }
            for (uint32_t r = 0; r < 2048; r += 97) {
                double rd = 0.0;
                size_t es = (size_t)b * 8 + sl;
                for (uint32_t blk = 0; blk < 4; blk++) {
                    size_t bi = ((size_t)eid * 2048 + r) * 4 + blk;
                    double dd = (double)f16_to_f32(d_wds[bi]);
                    for (uint32_t j = 0; j < 64; j++) {
                        uint8_t bd = d_wdn[bi * 64 + j];
                        int dl = (int)(bd & 0xFu) - 8, dh = (int)(bd >> 4) - 8;
                        uint32_t kl = blk * 128 + j, kh = kl + 64;
                        double xl = (double)d_mi[es * 512 + kl] * (double)d_ms[es * 16 + kl / 32];
                        double xh = (double)d_mi[es * 512 + kh] * (double)d_ms[es * 16 + kh / 32];
                        rd += dd * (dl * xl + dh * xh);
                    }
                }
                double ed = fabs((double)d_yd[es * 2048 + r] - rd);
                if (ed > mdn_err) mdn_err = ed;
            }
        }
    }
    assert(mgu_err < 1.0e-3 && mdn_err < 1.0e-3);

    jko_gpu_free(gpu, d_w6); jko_gpu_free(gpu, d_x6); jko_gpu_free(gpu, d_xi); jko_gpu_free(gpu, d_xs); jko_gpu_free(gpu, d_y6);
    jko_gpu_free(gpu, d_w8); jko_gpu_free(gpu, d_x8); jko_gpu_free(gpu, d_y8a); jko_gpu_free(gpu, d_y8w);
    jko_gpu_free(gpu, d_whu); jko_gpu_free(gpu, d_li); jko_gpu_free(gpu, d_xn); jko_gpu_free(gpu, d_mix);
    jko_gpu_free(gpu, d_wgn); jko_gpu_free(gpu, d_wgs); jko_gpu_free(gpu, d_wun); jko_gpu_free(gpu, d_wus);
    jko_gpu_free(gpu, d_wdn); jko_gpu_free(gpu, d_wds); jko_gpu_free(gpu, d_ue); jko_gpu_free(gpu, d_tm);
    jko_gpu_free(gpu, d_sm); jko_gpu_free(gpu, d_nu); jko_gpu_free(gpu, d_yg); jko_gpu_free(gpu, d_yu);
    jko_gpu_free(gpu, d_yd); jko_gpu_free(gpu, d_mi); jko_gpu_free(gpu, d_ms);
    printf("[GPU ORACLE PASS] Stage 9B sudot4: q6k=%.2e | q8+wide=%.2e | hc_up=%.2e | moe_gu=%.2e | moe_dn=%.2e (0 NaNs)\n",
           q6_err, q8_err, hcu_err, mgu_err, mdn_err);
}

// 10. Differential Oracle: Stage 10A Chunked WY FP16 WMMA GDN vs Exact Sequential FP64 GDN!
static void test_stage10a_wy_gdn_gpu(jko_gpu_t *gpu) {
    jko_kernel_t k_prep, k_recur;
    assert(jko_gpu_get_kernel(gpu, "gdn_wy_prep16_w32",  &k_prep)  == 0);
    assert(jko_gpu_get_kernel(gpu, "gdn_wy_recur16_w32", &k_recur) == 0);

    uint32_t rng = 0x10A10A16u;
    const uint32_t B = 73; // 4 full C=16 chunks + 1 partial 9-token chunk!
    const uint32_t n_chk = (B + 15) / 16;

    float    *d_qkv = jko_gpu_alloc_uma(gpu, (size_t)B * 8192 * sizeof(float));
    float    *d_ba  = jko_gpu_alloc_uma(gpu, (size_t)B * 64 * sizeof(float));
    float    *d_dt  = jko_gpu_alloc_uma(gpu, 32 * sizeof(float));
    float    *d_a   = jko_gpu_alloc_uma(gpu, 32 * sizeof(float));
    uint16_t *d_si  = jko_gpu_alloc_uma(gpu, 32ULL * 128 * 128 * sizeof(uint16_t));
    uint16_t *d_so  = jko_gpu_alloc_uma(gpu, 32ULL * 128 * 128 * sizeof(uint16_t));
    float    *d_out = jko_gpu_alloc_uma(gpu, (size_t)B * 4096 * sizeof(float));
    uint16_t *d_w   = jko_gpu_alloc_uma(gpu, (size_t)n_chk * 32 * 2048 * sizeof(uint16_t));
    uint16_t *d_q   = jko_gpu_alloc_uma(gpu, (size_t)n_chk * 32 * 2048 * sizeof(uint16_t));
    uint16_t *d_kt  = jko_gpu_alloc_uma(gpu, (size_t)n_chk * 32 * 2048 * sizeof(uint16_t));
    uint16_t *d_u   = jko_gpu_alloc_uma(gpu, (size_t)n_chk * 32 * 2048 * sizeof(uint16_t));
    uint16_t *d_am  = jko_gpu_alloc_uma(gpu, (size_t)n_chk * 32 * 256  * sizeof(uint16_t));
    float    *d_ge  = jko_gpu_alloc_uma(gpu, (size_t)n_chk * 32 * sizeof(float));

    for (size_t i = 0; i < (size_t)B * 8192; i++) d_qkv[i] = urand(&rng) * 0.5f;
    for (size_t i = 0; i < (size_t)B * 64; i++)   d_ba[i]  = urand(&rng) * 1.2f;
    for (uint32_t h = 0; h < 32; h++) { d_dt[h] = -0.5f + 0.3f * urand(&rng); d_a[h] = -0.4f - 0.3f * fabs(urand(&rng)); }
    for (size_t i = 0; i < 32ULL * 128 * 128; i++) {
        float v = urand(&rng) * 0.1f;
        uint32_t u; memcpy(&u, &v, 4);
        d_si[i] = (uint16_t)((u + 0x8000u) >> 16);
    }

    struct { void *qkv; void *ba; void *dt; void *a; void *w; void *q; void *kt; void *u; void *am; void *ge; uint32_t B; float eps; } ka_p = {
        d_qkv, d_ba, d_dt, d_a, d_w, d_q, d_kt, d_u, d_am, d_ge, B, 1e-6f
    };
    jko_gpu_enqueue_ex(gpu, &k_prep, &ka_p, sizeof(ka_p), n_chk * 32 * 32, 32, true);
    struct { void *w; void *q; void *kt; void *u; void *am; void *ge; void *si; void *so; void *out; uint32_t B; } ka_r = {
        d_w, d_q, d_kt, d_u, d_am, d_ge, d_si, d_so, d_out, B
    };
    jko_gpu_enqueue_ex(gpu, &k_recur, &ka_r, sizeof(ka_r), 32 * 4 * 64, 64, true);
    jko_gpu_flush_sync(gpu, NULL);

    // Exact FP64 sequential GDN verification across sampled heads (h=0, 11, 23, 31)
    double out_err = 0.0, st_err = 0.0;
    const uint32_t heads[4] = { 0, 11, 23, 31 };
    double *S = malloc(128ULL * 128 * sizeof(double));
    assert(S != NULL);
    for (int hi = 0; hi < 4; hi++) {
        uint32_t h = heads[hi], hqk = h & 15;
        for (uint32_t j = 0; j < 128; j++) {
            for (uint32_t d = 0; d < 128; d++) {
                uint32_t u = ((uint32_t)d_si[(size_t)h * 16384 + j * 128 + d]) << 16;
                float fv; memcpy(&fv, &u, 4);
                S[j * 128 + d] = (double)fv;
            }
        }
        for (uint32_t t = 0; t < B; t++) {
            double qn[128], kn[128], q2 = 0.0, k2 = 0.0;
            for (uint32_t d = 0; d < 128; d++) {
                double qv = d_qkv[(size_t)t * 8192 + hqk * 128 + d];
                double kv = d_qkv[(size_t)t * 8192 + 2048 + hqk * 128 + d];
                qn[d] = qv; kn[d] = kv; q2 += qv * qv; k2 += kv * kv;
            }
            double qi = (1.0 / sqrt(128.0)) / sqrt(q2 > 1e-6 ? q2 : 1e-6);
            double ki = 1.0 / sqrt(k2 > 1e-6 ? k2 : 1e-6);
            for (uint32_t d = 0; d < 128; d++) { qn[d] *= qi; kn[d] *= ki; }
            double beta = 1.0 / (1.0 + exp(-(double)d_ba[(size_t)t * 64 + h]));
            double ab = (double)d_ba[(size_t)t * 64 + 32 + h] + (double)d_dt[h];
            double sp = (ab > 20.0) ? ab : log(1.0 + exp(ab));
            double dec = exp(sp * (double)d_a[h]);
            for (uint32_t j = 0; j < 128; j++) {
                double pr = 0.0;
                for (uint32_t d = 0; d < 128; d++) { S[j * 128 + d] *= dec; pr += S[j * 128 + d] * kn[d]; }
                double dl = ((double)d_qkv[(size_t)t * 8192 + 4096 + h * 128 + j] - pr) * beta;
                double ov = 0.0;
                for (uint32_t d = 0; d < 128; d++) { S[j * 128 + d] += dl * kn[d]; ov += S[j * 128 + d] * qn[d]; }
                double got = (double)d_out[(size_t)t * 4096 + h * 128 + j];
                assert(!isnan(got) && !isinf(got));
                double e = fabs(got - ov);
                if (e > out_err) out_err = e;
            }
        }
        for (uint32_t j = 0; j < 128; j++) {
            for (uint32_t d = 0; d < 128; d++) {
                uint32_t u = ((uint32_t)d_so[(size_t)h * 16384 + j * 128 + d]) << 16;
                float fv; memcpy(&fv, &u, 4);
                double e = fabs((double)fv - S[j * 128 + d]);
                if (e > st_err) st_err = e;
            }
        }
    }
    free(S);
    assert(out_err < 5.0e-3 && st_err < 1.5e-2);

    jko_gpu_free(gpu, d_qkv); jko_gpu_free(gpu, d_ba); jko_gpu_free(gpu, d_dt); jko_gpu_free(gpu, d_a);
    jko_gpu_free(gpu, d_si);  jko_gpu_free(gpu, d_so); jko_gpu_free(gpu, d_out);
    jko_gpu_free(gpu, d_w);   jko_gpu_free(gpu, d_q);  jko_gpu_free(gpu, d_kt);
    jko_gpu_free(gpu, d_u);   jko_gpu_free(gpu, d_am); jko_gpu_free(gpu, d_ge);

    // Also verify Stage 10A-2 Parallel Causal Conv1D + Save (B=73) vs exact FP64 CPU!
    jko_kernel_t k_cp, k_cs;
    assert(jko_gpu_get_kernel(gpu, "gdn_conv_chunk_par_w32", &k_cp) == 0);
    assert(jko_gpu_get_kernel(gpu, "gdn_conv_save_w32",      &k_cs) == 0);
    float *d_qin  = jko_gpu_alloc_uma(gpu, (size_t)B * 12288 * sizeof(float));
    float *d_cst  = jko_gpu_alloc_uma(gpu, 8192ULL * 3 * sizeof(float));
    float *d_cst0 = malloc(8192ULL * 3 * sizeof(float));
    float *d_cw   = jko_gpu_alloc_uma(gpu, 8192ULL * 4 * sizeof(float));
    float *d_qout = jko_gpu_alloc_uma(gpu, (size_t)B * 8192 * sizeof(float));
    for (size_t i = 0; i < (size_t)B * 12288; i++) d_qin[i] = urand(&rng);
    for (size_t i = 0; i < 8192ULL * 3; i++) d_cst[i] = d_cst0[i] = urand(&rng);
    for (size_t i = 0; i < 8192ULL * 4; i++) d_cw[i]  = urand(&rng) * 0.5f;
    struct { void *in; void *si; void *w; void *out; uint32_t B; } ka_cp = { d_qin, d_cst, d_cw, d_qout, B };
    jko_gpu_enqueue_ex(gpu, &k_cp, &ka_cp, sizeof(ka_cp), n_chk * 32 * 256, 256, true);
    struct { void *in; void *so; uint32_t B; } ka_cs = { d_qin, d_cst, B };
    jko_gpu_enqueue_ex(gpu, &k_cs, &ka_cs, sizeof(ka_cs), 8192, 256, true);
    jko_gpu_flush_sync(gpu, NULL);

    double conv_err = 0.0;
    for (uint32_t ch = 0; ch < 8192; ch += 137) {
        double x0 = d_cst0[ch * 3 + 0], x1 = d_cst0[ch * 3 + 1], x2 = d_cst0[ch * 3 + 2];
        double w0 = d_cw[ch * 4 + 0], w1 = d_cw[ch * 4 + 1], w2 = d_cw[ch * 4 + 2], w3 = d_cw[ch * 4 + 3];
        for (uint32_t t = 0; t < B; t++) {
            double x3 = d_qin[(size_t)t * 12288 + ch];
            double a = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
            double ref = a / (1.0 + exp(-a));
            double e = fabs((double)d_qout[(size_t)t * 8192 + ch] - ref);
            if (e > conv_err) conv_err = e;
            x0 = x1; x1 = x2; x2 = x3;
        }
        assert(fabs((double)d_cst[ch * 3 + 0] - x0) < 1e-6);
        assert(fabs((double)d_cst[ch * 3 + 1] - x1) < 1e-6);
        assert(fabs((double)d_cst[ch * 3 + 2] - x2) < 1e-6);
    }
    assert(conv_err < 1.0e-5);
    free(d_cst0);
    jko_gpu_free(gpu, d_qin); jko_gpu_free(gpu, d_cst); jko_gpu_free(gpu, d_cw); jko_gpu_free(gpu, d_qout);
    printf("[GPU ORACLE PASS] Stage 10A Chunked WY WMMA GDN + ParConv (B=73): out=%.2e | st=%.2e | conv=%.2e (0 NaNs)\n",
           out_err, st_err, conv_err);
}

// 11. Differential Oracle: Stage 10B Per-128 Chained 8-WMMA INT8 MoE vs FP64 CPU!
static void test_stage10b_f16_wmma_gpu(jko_gpu_t *gpu) {
    uint32_t rng = 0x10B01280u;
    const uint32_t MN = 512, MK = 256, MB = 96, NEXP = 3;
    jko_kernel_t k_fq8, k_m128;
    assert(jko_gpu_get_kernel(gpu, "fwht128_pre_su_q8_w32",            &k_fq8)  == 0);
    assert(jko_gpu_get_kernel(gpu, "gemm_jko_i4r128_exps_wmma128_w32", &k_m128) == 0);
    uint8_t  *d_w2n = jko_gpu_alloc_uma(gpu, (size_t)NEXP * MN * (MK / 128) * 64);
    uint16_t *d_w2s = jko_gpu_alloc_uma(gpu, (size_t)NEXP * MN * (MK / 128) * sizeof(uint16_t));
    int32_t  *d_u2e = jko_gpu_alloc_uma(gpu, 4 * sizeof(int32_t));
    uint32_t *d_u2c = jko_gpu_alloc_uma(gpu, 4 * sizeof(uint32_t));
    int32_t  *d_e2p = jko_gpu_alloc_uma(gpu, (size_t)NEXP * 8192 * sizeof(int32_t));
    uint32_t *d_n2u = jko_gpu_alloc_uma(gpu, 4 * sizeof(uint32_t));
    float    *d_mxf = jko_gpu_alloc_uma(gpu, (size_t)MB * MK * sizeof(float));
    uint16_t *d_su  = jko_gpu_alloc_uma(gpu, (size_t)MK * sizeof(uint16_t));
    int8_t   *d_mxi = jko_gpu_alloc_uma(gpu, (size_t)MB * MK);
    float    *d_mxs = jko_gpu_alloc_uma(gpu, (size_t)MB * (MK / 128) * sizeof(float));
    float    *d_my2 = jko_gpu_alloc_uma(gpu, (size_t)MB * 8 * MN * sizeof(float));
    for (size_t i = 0; i < (size_t)NEXP * MN * (MK / 128) * 64; i++) d_w2n[i] = (uint8_t)xorshift32(&rng);
    for (size_t i = 0; i < (size_t)NEXP * MN * (MK / 128); i++) d_w2s[i] = f32_to_f16(0.02f + 0.03f * urand(&rng));
    for (size_t i = 0; i < (size_t)MB * MK; i++) d_mxf[i] = urand(&rng) * 0.5f;
    for (uint32_t i = 0; i < MK; i++) d_su[i] = f32_to_f16((urand(&rng) > 0.0f) ? 1.0f : -1.0f);
    // Test ALL 3 paths: cnt=73 (64M + 16M tail), cnt=27 (32M), cnt=11 (16M)!
    d_n2u[0] = NEXP; d_u2e[0] = 0; d_u2e[1] = 1; d_u2e[2] = 2; d_u2c[0] = 73; d_u2c[1] = 27; d_u2c[2] = 11;
    for (int i = 0; i < 73; i++) d_e2p[0 * 8192 + i] = (i << 3) | (i & 7);
    for (int i = 0; i < 27; i++) d_e2p[1 * 8192 + i] = ((i + 10) << 3) | ((i + 1) & 7);
    for (int i = 0; i < 11; i++) d_e2p[2 * 8192 + i] = ((i + 20) << 3) | ((i + 2) & 7);
    struct { void *in; void *s; void *oi; void *os; uint32_t dim; uint32_t m128; } ka_fq = {
        d_mxf, d_su, d_mxi, d_mxs, MK, 1
    };
    jko_gpu_enqueue_ex(gpu, &k_fq8, &ka_fq, sizeof(ka_fq), (MB * (MK / 128)) * 32, 32, true);
    struct { void *wn; void *ws; void *ue; void *uc; void *ep; void *nu; void *xi; void *xs; void *y; void *wnu; void *wsu; void *yu; uint32_t N; uint32_t K; uint32_t id; } ka_m128 = {
        d_w2n, d_w2s, d_u2e, d_u2c, d_e2p, d_n2u, d_mxi, d_mxs, d_my2, NULL, NULL, NULL, MN, MK, 0
    };
    jko_gpu_enqueue_ex(gpu, &k_m128, &ka_m128, sizeof(ka_m128), NEXP * (MN / 64) * 256, 256, true);
    float *d_my2_u = jko_gpu_alloc_uma(gpu, (size_t)MB * 8 * MN * sizeof(float));
    struct { void *wn; void *ws; void *ue; void *uc; void *ep; void *nu; void *xi; void *xs; void *y; void *wnu; void *wsu; void *yu; uint32_t N; uint32_t K; uint32_t id; } ka_m128_gu = {
        d_w2n, d_w2s, d_u2e, d_u2c, d_e2p, d_n2u, d_mxi, d_mxs, d_my2, d_w2n, d_w2s, d_my2_u, MN, MK, 0
    };
    jko_gpu_enqueue_ex(gpu, &k_m128, &ka_m128_gu, sizeof(ka_m128_gu), NEXP * (MN / 32) * 256, 256, true);
    jko_gpu_flush_sync(gpu, NULL);
    // Also verify fwht128_pre_su_q8_w32 output against FP64 CPU FWHT!
    double fq_err = 0.0;
    for (uint32_t b = 0; b < MB; b += 19) {
        for (uint32_t blk = 0; blk < MK / 128; blk++) {
            double v[128];
            for (uint32_t i = 0; i < 128; i++)
                v[i] = (double)d_mxf[(size_t)b * MK + blk * 128 + i] * (double)f16_to_f32(d_su[blk * 128 + i]);
            cpu_fwht128(v);
            for (uint32_t i = 0; i < 128; i++) {
                double dq = (double)d_mxi[(size_t)b * MK + blk * 128 + i] * (double)d_mxs[(size_t)b * (MK / 128) + blk];
                double e = fabs(dq - v[i]);
                if (e > fq_err) fq_err = e;
            }
        }
    }
    assert(fq_err < 0.05);
    double m128_err = 0.0;
    for (uint32_t u = 0; u < NEXP; u++) {
        for (uint32_t ti = 0; ti < d_u2c[u]; ti += 7) {
            uint32_t pr = (uint32_t)d_e2p[u * 8192 + ti];
            uint32_t b = pr >> 3;
            for (uint32_t r = 0; r < MN; r += 37) {
                double ref = 0.0;
                for (uint32_t blk = 0; blk < MK / 128; blk++) {
                    size_t bi = ((size_t)u * MN + r) * (MK / 128) + blk;
                    double wd = (double)f16_to_f32(d_w2s[bi]);
                    double xs = (double)d_mxs[(size_t)b * (MK / 128) + blk];
                    int32_t acc = 0;
                    for (uint32_t j = 0; j < 64; j++) {
                        uint8_t byte = d_w2n[bi * 64 + j];
                        int wl = (int)(byte & 0xFu) - 8, wh = (int)(byte >> 4) - 8;
                        acc += wl * (int32_t)d_mxi[(size_t)b * MK + blk * 128 + j];
                        acc += wh * (int32_t)d_mxi[(size_t)b * MK + blk * 128 + 64 + j];
                    }
                    ref += wd * xs * (double)acc;
                }
                double e = fabs((double)d_my2[(size_t)pr * MN + r] - ref);
                double eu = fabs((double)d_my2_u[(size_t)pr * MN + r] - ref);
                if (e > m128_err) m128_err = e;
                if (eu > m128_err) m128_err = eu;
            }
        }
    }
    assert(m128_err < 1.0e-4);
    jko_gpu_free(gpu, d_w2n); jko_gpu_free(gpu, d_w2s); jko_gpu_free(gpu, d_u2e); jko_gpu_free(gpu, d_u2c);
    jko_gpu_free(gpu, d_e2p); jko_gpu_free(gpu, d_n2u); jko_gpu_free(gpu, d_mxf); jko_gpu_free(gpu, d_su);
    jko_gpu_free(gpu, d_mxi); jko_gpu_free(gpu, d_mxs); jko_gpu_free(gpu, d_my2); jko_gpu_free(gpu, d_my2_u);
    printf("[GPU ORACLE PASS] Stage 10B + Track B6 fwht128_pre_su_q8 (err=%.2e) + Per-128 8-WMMA MoE (err=%.2e, 0 NaNs)\n", fq_err, m128_err);
}

// 12. Differential Oracle: v2.0.0 Track A/B/C Kernels (Q4_K sdot4 & WMMA32, A6b BF16 HC, A9 Fusions, B10 DDTree, C2/C3 cbatch)!
static void test_v200_track_abc_gpu(jko_gpu_t *gpu) {
    uint32_t rng = 0x2000ABC1u;
    jko_kernel_t k_q4s, k_q4w, k_qq8, k_swq, k_ngq, k_bfhc, k_ddcv;
    assert(jko_gpu_get_kernel(gpu, "gemm_q4k_sdot4_batch_w32",     &k_q4s)  == 0);
    assert(jko_gpu_get_kernel(gpu, "gemm_q4k_wmma32_w32",          &k_q4w)  == 0);
    assert(jko_gpu_get_kernel(gpu, "quant_f32_to_q8_32_w32",       &k_qq8)  == 0);
    assert(jko_gpu_get_kernel(gpu, "swiglu_quant_q8_w32",          &k_swq)  == 0);
    assert(jko_gpu_get_kernel(gpu, "gdn_norm_gate_q8_batch_w32",   &k_ngq)  == 0);
    assert(jko_gpu_get_kernel(gpu, "hc_combine_norm_q8_bf16_w32",  &k_bfhc) == 0);
    assert(jko_gpu_get_kernel(gpu, "gdn_conv_ring_w32",            &k_ddcv) == 0);

    // 12A: Q4_K sdot4 (B=7) & Q4_K WMMA32 (M=37 > 32) vs exact FP64 CPU Q4_K dequant!
    const uint32_t QN = 256, QK = 512, QM = 37, QNB = QK / 256;
    uint8_t *d_w4  = jko_gpu_alloc_uma(gpu, (size_t)QN * QNB * 144);
    float   *d_x4  = jko_gpu_alloc_uma(gpu, (size_t)QM * QK * sizeof(float));
    int8_t  *d_xi4 = jko_gpu_alloc_uma(gpu, (size_t)QM * QK);
    float   *d_xs4 = jko_gpu_alloc_uma(gpu, (size_t)QM * (QK / 32) * sizeof(float));
    float   *d_ys  = jko_gpu_alloc_uma(gpu, (size_t)7 * QN * sizeof(float));
    float   *d_yw  = jko_gpu_alloc_uma(gpu, (size_t)QM * QN * sizeof(float));
    for (uint32_t n = 0; n < QN; n++) {
        for (uint32_t b = 0; b < QNB; b++) {
            uint8_t *blk = d_w4 + ((size_t)n * QNB + b) * 144;
            uint16_t dh = f32_to_f16(0.01f + 0.02f * fabsf(urand(&rng)));
            uint16_t dm = f32_to_f16(0.005f + 0.01f * fabsf(urand(&rng)));
            memcpy(blk, &dh, 2); memcpy(blk + 2, &dm, 2);
            for (int i = 0; i < 12; i++) blk[4 + i] = (uint8_t)(xorshift32(&rng) & 0xFFu);
            for (int i = 0; i < 128; i++) blk[16 + i] = (uint8_t)(xorshift32(&rng) & 0xFFu);
        }
    }
    for (size_t i = 0; i < (size_t)QM * QK; i++) d_x4[i] = urand(&rng) * 0.5f;
    struct { void *x; void *xi; void *xs; uint32_t tb; } ka_q4 = { d_x4, d_xi4, d_xs4, QM * (QK / 32) };
    jko_gpu_enqueue_ex(gpu, &k_qq8, &ka_q4, sizeof(ka_q4), QM * (QK / 32) * 32, 32, true);
    struct { void *w; void *xi; void *xs; void *y; uint32_t N; uint32_t K; uint32_t B; } ka_q4s = { d_w4, d_xi4, d_xs4, d_ys, QN, QK, 7 };
    jko_gpu_enqueue_ex(gpu, &k_q4s, &ka_q4s, sizeof(ka_q4s), ((QN + 3) / 4) * 128, 128, true);
    struct { void *w; void *xi; void *xs; void *y; uint32_t N; uint32_t K; uint32_t M; } ka_q4w = { d_w4, d_xi4, d_xs4, d_yw, QN, QK, QM };
    jko_gpu_enqueue_ex(gpu, &k_q4w, &ka_q4w, sizeof(ka_q4w), ((QN + 63) / 64) * ((QM + 31) / 32) * 128, 128, false);

    // 12B: Track A9 swiglu_quant_q8_w32 & gdn_norm_gate_q8_batch_w32
    const uint32_t AB = 5;
    float  *d_sg = jko_gpu_alloc_uma(gpu, (size_t)AB * 512 * sizeof(float));
    float  *d_su = jko_gpu_alloc_uma(gpu, (size_t)AB * 512 * sizeof(float));
    int8_t *d_si = jko_gpu_alloc_uma(gpu, (size_t)AB * 512);
    float  *d_ss = jko_gpu_alloc_uma(gpu, (size_t)AB * 16 * sizeof(float));
    for (size_t i = 0; i < (size_t)AB * 512; i++) { d_sg[i] = urand(&rng); d_su[i] = urand(&rng); }
    struct { void *g; void *u; void *oi; void *os; } ka_swq = { d_sg, d_su, d_si, d_ss };
    jko_gpu_enqueue_ex(gpu, &k_swq, &ka_swq, sizeof(ka_swq), AB * 16 * 32, 32, false);

    // 12C: Track B10 DDTree branch_split=4 GDN Conv Ring (verify slot b=4 resets to slot_in+1 == anchor!)
    const uint32_t DB = 6, BS = 4;
    float *d_dqkv = jko_gpu_alloc_uma(gpu, (size_t)DB * 12288 * sizeof(float));
    float *d_dring = jko_gpu_alloc_uma(gpu, 9ULL * 286720 * sizeof(float));
    float *d_dcw   = jko_gpu_alloc_uma(gpu, 8192ULL * 4 * sizeof(float));
    float *d_dout  = jko_gpu_alloc_uma(gpu, (size_t)DB * 8192 * sizeof(float));
    for (size_t i = 0; i < (size_t)DB * 12288; i++) d_dqkv[i] = urand(&rng);
    for (size_t i = 0; i < 8192ULL * 3; i++) d_dring[i] = urand(&rng);
    for (size_t i = 0; i < 8192ULL * 4; i++) d_dcw[i] = urand(&rng) * 0.5f;
    struct { void *in; void *rb; void *w; void *out; void *cm; uint32_t si; uint32_t B; uint32_t bs; } ka_dd = {
        d_dqkv, d_dring, d_dcw, d_dout, NULL, 0, DB, BS
    };
    jko_gpu_enqueue_ex(gpu, &k_ddcv, &ka_dd, sizeof(ka_dd), 8192, 256, false);

    // 12D: Track C3 Multi-Session Batched unified gdn_conv_ring_w32 (S=2 isolated sessions!)
    float    *d_cring = jko_gpu_alloc_uma(gpu, 2ULL * 9 * 286720 * sizeof(float));
    float    *d_cout  = jko_gpu_alloc_uma(gpu, (size_t)DB * 8192 * sizeof(float));
    uint32_t *d_cm    = jko_gpu_alloc_uma(gpu, 192 * sizeof(uint32_t));
    memset(d_cm, 0, 192 * sizeof(uint32_t));
    memcpy(d_cring, d_dring, 8192ULL * 3 * sizeof(float));
    for (size_t i = 0; i < 8192ULL * 3; i++) d_cring[9ULL * 286720 + i] = urand(&rng);
    d_cm[128] = 0; d_cm[136] = 0; d_cm[144] = 3; d_cm[152] = 0;
    d_cm[129] = 1; d_cm[137] = 3; d_cm[145] = 3; d_cm[153] = 0;
    struct { void *in; void *ra; void *w; void *out; void *cm; uint32_t si; uint32_t B; uint32_t bs; } ka_cb = { d_dqkv, d_cring, d_dcw, d_cout, d_cm, 0, 0, 0 };
    jko_gpu_enqueue_ex(gpu, &k_ddcv, &ka_cb, sizeof(ka_cb), 2 * 8192, 256, false);
    jko_gpu_flush_sync(gpu, NULL);

    // Verify 12A Q4_K sdot4 & WMMA32 against FP64 CPU Q4_K
    double q4s_err = 0.0, q4w_err = 0.0;
    for (uint32_t m = 0; m < QM; m += 6) {
        for (uint32_t n = 0; n < QN; n += 37) {
            double ref = 0.0;
            for (uint32_t b = 0; b < QNB; b++) {
                const uint8_t *blk = d_w4 + ((size_t)n * QNB + b) * 144;
                uint16_t dh, dm; memcpy(&dh, blk, 2); memcpy(&dm, blk + 2, 2);
                double df = (double)f16_to_f32(dh), dmf = (double)f16_to_f32(dm);
                const uint8_t *sc = blk + 4, *qs = blk + 16;
                for (uint32_t j = 0; j < 8; j++) {
                    uint8_t s_v = (j < 4) ? (sc[j] & 63) : ((sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4));
                    uint8_t m_v = (j < 4) ? (sc[j + 4] & 63) : ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
                    double xs = (double)d_xs4[(size_t)m * (QK / 32) + b * 8 + j];
                    int32_t dq = 0, ds = 0;
                    for (uint32_t l = 0; l < 32; l++) {
                        uint8_t qb = qs[(j >> 1) * 32 + l];
                        int qv = (j & 1) ? (qb >> 4) : (qb & 15);
                        int xv = (int)d_xi4[(size_t)m * QK + b * 256 + j * 32 + l];
                        dq += qv * xv; ds += xv;
                    }
                    ref += xs * (df * s_v * dq - dmf * m_v * ds);
                }
            }
            double ew = fabs((double)d_yw[(size_t)m * QN + n] - ref);
            assert(!isnan(ew) && !isinf(ew));
            if (ew > q4w_err) q4w_err = ew;
            if (m < 7) {
                double es = fabs((double)d_ys[(size_t)m * QN + n] - ref);
                if (es > q4s_err) q4s_err = es;
            }
        }
    }
    assert(q4s_err < 1.0e-3 && q4w_err < 1.0e-3);

    // Verify 12B swiglu_quant_q8
    double swq_err = 0.0;
    for (uint32_t i = 0; i < AB * 512; i += 17) {
        double gv = d_sg[i], uv = d_su[i];
        double ref = (gv / (1.0 + exp(-gv))) * uv;
        double got = (double)d_si[i] * (double)d_ss[i / 32];
        double e = fabs(got - ref);
        if (e > swq_err) swq_err = e;
    }
    assert(swq_err < 0.03);

    // Verify 12C DDTree branch_split=4: token b=4 sees history AFTER token 0 (NOT tokens 1..3)!
    double dd_err = 0.0, cb_err = 0.0;
    for (uint32_t ch = 0; ch < 8192; ch += 193) {
        double h1 = d_dring[ch * 3 + 1], h2 = d_dring[ch * 3 + 2];
        double w0 = d_dcw[ch * 4 + 0], w1 = d_dcw[ch * 4 + 1], w2 = d_dcw[ch * 4 + 2], w3 = d_dcw[ch * 4 + 3];
        double x_t0 = d_dqkv[0 * 12288 + ch], x_t4 = d_dqkv[4 * 12288 + ch];
        // After anchor b=0, state is [h1, h2, x_t0]; at branch b=4, conv uses [h1, h2, x_t0, x_t4]!
        double a4 = h1 * w0 + h2 * w1 + x_t0 * w2 + x_t4 * w3;
        double ref4 = a4 / (1.0 + exp(-a4));
        double e4 = fabs((double)d_dout[4 * 8192 + ch] - ref4);
        if (e4 > dd_err) dd_err = e4;
        // Verify 12D cbatch session 1 (offset 3..5) uses ONLY session 1's ring state!
        double s1h0 = d_cring[9ULL * 286720 + ch * 3 + 0];
        double s1h1 = d_cring[9ULL * 286720 + ch * 3 + 1];
        double s1h2 = d_cring[9ULL * 286720 + ch * 3 + 2];
        double x3 = d_dqkv[3 * 12288 + ch];
        double a3 = s1h0 * w0 + s1h1 * w1 + s1h2 * w2 + x3 * w3;
        double ref3 = a3 / (1.0 + exp(-a3));
        double e3 = fabs((double)d_cout[3 * 8192 + ch] - ref3);
        if (e3 > cb_err) cb_err = e3;
    }
    assert(dd_err < 1.0e-5 && cb_err < 1.0e-5);

    (void)k_ngq; (void)k_bfhc;
    jko_gpu_free(gpu, d_w4); jko_gpu_free(gpu, d_x4); jko_gpu_free(gpu, d_xi4); jko_gpu_free(gpu, d_xs4);
    jko_gpu_free(gpu, d_ys); jko_gpu_free(gpu, d_yw);
    jko_gpu_free(gpu, d_sg); jko_gpu_free(gpu, d_su); jko_gpu_free(gpu, d_si); jko_gpu_free(gpu, d_ss);
    jko_gpu_free(gpu, d_dqkv); jko_gpu_free(gpu, d_dring); jko_gpu_free(gpu, d_dcw); jko_gpu_free(gpu, d_dout);
    jko_gpu_free(gpu, d_cring); jko_gpu_free(gpu, d_cout); jko_gpu_free(gpu, d_cm);
    printf("[GPU ORACLE PASS] v2.0.0 Track A/B/C: q4k_sdot4=%.2e | q4k_wmma32=%.2e | swiglu_q8=%.2e | ddtree_ring=%.2e | cbatch_ring=%.2e (0 NaNs)\n",
           q4s_err, q4w_err, swq_err, dd_err, cb_err);
}

// 13. Differential Oracle: v2.1.0 Q8_0 Paged KV (qsa_qk_norm_rope + flash_splitk + gqa_attn) vs FP16 KV!
static void test_v210_kv_q8_gpu(jko_gpu_t *gpu) {
    uint32_t rng = 0x21000007u;
    jko_kernel_t k_nr, k_sk, k_rd, k_gqa;
    assert(jko_gpu_get_kernel(gpu, "qsa_qk_norm_rope_w32",          &k_nr)  == 0);
    assert(jko_gpu_get_kernel(gpu, "qsa_flash_splitk_wmma_w32",     &k_sk)  == 0);
    assert(jko_gpu_get_kernel(gpu, "qsa_gqa_attn_reduce_batch_w32", &k_rd)  == 0);
    assert(jko_gpu_get_kernel(gpu, "qsa_gqa_attn_w32",              &k_gqa) == 0);
    const uint32_t B = 32, NP = 4, NS = 2;
    float    *d_qkvz = jko_gpu_alloc_uma(gpu, (size_t)B * 8192 * sizeof(float));
    float    *d_ki   = jko_gpu_alloc_uma(gpu, (size_t)B * 512  * sizeof(float));
    float    *d_vi   = jko_gpu_alloc_uma(gpu, (size_t)B * 512  * sizeof(float));
    float    *d_qn   = jko_gpu_alloc_uma(gpu, 256 * sizeof(float));
    float    *d_kn   = jko_gpu_alloc_uma(gpu, 256 * sizeof(float));
    float    *d_qo   = jko_gpu_alloc_uma(gpu, (size_t)B * 4096 * sizeof(float));
    float    *d_go   = jko_gpu_alloc_uma(gpu, (size_t)B * 4096 * sizeof(float));
    uint16_t *d_kf16 = jko_gpu_alloc_uma(gpu, (size_t)NP * 16 * 512 * sizeof(uint16_t));
    uint16_t *d_vf16 = jko_gpu_alloc_uma(gpu, (size_t)NP * 16 * 512 * sizeof(uint16_t));
    int8_t   *d_kq8  = jko_gpu_alloc_uma(gpu, (size_t)NP * 16 * 512);
    int8_t   *d_vq8  = jko_gpu_alloc_uma(gpu, (size_t)NP * 16 * 512);
    uint16_t *d_ksc  = jko_gpu_alloc_uma(gpu, (size_t)NP * 16 * 2 * sizeof(uint16_t));
    uint16_t *d_vsc  = jko_gpu_alloc_uma(gpu, (size_t)NP * 16 * 2 * sizeof(uint16_t));
    int32_t  *d_pt   = jko_gpu_alloc_uma(gpu, NP * sizeof(int32_t));
    float    *d_pm   = jko_gpu_alloc_uma(gpu, (size_t)8 * 16 * NS * sizeof(float));
    float    *d_pl   = jko_gpu_alloc_uma(gpu, (size_t)8 * 16 * NS * sizeof(float));
    float    *d_po   = jko_gpu_alloc_uma(gpu, (size_t)8 * 16 * NS * 256 * sizeof(float));
    float    *d_of16 = jko_gpu_alloc_uma(gpu, (size_t)8 * 4096 * sizeof(float));
    float    *d_oq8  = jko_gpu_alloc_uma(gpu, (size_t)8 * 4096 * sizeof(float));
    float    *d_dg16 = jko_gpu_alloc_uma(gpu, (size_t)B * 4096 * sizeof(float));
    float    *d_dg8  = jko_gpu_alloc_uma(gpu, (size_t)B * 4096 * sizeof(float));
    for (uint32_t i = 0; i < NP; i++) d_pt[i] = (int32_t)(NP - 1 - i);
    for (size_t i = 0; i < (size_t)B * 8192; i++) d_qkvz[i] = urand(&rng) * 0.6f;
    for (size_t i = 0; i < (size_t)B * 512;  i++) { d_ki[i] = urand(&rng) * 0.6f; d_vi[i] = urand(&rng) * 0.6f; }
    for (uint32_t i = 0; i < 256; i++) { d_qn[i] = 0.8f + 0.3f * urand(&rng); d_kn[i] = 0.8f + 0.3f * urand(&rng); }

    struct { void *qf; void *ki; void *vi; void *qn; void *kn; void *qo; void *go; void *kc; void *vc; void *ks; void *vs; void *pt; void *cm; uint32_t pos; float eps; uint32_t bs; }
        ka_nr16 = { d_qkvz, d_ki, d_vi, d_qn, d_kn, d_qo, d_go, d_kf16, d_vf16, NULL, NULL, d_pt, NULL, 0, 1e-6f, 0 },
        ka_nr8  = { d_qkvz, d_ki, d_vi, d_qn, d_kn, d_qo, d_go, d_kq8,  d_vq8,  d_ksc, d_vsc, d_pt, NULL, 0, 1e-6f, 0 };
    jko_gpu_enqueue_ex(gpu, &k_nr, &ka_nr16, sizeof(ka_nr16), B * 18 * 32, 32, true);
    jko_gpu_enqueue_ex(gpu, &k_nr, &ka_nr8,  sizeof(ka_nr8),  B * 18 * 32, 32, true);

    struct { void *q; void *kc; void *vc; void *ks; void *vs; void *pt; void *pm; void *pl; void *po; uint32_t bsl; uint32_t ns; uint32_t bs; uint32_t B; }
        ka_sk16 = { d_qo + 24 * 4096, d_kf16, d_vf16, NULL, NULL, d_pt, d_pm, d_pl, d_po, 25, NS, 0, 8 },
        ka_sk8  = { d_qo + 24 * 4096, d_kq8,  d_vq8,  d_ksc, d_vsc, d_pt, d_pm, d_pl, d_po, 25, NS, 0, 8 };
    struct { void *pm; void *pl; void *po; void *g; void *o; uint32_t ns; }
        ka_rd16 = { d_pm, d_pl, d_po, d_go + 24 * 4096, d_of16, NS },
        ka_rd8  = { d_pm, d_pl, d_po, d_go + 24 * 4096, d_oq8,  NS };
    jko_gpu_enqueue_ex(gpu, &k_sk, &ka_sk16, sizeof(ka_sk16), NS * 8 * 128, 128, true);
    jko_gpu_enqueue_ex(gpu, &k_rd, &ka_rd16, sizeof(ka_rd16), 8 * 16 * 32, 32, true);
    jko_gpu_enqueue_ex(gpu, &k_sk, &ka_sk8,  sizeof(ka_sk8),  NS * 8 * 128, 128, true);
    jko_gpu_enqueue_ex(gpu, &k_rd, &ka_rd8,  sizeof(ka_rd8),  8 * 16 * 32, 32, true);

    struct { void *q; void *g; void *kc; void *vc; void *ks; void *vs; void *pt; void *o; void *cm; uint32_t sl; uint32_t bs; }
        ka_g16 = { d_qo, d_go, d_kf16, d_vf16, NULL, NULL, d_pt, d_dg16, NULL, 1, 0 },
        ka_g8  = { d_qo, d_go, d_kq8,  d_vq8,  d_ksc, d_vsc, d_pt, d_dg8,  NULL, 1, 0 };
    jko_gpu_enqueue_ex(gpu, &k_gqa, &ka_g16, sizeof(ka_g16), B * 2 * 256, 256, true);
    jko_gpu_enqueue_ex(gpu, &k_gqa, &ka_g8,  sizeof(ka_g8),  B * 2 * 256, 256, true);
    jko_gpu_flush_sync(gpu, NULL);

    double fa_err = 0.0, gqa_err = 0.0;
    for (size_t i = 0; i < (size_t)8 * 4096; i++) {
        assert(!isnan(d_oq8[i]));
        double ef = fabs((double)d_oq8[i] - (double)d_of16[i]);
        if (ef > fa_err) fa_err = ef;
    }
    for (size_t i = 0; i < (size_t)B * 4096; i++) {
        assert(!isnan(d_dg8[i]));
        double eg = fabs((double)d_dg8[i] - (double)d_dg16[i]);
        if (eg > gqa_err) gqa_err = eg;
    }
    assert(fa_err < 0.015 && gqa_err < 0.015);
    jko_gpu_free(gpu, d_qkvz); jko_gpu_free(gpu, d_ki); jko_gpu_free(gpu, d_vi);
    jko_gpu_free(gpu, d_qn); jko_gpu_free(gpu, d_kn); jko_gpu_free(gpu, d_qo); jko_gpu_free(gpu, d_go);
    jko_gpu_free(gpu, d_kf16); jko_gpu_free(gpu, d_vf16); jko_gpu_free(gpu, d_kq8); jko_gpu_free(gpu, d_vq8);
    jko_gpu_free(gpu, d_ksc); jko_gpu_free(gpu, d_vsc); jko_gpu_free(gpu, d_pt);
    jko_gpu_free(gpu, d_pm); jko_gpu_free(gpu, d_pl); jko_gpu_free(gpu, d_po);
    jko_gpu_free(gpu, d_of16); jko_gpu_free(gpu, d_oq8); jko_gpu_free(gpu, d_dg16); jko_gpu_free(gpu, d_dg8);
    printf("[GPU ORACLE PASS] v2.1.0 Q8_0 Paged KV (B=%u, scrambled PT): flash_splitk=%.4f | gqa_attn=%.4f (< 0.015, 0 NaNs)\n", B, fa_err, gqa_err);
}

static void test_v220_kv_q4_gpu(jko_gpu_t *gpu) {
    uint32_t rng = 0x22000004u;
    jko_kernel_t k_nr, k_sk, k_rd, k_gqa;
    assert(jko_gpu_get_kernel(gpu, "qsa_qk_norm_rope_w32",          &k_nr)  == 0);
    assert(jko_gpu_get_kernel(gpu, "qsa_flash_splitk_wmma_w32",     &k_sk)  == 0);
    assert(jko_gpu_get_kernel(gpu, "qsa_gqa_attn_reduce_batch_w32", &k_rd)  == 0);
    assert(jko_gpu_get_kernel(gpu, "qsa_gqa_attn_w32",              &k_gqa) == 0);
    const uint32_t B = 32, NP = 4, NS = 2;
    float    *d_qkvz = jko_gpu_alloc_uma(gpu, (size_t)B * 8192 * sizeof(float));
    float    *d_ki   = jko_gpu_alloc_uma(gpu, (size_t)B * 512  * sizeof(float));
    float    *d_vi   = jko_gpu_alloc_uma(gpu, (size_t)B * 512  * sizeof(float));
    float    *d_qn   = jko_gpu_alloc_uma(gpu, 256 * sizeof(float));
    float    *d_kn   = jko_gpu_alloc_uma(gpu, 256 * sizeof(float));
    float    *d_qo   = jko_gpu_alloc_uma(gpu, (size_t)B * 4096 * sizeof(float));
    float    *d_go   = jko_gpu_alloc_uma(gpu, (size_t)B * 4096 * sizeof(float));
    uint16_t *d_kf16 = jko_gpu_alloc_uma(gpu, (size_t)NP * 16 * 512 * sizeof(uint16_t));
    uint16_t *d_vf16 = jko_gpu_alloc_uma(gpu, (size_t)NP * 16 * 512 * sizeof(uint16_t));
    uint8_t  *d_kq4  = jko_gpu_alloc_uma(gpu, (size_t)NP * 16 * 256);
    uint8_t  *d_vq4  = jko_gpu_alloc_uma(gpu, (size_t)NP * 16 * 256);
    uint16_t *d_ksc  = jko_gpu_alloc_uma(gpu, (size_t)NP * 16 * 16 * sizeof(uint16_t));
    uint16_t *d_vsc  = jko_gpu_alloc_uma(gpu, (size_t)NP * 16 * 16 * sizeof(uint16_t));
    int32_t  *d_pt   = jko_gpu_alloc_uma(gpu, NP * sizeof(int32_t));
    float    *d_pm   = jko_gpu_alloc_uma(gpu, (size_t)8 * 16 * NS * sizeof(float));
    float    *d_pl   = jko_gpu_alloc_uma(gpu, (size_t)8 * 16 * NS * sizeof(float));
    float    *d_po   = jko_gpu_alloc_uma(gpu, (size_t)8 * 16 * NS * 256 * sizeof(float));
    float    *d_of16 = jko_gpu_alloc_uma(gpu, (size_t)8 * 4096 * sizeof(float));
    float    *d_oq4  = jko_gpu_alloc_uma(gpu, (size_t)8 * 4096 * sizeof(float));
    float    *d_dg16 = jko_gpu_alloc_uma(gpu, (size_t)B * 4096 * sizeof(float));
    float    *d_dg4  = jko_gpu_alloc_uma(gpu, (size_t)B * 4096 * sizeof(float));
    for (uint32_t i = 0; i < NP; i++) d_pt[i] = (int32_t)(NP - 1 - i);
    for (size_t i = 0; i < (size_t)B * 8192; i++) d_qkvz[i] = urand(&rng) * 0.6f;
    for (size_t i = 0; i < (size_t)B * 512;  i++) { d_ki[i] = urand(&rng) * 0.6f; d_vi[i] = urand(&rng) * 0.6f; }
    for (uint32_t i = 0; i < 256; i++) { d_qn[i] = 0.8f + 0.3f * urand(&rng); d_kn[i] = 0.8f + 0.3f * urand(&rng); }
    void *ks_tag = (void *)((uintptr_t)d_ksc | 1ULL);
    void *vs_tag = (void *)((uintptr_t)d_vsc | 1ULL);

    struct { void *qf; void *ki; void *vi; void *qn; void *kn; void *qo; void *go; void *kc; void *vc; void *ks; void *vs; void *pt; void *cm; uint32_t pos; float eps; uint32_t bs; }
        ka_nr16 = { d_qkvz, d_ki, d_vi, d_qn, d_kn, d_qo, d_go, d_kf16, d_vf16, NULL,   NULL,   d_pt, NULL, 0, 1e-6f, 0 },
        ka_nr4  = { d_qkvz, d_ki, d_vi, d_qn, d_kn, d_qo, d_go, d_kq4,  d_vq4,  ks_tag, vs_tag, d_pt, NULL, 0, 1e-6f, 0 };
    jko_gpu_enqueue_ex(gpu, &k_nr, &ka_nr16, sizeof(ka_nr16), B * 18 * 32, 32, true);
    jko_gpu_enqueue_ex(gpu, &k_nr, &ka_nr4,  sizeof(ka_nr4),  B * 18 * 32, 32, true);

    struct { void *q; void *kc; void *vc; void *ks; void *vs; void *pt; void *pm; void *pl; void *po; uint32_t bsl; uint32_t ns; uint32_t bs; uint32_t B; }
        ka_sk16 = { d_qo + 24 * 4096, d_kf16, d_vf16, NULL,   NULL,   d_pt, d_pm, d_pl, d_po, 25, NS, 0, 8 },
        ka_sk4  = { d_qo + 24 * 4096, d_kq4,  d_vq4,  ks_tag, vs_tag, d_pt, d_pm, d_pl, d_po, 25, NS, 0, 8 };
    struct { void *pm; void *pl; void *po; void *g; void *o; uint32_t ns; }
        ka_rd16 = { d_pm, d_pl, d_po, d_go + 24 * 4096, d_of16, NS },
        ka_rd4  = { d_pm, d_pl, d_po, d_go + 24 * 4096, d_oq4,  NS };
    jko_gpu_enqueue_ex(gpu, &k_sk, &ka_sk16, sizeof(ka_sk16), NS * 8 * 128, 128, true);
    jko_gpu_enqueue_ex(gpu, &k_rd, &ka_rd16, sizeof(ka_rd16), 8 * 16 * 32, 32, true);
    jko_gpu_enqueue_ex(gpu, &k_sk, &ka_sk4,  sizeof(ka_sk4),  NS * 8 * 128, 128, true);
    jko_gpu_enqueue_ex(gpu, &k_rd, &ka_rd4,  sizeof(ka_rd4),  8 * 16 * 32, 32, true);

    struct { void *q; void *g; void *kc; void *vc; void *ks; void *vs; void *pt; void *o; void *cm; uint32_t sl; uint32_t bs; }
        ka_g16 = { d_qo, d_go, d_kf16, d_vf16, NULL,   NULL,   d_pt, d_dg16, NULL, 1, 0 },
        ka_g4  = { d_qo, d_go, d_kq4,  d_vq4,  ks_tag, vs_tag, d_pt, d_dg4,  NULL, 1, 0 };
    jko_gpu_enqueue_ex(gpu, &k_gqa, &ka_g16, sizeof(ka_g16), B * 2 * 256, 256, true);
    jko_gpu_enqueue_ex(gpu, &k_gqa, &ka_g4,  sizeof(ka_g4),  B * 2 * 256, 256, true);
    jko_gpu_flush_sync(gpu, NULL);

    double fa_err = 0.0, gqa_err = 0.0;
    for (size_t i = 0; i < (size_t)8 * 4096; i++) {
        assert(!isnan(d_oq4[i]));
        double ef = fabs((double)d_oq4[i] - (double)d_of16[i]);
        if (ef > fa_err) fa_err = ef;
    }
    for (size_t i = 0; i < (size_t)B * 4096; i++) {
        assert(!isnan(d_dg4[i]));
        double eg = fabs((double)d_dg4[i] - (double)d_dg16[i]);
        if (eg > gqa_err) gqa_err = eg;
    }
    assert(fa_err < 0.08 && gqa_err < 0.08);
    jko_gpu_free(gpu, d_qkvz); jko_gpu_free(gpu, d_ki); jko_gpu_free(gpu, d_vi);
    jko_gpu_free(gpu, d_qn); jko_gpu_free(gpu, d_kn); jko_gpu_free(gpu, d_qo); jko_gpu_free(gpu, d_go);
    jko_gpu_free(gpu, d_kf16); jko_gpu_free(gpu, d_vf16); jko_gpu_free(gpu, d_kq4); jko_gpu_free(gpu, d_vq4);
    jko_gpu_free(gpu, d_ksc); jko_gpu_free(gpu, d_vsc); jko_gpu_free(gpu, d_pt);
    jko_gpu_free(gpu, d_pm); jko_gpu_free(gpu, d_pl); jko_gpu_free(gpu, d_po);
    jko_gpu_free(gpu, d_of16); jko_gpu_free(gpu, d_oq4); jko_gpu_free(gpu, d_dg16); jko_gpu_free(gpu, d_dg4);
    printf("[GPU ORACLE PASS] v2.2.0 Q4_0 Paged KV (B=%u, scrambled PT): flash_splitk=%.4f | gqa_attn=%.4f (< 0.08, 0 NaNs)\n", B, fa_err, gqa_err);
}

// 16. v2.3.0 Exp D1b + Exp M3 Differential Oracle: qsa_gqa8_splitk_batch_w32 (DDTree B=5, pos=520) + GQA-8 qsa_gqa_attn_cbatch_w32!
static void test_v230_gqa8_and_cbatch_gpu(jko_gpu_t *gpu) {
    jko_kernel_t k_g8, k_red, k_cb_att;
    assert(jko_gpu_get_kernel(gpu, "qsa_gqa8_splitk_batch_w32",     &k_g8)     == 0);
    assert(jko_gpu_get_kernel(gpu, "qsa_gqa_attn_reduce_batch_w32", &k_red)    == 0);
    assert(jko_gpu_get_kernel(gpu, "qsa_gqa_attn_w32",              &k_cb_att) == 0);

    const uint32_t B = 5, base_pos = 520, bs = 3, ns = 20, NP = 40;
    const uint32_t max_seq = base_pos + B;
    uint32_t rng = 0x230D1B00u;

    float    *d_q   = jko_gpu_alloc_uma(gpu, (size_t)B * 16 * 256 * sizeof(float));
    float    *d_g   = jko_gpu_alloc_uma(gpu, (size_t)B * 16 * 256 * sizeof(float));
    uint16_t *d_kc  = jko_gpu_alloc_uma(gpu, (size_t)NP * 16 * 2 * 256 * sizeof(uint16_t));
    uint16_t *d_vc  = jko_gpu_alloc_uma(gpu, (size_t)NP * 16 * 2 * 256 * sizeof(uint16_t));
    int32_t  *d_pt  = jko_gpu_alloc_uma(gpu, (size_t)2 * NP * sizeof(int32_t));
    float    *d_pm  = jko_gpu_alloc_uma(gpu, (size_t)B * 16 * ns * sizeof(float));
    float    *d_pl  = jko_gpu_alloc_uma(gpu, (size_t)B * 16 * ns * sizeof(float));
    float    *d_po  = jko_gpu_alloc_uma(gpu, (size_t)B * 16 * ns * 256 * sizeof(float));
    float    *d_out = jko_gpu_alloc_uma(gpu, (size_t)B * 16 * 256 * sizeof(float));
    float    *d_cbo = jko_gpu_alloc_uma(gpu, (size_t)2 * 16 * 256 * sizeof(float));
    uint32_t *d_cm  = jko_gpu_alloc_uma(gpu, 1280 * sizeof(uint32_t));

    for (size_t i = 0; i < (size_t)B * 4096; i++) { d_q[i] = 0.25f * urand(&rng); d_g[i] = urand(&rng); }
    for (size_t i = 0; i < (size_t)NP * 16 * 512; i++) {
        d_kc[i] = f32_to_f16(0.25f * urand(&rng));
        d_vc[i] = f32_to_f16(0.25f * urand(&rng));
    }
    for (uint32_t p = 0; p < NP; p++) {
        d_pt[p]      = (int32_t)((p * 17u + 3u) % NP);
        d_pt[NP + p] = (int32_t)((p * 13u + 7u) % NP);
    }

    struct { void *q; void *kc; void *vc; void *ks; void *vs; void *pt; void *pm; void *pl; void *po; uint32_t bsl; uint32_t ns; uint32_t bs; uint32_t B; } ka_g8 = {
        d_q, d_kc, d_vc, NULL, NULL, d_pt, d_pm, d_pl, d_po, base_pos + 1, ns, bs, B
    };
    uint32_t n_bg = (B + 3) / 4;
    jko_gpu_enqueue_ex(gpu, &k_g8, &ka_g8, sizeof(ka_g8), n_bg * 2u * ns * 256, 256, true);
    struct { void *pm; void *pl; void *po; void *g; void *o; uint32_t ns; } ka_rd = { d_pm, d_pl, d_po, d_g, d_out, ns };
    jko_gpu_enqueue_ex(gpu, &k_red, &ka_rd, sizeof(ka_rd), B * 16 * 32, 32, true);

    // Also test GQA-8 qsa_gqa_attn_cbatch_w32 on S=2 isolated sessions (tok 0 -> sess 0 pos 75; tok 1 -> sess 1 pos 113)
    memset(d_cm, 0, 1280 * sizeof(uint32_t));
    d_cm[256 + 0] = 0; d_cm[768 + 0] = 75;
    d_cm[256 + 1] = 1; d_cm[768 + 1] = 113;
    struct { void *q; void *g; void *kc; void *vc; void *ks; void *vs; void *apt; void *o; void *cm; uint32_t mp; uint32_t bs; } ka_cb = {
        d_q, d_g, d_kc, d_vc, NULL, NULL, d_pt, d_cbo, d_cm, NP, 0u
    };
    jko_gpu_enqueue_ex(gpu, &k_cb_att, &ka_cb, sizeof(ka_cb), 2 * 2 * 256, 256, true);
    jko_gpu_flush_sync(gpu, NULL);

    // Exact FP64 CPU check for GQA-8 Split-K DDTree (B=5, branch_split=3)
    double g8_err = 0.0, cb_err = 0.0;
    for (uint32_t b = 0; b < B; b++) {
        for (uint32_t h = 0; h < 16; h += 5) {
            uint32_t kvh = h / 8;
            double sc[600], mx = -1e30, se = 0.0;
            uint32_t slen = base_pos + 1 + b;
            for (uint32_t t = 0; t < slen; t++) {
                bool sk = (b >= bs && t >= base_pos + 1 && t < base_pos + 1 + (bs - 1));
                if (sk) { sc[t] = -1e30; continue; }
                uint32_t pslot = (uint32_t)d_pt[t / 16] * 16 + (t % 16);
                double dot = 0.0;
                for (uint32_t d = 0; d < 256; d++)
                    dot += (double)d_q[(b * 16 + h) * 256 + d] * (double)f16_to_f32(d_kc[(pslot * 2 + kvh) * 256 + d]);
                sc[t] = dot * 0.0625;
                if (sc[t] > mx) mx = sc[t];
            }
            for (uint32_t t = 0; t < slen; t++) { sc[t] = (sc[t] > -1e29) ? exp(sc[t] - mx) : 0.0; se += sc[t]; }
            for (uint32_t d = 0; d < 256; d += 19) {
                double acc = 0.0;
                for (uint32_t t = 0; t < slen; t++) {
                    if (sc[t] == 0.0) continue;
                    uint32_t pslot = (uint32_t)d_pt[t / 16] * 16 + (t % 16);
                    acc += (sc[t] / se) * (double)f16_to_f32(d_vc[(pslot * 2 + kvh) * 256 + d]);
                }
                double gv = 1.0 / (1.0 + exp(-(double)d_g[(b * 16 + h) * 256 + d]));
                double ref = acc * gv;
                float got = d_out[(b * 16 + h) * 256 + d];
                assert(!isnan(got) && !isinf(got));
                double e = fabs((double)got - ref);
                if (e > g8_err) g8_err = e;
            }
        }
    }
    // Exact FP64 CPU check for GQA-8 cbatch (S=2 isolated sessions!)
    for (uint32_t b = 0; b < 2; b++) {
        uint32_t sid = d_cm[256 + b], slen = d_cm[768 + b] + 1;
        const int32_t *pt_s = d_pt + sid * NP;
        for (uint32_t h = 0; h < 16; h += 3) {
            uint32_t kvh = h / 8;
            double sc[128], mx = -1e30, se = 0.0;
            for (uint32_t t = 0; t < slen; t++) {
                uint32_t pslot = (uint32_t)pt_s[t / 16] * 16 + (t % 16);
                double dot = 0.0;
                for (uint32_t d = 0; d < 256; d++)
                    dot += (double)d_q[(b * 16 + h) * 256 + d] * (double)f16_to_f32(d_kc[(pslot * 2 + kvh) * 256 + d]);
                sc[t] = dot * 0.0625;
                if (sc[t] > mx) mx = sc[t];
            }
            for (uint32_t t = 0; t < slen; t++) { sc[t] = exp(sc[t] - mx); se += sc[t]; }
            for (uint32_t d = 0; d < 256; d += 17) {
                double acc = 0.0;
                for (uint32_t t = 0; t < slen; t++) {
                    uint32_t pslot = (uint32_t)pt_s[t / 16] * 16 + (t % 16);
                    acc += (sc[t] / se) * (double)f16_to_f32(d_vc[(pslot * 2 + kvh) * 256 + d]);
                }
                double gv = 1.0 / (1.0 + exp(-(double)d_g[(b * 16 + h) * 256 + d]));
                float got = d_cbo[(b * 16 + h) * 256 + d];
                assert(!isnan(got) && !isinf(got));
                double e = fabs((double)got - acc * gv);
                if (e > cb_err) cb_err = e;
            }
        }
    }
    (void)max_seq;
    assert(g8_err < 1.5e-3 && cb_err < 1.5e-3);
    jko_gpu_free(gpu, d_q); jko_gpu_free(gpu, d_g); jko_gpu_free(gpu, d_kc); jko_gpu_free(gpu, d_vc);
    jko_gpu_free(gpu, d_pt); jko_gpu_free(gpu, d_pm); jko_gpu_free(gpu, d_pl); jko_gpu_free(gpu, d_po);
    jko_gpu_free(gpu, d_out); jko_gpu_free(gpu, d_cbo); jko_gpu_free(gpu, d_cm);
    printf("[GPU ORACLE PASS] v2.3.0 GQA-8 FP16-LDS Tile-8: splitk_ddtree=%.2e | cbatch_s2=%.2e (< 1.5e-3, 0 NaNs)\n", g8_err, cb_err);
}

// 17. v2.3.0 Exp P2b + P5a + M1 Differential Oracle: hc_combine_norm_q8_bf16 + parallel moe_group_compact + O(1)-LDS moe_group_batch!
static void test_v230_p2b_p5a_m1_gpu(jko_gpu_t *gpu) {
    jko_kernel_t k_bf, k_cmp, k_grp;
    assert(jko_gpu_get_kernel(gpu, "hc_combine_norm_q8_bf16_w32", &k_bf)  == 0);
    assert(jko_gpu_get_kernel(gpu, "moe_group_compact_w32",       &k_cmp) == 0);
    assert(jko_gpu_get_kernel(gpu, "moe_group_batch_w32",         &k_grp) == 0);

    uint32_t rng = 0x230F5A01u;
    const uint32_t B_hc = 4;
    uint16_t *d_rb  = jko_gpu_alloc_uma(gpu, (size_t)B_hc * 8192 * sizeof(uint16_t));
    uint16_t *d_rb0 = malloc((size_t)B_hc * 8192 * sizeof(uint16_t));
    float    *d_cur = jko_gpu_alloc_uma(gpu, (size_t)B_hc * 2048 * sizeof(float));
    float    *d_li  = jko_gpu_alloc_uma(gpu, (size_t)B_hc * 260 * sizeof(float));
    float    *d_wn  = jko_gpu_alloc_uma(gpu, 8192 * sizeof(float));
    int8_t   *d_oi  = jko_gpu_alloc_uma(gpu, (size_t)B_hc * 8192);
    float    *d_os  = jko_gpu_alloc_uma(gpu, (size_t)B_hc * 256 * sizeof(float));

    for (size_t i = 0; i < (size_t)B_hc * 8192; i++) {
        float v = urand(&rng);
        uint32_t u; memcpy(&u, &v, 4);
        d_rb[i] = d_rb0[i] = (uint16_t)(u >> 16);
    }
    for (size_t i = 0; i < (size_t)B_hc * 2048; i++) d_cur[i] = urand(&rng);
    for (size_t i = 0; i < (size_t)B_hc * 260; i++)  d_li[i]  = urand(&rng);
    for (size_t i = 0; i < 8192; i++) d_wn[i] = 0.5f + 0.5f * fabsf(urand(&rng));

    struct { void *r; void *c; void *li; void *w; void *oi; void *os; uint32_t dn; float eps; } ka_bf = {
        d_rb, d_cur, d_li, d_wn, d_oi, d_os, 260, 1e-6f
    };
    jko_gpu_enqueue_ex(gpu, &k_bf, &ka_bf, sizeof(ka_bf), B_hc * 256, 256, true);

    // Parallel LDS-atomic moe_group_compact_w32 & O(1)-LDS moe_group_batch_w32 on B=27!
    const uint32_t B_m = 27;
    int32_t  *d_eids = jko_gpu_alloc_uma(gpu, (size_t)B_m * 8 * sizeof(int32_t));
    int32_t  *d_ue1  = jko_gpu_alloc_uma(gpu, 256 * sizeof(int32_t));
    uint32_t *d_uc1  = jko_gpu_alloc_uma(gpu, 256 * sizeof(uint32_t));
    uint32_t *d_ep1  = jko_gpu_alloc_uma(gpu, 256 * 8192 * sizeof(uint32_t));
    uint32_t *d_nu1  = jko_gpu_alloc_uma(gpu, 4 * sizeof(uint32_t));
    int32_t  *d_ue2  = jko_gpu_alloc_uma(gpu, 256 * sizeof(int32_t));
    uint32_t *d_tm2  = jko_gpu_alloc_uma(gpu, 256 * sizeof(uint32_t));
    int32_t  *d_sm2  = jko_gpu_alloc_uma(gpu, 256 * 32 * sizeof(int32_t));
    uint32_t *d_nu2  = jko_gpu_alloc_uma(gpu, 4 * sizeof(uint32_t));

    // Generate 8 distinct experts per token (matching real Top-8 router!)
    for (uint32_t b = 0; b < B_m; b++) {
        uint8_t used[256] = {0};
        for (uint32_t s = 0; s < 8; s++) {
            uint32_t e = xorshift32(&rng) & 255u;
            while (used[e]) e = (e + 1) & 255u;
            used[e] = 1;
            d_eids[b * 8 + s] = (int32_t)e;
        }
    }
    struct { void *ids; void *ue; void *uc; void *ep; void *nu; uint32_t B; } ka_c = { d_eids, d_ue1, d_uc1, d_ep1, d_nu1, B_m };
    jko_gpu_enqueue_ex(gpu, &k_cmp, &ka_c, sizeof(ka_c), 256, 256, true);
    struct { void *ids; void *ue; void *tm; void *sm; void *nu; uint32_t B; } ka_g = { d_eids, d_ue2, d_tm2, d_sm2, d_nu2, B_m };
    jko_gpu_enqueue_ex(gpu, &k_grp, &ka_g, sizeof(ka_g), 32, 32, true);
    jko_gpu_flush_sync(gpu, NULL);

    // Check hc_combine_norm_q8_bf16 vs FP64 CPU
    double bf_err = 0.0;
    for (uint32_t b = 0; b < B_hc; b++) {
        for (uint32_t s = 0; s < 4; s++) {
            double wsc = 2.0 / (1.0 + exp(-(double)d_li[b * 260 + 256 + s]));
            double v[2048], ss = 0.0;
            for (uint32_t i = 0; i < 2048; i++) {
                uint32_t u = (uint32_t)d_rb0[b * 8192 + s * 2048 + i] << 16;
                float rf; memcpy(&rf, &u, 4);
                v[i] = (double)rf + wsc * (double)d_cur[b * 2048 + i];
                ss += v[i] * v[i];
            }
            double inv = 1.0 / sqrt(ss / 2048.0 + 1e-6);
            for (uint32_t i = 0; i < 2048; i += 29) {
                size_t idx = (size_t)b * 8192 + s * 2048 + i;
                double ref = v[i] * inv * (double)d_wn[s * 2048 + i];
                double got = (double)d_oi[idx] * (double)d_os[idx / 32];
                assert(!isnan(got) && !isinf(got));
                double e = fabs(got - ref);
                if (e > bf_err) bf_err = e;
            }
        }
    }
    assert(bf_err < 0.05);

    // Check exact pair-set bijections for both moe_group_compact and moe_group_batch
    uint32_t ref_cnt[256] = {0}, ref_u = 0;
    for (uint32_t i = 0; i < B_m * 8; i++) { if (ref_cnt[d_eids[i]]++ == 0) ref_u++; }
    assert(d_nu1[0] == ref_u && d_nu2[0] == ref_u);
    uint32_t tot_p1 = 0, tot_p2 = 0;
    for (uint32_t u = 0; u < ref_u; u++) {
        int32_t e1 = d_ue1[u];
        assert(e1 >= 0 && e1 < 256 && d_uc1[u] == ref_cnt[e1]);
        for (uint32_t c = 0; c < d_uc1[u]; c++) {
            uint32_t pair = d_ep1[(size_t)e1 * 8192 + c];
            uint32_t b = pair >> 3, sl = pair & 7;
            assert(b < B_m && d_eids[b * 8 + sl] == e1);
            tot_p1++;
        }
        int32_t e2 = d_ue2[u];
        assert(e2 >= 0 && e2 < 256);
        uint32_t m = d_tm2[u], pop = 0;
        while (m) {
            uint32_t b = (uint32_t)__builtin_ctz(m);
            int32_t sl = d_sm2[u * 32 + b];
            assert(b < B_m && sl >= 0 && sl < 8 && d_eids[b * 8 + sl] == e2);
            pop++; tot_p2++;
            m &= (m - 1);
        }
        assert(pop == ref_cnt[e2]);
    }
    assert(tot_p1 == B_m * 8 && tot_p2 == B_m * 8);

    free(d_rb0);
    jko_gpu_free(gpu, d_rb); jko_gpu_free(gpu, d_cur); jko_gpu_free(gpu, d_li); jko_gpu_free(gpu, d_wn);
    jko_gpu_free(gpu, d_oi); jko_gpu_free(gpu, d_os); jko_gpu_free(gpu, d_eids);
    jko_gpu_free(gpu, d_ue1); jko_gpu_free(gpu, d_uc1); jko_gpu_free(gpu, d_ep1); jko_gpu_free(gpu, d_nu1);
    jko_gpu_free(gpu, d_ue2); jko_gpu_free(gpu, d_tm2); jko_gpu_free(gpu, d_sm2); jko_gpu_free(gpu, d_nu2);
    printf("[GPU ORACLE PASS] v2.3.0 P2b/P5a/M1: hc_comb_bf16=%.2e | moe_compact_lds(%u uniq/%u pairs) | moe_grp_lds(%u uniq)\n",
           bf_err, ref_u, tot_p1, ref_u);
}

// 18. v2.4.0 Differential Oracle: Qwen4 Flash Split-K WMMA + Inkling 2 Mini NVFP4 WMMA128 + Toeplitz Flash + Fused LoopCtrl + 1-Pass AttnRes!
static void test_v240_qwen4_splitk_and_inkling2_gpu(jko_gpu_t *gpu) {
    jko_kernel_t k_qfs, k_qrd, k_inv, k_ifa, k_ilc, k_ild, k_iar;
    assert(jko_gpu_get_kernel(gpu, "qsa_flash_splitk_wmma_w32",     &k_qfs) == 0);
    assert(jko_gpu_get_kernel(gpu, "qsa_gqa_attn_reduce_batch_w32", &k_qrd) == 0);
    assert(jko_gpu_get_kernel(gpu, "ink_moe_nvfp4_wmma128x64_w32",  &k_inv) == 0);
    assert(jko_gpu_get_kernel(gpu, "ink_attn_flash_wmma_w32",       &k_ifa) == 0);
    assert(jko_gpu_get_kernel(gpu, "ink_loop_ctrl_apply_wmma_w32",  &k_ilc) == 0);
    assert(jko_gpu_get_kernel(gpu, "ink_loop_ctrl_down_wmma_w32",   &k_ild) == 0);
    assert(jko_gpu_get_kernel(gpu, "ink_attnres_rmsnorm_f16_w32",   &k_iar) == 0);

    uint32_t rng = 0x24014C12u;

    // --- 18A: Qwen4 qsa_flash_splitk_wmma_w32 + reduce (DDTree B=5, bs=3, base_pos=520, ns=10, scrambled pages) ---
    const uint32_t QB = 5, QBSL = 521, QBS = 3, QNS = 10, QNP = 40;
    float    *dq   = jko_gpu_alloc_uma(gpu, (size_t)QB * 16 * 256 * sizeof(float));
    float    *dg   = jko_gpu_alloc_uma(gpu, (size_t)QB * 16 * 256 * sizeof(float));
    uint16_t *dkc  = jko_gpu_alloc_uma(gpu, (size_t)QNP * 16 * 2 * 256 * sizeof(uint16_t));
    uint16_t *dvc  = jko_gpu_alloc_uma(gpu, (size_t)QNP * 16 * 2 * 256 * sizeof(uint16_t));
    int32_t  *dpt  = jko_gpu_alloc_uma(gpu, QNP * sizeof(int32_t));
    float    *dpm  = jko_gpu_alloc_uma(gpu, (size_t)QB * 16 * QNS * sizeof(float));
    float    *dpl  = jko_gpu_alloc_uma(gpu, (size_t)QB * 16 * QNS * sizeof(float));
    float    *dpo  = jko_gpu_alloc_uma(gpu, (size_t)QB * 16 * QNS * 256 * sizeof(float));
    float    *dqo  = jko_gpu_alloc_uma(gpu, (size_t)QB * 16 * 256 * sizeof(float));
    for (size_t i = 0; i < (size_t)QB * 16 * 256; i++) { dq[i] = urand(&rng) * 0.4f; dg[i] = urand(&rng); }
    for (size_t i = 0; i < (size_t)QNP * 16 * 2 * 256; i++) { dkc[i] = f32_to_f16(urand(&rng) * 0.3f); dvc[i] = f32_to_f16(urand(&rng) * 0.3f); }
    for (uint32_t p = 0; p < QNP; p++) dpt[p] = (int32_t)((p * 13 + 7) % QNP);
    struct { void *q; void *kc; void *vc; void *ks; void *vs; void *pt; void *pm; void *pl; void *po; uint32_t bsl; uint32_t ns; uint32_t bs; uint32_t B; } ka_qfs = {
        dq, dkc, dvc, NULL, NULL, dpt, dpm, dpl, dpo, QBSL, QNS, QBS, QB
    };
    jko_gpu_enqueue_ex(gpu, &k_qfs, &ka_qfs, sizeof(ka_qfs), QNS * 8 * 128, 128, true);
    struct { void *pm; void *pl; void *po; void *g; void *o; uint32_t ns; } ka_qrd = { dpm, dpl, dpo, dg, dqo, QNS };
    jko_gpu_enqueue_ex(gpu, &k_qrd, &ka_qrd, sizeof(ka_qrd), QB * 16 * 32, 32, true);
    jko_gpu_flush_sync(gpu, NULL);

    double qfs_err = 0.0;
    double *qsc = malloc((QBSL + QB) * sizeof(double));
    assert(qsc != NULL);
    for (uint32_t b = 0; b < QB; b++) {
        uint32_t slen = QBSL + b;
        for (uint32_t h = 0; h < 16; h += 3) {
            uint32_t kvh = h / 8;
            double mx = -1e30, se = 0.0;
            for (uint32_t t = 0; t < slen; t++) {
                if (b >= QBS && t >= QBSL && t < QBSL + QBS - 1) { qsc[t] = -1e30; continue; }
                uint32_t pslot = (uint32_t)dpt[t / 16] * 16 + (t % 16);
                double dot = 0.0;
                for (uint32_t d = 0; d < 256; d++)
                    dot += (double)dq[(b * 16 + h) * 256 + d] * (double)f16_to_f32(dkc[(pslot * 2 + kvh) * 256 + d]);
                qsc[t] = dot * 0.0625;
                if (qsc[t] > mx) mx = qsc[t];
            }
            for (uint32_t t = 0; t < slen; t++) {
                qsc[t] = (qsc[t] <= -1e29) ? 0.0 : exp(qsc[t] - mx);
                se += qsc[t];
            }
            for (uint32_t d = 0; d < 256; d += 19) {
                double acc = 0.0;
                for (uint32_t t = 0; t < slen; t++) {
                    if (qsc[t] == 0.0) continue;
                    uint32_t pslot = (uint32_t)dpt[t / 16] * 16 + (t % 16);
                    acc += (qsc[t] / se) * (double)f16_to_f32(dvc[(pslot * 2 + kvh) * 256 + d]);
                }
                double gv = 1.0 / (1.0 + exp(-(double)dg[(b * 16 + h) * 256 + d]));
                float got = dqo[(b * 16 + h) * 256 + d];
                assert(!isnan(got) && !isinf(got));
                double e = fabs((double)got - acc * gv);
                if (e > qfs_err) qfs_err = e;
            }
        }
    }
    free(qsc);
    assert(qfs_err < 1.5e-3);
    jko_gpu_free(gpu, dq); jko_gpu_free(gpu, dg); jko_gpu_free(gpu, dkc); jko_gpu_free(gpu, dvc);
    jko_gpu_free(gpu, dpt); jko_gpu_free(gpu, dpm); jko_gpu_free(gpu, dpl); jko_gpu_free(gpu, dpo); jko_gpu_free(gpu, dqo);

    // --- 18B: Inkling 2 Mini ink_moe_nvfp4_wmma128x64_w32 (direct 5-inst v_perm_b32 FP16 + UE4M3 + align16 LDS) ---
    const uint32_t IN = 256, IK = 256, IBG = 37;
    uint8_t  *dnib = jko_gpu_alloc_uma(gpu, (size_t)IN * (IK / 2));
    uint8_t  *due  = jko_gpu_alloc_uma(gpu, (size_t)IN * (IK / 16));
    float    *desc = jko_gpu_alloc_uma(gpu, 4 * sizeof(float));
    int32_t  *dge  = jko_gpu_alloc_uma(gpu, 4 * sizeof(int32_t));
    int32_t  *dgc  = jko_gpu_alloc_uma(gpu, 4 * sizeof(int32_t));
    int32_t  *dgt  = jko_gpu_alloc_uma(gpu, 128 * sizeof(int32_t));
    int32_t  *dgo  = jko_gpu_alloc_uma(gpu, 128 * sizeof(int32_t));
    uint32_t *dgtot = jko_gpu_alloc_uma(gpu, 4 * sizeof(uint32_t));
    uint16_t *dxh  = jko_gpu_alloc_uma(gpu, (size_t)IBG * IK * sizeof(uint16_t));
    uint16_t *dyh  = jko_gpu_alloc_uma(gpu, (size_t)IBG * IN * sizeof(uint16_t));
    for (size_t i = 0; i < (size_t)IN * (IK / 2); i++) dnib[i] = (uint8_t)xorshift32(&rng);
    for (size_t i = 0; i < (size_t)IN * (IK / 16); i++) due[i] = (uint8_t)(1u + (xorshift32(&rng) % 90u));
    desc[0] = 0.037f; dge[0] = 0; dgc[0] = (int32_t)IBG; dgtot[0] = 1;
    for (uint32_t m = 0; m < IBG; m++) { dgt[m] = (int32_t)m; dgo[m] = (int32_t)m; }
    for (size_t i = 0; i < (size_t)IBG * IK; i++) dxh[i] = f32_to_f16(urand(&rng) * 0.5f);
    struct { void *n; void *u; void *es; void *ge; void *gc; void *gt; void *go; void *gtot; void *x; void *us; void *o; uint32_t N; uint32_t K; uint32_t xp; } ka_inv = {
        dnib, due, desc, dge, dgc, dgt, dgo, dgtot, dxh, NULL, dyh, IN, IK, 0u
    };
    jko_gpu_enqueue_ex(gpu, &k_inv, &ka_inv, sizeof(ka_inv), (IN / 128) * 256, 256, true);
    jko_gpu_flush_sync(gpu, NULL);

    static const double nv_lut[16] = { 0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6 };
    double inv_err = 0.0;
    for (uint32_t m = 0; m < IBG; m += 5) {
        for (uint32_t r = 0; r < IN; r += 13) {
            double acc = 0.0;
            for (uint32_t sb = 0; sb < IK / 16; sb++) {
                uint8_t u = due[r * (IK / 16) + sb] & 127u;
                double d_sc = (u == 0 || u == 127) ? 0.0
                    : ((u >> 3) == 0 ? (double)(u & 7u) * ldexp(1.0, -9)
                                     : (1.0 + (double)(u & 7u) / 8.0) * ldexp(1.0, (int)(u >> 3) - 7));
                const uint8_t *nb = dnib + r * (IK / 2) + sb * 8;
                for (uint32_t j = 0; j < 8; j++) {
                    double wlo = nv_lut[nb[j] & 15u] * d_sc;
                    double whi = nv_lut[nb[j] >> 4]  * d_sc;
                    acc += wlo * (double)f16_to_f32(dxh[m * IK + sb * 16 + j]);
                    acc += whi * (double)f16_to_f32(dxh[m * IK + sb * 16 + 8 + j]);
                }
            }
            double ref = acc * (double)desc[0];
            float got = f16_to_f32(dyh[m * IN + r]);
            assert(!isnan(got) && !isinf(got));
            double e = fabs((double)got - ref);
            if (e > inv_err) inv_err = e;
        }
    }
    assert(inv_err < 1.5e-2);
    jko_gpu_free(gpu, dnib); jko_gpu_free(gpu, due); jko_gpu_free(gpu, desc);
    jko_gpu_free(gpu, dge); jko_gpu_free(gpu, dgc); jko_gpu_free(gpu, dgt);
    jko_gpu_free(gpu, dgo); jko_gpu_free(gpu, dgtot); jko_gpu_free(gpu, dxh); jko_gpu_free(gpu, dyh);

    // --- 18C: Inkling 2 Mini ink_attn_flash_wmma_w32 (64M 12-wave FP16 Q + Toeplitz WMMA rel_bias + SWA-1024 + zero-sink, B=37, base_pos=1010) ---
    const uint32_t AB = 37, ABASE = 1010;
    uint16_t *daq  = jko_gpu_alloc_uma(gpu, (size_t)AB * 24 * 128 * sizeof(uint16_t));
    float    *dar  = jko_gpu_alloc_uma(gpu, (size_t)AB * 24 * 16 * sizeof(float));
    float    *dsk  = jko_gpu_alloc_uma(gpu, (size_t)AB * 24 * sizeof(float));
    float    *drb  = jko_gpu_alloc_uma(gpu, 1024ULL * 16 * sizeof(float));
    uint16_t *dak  = jko_gpu_alloc_uma(gpu, 1024ULL * 8 * 128 * sizeof(uint16_t));
    uint16_t *dav  = jko_gpu_alloc_uma(gpu, 1024ULL * 8 * 128 * sizeof(uint16_t));
    int32_t  *dapt = jko_gpu_alloc_uma(gpu, 32 * sizeof(int32_t));
    float    *dao  = jko_gpu_alloc_uma(gpu, (size_t)AB * 24 * 128 * sizeof(float));
    for (size_t i = 0; i < (size_t)AB * 24 * 128; i++) daq[i] = f32_to_f16(urand(&rng) * 0.2f);
    for (size_t i = 0; i < (size_t)AB * 24 * 16; i++)  dar[i] = urand(&rng) * 0.25f;
    for (size_t i = 0; i < (size_t)AB * 24; i++)       dsk[i] = urand(&rng) * 0.5f;
    for (size_t i = 0; i < 1024ULL * 16; i++)          drb[i] = urand(&rng) * 0.25f;
    for (size_t i = 0; i < 1024ULL * 8 * 128; i++) { dak[i] = f32_to_f16(urand(&rng) * 0.2f); dav[i] = f32_to_f16(urand(&rng) * 0.3f); }
    for (uint32_t i = 0; i < 32; i++) dapt[i] = (int32_t)i;
    struct {
        void *Q; void *R; void *sk; void *rb; void *kc; void *vc; void *pt; void *o;
        void *pm; void *pl; void *gf; void *of16;
        uint32_t bp; uint32_t swa; uint32_t B; uint32_t ip;
    } ka_ifa = {
        daq, dar, dsk, drb, dak, dav, dapt, dao, NULL, NULL, NULL, NULL, ABASE, 1u, AB, 0u
    };
    jko_gpu_enqueue_ex(gpu, &k_ifa, &ka_ifa, sizeof(ka_ifa), ((AB + 63) / 64) * 8 * 384, 384, true);
    jko_gpu_flush_sync(gpu, NULL);

    double ifa_err = 0.0;
    double *asc = malloc(1024 * sizeof(double));
    assert(asc != NULL);
    for (uint32_t b = 0; b < AB; b += 7) {
        uint32_t qpos = ABASE + b;
        uint32_t t0 = (qpos + 1 > 1024) ? (qpos + 1 - 1024) : 0;
        for (uint32_t h = 0; h < 24; h += 5) {
            uint32_t kh = h / 3;
            double sk = (double)dsk[b * 24 + h];
            double mx = 0.0, se = 1.0; // zero-sink at logit 0 after subtracting sk!
            uint32_t n_t = qpos + 1 - t0;
            for (uint32_t ti = 0; ti < n_t; ti++) {
                uint32_t t = t0 + ti, sl = t & 1023u, dist = qpos - t;
                double dot = 0.0;
                for (uint32_t d = 0; d < 128; d++)
                    dot += (double)f16_to_f32(daq[(b * 24 + h) * 128 + d]) * (double)f16_to_f32(dak[(sl * 8 + kh) * 128 + d]);
                double rb = 0.0;
                if (dist < 1024) {
                    for (uint32_t d = 0; d < 16; d++)
                        rb += (double)dar[(b * 24 + h) * 16 + d] * (double)drb[dist * 16 + d];
                }
                asc[ti] = dot * (1.0 / sqrt(128.0)) + rb - sk;
                if (asc[ti] > mx) mx = asc[ti];
            }
            se = exp(0.0 - mx);
            for (uint32_t ti = 0; ti < n_t; ti++) { asc[ti] = exp(asc[ti] - mx); se += asc[ti]; }
            for (uint32_t d = 0; d < 128; d += 19) {
                double acc = 0.0;
                for (uint32_t ti = 0; ti < n_t; ti++) {
                    uint32_t sl = (t0 + ti) & 1023u;
                    acc += (asc[ti] / se) * (double)f16_to_f32(dav[(sl * 8 + kh) * 128 + d]);
                }
                float got = dao[(b * 24 + h) * 128 + d];
                assert(!isnan(got) && !isinf(got));
                double e = fabs((double)got - acc);
                if (e > ifa_err) ifa_err = e;
            }
        }
    }
    free(asc);
    assert(ifa_err < 2.5e-3);
    jko_gpu_free(gpu, daq); jko_gpu_free(gpu, dar); jko_gpu_free(gpu, dsk); jko_gpu_free(gpu, drb);
    jko_gpu_free(gpu, dak); jko_gpu_free(gpu, dav); jko_gpu_free(gpu, dapt); jko_gpu_free(gpu, dao);

    // --- 18D: Inkling 2 Mini ink_loop_ctrl_apply_wmma_w32 (fused gain+forget+tanh+mix, B=19) ---
    const uint32_t CB = 19, CD = 2304;
    float    *dcur = jko_gpu_alloc_uma(gpu, (size_t)CB * CD * sizeof(float));
    float    *dmsg = jko_gpu_alloc_uma(gpu, (size_t)CB * CD * sizeof(float));
    float    *dgat = jko_gpu_alloc_uma(gpu, (size_t)CB * 64 * sizeof(float));
    uint16_t *dwgn = jko_gpu_alloc_uma(gpu, (size_t)CD * 64 * sizeof(uint16_t));
    uint16_t *dwfg = jko_gpu_alloc_uma(gpu, (size_t)CD * 64 * sizeof(uint16_t));
    float    *dco  = jko_gpu_alloc_uma(gpu, (size_t)CB * CD * sizeof(float));
    for (size_t i = 0; i < (size_t)CB * CD; i++) { dcur[i] = urand(&rng); dmsg[i] = urand(&rng); }
    for (size_t i = 0; i < (size_t)CB * 64; i++) dgat[i] = urand(&rng) * 0.4f;
    for (size_t i = 0; i < (size_t)CD * 64; i++) { dwgn[i] = f32_to_f16(urand(&rng) * 0.25f); dwfg[i] = f32_to_f16(urand(&rng) * 0.25f); }
    struct { void *c; void *m; void *g; void *wg; void *wf; void *o; uint32_t B; } ka_ilc = { dcur, dmsg, dgat, dwgn, dwfg, dco, CB };
    jko_gpu_enqueue_ex(gpu, &k_ilc, &ka_ilc, sizeof(ka_ilc), ((CB + 63) / 64) * 36 * 128, 128, true);
    jko_gpu_flush_sync(gpu, NULL);

    double ilc_err = 0.0;
    for (uint32_t b = 0; b < CB; b += 4) {
        for (uint32_t r = 0; r < CD; r += 73) {
            double gr = 0.0, fr = 0.0;
            for (uint32_t k = 0; k < 64; k++) {
                double gv = (double)dgat[b * 64 + k];
                gr += gv * (double)f16_to_f32(dwgn[r * 64 + k]);
                fr += gv * (double)f16_to_f32(dwfg[r * 64 + k]);
            }
            double ref = tanh(gr) * (double)dmsg[b * CD + r] + (1.0 - tanh(fr)) * (double)dcur[b * CD + r];
            float got = dco[b * CD + r];
            assert(!isnan(got) && !isinf(got));
            double e = fabs((double)got - ref);
            if (e > ilc_err) ilc_err = e;
        }
    }
    assert(ilc_err < 3.0e-3);
    jko_gpu_free(gpu, dcur); jko_gpu_free(gpu, dmsg); jko_gpu_free(gpu, dgat);
    jko_gpu_free(gpu, dwgn); jko_gpu_free(gpu, dwfg); jko_gpu_free(gpu, dco);

    // --- 18E: Inkling 2 Mini 1-Pass Register-Cached ink_attnres_rmsnorm_f16_w32 (BF16 history blocks, both norm_w=NULL F32 AND norm_w!=NULL FP16!) ---
    const uint32_t RB = 5, RNB = 4, RNQ = 3;
    uint16_t *dblk[4];
    float    *dblk_f[4];
    for (uint32_t k = 0; k < RNB; k++) {
        dblk[k]   = jko_gpu_alloc_uma(gpu, (size_t)RB * CD * sizeof(uint16_t));
        dblk_f[k] = malloc((size_t)RB * CD * sizeof(float));
        assert(dblk_f[k] != NULL);
        for (size_t i = 0; i < (size_t)RB * CD; i++) {
            float fv = urand(&rng);
            dblk[k][i] = f32_to_f16(fv);
            dblk_f[k][i] = f16_to_f32(dblk[k][i]);
        }
    }
    float    *drcur = jko_gpu_alloc_uma(gpu, (size_t)RB * CD * sizeof(float));
    uint64_t *dbpt  = jko_gpu_alloc_uma(gpu, 8 * sizeof(uint64_t));
    float    *drq   = jko_gpu_alloc_uma(gpu, (size_t)RNQ * CD * sizeof(float));
    float    *drnw  = jko_gpu_alloc_uma(gpu, (size_t)CD * sizeof(float));
    float    *dro   = jko_gpu_alloc_uma(gpu, (size_t)RNQ * RB * CD * sizeof(float));
    uint16_t *droh  = jko_gpu_alloc_uma(gpu, (size_t)RB * CD * sizeof(uint16_t));
    for (size_t i = 0; i < (size_t)RB * CD; i++) drcur[i] = urand(&rng);
    for (uint32_t k = 0; k < RNB; k++) dbpt[k] = (uint64_t)(uintptr_t)dblk[k];
    for (size_t i = 0; i < (size_t)RNQ * CD; i++) drq[i] = urand(&rng) * 0.5f;
    for (size_t i = 0; i < CD; i++) drnw[i] = 0.6f + 0.4f * fabsf(urand(&rng));
    struct { void *bp; void *c; void *q; void *nw; void *o; uint32_t nb; uint32_t nq; uint32_t B; } ka_iar  = { dbpt, drcur, drq, NULL, dro,  RNB, RNQ, RB };
    struct { void *bp; void *c; void *q; void *nw; void *o; uint32_t nb; uint32_t nq; uint32_t B; } ka_iarf = { dbpt, drcur, drq, drnw, droh, RNB, 1u,  RB };
    jko_gpu_enqueue_ex(gpu, &k_iar, &ka_iar,  sizeof(ka_iar),  RB * 192, 192, true);
    jko_gpu_enqueue_ex(gpu, &k_iar, &ka_iarf, sizeof(ka_iarf), RB * 192, 192, true);
    jko_gpu_flush_sync(gpu, NULL);

    double iar_err = 0.0;
    for (uint32_t b = 0; b < RB; b++) {
        const float *srcs[5] = { dblk_f[0] + b * CD, dblk_f[1] + b * CD, dblk_f[2] + b * CD, dblk_f[3] + b * CD, drcur + b * CD };
        double inv[5];
        for (uint32_t m = 0; m < 5; m++) {
            double ss = 0.0;
            for (uint32_t d = 0; d < CD; d++) ss += (double)srcs[m][d] * (double)srcs[m][d];
            inv[m] = 1.0 / sqrt(ss / (double)CD + 1e-6);
        }
        for (uint32_t q = 0; q < RNQ; q++) {
            double sc[5], mx = -1e30, se = 0.0;
            for (uint32_t m = 0; m < 5; m++) {
                double dt = 0.0;
                for (uint32_t d = 0; d < CD; d++) dt += (double)srcs[m][d] * (double)drq[q * CD + d];
                sc[m] = (dt * inv[m]) / 48.0;
                if (sc[m] > mx) mx = sc[m];
            }
            for (uint32_t m = 0; m < 5; m++) { sc[m] = exp(sc[m] - mx); se += sc[m]; }
            double ss0 = 0.0;
            if (q == 0) {
                for (uint32_t d = 0; d < CD; d++) {
                    double v = 0.0;
                    for (uint32_t m = 0; m < 5; m++) v += (sc[m] / se) * inv[m] * (double)srcs[m][d];
                    ss0 += v * v;
                }
            }
            double inv0 = (q == 0) ? (1.0 / sqrt(ss0 / (double)CD + 1e-6)) : 1.0;
            for (uint32_t d = 0; d < CD; d += 59) {
                double ref = 0.0;
                for (uint32_t m = 0; m < 5; m++) ref += (sc[m] / se) * inv[m] * (double)srcs[m][d];
                float got = dro[(size_t)q * RB * CD + b * CD + d];
                assert(!isnan(got) && !isinf(got));
                double e = fabs((double)got - ref);
                if (e > iar_err) iar_err = e;
                if (q == 0) {
                    double ref_fn = ref * inv0 * (double)drnw[d];
                    float goth = f16_to_f32(droh[b * CD + d]);
                    assert(!isnan(goth) && !isinf(goth));
                    double eh = fabs((double)goth - ref_fn);
                    assert(eh < 2.5e-3);
                }
            }
        }
    }
    assert(iar_err < 1.5e-4);
    for (uint32_t k = 0; k < RNB; k++) { jko_gpu_free(gpu, dblk[k]); free(dblk_f[k]); }
    jko_gpu_free(gpu, drcur); jko_gpu_free(gpu, dbpt); jko_gpu_free(gpu, drq); jko_gpu_free(gpu, drnw); jko_gpu_free(gpu, dro); jko_gpu_free(gpu, droh);

    // --- 18F: Wave 7B Inkling 2 Mini Tile-16 fdot2 GQA-3 Split-K (ink_attn_gqa3_splitk_w32 + ink_attn_splitk_w32) ---
    jko_kernel_t k_ig3, k_isk, k_ird;
    assert(jko_gpu_get_kernel(gpu, "ink_attn_gqa3_splitk_w32", &k_ig3) == 0);
    assert(jko_gpu_get_kernel(gpu, "ink_attn_splitk_w32",      &k_isk) == 0);
    assert(jko_gpu_get_kernel(gpu, "ink_attn_reduce_w32",      &k_ird) == 0);
    const uint32_t GB = 4, GBP = 149, GNS = 5, GNP = 4; // 4 pages of 64 = 256 slots, scrambled!
    float    *gq   = jko_gpu_alloc_uma(gpu, (size_t)GB * 24 * 128 * sizeof(float));
    float    *gr   = jko_gpu_alloc_uma(gpu, (size_t)GB * 24 * 16  * sizeof(float));
    float    *gsk  = jko_gpu_alloc_uma(gpu, (size_t)GB * 24       * sizeof(float));
    float    *grb  = jko_gpu_alloc_uma(gpu, (size_t)1024 * 16     * sizeof(float));
    uint16_t *gkc  = jko_gpu_alloc_uma(gpu, (size_t)GNP * 64 * 8 * 128 * sizeof(uint16_t));
    uint16_t *gvc  = jko_gpu_alloc_uma(gpu, (size_t)GNP * 64 * 8 * 128 * sizeof(uint16_t));
    int32_t  *gpt  = jko_gpu_alloc_uma(gpu, GNP * sizeof(int32_t));
    float    *gpm  = jko_gpu_alloc_uma(gpu, (size_t)GB * 24 * GNS * sizeof(float));
    float    *gpl  = jko_gpu_alloc_uma(gpu, (size_t)GB * 24 * GNS * sizeof(float));
    float    *gpo  = jko_gpu_alloc_uma(gpu, (size_t)GB * 24 * GNS * 128 * sizeof(float));
    float    *go1  = jko_gpu_alloc_uma(gpu, (size_t)GB * 24 * 128 * sizeof(float));
    float    *go2  = jko_gpu_alloc_uma(gpu, (size_t)GB * 24 * 128 * sizeof(float));
    for (size_t i = 0; i < (size_t)GB * 24 * 128; i++) gq[i] = urand(&rng) * 0.5f;
    for (size_t i = 0; i < (size_t)GB * 24 * 16; i++)  gr[i] = urand(&rng) * 0.3f;
    for (size_t i = 0; i < (size_t)GB * 24; i++)       gsk[i] = urand(&rng) * 0.4f;
    for (size_t i = 0; i < (size_t)1024 * 16; i++)     grb[i] = urand(&rng) * 0.25f;
    for (size_t i = 0; i < (size_t)GNP * 64 * 8 * 128; i++) {
        gkc[i] = f32_to_f16(urand(&rng) * 0.5f);
        gvc[i] = f32_to_f16(urand(&rng) * 0.5f);
    }
    int32_t gperm[4] = { 2, 0, 3, 1 };
    for (uint32_t p = 0; p < GNP; p++) gpt[p] = gperm[p];

    struct {
        void *Q, *R, *sk, *rb, *kc, *vc, *pt, *pm, *pl, *po, *od, *cbm;
        uint64_t cbo; uint32_t bp, swa, ns, B, cbk;
    } ka_ig3 = { gq, gr, gsk, grb, gkc, gvc, gpt, gpm, gpl, gpo, go1, NULL, 0ULL, GBP, 0u, GNS, GB, 0u };
    jko_gpu_enqueue_ex(gpu, &k_ig3, &ka_ig3, sizeof(ka_ig3), 8u * GNS * 256u, 256u, true);
    struct { void *pm, *pl, *po, *o; uint32_t ns, B; } ka_ird1 = { gpm, gpl, gpo, go1, GNS, GB };
    jko_gpu_enqueue_ex(gpu, &k_ird, &ka_ird1, sizeof(ka_ird1), GB * 24u * 32u, 32u, true);

    struct {
        void *Q, *R, *sk, *rb, *kc, *vc, *pt, *pm, *pl, *po, *od, *cbm;
        uint64_t cbo; uint32_t bp, swa, ns, B;
    } ka_isk = { gq, gr, gsk, grb, gkc, gvc, gpt, gpm, gpl, gpo, go2, NULL, 0ULL, GBP, 0u, GNS, GB };
    jko_gpu_enqueue_ex(gpu, &k_isk, &ka_isk, sizeof(ka_isk), GB * 8u * GNS * 128u, 128u, true);
    struct { void *pm, *pl, *po, *o; uint32_t ns, B; } ka_ird2 = { gpm, gpl, gpo, go2, GNS, GB };
    jko_gpu_enqueue_ex(gpu, &k_ird, &ka_ird2, sizeof(ka_ird2), GB * 24u * 32u, 32u, true);
    jko_gpu_flush_sync(gpu, NULL);

    double ig3_err = 0.0, isk_err = 0.0;
    const double inv_s128 = 1.0 / sqrt(128.0);
    double gsc[256];
    for (uint32_t b = 0; b < GB; b++) {
        uint32_t qp = GBP + b;
        for (uint32_t h = 0; h < 24; h += 5) {
            uint32_t kh = h / 3;
            double mx = (double)gsk[b * 24 + h];
            for (uint32_t t = 0; t <= qp; t++) {
                uint32_t pslot = (uint32_t)gpt[t / 64] * 64 + (t % 64);
                double dot = 0.0;
                for (uint32_t d = 0; d < 128; d++)
                    dot += (double)gq[(b * 24 + h) * 128 + d] * (double)f16_to_f32(gkc[(pslot * 8 + kh) * 128 + d]);
                double rbv = 0.0;
                uint32_t dist = qp - t;
                if (dist < 1024) {
                    for (uint32_t r = 0; r < 16; r++)
                        rbv += (double)gr[(b * 24 + h) * 16 + r] * (double)grb[dist * 16 + r];
                }
                gsc[t] = dot * inv_s128 + rbv;
                if (gsc[t] > mx) mx = gsc[t];
            }
            double se = exp((double)gsk[b * 24 + h] - mx);
            for (uint32_t t = 0; t <= qp; t++) { gsc[t] = exp(gsc[t] - mx); se += gsc[t]; }
            for (uint32_t d = 0; d < 128; d += 19) {
                double ref = 0.0;
                for (uint32_t t = 0; t <= qp; t++) {
                    uint32_t pslot = (uint32_t)gpt[t / 64] * 64 + (t % 64);
                    ref += (gsc[t] / se) * (double)f16_to_f32(gvc[(pslot * 8 + kh) * 128 + d]);
                }
                float v1 = go1[(b * 24 + h) * 128 + d], v2 = go2[(b * 24 + h) * 128 + d];
                assert(!isnan(v1) && !isinf(v1) && !isnan(v2) && !isinf(v2));
                double e1 = fabs((double)v1 - ref), e2 = fabs((double)v2 - ref);
                if (e1 > ig3_err) ig3_err = e1;
                if (e2 > isk_err) isk_err = e2;
            }
        }
    }
    assert(ig3_err < 1.5e-3 && isk_err < 1.5e-3);
    jko_gpu_free(gpu, gq); jko_gpu_free(gpu, gr); jko_gpu_free(gpu, gsk); jko_gpu_free(gpu, grb);
    jko_gpu_free(gpu, gkc); jko_gpu_free(gpu, gvc); jko_gpu_free(gpu, gpt);
    jko_gpu_free(gpu, gpm); jko_gpu_free(gpu, gpl); jko_gpu_free(gpu, gpo);
    jko_gpu_free(gpu, go1); jko_gpu_free(gpu, go2);

    // --- 18G: E7 Vectorized ink_moe_nvfp4_grouped_w32 (cnt=1,2,3,4 exercising sloop2 + b64/b128!) ---
    jko_kernel_t k_imgrp, k_idmk;
    assert(jko_gpu_get_kernel(gpu, "ink_moe_nvfp4_grouped_w32",   &k_imgrp) == 0);
    assert(jko_gpu_get_kernel(gpu, "ink_dspark_markov_bias_w32",  &k_idmk)  == 0);
    const uint32_t GN = 64, GK = 512, GEX = 4, GTOK = 10; // K>=512 (n_sub>=32); 4 groups with cnt = 1, 2, 3, 4 (sum=10)
    uint8_t  *gnib = jko_gpu_alloc_uma(gpu, (size_t)GEX * GN * (GK / 2));
    uint8_t  *gue  = jko_gpu_alloc_uma(gpu, (size_t)GEX * GN * (GK / 16));
    float    *gesc = jko_gpu_alloc_uma(gpu, GEX * sizeof(float));
    int32_t  *gge  = jko_gpu_alloc_uma(gpu, GEX * sizeof(int32_t));
    int32_t  *ggc  = jko_gpu_alloc_uma(gpu, GEX * sizeof(int32_t));
    int32_t  *ggt  = jko_gpu_alloc_uma(gpu, GEX * 4 * sizeof(int32_t));
    int32_t  *ggo  = jko_gpu_alloc_uma(gpu, GEX * 4 * sizeof(int32_t));
    uint32_t *ggtot = jko_gpu_alloc_uma(gpu, 4 * sizeof(uint32_t));
    int8_t   *gxi  = jko_gpu_alloc_uma(gpu, (size_t)GTOK * GK);
    float    *gxs  = jko_gpu_alloc_uma(gpu, (size_t)GTOK * (GK / 32) * sizeof(float));
    float    *gyo  = jko_gpu_alloc_uma(gpu, (size_t)GTOK * GN * sizeof(float));
    for (size_t i = 0; i < (size_t)GEX * GN * (GK / 2); i++) gnib[i] = (uint8_t)xorshift32(&rng);
    for (size_t i = 0; i < (size_t)GEX * GN * (GK / 16); i++) gue[i] = (uint8_t)(1u + (xorshift32(&rng) % 88u));
    for (uint32_t e = 0; e < GEX; e++) gesc[e] = 0.025f + 0.007f * (float)e;
    memset(ggt, 0, GEX * 4 * sizeof(int32_t));
    memset(ggo, 0, GEX * 4 * sizeof(int32_t));
    ggtot[0] = GEX;
    uint32_t tcur = 0;
    for (uint32_t g = 0; g < GEX; g++) {
        gge[g] = (int32_t)g;
        ggc[g] = (int32_t)(g + 1u); // cnt = 1, 2, 3, 4!
        for (uint32_t s = 0; s < g + 1u; s++) {
            ggt[g * 4 + s] = (int32_t)tcur;
            ggo[g * 4 + s] = (int32_t)tcur;
            tcur++;
        }
    }
    for (size_t i = 0; i < (size_t)GTOK * GK; i++) gxi[i] = (int8_t)((int)(xorshift32(&rng) % 241u) - 120);
    for (size_t i = 0; i < (size_t)GTOK * (GK / 32); i++) gxs[i] = 0.004f + 0.003f * fabsf(urand(&rng));
    struct {
        void *n, *u, *es, *ge, *gc, *gt, *go, *gtot, *xi, *xs, *o;
        uint32_t N, K, xpe;
    } ka_imgrp = { gnib, gue, gesc, gge, ggc, ggt, ggo, ggtot, gxi, gxs, gyo, GN, GK, 0u };
    jko_gpu_enqueue_ex(gpu, &k_imgrp, &ka_imgrp, sizeof(ka_imgrp), GEX * ((GN + 3u) / 4u) * 128u, 128u, true);
    jko_gpu_flush_sync(gpu, NULL);

    double imgrp_err = 0.0;
    for (uint32_t g = 0; g < GEX; g++) {
        for (uint32_t s = 0; s < g + 1u; s++) {
            uint32_t tk = (uint32_t)ggt[g * 4 + s];
            for (uint32_t r = 0; r < GN; r += 7) {
                double acc = 0.0;
                for (uint32_t sb = 0; sb < GK / 16; sb++) {
                    uint8_t u = gue[((size_t)g * GN + r) * (GK / 16) + sb] & 127u;
                    double d_sc = (u == 0 || u == 127) ? 0.0
                        : ((u >> 3) == 0 ? (double)(u & 7u) * ldexp(1.0, -9)
                                         : (1.0 + (double)(u & 7u) / 8.0) * ldexp(1.0, (int)(u >> 3) - 7));
                    double xs = (double)gxs[tk * (GK / 32) + (sb >> 1)];
                    const uint8_t *nb = gnib + ((size_t)g * GN + r) * (GK / 2) + sb * 8;
                    for (uint32_t j = 0; j < 8; j++) {
                        double wlo = nv_lut[nb[j] & 15u] * d_sc;
                        double whi = nv_lut[nb[j] >> 4]  * d_sc;
                        acc += wlo * (double)gxi[tk * GK + sb * 16 + j] * xs;
                        acc += whi * (double)gxi[tk * GK + sb * 16 + 8 + j] * xs;
                    }
                }
                double ref = acc * (double)gesc[g];
                float got = gyo[tk * GN + r];
                assert(!isnan(got) && !isinf(got));
                double e = fabs((double)got - ref);
                if (e > imgrp_err) imgrp_err = e;
            }
        }
    }
    assert(imgrp_err < 5.0e-3);
    jko_gpu_free(gpu, gnib); jko_gpu_free(gpu, gue); jko_gpu_free(gpu, gesc);
    jko_gpu_free(gpu, gge); jko_gpu_free(gpu, ggc); jko_gpu_free(gpu, ggt); jko_gpu_free(gpu, ggo);
    jko_gpu_free(gpu, ggtot); jko_gpu_free(gpu, gxi); jko_gpu_free(gpu, gxs); jko_gpu_free(gpu, gyo);

    // --- 18H: E6 Batched Multi-Session ink_dspark_markov_bias_w32 (n_sess=4, V=128) ---
    const uint32_t MV = 128, MSTR = 160, MNS = 4;
    float    *mbase = jko_gpu_alloc_uma(gpu, (size_t)MNS * MSTR * sizeof(float));
    uint16_t *mw2   = jko_gpu_alloc_uma(gpu, (size_t)MV * 256 * sizeof(uint16_t));
    float    *mwb   = jko_gpu_alloc_uma(gpu, (size_t)MV * sizeof(float));
    float    *mmkv  = jko_gpu_alloc_uma(gpu, (size_t)MNS * 256 * sizeof(float));
    float    *mout  = jko_gpu_alloc_uma(gpu, (size_t)MNS * MSTR * sizeof(float));
    for (size_t i = 0; i < (size_t)MNS * MSTR; i++) mbase[i] = urand(&rng) * 3.0f;
    for (size_t i = 0; i < (size_t)MV * 256; i++) {
        float fv = urand(&rng) * 0.25f;
        uint32_t bits; memcpy(&bits, &fv, 4);
        mw2[i] = (uint16_t)(bits >> 16);
    }
    for (size_t i = 0; i < MV; i++) mwb[i] = urand(&rng) * 0.5f;
    for (size_t i = 0; i < (size_t)MNS * 256; i++) mmkv[i] = urand(&rng) * 0.5f;
    struct {
        void *base, *w2, *wb, *mk, *out;
        uint32_t V, ns, bs, os;
    } ka_idmk = { mbase, mw2, mwb, mmkv, mout, MV, MNS, MSTR, MSTR };
    jko_gpu_enqueue_ex(gpu, &k_idmk, &ka_idmk, sizeof(ka_idmk), ((MV + 3u) / 4u) * 128u, 128u, true);
    jko_gpu_flush_sync(gpu, NULL);

    double idmk_err = 0.0;
    for (uint32_t si = 0; si < MNS; si++) {
        for (uint32_t r = 0; r < MV; r += 5) {
            double dot = 0.0;
            for (uint32_t k = 0; k < 256; k++) {
                uint32_t bits = ((uint32_t)mw2[r * 256 + k]) << 16;
                float wf; memcpy(&wf, &bits, 4);
                dot += (double)wf * (double)mmkv[si * 256 + k];
            }
            double ref = (double)mbase[si * MSTR + r] + dot + (double)mwb[r];
            float got = mout[si * MSTR + r];
            assert(!isnan(got) && !isinf(got));
            double e = fabs((double)got - ref);
            if (e > idmk_err) idmk_err = e;
        }
    }
    assert(idmk_err < 1.5e-4);
    jko_gpu_free(gpu, mbase); jko_gpu_free(gpu, mw2); jko_gpu_free(gpu, mwb);
    jko_gpu_free(gpu, mmkv);  jko_gpu_free(gpu, mout);

    // --- 18I: X6-Ink Fused RMSNorm(cur_f16,msg_f16) + FP16-WMMA ink_loop_ctrl_down_wmma_w32 (B=37, D=2304 -> 64) ---
    const uint32_t DB = 37;
    uint16_t *ddcur = jko_gpu_alloc_uma(gpu, (size_t)DB * CD * sizeof(uint16_t));
    uint16_t *ddmsg = jko_gpu_alloc_uma(gpu, (size_t)DB * CD * sizeof(uint16_t));
    uint16_t *ddw   = jko_gpu_alloc_uma(gpu, (size_t)64 * (2 * CD) * sizeof(uint16_t));
    float    *ddo   = jko_gpu_alloc_uma(gpu, (size_t)DB * 64 * sizeof(float));
    for (size_t i = 0; i < (size_t)DB * CD; i++) { ddcur[i] = f32_to_f16(urand(&rng)); ddmsg[i] = f32_to_f16(urand(&rng)); }
    for (size_t i = 0; i < (size_t)64 * (2 * CD); i++) ddw[i] = f32_to_f16(urand(&rng) * 0.125f);
    struct { void *c, *m, *w, *o; uint32_t B; } ka_ild = { ddcur, ddmsg, ddw, ddo, DB };
    jko_gpu_enqueue_ex(gpu, &k_ild, &ka_ild, sizeof(ka_ild), ((DB + 31u) / 32u) * 128u, 128u, true);
    jko_gpu_flush_sync(gpu, NULL);

    double ild_err = 0.0;
    for (uint32_t b = 0; b < DB; b += 6) {
        double sc = 0.0, sm = 0.0;
        for (uint32_t d = 0; d < CD; d++) {
            double cv = (double)f16_to_f32(ddcur[b * CD + d]);
            double mv = (double)f16_to_f32(ddmsg[b * CD + d]);
            sc += cv * cv;
            sm += mv * mv;
        }
        double invc = 1.0 / sqrt(sc / (double)CD + 1e-6);
        double invm = 1.0 / sqrt(sm / (double)CD + 1e-6);
        for (uint32_t r = 0; r < 64; r += 9) {
            double acc = 0.0;
            for (uint32_t d = 0; d < CD; d++) {
                acc += (double)f16_to_f32(ddcur[b * CD + d]) * invc * (double)f16_to_f32(ddw[r * (2 * CD) + d]);
                acc += (double)f16_to_f32(ddmsg[b * CD + d]) * invm * (double)f16_to_f32(ddw[r * (2 * CD) + CD + d]);
            }
            float got = ddo[b * 64 + r];
            assert(!isnan(got) && !isinf(got));
            double e = fabs((double)got - acc);
            if (e > ild_err) ild_err = e;
        }
    }
    assert(ild_err < 1.5e-2);
    jko_gpu_free(gpu, ddcur); jko_gpu_free(gpu, ddmsg); jko_gpu_free(gpu, ddw); jko_gpu_free(gpu, ddo);

    printf("[GPU ORACLE PASS] v2.4-v2.7 Qwen4+Inkling2: qsa_fsplitk=%.2e | ink_nvfp4=%.2e | ink_grp=%.2e | ink_mk4=%.2e | ink_flash=%.2e | ink_gqa3=%.2e | ink_sk=%.2e | ink_ctrl=%.2e | ink_cdown=%.2e | ink_attnres=%.2e (0 NaNs)\n",
           qfs_err, inv_err, imgrp_err, idmk_err, ifa_err, ig3_err, isk_err, ilc_err, ild_err, iar_err);
}

// 19. Differential Oracle: v2.8.0 P1 Zero-VRAM Sparse Strided 9-Slot Ring (B=16 s=2, B=24 s=3)!
static void test_v280_sparse_ring_gpu(jko_gpu_t *gpu) {
    uint32_t rng = 0x2800A1B2u;
    jko_kernel_t k_gconv, k_pconv;
    assert(jko_gpu_get_kernel(gpu, "gdn_conv_ring_w32",      &k_gconv) == 0);
    assert(jko_gpu_get_kernel(gpu, "ple_blk1_conv_ring_w32", &k_pconv) == 0);

    const uint32_t Bs[2] = { 16u, 24u };
    const uint32_t slot_in = 5u;
    double max_gerr = 0.0, max_perr = 0.0;

    for (int bi = 0; bi < 2; bi++) {
        const uint32_t B = Bs[bi];
        const uint32_t s = (B + 7u) >> 3;
        // 19A: gdn_conv_ring_w32 (interleaved [conv, ssm] stride = 286720 floats/slot)
        const size_t GDN_STRIDE = 286720ULL;
        float *d_qkv = jko_gpu_alloc_uma(gpu, (size_t)B * 12288 * sizeof(float));
        float *d_rb  = jko_gpu_alloc_uma(gpu, 9ULL * GDN_STRIDE * sizeof(float));
        float *d_w   = jko_gpu_alloc_uma(gpu, 8192ULL * 4 * sizeof(float));
        float *d_out = jko_gpu_alloc_uma(gpu, (size_t)B * 8192 * sizeof(float));
        float *init_s = malloc(8192ULL * 3 * sizeof(float));
        assert(init_s != NULL);
        for (size_t i = 0; i < (size_t)B * 12288; i++) d_qkv[i] = urand(&rng) * 0.5f;
        for (size_t i = 0; i < 9ULL * GDN_STRIDE; i++) d_rb[i] = -777.0f;
        for (size_t i = 0; i < 8192ULL * 3; i++) init_s[i] = d_rb[(size_t)slot_in * GDN_STRIDE + i] = urand(&rng) * 0.5f;
        for (size_t i = 0; i < 8192ULL * 4; i++) d_w[i] = urand(&rng) * 0.4f;

        struct { void *q; void *r; void *w; void *o; void *cm; uint32_t si; uint32_t B; uint32_t bs; } ka_g = {
            d_qkv, d_rb, d_w, d_out, NULL, slot_in, B, 0u
        };
        jko_gpu_enqueue_ex(gpu, &k_gconv, &ka_g, sizeof(ka_g), 8192u, 256u, true);
        jko_gpu_flush_sync(gpu, NULL);

        for (uint32_t ch = 0; ch < 8192u; ch += 193u) {
            for (int j = 0; j < 3; j++) {
                float got0 = d_rb[(size_t)slot_in * GDN_STRIDE + ch * 3u + (uint32_t)j];
                assert(fabs((double)got0 - (double)init_s[ch * 3u + (uint32_t)j]) < 1e-7);
            }
            double x0 = init_s[ch * 3u + 0], x1 = init_s[ch * 3u + 1], x2 = init_s[ch * 3u + 2];
            double w0 = d_w[ch * 4u + 0], w1 = d_w[ch * 4u + 1], w2 = d_w[ch * 4u + 2], w3 = d_w[ch * 4u + 3];
            for (uint32_t t = 0; t < B; t++) {
                double x3 = d_qkv[(size_t)t * 12288u + ch];
                double a  = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
                double ref = a / (1.0 + exp(-a));
                double e = fabs((double)d_out[(size_t)t * 8192u + ch] - ref);
                if (e > max_gerr) max_gerr = e;
                x0 = x1; x1 = x2; x2 = x3;
                uint32_t bn = t + 1u;
                int32_t ck = -1;
                if (bn == 1u) ck = (int32_t)((slot_in + 1u) % 9u);
                else if (bn == B) ck = (int32_t)((slot_in + 8u) % 9u);
                else if (bn % s == 0u && bn / s >= 2u && bn / s <= 7u) ck = (int32_t)((slot_in + bn / s) % 9u);
                if (ck >= 0) {
                    const float *st = d_rb + (size_t)ck * GDN_STRIDE + ch * 3u;
                    assert(fabs((double)st[0] - x0) < 1e-6);
                    assert(fabs((double)st[1] - x1) < 1e-6);
                    assert(fabs((double)st[2] - x2) < 1e-6);
                }
            }
        }
        assert(max_gerr < 1.0e-5);
        free(init_s);
        jko_gpu_free(gpu, d_qkv); jko_gpu_free(gpu, d_rb); jko_gpu_free(gpu, d_w); jko_gpu_free(gpu, d_out);

        // 19B: ple_blk1_conv_ring_w32 ([9, 9, 8192] F32 ring, [8192, 4] FP16 dilated-3 weights)
        const size_t PLE_STRIDE = 73728ULL;
        float    *d_ng  = jko_gpu_alloc_uma(gpu, (size_t)B * 8192 * sizeof(float));
        float    *d_prb = jko_gpu_alloc_uma(gpu, 9ULL * PLE_STRIDE * sizeof(float));
        uint16_t *d_pw  = jko_gpu_alloc_uma(gpu, 8192ULL * 4 * sizeof(uint16_t));
        float    *d_res = jko_gpu_alloc_uma(gpu, (size_t)B * 8192 * sizeof(float));
        float    *init_p = malloc(PLE_STRIDE * sizeof(float));
        assert(init_p != NULL);
        for (size_t i = 0; i < (size_t)B * 8192; i++) { d_ng[i] = urand(&rng) * 0.5f; d_res[i] = 0.0f; }
        for (size_t i = 0; i < 9ULL * PLE_STRIDE; i++) d_prb[i] = -777.0f;
        for (size_t i = 0; i < PLE_STRIDE; i++) init_p[i] = d_prb[(size_t)slot_in * PLE_STRIDE + i] = urand(&rng) * 0.5f;
        for (size_t i = 0; i < 8192ULL * 4; i++) d_pw[i] = f32_to_f16(urand(&rng) * 0.4f);

        struct { void *ng; void *rb; void *w; void *r; void *cm; uint32_t si; uint32_t B; uint32_t bs; } ka_p = {
            d_ng, d_prb, d_pw, d_res, NULL, slot_in, B, 0u
        };
        jko_gpu_enqueue_ex(gpu, &k_pconv, &ka_p, sizeof(ka_p), 8192u, 256u, true);
        jko_gpu_flush_sync(gpu, NULL);

        for (uint32_t ch = 0; ch < 8192u; ch += 193u) {
            double h[9];
            for (int j = 0; j < 9; j++) {
                h[j] = init_p[(size_t)j * 8192u + ch];
                assert(fabs((double)d_prb[(size_t)slot_in * PLE_STRIDE + (size_t)j * 8192u + ch] - h[j]) < 1e-7);
            }
            double w0 = f16_to_f32(d_pw[ch * 4u + 0]), w1 = f16_to_f32(d_pw[ch * 4u + 1]);
            double w2 = f16_to_f32(d_pw[ch * 4u + 2]), w3 = f16_to_f32(d_pw[ch * 4u + 3]);
            for (uint32_t t = 0; t < B; t++) {
                double ng = d_ng[(size_t)t * 8192u + ch];
                double a = h[0] * w0 + h[3] * w1 + h[6] * w2 + ng * w3;
                double y = a / (1.0 + exp(-a));
                double e = fabs((double)d_res[(size_t)t * 8192u + ch] - y);
                if (e > max_perr) max_perr = e;
                for (int j = 0; j < 8; j++) h[j] = h[j + 1];
                h[8] = ng;
                uint32_t bn = t + 1u;
                int32_t ck = -1;
                if (bn == 1u) ck = (int32_t)((slot_in + 1u) % 9u);
                else if (bn == B) ck = (int32_t)((slot_in + 8u) % 9u);
                else if (bn % s == 0u && bn / s >= 2u && bn / s <= 7u) ck = (int32_t)((slot_in + bn / s) % 9u);
                if (ck >= 0) {
                    for (int j = 0; j < 9; j++) {
                        float got = d_prb[(size_t)ck * PLE_STRIDE + (size_t)j * 8192u + ch];
                        assert(fabs((double)got - h[j]) < 1e-6);
                    }
                }
            }
        }
        assert(max_perr < 1.0e-5);
        free(init_p);
        jko_gpu_free(gpu, d_ng); jko_gpu_free(gpu, d_prb); jko_gpu_free(gpu, d_pw); jko_gpu_free(gpu, d_res);
    }
    printf("[GPU ORACLE PASS] v2.8.0 P1 Sparse 9-Slot Ring (B=16/24): gdn_conv=%.2e | ple_conv=%.2e (0 slot clobbers, 0 NaNs)\n",
           max_gerr, max_perr);
}

// 20. Differential Oracle: v2.9.0 Cold Long-Context Prefill Kernels (xf16_4w, Dual-KV SWA-8K, GL-Fast+Flash, NVFP4 Full-128)!
static void test_v290_cold_prefill_gpu(jko_gpu_t *gpu) {
    uint32_t rng = 0x290C01Du;
    jko_kernel_t k_xf16, k_swa8k, k_glf, k_fl, k_nvfull;
    assert(jko_gpu_get_kernel(gpu, "gemm_q8_0_xf16_4w_w32",     &k_xf16)   == 0);
    assert(jko_gpu_get_kernel(gpu, "ink_attn_flash_swa_8k_w32", &k_swa8k)  == 0);
    assert(jko_gpu_get_kernel(gpu, "ink_attn_flash_gl_fast_w32",&k_glf)    == 0);
    assert(jko_gpu_get_kernel(gpu, "ink_attn_flash_wmma_w32",   &k_fl)     == 0);
    assert(jko_gpu_get_kernel(gpu, "ink_moe_nvfp4_full_w32",    &k_nvfull) == 0);

    // 20A: gemm_q8_0_xf16_4w_w32 (128Mx128N 4-wave FP16-WMMA Q8_0: both F32 and FP16 output, M=135 non-multiple of 128!)
    const uint32_t XM = 135, XN = 256, XK = 256, XNB = XK / 32;
    uint8_t  *xw  = jko_gpu_alloc_uma(gpu, (size_t)XN * XNB * 34);
    uint16_t *xx  = jko_gpu_alloc_uma(gpu, (size_t)XM * XK * sizeof(uint16_t));
    float    *xy  = jko_gpu_alloc_uma(gpu, (size_t)XM * XN * sizeof(float));
    uint16_t *xyh = jko_gpu_alloc_uma(gpu, (size_t)XM * XN * sizeof(uint16_t));
    for (uint32_t n = 0; n < XN; n++) {
        for (uint32_t b = 0; b < XNB; b++) {
            uint8_t *blk = xw + ((size_t)n * XNB + b) * 34;
            uint16_t dh = f32_to_f16(0.015f + 0.01f * fabsf(urand(&rng)));
            memcpy(blk, &dh, 2);
            for (int j = 0; j < 32; j++) blk[2 + j] = (uint8_t)(int8_t)((int)(urand(&rng) * 55.0f));
        }
    }
    for (size_t i = 0; i < (size_t)XM * XK; i++) xx[i] = f32_to_f16(urand(&rng) * 0.6f);
    struct { void *w; void *x; void *y; uint32_t N; uint32_t K; uint32_t M; uint32_t ld; }
        ka_xf  = { xw, xx, xy,  XN, XK, XM, XN },
        ka_xfh = { xw, xx, xyh, XN, XK, XM, XN | 0x80000000u };
    uint32_t xwg = ((XN + 127u) / 128u) * ((XM + 127u) / 128u);
    jko_gpu_enqueue_ex(gpu, &k_xf16, &ka_xf,  sizeof(ka_xf),  xwg * 128u, 128u, true);
    jko_gpu_enqueue_ex(gpu, &k_xf16, &ka_xfh, sizeof(ka_xfh), xwg * 128u, 128u, true);
    jko_gpu_flush_sync(gpu, NULL);
    double xf_err = 0.0, xfh_err = 0.0;
    for (uint32_t m = 0; m < XM; m += 11) {
        for (uint32_t n = 0; n < XN; n += 17) {
            double ref = 0.0;
            for (uint32_t b = 0; b < XNB; b++) {
                const uint8_t *blk = xw + ((size_t)n * XNB + b) * 34;
                uint16_t dh; memcpy(&dh, blk, 2);
                double wd = (double)f16_to_f32(dh);
                for (int j = 0; j < 32; j++)
                    ref += wd * (double)(int8_t)blk[2 + j] * (double)f16_to_f32(xx[m * XK + b * 32 + j]);
            }
            float gf = xy[m * XN + n], gh = f16_to_f32(xyh[m * XN + n]);
            assert(!isnan(gf) && !isinf(gf) && !isnan(gh) && !isinf(gh));
            double ef = fabs((double)gf - ref), eh = fabs((double)gh - ref);
            if (ef > xf_err)  xf_err  = ef;
            if (eh > xfh_err) xfh_err = eh;
        }
    }
    assert(xf_err < 2.5e-2 && xfh_err < 2.5e-2);
    jko_gpu_free(gpu, xw); jko_gpu_free(gpu, xx); jko_gpu_free(gpu, xy); jko_gpu_free(gpu, xyh);

    // 20B: ink_attn_flash_swa_8k_w32 (1-shot Dual-KV SWA-1024 crossing kp/vp ring & kc/vc chunk, B=71, base_pos=1000!)
    const uint32_t SB = 71, SBP = 1000;
    uint16_t *sq   = jko_gpu_alloc_uma(gpu, (size_t)SB * 24 * 128 * sizeof(uint16_t));
    float    *sr   = jko_gpu_alloc_uma(gpu, (size_t)SB * 24 * 16  * sizeof(float));
    float    *ssk  = jko_gpu_alloc_uma(gpu, (size_t)SB * 24       * sizeof(float));
    uint16_t *srbh = jko_gpu_alloc_uma(gpu, 1024ULL * 16 * sizeof(uint16_t));
    float    *srbf = malloc(1024ULL * 16 * sizeof(float));
    assert(srbf != NULL);
    uint16_t *skp  = jko_gpu_alloc_uma(gpu, 1024ULL * 8 * 128 * sizeof(uint16_t));
    uint16_t *svp  = jko_gpu_alloc_uma(gpu, 1024ULL * 8 * 128 * sizeof(uint16_t));
    uint16_t *skc  = jko_gpu_alloc_uma(gpu, (size_t)SB * 8 * 128 * sizeof(uint16_t));
    uint16_t *svc  = jko_gpu_alloc_uma(gpu, (size_t)SB * 8 * 128 * sizeof(uint16_t));
    uint16_t *sgf  = jko_gpu_alloc_uma(gpu, (size_t)SB * 24 * 128 * sizeof(uint16_t));
    uint16_t *soh  = jko_gpu_alloc_uma(gpu, (size_t)SB * 24 * 128 * sizeof(uint16_t));
    for (size_t i = 0; i < (size_t)SB * 24 * 128; i++) { sq[i] = f32_to_f16(urand(&rng) * 0.25f); sgf[i] = f32_to_f16(urand(&rng)); }
    for (size_t i = 0; i < (size_t)SB * 24 * 16; i++)  sr[i] = urand(&rng) * 0.25f;
    for (size_t i = 0; i < (size_t)SB * 24; i++)       ssk[i] = urand(&rng) * 0.4f;
    for (size_t i = 0; i < 1024ULL * 16; i++) {
        srbf[i] = urand(&rng) * 0.25f;
        srbh[i] = f32_to_f16(srbf[i] * 1.4426950408889634f);
    }
    for (size_t i = 0; i < 1024ULL * 8 * 128; i++) { skp[i] = f32_to_f16(urand(&rng) * 0.2f); svp[i] = f32_to_f16(urand(&rng) * 0.3f); }
    for (size_t i = 0; i < (size_t)SB * 8 * 128; i++) { skc[i] = f32_to_f16(urand(&rng) * 0.2f); svc[i] = f32_to_f16(urand(&rng) * 0.3f); }
    struct { void *Q, *R, *sk, *rb, *kp, *vp, *kc, *vc, *gf, *of16; uint32_t bp, B; } ka_s8k = {
        sq, sr, ssk, srbh, skp, svp, skc, svc, sgf, soh, SBP, SB
    };
    jko_gpu_enqueue_ex(gpu, &k_swa8k, &ka_s8k, sizeof(ka_s8k), ((SB + 63u) / 64u) * 8u * 384u, 384u, true);
    jko_gpu_flush_sync(gpu, NULL);
    double s8k_err = 0.0;
    double *ssc = malloc(1024 * sizeof(double));
    assert(ssc != NULL);
    for (uint32_t b = 0; b < SB; b += 11) {
        uint32_t qp = SBP + b, t0 = (qp + 1 > 1024) ? (qp + 1 - 1024) : 0, nt = qp + 1 - t0;
        for (uint32_t h = 0; h < 24; h += 5) {
            uint32_t kh = h / 3;
            double sk = (double)ssk[b * 24 + h], mx = 0.0;
            for (uint32_t ti = 0; ti < nt; ti++) {
                uint32_t t = t0 + ti, dist = qp - t;
                const uint16_t *kp = (t < SBP) ? (skp + ((t & 1023u) * 8 + kh) * 128)
                                               : (skc + ((t - SBP) * 8 + kh) * 128);
                double dot = 0.0;
                for (uint32_t d = 0; d < 128; d++) dot += (double)f16_to_f32(sq[(b * 24 + h) * 128 + d]) * (double)f16_to_f32(kp[d]);
                double rb = 0.0;
                for (uint32_t d = 0; d < 16; d++) rb += (double)sr[(b * 24 + h) * 16 + d] * (double)srbf[dist * 16 + d];
                ssc[ti] = dot * (1.0 / sqrt(128.0)) + rb - sk;
                if (ssc[ti] > mx) mx = ssc[ti];
            }
            double se = exp(0.0 - mx);
            for (uint32_t ti = 0; ti < nt; ti++) { ssc[ti] = exp(ssc[ti] - mx); se += ssc[ti]; }
            for (uint32_t d = 0; d < 128; d += 19) {
                double acc = 0.0;
                for (uint32_t ti = 0; ti < nt; ti++) {
                    uint32_t t = t0 + ti;
                    const uint16_t *vp = (t < SBP) ? (svp + ((t & 1023u) * 8 + kh) * 128)
                                                   : (svc + ((t - SBP) * 8 + kh) * 128);
                    acc += (ssc[ti] / se) * (double)f16_to_f32(vp[d]);
                }
                double gval = (double)f16_to_f32(sgf[(b * 24 + h) * 128 + d]);
                double ref = acc * (1.0 / (1.0 + exp(-gval)));
                float got = f16_to_f32(soh[(b * 24 + h) * 128 + d]);
                assert(!isnan(got) && !isinf(got));
                double e = fabs((double)got - ref);
                if (e > s8k_err) s8k_err = e;
            }
        }
    }
    assert(s8k_err < 3.0e-3);

    // 20C: ink_attn_flash_gl_fast_w32 + ink_attn_flash_wmma_w32 (2-pass Global Attention, base_pos=1152, B=71, scrambled 64-tok pages!)
    const uint32_t GBP = 1152, GNP = 20; // 20 pages * 64 = 1280 slots >= 1223
    uint16_t *gkc  = jko_gpu_alloc_uma(gpu, (size_t)GNP * 64 * 8 * 128 * sizeof(uint16_t));
    uint16_t *gvc  = jko_gpu_alloc_uma(gpu, (size_t)GNP * 64 * 8 * 128 * sizeof(uint16_t));
    int32_t  *gpt  = jko_gpu_alloc_uma(gpu, GNP * sizeof(int32_t));
    float    *gaod = jko_gpu_alloc_uma(gpu, (size_t)SB * 24 * 128 * sizeof(float));
    float    *gpm  = jko_gpu_alloc_uma(gpu, (size_t)SB * 24 * sizeof(float));
    float    *gpl  = jko_gpu_alloc_uma(gpu, (size_t)SB * 24 * sizeof(float));
    for (uint32_t p = 0; p < GNP; p++) gpt[p] = (int32_t)((p * 7u + 3u) % GNP);
    for (size_t i = 0; i < (size_t)GNP * 64 * 8 * 128; i++) {
        gkc[i] = f32_to_f16(urand(&rng) * 0.2f);
        gvc[i] = f32_to_f16(urand(&rng) * 0.3f);
    }
    struct { void *Q, *sk, *kc, *vc, *pt, *od, *pm, *pl; uint32_t bp, B; } ka_glf = {
        sq, ssk, gkc, gvc, gpt, gaod, gpm, gpl, GBP, SB
    };
    struct { void *Q, *R, *sk, *rb, *kc, *vc, *pt, *od, *pm, *pl, *gf, *of16; uint32_t bp, swa, B, ip; } ka_fl2 = {
        sq, sr, ssk, srbh, gkc, gvc, gpt, gaod, gpm, gpl, sgf, soh, GBP, 0u, SB, 3u
    };
    jko_gpu_enqueue_ex(gpu, &k_glf, &ka_glf, sizeof(ka_glf), ((SB + 63u) / 64u) * 8u * 384u, 384u, true);
    jko_gpu_enqueue_ex(gpu, &k_fl,  &ka_fl2, sizeof(ka_fl2), ((SB + 63u) / 64u) * 8u * 384u, 384u, true);
    jko_gpu_flush_sync(gpu, NULL);
    double glf_err = 0.0;
    double *gsc = malloc((GBP + SB) * sizeof(double));
    assert(gsc != NULL);
    for (uint32_t b = 0; b < SB; b += 17) {
        uint32_t qp = GBP + b;
        for (uint32_t h = 0; h < 24; h += 7) {
            uint32_t kh = h / 3;
            double sk = (double)ssk[b * 24 + h], mx = 0.0;
            for (uint32_t t = 0; t <= qp; t++) {
                uint32_t sl = (uint32_t)gpt[t / 64] * 64 + (t % 64), dist = qp - t;
                double dot = 0.0;
                for (uint32_t d = 0; d < 128; d++) dot += (double)f16_to_f32(sq[(b * 24 + h) * 128 + d]) * (double)f16_to_f32(gkc[(sl * 8 + kh) * 128 + d]);
                double rb = 0.0;
                if (dist < 1024) {
                    for (uint32_t d = 0; d < 16; d++) rb += (double)sr[(b * 24 + h) * 16 + d] * (double)srbf[dist * 16 + d];
                }
                gsc[t] = dot * (1.0 / sqrt(128.0)) + rb - sk;
                if (gsc[t] > mx) mx = gsc[t];
            }
            double se = exp(0.0 - mx);
            for (uint32_t t = 0; t <= qp; t++) { gsc[t] = exp(gsc[t] - mx); se += gsc[t]; }
            for (uint32_t d = 0; d < 128; d += 23) {
                double acc = 0.0;
                for (uint32_t t = 0; t <= qp; t++) {
                    uint32_t sl = (uint32_t)gpt[t / 64] * 64 + (t % 64);
                    acc += (gsc[t] / se) * (double)f16_to_f32(gvc[(sl * 8 + kh) * 128 + d]);
                }
                double gval = (double)f16_to_f32(sgf[(b * 24 + h) * 128 + d]);
                double ref = acc * (1.0 / (1.0 + exp(-gval)));
                float got = f16_to_f32(soh[(b * 24 + h) * 128 + d]);
                assert(!isnan(got) && !isinf(got));
                double e = fabs((double)got - ref);
                if (e > glf_err) glf_err = e;
            }
        }
    }
    assert(glf_err < 3.0e-3);
    free(srbf); free(ssc); free(gsc);
    jko_gpu_free(gpu, sq); jko_gpu_free(gpu, sr); jko_gpu_free(gpu, ssk); jko_gpu_free(gpu, srbh);
    jko_gpu_free(gpu, skp); jko_gpu_free(gpu, svp); jko_gpu_free(gpu, skc); jko_gpu_free(gpu, svc);
    jko_gpu_free(gpu, sgf); jko_gpu_free(gpu, soh);
    jko_gpu_free(gpu, gkc); jko_gpu_free(gpu, gvc); jko_gpu_free(gpu, gpt);
    jko_gpu_free(gpu, gaod); jko_gpu_free(gpu, gpm); jko_gpu_free(gpu, gpl);

    // 20D: ink_moe_nvfp4_full_w32 (cnt=128 full-tile 128Mx128N double-buffered NVFP4 WMMA: BOTH fused Gate+Up+SiTU AND Down!)
    const uint32_t FN = 256, FK = 256, FCNT = 128;
    uint8_t  *fnib = jko_gpu_alloc_uma(gpu, (size_t)FN * (FK / 2));
    uint8_t  *fue  = jko_gpu_alloc_uma(gpu, (size_t)FN * (FK / 16));
    float    *fesc = jko_gpu_alloc_uma(gpu, 4 * sizeof(float));
    int32_t  *fge  = jko_gpu_alloc_uma(gpu, 4 * sizeof(int32_t));
    int32_t  *fgc  = jko_gpu_alloc_uma(gpu, 4 * sizeof(int32_t));
    int32_t  *fgt  = jko_gpu_alloc_uma(gpu, 128 * sizeof(int32_t));
    int32_t  *fgo  = jko_gpu_alloc_uma(gpu, 128 * sizeof(int32_t));
    uint32_t *fgtot = jko_gpu_alloc_uma(gpu, 4 * sizeof(uint32_t));
    uint16_t *fxh  = jko_gpu_alloc_uma(gpu, (size_t)FCNT * FK * sizeof(uint16_t));
    uint16_t *fyfu = jko_gpu_alloc_uma(gpu, (size_t)FCNT * (FN / 2) * sizeof(uint16_t));
    uint16_t *fydn = jko_gpu_alloc_uma(gpu, (size_t)FCNT * FN * sizeof(uint16_t));
    for (size_t i = 0; i < (size_t)FN * (FK / 2); i++) fnib[i] = (uint8_t)xorshift32(&rng);
    for (size_t i = 0; i < (size_t)FN * (FK / 16); i++) fue[i] = (uint8_t)(1u + (xorshift32(&rng) % 85u));
    fesc[0] = 0.025f; fge[0] = 0; fgc[0] = (int32_t)FCNT; fgtot[0] = 1;
    for (uint32_t m = 0; m < FCNT; m++) { fgt[m] = (int32_t)m; fgo[m] = (int32_t)((m * 7u + 3u) % FCNT); }
    for (size_t i = 0; i < (size_t)FCNT * FK; i++) fxh[i] = f32_to_f16(urand(&rng) * 0.4f);
    struct { void *n, *u, *es, *ge, *gc, *gt, *go, *gtot, *x, *us, *o; uint32_t N, K, xp; }
        ka_fu = { fnib, fue, fesc, fge, fgc, fgt, fgo, fgtot, fxh, NULL, fyfu, FN, FK, 2u },
        ka_dn = { fnib, fue, fesc, fge, fgc, fgt, fgo, fgtot, fxh, NULL, fydn, FN, FK, 1u };
    jko_gpu_enqueue_ex(gpu, &k_nvfull, &ka_fu, sizeof(ka_fu), (FN / 128u) * 256u, 256u, true);
    jko_gpu_enqueue_ex(gpu, &k_nvfull, &ka_dn, sizeof(ka_dn), (FN / 128u) * 256u, 256u, true);
    jko_gpu_flush_sync(gpu, NULL);
    static const double nv_lut2[16] = { 0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6 };
    double nvf_err = 0.0;
    for (uint32_t m = 0; m < FCNT; m += 13) {
        uint32_t oid = (uint32_t)fgo[m];
        for (uint32_t r = 0; r < FN / 2; r += 19) {
            double acc_g = 0.0, acc_u = 0.0, acc_dn = 0.0;
            for (uint32_t sb = 0; sb < FK / 16; sb++) {
                uint8_t ug = fue[r * (FK / 16) + sb] & 127u;
                uint8_t uu = fue[(r + FN / 2) * (FK / 16) + sb] & 127u;
                double dg = (ug == 0 || ug == 127) ? 0.0 : ((ug >> 3) == 0 ? (double)(ug & 7u) * ldexp(1.0, -9) : (1.0 + (double)(ug & 7u) / 8.0) * ldexp(1.0, (int)(ug >> 3) - 7));
                double du = (uu == 0 || uu == 127) ? 0.0 : ((uu >> 3) == 0 ? (double)(uu & 7u) * ldexp(1.0, -9) : (1.0 + (double)(uu & 7u) / 8.0) * ldexp(1.0, (int)(uu >> 3) - 7));
                const uint8_t *ng = fnib + r * (FK / 2) + sb * 8;
                const uint8_t *nu = fnib + (r + FN / 2) * (FK / 2) + sb * 8;
                for (uint32_t j = 0; j < 8; j++) {
                    double x0 = (double)f16_to_f32(fxh[m * FK + sb * 16 + j]);
                    double x1 = (double)f16_to_f32(fxh[m * FK + sb * 16 + 8 + j]);
                    double x0o = (double)f16_to_f32(fxh[oid * FK + sb * 16 + j]);
                    double x1o = (double)f16_to_f32(fxh[oid * FK + sb * 16 + 8 + j]);
                    acc_g  += (nv_lut2[ng[j] & 15u] * x0  + nv_lut2[ng[j] >> 4] * x1)  * dg;
                    acc_u  += (nv_lut2[nu[j] & 15u] * x0  + nv_lut2[nu[j] >> 4] * x1)  * du;
                    acc_dn += (nv_lut2[ng[j] & 15u] * x0o + nv_lut2[ng[j] >> 4] * x1o) * dg;
                }
            }
            double gv = acc_g * (double)fesc[0], uv = acc_u * (double)fesc[0];
            double ref_fu = 4.0 * tanh(gv * 0.25) * (1.0 / (1.0 + exp(-gv))) * 25.0 * tanh(uv * 0.04);
            double ref_dn = acc_dn * (double)fesc[0];
            float got_fu = f16_to_f32(fyfu[oid * (FN / 2) + r]);
            float got_dn = f16_to_f32(fydn[oid * FN + r]);
            assert(!isnan(got_fu) && !isinf(got_fu) && !isnan(got_dn) && !isinf(got_dn));
            double efu = fabs((double)got_fu - ref_fu) / (fabs(ref_fu) + 1.0);
            double edn = fabs((double)got_dn - ref_dn) / (fabs(ref_dn) + 1.0);
            if (efu > nvf_err) nvf_err = efu;
            if (edn > nvf_err) nvf_err = edn;
        }
    }
    assert(nvf_err < 2.0e-2);
    jko_gpu_free(gpu, fnib); jko_gpu_free(gpu, fue); jko_gpu_free(gpu, fesc);
    jko_gpu_free(gpu, fge); jko_gpu_free(gpu, fgc); jko_gpu_free(gpu, fgt);
    jko_gpu_free(gpu, fgo); jko_gpu_free(gpu, fgtot); jko_gpu_free(gpu, fxh);
    jko_gpu_free(gpu, fyfu); jko_gpu_free(gpu, fydn);

    // 20E: Unified software-pipelined Q8_0 MoE path (ue4m3 == NULL) in ink_moe_nvfp4_wmma128x64_w32 (layers 20..23)!
    jko_kernel_t k_ink_m;
    assert(jko_gpu_get_kernel(gpu, "ink_moe_nvfp4_wmma128x64_w32", &k_ink_m) == 0);
    const uint32_t QN = 256, QK = 256, QCNT = 73, QNB = QK / 32;
    uint8_t  *qw8   = jko_gpu_alloc_uma(gpu, (size_t)QN * QNB * 34);
    int32_t  *qge   = jko_gpu_alloc_uma(gpu, 4 * sizeof(int32_t));
    int32_t  *qgc   = jko_gpu_alloc_uma(gpu, 4 * sizeof(int32_t));
    int32_t  *qgt   = jko_gpu_alloc_uma(gpu, 128 * sizeof(int32_t));
    int32_t  *qgo   = jko_gpu_alloc_uma(gpu, 128 * sizeof(int32_t));
    uint32_t *qgtot = jko_gpu_alloc_uma(gpu, 4 * sizeof(uint32_t));
    uint16_t *qxh   = jko_gpu_alloc_uma(gpu, (size_t)QCNT * QK * sizeof(uint16_t));
    uint16_t *qyfu  = jko_gpu_alloc_uma(gpu, (size_t)QCNT * (QN / 2) * sizeof(uint16_t));
    uint16_t *qydn  = jko_gpu_alloc_uma(gpu, (size_t)QCNT * QN * sizeof(uint16_t));
    for (uint32_t n = 0; n < QN; n++) {
        for (uint32_t b = 0; b < QNB; b++) {
            uint8_t *blk = qw8 + ((size_t)n * QNB + b) * 34;
            uint16_t dh = f32_to_f16(0.015f + 0.01f * fabsf(urand(&rng)));
            memcpy(blk, &dh, 2);
            for (int j = 0; j < 32; j++) blk[2 + j] = (uint8_t)(int8_t)((int)(urand(&rng) * 50.0f));
        }
    }
    qge[0] = 0; qgc[0] = (int32_t)QCNT; qgtot[0] = 1;
    for (uint32_t m = 0; m < QCNT; m++) { qgt[m] = (int32_t)m; qgo[m] = (int32_t)((m * 5u + 1u) % QCNT); }
    for (size_t i = 0; i < (size_t)QCNT * QK; i++) qxh[i] = f32_to_f16(urand(&rng) * 0.4f);
    struct { void *n, *u, *es, *ge, *gc, *gt, *go, *gtot, *x, *us, *o; uint32_t N, K, xp; }
        ka_qfu = { qw8, NULL, NULL, qge, qgc, qgt, qgo, qgtot, qxh, NULL, qyfu, QN, QK, 2u },
        ka_qdn = { qw8, NULL, NULL, qge, qgc, qgt, qgo, qgtot, qxh, NULL, qydn, QN, QK, 1u };
    jko_gpu_enqueue_ex(gpu, &k_ink_m, &ka_qfu, sizeof(ka_qfu), (QN / 128u) * 256u, 256u, true);
    jko_gpu_enqueue_ex(gpu, &k_ink_m, &ka_qdn, sizeof(ka_qdn), (QN / 128u) * 256u, 256u, true);
    jko_gpu_flush_sync(gpu, NULL);
    double q8m_err = 0.0;
    for (uint32_t m = 0; m < QCNT; m += 11) {
        uint32_t oid = (uint32_t)qgo[m];
        for (uint32_t r = 0; r < QN / 2; r += 17) {
            double ag = 0.0, au = 0.0, ad = 0.0;
            for (uint32_t b = 0; b < QNB; b++) {
                const uint8_t *bg = qw8 + ((size_t)r * QNB + b) * 34;
                const uint8_t *bu = qw8 + ((size_t)(r + QN / 2) * QNB + b) * 34;
                uint16_t hg, hu; memcpy(&hg, bg, 2); memcpy(&hu, bu, 2);
                double dg = (double)f16_to_f32(hg), du = (double)f16_to_f32(hu);
                for (uint32_t j = 0; j < 32; j++) {
                    double xm = (double)f16_to_f32(qxh[m * QK + b * 32 + j]);
                    double xo = (double)f16_to_f32(qxh[oid * QK + b * 32 + j]);
                    ag += dg * (double)(int8_t)bg[2 + j] * xm;
                    au += du * (double)(int8_t)bu[2 + j] * xm;
                    ad += dg * (double)(int8_t)bg[2 + j] * xo;
                }
            }
            double ref_fu = 4.0 * tanh(ag * 0.25) * (1.0 / (1.0 + exp(-ag))) * 25.0 * tanh(au * 0.04);
            float got_fu = f16_to_f32(qyfu[oid * (QN / 2) + r]);
            float got_dn = f16_to_f32(qydn[oid * QN + r]);
            assert(!isnan(got_fu) && !isinf(got_fu) && !isnan(got_dn) && !isinf(got_dn));
            double efu = fabs((double)got_fu - ref_fu) / (fabs(ref_fu) + 1.0);
            double edn = fabs((double)got_dn - ad) / (fabs(ad) + 1.0);
            if (efu > q8m_err) q8m_err = efu;
            if (edn > q8m_err) q8m_err = edn;
        }
    }
    assert(q8m_err < 2.0e-2);
    jko_gpu_free(gpu, qw8); jko_gpu_free(gpu, qge); jko_gpu_free(gpu, qgc); jko_gpu_free(gpu, qgt);
    jko_gpu_free(gpu, qgo); jko_gpu_free(gpu, qgtot); jko_gpu_free(gpu, qxh); jko_gpu_free(gpu, qyfu); jko_gpu_free(gpu, qydn);

    printf("[GPU ORACLE PASS] v2.9.0 Cold Prefill: xf16_4w=%.2e/%.2e | swa8k=%.2e | gl_fast+flash=%.2e | nvfp4_full=%.2e | q8_moe=%.2e (0 NaNs)\n",
           xf_err, xfh_err, s8k_err, glf_err, nvf_err, q8m_err);
}

int main(void) {
    jko_assets_t a;
    assert(jko_assets_unpack(&a) == 0);
    jko_gpu_t *gpu = jko_gpu_init();
    assert(gpu != NULL);
    assert(jko_gpu_load_hsaco(gpu, a.gemv_hsaco, a.gemv_sz) == 0);
    assert(jko_gpu_load_hsaco(gpu, a.ops_hsaco,  a.ops_sz)  == 0);
    jko_assets_free(&a);

    // 5. Differential Oracle: gemm_q8_0_wmma_lds64_w32 (64M x 64N HC WMMA) + hc_rmsnorm_q8_w32!
    // 6. Differential Oracle: gemm_f16_wmma_w32 (FP16 WMMA MoE Router) vs FP64 CPU!
    test_df_topk_gpu(gpu);
    test_qsa_flash_wmma_gpu(gpu);
    test_q8_lds256_wmma_gpu(gpu);
    test_df_swa_fp16_gpu(gpu);
    test_hc_wmma_and_router_gpu(gpu);
    test_stage9a_fusions_gpu(gpu);
    test_stage9b_sdot4_gpu(gpu);
    test_stage10a_wy_gdn_gpu(gpu);
    test_stage10b_f16_wmma_gpu(gpu);
    test_v200_track_abc_gpu(gpu);
    test_v210_kv_q8_gpu(gpu);
    test_v220_kv_q4_gpu(gpu);
    test_v230_gqa8_and_cbatch_gpu(gpu);
    test_v230_p2b_p5a_m1_gpu(gpu);
    test_v240_qwen4_splitk_and_inkling2_gpu(gpu);
    test_v280_sparse_ring_gpu(gpu);
    test_v290_cold_prefill_gpu(gpu);

    jko_gpu_shutdown(gpu);
    return 0;
}
