// jaikooo-braid — Live gfx1151 GPU FP64 Differential Oracle & Bandwidth Prover for DeepSeek-V4.1-Flash-1214
// Tests ALL 11 native Wave32 kernels in build/ds41_kernels.hsaco against independent FP64 GGML references!
// Ninmu Labs (London, UK) — MIT License

#include "../jaikooo.h"
#include "ds41_quants.h"
#include "braid_pool.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng = 0x9e3779b97f4a7c15ULL;
static inline uint64_t xrng(void) {
    uint64_t x = rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FF;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 127 - 14;
            while ((m & 0x400) == 0) { m <<= 1; e--; }
            m &= 0x3FF;
            f = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000U | (m << 13);
    } else {
        f = s | ((e + 112) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static inline uint16_t f32_to_fp16(float x) {
    uint32_t f;
    memcpy(&f, &x, 4);
    uint32_t s = (f >> 16) & 0x8000U;
    int e = (int)((f >> 23) & 0xFF) - 127 + 15;
    uint32_t m = (f >> 13) & 0x3FFU;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00U);
    return (uint16_t)(s | ((uint32_t)e << 10) | m);
}

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return (uint16_t)(u >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// Exact FP64 Reference for custom JKO_D4 (Q4_A64, 144 B/256, 4.50 bpw)
static double ref_dot_d4(const uint8_t *row, const float *x, int K) {
    int nb = K / 256;
    double sum = 0.0;
    for (int bi = 0; bi < nb; bi++) {
        const uint8_t *blk = row + (size_t)bi * 144;
        uint16_t dm[8];
        memcpy(dm, blk, 16);
        const float *xb = x + (size_t)bi * 256;
        for (int g = 0; g < 4; g++) {
            double d = (double)fp16_to_f32(dm[2 * g]);
            double m = (double)fp16_to_f32(dm[2 * g + 1]);
            const uint8_t *qs = blk + 16 + g * 32;
            for (int i = 0; i < 32; i++) {
                double wlo = d * (double)(qs[i] & 0xFU) + m;
                double whi = d * (double)(qs[i] >> 4)   + m;
                sum += wlo * (double)xb[g * 64 + i] + whi * (double)xb[g * 64 + 32 + i];
            }
        }
    }
    return sum;
}

// ---------- Exact Verbatim GGML FP64 Reference Dequantizers ----------
static double ref_dot_iq1m(const uint8_t *row, const float *x, int K) {
    int nb = K / 256;
    double sum = 0.0;
    for (int i = 0; i < nb; i++) {
        const ds41_block_iq1_m_t *b = (const ds41_block_iq1_m_t *)(row + (size_t)i * 56);
        uint16_t sc[4];
        memcpy(sc, b->scales, 8);
        uint16_t sf16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
        double d = (double)fp16_to_f32(sf16);
        const uint8_t *qs = b->qs;
        const uint8_t *qh = b->qh;
        const float *xb = x + i * 256;
        for (int ib = 0; ib < 8; ib++) {
            double dl1 = d * (double)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7) + 1);
            double dl2 = d * (double)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);
            uint16_t idx[4] = {
                (uint16_t)(qs[0] | ((qh[0] << 8) & 0x700)),
                (uint16_t)(qs[1] | ((qh[0] << 4) & 0x700)),
                (uint16_t)(qs[2] | ((qh[1] << 8) & 0x700)),
                (uint16_t)(qs[3] | ((qh[1] << 4) & 0x700)),
            };
            double delta[4] = {
                (qh[0] & 0x08) ? -DS41_IQ1S_DELTA : DS41_IQ1S_DELTA,
                (qh[0] & 0x80) ? -DS41_IQ1S_DELTA : DS41_IQ1S_DELTA,
                (qh[1] & 0x08) ? -DS41_IQ1S_DELTA : DS41_IQ1S_DELTA,
                (qh[1] & 0x80) ? -DS41_IQ1S_DELTA : DS41_IQ1S_DELTA,
            };
            for (int l = 0; l < 4; l++) {
                double dl = (l < 2) ? dl1 : dl2;
                const int8_t *g = (const int8_t *)(ds41_iq1s_grid + idx[l]);
                for (int j = 0; j < 8; j++) {
                    sum += dl * ((double)g[j] + delta[l]) * (double)xb[ib * 32 + l * 8 + j];
                }
            }
            qs += 4; qh += 2;
        }
    }
    return sum;
}

static double ref_dot_iq2xxs(const uint8_t *row, const float *x, int K) {
    int nb = K / 256;
    double sum = 0.0;
    for (int i = 0; i < nb; i++) {
        const ds41_block_iq2_xxs_t *b = (const ds41_block_iq2_xxs_t *)(row + (size_t)i * 66);
        double d = (double)fp16_to_f32(b->d);
        const float *xb = x + i * 256;
        for (int ib = 0; ib < 8; ib++) {
            uint32_t aux32[2];
            memcpy(aux32, b->qs + 4 * ib, 8);
            const uint8_t *aux8 = (const uint8_t *)aux32;
            double db = d * (0.5 + (double)(aux32[1] >> 28)) * 0.25;
            for (int l = 0; l < 4; l++) {
                const uint8_t *g = (const uint8_t *)(ds41_iq2xxs_grid + aux8[l]);
                uint8_t signs = ds41_ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
                for (int j = 0; j < 8; j++) {
                    double w = db * (double)g[j] * ((signs & ds41_kmask_iq2xs[j]) ? -1.0 : 1.0);
                    sum += w * (double)xb[ib * 32 + l * 8 + j];
                }
            }
        }
    }
    return sum;
}

static double ref_dot_iq2xs(const uint8_t *row, const float *x, int K) {
    int nb = K / 256;
    double sum = 0.0;
    for (int i = 0; i < nb; i++) {
        const ds41_block_iq2_xs_t *b = (const ds41_block_iq2_xs_t *)(row + (size_t)i * 74);
        double d = (double)fp16_to_f32(b->d);
        const float *xb = x + i * 256;
        for (int ib = 0; ib < 8; ib++) {
            double db[2] = {
                d * (0.5 + (double)(b->scales[ib] & 0xF)) * 0.25,
                d * (0.5 + (double)(b->scales[ib] >> 4)) * 0.25,
            };
            for (int l = 0; l < 4; l++) {
                uint16_t q = b->qs[4 * ib + l];
                const uint8_t *g = (const uint8_t *)(ds41_iq2xs_grid + (q & 511));
                uint8_t signs = ds41_ksigns_iq2xs[q >> 9];
                for (int j = 0; j < 8; j++) {
                    double w = db[l / 2] * (double)g[j] * ((signs & ds41_kmask_iq2xs[j]) ? -1.0 : 1.0);
                    sum += w * (double)xb[ib * 32 + l * 8 + j];
                }
            }
        }
    }
    return sum;
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4));
    }
}

static double ref_dot_q5k(const uint8_t *row, const float *x, int K) {
    int nb = K / 256;
    double sum = 0.0;
    for (int i = 0; i < nb; i++) {
        const ds41_block_q5_k_t *b = (const ds41_block_q5_k_t *)(row + (size_t)i * 176);
        double d = (double)fp16_to_f32(b->d);
        double mn = (double)fp16_to_f32(b->dmin);
        const uint8_t *ql = b->qs;
        const uint8_t *qh = b->qh;
        const float *xb = x + i * 256;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, b->scales, &sc, &m);
            double d1 = d * sc, m1 = mn * m;
            get_scale_min_k4(is + 1, b->scales, &sc, &m);
            double d2 = d * sc, m2 = mn * m;
            for (int l = 0; l < 32; l++) {
                double w1 = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                sum += w1 * (double)xb[j + l];
            }
            for (int l = 0; l < 32; l++) {
                double w2 = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                sum += w2 * (double)xb[j + 32 + l];
            }
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
    return sum;
}

static double ref_dot_q8_0(const uint8_t *row, const float *x, int K) {
    int nb = K / 32;
    double sum = 0.0;
    for (int i = 0; i < nb; i++) {
        const ds41_block_q8_0_t *b = (const ds41_block_q8_0_t *)(row + (size_t)i * 34);
        double d = (double)fp16_to_f32(b->d);
        for (int l = 0; l < 32; l++) sum += d * (double)b->qs[l] * (double)x[i * 32 + l];
    }
    return sum;
}

static void *load_file(const char *path, size_t *sz) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = malloc((size_t)n);
    if (fread(p, 1, (size_t)n, f) != (size_t)n) { free(p); fclose(f); return NULL; }
    fclose(f);
    *sz = (size_t)n;
    return p;
}

typedef struct __attribute__((packed)) {
    uint64_t W, x, y, luts;
    uint32_t M, K;
    float    scale;
    uint32_t add_flag;
} ka_iq_t;

typedef struct __attribute__((packed)) {
    uint64_t W, x, y;
    uint32_t M, K;
    float    scale;
    uint32_t add_flag;
} ka_gemv_t;

int main(void) {
    printf("========================================================================\n");
    printf("  jaikooo-braid — DeepSeek-V4.1-Flash-1214 Live gfx1151 FP64 Oracles\n");
    printf("========================================================================\n");

    size_t hsz = 0;
    void *hsaco = load_file("build/ds41_kernels.hsaco", &hsz);
    if (!hsaco) { fprintf(stderr, "Missing build/ds41_kernels.hsaco\n"); return 1; }

    jko_gpu_t *gpu = jko_gpu_init();
    if (!gpu || jko_gpu_load_hsaco(gpu, hsaco, hsz) != 0) return 1;
    free(hsaco);

    // Upload 68 KiB GPU-cached GGML + FP16 LUTs to Tier-1 coarse UMA
    ds41_gpu_luts_t *d_luts = braid_hsa_alloc_tier1_coarse(sizeof(ds41_gpu_luts_t));
    if (!d_luts) d_luts = jko_gpu_alloc_uma(gpu, sizeof(ds41_gpu_luts_t));
    memset(d_luts, 0, sizeof(*d_luts));
    ds41_init_gpu_luts(d_luts);

    const uint32_t M = 128, K = 5120; // exact DeepSeek-V4.1 hidden dim!
    float *x = jko_gpu_alloc_uma(gpu, K * sizeof(float));
    float *y = jko_gpu_alloc_uma(gpu, M * sizeof(float));
    for (uint32_t i = 0; i < K; i++) x[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;

    int fails = 0;
    const uint32_t wg = 128, grid = ((M + 3) / 4) * 128;

    // 1. IQ1_M Oracle
    {
        jko_kernel_t k;
        jko_gpu_get_kernel(gpu, "ds41_gemv_iq1m_w32", &k);
        size_t wbytes = (size_t)M * (K / 256) * 56;
        uint8_t *W = jko_gpu_alloc_uma(gpu, wbytes);
        for (uint32_t r = 0; r < M; r++) {
            for (uint32_t b = 0; b < K / 256; b++) {
                ds41_block_iq1_m_t *blk = (ds41_block_iq1_m_t *)(W + ((size_t)r * (K / 256) + b) * 56);
                for (int i = 0; i < 32; i++) blk->qs[i] = (uint8_t)(xrng() & 0xFF);
                for (int i = 0; i < 16; i++) blk->qh[i] = (uint8_t)(xrng() & 0xFF);
                uint16_t df16 = f32_to_fp16(0.02f + (float)(xrng() % 100) * 0.0005f);
                uint16_t sc[4];
                for (int i = 0; i < 4; i++) sc[i] = (uint16_t)(xrng() & 0x0FFF);
                sc[0] |= (uint16_t)((df16 & 0x000F) << 12);
                sc[1] |= (uint16_t)((df16 & 0x00F0) << 8);
                sc[2] |= (uint16_t)((df16 & 0x0F00) << 4);
                sc[3] |= (uint16_t)(df16 & 0xF000);
                memcpy(blk->scales, sc, 8);
            }
        }
        ka_iq_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y,
                       (uint64_t)(uintptr_t)d_luts, M, K, 1.5f, 0 };
        jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
        jko_gpu_flush_sync(gpu, NULL);
        double max_err = 0.0;
        for (uint32_t r = 0; r < M; r++) {
            double ref = ref_dot_iq1m(W + (size_t)r * (K / 256) * 56, x, (int)K) * 1.5;
            double e = fabs((double)y[r] - ref);
            if (e > max_err) max_err = e;
        }
        printf("  [ORACLE 1] ds41_gemv_iq1m_w32   (M=%u,K=%u) : max_abs_err=%.2e  [%s]\n",
               M, K, max_err, max_err < 1e-4 ? "PASS" : "FAIL");
        if (max_err >= 1e-4) fails++;
        jko_gpu_free(gpu, W);
    }

    // 2. IQ2_XXS Oracle
    {
        jko_kernel_t k;
        jko_gpu_get_kernel(gpu, "ds41_gemv_iq2xxs_w32", &k);
        size_t wbytes = (size_t)M * (K / 256) * 66;
        uint8_t *W = jko_gpu_alloc_uma(gpu, wbytes);
        for (uint32_t r = 0; r < M; r++) {
            for (uint32_t b = 0; b < K / 256; b++) {
                ds41_block_iq2_xxs_t *blk = (ds41_block_iq2_xxs_t *)(W + ((size_t)r * (K / 256) + b) * 66);
                blk->d = f32_to_fp16(0.02f + (float)(xrng() % 100) * 0.0005f);
                for (int i = 0; i < 32; i++) blk->qs[i] = (uint16_t)(xrng() & 0xFFFF);
            }
        }
        ka_iq_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y,
                       (uint64_t)(uintptr_t)d_luts, M, K, 1.0f, 0 };
        jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
        jko_gpu_flush_sync(gpu, NULL);
        double max_err = 0.0;
        for (uint32_t r = 0; r < M; r++) {
            double ref = ref_dot_iq2xxs(W + (size_t)r * (K / 256) * 66, x, (int)K);
            double e = fabs((double)y[r] - ref);
            if (e > max_err) max_err = e;
        }
        printf("  [ORACLE 2] ds41_gemv_iq2xxs_w32 (M=%u,K=%u) : max_abs_err=%.2e  [%s]\n",
               M, K, max_err, max_err < 1e-4 ? "PASS" : "FAIL");
        if (max_err >= 1e-4) fails++;
        jko_gpu_free(gpu, W);
    }

    // 3. IQ2_XS Oracle
    {
        jko_kernel_t k;
        jko_gpu_get_kernel(gpu, "ds41_gemv_iq2xs_w32", &k);
        size_t wbytes = (size_t)M * (K / 256) * 74;
        uint8_t *W = jko_gpu_alloc_uma(gpu, wbytes);
        for (uint32_t r = 0; r < M; r++) {
            for (uint32_t b = 0; b < K / 256; b++) {
                ds41_block_iq2_xs_t *blk = (ds41_block_iq2_xs_t *)(W + ((size_t)r * (K / 256) + b) * 74);
                blk->d = f32_to_fp16(0.02f + (float)(xrng() % 100) * 0.0005f);
                for (int i = 0; i < 32; i++) blk->qs[i] = (uint16_t)(xrng() & 0xFFFF);
                for (int i = 0; i < 8; i++)  blk->scales[i] = (uint8_t)(xrng() & 0xFF);
            }
        }
        ka_iq_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y,
                       (uint64_t)(uintptr_t)d_luts, M, K, 1.0f, 0 };
        jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
        jko_gpu_flush_sync(gpu, NULL);
        double max_err = 0.0;
        for (uint32_t r = 0; r < M; r++) {
            double ref = ref_dot_iq2xs(W + (size_t)r * (K / 256) * 74, x, (int)K);
            double e = fabs((double)y[r] - ref);
            if (e > max_err) max_err = e;
        }
        printf("  [ORACLE 3] ds41_gemv_iq2xs_w32  (M=%u,K=%u) : max_abs_err=%.2e  [%s]\n",
               M, K, max_err, max_err < 1e-4 ? "PASS" : "FAIL");
        if (max_err >= 1e-4) fails++;
        jko_gpu_free(gpu, W);
    }

    // 4. Q5_K Oracle
    {
        jko_kernel_t k;
        jko_gpu_get_kernel(gpu, "ds41_gemv_q5k_w32", &k);
        size_t wbytes = (size_t)M * (K / 256) * 176;
        uint8_t *W = jko_gpu_alloc_uma(gpu, wbytes);
        for (uint32_t r = 0; r < M; r++) {
            for (uint32_t b = 0; b < K / 256; b++) {
                ds41_block_q5_k_t *blk = (ds41_block_q5_k_t *)(W + ((size_t)r * (K / 256) + b) * 176);
                blk->d    = f32_to_fp16(0.01f + (float)(xrng() % 50) * 0.0002f);
                blk->dmin = f32_to_fp16(0.005f + (float)(xrng() % 30) * 0.0002f);
                for (int i = 0; i < 12; i++)  blk->scales[i] = (uint8_t)(xrng() & 0xFF);
                for (int i = 0; i < 32; i++)  blk->qh[i]     = (uint8_t)(xrng() & 0xFF);
                for (int i = 0; i < 128; i++) blk->qs[i]     = (uint8_t)(xrng() & 0xFF);
            }
        }
        ka_gemv_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y, M, K, 1.0f, 0 };
        jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
        jko_gpu_flush_sync(gpu, NULL);
        double max_err = 0.0;
        for (uint32_t r = 0; r < M; r++) {
            double ref = ref_dot_q5k(W + (size_t)r * (K / 256) * 176, x, (int)K);
            double e = fabs((double)y[r] - ref);
            if (e > max_err) max_err = e;
        }
        printf("  [ORACLE 4] ds41_gemv_q5k_w32    (M=%u,K=%u) : max_abs_err=%.2e  [%s]\n",
               M, K, max_err, max_err < 1e-3 ? "PASS" : "FAIL");
        if (max_err >= 1e-3) fails++;
        jko_gpu_free(gpu, W);
    }

    // 5. Q8_0 Oracle
    {
        jko_kernel_t k;
        jko_gpu_get_kernel(gpu, "ds41_gemv_q8_0_w32", &k);
        size_t wbytes = (size_t)M * (K / 32) * 34;
        uint8_t *W = jko_gpu_alloc_uma(gpu, wbytes);
        for (uint32_t r = 0; r < M; r++) {
            for (uint32_t b = 0; b < K / 32; b++) {
                ds41_block_q8_0_t *blk = (ds41_block_q8_0_t *)(W + ((size_t)r * (K / 32) + b) * 34);
                blk->d = f32_to_fp16(0.01f + (float)(xrng() % 50) * 0.0002f);
                for (int i = 0; i < 32; i++) blk->qs[i] = (int8_t)((int)(xrng() % 255) - 127);
            }
        }
        ka_gemv_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y, M, K, 1.0f, 0 };
        jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
        jko_gpu_flush_sync(gpu, NULL);
        double max_err = 0.0;
        for (uint32_t r = 0; r < M; r++) {
            double ref = ref_dot_q8_0(W + (size_t)r * (K / 32) * 34, x, (int)K);
            double e = fabs((double)y[r] - ref);
            if (e > max_err) max_err = e;
        }
        printf("  [ORACLE 5] ds41_gemv_q8_0_w32   (M=%u,K=%u) : max_abs_err=%.2e  [%s]\n",
               M, K, max_err, max_err < 1e-3 ? "PASS" : "FAIL");
        if (max_err >= 1e-3) fails++;
        jko_gpu_free(gpu, W);
    }

    // 6. BF16 Oracle
    {
        jko_kernel_t k;
        jko_gpu_get_kernel(gpu, "ds41_gemv_bf16_w32", &k);
        uint16_t *W = jko_gpu_alloc_uma(gpu, (size_t)M * K * 2);
        for (size_t i = 0; i < (size_t)M * K; i++) W[i] = f32_to_bf16(((float)(xrng() % 2001) - 1000.0f) * 0.001f);
        ka_gemv_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y, M, K, 1.0f, 0 };
        jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
        jko_gpu_flush_sync(gpu, NULL);
        double max_err = 0.0;
        for (uint32_t r = 0; r < M; r++) {
            double ref = 0.0;
            for (uint32_t i = 0; i < K; i++) ref += (double)bf16_to_f32(W[(size_t)r * K + i]) * (double)x[i];
            double e = fabs((double)y[r] - ref);
            if (e > max_err) max_err = e;
        }
        printf("  [ORACLE 6] ds41_gemv_bf16_w32   (M=%u,K=%u) : max_abs_err=%.2e  [%s]\n",
               M, K, max_err, max_err < 1e-4 ? "PASS" : "FAIL");
        if (max_err >= 1e-4) fails++;
        jko_gpu_free(gpu, W);
    }

    // 7. RMSNorm + SwiGLU-Clamp + mHC Post + MLA Attention + Lightning Indexer Oracles
    {
        // 7a. SwiGLU-Clamp
        jko_kernel_t k_sw;
        jko_gpu_get_kernel(gpu, "ds41_swiglu_clamp_w32", &k_sw);
        float *g = jko_gpu_alloc_uma(gpu, 2304 * 4), *u = jko_gpu_alloc_uma(gpu, 2304 * 4), *o = jko_gpu_alloc_uma(gpu, 2304 * 4);
        for (int i = 0; i < 2304; i++) {
            g[i] = ((float)(xrng() % 3001) - 1500.0f) * 0.01f; // range [-15, +15] tests clamp=10!
            u[i] = ((float)(xrng() % 3001) - 1500.0f) * 0.01f;
        }
        struct __attribute__((packed)) { uint64_t g, u, o; uint32_t N; float lim; } kas = {
            (uint64_t)(uintptr_t)g, (uint64_t)(uintptr_t)u, (uint64_t)(uintptr_t)o, 2304, 10.0f
        };
        jko_gpu_enqueue(gpu, &k_sw, &kas, sizeof(kas), ((2304 + 255) / 256) * 256, 256);
        jko_gpu_flush_sync(gpu, NULL);
        double max_err = 0.0;
        for (int i = 0; i < 2304; i++) {
            double gv = fmin((double)g[i], 10.0);
            double uv = fmax(-10.0, fmin((double)u[i], 10.0));
            double ref = (gv / (1.0 + exp(-gv))) * uv;
            double e = fabs((double)o[i] - ref);
            if (e > max_err) max_err = e;
        }
        printf("  [ORACLE 7] ds41_swiglu_clamp    (N=2304,L=10) : max_abs_err=%.2e  [%s]\n",
               max_err, max_err < 1e-4 ? "PASS" : "FAIL");
        if (max_err >= 1e-4) fails++;
        jko_gpu_free(gpu, g); jko_gpu_free(gpu, u); jko_gpu_free(gpu, o);

        // 7b. MLA Attention (64 heads, d=512, n_raw=16, n_sel=32, sinks!)
        jko_kernel_t k_mla;
        jko_gpu_get_kernel(gpu, "ds41_mla_attn_w32", &k_mla);
        uint32_t H = 64, Dh = 512, n_raw = 16, n_sel = 32, n_comp = 64;
        float *q = jko_gpu_alloc_uma(gpu, H * Dh * 4);
        float *kr = jko_gpu_alloc_uma(gpu, n_raw * Dh * 4);
        float *kc = jko_gpu_alloc_uma(gpu, n_comp * 640 * 4);
        int32_t *tk = jko_gpu_alloc_uma(gpu, n_sel * 4);
        float *sn = jko_gpu_alloc_uma(gpu, H * 4);
        float *ao = jko_gpu_alloc_uma(gpu, H * Dh * 4);
        for (uint32_t i = 0; i < H * Dh; i++) q[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.002f;
        for (uint32_t i = 0; i < n_raw * Dh; i++) kr[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.002f;
        for (uint32_t i = 0; i < n_comp * 640; i++) kc[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.002f;
        for (uint32_t i = 0; i < n_sel; i++) tk[i] = (int32_t)(i * 2);
        for (uint32_t i = 0; i < H; i++) sn[i] = ((float)(xrng() % 1001) - 500.0f) * 0.005f;
        float sc = 1.0f / sqrtf((float)Dh);
        struct __attribute__((packed)) { uint64_t q, kr, kc, tk, sn, ao; uint32_t nr, ns; float sc; } kam = {
            (uint64_t)(uintptr_t)q, (uint64_t)(uintptr_t)kr, (uint64_t)(uintptr_t)kc,
            (uint64_t)(uintptr_t)tk, (uint64_t)(uintptr_t)sn, (uint64_t)(uintptr_t)ao, n_raw, n_sel, sc
        };
        jko_gpu_enqueue(gpu, &k_mla, &kam, sizeof(kam), H * 32, 32);
        jko_gpu_flush_sync(gpu, NULL);
        double mla_err = 0.0;
        for (uint32_t h = 0; h < H; h++) {
            double scs[64], mx = sn[h];
            for (uint32_t t = 0; t < n_raw + n_sel; t++) {
                const float *kp = (t < n_raw) ? (kr + t * Dh) : (kc + tk[t - n_raw] * 640);
                double dot = 0.0;
                for (uint32_t d = 0; d < Dh; d++) dot += (double)q[h * Dh + d] * (double)kp[d];
                scs[t] = dot * (double)sc;
                if (scs[t] > mx) mx = scs[t];
            }
            double lsum = exp((double)sn[h] - mx);
            double wts[64];
            for (uint32_t t = 0; t < n_raw + n_sel; t++) { wts[t] = exp(scs[t] - mx); lsum += wts[t]; }
            for (uint32_t d = 0; d < Dh; d++) {
                double acc = 0.0;
                for (uint32_t t = 0; t < n_raw + n_sel; t++) {
                    const float *kp = (t < n_raw) ? (kr + t * Dh) : (kc + tk[t - n_raw] * 640);
                    acc += wts[t] * (double)kp[d];
                }
                double ref = acc / lsum;
                double e = fabs((double)ao[h * Dh + d] - ref);
                if (e > mla_err) mla_err = e;
            }
        }
        printf("  [ORACLE 8] ds41_mla_attn_w32    (64H,d=512)   : max_abs_err=%.2e  [%s]\n",
               mla_err, mla_err < 1e-5 ? "PASS" : "FAIL");
        if (mla_err >= 1e-5) fails++;

        // 7c. Lightning Indexer
        jko_kernel_t k_idx;
        jko_gpu_get_kernel(gpu, "ds41_indexer_score_w32", &k_idx);
        float *iq = jko_gpu_alloc_uma(gpu, 32 * 128 * 4), *iw = jko_gpu_alloc_uma(gpu, 32 * 4), *isc = jko_gpu_alloc_uma(gpu, n_comp * 4);
        for (int i = 0; i < 32 * 128; i++) iq[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.005f;
        for (int i = 0; i < 32; i++) iw[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.002f;
        struct __attribute__((packed)) { uint64_t iq, kc, iw, isc; uint32_t nc; } kai = {
            (uint64_t)(uintptr_t)iq, (uint64_t)(uintptr_t)kc, (uint64_t)(uintptr_t)iw, (uint64_t)(uintptr_t)isc, n_comp
        };
        jko_gpu_enqueue(gpu, &k_idx, &kai, sizeof(kai), n_comp * 32, 32);
        jko_gpu_flush_sync(gpu, NULL);
        double idx_err = 0.0;
        for (uint32_t c = 0; c < n_comp; c++) {
            const float *ik = kc + c * 640 + 512;
            double s = 0.0;
            for (int h = 0; h < 32; h++) {
                double d = 0.0;
                for (int j = 0; j < 128; j++) d += (double)iq[h * 128 + j] * (double)ik[j];
                if (d > 0.0) s += d * (double)iw[h];
            }
            double e = fabs((double)isc[c] - s);
            if (e > idx_err) idx_err = e;
        }
        printf("  [ORACLE 9] ds41_indexer_score   (32H,nc=64)   : max_abs_err=%.2e  [%s]\n",
               idx_err, idx_err < 1e-4 ? "PASS" : "FAIL");
        if (idx_err >= 1e-4) fails++;

        jko_gpu_free(gpu, q); jko_gpu_free(gpu, kr); jko_gpu_free(gpu, kc);
        jko_gpu_free(gpu, tk); jko_gpu_free(gpu, sn); jko_gpu_free(gpu, ao);
        jko_gpu_free(gpu, iq); jko_gpu_free(gpu, iw); jko_gpu_free(gpu, isc);
    }

    // 7d. Phase 2 GPU Oracles (10..20): mHC, RoPE/YaRN, F32, MXFP4, & ALL 7 Batched B=1..5 GEMMs!
    {
        // [ORACLE 10] ds41_hc_mixes_proj_w32 + ds41_hc_sinkhorn_w32 + ds41_hc_pre_w32
        jko_kernel_t k_hcm, k_hcs, k_hcp;
        jko_gpu_get_kernel(gpu, "ds41_hc_mixes_proj_w32", &k_hcm);
        jko_gpu_get_kernel(gpu, "ds41_hc_sinkhorn_w32", &k_hcs);
        jko_gpu_get_kernel(gpu, "ds41_hc_pre_w32", &k_hcp);
        uint32_t D = 5120, D4 = D * 4;
        float *inpL = jko_gpu_alloc_uma(gpu, D4 * 4);
        float *hcfn = jko_gpu_alloc_uma(gpu, 24 * D4 * 4);
        float *hcm  = jko_gpu_alloc_uma(gpu, 24 * 4);
        float *hcsc = jko_gpu_alloc_uma(gpu, 3 * 4);
        float *hcb  = jko_gpu_alloc_uma(gpu, 24 * 4);
        float *pre  = jko_gpu_alloc_uma(gpu, 4 * 4);
        float *post = jko_gpu_alloc_uma(gpu, 4 * 4);
        float *comb = jko_gpu_alloc_uma(gpu, 16 * 4);
        float *cur  = jko_gpu_alloc_uma(gpu, D * 4);
        for (uint32_t i = 0; i < D4; i++) inpL[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.002f;
        for (uint32_t i = 0; i < 24 * D4; i++) hcfn[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;
        for (int i = 0; i < 3; i++) hcsc[i] = 0.05f * (float)(i + 1);
        for (int i = 0; i < 24; i++) hcb[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;
        struct __attribute__((packed)) { uint64_t inp, fn, out; uint32_t d4; float eps; } ka_m = {
            (uint64_t)(uintptr_t)inpL, (uint64_t)(uintptr_t)hcfn, (uint64_t)(uintptr_t)hcm, D4, 1e-20f
        };
        struct __attribute__((packed)) { uint64_t m, s, b, pr, po, cb; float eps; uint32_t it; } ka_s = {
            (uint64_t)(uintptr_t)hcm, (uint64_t)(uintptr_t)hcsc, (uint64_t)(uintptr_t)hcb,
            (uint64_t)(uintptr_t)pre, (uint64_t)(uintptr_t)post, (uint64_t)(uintptr_t)comb, 1e-20f, 20
        };
        struct __attribute__((packed)) { uint64_t inp, pr, out; uint32_t d, hp; } ka_p = {
            (uint64_t)(uintptr_t)inpL, (uint64_t)(uintptr_t)pre, (uint64_t)(uintptr_t)cur, D, 1
        };
        jko_gpu_enqueue(gpu, &k_hcm, &ka_m, sizeof(ka_m), 24 * 256, 256);
        jko_gpu_enqueue(gpu, &k_hcs, &ka_s, sizeof(ka_s), 32, 32);
        jko_gpu_enqueue(gpu, &k_hcp, &ka_p, sizeof(ka_p), ((D + 255) / 256) * 256, 256);
        jko_gpu_flush_sync(gpu, NULL);

        double ss = 0.0;
        for (uint32_t i = 0; i < D4; i++) ss += (double)inpL[i] * (double)inpL[i];
        double rt = sqrt(ss / (double)D4 + 1e-20);
        double ref_m[24], ref_pre[4], ref_post[4], ref_c[16];
        for (int r = 0; r < 24; r++) {
            double d = 0.0;
            for (uint32_t i = 0; i < D4; i++) d += (double)hcfn[(size_t)r * D4 + i] * (double)inpL[i];
            ref_m[r] = d / rt;
        }
        for (int i = 0; i < 4; i++) {
            ref_pre[i] = 1.0 / (1.0 + exp(-(ref_m[i] * hcsc[0] + hcb[i]))) + 1e-20;
            ref_post[i] = 2.0 / (1.0 + exp(-(ref_m[4 + i] * hcsc[1] + hcb[4 + i])));
        }
        for (int s = 0; s < 4; s++) {
            double mx = -1e30;
            for (int d = 0; d < 4; d++) {
                double v = ref_m[8 + d + 4 * s] * hcsc[2] + hcb[8 + d + 4 * s];
                ref_c[d + 4 * s] = v;
                if (v > mx) mx = v;
            }
            double sm = 0.0;
            for (int d = 0; d < 4; d++) { ref_c[d + 4 * s] = exp(ref_c[d + 4 * s] - mx); sm += ref_c[d + 4 * s]; }
            for (int d = 0; d < 4; d++) ref_c[d + 4 * s] = ref_c[d + 4 * s] / sm + 1e-20;
        }
        for (int it = 0; it < 20; it++) {
            if (it > 0) {
                for (int s = 0; s < 4; s++) {
                    double sm = 1e-20;
                    for (int d = 0; d < 4; d++) sm += ref_c[d + 4 * s];
                    for (int d = 0; d < 4; d++) ref_c[d + 4 * s] /= sm;
                }
            }
            for (int d = 0; d < 4; d++) {
                double sm = 1e-20;
                for (int s = 0; s < 4; s++) sm += ref_c[d + 4 * s];
                for (int s = 0; s < 4; s++) ref_c[d + 4 * s] /= sm;
            }
        }
        double hc_err = 0.0;
        for (int i = 0; i < 4; i++) {
            hc_err = fmax(hc_err, fabs(pre[i] - ref_pre[i]));
            hc_err = fmax(hc_err, fabs(post[i] - ref_post[i]));
        }
        for (int i = 0; i < 16; i++) hc_err = fmax(hc_err, fabs(comb[i] - ref_c[i]));
        for (uint32_t d = 0; d < D; d++) {
            double r = 0.0;
            for (int s = 0; s < 4; s++) r += ref_pre[s] * inpL[(size_t)s * D + d];
            hc_err = fmax(hc_err, fabs(cur[d] - r));
        }
        printf("  [ORACLE 10] ds41_hc_mix+sk20+pre (D=5120)     : max_abs_err=%.2e  [%s]\n",
               hc_err, hc_err < 1e-5 ? "PASS" : "FAIL");
        if (hc_err >= 1e-5) fails++;
        jko_gpu_free(gpu, inpL); jko_gpu_free(gpu, hcfn); jko_gpu_free(gpu, hcm);
        jko_gpu_free(gpu, hcsc); jko_gpu_free(gpu, hcb); jko_gpu_free(gpu, pre);
        jko_gpu_free(gpu, post); jko_gpu_free(gpu, comb); jko_gpu_free(gpu, cur);

        // [ORACLE 11] ds41_rope_off_w32 (YaRN forward + standard inverse de-RoPE)
        jko_kernel_t k_rp;
        jko_gpu_get_kernel(gpu, "ds41_rope_off_w32", &k_rp);
        float *rv = jko_gpu_alloc_uma(gpu, 64 * 512 * 4);
        float *rv0 = malloc(64 * 512 * 4);
        for (int i = 0; i < 64 * 512; i++) rv[i] = rv0[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.005f;
        float fb = 10000.0f, yf = 40.0f;
        float low_c = floorf((64.0f * logf(4096.0f / (32.0f * 2.0f * (float)M_PI))) / (2.0f * logf(fb)));
        float high_c = ceilf((64.0f * logf(4096.0f / (1.0f * 2.0f * (float)M_PI))) / (2.0f * logf(fb)));
        float ms = 0.1f * logf(yf) + 1.0f;
        struct __attribute__((packed)) {
            uint64_t v; uint32_t hd, nn, nr, pos; float fb; uint32_t iy; float yf, lc, hc, ms; uint32_t inv;
        } ka_r = { (uint64_t)(uintptr_t)rv, 512, 448, 64, 317, fb, 1, yf, low_c, high_c, ms, 0 };
        jko_gpu_enqueue(gpu, &k_rp, &ka_r, sizeof(ka_r), 64 * 32, 32);
        jko_gpu_flush_sync(gpu, NULL);
        double rp_err = 0.0;
        for (int h = 0; h < 64; h++) {
            for (int p = 0; p < 32; p++) {
                double fr = pow((double)fb, -2.0 * p / 64.0);
                double ramp = fmax(0.0, fmin(1.0, ((double)p - low_c) / fmax((double)(high_c - low_c), 1e-3)));
                fr = fr * (1.0 - ramp) + (fr / yf) * ramp;
                double th = 317.0 * fr;
                double cs = cos(th) * ms, sn = sin(th) * ms;
                double x0 = rv0[h * 512 + 448 + 2 * p], x1 = rv0[h * 512 + 448 + 2 * p + 1];
                rp_err = fmax(rp_err, fabs(rv[h * 512 + 448 + 2 * p] - (x0 * cs - x1 * sn)));
                rp_err = fmax(rp_err, fabs(rv[h * 512 + 448 + 2 * p + 1] - (x0 * sn + x1 * cs)));
            }
        }
        printf("  [ORACLE 11] ds41_rope_off_w32    (64H,YaRN)   : max_abs_err=%.2e  [%s]\n",
               rp_err, rp_err < 1e-4 ? "PASS" : "FAIL");
        if (rp_err >= 1e-4) fails++;
        jko_gpu_free(gpu, rv); free(rv0);

        // [ORACLE 12] ds41_gemv_mxfp4_w32 (ALL 16 E2M1 nibbles + E8M0 edge cases e=0,1,2,127,130!)
        jko_kernel_t k_mx, k_mx5;
        jko_gpu_get_kernel(gpu, "ds41_gemv_mxfp4_w32", &k_mx);
        jko_gpu_get_kernel(gpu, "ds41_gemm_mxfp4_b5_w32", &k_mx5);
        static const int8_t kv_mx[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
        size_t mx_row_b = (size_t)(K / 32) * 17;
        uint8_t *Wmx = jko_gpu_alloc_uma(gpu, (size_t)M * mx_row_b);
        for (uint32_t r = 0; r < M; r++) {
            for (uint32_t bi = 0; bi < K / 32; bi++) {
                uint8_t *blk = Wmx + (size_t)r * mx_row_b + (size_t)bi * 17;
                // Explicitly exercise e=0, 1, 2, 120..130!
                uint8_t ev = (bi == 0) ? 0 : (bi == 1) ? 1 : (bi == 2) ? 2 : (uint8_t)(122 + (xrng() % 8));
                blk[0] = ev;
                for (int j = 0; j < 16; j++) blk[1 + j] = (uint8_t)(xrng() & 0xFF);
            }
        }
        ka_gemv_t kamx = { (uint64_t)(uintptr_t)Wmx, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y, M, K, 1.0f, 0 };
        jko_gpu_enqueue(gpu, &k_mx, &kamx, sizeof(kamx), grid, wg);
        jko_gpu_flush_sync(gpu, NULL);
        double mx_err = 0.0;
        for (uint32_t r = 0; r < M; r++) {
            double ref = 0.0;
            const uint8_t *rowp = Wmx + (size_t)r * mx_row_b;
            for (uint32_t bi = 0; bi < K / 32; bi++) {
                const uint8_t *blk = rowp + (size_t)bi * 17;
                uint8_t e = blk[0];
                uint32_t bits = (e < 2) ? (0x00200000U << e) : ((uint32_t)(e - 1) << 23);
                float dh; memcpy(&dh, &bits, 4);
                for (int j = 0; j < 16; j++) {
                    ref += (double)kv_mx[blk[1 + j] & 0xF] * (double)dh * (double)x[bi * 32 + j];
                    ref += (double)kv_mx[blk[1 + j] >> 4]  * (double)dh * (double)x[bi * 32 + 16 + j];
                }
            }
            mx_err = fmax(mx_err, fabs((double)y[r] - ref));
        }
        printf("  [ORACLE 12] ds41_gemv_mxfp4_w32  (e=0,1,2,127): max_abs_err=%.2e  [%s]\n",
               mx_err, mx_err < 1e-3 ? "PASS" : "FAIL");
        if (mx_err >= 1e-3) fails++;

        // [ORACLE 13..19] ALL 7 Batched B=1..5 GEMMs (Q5_K, Q8_0, BF16, IQ1_M, IQ2_XXS, IQ2_XS, MXFP4)!
        float *x5 = jko_gpu_alloc_uma(gpu, (size_t)5 * K * 4);
        float *y5 = jko_gpu_alloc_uma(gpu, (size_t)5 * M * 4);
        for (uint32_t i = 0; i < 5 * K; i++) x5[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;
        typedef struct __attribute__((packed)) {
            uint64_t W, x, y; uint32_t M, K, B; float sc; uint32_t add;
        } ka_b5_t;
        typedef struct __attribute__((packed)) {
            uint64_t W, x, y, luts; uint32_t M, K, mask; float w0, w1, w2, w3, w4; uint32_t add;
        } ka_iq_b5_t;
        typedef struct __attribute__((packed)) {
            uint64_t W, x, y; uint32_t M, K, mask; float w0, w1, w2, w3, w4; uint32_t add;
        } ka_mx_b5_t;

        // 13. Q5_K B=5
        {
            jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_b5_w32", &k);
            size_t rb = (size_t)(K / 256) * 176;
            uint8_t *W = jko_gpu_alloc_uma(gpu, (size_t)M * rb);
            for (size_t i = 0; i < (size_t)M * rb; i++) W[i] = (uint8_t)(xrng() & 0xFF);
            for (uint32_t r = 0; r < M; r++) for (uint32_t bi = 0; bi < K / 256; bi++) {
                uint8_t *blk = W + (size_t)r * rb + (size_t)bi * 176;
                uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
            }
            ka_b5_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x5, (uint64_t)(uintptr_t)y5, M, K, 5, 1.0f, 0 };
            jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
            jko_gpu_flush_sync(gpu, NULL);
            double err = 0.0;
            for (uint32_t b = 0; b < 5; b++) for (uint32_t r = 0; r < M; r++)
                err = fmax(err, fabs((double)y5[b * M + r] - ref_dot_q5k(W + (size_t)r * rb, x5 + b * K, (int)K)));
            printf("  [ORACLE 13] ds41_gemm_q5k_b5     (B=5)        : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
            if (err >= 1e-3) fails++;
            jko_gpu_free(gpu, W);
        }
        // 14. Q8_0 B=3 (tests B < 5 clamped pointers!)
        {
            jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_q8_0_b5_w32", &k);
            size_t rb = (size_t)(K / 32) * 34;
            uint8_t *W = jko_gpu_alloc_uma(gpu, (size_t)M * rb);
            for (uint32_t r = 0; r < M; r++) for (uint32_t bi = 0; bi < K / 32; bi++) {
                uint8_t *blk = W + (size_t)r * rb + (size_t)bi * 34;
                uint16_t d = f32_to_fp16(0.01f); memcpy(blk, &d, 2);
                for (int j = 0; j < 32; j++) blk[2 + j] = (uint8_t)(int8_t)((int)(xrng() % 251) - 125);
            }
            memset(y5, 0, (size_t)5 * M * 4);
            ka_b5_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x5, (uint64_t)(uintptr_t)y5, M, K, 3, 1.0f, 0 };
            jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
            jko_gpu_flush_sync(gpu, NULL);
            double err = 0.0;
            for (uint32_t b = 0; b < 3; b++) for (uint32_t r = 0; r < M; r++)
                err = fmax(err, fabs((double)y5[b * M + r] - ref_dot_q8_0(W + (size_t)r * rb, x5 + b * K, (int)K)));
            // Also assert slots 3 & 4 were NOT overwritten!
            for (uint32_t b = 3; b < 5; b++) for (uint32_t r = 0; r < M; r++)
                if (y5[b * M + r] != 0.0f) err = 999.0;
            printf("  [ORACLE 14] ds41_gemm_q8_0_b5    (B=3 clamp)  : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
            if (err >= 1e-3) fails++;
            jko_gpu_free(gpu, W);
        }
        // 15. BF16 B=5
        {
            jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_bf16_b5_w32", &k);
            uint16_t *W = jko_gpu_alloc_uma(gpu, (size_t)M * K * 2);
            for (size_t i = 0; i < (size_t)M * K; i++) W[i] = f32_to_bf16(((float)(xrng() % 2001) - 1000.0f) * 0.001f);
            ka_b5_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x5, (uint64_t)(uintptr_t)y5, M, K, 5, 1.0f, 0 };
            jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
            jko_gpu_flush_sync(gpu, NULL);
            double err = 0.0;
            for (uint32_t b = 0; b < 5; b++) for (uint32_t r = 0; r < M; r++) {
                double ref = 0.0;
                for (uint32_t i = 0; i < K; i++) ref += (double)bf16_to_f32(W[(size_t)r * K + i]) * (double)x5[b * K + i];
                err = fmax(err, fabs((double)y5[b * M + r] - ref));
            }
            printf("  [ORACLE 15] ds41_gemm_bf16_b5    (B=5)        : max_abs_err=%.2e  [%s]\n", err, err < 1e-4 ? "PASS" : "FAIL");
            if (err >= 1e-4) fails++;
            jko_gpu_free(gpu, W);
        }
        // 16. IQ1_M masked B=5 (mask=0b10101, per-token weights + add_flag=1!)
        {
            jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_iq1m_b5_w32", &k);
            size_t rb = (size_t)(K / 256) * 56;
            uint8_t *W = jko_gpu_alloc_uma(gpu, (size_t)M * rb);
            for (size_t i = 0; i < (size_t)M * rb; i++) W[i] = (uint8_t)(xrng() & 0xFF);
            for (uint32_t r = 0; r < M; r++) for (uint32_t bi = 0; bi < K / 256; bi++) {
                uint16_t sc[4]; uint8_t *blk = W + (size_t)r * rb + (size_t)bi * 56;
                memcpy(sc, blk + 48, 8);
                uint16_t d = f32_to_fp16(0.02f);
                sc[0] = (sc[0] & 0x0FFF) | ((d & 0x000F) << 12);
                sc[1] = (sc[1] & 0x0FFF) | ((d & 0x00F0) << 8);
                sc[2] = (sc[2] & 0x0FFF) | ((d & 0x0F00) << 4);
                sc[3] = (sc[3] & 0x0FFF) | (d & 0xF000);
                memcpy(blk + 48, sc, 8);
            }
            for (uint32_t i = 0; i < 5 * M; i++) y5[i] = 1.25f;
            float ws[5] = { 0.3f, 0.7f, 0.5f, 0.9f, 0.2f };
            uint32_t mask = 0x15; // bits 0, 2, 4 active!
            ka_iq_b5_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x5, (uint64_t)(uintptr_t)y5,
                              (uint64_t)(uintptr_t)d_luts, M, K, mask, ws[0], ws[1], ws[2], ws[3], ws[4], 1 };
            jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
            jko_gpu_flush_sync(gpu, NULL);
            double err = 0.0;
            for (uint32_t b = 0; b < 5; b++) for (uint32_t r = 0; r < M; r++) {
                double ref = (mask & (1U << b)) ? (1.25 + (double)ws[b] * ref_dot_iq1m(W + (size_t)r * rb, x5 + b * K, (int)K)) : 1.25;
                err = fmax(err, fabs((double)y5[b * M + r] - ref));
            }
            printf("  [ORACLE 16] ds41_gemm_iq1m_b5    (mask=0x15)  : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
            if (err >= 1e-3) fails++;
            jko_gpu_free(gpu, W);
        }
        // 17. IQ2_XXS masked B=5 (mask=0b11010)
        {
            jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_iq2xxs_b5_w32", &k);
            size_t rb = (size_t)(K / 256) * 66;
            uint8_t *W = jko_gpu_alloc_uma(gpu, (size_t)M * rb);
            for (size_t i = 0; i < (size_t)M * rb; i++) W[i] = (uint8_t)(xrng() & 0xFF);
            for (uint32_t r = 0; r < M; r++) for (uint32_t bi = 0; bi < K / 256; bi++) {
                uint16_t d = f32_to_fp16(0.02f); memcpy(W + (size_t)r * rb + (size_t)bi * 66, &d, 2);
            }
            memset(y5, 0, (size_t)5 * M * 4);
            float ws[5] = { 0.4f, 0.6f, 0.8f, 0.25f, 0.95f };
            uint32_t mask = 0x1A; // bits 1, 3, 4 active
            ka_iq_b5_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x5, (uint64_t)(uintptr_t)y5,
                              (uint64_t)(uintptr_t)d_luts, M, K, mask, ws[0], ws[1], ws[2], ws[3], ws[4], 0 };
            jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
            jko_gpu_flush_sync(gpu, NULL);
            double err = 0.0;
            for (uint32_t b = 0; b < 5; b++) for (uint32_t r = 0; r < M; r++) {
                double ref = (mask & (1U << b)) ? ((double)ws[b] * ref_dot_iq2xxs(W + (size_t)r * rb, x5 + b * K, (int)K)) : 0.0;
                err = fmax(err, fabs((double)y5[b * M + r] - ref));
            }
            printf("  [ORACLE 17] ds41_gemm_iq2xxs_b5  (mask=0x1A)  : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
            if (err >= 1e-3) fails++;
            jko_gpu_free(gpu, W);
        }
        // 18. IQ2_XS masked B=5 (mask=0x1F)
        {
            jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_iq2xs_b5_w32", &k);
            size_t rb = (size_t)(K / 256) * 74;
            uint8_t *W = jko_gpu_alloc_uma(gpu, (size_t)M * rb);
            for (size_t i = 0; i < (size_t)M * rb; i++) W[i] = (uint8_t)(xrng() & 0xFF);
            for (uint32_t r = 0; r < M; r++) for (uint32_t bi = 0; bi < K / 256; bi++) {
                uint16_t d = f32_to_fp16(0.02f); memcpy(W + (size_t)r * rb + (size_t)bi * 74, &d, 2);
            }
            memset(y5, 0, (size_t)5 * M * 4);
            float ws[5] = { 1.0f, 0.8f, 0.6f, 0.4f, 0.2f };
            ka_iq_b5_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x5, (uint64_t)(uintptr_t)y5,
                              (uint64_t)(uintptr_t)d_luts, M, K, 0x1F, ws[0], ws[1], ws[2], ws[3], ws[4], 0 };
            jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
            jko_gpu_flush_sync(gpu, NULL);
            double err = 0.0;
            for (uint32_t b = 0; b < 5; b++) for (uint32_t r = 0; r < M; r++) {
                double ref = (double)ws[b] * ref_dot_iq2xs(W + (size_t)r * rb, x5 + b * K, (int)K);
                err = fmax(err, fabs((double)y5[b * M + r] - ref));
            }
            printf("  [ORACLE 18] ds41_gemm_iq2xs_b5   (mask=0x1F)  : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
            if (err >= 1e-3) fails++;
            jko_gpu_free(gpu, W);
        }
        // 19. MXFP4 masked B=5 (mask=0x1D)
        {
            memset(y5, 0, (size_t)5 * M * 4);
            float ws[5] = { 0.5f, 0.2f, 0.7f, 0.9f, 0.3f };
            uint32_t mask = 0x1D;
            ka_mx_b5_t ka = { (uint64_t)(uintptr_t)Wmx, (uint64_t)(uintptr_t)x5, (uint64_t)(uintptr_t)y5,
                              M, K, mask, ws[0], ws[1], ws[2], ws[3], ws[4], 0 };
            jko_gpu_enqueue(gpu, &k_mx5, &ka, sizeof(ka), grid, wg);
            jko_gpu_flush_sync(gpu, NULL);
            double err = 0.0;
            for (uint32_t b = 0; b < 5; b++) for (uint32_t r = 0; r < M; r++) {
                double ref = 0.0;
                if (mask & (1U << b)) {
                    const uint8_t *rowp = Wmx + (size_t)r * mx_row_b;
                    for (uint32_t bi = 0; bi < K / 32; bi++) {
                        const uint8_t *blk = rowp + (size_t)bi * 17;
                        uint8_t e = blk[0];
                        uint32_t bits = (e < 2) ? (0x00200000U << e) : ((uint32_t)(e - 1) << 23);
                        float dh; memcpy(&dh, &bits, 4);
                        for (int j = 0; j < 16; j++) {
                            ref += (double)kv_mx[blk[1 + j] & 0xF] * (double)dh * (double)x5[b * K + bi * 32 + j];
                            ref += (double)kv_mx[blk[1 + j] >> 4]  * (double)dh * (double)x5[b * K + bi * 32 + 16 + j];
                        }
                    }
                    ref *= (double)ws[b];
                }
                err = fmax(err, fabs((double)y5[b * M + r] - ref));
            }
            printf("  [ORACLE 19] ds41_gemm_mxfp4_b5   (mask=0x1D)  : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
            if (err >= 1e-3) fails++;
        }
        // 20. F32 GEMV (DSpark router)
        {
            jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemv_f32_w32", &k);
            float *Wf = jko_gpu_alloc_uma(gpu, (size_t)M * K * 4);
            for (size_t i = 0; i < (size_t)M * K; i++) Wf[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;
            ka_gemv_t ka = { (uint64_t)(uintptr_t)Wf, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y, M, K, 1.0f, 0 };
            jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
            jko_gpu_flush_sync(gpu, NULL);
            double err = 0.0;
            for (uint32_t r = 0; r < M; r++) {
                double ref = 0.0;
                for (uint32_t i = 0; i < K; i++) ref += (double)Wf[(size_t)r * K + i] * (double)x[i];
                err = fmax(err, fabs((double)y[r] - ref));
            }
            printf("  [ORACLE 20] ds41_gemv_f32_w32    (M=%u,K=%u): max_abs_err=%.2e  [%s]\n", M, K, err, err < 1e-4 ? "PASS" : "FAIL");
            if (err >= 1e-4) fails++;
            jko_gpu_free(gpu, Wf);
        }
        // 21. Repack [A, B, D] -> [B, A, D] (for wo_a_b5!)
        {
            jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_repack_b5_w32", &k);
            uint32_t A = 5, B = 8, D = 1024, tot = A * B * D;
            float *src = jko_gpu_alloc_uma(gpu, tot * 4), *dst = jko_gpu_alloc_uma(gpu, tot * 4);
            for (uint32_t i = 0; i < tot; i++) src[i] = (float)i * 0.25f;
            struct __attribute__((packed)) { uint64_t s, d; uint32_t A, B, D; } krp = {
                (uint64_t)(uintptr_t)src, (uint64_t)(uintptr_t)dst, A, B, D
            };
            jko_gpu_enqueue(gpu, &k, &krp, sizeof(krp), ((tot + 255U) / 256U) * 256U, 256U);
            jko_gpu_flush_sync(gpu, NULL);
            double err = 0.0;
            for (uint32_t a = 0; a < A; a++) for (uint32_t b = 0; b < B; b++) for (uint32_t d = 0; d < D; d++)
                err = fmax(err, fabs((double)dst[(b * A + a) * D + d] - (double)src[(a * B + b) * D + d]));
            printf("  [ORACLE 21] ds41_repack_b5_w32   (5x8x1024)   : max_abs_err=%.2e  [%s]\n", err, err == 0.0 ? "PASS" : "FAIL");
            if (err != 0.0) fails++;
            jko_gpu_free(gpu, src); jko_gpu_free(gpu, dst);
        }
        // 22. GPU Wave32 Copy (replaces CPU-agent SDMA for Tier-1 W-TinyLFU promotion!)
        {
            jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_copy_u32_w32", &k);
            uint32_t N = 262144; // 1 MiB
            uint32_t *src = jko_gpu_alloc_uma(gpu, N * 4), *dst = jko_gpu_alloc_uma(gpu, N * 4);
            for (uint32_t i = 0; i < N; i++) { src[i] = (uint32_t)xrng(); dst[i] = 0; }
            struct __attribute__((packed)) { uint64_t s, d; uint32_t n; } kcp = {
                (uint64_t)(uintptr_t)src, (uint64_t)(uintptr_t)dst, N
            };
            jko_gpu_enqueue(gpu, &k, &kcp, sizeof(kcp), ((N + 255U) / 256U) * 256U, 256U);
            jko_gpu_flush_sync(gpu, NULL);
            int mism = 0;
            for (uint32_t i = 0; i < N; i++) if (dst[i] != src[i]) mism++;
            printf("  [ORACLE 22] ds41_copy_u32_w32    (1 MiB u32)  : mismatches=%d     [%s]\n", mism, mism == 0 ? "PASS" : "FAIL");
            if (mism != 0) fails++;
            jko_gpu_free(gpu, src); jko_gpu_free(gpu, dst);
        }
        // 23. Parallel row reduction (7-slot MoE down-projection reduction)
        {
            jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_reduce_rows_w32", &k);
            uint32_t D = 5120, n_rows = 7;
            float *src = jko_gpu_alloc_uma(gpu, (size_t)n_rows * D * 4);
            float *dst = jko_gpu_alloc_uma(gpu, (size_t)D * 4);
            for (size_t i = 0; i < (size_t)n_rows * D; i++) src[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.005f;
            for (uint32_t i = 0; i < D; i++) dst[i] = 0.75f;
            struct __attribute__((packed)) { uint64_t s, d; uint32_t D, n_rows, add_flag; } krd = {
                (uint64_t)(uintptr_t)src, (uint64_t)(uintptr_t)dst, D, n_rows, 1U
            };
            jko_gpu_enqueue(gpu, &k, &krd, sizeof(krd), ((D + 255U) / 256U) * 256U, 256U);
            jko_gpu_flush_sync(gpu, NULL);
            double err = 0.0;
            for (uint32_t i = 0; i < D; i++) {
                double ref = 0.75;
                for (uint32_t r = 0; r < n_rows; r++) ref += (double)src[(size_t)r * D + i];
                err = fmax(err, fabs((double)dst[i] - ref));
            }
            printf("  [ORACLE 23] ds41_reduce_rows_w32 (7x5120,add) : max_abs_err=%.2e  [%s]\n", err, err < 1e-4 ? "PASS" : "FAIL");
            if (err >= 1e-4) fails++;
            jko_gpu_free(gpu, src); jko_gpu_free(gpu, dst);
        }
        // 24. Fused Grouped Q5_K GEMV (B=1 wo_a: G=8, Mg=128, Kg=512)
        {
            jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemv_q5k_grp_w32", &k);
            uint32_t G = 8, Mg = 128, Kg = 512, Mtot = G * Mg;
            size_t rb = (size_t)(Kg / 256) * 176;
            uint8_t *Wg = jko_gpu_alloc_uma(gpu, (size_t)Mtot * rb);
            float *xg = jko_gpu_alloc_uma(gpu, (size_t)G * Kg * 4);
            float *yg = jko_gpu_alloc_uma(gpu, (size_t)Mtot * 4);
            for (size_t i = 0; i < (size_t)Mtot * rb; i++) Wg[i] = (uint8_t)(xrng() & 0xFF);
            for (uint32_t r = 0; r < Mtot; r++) for (uint32_t bi = 0; bi < Kg / 256; bi++) {
                uint8_t *blk = Wg + (size_t)r * rb + (size_t)bi * 176;
                uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
            }
            for (size_t i = 0; i < (size_t)G * Kg; i++) xg[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.002f;
            struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, Mg, Kg; float sc; } kg1 = {
                (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)xg, (uint64_t)(uintptr_t)yg, G, Mg, Kg, 0.75f
            };
            jko_gpu_enqueue(gpu, &k, &kg1, sizeof(kg1), ((Mtot + 3U) / 4U) * 128U, 128U);
            jko_gpu_flush_sync(gpu, NULL);
            double err = 0.0;
            for (uint32_t g = 0; g < G; g++) for (uint32_t m = 0; m < Mg; m++) {
                uint32_t r = g * Mg + m;
                double ref = 0.75 * ref_dot_q5k(Wg + (size_t)r * rb, xg + (size_t)g * Kg, (int)Kg);
                err = fmax(err, fabs((double)yg[r] - ref));
            }
            printf("  [ORACLE 24] ds41_gemv_q5k_grp    (8x128x512)  : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
            if (err >= 1e-3) fails++;
            jko_gpu_free(gpu, Wg); jko_gpu_free(gpu, xg); jko_gpu_free(gpu, yg);
        }
        // 25. Fused Grouped Q5_K GEMM B=5 (wo_a_b5: G=8, Mg=128, Kg=512, B=4 clamp test)
        {
            jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_grp_b5_w32", &k);
            uint32_t G = 8, Mg = 128, Kg = 512, Mtot = G * Mg, B = 4;
            size_t rb = (size_t)(Kg / 256) * 176;
            uint8_t *Wg = jko_gpu_alloc_uma(gpu, (size_t)Mtot * rb);
            float *xg = jko_gpu_alloc_uma(gpu, (size_t)5 * G * Kg * 4);
            float *yg = jko_gpu_alloc_uma(gpu, (size_t)5 * Mtot * 4);
            for (size_t i = 0; i < (size_t)Mtot * rb; i++) Wg[i] = (uint8_t)(xrng() & 0xFF);
            for (uint32_t r = 0; r < Mtot; r++) for (uint32_t bi = 0; bi < Kg / 256; bi++) {
                uint8_t *blk = Wg + (size_t)r * rb + (size_t)bi * 176;
                uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
            }
            for (size_t i = 0; i < (size_t)5 * G * Kg; i++) xg[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.002f;
            memset(yg, 0, (size_t)5 * Mtot * 4);
            struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, Mg, Kg, B; float sc; } kg5 = {
                (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)xg, (uint64_t)(uintptr_t)yg, G, Mg, Kg, B, 1.0f
            };
            jko_gpu_enqueue(gpu, &k, &kg5, sizeof(kg5), ((Mtot + 3U) / 4U) * 128U, 128U);
            jko_gpu_flush_sync(gpu, NULL);
            double err = 0.0;
            for (uint32_t b = 0; b < B; b++) for (uint32_t g = 0; g < G; g++) for (uint32_t m = 0; m < Mg; m++) {
                uint32_t r = g * Mg + m;
                double ref = ref_dot_q5k(Wg + (size_t)r * rb, xg + ((size_t)b * G + g) * Kg, (int)Kg);
                err = fmax(err, fabs((double)yg[(size_t)b * Mtot + r] - ref));
            }
            for (uint32_t r = 0; r < Mtot; r++) if (yg[(size_t)4 * Mtot + r] != 0.0f) err = 999.0;
            printf("  [ORACLE 25] ds41_gemm_q5k_grp_b5 (B=4 clamp)  : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
            if (err >= 1e-3) fails++;
            jko_gpu_free(gpu, Wg); jko_gpu_free(gpu, xg); jko_gpu_free(gpu, yg);
        }
        // 26. Fused Grouped Q8_0 GEMM B=5 (DSpark wo_a_b5: G=8, Mg=128, Kg=512, B=5)
        {
            jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_q8_0_grp_b5_w32", &k);
            uint32_t G = 8, Mg = 128, Kg = 512, Mtot = G * Mg, B = 5;
            size_t rb = (size_t)(Kg / 32) * 34;
            uint8_t *Wg = jko_gpu_alloc_uma(gpu, (size_t)Mtot * rb);
            float *xg = jko_gpu_alloc_uma(gpu, (size_t)5 * G * Kg * 4);
            float *yg = jko_gpu_alloc_uma(gpu, (size_t)5 * Mtot * 4);
            for (uint32_t r = 0; r < Mtot; r++) for (uint32_t bi = 0; bi < Kg / 32; bi++) {
                uint8_t *blk = Wg + (size_t)r * rb + (size_t)bi * 34;
                uint16_t d = f32_to_fp16(0.01f); memcpy(blk, &d, 2);
                for (int j = 0; j < 32; j++) blk[2 + j] = (uint8_t)(int8_t)((int)(xrng() % 251) - 125);
            }
            for (size_t i = 0; i < (size_t)5 * G * Kg; i++) xg[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.002f;
            struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, Mg, Kg, B; float sc; } kg8 = {
                (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)xg, (uint64_t)(uintptr_t)yg, G, Mg, Kg, B, 1.0f
            };
            jko_gpu_enqueue(gpu, &k, &kg8, sizeof(kg8), ((Mtot + 3U) / 4U) * 128U, 128U);
            jko_gpu_flush_sync(gpu, NULL);
            double err = 0.0;
            for (uint32_t b = 0; b < B; b++) for (uint32_t g = 0; g < G; g++) for (uint32_t m = 0; m < Mg; m++) {
                uint32_t r = g * Mg + m;
                double ref = ref_dot_q8_0(Wg + (size_t)r * rb, xg + ((size_t)b * G + g) * Kg, (int)Kg);
                err = fmax(err, fabs((double)yg[(size_t)b * Mtot + r] - ref));
            }
            printf("  [ORACLE 26] ds41_gemm_q8_0_grp_b5(B=5)        : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
            if (err >= 1e-3) fails++;
            jko_gpu_free(gpu, Wg); jko_gpu_free(gpu, xg); jko_gpu_free(gpu, yg);
        }
        // 27. On-device GPU Argmax (N=128800, with exact tie-break check!)
        {
            jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_argmax_w32", &k);
            uint32_t N = 128800;
            float *lg = jko_gpu_alloc_uma(gpu, N * 4);
            int32_t *out = jko_gpu_alloc_uma(gpu, 4);
            for (uint32_t i = 0; i < N; i++) lg[i] = ((float)(xrng() % 20001) - 10000.0f) * 0.001f;
            lg[77319] = 42.5f;
            lg[119001] = 42.5f; // tie: lower index 77319 must win!
            struct __attribute__((packed)) { uint64_t lg, out; uint32_t N; } kam = {
                (uint64_t)(uintptr_t)lg, (uint64_t)(uintptr_t)out, N
            };
            jko_gpu_enqueue(gpu, &k, &kam, sizeof(kam), 256U, 256U);
            jko_gpu_flush_sync(gpu, NULL);
            int ok = (*out == 77319);
            printf("  [ORACLE 27] ds41_argmax_w32      (N=128800)   : idx=%d (ref=77319) [%s]\n", *out, ok ? "PASS" : "FAIL");
            if (!ok) fails++;
            jko_gpu_free(gpu, lg); jko_gpu_free(gpu, out);
        }
        // 28. Lean Q5_K B=3 (B=2 clamp check!)
        {
            jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_b3_w32", &k);
            size_t rb = (size_t)(K / 256) * 176;
            uint8_t *W = jko_gpu_alloc_uma(gpu, (size_t)M * rb);
            for (size_t i = 0; i < (size_t)M * rb; i++) W[i] = (uint8_t)(xrng() & 0xFF);
            for (uint32_t r = 0; r < M; r++) for (uint32_t bi = 0; bi < K / 256; bi++) {
                uint8_t *blk = W + (size_t)r * rb + (size_t)bi * 176;
                uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
            }
            memset(y5, 0, (size_t)5 * M * 4);
            ka_b5_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x5, (uint64_t)(uintptr_t)y5, M, K, 2, 1.0f, 0 };
            jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
            jko_gpu_flush_sync(gpu, NULL);
            double err = 0.0;
            for (uint32_t b = 0; b < 2; b++) for (uint32_t r = 0; r < M; r++)
                err = fmax(err, fabs((double)y5[b * M + r] - ref_dot_q5k(W + (size_t)r * rb, x5 + b * K, (int)K)));
            for (uint32_t r = 0; r < M; r++) if (y5[2 * M + r] != 0.0f) err = 999.0;
            printf("  [ORACLE 28] ds41_gemm_q5k_b3     (B=2 clamp)  : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
            if (err >= 1e-3) fails++;
            jko_gpu_free(gpu, W);
        }
        // 29. Lean Grouped Q5_K B=3 (G=8, Mg=128, Kg=512, B=3)
        {
            jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_grp_b3_w32", &k);
            uint32_t G = 8, Mg = 128, Kg = 512, Mtot = G * Mg, B = 3;
            size_t rb = (size_t)(Kg / 256) * 176;
            uint8_t *Wg = jko_gpu_alloc_uma(gpu, (size_t)Mtot * rb);
            float *xg = jko_gpu_alloc_uma(gpu, (size_t)3 * G * Kg * 4);
            float *yg = jko_gpu_alloc_uma(gpu, (size_t)3 * Mtot * 4);
            for (size_t i = 0; i < (size_t)Mtot * rb; i++) Wg[i] = (uint8_t)(xrng() & 0xFF);
            for (uint32_t r = 0; r < Mtot; r++) for (uint32_t bi = 0; bi < Kg / 256; bi++) {
                uint8_t *blk = Wg + (size_t)r * rb + (size_t)bi * 176;
                uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
            }
            for (size_t i = 0; i < (size_t)3 * G * Kg; i++) xg[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.002f;
            struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, Mg, Kg, B; float sc; } kg3 = {
                (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)xg, (uint64_t)(uintptr_t)yg, G, Mg, Kg, B, 1.0f
            };
            jko_gpu_enqueue(gpu, &k, &kg3, sizeof(kg3), ((Mtot + 3U) / 4U) * 128U, 128U);
            jko_gpu_flush_sync(gpu, NULL);
            double err = 0.0;
            for (uint32_t b = 0; b < B; b++) for (uint32_t g = 0; g < G; g++) for (uint32_t m = 0; m < Mg; m++) {
                uint32_t r = g * Mg + m;
                double ref = ref_dot_q5k(Wg + (size_t)r * rb, xg + ((size_t)b * G + g) * Kg, (int)Kg);
                err = fmax(err, fabs((double)yg[(size_t)b * Mtot + r] - ref));
            }
            printf("  [ORACLE 29] ds41_gemm_q5k_grp_b3 (B=3)        : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
            if (err >= 1e-3) fails++;
            jko_gpu_free(gpu, Wg); jko_gpu_free(gpu, xg); jko_gpu_free(gpu, yg);
        }
        // 30. Fused ds41_hc_pre_rmsnorm_w32 (B=5 parallel WGs, has_pre=1 & has_pre=0, D=5120)
        {
            jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_hc_pre_rmsnorm_w32", &k);
            uint32_t B = 5, D = 5120;
            float *inp = jko_gpu_alloc_uma(gpu, (size_t)B * 4 * D * 4);
            float *pre = jko_gpu_alloc_uma(gpu, (size_t)B * 4 * 4);
            float *rw  = jko_gpu_alloc_uma(gpu, (size_t)D * 4);
            float *out = jko_gpu_alloc_uma(gpu, (size_t)B * D * 4);
            for (size_t i = 0; i < (size_t)B * 4 * D; i++) inp[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.002f;
            for (size_t i = 0; i < (size_t)B * 4; i++)     pre[i] = 0.1f + (float)(xrng() % 100) * 0.005f;
            for (size_t i = 0; i < (size_t)D; i++)         rw[i]  = 0.5f + (float)(xrng() % 100) * 0.01f;
            double err = 0.0;
            for (uint32_t hp = 0; hp <= 1; hp++) {
                struct __attribute__((packed)) { uint64_t inp, pr, w, o; uint32_t D; float eps; uint32_t hp; } ka = {
                    (uint64_t)(uintptr_t)inp, (uint64_t)(uintptr_t)pre, (uint64_t)(uintptr_t)rw, (uint64_t)(uintptr_t)out, D, 1e-20f, hp
                };
                jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), B * 256U, 256U);
                jko_gpu_flush_sync(gpu, NULL);
                for (uint32_t b = 0; b < B; b++) {
                    double ss = 0.0;
                    double p[4] = { hp ? pre[b*4+0] : 0.25, hp ? pre[b*4+1] : 0.25, hp ? pre[b*4+2] : 0.25, hp ? pre[b*4+3] : 0.25 };
                    for (uint32_t i = 0; i < D; i++) {
                        double c = 0.0;
                        for (uint32_t s = 0; s < 4; s++) c += p[s] * (double)inp[((size_t)b * 4 + s) * D + i];
                        ss += c * c;
                    }
                    double inv = 1.0 / sqrt(ss / (double)D + 1e-20);
                    for (uint32_t i = 0; i < D; i++) {
                        double c = 0.0;
                        for (uint32_t s = 0; s < 4; s++) c += p[s] * (double)inp[((size_t)b * 4 + s) * D + i];
                        err = fmax(err, fabs((double)out[(size_t)b * D + i] - c * inv * (double)rw[i]));
                    }
                }
            }
            printf("  [ORACLE 30] ds41_hc_pre_rmsnorm  (B=5,D=5120) : max_abs_err=%.2e  [%s]\n", err, err < 1e-4 ? "PASS" : "FAIL");
            if (err >= 1e-4) fails++;
            jko_gpu_free(gpu, inp); jko_gpu_free(gpu, pre); jko_gpu_free(gpu, rw); jko_gpu_free(gpu, out);
        }
        // 31. ds41_comp_kv_blend_w32 (D=512)
        {
            jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_comp_kv_blend_w32", &k);
            uint32_t D = 512;
            float *pk = jko_gpu_alloc_uma(gpu, D * 4), *ps = jko_gpu_alloc_uma(gpu, D * 4);
            float *ck = jko_gpu_alloc_uma(gpu, D * 4), *cs = jko_gpu_alloc_uma(gpu, D * 4);
            float *ok = jko_gpu_alloc_uma(gpu, D * 4);
            for (uint32_t i = 0; i < D; i++) {
                pk[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.002f;
                ck[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.002f;
                ps[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.005f;
                cs[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.005f;
            }
            struct __attribute__((packed)) { uint64_t pk, ps, ck, cs, ok; uint32_t D; } ka = {
                (uint64_t)(uintptr_t)pk, (uint64_t)(uintptr_t)ps, (uint64_t)(uintptr_t)ck, (uint64_t)(uintptr_t)cs, (uint64_t)(uintptr_t)ok, D
            };
            jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), 512U, 256U);
            jko_gpu_flush_sync(gpu, NULL);
            double err = 0.0;
            for (uint32_t i = 0; i < D; i++) {
                double mx = fmax((double)ps[i], (double)cs[i]);
                double ea = exp((double)ps[i] - mx), eb = exp((double)cs[i] - mx);
                double wa = ea / (ea + eb);
                double ref = wa * (double)pk[i] + (1.0 - wa) * (double)ck[i];
                err = fmax(err, fabs((double)ok[i] - ref));
            }
            printf("  [ORACLE 31] ds41_comp_kv_blend   (D=512)      : max_abs_err=%.2e  [%s]\n", err, err < 1e-5 ? "PASS" : "FAIL");
            if (err >= 1e-5) fails++;
            jko_gpu_free(gpu, pk); jko_gpu_free(gpu, ps); jko_gpu_free(gpu, ck); jko_gpu_free(gpu, cs); jko_gpu_free(gpu, ok);
        }
        // 32-33. ds41_gather_rows_w32 & ds41_scatter_add_rows_w32
        {
            jko_kernel_t kg, ks;
            jko_gpu_get_kernel(gpu, "ds41_gather_rows_w32", &kg);
            jko_gpu_get_kernel(gpu, "ds41_scatter_add_rows_w32", &ks);
            uint32_t N = 16, D = 5120, k = 5;
            float *big = jko_gpu_alloc_uma(gpu, (size_t)N * D * 4);
            float *stg = jko_gpu_alloc_uma(gpu, (size_t)5 * D * 4);
            float *dst = jko_gpu_alloc_uma(gpu, (size_t)N * D * 4);
            for (size_t i = 0; i < (size_t)N * D; i++) { big[i] = (float)(i % 97) * 0.01f; dst[i] = 1.5f; }
            uint32_t idx[5] = { 13, 2, 15, 0, 7 };
            uint32_t wpr = ((D / 4U) + 255U) / 256U;
            struct __attribute__((packed)) { uint64_t s, d; uint32_t D, k, i0, i1, i2, i3, i4; } ka = {
                (uint64_t)(uintptr_t)big, (uint64_t)(uintptr_t)stg, D, k, idx[0], idx[1], idx[2], idx[3], idx[4]
            };
            jko_gpu_enqueue(gpu, &kg, &ka, sizeof(ka), k * wpr * 256U, 256U);
            ka.s = (uint64_t)(uintptr_t)stg; ka.d = (uint64_t)(uintptr_t)dst;
            jko_gpu_enqueue(gpu, &ks, &ka, sizeof(ka), k * wpr * 256U, 256U);
            jko_gpu_flush_sync(gpu, NULL);
            double eg = 0.0, es = 0.0;
            for (uint32_t b = 0; b < k; b++) for (uint32_t i = 0; i < D; i++) {
                eg = fmax(eg, fabs((double)stg[(size_t)b * D + i] - (double)big[(size_t)idx[b] * D + i]));
                es = fmax(es, fabs((double)dst[(size_t)idx[b] * D + i] - (1.5 + (double)big[(size_t)idx[b] * D + i])));
            }
            printf("  [ORACLE 32] ds41_gather_rows     (k=5,D=5120) : max_abs_err=%.2e  [%s]\n", eg, eg < 1e-6 ? "PASS" : "FAIL");
            printf("  [ORACLE 33] ds41_scatter_add     (k=5,D=5120) : max_abs_err=%.2e  [%s]\n", es, es < 1e-5 ? "PASS" : "FAIL");
            if (eg >= 1e-6) fails++;
            if (es >= 1e-5) fails++;
            jko_gpu_free(gpu, big); jko_gpu_free(gpu, stg); jko_gpu_free(gpu, dst);
        }
        // 34-36. Chunked Prefill B=1..16 GEMMs (Q5_K, Grouped Q5_K, BF16)
        {
            uint32_t M16 = 64, K16 = 512;
            float *x16 = jko_gpu_alloc_uma(gpu, (size_t)16 * K16 * 4);
            float *y16 = jko_gpu_alloc_uma(gpu, (size_t)16 * M16 * 4);
            for (size_t i = 0; i < (size_t)16 * K16; i++) x16[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.002f;
            uint32_t g16 = ((M16 + 3U) / 4U) * 128U;
            // 34. Q5_K B=13 clamp + add_flag=1
            {
                jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_b16_w32", &k);
                size_t rb = (size_t)(K16 / 256) * 176;
                uint8_t *W = jko_gpu_alloc_uma(gpu, (size_t)M16 * rb);
                for (size_t i = 0; i < (size_t)M16 * rb; i++) W[i] = (uint8_t)(xrng() & 0xFF);
                for (uint32_t r = 0; r < M16; r++) for (uint32_t bi = 0; bi < K16 / 256; bi++) {
                    uint8_t *blk = W + (size_t)r * rb + (size_t)bi * 176;
                    uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                    memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
                }
                for (size_t i = 0; i < (size_t)16 * M16; i++) y16[i] = 0.75f;
                ka_b5_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x16, (uint64_t)(uintptr_t)y16, M16, K16, 13, 1.0f, 1 };
                jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), g16, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                double err = 0.0;
                for (uint32_t b = 0; b < 13; b++) for (uint32_t r = 0; r < M16; r++)
                    err = fmax(err, fabs((double)y16[(size_t)b * M16 + r] - (0.75 + ref_dot_q5k(W + (size_t)r * rb, x16 + (size_t)b * K16, (int)K16))));
                for (uint32_t b = 13; b < 16; b++) for (uint32_t r = 0; r < M16; r++)
                    if (y16[(size_t)b * M16 + r] != 0.75f) err = 999.0;
                printf("  [ORACLE 34] ds41_gemm_q5k_b16    (B=13,add=1) : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
                if (err >= 1e-3) fails++;
                jko_gpu_free(gpu, W);
            }
            // 35. Grouped Q5_K B=11 clamp
            {
                jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_grp_b16_w32", &k);
                uint32_t G = 8, Mg = 32, Kg = 256, Mtot = G * Mg, B = 11;
                size_t rb = (size_t)(Kg / 256) * 176;
                uint8_t *Wg = jko_gpu_alloc_uma(gpu, (size_t)Mtot * rb);
                float *xg = jko_gpu_alloc_uma(gpu, (size_t)16 * G * Kg * 4);
                float *yg = jko_gpu_alloc_uma(gpu, (size_t)16 * Mtot * 4);
                for (size_t i = 0; i < (size_t)Mtot * rb; i++) Wg[i] = (uint8_t)(xrng() & 0xFF);
                for (uint32_t r = 0; r < Mtot; r++) {
                    uint8_t *blk = Wg + (size_t)r * rb;
                    uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                    memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
                }
                for (size_t i = 0; i < (size_t)16 * G * Kg; i++) xg[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.002f;
                memset(yg, 0, (size_t)16 * Mtot * 4);
                struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, Mg, Kg, B; float sc; } ka = {
                    (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)xg, (uint64_t)(uintptr_t)yg, G, Mg, Kg, B, 1.0f
                };
                jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), ((Mtot + 3U) / 4U) * 128U, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                double err = 0.0;
                for (uint32_t b = 0; b < B; b++) for (uint32_t g = 0; g < G; g++) for (uint32_t m = 0; m < Mg; m++) {
                    uint32_t r = g * Mg + m;
                    double ref = ref_dot_q5k(Wg + (size_t)r * rb, xg + ((size_t)b * G + g) * Kg, (int)Kg);
                    err = fmax(err, fabs((double)yg[(size_t)b * Mtot + r] - ref));
                }
                for (uint32_t b = B; b < 16; b++) for (uint32_t r = 0; r < Mtot; r++) if (yg[(size_t)b * Mtot + r] != 0.0f) err = 999.0;
                printf("  [ORACLE 35] ds41_gemm_q5k_grp_b16(B=11 clamp) : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
                if (err >= 1e-3) fails++;
                jko_gpu_free(gpu, Wg); jko_gpu_free(gpu, xg); jko_gpu_free(gpu, yg);
            }
            // 36. BF16 B=16
            {
                jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_bf16_b16_w32", &k);
                uint16_t *W = jko_gpu_alloc_uma(gpu, (size_t)M16 * K16 * 2);
                for (size_t i = 0; i < (size_t)M16 * K16; i++) W[i] = f32_to_bf16(((float)(xrng() % 2001) - 1000.0f) * 0.001f);
                ka_b5_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x16, (uint64_t)(uintptr_t)y16, M16, K16, 16, 1.0f, 0 };
                jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), g16, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                double err = 0.0;
                for (uint32_t b = 0; b < 16; b++) for (uint32_t r = 0; r < M16; r++) {
                    double ref = 0.0;
                    for (uint32_t i = 0; i < K16; i++) ref += (double)bf16_to_f32(W[(size_t)r * K16 + i]) * (double)x16[(size_t)b * K16 + i];
                    err = fmax(err, fabs((double)y16[(size_t)b * M16 + r] - ref));
                }
                printf("  [ORACLE 36] ds41_gemm_bf16_b16   (B=16)       : max_abs_err=%.2e  [%s]\n", err, err < 1e-4 ? "PASS" : "FAIL");
                if (err >= 1e-4) fails++;
                jko_gpu_free(gpu, W);
            }
            // 37. F32 B=16
            {
                jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_f32_b16_w32", &k);
                float *W = jko_gpu_alloc_uma(gpu, (size_t)M16 * K16 * 4);
                for (size_t i = 0; i < (size_t)M16 * K16; i++) W[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;
                ka_b5_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x16, (uint64_t)(uintptr_t)y16, M16, K16, 13, 1.0f, 0 };
                memset(y16, 0, (size_t)16 * M16 * 4);
                jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), g16, wg);
                jko_gpu_flush_sync(gpu, NULL);
                double err = 0.0;
                for (uint32_t b = 0; b < 13; b++) for (uint32_t r = 0; r < M16; r++) {
                    double ref = 0.0;
                    for (uint32_t i = 0; i < K16; i++) ref += (double)W[(size_t)r * K16 + i] * (double)x16[(size_t)b * K16 + i];
                    err = fmax(err, fabs((double)y16[(size_t)b * M16 + r] - ref));
                }
                for (uint32_t b = 13; b < 16; b++) for (uint32_t r = 0; r < M16; r++) if (y16[(size_t)b * M16 + r] != 0.0f) err = 999.0;
                printf("  [ORACLE 37] ds41_gemm_f32_b16    (B=13 clamp) : max_abs_err=%.2e  [%s]\n", err, err < 1e-4 ? "PASS" : "FAIL");
                if (err >= 1e-4) fails++;
                jko_gpu_free(gpu, W);
            }
            // 38. Q8_0 B=16
            {
                jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_q8_0_b16_w32", &k);
                size_t rb = (size_t)(K16 / 32) * 34;
                uint8_t *W = jko_gpu_alloc_uma(gpu, (size_t)M16 * rb);
                for (uint32_t r = 0; r < M16; r++) for (uint32_t bi = 0; bi < K16 / 32; bi++) {
                    uint8_t *blk = W + (size_t)r * rb + (size_t)bi * 34;
                    uint16_t d = f32_to_fp16(0.01f); memcpy(blk, &d, 2);
                    for (int j = 0; j < 32; j++) blk[2 + j] = (uint8_t)(int8_t)((int)(xrng() % 251) - 125);
                }
                ka_b5_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x16, (uint64_t)(uintptr_t)y16, M16, K16, 16, 1.0f, 0 };
                jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), g16, wg);
                jko_gpu_flush_sync(gpu, NULL);
                double err = 0.0;
                for (uint32_t b = 0; b < 16; b++) for (uint32_t r = 0; r < M16; r++)
                    err = fmax(err, fabs((double)y16[(size_t)b * M16 + r] - ref_dot_q8_0(W + (size_t)r * rb, x16 + (size_t)b * K16, (int)K16)));
                printf("  [ORACLE 38] ds41_gemm_q8_0_b16   (B=16)       : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
                if (err >= 1e-3) fails++;
                jko_gpu_free(gpu, W);
            }
            jko_gpu_free(gpu, x16); jko_gpu_free(gpu, y16);
        }

        // [ORACLE 39..43] Wave 4: F16 GEMV, F32 B=5, Q4_K B=5, Q4_K Grouped B=5, Q2_K Masked B=5!
        {
            // 39. F16 GEMV
            {
                jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemv_f16_w32", &k);
                uint16_t *W = jko_gpu_alloc_uma(gpu, (size_t)M * K * 2);
                for (size_t i = 0; i < (size_t)M * K; i++) W[i] = f32_to_fp16(((float)(xrng() % 2001) - 1000.0f) * 0.001f);
                ka_gemv_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y, M, K, 1.0f, 0 };
                jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
                jko_gpu_flush_sync(gpu, NULL);
                double err = 0.0;
                for (uint32_t r = 0; r < M; r++) {
                    double ref = 0.0;
                    for (uint32_t i = 0; i < K; i++) ref += (double)fp16_to_f32(W[(size_t)r * K + i]) * (double)x[i];
                    err = fmax(err, fabs((double)y[r] - ref));
                }
                printf("  [ORACLE 39] ds41_gemv_f16        (vec4 half)  : max_abs_err=%.2e  [%s]\n", err, err < 1e-4 ? "PASS" : "FAIL");
                if (err >= 1e-4) fails++;
                jko_gpu_free(gpu, W);
            }
            // 40. F32 B=5
            {
                jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_f32_b5_w32", &k);
                float *W = jko_gpu_alloc_uma(gpu, (size_t)M * K * 4);
                for (size_t i = 0; i < (size_t)M * K; i++) W[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;
                ka_b5_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x5, (uint64_t)(uintptr_t)y5, M, K, 5, 1.0f, 0 };
                jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
                jko_gpu_flush_sync(gpu, NULL);
                double err = 0.0;
                for (uint32_t b = 0; b < 5; b++) for (uint32_t r = 0; r < M; r++) {
                    double ref = 0.0;
                    for (uint32_t i = 0; i < K; i++) ref += (double)W[(size_t)r * K + i] * (double)x5[b * K + i];
                    err = fmax(err, fabs((double)y5[b * M + r] - ref));
                }
                printf("  [ORACLE 40] ds41_gemm_f32_b5     (B=5)        : max_abs_err=%.2e  [%s]\n", err, err < 1e-4 ? "PASS" : "FAIL");
                if (err >= 1e-4) fails++;
                jko_gpu_free(gpu, W);
            }
            // 41. Q4_K B=5
            {
                jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_q4k_b5_w32", &k);
                size_t rb = (size_t)(K / 256) * 144;
                uint8_t *W = jko_gpu_alloc_uma(gpu, (size_t)M * rb);
                for (size_t i = 0; i < (size_t)M * rb; i++) W[i] = (uint8_t)(xrng() & 0xFF);
                for (uint32_t r = 0; r < M; r++) for (uint32_t bi = 0; bi < K / 256; bi++) {
                    uint8_t *blk = W + (size_t)r * rb + (size_t)bi * 144;
                    uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                    memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
                }
                ka_b5_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x5, (uint64_t)(uintptr_t)y5, M, K, 5, 1.0f, 0 };
                jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
                jko_gpu_flush_sync(gpu, NULL);
                double err = 0.0;
                for (uint32_t b = 0; b < 5; b++) for (uint32_t r = 0; r < M; r++) {
                    double ref = 0.0;
                    const uint8_t *rowp = W + (size_t)r * rb;
                    for (uint32_t bi = 0; bi < K / 256; bi++) {
                        const uint8_t *blk = rowp + (size_t)bi * 144;
                        uint16_t d16, dm16; memcpy(&d16, blk, 2); memcpy(&dm16, blk + 2, 2);
                        double d = fp16_to_f32(d16), dm = fp16_to_f32(dm16);
                        const uint8_t *sc = blk + 4, *qs = blk + 16;
                        int is = 0;
                        for (int j = 0; j < 256; j += 64, qs += 32, is += 2) {
                            uint8_t d1, m1, d2, m2;
                            if (is < 4) { d1 = sc[is] & 63; m1 = sc[is+4] & 63; } else { d1 = (sc[is+4]&0xF)|((sc[is-4]>>6)<<4); m1 = (sc[is+4]>>4)|((sc[is]>>6)<<4); }
                            if (is+1 < 4) { d2 = sc[is+1] & 63; m2 = sc[is+5] & 63; } else { d2 = (sc[is+5]&0xF)|((sc[is-3]>>6)<<4); m2 = (sc[is+5]>>4)|((sc[is+1]>>6)<<4); }
                            for (int l = 0; l < 32; l++) {
                                ref += (d * d1 * (qs[l] & 0xF) - dm * m1) * (double)x5[b * K + bi * 256 + j + l];
                                ref += (d * d2 * (qs[l] >> 4)  - dm * m2) * (double)x5[b * K + bi * 256 + j + 32 + l];
                            }
                        }
                    }
                    err = fmax(err, fabs((double)y5[b * M + r] - ref));
                }
                printf("  [ORACLE 41] ds41_gemm_q4k_b5     (B=5)        : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
                if (err >= 1e-3) fails++;
                jko_gpu_free(gpu, W);
            }
            // 42. Q4_K Grouped B=5
            {
                jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_q4k_grp_b5_w32", &k);
                uint32_t G = 4, Mg = 16, Kg = 256;
                size_t rb = (size_t)(Kg / 256) * 144;
                uint8_t *W = jko_gpu_alloc_uma(gpu, (size_t)G * Mg * rb);
                float *xg = jko_gpu_alloc_uma(gpu, (size_t)5 * G * Kg * 4);
                float *yg = jko_gpu_alloc_uma(gpu, (size_t)5 * G * Mg * 4);
                for (size_t i = 0; i < (size_t)G * Mg * rb; i++) W[i] = (uint8_t)(xrng() & 0xFF);
                for (uint32_t r = 0; r < G * Mg; r++) {
                    uint8_t *blk = W + (size_t)r * rb;
                    uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                    memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
                }
                for (size_t i = 0; i < (size_t)5 * G * Kg; i++) xg[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;
                struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, Mg, Kg, B; float sc; } ka = {
                    (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)xg, (uint64_t)(uintptr_t)yg, G, Mg, Kg, 5, 1.0f
                };
                jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), ((G * Mg + 3U) / 4U) * 128U, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                double err = 0.0;
                for (uint32_t b = 0; b < 5; b++) for (uint32_t g = 0; g < G; g++) for (uint32_t r = 0; r < Mg; r++) {
                    const uint8_t *blk = W + (size_t)(g * Mg + r) * rb;
                    uint16_t d16, dm16; memcpy(&d16, blk, 2); memcpy(&dm16, blk + 2, 2);
                    double d = fp16_to_f32(d16), dm = fp16_to_f32(dm16), ref = 0.0;
                    const uint8_t *sc = blk + 4, *qs = blk + 16;
                    const float *xb = xg + (size_t)b * G * Kg + (size_t)g * Kg;
                    int is = 0;
                    for (int j = 0; j < 256; j += 64, qs += 32, is += 2) {
                        uint8_t d1, m1, d2, m2;
                        if (is < 4) { d1 = sc[is] & 63; m1 = sc[is+4] & 63; } else { d1 = (sc[is+4]&0xF)|((sc[is-4]>>6)<<4); m1 = (sc[is+4]>>4)|((sc[is]>>6)<<4); }
                        if (is+1 < 4) { d2 = sc[is+1] & 63; m2 = sc[is+5] & 63; } else { d2 = (sc[is+5]&0xF)|((sc[is-3]>>6)<<4); m2 = (sc[is+5]>>4)|((sc[is+1]>>6)<<4); }
                        for (int l = 0; l < 32; l++) {
                            ref += (d * d1 * (qs[l] & 0xF) - dm * m1) * (double)xb[j + l];
                            ref += (d * d2 * (qs[l] >> 4)  - dm * m2) * (double)xb[j + 32 + l];
                        }
                    }
                    err = fmax(err, fabs((double)yg[(size_t)b * G * Mg + g * Mg + r] - ref));
                }
                printf("  [ORACLE 42] ds41_gemm_q4k_grp_b5 (G=4,B=5)    : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
                if (err >= 1e-3) fails++;
                jko_gpu_free(gpu, W); jko_gpu_free(gpu, xg); jko_gpu_free(gpu, yg);
            }
            // 43. Q2_K Masked B=5
            {
                jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemm_q2k_b5_w32", &k);
                size_t rb = (size_t)(K / 256) * 84;
                uint8_t *W = jko_gpu_alloc_uma(gpu, (size_t)M * rb);
                for (size_t i = 0; i < (size_t)M * rb; i++) W[i] = (uint8_t)(xrng() & 0xFF);
                for (uint32_t r = 0; r < M; r++) for (uint32_t bi = 0; bi < K / 256; bi++) {
                    uint8_t *blk = W + (size_t)r * rb + (size_t)bi * 84;
                    uint16_t d = f32_to_fp16(0.02f), dm = f32_to_fp16(0.01f);
                    memcpy(blk + 80, &d, 2); memcpy(blk + 82, &dm, 2);
                }
                for (uint32_t i = 0; i < 5 * M; i++) y5[i] = 0.75f;
                float ws[5] = { 0.4f, 0.7f, 0.9f, 0.3f, 0.6f };
                uint32_t mask = 0x17; // bits 0,1,2,4 active!
                ka_mx_b5_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x5, (uint64_t)(uintptr_t)y5,
                                  M, K, mask, ws[0], ws[1], ws[2], ws[3], ws[4], 1 };
                jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
                jko_gpu_flush_sync(gpu, NULL);
                double err = 0.0;
                for (uint32_t b = 0; b < 5; b++) for (uint32_t r = 0; r < M; r++) {
                    double ref = 0.75;
                    if (mask & (1U << b)) {
                        double acc = 0.0;
                        const uint8_t *rowp = W + (size_t)r * rb;
                        for (uint32_t bi = 0; bi < K / 256; bi++) {
                            const uint8_t *blk = rowp + (size_t)bi * 84;
                            uint16_t d16, dm16; memcpy(&d16, blk + 80, 2); memcpy(&dm16, blk + 82, 2);
                            double d = fp16_to_f32(d16), dm = fp16_to_f32(dm16);
                            const uint8_t *sc = blk, *q = blk + 16;
                            int is = 0, idx = (int)(bi * 256);
                            for (int n = 0; n < 256; n += 128, q += 32) {
                                int shift = 0;
                                for (int j = 0; j < 4; j++, shift += 2) {
                                    uint8_t s0 = sc[is++]; double dl0 = d * (s0 & 0xF), ml0 = dm * (s0 >> 4);
                                    for (int l = 0; l < 16; l++) acc += (dl0 * ((q[l] >> shift) & 3) - ml0) * (double)x5[b * K + idx++];
                                    uint8_t s1 = sc[is++]; double dl1 = d * (s1 & 0xF), ml1 = dm * (s1 >> 4);
                                    for (int l = 0; l < 16; l++) acc += (dl1 * ((q[l + 16] >> shift) & 3) - ml1) * (double)x5[b * K + idx++];
                                }
                            }
                        }
                        ref += (double)ws[b] * acc;
                    }
                    err = fmax(err, fabs((double)y5[b * M + r] - ref));
                }
                printf("  [ORACLE 43] ds41_gemm_q2k_b5     (mask=0x17)  : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
                if (err >= 1e-3) fails++;
                jko_gpu_free(gpu, W);
            }
            // 44. Q5_K v2 (8x4 vectorized 2x-unrolled GEMV)
            {
                jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemv_q5k_v2_w32", &k);
                size_t rb = (size_t)(K / 256) * 176;
                uint8_t *W = jko_gpu_alloc_uma(gpu, (size_t)M * rb);
                for (size_t i = 0; i < (size_t)M * rb; i++) W[i] = (uint8_t)(xrng() & 0xFF);
                for (uint32_t r = 0; r < M; r++) for (uint32_t bi = 0; bi < K / 256; bi++) {
                    uint8_t *blk = W + (size_t)r * rb + (size_t)bi * 176;
                    uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                    memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
                }
                ka_gemv_t ka = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x, (uint64_t)(uintptr_t)y, M, K, 1.0f, 0 };
                jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), grid, wg);
                jko_gpu_flush_sync(gpu, NULL);
                double err = 0.0;
                for (uint32_t r = 0; r < M; r++)
                    err = fmax(err, fabs((double)y[r] - ref_dot_q5k(W + (size_t)r * rb, x, (int)K)));
                printf("  [ORACLE 44] ds41_gemv_q5k_v2     (8x4 vec4)   : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
                if (err >= 1e-3) fails++;
                jko_gpu_free(gpu, W);
            }
            // 45. Q5_K Grouped v2
            {
                jko_kernel_t k; jko_gpu_get_kernel(gpu, "ds41_gemv_q5k_grp_v2_w32", &k);
                uint32_t G = 4, Mg = 16, Kg = 512;
                size_t rb = (size_t)(Kg / 256) * 176;
                uint8_t *W = jko_gpu_alloc_uma(gpu, (size_t)G * Mg * rb);
                float *xg = jko_gpu_alloc_uma(gpu, (size_t)G * Kg * 4);
                float *yg = jko_gpu_alloc_uma(gpu, (size_t)G * Mg * 4);
                for (size_t i = 0; i < (size_t)G * Mg * rb; i++) W[i] = (uint8_t)(xrng() & 0xFF);
                for (uint32_t r = 0; r < G * Mg; r++) for (uint32_t bi = 0; bi < Kg / 256; bi++) {
                    uint8_t *blk = W + (size_t)r * rb + (size_t)bi * 176;
                    uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                    memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
                }
                for (size_t i = 0; i < (size_t)G * Kg; i++) xg[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;
                struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, Mg, Kg; float sc; } ka = {
                    (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)xg, (uint64_t)(uintptr_t)yg, G, Mg, Kg, 1.0f
                };
                jko_gpu_enqueue(gpu, &k, &ka, sizeof(ka), ((G * Mg + 3U) / 4U) * 128U, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                double err = 0.0;
                for (uint32_t g = 0; g < G; g++) for (uint32_t r = 0; r < Mg; r++)
                    err = fmax(err, fabs((double)yg[g * Mg + r] - ref_dot_q5k(W + (size_t)(g * Mg + r) * rb, xg + (size_t)g * Kg, (int)Kg)));
                printf("  [ORACLE 45] ds41_gemv_q5k_grp_v2 (G=4,K=512)  : max_abs_err=%.2e  [%s]\n", err, err < 1e-3 ? "PASS" : "FAIL");
                if (err >= 1e-3) fails++;
                jko_gpu_free(gpu, W); jko_gpu_free(gpu, xg); jko_gpu_free(gpu, yg);
            }
            // 46. Wave 5/6 Q5_K B3/B5 v2 + WMMA16/WMMA32 (B=24)
            {
                uint32_t B24 = 24, K2 = 512;
                size_t rb = (size_t)(K2 / 256) * 176;
                uint8_t *W = jko_gpu_alloc_uma(gpu, (size_t)M * rb);
                float *x24 = jko_gpu_alloc_uma(gpu, (size_t)B24 * K2 * 4);
                float *y24 = jko_gpu_alloc_uma(gpu, (size_t)B24 * M * 4);
                for (size_t i = 0; i < (size_t)M * rb; i++) W[i] = (uint8_t)(xrng() & 0xFF);
                for (uint32_t r = 0; r < M; r++) for (uint32_t bi = 0; bi < K2 / 256; bi++) {
                    uint8_t *blk = W + (size_t)r * rb + (size_t)bi * 176;
                    uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                    memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
                }
                for (size_t i = 0; i < (size_t)B24 * K2; i++) x24[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;
                jko_kernel_t kb3, kb5, kw16, kw32;
                jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_b3_v2_w32", &kb3);
                jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_b5_v2_w32", &kb5);
                jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_wmma16_w32", &kw16);
                jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_wmma32_w32", &kw32);
                ka_b5_t ka3 = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x24, (uint64_t)(uintptr_t)y24, M, K2, 3, 1.0f, 0 };
                jko_gpu_enqueue(gpu, &kb3, &ka3, sizeof(ka3), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                double e3 = 0.0;
                for (uint32_t b = 0; b < 3; b++) for (uint32_t r = 0; r < M; r++)
                    e3 = fmax(e3, fabs((double)y24[b * M + r] - ref_dot_q5k(W + (size_t)r * rb, x24 + b * K2, (int)K2)));
                ka_b5_t ka5 = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x24, (uint64_t)(uintptr_t)y24, M, K2, 5, 1.0f, 0 };
                jko_gpu_enqueue(gpu, &kb5, &ka5, sizeof(ka5), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                double e5 = 0.0;
                for (uint32_t b = 0; b < 5; b++) for (uint32_t r = 0; r < M; r++)
                    e5 = fmax(e5, fabs((double)y24[b * M + r] - ref_dot_q5k(W + (size_t)r * rb, x24 + b * K2, (int)K2)));
                printf("  [ORACLE 46] ds41_gemm_q5k_b3/b5_v2            : b3=%.2e b5=%.2e [%s]\n", e3, e5, (e3 < 1e-3 && e5 < 1e-3) ? "PASS" : "FAIL");
                if (e3 >= 1e-3 || e5 >= 1e-3) fails++;

                uint32_t wgrid = ((M + 63U) / 64U) * 128U;
                ka_b5_t kaw16 = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x24, (uint64_t)(uintptr_t)y24, M, K2, 12, 1.0f, 0 };
                jko_gpu_enqueue(gpu, &kw16, &kaw16, sizeof(kaw16), wgrid, 128U); jko_gpu_flush_sync(gpu, NULL);
                double ew16 = 0.0, rmax16 = 1e-6;
                for (uint32_t b = 0; b < 12; b++) for (uint32_t r = 0; r < M; r++) {
                    double ref = ref_dot_q5k(W + (size_t)r * rb, x24 + b * K2, (int)K2);
                    ew16 = fmax(ew16, fabs((double)y24[b * M + r] - ref));
                    rmax16 = fmax(rmax16, fabs(ref));
                }
                double rel16 = ew16 / rmax16;
                ka_b5_t kaw32 = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)x24, (uint64_t)(uintptr_t)y24, M, K2, B24, 1.0f, 0 };
                jko_gpu_enqueue(gpu, &kw32, &kaw32, sizeof(kaw32), wgrid, 128U); jko_gpu_flush_sync(gpu, NULL);
                double ew32 = 0.0, rmax32 = 1e-6;
                for (uint32_t b = 0; b < B24; b++) for (uint32_t r = 0; r < M; r++) {
                    double ref = ref_dot_q5k(W + (size_t)r * rb, x24 + b * K2, (int)K2);
                    ew32 = fmax(ew32, fabs((double)y24[b * M + r] - ref));
                    rmax32 = fmax(rmax32, fabs(ref));
                }
                double rel32 = ew32 / rmax32;
                printf("  [ORACLE 47] ds41_gemm_q5k_wmma16/32 (B=12/24) : rel16=%.2e rel32=%.2e [%s]\n", rel16, rel32, (rel16 < 2e-3 && rel32 < 2e-3) ? "PASS" : "FAIL");
                if (rel16 >= 2e-3 || rel32 >= 2e-3) fails++;
                jko_gpu_free(gpu, W); jko_gpu_free(gpu, x24); jko_gpu_free(gpu, y24);
            }
            // 48. Q5_K Grouped B3/B5 v2 + WMMA16/WMMA32 (G=4, B=24)
            {
                uint32_t G = 4, Mg = 16, Kg = 256, B24 = 24;
                size_t rb = (size_t)(Kg / 256) * 176;
                uint8_t *W = jko_gpu_alloc_uma(gpu, (size_t)G * Mg * rb);
                float *xg = jko_gpu_alloc_uma(gpu, (size_t)B24 * G * Kg * 4);
                float *yg = jko_gpu_alloc_uma(gpu, (size_t)B24 * G * Mg * 4);
                for (size_t i = 0; i < (size_t)G * Mg * rb; i++) W[i] = (uint8_t)(xrng() & 0xFF);
                for (uint32_t r = 0; r < G * Mg; r++) {
                    uint8_t *blk = W + (size_t)r * rb;
                    uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                    memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
                }
                for (size_t i = 0; i < (size_t)B24 * G * Kg; i++) xg[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;
                jko_kernel_t kgb5, kgw32;
                jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_grp_b5_v2_w32", &kgb5);
                jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_grp_wmma32_w32", &kgw32);
                struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, Mg, Kg, B; float sc; } ka = {
                    (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)xg, (uint64_t)(uintptr_t)yg, G, Mg, Kg, 5, 1.0f
                };
                jko_gpu_enqueue(gpu, &kgb5, &ka, sizeof(ka), ((G * Mg + 3U) / 4U) * 128U, 128U); jko_gpu_flush_sync(gpu, NULL);
                double e5 = 0.0;
                for (uint32_t b = 0; b < 5; b++) for (uint32_t g = 0; g < G; g++) for (uint32_t r = 0; r < Mg; r++)
                    e5 = fmax(e5, fabs((double)yg[(size_t)b * G * Mg + g * Mg + r] - ref_dot_q5k(W + (size_t)(g * Mg + r) * rb, xg + (size_t)b * G * Kg + (size_t)g * Kg, (int)Kg)));
                ka.B = B24;
                jko_gpu_enqueue(gpu, &kgw32, &ka, sizeof(ka), ((G * Mg + 63U) / 64U) * 128U, 128U); jko_gpu_flush_sync(gpu, NULL);
                double ew = 0.0, rmaxg = 1e-6;
                for (uint32_t b = 0; b < B24; b++) for (uint32_t g = 0; g < G; g++) for (uint32_t r = 0; r < Mg; r++) {
                    double ref = ref_dot_q5k(W + (size_t)(g * Mg + r) * rb, xg + (size_t)b * G * Kg + (size_t)g * Kg, (int)Kg);
                    ew = fmax(ew, fabs((double)yg[(size_t)b * G * Mg + g * Mg + r] - ref));
                    rmaxg = fmax(rmaxg, fabs(ref));
                }
                double relg = ew / rmaxg;
                printf("  [ORACLE 48] ds41_gemm_q5k_grp_b5_v2 / wmma32  : b5=%.2e rel=%.2e [%s]\n", e5, relg, (e5 < 1e-3 && relg < 2e-3) ? "PASS" : "FAIL");
                if (e5 >= 1e-3 || relg >= 2e-3) fails++;
                jko_gpu_free(gpu, W); jko_gpu_free(gpu, xg); jko_gpu_free(gpu, yg);
            }
            // 49. Wave 6A Vectorized Q2_K B1 / B2 / B5_v2
            {
                uint32_t K3 = 768;
                size_t rb = (size_t)(K3 / 256) * 84;
                uint8_t *W = jko_gpu_alloc_uma(gpu, (size_t)M * rb);
                float *xq = jko_gpu_alloc_uma(gpu, 5ULL * K3 * 4);
                for (size_t i = 0; i < (size_t)M * rb; i++) W[i] = (uint8_t)(xrng() & 0xFF);
                for (uint32_t r = 0; r < M; r++) for (uint32_t bi = 0; bi < K3 / 256; bi++) {
                    uint8_t *blk = W + (size_t)r * rb + (size_t)bi * 84;
                    uint16_t d = f32_to_fp16(0.02f), dm = f32_to_fp16(0.01f);
                    memcpy(blk + 80, &d, 2); memcpy(blk + 82, &dm, 2);
                }
                for (size_t i = 0; i < 5ULL * K3; i++) xq[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;
                jko_kernel_t k1, k2, k5;
                jko_gpu_get_kernel(gpu, "ds41_gemv_q2k_w32", &k1);
                jko_gpu_get_kernel(gpu, "ds41_gemm_q2k_b2_w32", &k2);
                jko_gpu_get_kernel(gpu, "ds41_gemm_q2k_b5_v2_w32", &k5);
                ka_gemv_t ka1 = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)xq, (uint64_t)(uintptr_t)y5, M, K3, 1.0f, 0 };
                jko_gpu_enqueue(gpu, &k1, &ka1, sizeof(ka1), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                double e1 = 0.0, e2 = 0.0, e5 = 0.0;
                for (uint32_t r = 0; r < M; r++) {
                    double acc = 0.0;
                    for (uint32_t bi = 0; bi < K3 / 256; bi++) {
                        const uint8_t *blk = W + (size_t)r * rb + (size_t)bi * 84;
                        uint16_t d16, dm16; memcpy(&d16, blk + 80, 2); memcpy(&dm16, blk + 82, 2);
                        double d = fp16_to_f32(d16), dm = fp16_to_f32(dm16);
                        const uint8_t *sc = blk, *q = blk + 16; int is = 0, idx = (int)(bi * 256);
                        for (int n = 0; n < 256; n += 128, q += 32) {
                            int sh = 0;
                            for (int j = 0; j < 4; j++, sh += 2) {
                                uint8_t s0 = sc[is++]; double dl0 = d * (s0 & 15), ml0 = dm * (s0 >> 4);
                                for (int l = 0; l < 16; l++) acc += (dl0 * ((q[l] >> sh) & 3) - ml0) * (double)xq[idx++];
                                uint8_t s1 = sc[is++]; double dl1 = d * (s1 & 15), ml1 = dm * (s1 >> 4);
                                for (int l = 0; l < 16; l++) acc += (dl1 * ((q[l + 16] >> sh) & 3) - ml1) * (double)xq[idx++];
                            }
                        }
                    }
                    e1 = fmax(e1, fabs((double)y5[r] - acc));
                }
                struct __attribute__((packed)) { uint64_t W, x0, x1, y0, y1; uint32_t M, K; float w0, w1; uint32_t add; } ka2 = {
                    (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)xq, (uint64_t)(uintptr_t)(xq + K3),
                    (uint64_t)(uintptr_t)y5, (uint64_t)(uintptr_t)(y5 + M), M, K3, 1.0f, 1.0f, 0
                };
                jko_gpu_enqueue(gpu, &k2, &ka2, sizeof(ka2), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                float ws5[5] = { 1, 1, 1, 1, 1 };
                ka_mx_b5_t ka5 = { (uint64_t)(uintptr_t)W, (uint64_t)(uintptr_t)xq, (uint64_t)(uintptr_t)y5, M, K3, 0x1F, ws5[0], ws5[1], ws5[2], ws5[3], ws5[4], 0 };
                float y2_sav[128]; memcpy(y2_sav, y5, M * 4);
                jko_gpu_enqueue(gpu, &k5, &ka5, sizeof(ka5), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                for (uint32_t r = 0; r < M; r++) {
                    e2 = fmax(e2, fabs((double)y2_sav[r] - (double)y5[r]));
                    e5 = fmax(e5, fabs((double)y5[r] - (double)y2_sav[r]));
                }
                printf("  [ORACLE 49] ds41_gemv/b2/b5_v2 Q2_K (K=768)   : b1=%.2e diff=%.2e [%s]\n", e1, fmax(e2, e5), (e1 < 1e-4 && e2 < 1e-4) ? "PASS" : "FAIL");
                if (e1 >= 1e-4 || e2 >= 1e-4) fails++;
                jko_gpu_free(gpu, W); jko_gpu_free(gpu, xq);
            }
            // 50-54. Wave 6B/6C IQ* (IQ1_M, IQ2_XXS, IQ2_XS): moe_gu_v2, moe_down_v2, b2_v2, b3_v2, b5_v2, wmma16!
            {
                typedef struct { uint64_t gate_p[8], up_p[8], down_p[8]; float w[8]; } mptrs_t;
                uint32_t K3 = 768;
                const char *qn[3] = { "iq1m", "iq2xxs", "iq2xs" };
                const int bszs[3] = { 56, 66, 74 };
                float *xi = jko_gpu_alloc_uma(gpu, 10ULL * K3 * 4);
                float *yi = jko_gpu_alloc_uma(gpu, 10ULL * M * 4);
                float *mi = jko_gpu_alloc_uma(gpu, 4ULL * M * 4);
                float *wa = jko_gpu_alloc_uma(gpu, 10ULL * 4);
                mptrs_t *mp = jko_gpu_alloc_uma(gpu, sizeof(*mp));
                for (size_t i = 0; i < 10ULL * K3; i++) xi[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;
                for (uint32_t i = 0; i < 10; i++) wa[i] = 0.3f + 0.1f * (float)i;
                double e_gu = 0, e_dn = 0, e_b2 = 0, e_b3 = 0, e_b5 = 0, e_wm = 0;
                for (int qi = 0; qi < 3; qi++) {
                    size_t rb = (size_t)(K3 / 256) * (size_t)bszs[qi];
                    uint8_t *Wg = jko_gpu_alloc_uma(gpu, (size_t)M * rb);
                    uint8_t *Wu = jko_gpu_alloc_uma(gpu, (size_t)M * rb);
                    for (size_t i = 0; i < (size_t)M * rb; i++) { Wg[i] = (uint8_t)(xrng() & 0xFF); Wu[i] = (uint8_t)(xrng() & 0xFF); }
                    for (uint32_t r = 0; r < M; r++) for (uint32_t bi = 0; bi < K3 / 256; bi++) {
                        uint8_t *bg = Wg + (size_t)r * rb + (size_t)bi * bszs[qi];
                        uint8_t *bu = Wu + (size_t)r * rb + (size_t)bi * bszs[qi];
                        if (qi == 0) {
                            uint16_t sc[4], d = 0x2400;
                            for (int k = 0; k < 2; k++) {
                                uint8_t *bb = (k == 0) ? bg : bu;
                                memcpy(sc, bb + 48, 8);
                                sc[0] = (uint16_t)((sc[0] & 0x0FFF) | ((d & 0x000F) << 12));
                                sc[1] = (uint16_t)((sc[1] & 0x0FFF) | ((d & 0x00F0) << 8));
                                sc[2] = (uint16_t)((sc[2] & 0x0FFF) | ((d & 0x0F00) << 4));
                                sc[3] = (uint16_t)((sc[3] & 0x0FFF) | ((d & 0xF000)));
                                memcpy(bb + 48, sc, 8);
                            }
                        } else {
                            uint16_t d = 0x2800; memcpy(bg, &d, 2); memcpy(bu, &d, 2);
                        }
                    }
                    double (*rf)(const uint8_t *, const float *, int) = (qi == 0) ? ref_dot_iq1m : (qi == 1) ? ref_dot_iq2xxs : ref_dot_iq2xs;
                    char kn[64]; jko_kernel_t k;
                    mp->gate_p[0] = (uint64_t)(uintptr_t)Wg; mp->up_p[0] = (uint64_t)(uintptr_t)Wu;
                    mp->down_p[0] = (uint64_t)(uintptr_t)Wg; mp->down_p[1] = (uint64_t)(uintptr_t)Wu;
                    mp->w[0] = 0.7f; mp->w[1] = 1.1f;
                    snprintf(kn, sizeof(kn), "ds41_moe_gu_swiglu_%s_v2_w32", qn[qi]); jko_gpu_get_kernel(gpu, kn, &k);
                    struct __attribute__((packed)) { uint64_t pt, x, m, l; uint32_t M, K, ne; float lim; } kgu = {
                        (uint64_t)(uintptr_t)mp, (uint64_t)(uintptr_t)xi, (uint64_t)(uintptr_t)mi, (uint64_t)(uintptr_t)d_luts, M, K3, 1, 10.0f
                    };
                    jko_gpu_enqueue(gpu, &k, &kgu, sizeof(kgu), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                    for (uint32_t r = 0; r < M; r++) {
                        double g = rf(Wg + (size_t)r * rb, xi, (int)K3), u = rf(Wu + (size_t)r * rb, xi, (int)K3);
                        if (g > 10.0) g = 10.0;
                        if (u > 10.0) u = 10.0;
                        if (u < -10.0) u = -10.0;
                        e_gu = fmax(e_gu, fabs((double)mi[r] - (g / (1.0 + exp(-g))) * u));
                    }
                    snprintf(kn, sizeof(kn), "ds41_moe_down_%s_v2_w32", qn[qi]); jko_gpu_get_kernel(gpu, kn, &k);
                    struct __attribute__((packed)) { uint64_t pt, m, y, l; uint32_t M, K, ne, add; } kdn = {
                        (uint64_t)(uintptr_t)mp, (uint64_t)(uintptr_t)xi, (uint64_t)(uintptr_t)yi, (uint64_t)(uintptr_t)d_luts, M, K3, 2, 0
                    };
                    jko_gpu_enqueue(gpu, &k, &kdn, sizeof(kdn), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                    for (uint32_t r = 0; r < M; r++)
                        e_dn = fmax(e_dn, fabs((double)yi[r] - (0.7 * rf(Wg + (size_t)r * rb, xi, (int)K3) + 1.1 * rf(Wu + (size_t)r * rb, xi + K3, (int)K3))));

                    snprintf(kn, sizeof(kn), "ds41_gemm_%s_b2_v2_w32", qn[qi]); jko_gpu_get_kernel(gpu, kn, &k);
                    struct __attribute__((packed)) { uint64_t W, x0, x1, y0, y1, l; uint32_t M, K; float w0, w1; uint32_t add; } kb2 = {
                        (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)xi, (uint64_t)(uintptr_t)(xi + K3),
                        (uint64_t)(uintptr_t)yi, (uint64_t)(uintptr_t)(yi + M), (uint64_t)(uintptr_t)d_luts, M, K3, 0.8f, 1.2f, 0
                    };
                    jko_gpu_enqueue(gpu, &k, &kb2, sizeof(kb2), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                    for (uint32_t r = 0; r < M; r++) {
                        e_b2 = fmax(e_b2, fabs((double)yi[r] - 0.8 * rf(Wg + (size_t)r * rb, xi, (int)K3)));
                        e_b2 = fmax(e_b2, fabs((double)yi[M + r] - 1.2 * rf(Wg + (size_t)r * rb, xi + K3, (int)K3)));
                    }

                    snprintf(kn, sizeof(kn), "ds41_gemm_%s_b3_v2_w32", qn[qi]); jko_gpu_get_kernel(gpu, kn, &k);
                    struct __attribute__((packed)) { uint64_t W, x0, x1, x2, y0, y1, y2, l; uint32_t M, K; float w0, w1, w2; uint32_t add; } kb3 = {
                        (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)xi, (uint64_t)(uintptr_t)(xi + K3), (uint64_t)(uintptr_t)(xi + 2 * K3),
                        (uint64_t)(uintptr_t)yi, (uint64_t)(uintptr_t)(yi + M), (uint64_t)(uintptr_t)(yi + 2 * M), (uint64_t)(uintptr_t)d_luts, M, K3, 0.5f, 0.9f, 1.1f, 0
                    };
                    jko_gpu_enqueue(gpu, &k, &kb3, sizeof(kb3), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                    float w3[3] = { 0.5f, 0.9f, 1.1f };
                    for (uint32_t b = 0; b < 3; b++) for (uint32_t r = 0; r < M; r++)
                        e_b3 = fmax(e_b3, fabs((double)yi[b * M + r] - (double)w3[b] * rf(Wg + (size_t)r * rb, xi + b * K3, (int)K3)));

                    snprintf(kn, sizeof(kn), "ds41_gemm_%s_b5_v2_w32", qn[qi]); jko_gpu_get_kernel(gpu, kn, &k);
                    memset(yi, 0, 5ULL * M * 4);
                    ka_iq_b5_t kb5 = { (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)xi, (uint64_t)(uintptr_t)yi, (uint64_t)(uintptr_t)d_luts,
                                       M, K3, 0x1DU, 0.4f, 0.7f, 0.9f, 1.1f, 1.3f, 0 };
                    jko_gpu_enqueue(gpu, &k, &kb5, sizeof(kb5), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                    float w5[5] = { 0.4f, 0.7f, 0.9f, 1.1f, 1.3f };
                    for (uint32_t b = 0; b < 5; b++) for (uint32_t r = 0; r < M; r++)
                        e_b5 = fmax(e_b5, fabs((double)yi[b * M + r] - ((0x1DU & (1U << b)) ? (double)w5[b] * rf(Wg + (size_t)r * rb, xi + b * K3, (int)K3) : 0.0)));

                    snprintf(kn, sizeof(kn), "ds41_gemm_%s_wmma16_w32", qn[qi]); jko_gpu_get_kernel(gpu, kn, &k);
                    struct __attribute__((packed)) { uint64_t W, x, y, l, wa; uint32_t M, K, B, af; } kw = {
                        (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)xi, (uint64_t)(uintptr_t)yi, (uint64_t)(uintptr_t)d_luts, (uint64_t)(uintptr_t)wa, M, K3, 10, 0
                    };
                    jko_gpu_enqueue(gpu, &k, &kw, sizeof(kw), ((M + 63U) / 64U) * 128U, 128U); jko_gpu_flush_sync(gpu, NULL);
                    for (uint32_t b = 0; b < 10; b++) for (uint32_t r = 0; r < M; r++)
                        e_wm = fmax(e_wm, fabs((double)yi[b * M + r] - (double)wa[b] * rf(Wg + (size_t)r * rb, xi + b * K3, (int)K3)));

                    jko_gpu_free(gpu, Wg); jko_gpu_free(gpu, Wu);
                }
                printf("  [ORACLE 50] Wave 6C moe_gu_v2 / moe_down_v2   : gu=%.2e dn=%.2e [%s]\n", e_gu, e_dn, (e_gu < 1e-3 && e_dn < 1e-3) ? "PASS" : "FAIL");
                printf("  [ORACLE 51] Wave 6C IQ* b2/b3/b5_v2 (3 types) : b2=%.2e b3=%.2e b5=%.2e [%s]\n", e_b2, e_b3, e_b5, (e_b2 < 1e-3 && e_b3 < 1e-3 && e_b5 < 1e-3) ? "PASS" : "FAIL");
                printf("  [ORACLE 52] Wave 6B IQ* wmma16 (B=10, w_arr)  : max_abs_err=%.2e [%s]\n", e_wm, e_wm < 5e-2 ? "PASS" : "FAIL");
                if (e_gu >= 1e-3 || e_dn >= 1e-3 || e_b2 >= 1e-3 || e_b3 >= 1e-3 || e_b5 >= 1e-3 || e_wm >= 5e-2) fails++;
                jko_gpu_free(gpu, xi); jko_gpu_free(gpu, yi); jko_gpu_free(gpu, mi); jko_gpu_free(gpu, wa); jko_gpu_free(gpu, mp);
            }
            // 53. Wave 6B/6C Batched mHC + Parallel Down Reducer + Batched RoPE
            {
                uint32_t D = 5120, B = 5, ns = 5;
                float *sl = jko_gpu_alloc_uma(gpu, (size_t)ns * B * D * 4);
                float *ds = jko_gpu_alloc_uma(gpu, (size_t)B * D * 4);
                uint32_t *ms = jko_gpu_alloc_uma(gpu, ns * 4);
                for (uint32_t i = 0; i < ns * B * D; i++) sl[i] = ((float)(i % 89) - 44.0f) * 0.01f;
                for (uint32_t i = 0; i < B * D; i++) ds[i] = 0.25f;
                uint32_t hm[5] = { 0x1F, 0x05, 0x12, 0x0F, 0x18 }; memcpy(ms, hm, sizeof(hm));
                jko_kernel_t kmr; jko_gpu_get_kernel(gpu, "ds41_mhit_reduce_b5_w32", &kmr);
                uint32_t wpt = ((D / 4U) + 255U) / 256U;
                struct __attribute__((packed)) { uint64_t sl, dst, m; uint32_t D4v, B, ns, im, wpt; } kar = {
                    (uint64_t)(uintptr_t)sl, (uint64_t)(uintptr_t)ds, (uint64_t)(uintptr_t)ms, D / 4U, B, ns, 0x0AU, wpt
                };
                jko_gpu_enqueue(gpu, &kmr, &kar, sizeof(kar), B * wpt * 256U, 256U); jko_gpu_flush_sync(gpu, NULL);
                double er = 0.0;
                for (uint32_t b = 0; b < B; b++) for (uint32_t d = 0; d < D; d++) {
                    double want = (0x0AU & (1U << b)) ? 0.25 : 0.0;
                    for (uint32_t s = 0; s < ns; s++) if (hm[s] & (1U << b)) want += (double)sl[(size_t)s * B * D + (size_t)b * D + d];
                    er = fmax(er, fabs((double)ds[(size_t)b * D + d] - want));
                }
                uint32_t H = 4, hd = 512, nn = 448, nr = 64;
                float *v1 = jko_gpu_alloc_uma(gpu, (size_t)B * H * hd * 4);
                float *v2 = jko_gpu_alloc_uma(gpu, (size_t)B * H * hd * 4);
                for (uint32_t i = 0; i < B * H * hd; i++) v1[i] = v2[i] = ((float)(i % 101) - 50.0f) * 0.02f;
                jko_kernel_t kr1, krb;
                jko_gpu_get_kernel(gpu, "ds41_rope_off_w32", &kr1);
                jko_gpu_get_kernel(gpu, "ds41_rope_off_b_w32", &krb);
                for (uint32_t b = 0; b < B; b++) {
                    struct __attribute__((packed)) { uint64_t v; uint32_t hd, nn, nr, pos; float fb; uint32_t iy; float yf, lc, hc, ms; uint32_t inv; } ka = {
                        (uint64_t)(uintptr_t)(v1 + (size_t)b * H * hd), hd, nn, nr, 125U + b, 1000000.0f, 1U, 32.0f, 1.0f, 10.0f, 1.34f, 0U
                    };
                    jko_gpu_enqueue_ex(gpu, &kr1, &ka, sizeof(ka), H * 32U, 32U, b == 0);
                }
                struct __attribute__((packed)) { uint64_t v; uint32_t nh, hd, nn, nr, pos0, rmod; float fb; uint32_t iy; float yf, lc, hc, ms; uint32_t inv; } kab = {
                    (uint64_t)(uintptr_t)v2, H, hd, nn, nr, 125U, 0U, 1000000.0f, 1U, 32.0f, 1.0f, 10.0f, 1.34f, 0U
                };
                jko_gpu_enqueue_ex(gpu, &krb, &kab, sizeof(kab), B * H * 32U, 32U, true); jko_gpu_flush_sync(gpu, NULL);
                double erp = 0.0;
                for (uint32_t i = 0; i < B * H * hd; i++) erp = fmax(erp, fabs((double)v1[i] - (double)v2[i]));
                printf("  [ORACLE 53] ds41_mhit_reduce_b5 / rope_off_b  : red=%.2e rope=%.2e [%s]\n", er, erp, (er < 1e-5 && erp == 0.0) ? "PASS" : "FAIL");
                if (er >= 1e-5 || erp != 0.0) fails++;
                jko_gpu_free(gpu, sl); jko_gpu_free(gpu, ds); jko_gpu_free(gpu, ms);
                jko_gpu_free(gpu, v1); jko_gpu_free(gpu, v2);
            }
            // 54-55. Wave 7 fdot2 FP16x IQ* MoE (moe_gu_f16x, moe_down_f16x, gu_swiglu_b2/b3/b5_f16x, b2/b3/b5_f16x, wmma16_idx)
            {
                typedef struct { uint64_t gate_p[8], up_p[8], down_p[8]; float w[8]; } mptrs_t;
                uint32_t K3 = 768;
                const char *qn[3] = { "iq1m", "iq2xxs", "iq2xs" };
                const int bszs[3] = { 56, 66, 74 };
                float    *xi = jko_gpu_alloc_uma(gpu, 32ULL * K3 * 4);
                uint16_t *xh = jko_gpu_alloc_uma(gpu, 32ULL * K3 * 2);
                float    *xq = jko_gpu_alloc_uma(gpu, 32ULL * K3 * 4);
                float    *yi = jko_gpu_alloc_uma(gpu, 16ULL * M * 4);
                uint16_t *mh = jko_gpu_alloc_uma(gpu, 8ULL * M * 2);
                float    *wa = jko_gpu_alloc_uma(gpu, 16ULL * 4);
                uint32_t *ti = jko_gpu_alloc_uma(gpu, 16ULL * 4);
                mptrs_t  *mp = jko_gpu_alloc_uma(gpu, sizeof(*mp));
                for (size_t i = 0; i < 32ULL * K3; i++) xi[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.0004f;
                for (uint32_t i = 0; i < 16; i++) wa[i] = 0.25f + 0.07f * (float)i;
                uint32_t hidx[10] = { 0, 3, 5, 9, 12, 15, 19, 23, 27, 31 };
                memcpy(ti, hidx, sizeof(hidx));

                jko_kernel_t kf16; jko_gpu_get_kernel(gpu, "ds41_f32_to_f16_w32", &kf16);
                uint32_t n4 = (32U * K3) >> 2;
                struct __attribute__((packed)) { uint64_t s, d; uint32_t n4; } kfc = {
                    (uint64_t)(uintptr_t)xi, (uint64_t)(uintptr_t)xh, n4
                };
                jko_gpu_enqueue(gpu, &kf16, &kfc, sizeof(kfc), ((n4 + 255U) / 256U) * 256U, 256U);
                jko_gpu_flush_sync(gpu, NULL);
                double e_f16 = 0.0;
                for (size_t i = 0; i < 32ULL * K3; i++) {
                    xq[i] = fp16_to_f32(xh[i]);
                    e_f16 = fmax(e_f16, fabs((double)xq[i] - (double)xi[i]));
                }

                double e_gu = 0, e_dn = 0, e_g2 = 0, e_g3 = 0, e_g5 = 0, e_d2 = 0, e_d3 = 0, e_d5 = 0, e_wi = 0;
                for (int qi = 0; qi < 3; qi++) {
                    size_t rb = (size_t)(K3 / 256) * (size_t)bszs[qi];
                    uint8_t *Wg = jko_gpu_alloc_uma(gpu, (size_t)M * rb);
                    uint8_t *Wu = jko_gpu_alloc_uma(gpu, (size_t)M * rb);
                    for (size_t i = 0; i < (size_t)M * rb; i++) { Wg[i] = (uint8_t)(xrng() & 0xFF); Wu[i] = (uint8_t)(xrng() & 0xFF); }
                    for (uint32_t r = 0; r < M; r++) for (uint32_t bi = 0; bi < K3 / 256; bi++) {
                        uint8_t *bg = Wg + (size_t)r * rb + (size_t)bi * bszs[qi];
                        uint8_t *bu = Wu + (size_t)r * rb + (size_t)bi * bszs[qi];
                        if (qi == 0) {
                            uint16_t sc[4], d = 0x2400;
                            for (int k = 0; k < 2; k++) {
                                uint8_t *bb = (k == 0) ? bg : bu;
                                memcpy(sc, bb + 48, 8);
                                sc[0] = (uint16_t)((sc[0] & 0x0FFF) | ((d & 0x000F) << 12));
                                sc[1] = (uint16_t)((sc[1] & 0x0FFF) | ((d & 0x00F0) << 8));
                                sc[2] = (uint16_t)((sc[2] & 0x0FFF) | ((d & 0x0F00) << 4));
                                sc[3] = (uint16_t)((sc[3] & 0x0FFF) | ((d & 0xF000)));
                                memcpy(bb + 48, sc, 8);
                            }
                        } else {
                            uint16_t d = 0x2800; memcpy(bg, &d, 2); memcpy(bu, &d, 2);
                        }
                    }
                    double (*rf)(const uint8_t *, const float *, int) = (qi == 0) ? ref_dot_iq1m : (qi == 1) ? ref_dot_iq2xxs : ref_dot_iq2xs;
                    char kn[64]; jko_kernel_t k;
                    mp->gate_p[0] = (uint64_t)(uintptr_t)Wg; mp->up_p[0] = (uint64_t)(uintptr_t)Wu;
                    mp->down_p[0] = (uint64_t)(uintptr_t)Wg; mp->down_p[1] = (uint64_t)(uintptr_t)Wu;
                    mp->w[0] = 0.7f; mp->w[1] = 1.1f;

                    snprintf(kn, sizeof(kn), "ds41_moe_gu_swiglu_%s_f16x_w32", qn[qi]); jko_gpu_get_kernel(gpu, kn, &k);
                    struct __attribute__((packed)) { uint64_t pt, x, m, l; uint32_t M, K, ne; float lim; } kgu = {
                        (uint64_t)(uintptr_t)mp, (uint64_t)(uintptr_t)xh, (uint64_t)(uintptr_t)mh, (uint64_t)(uintptr_t)d_luts, M, K3, 1, 10.0f
                    };
                    jko_gpu_enqueue(gpu, &k, &kgu, sizeof(kgu), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                    for (uint32_t r = 0; r < M; r++) {
                        double g = rf(Wg + (size_t)r * rb, xq, (int)K3), u = rf(Wu + (size_t)r * rb, xq, (int)K3);
                        if (g > 10.0) g = 10.0;
                        if (u > 10.0) u = 10.0;
                        if (u < -10.0) u = -10.0;
                        double wv = (g / (1.0 + exp(-g))) * u;
                        e_gu = fmax(e_gu, fabs((double)fp16_to_f32(mh[r]) - wv) / fmax(1.0, fabs(wv)));
                    }

                    snprintf(kn, sizeof(kn), "ds41_moe_down_%s_f16x_w32", qn[qi]); jko_gpu_get_kernel(gpu, kn, &k);
                    struct __attribute__((packed)) { uint64_t pt, m, y, l; uint32_t M, K, ne, add; } kdn = {
                        (uint64_t)(uintptr_t)mp, (uint64_t)(uintptr_t)xh, (uint64_t)(uintptr_t)yi, (uint64_t)(uintptr_t)d_luts, M, K3, 2, 0
                    };
                    jko_gpu_enqueue(gpu, &k, &kdn, sizeof(kdn), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                    for (uint32_t r = 0; r < M; r++)
                        e_dn = fmax(e_dn, fabs((double)yi[r] - (0.7 * rf(Wg + (size_t)r * rb, xq, (int)K3) + 1.1 * rf(Wu + (size_t)r * rb, xq + K3, (int)K3))));

                    snprintf(kn, sizeof(kn), "ds41_gemm_gu_swiglu_%s_b2_f16x_w32", qn[qi]); jko_gpu_get_kernel(gpu, kn, &k);
                    struct __attribute__((packed)) { uint64_t Wg, Wu, x0, x1, m0, m1, l; uint32_t M, K; float lim; } kg2 = {
                        (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)Wu,
                        (uint64_t)(uintptr_t)xh, (uint64_t)(uintptr_t)(xh + K3),
                        (uint64_t)(uintptr_t)mh, (uint64_t)(uintptr_t)(mh + M), (uint64_t)(uintptr_t)d_luts, M, K3, 10.0f
                    };
                    jko_gpu_enqueue(gpu, &k, &kg2, sizeof(kg2), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                    for (uint32_t b = 0; b < 2; b++) for (uint32_t r = 0; r < M; r++) {
                        double g = rf(Wg + (size_t)r * rb, xq + b * K3, (int)K3), u = rf(Wu + (size_t)r * rb, xq + b * K3, (int)K3);
                        if (g > 10.0) g = 10.0;
                        if (u > 10.0) u = 10.0;
                        if (u < -10.0) u = -10.0;
                        double wv = (g / (1.0 + exp(-g))) * u;
                        e_g2 = fmax(e_g2, fabs((double)fp16_to_f32(mh[b * M + r]) - wv) / fmax(1.0, fabs(wv)));
                    }

                    snprintf(kn, sizeof(kn), "ds41_gemm_gu_swiglu_%s_b3_f16x_w32", qn[qi]); jko_gpu_get_kernel(gpu, kn, &k);
                    struct __attribute__((packed)) { uint64_t Wg, Wu, x0, x1, x2, m0, m1, m2, l; uint32_t M, K; float lim; } kg3 = {
                        (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)Wu,
                        (uint64_t)(uintptr_t)xh, (uint64_t)(uintptr_t)(xh + K3), (uint64_t)(uintptr_t)(xh + 2 * K3),
                        (uint64_t)(uintptr_t)mh, (uint64_t)(uintptr_t)(mh + M), (uint64_t)(uintptr_t)(mh + 2 * M),
                        (uint64_t)(uintptr_t)d_luts, M, K3, 10.0f
                    };
                    jko_gpu_enqueue(gpu, &k, &kg3, sizeof(kg3), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                    for (uint32_t b = 0; b < 3; b++) for (uint32_t r = 0; r < M; r++) {
                        double g = rf(Wg + (size_t)r * rb, xq + b * K3, (int)K3), u = rf(Wu + (size_t)r * rb, xq + b * K3, (int)K3);
                        if (g > 10.0) g = 10.0;
                        if (u > 10.0) u = 10.0;
                        if (u < -10.0) u = -10.0;
                        double wv = (g / (1.0 + exp(-g))) * u;
                        e_g3 = fmax(e_g3, fabs((double)fp16_to_f32(mh[b * M + r]) - wv) / fmax(1.0, fabs(wv)));
                    }

                    snprintf(kn, sizeof(kn), "ds41_gemm_gu_swiglu_%s_b5_f16x_w32", qn[qi]); jko_gpu_get_kernel(gpu, kn, &k);
                    memset(mh, 0, 5ULL * M * 2);
                    struct __attribute__((packed)) { uint64_t Wg, Wu, x, m, l; uint32_t M, K, mask; float lim; } kg5 = {
                        (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)Wu, (uint64_t)(uintptr_t)xh,
                        (uint64_t)(uintptr_t)mh, (uint64_t)(uintptr_t)d_luts, M, K3, 0x1DU, 10.0f
                    };
                    jko_gpu_enqueue(gpu, &k, &kg5, sizeof(kg5), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                    for (uint32_t b = 0; b < 5; b++) for (uint32_t r = 0; r < M; r++) {
                        double wv = 0.0;
                        if (0x1DU & (1U << b)) {
                            double g = rf(Wg + (size_t)r * rb, xq + b * K3, (int)K3), u = rf(Wu + (size_t)r * rb, xq + b * K3, (int)K3);
                            if (g > 10.0) g = 10.0;
                            if (u > 10.0) u = 10.0;
                            if (u < -10.0) u = -10.0;
                            wv = (g / (1.0 + exp(-g))) * u;
                        }
                        e_g5 = fmax(e_g5, fabs((double)fp16_to_f32(mh[b * M + r]) - wv) / fmax(1.0, fabs(wv)));
                    }

                    snprintf(kn, sizeof(kn), "ds41_gemm_%s_b2_f16x_w32", qn[qi]); jko_gpu_get_kernel(gpu, kn, &k);
                    struct __attribute__((packed)) { uint64_t W, x0, x1, y0, y1, l; uint32_t M, K; float w0, w1; uint32_t add; } kd2 = {
                        (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)xh, (uint64_t)(uintptr_t)(xh + K3),
                        (uint64_t)(uintptr_t)yi, (uint64_t)(uintptr_t)(yi + M), (uint64_t)(uintptr_t)d_luts, M, K3, 0.8f, 1.2f, 0
                    };
                    jko_gpu_enqueue(gpu, &k, &kd2, sizeof(kd2), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                    for (uint32_t r = 0; r < M; r++) {
                        e_d2 = fmax(e_d2, fabs((double)yi[r] - 0.8 * rf(Wg + (size_t)r * rb, xq, (int)K3)));
                        e_d2 = fmax(e_d2, fabs((double)yi[M + r] - 1.2 * rf(Wg + (size_t)r * rb, xq + K3, (int)K3)));
                    }

                    snprintf(kn, sizeof(kn), "ds41_gemm_%s_b3_f16x_w32", qn[qi]); jko_gpu_get_kernel(gpu, kn, &k);
                    struct __attribute__((packed)) { uint64_t W, x0, x1, x2, y0, y1, y2, l; uint32_t M, K; float w0, w1, w2; uint32_t add; } kd3 = {
                        (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)xh, (uint64_t)(uintptr_t)(xh + K3), (uint64_t)(uintptr_t)(xh + 2 * K3),
                        (uint64_t)(uintptr_t)yi, (uint64_t)(uintptr_t)(yi + M), (uint64_t)(uintptr_t)(yi + 2 * M), (uint64_t)(uintptr_t)d_luts, M, K3, 0.5f, 0.9f, 1.1f, 0
                    };
                    jko_gpu_enqueue(gpu, &k, &kd3, sizeof(kd3), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                    float w3f[3] = { 0.5f, 0.9f, 1.1f };
                    for (uint32_t b = 0; b < 3; b++) for (uint32_t r = 0; r < M; r++)
                        e_d3 = fmax(e_d3, fabs((double)yi[b * M + r] - (double)w3f[b] * rf(Wg + (size_t)r * rb, xq + b * K3, (int)K3)));

                    snprintf(kn, sizeof(kn), "ds41_gemm_%s_b5_f16x_w32", qn[qi]); jko_gpu_get_kernel(gpu, kn, &k);
                    memset(yi, 0, 5ULL * M * 4);
                    ka_iq_b5_t kd5 = { (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)xh, (uint64_t)(uintptr_t)yi, (uint64_t)(uintptr_t)d_luts,
                                       M, K3, 0x1BU, 0.4f, 0.7f, 0.9f, 1.1f, 1.3f, 0 };
                    jko_gpu_enqueue(gpu, &k, &kd5, sizeof(kd5), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                    float w5f[5] = { 0.4f, 0.7f, 0.9f, 1.1f, 1.3f };
                    for (uint32_t b = 0; b < 5; b++) for (uint32_t r = 0; r < M; r++)
                        e_d5 = fmax(e_d5, fabs((double)yi[b * M + r] - ((0x1BU & (1U << b)) ? (double)w5f[b] * rf(Wg + (size_t)r * rb, xq + b * K3, (int)K3) : 0.0)));

                    snprintf(kn, sizeof(kn), "ds41_gemm_%s_wmma16_idx_w32", qn[qi]); jko_gpu_get_kernel(gpu, kn, &k);
                    struct __attribute__((packed)) { uint64_t W, x, y, l, wa, tidx; uint32_t M, K, B, af; } kwi = {
                        (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)xi, (uint64_t)(uintptr_t)yi, (uint64_t)(uintptr_t)d_luts,
                        (uint64_t)(uintptr_t)wa, (uint64_t)(uintptr_t)ti, M, K3, 10, 0
                    };
                    jko_gpu_enqueue(gpu, &k, &kwi, sizeof(kwi), ((M + 63U) / 64U) * 128U, 128U); jko_gpu_flush_sync(gpu, NULL);
                    for (uint32_t b = 0; b < 10; b++) for (uint32_t r = 0; r < M; r++)
                        e_wi = fmax(e_wi, fabs((double)yi[b * M + r] - (double)wa[b] * rf(Wg + (size_t)r * rb, xi + hidx[b] * K3, (int)K3)));

                    jko_gpu_free(gpu, Wg); jko_gpu_free(gpu, Wu);
                }
                double e_gmax = fmax(e_gu, fmax(e_g2, fmax(e_g3, e_g5)));
                double e_dmax = fmax(e_dn, fmax(e_d2, fmax(e_d3, e_d5)));
                printf("  [ORACLE 54] Wave 7 f32_to_f16 + fdot2 GU_f16x : f16=%.2e gu_rel=%.2e [%s]\n",
                       e_f16, e_gmax, (e_f16 < 2e-4 && e_gmax < 2e-3) ? "PASS" : "FAIL");
                printf("  [ORACLE 55] Wave 7 fdot2 Down_f16x + wmma_idx : dn=%.2e widx=%.2e [%s]\n",
                       e_dmax, e_wi, (e_dmax < 1e-3 && e_wi < 5e-2) ? "PASS" : "FAIL");
                if (e_f16 >= 2e-4 || e_gmax >= 2e-3 || e_dmax >= 1e-3 || e_wi >= 5e-2) fails++;
                jko_gpu_free(gpu, xi); jko_gpu_free(gpu, xh); jko_gpu_free(gpu, xq);
                jko_gpu_free(gpu, yi); jko_gpu_free(gpu, mh); jko_gpu_free(gpu, wa);
                jko_gpu_free(gpu, ti); jko_gpu_free(gpu, mp);
            }
            // 56. Wave 7 Q5_K B=4 + Grouped B=4 + Fused Q5_K Shared Expert GU+SwiGLU B=5
            {
                jko_kernel_t k4, kg4, kgu5;
                jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_b4_v2_w32", &k4);
                jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_grp_b4_v2_w32", &kg4);
                jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_gu_swiglu_b5_w32", &kgu5);
                size_t rb = (size_t)(K / 256) * 176;
                uint8_t *Wg = jko_gpu_alloc_uma(gpu, (size_t)M * rb);
                uint8_t *Wu = jko_gpu_alloc_uma(gpu, (size_t)M * rb);
                for (size_t i = 0; i < (size_t)M * rb; i++) { Wg[i] = (uint8_t)(xrng() & 0xFF); Wu[i] = (uint8_t)(xrng() & 0xFF); }
                for (uint32_t r = 0; r < M; r++) for (uint32_t bi = 0; bi < K / 256; bi++) {
                    uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                    memcpy(Wg + (size_t)r * rb + (size_t)bi * 176, &d, 2); memcpy(Wg + (size_t)r * rb + (size_t)bi * 176 + 2, &dm, 2);
                    memcpy(Wu + (size_t)r * rb + (size_t)bi * 176, &d, 2); memcpy(Wu + (size_t)r * rb + (size_t)bi * 176 + 2, &dm, 2);
                }
                ka_b5_t ka4 = { (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)x5, (uint64_t)(uintptr_t)y5, M, K, 4, 1.0f, 0 };
                jko_gpu_enqueue(gpu, &k4, &ka4, sizeof(ka4), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                double e4 = 0.0;
                for (uint32_t b = 0; b < 4; b++) for (uint32_t r = 0; r < M; r++)
                    e4 = fmax(e4, fabs((double)y5[b * M + r] - ref_dot_q5k(Wg + (size_t)r * rb, x5 + b * K, (int)K)));

                struct __attribute__((packed)) { uint64_t Wg, Wu, x, mid; uint32_t M, K, B; float lim; } kgs = {
                    (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)Wu, (uint64_t)(uintptr_t)x5, (uint64_t)(uintptr_t)y5, M, K, 5, 10.0f
                };
                jko_gpu_enqueue(gpu, &kgu5, &kgs, sizeof(kgs), grid, wg); jko_gpu_flush_sync(gpu, NULL);
                double egu = 0.0;
                for (uint32_t b = 0; b < 5; b++) for (uint32_t r = 0; r < M; r++) {
                    double g = ref_dot_q5k(Wg + (size_t)r * rb, x5 + b * K, (int)K);
                    double u = ref_dot_q5k(Wu + (size_t)r * rb, x5 + b * K, (int)K);
                    if (g > 10.0) g = 10.0;
                    if (u > 10.0) u = 10.0;
                    if (u < -10.0) u = -10.0;
                    egu = fmax(egu, fabs((double)y5[b * M + r] - (g / (1.0 + exp(-g))) * u));
                }
                uint32_t G = 2, Mg = 32, Kg = 512;
                size_t grb = (size_t)(Kg / 256) * 176;
                uint8_t *Wgrp = jko_gpu_alloc_uma(gpu, (size_t)G * Mg * grb);
                float *xg4 = jko_gpu_alloc_uma(gpu, (size_t)4 * G * Kg * 4);
                float *yg4 = jko_gpu_alloc_uma(gpu, (size_t)4 * G * Mg * 4);
                for (size_t i = 0; i < (size_t)G * Mg * grb; i++) Wgrp[i] = (uint8_t)(xrng() & 0xFF);
                for (uint32_t r = 0; r < G * Mg; r++) for (uint32_t bi = 0; bi < Kg / 256; bi++) {
                    uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                    memcpy(Wgrp + (size_t)r * grb + (size_t)bi * 176, &d, 2); memcpy(Wgrp + (size_t)r * grb + (size_t)bi * 176 + 2, &dm, 2);
                }
                for (size_t i = 0; i < (size_t)4 * G * Kg; i++) xg4[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;
                struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, Mg, Kg, B; float sc; } kag4 = {
                    (uint64_t)(uintptr_t)Wgrp, (uint64_t)(uintptr_t)xg4, (uint64_t)(uintptr_t)yg4, G, Mg, Kg, 4, 1.0f
                };
                jko_gpu_enqueue(gpu, &kg4, &kag4, sizeof(kag4), ((G * Mg + 3U) / 4U) * 128U, 128U); jko_gpu_flush_sync(gpu, NULL);
                double eg4 = 0.0;
                for (uint32_t b = 0; b < 4; b++) for (uint32_t g = 0; g < G; g++) for (uint32_t r = 0; r < Mg; r++) {
                    double want = ref_dot_q5k(Wgrp + (size_t)(g * Mg + r) * grb, xg4 + ((size_t)b * G + g) * Kg, (int)Kg);
                    eg4 = fmax(eg4, fabs((double)yg4[((size_t)b * G + g) * Mg + r] - want));
                }
                printf("  [ORACLE 56] Wave 7 Q5_K b4/grp_b4/gu_swiglu   : b4=%.2e g4=%.2e gu=%.2e [%s]\n",
                       e4, eg4, egu, (e4 < 1e-3 && eg4 < 1e-3 && egu < 2e-3) ? "PASS" : "FAIL");
                if (e4 >= 1e-3 || eg4 >= 1e-3 || egu >= 2e-3) fails++;
                jko_gpu_free(gpu, Wg); jko_gpu_free(gpu, Wu);
                jko_gpu_free(gpu, Wgrp); jko_gpu_free(gpu, xg4); jko_gpu_free(gpu, yg4);
            }
            // 57. Wave 7 On-GPU DSpark Markov+Conf + Top-2 Argmax
            {
                jko_kernel_t kmk, kt2;
                jko_gpu_get_kernel(gpu, "ds41_dspark_markov_step_w32", &kmk);
                jko_gpu_get_kernel(gpu, "ds41_argmax_top2_w32", &kt2);
                uint32_t Dm = 5120, Nv = 4096;
                uint16_t *w1 = jko_gpu_alloc_uma(gpu, (size_t)Nv * 256 * 2);
                float    *cp = jko_gpu_alloc_uma(gpu, (size_t)(Dm + 256) * 4);
                float    *nb = jko_gpu_alloc_uma(gpu, (size_t)2 * Dm * 4);
                int32_t  *pt = jko_gpu_alloc_uma(gpu, 4 * 4);
                float    *mx = jko_gpu_alloc_uma(gpu, 256 * 4);
                float    *co = jko_gpu_alloc_uma(gpu, 4 * 4);
                for (size_t i = 0; i < (size_t)Nv * 256; i++) w1[i] = f32_to_fp16(((float)(i % 19) - 9.0f) * 0.02f);
                for (uint32_t i = 0; i < Dm + 256; i++) cp[i] = ((float)(i % 37) - 18.0f) * 0.003f;
                for (uint32_t i = 0; i < 2 * Dm; i++) nb[i] = ((float)(i % 53) - 26.0f) * 0.01f;
                pt[0] = 777;
                struct __attribute__((packed)) {
                    uint64_t w1, cp, nb, pt, mx, co; uint32_t D, nv, st, anc, f16; float cb;
                } ka = {
                    (uint64_t)(uintptr_t)w1, (uint64_t)(uintptr_t)cp, (uint64_t)(uintptr_t)nb,
                    (uint64_t)(uintptr_t)pt, (uint64_t)(uintptr_t)mx, (uint64_t)(uintptr_t)co,
                    Dm, Nv, 1U, 123U, 1U, 0.35f
                };
                jko_gpu_enqueue(gpu, &kmk, &ka, sizeof(ka), 256U, 256U); jko_gpu_flush_sync(gpu, NULL);
                double z = 0.35;
                for (uint32_t i = 0; i < Dm; i++) z += (double)cp[i] * (double)nb[Dm + i];
                for (uint32_t i = 0; i < 256; i++) z += (double)cp[Dm + i] * (double)fp16_to_f32(w1[777ULL * 256 + i]);
                double emk = fabs((double)co[1] - 1.0 / (1.0 + exp(-z)));

                float *lg = jko_gpu_alloc_uma(gpu, (size_t)Nv * 4);
                int32_t *oi = jko_gpu_alloc_uma(gpu, 4 * 4);
                float *ov = jko_gpu_alloc_uma(gpu, 4 * 4);
                for (uint32_t i = 0; i < Nv; i++) lg[i] = ((float)(i % 97) - 48.0f) * 0.1f;
                lg[1337] = 9.75f; lg[2048] = 8.25f;
                struct __attribute__((packed)) { uint64_t lg, oi, ov; uint32_t N; } kat = {
                    (uint64_t)(uintptr_t)lg, (uint64_t)(uintptr_t)oi, (uint64_t)(uintptr_t)ov, Nv
                };
                jko_gpu_enqueue(gpu, &kt2, &kat, sizeof(kat), 256U, 256U); jko_gpu_flush_sync(gpu, NULL);
                bool t2_ok = (oi[0] == 1337 && oi[1] == 2048 && fabsf(ov[0] - 9.75f) < 1e-6f && fabsf(ov[1] - 8.25f) < 1e-6f);
                printf("  [ORACLE 57] Wave 7 dspark_markov + argmax_top2: conf=%.2e top2=%d/%d [%s]\n",
                       emk, oi[0], oi[1], (emk < 1e-5 && t2_ok) ? "PASS" : "FAIL");
                if (emk >= 1e-5 || !t2_ok) fails++;
                jko_gpu_free(gpu, w1); jko_gpu_free(gpu, cp); jko_gpu_free(gpu, nb); jko_gpu_free(gpu, pt);
                jko_gpu_free(gpu, mx); jko_gpu_free(gpu, co); jko_gpu_free(gpu, lg); jko_gpu_free(gpu, oi); jko_gpu_free(gpu, ov);
            }
            // 58. Wave 7 SWA Ring Linearizer + Tree MLA Attention
            {
                jko_kernel_t ksl, kmt;
                jko_gpu_get_kernel(gpu, "ds41_swa_ring_linearize_w32", &ksl);
                jko_gpu_get_kernel(gpu, "ds41_mla_tree_w32", &kmt);
                float *ring = jko_gpu_alloc_uma(gpu, 128ULL * 512 * 4);
                float *lin  = jko_gpu_alloc_uma(gpu, 128ULL * 512 * 4);
                for (uint32_t s = 0; s < 128; s++) for (uint32_t d = 0; d < 512; d++) ring[s * 512 + d] = (float)(s * 1000 + d);
                uint32_t pos0 = 137;
                struct __attribute__((packed)) { uint64_t r, l; uint32_t p0; } kas = {
                    (uint64_t)(uintptr_t)ring, (uint64_t)(uintptr_t)lin, pos0
                };
                jko_gpu_enqueue(gpu, &ksl, &kas, sizeof(kas), 128U * 256U, 256U); jko_gpu_flush_sync(gpu, NULL);
                double esl = 0.0;
                for (uint32_t s = 0; s < 128; s++) {
                    uint32_t src_s = (pos0 - 128 + s) & 127U;
                    for (uint32_t d = 0; d < 512; d++) esl = fmax(esl, fabs((double)lin[s * 512 + d] - (double)ring[src_s * 512 + d]));
                }
                uint32_t H = 4, n_raw = 6, n_sel = 2, tmask = 0x19; // tree slots 0, 3, 4!
                float *qt = jko_gpu_alloc_uma(gpu, (size_t)H * 512 * 4);
                float *kr = jko_gpu_alloc_uma(gpu, (size_t)n_raw * 512 * 4);
                float *kt = jko_gpu_alloc_uma(gpu, 5ULL * 512 * 4);
                float *kc = jko_gpu_alloc_uma(gpu, 4ULL * 640 * 4);
                int32_t *tk = jko_gpu_alloc_uma(gpu, 4 * 4);
                float *sk = jko_gpu_alloc_uma(gpu, (size_t)H * 4);
                float *ot = jko_gpu_alloc_uma(gpu, (size_t)H * 512 * 4);
                for (uint32_t i = 0; i < H * 512; i++) qt[i] = ((float)(i % 31) - 15.0f) * 0.03f;
                for (uint32_t i = 0; i < n_raw * 512; i++) kr[i] = ((float)(i % 29) - 14.0f) * 0.03f;
                for (uint32_t i = 0; i < 5 * 512; i++) kt[i] = ((float)(i % 23) - 11.0f) * 0.03f;
                for (uint32_t i = 0; i < 4 * 640; i++) kc[i] = ((float)(i % 19) - 9.0f) * 0.03f;
                tk[0] = 1; tk[1] = 3;
                for (uint32_t h = 0; h < H; h++) sk[h] = -0.5f + 0.25f * (float)h;
                float sc = 1.0f / sqrtf(512.0f);
                struct __attribute__((packed)) {
                    uint64_t q, kr, kt, kc, tk, sk, o; uint32_t nr, tm, ns; float sc;
                } kamt = {
                    (uint64_t)(uintptr_t)qt, (uint64_t)(uintptr_t)kr, (uint64_t)(uintptr_t)kt,
                    (uint64_t)(uintptr_t)kc, (uint64_t)(uintptr_t)tk, (uint64_t)(uintptr_t)sk,
                    (uint64_t)(uintptr_t)ot, n_raw, tmask, n_sel, sc
                };
                jko_gpu_enqueue(gpu, &kmt, &kamt, sizeof(kamt), H * 32U, 32U); jko_gpu_flush_sync(gpu, NULL);
                double emt = 0.0;
                for (uint32_t h = 0; h < H; h++) {
                    double scores[32]; const float *vecs[32]; int nv = 0;
                    for (uint32_t i = 0; i < n_raw; i++) vecs[nv++] = kr + i * 512;
                    for (uint32_t t = 0; t < 5; t++) if (tmask & (1U << t)) vecs[nv++] = kt + t * 512;
                    for (uint32_t i = 0; i < n_sel; i++) vecs[nv++] = kc + (size_t)tk[i] * 640;
                    double mxv = sk[h];
                    for (int v = 0; v < nv; v++) {
                        double dp = 0.0;
                        for (int d = 0; d < 512; d++) dp += (double)qt[h * 512 + d] * (double)vecs[v][d];
                        scores[v] = dp * (double)sc;
                        if (scores[v] > mxv) mxv = scores[v];
                    }
                    double sumw = exp((double)sk[h] - mxv), wv[32];
                    for (int v = 0; v < nv; v++) { wv[v] = exp(scores[v] - mxv); sumw += wv[v]; }
                    for (int d = 0; d < 512; d++) {
                        double acc = 0.0;
                        for (int v = 0; v < nv; v++) acc += (wv[v] / sumw) * (double)vecs[v][d];
                        emt = fmax(emt, fabs((double)ot[h * 512 + d] - acc));
                    }
                }
                printf("  [ORACLE 58] Wave 7 swa_linearize + mla_tree   : lin=%.2e tree=%.2e [%s]\n",
                       esl, emt, (esl == 0.0 && emt < 1e-5) ? "PASS" : "FAIL");
                if (esl != 0.0 || emt >= 1e-5) fails++;
                jko_gpu_free(gpu, ring); jko_gpu_free(gpu, lin); jko_gpu_free(gpu, qt); jko_gpu_free(gpu, kr);
                jko_gpu_free(gpu, kt); jko_gpu_free(gpu, kc); jko_gpu_free(gpu, tk); jko_gpu_free(gpu, sk); jko_gpu_free(gpu, ot);
            }
            // 59. Wave 8: 2D Tiled WMMA32 (Q5_K, Q5_K Grp, Q8_0, BF16) at B=70 (>32, non-multiple!)
            {
                jko_kernel_t k_q5t, k_q5gt, k_q8t, k_bft;
                jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_wmma32_tiled_w32",     &k_q5t);
                jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_grp_wmma32_tiled_w32", &k_q5gt);
                jko_gpu_get_kernel(gpu, "ds41_gemm_q8_0_wmma32_tiled_w32",    &k_q8t);
                jko_gpu_get_kernel(gpu, "ds41_gemm_bf16_wmma32_tiled_w32",    &k_bft);
                uint32_t B70 = 70, Mt = 80, Kt = 512;
                uint32_t nbt = (B70 + 31U) / 32U;
                float *xt = jko_gpu_alloc_uma(gpu, (size_t)B70 * Kt * 4);
                float *yt = jko_gpu_alloc_uma(gpu, (size_t)B70 * Mt * 4);
                for (size_t i = 0; i < (size_t)B70 * Kt; i++) xt[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;

                // 59a. Q5_K tiled
                size_t rb5 = (size_t)(Kt / 256) * 176;
                uint8_t *W5t = jko_gpu_alloc_uma(gpu, (size_t)Mt * rb5);
                for (size_t i = 0; i < (size_t)Mt * rb5; i++) W5t[i] = (uint8_t)(xrng() & 0xFF);
                for (uint32_t r = 0; r < Mt; r++) for (uint32_t bi = 0; bi < Kt / 256; bi++) {
                    uint8_t *blk = W5t + (size_t)r * rb5 + (size_t)bi * 176;
                    uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                    memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
                }
                struct __attribute__((packed)) { uint64_t W, x, y; uint32_t M, K, B; float sc; uint32_t af; } ka5 = {
                    (uint64_t)(uintptr_t)W5t, (uint64_t)(uintptr_t)xt, (uint64_t)(uintptr_t)yt, Mt, Kt, B70, 1.0f, 0U
                };
                jko_gpu_enqueue(gpu, &k_q5t, &ka5, sizeof(ka5), ((Mt + 63U) / 64U) * nbt * 128U, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                double e5 = 0.0, r5 = 1e-6;
                for (uint32_t b = 0; b < B70; b++) for (uint32_t r = 0; r < Mt; r++) {
                    double ref = ref_dot_q5k(W5t + (size_t)r * rb5, xt + (size_t)b * Kt, (int)Kt);
                    e5 = fmax(e5, fabs((double)yt[(size_t)b * Mt + r] - ref));
                    r5 = fmax(r5, fabs(ref));
                }
                e5 /= r5;

                // 59b. Q5_K Grouped tiled
                uint32_t G = 4, Mg = 16, Kg = 256;
                size_t rbg = (size_t)(Kg / 256) * 176;
                uint8_t *Wg = jko_gpu_alloc_uma(gpu, (size_t)G * Mg * rbg);
                float *xg = jko_gpu_alloc_uma(gpu, (size_t)B70 * G * Kg * 4);
                float *yg = jko_gpu_alloc_uma(gpu, (size_t)B70 * G * Mg * 4);
                for (size_t i = 0; i < (size_t)G * Mg * rbg; i++) Wg[i] = (uint8_t)(xrng() & 0xFF);
                for (uint32_t r = 0; r < G * Mg; r++) {
                    uint8_t *blk = Wg + (size_t)r * rbg;
                    uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                    memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
                }
                for (size_t i = 0; i < (size_t)B70 * G * Kg; i++) xg[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;
                struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, Mg, Kg, B; float sc; } kag = {
                    (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)xg, (uint64_t)(uintptr_t)yg, G, Mg, Kg, B70, 1.0f
                };
                jko_gpu_enqueue(gpu, &k_q5gt, &kag, sizeof(kag), ((G * Mg + 63U) / 64U) * nbt * 128U, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                double eg = 0.0, rg = 1e-6;
                for (uint32_t b = 0; b < B70; b++) for (uint32_t g = 0; g < G; g++) for (uint32_t r = 0; r < Mg; r++) {
                    double ref = ref_dot_q5k(Wg + (size_t)(g * Mg + r) * rbg, xg + (size_t)b * G * Kg + (size_t)g * Kg, (int)Kg);
                    eg = fmax(eg, fabs((double)yg[(size_t)b * G * Mg + g * Mg + r] - ref));
                    rg = fmax(rg, fabs(ref));
                }
                eg /= rg;

                // 59c. Q8_0 tiled
                size_t rb8 = (size_t)(Kt / 32) * 34;
                uint8_t *W8t = jko_gpu_alloc_uma(gpu, (size_t)Mt * rb8);
                for (uint32_t r = 0; r < Mt; r++) for (uint32_t bi = 0; bi < Kt / 32; bi++) {
                    uint8_t *blk = W8t + (size_t)r * rb8 + (size_t)bi * 34;
                    uint16_t d = f32_to_fp16(0.01f);
                    memcpy(blk, &d, 2);
                    for (int j = 0; j < 32; j++) blk[2 + j] = (uint8_t)((int8_t)((xrng() % 201) - 100));
                }
                ka5.W = (uint64_t)(uintptr_t)W8t;
                jko_gpu_enqueue(gpu, &k_q8t, &ka5, sizeof(ka5), ((Mt + 63U) / 64U) * nbt * 128U, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                double e8 = 0.0, r8 = 1e-6;
                for (uint32_t b = 0; b < B70; b++) for (uint32_t r = 0; r < Mt; r++) {
                    double acc = 0.0;
                    const uint8_t *rp = W8t + (size_t)r * rb8;
                    const float *xb = xt + (size_t)b * Kt;
                    for (uint32_t bi = 0; bi < Kt / 32; bi++) {
                        uint16_t d16; memcpy(&d16, rp + (size_t)bi * 34, 2);
                        double d = fp16_to_f32(d16);
                        const int8_t *qs = (const int8_t *)(rp + (size_t)bi * 34 + 2);
                        for (int j = 0; j < 32; j++) acc += d * (double)qs[j] * (double)xb[bi * 32 + j];
                    }
                    e8 = fmax(e8, fabs((double)yt[(size_t)b * Mt + r] - acc));
                    r8 = fmax(r8, fabs(acc));
                }
                e8 /= r8;

                // 59d. BF16 tiled
                uint16_t *Wbf = jko_gpu_alloc_uma(gpu, (size_t)Mt * Kt * 2);
                for (size_t i = 0; i < (size_t)Mt * Kt; i++) {
                    float f = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;
                    uint32_t u; memcpy(&u, &f, 4);
                    Wbf[i] = (uint16_t)(u >> 16);
                }
                ka5.W = (uint64_t)(uintptr_t)Wbf;
                jko_gpu_enqueue(gpu, &k_bft, &ka5, sizeof(ka5), ((Mt + 63U) / 64U) * nbt * 128U, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                double ebf = 0.0, rbf = 1e-6;
                for (uint32_t b = 0; b < B70; b++) for (uint32_t r = 0; r < Mt; r++) {
                    double acc = 0.0;
                    const uint16_t *rp = Wbf + (size_t)r * Kt;
                    const float *xb = xt + (size_t)b * Kt;
                    for (uint32_t k = 0; k < Kt; k++) {
                        uint32_t u = (uint32_t)rp[k] << 16; float wf; memcpy(&wf, &u, 4);
                        acc += (double)wf * (double)xb[k];
                    }
                    ebf = fmax(ebf, fabs((double)yt[(size_t)b * Mt + r] - acc));
                    rbf = fmax(rbf, fabs(acc));
                }
                ebf /= rbf;

                bool ok59 = (e5 < 2e-3 && eg < 2e-3 && e8 < 2e-3 && ebf < 2e-3);
                printf("  [ORACLE 59] Wave 8 WMMA32 tiled rel (B=70)    : q5=%.2e grp=%.2e q8=%.2e bf16=%.2e [%s]\n",
                       e5, eg, e8, ebf, ok59 ? "PASS" : "FAIL");
                if (!ok59) fails++;
                jko_gpu_free(gpu, xt); jko_gpu_free(gpu, yt); jko_gpu_free(gpu, W5t);
                jko_gpu_free(gpu, Wg); jko_gpu_free(gpu, xg); jko_gpu_free(gpu, yg);
                jko_gpu_free(gpu, W8t); jko_gpu_free(gpu, Wbf);
            }
            // 60. Wave 8: ds41_engram_apply_w32
            {
                jko_kernel_t ke; jko_gpu_get_kernel(gpu, "ds41_engram_apply_w32", &ke);
                uint32_t Be = 8, De = 512;
                float eps = 1e-6f;
                float *inp = jko_gpu_alloc_uma(gpu, (size_t)Be * 4 * De * 4);
                float *ref = malloc((size_t)Be * 4 * De * 4);
                float *ekv = jko_gpu_alloc_uma(gpu, (size_t)Be * 5 * De * 4);
                float *eg  = jko_gpu_alloc_uma(gpu, (size_t)4 * De * 4);
                for (size_t i = 0; i < (size_t)Be * 4 * De; i++) inp[i] = ref[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.002f;
                for (size_t i = 0; i < (size_t)Be * 5 * De; i++) ekv[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.002f;
                for (size_t i = 0; i < (size_t)4 * De; i++)      eg[i]  = ((float)(xrng() % 2001) - 1000.0f) * 0.005f;
                struct __attribute__((packed)) { uint64_t inp, ekv, eg; uint32_t D; float eps; } kae = {
                    (uint64_t)(uintptr_t)inp, (uint64_t)(uintptr_t)ekv, (uint64_t)(uintptr_t)eg, De, eps
                };
                jko_gpu_enqueue(gpu, &ke, &kae, sizeof(kae), Be * 4U * 32U, 32U);
                jko_gpu_flush_sync(gpu, NULL);
                double err = 0.0;
                double inv_sq = 1.0 / sqrt((double)De);
                for (uint32_t b = 0; b < Be; b++) {
                    const float *ek = ekv + (size_t)b * 5 * De;
                    const float *val = ek + 4 * De;
                    for (uint32_t s = 0; s < 4; s++) {
                        float *xs = ref + (size_t)b * 4 * De + (size_t)s * De;
                        const float *ks = ek + (size_t)s * De;
                        const float *gp = eg + (size_t)s * De;
                        double sx = 0, sk = 0, dot = 0;
                        for (uint32_t i = 0; i < De; i++) { sx += (double)xs[i]*xs[i]; sk += (double)ks[i]*ks[i]; }
                        double ix = 1.0 / sqrt(sx / (double)De + eps), ik = 1.0 / sqrt(sk / (double)De + eps);
                        for (uint32_t i = 0; i < De; i++) dot += (xs[i]*ix) * (ks[i]*ik) * gp[i];
                        double df = dot * inv_sq;
                        double mag = sqrt(fmax(fabs(df), 1e-6));
                        double g = 1.0 / (1.0 + exp(-(df < 0.0 ? -mag : mag)));
                        for (uint32_t i = 0; i < De; i++) {
                            double want = (double)xs[i] + g * (double)val[i];
                            err = fmax(err, fabs((double)inp[(size_t)b * 4 * De + (size_t)s * De + i] - want));
                        }
                    }
                }
                printf("  [ORACLE 60] Wave 8 ds41_engram_apply (B=8)    : max_abs_err=%.2e  [%s]\n", err, err < 1e-5 ? "PASS" : "FAIL");
                if (err >= 1e-5) fails++;
                free(ref); jko_gpu_free(gpu, inp); jko_gpu_free(gpu, ekv); jko_gpu_free(gpu, eg);
            }
            // 61. Wave 8: ds41_comp_kv_blend_batch + ds41_comp_kv_pack_rope
            {
                jko_kernel_t kbl, kpk;
                jko_gpu_get_kernel(gpu, "ds41_comp_kv_blend_batch_w32", &kbl);
                jko_gpu_get_kernel(gpu, "ds41_comp_kv_pack_rope_w32",   &kpk);
                uint32_t B_cb = 7, Dh = 512, Idi = 128, hp = 1, np = (hp + B_cb) / 2; // 4 pairs (pair 0 uses pend!)
                float *pk = jko_gpu_alloc_uma(gpu, Dh * 4), *ps = jko_gpu_alloc_uma(gpu, Dh * 4);
                float *ck = jko_gpu_alloc_uma(gpu, (size_t)B_cb * Dh * 4), *cs = jko_gpu_alloc_uma(gpu, (size_t)B_cb * Dh * 4);
                float *bo = jko_gpu_alloc_uma(gpu, (size_t)np * Dh * 4);
                float *ik = jko_gpu_alloc_uma(gpu, (size_t)np * Idi * 4);
                float *kc = jko_gpu_alloc_uma(gpu, (size_t)(np + 4) * 640 * 4);
                for (uint32_t i = 0; i < Dh; i++) { pk[i] = ((float)(xrng()%2001)-1000.f)*0.002f; ps[i] = ((float)(xrng()%2001)-1000.f)*0.005f; }
                for (size_t i = 0; i < (size_t)B_cb * Dh; i++) { ck[i] = ((float)(xrng()%2001)-1000.f)*0.002f; cs[i] = ((float)(xrng()%2001)-1000.f)*0.005f; }
                for (size_t i = 0; i < (size_t)np * Idi; i++) ik[i] = ((float)(xrng()%2001)-1000.f)*0.002f;
                struct __attribute__((packed)) { uint64_t pk, ps, ck, cs, o; uint32_t hp, dh; } kab = {
                    (uint64_t)(uintptr_t)pk, (uint64_t)(uintptr_t)ps, (uint64_t)(uintptr_t)ck, (uint64_t)(uintptr_t)cs,
                    (uint64_t)(uintptr_t)bo, hp, Dh
                };
                jko_gpu_enqueue(gpu, &kbl, &kab, sizeof(kab), np * 256U, 256U);
                uint32_t base_l = 3, epos0 = 10, rat = 2;
                float fb = 160000.0f, yf = 16.0f, yl = 12.0f, yh = 28.0f, ym = 1.277f;
                struct __attribute__((packed)) {
                    uint64_t kv, ik, kc; uint32_t bl, ep0, rat; float fb; uint32_t uy; float yf, yl, yh, ym;
                } kap = {
                    (uint64_t)(uintptr_t)bo, (uint64_t)(uintptr_t)ik, (uint64_t)(uintptr_t)kc,
                    base_l, epos0, rat, fb, 1U, yf, yl, yh, ym
                };
                jko_gpu_enqueue_ex(gpu, &kpk, &kap, sizeof(kap), np * 2U * 32U, 32U, true);
                jko_gpu_flush_sync(gpu, NULL);
                double eb = 0.0, ep = 0.0;
                for (uint32_t p = 0; p < np; p++) {
                    const float *a = (p == 0 && hp) ? pk : (ck + (size_t)(2*p - hp) * Dh);
                    const float *sa = (p == 0 && hp) ? ps : (cs + (size_t)(2*p - hp) * Dh);
                    const float *b = (p == 0 && hp) ? ck : (ck + (size_t)(2*p - hp + 1) * Dh);
                    const float *sb = (p == 0 && hp) ? cs : (cs + (size_t)(2*p - hp + 1) * Dh);
                    double blend_ref[512];
                    for (uint32_t i = 0; i < Dh; i++) {
                        double mx = fmax(sa[i], sb[i]);
                        double ea = exp(sa[i] - mx), eb2 = exp(sb[i] - mx);
                        double wa = ea / (ea + eb2);
                        blend_ref[i] = wa * a[i] + (1.0 - wa) * b[i];
                        eb = fmax(eb, fabs((double)bo[(size_t)p * Dh + i] - blend_ref[i]));
                    }
                    const float *dst = kc + (size_t)(base_l + p) * 640;
                    for (uint32_t i = 0; i < 448; i++) ep = fmax(ep, fabs((double)dst[i] - blend_ref[i]));
                    for (uint32_t i = 0; i < 64; i++)  ep = fmax(ep, fabs((double)dst[512 + i] - (double)ik[(size_t)p * Idi + i]));
                    double pos = (double)(epos0 + p * rat);
                    for (uint32_t pair = 0; pair < 32; pair++) {
                        double f0 = pow((double)fb, -(double)(2 * pair) / 64.0);
                        double ramp = fmin(fmax(((double)pair - yl) / fmax(yh - yl, 1e-3), 0.0), 1.0);
                        double fr = f0 * (1.0 - ramp) + (f0 / yf) * ramp;
                        double cv = cos(pos * fr) * ym, sv = sin(pos * fr) * ym;
                        double x0 = blend_ref[448 + 2*pair], x1 = blend_ref[448 + 2*pair + 1];
                        ep = fmax(ep, fabs((double)dst[448 + 2*pair]     - (x0*cv - x1*sv)));
                        ep = fmax(ep, fabs((double)dst[448 + 2*pair + 1] - (x0*sv + x1*cv)));
                        double z0 = ik[(size_t)p * Idi + 64 + 2*pair], z1 = ik[(size_t)p * Idi + 64 + 2*pair + 1];
                        ep = fmax(ep, fabs((double)dst[512 + 64 + 2*pair]     - (z0*cv - z1*sv)));
                        ep = fmax(ep, fabs((double)dst[512 + 64 + 2*pair + 1] - (z0*sv + z1*cv)));
                    }
                }
                printf("  [ORACLE 61] Wave 8 comp_blend + pack_rope     : blend=%.2e pack=%.2e [%s]\n",
                       eb, ep, (eb < 1e-5 && ep < 1e-5) ? "PASS" : "FAIL");
                if (eb >= 1e-5 || ep >= 1e-5) fails++;
                jko_gpu_free(gpu, pk); jko_gpu_free(gpu, ps); jko_gpu_free(gpu, ck); jko_gpu_free(gpu, cs);
                jko_gpu_free(gpu, bo); jko_gpu_free(gpu, ik); jko_gpu_free(gpu, kc);
            }
            // 62. Wave 8: ds41_mla_prefill_w32 (direct comp + topk comp + SWA-128 window slide) + ds41_indexer_score_batch + ds41_scatter_add_idx
            {
                jko_kernel_t kmp, kib, ksc;
                jko_gpu_get_kernel(gpu, "ds41_mla_prefill_w32",         &kmp);
                jko_gpu_get_kernel(gpu, "ds41_indexer_score_batch_w32", &kib);
                jko_gpu_get_kernel(gpu, "ds41_scatter_add_idx_w32",     &ksc);
                uint32_t Bm = 6, Hm = 8, nprev = 125; // slides across 128 boundary (126..131)!
                uint32_t base_nc = 5, hp = 1, rat = 2, tk_k = 4; // n_comp(b) = 6,6,7,7,8,8 > tk_k=4 -> tests topk path!
                uint32_t max_nc = base_nc + (hp + Bm) / rat;
                float *qm = jko_gpu_alloc_uma(gpu, (size_t)Bm * Hm * 512 * 4);
                float *sw = jko_gpu_alloc_uma(gpu, (size_t)(nprev + Bm) * 512 * 4);
                float *kc = jko_gpu_alloc_uma(gpu, (size_t)max_nc * 640 * 4);
                int32_t *tka = jko_gpu_alloc_uma(gpu, (size_t)Bm * tk_k * 4);
                float *sk = jko_gpu_alloc_uma(gpu, (size_t)Hm * 4);
                float *om = jko_gpu_alloc_uma(gpu, (size_t)Bm * Hm * 512 * 4);
                for (size_t i = 0; i < (size_t)Bm * Hm * 512; i++) qm[i] = ((float)(xrng()%2001)-1000.f)*0.002f;
                for (size_t i = 0; i < (size_t)(nprev + Bm) * 512; i++) sw[i] = ((float)(xrng()%2001)-1000.f)*0.002f;
                for (size_t i = 0; i < (size_t)max_nc * 640; i++) kc[i] = ((float)(xrng()%2001)-1000.f)*0.002f;
                for (uint32_t h = 0; h < Hm; h++) sk[h] = -0.3f + 0.1f * (float)h;
                for (uint32_t b = 0; b < Bm; b++) for (uint32_t j = 0; j < tk_k; j++) tka[b * tk_k + j] = (int32_t)(j * 1);
                float kqs = 1.0f / sqrtf(512.0f);
                struct __attribute__((packed)) {
                    uint64_t q, sw, kc, tk, sk, o;
                    uint32_t lh, np, uc, bnc, hp, rat, tkk; float kqs;
                } kamp = {
                    (uint64_t)(uintptr_t)qm, (uint64_t)(uintptr_t)sw, (uint64_t)(uintptr_t)kc,
                    (uint64_t)(uintptr_t)tka, (uint64_t)(uintptr_t)sk, (uint64_t)(uintptr_t)om,
                    Hm, nprev, 1U, base_nc, hp, rat, tk_k, kqs
                };
                jko_gpu_enqueue(gpu, &kmp, &kamp, sizeof(kamp), Bm * Hm * 32U, 32U);
                jko_gpu_flush_sync(gpu, NULL);
                double emp = 0.0;
                for (uint32_t b = 0; b < Bm; b++) {
                    uint32_t tpos = nprev + b + 1;
                    uint32_t nr = tpos > 128 ? 128 : tpos;
                    uint32_t rs = tpos > 128 ? (tpos - 128) : 0;
                    for (uint32_t h = 0; h < Hm; h++) {
                        const float *qh = qm + ((size_t)b * Hm + h) * 512;
                        double scores[200], mx = sk[h];
                        for (uint32_t t = 0; t < nr + tk_k; t++) {
                            const float *kp = (t < nr) ? (sw + (size_t)(rs + t) * 512) : (kc + (size_t)tka[b * tk_k + (t - nr)] * 640);
                            double dot = 0.0;
                            for (int d = 0; d < 512; d++) dot += (double)qh[d] * (double)kp[d];
                            scores[t] = dot * (double)kqs;
                            if (scores[t] > mx) mx = scores[t];
                        }
                        double den = exp((double)sk[h] - mx);
                        for (uint32_t t = 0; t < nr + tk_k; t++) den += exp(scores[t] - mx);
                        for (int d = 0; d < 512; d++) {
                            double acc = 0.0;
                            for (uint32_t t = 0; t < nr + tk_k; t++) {
                                const float *kp = (t < nr) ? (sw + (size_t)(rs + t) * 512) : (kc + (size_t)tka[b * tk_k + (t - nr)] * 640);
                                acc += (exp(scores[t] - mx) / den) * (double)kp[d];
                            }
                            emp = fmax(emp, fabs((double)om[((size_t)b * Hm + h) * 512 + d] - acc));
                        }
                    }
                }
                // Indexer batch oracle
                float *iqb = jko_gpu_alloc_uma(gpu, (size_t)Bm * 32 * 128 * 4);
                float *iwb = jko_gpu_alloc_uma(gpu, (size_t)Bm * 32 * 4);
                float *scb = jko_gpu_alloc_uma(gpu, (size_t)Bm * max_nc * 4);
                for (size_t i = 0; i < (size_t)Bm * 32 * 128; i++) iqb[i] = ((float)(xrng()%2001)-1000.f)*0.01f;
                for (size_t i = 0; i < (size_t)Bm * 32; i++)       iwb[i] = ((float)(xrng()%2001)-1000.f)*0.01f;
                struct __attribute__((packed)) { uint64_t iq, kc, iw, sc; uint32_t mn, bnc, hp, rat; } kaib = {
                    (uint64_t)(uintptr_t)iqb, (uint64_t)(uintptr_t)kc, (uint64_t)(uintptr_t)iwb, (uint64_t)(uintptr_t)scb,
                    max_nc, base_nc, hp, rat
                };
                jko_gpu_enqueue(gpu, &kib, &kaib, sizeof(kaib), Bm * max_nc * 32U, 32U);
                jko_gpu_flush_sync(gpu, NULL);
                double eib = 0.0;
                for (uint32_t b = 0; b < Bm; b++) {
                    uint32_t ncb = base_nc + (hp + b + 1) / rat;
                    for (uint32_t c = 0; c < max_nc; c++) {
                        if (c >= ncb) {
                            if (scb[b * max_nc + c] > -1e20f) eib = 1.0;
                        } else {
                            double stot = 0.0;
                            const float *ikp = kc + (size_t)c * 640 + 512;
                            for (int h = 0; h < 32; h++) {
                                double d = 0.0;
                                const float *qp = iqb + ((size_t)b * 32 + h) * 128;
                                for (int j = 0; j < 128; j++) d += (double)qp[j] * (double)ikp[j];
                                if (d > 0.0) stot += d * (double)iwb[b * 32 + h];
                            }
                            eib = fmax(eib, fabs((double)scb[b * max_nc + c] - stot) / fmax(fabs(stot), 1.0));
                        }
                    }
                }
                // Scatter-add idx oracle
                uint32_t Ds = 512, ks_n = 7;
                float *ssrc = jko_gpu_alloc_uma(gpu, (size_t)ks_n * Ds * 4);
                float *sdst = jko_gpu_alloc_uma(gpu, (size_t)20 * Ds * 4);
                uint32_t *sidx = jko_gpu_alloc_uma(gpu, ks_n * 4);
                uint32_t idx_vals[7] = { 19, 2, 11, 0, 15, 7, 13 };
                for (uint32_t j = 0; j < ks_n; j++) sidx[j] = idx_vals[j];
                for (size_t i = 0; i < (size_t)ks_n * Ds; i++) ssrc[i] = ((float)(xrng()%2001)-1000.f)*0.01f;
                for (size_t i = 0; i < (size_t)20 * Ds; i++) sdst[i] = 1.25f;
                struct __attribute__((packed)) { uint64_t s, d, ti; uint32_t D, k; } kasc = {
                    (uint64_t)(uintptr_t)ssrc, (uint64_t)(uintptr_t)sdst, (uint64_t)(uintptr_t)sidx, Ds, ks_n
                };
                uint32_t wpr_s = ((Ds / 4U) + 255U) / 256U;
                jko_gpu_enqueue(gpu, &ksc, &kasc, sizeof(kasc), ks_n * wpr_s * 256U, 256U);
                jko_gpu_flush_sync(gpu, NULL);
                double esc = 0.0;
                for (uint32_t j = 0; j < ks_n; j++) for (uint32_t i = 0; i < Ds; i++)
                    esc = fmax(esc, fabs((double)sdst[idx_vals[j] * Ds + i] - (1.25 + (double)ssrc[j * Ds + i])));
                printf("  [ORACLE 62] Wave 8 mla_pf + idx_b + scatter   : mla=%.2e idx=%.2e sc=%.2e [%s]\n",
                       emp, eib, esc, (emp < 1e-5 && eib < 1e-4 && esc < 1e-5) ? "PASS" : "FAIL");
                if (emp >= 1e-5 || eib >= 1e-4 || esc >= 1e-5) fails++;
                jko_gpu_free(gpu, qm); jko_gpu_free(gpu, sw); jko_gpu_free(gpu, kc); jko_gpu_free(gpu, tka);
                jko_gpu_free(gpu, sk); jko_gpu_free(gpu, om); jko_gpu_free(gpu, iqb); jko_gpu_free(gpu, iwb);
                jko_gpu_free(gpu, scb); jko_gpu_free(gpu, ssrc); jko_gpu_free(gpu, sdst); jko_gpu_free(gpu, sidx);
            }
            // 63. Wave 8B: Q5_K WMMA64 tiled + Grouped WMMA64 tiled (B=140) + Concurrent Atomic Scatter IQ1_M/IQ2_XXS/IQ2_XS!
            {
                jko_kernel_t k_q5_64, k_q5g_64, k_sc1, k_sc2, k_sc2x;
                jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_wmma64_tiled_w32",     &k_q5_64);
                jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_grp_wmma64_tiled_w32", &k_q5g_64);
                jko_gpu_get_kernel(gpu, "ds41_gemm_iq1m_wmma16_scatter_w32",  &k_sc1);
                jko_gpu_get_kernel(gpu, "ds41_gemm_iq2xxs_wmma16_scatter_w32",&k_sc2);
                jko_gpu_get_kernel(gpu, "ds41_gemm_iq2xs_wmma16_scatter_w32", &k_sc2x);

                uint32_t B140 = 140, M6 = 80, K6 = 512, nbt64 = (B140 + 63U) / 64U;
                size_t rb5 = (size_t)(K6 / 256) * 176;
                uint8_t *W6 = jko_gpu_alloc_uma(gpu, (size_t)M6 * rb5);
                float *x6 = jko_gpu_alloc_uma(gpu, (size_t)B140 * K6 * 4);
                float *y6 = jko_gpu_alloc_uma(gpu, (size_t)B140 * M6 * 4);
                for (size_t i = 0; i < (size_t)M6 * rb5; i++) W6[i] = (uint8_t)(xrng() & 0xFF);
                for (uint32_t r = 0; r < M6; r++) for (uint32_t bi = 0; bi < K6 / 256; bi++) {
                    uint8_t *blk = W6 + (size_t)r * rb5 + (size_t)bi * 176;
                    uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                    memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
                }
                for (size_t i = 0; i < (size_t)B140 * K6; i++) x6[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;
                struct __attribute__((packed)) { uint64_t W, x, y; uint32_t M, K, B; float sc; uint32_t af; } ka64 = {
                    (uint64_t)(uintptr_t)W6, (uint64_t)(uintptr_t)x6, (uint64_t)(uintptr_t)y6, M6, K6, B140, 1.0f, 0U
                };
                jko_gpu_enqueue(gpu, &k_q5_64, &ka64, sizeof(ka64), ((M6 + 63U) / 64U) * nbt64 * 128U, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                double e64 = 0.0, r64 = 1e-6;
                for (uint32_t b = 0; b < B140; b++) for (uint32_t r = 0; r < M6; r++) {
                    double ref = ref_dot_q5k(W6 + (size_t)r * rb5, x6 + (size_t)b * K6, (int)K6);
                    e64 = fmax(e64, fabs((double)y6[(size_t)b * M6 + r] - ref));
                    r64 = fmax(r64, fabs(ref));
                }
                e64 /= r64;

                // Grouped WMMA64
                uint32_t G = 4, Mg = 16, Kg = 256;
                size_t rbg = (size_t)(Kg / 256) * 176;
                uint8_t *Wg = jko_gpu_alloc_uma(gpu, (size_t)G * Mg * rbg);
                float *xg = jko_gpu_alloc_uma(gpu, (size_t)B140 * G * Kg * 4);
                float *yg = jko_gpu_alloc_uma(gpu, (size_t)B140 * G * Mg * 4);
                for (size_t i = 0; i < (size_t)G * Mg * rbg; i++) Wg[i] = (uint8_t)(xrng() & 0xFF);
                for (uint32_t r = 0; r < G * Mg; r++) {
                    uint8_t *blk = Wg + (size_t)r * rbg;
                    uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                    memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
                }
                for (size_t i = 0; i < (size_t)B140 * G * Kg; i++) xg[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.001f;
                struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, Mg, Kg, B; float sc; } kag64 = {
                    (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)xg, (uint64_t)(uintptr_t)yg, G, Mg, Kg, B140, 1.0f
                };
                jko_gpu_enqueue(gpu, &k_q5g_64, &kag64, sizeof(kag64), ((G * Mg + 63U) / 64U) * nbt64 * 128U, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                double eg64 = 0.0, rg64 = 1e-6;
                for (uint32_t b = 0; b < B140; b++) for (uint32_t g = 0; g < G; g++) for (uint32_t r = 0; r < Mg; r++) {
                    double ref = ref_dot_q5k(Wg + (size_t)(g * Mg + r) * rbg, xg + (size_t)b * G * Kg + (size_t)g * Kg, (int)Kg);
                    eg64 = fmax(eg64, fabs((double)yg[(size_t)b * G * Mg + g * Mg + r] - ref));
                    rg64 = fmax(rg64, fabs(ref));
                }
                eg64 /= rg64;

                // Concurrent Atomic Scatter IQ2_XXS + IQ1_M + IQ2_XS into coarse-grained buffer (barrier=false!)
                uint32_t Ms = 64, Ks = 256, Bs = 6;
                uint8_t *Wi1 = jko_gpu_alloc_uma(gpu, (size_t)Ms * 56);
                uint8_t *Wi2 = jko_gpu_alloc_uma(gpu, (size_t)Ms * 66);
                uint8_t *Wix = jko_gpu_alloc_uma(gpu, (size_t)Ms * 74);
                for (size_t i = 0; i < (size_t)Ms * 56; i++) Wi1[i] = (uint8_t)(xrng() & 0xFF);
                for (size_t i = 0; i < (size_t)Ms * 66; i++) Wi2[i] = (uint8_t)(xrng() & 0xFF);
                for (size_t i = 0; i < (size_t)Ms * 74; i++) Wix[i] = (uint8_t)(xrng() & 0xFF);
                for (uint32_t r = 0; r < Ms; r++) {
                    uint16_t d = f32_to_fp16(0.02f);
                    uint16_t d1 = f32_to_fp16(0.02f); uint16_t s0 = (d1 & 0xF) << 12, s1 = ((d1 >> 4) & 0xF) << 12, s2 = ((d1 >> 8) & 0xF) << 12, s3 = (d1 >> 12) << 12; memcpy(Wi1 + (size_t)r * 56 + 48, &s0, 2); memcpy(Wi1 + (size_t)r * 56 + 50, &s1, 2); memcpy(Wi1 + (size_t)r * 56 + 52, &s2, 2); memcpy(Wi1 + (size_t)r * 56 + 54, &s3, 2);
                    memcpy(Wi2 + (size_t)r * 66, &d, 2);
                    memcpy(Wix + (size_t)r * 74, &d, 2);
                }
                float *xs = jko_gpu_alloc_uma(gpu, (size_t)Bs * Ks * 4);
                for (size_t i = 0; i < (size_t)Bs * Ks; i++) xs[i] = ((float)(xrng() % 2001) - 1000.0f) * 0.002f;
                float *y_co = braid_hsa_alloc_tier1_coarse((size_t)16 * Ms * 4);
                float *y_ref = calloc((size_t)16 * Ms, sizeof(float));
                for (size_t i = 0; i < (size_t)16 * Ms; i++) { y_co[i] = 0.5f; y_ref[i] = 0.5f; }
                uint32_t *tidx = jko_gpu_alloc_uma(gpu, Bs * 4);
                float *wa = jko_gpu_alloc_uma(gpu, Bs * 4);
                uint32_t iv[6] = { 14, 3, 9, 1, 11, 5 };
                float    wv[6] = { 0.4f, 0.7f, 0.25f, 0.9f, 0.5f, 0.6f };
                for (uint32_t j = 0; j < Bs; j++) { tidx[j] = iv[j]; wa[j] = wv[j]; }
                // Compare against non-scatter k_iq_wmma16!
                jko_kernel_t k_ref1, k_ref2, k_refx;
                jko_gpu_get_kernel(gpu, "ds41_gemm_iq1m_wmma16_w32",   &k_ref1);
                jko_gpu_get_kernel(gpu, "ds41_gemm_iq2xxs_wmma16_w32", &k_ref2);
                jko_gpu_get_kernel(gpu, "ds41_gemm_iq2xs_wmma16_w32",  &k_refx);
                float *yr = jko_gpu_alloc_uma(gpu, (size_t)Bs * Ms * 4);
                struct __attribute__((packed)) { uint64_t W, x, y, l, wa; uint32_t M, K, B, af; } kr1 = {
                    (uint64_t)(uintptr_t)Wi1, (uint64_t)(uintptr_t)xs, (uint64_t)(uintptr_t)yr, (uint64_t)(uintptr_t)d_luts,
                    (uint64_t)(uintptr_t)wa, Ms, Ks, Bs, 0U
                };
                jko_gpu_enqueue(gpu, &k_ref1, &kr1, sizeof(kr1), 128U, 128U); jko_gpu_flush_sync(gpu, NULL);
                for (uint32_t j = 0; j < Bs; j++) for (uint32_t r = 0; r < Ms; r++) y_ref[iv[j] * Ms + r] += yr[j * Ms + r];
                kr1.W = (uint64_t)(uintptr_t)Wi2;
                jko_gpu_enqueue(gpu, &k_ref2, &kr1, sizeof(kr1), 128U, 128U); jko_gpu_flush_sync(gpu, NULL);
                for (uint32_t j = 0; j < Bs; j++) for (uint32_t r = 0; r < Ms; r++) y_ref[iv[j] * Ms + r] += yr[j * Ms + r];
                kr1.W = (uint64_t)(uintptr_t)Wix;
                jko_gpu_enqueue(gpu, &k_refx, &kr1, sizeof(kr1), 128U, 128U); jko_gpu_flush_sync(gpu, NULL);
                for (uint32_t j = 0; j < Bs; j++) for (uint32_t r = 0; r < Ms; r++) y_ref[iv[j] * Ms + r] += yr[j * Ms + r];

                // Now fire ALL THREE scatter kernels CONCURRENTLY with barrier=false!
                struct __attribute__((packed)) { uint64_t W, x, y, l, wa, ti; uint32_t M, K, B; } ksc = {
                    (uint64_t)(uintptr_t)Wi1, (uint64_t)(uintptr_t)xs, (uint64_t)(uintptr_t)y_co, (uint64_t)(uintptr_t)d_luts,
                    (uint64_t)(uintptr_t)wa, (uint64_t)(uintptr_t)tidx, Ms, Ks, Bs
                };
                jko_gpu_enqueue_ex(gpu, &k_sc1,  &ksc, sizeof(ksc), 128U, 128U, true);
                ksc.W = (uint64_t)(uintptr_t)Wi2;
                jko_gpu_enqueue_ex(gpu, &k_sc2,  &ksc, sizeof(ksc), 128U, 128U, false);
                ksc.W = (uint64_t)(uintptr_t)Wix;
                jko_gpu_enqueue_ex(gpu, &k_sc2x, &ksc, sizeof(ksc), 128U, 128U, false);
                jko_gpu_flush_sync(gpu, NULL);
                double esc_at = 0.0;
                for (size_t i = 0; i < (size_t)16 * Ms; i++) esc_at = fmax(esc_at, fabs((double)y_co[i] - (double)y_ref[i]));
                bool ok63 = (e64 < 2e-3 && eg64 < 2e-3 && esc_at < 1e-4);
                printf("  [ORACLE 63] Wave 8B WMMA64 + Atomic Scatter   : q5=%.2e grp=%.2e at=%.2e [%s]\n",
                       e64, eg64, esc_at, ok63 ? "PASS" : "FAIL");
                if (!ok63) fails++;
                free(y_ref); braid_hsa_free(y_co);
                jko_gpu_free(gpu, W6); jko_gpu_free(gpu, x6); jko_gpu_free(gpu, y6);
                jko_gpu_free(gpu, Wg); jko_gpu_free(gpu, xg); jko_gpu_free(gpu, yg);
                jko_gpu_free(gpu, Wi1); jko_gpu_free(gpu, Wi2); jko_gpu_free(gpu, Wix);
                jko_gpu_free(gpu, xs); jko_gpu_free(gpu, tidx); jko_gpu_free(gpu, wa); jko_gpu_free(gpu, yr);
            }

            // [ORACLE 64-66] Wave 8C: L2-Swizzled Q5_K WMMA64-F16 + LDS-LUT Mega-MoE GU+SwiGLU + Down+Scatter (B<=16 & 17<=B<=32!)
            {
                // Oracle 64: Q5_K WMMA64-F16 (dense + grouped) vs FP64 reference!
                jko_kernel_t k_q5f16, k_q5gf16;
                jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_wmma64_f16_w32", &k_q5f16);
                jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_grp_wmma64_f16_w32", &k_q5gf16);
                uint32_t M6 = 128, K6 = 256, B6 = 75;
                uint8_t *W6 = jko_gpu_alloc_uma(gpu, (size_t)M6 * 176);
                uint16_t *x6h = jko_gpu_alloc_uma(gpu, (size_t)B6 * K6 * 2);
                float *y6 = jko_gpu_alloc_uma(gpu, (size_t)B6 * M6 * 4);
                for (size_t i = 0; i < (size_t)M6 * 176; i++) W6[i] = (uint8_t)(xrng() & 0xFF);
                for (uint32_t r = 0; r < M6; r++) {
                    uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                    memcpy(W6 + (size_t)r * 176, &d, 2); memcpy(W6 + (size_t)r * 176 + 2, &dm, 2);
                }
                for (size_t i = 0; i < (size_t)B6 * K6; i++) x6h[i] = f32_to_fp16(((float)(xrng() % 2001) - 1000.0f) * 0.002f);
                struct __attribute__((packed)) { uint64_t W, x, y; uint32_t M, K, B; float sc; uint32_t af; } kq = {
                    (uint64_t)(uintptr_t)W6, (uint64_t)(uintptr_t)x6h, (uint64_t)(uintptr_t)y6, M6, K6, B6, 1.0f, 0U
                };
                jko_gpu_enqueue(gpu, &k_q5f16, &kq, sizeof(kq), ((M6 + 63U) / 64U) * ((B6 + 63U) / 64U) * 128U, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                double e64 = 0.0, r64 = 1e-12;
                float xrow_f[256];
                for (uint32_t b = 0; b < B6; b++) {
                    for (uint32_t k = 0; k < K6; k++) xrow_f[k] = fp16_to_f32(x6h[b * K6 + k]);
                    for (uint32_t r = 0; r < M6; r++) {
                        double acc = ref_dot_q5k(W6 + (size_t)r * 176, xrow_f, (int)K6);
                        double d = fabs((double)y6[b * M6 + r] - acc);
                        if (d > e64) e64 = d;
                        if (fabs(acc) > r64) r64 = fabs(acc);
                    }
                }
                e64 /= r64;

                uint32_t Gg = 2, Mg = 64, Kg = 256, Bg = 71;
                uint8_t *Wg = jko_gpu_alloc_uma(gpu, (size_t)(Gg * Mg) * 176);
                uint16_t *xgh = jko_gpu_alloc_uma(gpu, (size_t)Bg * Gg * Kg * 2);
                float *yg = jko_gpu_alloc_uma(gpu, (size_t)Bg * Gg * Mg * 4);
                for (size_t i = 0; i < (size_t)(Gg * Mg) * 176; i++) Wg[i] = (uint8_t)(xrng() & 0xFF);
                for (uint32_t r = 0; r < Gg * Mg; r++) {
                    uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                    memcpy(Wg + (size_t)r * 176, &d, 2); memcpy(Wg + (size_t)r * 176 + 2, &dm, 2);
                }
                for (size_t i = 0; i < (size_t)Bg * Gg * Kg; i++) xgh[i] = f32_to_fp16(((float)(xrng() % 2001) - 1000.0f) * 0.002f);
                struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, M_grp, K_grp, B; float sc; } kg = {
                    (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)xgh, (uint64_t)(uintptr_t)yg, Gg, Mg, Kg, Bg, 1.0f
                };
                jko_gpu_enqueue(gpu, &k_q5gf16, &kg, sizeof(kg), ((Gg * Mg + 63U) / 64U) * ((Bg + 63U) / 64U) * 128U, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                double eg64 = 0.0, rg64 = 1e-12;
                for (uint32_t b = 0; b < Bg; b++) {
                    for (uint32_t g = 0; g < Gg; g++) {
                        const uint16_t *xr = xgh + ((size_t)b * Gg + g) * Kg;
                        for (uint32_t k = 0; k < Kg; k++) xrow_f[k] = fp16_to_f32(xr[k]);
                        for (uint32_t m = 0; m < Mg; m++) {
                            uint32_t r = g * Mg + m;
                            double acc = ref_dot_q5k(Wg + (size_t)r * 176, xrow_f, (int)Kg);
                            double d = fabs((double)yg[b * (Gg * Mg) + r] - acc);
                            if (d > eg64) eg64 = d;
                            if (fabs(acc) > rg64) rg64 = fabs(acc);
                        }
                    }
                }
                eg64 /= rg64;
                bool ok64 = (e64 < 3e-3 && eg64 < 3e-3);
                printf("  [ORACLE 64] Wave 8C Q5_K WMMA64-F16 (L2-Swiz)   : dense=%.2e grp=%.2e [%s]\n",
                       e64, eg64, ok64 ? "PASS" : "FAIL");
                if (!ok64) fails++;
                jko_gpu_free(gpu, W6); jko_gpu_free(gpu, x6h); jko_gpu_free(gpu, y6);
                jko_gpu_free(gpu, Wg); jko_gpu_free(gpu, xgh); jko_gpu_free(gpu, yg);

                // Oracle 65 & 66: LDS-LUT Mega-MoE GU+SwiGLU & Down+Scatter (IQ1_M, IQ2_XXS, IQ2_XS) testing BOTH B=10 (lo) & B=23 (hi)!
                typedef struct __attribute__((packed)) { uint64_t a, b, c, d; uint32_t B_tile, p0, p1, p2; } w8c_desc_t;
                const char *gu_names[3] = { "ds41_moe_gu_swiglu_iq1m_wmma32_f16_w32", "ds41_moe_gu_swiglu_iq2xxs_wmma32_f16_w32", "ds41_moe_gu_swiglu_iq2xs_wmma32_f16_w32" };
                const char *dn_names[3] = { "ds41_moe_dn_scatter_iq1m_wmma32_f16_w32", "ds41_moe_dn_scatter_iq2xxs_wmma32_f16_w32", "ds41_moe_dn_scatter_iq2xs_wmma32_f16_w32" };
                const uint32_t blk_b[3] = { 56U, 66U, 74U };
                uint32_t Mm = 64, Km = 256, Ntok = 40;
                uint16_t *xm_f16 = jko_gpu_alloc_uma(gpu, (size_t)Ntok * Km * 2);
                for (size_t i = 0; i < (size_t)Ntok * Km; i++) xm_f16[i] = f32_to_fp16(((float)(xrng() % 2001) - 1000.0f) * 0.002f);
                uint32_t *tidx_m = jko_gpu_alloc_uma(gpu, 2 * 32 * 4);
                float *warr_m    = jko_gpu_alloc_uma(gpu, 2 * 32 * 4);
                uint32_t Bs_t[2] = { 10U, 23U }; // Tile 0: B<=16 (bloop_lo), Tile 1: 17<=B<=32 (bloop_hi)!
                for (int t = 0; t < 2; t++) {
                    for (uint32_t j = 0; j < Bs_t[t]; j++) {
                        tidx_m[t * 32 + j] = (uint32_t)((j * 3 + t * 7) % Ntok);
                        warr_m[t * 32 + j] = 0.25f + 0.03f * (float)j;
                    }
                }
                w8c_desc_t *descs = jko_gpu_alloc_uma(gpu, 2 * sizeof(w8c_desc_t));
                uint16_t *mid_f16 = jko_gpu_alloc_uma(gpu, 2ULL * 32ULL * Mm * 2);
                float *y_co = braid_hsa_alloc_tier1_coarse((size_t)Ntok * Mm * 4);
                double e_gu[3] = {0}, e_dn[3] = {0};

                for (int qi = 0; qi < 3; qi++) {
                    jko_kernel_t k_gu, k_dn;
                    jko_gpu_get_kernel(gpu, gu_names[qi], &k_gu);
                    jko_gpu_get_kernel(gpu, dn_names[qi], &k_dn);
                    size_t wsz = (size_t)Mm * blk_b[qi];
                    uint8_t *Wg0 = jko_gpu_alloc_uma(gpu, wsz * 2);
                    uint8_t *Wu0 = jko_gpu_alloc_uma(gpu, wsz * 2);
                    uint8_t *Wd0 = jko_gpu_alloc_uma(gpu, wsz * 2);
                    for (size_t i = 0; i < wsz * 2; i++) {
                        Wg0[i] = (uint8_t)(xrng() & 0xFF);
                        Wu0[i] = (uint8_t)(xrng() & 0xFF);
                        Wd0[i] = (uint8_t)(xrng() & 0xFF);
                    }
                    for (int t = 0; t < 2; t++) {
                        for (uint32_t r = 0; r < Mm; r++) {
                            uint16_t d = f32_to_fp16(0.03f);
                            uint8_t *ws[3] = { Wg0 + t * wsz, Wu0 + t * wsz, Wd0 + t * wsz };
                            for (int p = 0; p < 3; p++) {
                                if (qi == 0) {
                                    uint16_t s0 = (d & 0xF) << 12, s1 = ((d >> 4) & 0xF) << 12, s2 = ((d >> 8) & 0xF) << 12, s3 = (d >> 12) << 12;
                                    memcpy(ws[p] + (size_t)r * 56 + 48, &s0, 2); memcpy(ws[p] + (size_t)r * 56 + 50, &s1, 2);
                                    memcpy(ws[p] + (size_t)r * 56 + 52, &s2, 2); memcpy(ws[p] + (size_t)r * 56 + 54, &s3, 2);
                                } else {
                                    memcpy(ws[p] + (size_t)r * blk_b[qi], &d, 2);
                                }
                            }
                        }
                        descs[t] = (w8c_desc_t){
                            (uint64_t)(uintptr_t)(Wg0 + t * wsz), (uint64_t)(uintptr_t)(Wu0 + t * wsz),
                            (uint64_t)(uintptr_t)(mid_f16 + (size_t)t * 32ULL * Mm),
                            (uint64_t)(uintptr_t)(tidx_m + t * 32), Bs_t[t], 0, 0, 0
                        };
                    }
                    // Run 1-launch Mega-MoE GU+SwiGLU for BOTH tiles (B=10 & B=23)!
                    float lim = 10.0f;
                    struct __attribute__((packed)) { uint64_t ds, xf, l; uint32_t M, K, nm; float lim; } kgu = {
                        (uint64_t)(uintptr_t)descs, (uint64_t)(uintptr_t)xm_f16, (uint64_t)(uintptr_t)d_luts, Mm, Km, 1U, lim
                    };
                    jko_gpu_enqueue(gpu, &k_gu, &kgu, sizeof(kgu), 2U * 128U, 128U);
                    jko_gpu_flush_sync(gpu, NULL);

                    double max_e = 0.0, max_r = 1e-12;
                    for (int t = 0; t < 2; t++) {
                        for (uint32_t j = 0; j < Bs_t[t]; j++) {
                            uint32_t tb = tidx_m[t * 32 + j];
                            for (uint32_t k = 0; k < Km; k++) xrow_f[k] = fp16_to_f32(xm_f16[tb * Km + k]);
                            for (uint32_t r = 0; r < Mm; r++) {
                                double ag = (qi == 0) ? ref_dot_iq1m(Wg0 + t * wsz + (size_t)r * 56, xrow_f, (int)Km)
                                          : (qi == 1) ? ref_dot_iq2xxs(Wg0 + t * wsz + (size_t)r * 66, xrow_f, (int)Km)
                                                      : ref_dot_iq2xs(Wg0 + t * wsz + (size_t)r * 74, xrow_f, (int)Km);
                                double au = (qi == 0) ? ref_dot_iq1m(Wu0 + t * wsz + (size_t)r * 56, xrow_f, (int)Km)
                                          : (qi == 1) ? ref_dot_iq2xxs(Wu0 + t * wsz + (size_t)r * 66, xrow_f, (int)Km)
                                                      : ref_dot_iq2xs(Wu0 + t * wsz + (size_t)r * 74, xrow_f, (int)Km);
                                double gc = fmin(fmax(ag, -(double)lim), (double)lim);
                                double uc = fmin(fmax(au, -(double)lim), (double)lim);
                                double ref = (gc / (1.0 + exp(-gc))) * uc;
                                double got = (double)fp16_to_f32(mid_f16[((size_t)t * 32ULL + j) * Mm + r]);
                                double df = fabs(got - ref);
                                if (df > max_e) max_e = df;
                                if (fabs(ref) > max_r) max_r = fabs(ref);
                            }
                        }
                    }
                    e_gu[qi] = max_e / max_r;

                    // Run 1-launch Mega-MoE Down+Scatter for BOTH tiles (overlapping target tokens -> concurrent atomics!)
                    uint16_t *mid_in = jko_gpu_alloc_uma(gpu, 2ULL * 32ULL * Km * 2);
                    for (size_t i = 0; i < 2ULL * 32ULL * Km; i++) mid_in[i] = f32_to_fp16(((float)(xrng() % 2001) - 1000.0f) * 0.002f);
                    float *y_ref = calloc((size_t)Ntok * Mm, sizeof(float));
                    for (size_t i = 0; i < (size_t)Ntok * Mm; i++) { y_co[i] = 0.25f; y_ref[i] = 0.25f; }
                    for (int t = 0; t < 2; t++) {
                        descs[t] = (w8c_desc_t){
                            (uint64_t)(uintptr_t)(Wd0 + t * wsz),
                            (uint64_t)(uintptr_t)(mid_in + (size_t)t * 32ULL * Km),
                            (uint64_t)(uintptr_t)(tidx_m + t * 32),
                            (uint64_t)(uintptr_t)(warr_m + t * 32), Bs_t[t], 0, 0, 0
                        };
                    }
                    struct __attribute__((packed)) { uint64_t ds, yf, l; uint32_t M, K, nm; } kdn = {
                        (uint64_t)(uintptr_t)descs, (uint64_t)(uintptr_t)y_co, (uint64_t)(uintptr_t)d_luts, Mm, Km, 1U
                    };
                    jko_gpu_enqueue(gpu, &k_dn, &kdn, sizeof(kdn), 2U * 128U, 128U);
                    jko_gpu_flush_sync(gpu, NULL);
                    for (int t = 0; t < 2; t++) {
                        for (uint32_t j = 0; j < Bs_t[t]; j++) {
                            const uint16_t *mr = mid_in + ((size_t)t * 32ULL + j) * Km;
                            for (uint32_t k = 0; k < Km; k++) xrow_f[k] = fp16_to_f32(mr[k]);
                            for (uint32_t r = 0; r < Mm; r++) {
                                double acc = (qi == 0) ? ref_dot_iq1m(Wd0 + t * wsz + (size_t)r * 56, xrow_f, (int)Km)
                                           : (qi == 1) ? ref_dot_iq2xxs(Wd0 + t * wsz + (size_t)r * 66, xrow_f, (int)Km)
                                                       : ref_dot_iq2xs(Wd0 + t * wsz + (size_t)r * 74, xrow_f, (int)Km);
                                y_ref[tidx_m[t * 32 + j] * Mm + r] += (float)(acc * (double)warr_m[t * 32 + j]);
                            }
                        }
                    }
                    double de = 0.0, dr = 1e-12;
                    for (size_t i = 0; i < (size_t)Ntok * Mm; i++) {
                        double df = fabs((double)y_co[i] - (double)y_ref[i]);
                        if (df > de) de = df;
                        if (fabs((double)y_ref[i]) > dr) dr = fabs((double)y_ref[i]);
                    }
                    e_dn[qi] = de / dr;
                    free(y_ref); jko_gpu_free(gpu, mid_in);
                    jko_gpu_free(gpu, Wg0); jko_gpu_free(gpu, Wu0); jko_gpu_free(gpu, Wd0);
                }
                bool ok65 = (e_gu[0] < 3e-3 && e_gu[1] < 3e-3 && e_gu[2] < 3e-3);
                bool ok66 = (e_dn[0] < 3e-3 && e_dn[1] < 3e-3 && e_dn[2] < 3e-3);
                printf("  [ORACLE 65] Wave 8C Mega-MoE GU+SwiGLU (lo+hi)  : iq1m=%.2e iq2=%.2e iq2xs=%.2e [%s]\n",
                       e_gu[0], e_gu[1], e_gu[2], ok65 ? "PASS" : "FAIL");
                printf("  [ORACLE 66] Wave 8C Mega-MoE Dn+Scatter (lo+hi) : iq1m=%.2e iq2=%.2e iq2xs=%.2e [%s]\n",
                       e_dn[0], e_dn[1], e_dn[2], ok66 ? "PASS" : "FAIL");
                if (!ok65) fails++;
                if (!ok66) fails++;
                braid_hsa_free(y_co); jko_gpu_free(gpu, xm_f16); jko_gpu_free(gpu, tidx_m);
                jko_gpu_free(gpu, warr_m); jko_gpu_free(gpu, descs); jko_gpu_free(gpu, mid_f16);
            }
            // 67-70. Wave 9C Custom JKO_D4 (Q4_A64, 144 B/256 = 4.50 bpw) — ALL 12 Kernels!
            {
                uint32_t Md = 144, Kd = 768, Gd = 3, M_grp = 48; // non-multiple-of-64 Md=144, multiple-of-16 M_grp=48 (o_lora=512)!
                uint32_t Bd_max = 140;
                size_t row_b = (size_t)(Kd / 256U) * 144ULL;
                uint8_t *Wd = jko_gpu_alloc_uma(gpu, (size_t)Md * row_b);
                for (uint32_t r = 0; r < Md; r++) {
                    for (uint32_t bi = 0; bi < Kd / 256U; bi++) {
                        uint8_t *blk = Wd + (size_t)r * row_b + (size_t)bi * 144ULL;
                        uint16_t dm[8];
                        for (int g = 0; g < 4; g++) {
                            float d = 0.005f + 0.015f * (float)((xrng() & 255) / 255.0);
                            float m = -0.10f + 0.04f  * (float)((xrng() & 255) / 255.0);
                            dm[2 * g]     = f32_to_fp16(d);
                            dm[2 * g + 1] = f32_to_fp16(m);
                        }
                        memcpy(blk, dm, 16);
                        for (int i = 0; i < 128; i++) blk[16 + i] = (uint8_t)(xrng() & 0xFF);
                    }
                }
                float    *xd    = jko_gpu_alloc_uma(gpu, (size_t)Bd_max * Gd * Kd * sizeof(float));
                uint16_t *xd_h  = jko_gpu_alloc_uma(gpu, (size_t)Bd_max * Gd * Kd * sizeof(uint16_t));
                float    *yd    = jko_gpu_alloc_uma(gpu, (size_t)Bd_max * Md * sizeof(float));
                for (size_t i = 0; i < (size_t)Bd_max * Gd * Kd; i++) {
                    float v = ((float)(int)(xrng() % 2001) - 1000.0f) * 0.001f;
                    xd[i] = v;
                    xd_h[i] = f32_to_fp16(v);
                }

                // Oracle 67: GEMV dense (add=0 & add=1) + GEMV grouped
                double e_gv = 0.0, e_gv_add = 0.0, e_gv_grp = 0.0;
                jko_kernel_t k_gv, k_gvg;
                jko_gpu_get_kernel(gpu, "ds41_gemv_d4_w32", &k_gv);
                jko_gpu_get_kernel(gpu, "ds41_gemv_d4_grp_w32", &k_gvg);
                uint32_t g4 = ((Md + 3U) / 4U) * 128U;
                ka_gemv_t kg0 = { (uint64_t)(uintptr_t)Wd, (uint64_t)(uintptr_t)xd, (uint64_t)(uintptr_t)yd, Md, Kd, 0.75f, 0U };
                jko_gpu_enqueue(gpu, &k_gv, &kg0, sizeof(kg0), g4, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                for (uint32_t r = 0; r < Md; r++)
                    e_gv = fmax(e_gv, fabs((double)yd[r] - 0.75 * ref_dot_d4(Wd + (size_t)r * row_b, xd, (int)Kd)));
                for (uint32_t r = 0; r < Md; r++) yd[r] = 1.25f;
                ka_gemv_t kg1 = { (uint64_t)(uintptr_t)Wd, (uint64_t)(uintptr_t)xd, (uint64_t)(uintptr_t)yd, Md, Kd, 0.5f, 1U };
                jko_gpu_enqueue(gpu, &k_gv, &kg1, sizeof(kg1), g4, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                for (uint32_t r = 0; r < Md; r++)
                    e_gv_add = fmax(e_gv_add, fabs((double)yd[r] - (1.25 + 0.5 * ref_dot_d4(Wd + (size_t)r * row_b, xd, (int)Kd))));
                struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, M_grp, K_grp; float sc; } kgg = {
                    (uint64_t)(uintptr_t)Wd, (uint64_t)(uintptr_t)xd, (uint64_t)(uintptr_t)yd, Gd, M_grp, Kd, 1.1f
                };
                jko_gpu_enqueue(gpu, &k_gvg, &kgg, sizeof(kgg), g4, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                for (uint32_t r = 0; r < Md; r++) {
                    uint32_t g = r / M_grp;
                    e_gv_grp = fmax(e_gv_grp, fabs((double)yd[r] - 1.1 * ref_dot_d4(Wd + (size_t)r * row_b, xd + (size_t)g * Kd, (int)Kd)));
                }
                bool ok67 = (e_gv < 1e-4 && e_gv_add < 1e-4 && e_gv_grp < 1e-4);
                printf("  [ORACLE 67] Wave 9C JKO_D4 GEMV (add/grp)       : gv=%.2e add=%.2e grp=%.2e [%s]\n",
                       e_gv, e_gv_add, e_gv_grp, ok67 ? "PASS" : "FAIL");
                if (!ok67) fails++;

                // Oracle 68: Batched b3 (B=2), b5 (B=5), b7 (B=7) — BOTH dense AND grouped!
                double e_b3 = 0.0, e_b5 = 0.0, e_b7 = 0.0, e_gb7 = 0.0;
                const char *bn[3]  = { "ds41_gemm_d4_b3_w32",     "ds41_gemm_d4_b5_w32",     "ds41_gemm_d4_b7_w32" };
                const char *gbn[3] = { "ds41_gemm_d4_grp_b3_w32", "ds41_gemm_d4_grp_b5_w32", "ds41_gemm_d4_grp_b7_w32" };
                uint32_t bs[3] = { 2U, 5U, 7U };
                double *es[3]  = { &e_b3, &e_b5, &e_b7 };
                for (int ti = 0; ti < 3; ti++) {
                    jko_kernel_t kb, kgb;
                    jko_gpu_get_kernel(gpu, bn[ti], &kb);
                    jko_gpu_get_kernel(gpu, gbn[ti], &kgb);
                    uint32_t B = bs[ti];
                    ka_b5_t ka = { (uint64_t)(uintptr_t)Wd, (uint64_t)(uintptr_t)xd, (uint64_t)(uintptr_t)yd, Md, Kd, B, 0.9f, 0U };
                    jko_gpu_enqueue(gpu, &kb, &ka, sizeof(ka), g4, 128U);
                    jko_gpu_flush_sync(gpu, NULL);
                    for (uint32_t b = 0; b < B; b++) for (uint32_t r = 0; r < Md; r++)
                        *es[ti] = fmax(*es[ti], fabs((double)yd[(size_t)b * Md + r] - 0.9 * ref_dot_d4(Wd + (size_t)r * row_b, xd + (size_t)b * Kd, (int)Kd)));
                    struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, M_grp, K_grp, B; float sc; } kga = {
                        (uint64_t)(uintptr_t)Wd, (uint64_t)(uintptr_t)xd, (uint64_t)(uintptr_t)yd, Gd, M_grp, Kd, B, 0.85f
                    };
                    jko_gpu_enqueue(gpu, &kgb, &kga, sizeof(kga), g4, 128U);
                    jko_gpu_flush_sync(gpu, NULL);
                    for (uint32_t b = 0; b < B; b++) for (uint32_t r = 0; r < Md; r++) {
                        uint32_t g = r / M_grp;
                        double ref = 0.85 * ref_dot_d4(Wd + (size_t)r * row_b, xd + ((size_t)b * Gd + g) * Kd, (int)Kd);
                        e_gb7 = fmax(e_gb7, fabs((double)yd[(size_t)b * Md + r] - ref));
                    }
                }
                bool ok68 = (e_b3 < 1e-4 && e_b5 < 1e-4 && e_b7 < 1e-4 && e_gb7 < 1e-4);
                printf("  [ORACLE 68] Wave 9C JKO_D4 b3/b5/b7 (+grp)      : b3=%.2e b5=%.2e b7=%.2e grp=%.2e [%s]\n",
                       e_b3, e_b5, e_b7, e_gb7, ok68 ? "PASS" : "FAIL");
                if (!ok68) fails++;

                // Oracle 69: WMMA16 FP32-input (B=11, dense + grouped)
                double e_w16 = 0.0, e_gw16 = 0.0;
                jko_kernel_t kw16, kgw16;
                jko_gpu_get_kernel(gpu, "ds41_gemm_d4_wmma16_w32", &kw16);
                jko_gpu_get_kernel(gpu, "ds41_gemm_d4_grp_wmma16_w32", &kgw16);
                uint32_t B16 = 11U, g64 = ((Md + 63U) / 64U) * 128U;
                ka_b5_t kaw16 = { (uint64_t)(uintptr_t)Wd, (uint64_t)(uintptr_t)xd, (uint64_t)(uintptr_t)yd, Md, Kd, B16, 1.0f, 0U };
                jko_gpu_enqueue(gpu, &kw16, &kaw16, sizeof(kaw16), g64, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                for (uint32_t b = 0; b < B16; b++) for (uint32_t r = 0; r < Md; r++)
                    e_w16 = fmax(e_w16, fabs((double)yd[(size_t)b * Md + r] - ref_dot_d4(Wd + (size_t)r * row_b, xd + (size_t)b * Kd, (int)Kd)));
                struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, M_grp, K_grp, B; float sc; } kagw16 = {
                    (uint64_t)(uintptr_t)Wd, (uint64_t)(uintptr_t)xd, (uint64_t)(uintptr_t)yd, Gd, M_grp, Kd, B16, 1.0f
                };
                jko_gpu_enqueue(gpu, &kgw16, &kagw16, sizeof(kagw16), g64, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                for (uint32_t b = 0; b < B16; b++) for (uint32_t r = 0; r < Md; r++) {
                    uint32_t g = r / M_grp;
                    e_gw16 = fmax(e_gw16, fabs((double)yd[(size_t)b * Md + r] - ref_dot_d4(Wd + (size_t)r * row_b, xd + ((size_t)b * Gd + g) * Kd, (int)Kd)));
                }
                bool ok69 = (e_w16 < 5e-3 && e_gw16 < 5e-3);
                printf("  [ORACLE 69] Wave 9C JKO_D4 WMMA16 (B=11, +grp)  : dense=%.2e grp=%.2e [%s]\n",
                       e_w16, e_gw16, ok69 ? "PASS" : "FAIL");
                if (!ok69) fails++;

                // Oracle 70: L2-Swizzled FP16-input WMMA64 (B=133, dense + grouped)
                double e_w64 = 0.0, e_gw64 = 0.0;
                jko_kernel_t kw64, kgw64;
                jko_gpu_get_kernel(gpu, "ds41_gemm_d4_wmma64_f16_w32", &kw64);
                jko_gpu_get_kernel(gpu, "ds41_gemm_d4_grp_wmma64_f16_w32", &kgw64);
                uint32_t B64 = 133U, nbt64 = (B64 + 63U) / 64U;
                ka_b5_t kaw64 = { (uint64_t)(uintptr_t)Wd, (uint64_t)(uintptr_t)xd_h, (uint64_t)(uintptr_t)yd, Md, Kd, B64, 1.0f, 0U };
                jko_gpu_enqueue(gpu, &kw64, &kaw64, sizeof(kaw64), ((Md + 63U) / 64U) * nbt64 * 128U, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                for (uint32_t b = 0; b < B64; b++) for (uint32_t r = 0; r < Md; r++)
                    e_w64 = fmax(e_w64, fabs((double)yd[(size_t)b * Md + r] - ref_dot_d4(Wd + (size_t)r * row_b, xd + (size_t)b * Kd, (int)Kd)));
                struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, M_grp, K_grp, B; float sc; } kagw64 = {
                    (uint64_t)(uintptr_t)Wd, (uint64_t)(uintptr_t)xd_h, (uint64_t)(uintptr_t)yd, Gd, M_grp, Kd, B64, 1.0f
                };
                jko_gpu_enqueue(gpu, &kgw64, &kagw64, sizeof(kagw64), ((Md + 63U) / 64U) * nbt64 * 128U, 128U);
                jko_gpu_flush_sync(gpu, NULL);
                for (uint32_t b = 0; b < B64; b++) for (uint32_t r = 0; r < Md; r++) {
                    uint32_t g = r / M_grp;
                    e_gw64 = fmax(e_gw64, fabs((double)yd[(size_t)b * Md + r] - ref_dot_d4(Wd + (size_t)r * row_b, xd + ((size_t)b * Gd + g) * Kd, (int)Kd)));
                }
                bool ok70 = (e_w64 < 5e-3 && e_gw64 < 5e-3);
                printf("  [ORACLE 70] Wave 9C JKO_D4 WMMA64-F16 (B=133)   : dense=%.2e grp=%.2e [%s]\n",
                       e_w64, e_gw64, ok70 ? "PASS" : "FAIL");
                if (!ok70) fails++;

                // Oracle 71: Wave 10A MQA-16 WMMA Split-K MLA Decode (S=4, direct + top-k!)
                {
                    uint32_t Hm = 32, Bm = 7, hd = 512, n_sel = 64, n_raw_b = 128, ns_sp = 4;
                    float *qb  = jko_gpu_alloc_uma(gpu, (size_t)Bm * Hm * hd * 4);
                    float *kr  = jko_gpu_alloc_uma(gpu, (size_t)(n_raw_b + Bm) * hd * 4);
                    float *kc  = jko_gpu_alloc_uma(gpu, (size_t)(n_sel + 16U) * (hd + 128U) * 4);
                    int32_t *tk = jko_gpu_alloc_uma(gpu, (size_t)Bm * n_sel * 4);
                    int32_t *tk_id = jko_gpu_alloc_uma(gpu, (size_t)n_sel * 4);
                    float *sk  = jko_gpu_alloc_uma(gpu, (size_t)Hm * 4);
                    float *pml = jko_gpu_alloc_uma(gpu, (size_t)Bm * Hm * ns_sp * 2 * 4);
                    float *po  = jko_gpu_alloc_uma(gpu, (size_t)Bm * Hm * ns_sp * hd * 4);
                    float *o_ref = jko_gpu_alloc_uma(gpu, (size_t)Bm * Hm * hd * 4);
                    float *o_sk  = jko_gpu_alloc_uma(gpu, (size_t)Bm * Hm * hd * 4);
                    for (size_t i = 0; i < (size_t)Bm * Hm * hd; i++) qb[i] = ((float)(int)(xrng() % 2001) - 1000.0f) * 0.001f;
                    for (size_t i = 0; i < (size_t)(n_raw_b + Bm) * hd; i++) kr[i] = ((float)(int)(xrng() % 2001) - 1000.0f) * 0.001f;
                    for (size_t i = 0; i < (size_t)(n_sel + 16U) * (hd + 128U); i++) kc[i] = ((float)(int)(xrng() % 2001) - 1000.0f) * 0.001f;
                    for (uint32_t i = 0; i < n_sel; i++) tk_id[i] = (int32_t)i;
                    for (uint32_t b = 0; b < Bm; b++)
                        for (uint32_t i = 0; i < n_sel; i++)
                            tk[b * n_sel + i] = (int32_t)((i * 7U + b * 3U) % (n_sel + 16U));
                    for (uint32_t i = 0; i < Hm; i++) sk[i] = -0.5f + 0.05f * (float)i;
                    jko_kernel_t k_mla1, k_sk, k_red;
                    jko_gpu_get_kernel(gpu, "ds41_mla_attn_w32",        &k_mla1);
                    jko_gpu_get_kernel(gpu, "ds41_mla_fp32_splitk_w32", &k_sk);
                    jko_gpu_get_kernel(gpu, "ds41_mla_splitk_reduce_w32", &k_red);
                    float sc_m = 1.0f / sqrtf((float)hd);
                    double e_dir = 0.0, e_tk = 0.0;
                    // Mode 0: direct compressed cache (base_ncomp=64 <= topk_k=2048)
                    for (uint32_t b = 0; b < Bm; b++) {
                        struct __attribute__((packed)) { uint64_t q, kr, kc, tk, sk, out; uint32_t nr, ns; float sc; } k1 = {
                            (uint64_t)(uintptr_t)(qb + (size_t)b * Hm * hd), (uint64_t)(uintptr_t)(kr + (size_t)(b + 1U) * hd),
                            (uint64_t)(uintptr_t)kc, (uint64_t)(uintptr_t)tk_id, (uint64_t)(uintptr_t)sk,
                            (uint64_t)(uintptr_t)(o_ref + (size_t)b * Hm * hd), 128U, n_sel, sc_m
                        };
                        jko_gpu_enqueue(gpu, &k_mla1, &k1, sizeof(k1), Hm * 32U, 32U);
                    }
                    struct __attribute__((packed)) {
                        uint64_t q, swa, kc, tk, sk, pml, po;
                        uint32_t lh, np, uc, bn, hp, rat, tkk, nsp;
                        float sc;
                    } ksk = {
                        (uint64_t)(uintptr_t)qb, (uint64_t)(uintptr_t)kr, (uint64_t)(uintptr_t)kc,
                        (uint64_t)(uintptr_t)tk, (uint64_t)(uintptr_t)sk, (uint64_t)(uintptr_t)pml, (uint64_t)(uintptr_t)po,
                        Hm, 128U, 1U, n_sel, 0U, 1000000U, 2048U, ns_sp, sc_m
                    };
                    struct __attribute__((packed)) { uint64_t pml, po, out; uint32_t nsp; } kred = {
                        (uint64_t)(uintptr_t)pml, (uint64_t)(uintptr_t)po, (uint64_t)(uintptr_t)o_sk, ns_sp
                    };
                    jko_gpu_enqueue(gpu, &k_sk, &ksk, sizeof(ksk), Bm * Hm * ns_sp * 32U, 32U);
                    jko_gpu_enqueue(gpu, &k_red, &kred, sizeof(kred), Bm * Hm * 128U, 128U);
                    jko_gpu_flush_sync(gpu, NULL);
                    for (size_t i = 0; i < (size_t)Bm * Hm * hd; i++) e_dir = fmax(e_dir, fabs((double)o_sk[i] - (double)o_ref[i]));

                    // Mode 1: per-token top-k compressed cache (base_ncomp=80 > topk_k=64)
                    for (uint32_t b = 0; b < Bm; b++) {
                        struct __attribute__((packed)) { uint64_t q, kr, kc, tk, sk, out; uint32_t nr, ns; float sc; } k1 = {
                            (uint64_t)(uintptr_t)(qb + (size_t)b * Hm * hd), (uint64_t)(uintptr_t)(kr + (size_t)(b + 1U) * hd),
                            (uint64_t)(uintptr_t)kc, (uint64_t)(uintptr_t)(tk + (size_t)b * n_sel), (uint64_t)(uintptr_t)sk,
                            (uint64_t)(uintptr_t)(o_ref + (size_t)b * Hm * hd), 128U, n_sel, sc_m
                        };
                        jko_gpu_enqueue(gpu, &k_mla1, &k1, sizeof(k1), Hm * 32U, 32U);
                    }
                    ksk.bn = n_sel + 16U; ksk.tkk = n_sel;
                    jko_gpu_enqueue(gpu, &k_sk, &ksk, sizeof(ksk), Bm * Hm * ns_sp * 32U, 32U);
                    jko_gpu_enqueue(gpu, &k_red, &kred, sizeof(kred), Bm * Hm * 128U, 128U);
                    jko_gpu_flush_sync(gpu, NULL);
                    for (size_t i = 0; i < (size_t)Bm * Hm * hd; i++) e_tk = fmax(e_tk, fabs((double)o_sk[i] - (double)o_ref[i]));

                    bool ok71 = (e_dir < 1e-6 && e_tk < 1e-6);
                    printf("  [ORACLE 71] Wave 10A MLA FP32 Split-K (0-LDS)   : dir=%.2e topk=%.2e [%s]\n", e_dir, e_tk, ok71 ? "PASS" : "FAIL");
                    if (!ok71) fails++;
                    jko_gpu_free(gpu, qb); jko_gpu_free(gpu, kr); jko_gpu_free(gpu, kc); jko_gpu_free(gpu, tk); jko_gpu_free(gpu, tk_id);
                    jko_gpu_free(gpu, sk); jko_gpu_free(gpu, pml); jko_gpu_free(gpu, po);
                    jko_gpu_free(gpu, o_ref); jko_gpu_free(gpu, o_sk);
                }

                // Oracle 72: Wave 10B LDS-LUT 16-row/WG MoE Down (IQ2_XXS, IQ2_XS) vs existing f16x!
                {
                    typedef struct { uint64_t gp[8], up[8], dp[8]; float w[8]; } mptrs10_t;
                    const char *qn[2] = { "iq2xxs", "iq2xs" };
                    const size_t bszs[2] = { 66, 74 };
                    uint32_t Mm = 148, Km = 768; // non-multiple-of-16 M and odd nb=3!
                    uint16_t *mh = jko_gpu_alloc_uma(gpu, 3ULL * Km * 2);
                    float *y_ref = jko_gpu_alloc_uma(gpu, (size_t)Mm * 4);
                    float *y_lds = jko_gpu_alloc_uma(gpu, (size_t)Mm * 4);
                    mptrs10_t *mp = jko_gpu_alloc_uma(gpu, sizeof(mptrs10_t));
                    for (uint32_t i = 0; i < 3U * Km; i++) mh[i] = f32_to_fp16(((float)(int)(xrng() % 2001) - 1000.0f) * 0.001f);
                    double errs[2] = {0};
                    for (int qi = 0; qi < 2; qi++) {
                        size_t esz = (size_t)Mm * (Km / 256U) * bszs[qi];
                        uint8_t *We = jko_gpu_alloc_uma(gpu, 3ULL * esz);
                        for (size_t i = 0; i < 3ULL * esz; i++) We[i] = (uint8_t)(xrng() & 0xFF);
                        for (uint32_t ex = 0; ex < 3; ex++) {
                            for (uint32_t r = 0; r < Mm; r++) {
                                for (uint32_t bi = 0; bi < Km / 256U; bi++) {
                                    uint8_t *blk = We + ((size_t)ex * Mm + r) * (Km / 256U) * bszs[qi] + (size_t)bi * bszs[qi];
                                    uint16_t d = 0x2800; memcpy(blk, &d, 2);
                                }
                            }
                            mp->dp[ex] = (uint64_t)(uintptr_t)(We + (size_t)ex * esz);
                            mp->w[ex]  = 0.3f + 0.25f * (float)ex;
                        }
                        char nref[64], nlds[64];
                        snprintf(nref, sizeof(nref), "ds41_moe_down_%s_f16x_w32", qn[qi]);
                        snprintf(nlds, sizeof(nlds), "ds41_moe_down_%s_lds_f16x_w32", qn[qi]);
                        jko_kernel_t kref, klds;
                        jko_gpu_get_kernel(gpu, nref, &kref);
                        jko_gpu_get_kernel(gpu, nlds, &klds);
                        typedef struct __attribute__((packed)) { uint64_t pt, m, y, l; uint32_t M, K, ne, add; } ka_dn10_t;
                        ka_dn10_t ka1 = {
                            (uint64_t)(uintptr_t)mp, (uint64_t)(uintptr_t)mh, (uint64_t)(uintptr_t)y_ref, (uint64_t)(uintptr_t)d_luts, Mm, Km, 3U, 0U
                        };
                        ka_dn10_t ka2 = ka1;
                        ka2.y = (uint64_t)(uintptr_t)y_lds;
                        jko_gpu_enqueue(gpu, &kref, &ka1, sizeof(ka1), ((Mm + 3U) / 4U) * 128U, 128U);
                        jko_gpu_enqueue(gpu, &klds, &ka2, sizeof(ka2), ((Mm + 15U) / 16U) * 128U, 128U);
                        jko_gpu_flush_sync(gpu, NULL);
                        for (uint32_t r = 0; r < Mm; r++) errs[qi] = fmax(errs[qi], fabs((double)y_lds[r] - (double)y_ref[r]));
                        jko_gpu_free(gpu, We);
                    }
                    bool ok72 = (errs[0] < 1e-6 && errs[1] < 1e-6);
                    printf("  [ORACLE 72] Wave 10B LDS-LUT MoE Down (16r/WG)  : iq2=%.2e iq2xs=%.2e [%s]\n",
                           errs[0], errs[1], ok72 ? "PASS" : "FAIL");
                    if (!ok72) fails++;
                    jko_gpu_free(gpu, mh); jko_gpu_free(gpu, y_ref); jko_gpu_free(gpu, y_lds); jko_gpu_free(gpu, mp);
                }

                // Oracle 73: Wave 10C Q4_K b7 dense + grouped (vs q4k_b5 split [0..4]+[5..6])
                {
                    uint32_t Mq = 144, Kq = 768, Gq = 3, Mq_g = 48, Bq = 7;
                    size_t rbq = (size_t)(Kq / 256U) * 144ULL;
                    uint8_t *Wq = jko_gpu_alloc_uma(gpu, (size_t)Mq * rbq);
                    for (uint32_t r = 0; r < Mq; r++) for (uint32_t bi = 0; bi < Kq / 256U; bi++) {
                        uint8_t *blk = Wq + (size_t)r * rbq + (size_t)bi * 144ULL;
                        uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                        memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
                        for (int i = 4; i < 144; i++) blk[i] = (uint8_t)(xrng() & 0xFF);
                    }
                    float *yq_ref = jko_gpu_alloc_uma(gpu, (size_t)Bq * Mq * 4);
                    float *yq_b7  = jko_gpu_alloc_uma(gpu, (size_t)Bq * Mq * 4);
                    jko_kernel_t k5, k7, kg5, kg7;
                    jko_gpu_get_kernel(gpu, "ds41_gemm_q4k_b5_v2_w32", &k5);
                    jko_gpu_get_kernel(gpu, "ds41_gemm_q4k_b7_w32",    &k7);
                    jko_gpu_get_kernel(gpu, "ds41_gemm_q4k_grp_b5_v2_w32", &kg5);
                    jko_gpu_get_kernel(gpu, "ds41_gemm_q4k_grp_b7_w32",    &kg7);
                    uint32_t gq = ((Mq + 3U) / 4U) * 128U;
                    ka_b5_t ka0 = { (uint64_t)(uintptr_t)Wq, (uint64_t)(uintptr_t)xd, (uint64_t)(uintptr_t)yq_ref, Mq, Kq, 5U, 0.8f, 0U };
                    ka_b5_t ka1 = { (uint64_t)(uintptr_t)Wq, (uint64_t)(uintptr_t)(xd + 5ULL * Kq), (uint64_t)(uintptr_t)(yq_ref + 5ULL * Mq), Mq, Kq, 2U, 0.8f, 0U };
                    ka_b5_t ka7 = { (uint64_t)(uintptr_t)Wq, (uint64_t)(uintptr_t)xd, (uint64_t)(uintptr_t)yq_b7, Mq, Kq, 7U, 0.8f, 0U };
                    jko_gpu_enqueue(gpu, &k5, &ka0, sizeof(ka0), gq, 128U);
                    jko_gpu_enqueue(gpu, &k5, &ka1, sizeof(ka1), gq, 128U);
                    jko_gpu_enqueue(gpu, &k7, &ka7, sizeof(ka7), gq, 128U);
                    jko_gpu_flush_sync(gpu, NULL);
                    double eq_d = 0.0, eq_g = 0.0;
                    for (size_t i = 0; i < (size_t)Bq * Mq; i++) eq_d = fmax(eq_d, fabs((double)yq_b7[i] - (double)yq_ref[i]));
                    struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, Mg, Kg, B; float sc; } kg0 = {
                        (uint64_t)(uintptr_t)Wq, (uint64_t)(uintptr_t)xd, (uint64_t)(uintptr_t)yq_ref, Gq, Mq_g, Kq, 5U, 0.9f
                    };
                    struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, Mg, Kg, B; float sc; } kg1 = {
                        (uint64_t)(uintptr_t)Wq, (uint64_t)(uintptr_t)(xd + 5ULL * Gq * Kq), (uint64_t)(uintptr_t)(yq_ref + 5ULL * Mq), Gq, Mq_g, Kq, 2U, 0.9f
                    };
                    struct __attribute__((packed)) { uint64_t W, x, y; uint32_t G, Mg, Kg, B; float sc; } kg7a = {
                        (uint64_t)(uintptr_t)Wq, (uint64_t)(uintptr_t)xd, (uint64_t)(uintptr_t)yq_b7, Gq, Mq_g, Kq, 7U, 0.9f
                    };
                    jko_gpu_enqueue(gpu, &kg5, &kg0, sizeof(kg0), gq, 128U);
                    jko_gpu_enqueue(gpu, &kg5, &kg1, sizeof(kg1), gq, 128U);
                    jko_gpu_enqueue(gpu, &kg7, &kg7a, sizeof(kg7a), gq, 128U);
                    jko_gpu_flush_sync(gpu, NULL);
                    for (size_t i = 0; i < (size_t)Bq * Mq; i++) eq_g = fmax(eq_g, fabs((double)yq_b7[i] - (double)yq_ref[i]));
                    bool ok73 = (eq_d < 1e-4 && eq_g < 1e-4);
                    printf("  [ORACLE 73] Wave 10C Q4_K b7 (dense+grp)        : dense=%.2e grp=%.2e [%s]\n", eq_d, eq_g, ok73 ? "PASS" : "FAIL");
                    if (!ok73) fails++;
                    jko_gpu_free(gpu, Wq); jko_gpu_free(gpu, yq_ref); jko_gpu_free(gpu, yq_b7);
                }

                // Oracle 74: Wave 10D Fused JKO_D4 GU+SwiGLU (b5 & b7)
                {
                    jko_kernel_t kgu5, kgu7;
                    jko_gpu_get_kernel(gpu, "ds41_gemm_d4_gu_swiglu_b5_w32", &kgu5);
                    jko_gpu_get_kernel(gpu, "ds41_gemm_d4_gu_swiglu_b7_w32", &kgu7);
                    double e_gu5 = 0.0, e_gu7 = 0.0;
                    for (int pass = 0; pass < 2; pass++) {
                        uint32_t Bb = (pass == 0) ? 5U : 7U;
                        struct __attribute__((packed)) { uint64_t Wg, Wu, x, mid; uint32_t M, K, B; float lim; } kga = {
                            (uint64_t)(uintptr_t)Wd, (uint64_t)(uintptr_t)Wd, (uint64_t)(uintptr_t)xd, (uint64_t)(uintptr_t)yd, Md, Kd, Bb, 10.0f
                        };
                        jko_gpu_enqueue(gpu, (pass == 0) ? &kgu5 : &kgu7, &kga, sizeof(kga), g4, 128U);
                        jko_gpu_flush_sync(gpu, NULL);
                        for (uint32_t b = 0; b < Bb; b++) for (uint32_t r = 0; r < Md; r++) {
                            double g = ref_dot_d4(Wd + (size_t)r * row_b, xd + (size_t)b * Kd, (int)Kd);
                            double gc = g > 10.0 ? 10.0 : g;
                            double uc = g > 10.0 ? 10.0 : (g < -10.0 ? -10.0 : g);
                            double want = (gc / (1.0 + exp(-gc))) * uc;
                            double err = fabs((double)yd[(size_t)b * Md + r] - want);
                            if (pass == 0) e_gu5 = fmax(e_gu5, err); else e_gu7 = fmax(e_gu7, err);
                        }
                    }
                    bool ok74 = (e_gu5 < 1e-4 && e_gu7 < 1e-4);
                    printf("  [ORACLE 74] Wave 10D JKO_D4 GU+SwiGLU (b5/b7)   : b5=%.2e b7=%.2e [%s]\n", e_gu5, e_gu7, ok74 ? "PASS" : "FAIL");
                    if (!ok74) fails++;
                }

                // Oracle 75: Wave 11A WMMA16 16H x 16KV Flash-MLA Prefill vs ds41_mla_prefill_w32 (+ live B=512 timing!)
                {
                    jko_kernel_t k_ref, k_wm;
                    jko_gpu_get_kernel(gpu, "ds41_mla_prefill_w32",        &k_ref);
                    jko_gpu_get_kernel(gpu, "ds41_mla_prefill_wmma16_w32", &k_wm);
                    uint32_t Bp = 17, Hp = 32, hd = 512, np = 128, ncomp_b = 73, n_sel = 61;
                    float *qb  = jko_gpu_alloc_uma(gpu, (size_t)Bp * Hp * hd * 4);
                    float *kr  = jko_gpu_alloc_uma(gpu, (size_t)(np + Bp) * hd * 4);
                    float *kc  = jko_gpu_alloc_uma(gpu, (size_t)(ncomp_b + Bp + 8) * 640ULL * 4);
                    int32_t *tk = jko_gpu_alloc_uma(gpu, (size_t)Bp * n_sel * 4);
                    float *sk  = jko_gpu_alloc_uma(gpu, (size_t)Hp * 4);
                    float *o_ref = jko_gpu_alloc_uma(gpu, (size_t)Bp * Hp * hd * 4);
                    float *o_wm  = jko_gpu_alloc_uma(gpu, (size_t)Bp * Hp * hd * 4);
                    for (size_t i = 0; i < (size_t)Bp * Hp * hd; i++) qb[i] = ((float)(int)(xrng() % 2001) - 1000.0f) * 0.002f;
                    for (size_t i = 0; i < (size_t)(np + Bp) * hd; i++) kr[i] = ((float)(int)(xrng() % 2001) - 1000.0f) * 0.002f;
                    for (size_t i = 0; i < (size_t)(ncomp_b + Bp + 8) * 640ULL; i++) kc[i] = ((float)(int)(xrng() % 2001) - 1000.0f) * 0.002f;
                    for (uint32_t h = 0; h < Hp; h++) sk[h] = -0.5f + 0.05f * (float)h;
                    for (uint32_t b = 0; b < Bp; b++) for (uint32_t j = 0; j < n_sel; j++) tk[(size_t)b * n_sel + j] = (int32_t)((j * 7U + b * 3U) % ncomp_b);
                    float sc = 1.0f / sqrtf((float)hd);
                    struct __attribute__((packed)) {
                        uint64_t q, swa, kc, tk, sk, out;
                        uint32_t lh, np, uc, bn, hp, rat, tkk;
                        float sc;
                    } kap = {
                        (uint64_t)(uintptr_t)qb, (uint64_t)(uintptr_t)kr, (uint64_t)(uintptr_t)kc,
                        (uint64_t)(uintptr_t)tk, (uint64_t)(uintptr_t)sk, (uint64_t)(uintptr_t)o_ref,
                        Hp, np, 1U, ncomp_b, 1U, 2U, 2048U, sc
                    };
                    // Direct mode (ncb <= 2048)
                    jko_gpu_enqueue(gpu, &k_ref, &kap, sizeof(kap), Bp * Hp * 32U, 32U);
                    kap.out = (uint64_t)(uintptr_t)o_wm;
                    jko_gpu_enqueue(gpu, &k_wm,  &kap, sizeof(kap), Bp * (Hp / 16U) * 128U, 128U);
                    jko_gpu_flush_sync(gpu, NULL);
                    double e_dir = 0.0, e_tk = 0.0;
                    for (size_t i = 0; i < (size_t)Bp * Hp * hd; i++) e_dir = fmax(e_dir, fabs((double)o_wm[i] - (double)o_ref[i]));
                    // Top-k mode (ncb > n_sel)
                    kap.tkk = n_sel; kap.out = (uint64_t)(uintptr_t)o_ref;
                    jko_gpu_enqueue(gpu, &k_ref, &kap, sizeof(kap), Bp * Hp * 32U, 32U);
                    kap.out = (uint64_t)(uintptr_t)o_wm;
                    jko_gpu_enqueue(gpu, &k_wm,  &kap, sizeof(kap), Bp * (Hp / 16U) * 128U, 128U);
                    jko_gpu_flush_sync(gpu, NULL);
                    for (size_t i = 0; i < (size_t)Bp * Hp * hd; i++) e_tk = fmax(e_tk, fabs((double)o_wm[i] - (double)o_ref[i]));

                    // Quick live silicon microbench at B=512, 32H, nr=128, ns=2048!
                    uint32_t Bb = 512, nsb = 2048;
                    float *q512 = braid_hsa_alloc_tier1_coarse((size_t)Bb * Hp * hd * 4);
                    float *o512 = braid_hsa_alloc_tier1_coarse((size_t)Bb * Hp * hd * 4);
                    float *kr512 = braid_hsa_alloc_tier1_coarse((size_t)(np + Bb) * hd * 4);
                    float *kc512 = braid_hsa_alloc_tier1_coarse((size_t)(nsb + Bb) * 640ULL * 4);
                    memset(q512, 0x3b, (size_t)Bb * Hp * hd * 4);
                    memset(kr512, 0x3b, (size_t)(np + Bb) * hd * 4);
                    memset(kc512, 0x3b, (size_t)(nsb + Bb) * 640ULL * 4);
                    kap.q = (uint64_t)(uintptr_t)q512; kap.swa = (uint64_t)(uintptr_t)kr512;
                    kap.kc = (uint64_t)(uintptr_t)kc512; kap.out = (uint64_t)(uintptr_t)o512;
                    kap.bn = nsb; kap.tkk = nsb + 1024U;
                    uint64_t ns_r = 0, ns_w = 0;
                    for (int pass = 0; pass < 2; pass++) {
                        jko_gpu_enqueue(gpu, &k_ref, &kap, sizeof(kap), Bb * Hp * 32U, 32U);
                        jko_gpu_flush_sync(gpu, &ns_r);
                        jko_gpu_enqueue(gpu, &k_wm,  &kap, sizeof(kap), Bb * (Hp / 16U) * 128U, 128U);
                        jko_gpu_flush_sync(gpu, &ns_w);
                    }
                    bool ok75 = (e_dir < 1.5e-3 && e_tk < 1.5e-3);
                    printf("  [ORACLE 75] Wave 11A MLA Prefill WMMA16 (16Hx16): dir=%.2e tk=%.2e (B=512: %.2f->%.2f ms, %.2fx) [%s]\n",
                           e_dir, e_tk, ns_r * 1e-6, ns_w * 1e-6, (double)ns_r / (double)(ns_w ? ns_w : 1), ok75 ? "PASS" : "FAIL");
                    if (!ok75) fails++;
                    braid_hsa_free(q512); braid_hsa_free(o512); braid_hsa_free(kr512); braid_hsa_free(kc512);
                    jko_gpu_free(gpu, qb); jko_gpu_free(gpu, kr); jko_gpu_free(gpu, kc); jko_gpu_free(gpu, tk);
                    jko_gpu_free(gpu, sk); jko_gpu_free(gpu, o_ref); jko_gpu_free(gpu, o_wm);
                }

                // Oracle 76: Wave 11C Single-Tok LDS-LUT MoE GU+SwiGLU (IQ2_XXS, IQ2_XS) vs Wave 7 f16x
                {
                    typedef struct { uint64_t gp[8], up[8], dp[8]; float w[8]; } mptrs11_t;
                    const char *qn[2] = { "iq2xxs", "iq2xs" };
                    const size_t bszs[2] = { 66, 74 };
                    uint32_t Mm = 148, Km = 768;
                    uint16_t *xh = jko_gpu_alloc_uma(gpu, (size_t)Km * 2);
                    uint16_t *m_ref = jko_gpu_alloc_uma(gpu, 3ULL * Mm * 2);
                    uint16_t *m_lds = jko_gpu_alloc_uma(gpu, 3ULL * Mm * 2);
                    mptrs11_t *mp = jko_gpu_alloc_uma(gpu, sizeof(mptrs11_t));
                    for (uint32_t i = 0; i < Km; i++) xh[i] = f32_to_fp16(((float)(int)(xrng() % 2001) - 1000.0f) * 0.002f);
                    double errs[2] = {0};
                    for (int qi = 0; qi < 2; qi++) {
                        size_t esz = (size_t)Mm * (Km / 256U) * bszs[qi];
                        uint8_t *Wg = jko_gpu_alloc_uma(gpu, 3ULL * esz);
                        uint8_t *Wu = jko_gpu_alloc_uma(gpu, 3ULL * esz);
                        for (size_t i = 0; i < 3ULL * esz; i++) { Wg[i] = (uint8_t)(xrng() & 0xFF); Wu[i] = (uint8_t)(xrng() & 0xFF); }
                        for (uint32_t ex = 0; ex < 3; ex++) {
                            for (uint32_t r = 0; r < Mm; r++) for (uint32_t bi = 0; bi < Km / 256U; bi++) {
                                uint16_t d = 0x2800;
                                memcpy(Wg + ((size_t)ex * Mm + r) * (Km / 256U) * bszs[qi] + (size_t)bi * bszs[qi], &d, 2);
                                memcpy(Wu + ((size_t)ex * Mm + r) * (Km / 256U) * bszs[qi] + (size_t)bi * bszs[qi], &d, 2);
                            }
                            mp->gp[ex] = (uint64_t)(uintptr_t)(Wg + (size_t)ex * esz);
                            mp->up[ex] = (uint64_t)(uintptr_t)(Wu + (size_t)ex * esz);
                        }
                        char nref[64], nlds[64];
                        snprintf(nref, sizeof(nref), "ds41_moe_gu_swiglu_%s_f16x_w32", qn[qi]);
                        snprintf(nlds, sizeof(nlds), "ds41_moe_gu_swiglu_%s_lds_f16x_w32", qn[qi]);
                        jko_kernel_t kref, klds;
                        jko_gpu_get_kernel(gpu, nref, &kref);
                        jko_gpu_get_kernel(gpu, nlds, &klds);
                        struct __attribute__((packed)) { uint64_t pt, x, m, l; uint32_t M, K, ne; float lim; } k1 = {
                            (uint64_t)(uintptr_t)mp, (uint64_t)(uintptr_t)xh, (uint64_t)(uintptr_t)m_ref,
                            (uint64_t)(uintptr_t)d_luts, Mm, Km, 3U, 10.0f
                        };
                        jko_gpu_enqueue(gpu, &kref, &k1, sizeof(k1), 3U * ((Mm + 3U) / 4U) * 128U, 128U);
                        k1.m = (uint64_t)(uintptr_t)m_lds;
                        jko_gpu_enqueue(gpu, &klds, &k1, sizeof(k1), 3U * ((Mm + 15U) / 16U) * 128U, 128U);
                        jko_gpu_flush_sync(gpu, NULL);
                        for (uint32_t i = 0; i < 3U * Mm; i++) errs[qi] = fmax(errs[qi], fabs((double)fp16_to_f32(m_lds[i]) - (double)fp16_to_f32(m_ref[i])));
                        jko_gpu_free(gpu, Wg); jko_gpu_free(gpu, Wu);
                    }
                    bool ok76 = (errs[0] < 1e-6 && errs[1] < 1e-6);
                    printf("  [ORACLE 76] Wave 11C LDS-LUT MoE GU (16r/WG)    : iq2=%.2e iq2xs=%.2e [%s]\n", errs[0], errs[1], ok76 ? "PASS" : "FAIL");
                    if (!ok76) fails++;
                    jko_gpu_free(gpu, xh); jko_gpu_free(gpu, m_ref); jko_gpu_free(gpu, m_lds); jko_gpu_free(gpu, mp);
                }

                // Oracle 77 & 78: Wave 11C Native B<=7 (IQ1_M, IQ2_XXS, IQ2_XS) & LDS-LUT b2/b3 GU+Down vs Wave 7!
                {
                    const char *qn[3] = { "iq1m", "iq2xxs", "iq2xs" };
                    const size_t bszs[3] = { 56, 66, 74 };
                    uint32_t Mm = 148, Km = 768, B7 = 7, mask7 = 0x7DU; // bits {0,2,3,4,5,6}
                    uint16_t *x7 = jko_gpu_alloc_uma(gpu, (size_t)B7 * Km * 2);
                    uint16_t *m_ref = jko_gpu_alloc_uma(gpu, (size_t)B7 * Mm * 2);
                    uint16_t *m_b7  = jko_gpu_alloc_uma(gpu, (size_t)B7 * Mm * 2);
                    float *y_ref = jko_gpu_alloc_uma(gpu, (size_t)B7 * Mm * 4);
                    float *y_b7  = jko_gpu_alloc_uma(gpu, (size_t)B7 * Mm * 4);
                    for (size_t i = 0; i < (size_t)B7 * Km; i++) x7[i] = f32_to_fp16(((float)(int)(xrng() % 2001) - 1000.0f) * 0.002f);
                    float ww[7] = { 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f };
                    double e_gu7 = 0.0, e_dn7 = 0.0, e_b23 = 0.0;
                    for (int qi = 0; qi < 3; qi++) {
                        size_t esz = (size_t)Mm * (Km / 256U) * bszs[qi];
                        uint8_t *Wg = jko_gpu_alloc_uma(gpu, esz), *Wu = jko_gpu_alloc_uma(gpu, esz);
                        for (size_t i = 0; i < esz; i++) { Wg[i] = (uint8_t)(xrng() & 0xFF); Wu[i] = (uint8_t)(xrng() & 0xFF); }
                        if (qi > 0) for (uint32_t r = 0; r < Mm; r++) for (uint32_t bi = 0; bi < Km / 256U; bi++) {
                            uint16_t d = 0x2800;
                            memcpy(Wg + ((size_t)r * (Km / 256U) + bi) * bszs[qi], &d, 2);
                            memcpy(Wu + ((size_t)r * (Km / 256U) + bi) * bszs[qi], &d, 2);
                        }
                        char n_g5[64], n_g7[64], n_d5[64], n_d7[64];
                        snprintf(n_g5, sizeof(n_g5), "ds41_gemm_gu_swiglu_%s_b5_f16x_w32", qn[qi]);
                        snprintf(n_g7, sizeof(n_g7), "ds41_gemm_gu_swiglu_%s_b7_f16x_w32", qn[qi]);
                        snprintf(n_d5, sizeof(n_d5), "ds41_gemm_%s_b5_f16x_w32", qn[qi]);
                        snprintf(n_d7, sizeof(n_d7), "ds41_gemm_%s_b7_f16x_w32", qn[qi]);
                        jko_kernel_t kg5, kg7, kd5, kd7;
                        jko_gpu_get_kernel(gpu, n_g5, &kg5); jko_gpu_get_kernel(gpu, n_g7, &kg7);
                        jko_gpu_get_kernel(gpu, n_d5, &kd5); jko_gpu_get_kernel(gpu, n_d7, &kd7);
                        uint32_t g4m = ((Mm + 3U) / 4U) * 128U, g16m = ((Mm + 15U) / 16U) * 128U;
                        memset(m_ref, 0, (size_t)B7 * Mm * 2); memset(m_b7, 0, (size_t)B7 * Mm * 2);
                        struct __attribute__((packed)) { uint64_t Wg, Wu, x, m, l; uint32_t M, K, mask; float lim; } kga = {
                            (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)Wu, (uint64_t)(uintptr_t)x7, (uint64_t)(uintptr_t)m_ref,
                            (uint64_t)(uintptr_t)d_luts, Mm, Km, mask7 & 31U, 10.0f
                        };
                        jko_gpu_enqueue(gpu, &kg5, &kga, sizeof(kga), g4m, 128U);
                        kga.x = (uint64_t)(uintptr_t)(x7 + 5ULL * Km); kga.m = (uint64_t)(uintptr_t)(m_ref + 5ULL * Mm); kga.mask = 3U;
                        jko_gpu_enqueue(gpu, &kg5, &kga, sizeof(kga), g4m, 128U);
                        kga.x = (uint64_t)(uintptr_t)x7; kga.m = (uint64_t)(uintptr_t)m_b7; kga.mask = mask7;
                        jko_gpu_enqueue(gpu, &kg7, &kga, sizeof(kga), (qi == 0) ? g4m : g16m, 128U);
                        jko_gpu_flush_sync(gpu, NULL);
                        for (uint32_t b = 0; b < B7; b++) if (mask7 & (1U << b))
                            for (uint32_t r = 0; r < Mm; r++)
                                e_gu7 = fmax(e_gu7, fabs((double)fp16_to_f32(m_b7[(size_t)b * Mm + r]) - (double)fp16_to_f32(m_ref[(size_t)b * Mm + r])));

                        memset(y_ref, 0, (size_t)B7 * Mm * 4); memset(y_b7, 0, (size_t)B7 * Mm * 4);
                        struct __attribute__((packed)) { uint64_t W, x, y, l; uint32_t M, K, mask; float w0,w1,w2,w3,w4; uint32_t add; } kd5a = {
                            (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)x7, (uint64_t)(uintptr_t)y_ref, (uint64_t)(uintptr_t)d_luts,
                            Mm, Km, mask7 & 31U, ww[0], ww[1], ww[2], ww[3], ww[4], 0U
                        };
                        jko_gpu_enqueue(gpu, &kd5, &kd5a, sizeof(kd5a), g4m, 128U);
                        kd5a.x = (uint64_t)(uintptr_t)(x7 + 5ULL * Km); kd5a.y = (uint64_t)(uintptr_t)(y_ref + 5ULL * Mm);
                        kd5a.mask = 3U; kd5a.w0 = ww[5]; kd5a.w1 = ww[6];
                        jko_gpu_enqueue(gpu, &kd5, &kd5a, sizeof(kd5a), g4m, 128U);
                        struct __attribute__((packed)) { uint64_t W, x, y, l; uint32_t M, K, mask; float w0,w1,w2,w3,w4,w5,w6; uint32_t add; } kd7a = {
                            (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)x7, (uint64_t)(uintptr_t)y_b7, (uint64_t)(uintptr_t)d_luts,
                            Mm, Km, mask7, ww[0], ww[1], ww[2], ww[3], ww[4], ww[5], ww[6], 0U
                        };
                        jko_gpu_enqueue(gpu, &kd7, &kd7a, sizeof(kd7a), (qi == 0) ? g4m : g16m, 128U);
                        jko_gpu_flush_sync(gpu, NULL);
                        for (uint32_t b = 0; b < B7; b++) if (mask7 & (1U << b))
                            for (uint32_t r = 0; r < Mm; r++)
                                e_dn7 = fmax(e_dn7, fabs((double)y_b7[(size_t)b * Mm + r] - (double)y_ref[(size_t)b * Mm + r]));

                        // Oracle 78 check for IQ2_XXS & IQ2_XS b2/b3 LDS-LUT GU & Down
                        if (qi > 0) {
                            char nb2g_r[64], nb2g_l[64], nb3g_r[64], nb3g_l[64], nb2d_r[64], nb2d_l[64], nb3d_r[64], nb3d_l[64];
                            snprintf(nb2g_r, 64, "ds41_gemm_gu_swiglu_%s_b2_f16x_w32", qn[qi]);
                            snprintf(nb2g_l, 64, "ds41_gemm_gu_swiglu_%s_b2_lds_f16x_w32", qn[qi]);
                            snprintf(nb3g_r, 64, "ds41_gemm_gu_swiglu_%s_b3_f16x_w32", qn[qi]);
                            snprintf(nb3g_l, 64, "ds41_gemm_gu_swiglu_%s_b3_lds_f16x_w32", qn[qi]);
                            snprintf(nb2d_r, 64, "ds41_gemm_%s_b2_f16x_w32", qn[qi]);
                            snprintf(nb2d_l, 64, "ds41_gemm_%s_b2_lds_f16x_w32", qn[qi]);
                            snprintf(nb3d_r, 64, "ds41_gemm_%s_b3_f16x_w32", qn[qi]);
                            snprintf(nb3d_l, 64, "ds41_gemm_%s_b3_lds_f16x_w32", qn[qi]);
                            jko_kernel_t kg2r, kg2l, kg3r, kg3l, kd2r, kd2l, kd3r, kd3l;
                            jko_gpu_get_kernel(gpu, nb2g_r, &kg2r); jko_gpu_get_kernel(gpu, nb2g_l, &kg2l);
                            jko_gpu_get_kernel(gpu, nb3g_r, &kg3r); jko_gpu_get_kernel(gpu, nb3g_l, &kg3l);
                            jko_gpu_get_kernel(gpu, nb2d_r, &kd2r); jko_gpu_get_kernel(gpu, nb2d_l, &kd2l);
                            jko_gpu_get_kernel(gpu, nb3d_r, &kd3r); jko_gpu_get_kernel(gpu, nb3d_l, &kd3l);
                            struct __attribute__((packed)) { uint64_t Wg,Wu,x0,x1,m0,m1,l; uint32_t M,K; float lim; } k2g = {
                                (uint64_t)(uintptr_t)Wg,(uint64_t)(uintptr_t)Wu,(uint64_t)(uintptr_t)x7,(uint64_t)(uintptr_t)(x7+2ULL*Km),
                                (uint64_t)(uintptr_t)m_ref,(uint64_t)(uintptr_t)(m_ref+Mm),(uint64_t)(uintptr_t)d_luts,Mm,Km,10.0f
                            };
                            jko_gpu_enqueue(gpu, &kg2r, &k2g, sizeof(k2g), g4m, 128U);
                            k2g.m0 = (uint64_t)(uintptr_t)m_b7; k2g.m1 = (uint64_t)(uintptr_t)(m_b7+Mm);
                            jko_gpu_enqueue(gpu, &kg2l, &k2g, sizeof(k2g), g16m, 128U);
                            jko_gpu_flush_sync(gpu, NULL);
                            for (uint32_t i = 0; i < 2U * Mm; i++) e_b23 = fmax(e_b23, fabs((double)fp16_to_f32(m_b7[i]) - (double)fp16_to_f32(m_ref[i])));

                            struct __attribute__((packed)) { uint64_t Wg,Wu,x0,x1,x2,m0,m1,m2,l; uint32_t M,K; float lim; } k3g = {
                                (uint64_t)(uintptr_t)Wg,(uint64_t)(uintptr_t)Wu,(uint64_t)(uintptr_t)x7,(uint64_t)(uintptr_t)(x7+Km),(uint64_t)(uintptr_t)(x7+3ULL*Km),
                                (uint64_t)(uintptr_t)m_ref,(uint64_t)(uintptr_t)(m_ref+Mm),(uint64_t)(uintptr_t)(m_ref+2ULL*Mm),(uint64_t)(uintptr_t)d_luts,Mm,Km,10.0f
                            };
                            jko_gpu_enqueue(gpu, &kg3r, &k3g, sizeof(k3g), g4m, 128U);
                            k3g.m0 = (uint64_t)(uintptr_t)m_b7; k3g.m1 = (uint64_t)(uintptr_t)(m_b7+Mm); k3g.m2 = (uint64_t)(uintptr_t)(m_b7+2ULL*Mm);
                            jko_gpu_enqueue(gpu, &kg3l, &k3g, sizeof(k3g), g16m, 128U);
                            jko_gpu_flush_sync(gpu, NULL);
                            for (uint32_t i = 0; i < 3U * Mm; i++) e_b23 = fmax(e_b23, fabs((double)fp16_to_f32(m_b7[i]) - (double)fp16_to_f32(m_ref[i])));

                            struct __attribute__((packed)) { uint64_t W,x0,x1,y0,y1,l; uint32_t M,K; float w0,w1; uint32_t add; } k2d = {
                                (uint64_t)(uintptr_t)Wg,(uint64_t)(uintptr_t)x7,(uint64_t)(uintptr_t)(x7+2ULL*Km),
                                (uint64_t)(uintptr_t)y_ref,(uint64_t)(uintptr_t)(y_ref+Mm),(uint64_t)(uintptr_t)d_luts,Mm,Km,ww[0],ww[2],0U
                            };
                            jko_gpu_enqueue(gpu, &kd2r, &k2d, sizeof(k2d), g4m, 128U);
                            k2d.y0 = (uint64_t)(uintptr_t)y_b7; k2d.y1 = (uint64_t)(uintptr_t)(y_b7+Mm);
                            jko_gpu_enqueue(gpu, &kd2l, &k2d, sizeof(k2d), g16m, 128U);
                            jko_gpu_flush_sync(gpu, NULL);
                            for (uint32_t i = 0; i < 2U * Mm; i++) e_b23 = fmax(e_b23, fabs((double)y_b7[i] - (double)y_ref[i]));

                            struct __attribute__((packed)) { uint64_t W,x0,x1,x2,y0,y1,y2,l; uint32_t M,K; float w0,w1,w2; uint32_t add; } k3d = {
                                (uint64_t)(uintptr_t)Wg,(uint64_t)(uintptr_t)x7,(uint64_t)(uintptr_t)(x7+Km),(uint64_t)(uintptr_t)(x7+3ULL*Km),
                                (uint64_t)(uintptr_t)y_ref,(uint64_t)(uintptr_t)(y_ref+Mm),(uint64_t)(uintptr_t)(y_ref+2ULL*Mm),(uint64_t)(uintptr_t)d_luts,Mm,Km,ww[0],ww[1],ww[3],0U
                            };
                            jko_gpu_enqueue(gpu, &kd3r, &k3d, sizeof(k3d), g4m, 128U);
                            k3d.y0 = (uint64_t)(uintptr_t)y_b7; k3d.y1 = (uint64_t)(uintptr_t)(y_b7+Mm); k3d.y2 = (uint64_t)(uintptr_t)(y_b7+2ULL*Mm);
                            jko_gpu_enqueue(gpu, &kd3l, &k3d, sizeof(k3d), g16m, 128U);
                            jko_gpu_flush_sync(gpu, NULL);
                            for (uint32_t i = 0; i < 3U * Mm; i++) e_b23 = fmax(e_b23, fabs((double)y_b7[i] - (double)y_ref[i]));
                        }
                        jko_gpu_free(gpu, Wg); jko_gpu_free(gpu, Wu);
                    }
                    bool ok77 = (e_gu7 < 1e-5 && e_dn7 < 1e-5 && e_b23 < 1e-5);
                    printf("  [ORACLE 77] Wave 11C IQ* b7 & b2/b3 LDS-LUT     : gu7=%.2e dn7=%.2e b23=%.2e [%s]\n",
                           e_gu7, e_dn7, e_b23, ok77 ? "PASS" : "FAIL");
                    if (!ok77) fails++;
                    jko_gpu_free(gpu, x7); jko_gpu_free(gpu, m_ref); jko_gpu_free(gpu, m_b7);
                    jko_gpu_free(gpu, y_ref); jko_gpu_free(gpu, y_b7);
                }

                // Oracle 78: Wave 11B-2 Fused Q5_K GU+SwiGLU B<=7 (Generic GGUF shared expert!)
                {
                    jko_kernel_t kq5gu7;
                    jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_gu_swiglu_b7_w32", &kq5gu7);
                    uint32_t M5 = 128, K5 = 512, B57 = 7;
                    size_t rb5 = (size_t)(K5 / 256U) * 176ULL;
                    uint8_t *Wg5 = jko_gpu_alloc_uma(gpu, (size_t)M5 * rb5);
                    uint8_t *Wu5 = jko_gpu_alloc_uma(gpu, (size_t)M5 * rb5);
                    for (uint32_t r = 0; r < M5; r++) for (uint32_t bi = 0; bi < K5 / 256U; bi++) {
                        uint8_t *bg = Wg5 + (size_t)r * rb5 + (size_t)bi * 176ULL;
                        uint8_t *bu = Wu5 + (size_t)r * rb5 + (size_t)bi * 176ULL;
                        uint16_t d = f32_to_fp16(0.01f), dm = f32_to_fp16(0.005f);
                        memcpy(bg, &d, 2); memcpy(bg + 2, &dm, 2);
                        memcpy(bu, &d, 2); memcpy(bu + 2, &dm, 2);
                        for (int i = 4; i < 176; i++) { bg[i] = (uint8_t)(xrng() & 0xFF); bu[i] = (uint8_t)(xrng() & 0xFF); }
                    }
                    float *ym5 = jko_gpu_alloc_uma(gpu, (size_t)B57 * M5 * 4);
                    struct __attribute__((packed)) { uint64_t Wg, Wu, x, mid; uint32_t M, K, B; float lim; } kga5 = {
                        (uint64_t)(uintptr_t)Wg5, (uint64_t)(uintptr_t)Wu5, (uint64_t)(uintptr_t)xd, (uint64_t)(uintptr_t)ym5, M5, K5, B57, 10.0f
                    };
                    jko_gpu_enqueue(gpu, &kq5gu7, &kga5, sizeof(kga5), ((M5 + 3U) / 4U) * 128U, 128U);
                    jko_gpu_flush_sync(gpu, NULL);
                    double e_q5g7 = 0.0;
                    for (uint32_t b = 0; b < B57; b++) for (uint32_t r = 0; r < M5; r++) {
                        double g = ref_dot_q5k(Wg5 + (size_t)r * rb5, xd + (size_t)b * K5, (int)K5);
                        double u = ref_dot_q5k(Wu5 + (size_t)r * rb5, xd + (size_t)b * K5, (int)K5);
                        double gc = g > 10.0 ? 10.0 : g;
                        double uc = u > 10.0 ? 10.0 : (u < -10.0 ? -10.0 : u);
                        double want = (gc / (1.0 + exp(-gc))) * uc;
                        e_q5g7 = fmax(e_q5g7, fabs((double)ym5[(size_t)b * M5 + r] - want));
                    }
                    bool ok78 = (e_q5g7 < 5e-4);
                    printf("  [ORACLE 78] Wave 11B-2 Q5_K GU+SwiGLU (B=7)     : err=%.2e [%s]\n", e_q5g7, ok78 ? "PASS" : "FAIL");
                    if (!ok78) fails++;
                    jko_gpu_free(gpu, Wg5); jko_gpu_free(gpu, Wu5); jko_gpu_free(gpu, ym5);
                }

                jko_gpu_free(gpu, Wd); jko_gpu_free(gpu, xd); jko_gpu_free(gpu, xd_h); jko_gpu_free(gpu, yd);
            }
        }

        jko_gpu_free(gpu, Wmx); jko_gpu_free(gpu, x5); jko_gpu_free(gpu, y5);
    }

    // 8. Live Silicon Bandwidth Test of 6-Expert DeepSeek-V4.1 MoE Layer on gfx1151!
    {
        jko_kernel_t k_iq1, k_iq2, k_q5, k_q5v2;
        jko_gpu_get_kernel(gpu, "ds41_gemv_iq1m_w32", &k_iq1);
        jko_gpu_get_kernel(gpu, "ds41_gemv_iq2xxs_w32", &k_iq2);
        jko_gpu_get_kernel(gpu, "ds41_gemv_q5k_w32", &k_q5);
        jko_gpu_get_kernel(gpu, "ds41_gemv_q5k_v2_w32", &k_q5v2);
        uint32_t Mb = 5120, Kb = 2304; // exact ffn_down_exps shape!
        size_t sz1 = (size_t)Mb * (Kb / 256) * 56;
        size_t sz2 = (size_t)Mb * (Kb / 256) * 66;
        size_t sz5 = (size_t)Mb * (Kb / 256) * 176;
        // Allocate 16 copies (~64+ MiB) to exceed 32 MiB MALL for honest DRAM BW!
        void *W1 = braid_hsa_alloc_tier1_coarse(sz1 * 16);
        void *W2 = braid_hsa_alloc_tier1_coarse(sz2 * 16);
        void *W5 = braid_hsa_alloc_tier1_coarse(sz5 * 8);
        float *yb = jko_gpu_alloc_uma(gpu, Mb * 4);
        memset(W1, 0x22, sz1 * 16);
        memset(W2, 0x22, sz2 * 16);
        memset(W5, 0x22, sz5 * 8);
        uint32_t gb = ((Mb + 3) / 4) * 128;

        // Warmup once to flush CPU memset cache lines, then measure steady-state parallel GPU dispatches (barrier=false)!
        uint64_t ns1 = 0, ns2 = 0, ns5 = 0, ns5v2 = 0;
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i < 16; i++) {
                ka_iq_t ka = { (uint64_t)(uintptr_t)((uint8_t*)W1 + i*sz1), (uint64_t)(uintptr_t)x,
                               (uint64_t)(uintptr_t)yb, (uint64_t)(uintptr_t)d_luts, Mb, Kb, 1.0f, 0 };
                jko_gpu_enqueue_ex(gpu, &k_iq1, &ka, sizeof(ka), gb, 128, false);
            }
            jko_gpu_flush_sync(gpu, &ns1);

            for (int i = 0; i < 16; i++) {
                ka_iq_t ka = { (uint64_t)(uintptr_t)((uint8_t*)W2 + i*sz2), (uint64_t)(uintptr_t)x,
                               (uint64_t)(uintptr_t)yb, (uint64_t)(uintptr_t)d_luts, Mb, Kb, 1.0f, 0 };
                jko_gpu_enqueue_ex(gpu, &k_iq2, &ka, sizeof(ka), gb, 128, false);
            }
            jko_gpu_flush_sync(gpu, &ns2);

            for (int i = 0; i < 8; i++) {
                ka_gemv_t ka = { (uint64_t)(uintptr_t)((uint8_t*)W5 + i*sz5), (uint64_t)(uintptr_t)x,
                                 (uint64_t)(uintptr_t)yb, Mb, Kb, 1.0f, 0 };
                jko_gpu_enqueue_ex(gpu, &k_q5, &ka, sizeof(ka), gb, 128, false);
            }
            jko_gpu_flush_sync(gpu, &ns5);

            for (int i = 0; i < 8; i++) {
                ka_gemv_t ka = { (uint64_t)(uintptr_t)((uint8_t*)W5 + i*sz5), (uint64_t)(uintptr_t)x,
                                 (uint64_t)(uintptr_t)yb, Mb, Kb, 1.0f, 0 };
                jko_gpu_enqueue_ex(gpu, &k_q5v2, &ka, sizeof(ka), gb, 128, false);
            }
            jko_gpu_flush_sync(gpu, &ns5v2);
        }

        printf("------------------------------------------------------------------------\n");
        printf("  Live Tier-1 GTT UMA Expert GEMV Speed (5120x2304, >32 MiB MALL):\n");
        printf("    IQ1_M   expert GEMV : %6.1f GB/s  (%.3f ms/mat)\n", (double)(sz1 * 16) / (double)ns1, (double)ns1 / 16e6);
        printf("    IQ2_XXS expert GEMV : %6.1f GB/s  (%.3f ms/mat)\n", (double)(sz2 * 16) / (double)ns2, (double)ns2 / 16e6);
        printf("    Q5_K v1 shared GEMV : %6.1f GB/s  (%.3f ms/mat)\n", (double)(sz5 * 8)  / (double)ns5, (double)ns5 / 8e6);
        printf("    Q5_K v2 shared GEMV : %6.1f GB/s  (%.3f ms/mat)\n", (double)(sz5 * 8)  / (double)ns5v2, (double)ns5v2 / 8e6);

        braid_hsa_free(W1); braid_hsa_free(W2); braid_hsa_free(W5);
        jko_gpu_free(gpu, yb);
    }

    // 79-80. Wave 12A: GPU-side Q8_128 TP AllReduce pack & symmetric unpack+sum oracles!
    {
        jko_kernel_t k_pk, k_un;
        jko_gpu_get_kernel(gpu, "ds41_tp_pack_q8_w32", &k_pk);
        jko_gpu_get_kernel(gpu, "ds41_tp_unpack_sum_q8_w32", &k_un);
        uint32_t B = 7, D = 5120, n = B * D, nb = n / 128U;
        size_t qbytes = (size_t)nb * 132ULL;
        float   *a   = jko_gpu_alloc_uma(gpu, (size_t)n * 4);
        float   *b   = jko_gpu_alloc_uma(gpu, (size_t)n * 4);
        float   *out = jko_gpu_alloc_uma(gpu, (size_t)n * 4);
        uint8_t *qa  = jko_gpu_alloc_uma(gpu, qbytes);
        uint8_t *qb  = jko_gpu_alloc_uma(gpu, qbytes);
        for (uint32_t i = 0; i < n; i++) {
            a[i] = ((float)(int)(xrng() % 2001) - 1000.0f) * 0.004f;
            b[i] = ((float)(int)(xrng() % 2001) - 1000.0f) * 0.004f;
        }
        // Inject an exact all-zero block to verify 0-division safety!
        for (uint32_t i = 0; i < 128; i++) { a[128 + i] = 0.0f; b[128 + i] = 0.0f; }

        struct __attribute__((packed)) { uint64_t s, d; uint32_t nb; } kp1 = { (uint64_t)(uintptr_t)a, (uint64_t)(uintptr_t)qa, nb };
        struct __attribute__((packed)) { uint64_t s, d; uint32_t nb; } kp2 = { (uint64_t)(uintptr_t)b, (uint64_t)(uintptr_t)qb, nb };
        struct __attribute__((packed)) { uint64_t pa, pb, dst; uint32_t nb; } ku = {
            (uint64_t)(uintptr_t)qa, (uint64_t)(uintptr_t)qb, (uint64_t)(uintptr_t)out, nb
        };
        uint32_t grid = ((nb + 3U) / 4U) * 128U;
        jko_gpu_enqueue_ex(gpu, &k_pk, &kp1, sizeof(kp1), grid, 128U, false);
        jko_gpu_enqueue_ex(gpu, &k_pk, &kp2, sizeof(kp2), grid, 128U, false);
        jko_gpu_enqueue_ex(gpu, &k_un, &ku,  sizeof(ku),  grid, 128U, true);
        jko_gpu_flush_sync(gpu, NULL);

        double max_pack_err = 0.0, max_sum_err = 0.0;
        int nans = 0;
        for (uint32_t blk = 0; blk < nb; blk++) {
            float sca = 0.0f, scb = 0.0f;
            memcpy(&sca, qa + (size_t)blk * 132, 4);
            memcpy(&scb, qb + (size_t)blk * 132, 4);
            const int8_t *qpa = (const int8_t *)(qa + (size_t)blk * 132 + 4);
            const int8_t *qpb = (const int8_t *)(qb + (size_t)blk * 132 + 4);
            for (uint32_t i = 0; i < 128; i++) {
                uint32_t idx = blk * 128 + i;
                double da = (double)qpa[i] * (double)sca;
                double db = (double)qpb[i] * (double)scb;
                max_pack_err = fmax(max_pack_err, fabs(da - (double)a[idx]));
                double ref_sum = da + db;
                if (isnan(out[idx]) || isinf(out[idx])) nans++;
                max_sum_err = fmax(max_sum_err, fabs((double)out[idx] - ref_sum));
            }
        }
        bool ok79 = (nans == 0 && max_pack_err < 0.04);
        bool ok80 = (nans == 0 && max_sum_err < 1e-5);
        printf("  [ORACLE 79] ds41_tp_pack_q8_w32       (B=7x5120) : max_err=%.2e nans=%d  [%s]\n", max_pack_err, nans, ok79 ? "PASS" : "FAIL");
        printf("  [ORACLE 80] ds41_tp_unpack_sum_q8_w32 (B=7x5120) : max_err=%.2e nans=%d  [%s]\n", max_sum_err, nans, ok80 ? "PASS" : "FAIL");
        if (!ok79) fails++;
        if (!ok80) fails++;
        jko_gpu_free(gpu, a); jko_gpu_free(gpu, b); jko_gpu_free(gpu, out);
        jko_gpu_free(gpu, qa); jko_gpu_free(gpu, qb);
    }

    // 81-87. Wave 12C v2: RDNA 3.5 INT8 WMMA (Q8_256 / Q8_64) Prefill Oracles & Live A/B Speed!
    {
        jko_kernel_t k_q256, k_q5i8, k_q5gi8, k_f32w, k_gu_1m, k_dn_1m, k_gu_xxs, k_gu_xs, k_dn_xxs, k_dn_xs;
        jko_kernel_t k_f16, k_q5f16, k_gu_xxs_f16, k_dn_xxs_f16;
        jko_gpu_get_kernel(gpu, "ds41_quant_q8_256_w32", &k_q256);
        jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_wmma32_i8_w32", &k_q5i8);
        jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_grp_wmma32_i8_w32", &k_q5gi8);
        jko_gpu_get_kernel(gpu, "ds41_gemm_f32_wmma32_tiled_w32", &k_f32w);
        jko_gpu_get_kernel(gpu, "ds41_moe_gu_swiglu_iq1m_wmma32_i8_w32", &k_gu_1m);
        jko_gpu_get_kernel(gpu, "ds41_moe_dn_scatter_iq1m_wmma32_i8_w32", &k_dn_1m);
        jko_gpu_get_kernel(gpu, "ds41_moe_gu_swiglu_iq2xxs_wmma32_i8_w32", &k_gu_xxs);
        jko_gpu_get_kernel(gpu, "ds41_moe_gu_swiglu_iq2xs_wmma32_i8_w32", &k_gu_xs);
        jko_gpu_get_kernel(gpu, "ds41_moe_dn_scatter_iq2xxs_wmma32_i8_w32", &k_dn_xxs);
        jko_gpu_get_kernel(gpu, "ds41_moe_dn_scatter_iq2xs_wmma32_i8_w32", &k_dn_xs);
        jko_gpu_get_kernel(gpu, "ds41_f32_to_f16_w32", &k_f16);
        jko_gpu_get_kernel(gpu, "ds41_gemm_q5k_wmma64_f16_w32", &k_q5f16);
        jko_gpu_get_kernel(gpu, "ds41_moe_gu_swiglu_iq2xxs_wmma32_f16_w32", &k_gu_xxs_f16);
        jko_gpu_get_kernel(gpu, "ds41_moe_dn_scatter_iq2xxs_wmma32_f16_w32", &k_dn_xxs_f16);

        // Oracle 81 + 82: ds41_quant_q8_256_w32 & ds41_gemm_q5k_wmma32_i8_w32 (B=73, M=192, K=512)
        uint32_t B = 73, M = 192, K = 512, nb = K / 256U;
        size_t w5_sz = (size_t)M * nb * 176ULL;
        float    *xf  = jko_gpu_alloc_uma(gpu, (size_t)B * K * 4);
        int8_t   *xi8 = jko_gpu_alloc_uma(gpu, (size_t)B * K);
        float    *xsc = jko_gpu_alloc_uma(gpu, (size_t)nb * B * 4);
        uint16_t *xsm = jko_gpu_alloc_uma(gpu, (size_t)B * (K / 32U) * 2);
        uint8_t  *W5  = jko_gpu_alloc_uma(gpu, w5_sz);
        float    *yo  = jko_gpu_alloc_uma(gpu, (size_t)B * M * 4);
        for (uint32_t i = 0; i < B * K; i++) xf[i] = ((float)(int)(xrng() % 2001) - 1000.0f) * 0.002f;
        for (size_t bi = 0; bi < w5_sz / 176; bi++) {
            uint8_t *p = W5 + bi * 176;
            uint16_t d = 0x2900, dm = 0x2500;
            memcpy(p, &d, 2); memcpy(p + 2, &dm, 2);
            for (int k = 4; k < 176; k++) p[k] = (uint8_t)(xrng() & 0xFF);
        }
        struct __attribute__((packed)) { uint64_t s, di, ds, dm; uint32_t B, K, ws; } kq = {
            (uint64_t)(uintptr_t)xf, (uint64_t)(uintptr_t)xi8, (uint64_t)(uintptr_t)xsc, (uint64_t)(uintptr_t)xsm, B, K, 1U
        };
        uint32_t qgrid = ((B * nb + 3U) / 4U) * 128U;
        jko_gpu_enqueue_ex(gpu, &k_q256, &kq, sizeof(kq), qgrid, 128U, true);
        struct __attribute__((packed)) { uint64_t W, xi, xs, xm, y; uint32_t M, K, B; float sc; uint32_t af; } kg5 = {
            (uint64_t)(uintptr_t)W5, (uint64_t)(uintptr_t)xi8, (uint64_t)(uintptr_t)xsc, (uint64_t)(uintptr_t)xsm,
            (uint64_t)(uintptr_t)yo, M, K, B, 0.75f, 0U
        };
        uint32_t g5 = ((M + 63U) / 64U) * ((B + 31U) / 32U) * 128U;
        jko_gpu_enqueue_ex(gpu, &k_q5i8, &kg5, sizeof(kg5), g5, 128U, true);
        jko_gpu_flush_sync(gpu, NULL);

        double max_qerr = 0.0, max_sum_err = 0.0, sum_g5_e2 = 0.0, sum_g5_r2 = 0.0, sum_g5_qe2 = 0.0;
        int nans = 0;
        float *xf_dq = malloc((size_t)B * K * sizeof(float));
        for (uint32_t b = 0; b < B; b++) {
            for (uint32_t bi = 0; bi < nb; bi++) {
                float sc = xsc[(size_t)bi * B + b];
                for (uint32_t j = 0; j < 8; j++) {
                    double rsum = 0.0;
                    for (uint32_t k = 0; k < 32; k++) {
                        size_t idx = (size_t)b * K + bi * 256 + j * 32 + k;
                        double v = (double)xf[idx];
                        float dq = (float)xi8[idx] * sc;
                        xf_dq[idx] = dq;
                        rsum += v;
                        max_qerr = fmax(max_qerr, fabs((double)dq - v));
                    }
                    double got_s = (double)fp16_to_f32(xsm[(size_t)b * (K / 32U) + bi * 8 + j]);
                    max_sum_err = fmax(max_sum_err, fabs(got_s - rsum));
                }
            }
            for (uint32_t r = 0; r < M; r++) {
                double ref = 0.75 * ref_dot_q5k(W5 + (size_t)r * nb * 176ULL, xf + (size_t)b * K, (int)K);
                double refq = 0.75 * ref_dot_q5k(W5 + (size_t)r * nb * 176ULL, xf_dq + (size_t)b * K, (int)K);
                float got = yo[(size_t)b * M + r];
                if (isnan(got) || isinf(got)) nans++;
                double e = (double)got - ref;
                double eq = (double)got - refq;
                sum_g5_e2 += e * e; sum_g5_r2 += ref * ref; sum_g5_qe2 += eq * eq;
            }
        }
        free(xf_dq);
        double g5_rms_rel = sqrt(sum_g5_e2 / (sum_g5_r2 + 1e-12));
        double g5_qrms_rel = sqrt(sum_g5_qe2 / (sum_g5_r2 + 1e-12));
        kg5.af = 1U;
        jko_gpu_enqueue_ex(gpu, &k_q5i8, &kg5, sizeof(kg5), g5, 128U, true);
        jko_gpu_flush_sync(gpu, NULL);
        double add_e2 = 0.0;
        for (uint32_t b = 0; b < B; b++) {
            for (uint32_t r = 0; r < M; r++) {
                double ref2 = 1.5 * ref_dot_q5k(W5 + (size_t)r * nb * 176ULL, xf + (size_t)b * K, (int)K);
                double e = (double)yo[(size_t)b * M + r] - ref2;
                add_e2 += e * e;
            }
        }
        double g5_add_rel = sqrt(add_e2 / (4.0 * sum_g5_r2 + 1e-12));
        bool ok81 = (nans == 0 && max_qerr < 0.025 && max_sum_err < 0.02);
        bool ok82 = (nans == 0 && g5_rms_rel < 0.01 && g5_qrms_rel < 0.005 && g5_add_rel < 0.01);
        printf("  [ORACLE 81] ds41_quant_q8_256_w32      (B=73,K=512): q=%.2e sum16=%.2e [%s]\n", max_qerr, max_sum_err, ok81 ? "PASS" : "FAIL");
        printf("  [ORACLE 82] ds41_gemm_q5k_wmma32_i8    (B=73,M=192): rms=%.2e qrms=%.2e add=%.2e [%s]\n", g5_rms_rel, g5_qrms_rel, g5_add_rel, ok82 ? "PASS" : "FAIL");
        if (!ok81) fails++;
        if (!ok82) fails++;

        // Oracle 83: ds41_gemm_q5k_grp_wmma32_i8_w32 (G=4, M_grp=64, K_grp=256, B=73)
        uint32_t G = 4, Mg = 64, Kg = 256, Ktot = G * Kg, Mtot = G * Mg;
        size_t wg_sz = (size_t)Mtot * (Kg / 256U) * 176ULL;
        float    *xgf  = jko_gpu_alloc_uma(gpu, (size_t)B * Ktot * 4);
        int8_t   *xgi8 = jko_gpu_alloc_uma(gpu, (size_t)B * Ktot);
        float    *xgsc = jko_gpu_alloc_uma(gpu, (size_t)(Ktot / 256U) * B * 4);
        uint16_t *xgsm = jko_gpu_alloc_uma(gpu, (size_t)B * (Ktot / 32U) * 2);
        uint8_t  *Wg5  = jko_gpu_alloc_uma(gpu, wg_sz);
        float    *ygo  = jko_gpu_alloc_uma(gpu, (size_t)B * Mtot * 4);
        for (uint32_t i = 0; i < B * Ktot; i++) xgf[i] = ((float)(int)(xrng() % 2001) - 1000.0f) * 0.002f;
        for (size_t bi = 0; bi < wg_sz / 176; bi++) {
            uint8_t *p = Wg5 + bi * 176;
            uint16_t d = 0x2900, dm = 0x2500;
            memcpy(p, &d, 2); memcpy(p + 2, &dm, 2);
            for (int k = 4; k < 176; k++) p[k] = (uint8_t)(xrng() & 0xFF);
        }
        struct __attribute__((packed)) { uint64_t s, di, ds, dm; uint32_t B, K, ws; } kqg = {
            (uint64_t)(uintptr_t)xgf, (uint64_t)(uintptr_t)xgi8, (uint64_t)(uintptr_t)xgsc, (uint64_t)(uintptr_t)xgsm, B, Ktot, 1U
        };
        jko_gpu_enqueue_ex(gpu, &k_q256, &kqg, sizeof(kqg), ((B * (Ktot / 256U) + 3U) / 4U) * 128U, 128U, true);
        struct __attribute__((packed)) { uint64_t W, xi, xs, xm, y; uint32_t G, Mg, Kg, B; float sc; } kgrp = {
            (uint64_t)(uintptr_t)Wg5, (uint64_t)(uintptr_t)xgi8, (uint64_t)(uintptr_t)xgsc, (uint64_t)(uintptr_t)xgsm,
            (uint64_t)(uintptr_t)ygo, G, Mg, Kg, B, 1.0f
        };
        jko_gpu_enqueue_ex(gpu, &k_q5gi8, &kgrp, sizeof(kgrp), ((Mtot + 63U) / 64U) * ((B + 31U) / 32U) * 128U, 128U, true);
        jko_gpu_flush_sync(gpu, NULL);
        double sum_grp_e2 = 0.0, sum_grp_r2 = 0.0;
        int nans_g = 0;
        for (uint32_t b = 0; b < B; b++) {
            for (uint32_t g = 0; g < G; g++) {
                for (uint32_t r = 0; r < Mg; r++) {
                    uint32_t row = g * Mg + r;
                    double ref = ref_dot_q5k(Wg5 + (size_t)row * (Kg / 256U) * 176ULL, xgf + (size_t)b * Ktot + (size_t)g * Kg, (int)Kg);
                    float got = ygo[(size_t)b * Mtot + row];
                    if (isnan(got) || isinf(got)) nans_g++;
                    double e = (double)got - ref;
                    sum_grp_e2 += e * e; sum_grp_r2 += ref * ref;
                }
            }
        }
        double grp_rms_rel = sqrt(sum_grp_e2 / (sum_grp_r2 + 1e-12));
        bool ok83 = (nans_g == 0 && grp_rms_rel < 0.01);
        printf("  [ORACLE 83] ds41_gemm_q5k_grp_wmma32_i8 (G=4,B=73) : rms=%.2e [%s]\n", grp_rms_rel, ok83 ? "PASS" : "FAIL");
        if (!ok83) fails++;

        // Oracles 84-87: Mega-MoE IQ2_XXS & IQ2_XS GU+SwiGLU (Q8_256 -> Q8_64) + Down+Scatter
        typedef struct __attribute__((packed)) { uint64_t a, b, c, d; uint32_t B_tile, p0, p1, p2; } w12_desc_t;
        uint32_t Em = 256, Ek = 512, Ed = 192, Btot = 40;
        float  *mx_f  = jko_gpu_alloc_uma(gpu, (size_t)Btot * Ek * 4);
        int8_t *mx_i8 = jko_gpu_alloc_uma(gpu, (size_t)Btot * Ek);
        float  *mx_sc = jko_gpu_alloc_uma(gpu, (size_t)(Ek / 256U) * Btot * 4);
        for (uint32_t i = 0; i < Btot * Ek; i++) mx_f[i] = ((float)(int)(xrng() % 2001) - 1000.0f) * 0.002f;
        struct __attribute__((packed)) { uint64_t s, di, ds, dm; uint32_t B, K, ws; } kqm = {
            (uint64_t)(uintptr_t)mx_f, (uint64_t)(uintptr_t)mx_i8, (uint64_t)(uintptr_t)mx_sc, 0ULL, Btot, Ek, 0U
        };
        jko_gpu_enqueue_ex(gpu, &k_q256, &kqm, sizeof(kqm), ((Btot * (Ek / 256U) + 3U) / 4U) * 128U, 128U, true);
        jko_gpu_flush_sync(gpu, NULL);

        uint32_t *tidx = jko_gpu_alloc_uma(gpu, 64 * 4);
        float    *twts = jko_gpu_alloc_uma(gpu, 64 * 4);
        w12_desc_t *gdesc = jko_gpu_alloc_uma(gpu, 2 * sizeof(w12_desc_t));
        w12_desc_t *ddesc = jko_gpu_alloc_uma(gpu, 2 * sizeof(w12_desc_t));
        size_t slot_b = 32ULL * Em + (Em / 64U) * 32ULL * 4ULL;
        uint8_t *mids = jko_gpu_alloc_uma(gpu, 2ULL * slot_b);
        float   *my_o = braid_hsa_alloc_tier1_coarse((size_t)Btot * Ed * 4);
        uint32_t tb[2] = { 23U, 9U };
        for (uint32_t i = 0; i < 23; i++) { tidx[i] = i; twts[i] = 0.4f + 0.02f * (float)i; }
        // Overlap tokens 0..8 across both tiles to prove race-free hardware atomicrmw fadd scatter!
        for (uint32_t i = 0; i < 9;  i++) { tidx[32 + i] = i; twts[32 + i] = 0.5f + 0.03f * (float)i; }

        // Oracles 84-89: Mega-MoE IQ1_M, IQ2_XXS & IQ2_XS GU+SwiGLU (Q8_256 -> Q8_64) + Down+Scatter
        for (int vt = 0; vt < 3; vt++) {
            size_t bsz = (vt == 0) ? 56ULL : ((vt == 1) ? 66ULL : 74ULL);
            size_t gu_sz = (size_t)Em * (Ek / 256U) * bsz;
            size_t dn_sz = (size_t)Ed * (Em / 256U) * bsz;
            uint8_t *Wg = jko_gpu_alloc_uma(gpu, gu_sz);
            uint8_t *Wu = jko_gpu_alloc_uma(gpu, gu_sz);
            uint8_t *Wd = jko_gpu_alloc_uma(gpu, dn_sz);
            for (size_t bi = 0; bi < gu_sz / bsz; bi++) {
                if (vt == 0) {
                    for (size_t k = 0; k < bsz; k++) { Wg[bi * bsz + k] = (uint8_t)(xrng() & 0xFF); Wu[bi * bsz + k] = (uint8_t)(xrng() & 0xFF); }
                    uint16_t d = 0x2A00;
                    uint16_t sc[4];
                    for (int s = 0; s < 4; s++) sc[s] = (uint16_t)((xrng() & 0x0FFFU) | (((d >> (4 * s)) & 0xFU) << 12));
                    memcpy(Wg + bi * bsz + 48, sc, 8);
                    memcpy(Wu + bi * bsz + 48, sc, 8);
                } else {
                    uint16_t d = 0x2000;
                    memcpy(Wg + bi * bsz, &d, 2); memcpy(Wu + bi * bsz, &d, 2);
                    for (size_t k = 2; k < bsz; k++) { Wg[bi * bsz + k] = (uint8_t)(xrng() & 0xFF); Wu[bi * bsz + k] = (uint8_t)(xrng() & 0xFF); }
                }
            }
            for (size_t bi = 0; bi < dn_sz / bsz; bi++) {
                if (vt == 0) {
                    for (size_t k = 0; k < bsz; k++) Wd[bi * bsz + k] = (uint8_t)(xrng() & 0xFF);
                    uint16_t d = 0x2A00;
                    uint16_t sc[4];
                    for (int s = 0; s < 4; s++) sc[s] = (uint16_t)((xrng() & 0x0FFFU) | (((d >> (4 * s)) & 0xFU) << 12));
                    memcpy(Wd + bi * bsz + 48, sc, 8);
                } else {
                    uint16_t d = 0x2000;
                    memcpy(Wd + bi * bsz, &d, 2);
                    for (size_t k = 2; k < bsz; k++) Wd[bi * bsz + k] = (uint8_t)(xrng() & 0xFF);
                }
            }
            memset(my_o, 0, (size_t)Btot * Ed * 4);
            for (int t = 0; t < 2; t++) {
                gdesc[t] = (w12_desc_t){ (uint64_t)(uintptr_t)Wg, (uint64_t)(uintptr_t)Wu,
                    (uint64_t)(uintptr_t)(mids + (size_t)t * slot_b), (uint64_t)(uintptr_t)(tidx + t * 32), tb[t], 0, 0, 0 };
                ddesc[t] = (w12_desc_t){ (uint64_t)(uintptr_t)Wd, (uint64_t)(uintptr_t)(mids + (size_t)t * slot_b),
                    (uint64_t)(uintptr_t)(tidx + t * 32), (uint64_t)(uintptr_t)(twts + t * 32), tb[t], 0, 0, 0 };
            }
            uint32_t nm_gu = (Em + 63U) / 64U, nm_dn = (Ed + 63U) / 64U;
            struct __attribute__((packed)) { uint64_t ds, xi, xs, lu; uint32_t M, K, nm, Bt; float cl; } ka_gu = {
                (uint64_t)(uintptr_t)gdesc, (uint64_t)(uintptr_t)mx_i8, (uint64_t)(uintptr_t)mx_sc, (uint64_t)(uintptr_t)d_luts,
                Em, Ek, nm_gu, Btot, 10.0f
            };
            struct __attribute__((packed)) { uint64_t ds, y, lu; uint32_t M, K, nm; } ka_dn = {
                (uint64_t)(uintptr_t)ddesc, (uint64_t)(uintptr_t)my_o, (uint64_t)(uintptr_t)d_luts, Ed, Em, nm_dn
            };
            const jko_kernel_t *kgu_v = (vt == 0) ? &k_gu_1m : ((vt == 1) ? &k_gu_xxs : &k_gu_xs);
            const jko_kernel_t *kdn_v = (vt == 0) ? &k_dn_1m : ((vt == 1) ? &k_dn_xxs : &k_dn_xs);
            jko_gpu_enqueue_ex(gpu, kgu_v, &ka_gu, sizeof(ka_gu), 2U * nm_gu * 128U, 128U, true);
            jko_gpu_enqueue_ex(gpu, kdn_v, &ka_dn, sizeof(ka_dn), 2U * nm_dn * 128U, 128U, true);
            jko_gpu_flush_sync(gpu, NULL);

            double sum_gu_e2 = 0.0, sum_gu_r2 = 0.0, sum_dn_e2 = 0.0, sum_dn_r2 = 0.0;
            double *ref_y_acc = calloc((size_t)Btot * Ed, sizeof(double));
            int nans_m = 0;
            for (int t = 0; t < 2; t++) {
                const int8_t *mi8 = (const int8_t *)(mids + (size_t)t * slot_b);
                const float  *msc = (const float *)(mids + (size_t)t * slot_b + 32ULL * Em);
                for (uint32_t bi = 0; bi < tb[t]; bi++) {
                    uint32_t tk = tidx[t * 32 + bi];
                    float ref_mid[256];
                    for (uint32_t r = 0; r < Em; r++) {
                        double gv = (vt == 0) ? ref_dot_iq1m(Wg + (size_t)r * (Ek / 256U) * bsz, mx_f + (size_t)tk * Ek, (int)Ek)
                                  : (vt == 1) ? ref_dot_iq2xxs(Wg + (size_t)r * (Ek / 256U) * bsz, mx_f + (size_t)tk * Ek, (int)Ek)
                                              : ref_dot_iq2xs (Wg + (size_t)r * (Ek / 256U) * bsz, mx_f + (size_t)tk * Ek, (int)Ek);
                        double uv = (vt == 0) ? ref_dot_iq1m(Wu + (size_t)r * (Ek / 256U) * bsz, mx_f + (size_t)tk * Ek, (int)Ek)
                                  : (vt == 1) ? ref_dot_iq2xxs(Wu + (size_t)r * (Ek / 256U) * bsz, mx_f + (size_t)tk * Ek, (int)Ek)
                                              : ref_dot_iq2xs (Wu + (size_t)r * (Ek / 256U) * bsz, mx_f + (size_t)tk * Ek, (int)Ek);
                        gv = fmin(fmax(gv, -10.0), 10.0);
                        uv = fmin(fmax(uv, -10.0), 10.0);
                        double sw = (gv / (1.0 + exp(-gv))) * uv;
                        ref_mid[r] = (float)sw;
                        double got_mid = (double)mi8[(size_t)bi * Em + r] * (double)msc[(size_t)(r / 64U) * 32U + bi];
                        double e = got_mid - sw;
                        sum_gu_e2 += e * e; sum_gu_r2 += sw * sw;
                    }
                    for (uint32_t r = 0; r < Ed; r++) {
                        double dv = (vt == 0) ? ref_dot_iq1m(Wd + (size_t)r * (Em / 256U) * bsz, ref_mid, (int)Em)
                                  : (vt == 1) ? ref_dot_iq2xxs(Wd + (size_t)r * (Em / 256U) * bsz, ref_mid, (int)Em)
                                              : ref_dot_iq2xs (Wd + (size_t)r * (Em / 256U) * bsz, ref_mid, (int)Em);
                        ref_y_acc[(size_t)tk * Ed + r] += dv * (double)twts[t * 32 + bi];
                    }
                }
            }
            for (uint32_t tk = 0; tk < Btot; tk++) {
                for (uint32_t r = 0; r < Ed; r++) {
                    double ref_y = ref_y_acc[(size_t)tk * Ed + r];
                    float got_y = my_o[(size_t)tk * Ed + r];
                    if (isnan(got_y) || isinf(got_y)) nans_m++;
                    double e = (double)got_y - ref_y;
                    sum_dn_e2 += e * e; sum_dn_r2 += ref_y * ref_y;
                }
            }
            free(ref_y_acc);
            double gu_rms = sqrt(sum_gu_e2 / (sum_gu_r2 + 1e-12));
            double dn_rms = sqrt(sum_dn_e2 / (sum_dn_r2 + 1e-12));
            bool ok_gu = (nans_m == 0 && gu_rms < 0.015);
            bool ok_dn = (nans_m == 0 && dn_rms < 0.02);
            const char *vnm = (vt == 0) ? "iq1m  " : ((vt == 1) ? "iq2xxs" : "iq2xs ");
            printf("  [ORACLE %d] ds41_moe_gu_%s_wmma32_i8 (T=2,B=23+9): rms=%.2e [%s]\n", 84 + vt * 2, vnm, gu_rms, ok_gu ? "PASS" : "FAIL");
            printf("  [ORACLE %d] ds41_moe_dn_%s_wmma32_i8 (T=2,B=23+9): rms=%.2e [%s]\n", 85 + vt * 2, vnm, dn_rms, ok_dn ? "PASS" : "FAIL");
            if (!ok_gu) fails++;
            if (!ok_dn) fails++;
            jko_gpu_free(gpu, Wg); jko_gpu_free(gpu, Wu); jko_gpu_free(gpu, Wd);
        }

        // Oracle 90: ds41_gemm_f32_wmma32_tiled_w32 (Router M=384, K=512, B=73)
        {
            uint32_t Mf = 384, Kf = 512, Bf = 73;
            float *Wf = jko_gpu_alloc_uma(gpu, (size_t)Mf * Kf * 4);
            float *yf = jko_gpu_alloc_uma(gpu, (size_t)Bf * Mf * 4);
            for (size_t i = 0; i < (size_t)Mf * Kf; i++) Wf[i] = ((float)(int)(xrng() % 2001) - 1000.0f) * 0.001f;
            struct __attribute__((packed)) { uint64_t W, x, y; uint32_t M, K, B; float sc; uint32_t af; } kf32 = {
                (uint64_t)(uintptr_t)Wf, (uint64_t)(uintptr_t)xf, (uint64_t)(uintptr_t)yf, Mf, Kf, Bf, 1.0f, 0U
            };
            jko_gpu_enqueue_ex(gpu, &k_f32w, &kf32, sizeof(kf32), ((Mf + 63U) / 64U) * ((Bf + 31U) / 32U) * 128U, 128U, true);
            jko_gpu_flush_sync(gpu, NULL);
            double se2 = 0.0, sr2 = 0.0;
            int nf = 0;
            for (uint32_t b = 0; b < Bf; b++) {
                for (uint32_t r = 0; r < Mf; r++) {
                    double ref = 0.0;
                    for (uint32_t k = 0; k < Kf; k++) ref += (double)Wf[(size_t)r * Kf + k] * (double)xf[(size_t)b * Kf + k];
                    float got = yf[(size_t)b * Mf + r];
                    if (isnan(got) || isinf(got)) nf++;
                    double e = (double)got - ref;
                    se2 += e * e; sr2 += ref * ref;
                }
            }
            double rms = sqrt(se2 / (sr2 + 1e-12));
            bool ok90 = (nf == 0 && rms < 1e-3);
            printf("  [ORACLE 90] ds41_gemm_f32_wmma32_tiled (B=73,M=384): rms=%.2e [%s]\n", rms, ok90 ? "PASS" : "FAIL");
            if (!ok90) fails++;
            jko_gpu_free(gpu, Wf); jko_gpu_free(gpu, yf);
        }

        // Live A/B Speed Benchmark (ONLY if all oracles 81-87 PASS!): Q5_K INT8 WMMA32 vs FP16 WMMA64
        if (fails == 0) {
            uint32_t Bm = 512, Mm = 5120, Km = 4096;
            size_t wb_sz = (size_t)Mm * (Km / 256U) * 176ULL;
            void     *Wb   = braid_hsa_alloc_tier1_coarse(wb_sz);
            float    *xfb  = braid_hsa_alloc_tier1_coarse((size_t)Bm * Km * 4);
            uint16_t *xf16 = braid_hsa_alloc_tier1_coarse((size_t)Bm * Km * 2);
            int8_t   *xi8b = braid_hsa_alloc_tier1_coarse((size_t)Bm * Km);
            float    *xscb = braid_hsa_alloc_tier1_coarse((size_t)(Km / 256U) * Bm * 4);
            uint16_t *xsmb = braid_hsa_alloc_tier1_coarse((size_t)Bm * (Km / 32U) * 2);
            float    *yb   = braid_hsa_alloc_tier1_coarse((size_t)Bm * Mm * 4);
            memset(Wb, 0x22, wb_sz); memset(xfb, 0x3C, (size_t)Bm * Km * 4);
            uint32_t gb_f16 = ((Mm + 63U) / 64U) * ((Bm + 63U) / 64U) * 128U;
            uint32_t gb_i8  = ((Mm + 63U) / 64U) * ((Bm + 31U) / 32U) * 128U;
            uint32_t n4_f16 = (Bm * Km) / 4U;
            struct __attribute__((packed)) { uint64_t s, d; uint32_t n4; } kf16 = { (uint64_t)(uintptr_t)xfb, (uint64_t)(uintptr_t)xf16, n4_f16 };
            struct __attribute__((packed)) { uint64_t W, x, y; uint32_t M, K, B; float sc; uint32_t af; } kw_f16 = {
                (uint64_t)(uintptr_t)Wb, (uint64_t)(uintptr_t)xf16, (uint64_t)(uintptr_t)yb, Mm, Km, Bm, 1.0f, 0U
            };
            struct __attribute__((packed)) { uint64_t s, di, ds, dm; uint32_t B, K, ws; } kqb = {
                (uint64_t)(uintptr_t)xfb, (uint64_t)(uintptr_t)xi8b, (uint64_t)(uintptr_t)xscb, (uint64_t)(uintptr_t)xsmb, Bm, Km, 1U
            };
            struct __attribute__((packed)) { uint64_t W, xi, xs, xm, y; uint32_t M, K, B; float sc; uint32_t af; } kw_i8 = {
                (uint64_t)(uintptr_t)Wb, (uint64_t)(uintptr_t)xi8b, (uint64_t)(uintptr_t)xscb, (uint64_t)(uintptr_t)xsmb,
                (uint64_t)(uintptr_t)yb, Mm, Km, Bm, 1.0f, 0U
            };
            uint64_t ns_f16 = 0, ns_q5f = 0, ns_q256 = 0, ns_q5i = 0;
            for (int p = 0; p < 12; p++) {
                jko_gpu_enqueue_ex(gpu, &k_f16, &kf16, sizeof(kf16), ((n4_f16 + 255U) / 256U) * 256U, 256U, true);
                jko_gpu_flush_sync(gpu, &ns_f16);
                jko_gpu_enqueue_ex(gpu, &k_q5f16, &kw_f16, sizeof(kw_f16), gb_f16, 128U, true);
                jko_gpu_flush_sync(gpu, &ns_q5f);
                jko_gpu_enqueue_ex(gpu, &k_q256, &kqb, sizeof(kqb), ((Bm * (Km / 256U) + 3U) / 4U) * 128U, 128U, true);
                jko_gpu_flush_sync(gpu, &ns_q256);
                jko_gpu_enqueue_ex(gpu, &k_q5i8, &kw_i8, sizeof(kw_i8), gb_i8, 128U, true);
                jko_gpu_flush_sync(gpu, &ns_q5i);
            }
            double gflop = 2.0 * (double)Bm * (double)Mm * (double)Km * 1e-9;
            double tf16 = (double)(ns_f16 + ns_q5f) * 1e-6, ti8 = (double)(ns_q256 + ns_q5i) * 1e-6;
            printf("------------------------------------------------------------------------\n");
            printf("  Live Prefill A/B (Q5_K wo_b M=5120 K=4096 B=512):\n");
            printf("    Wave 8C FP16 WMMA64 : %.3f ms (cv=%.3f gemm=%.3f | %.1f TFLOP/s)\n",
                   tf16, (double)ns_f16 * 1e-6, (double)ns_q5f * 1e-6, gflop / tf16);
            printf("    Wave 12C INT8 WMMA32: %.3f ms (q8=%.3f gemm=%.3f | %.1f TFLOP/s) [%.2fx]\n",
                   ti8, (double)ns_q256 * 1e-6, (double)ns_q5i * 1e-6, gflop / ti8, tf16 / ti8);
            braid_hsa_free(Wb); braid_hsa_free(xfb); braid_hsa_free(xf16);
            braid_hsa_free(xi8b); braid_hsa_free(xscb); braid_hsa_free(xsmb); braid_hsa_free(yb);
        }

        // Live A/B Speed Benchmark (ONLY if all oracles 81-87 PASS!): Mega-MoE IQ2_XXS (GU + Down split!)
        if (fails == 0) {
            uint32_t NT = 64, Btot_m = 2048, Em2 = 2304, Ek2 = 5120;
            size_t gu_sz2 = (size_t)Em2 * (Ek2 / 256U) * 66ULL;
            size_t dn_sz2 = (size_t)Ek2 * (Em2 / 256U) * 66ULL;
            void *Wg2 = braid_hsa_alloc_tier1_coarse(gu_sz2 * 4);
            void *Wu2 = braid_hsa_alloc_tier1_coarse(gu_sz2 * 4);
            void *Wd2 = braid_hsa_alloc_tier1_coarse(dn_sz2 * 4);
            uint16_t *xf16_m = braid_hsa_alloc_tier1_coarse((size_t)Btot_m * Ek2 * 2);
            int8_t   *xi8_m  = braid_hsa_alloc_tier1_coarse((size_t)Btot_m * Ek2);
            float    *xsc_m  = braid_hsa_alloc_tier1_coarse((size_t)(Ek2 / 256U) * Btot_m * 4);
            uint16_t *mid_f16_m = braid_hsa_alloc_tier1_coarse((size_t)NT * 32ULL * Em2 * 2);
            size_t sl_i8 = 32ULL * Em2 + (Em2 / 64U) * 32ULL * 4ULL;
            uint8_t  *mid_i8_m  = braid_hsa_alloc_tier1_coarse((size_t)NT * sl_i8);
            float    *ym_o   = braid_hsa_alloc_tier1_coarse((size_t)Btot_m * Ek2 * 4);
            uint32_t *ti_m   = jko_gpu_alloc_uma(gpu, (size_t)NT * 32ULL * 4);
            float    *wt_m   = jko_gpu_alloc_uma(gpu, (size_t)NT * 32ULL * 4);
            w12_desc_t *gd_f16 = jko_gpu_alloc_uma(gpu, (size_t)NT * sizeof(w12_desc_t));
            w12_desc_t *dd_f16 = jko_gpu_alloc_uma(gpu, (size_t)NT * sizeof(w12_desc_t));
            w12_desc_t *gd_i8  = jko_gpu_alloc_uma(gpu, (size_t)NT * sizeof(w12_desc_t));
            w12_desc_t *dd_i8  = jko_gpu_alloc_uma(gpu, (size_t)NT * sizeof(w12_desc_t));
            memset(Wg2, 0x22, gu_sz2 * 4); memset(Wu2, 0x22, gu_sz2 * 4); memset(Wd2, 0x22, dn_sz2 * 4);
            memset(xf16_m, 0x3C, (size_t)Btot_m * Ek2 * 2); memset(xi8_m, 0x11, (size_t)Btot_m * Ek2);
            for (size_t i = 0; i < (size_t)(Ek2 / 256U) * Btot_m; i++) xsc_m[i] = 0.01f;
            memset(ym_o, 0, (size_t)Btot_m * Ek2 * 4);
            for (uint32_t i = 0; i < NT * 32U; i++) { ti_m[i] = i % Btot_m; wt_m[i] = 0.25f; }
            for (uint32_t t = 0; t < NT; t++) {
                size_t eo = (size_t)(t & 3U);
                gd_f16[t] = (w12_desc_t){ (uint64_t)(uintptr_t)((uint8_t*)Wg2 + eo*gu_sz2), (uint64_t)(uintptr_t)((uint8_t*)Wu2 + eo*gu_sz2),
                    (uint64_t)(uintptr_t)(mid_f16_m + (size_t)t * 32ULL * Em2), (uint64_t)(uintptr_t)(ti_m + t * 32), 32U, 0, 0, 0 };
                dd_f16[t] = (w12_desc_t){ (uint64_t)(uintptr_t)((uint8_t*)Wd2 + eo*dn_sz2), (uint64_t)(uintptr_t)(mid_f16_m + (size_t)t * 32ULL * Em2),
                    (uint64_t)(uintptr_t)(ti_m + t * 32), (uint64_t)(uintptr_t)(wt_m + t * 32), 32U, 0, 0, 0 };
                gd_i8[t]  = (w12_desc_t){ (uint64_t)(uintptr_t)((uint8_t*)Wg2 + eo*gu_sz2), (uint64_t)(uintptr_t)((uint8_t*)Wu2 + eo*gu_sz2),
                    (uint64_t)(uintptr_t)(mid_i8_m + (size_t)t * sl_i8), (uint64_t)(uintptr_t)(ti_m + t * 32), 32U, 0, 0, 0 };
                dd_i8[t]  = (w12_desc_t){ (uint64_t)(uintptr_t)((uint8_t*)Wd2 + eo*dn_sz2), (uint64_t)(uintptr_t)(mid_i8_m + (size_t)t * sl_i8),
                    (uint64_t)(uintptr_t)(ti_m + t * 32), (uint64_t)(uintptr_t)(wt_m + t * 32), 32U, 0, 0, 0 };
            }
            uint32_t nm_gu2 = (Em2 + 63U) / 64U, nm_dn2 = (Ek2 + 63U) / 64U;
            struct __attribute__((packed)) { uint64_t ds, xf, lu; uint32_t M, K, nm; float cl; } kg_f16 = {
                (uint64_t)(uintptr_t)gd_f16, (uint64_t)(uintptr_t)xf16_m, (uint64_t)(uintptr_t)d_luts, Em2, Ek2, nm_gu2, 10.0f
            };
            struct __attribute__((packed)) { uint64_t ds, y, lu; uint32_t M, K, nm; } kd_f16 = {
                (uint64_t)(uintptr_t)dd_f16, (uint64_t)(uintptr_t)ym_o, (uint64_t)(uintptr_t)d_luts, Ek2, Em2, nm_dn2
            };
            struct __attribute__((packed)) { uint64_t ds, xi, xs, lu; uint32_t M, K, nm, Bt; float cl; } kg_i8 = {
                (uint64_t)(uintptr_t)gd_i8, (uint64_t)(uintptr_t)xi8_m, (uint64_t)(uintptr_t)xsc_m, (uint64_t)(uintptr_t)d_luts,
                Em2, Ek2, nm_gu2, Btot_m, 10.0f
            };
            struct __attribute__((packed)) { uint64_t ds, y, lu; uint32_t M, K, nm; } kd_i8 = {
                (uint64_t)(uintptr_t)dd_i8, (uint64_t)(uintptr_t)ym_o, (uint64_t)(uintptr_t)d_luts, Ek2, Em2, nm_dn2
            };
            uint64_t ns_guf = 0, ns_dnf = 0, ns_gui = 0, ns_dni = 0;
            for (int p = 0; p < 3; p++) {
                jko_gpu_enqueue_ex(gpu, &k_gu_xxs_f16, &kg_f16, sizeof(kg_f16), NT * nm_gu2 * 128U, 128U, true);
                jko_gpu_flush_sync(gpu, &ns_guf);
                jko_gpu_enqueue_ex(gpu, &k_dn_xxs_f16, &kd_f16, sizeof(kd_f16), NT * nm_dn2 * 128U, 128U, true);
                jko_gpu_flush_sync(gpu, &ns_dnf);
                jko_gpu_enqueue_ex(gpu, &k_gu_xxs, &kg_i8, sizeof(kg_i8), NT * nm_gu2 * 128U, 128U, true);
                jko_gpu_flush_sync(gpu, &ns_gui);
                jko_gpu_enqueue_ex(gpu, &k_dn_xxs, &kd_i8, sizeof(kd_i8), NT * nm_dn2 * 128U, 128U, true);
                jko_gpu_flush_sync(gpu, &ns_dni);
            }
            double mgflop = 3.0 * 2.0 * (double)NT * 32.0 * (double)Em2 * (double)Ek2 * 1e-9;
            double tf16 = (double)(ns_guf + ns_dnf) * 1e-6, ti8 = (double)(ns_gui + ns_dni) * 1e-6;
            printf("  Live Prefill A/B (Mega-MoE IQ2_XXS 64 tiles x 32 tok = 2048 pairs):\n");
            printf("    Wave 8C FP16 WMMA32 : %.3f ms (GU=%.3f Dn=%.3f | %.1f TFLOP/s)\n",
                   tf16, (double)ns_guf * 1e-6, (double)ns_dnf * 1e-6, mgflop / tf16);
            printf("    Wave 12C INT8 WMMA32: %.3f ms (GU=%.3f Dn=%.3f | %.1f TFLOP/s) [%.2fx]\n",
                   ti8, (double)ns_gui * 1e-6, (double)ns_dni * 1e-6, mgflop / ti8, tf16 / ti8);
            braid_hsa_free(Wg2); braid_hsa_free(Wu2); braid_hsa_free(Wd2);
            braid_hsa_free(xf16_m); braid_hsa_free(xi8_m); braid_hsa_free(xsc_m);
            braid_hsa_free(mid_f16_m); braid_hsa_free(mid_i8_m); braid_hsa_free(ym_o);
            jko_gpu_free(gpu, ti_m); jko_gpu_free(gpu, wt_m);
            jko_gpu_free(gpu, gd_f16); jko_gpu_free(gpu, dd_f16); jko_gpu_free(gpu, gd_i8); jko_gpu_free(gpu, dd_i8);
        }

        jko_gpu_free(gpu, xf); jko_gpu_free(gpu, xi8); jko_gpu_free(gpu, xsc); jko_gpu_free(gpu, xsm);
        jko_gpu_free(gpu, W5); jko_gpu_free(gpu, yo);
        jko_gpu_free(gpu, xgf); jko_gpu_free(gpu, xgi8); jko_gpu_free(gpu, xgsc); jko_gpu_free(gpu, xgsm);
        jko_gpu_free(gpu, Wg5); jko_gpu_free(gpu, ygo);
        jko_gpu_free(gpu, mx_f); jko_gpu_free(gpu, mx_i8); jko_gpu_free(gpu, mx_sc);
        jko_gpu_free(gpu, tidx); jko_gpu_free(gpu, twts); jko_gpu_free(gpu, gdesc); jko_gpu_free(gpu, ddesc);
        jko_gpu_free(gpu, mids); braid_hsa_free(my_o);

        // Oracle 91: Wave 13E ds41_hc_mixes_proj_b8_w32 (B=7) & ds41_hc_mixes_wmma16_w32 (B=73) vs FP64!
        {
            jko_kernel_t khc_b5, khc_b8, khc_w16;
            jko_gpu_get_kernel(gpu, "ds41_hc_mixes_proj_b5_w32", &khc_b5);
            jko_gpu_get_kernel(gpu, "ds41_hc_mixes_proj_b8_w32", &khc_b8);
            jko_gpu_get_kernel(gpu, "ds41_hc_mixes_wmma16_w32",  &khc_w16);
            uint32_t B7 = 7, B73 = 73, D4 = 20480;
            float *hi = braid_hsa_alloc_tier1_coarse((size_t)B73 * D4 * 4);
            float *hw = braid_hsa_alloc_tier1_coarse(24ULL * D4 * 4);
            float *ho8 = jko_gpu_alloc_uma(gpu, (size_t)B7 * 24ULL * 4);
            float *ho16 = jko_gpu_alloc_uma(gpu, (size_t)B73 * 24ULL * 4);
            for (size_t i = 0; i < (size_t)B73 * D4; i++) hi[i] = ((float)(int)(xrng() % 2001) - 1000.0f) * 0.005f;
            for (size_t i = 0; i < 24ULL * D4; i++) hw[i] = ((float)(int)(xrng() % 2001) - 1000.0f) * 0.002f;
            struct __attribute__((packed)) { uint64_t inp, fn, out; uint32_t D4, B; float eps; } k8 = {
                (uint64_t)(uintptr_t)hi, (uint64_t)(uintptr_t)hw, (uint64_t)(uintptr_t)ho8, D4, B7, 1e-6f
            };
            jko_gpu_enqueue_ex(gpu, &khc_b8, &k8, sizeof(k8), 24U * 256U, 256U, true);
            struct __attribute__((packed)) { uint64_t inp, fn, out; uint32_t D4, B; float eps; } k16 = {
                (uint64_t)(uintptr_t)hi, (uint64_t)(uintptr_t)hw, (uint64_t)(uintptr_t)ho16, D4, B73, 1e-6f
            };
            jko_gpu_enqueue_ex(gpu, &khc_w16, &k16, sizeof(k16), ((B73 + 15U) / 16U) * 64U, 64U, true);
            jko_gpu_flush_sync(gpu, NULL);
            double e8 = 0.0, e16 = 0.0, r16 = 0.0;
            int nans_h = 0;
            for (uint32_t b = 0; b < B73; b++) {
                double ss = 0.0;
                for (uint32_t k = 0; k < D4; k++) { double v = hi[(size_t)b * D4 + k]; ss += v * v; }
                double inv = 1.0 / sqrt(ss / (double)D4 + 1e-6);
                for (uint32_t r = 0; r < 24; r++) {
                    double dot = 0.0;
                    for (uint32_t k = 0; k < D4; k++) dot += (double)hi[(size_t)b * D4 + k] * (double)hw[(size_t)r * D4 + k];
                    double ref = dot * inv;
                    float g16 = ho16[(size_t)b * 24U + r];
                    if (isnan(g16) || isinf(g16)) nans_h++;
                    double d16 = (double)g16 - ref;
                    e16 += d16 * d16; r16 += ref * ref;
                    if (b < B7) {
                        float g8 = ho8[(size_t)b * 24U + r];
                        if (isnan(g8) || isinf(g8)) nans_h++;
                        double d8 = fabs((double)g8 - ref);
                        if (d8 > e8) e8 = d8;
                    }
                }
            }
            double rms16 = sqrt(e16 / (r16 + 1e-12));
            bool ok91 = (nans_h == 0 && e8 < 5e-4 && rms16 < 2e-3);
            printf("  [ORACLE 91] Wave 13E hc_mix b8 + wmma16 (D4=20480): b8_max=%.2e w16_rms=%.2e [%s]\n",
                   e8, rms16, ok91 ? "PASS" : "FAIL");
            if (!ok91) fails++;
            if (fails == 0) {
                uint32_t Bm = 512;
                float *hm = braid_hsa_alloc_tier1_coarse((size_t)Bm * D4 * 4);
                float *hmo = jko_gpu_alloc_uma(gpu, (size_t)Bm * 24ULL * 4);
                memset(hm, 0, (size_t)Bm * D4 * 4);
                uint64_t ns_old = 0, ns_new = 0;
                for (int p = 0; p < 3; p++) {
                    uint64_t t0 = jko_now_ns();
                    for (uint32_t off = 0; off < Bm; off += 5U) {
                        uint32_t nb = (Bm - off < 5U) ? (Bm - off) : 5U;
                        struct __attribute__((packed)) { uint64_t inp, fn, out; uint32_t D4, B; float eps; } ko = {
                            (uint64_t)(uintptr_t)(hm + (size_t)off * D4), (uint64_t)(uintptr_t)hw,
                            (uint64_t)(uintptr_t)(hmo + (size_t)off * 24U), D4, nb, 1e-6f
                        };
                        jko_gpu_enqueue_ex(gpu, &khc_b5, &ko, sizeof(ko), 24U * 256U, 256U, off == 0);
                    }
                    jko_gpu_flush_sync(gpu, NULL);
                    ns_old = jko_now_ns() - t0;
                    struct __attribute__((packed)) { uint64_t inp, fn, out; uint32_t D4, B; float eps; } kn = {
                        (uint64_t)(uintptr_t)hm, (uint64_t)(uintptr_t)hw, (uint64_t)(uintptr_t)hmo, D4, Bm, 1e-6f
                    };
                    jko_gpu_enqueue_ex(gpu, &khc_w16, &kn, sizeof(kn), ((Bm + 15U) / 16U) * 64U, 64U, true);
                    jko_gpu_flush_sync(gpu, &ns_new);
                }
                printf("  Live hc_mix A/B (B=512, D4=20480): b5(103 launches)=%.3f ms -> wmma16(1 launch)=%.3f ms [%.2fx]\n",
                       (double)ns_old * 1e-6, (double)ns_new * 1e-6, (double)ns_old / (double)(ns_new ? ns_new : 1));
                braid_hsa_free(hm); jko_gpu_free(gpu, hmo);
            }
            braid_hsa_free(hi); braid_hsa_free(hw); jko_gpu_free(gpu, ho8); jko_gpu_free(gpu, ho16);
        }
    }

    jko_gpu_free(gpu, x); jko_gpu_free(gpu, y); braid_hsa_free(d_luts);
    jko_gpu_shutdown(gpu);
    printf("========================================================================\n");
    printf("  ALL DS41 LIVE GPU ORACLES: %s (fails=%d)\n", fails == 0 ? "PASS" : "FAIL", fails);
    printf("========================================================================\n");
    return fails == 0 ? 0 : 1;
}
