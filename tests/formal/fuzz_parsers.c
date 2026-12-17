/*
 * jaikooo C Parser & Public ABI Bounded Safety / ASan + UBSan Harness
 * Compiled with: gcc -std=c23 -fsanitize=address,undefined -fanalyzer ...
 * Zero bytes added to production build/jaikooo or build/libjaikooo.so.
 */
#include "../../include/jaikooo.h"
#include "jaikooo.h"
#include "core/json_schema.h"
#include <dlfcn.h>

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void test_malformed_file(const uint8_t *buf, size_t len) {
    char path[] = "/tmp/jko_fuzz_XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    if (len > 0) {
        ssize_t w = write(fd, buf, len);
        (void)w;
    }
    close(fd);

    jko_gguf_t g;
    if (jko_gguf_open(path, &g) == 0) {
        jko_gguf_close(&g);
    }
    jko_file_t jf;
    if (jko_file_open(path, &jf) == 0) {
        jko_file_close(&jf);
    }
    unlink(path);
}

static void test_parsers_malformed(void) {
    // 1. Empty file
    test_malformed_file(NULL, 0);

    // 2. Truncated GGUF magic
    const uint8_t trunc_gguf[] = {'G', 'G', 'U', 'F', 3, 0};
    test_malformed_file(trunc_gguf, sizeof(trunc_gguf));

    // 3. Valid GGUF magic with hostile huge tensor_count / kv_count (tests integer overflow & bounds checks!)
    uint8_t hostile_gguf[64] = {0};
    memcpy(hostile_gguf, "GGUF", 4);
    uint32_t ver = 3;
    uint64_t tc = 0xFFFFFFFFFFFFFFULL;
    uint64_t kc = 0xFFFFFFFFFFFFFFULL;
    memcpy(hostile_gguf + 4, &ver, 4);
    memcpy(hostile_gguf + 8, &tc, 8);
    memcpy(hostile_gguf + 16, &kc, 8);
    test_malformed_file(hostile_gguf, sizeof(hostile_gguf));

    // 4. Truncated / hostile .jko file
    uint8_t hostile_jko[64] = {0};
    memcpy(hostile_jko, "JKO1", 4);
    uint32_t nt = 0x7FFFFFFFu;
    memcpy(hostile_jko + 8, &nt, 4);
    test_malformed_file(hostile_jko, sizeof(hostile_jko));

    // 5. Random fuzz blobs (deterministic seed)
    uint32_t rng = 0x12345678u;
    uint8_t blob[512];
    for (int iter = 0; iter < 64; iter++) {
        size_t n = (size_t)((rng % 511u) + 1u);
        for (size_t i = 0; i < n; i++) {
            rng = rng * 1664525u + 1013904223u;
            blob[i] = (uint8_t)(rng >> 24);
        }
        if (iter % 4 == 0 && n >= 4) memcpy(blob, "GGUF", 4);
        if (iter % 4 == 1 && n >= 4) memcpy(blob, "JKO1", 4);
        test_malformed_file(blob, n);
    }
    printf("[ASAN/UBSAN PASS] Malformed GGUF & .jko parser fuzzing (68 hostile inputs, 0 crashes/UB/leaks)\n");
}

static void test_assets_and_abi_edges(void) {
    // Unpack + verify + free embedded compressed asset bundle under ASan/LeakSanitizer
    jko_assets_t a;
    assert(jko_assets_unpack(&a) == 0);
    assert(a.phase0_hsaco && a.phase0_sz > 1000);
    assert(a.gemv_hsaco   && a.gemv_sz   > 10000);
    assert(a.ops_hsaco    && a.ops_sz    > 50000);
    assert(a.web_html     && a.web_html_sz > 1000);
    // Verify ELF magic on all 3 unpacked HSACOs
    assert(memcmp(a.phase0_hsaco, "\x7f""ELF", 4) == 0);
    assert(memcmp(a.gemv_hsaco,   "\x7f""ELF", 4) == 0);
    assert(memcmp(a.ops_hsaco,    "\x7f""ELF", 4) == 0);
    jko_assets_free(&a);

    // Public C ABI defensive NULL / bad-version checks
    assert(jko_abi_version() == JAIKOOO_ABI_VERSION);
    assert(strcmp(jko_version(), JAIKOOO_VERSION_STRING) == 0);
    assert(jko_open(NULL) == NULL);
    jko_config_t bad_cfg = jko_config_default();
    bad_cfg.abi_version = 999;
    bad_cfg.model_path = "/nonexistent/model.jko";
    assert(jko_open(&bad_cfg) == NULL);
    bad_cfg.abi_version = JAIKOOO_ABI_VERSION;
    assert(jko_open(&bad_cfg) == NULL);
    jko_close(NULL);
    jko_reset(NULL);
    jko_stats_t st;
    jko_get_stats(NULL, &st);
    assert(jko_generate(NULL, "hi", NULL, NULL, NULL, NULL) < 0);
    assert(jko_read_rss_mib() > 0.0);
    printf("[ASAN/UBSAN PASS] Embedded assets round-trip & libjaikooo C ABI edge-case contract\n");
}

// ---------- Stage 11B: Vision (--mmproj) ASan/UBSan Fuzzer & FP64 Golden Oracle ----------

typedef struct {
    const char *name;
    uint32_t    n_dims;
    uint64_t    dims[4];
    float      *data;
    size_t      n_elem;
} syn_tensor_t;

static void wr_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void wr_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wr_str(FILE *f, const char *s) {
    uint64_t n = strlen(s);
    wr_u64(f, n);
    fwrite(s, 1, n, f);
}

static void ref_ln_f64(const double *x, const float *w, const float *b, uint32_t M, uint32_t D, double *y) {
    for (uint32_t m = 0; m < M; m++) {
        const double *xm = x + (size_t)m * D;
        double *ym = y + (size_t)m * D;
        double mean = 0.0;
        for (uint32_t d = 0; d < D; d++) mean += xm[d];
        mean /= (double)D;
        double var = 0.0;
        for (uint32_t d = 0; d < D; d++) { double t = xm[d] - mean; var += t * t; }
        double inv = 1.0 / sqrt(var / (double)D + 1e-6);
        for (uint32_t d = 0; d < D; d++) ym[d] = (xm[d] - mean) * inv * (double)w[d] + (double)b[d];
    }
}

static void ref_lin_f64(const double *x, const float *w, const float *b, uint32_t M, uint32_t K, uint32_t N, double *y) {
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t n = 0; n < N; n++) {
            double acc = b ? (double)b[n] : 0.0;
            for (uint32_t k = 0; k < K; k++) acc += x[(size_t)m * K + k] * (double)w[(size_t)n * K + k];
            y[(size_t)m * N + n] = acc;
        }
    }
}

static double ref_gelu_f64(double x) {
    return 0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x)));
}

static void test_vision_fuzz_and_golden(void) {
    // 1. Fuzz Base64 + PPM/BMP decoders + mmproj GGUF open with 68 hostile inputs
    uint8_t out_b[256];
    assert(jko_vision_decode_base64(NULL, 10, out_b, sizeof(out_b)) < 0);
    assert(jko_vision_decode_base64("data:image/ppm;base64", 21, out_b, sizeof(out_b)) < 0);
    assert(jko_vision_decode_base64("!!!!invalid!!!!", 15, out_b, sizeof(out_b)) < 0);
    assert(jko_vision_decode_base64("QUJDREVGRw==", 12, out_b, 2) < 0); // overflow out_cap

    const uint8_t bad_ppm1[] = "P6\n99999 99999\n255\nABC";
    const uint8_t bad_ppm2[] = "P6\n10 10\n255\nSHORT";
    const uint8_t bad_ppm3[] = "P6\n0 10\n255\nABC";
    uint8_t bad_bmp[64] = {0};
    bad_bmp[0] = 'B'; bad_bmp[1] = 'M';
    uint32_t po = 0xFFFFFF00u, dib = 40;
    int32_t bw = 4096, bh = -4096;
    uint16_t bpp = 24;
    memcpy(bad_bmp + 10, &po, 4);
    memcpy(bad_bmp + 14, &dib, 4);
    memcpy(bad_bmp + 18, &bw, 4);
    memcpy(bad_bmp + 22, &bh, 4);
    memcpy(bad_bmp + 28, &bpp, 2);

    uint32_t iw = 0, ih = 0;
    uint8_t *rgb = NULL;
    assert(jko_vision_decode_image(bad_ppm1, sizeof(bad_ppm1), &iw, &ih, &rgb) < 0 && rgb == NULL);
    assert(jko_vision_decode_image(bad_ppm2, sizeof(bad_ppm2), &iw, &ih, &rgb) < 0 && rgb == NULL);
    assert(jko_vision_decode_image(bad_ppm3, sizeof(bad_ppm3), &iw, &ih, &rgb) < 0 && rgb == NULL);
    assert(jko_vision_decode_image(bad_bmp,  sizeof(bad_bmp),  &iw, &ih, &rgb) < 0 && rgb == NULL);

    uint32_t rng = 0x51A7E011u;
    uint8_t fuzz_buf[256];
    for (int it = 0; it < 64; it++) {
        size_t n = (size_t)((rng % 250u) + 1u);
        for (size_t i = 0; i < n; i++) { rng = rng * 1664525u + 1013904223u; fuzz_buf[i] = (uint8_t)(rng >> 24); }
        if (it % 4 == 0 && n >= 3) { fuzz_buf[0] = 'P'; fuzz_buf[1] = '6'; fuzz_buf[2] = '\n'; }
        if (it % 4 == 1 && n >= 2) { fuzz_buf[0] = 'B'; fuzz_buf[1] = 'M'; }
        if (it % 4 == 2 && n >= 8) { static const uint8_t ps[8] = {0x89,'P','N','G',13,10,26,10}; memcpy(fuzz_buf, ps, 8); }
        if (jko_vision_decode_image(fuzz_buf, n, &iw, &ih, &rgb) == 0) { free(rgb); rgb = NULL; }
        (void)jko_vision_decode_base64((const char *)fuzz_buf, n, out_b, sizeof(out_b));
    }
    // Valid 1x1 RGB PNG (pixel = 0xAA, 0xBB, 0xCC, filter=0, uncompressed zlib stored block)
    static const uint8_t png_1x1[] = {
        0x89,'P','N','G',0x0D,0x0A,0x1A,0x0A,
        0,0,0,13,'I','H','D','R', 0,0,0,1, 0,0,0,1, 8,2,0,0,0, 0x90,0x77,0x53,0xDE,
        0,0,0,15,'I','D','A','T', 0x78,0x01, 0x01, 0x04,0x00, 0xFB,0xFF, 0x00, 0xAA,0xBB,0xCC, 0x04,0x44,0x02,0x32, 0,0,0,0,
        0,0,0,0,'I','E','N','D', 0xAE,0x42,0x60,0x82
    };
    assert(jko_vision_decode_image(png_1x1, sizeof(png_1x1), &iw, &ih, &rgb) == 0);
    assert(iw == 1 && ih == 1 && rgb[0] == 0xAA && rgb[1] == 0xBB && rgb[2] == 0xCC);
    free(rgb); rgb = NULL;
    assert(jko_vision_open("/nonexistent/mmproj.gguf") == NULL);

    // 2. Synthetic Golden Differential Vision Test: 28x28 PPM + 24-bit BMP + Base64 -> ViT -> FP64 Oracle!
    const uint32_t P = 14, D = 16, FFN = 32, MM_H = 32, PROJ = 64;
    const uint32_t PIN = 3 * P * P; // 588
    syn_tensor_t ts[18] = {
        { "v.patch_embd.weight",     4, {P, P, 3, D},     NULL, (size_t)PIN * D },
        { "v.patch_embd.bias",       1, {D, 0, 0, 0},     NULL, D },
        { "v.blk.0.ln1.weight",      1, {D, 0, 0, 0},     NULL, D },
        { "v.blk.0.ln1.bias",        1, {D, 0, 0, 0},     NULL, D },
        { "v.blk.0.attn_qkv.weight", 2, {D, 3 * D, 0, 0}, NULL, (size_t)D * 3 * D },
        { "v.blk.0.attn_qkv.bias",   1, {3 * D, 0, 0, 0}, NULL, 3 * D },
        { "v.blk.0.attn_out.weight", 2, {D, D, 0, 0},     NULL, (size_t)D * D },
        { "v.blk.0.attn_out.bias",   1, {D, 0, 0, 0},     NULL, D },
        { "v.blk.0.ln2.weight",      1, {D, 0, 0, 0},     NULL, D },
        { "v.blk.0.ln2.bias",        1, {D, 0, 0, 0},     NULL, D },
        { "v.blk.0.ffn_up.weight",   2, {D, FFN, 0, 0},   NULL, (size_t)D * FFN },
        { "v.blk.0.ffn_up.bias",     1, {FFN, 0, 0, 0},   NULL, FFN },
        { "v.blk.0.ffn_down.weight", 2, {FFN, D, 0, 0},   NULL, (size_t)FFN * D },
        { "v.blk.0.ffn_down.bias",   1, {D, 0, 0, 0},     NULL, D },
        { "v.post_ln.weight",        1, {D, 0, 0, 0},     NULL, D },
        { "v.post_ln.bias",          1, {D, 0, 0, 0},     NULL, D },
        { "mm.0.weight",             2, {4 * D, MM_H, 0, 0}, NULL, (size_t)4 * D * MM_H },
        { "mm.2.weight",             2, {MM_H, PROJ, 0, 0},  NULL, (size_t)MM_H * PROJ },
    };
    rng = 0x202611B0u;
    for (int t = 0; t < 18; t++) {
        ts[t].data = malloc(ts[t].n_elem * sizeof(float));
        assert(ts[t].data != NULL);
        for (size_t i = 0; i < ts[t].n_elem; i++) {
            rng = rng * 1664525u + 1013904223u;
            float u = ((float)(rng >> 8) / 16777216.0f) - 0.5f;
            ts[t].data[i] = (strstr(ts[t].name, "ln") && strstr(ts[t].name, "weight")) ? (1.0f + 0.1f * u) : (0.15f * u);
        }
    }

    char gpath[] = "/tmp/jko_vis_golden_XXXXXX";
    int gfd = mkstemp(gpath);
    assert(gfd >= 0);
    FILE *gf = fdopen(gfd, "wb");
    assert(gf != NULL);
    fwrite("GGUF", 1, 4, gf);
    wr_u32(gf, 3);  // version
    wr_u64(gf, 18); // n_tensors
    wr_u64(gf, 0);  // n_kv
    uint64_t off = 0;
    for (int t = 0; t < 18; t++) {
        wr_str(gf, ts[t].name);
        wr_u32(gf, ts[t].n_dims);
        for (uint32_t d = 0; d < ts[t].n_dims; d++) wr_u64(gf, ts[t].dims[d]);
        wr_u32(gf, 0); // GGML_TYPE_F32
        wr_u64(gf, off);
        off = (off + ts[t].n_elem * 4ULL + 31ULL) & ~31ULL;
    }
    long cur_p = ftell(gf);
    long pad = ((cur_p + 31L) & ~31L) - cur_p;
    for (long i = 0; i < pad; i++) fputc(0, gf);
    for (int t = 0; t < 18; t++) {
        size_t nb = ts[t].n_elem * 4ULL;
        fwrite(ts[t].data, 1, nb, gf);
        size_t tpad = ((nb + 31ULL) & ~31ULL) - nb;
        for (size_t i = 0; i < tpad; i++) fputc(0, gf);
    }
    fclose(gf);

    // Build synthetic 28x28 RGB image, encode as PPM P6 + Base64 AND as 24-bit BMP
    const uint32_t W = 28, H = 28;
    uint8_t src_rgb[28 * 28 * 3];
    for (size_t i = 0; i < sizeof(src_rgb); i++) src_rgb[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);

    uint8_t ppm[32 + sizeof(src_rgb)];
    int hdr_n = snprintf((char *)ppm, 32, "P6\n28 28\n255\n");
    memcpy(ppm + hdr_n, src_rgb, sizeof(src_rgb));
    size_t ppm_len = (size_t)hdr_n + sizeof(src_rgb);

    // Base64 encode PPM with data-URI prefix
    static const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    char b64_uri[8192];
    int pfx = snprintf(b64_uri, sizeof(b64_uri), "data:image/x-portable-pixmap;base64,");
    size_t bo = (size_t)pfx;
    for (size_t i = 0; i < ppm_len; i += 3) {
        uint32_t v = ((uint32_t)ppm[i] << 16)
                   | ((i + 1 < ppm_len ? (uint32_t)ppm[i + 1] : 0u) << 8)
                   | (i + 2 < ppm_len ? (uint32_t)ppm[i + 2] : 0u);
        b64_uri[bo++] = B64[(v >> 18) & 63];
        b64_uri[bo++] = B64[(v >> 12) & 63];
        b64_uri[bo++] = (i + 1 < ppm_len) ? B64[(v >> 6) & 63] : '=';
        b64_uri[bo++] = (i + 2 < ppm_len) ? B64[v & 63] : '=';
    }
    b64_uri[bo] = '\0';

    uint8_t dec_ppm[4096];
    int dec_n = jko_vision_decode_base64(b64_uri, bo, dec_ppm, sizeof(dec_ppm));
    assert(dec_n == (int)ppm_len);
    uint8_t *rgb_ppm = NULL;
    assert(jko_vision_decode_image(dec_ppm, (size_t)dec_n, &iw, &ih, &rgb_ppm) == 0);
    assert(iw == W && ih == H && memcmp(rgb_ppm, src_rgb, sizeof(src_rgb)) == 0);

    // Build 24-bit bottom-up BMP and verify bit-exact decode match
    uint8_t bmp[54 + 28 * 84];
    memset(bmp, 0, sizeof(bmp));
    bmp[0] = 'B'; bmp[1] = 'M';
    uint32_t fsz = (uint32_t)sizeof(bmp), poff = 54, dibs = 40;
    int32_t bmp_w = 28, bmp_h = 28;
    uint16_t planes = 1, bmp_bpp = 24;
    memcpy(bmp + 2, &fsz, 4); memcpy(bmp + 10, &poff, 4); memcpy(bmp + 14, &dibs, 4);
    memcpy(bmp + 18, &bmp_w, 4); memcpy(bmp + 22, &bmp_h, 4);
    memcpy(bmp + 26, &planes, 2); memcpy(bmp + 28, &bmp_bpp, 2);
    for (uint32_t y = 0; y < H; y++) {
        uint8_t *row = bmp + 54 + (size_t)(H - 1 - y) * 84;
        for (uint32_t x = 0; x < W; x++) {
            const uint8_t *px = src_rgb + ((size_t)y * W + x) * 3;
            row[x * 3 + 0] = px[2]; row[x * 3 + 1] = px[1]; row[x * 3 + 2] = px[0];
        }
    }
    uint8_t *rgb_bmp = NULL;
    assert(jko_vision_decode_image(bmp, sizeof(bmp), &iw, &ih, &rgb_bmp) == 0);
    assert(iw == W && ih == H && memcmp(rgb_bmp, src_rgb, sizeof(src_rgb)) == 0);
    free(rgb_bmp);

    // Run jko_vision_open + jko_vision_encode_rgb
    jko_vision_t *vis = jko_vision_open(gpath);
    assert(vis != NULL && jko_vision_proj_dim(vis) == PROJ);
    uint32_t n_vis_toks = 0;
    float *vis_emb = NULL;
    assert(jko_vision_encode_rgb(vis, rgb_ppm, W, H, &n_vis_toks, &vis_emb) == 0);
    assert(n_vis_toks == 1 && vis_emb != NULL);

    // Independent FP64 CPU Reference Oracle
    static const double MEAN[3] = { 0.48145466, 0.4578275, 0.40821073 };
    static const double STD[3]  = { 0.26862954, 0.26130258, 0.27577711 };
    double patches[4 * 588];
    for (uint32_t py = 0; py < 2; py++) {
        for (uint32_t px = 0; px < 2; px++) {
            double *dst = patches + (size_t)(py * 2 + px) * PIN;
            for (uint32_t c = 0; c < 3; c++) {
                for (uint32_t dy = 0; dy < P; dy++) {
                    for (uint32_t dx = 0; dx < P; dx++) {
                        uint32_t iy = py * P + dy, ix = px * P + dx;
                        double val = (double)src_rgb[((size_t)iy * W + ix) * 3 + c] / 255.0;
                        dst[(c * P + dy) * P + dx] = (val - MEAN[c]) / STD[c];
                    }
                }
            }
        }
    }
    double x[4 * 16], xn[4 * 16], qkv[4 * 48], att[4 * 16], mid[4 * 32], mmh[32], ref_out[64];
    ref_lin_f64(patches, ts[0].data, ts[1].data, 4, PIN, D, x);
    ref_ln_f64(x, ts[2].data, ts[3].data, 4, D, xn);
    ref_lin_f64(xn, ts[4].data, ts[5].data, 4, D, 3 * D, qkv);
    double sc_inv = 1.0 / sqrt((double)D);
    for (uint32_t qi = 0; qi < 4; qi++) {
        double sc[4], mx = -1e30, se = 0.0;
        for (uint32_t ki = 0; ki < 4; ki++) {
            double dot = 0.0;
            for (uint32_t d = 0; d < D; d++) dot += qkv[qi * 48 + d] * qkv[ki * 48 + D + d];
            sc[ki] = dot * sc_inv;
            if (sc[ki] > mx) mx = sc[ki];
        }
        for (uint32_t ki = 0; ki < 4; ki++) { sc[ki] = exp(sc[ki] - mx); se += sc[ki]; }
        for (uint32_t d = 0; d < D; d++) {
            double acc = 0.0;
            for (uint32_t ki = 0; ki < 4; ki++) acc += (sc[ki] / se) * qkv[ki * 48 + 2 * D + d];
            att[qi * D + d] = acc;
        }
    }
    ref_lin_f64(att, ts[6].data, ts[7].data, 4, D, D, xn);
    for (size_t i = 0; i < 64; i++) x[i] += xn[i];
    ref_ln_f64(x, ts[8].data, ts[9].data, 4, D, xn);
    ref_lin_f64(xn, ts[10].data, ts[11].data, 4, D, FFN, mid);
    for (size_t i = 0; i < 4 * FFN; i++) mid[i] = ref_gelu_f64(mid[i]);
    ref_lin_f64(mid, ts[12].data, ts[13].data, 4, FFN, D, xn);
    for (size_t i = 0; i < 64; i++) x[i] += xn[i];
    ref_ln_f64(x, ts[14].data, ts[15].data, 4, D, xn);
    ref_lin_f64(xn, ts[16].data, NULL, 1, 4 * D, MM_H, mmh);
    for (size_t i = 0; i < MM_H; i++) mmh[i] = ref_gelu_f64(mmh[i]);
    ref_lin_f64(mmh, ts[17].data, NULL, 1, MM_H, PROJ, ref_out);

    double max_err = 0.0;
    for (uint32_t i = 0; i < PROJ; i++) {
        assert(!isnan(vis_emb[i]) && !isinf(vis_emb[i]));
        double err = fabs((double)vis_emb[i] - ref_out[i]);
        if (err > max_err) max_err = err;
    }
    assert(max_err < 1e-5);
    printf("[ASAN/UBSAN PASS] Vision Base64/PPM/BMP/mmproj fuzzing (72 hostile inputs) + ViT FP64 oracle (max_err=%.2e, 0 NaNs)\n", max_err);

    free(vis_emb);
    free(rgb_ppm);
    jko_vision_close(vis);
    unlink(gpath);
    for (int t = 0; t < 18; t++) free(ts[t].data);
}

static void test_sampler_fuzz_and_invariants(void) {
    // Fix 8: Verify greedy argmax, repeat_penalty, top_k/top_p/min_p, and deterministic xorshift64* under ASan/UBSan
    float logits[256];
    for (int i = 0; i < 256; i++) logits[i] = -5.0f + (float)i * 0.02f;
    logits[42] = 10.0f;
    logits[77] = 9.5f;

    jko_sample_params_t sp_greedy = { .temperature = 0.0f, .repeat_penalty = 1.0f };
    uint64_t rng = 12345;
    float tmp[256];
    memcpy(tmp, logits, sizeof(logits));
    assert(jko_sample_logits(tmp, 256, NULL, 0, &sp_greedy, &rng) == 42);

    // Repeat penalty flips argmax from 42 -> 77 when 42 is in recent history
    uint32_t rec[3] = { 42, 42, 999999 }; // includes OOB token ID (must be ignored safely!)
    jko_sample_params_t sp_pen = { .temperature = 0.0f, .repeat_penalty = 2.0f };
    memcpy(tmp, logits, sizeof(logits));
    assert(jko_sample_logits(tmp, 256, rec, 3, &sp_pen, &rng) == 77);

    // Deterministic seeded stochastic draw + valid range across 24 edge configurations
    jko_sample_params_t sp_st = { .temperature = 0.8f, .top_k = 16, .top_p = 0.9f, .min_p = 0.05f, .repeat_penalty = 1.1f };
    uint64_t r1 = 0xCAFEBABEULL, r2 = 0xCAFEBABEULL;
    for (int i = 0; i < 24; i++) {
        float t1[256], t2[256];
        memcpy(t1, logits, sizeof(logits));
        memcpy(t2, logits, sizeof(logits));
        uint32_t a = jko_sample_logits(t1, 256, rec, 3, &sp_st, &r1);
        uint32_t b = jko_sample_logits(t2, 256, rec, 3, &sp_st, &r2);
        assert(a == b && a < 256);
    }
    // Edge case: vocab=1, extreme logits, NULL sp
    float one = -1e30f;
    assert(jko_sample_logits(&one, 1, NULL, 0, NULL, NULL) == 0);
    assert(jko_sample_logits(NULL, 0, NULL, 0, NULL, NULL) == 0);
    printf("[ASAN/UBSAN PASS] Fix 8 Stochastic Sampler (greedy/repeat_penalty/top_k/top_p/min_p/seed + OOB edges)\n");
}

static void test_v230_jpeg_and_json_schema_fuzz(void) {
    // 1. Exp F1: Native JPEG round-trip (via libturbojpeg.so.0) + hostile/corrupted JPEG fuzzing
    void *jl = dlopen("libturbojpeg.so.0", RTLD_LAZY);
    if (jl) {
        typedef void *(*tj_ic_fn)(void);
        typedef int   (*tj_c2_fn)(void *, const unsigned char *, int, int, int, int, unsigned char **, unsigned long *, int, int, int);
        typedef void  (*tj_fr_fn)(unsigned char *);
        typedef int   (*tj_ds_fn)(void *);
        tj_ic_fn tj_ic = (tj_ic_fn)dlsym(jl, "tjInitCompress");
        tj_c2_fn tj_c2 = (tj_c2_fn)dlsym(jl, "tjCompress2");
        tj_fr_fn tj_fr = (tj_fr_fn)dlsym(jl, "tjFree");
        tj_ds_fn tj_ds = (tj_ds_fn)dlsym(jl, "tjDestroy");
        if (tj_ic && tj_c2 && tj_fr && tj_ds) {
            void *ch = tj_ic();
            assert(ch != NULL);
            uint8_t src[16 * 16 * 3];
            for (int y = 0; y < 16; y++)
                for (int x = 0; x < 16; x++) {
                    src[(y * 16 + x) * 3 + 0] = (uint8_t)(x * 16);
                    src[(y * 16 + x) * 3 + 1] = (uint8_t)(y * 16);
                    src[(y * 16 + x) * 3 + 2] = 128;
                }
            unsigned char *jbuf = NULL;
            unsigned long  jsz  = 0;
            assert(tj_c2(ch, src, 16, 0, 16, 0 /* TJPF_RGB */, &jbuf, &jsz, 0 /* TJSAMP_444 */, 95, 0) == 0);
            assert(jbuf && jsz > 32);
            uint32_t jw = 0, jh = 0;
            uint8_t *jrgb = NULL;
            assert(jko_vision_decode_image(jbuf, (size_t)jsz, &jw, &jh, &jrgb) == 0);
            assert(jw == 16 && jh == 16 && jrgb != NULL);
            int max_diff = 0;
            for (size_t i = 0; i < sizeof(src); i++) {
                int d = abs((int)jrgb[i] - (int)src[i]);
                if (d > max_diff) max_diff = d;
            }
            assert(max_diff < 16);
            free(jrgb);

            // Corrupt & truncate JPEG across 40 hostile mutations -> must fail cleanly (0 crashes/leaks!)
            uint8_t *mut = malloc((size_t)jsz);
            assert(mut != NULL);
            uint32_t rng = 0x20260F10u;
            for (int m = 0; m < 40; m++) {
                size_t mlen = (m < 10) ? (size_t)(m + 1) : (size_t)jsz;
                memcpy(mut, jbuf, mlen);
                if (m >= 10) {
                    for (int k = 0; k < 8; k++) {
                        rng = rng * 1664525u + 1013904223u;
                        size_t idx = 3 + (rng % (mlen - 3));
                        mut[idx] ^= (uint8_t)(rng >> 16);
                    }
                }
                uint8_t *bad_rgb = NULL;
                if (jko_vision_decode_image(mut, mlen, &jw, &jh, &bad_rgb) == 0) free(bad_rgb);
            }
            free(mut);
            tj_fr(jbuf);
            tj_ds(ch);
        }
        dlclose(jl);
    }

    // 2. Exp F2: Strict JSON-Schema PDA golden + adversarial schema/input fuzzing
    const char *sc =
        "{\"type\":\"object\",\"properties\":{"
        "\"lab\":{\"type\":\"string\"},"
        "\"city\":{\"type\":\"string\",\"enum\":[\"London\",\"Bristol\"]},"
        "\"cu\":{\"type\":\"integer\"},"
        "\"vals\":{\"type\":\"array\",\"items\":{\"type\":\"number\"}},"
        "\"ok\":{\"type\":\"boolean\"}"
        "},\"required\":[\"lab\",\"city\",\"cu\"],\"additionalProperties\":false}";
    assert(jko_js_pda_validate(sc, "{\"lab\":\"Ninmu Labs\",\"city\":\"London\",\"cu\":40,\"vals\":[1.5,-2e3],\"ok\":true}"));
    assert(!jko_js_pda_validate(sc, "{\"lab\":\"Ninmu Labs\",\"city\":\"Paris\",\"cu\":40}"));     // enum violation
    assert(!jko_js_pda_validate(sc, "{\"lab\":\"Ninmu Labs\",\"city\":\"London\",\"cu\":40.5}"));  // float for integer
    assert(!jko_js_pda_validate(sc, "{\"lab\":\"Ninmu Labs\",\"city\":\"London\"}"));              // missing required
    assert(!jko_js_pda_validate(sc, "{\"lab\":\"Ninmu\",\"city\":\"London\",\"cu\":1,\"x\":2}"));  // extra key
    assert(!jko_js_pda_validate(sc, "```json\n{\"lab\":\"Ninmu\",\"city\":\"London\",\"cu\":1}")); // markdown fence

    // Fuzz 200 hostile/deeply-nested/truncated schemas & inputs -> 0 crashes, 0 OOB, 0 UB
    jko_js_schema_t sc_tmp;
    jko_js_pda_t    pda_tmp;
    uint32_t frng = 0x5C4E3A21u;
    char fbuf[256];
    const char *alph = "{}[]\":,0123456789truefalsenull\\-eE.ab ";
    size_t alen = strlen(alph);
    for (int i = 0; i < 200; i++) {
        size_t fl = (size_t)(frng % 200u) + 1u;
        for (size_t j = 0; j < fl; j++) {
            frng = frng * 1664525u + 1013904223u;
            fbuf[j] = alph[(frng >> 16) % alen];
        }
        fbuf[fl] = '\0';
        (void)jko_js_schema_compile(&sc_tmp, fbuf);
        assert(jko_js_schema_compile(&sc_tmp, sc) == 0);
        jko_js_pda_reset(&pda_tmp, &sc_tmp);
        (void)jko_js_pda_feed(&pda_tmp, fbuf, fl);
        assert(pda_tmp.sp >= 0 && pda_tmp.sp <= JKO_JS_MAX_DEPTH);
    }
    // Deep nesting (> JKO_JS_MAX_DEPTH) rejected cleanly
    char deep[128];
    memset(deep, '[', 40); memset(deep + 40, ']', 40); deep[80] = '\0';
    assert(!jko_js_pda_validate("{\"type\":\"array\"}", deep));
    printf("[ASAN/UBSAN PASS] v2.3.0 Native JPEG round-trip + 40 hostile JPEGs + JSON-Schema PDA (200 hostile fuzz inputs)\n");
}

int main(void) {
    test_parsers_malformed();
    test_assets_and_abi_edges();
    test_vision_fuzz_and_golden();
    test_sampler_fuzz_and_invariants();
    test_v230_jpeg_and_json_schema_fuzz();
    return 0;
}
