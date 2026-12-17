/*
 * jaikooo — Optional Vision Encoder (--mmproj Qwen-VL / CLIP ViT, Ninmu Labs)
 * Zero VRAM / zero RAM allocated when --mmproj is not supplied.
 * Zero external link-time image dependencies: strict bounds-checked Base64 + PPM (P6) + BMP (24/32-bit) + PNG (lazy libz) + JPEG (lazy libturbojpeg).
 */
#include "jaikooo.h"

#include <dlfcn.h>
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static constexpr uint32_t VIS_MAX_DIM    = 4096;
static constexpr uint32_t VIS_MAX_ALIGN  = 560;
static constexpr uint32_t VIS_MAX_BLOCKS = 48;

typedef struct {
    const jko_gguf_tensor_t *ln1_w, *ln1_b;
    const jko_gguf_tensor_t *qkv_w, *qkv_b;
    const jko_gguf_tensor_t *q_w, *q_b, *k_w, *k_b, *v_w, *v_b;
    const jko_gguf_tensor_t *out_w, *out_b;
    const jko_gguf_tensor_t *ln2_w, *ln2_b;
    const jko_gguf_tensor_t *up_w, *up_b;
    const jko_gguf_tensor_t *dn_w, *dn_b;
} vis_blk_t;

struct jko_vision {
    jko_gguf_t gguf;
    uint32_t   patch_size;
    uint32_t   merge_size;
    uint32_t   v_dim;
    uint32_t   n_heads;
    uint32_t   n_blocks;
    uint32_t   proj_dim;
    const jko_gguf_tensor_t *patch_w, *patch_b, *pos_w;
    const jko_gguf_tensor_t *post_ln_w, *post_ln_b;
    const jko_gguf_tensor_t *mm0_w, *mm0_b, *mm2_w, *mm2_b;
    vis_blk_t  blks[VIS_MAX_BLOCKS];
    jko_vis_gemm_fn gpu_gemm;
    void           *gpu_ctx;
};

void jko_vision_set_gpu_gemm(jko_vision_t *v, jko_vis_gemm_fn fn, void *ctx) {
    if (!v) return;
    v->gpu_gemm = fn;
    v->gpu_ctx  = ctx;
}

static inline float vis_f16_to_f32(uint16_t h) {
    __m128i v = _mm_cvtsi32_si128((int)h);
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
}

static inline float vis_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static const uint8_t *vis_tptr(const jko_vision_t *v, const jko_gguf_tensor_t *t) {
    if (!t || !v->gguf.mmap_base) return NULL;
    size_t off = v->gguf.data_offset + (size_t)t->offset;
    if (off > v->gguf.file_size || t->nbytes > v->gguf.file_size - off) return NULL;
    return (const uint8_t *)v->gguf.mmap_base + off;
}

static bool vis_read_row(const jko_vision_t *v, const jko_gguf_tensor_t *t, uint64_t row, uint32_t K, float *dst) {
    const uint8_t *base = vis_tptr(v, t);
    if (!base) return false;
    if (t->type == 0) { // F32
        size_t boff = (size_t)row * K * 4;
        if (boff + (size_t)K * 4 > t->nbytes) return false;
        memcpy(dst, base + boff, (size_t)K * 4);
        return true;
    }
    if (t->type == 1) { // F16
        size_t boff = (size_t)row * K * 2;
        if (boff + (size_t)K * 2 > t->nbytes) return false;
        const uint16_t *p = (const uint16_t *)(base + boff);
        for (uint32_t i = 0; i < K; i++) dst[i] = vis_f16_to_f32(p[i]);
        return true;
    }
    if (t->type == 30) { // BF16
        size_t boff = (size_t)row * K * 2;
        if (boff + (size_t)K * 2 > t->nbytes) return false;
        const uint16_t *p = (const uint16_t *)(base + boff);
        for (uint32_t i = 0; i < K; i++) dst[i] = vis_bf16_to_f32(p[i]);
        return true;
    }
    if (t->type == 8 && (K % 32 == 0)) { // Q8_0
        uint32_t nb = K / 32;
        size_t boff = (size_t)row * nb * 34;
        if (boff + (size_t)nb * 34 > t->nbytes) return false;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *blk = base + boff + (size_t)b * 34;
            uint16_t dh; memcpy(&dh, blk, 2);
            float d = vis_f16_to_f32(dh);
            const int8_t *qs = (const int8_t *)(blk + 2);
            for (int j = 0; j < 32; j++) dst[b * 32 + j] = d * (float)qs[j];
        }
        return true;
    }
    return false;
}

static void vis_linear(const jko_vision_t *v, const jko_gguf_tensor_t *w, const jko_gguf_tensor_t *b,
                       const float *x, uint32_t M, uint32_t K, uint32_t N, float *y) {
    float *bvec = b ? malloc((size_t)N * sizeof(float)) : NULL;
    if (b && bvec && !vis_read_row(v, b, 0, N, bvec)) { free(bvec); bvec = NULL; }
    // Fix 10: Offload F16 / F32 ViT projections onto native gfx1151 WMMA / batch GEMM when GPU is attached!
    if (v->gpu_gemm && w && (w->type == 1 || w->type == 0)) {
        const uint8_t *wptr = vis_tptr(v, w);
        size_t need = (size_t)N * K * (w->type == 1 ? 2ULL : 4ULL);
        if (wptr && w->nbytes >= need && v->gpu_gemm(v->gpu_ctx, wptr, w->type == 1, x, M, K, N, y)) {
            if (bvec) {
                for (uint32_t m = 0; m < M; m++)
                    for (uint32_t n = 0; n < N; n++) y[(size_t)m * N + n] += bvec[n];
            }
            free(bvec);
            return;
        }
    }
    float *wrow = malloc((size_t)K * sizeof(float));
    if (!wrow) { free(bvec); return; }
    for (uint32_t n = 0; n < N; n++) {
        if (!vis_read_row(v, w, n, K, wrow)) memset(wrow, 0, (size_t)K * sizeof(float));
        float bv = bvec ? bvec[n] : 0.0f;
        for (uint32_t m = 0; m < M; m++) {
            const float *xm = x + (size_t)m * K;
            float acc = bv;
            for (uint32_t k = 0; k < K; k++) acc += xm[k] * wrow[k];
            y[(size_t)m * N + n] = acc;
        }
    }
    free(wrow);
    free(bvec);
}

static void vis_layernorm(const jko_vision_t *v, const jko_gguf_tensor_t *w, const jko_gguf_tensor_t *b,
                          const float *x, uint32_t M, uint32_t D, float *y) {
    float *wv = w ? malloc((size_t)D * sizeof(float)) : NULL;
    float *bv = b ? malloc((size_t)D * sizeof(float)) : NULL;
    if (w && wv && !vis_read_row(v, w, 0, D, wv)) { free(wv); wv = NULL; }
    if (b && bv && !vis_read_row(v, b, 0, D, bv)) { free(bv); bv = NULL; }
    for (uint32_t m = 0; m < M; m++) {
        const float *xm = x + (size_t)m * D;
        float *ym = y + (size_t)m * D;
        float mean = 0.0f;
        for (uint32_t d = 0; d < D; d++) mean += xm[d];
        mean /= (float)D;
        float var = 0.0f;
        for (uint32_t d = 0; d < D; d++) { float t = xm[d] - mean; var += t * t; }
        float inv = 1.0f / sqrtf(var / (float)D + 1e-6f);
        for (uint32_t d = 0; d < D; d++) {
            float n = (xm[d] - mean) * inv;
            ym[d] = (wv ? n * wv[d] : n) + (bv ? bv[d] : 0.0f);
        }
    }
    free(wv);
    free(bv);
}

static inline float vis_gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

int jko_vision_decode_base64(const char *b64, size_t b64_len, uint8_t *out, size_t out_cap) {
    if (!b64 || !out || b64_len == 0) return -1;
    // Strip optional "data:image/...;base64," prefix
    if (b64_len > 5 && strncmp(b64, "data:", 5) == 0) {
        const char *comma = memchr(b64, ',', b64_len);
        if (!comma) return -1;
        size_t skip = (size_t)((comma + 1) - b64);
        b64 += skip;
        b64_len -= skip;
    }
    size_t o = 0;
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < b64_len; i++) {
        unsigned char c = (unsigned char)b64[i];
        if (c == '=' || c == '\r' || c == '\n' || c == ' ' || c == '\t') continue;
        int val = -1;
        if (c >= 'A' && c <= 'Z') val = c - 'A';
        else if (c >= 'a' && c <= 'z') val = c - 'a' + 26;
        else if (c >= '0' && c <= '9') val = c - '0' + 52;
        else if (c == '+' || c == '-') val = 62;
        else if (c == '/' || c == '_') val = 63;
        else return -1;
        acc = (acc << 6) | (uint32_t)val;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (o >= out_cap) return -1;
            out[o++] = (uint8_t)((acc >> bits) & 0xFFu);
        }
    }
    return (int)o;
}

static bool ppm_next_uint(const uint8_t *data, size_t len, size_t *pos, uint32_t *out) {
    while (*pos < len) {
        uint8_t c = data[*pos];
        if (c == '#') { while (*pos < len && data[*pos] != '\n') (*pos)++; }
        else if (c == ' ' || c == '\t' || c == '\r' || c == '\n') (*pos)++;
        else break;
    }
    if (*pos >= len || data[*pos] < '0' || data[*pos] > '9') return false;
    uint64_t v = 0;
    while (*pos < len && data[*pos] >= '0' && data[*pos] <= '9') {
        v = v * 10 + (uint64_t)(data[*pos] - '0');
        if (v > 65535) return false;
        (*pos)++;
    }
    *out = (uint32_t)v;
    return true;
}

int jko_vision_decode_image(const uint8_t *data, size_t len, uint32_t *out_w, uint32_t *out_h, uint8_t **out_rgb) {
    if (!data || len < 8 || !out_w || !out_h || !out_rgb) return -1;
    *out_rgb = NULL;

    // Format 1: PPM P6 (binary RGB)
    if (data[0] == 'P' && data[1] == '6' && (data[2] == ' ' || data[2] == '\n' || data[2] == '\r' || data[2] == '\t')) {
        size_t pos = 2;
        uint32_t w = 0, h = 0, maxv = 0;
        if (!ppm_next_uint(data, len, &pos, &w) ||
            !ppm_next_uint(data, len, &pos, &h) ||
            !ppm_next_uint(data, len, &pos, &maxv)) return -1;
        if (pos >= len || w == 0 || h == 0 || w > VIS_MAX_DIM || h > VIS_MAX_DIM || maxv != 255) return -1;
        pos++; // single whitespace byte after maxv
        size_t need = (size_t)w * (size_t)h * 3ULL;
        if (pos > len || len - pos < need) return -1;
        uint8_t *rgb = malloc(need);
        if (!rgb) return -1;
        memcpy(rgb, data + pos, need);
        *out_w = w; *out_h = h; *out_rgb = rgb;
        return 0;
    }

    // Format 2: Uncompressed 24-bit or 32-bit BMP
    if (len >= 54 && data[0] == 'B' && data[1] == 'M') {
        uint32_t pix_off = 0, dib_sz = 0, comp = 0;
        int32_t  w_s = 0, h_s = 0;
        uint16_t bpp = 0;
        memcpy(&pix_off, data + 10, 4);
        memcpy(&dib_sz,  data + 14, 4);
        memcpy(&w_s,     data + 18, 4);
        memcpy(&h_s,     data + 22, 4);
        memcpy(&bpp,     data + 28, 2);
        memcpy(&comp,    data + 30, 4);
        if (dib_sz < 40 || comp != 0 || (bpp != 24 && bpp != 32)) return -1;
        if (w_s <= 0 || h_s == 0 || w_s > (int32_t)VIS_MAX_DIM) return -1;
        bool top_down = (h_s < 0);
        int64_t h_abs = top_down ? -(int64_t)h_s : (int64_t)h_s;
        if (h_abs > VIS_MAX_DIM) return -1;
        uint32_t w = (uint32_t)w_s, h = (uint32_t)h_abs;
        size_t bpp_bytes = (size_t)(bpp / 8);
        size_t stride = ((size_t)w * bpp_bytes + 3ULL) & ~3ULL;
        if (pix_off > len || (size_t)h * stride > len - pix_off) return -1;
        uint8_t *rgb = malloc((size_t)w * h * 3ULL);
        if (!rgb) return -1;
        for (uint32_t y = 0; y < h; y++) {
            uint32_t src_y = top_down ? y : (h - 1 - y);
            const uint8_t *row = data + pix_off + (size_t)src_y * stride;
            uint8_t *dst = rgb + (size_t)y * w * 3ULL;
            for (uint32_t x = 0; x < w; x++) {
                dst[x * 3 + 0] = row[x * bpp_bytes + 2];
                dst[x * 3 + 1] = row[x * bpp_bytes + 1];
                dst[x * 3 + 2] = row[x * bpp_bytes + 0];
            }
        }
        *out_w = w; *out_h = h; *out_rgb = rgb;
        return 0;
    }
    // Format 3: 8-bit Grayscale/RGB/RGBA PNG (zero link-time deps via lazy libz.so.1 inflate)
    static const uint8_t png_sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    if (len >= 33 && memcmp(data, png_sig, 8) == 0) {
        typedef int (*uncomp_fn)(uint8_t *, unsigned long *, const uint8_t *, unsigned long);
        void *zl = dlopen("libz.so.1", RTLD_LAZY);
        uncomp_fn uncomp = zl ? (uncomp_fn)dlsym(zl, "uncompress") : NULL;
        if (!uncomp) { if (zl) dlclose(zl); return -1; }
        uint32_t w = 0, h = 0, ch = 0;
        uint8_t *idat = NULL;
        size_t idat_len = 0, pos = 8;
        bool ok = false;
        while (pos + 12 <= len) {
            uint32_t clen = ((uint32_t)data[pos]<<24)|((uint32_t)data[pos+1]<<16)|((uint32_t)data[pos+2]<<8)|data[pos+3];
            const uint8_t *ct = data + pos + 4;
            if ((size_t)clen > len - pos - 12) break;
            const uint8_t *cd = data + pos + 8;
            if (memcmp(ct, "IHDR", 4) == 0 && clen == 13) {
                w = ((uint32_t)cd[0]<<24)|((uint32_t)cd[1]<<16)|((uint32_t)cd[2]<<8)|cd[3];
                h = ((uint32_t)cd[4]<<24)|((uint32_t)cd[5]<<16)|((uint32_t)cd[6]<<8)|cd[7];
                uint8_t bd = cd[8], ct_v = cd[9], comp = cd[10], flt = cd[11], ilc = cd[12];
                if (w == 0 || h == 0 || w > VIS_MAX_DIM || h > VIS_MAX_DIM || bd != 8 || comp || flt || ilc) break;
                ch = (ct_v == 0) ? 1 : ((ct_v == 2) ? 3 : ((ct_v == 6) ? 4 : 0));
                if (!ch) break;
            } else if (memcmp(ct, "IDAT", 4) == 0 && clen > 0) {
                if (idat_len + clen > (32ULL << 20)) break;
                uint8_t *nb = realloc(idat, idat_len + clen);
                if (!nb) break;
                idat = nb; memcpy(idat + idat_len, cd, clen); idat_len += clen;
            } else if (memcmp(ct, "IEND", 4) == 0) { ok = (w > 0 && h > 0 && ch > 0 && idat_len > 0); break; }
            pos += 12 + (size_t)clen;
        }
        int rc = -1;
        if (ok) {
            size_t stride = (size_t)w * ch, raw_sz = (size_t)h * (stride + 1);
            uint8_t *raw = malloc(raw_sz);
            unsigned long dlen = (unsigned long)raw_sz;
            if (raw && uncomp(raw, &dlen, idat, (unsigned long)idat_len) == 0 && dlen == raw_sz) {
                uint8_t *rgb = malloc((size_t)w * h * 3ULL);
                if (rgb) {
                    bool flt_ok = true;
                    for (uint32_t y = 0; y < h && flt_ok; y++) {
                        uint8_t *row = raw + (size_t)y * (stride + 1);
                        uint8_t ft = row[0], *cur = row + 1, *prv = (y > 0) ? (cur - (stride + 1)) : NULL;
                        if (ft > 4) { flt_ok = false; break; }
                        for (size_t x = 0; x < stride; x++) {
                            int a = (x >= ch) ? cur[x - ch] : 0;
                            int b = prv ? prv[x] : 0;
                            int c = (prv && x >= ch) ? prv[x - ch] : 0;
                            int p = 0;
                            if (ft == 1) p = a;
                            else if (ft == 2) p = b;
                            else if (ft == 3) p = (a + b) >> 1;
                            else if (ft == 4) {
                                int pa = abs(b - c), pb = abs(a - c), pc = abs(a + b - 2 * c);
                                p = (pa <= pb && pa <= pc) ? a : ((pb <= pc) ? b : c);
                            }
                            cur[x] = (uint8_t)(cur[x] + p);
                        }
                        uint8_t *dst = rgb + (size_t)y * w * 3ULL;
                        for (uint32_t x = 0; x < w; x++) {
                            dst[x * 3 + 0] = cur[x * ch + 0];
                            dst[x * 3 + 1] = cur[x * ch + (ch > 1 ? 1 : 0)];
                            dst[x * 3 + 2] = cur[x * ch + (ch > 1 ? 2 : 0)];
                        }
                    }
                    if (flt_ok) { *out_w = w; *out_h = h; *out_rgb = rgb; rc = 0; }
                    else free(rgb);
                }
            }
            free(raw);
        }
        free(idat);
        dlclose(zl);
        return rc;
    }

    // Format 4: Native JPEG (zero link-time deps via lazy libturbojpeg.so.0, strict OOB/dimension guards!)
    if (len >= 4 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF) {
        typedef void *(*tj_init_fn)(void);
        typedef int   (*tj_hdr_fn)(void *, const unsigned char *, unsigned long, int *, int *, int *, int *);
        typedef int   (*tj_dec_fn)(void *, const unsigned char *, unsigned long, unsigned char *, int, int, int, int, int);
        typedef int   (*tj_fin_fn)(void *);
        void *jl = dlopen("libturbojpeg.so.0", RTLD_LAZY);
        if (!jl) return -1;
        tj_init_fn tj_init = (tj_init_fn)dlsym(jl, "tjInitDecompress");
        tj_hdr_fn  tj_hdr  = (tj_hdr_fn) dlsym(jl, "tjDecompressHeader3");
        tj_dec_fn  tj_dec  = (tj_dec_fn) dlsym(jl, "tjDecompress2");
        tj_fin_fn  tj_fin  = (tj_fin_fn) dlsym(jl, "tjDestroy");
        int rc = -1;
        if (tj_init && tj_hdr && tj_dec && tj_fin) {
            void *h = tj_init();
            if (h) {
                int w = 0, ht = 0, subsamp = 0, cs = 0;
                if (tj_hdr(h, data, (unsigned long)len, &w, &ht, &subsamp, &cs) == 0 &&
                    w > 0 && ht > 0 && (uint32_t)w <= VIS_MAX_DIM && (uint32_t)ht <= VIS_MAX_DIM &&
                    (uint64_t)w * (uint64_t)ht <= (16ULL << 20)) {
                    uint8_t *rgb = malloc((size_t)w * (size_t)ht * 3ULL);
                    if (rgb) {
                        if (tj_dec(h, data, (unsigned long)len, rgb, w, 0, ht, 0 /* TJPF_RGB */, 0) == 0) {
                            *out_w = (uint32_t)w;
                            *out_h = (uint32_t)ht;
                            *out_rgb = rgb;
                            rc = 0;
                        } else {
                            free(rgb);
                        }
                    }
                }
                tj_fin(h);
            }
        }
        dlclose(jl);
        return rc;
    }
    return -1;
}

jko_vision_t *jko_vision_open(const char *mmproj_gguf_path) {
    if (!mmproj_gguf_path || !mmproj_gguf_path[0]) return NULL;
    jko_vision_t *v = calloc(1, sizeof(*v));
    if (!v) return NULL;
    if (jko_gguf_open(mmproj_gguf_path, &v->gguf) != 0) { free(v); return NULL; }

    v->patch_w = jko_gguf_find_tensor(&v->gguf, "v.patch_embd.weight");
    if (!v->patch_w) { jko_gguf_close(&v->gguf); free(v); return NULL; }
    v->patch_b   = jko_gguf_find_tensor(&v->gguf, "v.patch_embd.bias");
    v->pos_w     = jko_gguf_find_tensor(&v->gguf, "v.position_embd.weight");
    v->post_ln_w = jko_gguf_find_tensor(&v->gguf, "v.post_ln.weight");
    v->post_ln_b = jko_gguf_find_tensor(&v->gguf, "v.post_ln.bias");
    v->mm0_w     = jko_gguf_find_tensor(&v->gguf, "mm.0.weight");
    v->mm0_b     = jko_gguf_find_tensor(&v->gguf, "mm.0.bias");
    v->mm2_w     = jko_gguf_find_tensor(&v->gguf, "mm.2.weight");
    v->mm2_b     = jko_gguf_find_tensor(&v->gguf, "mm.2.bias");

    // Infer patch_size & v_dim from v.patch_embd.weight shape ([p,p,3,v_dim] or [3*p*p, v_dim])
    if (v->patch_w->n_dims >= 4) {
        v->patch_size = (uint32_t)v->patch_w->dims[0];
        v->v_dim      = (uint32_t)v->patch_w->dims[3];
    } else if (v->patch_w->n_dims == 2) {
        uint64_t in_dim = v->patch_w->dims[0];
        uint32_t ps = (uint32_t)lround(sqrt((double)in_dim / 3.0));
        v->patch_size = ps;
        v->v_dim      = (uint32_t)v->patch_w->dims[1];
    }
    if (v->patch_size < 4 || v->patch_size > 32 || v->v_dim == 0 || v->v_dim > 8192) {
        jko_gguf_close(&v->gguf); free(v); return NULL;
    }

    // Infer spatial merge factor from mm.0.weight input dimension (merge^2 * v_dim)
    v->merge_size = 1;
    if (v->mm0_w && v->mm0_w->n_dims >= 2) {
        if (v->mm0_w->dims[0] == (uint64_t)4 * v->v_dim) v->merge_size = 2;
        else if (v->mm0_w->dims[0] != v->v_dim) { jko_gguf_close(&v->gguf); free(v); return NULL; }
    }
    v->proj_dim = v->v_dim;
    if (v->mm2_w && v->mm2_w->n_dims >= 2) v->proj_dim = (uint32_t)v->mm2_w->dims[1];
    else if (v->mm0_w && v->mm0_w->n_dims >= 2) v->proj_dim = (uint32_t)v->mm0_w->dims[1];
    if (v->proj_dim == 0 || v->proj_dim > 8192) { jko_gguf_close(&v->gguf); free(v); return NULL; }

    v->n_heads = (v->v_dim >= 64 && (v->v_dim % 64 == 0)) ? (v->v_dim / 64) : ((v->v_dim % 16 == 0) ? (v->v_dim / 16) : 1);

    for (uint32_t i = 0; i < VIS_MAX_BLOCKS; i++) {
        char n[64];
        snprintf(n, sizeof(n), "v.blk.%u.attn_qkv.weight", i);
        const jko_gguf_tensor_t *qkv = jko_gguf_find_tensor(&v->gguf, n);
        snprintf(n, sizeof(n), "v.blk.%u.attn_q.weight", i);
        const jko_gguf_tensor_t *q = jko_gguf_find_tensor(&v->gguf, n);
        if (!qkv && !q) break;
        vis_blk_t *b = &v->blks[v->n_blocks++];
        b->qkv_w = qkv; b->q_w = q;
        snprintf(n, sizeof(n), "v.blk.%u.ln1.weight", i);      b->ln1_w = jko_gguf_find_tensor(&v->gguf, n);
        snprintf(n, sizeof(n), "v.blk.%u.ln1.bias", i);        b->ln1_b = jko_gguf_find_tensor(&v->gguf, n);
        snprintf(n, sizeof(n), "v.blk.%u.attn_qkv.bias", i);   b->qkv_b = jko_gguf_find_tensor(&v->gguf, n);
        snprintf(n, sizeof(n), "v.blk.%u.attn_q.bias", i);     b->q_b   = jko_gguf_find_tensor(&v->gguf, n);
        snprintf(n, sizeof(n), "v.blk.%u.attn_k.weight", i);   b->k_w   = jko_gguf_find_tensor(&v->gguf, n);
        snprintf(n, sizeof(n), "v.blk.%u.attn_k.bias", i);     b->k_b   = jko_gguf_find_tensor(&v->gguf, n);
        snprintf(n, sizeof(n), "v.blk.%u.attn_v.weight", i);   b->v_w   = jko_gguf_find_tensor(&v->gguf, n);
        snprintf(n, sizeof(n), "v.blk.%u.attn_v.bias", i);     b->v_b   = jko_gguf_find_tensor(&v->gguf, n);
        snprintf(n, sizeof(n), "v.blk.%u.attn_out.weight", i); b->out_w = jko_gguf_find_tensor(&v->gguf, n);
        snprintf(n, sizeof(n), "v.blk.%u.attn_out.bias", i);   b->out_b = jko_gguf_find_tensor(&v->gguf, n);
        snprintf(n, sizeof(n), "v.blk.%u.ln2.weight", i);      b->ln2_w = jko_gguf_find_tensor(&v->gguf, n);
        snprintf(n, sizeof(n), "v.blk.%u.ln2.bias", i);        b->ln2_b = jko_gguf_find_tensor(&v->gguf, n);
        snprintf(n, sizeof(n), "v.blk.%u.ffn_up.weight", i);   b->up_w  = jko_gguf_find_tensor(&v->gguf, n);
        snprintf(n, sizeof(n), "v.blk.%u.ffn_up.bias", i);     b->up_b  = jko_gguf_find_tensor(&v->gguf, n);
        snprintf(n, sizeof(n), "v.blk.%u.ffn_down.weight", i); b->dn_w  = jko_gguf_find_tensor(&v->gguf, n);
        snprintf(n, sizeof(n), "v.blk.%u.ffn_down.bias", i);   b->dn_b  = jko_gguf_find_tensor(&v->gguf, n);
    }

    printf("[jaikooo/vision] Loaded mmproj: patch=%u merge=%u v_dim=%u blocks=%u heads=%u proj_dim=%u\n",
           v->patch_size, v->merge_size, v->v_dim, v->n_blocks, v->n_heads, v->proj_dim);
    return v;
}

void jko_vision_close(jko_vision_t *v) {
    if (!v) return;
    jko_gguf_close(&v->gguf);
    free(v);
}

uint32_t jko_vision_proj_dim(const jko_vision_t *v) {
    return v ? v->proj_dim : 0;
}

int jko_vision_encode_rgb(
    const jko_vision_t *v,
    const uint8_t      *rgb,
    uint32_t            w,
    uint32_t            h,
    uint32_t           *out_n_tokens,
    float             **out_embeds) {
    if (!v || !rgb || w == 0 || h == 0 || w > VIS_MAX_DIM || h > VIS_MAX_DIM || !out_n_tokens || !out_embeds) return -1;
    *out_n_tokens = 0; *out_embeds = NULL;

    const uint32_t unit = v->patch_size * v->merge_size;
    uint32_t aw = ((w + unit - 1) / unit) * unit;
    uint32_t ah = ((h + unit - 1) / unit) * unit;
    uint32_t max_u = (VIS_MAX_ALIGN / unit) * unit;
    if (max_u < unit) max_u = unit;
    if (aw > max_u) aw = max_u;
    if (ah > max_u) ah = max_u;

    const uint32_t gh = ah / v->patch_size;
    const uint32_t gw = aw / v->patch_size;
    const uint32_t n_patches = gh * gw;
    const uint32_t p_in = 3 * v->patch_size * v->patch_size;
    const uint32_t D = v->v_dim;

    // 1. Bilinear resize + ImageNet normalize into [n_patches, 3*p*p]
    static const float MEAN[3] = { 0.48145466f, 0.4578275f, 0.40821073f };
    static const float STD[3]  = { 0.26862954f, 0.26130258f, 0.27577711f };
    float *patches = malloc((size_t)n_patches * p_in * sizeof(float));
    float *x       = malloc((size_t)n_patches * D * sizeof(float));
    float *xn      = malloc((size_t)n_patches * D * sizeof(float));
    if (!patches || !x || !xn) { free(patches); free(x); free(xn); return -1; }

    for (uint32_t py = 0; py < gh; py++) {
        for (uint32_t px = 0; px < gw; px++) {
            float *dst = patches + (size_t)(py * gw + px) * p_in;
            for (uint32_t c = 0; c < 3; c++) {
                for (uint32_t dy = 0; dy < v->patch_size; dy++) {
                    uint32_t iy = (uint32_t)(((uint64_t)(py * v->patch_size + dy) * h) / ah);
                    if (iy >= h) iy = h - 1;
                    for (uint32_t dx = 0; dx < v->patch_size; dx++) {
                        uint32_t ix = (uint32_t)(((uint64_t)(px * v->patch_size + dx) * w) / aw);
                        if (ix >= w) ix = w - 1;
                        float val = (float)rgb[((size_t)iy * w + ix) * 3 + c] / 255.0f;
                        dst[(c * v->patch_size + dy) * v->patch_size + dx] = (val - MEAN[c]) / STD[c];
                    }
                }
            }
        }
    }

    // 2. Patch embedding linear projection (+ optional learned positional embedding)
    vis_linear(v, v->patch_w, v->patch_b, patches, n_patches, p_in, D, x);
    free(patches);
    if (v->pos_w && v->pos_w->dims[0] == D) {
        float *pos_r = malloc((size_t)D * sizeof(float));
        uint64_t max_pos = v->pos_w->dims[1];
        if (pos_r) {
            for (uint32_t p = 0; p < n_patches && p < max_pos; p++) {
                if (vis_read_row(v, v->pos_w, p, D, pos_r)) {
                    for (uint32_t d = 0; d < D; d++) x[(size_t)p * D + d] += pos_r[d];
                }
            }
            free(pos_r);
        }
    }

    // 3. ViT transformer blocks
    const uint32_t nh = v->n_heads;
    const uint32_t hd = D / nh;
    const float scale = 1.0f / sqrtf((float)hd);
    float *qkv  = malloc((size_t)n_patches * 3 * D * sizeof(float));
    float *att  = malloc((size_t)n_patches * D * sizeof(float));
    float *sc   = malloc((size_t)n_patches * sizeof(float));
    for (uint32_t il = 0; il < v->n_blocks && qkv && att && sc; il++) {
        const vis_blk_t *b = &v->blks[il];
        vis_layernorm(v, b->ln1_w, b->ln1_b, x, n_patches, D, xn);
        if (b->qkv_w) {
            vis_linear(v, b->qkv_w, b->qkv_b, xn, n_patches, D, 3 * D, qkv);
        } else if (b->q_w && b->k_w && b->v_w) {
            vis_linear(v, b->q_w, b->q_b, xn, n_patches, D, D, qkv);
            vis_linear(v, b->k_w, b->k_b, xn, n_patches, D, D, qkv + (size_t)n_patches * D);
            vis_linear(v, b->v_w, b->v_b, xn, n_patches, D, D, qkv + (size_t)n_patches * 2 * D);
        }
        bool interleaved = (b->qkv_w != NULL);
        for (uint32_t qi = 0; qi < n_patches; qi++) {
            for (uint32_t hi = 0; hi < nh; hi++) {
                const float *qh = interleaved ? (qkv + (size_t)qi * 3 * D + hi * hd)
                                              : (qkv + (size_t)qi * D + hi * hd);
                float mx = -1e30f;
                for (uint32_t ki = 0; ki < n_patches; ki++) {
                    const float *kh = interleaved ? (qkv + (size_t)ki * 3 * D + D + hi * hd)
                                                  : (qkv + (size_t)(n_patches + ki) * D + hi * hd);
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < hd; d++) dot += qh[d] * kh[d];
                    sc[ki] = dot * scale;
                    if (sc[ki] > mx) mx = sc[ki];
                }
                float se = 0.0f;
                for (uint32_t ki = 0; ki < n_patches; ki++) { sc[ki] = expf(sc[ki] - mx); se += sc[ki]; }
                float inv_se = (se > 0.0f) ? (1.0f / se) : 0.0f;
                float *oh = att + (size_t)qi * D + hi * hd;
                memset(oh, 0, (size_t)hd * sizeof(float));
                for (uint32_t ki = 0; ki < n_patches; ki++) {
                    float w_p = sc[ki] * inv_se;
                    const float *vh = interleaved ? (qkv + (size_t)ki * 3 * D + 2 * D + hi * hd)
                                                  : (qkv + (size_t)(2 * n_patches + ki) * D + hi * hd);
                    for (uint32_t d = 0; d < hd; d++) oh[d] += w_p * vh[d];
                }
            }
        }
        if (b->out_w) {
            vis_linear(v, b->out_w, b->out_b, att, n_patches, D, D, xn);
            for (size_t i = 0; i < (size_t)n_patches * D; i++) x[i] += xn[i];
        }
        if (b->up_w && b->dn_w) {
            uint32_t ffn = (uint32_t)b->up_w->dims[1];
            vis_layernorm(v, b->ln2_w, b->ln2_b, x, n_patches, D, xn);
            float *mid = malloc((size_t)n_patches * ffn * sizeof(float));
            if (mid) {
                vis_linear(v, b->up_w, b->up_b, xn, n_patches, D, ffn, mid);
                for (size_t i = 0; i < (size_t)n_patches * ffn; i++) mid[i] = vis_gelu(mid[i]);
                vis_linear(v, b->dn_w, b->dn_b, mid, n_patches, ffn, D, xn);
                for (size_t i = 0; i < (size_t)n_patches * D; i++) x[i] += xn[i];
                free(mid);
            }
        }
    }
    free(qkv); free(att); free(sc);

    // 4. Post-LN + Spatial Merger (merge x merge -> proj_dim)
    if (v->post_ln_w) {
        vis_layernorm(v, v->post_ln_w, v->post_ln_b, x, n_patches, D, xn);
        memcpy(x, xn, (size_t)n_patches * D * sizeof(float));
    }
    free(xn);

    const uint32_t m = v->merge_size;
    const uint32_t mh_n = gh / m, mw_n = gw / m;
    const uint32_t n_merged = mh_n * mw_n;
    const uint32_t m_in = m * m * D;
    float *merged = malloc((size_t)n_merged * m_in * sizeof(float));
    float *out    = malloc((size_t)n_merged * v->proj_dim * sizeof(float));
    if (!merged || !out) { free(x); free(merged); free(out); return -1; }

    for (uint32_t my = 0; my < mh_n; my++) {
        for (uint32_t mx = 0; mx < mw_n; mx++) {
            float *dst = merged + (size_t)(my * mw_n + mx) * m_in;
            uint32_t slot = 0;
            for (uint32_t dy = 0; dy < m; dy++) {
                for (uint32_t dx = 0; dx < m; dx++) {
                    uint32_t p_idx = (my * m + dy) * gw + (mx * m + dx);
                    memcpy(dst + (size_t)slot * D, x + (size_t)p_idx * D, (size_t)D * sizeof(float));
                    slot++;
                }
            }
        }
    }
    free(x);

    if (v->mm0_w && v->mm2_w) {
        uint32_t mm_h = (uint32_t)v->mm0_w->dims[1];
        float *mh = malloc((size_t)n_merged * mm_h * sizeof(float));
        if (!mh) { free(merged); free(out); return -1; }
        vis_linear(v, v->mm0_w, v->mm0_b, merged, n_merged, m_in, mm_h, mh);
        for (size_t i = 0; i < (size_t)n_merged * mm_h; i++) mh[i] = vis_gelu(mh[i]);
        vis_linear(v, v->mm2_w, v->mm2_b, mh, n_merged, mm_h, v->proj_dim, out);
        free(mh);
    } else if (v->mm0_w) {
        vis_linear(v, v->mm0_w, v->mm0_b, merged, n_merged, m_in, v->proj_dim, out);
    } else {
        memcpy(out, merged, (size_t)n_merged * v->proj_dim * sizeof(float));
    }
    free(merged);

    *out_n_tokens = n_merged;
    *out_embeds   = out;
    return 0;
}
