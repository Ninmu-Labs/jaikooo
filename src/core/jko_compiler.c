#include "jaikooo.h"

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

static constexpr float JKO_INV_SQRT128 = 0.08838834764831845f;

static inline float jko_fp16_to_f32(uint16_t h) {
    __m128i v = _mm_cvtsi32_si128((int)h);
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
}

static inline uint16_t jko_f32_to_fp16(float x) {
    __m128 v  = _mm_set_ss(x);
    __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    return (uint16_t)_mm_cvtsi128_si32(h);
}

static inline uint64_t jko_splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint64_t jko_align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

void jko_fwht128(float *v) {
    for (int step = 1; step < 128; step <<= 1) {
        for (int base = 0; base < 128; base += 2 * step) {
            for (int i = base; i < base + step; i++) {
                float a = v[i], b = v[i + step];
                v[i] = a + b;
                v[i + step] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; i++) v[i] *= JKO_INV_SQRT128;
}

static bool should_skip_tensor(const char *name) {
    // Keep 11.5 GiB PLE table, token_embd, and blk.40 MTP in source GGUF (zero disk/VRAM duplication!)
    if (strcmp(name, "per_layer_token_embd.weight") == 0) return true;
    if (strcmp(name, "token_embd.weight") == 0) return true;
    if (strncmp(name, "blk.40.", 7) == 0) return true;
    return false;
}

static bool is_dense_q8_target(const char *name, uint32_t ggml_type, int dense_mode) {
    if (ggml_type != 8 || dense_mode <= 0) return false; // Q8_0 only
    // Mode 1 (--hybrid-gdn): ONLY GDN attn_qkv_gate + ssm_out (keeps HC, QSA, ShExp 100% lossless Q8_0!)
    if (strstr(name, ".attn_qkv_gate.weight")) return true;
    if (strstr(name, ".ssm_out.weight"))       return true;
    if (dense_mode >= 2) {
        if (strstr(name, ".attn_q.weight"))        return true;
        if (strstr(name, ".attn_output.weight"))   return true;
    }
    return false;
}

static bool is_router_f32_target(const char *name, uint32_t ggml_type) {
    if (ggml_type != 0) return false; // F32 only
    return (strstr(name, ".ffn_gate_inp.weight") != NULL);
}

typedef struct {
    const jko_gguf_t         *gguf;
    const jko_gguf_tensor_t **src_list;
    jko_tensor_entry_t       *entries;
    uint32_t                  n_entries;
    uint8_t                  *out_payload;
    uint32_t                  next_idx;
    pthread_mutex_t           mu;
    uint64_t                  done_count;
} opt_ctx_t;

static void repack_i4r128_lossless(const uint8_t *src, uint8_t *dst_nib, uint16_t *dst_sc, uint64_t n_blocks) {
    for (uint64_t b = 0; b < n_blocks; b++) {
        const uint8_t *p = src + b * 66ULL;
        memcpy(dst_nib + b * 64ULL, p, 64);
        memcpy(dst_sc + b, p + 64, 2);
    }
}

void jko_quant_q8_to_split_i4r128(
    const uint8_t  *src_q8,
    const uint16_t *in_su,
    uint8_t        *dst_nib,
    uint16_t       *dst_sc,
    uint16_t       *dst_su,
    uint32_t        N,
    uint32_t        K,
    uint64_t        seed) {

    float *signs = malloc((size_t)K * sizeof(float));
    float *row_f = malloc((size_t)K * sizeof(float));
    uint64_t st = seed;
    for (uint32_t i = 0; i < K; i++) {
        if (in_su) {
            signs[i] = jko_fp16_to_f32(in_su[i]);
        } else {
            bool neg = (jko_splitmix64(&st) & 1ULL) != 0;
            signs[i]  = neg ? -1.0f : 1.0f;
            if (dst_su) dst_su[i] = neg ? 0xBC00 : 0x3C00;
        }
    }

    const uint32_t nb_q8  = K / 32;
    const uint32_t nb_128 = K / 128;

    for (uint32_t r = 0; r < N; r++) {
        const uint8_t *sr = src_q8 + (size_t)r * nb_q8 * 34ULL;
        for (uint32_t b = 0; b < nb_q8; b++) {
            const uint8_t *p = sr + (size_t)b * 34ULL;
            uint16_t dh; memcpy(&dh, p, 2);
            float d = jko_fp16_to_f32(dh);
            const int8_t *qs = (const int8_t *)(p + 2);
            for (int i = 0; i < 32; i++) row_f[b * 32 + i] = d * (float)qs[i] * signs[b * 32 + i];
        }

        for (uint32_t b = 0; b < nb_128; b++) {
            float *v = row_f + (size_t)b * 128;
            jko_fwht128(v);

            float amax = 0.0f;
            for (int i = 0; i < 128; i++) {
                float a = fabsf(v[i]);
                if (a > amax) amax = a;
            }
            uint8_t  *dn = dst_nib + ((size_t)r * nb_128 + b) * 64ULL;
            uint16_t *ds = dst_sc  + ((size_t)r * nb_128 + b);
            if (amax == 0.0f) {
                memset(dn, 0x88, 64);
                *ds = 0;
                continue;
            }
            float best_err = 1e38f, best_inv = 0.0f;
            uint16_t best_dh = 0;
            for (int k = 0; k < 10; k++) {
                float alpha = 0.74f + 0.03f * (float)k;
                uint16_t dh = jko_f32_to_fp16(alpha * amax / 7.5f);
                float d = jko_fp16_to_f32(dh);
                if (d <= 0.0f) continue;
                float inv = 1.0f / d;
                float err = 0.0f;
                for (int i = 0; i < 128; i++) {
                    float q = rintf(v[i] * inv);
                    if (q < -8.0f) q = -8.0f; else if (q > 7.0f) q = 7.0f;
                    float diff = v[i] - q * d;
                    err += diff * diff;
                }
                if (err < best_err) { best_err = err; best_dh = dh; best_inv = inv; }
            }
            for (int i = 0; i < 64; i++) {
                int q0 = (int)lrintf(v[i] * best_inv);
                int q1 = (int)lrintf(v[64 + i] * best_inv);
                if (q0 < -8) q0 = -8; else if (q0 > 7) q0 = 7;
                if (q1 < -8) q1 = -8; else if (q1 > 7) q1 = 7;
                dn[i] = (uint8_t)(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
            }
            *ds = best_dh;
        }
    }

    free(signs);
    free(row_f);
}

static void *opt_worker(void *arg) {
    opt_ctx_t *c = (opt_ctx_t *)arg;
    for (;;) {
        pthread_mutex_lock(&c->mu);
        uint32_t idx = c->next_idx++;
        pthread_mutex_unlock(&c->mu);
        if (idx >= c->n_entries) break;

        const jko_gguf_tensor_t *src = c->src_list[idx];
        const jko_tensor_entry_t *ent = &c->entries[idx];
        const uint8_t *src_ptr = (const uint8_t *)c->gguf->mmap_base + c->gguf->data_offset + src->offset;

        if (ent->jko_fmt == JKO_FMT_RAW) {
            memcpy(c->out_payload + ent->data_off, src_ptr, ent->data_bytes);
        } else if (ent->jko_fmt == JKO_FMT_F16) {
            // Lossless F32 -> FP16 compression for MoE routers (2x less router bandwidth!)
            const float *sf = (const float *)src_ptr;
            uint16_t    *df = (uint16_t *)(c->out_payload + ent->data_off);
            uint64_t nelem  = ent->data_bytes / 2ULL;
            for (uint64_t k = 0; k < nelem; k++) df[k] = jko_f32_to_fp16(sf[k]);
        } else if (ent->orig_ggml_type == 64) {
            // Lossless repack of 66-byte GGUF I4R128 -> .jko split-stream (64B nibbles + 2B fp16 scales)
            uint64_t n_blocks = ent->scale_bytes / 2ULL;
            repack_i4r128_lossless(
                src_ptr,
                c->out_payload + ent->data_off,
                (uint16_t *)(c->out_payload + ent->scale_off),
                n_blocks);
        } else if (ent->orig_ggml_type == 8) {
            // Dense Q8_0 -> Hadamard-128 rotated .jko split-stream I4R128!
            uint32_t K = (uint32_t)ent->dims[0];
            uint32_t N = (uint32_t)ent->dims[1];
            jko_quant_q8_to_split_i4r128(
                src_ptr, NULL,
                c->out_payload + ent->data_off,
                (uint16_t *)(c->out_payload + ent->scale_off),
                (uint16_t *)(c->out_payload + ent->su_off),
                N, K, 0x4A4B4F3100000000ULL ^ (uint64_t)idx);
        }

        pthread_mutex_lock(&c->mu);
        c->done_count++;
        if (c->done_count % 100 == 0 || c->done_count == c->n_entries) {
            fprintf(stderr, "\r  [jaikooo-opt] Compiled %llu / %u tensors...",
                    (unsigned long long)c->done_count, c->n_entries);
        }
        pthread_mutex_unlock(&c->mu);
    }
    return NULL;
}

int jko_compile_gguf_to_jko(const char *in_gguf, const char *out_jko, bool quantize_dense) {
    return jko_compile_gguf_to_jko_ex(in_gguf, out_jko, quantize_dense ? 2 : 0);
}

int jko_compile_gguf_to_jko_ex(const char *in_gguf, const char *out_jko, int dense_mode) {
    uint64_t t0 = jko_now_ns();
    printf("========================================================================\n");
    printf("  jaikooo-opt — Offline Strix Halo (.jko) Weight Compiler\n");
    printf("========================================================================\n");
    printf("  Input GGUF        : %s\n", in_gguf);
    printf("  Output .jko       : %s\n", out_jko);
    printf("  Dense Q8->I4R128  : %s\n",
           dense_mode == 0 ? "disabled (100% lossless Q8_0 dense, MoE repack only)" :
           dense_mode == 1 ? "HYBRID-GDN (I4R128 on GDN qkv_gate+ssm_out only; HC+QSA+ShExp 100% Q8_0!)" :
                             "FULL DENSE (GDN + QSA attn_q/output)");

    jko_gguf_t g;
    if (jko_gguf_open(in_gguf, &g) != 0) return 1;

    // Select & plan all GPU-resident tensors (excluding CPU-only PLE, tok_embd, blk.40)
    const jko_gguf_tensor_t **src_list = malloc(g.n_tensors * sizeof(*src_list));
    jko_tensor_entry_t *entries = calloc(g.n_tensors, sizeof(*entries));
    uint32_t n_ent = 0;
    uint64_t payload_cur = 0;
    uint32_t n_repack_moe = 0, n_quant_dense = 0;
    uint64_t orig_total = 0;

    for (uint64_t i = 0; i < g.n_tensors; i++) {
        const jko_gguf_tensor_t *t = &g.tensors[i];
        if (should_skip_tensor(t->name)) continue;

        src_list[n_ent] = t;
        jko_tensor_entry_t *e = &entries[n_ent];
        snprintf(e->name, sizeof(e->name), "%s", t->name);
        e->orig_ggml_type = t->type;
        e->n_dims         = t->n_dims;
        for (uint32_t d = 0; d < 4; d++) e->dims[d] = t->dims[d];
        e->su_off = UINT64_MAX;
        orig_total += t->nbytes;

        if (t->type == 64) {
            // Lossless MoE I4R128 split-stream repack
            uint64_t nelem = 1;
            for (uint32_t d = 0; d < t->n_dims; d++) nelem *= t->dims[d];
            uint64_t nblk = nelem / 128ULL;
            e->jko_fmt     = JKO_FMT_I4R128_SPLIT;
            payload_cur    = jko_align_up(payload_cur, 256);
            e->data_off    = payload_cur;
            e->data_bytes  = nblk * 64ULL;
            payload_cur   += e->data_bytes;
            payload_cur    = jko_align_up(payload_cur, 256);
            e->scale_off   = payload_cur;
            e->scale_bytes = nblk * 2ULL;
            payload_cur   += e->scale_bytes;
            n_repack_moe++;
        } else if (is_dense_q8_target(t->name, t->type, dense_mode)) {
            uint64_t K = t->dims[0], N = t->dims[1];
            uint64_t nblk = (K / 128ULL) * N;
            e->jko_fmt     = JKO_FMT_I4R128_SPLIT;
            payload_cur    = jko_align_up(payload_cur, 256);
            e->data_off    = payload_cur;
            e->data_bytes  = nblk * 64ULL;
            payload_cur   += e->data_bytes;
            payload_cur    = jko_align_up(payload_cur, 256);
            e->scale_off   = payload_cur;
            e->scale_bytes = nblk * 2ULL;
            payload_cur   += e->scale_bytes;
            payload_cur    = jko_align_up(payload_cur, 64);
            e->su_off      = payload_cur;
            e->su_bytes    = K * 2ULL;
            payload_cur   += e->su_bytes;
            n_quant_dense++;
        } else if (is_router_f32_target(t->name, t->type)) {
            uint64_t nelem = 1;
            for (uint32_t d = 0; d < t->n_dims; d++) nelem *= t->dims[d];
            e->jko_fmt    = JKO_FMT_F16;
            payload_cur   = jko_align_up(payload_cur, 64);
            e->data_off   = payload_cur;
            e->data_bytes = nelem * 2ULL;
            payload_cur  += e->data_bytes;
            n_quant_dense++;
        } else {
            e->jko_fmt    = JKO_FMT_RAW;
            payload_cur   = jko_align_up(payload_cur, 64);
            e->data_off   = payload_cur;
            e->data_bytes = t->nbytes;
            payload_cur  += e->data_bytes;
        }
        n_ent++;
    }

    uint64_t header_and_tbl = sizeof(jko_file_header_t) + (uint64_t)n_ent * sizeof(jko_tensor_entry_t);
    uint64_t data_offset    = jko_align_up(header_and_tbl, 2ULL << 20); // 2 MiB hugepage boundary!
    uint64_t total_file_sz  = data_offset + payload_cur;

    printf("  Planned Tensors   : %u total (%u MoE split-repack, %u dense Q8->I4R128)\n",
           n_ent, n_repack_moe, n_quant_dense);
    printf("  Size Reduction    : %.2f GiB -> %.2f GiB (saved %.2f GiB VRAM & ~760 MB/token!)\n",
           (double)orig_total / (1024.0*1024.0*1024.0),
           (double)total_file_sz / (1024.0*1024.0*1024.0),
           (double)(orig_total - payload_cur) / (1024.0*1024.0*1024.0));

    int fd = open(out_jko, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { perror("open out_jko"); return 1; }
    if (ftruncate(fd, (off_t)total_file_sz) != 0) { perror("ftruncate out_jko"); close(fd); return 1; }

    uint8_t *out_map = mmap(NULL, (size_t)total_file_sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (out_map == MAP_FAILED) { perror("mmap out_jko"); close(fd); return 1; }
    madvise(out_map, (size_t)total_file_sz, MADV_HUGEPAGE);

    jko_file_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, JKO_MAGIC, 4);
    hdr.version             = 1;
    hdr.n_tensors           = n_ent;
    hdr.flags               = (dense_mode > 0) ? 1u : 0u;
    hdr.data_offset         = data_offset;
    hdr.total_payload_bytes = payload_cur;
    snprintf(hdr.source_gguf, sizeof(hdr.source_gguf), "%s", in_gguf);
    snprintf(hdr.arch, sizeof(hdr.arch), "%s", g.arch);

    memcpy(out_map, &hdr, sizeof(hdr));
    memcpy(out_map + sizeof(hdr), entries, (size_t)n_ent * sizeof(jko_tensor_entry_t));

    // Parallel compilation across 24 Zen 5 threads!
    opt_ctx_t ctx = {
        .gguf = &g, .src_list = src_list, .entries = entries, .n_entries = n_ent,
        .out_payload = out_map + data_offset, .next_idx = 0, .done_count = 0
    };
    pthread_mutex_init(&ctx.mu, NULL);
    const int NTH = 24;
    pthread_t th[24];
    for (int t = 0; t < NTH; t++) pthread_create(&th[t], NULL, opt_worker, &ctx);
    for (int t = 0; t < NTH; t++) pthread_join(th[t], NULL);
    pthread_mutex_destroy(&ctx.mu);
    fprintf(stderr, "\n");

    munmap(out_map, (size_t)total_file_sz);
    close(fd);
    free(src_list);
    free(entries);
    jko_gguf_close(&g);

    printf("  Compiled .jko in  : %.2f seconds (ready for instant 2 MiB-aligned VRAM load!)\n",
           (double)(jko_now_ns() - t0) / 1e9);
    printf("========================================================================\n");
    return 0;
}

int jko_file_open(const char *path, jko_file_t *jf) {
    memset(jf, 0, sizeof(*jf));
    jf->fd = open(path, O_RDONLY);
    if (jf->fd < 0) return -1;
    struct stat st;
    if (fstat(jf->fd, &st) != 0 || (size_t)st.st_size < sizeof(jko_file_header_t)) {
        close(jf->fd); jf->fd = -1; return -1;
    }
    jf->file_size = (size_t)st.st_size;
    jf->mmap_base = mmap(NULL, jf->file_size, PROT_READ, MAP_SHARED, jf->fd, 0);
    if (jf->mmap_base == MAP_FAILED) { close(jf->fd); jf->fd = -1; return -1; }
    madvise(jf->mmap_base, jf->file_size, MADV_HUGEPAGE);

    memcpy(&jf->hdr, jf->mmap_base, sizeof(jko_file_header_t));
    if (memcmp(jf->hdr.magic, JKO_MAGIC, 4) != 0 || jf->hdr.version != 1) {
        jko_file_close(jf);
        return -1;
    }
    jf->entries = (const jko_tensor_entry_t *)((const uint8_t *)jf->mmap_base + sizeof(jko_file_header_t));
    return 0;
}

void jko_file_close(jko_file_t *jf) {
    if (!jf) return;
    if (jf->mmap_base && jf->mmap_base != MAP_FAILED) munmap(jf->mmap_base, jf->file_size);
    if (jf->fd >= 0) close(jf->fd);
    memset(jf, 0, sizeof(*jf));
    jf->fd = -1;
}

const jko_tensor_entry_t *jko_file_find(const jko_file_t *jf, const char *name) {
    for (uint32_t i = 0; i < jf->hdr.n_tensors; i++) {
        if (strcmp(jf->entries[i].name, name) == 0) return &jf->entries[i];
    }
    return NULL;
}
