#include "jaikooo.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    const uint8_t *base;
    size_t         size;
    size_t         pos;
} reader_t;

__attribute__((noinline))
static bool r_skip(reader_t *r, size_t n) {
    if (n > r->size - r->pos) return false;
    r->pos += n;
    return true;
}

__attribute__((noinline))
static bool r_u32(reader_t *r, uint32_t *out) {
    if (4 > r->size - r->pos) return false;
    memcpy(out, r->base + r->pos, 4);
    r->pos += 4;
    return true;
}

__attribute__((noinline))
static bool r_u64(reader_t *r, uint64_t *out) {
    if (8 > r->size - r->pos) return false;
    memcpy(out, r->base + r->pos, 8);
    r->pos += 8;
    return true;
}

__attribute__((noinline))
static bool r_str_view(reader_t *r, const char **ptr, size_t *len) {
    uint64_t n = 0;
    if (!r_u64(r, &n) || n > r->size - r->pos) return false;
    *ptr = (const char *)(r->base + r->pos);
    *len = (size_t)n;
    r->pos += (size_t)n;
    return true;
}

static size_t gguf_scalar_size(uint32_t t) {
    static const uint8_t tbl[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    return t < 13 ? tbl[t] : 0;
}

__attribute__((noinline))
static bool r_skip_mul(reader_t *r, uint64_t cnt, size_t sz) {
    uint64_t tot = 0;
    return !__builtin_mul_overflow(cnt, (uint64_t)sz, &tot) && r_skip(r, (size_t)tot);
}

static bool skip_val(reader_t *r, uint32_t t) {
    if (t == 8) {
        const char *p; size_t l;
        return r_str_view(r, &p, &l);
    }
    if (t == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (!r_u32(r, &et) || !r_u64(r, &cnt)) return false;
        size_t sz = gguf_scalar_size(et);
        if (sz > 0) return r_skip_mul(r, cnt, sz);
        if (et != 8 && et != 9) return false;
        for (uint64_t i = 0; i < cnt; i++) {
            if (!skip_val(r, et)) return false;
        }
        return true;
    }
    size_t sz = gguf_scalar_size(t);
    return sz > 0 && r_skip(r, sz);
}

static bool read_u32_any(reader_t *r, uint32_t t, uint32_t *out) {
    if (t == 4 || t == 5) return r_u32(r, out);
    if (t == 10 || t == 11) {
        uint64_t v = 0;
        if (!r_u64(r, &v)) return false;
        *out = (uint32_t)v;
        return true;
    }
    if (t == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (!r_u32(r, &et) || !r_u64(r, &cnt)) return false;
        size_t sz = gguf_scalar_size(et);
        if (cnt > 0 && (et == 4 || et == 5 || et == 10 || et == 11)) {
            if (et == 4 || et == 5) { if (!r_u32(r, out)) return false; }
            else { uint64_t v = 0; if (!r_u64(r, &v)) return false; *out = (uint32_t)v; }
            return r_skip_mul(r, cnt - 1, sz);
        }
        if (sz > 0) return r_skip_mul(r, cnt, sz);
        if (et != 8 && et != 9) return false;
        for (uint64_t i = 0; i < cnt; i++) if (!skip_val(r, et)) return false;
        return true;
    }
    return skip_val(r, t);
}

static bool read_u64_arr(reader_t *r, uint32_t t, uint64_t *dst, uint32_t max_n, uint32_t *out_cnt) {
    if (t != 9) return skip_val(r, t);
    uint32_t et = 0; uint64_t cnt = 0;
    if (!r_u32(r, &et) || !r_u64(r, &cnt)) return false;
    size_t sz = gguf_scalar_size(et);
    if (et != 4 && et != 5 && et != 10 && et != 11) {
        return sz > 0 && r_skip_mul(r, cnt, sz);
    }
    if (out_cnt) *out_cnt = (uint32_t)(cnt < max_n ? cnt : max_n);
    for (uint64_t j = 0; j < cnt; j++) {
        uint64_t v = 0;
        if (et == 10 || et == 11) { if (!r_u64(r, &v)) return false; }
        else { uint32_t v32 = 0; if (!r_u32(r, &v32)) return false; v = v32; }
        if (j < max_n) dst[j] = v;
    }
    return true;
}

static const char *ggml_type_name(uint32_t t) {
    static const uint8_t ids[] = {0,1,2,8,10,11,12,13,14,16,17,20,23,29,30,39,40,64};
    static const char nms[] =
        "F32\0F16\0Q4_0\0Q8_0\0Q2_K\0Q3_K\0Q4_K\0Q5_K\0Q6_K\0"
        "IQ2_XXS\0IQ2_XS\0IQ4_NL\0IQ4_XS\0IQ1_M\0BF16\0MXFP4\0NVFP4\0I4R128";
    const char *p = nms;
    for (size_t i = 0; i < sizeof(ids); i++) {
        if (ids[i] == t) return p;
        p += strlen(p) + 1;
    }
    return "OTHER";
}

static bool ggml_tensor_bytes_checked(uint32_t type, uint64_t nelem, uint64_t *out_bytes) {
    static const struct { uint8_t t, sh, bsz; } tbl[] = {
        {0,0,4}, {1,0,2}, {2,5,18}, {8,5,34}, {10,8,84}, {11,8,110},
        {12,8,144}, {13,8,176}, {14,8,210}, {16,8,66}, {17,8,74},
        {20,5,18}, {23,8,136}, {29,8,56}, {30,0,2}, {39,5,17}, {40,6,36}, {64,7,66}
    };
    for (size_t i = 0; i < sizeof(tbl) / sizeof(tbl[0]); i++) {
        if (tbl[i].t == type) {
            uint64_t m = (1ULL << tbl[i].sh) - 1ULL;
            if ((nelem & m) != 0) return false;
            return !__builtin_mul_overflow(nelem >> tbl[i].sh, (uint64_t)tbl[i].bsz, out_bytes);
        }
    }
    *out_bytes = nelem;
    return true;
}

static bool key_eq(const char *k, size_t klen, const char *lit) {
    return strlen(lit) == klen && memcmp(k, lit, klen) == 0;
}

static bool key_ends(const char *k, size_t klen, const char *suffix) {
    size_t slen = strlen(suffix);
    return klen >= slen && memcmp(k + (klen - slen), suffix, slen) == 0;
}

static bool read_str_copy(reader_t *r, char *dst, size_t cap) {
    const char *v = NULL; size_t vl = 0;
    if (!r_str_view(r, &v, &vl)) return false;
    size_t cp = vl < cap - 1 ? vl : cap - 1;
    memcpy(dst, v, cp);
    return true;
}

int jko_gguf_open(const char *path, jko_gguf_t *g) {
    memset(g, 0, sizeof(*g));
    g->fd = -1;

    uint64_t t0 = jko_now_ns();
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        perror("open gguf");
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return -1;
    }

    void *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        perror("mmap gguf");
        close(fd);
        return -1;
    }
    madvise(base, (size_t)st.st_size, MADV_HUGEPAGE);

    g->fd        = fd;
    g->mmap_base = base;
    g->file_size = (size_t)st.st_size;

    reader_t r = {(const uint8_t *)base, (size_t)st.st_size, 0};
    if (r.size < 24 || memcmp(r.base, "GGUF", 4) != 0) {
        fprintf(stderr, "[jaikooo/gguf] Not a GGUF file: %s\n", path);
        goto fail;
    }
    r.pos = 4;
    if (!r_u32(&r, &g->version) || !r_u64(&r, &g->n_tensors) || !r_u64(&r, &g->n_kv))
        goto fail;

    uint32_t alignment = 32;
    for (uint64_t i = 0; i < g->n_kv; i++) {
        const char *k = NULL; size_t klen = 0; uint32_t vt = 0;
        if (!r_str_view(&r, &k, &klen) || !r_u32(&r, &vt))
            goto fail;
        bool ok = true;
        if (key_eq(k, klen, "general.architecture") && vt == 8) {
            ok = read_str_copy(&r, g->arch, sizeof(g->arch));
        } else if (key_eq(k, klen, "general.name") && vt == 8) {
            ok = read_str_copy(&r, g->name, sizeof(g->name));
        } else if (key_eq(k, klen, "general.alignment")) {
            ok = read_u32_any(&r, vt, &alignment);
        } else if (key_ends(k, klen, ".ple.layer_multipliers")) {
            ok = read_u64_arr(&r, vt, g->ple_multipliers, 8, NULL);
        } else if (key_ends(k, klen, ".ple.head_offsets")) {
            ok = read_u64_arr(&r, vt, g->ple_head_offsets, 32, &g->ple_head_count);
        } else if (key_ends(k, klen, ".ple.head_vocab_sizes")) {
            ok = read_u64_arr(&r, vt, g->ple_head_vocab_sizes, 32, NULL);
        } else {
            static const char u32_sufs[] =
                ".block_count\0.embedding_length\0.context_length\0"
                ".attention.head_count\0.attention.head_count_kv\0"
                ".expert_count\0.expert_used_count\0.expert_feed_forward_length\0"
                ".loop.start\0.loop.end\0.loop.count\0.loop.gate_rank\0"
                ".vocab_size_unpadded\0.attention.sliding_window\0"
                ".ple.ngram_size\0.ple.heads_per_ngram\0.embedding_length_per_layer_input\0";
            static const uint16_t u32_offs[] = {
                offsetof(jko_gguf_t, block_count), offsetof(jko_gguf_t, embedding_length),
                offsetof(jko_gguf_t, context_length), offsetof(jko_gguf_t, head_count),
                offsetof(jko_gguf_t, head_count_kv), offsetof(jko_gguf_t, expert_count),
                offsetof(jko_gguf_t, expert_used_count), offsetof(jko_gguf_t, expert_ffn_length),
                offsetof(jko_gguf_t, loop_start), offsetof(jko_gguf_t, loop_end),
                offsetof(jko_gguf_t, loop_count), offsetof(jko_gguf_t, loop_gate_rank),
                offsetof(jko_gguf_t, vocab_unpadded), offsetof(jko_gguf_t, sliding_window),
                offsetof(jko_gguf_t, ple_ngram_size), offsetof(jko_gguf_t, ple_heads_per_ngram),
                offsetof(jko_gguf_t, ple_embd_len),
            };
            bool matched = false;
            const char *sp = u32_sufs;
            for (size_t j = 0; j < sizeof(u32_offs) / sizeof(u32_offs[0]); j++) {
                if (key_ends(k, klen, sp)) {
                    ok = read_u32_any(&r, vt, (uint32_t *)((uint8_t *)g + u32_offs[j]));
                    matched = true;
                    break;
                }
                sp += strlen(sp) + 1;
            }
            if (!matched) ok = skip_val(&r, vt);
        }
        if (!ok) goto fail;
    }

    g->tensors = calloc(g->n_tensors, sizeof(jko_gguf_tensor_t));
    if (!g->tensors) goto fail;

    // Allocate a contiguous copy of null-terminated tensor names
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const char *np = NULL; size_t nl = 0;
        if (!r_str_view(&r, &np, &nl)) goto fail;
        char *ncopy = malloc(nl + 1);
        if (!ncopy) goto fail;
        memcpy(ncopy, np, nl);
        ncopy[nl] = '\0';
        g->tensors[i].name = ncopy;

        if (!r_u32(&r, &g->tensors[i].n_dims) || g->tensors[i].n_dims == 0 || g->tensors[i].n_dims > 4)
            goto fail;
        uint64_t nelem = 1;
        for (uint32_t d = 0; d < g->tensors[i].n_dims; d++) {
            uint64_t dv = 1;
            if (!r_u64(&r, &dv) || dv == 0 || __builtin_mul_overflow(nelem, dv, &nelem)) goto fail;
            g->tensors[i].dims[d] = dv;
        }
        if (!r_u32(&r, &g->tensors[i].type) || !r_u64(&r, &g->tensors[i].offset)) goto fail;
        uint64_t nb = 0;
        if (!ggml_tensor_bytes_checked(g->tensors[i].type, nelem, &nb)) goto fail;
        g->tensors[i].nbytes = nb;
    }

    size_t align = alignment ? alignment : 32;
    if (align > (1ULL << 20) || (align & (align - 1)) != 0) goto fail;
    g->data_offset  = (r.pos + align - 1) & ~(align - 1);
    if (g->data_offset > g->file_size) goto fail;
    size_t payload_sz = g->file_size - g->data_offset;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        if (g->tensors[i].offset > payload_sz || g->tensors[i].nbytes > payload_sz - g->tensors[i].offset)
            goto fail;
    }
    g->load_time_ns = jko_now_ns() - t0;
    return 0;
fail:
    jko_gguf_close(g);
    return -1;
}

void jko_gguf_close(jko_gguf_t *g) {
    if (!g) return;
    if (g->tensors) {
        for (uint64_t i = 0; i < g->n_tensors; i++) free((void *)g->tensors[i].name);
        free(g->tensors);
    }
    if (g->mmap_base && g->mmap_base != MAP_FAILED) munmap(g->mmap_base, g->file_size);
    if (g->fd >= 0) close(g->fd);
    memset(g, 0, sizeof(*g));
    g->fd = -1;
}

const jko_gguf_tensor_t *jko_gguf_find_tensor(const jko_gguf_t *g, const char *name) {
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    }
    return NULL;
}

void jko_gguf_print_report(const jko_gguf_t *g, const char *path) {
    static const char sep[] = "========================================\n";
    printf("%sjaikooo GGUF Inspector\n%s"
           "File  : %s (%.2f GiB)\nLoad  : %.3f ms\nModel : %s [%s]\n"
           "Dims  : L=%u D=%u ctx=%u Q/KV=%u/%u\n",
           sep, sep, path, (double)g->file_size / (1024.0 * 1024.0 * 1024.0),
           (double)g->load_time_ns / 1e6, g->name[0] ? g->name : "(unnamed)", g->arch,
           g->block_count, g->embedding_length, g->context_length, g->head_count, g->head_count_kv);
    if (g->expert_count > 0) {
        printf("MoE   : %u routed (top-%u), ffn=%u\n",
               g->expert_count, g->expert_used_count, g->expert_ffn_length);
    }
    if (g->ple_head_count > 0) {
        printf("PLE   : ngram=%u heads/ng=%u (%u heads, d=%u)\n",
               g->ple_ngram_size, g->ple_heads_per_ngram, g->ple_head_count, g->ple_embd_len);
    }

    // Breakdown of active bytes per single token (M=1)
    uint64_t b_dense_gdn_qsa = 0, b_hc = 0, b_moe_total = 0, b_moe_active = 0;
    uint64_t b_shexp = 0, b_lmhead = 0, b_ple_table = 0, b_other = 0;
    uint64_t type_counts[128] = {0};

    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const jko_gguf_tensor_t *t = &g->tensors[i];
        if (t->type < 128) type_counts[t->type]++;
        const char *n = t->name;
        // Exclude MTP layer blk.40 from standard single-token active count
        if (strncmp(n, "blk.40.", 7) == 0) continue;

        if (strcmp(n, "per_layer_token_embd.weight") == 0) {
            b_ple_table += t->nbytes;
        } else if (strcmp(n, "output.weight") == 0) {
            b_lmhead += t->nbytes;
        } else if (strstr(n, "_exps.weight") != NULL) {
            b_moe_total += t->nbytes;
            if (g->expert_count > 0 && g->expert_used_count > 0) {
                b_moe_active += (t->nbytes * g->expert_used_count) / g->expert_count;
            }
        } else if (strstr(n, "shexp") != NULL) {
            b_shexp += t->nbytes;
        } else if (strstr(n, "hc_") != NULL) {
            b_hc += t->nbytes;
        } else if (strstr(n, "attn_") != NULL || strstr(n, "ssm_") != NULL || strstr(n, "indexer.") != NULL) {
            b_dense_gdn_qsa += t->nbytes;
        } else if (strcmp(n, "token_embd.weight") != 0) {
            b_other += t->nbytes;
        }
    }

    printf("  Tensor Types (%llu total): ", (unsigned long long)g->n_tensors);
    for (int t = 0; t < 128; t++) {
        if (type_counts[t] > 0) printf("%s=%llu ", ggml_type_name((uint32_t)t), (unsigned long long)type_counts[t]);
    }
    printf("\n");

    if (strcmp(g->arch, "qwen4exp") == 0) {
        uint64_t total_active = b_dense_gdn_qsa + b_hc + b_shexp + b_moe_active + b_lmhead + b_other;
        double gb_active = (double)total_active / 1e9;
        printf("Active BW (M=1):\n"
               "  Dense : %7.1f MB (%4.1f%%)\n"
               "  MoE   : %7.1f MB (%4.1f%%) [disk %.2f GB]\n"
               "  Head  : %7.1f MB (%4.1f%%)\n"
               "  HC    : %7.1f MB (%4.1f%%)\n"
               "  ShExp : %7.1f MB (%4.1f%%)\n"
               "  PLE   : %7.1f MB disk\n"
               "  TOTAL : %.3f GB -> %.1f tok/s @ 215 GB/s\n",
               (double)b_dense_gdn_qsa / 1e6, 100.0 * b_dense_gdn_qsa / total_active,
               (double)b_moe_active / 1e6, 100.0 * b_moe_active / total_active, (double)b_moe_total / 1e9,
               (double)b_lmhead / 1e6, 100.0 * b_lmhead / total_active,
               (double)b_hc / 1e6, 100.0 * b_hc / total_active,
               (double)b_shexp / 1e6, 100.0 * b_shexp / total_active,
               (double)b_ple_table / 1e6, gb_active, 215.0 / gb_active);
    }
    fputs(sep, stdout);
}
