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

static bool r_skip(reader_t *r, size_t n) {
    if (r->pos + n > r->size) return false;
    r->pos += n;
    return true;
}

static bool r_u32(reader_t *r, uint32_t *out) {
    if (r->pos + 4 > r->size) return false;
    memcpy(out, r->base + r->pos, 4);
    r->pos += 4;
    return true;
}

static bool r_u64(reader_t *r, uint64_t *out) {
    if (r->pos + 8 > r->size) return false;
    memcpy(out, r->base + r->pos, 8);
    r->pos += 8;
    return true;
}

static bool r_str_view(reader_t *r, const char **ptr, size_t *len) {
    uint64_t n = 0;
    if (!r_u64(r, &n) || r->pos + n > r->size) return false;
    *ptr = (const char *)(r->base + r->pos);
    *len = (size_t)n;
    r->pos += (size_t)n;
    return true;
}

static size_t gguf_scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3:         return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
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
        if (sz > 0) return r_skip(r, (size_t)cnt * sz);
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
        // Array of integers (e.g. inkling2_loop.attention.head_count = [24, 24, ...]): read element 0
        uint32_t et = 0; uint64_t cnt = 0;
        if (!r_u32(r, &et) || !r_u64(r, &cnt)) return false;
        size_t sz = gguf_scalar_size(et);
        if (cnt > 0 && (et == 4 || et == 5)) {
            if (!r_u32(r, out)) return false;
            return r_skip(r, (size_t)(cnt - 1) * 4);
        }
        if (cnt > 0 && (et == 10 || et == 11)) {
            uint64_t v = 0;
            if (!r_u64(r, &v)) return false;
            *out = (uint32_t)v;
            return r_skip(r, (size_t)(cnt - 1) * 8);
        }
        if (sz > 0) return r_skip(r, (size_t)cnt * sz);
        for (uint64_t i = 0; i < cnt; i++) if (!skip_val(r, et)) return false;
        return true;
    }
    return skip_val(r, t);
}

static const char *ggml_type_name(uint32_t t) {
    switch (t) {
        case 0:  return "F32";
        case 1:  return "F16";
        case 2:  return "Q4_0";
        case 8:  return "Q8_0";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 20: return "IQ4_NL";
        case 23: return "IQ4_XS";
        case 30: return "BF16";
        case 39: return "MXFP4";
        case 40: return "NVFP4";
        case 64: return "I4R128";
        default: return "OTHER";
    }
}

static uint64_t ggml_tensor_bytes(uint32_t type, uint64_t nelem) {
    switch (type) {
        case 0:  return nelem * 4;
        case 1:  return nelem * 2;
        case 30: return nelem * 2;
        case 2:  return (nelem / 32) * 18;
        case 8:  return (nelem / 32) * 34;
        case 12: return (nelem / 256) * 144;
        case 13: return (nelem / 256) * 176;
        case 14: return (nelem / 256) * 210;
        case 20: return (nelem / 32) * 18;
        case 39: return (nelem / 32) * 17; // MXFP4: 1 E8M0 scale + 16B packed FP4 E2M1 nibbles = 17B / 32
        case 40: return (nelem / 64) * 36; // NVFP4: 4 UE4M3 scales + 32B packed E2M1 nibbles = 36B / 64
        case 64: return (nelem / 128) * 66; // 4.125 bits/weight (128x4b + fp16 scale = 66B)
        default: return nelem;
    }
}

static bool key_eq(const char *k, size_t klen, const char *lit) {
    return strlen(lit) == klen && memcmp(k, lit, klen) == 0;
}

static bool key_ends(const char *k, size_t klen, const char *suffix) {
    size_t slen = strlen(suffix);
    return klen >= slen && memcmp(k + (klen - slen), suffix, slen) == 0;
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
        jko_gguf_close(g);
        return -1;
    }
    r.pos = 4;
    if (!r_u32(&r, &g->version) || !r_u64(&r, &g->n_tensors) || !r_u64(&r, &g->n_kv)) {
        jko_gguf_close(g);
        return -1;
    }

    uint32_t alignment = 32;
    for (uint64_t i = 0; i < g->n_kv; i++) {
        const char *k = NULL; size_t klen = 0; uint32_t vt = 0;
        if (!r_str_view(&r, &k, &klen) || !r_u32(&r, &vt)) {
            jko_gguf_close(g);
            return -1;
        }
        if (key_eq(k, klen, "general.architecture") && vt == 8) {
            const char *v = NULL; size_t vl = 0;
            if (r_str_view(&r, &v, &vl)) {
                size_t cp = vl < sizeof(g->arch) - 1 ? vl : sizeof(g->arch) - 1;
                memcpy(g->arch, v, cp);
            }
        } else if (key_eq(k, klen, "general.name") && vt == 8) {
            const char *v = NULL; size_t vl = 0;
            if (r_str_view(&r, &v, &vl)) {
                size_t cp = vl < sizeof(g->name) - 1 ? vl : sizeof(g->name) - 1;
                memcpy(g->name, v, cp);
            }
        } else if (key_eq(k, klen, "general.alignment")) {
            read_u32_any(&r, vt, &alignment);
        } else if (key_ends(k, klen, ".block_count")) {
            read_u32_any(&r, vt, &g->block_count);
        } else if (key_ends(k, klen, ".embedding_length")) {
            read_u32_any(&r, vt, &g->embedding_length);
        } else if (key_ends(k, klen, ".context_length")) {
            read_u32_any(&r, vt, &g->context_length);
        } else if (key_ends(k, klen, ".attention.head_count")) {
            read_u32_any(&r, vt, &g->head_count);
        } else if (key_ends(k, klen, ".attention.head_count_kv")) {
            read_u32_any(&r, vt, &g->head_count_kv);
        } else if (key_ends(k, klen, ".expert_count")) {
            read_u32_any(&r, vt, &g->expert_count);
        } else if (key_ends(k, klen, ".expert_used_count")) {
            read_u32_any(&r, vt, &g->expert_used_count);
        } else if (key_ends(k, klen, ".expert_feed_forward_length")) {
            read_u32_any(&r, vt, &g->expert_ffn_length);
        } else if (key_ends(k, klen, ".loop.start")) {
            read_u32_any(&r, vt, &g->loop_start);
        } else if (key_ends(k, klen, ".loop.end")) {
            read_u32_any(&r, vt, &g->loop_end);
        } else if (key_ends(k, klen, ".loop.count")) {
            read_u32_any(&r, vt, &g->loop_count);
        } else if (key_ends(k, klen, ".loop.gate_rank")) {
            read_u32_any(&r, vt, &g->loop_gate_rank);
        } else if (key_ends(k, klen, ".vocab_size_unpadded")) {
            read_u32_any(&r, vt, &g->vocab_unpadded);
        } else if (key_ends(k, klen, ".attention.sliding_window")) {
            read_u32_any(&r, vt, &g->sliding_window);
        } else if (key_ends(k, klen, ".ple.ngram_size")) {
            read_u32_any(&r, vt, &g->ple_ngram_size);
        } else if (key_ends(k, klen, ".ple.heads_per_ngram")) {
            read_u32_any(&r, vt, &g->ple_heads_per_ngram);
        } else if (key_ends(k, klen, ".embedding_length_per_layer_input")) {
            read_u32_any(&r, vt, &g->ple_embd_len);
        } else if (key_ends(k, klen, ".ple.layer_multipliers") && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            r_u32(&r, &et); r_u64(&r, &cnt);
            for (uint64_t j = 0; j < cnt; j++) {
                uint64_t v = 0;
                if (et == 10 || et == 11) r_u64(&r, &v);
                else { uint32_t v32 = 0; r_u32(&r, &v32); v = v32; }
                if (j < 8) g->ple_multipliers[j] = v;
            }
        } else if (key_ends(k, klen, ".ple.head_offsets") && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            r_u32(&r, &et); r_u64(&r, &cnt);
            g->ple_head_count = (uint32_t)(cnt < 32 ? cnt : 32);
            for (uint64_t j = 0; j < cnt; j++) {
                uint64_t v = 0;
                if (et == 10 || et == 11) r_u64(&r, &v);
                else { uint32_t v32 = 0; r_u32(&r, &v32); v = v32; }
                if (j < 32) g->ple_head_offsets[j] = v;
            }
        } else if (key_ends(k, klen, ".ple.head_vocab_sizes") && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            r_u32(&r, &et); r_u64(&r, &cnt);
            for (uint64_t j = 0; j < cnt; j++) {
                uint64_t v = 0;
                if (et == 10 || et == 11) r_u64(&r, &v);
                else { uint32_t v32 = 0; r_u32(&r, &v32); v = v32; }
                if (j < 32) g->ple_head_vocab_sizes[j] = v;
            }
        } else {
            if (!skip_val(&r, vt)) {
                jko_gguf_close(g);
                return -1;
            }
        }
    }

    g->tensors = calloc(g->n_tensors, sizeof(jko_gguf_tensor_t));
    if (!g->tensors) {
        jko_gguf_close(g);
        return -1;
    }

    // Allocate a contiguous copy of null-terminated tensor names
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const char *np = NULL; size_t nl = 0;
        if (!r_str_view(&r, &np, &nl)) { jko_gguf_close(g); return -1; }
        char *ncopy = malloc(nl + 1);
        memcpy(ncopy, np, nl);
        ncopy[nl] = '\0';
        g->tensors[i].name = ncopy;

        if (!r_u32(&r, &g->tensors[i].n_dims)) { jko_gguf_close(g); return -1; }
        uint64_t nelem = 1;
        for (uint32_t d = 0; d < g->tensors[i].n_dims; d++) {
            uint64_t dv = 1;
            if (!r_u64(&r, &dv)) { jko_gguf_close(g); return -1; }
            if (d < 4) g->tensors[i].dims[d] = dv;
            nelem *= dv;
        }
        if (!r_u32(&r, &g->tensors[i].type) || !r_u64(&r, &g->tensors[i].offset)) {
            jko_gguf_close(g);
            return -1;
        }
        g->tensors[i].nbytes = ggml_tensor_bytes(g->tensors[i].type, nelem);
    }

    size_t align = alignment ? alignment : 32;
    g->data_offset  = (r.pos + align - 1) & ~(align - 1);
    g->load_time_ns = jko_now_ns() - t0;
    return 0;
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
    printf("========================================================================\n");
    printf("  jaikooo Zero-Copy GGUF Inspector\n");
    printf("========================================================================\n");
    printf("  File              : %s (%.2f GiB)\n", path, (double)g->file_size / (1024.0 * 1024.0 * 1024.0));
    printf("  Zero-Copy Load    : %.3f ms (mmap + MADV_HUGEPAGE, 0 bytes copied!)\n", (double)g->load_time_ns / 1e6);
    printf("  Model / Arch      : %s [%s]\n", g->name[0] ? g->name : "(unnamed)", g->arch);
    printf("  Dimensions        : layers=%u, d_model=%u, ctx=%u, Q/KV=%u/%u\n",
           g->block_count, g->embedding_length, g->context_length, g->head_count, g->head_count_kv);
    if (g->expert_count > 0) {
        printf("  Sparse MoE        : %u routed experts (top-%u active), ffn=%u\n",
               g->expert_count, g->expert_used_count, g->expert_ffn_length);
    }
    if (g->ple_head_count > 0) {
        printf("  PLE N-gram Table  : ngram=%u, heads/ngram=%u (total %u heads, d=%u)\n",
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
        printf("------------------------------------------------------------------------\n");
        printf("  Strix Halo Single-Token Active Bandwidth Breakdown (M=1):\n");
        printf("    GDN + QSA Dense  : %7.1f MB (%4.1f%%)\n", (double)b_dense_gdn_qsa / 1e6, 100.0 * b_dense_gdn_qsa / total_active);
        printf("    MoE Active (8/256):%7.1f MB (%4.1f%%)  [total MoE on disk: %.2f GB]\n",
               (double)b_moe_active / 1e6, 100.0 * b_moe_active / total_active, (double)b_moe_total / 1e9);
        printf("    LM Head (248K)   : %7.1f MB (%4.1f%%)  [jaikooo SVD screen -> ~34 MB!]\n",
               (double)b_lmhead / 1e6, 100.0 * b_lmhead / total_active);
        printf("    Hyper-Connections: %7.1f MB (%4.1f%%)\n", (double)b_hc / 1e6, 100.0 * b_hc / total_active);
        printf("    Shared Experts   : %7.1f MB (%4.1f%%)\n", (double)b_shexp / 1e6, 100.0 * b_shexp / total_active);
        printf("    PLE 3-gram Table : %7.1f MB on disk  [Zen 5 CPU reads ONLY ~1.1 KB/tok!]\n", (double)b_ple_table / 1e6);
        printf("    --------------------------------------------------------------------\n");
        printf("    TOTAL ACTIVE/TOK : %.3f GB -> Ceiling @ 215 GB/s = %.1f tok/s (raw M=1)\n",
               gb_active, 215.0 / gb_active);
        printf("    + DFlash2 (AL=4.5) + Dense I4R128 + SVD LM Head -> Target: 165-265 tok/s\n");
    }
    printf("========================================================================\n");
}
