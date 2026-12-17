#include "jaikooo.h"

#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Standard GGML IQ4_NL 16-entry non-linear dequantization table
static const int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// IEEE-754 half-precision (uint16_t) -> float32 via Zen 5 F16C hardware instruction
static inline float f16_to_f32(uint16_t h) {
    __m128i v = _mm_cvtsi32_si128((int)h);
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
}

// Dequantize one 128-element IQ4_NL row (4 blocks x 18 bytes = 72 bytes) using Zen 5 AVX-512!
static inline void dequant_iq4_nl_128_avx512(const uint8_t *row_bytes, float *dst) {
    const __m128i lut128 = _mm_loadu_si128((const __m128i *)KVALUES_IQ4NL);
    const __m128i mask0f = _mm_set1_epi8(0x0f);

    for (int blk = 0; blk < 4; blk++) {
        const uint8_t *b = row_bytes + blk * 18;
        uint16_t d16;
        memcpy(&d16, b, 2);
        __m512 vscale = _mm512_set1_ps(f16_to_f32(d16));

        // Load 16 packed bytes = 32 x 4-bit nibbles
        __m128i qs = _mm_loadu_si128((const __m128i *)(b + 2));
        __m128i lo_idx = _mm_and_si128(qs, mask0f);
        __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f);

        // Hardware PSHUFB lookup of 16 signed int8 weights each
        __m128i lo_i8 = _mm_shuffle_epi8(lut128, lo_idx);
        __m128i hi_i8 = _mm_shuffle_epi8(lut128, hi_idx);

        // Sign-extend 16 x int8 -> 16 x int32 -> 16 x float32 in a single ZMM register!
        __m512 lo_f32 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8)), vscale);
        __m512 hi_f32 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8)), vscale);

        _mm512_storeu_ps(dst + blk * 32,      lo_f32);
        _mm512_storeu_ps(dst + blk * 32 + 16, hi_f32);
    }
}

__attribute__((optimize("O3")))
int jko_ple_lookup_iq4_nl_avx512(
    const uint8_t  *ple_table_base,
    uint64_t        table_rows,
    const uint32_t *token_history,
    const uint64_t *multipliers,
    const uint64_t *head_offsets,
    const uint64_t *head_vocab_sizes,
    uint32_t        ngram_size,
    uint32_t        heads_per_ngram,
    float          *out_vec) {

    // Compute Qwen4 2-gram and 3-gram polynomial hashes (matches qwen4exp PLE layout)
    // Total heads = (ngram_size - 1) * heads_per_ngram (for ngram_size=3, heads_per_ngram=8 -> 16 heads)
    uint32_t h_idx = 0;
    for (uint32_t n = 2; n <= ngram_size; n++) {
        uint64_t h = 0;
        for (uint32_t k = 0; k < n; k++) {
            uint64_t tok = token_history[ngram_size - 1 - k];
            h ^= tok * multipliers[k];
        }
        for (uint32_t j = 0; j < heads_per_ngram; j++, h_idx++) {
            uint64_t vsz = head_vocab_sizes[h_idx];
            if (vsz == 0) continue;
            uint64_t row = head_offsets[h_idx] + (h % vsz);
            if (row >= table_rows) row %= table_rows;
            const uint8_t *row_ptr = ple_table_base + row * 72ULL; // 128 elems IQ4_NL = 72 bytes
            dequant_iq4_nl_128_avx512(row_ptr, out_vec + (size_t)h_idx * 128);
        }
    }
    return (int)h_idx;
}

void jko_bench_ple_lookup(const jko_gguf_t *g, const jko_gguf_t *ple_shard) {
    const jko_gguf_t *src = ple_shard ? ple_shard : g;
    const jko_gguf_tensor_t *t = jko_gguf_find_tensor(src, "per_layer_token_embd.weight");
    if (!t || g->ple_head_count == 0) return;

    const uint8_t *table = (const uint8_t *)src->mmap_base + src->data_offset + t->offset;
    uint64_t table_rows  = t->dims[1];
    float out_vec[32 * 128];

    // Warm up a small deterministic set of token histories (simulating active conversation tokens)
    const int N_TOKS = 1000;
    uint32_t hist[3] = {1024, 5120, 99123};

    // Cold/random probe vs warm cache probe
    uint64_t t0 = jko_now_ns();
    double checksum = 0.0;
    for (int i = 0; i < N_TOKS; i++) {
        hist[0] = (uint32_t)((i * 1315423911u) % 248320u);
        hist[1] = (uint32_t)(((i + 7) * 2654435761u) % 248320u);
        hist[2] = (uint32_t)(((i + 19) * 2246822519u) % 248320u);
        jko_ple_lookup_iq4_nl_avx512(
            table, table_rows, hist,
            g->ple_multipliers, g->ple_head_offsets, g->ple_head_vocab_sizes,
            g->ple_ngram_size, g->ple_heads_per_ngram, out_vec);
        checksum += out_vec[0] + out_vec[127];
    }
    uint64_t t1 = jko_now_ns();

    // Repeat same 1000 lookups (now in OS page cache — zero NVMe stalls)
    uint64_t t2 = jko_now_ns();
    for (int i = 0; i < N_TOKS; i++) {
        hist[0] = (uint32_t)((i * 1315423911u) % 248320u);
        hist[1] = (uint32_t)(((i + 7) * 2654435761u) % 248320u);
        hist[2] = (uint32_t)(((i + 19) * 2246822519u) % 248320u);
        jko_ple_lookup_iq4_nl_avx512(
            table, table_rows, hist,
            g->ple_multipliers, g->ple_head_offsets, g->ple_head_vocab_sizes,
            g->ple_ngram_size, g->ple_heads_per_ngram, out_vec);
        checksum += out_vec[0];
    }
    uint64_t t3 = jko_now_ns();

    printf("  Zen 5 AVX-512 PLE 3-gram Lookup Benchmark (11.5 GB IQ4_NL table, 0 B GPU VRAM!):\n");
    printf("    First-touch (cold page-in) : %.2f us / token (1,000 random 3-grams)\n",
           (double)(t1 - t0) / (N_TOKS * 1e3));
    printf("    Warm UMA page-cache        : %.2f us / token (16 heads x 128-dim AVX-512)\n",
           (double)(t3 - t2) / (N_TOKS * 1e3));
    printf("    Checksum                   : %.4f\n", checksum);
    printf("========================================================================\n");
}
