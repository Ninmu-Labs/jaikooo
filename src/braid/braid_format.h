#pragma once
// jaikooo-braid — .jkob (JKO-Braid v1) 4 KiB-Aligned Pre-Swizzled MoE Container
// Ninmu Labs (London, UK) — MIT License

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#define JKOB_MAGIC_U64     0x00000001424F4B4AULL  /* "JKOB\x01\x00\x00\x00" */
#define JKOB_VERSION       1U
#define JKOB_ALIGN         4096ULL                /* NVMe O_DIRECT + Crucial E100 page alignment */
#define JKOB_MAX_STANDIN   0xFFFFU

typedef enum {
    JKOB_QUANT_I4R128 = 1,
    JKOB_QUANT_MXFP4  = 2,
    JKOB_QUANT_NVFP4  = 3,
    JKOB_QUANT_Q4_K   = 4,
    JKOB_QUANT_Q6_K   = 5,
    JKOB_QUANT_Q8_0   = 6,
    JKOB_QUANT_IQ3_S  = 7,
    JKOB_QUANT_IQ4_XS = 8
} jkob_quant_t;

typedef enum {
    JKOB_TIER_NVME = 0,   /* Tier 2: streamed on demand via io_uring */
    JKOB_TIER_UMA  = 1,   /* Tier 1: zero-copy KFD/GTT UMA @ ~215 GB/s GPU */
    JKOB_TIER_VRAM = 2    /* Tier 0: static 32 GiB BIOS VRAM carveout */
} jkob_tier_t;

typedef struct __attribute__((packed)) {
    uint64_t magic;
    uint32_t version;
    uint32_t flags;             /* bit0: pre-swizzled gfx1151, bit1: co-act packed */
    uint32_t n_layers;
    uint32_t n_experts;         /* routed experts per layer */
    uint32_t n_active;          /* top-K active routed experts per token */
    uint32_t d_model;
    uint32_t d_ff;              /* per-expert intermediate dim */
    uint32_t quant_type;        /* jkob_quant_t */
    uint32_t expert_slab_bytes; /* 4 KiB-aligned bytes per (layer, expert) triplet */
    uint32_t reserved0;

    uint64_t dir_offset;        /* 4 KiB-aligned byte offset of jkob_expert_desc_t[] */
    uint64_t dir_count;         /* n_layers * n_experts */
    uint64_t slabs_offset;      /* 4 KiB-aligned start of contiguous expert slabs */
    uint64_t slabs_bytes;       /* total bytes of all expert slabs */

    uint64_t ngram_offset;      /* 4 KiB-aligned start of n-gram / Engram table (0 if none) */
    uint64_t ngram_bytes;       /* total bytes of n-gram / Engram table */
    uint32_t ngram_rows;        /* number of rows in n-gram table */
    uint32_t ngram_row_bytes;   /* bytes per n-gram row */

    char     model_name[64];
    uint8_t  pad[4096 - 168];   /* pad header cleanly to exactly 4096 bytes */
} jkob_header_t;

_Static_assert(sizeof(jkob_header_t) == 4096, "jkob_header_t must be 4096 bytes");

typedef struct __attribute__((packed)) {
    uint64_t file_offset;       /* 4 KiB-aligned absolute offset in .jkob file */
    uint32_t byte_size;         /* 4 KiB-aligned size of (W_gate + W_up + W_down + scales) */
    uint16_t layer_id;
    uint16_t expert_id;
    uint16_t coact_chain_id;    /* co-activation chain group (adjacent on disk) */
    uint16_t standin_eid;       /* closest cosine neighbor in same layer (0xFFFF = none) */
    uint16_t standin_cos_q15;   /* cosine similarity * 32767 */
    uint8_t  tier_hint;         /* jkob_tier_t initial placement hint */
    uint8_t  reserved;
    float    hot_score;         /* offline Zipf routing frequency score */
    uint32_t crc32;             /* optional integrity checksum (0 if unchecked) */
} jkob_expert_desc_t;

_Static_assert(sizeof(jkob_expert_desc_t) == 32, "jkob_expert_desc_t must be 32 bytes");

static inline uint64_t jkob_align_up(uint64_t x, uint64_t align) {
    return (x + align - 1ULL) & ~(align - 1ULL);
}
