#pragma once
// jaikooo-braid — Zero-Dependency Raw Linux io_uring NVMe Slab & N-Gram Streamer
// Ninmu Labs (London, UK) — MIT License

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#define BRAID_URING_MAX_INFLIGHT 256
#define BRAID_COALESCE_GAP_MAX   65536ULL        /* Merge <= 64 KiB gaps on DRAM-less NVMe */
#define BRAID_COALESCE_CHUNK_MAX (4ULL << 20)    /* Cap coalesced transfer at 4 MiB */

typedef struct braid_uring braid_uring_t;

typedef struct {
    uint64_t file_offset;  /* 4 KiB-aligned offset in .jkob file */
    uint32_t byte_size;    /* 4 KiB-aligned length */
    uint32_t buf_index;    /* registered fixed buffer index (or UINT32_MAX for raw ptr) */
    void    *dst_ptr;      /* destination pointer inside GPU-visible staging UMA */
    uint64_t user_tag;     /* opaque caller tag (e.g. (layer<<16)|expert_id) */
} braid_io_req_t;

typedef struct {
    uint64_t ops_submitted;
    uint64_t ops_coalesced;
    uint64_t bytes_read;
    uint64_t direct_reads;
    uint64_t buffered_reads;
    double   total_wait_ms;
} braid_io_stats_t;

// Initialize raw Linux io_uring (no liburing dependency).
// Opens BOTH O_DIRECT fd (for cold slabs exceeding UMA) and buffered fd (for small n-gram rows).
braid_uring_t *braid_uring_open(const char *path, uint32_t queue_depth, bool allow_odirect);
void            braid_uring_close(braid_uring_t *u);

// Register GPU-visible pinned KFD/GTT staging buffers for zero-copy IORING_OP_READ_FIXED.
int braid_uring_register_buffers(braid_uring_t *u, void *const *ptrs, const size_t *lens, uint32_t count);

// Submit a batch of slab reads (optionally using O_DIRECT for cold misses or buffered for n-gram rows).
// Returns number of SQEs submitted (>=0) or <0 on error.
int braid_uring_submit_batch(braid_uring_t *u, const braid_io_req_t *reqs, uint32_t count, bool use_odirect);

// Coalesce sorted/unsorted slab reads into large contiguous 256 KiB-4 MiB reads into staging_base
// (ideal for DRAM-less NVMe like Crucial E100). Fills out_dst_offsets[i] relative to staging_base.
// Returns number of coalesced NVMe ops submitted (>=0) or <0 on error.
int braid_uring_submit_coalesced(
    braid_uring_t        *u,
    const braid_io_req_t *reqs,
    uint32_t               count,
    uint8_t               *staging_base,
    size_t                 staging_cap,
    uint32_t               fixed_buf_idx,
    bool                   use_odirect,
    size_t                *out_dst_offsets,
    uint32_t              *out_coalesced_ops);

// Wait for `min_complete` pending completions; returns number completed or <0 on error.
int braid_uring_wait(braid_uring_t *u, uint32_t min_complete);

// Non-blocking poll of completions already ready in CQ ring.
int braid_uring_poll(braid_uring_t *u);

void braid_uring_get_stats(const braid_uring_t *u, braid_io_stats_t *out);
void braid_uring_reset_stats(braid_uring_t *u);
