#pragma once
// jaikooo-braid — 3-Tier Single-Copy Strix Halo UMA Pool, W-TinyLFU Cache & B=8 Batch Deduplicator
// Ninmu Labs (London, UK) — MIT License

#include "braid_format.h"
#include "braid_uring.h"

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#define BRAID_STAGING_SLOTS 2  /* Double-buffered ring: layer L executes while L+1 streams */

typedef struct {
    size_t gpu_coarse_bytes;  /* Tier 0: Static BIOS VRAM carveout (~32 GiB) */
    size_t cpu_coarse_bytes;  /* Tier 1: GPU-cached coarse GTT UMA (~94-115 GiB!) */
    size_t cpu_fine_bytes;    /* Tier 1 coherent staging pool (~94-115 GiB) */
    bool   has_gpu_coarse;
    bool   has_cpu_coarse;
    bool   has_cpu_fine;
} braid_hsa_pools_t;

typedef struct braid_pool braid_pool_t;

typedef struct {
    uint16_t expert_id;
    uint8_t  tier;            /* JKOB_TIER_VRAM, JKOB_TIER_UMA, or JKOB_TIER_NVME (staged) */
    uint8_t  is_standin;      /* 1 if resolved via bounded cosine Stand-In */
    uint16_t resolved_eid;    /* actual expert_id whose slab is pointed to */
    uint16_t token_mask;      /* bitmask of tokens [0..15] in verify batch routing to this expert */
    void    *gpu_ptr;         /* GPU-executable pointer (Tier 0, Tier 1, or staging slot) */
    uint64_t file_offset;     /* non-zero only if NVMe miss */
    uint32_t byte_size;
} braid_dispatch_item_t;

typedef struct {
    uint32_t               layer_id;
    braid_dispatch_item_t hits[128];
    uint32_t               n_hits;
    braid_dispatch_item_t misses[128];
    uint32_t               n_misses;
    uint32_t               n_standins;
    uint32_t               total_routes;    /* B * K before deduplication */
    uint32_t               unique_experts;  /* after B-token deduplication */
    uint32_t               ring_slot;       /* active staging ring slot (0 or 1) */
} braid_layer_plan_t;

typedef struct {
    uint64_t total_lookups;
    uint64_t tier0_hits;
    uint64_t tier1_hits;
    uint64_t nvme_misses;
    uint64_t standin_hits;
    uint64_t dedup_saved;     /* expert fetches avoided via B-token speculative deduplication */
    uint64_t tinylfu_admits;
    uint64_t tinylfu_rejects;
    uint32_t tier0_slots_used;
    uint32_t tier0_slots_cap;
    uint32_t tier1_slots_used;
    uint32_t tier1_slots_cap;
} braid_cache_stats_t;

// Probe all HSA memory pools on AMD Strix Halo (GPU coarse, CPU coarse GTT, CPU fine GTT).
int braid_hsa_probe_pools(braid_hsa_pools_t *out);

// Direct allocation helpers across Tier 0 (VRAM), Tier 1 (GPU-cached GTT UMA), and coherent staging.
void *braid_hsa_alloc_tier0(size_t bytes);
void *braid_hsa_alloc_tier1_coarse(size_t bytes);
void *braid_hsa_alloc_tier1_fine(size_t bytes);
void  braid_hsa_free(void *ptr);

// Create 3-tier single-copy expert pool for a model described by `hdr` and `descs`.
// `tier0_budget_bytes`: max VRAM for ultra-hot experts (0 = keep VRAM for dense/KV only).
// `tier1_budget_bytes`: max zero-copy KFD/GTT UMA for resident experts (single-copy!).
// `staging_slot_bytes`: bytes per double-buffered NVMe staging slot (e.g. 32 MiB).
// `standin_eps`: 0.0f = strictly bit-exact lossless routing (default!).
braid_pool_t *braid_pool_create(
    const jkob_header_t      *hdr,
    const jkob_expert_desc_t *descs,
    size_t                    tier0_budget_bytes,
    size_t                    tier1_budget_bytes,
    size_t                    staging_slot_bytes,
    float                     standin_eps,
    bool                      alloc_real_memory);

void braid_pool_destroy(braid_pool_t *p);

// Register double-buffered staging slots with io_uring for zero-copy IORING_OP_READ_FIXED.
int braid_pool_bind_uring(braid_pool_t *p, braid_uring_t *u);

// Plan a single layer's MoE dispatch for a speculative verify batch of `batch_size` tokens (B=1..16),
// each routing to `top_k` experts (`expert_ids[b * top_k + k]`, `weights[b * top_k + k]`).
// Deduplicates experts across the batch, partitions Hits (Tier 0/1) vs Misses (Tier 2 NVMe),
// and submits coalesced io_uring reads into the active double-buffered staging slot!
int braid_pool_plan_and_prefetch(
    braid_pool_t       *p,
    braid_uring_t      *u,
    uint32_t             layer_id,
    uint32_t             batch_size,
    uint32_t             top_k,
    const uint16_t      *expert_ids,
    const float         *router_weights,
    const float         *logit_gaps,       /* optional: logit[k] - logit[standin], NULL if lossless */
    bool                 use_odirect,
    braid_layer_plan_t *out_plan);

// Wait for the current layer's NVMe misses to land in GPU-visible staging UMA and optionally
// promote hot misses into Tier 1 via W-TinyLFU admission.
int braid_pool_sync_misses(braid_pool_t *p, braid_uring_t *u, const braid_layer_plan_t *plan, bool allow_promote);

// Compute Expert-Major prefill unique expert list in ascending file_offset order.
uint32_t braid_pool_plan_prefill_layer(
    const braid_pool_t *p,
    uint32_t             layer_id,
    uint32_t             n_tokens,
    uint32_t             top_k,
    const uint16_t      *expert_ids,
    uint16_t            *out_unique_eids,
    uint32_t            *out_cold_count);

// Verify single-copy disjointness invariant (no expert simultaneously in Tier 0 and Tier 1).
bool braid_pool_check_invariants(const braid_pool_t *p);

void braid_pool_get_stats(const braid_pool_t *p, braid_cache_stats_t *out);
void braid_pool_reset_stats(braid_pool_t *p);
