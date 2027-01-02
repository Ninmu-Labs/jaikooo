// jaikooo-braid — 3-Tier Single-Copy Strix Halo UMA Pool, W-TinyLFU Cache & B=8 Batch Deduplicator
// Ninmu Labs (London, UK) — MIT License

#include "braid_pool.h"

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Global HSA singleton for braid standalone pool helpers
typedef struct {
    bool                  inited;
    hsa_agent_t           gpu_agent;
    hsa_agent_t           cpu_agent;
    hsa_amd_memory_pool_t gpu_coarse;
    hsa_amd_memory_pool_t cpu_coarse;
    hsa_amd_memory_pool_t cpu_fine;
    braid_hsa_pools_t    info;
} braid_hsa_ctx_t;

static braid_hsa_ctx_t g_hsa = {0};

static hsa_status_t braid_find_agents_cb(hsa_agent_t agent, void *data) {
    braid_hsa_ctx_t *ctx = (braid_hsa_ctx_t *)data;
    hsa_device_type_t dtype;
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &dtype) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_SUCCESS;
    if (dtype == HSA_DEVICE_TYPE_GPU && ctx->gpu_agent.handle == 0) ctx->gpu_agent = agent;
    else if (dtype == HSA_DEVICE_TYPE_CPU && ctx->cpu_agent.handle == 0) ctx->cpu_agent = agent;
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t braid_gpu_pools_cb(hsa_amd_memory_pool_t pool, void *data) {
    braid_hsa_ctx_t *ctx = (braid_hsa_ctx_t *)data;
    hsa_amd_segment_t seg;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_SUCCESS;
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    bool allowed = false;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &allowed);
    if (!allowed) return HSA_STATUS_SUCCESS;

    uint32_t flags = 0;
    size_t sz = 0;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SIZE, &sz);

    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && sz > ctx->info.gpu_coarse_bytes) {
        ctx->gpu_coarse = pool;
        ctx->info.gpu_coarse_bytes = sz;
        ctx->info.has_gpu_coarse = true;
    }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t braid_cpu_pools_cb(hsa_amd_memory_pool_t pool, void *data) {
    braid_hsa_ctx_t *ctx = (braid_hsa_ctx_t *)data;
    hsa_amd_segment_t seg;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_SUCCESS;
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    bool allowed = false;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &allowed);
    if (!allowed) return HSA_STATUS_SUCCESS;

    uint32_t flags = 0;
    size_t sz = 0;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SIZE, &sz);

    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && sz > ctx->info.cpu_coarse_bytes) {
        ctx->cpu_coarse = pool;
        ctx->info.cpu_coarse_bytes = sz;
        ctx->info.has_cpu_coarse = true;
    }
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) && sz > ctx->info.cpu_fine_bytes) {
        ctx->cpu_fine = pool;
        ctx->info.cpu_fine_bytes = sz;
        ctx->info.has_cpu_fine = true;
    }
    return HSA_STATUS_SUCCESS;
}

static int braid_hsa_ensure_init(void) {
    if (g_hsa.inited) return 0;
    if (hsa_init() != HSA_STATUS_SUCCESS) return -1;
    hsa_iterate_agents(braid_find_agents_cb, &g_hsa);
    if (g_hsa.gpu_agent.handle == 0) return -1;
    hsa_amd_agent_iterate_memory_pools(g_hsa.gpu_agent, braid_gpu_pools_cb, &g_hsa);
    if (g_hsa.cpu_agent.handle != 0) {
        hsa_amd_agent_iterate_memory_pools(g_hsa.cpu_agent, braid_cpu_pools_cb, &g_hsa);
    }
    g_hsa.inited = true;
    return 0;
}

int braid_hsa_probe_pools(braid_hsa_pools_t *out) {
    if (!out) return -1;
    if (braid_hsa_ensure_init() != 0) return -1;
    *out = g_hsa.info;
    return 0;
}

static void *braid_hsa_alloc_from(hsa_amd_memory_pool_t pool, size_t bytes) {
    void *ptr = NULL;
    if (hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr) != HSA_STATUS_SUCCESS) return NULL;
    hsa_agent_t agents[2] = {g_hsa.gpu_agent, g_hsa.cpu_agent};
    uint32_t n = (g_hsa.cpu_agent.handle != 0) ? 2 : 1;
    hsa_amd_agents_allow_access(n, agents, NULL, ptr);
    return ptr;
}

void *braid_hsa_alloc_tier0(size_t bytes) {
    if (braid_hsa_ensure_init() != 0 || !g_hsa.info.has_gpu_coarse) return NULL;
    return braid_hsa_alloc_from(g_hsa.gpu_coarse, bytes);
}

void *braid_hsa_alloc_tier1_coarse(size_t bytes) {
    if (braid_hsa_ensure_init() != 0) return NULL;
    if (g_hsa.info.has_cpu_coarse) return braid_hsa_alloc_from(g_hsa.cpu_coarse, bytes);
    if (g_hsa.info.has_cpu_fine)   return braid_hsa_alloc_from(g_hsa.cpu_fine, bytes);
    return NULL;
}

void *braid_hsa_alloc_tier1_fine(size_t bytes) {
    if (braid_hsa_ensure_init() != 0 || !g_hsa.info.has_cpu_fine) return NULL;
    return braid_hsa_alloc_from(g_hsa.cpu_fine, bytes);
}

void braid_hsa_free(void *ptr) {
    if (ptr) hsa_amd_memory_pool_free(ptr);
}

// ---------- W-TinyLFU 4-bit Count-Min Sketch ----------
#define CM_WIDTH 4096U
#define CM_MASK  (CM_WIDTH - 1U)

static inline uint32_t cm_hash(uint32_t key, uint32_t seed) {
    uint32_t h = key ^ seed;
    h *= 0x85ebca6bU;
    h ^= h >> 13;
    h *= 0xc2b2ae35U;
    h ^= h >> 16;
    return h & CM_MASK;
}

typedef struct {
    uint8_t  rows[4][CM_WIDTH];
    uint32_t sample_count;
    uint32_t reset_threshold;
} tinylfu_cms_t;

static void cms_inc(tinylfu_cms_t *c, uint32_t key) {
    static const uint32_t seeds[4] = {0x9e3779b9U, 0x7f4a7c15U, 0xbf58476dU, 0x94d049bbU};
    for (int r = 0; r < 4; r++) {
        uint32_t idx = cm_hash(key, seeds[r]);
        if (c->rows[r][idx] < 15) c->rows[r][idx]++;
    }
    if (++c->sample_count >= c->reset_threshold) {
        for (int r = 0; r < 4; r++) {
            for (uint32_t i = 0; i < CM_WIDTH; i++) c->rows[r][i] >>= 1;
        }
        c->sample_count >>= 1;
    }
}

static uint8_t cms_est(const tinylfu_cms_t *c, uint32_t key) {
    static const uint32_t seeds[4] = {0x9e3779b9U, 0x7f4a7c15U, 0xbf58476dU, 0x94d049bbU};
    uint8_t m = 15;
    for (int r = 0; r < 4; r++) {
        uint8_t v = c->rows[r][cm_hash(key, seeds[r])];
        if (v < m) m = v;
    }
    return m;
}

// ---------- Expert Residency Entry ----------
typedef struct {
    uint8_t  tier;          /* JKOB_TIER_NVME / JKOB_TIER_UMA / JKOB_TIER_VRAM */
    int32_t  slot_idx;      /* index inside Tier 0 or Tier 1 slab array (-1 if NVMe) */
    uint64_t last_tick;
} expert_state_t;

struct braid_pool {
    uint32_t            n_layers;
    uint32_t            n_experts;
    uint32_t            total_experts;
    uint32_t            slab_bytes;
    float               standin_eps;
    bool                alloc_real_memory;
    bool                uring_bound;

    jkob_expert_desc_t *descs;
    expert_state_t     *state;

    // Tier 0 (VRAM) & Tier 1 (Zero-Copy KFD/GTT UMA) single-copy slab arenas
    uint8_t            *tier0_arena;
    uint32_t            tier0_cap;
    uint32_t            tier0_used;
    int32_t            *tier0_owner;     /* global expert idx occupying slot */

    uint8_t            *tier1_arena;
    uint32_t            tier1_cap;
    uint32_t            tier1_used;
    int32_t            *tier1_owner;
    uint32_t            tier1_clock_hand;

    // Double-buffered GPU-visible staging ring for async io_uring NVMe reads
    uint8_t            *staging[BRAID_STAGING_SLOTS];
    size_t              staging_slot_bytes;
    uint32_t            active_ring_slot;

    tinylfu_cms_t       cms;
    uint64_t            tick;
    braid_cache_stats_t stats;
};

typedef struct {
    uint32_t gidx;
    float    score;
} hot_rank_t;

static int cmp_hot_desc(const void *a, const void *b) {
    const hot_rank_t *ha = (const hot_rank_t *)a;
    const hot_rank_t *hb = (const hot_rank_t *)b;
    if (hb->score > ha->score) return  1;
    if (hb->score < ha->score) return -1;
    return (ha->gidx < hb->gidx) ? -1 : 1;
}

braid_pool_t *braid_pool_create(
    const jkob_header_t      *hdr,
    const jkob_expert_desc_t *descs,
    size_t                    tier0_budget_bytes,
    size_t                    tier1_budget_bytes,
    size_t                    staging_slot_bytes,
    float                     standin_eps,
    bool                      alloc_real_memory)
{
    if (!hdr || !descs || hdr->n_layers == 0 || hdr->n_experts == 0 || hdr->expert_slab_bytes == 0)
        return NULL;

    braid_pool_t *p = calloc(1, sizeof(*p));
    if (!p) return NULL;

    p->n_layers          = hdr->n_layers;
    p->n_experts         = hdr->n_experts;
    p->total_experts     = hdr->n_layers * hdr->n_experts;
    p->slab_bytes        = hdr->expert_slab_bytes;
    p->standin_eps       = (standin_eps < 0.0f) ? 0.0f : standin_eps;
    p->alloc_real_memory = alloc_real_memory;
    p->staging_slot_bytes = (staging_slot_bytes >= (4ULL << 20)) ? staging_slot_bytes : (32ULL << 20);
    p->staging_slot_bytes = (size_t)jkob_align_up(p->staging_slot_bytes, JKOB_ALIGN);

    p->descs = malloc(p->total_experts * sizeof(jkob_expert_desc_t));
    p->state = malloc(p->total_experts * sizeof(expert_state_t));
    if (!p->descs || !p->state) {
        braid_pool_destroy(p);
        return NULL;
    }
    memcpy(p->descs, descs, p->total_experts * sizeof(jkob_expert_desc_t));
    for (uint32_t i = 0; i < p->total_experts; i++) {
        p->state[i].tier      = JKOB_TIER_NVME;
        p->state[i].slot_idx  = -1;
        p->state[i].last_tick = 0;
    }

    p->tier0_cap = (uint32_t)(tier0_budget_bytes / p->slab_bytes);
    if (p->tier0_cap > p->total_experts) p->tier0_cap = p->total_experts;
    p->tier1_cap = (uint32_t)(tier1_budget_bytes / p->slab_bytes);
    if (p->tier0_cap + p->tier1_cap > p->total_experts) {
        p->tier1_cap = p->total_experts - p->tier0_cap;
    }

    if (p->tier0_cap > 0) {
        p->tier0_owner = malloc(p->tier0_cap * sizeof(int32_t));
        for (uint32_t i = 0; i < p->tier0_cap; i++) p->tier0_owner[i] = -1;
        if (alloc_real_memory) {
            p->tier0_arena = braid_hsa_alloc_tier0((size_t)p->tier0_cap * p->slab_bytes);
            if (!p->tier0_arena) {
                fprintf(stderr, "[jaikooo-braid/pool] Tier 0 VRAM alloc (%zu MiB) failed\n",
                        ((size_t)p->tier0_cap * p->slab_bytes) >> 20);
                braid_pool_destroy(p);
                return NULL;
            }
        }
    }

    if (p->tier1_cap > 0) {
        p->tier1_owner = malloc(p->tier1_cap * sizeof(int32_t));
        for (uint32_t i = 0; i < p->tier1_cap; i++) p->tier1_owner[i] = -1;
        if (alloc_real_memory) {
            p->tier1_arena = braid_hsa_alloc_tier1_coarse((size_t)p->tier1_cap * p->slab_bytes);
            if (!p->tier1_arena) {
                fprintf(stderr, "[jaikooo-braid/pool] Tier 1 GTT UMA alloc (%zu MiB) failed\n",
                        ((size_t)p->tier1_cap * p->slab_bytes) >> 20);
                braid_pool_destroy(p);
                return NULL;
            }
        }
    }

    // Double-buffered coherent staging slots (aligned to 4 KiB for O_DIRECT)
    for (int s = 0; s < BRAID_STAGING_SLOTS; s++) {
        if (alloc_real_memory) {
            p->staging[s] = braid_hsa_alloc_tier1_fine(p->staging_slot_bytes);
            if (!p->staging[s]) {
                if (posix_memalign((void **)&p->staging[s], JKOB_ALIGN, p->staging_slot_bytes) != 0)
                    p->staging[s] = NULL;
            }
        } else {
            if (posix_memalign((void **)&p->staging[s], JKOB_ALIGN, p->staging_slot_bytes) != 0)
                p->staging[s] = NULL;
        }
        if (!p->staging[s]) {
            braid_pool_destroy(p);
            return NULL;
        }
    }

    // Pre-assign single-copy initial residency by offline Zipf hot_score:
    // Top tier0_cap -> Tier 0 (VRAM); next tier1_cap -> Tier 1 (Zero-Copy GTT UMA); rest -> Tier 2 (NVMe).
    hot_rank_t *ranks = malloc(p->total_experts * sizeof(hot_rank_t));
    if (ranks) {
        for (uint32_t i = 0; i < p->total_experts; i++) {
            ranks[i].gidx  = i;
            ranks[i].score = p->descs[i].hot_score;
        }
        qsort(ranks, p->total_experts, sizeof(hot_rank_t), cmp_hot_desc);

        for (uint32_t r = 0; r < p->total_experts; r++) {
            uint32_t gidx = ranks[r].gidx;
            if (r < p->tier0_cap) {
                p->state[gidx].tier     = JKOB_TIER_VRAM;
                p->state[gidx].slot_idx = (int32_t)r;
                p->tier0_owner[r]       = (int32_t)gidx;
                p->tier0_used++;
            } else if (r < p->tier0_cap + p->tier1_cap) {
                uint32_t t1 = r - p->tier0_cap;
                p->state[gidx].tier     = JKOB_TIER_UMA;
                p->state[gidx].slot_idx = (int32_t)t1;
                p->tier1_owner[t1]      = (int32_t)gidx;
                p->tier1_used++;
            }
        }
        free(ranks);
    }

    p->cms.reset_threshold = p->total_experts * 4U;
    if (p->cms.reset_threshold < 4096U) p->cms.reset_threshold = 4096U;
    p->stats.tier0_slots_cap  = p->tier0_cap;
    p->stats.tier0_slots_used = p->tier0_used;
    p->stats.tier1_slots_cap  = p->tier1_cap;
    p->stats.tier1_slots_used = p->tier1_used;
    return p;
}

void braid_pool_destroy(braid_pool_t *p) {
    if (!p) return;
    for (int s = 0; s < BRAID_STAGING_SLOTS; s++) {
        if (!p->staging[s]) continue;
        if (p->alloc_real_memory && g_hsa.inited) braid_hsa_free(p->staging[s]);
        else free(p->staging[s]);
    }
    if (p->tier1_arena) braid_hsa_free(p->tier1_arena);
    if (p->tier0_arena) braid_hsa_free(p->tier0_arena);
    free(p->tier1_owner);
    free(p->tier0_owner);
    free(p->state);
    free(p->descs);
    free(p);
}

int braid_pool_bind_uring(braid_pool_t *p, braid_uring_t *u) {
    if (!p || !u) return -1;
    void  *ptrs[BRAID_STAGING_SLOTS];
    size_t lens[BRAID_STAGING_SLOTS];
    for (int s = 0; s < BRAID_STAGING_SLOTS; s++) {
        ptrs[s] = p->staging[s];
        lens[s] = p->staging_slot_bytes;
    }
    int r = braid_uring_register_buffers(u, ptrs, lens, BRAID_STAGING_SLOTS);
    p->uring_bound = (r == 0);
    return r;
}

static inline void *braid_resident_ptr(const braid_pool_t *p, uint32_t gidx) {
    const expert_state_t *st = &p->state[gidx];
    if (st->tier == JKOB_TIER_VRAM && p->tier0_arena && st->slot_idx >= 0) {
        return p->tier0_arena + (size_t)st->slot_idx * p->slab_bytes;
    }
    if (st->tier == JKOB_TIER_UMA && p->tier1_arena && st->slot_idx >= 0) {
        return p->tier1_arena + (size_t)st->slot_idx * p->slab_bytes;
    }
    return NULL;
}

int braid_pool_plan_and_prefetch(
    braid_pool_t       *p,
    braid_uring_t      *u,
    uint32_t             layer_id,
    uint32_t             batch_size,
    uint32_t             top_k,
    const uint16_t      *expert_ids,
    const float         *router_weights,
    const float         *logit_gaps,
    bool                 use_odirect,
    braid_layer_plan_t *out_plan)
{
    if (!p || !expert_ids || !out_plan || layer_id >= p->n_layers || batch_size == 0 || batch_size > 16)
        return -1;

    memset(out_plan, 0, sizeof(*out_plan));
    out_plan->layer_id     = layer_id;
    out_plan->total_routes = batch_size * top_k;
    uint32_t ring_slot = p->active_ring_slot;
    p->active_ring_slot = (p->active_ring_slot + 1U) % BRAID_STAGING_SLOTS;
    out_plan->ring_slot = ring_slot;

    // Step 1: Deduplicate experts across all B tokens in the speculative verify batch!
    uint16_t uniq_eid[128];
    uint16_t uniq_mask[128];
    float    uniq_max_w[128];
    float    uniq_max_gap[128];
    uint32_t n_uniq = 0;

    for (uint32_t b = 0; b < batch_size; b++) {
        for (uint32_t k = 0; k < top_k; k++) {
            uint32_t pos = b * top_k + k;
            uint16_t eid = expert_ids[pos];
            if (eid >= p->n_experts) continue;
            float w   = router_weights ? router_weights[pos] : 1.0f;
            float gap = logit_gaps     ? logit_gaps[pos]     : 1.0f;

            uint32_t found = n_uniq;
            for (uint32_t j = 0; j < n_uniq; j++) {
                if (uniq_eid[j] == eid) { found = j; break; }
            }
            if (found < n_uniq) {
                uniq_mask[found] |= (uint16_t)(1U << b);
                if (w > uniq_max_w[found]) uniq_max_w[found] = w;
                if (gap > uniq_max_gap[found]) uniq_max_gap[found] = gap;
            } else if (n_uniq < 128) {
                uniq_eid[n_uniq]     = eid;
                uniq_mask[n_uniq]    = (uint16_t)(1U << b);
                uniq_max_w[n_uniq]   = w;
                uniq_max_gap[n_uniq] = gap;
                n_uniq++;
            }
        }
    }

    out_plan->unique_experts = n_uniq;
    p->stats.dedup_saved += (out_plan->total_routes > n_uniq) ? (out_plan->total_routes - n_uniq) : 0;
    p->tick++;

    // Step 2: Partition deduplicated experts into Tier 0/1 Hits vs Optional Stand-Ins vs Tier 2 NVMe Misses
    braid_io_req_t io_reqs[128];
    size_t          dst_offs[128];
    uint32_t        n_io = 0;

    for (uint32_t i = 0; i < n_uniq; i++) {
        uint16_t eid  = uniq_eid[i];
        uint32_t gidx = layer_id * p->n_experts + eid;
        expert_state_t *st = &p->state[gidx];
        p->stats.total_lookups++;
        cms_inc(&p->cms, gidx);
        st->last_tick = p->tick;

        if (st->tier == JKOB_TIER_VRAM || st->tier == JKOB_TIER_UMA) {
            if (st->tier == JKOB_TIER_VRAM) p->stats.tier0_hits++;
            else                            p->stats.tier1_hits++;

            braid_dispatch_item_t *it = &out_plan->hits[out_plan->n_hits++];
            it->expert_id    = eid;
            it->resolved_eid = eid;
            it->tier         = st->tier;
            it->is_standin   = 0;
            it->token_mask   = uniq_mask[i];
            it->gpu_ptr      = braid_resident_ptr(p, gidx);
            it->file_offset  = 0;
            it->byte_size    = p->descs[gidx].byte_size;
            continue;
        }

        // Optional bounded Stand-In check (strictly skipped when standin_eps == 0.0f!)
        if (p->standin_eps > 0.0f && p->descs[gidx].standin_eid < p->n_experts) {
            uint16_t sid   = p->descs[gidx].standin_eid;
            uint32_t sgidx = layer_id * p->n_experts + sid;
            float    err   = uniq_max_w[i] * uniq_max_gap[i];
            if ((p->state[sgidx].tier == JKOB_TIER_VRAM || p->state[sgidx].tier == JKOB_TIER_UMA) &&
                err <= p->standin_eps) {
                p->stats.standin_hits++;
                out_plan->n_standins++;
                braid_dispatch_item_t *it = &out_plan->hits[out_plan->n_hits++];
                it->expert_id    = eid;
                it->resolved_eid = sid;
                it->tier         = p->state[sgidx].tier;
                it->is_standin   = 1;
                it->token_mask   = uniq_mask[i];
                it->gpu_ptr      = braid_resident_ptr(p, sgidx);
                it->file_offset  = 0;
                it->byte_size    = p->descs[sgidx].byte_size;
                continue;
            }
        }

        // True Tier 2 NVMe Miss
        p->stats.nvme_misses++;
        braid_dispatch_item_t *ms = &out_plan->misses[out_plan->n_misses++];
        ms->expert_id    = eid;
        ms->resolved_eid = eid;
        ms->tier         = JKOB_TIER_NVME;
        ms->is_standin   = 0;
        ms->token_mask   = uniq_mask[i];
        ms->gpu_ptr      = NULL;
        ms->file_offset  = p->descs[gidx].file_offset;
        ms->byte_size    = p->descs[gidx].byte_size;

        io_reqs[n_io].file_offset = ms->file_offset;
        io_reqs[n_io].byte_size   = ms->byte_size;
        io_reqs[n_io].buf_index   = p->uring_bound ? ring_slot : UINT32_MAX;
        io_reqs[n_io].dst_ptr     = NULL;
        io_reqs[n_io].user_tag    = gidx;
        n_io++;
    }

    // Step 3: Submit coalesced async io_uring reads directly into GPU-visible staging ring
    if (n_io > 0 && u != NULL) {
        uint32_t coal_ops = 0;
        int rc = braid_uring_submit_coalesced(
            u, io_reqs, n_io,
            p->staging[ring_slot], p->staging_slot_bytes,
            p->uring_bound ? ring_slot : UINT32_MAX,
            use_odirect, dst_offs, &coal_ops);
        if (rc < 0) return rc;
        for (uint32_t m = 0; m < n_io; m++) {
            out_plan->misses[m].gpu_ptr = p->staging[ring_slot] + dst_offs[m];
        }
    }

    return 0;
}

int braid_pool_sync_misses(braid_pool_t *p, braid_uring_t *u, const braid_layer_plan_t *plan, bool allow_promote) {
    if (!p || !plan) return -1;
    if (plan->n_misses == 0) return 0;

    if (u != NULL) {
        int rc = braid_uring_wait(u, 0);
        if (rc < 0) return rc;
    }

    // W-TinyLFU selective admission into Tier 1 (strictly single-copy: NEVER duplicates Tier 0!)
    if (allow_promote && p->tier1_cap > 0) {
        for (uint32_t m = 0; m < plan->n_misses; m++) {
            uint16_t eid  = plan->misses[m].expert_id;
            uint32_t gidx = plan->layer_id * p->n_experts + eid;
            if (gidx >= p->total_experts || p->state[gidx].tier != JKOB_TIER_NVME) continue;

            uint32_t slot = p->tier1_clock_hand;
            p->tier1_clock_hand = (p->tier1_clock_hand + 1U) % p->tier1_cap;
            int32_t victim = p->tier1_owner[slot];

            bool admit = false;
            if (victim < 0) {
                admit = true;
            } else {
                uint8_t cand_f = cms_est(&p->cms, gidx);
                uint8_t vict_f = cms_est(&p->cms, (uint32_t)victim);
                // Admit if candidate frequency beats victim, OR victim is stale (> 128 layers old; > 106-pass loop cycle)
                if (cand_f > vict_f || (p->tick > p->state[victim].last_tick + 128ULL && cand_f >= vict_f)) {
                    admit = true;
                }
            }

            if (admit) {
                if (victim >= 0) {
                    p->state[victim].tier     = JKOB_TIER_NVME;
                    p->state[victim].slot_idx = -1;
                } else {
                    p->tier1_used++;
                }
                p->tier1_owner[slot]    = (int32_t)gidx;
                p->state[gidx].tier     = JKOB_TIER_UMA;
                p->state[gidx].slot_idx = (int32_t)slot;
                if (p->tier1_arena && plan->misses[m].gpu_ptr) {
                    memcpy(p->tier1_arena + (size_t)slot * p->slab_bytes,
                           plan->misses[m].gpu_ptr, p->slab_bytes);
                }
                p->stats.tinylfu_admits++;
            } else {
                p->stats.tinylfu_rejects++;
            }
        }
        p->stats.tier1_slots_used = p->tier1_used;
    }
    return 0;
}

typedef struct {
    uint64_t off;
    uint16_t eid;
} prefill_eid_t;

static int cmp_prefill_off(const void *a, const void *b) {
    const prefill_eid_t *pa = (const prefill_eid_t *)a;
    const prefill_eid_t *pb = (const prefill_eid_t *)b;
    if (pa->off < pb->off) return -1;
    if (pa->off > pb->off) return  1;
    return 0;
}

uint32_t braid_pool_plan_prefill_layer(
    const braid_pool_t *p,
    uint32_t             layer_id,
    uint32_t             n_tokens,
    uint32_t             top_k,
    const uint16_t      *expert_ids,
    uint16_t            *out_unique_eids,
    uint32_t            *out_cold_count)
{
    if (!p || !expert_ids || !out_unique_eids || layer_id >= p->n_layers) return 0;

    uint8_t *seen = calloc(p->n_experts, 1);
    prefill_eid_t *list = malloc(p->n_experts * sizeof(prefill_eid_t));
    if (!seen || !list) {
        free(seen);
        free(list);
        return 0;
    }

    uint32_t n_uniq = 0;
    uint32_t n_cold = 0;
    uint32_t total = n_tokens * top_k;
    for (uint32_t i = 0; i < total; i++) {
        uint16_t eid = expert_ids[i];
        if (eid >= p->n_experts || seen[eid]) continue;
        seen[eid] = 1;
        uint32_t gidx = layer_id * p->n_experts + eid;
        list[n_uniq].eid = eid;
        list[n_uniq].off = p->descs[gidx].file_offset;
        n_uniq++;
        if (p->state[gidx].tier == JKOB_TIER_NVME) n_cold++;
    }

    // Sort in strict ascending disk offset order for sequential 4-16 MiB Crucial E100 sweeps!
    qsort(list, n_uniq, sizeof(prefill_eid_t), cmp_prefill_off);
    for (uint32_t i = 0; i < n_uniq; i++) out_unique_eids[i] = list[i].eid;
    if (out_cold_count) *out_cold_count = n_cold;

    free(list);
    free(seen);
    return n_uniq;
}

bool braid_pool_check_invariants(const braid_pool_t *p) {
    if (!p) return false;
    uint32_t t0_cnt = 0, t1_cnt = 0;
    for (uint32_t i = 0; i < p->total_experts; i++) {
        uint8_t t = p->state[i].tier;
        int32_t s = p->state[i].slot_idx;
        if (t == JKOB_TIER_VRAM) {
            if (s < 0 || (uint32_t)s >= p->tier0_cap || p->tier0_owner[s] != (int32_t)i) return false;
            t0_cnt++;
        } else if (t == JKOB_TIER_UMA) {
            if (s < 0 || (uint32_t)s >= p->tier1_cap || p->tier1_owner[s] != (int32_t)i) return false;
            t1_cnt++;
        } else if (t == JKOB_TIER_NVME) {
            if (s != -1) return false;
        } else {
            return false;
        }
    }
    // Check no expert exists in BOTH tier0_owner and tier1_owner (zero-duplication invariant!)
    for (uint32_t i = 0; i < p->tier0_cap; i++) {
        int32_t g = p->tier0_owner[i];
        if (g >= 0 && p->state[g].tier != JKOB_TIER_VRAM) return false;
    }
    for (uint32_t i = 0; i < p->tier1_cap; i++) {
        int32_t g = p->tier1_owner[i];
        if (g >= 0 && p->state[g].tier != JKOB_TIER_UMA) return false;
    }
    return (t0_cnt == p->tier0_used && t1_cnt == p->tier1_used);
}

void braid_pool_get_stats(const braid_pool_t *p, braid_cache_stats_t *out) {
    if (!p || !out) return;
    *out = p->stats;
}

void braid_pool_reset_stats(braid_pool_t *p) {
    if (!p) return;
    uint32_t t0u = p->tier0_used, t0c = p->tier0_cap, t1u = p->tier1_used, t1c = p->tier1_cap;
    memset(&p->stats, 0, sizeof(p->stats));
    p->stats.tier0_slots_used = t0u;
    p->stats.tier0_slots_cap  = t0c;
    p->stats.tier1_slots_used = t1u;
    p->stats.tier1_slots_cap  = t1c;
}
