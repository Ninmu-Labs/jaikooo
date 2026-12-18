#include "jaikooo.h"

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define JKO_MAX_EXECS      8
#define JKO_KERNARG_SLOTS  16384
#define JKO_KERNARG_STRIDE 512

struct jko_gpu {
    hsa_agent_t          gpu_agent;
    hsa_agent_t          cpu_agent;
    hsa_queue_t         *queue;
    hsa_amd_memory_pool_t fine_pool;    // Unified host/GPU coherent (zero-copy UMA!)
    hsa_amd_memory_pool_t coarse_pool;  // High-bandwidth GPU pool
    hsa_amd_memory_pool_t kernarg_pool; // Kernarg segment
    hsa_executable_t     execs[JKO_MAX_EXECS];
    int                  n_execs;
    bool                 has_fine_pool;
    bool                 has_coarse_pool;
    bool                 has_kernarg_pool;

    // Async AQL ring chaining state
    uint8_t             *ka_ring;
    uint32_t             ka_cursor;
    uint32_t             pending_pkts;
    uint64_t             last_pkt_idx;
    uint64_t             chain_t0_ns;
    hsa_signal_t         sync_sig;
    bool                 need_sys_acq;
};

static inline void jko_wc_sfence(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_sfence();
#else
    __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
}

static hsa_status_t find_agents_cb(hsa_agent_t agent, void *data) {
    jko_gpu_t *g = (jko_gpu_t *)data;
    hsa_device_type_t dtype;
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &dtype) != HSA_STATUS_SUCCESS) {
        return HSA_STATUS_SUCCESS;
    }
    if (dtype == HSA_DEVICE_TYPE_GPU && g->gpu_agent.handle == 0) {
        g->gpu_agent = agent;
    } else if (dtype == HSA_DEVICE_TYPE_CPU && g->cpu_agent.handle == 0) {
        g->cpu_agent = agent;
    }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_gpu_pools_cb(hsa_amd_memory_pool_t pool, void *data) {
    jko_gpu_t *g = (jko_gpu_t *)data;
    hsa_amd_segment_t seg;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_SUCCESS;
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;

    bool alloc_allowed = false;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc_allowed);
    if (!alloc_allowed) return HSA_STATUS_SUCCESS;

    uint32_t flags = 0;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !g->has_coarse_pool) {
        g->coarse_pool     = pool;
        g->has_coarse_pool = true;
    }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_cpu_pools_cb(hsa_amd_memory_pool_t pool, void *data) {
    jko_gpu_t *g = (jko_gpu_t *)data;
    hsa_amd_segment_t seg;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_SUCCESS;
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;

    bool alloc_allowed = false;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc_allowed);
    if (!alloc_allowed) return HSA_STATUS_SUCCESS;

    uint32_t flags = 0;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) && !g->has_kernarg_pool) {
        g->kernarg_pool     = pool;
        g->has_kernarg_pool = true;
    }
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) && !g->has_fine_pool) {
        g->fine_pool     = pool;
        g->has_fine_pool = true;
    }
    return HSA_STATUS_SUCCESS;
}

jko_gpu_t *jko_gpu_init(void) {
    hsa_status_t st = hsa_init();
    if (st != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "[jaikooo/kfd] hsa_init failed (status=%d)\n", st);
        return NULL;
    }

    jko_gpu_t *g = calloc(1, sizeof(*g));
    if (!g) return NULL;

    hsa_iterate_agents(find_agents_cb, g);
    if (g->gpu_agent.handle == 0) {
        fprintf(stderr, "[jaikooo/kfd] No AMD GPU KFD agent found!\n");
        free(g);
        return NULL;
    }

    hsa_amd_agent_iterate_memory_pools(g->gpu_agent, find_gpu_pools_cb, g);
    hsa_amd_agent_iterate_memory_pools(g->cpu_agent, find_cpu_pools_cb, g);

    uint32_t qsize = 16384;
    uint32_t max_q = 16384;
    hsa_agent_get_info(g->gpu_agent, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &max_q);
    if (qsize > max_q) qsize = max_q;

    st = hsa_queue_create(g->gpu_agent, qsize, HSA_QUEUE_TYPE_SINGLE, NULL, NULL, UINT32_MAX, UINT32_MAX, &g->queue);
    if (st != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "[jaikooo/kfd] hsa_queue_create failed (status=%d)\n", st);
        free(g);
        return NULL;
    }

    // Allocate persistent kernarg ring + reusable completion signal for zero-CPU-wake AQL chaining
    g->ka_ring = jko_gpu_alloc_kernarg(g, (size_t)JKO_KERNARG_SLOTS * JKO_KERNARG_STRIDE);
    if (g->ka_ring) memset(g->ka_ring, 0, (size_t)JKO_KERNARG_SLOTS * JKO_KERNARG_STRIDE);
    hsa_signal_create(1, 0, NULL, &g->sync_sig);

    return g;
}

void jko_gpu_shutdown(jko_gpu_t *gpu) {
    if (!gpu) return;
    if (gpu->sync_sig.handle) hsa_signal_destroy(gpu->sync_sig);
    if (gpu->ka_ring) jko_gpu_free(gpu, gpu->ka_ring);
    for (int i = 0; i < gpu->n_execs; i++) hsa_executable_destroy(gpu->execs[i]);
    if (gpu->queue) hsa_queue_destroy(gpu->queue);
    free(gpu);
    hsa_shut_down();
}

int jko_gpu_load_hsaco(jko_gpu_t *gpu, const void *elf_bytes, size_t elf_size) {
    if (gpu->n_execs >= JKO_MAX_EXECS) return -1;
    hsa_code_object_reader_t reader;
    hsa_status_t st = hsa_code_object_reader_create_from_memory(elf_bytes, elf_size, &reader);
    if (st != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "[jaikooo/kfd] reader_create failed (%d)\n", st);
        return -1;
    }

    hsa_executable_t exec;
    st = hsa_executable_create_alt(
        HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL, &exec);
    if (st != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "[jaikooo/kfd] executable_create failed (%d)\n", st);
        hsa_code_object_reader_destroy(reader);
        return -1;
    }

    st = hsa_executable_load_agent_code_object(exec, gpu->gpu_agent, reader, NULL, NULL);
    hsa_code_object_reader_destroy(reader);
    if (st != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "[jaikooo/kfd] load_agent_code_object failed (%d)\n", st);
        hsa_executable_destroy(exec);
        return -1;
    }

    st = hsa_executable_freeze(exec, NULL);
    if (st != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "[jaikooo/kfd] executable_freeze failed (%d)\n", st);
        hsa_executable_destroy(exec);
        return -1;
    }

    gpu->execs[gpu->n_execs++] = exec;
    return 0;
}

int jko_gpu_get_kernel(jko_gpu_t *gpu, const char *symbol_name, jko_kernel_t *out) {
    char kd_name[256];
    snprintf(kd_name, sizeof(kd_name), "%s.kd", symbol_name);

    hsa_executable_symbol_t sym;
    bool found = false;
    for (int i = 0; i < gpu->n_execs; i++) {
        if (hsa_executable_get_symbol_by_name(gpu->execs[i], kd_name, &gpu->gpu_agent, &sym) == HSA_STATUS_SUCCESS ||
            hsa_executable_get_symbol_by_name(gpu->execs[i], symbol_name, &gpu->gpu_agent, &sym) == HSA_STATUS_SUCCESS) {
            found = true;
            break;
        }
    }
    if (!found) {
        fprintf(stderr, "[jaikooo/kfd] symbol '%s' not found across %d executables\n", kd_name, gpu->n_execs);
        return -1;
    }

    memset(out, 0, sizeof(*out));
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &out->kernel_object);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &out->kernarg_segment_size);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &out->group_segment_size);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &out->private_segment_size);
    return 0;
}

void *jko_gpu_alloc_uma(jko_gpu_t *gpu, size_t bytes) {
    void *ptr = NULL;
    // Fine-grained unified LPDDR5X pool (CPU-cached + GPU zero-copy coherent!)
    hsa_amd_memory_pool_t pool = gpu->has_fine_pool ? gpu->fine_pool : gpu->coarse_pool;
    if (hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr) != HSA_STATUS_SUCCESS) {
        return NULL;
    }
    hsa_agent_t agents[2] = {gpu->gpu_agent, gpu->cpu_agent};
    hsa_amd_agents_allow_access(2, agents, NULL, ptr);
    return ptr;
}

void *jko_gpu_alloc_vram(jko_gpu_t *gpu, size_t bytes) {
    // Allocate directly in the 32 GiB BIOS VRAM carveout (coarse_pool)!
    // Leaves 100% of the 93 GiB OS RAM free for the 11.5 GiB PLE page cache & apps!
    void *ptr = NULL;
    hsa_amd_memory_pool_t pool = gpu->has_coarse_pool ? gpu->coarse_pool : gpu->fine_pool;
    if (hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr) != HSA_STATUS_SUCCESS) {
        // Fallback to fine_pool if VRAM carveout is smaller than model
        if (gpu->has_fine_pool &&
            hsa_amd_memory_pool_allocate(gpu->fine_pool, bytes, 0, &ptr) == HSA_STATUS_SUCCESS) {
            hsa_agent_t agents[2] = {gpu->gpu_agent, gpu->cpu_agent};
            hsa_amd_agents_allow_access(2, agents, NULL, ptr);
            return ptr;
        }
        return NULL;
    }
    hsa_agent_t agents[2] = {gpu->gpu_agent, gpu->cpu_agent};
    hsa_amd_agents_allow_access(2, agents, NULL, ptr);
    return ptr;
}

static int jko_gpu_copy_impl(
    jko_gpu_t *gpu, void *dst, hsa_agent_t dst_ag,
    const void *src, hsa_agent_t src_ag, size_t bytes) {
    // Drain any in-flight AQL compute packets before issuing SDMA copy so SDMA never races compute!
    if (gpu->pending_pkts > 0) jko_gpu_flush_sync(gpu, NULL);
    hsa_signal_t sig;
    if (hsa_signal_create(1, 0, NULL, &sig) != HSA_STATUS_SUCCESS) return -1;
    hsa_status_t st = hsa_amd_memory_async_copy(dst, dst_ag, src, src_ag, bytes, 0, NULL, sig);
    if (st != HSA_STATUS_SUCCESS) {
        hsa_signal_destroy(sig);
        return -1;
    }
    while (hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_ACTIVE) != 0) {
    }
    hsa_signal_destroy(sig);
    gpu->need_sys_acq = true;
    return 0;
}

int jko_gpu_copy_h2d(jko_gpu_t *gpu, void *dst_vram, const void *src_uma, size_t bytes) {
    return jko_gpu_copy_impl(gpu, dst_vram, gpu->gpu_agent, src_uma, gpu->cpu_agent, bytes);
}

int jko_gpu_copy_d2h(jko_gpu_t *gpu, void *dst_uma, const void *src_vram, size_t bytes) {
    return jko_gpu_copy_impl(gpu, dst_uma, gpu->cpu_agent, src_vram, gpu->gpu_agent, bytes);
}

int jko_gpu_copy_d2d(jko_gpu_t *gpu, void *dst_vram, const void *src_vram, size_t bytes) {
    return jko_gpu_copy_impl(gpu, dst_vram, gpu->gpu_agent, src_vram, gpu->gpu_agent, bytes);
}

void *jko_gpu_alloc_kernarg(jko_gpu_t *gpu, size_t bytes) {
    void *ptr = NULL;
    if (hsa_amd_memory_pool_allocate(gpu->kernarg_pool, bytes, 0, &ptr) != HSA_STATUS_SUCCESS) {
        return NULL;
    }
    hsa_agent_t agents[2] = {gpu->gpu_agent, gpu->cpu_agent};
    hsa_amd_agents_allow_access(2, agents, NULL, ptr);
    return ptr;
}

void jko_gpu_free(jko_gpu_t *gpu, void *ptr) {
    (void)gpu;
    if (ptr) hsa_amd_memory_pool_free(ptr);
}

int jko_gpu_lock_host(jko_gpu_t *gpu, void *host_ptr, size_t bytes, void **gpu_ptr_out) {
    hsa_status_t st = hsa_amd_memory_lock(host_ptr, bytes, &gpu->gpu_agent, 1, gpu_ptr_out);
    if (st != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "[jaikooo/kfd] hsa_amd_memory_lock(%zu bytes) failed (%d)\n", bytes, st);
        return -1;
    }
    return 0;
}

void jko_gpu_unlock_host(jko_gpu_t *gpu, void *host_ptr) {
    (void)gpu;
    if (host_ptr) hsa_amd_memory_unlock(host_ptr);
}

int jko_gpu_dispatch_sync(
    jko_gpu_t          *gpu,
    const jko_kernel_t *kernel,
    const void         *kernarg,
    uint32_t            grid_x,
    uint32_t            workgroup_x,
    uint64_t           *out_elapsed_ns) {

    hsa_signal_t sig;
    if (hsa_signal_create(1, 0, NULL, &sig) != HSA_STATUS_SUCCESS) return -1;

    uint64_t pkt_idx = hsa_queue_add_write_index_relaxed(gpu->queue, 1);
    uint64_t mask    = gpu->queue->size - 1;
    hsa_kernel_dispatch_packet_t *pkt =
        (hsa_kernel_dispatch_packet_t *)gpu->queue->base_address + (pkt_idx & mask);

    pkt->workgroup_size_x     = (uint16_t)workgroup_x;
    pkt->workgroup_size_y     = 1;
    pkt->workgroup_size_z     = 1;
    pkt->reserved0            = 0;
    pkt->grid_size_x          = grid_x;
    pkt->grid_size_y          = 1;
    pkt->grid_size_z          = 1;
    pkt->private_segment_size = kernel->private_segment_size;
    pkt->group_segment_size   = kernel->group_segment_size;
    pkt->kernel_object        = kernel->kernel_object;
    pkt->kernarg_address      = (void *)kernarg;
    pkt->reserved2            = 0;
    pkt->completion_signal    = sig;

    uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                      (1 << HSA_PACKET_HEADER_BARRIER) |
                      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
                      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);

    uint64_t t0 = jko_now_ns();
    jko_wc_sfence();
    __atomic_store_n((uint32_t *)pkt, (uint32_t)header | (1u << 16), __ATOMIC_RELEASE);
    hsa_signal_store_screlease(gpu->queue->doorbell_signal, (hsa_signal_value_t)pkt_idx);

    while (hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_ACTIVE) != 0) {
    }
    uint64_t t1 = jko_now_ns();

    hsa_signal_destroy(sig);
    if (out_elapsed_ns) *out_elapsed_ns = (t1 - t0);
    return 0;
}

void jko_gpu_enqueue_ex(
    jko_gpu_t          *gpu,
    const jko_kernel_t *kernel,
    const void         *kernarg_src,
    size_t              kernarg_bytes,
    uint32_t            grid_x,
    uint32_t            workgroup_x,
    bool                barrier) {

    // Auto-flush if nearing AQL queue or kernarg ring capacity
    if (gpu->pending_pkts >= (gpu->queue->size - 8) || gpu->ka_cursor >= (JKO_KERNARG_SLOTS - 4)) {
        jko_gpu_flush_sync(gpu, NULL);
    }

    uint8_t *ka_slot = gpu->ka_ring + (size_t)gpu->ka_cursor * JKO_KERNARG_STRIDE;
    gpu->ka_cursor++;
    if (kernarg_src && kernarg_bytes > 0) {
        memcpy(ka_slot, kernarg_src, kernarg_bytes);
    }

    uint64_t pkt_idx = hsa_queue_add_write_index_relaxed(gpu->queue, 1);
    uint64_t mask    = gpu->queue->size - 1;
    hsa_kernel_dispatch_packet_t *pkt =
        (hsa_kernel_dispatch_packet_t *)gpu->queue->base_address + (pkt_idx & mask);

    pkt->workgroup_size_x     = (uint16_t)workgroup_x;
    pkt->workgroup_size_y     = 1;
    pkt->workgroup_size_z     = 1;
    pkt->reserved0            = 0;
    pkt->grid_size_x          = grid_x;
    pkt->grid_size_y          = 1;
    pkt->grid_size_z          = 1;
    pkt->private_segment_size = kernel->private_segment_size;
    pkt->group_segment_size   = kernel->group_segment_size;
    pkt->kernel_object        = kernel->kernel_object;
    pkt->kernarg_address      = ka_slot;
    pkt->reserved2            = 0;
    pkt->completion_signal.handle = 0;

    // First packet of a batch (or after CPU UMA / SDMA writes) MUST use SYSTEM acquire fence so
    // gfx1151 invalidates GL2 for paged KV page_table, res_hc_uma, ple_emb, and SDMA copies!
    bool sys_acq = (gpu->pending_pkts == 0 || gpu->need_sys_acq);
    uint16_t acq_scope = sys_acq
                       ? HSA_FENCE_SCOPE_SYSTEM
                       : (barrier ? HSA_FENCE_SCOPE_AGENT : HSA_FENCE_SCOPE_NONE);
    uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                      (((barrier || sys_acq) ? 1 : 0) << HSA_PACKET_HEADER_BARRIER) |
                      (acq_scope << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
                      (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);
    if (gpu->pending_pkts == 0) gpu->chain_t0_ns = jko_now_ns();
    gpu->need_sys_acq = false;
    // Drain x86-64 USWC Write-Combining Buffers for ka_slot BEFORE publishing pkt->header+setup
    // atomically to WB AQL ring (critical under early doorbell when CPC polls live packets)!
    jko_wc_sfence();
    __atomic_store_n((uint32_t *)pkt, (uint32_t)header | (1u << 16), __ATOMIC_RELEASE);

    gpu->last_pkt_idx = pkt_idx;
    gpu->pending_pkts++;

    // Track B12: Early AQL doorbell kick — wakes gfx1151 CP after packet 8 and every 64 packets
    // so GPU executes Layers 0..38 in parallel while Zen 5 finishes stamping the remaining packets!
    if (gpu->pending_pkts == 8 || (gpu->pending_pkts & 63u) == 0) {
        hsa_signal_store_screlease(gpu->queue->doorbell_signal, (hsa_signal_value_t)pkt_idx);
    }
}

void jko_gpu_kick(jko_gpu_t *gpu) {
    if (gpu && gpu->pending_pkts > 0) {
        hsa_signal_store_screlease(gpu->queue->doorbell_signal, (hsa_signal_value_t)gpu->last_pkt_idx);
    }
}

void jko_gpu_invalidate_gl2(jko_gpu_t *gpu) {
    if (gpu) gpu->need_sys_acq = true;
}

int jko_gpu_flush_sync(jko_gpu_t *gpu, uint64_t *out_elapsed_ns) {
    if (gpu->pending_pkts == 0) {
        if (out_elapsed_ns) *out_elapsed_ns = 0;
        return 0;
    }

    hsa_signal_store_screlease(gpu->sync_sig, 1);

    // Append a hardware Barrier-AND packet with SYSTEM release fence + completion signal
    uint64_t pkt_idx = hsa_queue_add_write_index_relaxed(gpu->queue, 1);
    uint64_t mask    = gpu->queue->size - 1;
    hsa_barrier_and_packet_t *bp =
        (hsa_barrier_and_packet_t *)gpu->queue->base_address + (pkt_idx & mask);
    // Preserve bp->header (HSA_PACKET_TYPE_INVALID=1) until atomic release store; zeroing byte 0
    // would transiently expose HSA_PACKET_TYPE_VENDOR_SPECIFIC=0 to an active early-doorbell CPC!
    memset((uint8_t *)bp + sizeof(bp->header), 0, sizeof(*bp) - sizeof(bp->header));
    bp->completion_signal = gpu->sync_sig;

    uint16_t header = (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) |
                      (1 << HSA_PACKET_HEADER_BARRIER) |
                      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
                      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);

    jko_wc_sfence();
    __atomic_store_n(&bp->header, header, __ATOMIC_RELEASE);
    hsa_signal_store_screlease(gpu->queue->doorbell_signal, (hsa_signal_value_t)pkt_idx);

    while (hsa_signal_wait_scacquire(gpu->sync_sig, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_ACTIVE) != 0) {
    }
    uint64_t t1 = jko_now_ns();

    gpu->pending_pkts = 0;
    gpu->ka_cursor    = 0;
    gpu->need_sys_acq = false;
    if (out_elapsed_ns) *out_elapsed_ns = (t1 - gpu->chain_t0_ns);
    return 0;
}

int jko_run_phase0_probe(const void *hsaco_bytes, size_t hsaco_size) {
    printf("========================================================================\n");
    printf("  jaikooo Phase 0 — Live gfx1151 AQL & LPDDR5X Bandwidth Probe\n");
    printf("========================================================================\n");

    jko_gpu_t *gpu = jko_gpu_init();
    if (!gpu) return 1;

    char name[64] = {0};
    hsa_agent_get_info(gpu->gpu_agent, HSA_AGENT_INFO_NAME, name);
    printf("  KFD Agent         : %s (user-mode AQL ring ready)\n", name);

    if (jko_gpu_load_hsaco(gpu, hsaco_bytes, hsaco_size) != 0) {
        jko_gpu_shutdown(gpu);
        return 1;
    }

    jko_kernel_t k_add, k_bw;
    if (jko_gpu_get_kernel(gpu, "vec_add", &k_add) != 0 ||
        jko_gpu_get_kernel(gpu, "bw_probe", &k_bw) != 0) {
        jko_gpu_shutdown(gpu);
        return 1;
    }

    // ---- Test 1: vec_add numerical verification + AQL doorbell latency ----
    const uint32_t N = 1 << 20; // 1M floats
    float *a = jko_gpu_alloc_uma(gpu, (size_t)N * sizeof(float));
    float *b = jko_gpu_alloc_uma(gpu, (size_t)N * sizeof(float));
    float *c = jko_gpu_alloc_uma(gpu, (size_t)N * sizeof(float));
    if (!a || !b || !c) {
        fprintf(stderr, "[jaikooo/kfd] UMA allocation failed for vec_add\n");
        jko_gpu_shutdown(gpu);
        return 1;
    }
    for (uint32_t i = 0; i < N; i++) {
        a[i] = (float)(i % 1024) * 0.25f;
        b[i] = (float)((i * 7) % 1024) * 0.5f;
        c[i] = 0.0f;
    }

    struct {
        void    *a;
        void    *b;
        void    *c;
        uint32_t n;
    } *ka_add = jko_gpu_alloc_kernarg(gpu, 512);
    memset(ka_add, 0, 512);
    ka_add->a = a;
    ka_add->b = b;
    ka_add->c = c;
    ka_add->n = N;

    uint64_t ns_add = 0;
    jko_gpu_dispatch_sync(gpu, &k_add, ka_add, N, 256, &ns_add);

    int errors = 0;
    for (uint32_t i = 0; i < N; i++) {
        float want = a[i] + b[i];
        if (fabsf(c[i] - want) > 1e-5f) {
            if (errors < 5) fprintf(stderr, "  MISMATCH [%u]: got %f want %f\n", i, c[i], want);
            errors++;
        }
    }
    printf("  [1] vec_add (1M)  : %s (%.2f ms, 0 host->GPU memcpy!)\n",
           errors == 0 ? "PASS (1,048,576/1,048,576 exact)" : "FAIL",
           (double)ns_add / 1e6);

    // Measure tiny-grid AQL dispatch round-trip latency (warmup + 200 iters)
    ka_add->n = 256;
    for (int i = 0; i < 20; i++) jko_gpu_dispatch_sync(gpu, &k_add, ka_add, 256, 256, NULL);
    uint64_t min_lat = UINT64_MAX, sum_lat = 0;
    for (int i = 0; i < 200; i++) {
        uint64_t dt = 0;
        jko_gpu_dispatch_sync(gpu, &k_add, ka_add, 256, 256, &dt);
        if (dt < min_lat) min_lat = dt;
        sum_lat += dt;
    }
    printf("  [2] AQL Doorbell  : min %.2f us | avg %.2f us (200 sync dispatches)\n",
           (double)min_lat / 1e3, (double)sum_lat / (200.0 * 1e3));

    jko_gpu_free(gpu, a);
    jko_gpu_free(gpu, b);
    jko_gpu_free(gpu, c);
    jko_gpu_free(gpu, ka_add);

    // ---- Test 2: LPDDR5X 256-bit Streaming Read Bandwidth Probe (1 GiB!) ----
    const size_t   BUF_BYTES = 1024ULL * 1024ULL * 1024ULL; // 1 GiB (far exceeds 32MB MALL/L2!)
    const uint64_t NUM_VEC4  = BUF_BYTES / 16;
    const uint32_t WG_SIZE   = 256;
    const uint32_t NUM_WGS   = 40 * 16; // 640 workgroups across 40 CUs
    const uint32_t GRID_X    = NUM_WGS * WG_SIZE;

    void  *src = jko_gpu_alloc_uma(gpu, BUF_BYTES);
    float *out = jko_gpu_alloc_uma(gpu, (size_t)GRID_X * sizeof(float));
    if (!src || !out) {
        fprintf(stderr, "[jaikooo/kfd] Failed to allocate 1 GiB UMA probe buffer\n");
        jko_gpu_shutdown(gpu);
        return 1;
    }
    // Touch pages so physical LPDDR5X backing is faulted in
    memset(src, 0x3f, BUF_BYTES);
    memset(out, 0, (size_t)GRID_X * sizeof(float));

    struct {
        void    *src;
        void    *out;
        uint64_t num_vec4;
        uint64_t grid_stride;
    } *ka_bw = jko_gpu_alloc_kernarg(gpu, 512);
    memset(ka_bw, 0, 512);
    ka_bw->src         = src;
    ka_bw->out         = out;
    ka_bw->num_vec4    = NUM_VEC4;
    ka_bw->grid_stride = GRID_X;

    // Warmup
    for (int i = 0; i < 3; i++) {
        jko_gpu_dispatch_sync(gpu, &k_bw, ka_bw, GRID_X, WG_SIZE, NULL);
    }

    uint64_t best_ns = UINT64_MAX;
    uint64_t tot_ns  = 0;
    const int ITERS  = 16;
    for (int i = 0; i < ITERS; i++) {
        uint64_t dt = 0;
        jko_gpu_dispatch_sync(gpu, &k_bw, ka_bw, GRID_X, WG_SIZE, &dt);
        if (dt < best_ns) best_ns = dt;
        tot_ns += dt;
    }

    double peak_gbs = (double)BUF_BYTES / (double)best_ns;
    double avg_gbs  = ((double)BUF_BYTES * ITERS) / (double)tot_ns;
    printf("  [3] LPDDR5X Read  : PEAK %.2f GB/s | AVG %.2f GB/s (1 GiB, global_load_b128)\n",
           peak_gbs, avg_gbs);
    printf("      Bus Efficiency: %.1f%% of 256 GB/s theoretical | %.1f%% of ~220 GB/s practical\n",
           (peak_gbs / 256.0) * 100.0, (peak_gbs / 220.0) * 100.0);
    printf("      Checksum[0]   : %.3f (non-zero proves loads not eliminated)\n", out[0]);
    printf("========================================================================\n");

    jko_gpu_free(gpu, src);
    jko_gpu_free(gpu, out);
    jko_gpu_free(gpu, ka_bw);
    jko_gpu_shutdown(gpu);
    return errors == 0 ? 0 : 1;
}
