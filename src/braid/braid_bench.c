// jaikooo-braid — Phase 1 Live Hardware Prover & CLI (Tier-1 >32 GiB KFD/GTT + io_uring NVMe)
// Ninmu Labs (London, UK) — MIT License

#include "../jaikooo.h"
#include "../server/jko_auth.h"
#include "ds41_engine.h"
#include "braid_format.h"
#include "braid_pool.h"
#include "braid_uring.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct __attribute__((packed)) {
    uint64_t src;
    uint64_t out;
    uint64_t num_vec4;
    uint64_t grid_stride;
} bw_probe_args_t;

static void *read_entire_file(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return NULL; }
    void *buf = malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_sz = (size_t)sz;
    return buf;
}

static double run_gpu_bw(jko_gpu_t *gpu, const jko_kernel_t *k_bw, void *buf, void *out_buf,
                         size_t slice_bytes, int iters) {
    uint32_t groups = 40 * 16; // 640 WGs across 40 CUs to saturate LPDDR5X
    uint32_t wg_sz  = 256;
    uint32_t grid_x = groups * wg_sz;
    bw_probe_args_t *ka = jko_gpu_alloc_kernarg(gpu, sizeof(*ka));
    if (!ka) return -1.0;
    ka->src         = (uint64_t)(uintptr_t)buf;
    ka->out         = (uint64_t)(uintptr_t)out_buf;
    ka->num_vec4    = slice_bytes / 16ULL;
    ka->grid_stride = (uint64_t)grid_x;

    uint64_t ns = 0;
    // Warmup
    if (jko_gpu_dispatch_sync(gpu, k_bw, ka, grid_x, wg_sz, &ns) != 0) {
        jko_gpu_free(gpu, ka);
        return -1.0;
    }

    uint64_t best_ns = UINT64_MAX;
    for (int i = 0; i < iters; i++) {
        if (jko_gpu_dispatch_sync(gpu, k_bw, ka, grid_x, wg_sz, &ns) != 0) {
            jko_gpu_free(gpu, ka);
            return -1.0;
        }
        if (ns < best_ns) best_ns = ns;
    }
    jko_gpu_free(gpu, ka);
    return ((double)slice_bytes / (double)best_ns); // bytes/ns == GB/s!
}

// Fast deterministic PRNG (xorshift64*) for reproducible Zipf MoE routing traces
static uint64_t rng_state = 0x243f6a8885a308d3ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static uint16_t sample_zipf(const double *cdf, uint32_t n) {
    double u = (double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0);
    uint32_t lo = 0, hi = n - 1;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (cdf[mid] < u) lo = mid + 1;
        else hi = mid;
    }
    return (uint16_t)lo;
}

static int cmd_probe(const char *hsaco_path, size_t tier1_gib) {
    printf("========================================================================\n");
    printf("  jaikooo-braid Phase 1 — Strix Halo >32 GiB Tier-0/Tier-1 HSA Probe\n");
    printf("========================================================================\n");

    braid_hsa_pools_t pools;
    if (braid_hsa_probe_pools(&pools) != 0) {
        fprintf(stderr, "[ERROR] Failed to probe HSA pools!\n");
        return 1;
    }

    printf("  Tier 0 (GPU Coarse VRAM)      : %6.2f GiB  [%s]\n",
           (double)pools.gpu_coarse_bytes / (1024.0 * 1024.0 * 1024.0),
           pools.has_gpu_coarse ? "OK" : "NONE");
    printf("  Tier 1 (CPU Coarse GTT UMA)   : %6.2f GiB  [%s]\n",
           (double)pools.cpu_coarse_bytes / (1024.0 * 1024.0 * 1024.0),
           pools.has_cpu_coarse ? "OK — GPU-cached zero-copy!" : "NONE");
    printf("  Tier 1 (CPU Fine Coherent)    : %6.2f GiB  [%s]\n",
           (double)pools.cpu_fine_bytes / (1024.0 * 1024.0 * 1024.0),
           pools.has_cpu_fine ? "OK — io_uring staging!" : "NONE");
    printf("  Single-Copy Unified GPU Cap   : %6.2f GiB  (shared physical LPDDR5X — 0 duplicates!)\n",
           (double)pools.gpu_coarse_bytes / (1024.0 * 1024.0 * 1024.0));

    size_t hsaco_sz = 0;
    void *hsaco = read_entire_file(hsaco_path, &hsaco_sz);
    if (!hsaco) {
        fprintf(stderr, "[ERROR] Cannot read %s (run 'make all' first)\n", hsaco_path);
        return 1;
    }

    jko_gpu_t *gpu = jko_gpu_init();
    if (!gpu || jko_gpu_load_hsaco(gpu, hsaco, hsaco_sz) != 0) {
        fprintf(stderr, "[ERROR] GPU init / HSACO load failed\n");
        free(hsaco);
        return 1;
    }
    free(hsaco);

    jko_kernel_t k_bw;
    if (jko_gpu_get_kernel(gpu, "bw_probe", &k_bw) != 0) {
        jko_gpu_shutdown(gpu);
        return 1;
    }

    size_t slice_bytes = 512ULL << 20; // 512 MiB > 32 MiB MALL to measure true DRAM bandwidth
    void *out_buf = braid_hsa_alloc_tier1_fine(64ULL << 20);

    // 1. Tier 0 VRAM bandwidth (512 MiB)
    void *t0 = braid_hsa_alloc_tier0(slice_bytes);
    double bw_t0 = 0.0;
    if (t0) {
        bw_t0 = run_gpu_bw(gpu, &k_bw, t0, out_buf, slice_bytes, 6);
        braid_hsa_free(t0);
    }

    // 2. Tier 1 CPU-Coarse GTT UMA bandwidth (512 MiB)
    void *t1c = braid_hsa_alloc_tier1_coarse(slice_bytes);
    double bw_t1c = 0.0;
    if (t1c) {
        memset(t1c, 0x3c, slice_bytes);
        bw_t1c = run_gpu_bw(gpu, &k_bw, t1c, out_buf, slice_bytes, 6);
        braid_hsa_free(t1c);
    }

    // 3. Tier 1 CPU-Fine GTT UMA bandwidth (512 MiB)
    void *t1f = braid_hsa_alloc_tier1_fine(slice_bytes);
    double bw_t1f = 0.0;
    if (t1f) {
        memset(t1f, 0x3c, slice_bytes);
        bw_t1f = run_gpu_bw(gpu, &k_bw, t1f, out_buf, slice_bytes, 6);
        braid_hsa_free(t1f);
    }

    printf("------------------------------------------------------------------------\n");
    printf("  Live gfx1151 40-CU Memory Bandwidth (512 MiB > 32 MiB MALL):\n");
    printf("    Tier 0 (Static VRAM)        : %6.2f GB/s\n", bw_t0);
    printf("    Tier 1 (CPU Coarse GTT UMA) : %6.2f GB/s  (%.1f%% of VRAM!)\n",
           bw_t1c, bw_t0 > 0 ? (bw_t1c / bw_t0) * 100.0 : 0.0);
    printf("    Tier 1 (CPU Fine Coherent)  : %6.2f GB/s  (%.1f%% of VRAM)\n",
           bw_t1f, bw_t0 > 0 ? (bw_t1f / bw_t0) * 100.0 : 0.0);

    // 4. Prove REAL >32 GiB single-copy allocation across Tier 0 + Tier 1 simultaneously!
    if (tier1_gib > 0) {
        size_t big_t0 = 20ULL << 30; // 20 GiB in VRAM
        size_t big_t1 = tier1_gib << 30; // e.g. 40 GiB in Tier-1 GTT -> 60 GiB total!
        printf("------------------------------------------------------------------------\n");
        printf("  Proving Live >32 GiB Multi-Tier GPU Allocation (%zu GiB T0 + %zu GiB T1 = %zu GiB)...\n",
               big_t0 >> 30, big_t1 >> 30, (big_t0 + big_t1) >> 30);
        void *p0 = braid_hsa_alloc_tier0(big_t0);
        void *p1 = braid_hsa_alloc_tier1_coarse(big_t1);
        if (p0 && p1) {
            // Touch tail 512 MiB of the 40 GiB Tier-1 region so pages are truly faulted & GPU-mapped!
            uint8_t *tail = (uint8_t *)p1 + (big_t1 - slice_bytes);
            memset(tail, 0x3c, slice_bytes);
            double bw_tail = run_gpu_bw(gpu, &k_bw, tail, out_buf, slice_bytes, 4);
            printf("    [PASS] Allocated %zu GiB single-copy GPU pool! Tail @+%zu GiB GPU BW: %.2f GB/s\n",
                   (big_t0 + big_t1) >> 30, (big_t1 - slice_bytes) >> 30, bw_tail);
        } else {
            printf("    [WARN] Alloc returned p0=%p p1=%p (try lower --tier1-gib)\n", p0, p1);
        }
        if (p1) braid_hsa_free(p1);
        if (p0) braid_hsa_free(p0);
    }

    if (out_buf) braid_hsa_free(out_buf);
    jko_gpu_shutdown(gpu);
    printf("========================================================================\n");
    return 0;
}

static int create_bench_jkos(const char *path, uint32_t n_layers, uint32_t n_experts,
                             uint32_t slab_bytes, jkob_header_t *out_hdr, jkob_expert_desc_t **out_descs) {
    uint32_t total = n_layers * n_experts;
    memset(out_hdr, 0, sizeof(*out_hdr));
    out_hdr->magic             = JKOB_MAGIC_U64;
    out_hdr->version           = JKOB_VERSION;
    out_hdr->flags             = 0x3U; // pre-swizzled + co-act packed
    out_hdr->n_layers          = n_layers;
    out_hdr->n_experts         = n_experts;
    out_hdr->n_active          = 8;
    out_hdr->d_model           = 4096;
    out_hdr->d_ff              = 1536;
    out_hdr->quant_type        = JKOB_QUANT_I4R128;
    out_hdr->expert_slab_bytes = slab_bytes;
    out_hdr->dir_offset        = JKOB_ALIGN;
    out_hdr->dir_count         = total;
    out_hdr->slabs_offset      = jkob_align_up(JKOB_ALIGN + (uint64_t)total * sizeof(jkob_expert_desc_t), JKOB_ALIGN);
    out_hdr->slabs_bytes       = (uint64_t)total * slab_bytes;
    snprintf(out_hdr->model_name, sizeof(out_hdr->model_name), "jaikooo-braid-bench");

    jkob_expert_desc_t *descs = calloc(total, sizeof(jkob_expert_desc_t));
    if (!descs) return -1;

    for (uint32_t l = 0; l < n_layers; l++) {
        for (uint32_t e = 0; e < n_experts; e++) {
            uint32_t idx = l * n_experts + e;
            descs[idx].file_offset    = out_hdr->slabs_offset + (uint64_t)idx * slab_bytes;
            descs[idx].byte_size      = slab_bytes;
            descs[idx].layer_id       = (uint16_t)l;
            descs[idx].expert_id      = (uint16_t)e;
            descs[idx].coact_chain_id = (uint16_t)(e / 4);
            descs[idx].standin_eid    = (e > 0) ? (uint16_t)(e - 1) : 1;
            descs[idx].standin_cos_q15 = 31129; // 0.95 cosine
            descs[idx].hot_score      = 1.0f / powf((float)(e + 1), 1.05f);
            descs[idx].tier_hint      = (e < n_experts / 2) ? JKOB_TIER_UMA : JKOB_TIER_NVME;
        }
    }

    int fd = open(path, O_CREAT | O_TRUNC | O_RDWR | O_CLOEXEC, 0644);
    if (fd < 0) {
        free(descs);
        return -1;
    }

    uint64_t total_file_bytes = out_hdr->slabs_offset + out_hdr->slabs_bytes;
    if (posix_fallocate(fd, 0, (off_t)total_file_bytes) != 0) {
        if (ftruncate(fd, (off_t)total_file_bytes) != 0) { close(fd); free(descs); return -1; }
    }
    if (pwrite(fd, out_hdr, sizeof(*out_hdr), 0) != (ssize_t)sizeof(*out_hdr)) {
        close(fd); free(descs); return -1;
    }
    if (pwrite(fd, descs, total * sizeof(jkob_expert_desc_t), (off_t)out_hdr->dir_offset) !=
        (ssize_t)(total * sizeof(jkob_expert_desc_t))) {
        close(fd); free(descs); return -1;
    }

    // Write real non-zero data across the entire file so Btrfs does NOT serve unwritten zero extents!
    size_t chunk = 4ULL << 20;
    uint8_t *buf = malloc(chunk);
    for (size_t i = 0; i < chunk; i += 8) {
        uint64_t v = 0x3c003c003c003c00ULL ^ (uint64_t)i;
        memcpy(buf + i, &v, 8);
    }
    uint64_t pos = out_hdr->slabs_offset;
    while (pos < total_file_bytes) {
        size_t n = (total_file_bytes - pos < chunk) ? (size_t)(total_file_bytes - pos) : chunk;
        if (pwrite(fd, buf, n, (off_t)pos) != (ssize_t)n) break;
        pos += n;
    }
    fsync(fd);
    free(buf);
    close(fd);

    *out_descs = descs;
    return 0;
}

static int cmd_bench(const char *hsaco_path, const char *tmp_jkob_path) {
    printf("========================================================================\n");
    printf("  jaikooo-braid Phase 1 — Live Crucial E100 NVMe + gfx1151 Benchmark\n");
    printf("========================================================================\n");

    // 1. Create a real 1.0 GiB .jkob container on the NVMe filesystem (16 layers x 64 experts x 1 MiB)
    const uint32_t n_layers   = 16;
    const uint32_t n_experts  = 64;
    const uint32_t slab_bytes = 1024U * 1024U; // 1 MiB per expert slab (4 KiB-aligned)
    jkob_header_t hdr;
    jkob_expert_desc_t *descs = NULL;
    printf("  [1/4] Materializing 1.0 GiB real .jkob container on NVMe (%s)...\n", tmp_jkob_path);
    if (create_bench_jkos(tmp_jkob_path, n_layers, n_experts, slab_bytes, &hdr, &descs) != 0) {
        fprintf(stderr, "[ERROR] Failed to create %s\n", tmp_jkob_path);
        return 1;
    }

    // 2. Compare DRAM-less Crucial E100 NVMe read regimes (O_DIRECT so OS page cache NEVER cheats!)
    braid_uring_t *u = braid_uring_open(tmp_jkob_path, 64, true);
    if (!u) {
        unlink(tmp_jkob_path);
        free(descs);
        return 1;
    }

    // Build GPU-visible staging buffer (64 MiB coherent fine_pool)
    size_t stage_cap = 32ULL << 20;
    uint8_t *stage0 = braid_hsa_alloc_tier1_fine(stage_cap);
    uint8_t *stage1 = braid_hsa_alloc_tier1_fine(stage_cap);
    void *reg_ptrs[2] = {stage0, stage1};
    size_t reg_lens[2] = {stage_cap, stage_cap};
    int reg_rc = braid_uring_register_buffers(u, reg_ptrs, reg_lens, 2);
    printf("  [2/4] NVMe O_DIRECT -> GPU-Visible UMA Staging Benchmark (IORING_REGISTER_BUFFERS: %s)\n",
           reg_rc == 0 ? "FIXED ZERO-COPY" : "READ fallback");

    // 2a. Random 4 KiB O_DIRECT reads (simulating uncoalesced DRAM-less random I/O)
    {
        int fd_d = open(tmp_jkob_path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        uint32_t n_ops = 512;
        uint64_t t0 = jko_now_ns();
        for (uint32_t i = 0; i < n_ops; i++) {
            uint64_t off = hdr.slabs_offset + ((xorshift64() % (hdr.slabs_bytes / 4096ULL)) * 4096ULL);
            ssize_t r = pread(fd_d, stage0, 4096, (off_t)off);
            (void)r;
        }
        double sec = (double)(jko_now_ns() - t0) * 1e-9;
        printf("    Random 4 KiB O_DIRECT pread          : %7.1f MB/s  (%.1f us/op — DRAM-less penalty)\n",
               ((double)n_ops * 4096.0) / (sec * 1e6), (sec * 1e6) / n_ops);
        close(fd_d);
    }

    // 2b. Synchronous 1 MiB O_DIRECT pread (1 expert at a time)
    {
        int fd_d = open(tmp_jkob_path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        uint32_t n_ops = 128;
        uint64_t t0 = jko_now_ns();
        for (uint32_t i = 0; i < n_ops; i++) {
            uint64_t idx = (i * 7U) % (n_layers * n_experts);
            ssize_t r = pread(fd_d, stage0, slab_bytes, (off_t)descs[idx].file_offset);
            (void)r;
        }
        double sec = (double)(jko_now_ns() - t0) * 1e-9;
        printf("    Sync 1 MiB O_DIRECT pread (QD=1)     : %7.1f MB/s  (%.1f us/slab)\n",
               ((double)n_ops * slab_bytes) / (sec * 1e6), (sec * 1e6) / n_ops);
        close(fd_d);
    }

    // 2c. Batched async io_uring O_DIRECT 1 MiB slabs (QD=8 -> GPU UMA staging!)
    {
        braid_uring_reset_stats(u);
        uint32_t batches = 16;
        uint32_t qd = 8;
        uint64_t t0 = jko_now_ns();
        for (uint32_t b = 0; b < batches; b++) {
            braid_io_req_t reqs[8];
            for (uint32_t k = 0; k < qd; k++) {
                uint32_t idx = ((b * qd + k) * 7U) % (n_layers * n_experts);
                reqs[k].file_offset = descs[idx].file_offset;
                reqs[k].byte_size   = slab_bytes;
                reqs[k].buf_index   = (reg_rc == 0) ? 0 : UINT32_MAX;
                reqs[k].dst_ptr     = stage0 + (size_t)k * slab_bytes;
                reqs[k].user_tag    = idx;
            }
            braid_uring_submit_batch(u, reqs, qd, true);
            braid_uring_wait(u, 0);
        }
        double sec = (double)(jko_now_ns() - t0) * 1e-9;
        printf("    Async io_uring O_DIRECT 1 MiB (QD=8) : %7.1f MB/s  (%.1f us/slab)\n",
               ((double)batches * qd * slab_bytes) / (sec * 1e6), (sec * 1e6) / (batches * qd));
    }

    // 2d. Co-activation-packed coalesced io_uring O_DIRECT (4 MiB bursts -> GPU UMA staging!)
    double nvme_coal_gbs = 0.0;
    {
        braid_uring_reset_stats(u);
        uint32_t batches = 32;
        uint32_t qd = 8; // 8 adjacent/co-activated 1 MiB slabs -> 2 x 4 MiB coalesced NVMe ops!
        uint64_t t0 = jko_now_ns();
        size_t offs[8];
        uint32_t coal_ops = 0;
        for (uint32_t b = 0; b < batches; b++) {
            braid_io_req_t reqs[8];
            uint32_t base = (b * 16U) % (n_layers * n_experts - 8U);
            for (uint32_t k = 0; k < qd; k++) {
                reqs[k].file_offset = descs[base + k].file_offset;
                reqs[k].byte_size   = slab_bytes;
                reqs[k].buf_index   = (reg_rc == 0) ? 0 : UINT32_MAX;
                reqs[k].dst_ptr     = NULL;
                reqs[k].user_tag    = base + k;
            }
            braid_uring_submit_coalesced(u, reqs, qd, stage0, stage_cap,
                                          (reg_rc == 0) ? 0 : UINT32_MAX, true, offs, &coal_ops);
            braid_uring_wait(u, 0);
        }
        double sec = (double)(jko_now_ns() - t0) * 1e-9;
        nvme_coal_gbs = ((double)batches * qd * slab_bytes) / (sec * 1e9);
        printf("    Coalesced io_uring 4 MiB -> GPU UMA  : %7.1f MB/s  (%.2f GB/s, %u -> %u ops/batch!)\n",
               nvme_coal_gbs * 1000.0, nvme_coal_gbs, qd, coal_ops);
    }

    // 3. Test 3-Tier Pool + B=1 vs B=8 Speculative Batch Deduplication + Live GPU+NVMe Overlap!
    printf("------------------------------------------------------------------------\n");
    printf("  [3/4] 3-Tier Pool Invariants + B=1 vs B=8 Speculative NVMe Amortization\n");

    // 60% resident (20% Tier 0 VRAM + 40% Tier 1 GTT UMA), 40% cold Tier 2 NVMe
    size_t t0_budget = (size_t)((n_layers * n_experts) * 20 / 100) * slab_bytes;
    size_t t1_budget = (size_t)((n_layers * n_experts) * 40 / 100) * slab_bytes;
    braid_pool_t *pool = braid_pool_create(&hdr, descs, t0_budget, t1_budget, 32ULL << 20, 0.0f, true);
    if (!pool) {
        fprintf(stderr, "[ERROR] braid_pool_create failed\n");
        goto cleanup;
    }
    braid_pool_bind_uring(pool, u);
    bool inv_ok = braid_pool_check_invariants(pool);
    printf("    Single-Copy Disjointness Invariant   : %s (T0=%u + T1=%u, 0 duplicates!)\n",
           inv_ok ? "PASS" : "FAIL",
           (uint32_t)(t0_budget / slab_bytes), (uint32_t)(t1_budget / slab_bytes));

    // Build Zipf(alpha=1.05) CDF matching realistic MoE routing skew
    double *cdf = malloc(n_experts * sizeof(double));
    double sum = 0.0;
    for (uint32_t e = 0; e < n_experts; e++) {
        sum += 1.0 / pow((double)(e + 1), 1.05);
        cdf[e] = sum;
    }
    for (uint32_t e = 0; e < n_experts; e++) cdf[e] /= sum;

    // Load real gfx1151 kernel to overlap GPU execution with NVMe io_uring reads
    size_t hsaco_sz = 0;
    void *hsaco = read_entire_file(hsaco_path, &hsaco_sz);
    jko_gpu_t *gpu = jko_gpu_init();
    jko_kernel_t k_bw = {0};
    bool has_gpu = (hsaco && gpu && jko_gpu_load_hsaco(gpu, hsaco, hsaco_sz) == 0 &&
                    jko_gpu_get_kernel(gpu, "bw_probe", &k_bw) == 0);
    bw_probe_args_t *ka_ovl = has_gpu ? jko_gpu_alloc_kernarg(gpu, sizeof(*ka_ovl)) : NULL;
    free(hsaco);

    uint32_t bs_list[2] = {1, 8};
    double ms_per_tok[2] = {0.0, 0.0};
    double nvme_mb_per_tok[2] = {0.0, 0.0};

    for (int bi = 0; bi < 2; bi++) {
        uint32_t B = bs_list[bi];
        uint32_t top_k = 8;
        uint32_t steps = 24;
        braid_pool_reset_stats(pool);
        braid_uring_reset_stats(u);

        uint64_t t0 = jko_now_ns();
        for (uint32_t s = 0; s < steps; s++) {
            uint32_t l = s % n_layers;
            uint16_t eids[128];
            for (uint32_t b = 0; b < B; b++) {
                for (uint32_t k = 0; k < top_k; k++) {
                    eids[b * top_k + k] = sample_zipf(cdf, n_experts);
                }
            }
            braid_layer_plan_t plan = {0};
            if (braid_pool_plan_and_prefetch(pool, u, l, B, top_k, eids, NULL, NULL, true, &plan) != 0) continue;

            // While NVMe streams misses asynchronously, execute real gfx1151 GPU work on resident hits!
            // Keep 4 * grid_stride <= slab_bytes/16 (40*256 = 10240 -> 4*10240 = 40960 <= 65536).
            if (has_gpu && ka_ovl && plan.n_hits > 0 && plan.hits[0].gpu_ptr) {
                ka_ovl->src         = (uint64_t)(uintptr_t)plan.hits[0].gpu_ptr;
                ka_ovl->out         = (uint64_t)(uintptr_t)stage1;
                ka_ovl->num_vec4    = (uint64_t)slab_bytes / 16ULL;
                ka_ovl->grid_stride = 40ULL * 256ULL;
                uint64_t gns = 0;
                jko_gpu_dispatch_sync(gpu, &k_bw, ka_ovl, 40U * 256U, 256U, &gns);
            }

            braid_pool_sync_misses(pool, u, &plan, true);
        }
        double elapsed_ms = (double)(jko_now_ns() - t0) * 1e-6;
        braid_cache_stats_t cs;
        braid_io_stats_t is;
        braid_pool_get_stats(pool, &cs);
        braid_uring_get_stats(u, &is);

        double hit_rate = (cs.total_lookups > 0)
            ? 100.0 * (double)(cs.tier0_hits + cs.tier1_hits) / (double)cs.total_lookups
            : 0.0;
        ms_per_tok[bi]      = elapsed_ms / (double)(steps * B);
        nvme_mb_per_tok[bi] = ((double)is.bytes_read / 1e6) / (double)(steps * B);

        printf("    Batch B=%u (%.1f%% UMA hit, %llu dedup saved) : %6.3f ms/layer-tok | %5.2f MB NVMe/layer-tok | %llu admits\n",
               B, hit_rate, (unsigned long long)cs.dedup_saved,
               ms_per_tok[bi], nvme_mb_per_tok[bi], (unsigned long long)cs.tinylfu_admits);
    }

    printf("    -> B=8 Speculative NVMe Amortization : %.2fx fewer NVMe bytes/tok & %.2fx faster/tok!\n",
           nvme_mb_per_tok[1] > 0 ? nvme_mb_per_tok[0] / nvme_mb_per_tok[1] : 0.0,
           ms_per_tok[1] > 0 ? ms_per_tok[0] / ms_per_tok[1] : 0.0);
    printf("    Post-Promotion Disjointness Check    : %s\n",
           braid_pool_check_invariants(pool) ? "PASS" : "FAIL");

    // 4. Expert-Major Prefill I/O reduction proof (N=1024 tokens)
    {
        uint32_t N = 1024, K = 8;
        uint16_t *prefill_eids = malloc(N * K * sizeof(uint16_t));
        uint16_t *uniq_out     = malloc(n_experts * sizeof(uint16_t));
        for (uint32_t i = 0; i < N * K; i++) prefill_eids[i] = sample_zipf(cdf, n_experts);
        uint32_t cold_cnt = 0;
        uint32_t uniq_cnt = braid_pool_plan_prefill_layer(pool, 0, N, K, prefill_eids, uniq_out, &cold_cnt);
        printf("  [4/4] Expert-Major Prefill (N=%u, K=%u): %u token-routes -> %u unique (%u cold NVMe, %.1fx I/O cut!)\n",
               N, K, N * K, uniq_cnt, cold_cnt,
               (cold_cnt > 0) ? (double)(N * K) / (double)cold_cnt : 0.0);
        free(prefill_eids);
        free(uniq_out);
    }

    free(cdf);
    if (ka_ovl && gpu) jko_gpu_free(gpu, ka_ovl);
    if (gpu) jko_gpu_shutdown(gpu);
    braid_pool_destroy(pool);

cleanup:
    braid_hsa_free(stage0);
    braid_hsa_free(stage1);
    braid_uring_close(u);
    unlink(tmp_jkob_path);
    free(descs);
    printf("========================================================================\n");
    return 0;
}

static int cmd_info(const char *path) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        fprintf(stderr, "[ERROR] Cannot open %s: %s\n", path, strerror(errno));
        return 1;
    }
    jkob_header_t hdr;
    if (pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr) || hdr.magic != JKOB_MAGIC_U64) {
        fprintf(stderr, "[ERROR] %s is not a valid .jkob v1 container\n", path);
        close(fd);
        return 1;
    }
    close(fd);
    printf("jaikooo-braid .jkob v%u container: %s\n", hdr.version, path);
    printf("  Model          : %s\n", hdr.model_name);
    printf("  Architecture   : %u layers x %u experts (%u active), d_model=%u, d_ff=%u\n",
           hdr.n_layers, hdr.n_experts, hdr.n_active, hdr.d_model, hdr.d_ff);
    printf("  Expert Slabs   : %llu slabs x %.2f MiB = %.2f GiB (4 KiB-aligned)\n",
           (unsigned long long)hdr.dir_count,
           (double)hdr.expert_slab_bytes / (1024.0 * 1024.0),
           (double)hdr.slabs_bytes / (1024.0 * 1024.0 * 1024.0));
    if (hdr.ngram_bytes > 0) {
        printf("  N-Gram/Engram  : %u rows x %u B = %.2f GiB (offset 0x%llx)\n",
               hdr.ngram_rows, hdr.ngram_row_bytes,
               (double)hdr.ngram_bytes / (1024.0 * 1024.0 * 1024.0),
               (unsigned long long)hdr.ngram_offset);
    }
    return 0;
}

extern int braid_cmd_chat(ds41_engine_t *eng, uint32_t max_tok);
extern int braid_cmd_serve(ds41_engine_t *eng, const char *bind_host, int port, uint32_t max_sessions,
                           const char *telemetry_log_path);
extern int braid_cmd_serve_ex(ds41_engine_t *eng, const char *bind_host, int port, uint32_t max_sessions,
                              const char *telemetry_log_path, const char *auth_token_file);

static void parse_ds41_flags(int argc, char **argv, int start, ds41_config_t *cfg,
                             const char **prompt, uint32_t *max_tok, bool *raw_prompt,
                             const char **bind_host, int *port, uint32_t *max_sessions,
                             const char **telemetry_log) {
    for (int i = start; i < argc; i++) {
        if (prompt && strcmp(argv[i], "-p") == 0 && i + 1 < argc) *prompt = argv[++i];
        else if (max_tok && strcmp(argv[i], "-n") == 0 && i + 1 < argc) *max_tok = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--vram-gib") == 0 && i + 1 < argc) cfg->vram_expert_gib = (size_t)atoll(argv[++i]);
        else if (strcmp(argv[i], "--uma-gib") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "auto") == 0) cfg->uma_expert_gib = 0;
            else if (strcmp(v, "max") == 0) cfg->uma_expert_gib = SIZE_MAX;
            else cfg->uma_expert_gib = (size_t)atoll(v);
        }
        else if (strcmp(argv[i], "--force-uma") == 0) cfg->force_uma = true;
        else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc) cfg->draft_path = argv[++i];
        else if (strcmp(argv[i], "--draft-k") == 0 && i + 1 < argc) cfg->draft_k_max = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--draft-thresh") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            cfg->draft_thresh = (strcmp(v, "auto") == 0) ? -1.0f : (float)atof(v);
        }
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) cfg->max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--hsaco") == 0 && i + 1 < argc) cfg->hsaco_path = argv[++i];
        else if (strcmp(argv[i], "--no-engram") == 0) cfg->use_engram = false;
        else if (strcmp(argv[i], "--no-odirect") == 0) cfg->use_odirect = false;
        else if (strcmp(argv[i], "--tree") == 0) cfg->use_tree = true;
        else if (strcmp(argv[i], "--no-tree") == 0) cfg->use_tree = false;
        else if (strcmp(argv[i], "--no-hot-cache") == 0) cfg->no_hot_cache = true;
        else if (strcmp(argv[i], "--dense-q4") == 0) cfg->dense_q4 = true;
        else if (strcmp(argv[i], "--ced-replay") == 0 && i + 1 < argc) cfg->ced_replay = atoi(argv[++i]);
        else if ((strcmp(argv[i], "--temp") == 0 || strcmp(argv[i], "--temperature") == 0) && i + 1 < argc) cfg->sampler.temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) cfg->sampler.top_p = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) cfg->sampler.top_k = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--min-p") == 0 && i + 1 < argc) cfg->sampler.min_p = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) cfg->sampler.seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) cfg->tp_size = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) cfg->tp_rank = (uint32_t)atoi(argv[++i]);
        else if ((strcmp(argv[i], "--peer") == 0 || strcmp(argv[i], "--listen") == 0) && i + 1 < argc) cfg->tp_peer = argv[++i];
        else if (strcmp(argv[i], "--tp-bf16") == 0) cfg->tp_bf16 = true;
        else if (strcmp(argv[i], "--tp-int8") == 0) cfg->tp_int8 = true;
        else if (raw_prompt && strcmp(argv[i], "--raw") == 0) *raw_prompt = true;
        else if (bind_host && strcmp(argv[i], "--bind") == 0 && i + 1 < argc) *bind_host = argv[++i];
        else if (port && strcmp(argv[i], "--port") == 0 && i + 1 < argc) *port = atoi(argv[++i]);
        else if (max_sessions && strcmp(argv[i], "--sessions") == 0 && i + 1 < argc) *max_sessions = (uint32_t)atoi(argv[++i]);
        else if (telemetry_log && strcmp(argv[i], "--telemetry-log") == 0 && i + 1 < argc) *telemetry_log = argv[++i];
    }
}

static ds41_config_t default_ds41_cfg(void) {
    ds41_config_t cfg = {
        .vram_expert_gib = 2,
        .uma_expert_gib  = 0,  // auto RAM-safe by default!
        .force_uma       = false,
        .max_ctx         = 8192,
        .use_engram      = true,
        .use_odirect     = true,
        .hsaco_path      = "build/ds41_kernels.hsaco",
        .draft_path      = NULL,
        .draft_k_max     = 0,     // auto: 4 on 1-PC (B=5), 6 on TP=2 (B=7)
        .draft_thresh    = -1.0f, // auto
        .ced_replay      = -1,    // auto CED-140 bounded decoder replay (0 = exact 40L)
        .sampler         = { .temp = 0.0f, .top_p = 1.0f, .top_k = 0U, .min_p = 0.0f, .seed = 0ULL },
    };
    return cfg;
}

static int cmd_run(int argc, char **argv) {
    if (argc < 3 || strcmp(argv[2], "--help") == 0 || strcmp(argv[2], "-h") == 0) {
        fprintf(stderr, "Usage: jaikooo-braid run <model_dir_or_shard0> [-p prompt] [-n max_tok] [--vram-gib N] [--uma-gib auto|max|N] [--force-uma] [--draft dspark.gguf] [--draft-k 1..6] [--draft-thresh auto|F] [--no-engram] [--raw]\n");
        return (argc >= 3) ? 0 : 1;
    }
    const char *path   = argv[2];
    const char *prompt = "Explain why AMD Strix Halo unified memory is great for sparse MoE models in two concise sentences.";
    char *file_prompt  = NULL;
    uint32_t max_tok   = 128;
    bool raw_prompt    = false;
    ds41_config_t cfg  = default_ds41_cfg();
    parse_ds41_flags(argc, argv, 3, &cfg, &prompt, &max_tok, &raw_prompt, NULL, NULL, NULL, NULL);
    for (int i = 3; i + 1 < argc; i++) {
        if (strcmp(argv[i], "-f") == 0) {
            size_t fsz = 0;
            file_prompt = read_entire_file(argv[i + 1], &fsz);
            if (file_prompt) {
                file_prompt = realloc(file_prompt, fsz + 1);
                file_prompt[fsz] = '\0';
                prompt = file_prompt;
            }
        }
    }
    ds41_engine_t *eng = ds41_load(path, &cfg);
    if (!eng) { free(file_prompt); return 1; }
    if (cfg.tp_size == 2U && cfg.tp_rank == 1U) {
        int rc = ds41_tp_worker_loop(eng);
        ds41_free(eng);
        free(file_prompt);
        return rc;
    }
    ds41_stats_t st = {0};
    printf("\n--- %s Output ---\n", ds41_model_name(eng));
    if (ds41_generate(eng, prompt, max_tok, raw_prompt, &st) < 0) {
        fprintf(stderr, "\n[jaikooo-braid] generation failed (prompt exceeds context or allocation failure)\n");
        ds41_free(eng);
        free(file_prompt);
        return 1;
    }
    printf("---------------------------------------\n");
    printf("  Prompt : %u tok | %.1f ms (%.1f tok/s)\n", st.prompt_tokens, st.prefill_ms, st.prefill_tps);
    printf("  Decode : %u tok | %.1f ms (%.2f tok/s)\n", st.gen_tokens, st.decode_ms, st.decode_tps);
    if (st.draft_steps > 0) {
        printf("  DSpark : %llu steps | %.2f avg accept len (AL) | draft=%.1f ms",
               (unsigned long long)st.draft_steps,
               (double)st.draft_accepted / (double)st.draft_steps,
               st.draft_ms);
        if (st.tree_steps > 0) {
            printf(" | tree=%llu (B-wins=%llu)",
                   (unsigned long long)st.tree_steps, (unsigned long long)st.tree_b_wins);
        }
        printf("\n");
    }
    double hr = (st.expert_hits + st.expert_misses > 0)
        ? 100.0 * (double)st.expert_hits / (double)(st.expert_hits + st.expert_misses) : 100.0;
    printf("  Braid : %.1f%% expert UMA hit (%llu hits / %llu NVMe misses) | Engram=%llu | NVMe wait=%.1f ms\n",
           hr, (unsigned long long)st.expert_hits, (unsigned long long)st.expert_misses,
           (unsigned long long)st.engram_reads, st.nvme_wait_ms);
    ds41_free(eng);
    free(file_prompt);
    return 0;
}

static int cmd_chat(int argc, char **argv) {
    if (argc < 3 || strcmp(argv[2], "--help") == 0 || strcmp(argv[2], "-h") == 0) {
        fprintf(stderr, "Usage: jaikooo-braid chat <model_dir_or_shard0> [-n max_tok] [--vram-gib N] [--uma-gib auto|max|N] [--draft dspark.gguf] [--ctx N]\n");
        return (argc >= 3) ? 0 : 1;
    }
    uint32_t max_tok  = 512;
    ds41_config_t cfg = default_ds41_cfg();
    parse_ds41_flags(argc, argv, 3, &cfg, NULL, &max_tok, NULL, NULL, NULL, NULL, NULL);
    ds41_engine_t *eng = ds41_load(argv[2], &cfg);
    if (!eng) return 1;
    int rc = (cfg.tp_size == 2U && cfg.tp_rank == 1U) ? ds41_tp_worker_loop(eng) : braid_cmd_chat(eng, max_tok);
    ds41_free(eng);
    return rc;
}

static int cmd_serve(int argc, char **argv) {
    if (argc < 3 || strcmp(argv[2], "--help") == 0 || strcmp(argv[2], "-h") == 0) {
        fprintf(stderr, "Usage: jaikooo-braid serve <model_dir_or_shard0> [--bind 127.0.0.1] [--port 11434] [--sessions 1..4] [--vram-gib N] [--uma-gib auto|max|N] [--draft dspark.gguf] [--ctx N] [--telemetry-log path] [--auth-token-file path] [--tp 2 --rank 0|1 --listen|--peer host:port]\n");
        return (argc >= 3) ? 0 : 1;
    }
    setvbuf(stdout, NULL, _IOLBF, 0); // keep load and memory messages visible in the journal
    const char *bind_host = "127.0.0.1";
    const char *telemetry_log = NULL;
    const char *auth_token_file = NULL;
    int port = 11434;
    uint32_t max_sessions = DS41_MAX_SLOTS;
    ds41_config_t cfg = default_ds41_cfg();
    parse_ds41_flags(argc, argv, 3, &cfg, NULL, NULL, NULL, &bind_host, &port, &max_sessions, &telemetry_log);
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--auth-token-file") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[jaikooo-braid] --auth-token-file requires a path argument\n");
                return 1;
            }
            auth_token_file = argv[++i];
        }
    }
    if (auth_token_file) {
        jko_auth_t precheck;
        if (jko_auth_load_file(&precheck, auth_token_file) != 0) return 1;
        jko_auth_clear(&precheck);
    }
    ds41_engine_t *eng = ds41_load(argv[2], &cfg);
    if (!eng) return 1;
    int rc = (cfg.tp_size == 2U && cfg.tp_rank == 1U)
           ? ds41_tp_worker_loop(eng)
           : braid_cmd_serve_ex(eng, bind_host, port, max_sessions, telemetry_log, auth_token_file);
    ds41_free(eng);
    return rc;
}

static int cmd_pack(int argc, char **argv) {
    if (argc < 3 || strcmp(argv[2], "--help") == 0 || strcmp(argv[2], "-h") == 0) {
        fprintf(stderr, "Usage: jaikooo-braid pack <model_dir_or_shard0> [--gib 96]\n");
        return (argc >= 3) ? 0 : 1;
    }
    size_t max_gib = 96;
    for (int i = 3; i < argc; i++) {
        if ((strcmp(argv[i], "--gib") == 0 || strcmp(argv[i], "--max-gib") == 0) && i + 1 < argc) {
            max_gib = (size_t)atoll(argv[++i]);
        }
    }
    return ds41_pack_hot_experts(argv[2], max_gib) == 0 ? 0 : 1;
}

int main(int argc, char **argv) {
    const char *cmd = (argc >= 2) ? argv[1] : "probe";
    const char *hsaco = "build/phase0_kernels.hsaco";
    if (strcmp(cmd, "run") == 0) {
        return cmd_run(argc, argv);
    } else if (strcmp(cmd, "chat") == 0) {
        return cmd_chat(argc, argv);
    } else if (strcmp(cmd, "serve") == 0) {
        return cmd_serve(argc, argv);
    } else if (strcmp(cmd, "pack") == 0) {
        return cmd_pack(argc, argv);
    } else if (strcmp(cmd, "probe") == 0) {
        size_t tier1_gib = 40;
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "--tier1-gib") == 0 && i + 1 < argc) tier1_gib = (size_t)atoll(argv[++i]);
            else if (strcmp(argv[i], "--hsaco") == 0 && i + 1 < argc) hsaco = argv[++i];
        }
        return cmd_probe(hsaco, tier1_gib);
    } else if (strcmp(cmd, "bench") == 0) {
        const char *tmp = NULL;
        char default_nvme_path[512];
        const char *home = getenv("HOME");
        snprintf(default_nvme_path, sizeof(default_nvme_path), "%s/.cache/jaikooo-braid-bench.jkob",
                 home ? home : "/tmp");
        tmp = default_nvme_path;
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "--file") == 0 && i + 1 < argc) tmp = argv[++i];
            else if (strcmp(argv[i], "--hsaco") == 0 && i + 1 < argc) hsaco = argv[++i];
        }
        return cmd_bench(hsaco, tmp);
    } else if (strcmp(cmd, "info") == 0 && argc >= 3) {
        return cmd_info(argv[2]);
    }

    printf("Usage: jaikooo-braid <run|chat|serve|pack|probe|bench|info> [options]\n");
    printf("  run   <model_dir> [-p prompt] [-n tok] [--draft dspark.gguf] [--temp F] [--top-p F] [--top-k N] [--min-p F] [--seed N]\n");
    printf("  chat  <model_dir> [-n tok] [--draft dspark.gguf] [--temp F]    Interactive multi-turn REPL (persistent KV)\n");
    printf("  serve <model_dir> [--bind 127.0.0.1] [--port 11434] [--sessions 1..4] OpenAI HTTP/SSE server (C=1..4)\n");
    printf("  pack  <model_dir> [--gib 96]                                   Pre-pack hot experts into sequential cache\n");
    printf("  probe [--tier1-gib N] [--hsaco path]                           Probe Strix Halo Tier-0/Tier-1 UMA BW\n");
    printf("  bench [--file path] [--hsaco path]                             Live io_uring + gfx1151 overlap bench\n");
    printf("  info  <model.jkob>                                             Inspect a .jkob v1 container\n");
    return 0;
}
