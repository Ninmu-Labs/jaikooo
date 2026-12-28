#pragma once
// jaikooo-braid — RAM headroom policy for the Tier-1 (UMA) expert cache
// Ninmu Labs (London, UK) — MIT License
//
// Tier 1 is only a cache of the hottest experts: anything not resident streams from NVMe.
// So when RAM is short, the cache must give way instead of pushing the machine into the OOM killer.

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

#define BRAID_HEADROOM_AUTO_GIB 12U /* RAM left for the OS and apps (auto and explicit --uma-gib N) */
#define BRAID_HEADROOM_MAX_GIB   4U /* --uma-gib max: dedicated inference box */
#define BRAID_GIB_KIB(g)        ((size_t)(g) << 20)

// MemAvailable in KiB, or 0 if unknown.
static inline size_t braid_mem_avail_kib(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t kib = 0;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %zu", &kib) == 1) break;
    }
    fclose(f);
    return kib;
}

// May the cache take `chunk_kib` more and still leave `reserve_kib`? Unknown availability never blocks.
static inline bool braid_mem_can_grow(size_t avail_kib, size_t chunk_kib, size_t reserve_kib) {
    return avail_kib == 0 || reserve_kib == 0 || avail_kib >= reserve_kib + chunk_kib;
}

// Shedding starts below 2/3 of the headroom and refills to the full headroom, so it cannot flap.
static inline bool braid_mem_must_shed(size_t avail_kib, size_t headroom_kib) {
    return avail_kib != 0 && avail_kib < headroom_kib / 3U * 2U;
}
