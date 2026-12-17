#include "jaikooo.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/sysinfo.h>
#include <unistd.h>

static bool path_exists(const char *p) {
    struct stat st;
    return stat(p, &st) == 0;
}

static bool read_u64_file(const char *path, uint64_t *out) {
    FILE *f = fopen(path, "r");
    if (!f) return false;
    unsigned long long v = 0;
    bool ok = (fscanf(f, "%llu", &v) == 1);
    fclose(f);
    if (ok) *out = (uint64_t)v;
    return ok;
}

static bool read_int_file(const char *path, int *out) {
    FILE *f = fopen(path, "r");
    if (!f) return false;
    int v = 0;
    bool ok = (fscanf(f, "%d", &v) == 1);
    fclose(f);
    if (ok) *out = v;
    return ok;
}

int jko_sys_probe(jko_sysinfo_t *info) {
    memset(info, 0, sizeof(*info));
    info->cwsr_enable = -1;

    info->has_kfd         = path_exists("/dev/kfd");
    info->has_render_node = path_exists("/dev/dri/renderD128");
    info->has_xdna_npu    = path_exists("/dev/accel/accel0");
    info->cpu_cores       = (uint32_t)sysconf(_SC_NPROCESSORS_ONLN);

    struct sysinfo si;
    if (sysinfo(&si) == 0) {
        info->total_ram_bytes = (uint64_t)si.totalram * (uint64_t)si.mem_unit;
    }

    // VRAM carve-out
    for (int i = 0; i < 4; i++) {
        char p[128];
        snprintf(p, sizeof(p), "/sys/class/drm/card%d/device/mem_info_vram_total", i);
        if (read_u64_file(p, &info->vram_carveout_bytes)) break;
    }

    read_u64_file("/sys/module/ttm/parameters/pages_limit", &info->ttm_pages_limit);
    read_int_file("/sys/module/amdgpu/parameters/cwsr_enable", &info->cwsr_enable);

    struct rlimit rl;
    if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
        info->memlock_unlimited = (rl.rlim_cur == RLIM_INFINITY);
    }

    // Scan /sys/class/kfd/kfd/topology/nodes/*
    DIR *d = opendir("/sys/class/kfd/kfd/topology/nodes");
    if (d) {
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (ent->d_name[0] == '.') continue;
            char prop_path[512];
            snprintf(prop_path, sizeof(prop_path), "/sys/class/kfd/kfd/topology/nodes/%s/properties", ent->d_name);
            FILE *f = fopen(prop_path, "r");
            if (!f) continue;

            uint32_t simd = 0, gfx = 0, wave = 0, lds = 0, clk = 0, spc = 2;
            char key[128];
            unsigned long long val = 0;
            while (fscanf(f, "%127s %llu", key, &val) == 2) {
                if (strcmp(key, "simd_count") == 0) simd = (uint32_t)val;
                else if (strcmp(key, "gfx_target_version") == 0) gfx = (uint32_t)val;
                else if (strcmp(key, "wave_front_size") == 0) wave = (uint32_t)val;
                else if (strcmp(key, "lds_size_in_kb") == 0) lds = (uint32_t)val;
                else if (strcmp(key, "max_engine_clk_fcompute") == 0) clk = (uint32_t)val;
                else if (strcmp(key, "simd_per_cu") == 0 && val > 0) spc = (uint32_t)val;
            }
            fclose(f);

            if (simd > 0) {
                info->kfd_gpu_node       = (uint32_t)atoi(ent->d_name);
                info->simd_count         = simd;
                info->cu_count           = simd / spc;
                info->gfx_target_version = gfx;
                info->wave_front_size    = wave;
                info->lds_kb             = lds;
                info->max_gpu_clk_mhz    = clk;

                char id_path[512];
                snprintf(id_path, sizeof(id_path), "/sys/class/kfd/kfd/topology/nodes/%s/gpu_id", ent->d_name);
                uint64_t gid = 0;
                if (read_u64_file(id_path, &gid)) info->gpu_id = (uint32_t)gid;
                break;
            }
        }
        closedir(d);
    }

    return 0;
}

void jko_sys_print_doctor(const jko_sysinfo_t *info) {
    printf("========================================================================\n");
    printf("  jaikooo Phase 0 — AMD Strix Halo Bare-Metal Linux System Doctor\n");
    printf("========================================================================\n");
    printf("  CPU Threads       : %u (Zen 5 AVX-512 host)\n", info->cpu_cores);
    printf("  OS Visible RAM    : %.2f GiB\n", (double)info->total_ram_bytes / (1024.0 * 1024.0 * 1024.0));
    printf("  BIOS VRAM Carve   : %.2f GiB\n", (double)info->vram_carveout_bytes / (1024.0 * 1024.0 * 1024.0));
    printf("  Total Unified UMA : ~%.0f GiB LPDDR5X\n",
           (double)(info->total_ram_bytes + info->vram_carveout_bytes) / (1024.0 * 1024.0 * 1024.0));
    printf("------------------------------------------------------------------------\n");
    printf("  /dev/kfd          : %s\n", info->has_kfd ? "OK (ready)" : "MISSING");
    printf("  /dev/dri/render   : %s\n", info->has_render_node ? "OK (renderD128)" : "MISSING");
    printf("  /dev/accel/accel0 : %s\n", info->has_xdna_npu ? "OK (AMD XDNA 2 NPU ready!)" : "not detected");
    printf("------------------------------------------------------------------------\n");
    if (info->simd_count > 0) {
        uint32_t maj = info->gfx_target_version / 10000;
        uint32_t min = (info->gfx_target_version / 100) % 100;
        uint32_t stp = info->gfx_target_version % 100;
        printf("  KFD GPU Node      : node %u (gpu_id=%u)\n", info->kfd_gpu_node, info->gpu_id);
        printf("  GPU ISA Target    : gfx%u%u%u (%s)\n",
               maj, min, stp,
               info->gfx_target_version == 110501 ? "AMD Strix Halo RDNA 3.5 MATCH!" : "other");
        printf("  Compute Units     : %u CUs (%u SIMDs, Wave%u, %u KiB LDS/WGP, %u MHz max)\n",
               info->cu_count, info->simd_count, info->wave_front_size, info->lds_kb, info->max_gpu_clk_mhz);
    } else {
        printf("  KFD GPU Node      : NOT FOUND\n");
    }
    printf("------------------------------------------------------------------------\n");
    double ttm_gib = (double)info->ttm_pages_limit * 4096.0 / (1024.0 * 1024.0 * 1024.0);
    printf("  TTM Pool Limit    : %llu pages (%.1f GiB) %s\n",
           (unsigned long long)info->ttm_pages_limit, ttm_gib,
           ttm_gib >= 90.0 ? "[OK]" : "[TIP: raise ttm.pages_limit for >90GiB GTT]");
    printf("  amdgpu.cwsr_enable: %d %s\n",
           info->cwsr_enable,
           info->cwsr_enable == 0 ? "[OPTIMAL]" : "[TIP: amdgpu.cwsr_enable=0 reduces compute overhead on Strix Halo]");
    printf("  RLIMIT_MEMLOCK    : %s\n",
           info->memlock_unlimited ? "unlimited [OK]" : "limited [TIP: ulimit -l unlimited for huge UMA locks]");
    printf("========================================================================\n");
}

// Read live AMD Strix Halo package/APU power in Watts via Linux hwmon (amdgpu power1_average/input) or RAPL
double jko_sys_read_watts(void) {
    DIR *d = opendir("/sys/class/hwmon");
    if (d) {
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (ent->d_name[0] == '.') continue;
            char p[512], name[64] = {0};
            snprintf(p, sizeof(p), "/sys/class/hwmon/%s/name", ent->d_name);
            FILE *fn = fopen(p, "r");
            if (!fn) continue;
            if (fgets(name, sizeof(name), fn)) {
                name[strcspn(name, "\r\n")] = 0;
            }
            fclose(fn);
            if (strcmp(name, "amdgpu") == 0 || strcmp(name, "k10temp") == 0) {
                uint64_t uw = 0;
                snprintf(p, sizeof(p), "/sys/class/hwmon/%s/power1_average", ent->d_name);
                if (read_u64_file(p, &uw) && uw > 0) { closedir(d); return (double)uw / 1e6; }
                snprintf(p, sizeof(p), "/sys/class/hwmon/%s/power1_input", ent->d_name);
                if (read_u64_file(p, &uw) && uw > 0) { closedir(d); return (double)uw / 1e6; }
            }
        }
        closedir(d);
    }
    // Fallback: compute instantaneous Watts from RAPL energy counter delta across calls
    static uint64_t prev_uj = 0, prev_ns = 0;
    uint64_t cur_uj = 0;
    if (read_u64_file("/sys/class/powercap/intel-rapl:0/energy_uj", &cur_uj)) {
        uint64_t now_ns = jko_now_ns();
        double w = -1.0;
        if (prev_ns > 0 && now_ns > prev_ns && cur_uj >= prev_uj) {
            double dt = (double)(now_ns - prev_ns) / 1e9;
            if (dt > 0.01) w = ((double)(cur_uj - prev_uj) / 1e6) / dt;
        }
        prev_uj = cur_uj;
        prev_ns = now_ns;
        return w;
    }
    return -1.0;
}

double jko_sys_read_rss_mib(void) {
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) return 0.0;
    unsigned long long size = 0, rss = 0;
    int ok = fscanf(f, "%llu %llu", &size, &rss);
    fclose(f);
    if (ok != 2) return 0.0;
    long pg = sysconf(_SC_PAGESIZE);
    return (double)(rss * (unsigned long long)pg) / (1024.0 * 1024.0);
}
