#include "nano_engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <zstd.h>

static const unsigned char EMBED_NANO_HSACO_ZST[] = {
#embed "../../build/nano_kernels.hsaco.zst"
};

int nano_assets_unpack(uint8_t **out_hsaco, size_t *out_sz) {
    unsigned long long raw_sz = ZSTD_getFrameContentSize(EMBED_NANO_HSACO_ZST, sizeof(EMBED_NANO_HSACO_ZST));
    if (raw_sz == ZSTD_CONTENTSIZE_ERROR || raw_sz == ZSTD_CONTENTSIZE_UNKNOWN || raw_sz < 64) {
        fprintf(stderr, "[jaikooo-nano] Invalid embedded HSACO archive\n");
        return -1;
    }
    uint8_t *buf = malloc((size_t)raw_sz);
    if (!buf) return -1;
    size_t dec = ZSTD_decompress(buf, (size_t)raw_sz, EMBED_NANO_HSACO_ZST, sizeof(EMBED_NANO_HSACO_ZST));
    if (ZSTD_isError(dec) || dec != (size_t)raw_sz) {
        fprintf(stderr, "[jaikooo-nano] ZSTD_decompress failed: %s\n", ZSTD_getErrorName(dec));
        free(buf);
        return -1;
    }
    *out_hsaco = buf;
    *out_sz    = (size_t)raw_sz;
    return 0;
}
