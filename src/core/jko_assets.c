#include "jaikooo.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>

// Single Zstd-compressed asset bundle: [u32 len0..3][phase0.hsaco][gemv.hsaco][ops.hsaco][index.html]
static const unsigned char EMBED_ASSETS_ZST[] = {
#ifdef JKO_LIB_ASSETS
#embed "../../build/assets_lib.zst"
#else
#embed "../../build/assets.zst"
#endif
};

int jko_assets_unpack(jko_assets_t *out) {
    memset(out, 0, sizeof(*out));
    unsigned long long raw_sz = ZSTD_getFrameContentSize(EMBED_ASSETS_ZST, sizeof(EMBED_ASSETS_ZST));
    if (raw_sz == ZSTD_CONTENTSIZE_ERROR || raw_sz == ZSTD_CONTENTSIZE_UNKNOWN || raw_sz < 16) {
        fprintf(stderr, "[jaikooo] Invalid embedded asset archive\n");
        return -1;
    }
    uint8_t *buf = malloc((size_t)raw_sz + 1);
    if (!buf) return -1;

    size_t dec = ZSTD_decompress(buf, (size_t)raw_sz, EMBED_ASSETS_ZST, sizeof(EMBED_ASSETS_ZST));
    if (ZSTD_isError(dec) || dec != (size_t)raw_sz) {
        fprintf(stderr, "[jaikooo] ZSTD_decompress failed: %s\n", ZSTD_getErrorName(dec));
        free(buf);
        return -1;
    }
    buf[raw_sz] = '\0';

    uint32_t lens[4];
    memcpy(lens, buf, sizeof(lens));
    size_t total = 16ULL + lens[0] + lens[1] + lens[2] + lens[3];
    if (total != (size_t)raw_sz) {
        fprintf(stderr, "[jaikooo] Asset header length mismatch\n");
        free(buf);
        return -1;
    }

    uint8_t *p = buf + 16;
    out->raw_buf      = buf;
    out->phase0_hsaco = p; out->phase0_sz = lens[0]; p += lens[0];
    out->gemv_hsaco   = p; out->gemv_sz   = lens[1]; p += lens[1];
    out->ops_hsaco    = p; out->ops_sz    = lens[2]; p += lens[2];
    out->web_html     = (const char *)p; out->web_html_sz = lens[3];
    return 0;
}

void jko_assets_free(jko_assets_t *a) {
    if (a && a->raw_buf) {
        free(a->raw_buf);
        memset(a, 0, sizeof(*a));
    }
}
