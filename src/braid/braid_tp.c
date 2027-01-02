// jaikooo-braid — Dual-Strix-Halo TP=2 Over Stock TCP / 80G USB4 v2 Transport
// Full-duplex non-blocking AllReduce (AVX-512 pipelined BF16 / FP32), adaptive busy-spin,
// async background comm thread for GPU-compute overlap, + 8-byte Argmax
// Ninmu Labs (London, UK) — MIT License

#include "braid_tp.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#define TP_MAGIC 0x5450324AU /* "J2PT" */

struct braid_tp {
    int             fd;
    int             fd2;
    uint32_t        rank;
    uint32_t        world;
    uint32_t        wire_mode; /* TP_WIRE_FP32, TP_WIRE_BF16, or TP_WIRE_Q8 */
    uint8_t        *tx_buf;
    uint8_t        *rx_buf;
    size_t          buf_cap;
    uint64_t        comm_ns;
    // Persistent 2nd-socket stripe worker thread (doubles USB4 full-duplex TCP throughput!)
    pthread_t       s2_thr;
    pthread_mutex_t s2_mu;
    pthread_cond_t  s2_cv_go;
    pthread_cond_t  s2_cv_done;
    bool            s2_alive;
    bool            s2_busy;
    bool            s2_quit;
    const void     *s2_tx;
    void           *s2_rx;
    size_t          s2_len;
    int             s2_rc;
    // Dedicated async AllReduce worker thread (overlaps USB4 TCP with gfx1151 GPU compute!)
    pthread_t       async_thr;
    pthread_mutex_t async_mu;
    pthread_cond_t  async_cv_go;
    pthread_cond_t  async_cv_done;
    bool            async_alive;
    bool            async_busy;
    bool            async_quit;
    float          *async_buf;
    size_t          async_n;
    int             async_rc;
};

static inline uint64_t tp_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void tune_tcp_sock(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
    setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
#ifdef SO_BUSY_POLL
    int bp = 100;
    setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &bp, sizeof(bp));
#endif
    int bsz = 8 * 1024 * 1024;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &bsz, sizeof(bsz));
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &bsz, sizeof(bsz));
}

static int parse_host_port(const char *spec, char *host, size_t hcap, int *port) {
    const char *colon = strrchr(spec, ':');
    if (!colon) {
        snprintf(host, hcap, "%s", spec);
        *port = 19400;
        return 0;
    }
    size_t hl = (size_t)(colon - spec);
    if (hl >= hcap) hl = hcap - 1;
    memcpy(host, spec, hl);
    host[hl] = '\0';
    *port = atoi(colon + 1);
    return (*port > 0 && *port < 65536) ? 0 : -1;
}

static int send_full_blocking(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    while (off < len) {
        ssize_t w = send(fd, p + off, len - off, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (w > 0) { off += (size_t)w; continue; }
        if (w == 0) return -1;
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            struct pollfd pfd = { .fd = fd, .events = POLLOUT };
            int pr = poll(&pfd, 1, 120000);
            if (pr > 0) continue;
            if (pr < 0 && errno == EINTR) continue;
            return -1;
        }
        return -1;
    }
    return 0;
}

static int recv_full_blocking_to(int fd, void *buf, size_t len, int timeout_ms) {
    uint8_t *p = (uint8_t *)buf;
    size_t off = 0;
    while (off < len) {
        ssize_t r = recv(fd, p + off, len - off, MSG_DONTWAIT);
        if (r > 0) { off += (size_t)r; continue; }
        if (r == 0) return -1;
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            // Once partial bytes arrive, enforce a finite 120s framing deadline even if idle wait is infinite (-1)
            int wait_ms = (off == 0) ? timeout_ms : ((timeout_ms < 0 || timeout_ms > 120000) ? 120000 : timeout_ms);
            struct pollfd pfd = { .fd = fd, .events = POLLIN };
            int pr = poll(&pfd, 1, wait_ms);
            if (pr > 0) continue;
            if (pr < 0 && errno == EINTR) continue;
            return -1;
        }
        return -1;
    }
#ifdef TCP_QUICKACK
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
    return 0;
}

static int recv_full_blocking(int fd, void *buf, size_t len) {
    return recv_full_blocking_to(fd, buf, len, 120000);
}

// Fast Zen 5 AVX-512 FP32 -> BF16 round-to-nearest-even packing
static void f32_to_bf16_vec(const float *restrict src, uint16_t *restrict dst, size_t n) {
    size_t i = 0;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    for (; i + 32 <= n; i += 32) {
        __m512 a = _mm512_loadu_ps(src + i);
        __m512 b = _mm512_loadu_ps(src + i + 16);
        __m512bh bh = _mm512_cvtne2ps_pbh(b, a);
        _mm512_storeu_si512((__m512i *)(dst + i), (__m512i)bh);
    }
#endif
    for (; i < n; i++) {
        uint32_t u;
        memcpy(&u, &src[i], 4);
        uint32_t lsb = (u >> 16) & 1U;
        u += 0x7FFFU + lsb;
        dst[i] = (uint16_t)(u >> 16);
    }
}

// Fast Zen 5 AVX-512 symmetric BF16 + BF16 -> FP32 unpack & accumulate
static void bf16_sum_to_f32_vec(const uint16_t *restrict a, const uint16_t *restrict b, float *restrict dst, size_t n) {
    size_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        __m256i ha = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i hb = _mm256_loadu_si256((const __m256i *)(b + i));
        __m512i ia = _mm512_slli_epi32(_mm512_cvtepu16_epi32(ha), 16);
        __m512i ib = _mm512_slli_epi32(_mm512_cvtepu16_epi32(hb), 16);
        __m512 sum = _mm512_add_ps(_mm512_castsi512_ps(ia), _mm512_castsi512_ps(ib));
        _mm512_storeu_ps(dst + i, sum);
    }
#endif
    for (; i < n; i++) {
        uint32_t ua = (uint32_t)a[i] << 16;
        uint32_t ub = (uint32_t)b[i] << 16;
        float fa, fb;
        memcpy(&fa, &ua, 4);
        memcpy(&fb, &ub, 4);
        dst[i] = fa + fb;
    }
}

// Fast Zen 5 AVX-512 blockwise Q8_128 packing: 128 floats -> [4B float scale][128B int8] (132 B/blk)
static void f32_to_q8_128_vec(const float *restrict src, uint8_t *restrict dst, size_t n_blocks) {
#if defined(__AVX512F__)
    const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 vlo = _mm512_set1_ps(-127.0f);
    const __m512 vhi = _mm512_set1_ps(127.0f);
    for (size_t b = 0; b < n_blocks; b++) {
        const float *s = src + b * TP_Q8_BLK_ELEMS;
        uint8_t *d = dst + b * TP_Q8_BLK_BYTES;
        __m512 v0 = _mm512_loadu_ps(s +   0);
        __m512 v1 = _mm512_loadu_ps(s +  16);
        __m512 v2 = _mm512_loadu_ps(s +  32);
        __m512 v3 = _mm512_loadu_ps(s +  48);
        __m512 v4 = _mm512_loadu_ps(s +  64);
        __m512 v5 = _mm512_loadu_ps(s +  80);
        __m512 v6 = _mm512_loadu_ps(s +  96);
        __m512 v7 = _mm512_loadu_ps(s + 112);
        __m512 m01 = _mm512_max_ps(_mm512_and_ps(v0, vabs_mask), _mm512_and_ps(v1, vabs_mask));
        __m512 m23 = _mm512_max_ps(_mm512_and_ps(v2, vabs_mask), _mm512_and_ps(v3, vabs_mask));
        __m512 m45 = _mm512_max_ps(_mm512_and_ps(v4, vabs_mask), _mm512_and_ps(v5, vabs_mask));
        __m512 m67 = _mm512_max_ps(_mm512_and_ps(v6, vabs_mask), _mm512_and_ps(v7, vabs_mask));
        __m512 mxv = _mm512_max_ps(_mm512_max_ps(m01, m23), _mm512_max_ps(m45, m67));
        float mx = _mm512_reduce_max_ps(mxv);
        float sc = mx / 127.0f;
        float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        memcpy(d, &sc, 4);
        __m512 vinv = _mm512_set1_ps(inv);
        int8_t *q = (int8_t *)(d + 4);
        _mm_storeu_si128((__m128i *)(q +   0), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v0, vinv), vlo), vhi))));
        _mm_storeu_si128((__m128i *)(q +  16), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v1, vinv), vlo), vhi))));
        _mm_storeu_si128((__m128i *)(q +  32), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v2, vinv), vlo), vhi))));
        _mm_storeu_si128((__m128i *)(q +  48), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v3, vinv), vlo), vhi))));
        _mm_storeu_si128((__m128i *)(q +  64), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v4, vinv), vlo), vhi))));
        _mm_storeu_si128((__m128i *)(q +  80), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v5, vinv), vlo), vhi))));
        _mm_storeu_si128((__m128i *)(q +  96), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v6, vinv), vlo), vhi))));
        _mm_storeu_si128((__m128i *)(q + 112), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v7, vinv), vlo), vhi))));
    }
#else
    for (size_t b = 0; b < n_blocks; b++) {
        const float *s = src + b * TP_Q8_BLK_ELEMS;
        uint8_t *d = dst + b * TP_Q8_BLK_BYTES;
        float mx = 0.0f;
        for (size_t i = 0; i < TP_Q8_BLK_ELEMS; i++) {
            float a = s[i] < 0.0f ? -s[i] : s[i];
            if (a > mx) mx = a;
        }
        float sc = mx / 127.0f;
        float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        memcpy(d, &sc, 4);
        int8_t *q = (int8_t *)(d + 4);
        for (size_t i = 0; i < TP_Q8_BLK_ELEMS; i++) {
            float v = s[i] * inv;
            int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            if (iv > 127) iv = 127; else if (iv < -127) iv = -127;
            q[i] = (int8_t)iv;
        }
    }
#endif
}

// Fast Zen 5 AVX-512 symmetric Q8_128 + Q8_128 -> FP32 unpack & sum (bit-identical on Rank 0 & Rank 1!)
static void q8_128_sum_to_f32_vec(const uint8_t *restrict a, const uint8_t *restrict b, float *restrict dst, size_t n_blocks) {
#if defined(__AVX512F__)
    for (size_t blk = 0; blk < n_blocks; blk++) {
        const uint8_t *pa = a + blk * TP_Q8_BLK_BYTES;
        const uint8_t *pb = b + blk * TP_Q8_BLK_BYTES;
        float *out = dst + blk * TP_Q8_BLK_ELEMS;
        float sa, sb;
        memcpy(&sa, pa, 4);
        memcpy(&sb, pb, 4);
        __m512 vsa = _mm512_set1_ps(sa);
        __m512 vsb = _mm512_set1_ps(sb);
        const int8_t *qa = (const int8_t *)(pa + 4);
        const int8_t *qb = (const int8_t *)(pb + 4);
        for (size_t k = 0; k < TP_Q8_BLK_ELEMS; k += 16) {
            __m512 fa = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(qa + k))));
            __m512 fb = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(qb + k))));
            __m512 sum = _mm512_add_ps(_mm512_mul_ps(fa, vsa), _mm512_mul_ps(fb, vsb));
            _mm512_storeu_ps(out + k, sum);
        }
    }
#else
    for (size_t blk = 0; blk < n_blocks; blk++) {
        const uint8_t *pa = a + blk * TP_Q8_BLK_BYTES;
        const uint8_t *pb = b + blk * TP_Q8_BLK_BYTES;
        float *out = dst + blk * TP_Q8_BLK_ELEMS;
        float sa, sb;
        memcpy(&sa, pa, 4);
        memcpy(&sb, pb, 4);
        const int8_t *qa = (const int8_t *)(pa + 4);
        const int8_t *qb = (const int8_t *)(pb + 4);
        for (size_t k = 0; k < TP_Q8_BLK_ELEMS; k++) {
            out[k] = (float)qa[k] * sa + (float)qb[k] * sb;
        }
    }
#endif
}

// Simultaneous full-duplex exchange with short adaptive busy-spin (eliminates poll() wakeup jitter on USB4!)
static int exchange_full_duplex_to(int fd, const void *tx, void *rx, size_t len, int timeout_ms, bool allow_spin) {
    const uint8_t *tp = (const uint8_t *)tx;
    uint8_t       *rp = (uint8_t *)rx;
    size_t sent = 0, recvd = 0;
    uint64_t spin_until = allow_spin ? (tp_now_ns() + 350000ULL) : 0ULL; // 350 us adaptive spin covers USB4 RTT without starving ksoftirqd!

    while (sent < len || recvd < len) {
        bool progress = false;
        if (sent < len) {
            ssize_t w = send(fd, tp + sent, len - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (w > 0) { sent += (size_t)w; progress = true; }
            else if (w < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                fprintf(stderr, "[TP=2 FATAL] send failed: %s (sent=%zu/%zu)\n", strerror(errno), sent, len);
                return -1;
            }
        }
        if (recvd < len) {
            ssize_t r = recv(fd, rp + recvd, len - recvd, MSG_DONTWAIT);
            if (r > 0) { recvd += (size_t)r; progress = true; }
            else if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                fprintf(stderr, "[TP=2 FATAL] recv failed: %s (recvd=%zu/%zu)\n", r == 0 ? "peer closed" : strerror(errno), recvd, len);
                return -1;
            }
        }
        if (!progress && (sent < len || recvd < len)) {
            if (allow_spin && tp_now_ns() < spin_until) {
                _mm_pause();
                continue;
            }
            struct pollfd pfd = {
                .fd = fd,
                .events = (short)((sent < len ? POLLOUT : 0) | (recvd < len ? POLLIN : 0))
            };
            int pr = poll(&pfd, 1, timeout_ms);
            if (pr <= 0) {
                if (pr < 0 && errno == EINTR) continue;
                fprintf(stderr, "[TP=2 FATAL] poll %s after %d ms (sent=%zu/%zu recvd=%zu/%zu)\n",
                        pr == 0 ? "timed out" : strerror(errno), timeout_ms, sent, len, recvd, len);
                return -1;
            }
        }
    }
#ifdef TCP_QUICKACK
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
    return 0;
}

static int exchange_full_duplex(int fd, const void *tx, void *rx, size_t len) {
    return exchange_full_duplex_to(fd, tx, rx, len, 120000, len <= 1048576ULL);
}

static void *tp_s2_worker(void *arg) {
    braid_tp_t *tp = (braid_tp_t *)arg;
    pthread_mutex_lock(&tp->s2_mu);
    for (;;) {
        while (!tp->s2_busy && !tp->s2_quit) pthread_cond_wait(&tp->s2_cv_go, &tp->s2_mu);
        if (tp->s2_quit) break;
        const void *tx = tp->s2_tx;
        void       *rx = tp->s2_rx;
        size_t     len = tp->s2_len;
        pthread_mutex_unlock(&tp->s2_mu);

        int rc = exchange_full_duplex(tp->fd2, tx, rx, len);

        pthread_mutex_lock(&tp->s2_mu);
        tp->s2_rc   = rc;
        tp->s2_busy = false;
        pthread_cond_signal(&tp->s2_cv_done);
    }
    pthread_mutex_unlock(&tp->s2_mu);
    return NULL;
}

static int exchange_striped(braid_tp_t *tp, const void *tx, void *rx, size_t len) {
    if (!tp->s2_alive || tp->fd2 < 0 || len < 32768ULL) {
        return exchange_full_duplex(tp->fd, tx, rx, len);
    }
    size_t half = (len >> 1) & ~63ULL;
    size_t rem  = len - half;
    pthread_mutex_lock(&tp->s2_mu);
    tp->s2_tx   = (const uint8_t *)tx + half;
    tp->s2_rx   = (uint8_t *)rx + half;
    tp->s2_len  = rem;
    tp->s2_rc   = 0;
    tp->s2_busy = true;
    pthread_cond_signal(&tp->s2_cv_go);
    pthread_mutex_unlock(&tp->s2_mu);

    int rc0 = exchange_full_duplex(tp->fd, tx, rx, half);

    pthread_mutex_lock(&tp->s2_mu);
    while (tp->s2_busy) pthread_cond_wait(&tp->s2_cv_done, &tp->s2_mu);
    int rc1 = tp->s2_rc;
    pthread_mutex_unlock(&tp->s2_mu);
    return (rc0 == 0 && rc1 == 0) ? 0 : -1;
}

// Pipelined streaming BF16 AllReduce for large prefill payloads (>256 KB):
// Packs 256 KB slices into tx_buf and unpacks completed 256 KB rx slices WHILE USB4 DMA runs!
static int allreduce_bf16_pipelined(braid_tp_t *tp, float *buf, size_t n) {
    const size_t wire_bytes = n * 2;
    const size_t SLICE_ELEMS = 65536ULL; // 128 KiB BF16 per pipeline slice
    uint16_t *tx16 = (uint16_t *)tp->tx_buf;
    uint16_t *rx16 = (uint16_t *)tp->rx_buf;

    size_t packed_elems   = 0;
    size_t unpacked_elems = 0;
    size_t sent_bytes     = 0;
    size_t recvd_bytes    = 0;

    // Pre-pack first 2 slices so the USB4 TX ring fills immediately
    size_t init_pack = (n < 2 * SLICE_ELEMS) ? n : (2 * SLICE_ELEMS);
    f32_to_bf16_vec(buf, tx16, init_pack);
    packed_elems = init_pack;

    uint64_t spin_until = tp_now_ns() + 1000000ULL;
    while (sent_bytes < wire_bytes || recvd_bytes < wire_bytes || unpacked_elems < n) {
        bool progress = false;

        // 1. Keep TX pipe fed ahead of sent_bytes
        if (packed_elems < n && (packed_elems * 2 - sent_bytes) < (2 * SLICE_ELEMS * 2)) {
            size_t chunk = n - packed_elems;
            if (chunk > SLICE_ELEMS) chunk = SLICE_ELEMS;
            f32_to_bf16_vec(buf + packed_elems, tx16 + packed_elems, chunk);
            packed_elems += chunk;
            progress = true;
        }

        // 2. Non-blocking send of packed bytes
        size_t avail_tx = packed_elems * 2 - sent_bytes;
        if (avail_tx > 0) {
            ssize_t w = send(tp->fd, tp->tx_buf + sent_bytes, avail_tx, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (w > 0) { sent_bytes += (size_t)w; progress = true; }
            else if (w < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                fprintf(stderr, "[TP=2 FATAL] piped send failed: %s\n", strerror(errno));
                return -1;
            }
        }

        // 3. Non-blocking recv
        if (recvd_bytes < wire_bytes) {
            ssize_t r = recv(tp->fd, tp->rx_buf + recvd_bytes, wire_bytes - recvd_bytes, MSG_DONTWAIT);
            if (r > 0) { recvd_bytes += (size_t)r; progress = true; }
            else if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                fprintf(stderr, "[TP=2 FATAL] piped recv failed: %s\n", r == 0 ? "peer closed" : strerror(errno));
                return -1;
            }
        }

        // 4. Unpack & sum completed RX elements ONLY up to min(recvd_elems, packed_elems) so we never clobber unpacked buf[]!
        size_t safe_elems = recvd_bytes / 2;
        if (safe_elems > packed_elems) safe_elems = packed_elems;
        if (safe_elems - unpacked_elems >= SLICE_ELEMS || (recvd_bytes == wire_bytes && safe_elems > unpacked_elems)) {
            size_t chunk = safe_elems - unpacked_elems;
            if (recvd_bytes < wire_bytes && chunk > SLICE_ELEMS) chunk = SLICE_ELEMS;
            bf16_sum_to_f32_vec(tx16 + unpacked_elems, rx16 + unpacked_elems, buf + unpacked_elems, chunk);
            unpacked_elems += chunk;
            progress = true;
        }

        if (!progress && (sent_bytes < wire_bytes || recvd_bytes < wire_bytes)) {
            if (tp_now_ns() < spin_until) { _mm_pause(); continue; }
            struct pollfd pfd = {
                .fd = tp->fd,
                .events = (short)((sent_bytes < packed_elems * 2 ? POLLOUT : 0) | (recvd_bytes < wire_bytes ? POLLIN : 0))
            };
            int pr = poll(&pfd, 1, 120000);
            if (pr <= 0) {
                if (pr < 0 && errno == EINTR) continue;
                fprintf(stderr, "[TP=2 FATAL] piped poll failed\n");
                return -1;
            }
        }
    }
#ifdef TCP_QUICKACK
    int one = 1;
    setsockopt(tp->fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
    return 0;
}

// Pipelined streaming Q8_128 AllReduce for large prefill payloads (>256 KB):
// Packs 512-block (67.6 KiB) slices into tx_buf and unpacks completed RX slices WHILE USB4 DMA runs!
static int allreduce_q8_pipelined(braid_tp_t *tp, float *buf, size_t n_blocks) {
    const size_t wire_bytes  = n_blocks * TP_Q8_BLK_BYTES;
    const size_t SLICE_BLKS  = 512ULL; // 65536 floats = 67,584 B per pipeline slice
    const size_t SLICE_BYTES = SLICE_BLKS * TP_Q8_BLK_BYTES;

    size_t packed_blks   = 0;
    size_t unpacked_blks = 0;
    size_t sent_bytes    = 0;
    size_t recvd_bytes   = 0;

    size_t init_pack = (n_blocks < 2 * SLICE_BLKS) ? n_blocks : (2 * SLICE_BLKS);
    f32_to_q8_128_vec(buf, tp->tx_buf, init_pack);
    packed_blks = init_pack;

    uint64_t spin_until = tp_now_ns() + 1000000ULL;
    while (sent_bytes < wire_bytes || recvd_bytes < wire_bytes || unpacked_blks < n_blocks) {
        bool progress = false;

        if (packed_blks < n_blocks && (packed_blks * TP_Q8_BLK_BYTES - sent_bytes) < (2 * SLICE_BYTES)) {
            size_t chunk = n_blocks - packed_blks;
            if (chunk > SLICE_BLKS) chunk = SLICE_BLKS;
            f32_to_q8_128_vec(buf + packed_blks * TP_Q8_BLK_ELEMS, tp->tx_buf + packed_blks * TP_Q8_BLK_BYTES, chunk);
            packed_blks += chunk;
            progress = true;
        }

        size_t avail_tx = packed_blks * TP_Q8_BLK_BYTES - sent_bytes;
        if (avail_tx > 0) {
            ssize_t w = send(tp->fd, tp->tx_buf + sent_bytes, avail_tx, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (w > 0) { sent_bytes += (size_t)w; progress = true; }
            else if (w < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                fprintf(stderr, "[TP=2 FATAL] piped Q8 send failed: %s\n", strerror(errno));
                return -1;
            }
        }

        if (recvd_bytes < wire_bytes) {
            ssize_t r = recv(tp->fd, tp->rx_buf + recvd_bytes, wire_bytes - recvd_bytes, MSG_DONTWAIT);
            if (r > 0) { recvd_bytes += (size_t)r; progress = true; }
            else if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                fprintf(stderr, "[TP=2 FATAL] piped Q8 recv failed: %s\n", r == 0 ? "peer closed" : strerror(errno));
                return -1;
            }
        }

        size_t safe_blks = recvd_bytes / TP_Q8_BLK_BYTES;
        if (safe_blks > packed_blks) safe_blks = packed_blks;
        if (safe_blks - unpacked_blks >= SLICE_BLKS || (recvd_bytes == wire_bytes && safe_blks > unpacked_blks)) {
            size_t chunk = safe_blks - unpacked_blks;
            if (recvd_bytes < wire_bytes && chunk > SLICE_BLKS) chunk = SLICE_BLKS;
            q8_128_sum_to_f32_vec(tp->tx_buf + unpacked_blks * TP_Q8_BLK_BYTES,
                                  tp->rx_buf + unpacked_blks * TP_Q8_BLK_BYTES,
                                  buf + unpacked_blks * TP_Q8_BLK_ELEMS, chunk);
            unpacked_blks += chunk;
            progress = true;
        }

        if (!progress && (sent_bytes < wire_bytes || recvd_bytes < wire_bytes)) {
            if (tp_now_ns() < spin_until) { _mm_pause(); continue; }
            struct pollfd pfd = {
                .fd = tp->fd,
                .events = (short)((sent_bytes < packed_blks * TP_Q8_BLK_BYTES ? POLLOUT : 0) | (recvd_bytes < wire_bytes ? POLLIN : 0))
            };
            int pr = poll(&pfd, 1, 120000);
            if (pr <= 0) {
                if (pr < 0 && errno == EINTR) continue;
                fprintf(stderr, "[TP=2 FATAL] piped Q8 poll failed\n");
                return -1;
            }
        }
    }
#ifdef TCP_QUICKACK
    int one = 1;
    setsockopt(tp->fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
    return 0;
}

static int do_allreduce_sum_sync(braid_tp_t *tp, float *buf, size_t n) {
    if (!tp || n == 0) return 0;
    uint64_t t0 = tp_now_ns();
    bool use_q8 = (tp->wire_mode == TP_WIRE_Q8) && ((n % TP_Q8_BLK_ELEMS) == 0ULL);
    size_t n_blks = n / TP_Q8_BLK_ELEMS;
    size_t wire_bytes = use_q8 ? (n_blks * TP_Q8_BLK_BYTES)
                      : (tp->wire_mode == TP_WIRE_BF16 ? (n * 2ULL) : (n * 4ULL));
    if (wire_bytes > tp->buf_cap) {
        tp->buf_cap = wire_bytes;
        tp->tx_buf  = realloc(tp->tx_buf, tp->buf_cap);
        tp->rx_buf  = realloc(tp->rx_buf, tp->buf_cap);
    }

    if (use_q8) {
        if (wire_bytes > 262144ULL) {
            if (allreduce_q8_pipelined(tp, buf, n_blks) != 0) return -1;
        } else {
            f32_to_q8_128_vec(buf, tp->tx_buf, n_blks);
            if (exchange_striped(tp, tp->tx_buf, tp->rx_buf, wire_bytes) != 0) return -1;
            q8_128_sum_to_f32_vec(tp->tx_buf, tp->rx_buf, buf, n_blks);
        }
    } else if (tp->wire_mode == TP_WIRE_BF16) {
        if (wire_bytes > 262144ULL) {
            if (allreduce_bf16_pipelined(tp, buf, n) != 0) return -1;
        } else {
            uint16_t *tx16 = (uint16_t *)tp->tx_buf;
            f32_to_bf16_vec(buf, tx16, n);
            if (exchange_striped(tp, tp->tx_buf, tp->rx_buf, wire_bytes) != 0) return -1;
            bf16_sum_to_f32_vec(tx16, (const uint16_t *)tp->rx_buf, buf, n);
        }
    } else {
        if (exchange_striped(tp, buf, tp->rx_buf, wire_bytes) != 0) return -1;
        const float *peer = (const float *)tp->rx_buf;
        for (size_t i = 0; i < n; i++) buf[i] += peer[i];
    }
    tp->comm_ns += tp_now_ns() - t0;
    return 0;
}

int braid_tp_allreduce_prepacked_q8(braid_tp_t *tp, const uint8_t *tx_q8, float *dst_f32, size_t n) {
    if (!tp || n == 0) return 0;
    if (tp->wire_mode != TP_WIRE_Q8 || (n % TP_Q8_BLK_ELEMS) != 0ULL) {
        return do_allreduce_sum_sync(tp, dst_f32, n);
    }
    uint64_t t0 = tp_now_ns();
    size_t n_blks = n / TP_Q8_BLK_ELEMS;
    size_t wire_bytes = n_blks * TP_Q8_BLK_BYTES;
    if (wire_bytes > tp->buf_cap) {
        tp->buf_cap = wire_bytes;
        tp->tx_buf  = realloc(tp->tx_buf, tp->buf_cap);
        tp->rx_buf  = realloc(tp->rx_buf, tp->buf_cap);
    }
    if (exchange_striped(tp, tx_q8, tp->rx_buf, wire_bytes) != 0) return -1;
    q8_128_sum_to_f32_vec(tx_q8, tp->rx_buf, dst_f32, n_blks);
    tp->comm_ns += tp_now_ns() - t0;
    return 0;
}

static void *tp_async_worker(void *arg) {
    braid_tp_t *tp = (braid_tp_t *)arg;
    pthread_mutex_lock(&tp->async_mu);
    for (;;) {
        while (!tp->async_busy && !tp->async_quit) {
            pthread_cond_wait(&tp->async_cv_go, &tp->async_mu);
        }
        if (tp->async_quit) break;
        float *buf = tp->async_buf;
        size_t n   = tp->async_n;
        pthread_mutex_unlock(&tp->async_mu);

        int rc = do_allreduce_sum_sync(tp, buf, n);

        pthread_mutex_lock(&tp->async_mu);
        tp->async_rc   = rc;
        tp->async_busy = false;
        pthread_cond_signal(&tp->async_cv_done);
    }
    pthread_mutex_unlock(&tp->async_mu);
    return NULL;
}

braid_tp_t *braid_tp_init(uint32_t rank, uint32_t world, const char *bind_or_peer, uint32_t wire_mode) {
    if (world != 2 || rank >= 2 || !bind_or_peer) return NULL;
    const char *env_w = getenv("BRAID_TP_WIRE");
    if (env_w && env_w[0]) {
        if (strcmp(env_w, "int8") == 0 || strcmp(env_w, "q8") == 0) wire_mode = TP_WIRE_Q8;
        else if (strcmp(env_w, "bf16") == 0) wire_mode = TP_WIRE_BF16;
        else if (strcmp(env_w, "fp32") == 0) wire_mode = TP_WIRE_FP32;
    }
    if (wire_mode > TP_WIRE_Q8) wire_mode = TP_WIRE_BF16;
    char host[256] = {0};
    int port = 19400;
    if (parse_host_port(bind_or_peer, host, sizeof(host), &port) != 0) return NULL;

    int fd = -1, fd2 = -1;
    if (rank == 0) {
        int sfd = socket(AF_INET, SOCK_STREAM, 0);
        if (sfd < 0) { perror("tp socket"); return NULL; }
        int one = 1;
        setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in addr = {0};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons((uint16_t)port);
        if (!host[0] || strcmp(host, "0.0.0.0") == 0) addr.sin_addr.s_addr = INADDR_ANY;
        else inet_pton(AF_INET, host, &addr.sin_addr);
        if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(sfd, 4) != 0) {
            perror("tp bind/listen");
            close(sfd);
            return NULL;
        }
        fprintf(stderr, "  [TP=2 Rank 0] Listening on %s:%d for Rank 1...\n", host[0] ? host : "0.0.0.0", port);
        fd = accept(sfd, NULL, NULL);
        if (fd >= 0) {
            // Bound 2nd-socket accept so a wedged or mismatched peer cannot block Rank 0 indefinitely
            struct pollfd pfd = { .fd = sfd, .events = POLLIN };
            int pr = poll(&pfd, 1, 60000);
            if (pr > 0) fd2 = accept(sfd, NULL, NULL);
            else fprintf(stderr, "  [TP=2 Rank 0] Timed out waiting for 2nd stripe socket\n");
        }
        close(sfd);
        if (fd < 0 || fd2 < 0) { perror("tp accept"); if (fd >= 0) close(fd); if (fd2 >= 0) close(fd2); return NULL; }
    } else {
        fprintf(stderr, "  [TP=2 Rank 1] Connecting to Rank 0 at %s:%d...\n", host, port);
        struct addrinfo hints = { .ai_family = AF_INET, .ai_socktype = SOCK_STREAM };
        struct addrinfo *res = NULL;
        char pstr[16];
        snprintf(pstr, sizeof(pstr), "%d", port);
        if (getaddrinfo(host, pstr, &hints, &res) != 0 || !res) {
            fprintf(stderr, "  [TP=2 Rank 1] Failed to resolve %s:%d\n", host, port);
            return NULL;
        }
        for (int tries = 0; tries < 600; tries++) {
            fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
            if (fd >= 0 && connect(fd, res->ai_addr, res->ai_addrlen) == 0) break;
            if (fd >= 0) { close(fd); fd = -1; }
            usleep(100000);
        }
        if (fd >= 0) {
            for (int tries = 0; tries < 100; tries++) {
                fd2 = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
                if (fd2 >= 0 && connect(fd2, res->ai_addr, res->ai_addrlen) == 0) break;
                if (fd2 >= 0) { close(fd2); fd2 = -1; }
                usleep(10000);
            }
        }
        freeaddrinfo(res);
        if (fd < 0 || fd2 < 0) { fprintf(stderr, "  [TP=2 Rank 1] Connection timed out\n"); if (fd >= 0) close(fd); return NULL; }
    }

    tune_tcp_sock(fd);
    tune_tcp_sock(fd2);
    uint32_t hs_tx[3] = { TP_MAGIC, rank, wire_mode };
    uint32_t hs_rx[3] = { 0, 0, 0 };
    uint32_t hs2_rx[3] = { 0, 0, 0 };
    if (exchange_full_duplex_to(fd,  hs_tx, hs_rx,  sizeof(hs_tx), 30000, false) != 0 ||
        exchange_full_duplex_to(fd2, hs_tx, hs2_rx, sizeof(hs_tx), 30000, false) != 0 ||
        hs_rx[0] != TP_MAGIC || hs_rx[1] == rank || hs2_rx[0] != TP_MAGIC) {
        fprintf(stderr, "  [TP=2] Handshake failed!\n");
        close(fd);
        close(fd2);
        return NULL;
    }

    // Negotiate wire_mode cleanly (Rank 0 authoritative if either side set Q8/BF16, else max).
    uint32_t eff_mode = (rank == 0) ? (wire_mode ? wire_mode : hs_rx[2])
                                    : (hs_rx[2] ? hs_rx[2] : wire_mode);
    if (eff_mode > TP_WIRE_Q8) eff_mode = TP_WIRE_BF16;

    braid_tp_t *tp = calloc(1, sizeof(*tp));
    tp->fd        = fd;
    tp->fd2       = fd2;
    tp->rank      = rank;
    tp->world     = world;
    tp->wire_mode = eff_mode;
    tp->buf_cap   = 1024ULL * 5120ULL * sizeof(uint16_t); // pre-size for B=1024 BF16/Q8 (10.5 MiB)
    tp->tx_buf    = malloc(tp->buf_cap);
    tp->rx_buf    = malloc(tp->buf_cap);
    pthread_mutex_init(&tp->s2_mu, NULL);
    pthread_cond_init(&tp->s2_cv_go, NULL);
    pthread_cond_init(&tp->s2_cv_done, NULL);
    if (pthread_create(&tp->s2_thr, NULL, tp_s2_worker, tp) == 0) {
        tp->s2_alive = true;
    }
    // Negotiate striping agreement so both ranks use identical single- vs dual-socket framing!
    uint32_t s2_tx = tp->s2_alive ? 1U : 0U, s2_rx = 0U;
    if (exchange_full_duplex_to(fd, &s2_tx, &s2_rx, sizeof(s2_tx), 30000, false) != 0) {
        braid_tp_close(tp);
        return NULL;
    }
    if (s2_rx == 0U && tp->s2_alive) {
        pthread_mutex_lock(&tp->s2_mu);
        tp->s2_quit = true;
        pthread_cond_signal(&tp->s2_cv_go);
        pthread_mutex_unlock(&tp->s2_mu);
        pthread_join(tp->s2_thr, NULL);
        pthread_mutex_destroy(&tp->s2_mu);
        pthread_cond_destroy(&tp->s2_cv_go);
        pthread_cond_destroy(&tp->s2_cv_done);
        tp->s2_alive = false;
    }
    pthread_mutex_init(&tp->async_mu, NULL);
    pthread_cond_init(&tp->async_cv_go, NULL);
    pthread_cond_init(&tp->async_cv_done, NULL);
    if (pthread_create(&tp->async_thr, NULL, tp_async_worker, tp) == 0) {
        tp->async_alive = true;
    }
    const char *wname = (eff_mode == TP_WIRE_Q8) ? "Q8_128 1.03B" : (eff_mode == TP_WIRE_BF16 ? "BF16 2B" : "FP32 exact");
    fprintf(stderr, "  [TP=2 Rank %u] Link READY (%s AllReduce, %s + 350us spin + async overlap)\n",
            rank, wname, tp->s2_alive ? "2-sock striped" : "1-sock");
    return tp;
}

uint32_t braid_tp_wire_mode(const braid_tp_t *tp) {
    return tp ? tp->wire_mode : TP_WIRE_FP32;
}

bool braid_tp_is_striped(const braid_tp_t *tp) {
    return tp && tp->s2_alive && tp->fd2 >= 0;
}

void braid_tp_close(braid_tp_t *tp) {
    if (!tp) return;
    // Interrupt any blocked socket I/O before joining worker threads so shutdown never hangs on a stalled peer!
    if (tp->fd  >= 0) shutdown(tp->fd, SHUT_RDWR);
    if (tp->fd2 >= 0) shutdown(tp->fd2, SHUT_RDWR);
    if (tp->async_alive) {
        pthread_mutex_lock(&tp->async_mu);
        while (tp->async_busy) pthread_cond_wait(&tp->async_cv_done, &tp->async_mu);
        tp->async_quit = true;
        pthread_cond_signal(&tp->async_cv_go);
        pthread_mutex_unlock(&tp->async_mu);
        pthread_join(tp->async_thr, NULL);
        pthread_mutex_destroy(&tp->async_mu);
        pthread_cond_destroy(&tp->async_cv_go);
        pthread_cond_destroy(&tp->async_cv_done);
    }
    if (tp->s2_alive) {
        pthread_mutex_lock(&tp->s2_mu);
        while (tp->s2_busy) pthread_cond_wait(&tp->s2_cv_done, &tp->s2_mu);
        tp->s2_quit = true;
        pthread_cond_signal(&tp->s2_cv_go);
        pthread_mutex_unlock(&tp->s2_mu);
        pthread_join(tp->s2_thr, NULL);
        pthread_mutex_destroy(&tp->s2_mu);
        pthread_cond_destroy(&tp->s2_cv_go);
        pthread_cond_destroy(&tp->s2_cv_done);
    }
    if (tp->fd  >= 0) close(tp->fd);
    if (tp->fd2 >= 0) close(tp->fd2);
    free(tp->tx_buf);
    free(tp->rx_buf);
    free(tp);
}

int braid_tp_allreduce_sum(braid_tp_t *tp, float *buf, size_t n) {
    return do_allreduce_sum_sync(tp, buf, n);
}

int braid_tp_allreduce_sum_async(braid_tp_t *tp, float *buf, size_t n) {
    if (!tp || n == 0) return 0;
    if (!tp->async_alive) return do_allreduce_sum_sync(tp, buf, n);
    pthread_mutex_lock(&tp->async_mu);
    while (tp->async_busy) pthread_cond_wait(&tp->async_cv_done, &tp->async_mu);
    tp->async_buf  = buf;
    tp->async_n    = n;
    tp->async_rc   = 0;
    tp->async_busy = true;
    pthread_cond_signal(&tp->async_cv_go);
    pthread_mutex_unlock(&tp->async_mu);
    return 0;
}

int braid_tp_allreduce_wait(braid_tp_t *tp) {
    if (!tp || !tp->async_alive) return 0;
    pthread_mutex_lock(&tp->async_mu);
    while (tp->async_busy) pthread_cond_wait(&tp->async_cv_done, &tp->async_mu);
    int rc = tp->async_rc;
    pthread_mutex_unlock(&tp->async_mu);
    return rc;
}

int braid_tp_allreduce_argmax(braid_tp_t *tp, float local_val, int32_t local_global_id, int32_t *out_best_id) {
    if (!tp) { *out_best_id = local_global_id; return 0; }
    uint64_t t0 = tp_now_ns();
    struct __attribute__((packed)) { float v; int32_t id; } tx = { local_val, local_global_id }, rx = { 0, 0 };
    if (exchange_full_duplex(tp->fd, &tx, &rx, sizeof(tx)) != 0) return -1;
    if (rx.v > tx.v || (rx.v == tx.v && rx.id < tx.id)) *out_best_id = rx.id;
    else *out_best_id = tx.id;
    tp->comm_ns += tp_now_ns() - t0;
    return 0;
}

int braid_tp_allreduce_argmax_batch(braid_tp_t *tp, const float *local_vals, const int32_t *local_gids,
                                    int32_t *out_best_ids, uint32_t count) {
    if (count == 0) return 0;
    if (!tp) {
        for (uint32_t i = 0; i < count; i++) out_best_ids[i] = local_gids[i];
        return 0;
    }
    if (count == 1U) return braid_tp_allreduce_argmax(tp, local_vals[0], local_gids[0], &out_best_ids[0]);
    uint64_t t0 = tp_now_ns();
    typedef struct __attribute__((packed)) { float v; int32_t id; } am_pair_t;
    am_pair_t stack_tx[32], stack_rx[32];
    am_pair_t *tx = (count <= 32U) ? stack_tx : malloc((size_t)count * sizeof(am_pair_t));
    am_pair_t *rx = (count <= 32U) ? stack_rx : malloc((size_t)count * sizeof(am_pair_t));
    if (!tx || !rx) {
        if (count > 32U) { free(tx); free(rx); }
        return -1;
    }
    for (uint32_t i = 0; i < count; i++) { tx[i].v = local_vals[i]; tx[i].id = local_gids[i]; }
    int rc = exchange_full_duplex(tp->fd, tx, rx, (size_t)count * sizeof(am_pair_t));
    if (rc == 0) {
        for (uint32_t i = 0; i < count; i++) {
            if (rx[i].v > tx[i].v || (rx[i].v == tx[i].v && rx[i].id < tx[i].id)) out_best_ids[i] = rx[i].id;
            else out_best_ids[i] = tx[i].id;
        }
    }
    if (count > 32U) { free(tx); free(rx); }
    tp->comm_ns += tp_now_ns() - t0;
    return rc;
}

int braid_tp_allreduce_top2(braid_tp_t *tp, const float local_vals[2], const int32_t local_gids[2],
                            float out_vals[2], int32_t out_gids[2]) {
    if (!tp) {
        out_vals[0] = local_vals[0]; out_vals[1] = local_vals[1];
        out_gids[0] = local_gids[0]; out_gids[1] = local_gids[1];
        return 0;
    }
    uint64_t t0 = tp_now_ns();
    struct __attribute__((packed)) { float v[2]; int32_t id[2]; } tx, rx;
    tx.v[0] = local_vals[0]; tx.v[1] = local_vals[1];
    tx.id[0] = local_gids[0]; tx.id[1] = local_gids[1];
    if (exchange_full_duplex(tp->fd, &tx, &rx, sizeof(tx)) != 0) return -1;
    float   cv[4]  = { tx.v[0],  tx.v[1],  rx.v[0],  rx.v[1]  };
    int32_t cid[4] = { tx.id[0], tx.id[1], rx.id[0], rx.id[1] };
    int b0 = 0;
    for (int i = 1; i < 4; i++) {
        if (cv[i] > cv[b0] || (cv[i] == cv[b0] && cid[i] < cid[b0])) b0 = i;
    }
    int b1 = (b0 == 0) ? 1 : 0;
    for (int i = 0; i < 4; i++) {
        if (i == b0) continue;
        if (cv[i] > cv[b1] || (cv[i] == cv[b1] && cid[i] < cid[b1])) b1 = i;
    }
    out_vals[0] = cv[b0]; out_gids[0] = cid[b0];
    out_vals[1] = cv[b1]; out_gids[1] = cid[b1];
    tp->comm_ns += tp_now_ns() - t0;
    return 0;
}

int braid_tp_exchange_bytes(braid_tp_t *tp, const void *tx, void *rx, size_t len) {
    if (!tp || len == 0) return 0;
    uint64_t t0 = tp_now_ns();
    int rc = exchange_striped(tp, tx, rx, len);
    tp->comm_ns += tp_now_ns() - t0;
    return rc;
}

int braid_tp_send_cmd(braid_tp_t *tp, const braid_tp_msg_t *msg) {
    if (!tp) return 0;
    return send_full_blocking(tp->fd, msg, sizeof(*msg));
}

int braid_tp_recv_cmd(braid_tp_t *tp, braid_tp_msg_t *msg) {
    if (!tp) return -1;
    return recv_full_blocking(tp->fd, msg, sizeof(*msg));
}

int braid_tp_recv_cmd_wait(braid_tp_t *tp, braid_tp_msg_t *msg, int timeout_ms) {
    if (!tp) return -1;
    return recv_full_blocking_to(tp->fd, msg, sizeof(*msg), timeout_ms);
}

int braid_tp_send_bytes(braid_tp_t *tp, const void *buf, size_t len) {
    if (!tp || len == 0) return 0;
    return send_full_blocking(tp->fd, buf, len);
}

int braid_tp_recv_bytes(braid_tp_t *tp, void *buf, size_t len) {
    if (!tp || len == 0) return -1;
    return recv_full_blocking(tp->fd, buf, len);
}

int braid_tp_barrier(braid_tp_t *tp) {
    if (!tp) return 0;
    uint32_t tx[2] = { 0x32594452U, tp->rank }; /* "RDY2" */
    uint32_t rx[2] = { 0, 0 };
    if (exchange_full_duplex_to(tp->fd, tx, rx, sizeof(tx), 300000, false) != 0) return -1;
    return (rx[0] == 0x32594452U) ? 0 : -1;
}

double braid_tp_comm_ms(const braid_tp_t *tp) {
    return tp ? (double)tp->comm_ns * 1e-6 : 0.0;
}

void braid_tp_reset_stats(braid_tp_t *tp) {
    if (tp) tp->comm_ns = 0;
}
