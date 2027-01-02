// jaikooo-braid — Zero-Dependency Raw Linux io_uring NVMe Slab & N-Gram Streamer
// Ninmu Labs (London, UK) — MIT License

#include "braid_uring.h"
#include "braid_format.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

static inline uint64_t uring_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline int sys_io_uring_setup(uint32_t entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static inline int sys_io_uring_enter(int fd, uint32_t to_submit, uint32_t min_complete, uint32_t flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, NULL, 0);
}

static inline int sys_io_uring_register(int fd, unsigned int opcode, const void *arg, unsigned int nr_args) {
    return (int)syscall(__NR_io_uring_register, fd, opcode, arg, nr_args);
}

struct braid_uring {
    int      ring_fd;
    int      fd_direct;
    int      fd_buffered;
    bool     has_direct;
    bool     buffers_registered;
    uint32_t n_reg_bufs;

    void    *sq_ptr;
    size_t   sq_ring_sz;
    void    *cq_ptr;
    size_t   cq_ring_sz;
    bool     single_mmap;
    struct io_uring_sqe *sqes;
    size_t   sqes_sz;

    uint32_t *sq_head;
    uint32_t *sq_tail;
    uint32_t *sq_ring_mask;
    uint32_t *sq_ring_entries;
    uint32_t *sq_array;

    uint32_t *cq_head;
    uint32_t *cq_tail;
    uint32_t *cq_ring_mask;
    struct io_uring_cqe *cqes;

    uint32_t inflight;
    uint32_t expected_len[BRAID_URING_MAX_INFLIGHT];
    braid_io_stats_t stats;
};

braid_uring_t *braid_uring_open(const char *path, uint32_t queue_depth, bool allow_odirect) {
    if (!path) return NULL;
    if (queue_depth < 16) queue_depth = 16;
    if (queue_depth > BRAID_URING_MAX_INFLIGHT) queue_depth = BRAID_URING_MAX_INFLIGHT;

    braid_uring_t *u = calloc(1, sizeof(*u));
    if (!u) return NULL;
    u->ring_fd = -1;
    u->fd_direct = -1;
    u->fd_buffered = -1;

    u->fd_buffered = open(path, O_RDONLY | O_CLOEXEC);
    if (u->fd_buffered < 0) {
        fprintf(stderr, "[jaikooo-braid/uring] open(%s) failed: %s\n", path, strerror(errno));
        free(u);
        return NULL;
    }
    if (allow_odirect) {
        u->fd_direct = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (u->fd_direct >= 0) {
            u->has_direct = true;
        }
    }

    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    u->ring_fd = sys_io_uring_setup(queue_depth, &p);
    if (u->ring_fd < 0) {
        fprintf(stderr, "[jaikooo-braid/uring] io_uring_setup(%u) failed: %s\n", queue_depth, strerror(errno));
        braid_uring_close(u);
        return NULL;
    }

    u->sq_ring_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    u->cq_ring_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    u->single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
    if (u->single_mmap) {
        if (u->cq_ring_sz > u->sq_ring_sz) u->sq_ring_sz = u->cq_ring_sz;
        u->cq_ring_sz = u->sq_ring_sz;
    }

    u->sq_ptr = mmap(NULL, u->sq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                     u->ring_fd, IORING_OFF_SQ_RING);
    if (u->sq_ptr == MAP_FAILED) {
        u->sq_ptr = NULL;
        braid_uring_close(u);
        return NULL;
    }
    if (u->single_mmap) {
        u->cq_ptr = u->sq_ptr;
    } else {
        u->cq_ptr = mmap(NULL, u->cq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                         u->ring_fd, IORING_OFF_CQ_RING);
        if (u->cq_ptr == MAP_FAILED) {
            u->cq_ptr = NULL;
            braid_uring_close(u);
            return NULL;
        }
    }

    u->sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
    u->sqes = mmap(NULL, u->sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                   u->ring_fd, IORING_OFF_SQES);
    if (u->sqes == MAP_FAILED) {
        u->sqes = NULL;
        braid_uring_close(u);
        return NULL;
    }

    uint8_t *sqb = (uint8_t *)u->sq_ptr;
    uint8_t *cqb = (uint8_t *)u->cq_ptr;
    u->sq_head         = (uint32_t *)(sqb + p.sq_off.head);
    u->sq_tail         = (uint32_t *)(sqb + p.sq_off.tail);
    u->sq_ring_mask    = (uint32_t *)(sqb + p.sq_off.ring_mask);
    u->sq_ring_entries = (uint32_t *)(sqb + p.sq_off.ring_entries);
    u->sq_array        = (uint32_t *)(sqb + p.sq_off.array);

    u->cq_head         = (uint32_t *)(cqb + p.cq_off.head);
    u->cq_tail         = (uint32_t *)(cqb + p.cq_off.tail);
    u->cq_ring_mask    = (uint32_t *)(cqb + p.cq_off.ring_mask);
    u->cqes            = (struct io_uring_cqe *)(cqb + p.cq_off.cqes);

    return u;
}

void braid_uring_close(braid_uring_t *u) {
    if (!u) return;
    if (u->buffers_registered && u->ring_fd >= 0) {
        sys_io_uring_register(u->ring_fd, IORING_UNREGISTER_BUFFERS, NULL, 0);
    }
    if (u->sqes) munmap(u->sqes, u->sqes_sz);
    if (u->cq_ptr && !u->single_mmap) munmap(u->cq_ptr, u->cq_ring_sz);
    if (u->sq_ptr) munmap(u->sq_ptr, u->sq_ring_sz);
    if (u->ring_fd >= 0) close(u->ring_fd);
    if (u->fd_direct >= 0) close(u->fd_direct);
    if (u->fd_buffered >= 0) close(u->fd_buffered);
    free(u);
}

int braid_uring_register_buffers(braid_uring_t *u, void *const *ptrs, const size_t *lens, uint32_t count) {
    if (!u || !ptrs || !lens || count == 0 || count > 64) return -1;
    if (u->buffers_registered) {
        sys_io_uring_register(u->ring_fd, IORING_UNREGISTER_BUFFERS, NULL, 0);
        u->buffers_registered = false;
    }
    struct iovec iovs[64];
    for (uint32_t i = 0; i < count; i++) {
        iovs[i].iov_base = ptrs[i];
        iovs[i].iov_len  = lens[i];
    }
    int r = sys_io_uring_register(u->ring_fd, IORING_REGISTER_BUFFERS, iovs, count);
    if (r < 0) {
        // Non-fatal fallback: some KFD HSA memory mappings reject FOLL_LONGTERM pinning
        // under tight RLIMIT_MEMLOCK; caller falls back cleanly to IORING_OP_READ.
        return -errno;
    }
    u->buffers_registered = true;
    u->n_reg_bufs = count;
    return 0;
}

int braid_uring_submit_batch(braid_uring_t *u, const braid_io_req_t *reqs, uint32_t count, bool use_odirect) {
    if (!u || !reqs || count == 0) return 0;
    int fd = (use_odirect && u->has_direct) ? u->fd_direct : u->fd_buffered;
    bool actual_direct = (fd == u->fd_direct);

    uint32_t mask = *u->sq_ring_mask;
    uint32_t cap  = *u->sq_ring_entries;
    uint32_t submitted_total = 0;

    while (submitted_total < count) {
        uint32_t head = atomic_load_explicit((_Atomic uint32_t *)u->sq_head, memory_order_acquire);
        uint32_t tail = *u->sq_tail;
        uint32_t space = cap - (tail - head);
        if (space == 0) {
            if (braid_uring_wait(u, 1) < 0) return -1;
            continue;
        }
        uint32_t chunk = count - submitted_total;
        if (chunk > space) chunk = space;

        for (uint32_t i = 0; i < chunk; i++) {
            const braid_io_req_t *req = &reqs[submitted_total + i];
            uint32_t idx = (tail + i) & mask;
            struct io_uring_sqe *sqe = &u->sqes[idx];
            memset(sqe, 0, sizeof(*sqe));

            bool fixed = u->buffers_registered && req->buf_index < u->n_reg_bufs;
            sqe->opcode    = fixed ? IORING_OP_READ_FIXED : IORING_OP_READ;
            sqe->fd        = fd;
            sqe->off       = req->file_offset;
            sqe->addr      = (uint64_t)(uintptr_t)req->dst_ptr;
            sqe->len       = req->byte_size;
            sqe->buf_index = fixed ? (uint16_t)req->buf_index : 0;
            uint32_t eslot = idx & (BRAID_URING_MAX_INFLIGHT - 1U);
            u->expected_len[eslot] = req->byte_size;
            sqe->user_data = (uint64_t)eslot;

            u->sq_array[idx] = idx;
            u->stats.bytes_read += req->byte_size;
            if (actual_direct) u->stats.direct_reads++;
            else u->stats.buffered_reads++;
        }

        atomic_store_explicit((_Atomic uint32_t *)u->sq_tail, tail + chunk, memory_order_release);
        uint32_t to_submit = chunk;
        while (to_submit > 0) {
            int r = sys_io_uring_enter(u->ring_fd, to_submit, 0, 0);
            if (r < 0) {
                if (errno == EINTR) continue;
                fprintf(stderr, "[jaikooo-braid/uring] submit enter failed: %s\n", strerror(errno));
                return -1;
            }
            if (r == 0) {
                fprintf(stderr, "[jaikooo-braid/uring] submit enter returned 0 with %u pending\n", to_submit);
                return -1;
            }
            u->inflight += (uint32_t)r;
            u->stats.ops_submitted += (uint32_t)r;
            if ((uint32_t)r >= to_submit) to_submit = 0;
            else to_submit -= (uint32_t)r;
        }
        submitted_total += chunk;
    }

    return (int)submitted_total;
}

typedef struct {
    uint64_t file_offset;
    uint32_t byte_size;
    uint32_t orig_idx;
} sort_req_t;

static int cmp_sort_req(const void *a, const void *b) {
    const sort_req_t *ra = (const sort_req_t *)a;
    const sort_req_t *rb = (const sort_req_t *)b;
    if (ra->file_offset < rb->file_offset) return -1;
    if (ra->file_offset > rb->file_offset) return  1;
    return 0;
}

int braid_uring_submit_coalesced(
    braid_uring_t        *u,
    const braid_io_req_t *reqs,
    uint32_t               count,
    uint8_t               *staging_base,
    size_t                 staging_cap,
    uint32_t               fixed_buf_idx,
    bool                   use_odirect,
    size_t                *out_dst_offsets,
    uint32_t              *out_coalesced_ops)
{
    if (!u || !reqs || !staging_base || !out_dst_offsets || count == 0) return 0;

    sort_req_t stack_sorted[256];
    sort_req_t *sorted = (count <= 256) ? stack_sorted : malloc(count * sizeof(sort_req_t));
    if (!sorted) return -1;

    for (uint32_t i = 0; i < count; i++) {
        sorted[i].file_offset = reqs[i].file_offset;
        sorted[i].byte_size   = reqs[i].byte_size;
        sorted[i].orig_idx    = i;
    }
    if (count > 1) qsort(sorted, count, sizeof(sort_req_t), cmp_sort_req);

    braid_io_req_t stack_ops[256];
    braid_io_req_t *ops = (count <= 256) ? stack_ops : malloc(count * sizeof(braid_io_req_t));
    if (!ops) {
        if (sorted != stack_sorted) free(sorted);
        return -1;
    }

    uint32_t n_ops = 0;
    size_t   stage_cursor = 0;
    uint32_t i = 0;

    while (i < count) {
        uint64_t run_start = sorted[i].file_offset & ~(JKOB_ALIGN - 1ULL);
        uint64_t run_end   = jkob_align_up(sorted[i].file_offset + sorted[i].byte_size, JKOB_ALIGN);
        uint32_t j = i + 1;

        while (j < count) {
            uint64_t next_off = sorted[j].file_offset;
            uint64_t next_end = jkob_align_up(next_off + sorted[j].byte_size, JKOB_ALIGN);
            if (next_off > run_end + BRAID_COALESCE_GAP_MAX) break;
            uint64_t cand_end = (next_end > run_end) ? next_end : run_end;
            if (cand_end - run_start > BRAID_COALESCE_CHUNK_MAX) break;
            run_end = cand_end;
            j++;
        }

        size_t run_bytes = (size_t)(run_end - run_start);
        stage_cursor = (size_t)jkob_align_up(stage_cursor, JKOB_ALIGN);
        if (stage_cursor + run_bytes > staging_cap) {
            fprintf(stderr, "[jaikooo-braid/uring] staging overflow: need %zu > cap %zu\n",
                    stage_cursor + run_bytes, staging_cap);
            if (ops != stack_ops) free(ops);
            if (sorted != stack_sorted) free(sorted);
            return -ENOSPC;
        }

        for (uint32_t k = i; k < j; k++) {
            uint64_t delta = sorted[k].file_offset - run_start;
            out_dst_offsets[sorted[k].orig_idx] = stage_cursor + (size_t)delta;
        }

        ops[n_ops].file_offset = run_start;
        ops[n_ops].byte_size   = (uint32_t)run_bytes;
        ops[n_ops].buf_index   = fixed_buf_idx;
        ops[n_ops].dst_ptr     = staging_base + stage_cursor;
        ops[n_ops].user_tag    = (uint64_t)n_ops;
        n_ops++;

        stage_cursor += run_bytes;
        i = j;
    }

    u->stats.ops_coalesced += (count > n_ops) ? (count - n_ops) : 0;
    int rc = braid_uring_submit_batch(u, ops, n_ops, use_odirect);
    if (out_coalesced_ops) *out_coalesced_ops = n_ops;

    if (ops != stack_ops) free(ops);
    if (sorted != stack_sorted) free(sorted);
    return rc;
}

int braid_uring_poll(braid_uring_t *u) {
    if (!u) return -1;
    uint32_t head = *u->cq_head;
    uint32_t tail = atomic_load_explicit((_Atomic uint32_t *)u->cq_tail, memory_order_acquire);
    uint32_t mask = *u->cq_ring_mask;
    int completed = 0;

    while (head != tail) {
        struct io_uring_cqe *cqe = &u->cqes[head & mask];
        uint32_t eslot = (uint32_t)(cqe->user_data & (BRAID_URING_MAX_INFLIGHT - 1U));
        uint32_t want  = u->expected_len[eslot];
        if (cqe->res < 0 || (want > 0 && (uint32_t)cqe->res < want)) {
            int err = (cqe->res < 0) ? cqe->res : -EIO;
            fprintf(stderr, "[jaikooo-braid/uring] CQE error/short read res=%d want=%u slot=%u\n",
                    cqe->res, want, eslot);
            atomic_store_explicit((_Atomic uint32_t *)u->cq_head, head + 1, memory_order_release);
            if (u->inflight > 0) u->inflight--;
            return err;
        }
        head++;
        completed++;
        if (u->inflight > 0) u->inflight--;
    }
    if (completed > 0) {
        atomic_store_explicit((_Atomic uint32_t *)u->cq_head, head, memory_order_release);
    }
    return completed;
}

int braid_uring_wait(braid_uring_t *u, uint32_t min_complete) {
    if (!u) return -1;
    if (min_complete == 0) min_complete = u->inflight;
    if (min_complete == 0) return 0;
    if (min_complete > u->inflight) min_complete = u->inflight;

    uint64_t t0 = uring_now_ns();
    int total = 0;
    while ((uint32_t)total < min_complete) {
        int got = braid_uring_poll(u);
        if (got < 0) return got;
        total += got;
        if ((uint32_t)total >= min_complete) break;

        uint32_t need = min_complete - (uint32_t)total;
        int r = sys_io_uring_enter(u->ring_fd, 0, need, IORING_ENTER_GETEVENTS);
        if (r < 0 && errno != EINTR) {
            fprintf(stderr, "[jaikooo-braid/uring] wait enter failed: %s\n", strerror(errno));
            return -1;
        }
    }
    u->stats.total_wait_ms += (double)(uring_now_ns() - t0) * 1e-6;
    return total;
}

void braid_uring_get_stats(const braid_uring_t *u, braid_io_stats_t *out) {
    if (!u || !out) return;
    *out = u->stats;
}

void braid_uring_reset_stats(braid_uring_t *u) {
    if (!u) return;
    memset(&u->stats, 0, sizeof(u->stats));
}
