#pragma once
// jaikooo-braid — Dual-Strix-Halo TP=2 Over Stock TCP / Dual-USB4 Transport
// Ninmu Labs (London, UK) — MIT License

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct braid_tp braid_tp_t;

enum {
    TP_CMD_QUIT             = 0,
    TP_CMD_RESET_KV         = 1,
    TP_CMD_STEP             = 2,
    TP_CMD_STEP_BATCH       = 3,
    TP_CMD_PREFILL_CHUNK    = 4,
    TP_CMD_ROLLBACK_KV      = 5,
    TP_CMD_COMMIT_TREE5     = 6,
    TP_CMD_ROLLBACK_COPY_KV = 7,
    TP_CMD_DSPARK_DRAFT     = 8,
    TP_CMD_DSPARK_INJECT    = 9,
    TP_CMD_SWITCH_SLOT      = 10,
};

typedef struct {
    uint32_t cmd;
    uint32_t pos0;
    uint32_t count;
    uint32_t flags;
    uint32_t extra;             /* e.g. dec_swa_start for CED-140 replay */
    int32_t  toks[32];
} braid_tp_msg_t;

enum {
    TP_WIRE_FP32 = 0,
    TP_WIRE_BF16 = 1,
    TP_WIRE_Q8   = 2,
};

#define TP_Q8_BLK_ELEMS 128ULL
#define TP_Q8_BLK_BYTES 132ULL /* 4B float scale + 128B int8 quants */

// Initialize TP=2 link.
//   rank == 0: listen on bind_or_peer (e.g. "0.0.0.0:19400" or "127.0.0.1:19400") and accept rank 1.
//   rank == 1: connect to bind_or_peer (e.g. "10.0.0.1:19400" or "127.0.0.1:19400").
//   wire_mode: TP_WIRE_FP32 (0), TP_WIRE_BF16 (1), or TP_WIRE_Q8 (2). Env BRAID_TP_WIRE overrides.
braid_tp_t *braid_tp_init(uint32_t rank, uint32_t world, const char *bind_or_peer, uint32_t wire_mode);
void         braid_tp_close(braid_tp_t *tp);
uint32_t     braid_tp_wire_mode(const braid_tp_t *tp);
bool         braid_tp_is_striped(const braid_tp_t *tp);

// Full-duplex AllReduce sum over `n` floats (FP32, BF16, or blockwise Q8_128).
int braid_tp_allreduce_sum(braid_tp_t *tp, float *buf, size_t n);

// Zero-CPU-pack AllReduce when GPU already packed `tx_q8` (n/128 * 132 bytes) into coherent UMA!
int braid_tp_allreduce_prepacked_q8(braid_tp_t *tp, const uint8_t *tx_q8, float *dst_f32, size_t n);

// Async overlapped AllReduce (runs on dedicated comm thread while GPU executes the other half-chunk).
int braid_tp_allreduce_sum_async(braid_tp_t *tp, float *buf, size_t n);
int braid_tp_allreduce_wait(braid_tp_t *tp);

// 8-byte distributed Argmax (higher val wins, lower global_id tie-breaks).
int braid_tp_allreduce_argmax(braid_tp_t *tp, float local_val, int32_t local_global_id, int32_t *out_best_id);

// Single-RTT batched distributed Argmax for B tokens (eliminates B-1 serial RTTs!).
int braid_tp_allreduce_argmax_batch(braid_tp_t *tp, const float *local_vals, const int32_t *local_gids,
                                    int32_t *out_best_ids, uint32_t count);

// Single-RTT 16-byte distributed Top-2 merge (for sharded DSpark tree drafting).
int braid_tp_allreduce_top2(braid_tp_t *tp, const float local_vals[2], const int32_t local_gids[2],
                            float out_vals[2], int32_t out_gids[2]);

// Symmetric full-duplex exchange of `len` bytes between Rank 0 and Rank 1.
int braid_tp_exchange_bytes(braid_tp_t *tp, const void *tx, void *rx, size_t len);

// Rank 0 -> Rank 1 command control channel (+ variable-length payload for B > 32 prefill)
int braid_tp_send_cmd(braid_tp_t *tp, const braid_tp_msg_t *msg);
int braid_tp_recv_cmd(braid_tp_t *tp, braid_tp_msg_t *msg);
int braid_tp_recv_cmd_wait(braid_tp_t *tp, braid_tp_msg_t *msg, int timeout_ms);
int braid_tp_send_bytes(braid_tp_t *tp, const void *buf, size_t len);
int braid_tp_recv_bytes(braid_tp_t *tp, void *buf, size_t len);

// Post-load rendezvous barrier so Rank 0 never starts inference while Rank 1 is still loading.
int braid_tp_barrier(braid_tp_t *tp);

// Telemetry
double braid_tp_comm_ms(const braid_tp_t *tp);
void   braid_tp_reset_stats(braid_tp_t *tp);
