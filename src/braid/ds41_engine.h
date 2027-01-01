#pragma once
// jaikooo-braid — Native Bare-Metal DeepSeek-V4.1-Flash-1017 Engine (3-Tier Strix Halo UMA + io_uring NVMe)
// Ninmu Labs (London, UK) — MIT License

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

typedef struct ds41_engine ds41_engine_t;

typedef struct {
    float    temp;    /* <= 0.0f = exact greedy argmax (default, 0 overhead) */
    float    top_p;   /* nucleus sampling threshold in (0, 1] (default 1.0f) */
    uint32_t top_k;   /* top-k cutoff (0 = disabled) */
    float    min_p;   /* min-p cutoff relative to max prob (0 = disabled) */
    uint64_t seed;    /* PRNG seed (0 = random entropy, >0 = reproducible) */
} ds41_sampler_cfg_t;

typedef struct {
    size_t   vram_expert_gib;   /* Tier 0 static VRAM budget for ultra-hot experts (default 14 GiB) */
    size_t   uma_expert_gib;    /* Tier 1 zero-copy KFD/GTT UMA budget (0 = auto RAM-safe, leaves 12 GiB free) */
    bool     force_uma;         /* Bypass auto RAM-safe clamp on uma_expert_gib */
    uint32_t max_ctx;           /* Max sequence context (default 8192) */
    bool     use_engram;        /* Enable async io_uring NVMe Engram table (default true) */
    bool     use_odirect;       /* Enable O_DIRECT for cold NVMe expert misses (default true) */
    const char *hsaco_path;     /* Path to build/ds41_kernels.hsaco */
    const char *draft_path;     /* Optional DSpark GGUF path for B=2..7 speculative decoding */
    uint32_t draft_k_max;       /* Max draft tokens per step (0=auto: 4 on 1-PC / 6 on TP=2; 1..6 explicit) */
    float    draft_thresh;      /* conf_proj sigmoid threshold (<0 = auto, 0 = fixed draft_k_max) */
    bool     use_tree;          /* Enable 2-branch speculative tree drafting inside B=5 (--tree) */
    bool     no_hot_cache;      /* Ignore/skip persistent ~/.cache/jaikooo-braid/ds41_hot_v1.bin manifest */
    bool     dense_q4;          /* Opt-in custom gfx1151 Q4_A64 (4.50 bpw) dense spine quant (--dense-q4) */
    int32_t  ced_replay;        /* CED bounded decoder replay window (<0 = default 140, 0 = full 40L exact, >0 = last N tok) */
    ds41_sampler_cfg_t sampler; /* Lossless stochastic sampling (temp <= 0 -> exact greedy) */
    uint32_t tp_size;           /* Tensor parallel world size (1 = single PC, 2 = dual Strix Halo TP=2) */
    uint32_t tp_rank;           /* Tensor parallel rank (0 = coordinator, 1 = worker) */
    const char *tp_peer;        /* Rank 0: listen "0.0.0.0:19400"; Rank 1: peer "<ip>:19400" */
    bool     tp_bf16;           /* Use compact BF16 (2B) AllReduce instead of exact FP32 (4B) */
    bool     tp_int8;           /* Use blockwise Q8_128 (1.03B) AllReduce (1.94x smaller than BF16) */
} ds41_config_t;

typedef struct {
    uint32_t prompt_tokens;
    uint32_t gen_tokens;
    uint32_t context_pos;
    uint32_t prefix_cached_toks;
    double   prefill_ms;
    double   ttft_ms;
    double   decode_ms;
    double   prefill_tps;
    double   decode_tps;
    uint64_t expert_hits;
    uint64_t expert_misses;
    uint64_t engram_reads;
    double   nvme_wait_ms;
    double   resident_pct;
    double   vram_gib;
    uint64_t draft_steps;
    uint64_t draft_accepted;
    double   draft_ms;
    uint64_t tree_steps;
    uint64_t tree_b_wins;
    bool     hit_max_tokens;
    bool     context_exhausted;
} ds41_stats_t;

ds41_engine_t *ds41_load(const char *gguf_shard0_or_dir, const ds41_config_t *cfg);
void           ds41_free(ds41_engine_t *e);
void           ds41_reset_kv(ds41_engine_t *e);
void           ds41_set_sampler(ds41_engine_t *e, const ds41_sampler_cfg_t *s);
int            ds41_pack_hot_experts(const char *gguf_shard0_or_dir, size_t max_gib);

// Run one token forward pass at `pos`, returning greedy next token (and filling logits if non-NULL).
int32_t ds41_step(ds41_engine_t *e, int32_t token_id, uint32_t pos, float *out_logits);

// Streaming token callback: return false to abort generation early.
typedef bool (*ds41_stream_cb_t)(const char *piece, size_t len, void *ctx);

// Generate `max_tokens` with optional persistent multi-turn KV (`reset_kv=false`, `*io_pos` updated) and streaming callback.
int ds41_generate_stream(ds41_engine_t *e, const char *prompt, uint32_t max_tokens,
                         bool raw_prompt, bool reset_kv, uint32_t *io_pos,
                         ds41_stream_cb_t cb, void *cb_ctx, ds41_stats_t *out_stats);

// Generate `max_tokens` from raw prompt text (with DeepSeek-V4.1 chat template option) and stream to stdout.
int ds41_generate(ds41_engine_t *e, const char *prompt, uint32_t max_tokens, bool raw_prompt, ds41_stats_t *out_stats);

// Telemetry helpers for OpenAI /health & /v1/models endpoints
const char  *ds41_model_name(const ds41_engine_t *e);
ds41_stats_t ds41_last_stats(const ds41_engine_t *e);
bool         ds41_has_draft(const ds41_engine_t *e);
double       ds41_tp_comm_ms(const ds41_engine_t *e);
uint32_t     ds41_max_ctx(const ds41_engine_t *e);
// Release cached experts when free RAM runs low (returns bytes freed). Call only between session steps.
size_t       ds41_relieve_memory(ds41_engine_t *e);
void         ds41_reset_all_slots(ds41_engine_t *e);

struct jko_tokenizer;
const struct jko_tokenizer *ds41_tokenizer(const ds41_engine_t *e);

// Wave 12D: Multi-session C=1..4 zero-copy KV slot switching + quantum-steppable concurrent generation
#define DS41_MAX_SLOTS 4U
typedef struct ds41_session ds41_session_t;
int             ds41_switch_slot(ds41_engine_t *e, uint32_t slot_id);
ds41_session_t *ds41_session_create(ds41_engine_t *e, uint32_t slot_id, const char *prompt,
                                    uint32_t max_tokens, bool raw_prompt, const ds41_sampler_cfg_t *samp);
ds41_session_t *ds41_session_create_tokens(ds41_engine_t *e, uint32_t slot_id, const uint32_t *prompt_ids,
                                           int n_prompt, uint32_t max_tokens, const ds41_sampler_cfg_t *samp);
int             ds41_session_step(ds41_engine_t *e, ds41_session_t *s, uint32_t quantum_toks,
                                  ds41_stream_cb_t cb, void *cb_ctx);
bool            ds41_session_done(const ds41_session_t *s);
ds41_stats_t    ds41_session_stats(const ds41_session_t *s);
void            ds41_session_free(ds41_session_t *s);

// TP=2 Rank 1 worker event loop (runs until Rank 0 sends TP_CMD_QUIT or disconnects)
int          ds41_tp_worker_loop(ds41_engine_t *e);
