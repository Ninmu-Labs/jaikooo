#ifndef JKO_NANO_ENGINE_H
#define JKO_NANO_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NANO_MAX_LAYERS     40
#define NANO_D_MODEL        3072
#define NANO_N_STREAMS      3
#define NANO_VOCAB          262144
#define NANO_N_HEAD         16
#define NANO_HEAD_DIM       256
#define NANO_IDX_HEADS      4
#define NANO_IDX_DIM        128
#define NANO_IDX_TOPK       2048
#define NANO_GDP_HEADS      24
#define NANO_GDP_D_STATE    128
#define NANO_GDP_V_DIM      64
#define NANO_GDP_INNER      1536
#define NANO_GDP_R          3
#define NANO_GDP_CONV_K     4
#define NANO_GDP_CHANNELS   16896
#define NANO_N_EXPERTS      512
#define NANO_TOP_K          10
#define NANO_MOE_LATENT     768
#define NANO_MOE_FF         4096
#define NANO_DENSE_FF       12288

// Dense trunk quantization modes (MoE experts always remain 100% lossless MXFP4!)
enum {
    NANO_TRUNK_Q8     = 0, // 100% lossless stock Q8_0 trunk + Q8_0 LM head
    NANO_TRUNK_I4     = 1, // FWHT-128 I4R128 4-bit dense trunk + lossless Q8_0 LM head
    NANO_TRUNK_I4_ALL = 2, // FWHT-128 I4R128 4-bit dense trunk + I4R128 LM head (max speed!)
};

typedef struct nano_engine nano_engine_t;

typedef struct {
    uint32_t max_ctx;         // Default 32768
    uint32_t max_batch;       // Default 128 (prefill WMMA + grouped MoE!)
    uint32_t max_sessions;    // 1..8 concurrent sessions
    int      trunk_mode;      // NANO_TRUNK_Q8 / I4 / I4_ALL
    bool     use_f16_router;  // Convert F32 routers -> F16 (2x faster, lossless)
    bool     enable_mtp;      // Load MTP draft head if mtp_path provided
    bool     enable_plu;      // Enable prompt-lookup n-gram drafting
    int      mtp_steps;       // 1..3 autoregressive MTP draft steps
    int      mtp_shortlist;   // 32768 default (auto-expands to 262144 if rare token seen)
    int      plu_max_draft;   // Max n-gram draft tokens (default 7)
    uint32_t tp_world;        // 1 (single node) or 2 (2-node USB4 TP=2)
    uint32_t tp_rank;         // 0 (leader) or 1 (worker)
    uint32_t tp_wire_mode;    // 0=fp32 (exact), 1=bf16, 2=q8
    const char *tp_peer;      // Rank 0 bind addr:port or Rank 1 peer addr:port
} nano_config_t;

typedef struct {
    int      prompt_tokens;
    int      prefix_cached_toks;// Prefix KV+GDP tokens reused from checkpoint cache
    int      generated_tokens;
    double   load_s;
    double   prefill_ms;
    double   prefill_tps;
    double   decode_s;
    double   decode_tps;
    double   spec_accept_len;   // Inclusive: actual emitted tokens / ALL decode rounds (incl. B=1)
    uint64_t spec_steps;        // Total decode rounds (spec + B=1 fallback)
    uint64_t spec_accepted;     // Total verified draft tokens accepted (excluding bonus)
    uint64_t spec_drafted;      // Total draft tokens submitted to verifier
    uint64_t mtp_calls;         // Total MTP forward calls (draft steps)
    uint64_t plu_rounds;        // Rounds using suffix/PLU (including MTP->Suffix chains)
    uint64_t mtp_pos_att[4];    // Per-step MTP attempts (steps 0..3)
    uint64_t mtp_pos_acc[4];    // Per-step MTP accepts  (steps 0..3)
    double   watts;
    double   rss_mib;
    double   gpu_gib;
    bool     hit_eos;
    bool     context_exhausted;
} nano_stats_t;

typedef struct {
    float    temperature;
    float    top_p;
    int      top_k;
    float    repeat_penalty;
    uint64_t seed;
} nano_sample_t;

typedef bool (*nano_tok_cb_t)(const char *utf8, uint32_t tok_id, void *user);

int  nano_assets_unpack(uint8_t **out_hsaco, size_t *out_sz);

nano_engine_t *nano_open(const char *gguf_path, const char *mtp_path, const nano_config_t *cfg);
void           nano_close(nano_engine_t *e);
void           nano_reset(nano_engine_t *e);
void           nano_sessions_reset(nano_engine_t *e);
const char    *nano_model_name(const nano_engine_t *e);
uint32_t       nano_max_ctx(const nano_engine_t *e);
bool           nano_has_mtp(const nano_engine_t *e);

int      nano_encode(const nano_engine_t *e, const char *text, bool add_bos, uint32_t *out, int max_out);
int      nano_encode_plain(const nano_engine_t *e, const char *text, uint32_t *out, int max_out);
int      nano_decode(const nano_engine_t *e, uint32_t tok_id, char *buf, size_t buf_sz);
uint32_t nano_eos_id(const nano_engine_t *e);
uint32_t nano_bos_id(const nano_engine_t *e);

int nano_forward(nano_engine_t *e, const uint32_t *tokens, uint32_t B, bool compute_logits, uint32_t *out_greedy);
int nano_verify_oracle(nano_engine_t *e, const uint32_t *tokens, uint32_t B);
int nano_profile_batches(nano_engine_t *e);
void nano_set_spec(nano_engine_t *e, bool enable_mtp, bool enable_plu);

int nano_generate(
    nano_engine_t       *e,
    const uint32_t      *prompt_toks,
    uint32_t             n_prompt,
    int                  max_tokens,
    const nano_sample_t *sp,
    nano_tok_cb_t        cb,
    void                *cb_user,
    nano_stats_t        *out_stats);

int nano_generate_cached(
    nano_engine_t       *e,
    const uint32_t      *prompt_toks,
    uint32_t             n_prompt,
    uint32_t             ckpt_hint_pos,
    int                  max_tokens,
    const nano_sample_t *sp,
    nano_tok_cb_t        cb,
    void                *cb_user,
    nano_stats_t        *out_stats);

// Concurrent multi-session continuous-batching benchmark (S = 1..8)
int nano_bench_concurrent(
    nano_engine_t  *e,
    uint32_t        S,
    const uint32_t *prompt_toks,
    uint32_t        n_prompt,
    int             tg_len,
    double         *out_agg_tps,
    double         *out_user_tps,
    double         *out_watts);

int nano_serve_http(nano_engine_t *e, const char *bind_addr, int port);
int nano_serve_http_ex(nano_engine_t *e, const char *bind_addr, int port, const char *telemetry_jsonl);
int nano_serve_http_auth(nano_engine_t *e, const char *bind_addr, int port, const char *telemetry_jsonl, const char *auth_token_file, bool stateless);
int nano_serve_http_bound_port(void);
void nano_serve_http_stop(void);
int nano_worker_loop(nano_engine_t *e);

#ifdef __cplusplus
}
#endif

#endif // JKO_NANO_ENGINE_H
