#ifndef JKO_GLIMMER_ENGINE_H
#define JKO_GLIMMER_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GLIM_LAYERS       52
#define GLIM_D_MODEL      6656
#define GLIM_D_FF         19968
#define GLIM_N_HEAD       32
#define GLIM_N_KV         2
#define GLIM_HEAD_DIM     128
#define GLIM_SWA_WIN      2048
#define GLIM_VOCAB        202048
#define GLIM_BOS_TOK      200000
#define GLIM_EOS_TOK      200001
#define GLIM_EOM_TOK      200007
#define GLIM_EOT_TOK      200008
#define GLIM_PAD_TOK      200018
#define GLIM_START_TOK    200022
#define GLIM_MSG_TOK      200023
#define GLIM_MASK_TOK     201818

#define GLIM_DF_LAYERS    5
#define GLIM_DF_N_HEAD    32
#define GLIM_DF_N_KV      8
#define GLIM_DF_BLOCK     16
#define GLIM_DF_SEL_RANK  256
#define GLIM_DF_SEL_TOPK  16

typedef struct glimmer_engine glimmer_engine_t;

typedef struct {
    uint32_t max_ctx;         // Default 32768 (up to 131072+)
    uint32_t max_batch;       // Default 512
    uint32_t max_sessions;    // 1..8
    bool     enable_dflash;   // Load DFlash-2 drafter if draft_path provided
    bool     enable_plu;      // Enable O(1) prompt-lookup suffix/substitution drafter
    int      df_block;        // Draft block size 2..16 (default 16)
    int      df_hot_vocab;    // Hot vocab shortlist for DFlash-2 LM head (default 202048; e.g. 65536)
    int      plu_max_draft;   // Max PLU draft tokens (default 31)
    bool     enable_tree;     // Multi-branch DDTree verification
    float    tree_temp;       // DDTree selector softmax temperature (default 1.0)
    float    tree_ratio;      // Optional multiplier for B=32 expansion
    float    cascade_thresh;  // Two-step DFlash-2 cascade threshold on step-1 expected AL (0=off)
    bool     enable_cascade;  // Two-step DFlash-2 cascade on high confidence
    int      kv_q_mode;       // 0=fp16 (default), 1=q8, 2=q4 global KV
    int      weight_mode;     // 0=g256_f32sc (default exact), 1=g256_f16sc, 2=g256_q8act256
    uint32_t tp_world;        // 1 (single node) or 2 (2-node USB4 TP=2)
    uint32_t tp_rank;         // 0 (leader) or 1 (worker)
    uint32_t tp_wire_mode;    // 0=fp32, 1=bf16, 2=q8
    const char *tp_peer;      // Rank 0 bind addr:port or Rank 1 peer addr:port
} glimmer_config_t;

typedef struct {
    float    temperature;
    float    top_p;
    int      top_k;
    float    repeat_penalty;
    uint64_t seed;
    const uint32_t *stop_ids;
    int      n_stop_ids;
} glimmer_sample_t;

typedef struct {
    int      prompt_tokens;
    int      cached_tokens;
    int      generated_tokens;
    double   prefill_ms;
    double   decode_ms;
    double   prefill_tps;
    double   decode_tps;
    double   ttft_ms;
    double   spec_accept_len;
    uint64_t spec_steps;
    uint64_t spec_drafted;
    uint64_t spec_accepted;
    uint64_t df_calls;
    uint64_t plu_rounds;
    double   df_ms;
    double   verify_ms;
    double   tp_comm_ms;
    double   watts;
    double   gpu_gib;
    double   rss_mib;
    uint64_t greedy_hash;
    bool     hit_eos;
    bool     context_exhausted;
} glimmer_stats_t;

typedef bool (*glimmer_tok_cb_t)(const char *utf8_piece, uint32_t tok_id, void *user);

int               glimmer_assets_unpack(uint8_t **out_hsaco, size_t *out_sz);
glimmer_engine_t *glimmer_open(const char *model_path, const char *draft_path, const glimmer_config_t *cfg);
void              glimmer_close(glimmer_engine_t *e);
void              glimmer_reset(glimmer_engine_t *e);
void              glimmer_reset_all_sessions(glimmer_engine_t *e);
void              glimmer_set_spec(glimmer_engine_t *e, bool enable_dflash, bool enable_plu);

int  glimmer_encode(const glimmer_engine_t *e, const char *text, bool add_bos, uint32_t *out_ids, int max_ids);
int  glimmer_encode_plain(const glimmer_engine_t *e, const char *text, uint32_t *out_ids, int max_ids);
int  glimmer_decode(const glimmer_engine_t *e, uint32_t tok_id, char *out_buf, size_t buf_sz);

int  glimmer_verify_oracle(glimmer_engine_t *e, const uint32_t *tokens, uint32_t B);
int  glimmer_generate(glimmer_engine_t *e, const uint32_t *prompt_toks, uint32_t n_prompt,
                      int max_new_tokens, const glimmer_sample_t *sample,
                      glimmer_tok_cb_t cb, void *cb_user, glimmer_stats_t *out_stats);
int  glimmer_generate_ex(glimmer_engine_t *e, const uint32_t *prompt_toks, uint32_t n_prompt,
                         uint32_t ckpt_hint_pos, int max_new_tokens, const glimmer_sample_t *sample,
                         glimmer_tok_cb_t cb, void *cb_user, glimmer_stats_t *out_stats);

int  glimmer_bench_batch(glimmer_engine_t *e, uint32_t B, int steps, double *out_ms, double *out_tps);
int  glimmer_bench_sessions(glimmer_engine_t *e, uint32_t S, uint32_t prompt_len, int gen_steps,
                            double *out_agg_tps, double *out_ms_step);
int  glimmer_worker_loop(glimmer_engine_t *e);
int  glimmer_run_server(glimmer_engine_t *e, const char *host, int port,
                        const char *model_name, const char *telemetry_jsonl);
int  glimmer_run_server_ex(glimmer_engine_t *e, const char *host, int port,
                           const char *model_name, const char *telemetry_jsonl,
                           const char *auth_token_file, bool stateless);
int  glimmer_server_bound_port(void);
void glimmer_server_stop(void);

double glimmer_read_gpu_gib(const glimmer_engine_t *e);
double glimmer_read_rss_mib(void);
double glimmer_read_watts(void);
uint32_t glimmer_max_ctx(const glimmer_engine_t *e);
uint32_t glimmer_max_sessions(const glimmer_engine_t *e);
bool     glimmer_has_dflash(const glimmer_engine_t *e);

#ifdef __cplusplus
}
#endif

#endif // JKO_GLIMMER_ENGINE_H
