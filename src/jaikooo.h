#ifndef JAIKOOO_H
#define JAIKOOO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <time.h>

// Nanosecond monotonic clock helper
static inline uint64_t jko_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

// ---------- HAL: Strix Halo System & Topology ----------

typedef struct {
    bool     has_kfd;
    bool     has_render_node;
    bool     has_xdna_npu;
    uint32_t kfd_gpu_node;
    uint32_t gpu_id;
    uint32_t gfx_target_version; // 110501 == gfx1151
    uint32_t simd_count;
    uint32_t cu_count;
    uint32_t wave_front_size;
    uint32_t lds_kb;
    uint32_t max_gpu_clk_mhz;
    uint32_t cpu_cores;
    uint64_t total_ram_bytes;
    uint64_t vram_carveout_bytes;
    uint64_t ttm_pages_limit;
    int      cwsr_enable;
    bool     memlock_unlimited;
} jko_sysinfo_t;

int  jko_sys_probe(jko_sysinfo_t *info);
void jko_sys_print_doctor(const jko_sysinfo_t *info);

// ---------- HAL: gfx1151 AQL Runtime ----------

typedef struct jko_gpu jko_gpu_t;

typedef struct {
    uint64_t kernel_object;
    uint32_t kernarg_segment_size;
    uint32_t group_segment_size;
    uint32_t private_segment_size;
} jko_kernel_t;

jko_gpu_t *jko_gpu_init(void);
void       jko_gpu_shutdown(jko_gpu_t *gpu);

int   jko_gpu_load_hsaco(jko_gpu_t *gpu, const void *elf_bytes, size_t elf_size);
int   jko_gpu_get_kernel(jko_gpu_t *gpu, const char *symbol_name, jko_kernel_t *out);

void *jko_gpu_alloc_uma(jko_gpu_t *gpu, size_t bytes);
void *jko_gpu_alloc_vram(jko_gpu_t *gpu, size_t bytes);
int   jko_gpu_copy_h2d(jko_gpu_t *gpu, void *dst_vram, const void *src_host, size_t bytes);
int   jko_gpu_copy_d2h(jko_gpu_t *gpu, void *dst_host, const void *src_vram, size_t bytes);
int   jko_gpu_copy_d2d(jko_gpu_t *gpu, void *dst_vram, const void *src_vram, size_t bytes);
void *jko_gpu_alloc_kernarg(jko_gpu_t *gpu, size_t bytes);
void  jko_gpu_free(jko_gpu_t *gpu, void *ptr);

// Zero-copy lock/unlock of host mmap'd memory directly into gfx1151 address space
int   jko_gpu_lock_host(jko_gpu_t *gpu, void *host_ptr, size_t bytes, void **gpu_ptr_out);
void  jko_gpu_unlock_host(jko_gpu_t *gpu, void *host_ptr);

// Synchronous single-kernel AQL doorbell dispatch; returns elapsed GPU+doorbell ns
int jko_gpu_dispatch_sync(
    jko_gpu_t          *gpu,
    const jko_kernel_t *kernel,
    const void         *kernarg,
    uint32_t            grid_x,
    uint32_t            workgroup_x,
    uint64_t           *out_elapsed_ns);

// Zero-CPU-wake AQL ring chaining: enqueue hundreds of kernels, ring doorbell ONCE!
void jko_gpu_enqueue_ex(
    jko_gpu_t          *gpu,
    const jko_kernel_t *kernel,
    const void         *kernarg_src,
    size_t              kernarg_bytes,
    uint32_t            grid_x,
    uint32_t            workgroup_x,
    bool                barrier);

static inline void jko_gpu_enqueue(
    jko_gpu_t          *gpu,
    const jko_kernel_t *kernel,
    const void         *kernarg_src,
    size_t              kernarg_bytes,
    uint32_t            grid_x,
    uint32_t            workgroup_x) {
    jko_gpu_enqueue_ex(gpu, kernel, kernarg_src, kernarg_bytes, grid_x, workgroup_x, true);
}
void jko_gpu_kick(jko_gpu_t *gpu);
void jko_gpu_invalidate_gl2(jko_gpu_t *gpu);
int  jko_gpu_flush_sync(jko_gpu_t *gpu, uint64_t *out_elapsed_ns);

// Run Phase 0 GPU verification + LPDDR5X bandwidth saturation benchmark
int jko_run_phase0_probe(const void *hsaco_bytes, size_t hsaco_size);

// Run Phase 1A live gfx1151 Qwen4-35B-A3B kernel accuracy + bandwidth + JKO weight-translation benchmark
int jko_run_phase1_bench(const char *gguf_path, const void *hsaco_bytes, size_t hsaco_size);

// ---------- Core: Zero-Copy GGUF Parser & Qwen4 Inspector ----------

typedef struct {
    const char *name;
    uint32_t    n_dims;
    uint64_t    dims[4];
    uint32_t    type;
    uint64_t    offset; // byte offset relative to tensor data start
    uint64_t    nbytes;
} jko_gguf_tensor_t;

typedef struct {
    int                fd;
    void              *mmap_base;
    size_t             file_size;
    uint32_t           version;
    uint64_t           n_tensors;
    uint64_t           n_kv;
    size_t             data_offset;
    uint64_t           load_time_ns;

    char               arch[64];
    char               name[128];
    uint32_t           block_count;
    uint32_t           embedding_length;
    uint32_t           context_length;
    uint32_t           head_count;
    uint32_t           head_count_kv;
    uint32_t           expert_count;
    uint32_t           expert_used_count;
    uint32_t           expert_ffn_length;
    uint32_t           ple_ngram_size;
    uint32_t           ple_heads_per_ngram;
    uint32_t           ple_embd_len;
    uint64_t           ple_multipliers[8];
    // Inkling 2 Mini (inkling2_loop) metadata
    uint32_t           loop_start;
    uint32_t           loop_end;
    uint32_t           loop_count;
    uint32_t           loop_gate_rank;
    uint32_t           vocab_unpadded;
    uint32_t           sliding_window;
    uint64_t           ple_head_offsets[32];
    uint64_t           ple_head_vocab_sizes[32];
    uint32_t           ple_head_count;

    jko_gguf_tensor_t *tensors;
} jko_gguf_t;

int  jko_gguf_open(const char *path, jko_gguf_t *g);
void jko_gguf_close(jko_gguf_t *g);
const jko_gguf_tensor_t *jko_gguf_find_tensor(const jko_gguf_t *g, const char *name);
void jko_gguf_print_report(const jko_gguf_t *g, const char *path);

// ---------- Zen 5 AVX-512 Microkernels ----------

// Zero-GPU-cost Qwen4 3-gram PLE IQ4_NL lookup directly from mmap'd unified RAM.
// Outputs float32[ple_heads * 128] (e.g., 16 * 128 = 2048 floats or 8 * 128).
int jko_ple_lookup_iq4_nl_avx512(
    const uint8_t  *ple_table_base,
    uint64_t        table_rows,
    const uint32_t *token_history, // [t_{i-2}, t_{i-1}, t_i]
    const uint64_t *multipliers,
    const uint64_t *head_offsets,
    const uint64_t *head_vocab_sizes,
    uint32_t        ngram_size,
    uint32_t        heads_per_ngram,
    float          *out_vec);

void jko_bench_ple_lookup(const jko_gguf_t *g, const jko_gguf_t *ple_shard);

// ---------- Core: Qwen4 BPE Tokenizer ----------

typedef struct jko_tokenizer jko_tokenizer_t;

jko_tokenizer_t *jko_tokenizer_load_gguf(const jko_gguf_t *g);
void             jko_tokenizer_free(jko_tokenizer_t *t);
int              jko_tokenizer_encode_ex(const jko_tokenizer_t *t, const char *text, uint32_t *out, int max_out, bool parse_special);
int              jko_tokenizer_encode_strict(const jko_tokenizer_t *t, const char *text, uint32_t *out, int max_out, bool parse_special);
int              jko_tokenizer_encode_literal(const jko_tokenizer_t *t, const char *text, uint32_t *out, int max_out);
int              jko_tokenizer_encode(const jko_tokenizer_t *t, const char *text, uint32_t *out, int max_out);
int              jko_tokenizer_decode(const jko_tokenizer_t *t, uint32_t id, char *buf, size_t buf_sz);
uint32_t         jko_tokenizer_lookup_special(const jko_tokenizer_t *t, const char *token_str);
bool             jko_tokenizer_is_control(const jko_tokenizer_t *t, uint32_t id);
int              jko_tokenizer_encode_chat_prompt(const jko_tokenizer_t *t, bool inkling, bool enable_thinking,
                                                  const char *user_prompt, uint32_t *out, int max_out);
uint32_t         jko_tok_eos(const jko_tokenizer_t *t);
uint32_t         jko_tok_im_start(const jko_tokenizer_t *t);
uint32_t         jko_tok_im_end(const jko_tokenizer_t *t);
uint32_t         jko_tok_think_start(const jko_tokenizer_t *t);
uint32_t         jko_tok_think_end(const jko_tokenizer_t *t);

// ---------- Core: Native .jko (JKO1) Strix Halo Format & Offline Compiler ----------

#define JKO_MAGIC "JKO1"
#define JKO_FMT_RAW           0 // Verbatim GGML tensor bytes
#define JKO_FMT_I4R128_SPLIT  1 // Pre-swizzled split-stream: 64B-aligned nibbles + separate FP16 scales
                                // (for MoE experts: lossless repack; for dense Q8_0: input-rotated FWHT-128 + su!)
#define JKO_FMT_F16           2 // Lossless F32 -> FP16 compressed tensor (e.g., MoE routers: 2x less BW!)
#define JKO_FMT_Q8_SOA        3 // 100%-lossless 256B-aligned Planar SoA Q8_0: int8 qs[N, K] + half d[N, K/32]
#define JKO_FMT_Q8_128        4 // Per-128-elem Planar SoA Q8: int8 qs[N, K] + half d[N, K/128] (4x fewer WMMA scales)

typedef struct {
    char     magic[4];           // "JKO1"
    uint32_t version;            // 1
    uint32_t n_tensors;
    uint32_t flags;
    uint64_t data_offset;        // 2 MiB aligned start of tensor payload
    uint64_t total_payload_bytes;
    char     source_gguf[512];   // Path to source GGUF (for 11.5 GiB CPU-only PLE & BPE tokenizer!)
    char     arch[64];
} jko_file_header_t;

typedef struct {
    char     name[64];
    uint32_t jko_fmt;            // JKO_FMT_RAW or JKO_FMT_I4R128_SPLIT
    uint32_t orig_ggml_type;
    uint32_t n_dims;
    uint32_t pad0;
    uint64_t dims[4];
    uint64_t data_off;           // relative to header.data_offset (for SPLIT: nibbles offset)
    uint64_t data_bytes;         // nibbles bytes (or raw bytes)
    uint64_t scale_off;          // relative to header.data_offset (SPLIT only)
    uint64_t scale_bytes;
    uint64_t su_off;             // relative to header.data_offset (dense input-rotated SPLIT only; UINT64_MAX if none)
    uint64_t su_bytes;
} jko_tensor_entry_t;

typedef struct {
    int                 fd;
    void               *mmap_base;
    size_t              file_size;
    jko_file_header_t   hdr;
    const jko_tensor_entry_t *entries;
} jko_file_t;

int  jko_compile_gguf_to_jko(const char *in_gguf, const char *out_jko, bool quantize_dense);
int  jko_compile_gguf_to_jko_ex(const char *in_gguf, const char *out_jko, int dense_mode); // 0=lossless, 1=hybrid-gdn, 2=all-dense
int  jko_file_open(const char *path, jko_file_t *jf);
void jko_file_close(jko_file_t *jf);
const jko_tensor_entry_t *jko_file_find(const jko_file_t *jf, const char *name);

// ---------- Core: Reusable Qwen4-35B-A3B + DFlash2 Engine API ----------

typedef struct jko_engine  jko_engine_t;
enum { JKO_ARCH_QWEN4 = 0, JKO_ARCH_INKLING2 = 1 };
bool jko_engine_is_inkling2(const jko_engine_t *eng);
typedef struct jko_dflash2 jko_dflash2_t;

typedef struct {
    int      prompt_tokens;
    int      generated_tokens;
    uint32_t context_pos;
    uint32_t prefix_cached_toks;
    double   prefill_ms;
    double   ttft_ms;
    double   decode_s;
    double   decode_tps;
    double   gpu_ms_per_tok;
    double   eff_gbs;
    double   spec_accept_len; // AL (1.0 when speculative off)
    uint64_t spec_verify_steps;
    uint64_t spec_accepted_toks;
    double   dflash_draft_ms; // avg ms/step for DFlash2 draft
    double   dflash_inject_ms;// avg ms/step for DFlash2 inject
    double   load_s;
    double   vram_gib;
    double   rss_mib;
    double   watts;
    uint32_t max_ctx;
    uint32_t max_sessions;
    uint32_t kv_pages_used;
    uint32_t kv_pages_total;
    bool     is_jko;
    bool     dflash2_active;
    bool     vision_active;
    char     model_name[128];
    bool     context_exhausted;
} jko_gen_stats_t;

// Fix 8: Full Stochastic Sampling & Stop Sequence Configuration
typedef struct {
    float    temperature;    // 0.0f = exact greedy GPU argmax + DFlash2 fast path
    float    top_p;          // 1.0f = disabled, (0, 1) = nucleus sampling
    float    min_p;          // 0.0f = disabled, (0, 1) = min-p cutoff
    int      top_k;          // <=0 = default 40 (capped at 64)
    float    repeat_penalty; // 1.0f = disabled, >1.0f = penalize last 64 tokens
    uint64_t seed;           // 0 = wall-clock seed, non-zero = deterministic xorshift64*
    int      n_stop;         // 0..4 stop sequences
    char     stop[4][32];
} jko_sample_params_t;

typedef struct {
    const jko_sample_params_t *sample_params; // NULL -> use engine default sample_cfg
    const char                *json_schema;   // NULL -> unconstrained; non-NULL -> bound strictly under generation lock
    const float               *vis_embeds;    // NULL -> no image
    uint32_t                   vis_n_tokens;  // 0 -> no image
    bool                       stateless;     // true -> skip KV prefix reuse before & clear session KV after under lock
} jko_req_opts_t;

void     jko_engine_set_sample_params(jko_engine_t *eng, const jko_sample_params_t *sp);
int      jko_engine_set_json_schema(jko_engine_t *eng, const char *schema_json);
int      jko_validate_json_schema(const char *schema_json);
const jko_tokenizer_t *jko_engine_get_tokenizer(const jko_engine_t *eng);
uint32_t jko_engine_max_ctx(const jko_engine_t *eng);
uint32_t jko_sample_logits(float *logits, uint32_t vocab, const uint32_t *recent, uint32_t n_recent,
                           const jko_sample_params_t *sp, uint64_t *rng_state);

// Streaming callback: return false to cancel generation early
typedef bool (*jko_token_cb_t)(const char *utf8_piece, uint32_t tok_id, void *user_data);

// Inkling 2 Mini (inkling2_loop) native gfx1151 engine entrypoints
jko_engine_t *jko_ink_open_ex(
    const char *model_path, const char *draft_path,
    const void *gemv_hsaco, size_t gemv_sz,
    const void *ops_hsaco,  size_t ops_sz,
    uint32_t max_ctx, uint32_t max_sessions);
void jko_ink_close(jko_engine_t *eng);
void jko_ink_reset(jko_engine_t *eng);
void jko_ink_reset_session(jko_engine_t *eng, const char *session_id);
void jko_ink_get_stats(const jko_engine_t *eng, jko_gen_stats_t *out);
int  jko_ink_sessions_json(jko_engine_t *eng, char *out, size_t out_sz);
void jko_ink_set_sample_params(jko_engine_t *eng, const jko_sample_params_t *sp);
int  jko_ink_set_json_schema(jko_engine_t *eng, const char *schema_json);
const jko_tokenizer_t *jko_ink_get_tokenizer(const jko_engine_t *eng);
uint32_t jko_ink_max_ctx(const jko_engine_t *eng);
int  jko_ink_generate_tokens_ex(
    jko_engine_t *eng, const char *session_id, const uint32_t *prompt_toks, int n_prompt,
    int max_tokens, const jko_req_opts_t *opts,
    jko_token_cb_t cb, void *cb_user, jko_gen_stats_t *out_stats);
int  jko_ink_submit_tokens_ex(
    jko_engine_t *eng, const char *session_id, const uint32_t *prompt_toks, int n_prompt,
    int max_tokens, const jko_req_opts_t *opts,
    jko_token_cb_t cb, void *cb_user, jko_gen_stats_t *out_stats);
int  jko_ink_generate_session(
    jko_engine_t *eng, const char *session_id, const char *prompt,
    int max_tokens, bool use_chat_template, bool enable_thinking,
    jko_token_cb_t cb, void *cb_user, jko_gen_stats_t *out_stats);
int  jko_ink_submit_request(
    jko_engine_t *eng, const char *session_id, const char *prompt,
    int max_tokens, bool use_chat_template, bool enable_thinking,
    jko_token_cb_t cb, void *cb_user, jko_gen_stats_t *out_stats);

jko_engine_t *jko_engine_open_ex(
    const char *model_path,
    const char *draft_gguf_path, // NULL to disable DFlash2
    const void *gemv_hsaco, size_t gemv_hsaco_sz,
    const void *ops_hsaco,  size_t ops_hsaco_sz,
    uint32_t    max_ctx,         // 0 = default 131072 (128K), up to 262144 (256K)
    uint32_t    max_sessions);   // 0/1 = single session, up to 4 concurrent sessions

jko_engine_t *jko_engine_open(
    const char *model_path,
    const char *draft_gguf_path, // NULL to disable DFlash2
    const void *gemv_hsaco, size_t gemv_hsaco_sz,
    const void *ops_hsaco,  size_t ops_hsaco_sz);

void jko_engine_close(jko_engine_t *eng);
void jko_engine_reset(jko_engine_t *eng);
void jko_engine_reset_session(jko_engine_t *eng, const char *session_id);
void jko_engine_get_stats(const jko_engine_t *eng, jko_gen_stats_t *out);
int  jko_engine_sessions_json(jko_engine_t *eng, char *out, size_t out_sz);

int jko_engine_generate_tokens_ex(
    jko_engine_t         *eng,
    const char           *session_id,
    const uint32_t       *prompt_toks,
    int                   n_prompt,
    int                   max_tokens,
    const jko_req_opts_t *opts,
    jko_token_cb_t        cb,
    void                 *cb_user,
    jko_gen_stats_t      *out_stats);

int jko_engine_submit_tokens_ex(
    jko_engine_t         *eng,
    const char           *session_id,
    const uint32_t       *prompt_toks,
    int                   n_prompt,
    int                   max_tokens,
    const jko_req_opts_t *opts,
    jko_token_cb_t        cb,
    void                 *cb_user,
    jko_gen_stats_t      *out_stats);

int jko_engine_generate_session(
    jko_engine_t    *eng,
    const char      *session_id, // NULL or "" -> default session slot 0
    const char      *prompt,
    int              max_tokens,
    bool             use_chat_template,
    bool             enable_thinking,
    jko_token_cb_t   cb,
    void            *cb_user,
    jko_gen_stats_t *out_stats);

// Track C1: Continuous-Batched Multi-Session submission (0.00% S=1 bypass, GPU-batched S=2..8!)
int jko_engine_submit_request(
    jko_engine_t    *eng,
    const char      *session_id,
    const char      *prompt,
    int              max_tokens,
    bool             use_chat_template,
    bool             enable_thinking,
    jko_token_cb_t   cb,
    void            *cb_user,
    jko_gen_stats_t *out_stats);

int jko_engine_generate(
    jko_engine_t    *eng,
    const char      *prompt,
    int              max_tokens,
    bool             use_chat_template,
    bool             enable_thinking,
    jko_token_cb_t   cb,
    void            *cb_user,
    jko_gen_stats_t *out_stats);

int jko_qwen4_run(
    const char *model_path,
    const char *draft_path,
    const char *prompt,
    int         max_tokens,
    bool        use_chat_template,
    bool        enable_thinking,
    const void *gemv_hsaco, size_t gemv_hsaco_sz,
    const void *ops_hsaco,  size_t ops_hsaco_sz);

// ---------- Core: DFlash2 Speculative Drafter ----------

jko_dflash2_t *jko_dflash2_open(
    const char *dflash_gguf_path, jko_gpu_t *gpu,
    const uint8_t *target_tok_embd_mmap, void *target_output_w);
void           jko_dflash2_close(jko_dflash2_t *df);
void           jko_dflash2_reset(jko_dflash2_t *df);
void           jko_dflash2_truncate(jko_dflash2_t *df, uint32_t new_ctx_len);
// Track C6: Per-session resident 10 MiB SWA KV pools (0 D2D swaps) + single-flush multi-session draft!
int            jko_dflash2_set_sessions(jko_dflash2_t *df, uint32_t max_sessions);
void           jko_dflash2_select_session(jko_dflash2_t *df, uint32_t sid);
void           jko_dflash2_inject_and_draft_multi(
    jko_dflash2_t *df, uint32_t S,
    const uint32_t *sids, const float *const *inj_taps, const uint32_t *inj_starts, const uint32_t *inj_Bs,
    const uint32_t *anchor_toks, const uint32_t *anchor_pos, const int *max_drafts,
    uint32_t out_toks[][8], float out_probs[][8], int *out_ndrafts);
size_t         jko_dflash2_kv_bytes(const jko_dflash2_t *df);
void          *jko_dflash2_kv_vram_ptr(jko_dflash2_t *df);
// Inject fused 5-layer target features (B * 10240 floats) for committed positions [start_pos .. start_pos+B-1]
void           jko_dflash2_inject(jko_dflash2_t *df, const float *target_taps_10240, uint32_t pos);
void           jko_dflash2_inject_batch(jko_dflash2_t *df, const float *target_taps_batch, uint32_t start_pos, uint32_t B);
// Track A2/B1: Zero-copy VRAM-direct inject for ANY B (1..2048) in ONE single AQL flush!
void           jko_dflash2_inject_vram(jko_dflash2_t *df, const float *vram_taps_batch, uint32_t start_pos, uint32_t B);
// Track B10: Zero-copy split VRAM-direct inject for DDTree Branch-B commits ([0] + [bs .. bs+B-2])
void           jko_dflash2_inject_vram_split(jko_dflash2_t *df, const float *vram_taps_batch, uint32_t start_pos, uint32_t B, uint32_t branch_split);
void           jko_dflash2_enqueue_inject_split(jko_dflash2_t *df, const float *vram_taps_batch, uint32_t start_pos, uint32_t B, uint32_t branch_split);
int            jko_prompt_lookup_suf(const uint32_t *hist, uint32_t hist_len, const uint32_t *suf_buf, int suf_len, uint32_t eos_id, uint32_t im_end_id, uint32_t *out_draft, int max_draft, int l_min);
// Track B1/B5/B10: Fused single-flush inject + draft + direct-UMA Top-16 + optional Branch-B tree rollout!
int            jko_dflash2_inject_and_draft(
    jko_dflash2_t *df, const float *vram_taps_batch, uint32_t inj_start, uint32_t inj_B,
    uint32_t anchor_tok, uint32_t anchor_pos, uint32_t *out_draft_toks, float *out_draft_probs, int max_draft);
int            jko_dflash2_inject_and_draft_tree(
    jko_dflash2_t *df, const float *vram_taps_batch, uint32_t inj_start, uint32_t inj_B, uint32_t inj_bs,
    uint32_t anchor_tok, uint32_t anchor_pos,
    uint32_t *out_draft_a, float *out_probs_a, int max_draft,
    uint32_t *out_draft_b, float *out_probs_b, int max_b, int *out_n_b);
// Draft up to 7 continuation tokens starting from `anchor_tok` at `anchor_pos`
int            jko_dflash2_draft(jko_dflash2_t *df, uint32_t anchor_tok, uint32_t anchor_pos, uint32_t *out_draft_toks, int max_draft);
void           jko_dflash2_get_timing(const jko_dflash2_t *df, double *out_draft_ms, double *out_inject_ms);
void           jko_dflash2_reset_timing(jko_dflash2_t *df);

// ---------- Core: Optional Vision Encoder (--mmproj Qwen-VL / CLIP ViT, 0 B when unused) ----------

typedef struct jko_vision jko_vision_t;

typedef bool (*jko_vis_gemm_fn)(void *ctx, const void *w_ptr, bool is_f16,
                                const float *x, uint32_t M, uint32_t K, uint32_t N, float *y);
void          jko_vision_set_gpu_gemm(jko_vision_t *v, jko_vis_gemm_fn fn, void *ctx);
jko_vision_t *jko_vision_open(const char *mmproj_gguf_path);
void          jko_vision_close(jko_vision_t *v);
uint32_t      jko_vision_proj_dim(const jko_vision_t *v);
int           jko_vision_decode_base64(const char *b64, size_t b64_len, uint8_t *out, size_t out_cap);
int           jko_vision_decode_image(const uint8_t *data, size_t len, uint32_t *out_w, uint32_t *out_h, uint8_t **out_rgb);
int           jko_vision_encode_rgb(
    const jko_vision_t *v,
    const uint8_t      *rgb,
    uint32_t            w,
    uint32_t            h,
    uint32_t           *out_n_tokens,
    float             **out_embeds);

int           jko_engine_attach_mmproj(jko_engine_t *eng, const char *mmproj_gguf_path);
const jko_vision_t *jko_engine_get_vision(const jko_engine_t *eng);
int           jko_engine_encode_vision_rgb(jko_engine_t *eng, const uint8_t *rgb, uint32_t w, uint32_t h,
                                           uint32_t *out_n_tokens, float **out_embeds);
void          jko_engine_set_pending_image(jko_engine_t *eng, const float *embeds, uint32_t n_tokens);

// ---------- Server & Linux UI ----------

int jko_serve_http(jko_engine_t *eng, const char *bind_addr, int port, const char *web_html, size_t web_html_len, const char *telemetry_log_path);
int jko_serve_http_ex(jko_engine_t *eng, const char *bind_addr, int port, const char *web_html, size_t web_html_len, const char *telemetry_log_path, const char *auth_token_file, bool stateless);
int jko_serve_http_validate_auth_file(const char *auth_token_file);
int jko_serve_http_bound_port(void);
void jko_serve_http_stop(void);
int jko_run_tui(jko_engine_t *eng, bool enable_thinking);

// Read live AMD Strix Halo package power (Watts) and process OS RAM RSS (MiB)
double jko_sys_read_watts(void);
double jko_sys_read_rss_mib(void);

// ---------- Embedded Compressed Assets (gfx1151 HSACOs + Web UI) ----------

typedef struct {
    uint8_t       *raw_buf;
    const uint8_t *phase0_hsaco; size_t phase0_sz;
    const uint8_t *gemv_hsaco;   size_t gemv_sz;
    const uint8_t *ops_hsaco;    size_t ops_sz;
    const char    *web_html;     size_t web_html_sz;
} jko_assets_t;

int  jko_assets_unpack(jko_assets_t *out);
void jko_assets_free(jko_assets_t *a);

#endif // JAIKOOO_H
