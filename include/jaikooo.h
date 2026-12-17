/*
 * jaikooo — Public C ABI (libjaikooo)
 * Built by Ninmu Labs (London, UK) — Bare-Metal Linux LLM Engine for AMD Strix Halo (gfx1151)
 *
 * Zero ROCm/HIP headers required to include or link against libjaikooo.
 * Embeds compressed gfx1151 GPU kernels directly inside libjaikooo.so / libjaikooo.a.
 */
#ifndef LIBJAIKOOO_PUBLIC_H
#define LIBJAIKOOO_PUBLIC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define JAIKOOO_ABI_VERSION    1
#define JAIKOOO_VERSION_STRING "1.0.0"

#if defined(__GNUC__) || defined(__clang__)
#  define JKO_API __attribute__((visibility("default")))
#else
#  define JKO_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct jko_ctx jko_ctx_t;

typedef struct {
    uint32_t    abi_version;   /* Set to JAIKOOO_ABI_VERSION via jko_config_default() */
    const char *model_path;    /* Path to .jko or .gguf target model (required) */
    const char *draft_path;    /* Optional DFlash2 .gguf path (NULL to disable) */
} jko_config_t;

typedef struct {
    int32_t            max_tokens;        /* Max tokens to generate (default: 256) */
    bool               use_chat_template; /* Wrap prompt in Qwen4 chat template (default: true) */
    bool               enable_thinking;   /* Enable <think> reasoning trace (default: false) */
    const char *const *stop_seqs;         /* Optional array of stop strings (NULL for none) */
    size_t             n_stop_seqs;       /* Number of entries in stop_seqs */
} jko_gen_params_t;

typedef struct {
    int32_t  prompt_tokens;
    int32_t  generated_tokens;
    uint32_t context_pos;
    uint32_t prefix_cached_toks;
    double   prefill_ms;
    double   ttft_ms;
    double   decode_s;
    double   decode_tps;
    double   gpu_ms_per_tok;
    double   eff_gbs;
    double   spec_accept_len;
    uint64_t spec_verify_steps;
    uint64_t spec_accepted_toks;
    double   dflash_draft_ms;
    double   dflash_inject_ms;
    double   load_s;
    double   vram_gib;
    double   rss_mib;
    double   watts;
    bool     is_jko;
    bool     dflash2_active;
    char     model_name[128];
} jko_stats_t;

/* Streaming token callback. Return false to stop generation early. */
typedef bool (*jko_stream_cb_t)(const char *utf8_piece, uint32_t token_id, void *user_data);

JKO_API const char      *jko_version(void);
JKO_API uint32_t         jko_abi_version(void);
JKO_API jko_config_t     jko_config_default(void);
JKO_API jko_gen_params_t jko_gen_params_default(void);

JKO_API jko_ctx_t       *jko_open(const jko_config_t *cfg);
JKO_API void             jko_close(jko_ctx_t *ctx);
JKO_API void             jko_reset(jko_ctx_t *ctx);
JKO_API void             jko_get_stats(const jko_ctx_t *ctx, jko_stats_t *out_stats);

/*
 * Run generation on `prompt`.
 * Returns number of generated tokens (>= 0) on success, or negative error code on failure.
 */
JKO_API int32_t jko_generate(
    jko_ctx_t              *ctx,
    const char             *prompt,
    const jko_gen_params_t *params,
    jko_stream_cb_t         cb,
    void                   *user_data,
    jko_stats_t            *out_stats);

/* Compile a GGUF model to Strix Halo native .jko format. Returns 0 on success. */
JKO_API int32_t jko_compile_jko(const char *in_gguf, const char *out_jko, bool lossless_dense);

/* Live AMD Strix Halo telemetry helpers (safe to call without an open context). */
JKO_API double jko_read_watts(void);
JKO_API double jko_read_rss_mib(void);

#ifdef __cplusplus
}
#endif

#endif /* LIBJAIKOOO_PUBLIC_H */
