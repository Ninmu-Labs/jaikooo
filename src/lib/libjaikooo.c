#include "../include/jaikooo.h"
#include "jaikooo.h"

#include <stdlib.h>
#include <string.h>

struct jko_ctx {
    jko_engine_t *eng;
};

static void copy_stats(const jko_gen_stats_t *src, jko_stats_t *dst) {
    if (!src || !dst) return;
    memset(dst, 0, sizeof(*dst));
    dst->prompt_tokens      = src->prompt_tokens;
    dst->generated_tokens   = src->generated_tokens;
    dst->context_pos        = src->context_pos;
    dst->prefix_cached_toks = src->prefix_cached_toks;
    dst->prefill_ms         = src->prefill_ms;
    dst->ttft_ms            = src->ttft_ms;
    dst->decode_s           = src->decode_s;
    dst->decode_tps         = src->decode_tps;
    dst->gpu_ms_per_tok     = src->gpu_ms_per_tok;
    dst->eff_gbs            = src->eff_gbs;
    dst->spec_accept_len    = src->spec_accept_len;
    dst->spec_verify_steps  = src->spec_verify_steps;
    dst->spec_accepted_toks = src->spec_accepted_toks;
    dst->dflash_draft_ms    = src->dflash_draft_ms;
    dst->dflash_inject_ms   = src->dflash_inject_ms;
    dst->load_s             = src->load_s;
    dst->vram_gib           = src->vram_gib;
    dst->rss_mib            = src->rss_mib;
    dst->watts              = src->watts;
    dst->is_jko             = src->is_jko;
    dst->dflash2_active     = src->dflash2_active;
    memcpy(dst->model_name, src->model_name, sizeof(dst->model_name));
}

typedef struct {
    jko_stream_cb_t    user_cb;
    void              *user_data;
    const char *const *stop_seqs;
    size_t             n_stop_seqs;
    char               tail[256];
    size_t             tail_len;
} lib_stop_wrap_t;

static bool lib_stop_cb(const char *piece, uint32_t tok_id, void *arg) {
    lib_stop_wrap_t *w = (lib_stop_wrap_t *)arg;
    if (w->n_stop_seqs > 0 && piece && piece[0]) {
        size_t plen = strlen(piece);
        if (plen >= sizeof(w->tail) - 1) {
            memcpy(w->tail, piece + plen - (sizeof(w->tail) - 1), sizeof(w->tail) - 1);
            w->tail_len = sizeof(w->tail) - 1;
        } else {
            if (w->tail_len + plen >= sizeof(w->tail)) {
                size_t keep = sizeof(w->tail) - 1 - plen;
                memmove(w->tail, w->tail + (w->tail_len - keep), keep);
                w->tail_len = keep;
            }
            memcpy(w->tail + w->tail_len, piece, plen);
            w->tail_len += plen;
        }
        w->tail[w->tail_len] = '\0';
        for (size_t i = 0; i < w->n_stop_seqs; i++) {
            const char *s = w->stop_seqs[i];
            if (s && s[0] && strstr(w->tail, s) != NULL) {
                return false;
            }
        }
    }
    if (w->user_cb) return w->user_cb(piece, tok_id, w->user_data);
    return true;
}

JKO_API const char *jko_version(void) {
    return JAIKOOO_VERSION_STRING;
}

JKO_API uint32_t jko_abi_version(void) {
    return JAIKOOO_ABI_VERSION;
}

JKO_API jko_config_t jko_config_default(void) {
    jko_config_t cfg = {
        .abi_version = JAIKOOO_ABI_VERSION,
        .model_path  = NULL,
        .draft_path  = NULL,
    };
    return cfg;
}

JKO_API jko_gen_params_t jko_gen_params_default(void) {
    jko_gen_params_t p = {
        .max_tokens        = 256,
        .use_chat_template = true,
        .enable_thinking   = false,
        .stop_seqs         = NULL,
        .n_stop_seqs       = 0,
    };
    return p;
}

JKO_API jko_ctx_t *jko_open(const jko_config_t *cfg) {
    if (!cfg || !cfg->model_path || !cfg->model_path[0]) return NULL;
    if (cfg->abi_version != 0 && cfg->abi_version != JAIKOOO_ABI_VERSION) return NULL;
    jko_ctx_t *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->eng = jko_engine_open(cfg->model_path, cfg->draft_path, NULL, 0, NULL, 0);
    if (!ctx->eng) {
        free(ctx);
        return NULL;
    }
    return ctx;
}

JKO_API void jko_close(jko_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->eng) jko_engine_close(ctx->eng);
    free(ctx);
}

JKO_API void jko_reset(jko_ctx_t *ctx) {
    if (ctx && ctx->eng) jko_engine_reset_session(ctx->eng, "*");
}

JKO_API void jko_get_stats(const jko_ctx_t *ctx, jko_stats_t *out_stats) {
    if (!ctx || !ctx->eng || !out_stats) return;
    jko_gen_stats_t st;
    jko_engine_get_stats(ctx->eng, &st);
    copy_stats(&st, out_stats);
}

JKO_API int32_t jko_generate(
    jko_ctx_t              *ctx,
    const char             *prompt,
    const jko_gen_params_t *params,
    jko_stream_cb_t         cb,
    void                   *user_data,
    jko_stats_t            *out_stats) {

    if (!ctx || !ctx->eng || !prompt) return -1;
    jko_gen_params_t p = params ? *params : jko_gen_params_default();
    if (p.max_tokens <= 0) p.max_tokens = 256;

    jko_gen_stats_t st;
    int rc;
    if (p.stop_seqs && p.n_stop_seqs > 0) {
        lib_stop_wrap_t w = {
            .user_cb     = cb,
            .user_data   = user_data,
            .stop_seqs   = p.stop_seqs,
            .n_stop_seqs = p.n_stop_seqs,
            .tail_len    = 0,
        };
        rc = jko_engine_generate(ctx->eng, prompt, p.max_tokens,
                                 p.use_chat_template, p.enable_thinking,
                                 lib_stop_cb, &w, &st);
    } else {
        rc = jko_engine_generate(ctx->eng, prompt, p.max_tokens,
                                 p.use_chat_template, p.enable_thinking,
                                 cb, user_data, &st);
    }
    if (out_stats) copy_stats(&st, out_stats);
    return (int32_t)rc;
}

JKO_API int32_t jko_compile_jko(const char *in_gguf, const char *out_jko, bool lossless_dense) {
    if (!in_gguf || !out_jko) return -1;
    return (int32_t)jko_compile_gguf_to_jko(in_gguf, out_jko, !lossless_dense);
}

JKO_API double jko_read_watts(void) {
    return jko_sys_read_watts();
}

JKO_API double jko_read_rss_mib(void) {
    return jko_sys_read_rss_mib();
}
