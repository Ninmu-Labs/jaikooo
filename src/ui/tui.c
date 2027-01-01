#include "jaikooo.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
} tui_acc_t;

typedef struct {
    uint32_t *toks;
    int       len;
    int       cap;
} tui_tokvec_t;

static bool tui_push_ctrl(tui_tokvec_t *tv, const jko_tokenizer_t *tok, const char *ctrl) {
    uint32_t id = jko_tokenizer_lookup_special(tok, ctrl);
    if (id != UINT32_MAX) {
        if (tv->len >= tv->cap) return false;
        tv->toks[tv->len++] = id;
        return true;
    }
    int n = jko_tokenizer_encode_strict(tok, ctrl, tv->toks + tv->len, tv->cap - tv->len, false);
    if (n < 0) return false;
    tv->len += n;
    return true;
}

static bool tui_push_lit(tui_tokvec_t *tv, const jko_tokenizer_t *tok, const char *text) {
    if (!text || !text[0]) return true;
    int n = jko_tokenizer_encode_strict(tok, text, tv->toks + tv->len, tv->cap - tv->len, false);
    if (n < 0) return false;
    tv->len += n;
    return true;
}

static bool tui_append_turn(tui_tokvec_t *tv, const jko_tokenizer_t *tok, bool inkling,
                            const char *role, const char *content) {
    if (inkling) {
        const char *rt = !strcmp(role, "assistant") ? "<|message_model|>" : "<|message_user|>";
        return tui_push_ctrl(tv, tok, rt) &&
               tui_push_ctrl(tv, tok, "<|content_text|>") &&
               tui_push_lit(tv, tok, content) &&
               tui_push_ctrl(tv, tok, "<|end_message|>") &&
               (strcmp(role, "assistant") != 0 || tui_push_ctrl(tv, tok, "<|content_model_end_sampling|>"));
    }
    const bool is_asst = !strcmp(role, "assistant");
    return tui_push_ctrl(tv, tok, "<|im_start|>") &&
           tui_push_lit(tv, tok, is_asst ? "assistant\n" : "user\n") &&
           (!is_asst || (tui_push_ctrl(tv, tok, "<think>") && tui_push_ctrl(tv, tok, "</think>"))) &&
           tui_push_lit(tv, tok, content) &&
           tui_push_ctrl(tv, tok, "<|im_end|>") &&
           tui_push_lit(tv, tok, "\n");
}

static bool tui_stream_cb(const char *piece, uint32_t tok_id, void *user) {
    (void)tok_id;
    fputs(piece, stdout);
    fflush(stdout);

    tui_acc_t *a = (tui_acc_t *)user;
    size_t plen = strlen(piece);
    if (a->len + plen + 1 > a->cap) {
        size_t nc = (a->cap ? a->cap * 2 : 4096) + plen;
        char *nb = realloc(a->buf, nc);
        if (!nb) return true;
        a->buf = nb;
        a->cap = nc;
    }
    memcpy(a->buf + a->len, piece, plen);
    a->len += plen;
    a->buf[a->len] = '\0';
    return true;
}

int jko_run_tui(jko_engine_t *eng, bool enable_thinking) {
    const jko_tokenizer_t *tok = jko_engine_get_tokenizer(eng);
    if (!tok) return 1;
    const bool inkling = jko_engine_is_inkling2(eng);
    uint32_t mctx = jko_engine_max_ctx(eng);
    int cap = (mctx > 32) ? (int)(mctx - 32) : 4096;
    if (cap > 32768) cap = 32768;

    jko_gen_stats_t st = {0};
    jko_engine_get_stats(eng, &st);

    printf("\033[1;38;5;208m========================================================================\033[0m\n");
    printf("\033[1m  jaikooo TUI\033[0m — %s  [\033[32m%s\033[0m | \033[36m%s\033[0m | %.2f GiB VRAM]\n",
           st.model_name,
           st.is_jko ? ".jko native" : "GGUF",
           st.dflash2_active ? "DFlash2 ON" : "M=1 Raw",
           st.vram_gib);
    printf("  Commands: \033[33m/clear\033[0m  \033[33m/think\033[0m  \033[33m/stats\033[0m  \033[33m/quit\033[0m   (Thinking: %s)\n",
           enable_thinking ? "ON" : "OFF");
    printf("\033[1;38;5;208m========================================================================\033[0m\n");

    tui_tokvec_t hist = { .toks = malloc((size_t)cap * sizeof(uint32_t)), .len = 0, .cap = cap };
    tui_tokvec_t ptoks = { .toks = malloc((size_t)cap * sizeof(uint32_t)), .len = 0, .cap = cap };
    if (!hist.toks || !ptoks.toks) {
        free(hist.toks);
        free(ptoks.toks);
        return 1;
    }
    char line[4096];

    for (;;) {
        printf("\n\033[1;36myou>\033[0m ");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        line[strcspn(line, "\r\n")] = '\0';
        if (line[0] == '\0') continue;

        if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0) break;
        if (strcmp(line, "/clear") == 0) {
            hist.len = 0;
            printf("\033[90m[Session history cleared]\033[0m\n");
            continue;
        }
        if (strcmp(line, "/think") == 0) {
            enable_thinking = !enable_thinking;
            printf("\033[90m[Thinking mode: %s]\033[0m\n", enable_thinking ? "ON" : "OFF");
            continue;
        }
        if (strcmp(line, "/stats") == 0) {
            jko_engine_get_stats(eng, &st);
            double w = jko_sys_read_watts();
            printf("\033[90m[Last: %.2f tok/s | GPU %.2f ms/tok | %.1f GB/s | AL %.2fx | %.1f W]\033[0m\n",
                   st.decode_tps, st.gpu_ms_per_tok, st.eff_gbs, st.spec_accept_len, w > 0 ? w : 0.0);
            continue;
        }

        // Assemble multi-turn prompt directly as token IDs (structural control tokens + literal user/history text)
        ptoks.len = 0;
        bool ok;
        if (inkling) {
            ok = tui_push_ctrl(&ptoks, tok, "<|message_system|>") &&
                 tui_push_ctrl(&ptoks, tok, "<|content_text|>") &&
                 tui_push_lit(&ptoks, tok, enable_thinking ? "Thinking effort level: 1" : "Thinking effort level: 0") &&
                 tui_push_ctrl(&ptoks, tok, "<|end_message|>");
        } else {
            ok = tui_push_ctrl(&ptoks, tok, "<|im_start|>") &&
                 tui_push_lit(&ptoks, tok, enable_thinking ? "system\nReasoning effort is set to high."
                                                           : "system\nReasoning effort is set to off.") &&
                 tui_push_ctrl(&ptoks, tok, "<|im_end|>") &&
                 tui_push_lit(&ptoks, tok, "\n");
        }
        if (ok && hist.len > 0) {
            if (ptoks.len + hist.len <= ptoks.cap) {
                memcpy(ptoks.toks + ptoks.len, hist.toks, (size_t)hist.len * sizeof(uint32_t));
                ptoks.len += hist.len;
            } else {
                ok = false;
            }
        }
        if (ok) ok = tui_append_turn(&ptoks, tok, inkling, "user", line);
        if (ok) {
            if (inkling) {
                ok = tui_push_ctrl(&ptoks, tok, "<|message_model|>") &&
                     tui_push_ctrl(&ptoks, tok, enable_thinking ? "<|content_thinking|>" : "<|content_text|>");
            } else {
                ok = tui_push_ctrl(&ptoks, tok, "<|im_start|>") &&
                     tui_push_lit(&ptoks, tok, "assistant\n") &&
                     tui_push_ctrl(&ptoks, tok, "<think>") &&
                     (enable_thinking || tui_push_ctrl(&ptoks, tok, "</think>"));
            }
        }
        if (!ok) {
            printf("\033[31m[Prompt exceeds history buffer; run /clear to reset]\033[0m\n");
            continue;
        }

        printf("\033[1;38;5;208mjaikooo>\033[0m ");
        fflush(stdout);

        tui_acc_t acc = {0};
        memset(&st, 0, sizeof(st));
        int rc = jko_engine_generate_tokens_ex(eng, NULL, ptoks.toks, ptoks.len, 512, NULL, tui_stream_cb, &acc, &st);
        if (rc >= 0) {
            double w = jko_sys_read_watts();
            printf("\n\033[90m  [%d toks | %.1f tok/s | GPU %.2f ms/tok | %.0f GB/s | AL %.2fx | %.0f W]\033[0m\n",
                   st.generated_tokens, st.decode_tps, st.gpu_ms_per_tok, st.eff_gbs, st.spec_accept_len, w > 0 ? w : 0.0);
            if (acc.buf) {
                int saved_len = hist.len;
                if (!tui_append_turn(&hist, tok, inkling, "user", line) ||
                    !tui_append_turn(&hist, tok, inkling, "assistant", acc.buf)) {
                    hist.len = saved_len; // roll back partial turn if rolling buffer is full
                }
            }
        }
        free(acc.buf);
    }

    free(ptoks.toks);
    free(hist.toks);
    printf("\n[jaikooo] Bye!\n");
    return 0;
}
