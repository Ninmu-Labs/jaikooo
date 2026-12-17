#include "jaikooo.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
} tui_acc_t;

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
    jko_gen_stats_t st;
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

    char *history = calloc(1, 32768);
    size_t hist_len = 0;
    char line[4096];

    for (;;) {
        printf("\n\033[1;36myou>\033[0m ");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        line[strcspn(line, "\r\n")] = '\0';
        if (line[0] == '\0') continue;

        if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0) break;
        if (strcmp(line, "/clear") == 0) {
            hist_len = 0;
            history[0] = '\0';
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

        // Build multi-turn Qwen4 prompt
        char *prompt_buf = malloc(36864);
        size_t pos = 0;
        pos += (size_t)snprintf(prompt_buf + pos, 36864 - pos,
                                "<|im_start|>system\nReasoning effort is set to %s.<|im_end|>\n%s"
                                "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                                enable_thinking ? "high" : "off",
                                history,
                                line,
                                enable_thinking ? "<think>" : "<think></think>");

        printf("\033[1;38;5;208mjaikooo>\033[0m ");
        fflush(stdout);

        tui_acc_t acc = {0};
        jko_engine_generate(eng, prompt_buf, 512, false, enable_thinking, tui_stream_cb, &acc, &st);
        double w = jko_sys_read_watts();
        printf("\n\033[90m  [%d toks | %.1f tok/s | GPU %.2f ms/tok | %.0f GB/s | AL %.2fx | %.0f W]\033[0m\n",
               st.generated_tokens, st.decode_tps, st.gpu_ms_per_tok, st.eff_gbs, st.spec_accept_len, w > 0 ? w : 0.0);

        // Append turn to rolling history if room remains
        if (acc.buf && hist_len + strlen(line) + acc.len + 128 < 32768) {
            hist_len += (size_t)snprintf(history + hist_len, 32768 - hist_len,
                                         "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think></think>%s<|im_end|>\n",
                                         line, acc.buf);
        }
        free(acc.buf);
        free(prompt_buf);
    }

    free(history);
    printf("\n[jaikooo] Bye!\n");
    return 0;
}
