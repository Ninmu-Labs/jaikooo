#include "jaikooo.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const char *default_qwen4_model(void) {
    static char buf[320];
    const char *env_m = getenv("JAIKOOO_MODEL");
    if (env_m && env_m[0] && access(env_m, R_OK) == 0) return env_m;
    const char *home = getenv("HOME");
    if (!home) home = ".";
    snprintf(buf, sizeof(buf), "%s/.config/jaikooo/env", home);
    FILE *fp = fopen(buf, "r");
    if (fp) {
        char line[320];
        while (fgets(line, sizeof(line), fp)) {
            if (strncmp(line, "JAIKOOO_MODEL=", 14) == 0) {
                char *v = line + 14;
                v[strcspn(v, "\r\n")] = '\0';
                if (v[0] && access(v, R_OK) == 0) {
                    snprintf(buf, sizeof(buf), "%s", v);
                    fclose(fp);
                    return buf;
                }
            }
        }
        fclose(fp);
    }
    snprintf(buf, sizeof(buf), "%s/models/qwen4-swift/Swift-Qwen4-35B-A3B-strix-halo-lossless.jko", home);
    if (access(buf, R_OK) == 0) return buf;
    snprintf(buf, sizeof(buf), "%s/models/qwen4/Qwen4-35B-A3B-strix-halo-lossless.jko", home);
    return buf;
}

static int exec_hub(int argc, char **argv, const char *sub) {
    int extra = sub ? 1 : 0;
    char **nargv = calloc((size_t)(argc + extra + 1), sizeof(char *));
    if (!nargv) return 1;
    int o = 0;
    nargv[o++] = "jaikooo-hub";
    if (sub) nargv[o++] = (char *)sub;
    for (int i = 2; i < argc; i++) nargv[o++] = argv[i];
    execvp("jaikooo-hub", nargv);
    execv("tools/jaikooo-hub", nargv);
    char alt[512];
    const char *sl = strrchr(argv[0], '/');
    if (sl && (size_t)(sl - argv[0]) < sizeof(alt) - 32) {
        int n = (int)(sl - argv[0]);
        snprintf(alt, sizeof(alt), "%.*s/../tools/jaikooo-hub", n, argv[0]);
        execv(alt, nargv);
        snprintf(alt, sizeof(alt), "%.*s/jaikooo-hub", n, argv[0]);
        execv(alt, nargv);
    }
    perror("jaikooo-hub (install via 'make install' or run tools/jaikooo-hub)");
    free(nargv);
    return 127;
}

#define SERVE_USAGE "%s serve [-m MODEL] [--draft MODEL] [--mmproj FILE] [--ctx N] [--kv-q8|--kv-q4] " \
                   "[--sessions 1..8] [--port N] [--bind IP] [--telemetry-log FILE] [--auth-token-file FILE] [--stateless]\n"

static void print_usage(const char *a) {
    printf(
        "jaikooo — Bare-Metal Linux LLM Engine for AMD Strix Halo (gfx1151 + Zen 5)\n"
        "Usage:\n"
        "  %s doctor | probe | inspect <gguf> [s2] | bench-kernels <gguf> | optimize <in> <out>\n"
        "  %s run [options]    -m <p> --draft <p> -p <txt> -n <N> --ctx <N> --kv-q8|--kv-q4 --mmproj <p> --image <p> --think --raw\n"
        "  " SERVE_USAGE
        "  %s chat [options]   -m <p> --draft <p> --think\n"
        "  %s search|pull|list|use|hub  HuggingFace & PirateFace model hub (jaikooo-hub)\n",
        a, a, a, a, a);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 0;
    }

    static const struct { const char *k, *sub; } hub_cmds[] = {
        {"search", "search"}, {"--search", "search"}, {"pull", "pull"}, {"--pull", "pull"},
        {"list", "list"}, {"models", "list"}, {"use", "use"}, {"hub", NULL},
    };
    for (size_t i = 0; i < sizeof(hub_cmds)/sizeof(hub_cmds[0]); i++) {
        if (strcmp(argv[1], hub_cmds[i].k) == 0) return exec_hub(argc, argv, hub_cmds[i].sub);
    }

    if (strcmp(argv[1], "doctor") == 0) {
        jko_sysinfo_t info;
        jko_sys_probe(&info);
        jko_sys_print_doctor(&info);
        return 0;
    }

    if (strcmp(argv[1], "probe") == 0) {
        jko_sysinfo_t info;
        jko_sys_probe(&info);
        jko_sys_print_doctor(&info);
        jko_assets_t a;
        if (jko_assets_unpack(&a) != 0) return 1;
        int rc = jko_run_phase0_probe(a.phase0_hsaco, a.phase0_sz);
        jko_assets_free(&a);
        return rc;
    }

    if (strcmp(argv[1], "inspect") == 0) {
        if (argc < 3) {
            fprintf(stderr, "Usage: %s inspect <model.gguf> [ple_shard.gguf]\n", argv[0]);
            return 1;
        }
        jko_gguf_t g;
        if (jko_gguf_open(argv[2], &g) != 0) return 1;
        jko_gguf_print_report(&g, argv[2]);

        jko_gguf_t shard2;
        bool has_s2 = false;
        if (argc >= 4) {
            if (jko_gguf_open(argv[3], &shard2) == 0) has_s2 = true;
        }
        jko_bench_ple_lookup(&g, has_s2 ? &shard2 : NULL);

        if (has_s2) jko_gguf_close(&shard2);
        jko_gguf_close(&g);
        return 0;
    }

    if (strcmp(argv[1], "bench-kernels") == 0) {
        if (argc < 3) {
            fprintf(stderr, "Usage: %s bench-kernels <model.gguf>\n", argv[0]);
            return 1;
        }
        jko_assets_t a;
        if (jko_assets_unpack(&a) != 0) return 1;
        int rc = jko_run_phase1_bench(argv[2], a.gemv_hsaco, a.gemv_sz);
        jko_assets_free(&a);
        return rc;
    }

    if (strcmp(argv[1], "optimize") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Usage: %s optimize <in.gguf> <out.jko> [--lossless | --hybrid-gdn]\n", argv[0]);
            return 1;
        }
        int dense_mode = 2;
        if (argc >= 5 && strcmp(argv[4], "--lossless") == 0)   dense_mode = 0;
        if (argc >= 5 && strcmp(argv[4], "--hybrid-gdn") == 0) dense_mode = 1;
        return jko_compile_gguf_to_jko_ex(argv[2], argv[3], dense_mode);
    }

    if (strcmp(argv[1], "run") == 0) {
        const char *model_path = default_qwen4_model();
        const char *draft_path = NULL;
        const char *prompt     = "Write a haiku about AMD GPUs.";
        int         max_toks   = 128;
        bool        chat_tpl   = true;
        bool        thinking   = false;
        static const struct { const char *f, *e; } env_map[] = {
            {"--ctx", "JKO_MAX_CTX"}, {"--temp", "JKO_TEMP"}, {"--top-k", "JKO_TOP_K"},
            {"--top-p", "JKO_TOP_P"}, {"--min-p", "JKO_MIN_P"}, {"--repeat-penalty", "JKO_REPEAT_PENALTY"},
            {"--seed", "JKO_SEED"},   {"--stop", "JKO_STOP"},
        };
        for (int i = 2; i < argc; i++) {
            bool matched = false;
            for (size_t k = 0; k < sizeof(env_map)/sizeof(env_map[0]); k++) {
                if (strcmp(argv[i], env_map[k].f) == 0 && i + 1 < argc) {
                    setenv(env_map[k].e, argv[++i], 1); matched = true; break;
                }
            }
            if (matched) continue;
            if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model_path = argv[++i];
            else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc) draft_path = argv[++i];
            else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) prompt = argv[++i];
            else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) max_toks = atoi(argv[++i]);
            else if (strcmp(argv[i], "--kv-q8") == 0) setenv("JKO_KV_Q8", "1", 1);
            else if (strcmp(argv[i], "--kv-q4") == 0) setenv("JKO_KV_Q4", "1", 1);
            else if (strcmp(argv[i], "--think") == 0) thinking = true;
            else if (strcmp(argv[i], "--raw") == 0) chat_tpl = false;
            else if (argv[i][0] != '-') model_path = argv[i];
        }
        return jko_qwen4_run(
            model_path, draft_path, prompt, max_toks, chat_tpl, thinking,
            NULL, 0, NULL, 0);
    }

    if (strcmp(argv[1], "serve") == 0) {
        for (int i = 2; i < argc; i++) {
            if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
                print_usage(argv[0]);
                return 0;
            }
        }
        const char *model_path      = default_qwen4_model();
        const char *draft_path      = NULL;
        const char *bind_addr       = "127.0.0.1";
        const char *tlog_path       = NULL;
        const char *mmproj_path     = NULL;
        const char *auth_token_file = NULL;
        int         port            = 11434;
        uint32_t    ctx_len         = 0;
        uint32_t    sessions        = 4;
        bool        stateless       = false;
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model_path = argv[++i];
            else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc) draft_path = argv[++i];
            else if (strcmp(argv[i], "--mmproj") == 0 && i + 1 < argc) mmproj_path = argv[++i];
            else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
            else if (strcmp(argv[i], "--bind") == 0 && i + 1 < argc) bind_addr = argv[++i];
            else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx_len = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--kv-q8") == 0) setenv("JKO_KV_Q8", "1", 1);
            else if (strcmp(argv[i], "--kv-q4") == 0) setenv("JKO_KV_Q4", "1", 1);
            else if (strcmp(argv[i], "--sessions") == 0 && i + 1 < argc) sessions = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--telemetry-log") == 0 && i + 1 < argc) tlog_path = argv[++i];
            else if (strcmp(argv[i], "--stateless") == 0) stateless = true;
            else if (strcmp(argv[i], "--auth-token-file") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "[jaikooo] --auth-token-file requires a path argument\n");
                    return 1;
                }
                auth_token_file = argv[++i];
            }
            else if (argv[i][0] != '-') model_path = argv[i];
        }
        if (auth_token_file && jko_serve_http_validate_auth_file(auth_token_file) != 0) return 1;
        jko_assets_t a;
        if (jko_assets_unpack(&a) != 0) return 1;
        jko_engine_t *eng = jko_engine_open_ex(
            model_path, draft_path,
            a.gemv_hsaco, a.gemv_sz,
            a.ops_hsaco,  a.ops_sz,
            ctx_len, sessions);
        if (!eng) { jko_assets_free(&a); return 1; }
        if (mmproj_path && jko_engine_attach_mmproj(eng, mmproj_path) != 0) {
            fprintf(stderr, "[jaikooo] Failed to load --mmproj: %s\n", mmproj_path);
            jko_engine_close(eng); jko_assets_free(&a); return 1;
        }
        int rc = jko_serve_http_ex(eng, bind_addr, port, a.web_html, a.web_html_sz, tlog_path, auth_token_file, stateless);
        jko_engine_close(eng);
        jko_assets_free(&a);
        return rc;
    }

    if (strcmp(argv[1], "chat") == 0) {
        const char *model_path = default_qwen4_model();
        const char *draft_path = NULL;
        bool        thinking   = false;
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model_path = argv[++i];
            else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc) draft_path = argv[++i];
            else if (strcmp(argv[i], "--think") == 0) thinking = true;
            else if (argv[i][0] != '-') model_path = argv[i];
        }
        jko_engine_t *eng = jko_engine_open(model_path, draft_path, NULL, 0, NULL, 0);
        if (!eng) return 1;
        int rc = jko_run_tui(eng, thinking);
        jko_engine_close(eng);
        return rc;
    }

    print_usage(argv[0]);
    return 1;
}
