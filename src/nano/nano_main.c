// jaikooo-nano — Bare-Metal CLI, Benchmark Suite & OpenAI HTTP Server for Mistral 5 Nano
// Ninmu Labs — MIT License

#include "nano_engine.h"
#include "../jaikooo.h"
#include "../server/jko_auth.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static void print_usage(const char *argv0) {
    fprintf(stderr,
        "jaikooo-nano v2.17.0 — Bare-Metal Mistral 5 Nano (95B-A7B) Engine for AMD Strix Halo (gfx1151)\n"
        "Usage:\n"
        "  %s verify -m <model.gguf> [-p <prompt>] [--trunk q8|i4|i4-all] [--tp 2 --rank 0|1 --peer <ip:port> --tp-wire fp32|bf16|q8]\n"
        "  %s run    -m <model.gguf> [--mtp <mtp.gguf>] [-p <prompt>] [-n <toks>] [--trunk q8|i4|i4-all] [--temp <t>] [--no-plu] [--no-mtp] [--chat] [--tp 2 ...]\n"
        "  %s bench  -m <model.gguf> [--mtp <mtp.gguf>] [--pp <len>] [--tg <len>] [--runs <r>] [--sessions <1..8>] [--workload prose|code|edit] [--trunk q8|i4|i4-all] [--tp 2 ...]\n"
        "  %s suite  -m <model.gguf> [--mtp <mtp.gguf>] [--trunk q8|i4|i4-all] [--long] [--profile] [--tp 2 --rank 0|1 --peer <ip:port> --tp-wire fp32|bf16|q8]\n"
        "  %s serve  -m <model.gguf> [--mtp <mtp.gguf>] [--host <addr>] [--port <port>] [--ctx <n>] [--trunk q8|i4|i4-all] [--telemetry-jsonl <path>] [--auth-token-file <path>] [--stateless] [--tp 2 ...]\n"
        "  %s worker -m <model.gguf> [--ctx <n>] [--sessions <1..8>] [--trunk q8|i4|i4-all] --tp 2 --rank 1 --peer <rank0-ip:port> [--tp-wire fp32|bf16|q8]\n"
        "Default --trunk is q8 (100%% lossless stock GGUF, proven 90.0%%-93.0%% on 64K long-horizon coding; use --trunk i4-all for opt-in turbo).\n",
        argv0, argv0, argv0, argv0, argv0, argv0);
}

static uint32_t parse_tp_wire(const char *s) {
    if (strcmp(s, "bf16") == 0) return 1U;
    if (strcmp(s, "q8") == 0 || strcmp(s, "int8") == 0) return 2U;
    return 0U; // fp32 exact (default)
}

static bool parse_tp_arg(int argc, char **argv, int *i, uint32_t *tp_w, uint32_t *tp_r, uint32_t *tp_wm, const char **tp_peer) {
    if (strcmp(argv[*i], "--tp") == 0 && *i + 1 < argc) { *tp_w = (uint32_t)atoi(argv[++(*i)]); return true; }
    if (strcmp(argv[*i], "--rank") == 0 && *i + 1 < argc) { *tp_r = (uint32_t)atoi(argv[++(*i)]); return true; }
    if (strcmp(argv[*i], "--peer") == 0 && *i + 1 < argc) { *tp_peer = argv[++(*i)]; return true; }
    if (strcmp(argv[*i], "--tp-wire") == 0 && *i + 1 < argc) { *tp_wm = parse_tp_wire(argv[++(*i)]); return true; }
    return false;
}

static int parse_trunk_mode(const char *s) {
    if (strcmp(s, "q8") == 0 || strcmp(s, "lossless") == 0) return NANO_TRUNK_Q8;
    if (strcmp(s, "i4") == 0)                              return NANO_TRUNK_I4;
    if (strcmp(s, "i4-all") == 0 || strcmp(s, "turbo") == 0) return NANO_TRUNK_I4_ALL;
    return NANO_TRUNK_I4;
}

static bool stream_stdout_cb(const char *utf8, uint32_t tok_id, void *user) {
    (void)tok_id; (void)user;
    fputs(utf8, stdout);
    fflush(stdout);
    return true;
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static int cmd_verify(int argc, char **argv) {
    const char *model = NULL, *tp_peer = NULL;
    const char *prompt = "The capital of France is";
    int trunk_mode = NANO_TRUNK_Q8;
    uint32_t tp_w = 1, tp_r = 0, tp_wm = 0;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { print_usage(argv[0]); return 0; }
        else if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--trunk") == 0 && i + 1 < argc) trunk_mode = parse_trunk_mode(argv[++i]);
        else parse_tp_arg(argc, argv, &i, &tp_w, &tp_r, &tp_wm, &tp_peer);
    }
    if (!model) { fprintf(stderr, "Missing -m <model.gguf>\n"); return 1; }
    nano_config_t cfg = {
        .max_ctx = 4096, .max_batch = 512, .max_sessions = 1,
        .trunk_mode = trunk_mode, .use_f16_router = (trunk_mode > 0),
        .enable_mtp = false, .enable_plu = false,
        .tp_world = tp_w, .tp_rank = tp_r, .tp_wire_mode = tp_wm, .tp_peer = tp_peer
    };
    nano_engine_t *e = nano_open(model, NULL, &cfg);
    if (!e) return 1;
    if (tp_w == 2 && tp_r == 1) { int rc = nano_worker_loop(e); nano_close(e); return rc; }

    uint32_t toks[512];
    int n = nano_encode(e, prompt, true, toks, 512);
    printf("[oracle] Prompt: \"%s\" -> %d tokens: [", prompt, n);
    for (int i = 0; i < n; i++) printf("%u%s", toks[i], i + 1 < n ? ", " : "]\n");

    int rc = nano_verify_oracle(e, toks, (uint32_t)n);
    nano_close(e);
    return rc;
}

static int cmd_run(int argc, char **argv) {
    const char *model = NULL, *mtp = NULL, *tp_peer = NULL;
    const char *prompt = "The capital of France is";
    int max_toks = 128, trunk_mode = NANO_TRUNK_Q8, mtp_steps = 3, mtp_sl = NANO_VOCAB;
    float temp = 0.0f;
    bool chat = false, use_plu = true, use_mtp = true;
    uint32_t max_ctx = 32768, tp_w = 1, tp_r = 0, tp_wm = 0;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { print_usage(argv[0]); return 0; }
        else if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model = argv[++i];
        else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) mtp = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) max_toks = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--trunk") == 0 && i + 1 < argc) trunk_mode = parse_trunk_mode(argv[++i]);
        else if (strcmp(argv[i], "--mtp-steps") == 0 && i + 1 < argc) mtp_steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mtp-shortlist") == 0 && i + 1 < argc) mtp_sl = atoi(argv[++i]);
        else if (strcmp(argv[i], "--chat") == 0) chat = true;
        else if (strcmp(argv[i], "--no-plu") == 0) use_plu = false;
        else if (strcmp(argv[i], "--no-mtp") == 0) use_mtp = false;
        else parse_tp_arg(argc, argv, &i, &tp_w, &tp_r, &tp_wm, &tp_peer);
    }
    if (!model) { fprintf(stderr, "Missing -m <model.gguf>\n"); return 1; }

    nano_config_t cfg = {
        .max_ctx = max_ctx, .max_batch = 1024, .max_sessions = 1,
        .trunk_mode = trunk_mode, .use_f16_router = true,
        .enable_mtp = (mtp != NULL && use_mtp), .enable_plu = use_plu,
        .mtp_steps = mtp_steps, .mtp_shortlist = mtp_sl, .plu_max_draft = 7,
        .tp_world = tp_w, .tp_rank = tp_r, .tp_wire_mode = tp_wm, .tp_peer = tp_peer
    };
    nano_engine_t *e = nano_open(model, mtp, &cfg);
    if (!e) return 1;
    if (tp_w == 2 && tp_r == 1) { int rc = nano_worker_loop(e); nano_close(e); return rc; }

    uint32_t *toks = malloc(max_ctx * sizeof(uint32_t));
    if (!toks) { nano_close(e); return 1; }
    int n = 0;
    bool ok_tok = true;
    if (chat) {
        const struct { uint32_t ctrl; const char *lit; } segs[] = {
            { 1,  NULL },
            { 36, "{\"reasoning_effort\": \"low\"}" },
            { 37, NULL },
            { 3,  prompt },
            { 4,  NULL },
        };
        for (size_t s = 0; s < sizeof(segs) / sizeof(segs[0]) && ok_tok; s++) {
            if (n >= (int)max_ctx) { ok_tok = false; break; }
            toks[n++] = segs[s].ctrl;
            if (segs[s].lit && segs[s].lit[0]) {
                int rem = (int)max_ctx - n;
                int k = nano_encode_plain(e, segs[s].lit, toks + n, rem);
                if (k <= 0 || k >= rem) { ok_tok = false; break; }
                n += k;
            }
        }
    } else {
        n = nano_encode(e, prompt, true, toks, (int)max_ctx);
        ok_tok = (n > 0 && n < (int)max_ctx);
    }
    if (!ok_tok) {
        fprintf(stderr, "[jaikooo-nano] Prompt exceeds context window (%u tokens)\n", max_ctx);
        free(toks);
        nano_close(e);
        return 1;
    }

    nano_sample_t sp = { .temperature = temp, .top_p = 0.95f, .top_k = 40, .repeat_penalty = 1.0f, .seed = 42 };
    nano_stats_t st = {0};
    int grc = nano_generate(e, toks, (uint32_t)n, max_toks, &sp, stream_stdout_cb, NULL, &st);
    if (grc < 0) {
        fprintf(stderr, "\n[jaikooo-nano] Generation failed\n");
        free(toks);
        nano_close(e);
        return 1;
    }
    printf("\n\n[jaikooo-nano] pp=%d tok (%.1f tok/s, %.1f ms) | tg=%d tok (%.2f tok/s, AL=%.2f) | %.1f W (%.2f tok/J) | %.2f GiB GTT\n",
           st.prompt_tokens, st.prefill_tps, st.prefill_ms,
           st.generated_tokens, st.decode_tps, st.spec_accept_len,
           st.watts, st.watts > 0.1 ? st.decode_tps / st.watts : 0.0, st.gpu_gib);

    free(toks);
    nano_close(e);
    return 0;
}

static int cmd_bench(int argc, char **argv) {
    const char *model = NULL, *mtp = NULL, *workload = "prose", *tp_peer = NULL;
    int pp_len = 512, tg_len = 128, runs = 3, sessions = 1;
    int trunk_mode = NANO_TRUNK_Q8, mtp_steps = 3, mtp_sl = NANO_VOCAB;
    bool use_plu = true, use_mtp = true;
    uint32_t max_ctx = 32768, tp_w = 1, tp_r = 0, tp_wm = 0;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { print_usage(argv[0]); return 0; }
        else if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model = argv[++i];
        else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) mtp = argv[++i];
        else if (strcmp(argv[i], "--pp") == 0 && i + 1 < argc) pp_len = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tg") == 0 && i + 1 < argc) tg_len = atoi(argv[++i]);
        else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) runs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--sessions") == 0 && i + 1 < argc) sessions = atoi(argv[++i]);
        else if (strcmp(argv[i], "--workload") == 0 && i + 1 < argc) workload = argv[++i];
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--trunk") == 0 && i + 1 < argc) trunk_mode = parse_trunk_mode(argv[++i]);
        else if (strcmp(argv[i], "--mtp-steps") == 0 && i + 1 < argc) mtp_steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mtp-shortlist") == 0 && i + 1 < argc) mtp_sl = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-plu") == 0) use_plu = false;
        else if (strcmp(argv[i], "--no-mtp") == 0) use_mtp = false;
        else parse_tp_arg(argc, argv, &i, &tp_w, &tp_r, &tp_wm, &tp_peer);
    }
    if (!model) { fprintf(stderr, "Missing -m <model.gguf>\n"); return 1; }
    if (runs < 1) runs = 1;
    if (runs > 15) runs = 15;
    if (sessions < 1) sessions = 1;
    if (sessions > 8) sessions = 8;

    nano_config_t cfg = {
        .max_ctx = max_ctx, .max_batch = 1024, .max_sessions = (uint32_t)sessions,
        .trunk_mode = trunk_mode, .use_f16_router = true,
        .enable_mtp = (mtp != NULL && use_mtp), .enable_plu = use_plu,
        .mtp_steps = mtp_steps, .mtp_shortlist = mtp_sl, .plu_max_draft = 7,
        .tp_world = tp_w, .tp_rank = tp_r, .tp_wire_mode = tp_wm, .tp_peer = tp_peer
    };
    nano_engine_t *e = nano_open(model, mtp, &cfg);
    if (!e) return 1;
    if (tp_w == 2 && tp_r == 1) { int rc = nano_worker_loop(e); nano_close(e); return rc; }

    uint32_t *ptoks = malloc((size_t)(pp_len + 256) * sizeof(uint32_t));
    int np = 0;

    if (strcmp(workload, "edit") == 0) {
        const char *edit_prompt =
            "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]"
            "Rewrite the following C struct and functions verbatim, renaming `vec3` to `vec3f` and `float` to `double`:\n"
            "```c\n"
            "typedef struct { float x, y, z; } vec3;\n"
            "static inline vec3 vec3_add(vec3 a, vec3 b) { return (vec3){a.x + b.x, a.y + b.y, a.z + b.z}; }\n"
            "static inline vec3 vec3_sub(vec3 a, vec3 b) { return (vec3){a.x - b.x, a.y - b.y, a.z - b.z}; }\n"
            "static inline vec3 vec3_mul(vec3 a, float s) { return (vec3){a.x * s, a.y * s, a.z * s}; }\n"
            "static inline float vec3_dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }\n"
            "static inline vec3 vec3_cross(vec3 a, vec3 b) {\n"
            "    return (vec3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};\n"
            "}\n"
            "static inline float vec3_len(vec3 a) { return sqrtf(vec3_dot(a, a)); }\n"
            "static inline vec3 vec3_norm(vec3 a) { float l = vec3_len(a); return l > 0 ? vec3_mul(a, 1.0f / l) : a; }\n"
            "```\n[/INST]```c\n";
        np = nano_encode(e, edit_prompt, true, ptoks, pp_len + 256);
    } else if (strcmp(workload, "code") == 0) {
        const char *code_prompt =
            "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]"
            "Write a complete, clean C implementation of a lock-free ring buffer with init, push, pop, and size functions."
            "[/INST]```c\n";
        np = nano_encode(e, code_prompt, true, ptoks, pp_len + 256);
    } else {
        const char *seed_text =
            "In computer architecture, unified memory systems allow the CPU and GPU to share a single "
            "physical DRAM address space over high-bandwidth LPDDR5X channels. Optimizing sparse mixture "
            "of experts models requires minimizing redundant memory reads and maximizing cache locality. ";
        uint32_t seed_toks[256];
        int ns = nano_encode(e, seed_text, false, seed_toks, 256);
        ptoks[0] = 1;
        for (int i = 1; i < pp_len; i++) ptoks[i] = seed_toks[(i - 1) % ns];
        np = pp_len;
    }

    if (sessions > 1) {
        double agg = 0, per_u = 0, w = 0;
        for (int r = 0; r < runs; r++) {
            nano_bench_concurrent(e, (uint32_t)sessions, ptoks, (uint32_t)np, tg_len, &agg, &per_u, &w);
            printf("  run %d/%d [S=%d]: agg = %6.2f tok/s (%.2f tok/s/user) | %.1f W (%.2f tok/J)\n",
                   r + 1, runs, sessions, agg, per_u, w, w > 0.1 ? agg / w : 0.0);
        }
    } else {
        double pp_res[15], tg_res[15], al_res[15], w_res[15];
        nano_sample_t sp = { .temperature = 0.0f };
        for (int r = 0; r < runs; r++) {
            nano_stats_t st = {0};
            nano_generate(e, ptoks, (uint32_t)np, tg_len, &sp, NULL, NULL, &st);
            pp_res[r] = st.prefill_tps;
            tg_res[r] = st.decode_tps;
            al_res[r] = st.spec_accept_len;
            w_res[r]  = st.watts;
            printf("  run %d/%d [%s]: pp%d = %7.1f tok/s | tg%d = %6.2f tok/s | AL=%.2f | %.1f W\n",
                   r + 1, runs, workload, np, st.prefill_tps, tg_len, st.decode_tps, st.spec_accept_len, st.watts);
        }
        qsort(pp_res, (size_t)runs, sizeof(double), cmp_dbl);
        qsort(tg_res, (size_t)runs, sizeof(double), cmp_dbl);
        qsort(al_res, (size_t)runs, sizeof(double), cmp_dbl);
        qsort(w_res,  (size_t)runs, sizeof(double), cmp_dbl);
        int mid = runs / 2;
        printf("[MEDIAN %s] pp%d = %.1f tok/s | tg%d = %.2f tok/s | AL = %.2f | %.1f W (%.2f tok/J)\n",
               workload, np, pp_res[mid], tg_len, tg_res[mid], al_res[mid],
               w_res[mid], w_res[mid] > 0.1 ? tg_res[mid] / w_res[mid] : 0.0);
    }

    free(ptoks);
    nano_close(e);
    return 0;
}

typedef struct { uint64_t hash; int count; char preview[160]; int plen; } hash_cap_t;
static bool hash_tok_cb(const char *utf8, uint32_t tok_id, void *user) {
    hash_cap_t *hc = (hash_cap_t *)user;
    hc->hash = (hc->hash ^ (uint64_t)tok_id) * 1099511628211ULL;
    hc->count++;
    size_t l = strlen(utf8);
    for (size_t i = 0; i < l && hc->plen < (int)sizeof(hc->preview) - 1; i++) {
        char c = utf8[i];
        hc->preview[hc->plen++] = (c == '\n' || c == '\r') ? ' ' : c;
    }
    hc->preview[hc->plen] = '\0';
    return true;
}

static int cmd_suite(int argc, char **argv) {
    const char *model = NULL, *mtp = NULL, *tp_peer = NULL;
    int trunk_mode = NANO_TRUNK_Q8;
    bool do_long = false, do_profile = false;
    uint32_t tp_w = 1, tp_r = 0, tp_wm = 0, max_ctx = 0;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model = argv[++i];
        else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) mtp = argv[++i];
        else if (strcmp(argv[i], "--trunk") == 0 && i + 1 < argc) trunk_mode = parse_trunk_mode(argv[++i]);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--long") == 0) do_long = true;
        else if (strcmp(argv[i], "--profile") == 0) do_profile = true;
        else parse_tp_arg(argc, argv, &i, &tp_w, &tp_r, &tp_wm, &tp_peer);
    }
    if (!model) { fprintf(stderr, "Missing -m <model.gguf>\n"); return 1; }
    nano_config_t cfg = {
        .max_ctx = max_ctx ? max_ctx : (do_long ? 32768U : 4096U), .max_batch = 1024, .max_sessions = 8,
        .trunk_mode = trunk_mode, .use_f16_router = true,
        .enable_mtp = (mtp != NULL), .enable_plu = true,
        .mtp_steps = 3, .mtp_shortlist = NANO_VOCAB, .plu_max_draft = 7,
        .tp_world = tp_w, .tp_rank = tp_r, .tp_wire_mode = tp_wm, .tp_peer = tp_peer
    };
    nano_engine_t *e = nano_open(model, mtp, &cfg);
    if (!e) return 1;
    if (tp_w == 2 && tp_r == 1) { int rc = nano_worker_loop(e); nano_close(e); return rc; }

    if (do_profile) nano_profile_batches(e);

    // 1. Oracle accuracy check
    uint32_t otoks[64];
    int on = nano_encode(e, "The capital of France is", true, otoks, 64);
    nano_verify_oracle(e, otoks, (uint32_t)on);

    // 2. Build repeating prose buffer up to 31K tokens
    const char *seed_text =
        "In computer architecture, unified memory systems allow the CPU and GPU to share a single "
        "physical DRAM address space over high-bandwidth LPDDR5X channels. Optimizing sparse mixture "
        "of experts models requires minimizing redundant memory reads and maximizing cache locality. ";
    uint32_t seed_toks[256];
    int ns = nano_encode(e, seed_text, false, seed_toks, 256);
    uint32_t *plong = malloc(32000 * sizeof(uint32_t));
    plong[0] = 1;
    for (int i = 1; i < 32000; i++) plong[i] = seed_toks[(i - 1) % ns];

    nano_sample_t sp = { .temperature = 0.0f };
    nano_stats_t st = {0};

    // 3. Bit-exact greedy token hash check: SPEC OFF vs SPEC ON (temp=0)!
    const char *hprompt = "[INST]Explain how unified memory benefits Strix Halo APUs in one paragraph.[/INST]";
    uint32_t htoks[256];
    int hn = nano_encode(e, hprompt, true, htoks, 256);
    hash_cap_t hc_off = {14695981039346656037ULL, 0, {0}, 0};
    hash_cap_t hc_on  = {14695981039346656037ULL, 0, {0}, 0};
    nano_set_spec(e, false, false);
    nano_generate(e, htoks, (uint32_t)hn, 64, &sp, hash_tok_cb, &hc_off, &st);
    nano_set_spec(e, (mtp != NULL), true);
    nano_generate(e, htoks, (uint32_t)hn, 64, &sp, hash_tok_cb, &hc_on, &st);
    printf("[QUALITY] Greedy 64-tok hash: spec_off=%016llx (%d tok) vs spec_on=%016llx (%d tok) -> %s\n",
           (unsigned long long)hc_off.hash, hc_off.count,
           (unsigned long long)hc_on.hash, hc_on.count,
           (hc_off.hash == hc_on.hash && hc_off.count == hc_on.count) ? "EXACT MATCH (PASS)" : "MISMATCH");
    if (hc_off.hash != hc_on.hash) {
        printf("  spec_off: \"%s\"\n  spec_on : \"%s\"\n", hc_off.preview, hc_on.preview);
    }

    // 4. Raw single-user tg128 (spec OFF)
    double agg1 = 0, u1 = 0, w1 = 0;
    nano_bench_concurrent(e, 1, plong, 512, 128, &agg1, &u1, &w1);
    printf("[SUITE] Raw S=1 (no spec): tg128 = %.2f tok/s | %.1f W (%.2f tok/J)\n", u1, w1, w1 > 0.1 ? u1 / w1 : 0.0);

    // 5. Prefill benchmarks: pp512 (and pp3200 + pp30600 if --long!)
    double pps[3];
    for (int r = 0; r < 3; r++) {
        nano_generate(e, plong, 512, 8, &sp, NULL, NULL, &st);
        pps[r] = st.prefill_tps;
    }
    qsort(pps, 3, sizeof(double), cmp_dbl);
    printf("[SUITE] Prefill pp512  (B=512  WMMA): %.1f tok/s (runs: %.1f, %.1f, %.1f)\n", pps[1], pps[0], pps[1], pps[2]);

    if (do_long) {
        // Boundary parity check crossing pos=2048 sparse indexer threshold!
        hash_cap_t bc_off = {14695981039346656037ULL, 0, {0}, 0};
        hash_cap_t bc_on  = {14695981039346656037ULL, 0, {0}, 0};
        nano_set_spec(e, false, false);
        nano_generate(e, plong, 2044, 32, &sp, hash_tok_cb, &bc_off, &st);
        nano_set_spec(e, (mtp != NULL), true);
        nano_generate(e, plong, 2044, 32, &sp, hash_tok_cb, &bc_on, &st);
        printf("[QUALITY] Sparse-2048 boundary parity: spec_off=%016llx (%d tok) vs spec_on=%016llx (%d tok) -> %s\n",
               (unsigned long long)bc_off.hash, bc_off.count,
               (unsigned long long)bc_on.hash, bc_on.count,
               (bc_off.hash == bc_on.hash && bc_off.count == bc_on.count) ? "EXACT MATCH (PASS)" : "MISMATCH");

        nano_generate(e, plong, 3200, 64, &sp, NULL, NULL, &st);
        printf("[SUITE] Context 3.2k   (B=1024 WMMA): pp3200 = %7.1f tok/s | tg64 = %6.2f tok/s | AL = %.2f | %.1f W\n",
               st.prefill_tps, st.decode_tps, st.spec_accept_len, st.watts);
        nano_generate(e, plong, 30600, 64, &sp, NULL, NULL, &st);
        printf("[SUITE] Context 30.6k  (GPU Top-2K ): pp30.6k= %7.1f tok/s | tg64 = %6.2f tok/s | AL = %.2f | %.1f W\n",
               st.prefill_tps, st.decode_tps, st.spec_accept_len, st.watts);
    }

    // 6. Speculative (MTP + PLU) on prose, code, tables, short edit, and held-out multi-hunk repo edit (median of 3!)
    const char *prompts[5] = {
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Explain how modern unified memory architectures improve LLM inference bandwidth on APUs in two clear paragraphs.[/INST][THINK][/THINK]",
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Write a complete, clean C implementation of a lock-free ring buffer with init, push, pop, and size functions.[/INST][THINK][/THINK]```c\n",
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Create a clean Markdown comparison table of 10 sorting algorithms with columns: Algorithm, Best, Average, Worst, Space, Stable.[/INST][THINK][/THINK]\n| Algorithm |",
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Rewrite the following C struct and functions verbatim, renaming `vec3` to `vec3f` and `float` to `double`:\n```c\ntypedef struct { float x, y, z; } vec3;\nstatic inline vec3 vec3_add(vec3 a, vec3 b) { return (vec3){a.x + b.x, a.y + b.y, a.z + b.z}; }\nstatic inline vec3 vec3_sub(vec3 a, vec3 b) { return (vec3){a.x - b.x, a.y - b.y, a.z - b.z}; }\nstatic inline vec3 vec3_mul(vec3 a, float s) { return (vec3){a.x * s, a.y * s, a.z * s}; }\nstatic inline float vec3_dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }\nstatic inline vec3 vec3_cross(vec3 a, vec3 b) { return (vec3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }\nstatic inline float vec3_len(vec3 a) { return sqrtf(vec3_dot(a, a)); }\nstatic inline vec3 vec3_norm(vec3 a) { float l = vec3_len(a); return l > 0 ? vec3_mul(a, 1.0f / l) : a; }\n```\n[/INST][THINK][/THINK]```c\n",
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Update this C HTTP cache module to (1) add a `uint64_t hits` counter to `cache_entry_t`, (2) increment `hits` on `cache_get`, and (3) return `-ENOSPC` instead of `-1` when `cache_put` is full. Output the complete updated code verbatim:\n```c\ntypedef struct {\n    char key[64];\n    uint8_t *data;\n    size_t len;\n    uint64_t expires_ms;\n    bool valid;\n} cache_entry_t;\n\ntypedef struct {\n    cache_entry_t *slots;\n    size_t cap;\n    size_t count;\n} http_cache_t;\n\nint cache_init(http_cache_t *c, size_t cap) {\n    c->slots = calloc(cap, sizeof(cache_entry_t));\n    if (!c->slots) return -ENOMEM;\n    c->cap = cap;\n    c->count = 0;\n    return 0;\n}\n\nconst uint8_t *cache_get(http_cache_t *c, const char *key, size_t *out_len, uint64_t now_ms) {\n    for (size_t i = 0; i < c->cap; i++) {\n        cache_entry_t *e = &c->slots[i];\n        if (e->valid && strcmp(e->key, key) == 0) {\n            if (e->expires_ms > 0 && now_ms >= e->expires_ms) { e->valid = false; c->count--; return NULL; }\n            if (out_len) *out_len = e->len;\n            return e->data;\n        }\n    }\n    return NULL;\n}\n\nint cache_put(http_cache_t *c, const char *key, const uint8_t *data, size_t len, uint64_t ttl_ms, uint64_t now_ms) {\n    for (size_t i = 0; i < c->cap; i++) {\n        cache_entry_t *e = &c->slots[i];\n        if (!e->valid) {\n            strncpy(e->key, key, sizeof(e->key) - 1);\n            e->key[sizeof(e->key) - 1] = '\\0';\n            e->data = malloc(len);\n            if (!e->data) return -ENOMEM;\n            memcpy(e->data, data, len);\n            e->len = len;\n            e->expires_ms = ttl_ms ? (now_ms + ttl_ms) : 0;\n            e->valid = true;\n            c->count++;\n            return 0;\n        }\n    }\n    return -1;\n}\n```\n[/INST][THINK][/THINK]```c\n"
    };
    const char *wlabels[5] = {"prose", "code", "table", "edit", "repo"};
    uint32_t wtoks[2048];
    for (int w = 0; w < 5; w++) {
        int wn = nano_encode(e, prompts[w], true, wtoks, 2048);
        double tgs[3], als[3], ws[3];
        hash_cap_t pv = {0};
        nano_stats_t last_st = {0};
        for (int r = 0; r < 3; r++) {
            nano_generate(e, wtoks, (uint32_t)wn, 192, &sp, r == 0 ? hash_tok_cb : NULL, &pv, &st);
            tgs[r] = st.decode_tps; als[r] = st.spec_accept_len; ws[r] = st.watts;
            if (r == 0) last_st = st;
        }
        qsort(tgs, 3, sizeof(double), cmp_dbl);
        qsort(als, 3, sizeof(double), cmp_dbl);
        qsort(ws,  3, sizeof(double), cmp_dbl);
        double p0 = last_st.mtp_pos_att[0] ? (100.0 * (double)last_st.mtp_pos_acc[0] / (double)last_st.mtp_pos_att[0]) : 0.0;
        double p1 = last_st.mtp_pos_att[1] ? (100.0 * (double)last_st.mtp_pos_acc[1] / (double)last_st.mtp_pos_att[1]) : 0.0;
        printf("[SUITE] S=1 %-5s (MTP+PLU): tg192 = %6.2f tok/s | AL = %.2f (p0=%.0f%%/%llu p1=%.0f%%/%llu plu=%llu/%llu) | %.1f W | \"%s\"\n",
               wlabels[w], tgs[1], als[1],
               p0, (unsigned long long)last_st.mtp_pos_att[0],
               p1, (unsigned long long)last_st.mtp_pos_att[1],
               (unsigned long long)last_st.plu_rounds, (unsigned long long)last_st.spec_steps,
               ws[1], pv.preview);
    }

    // 7. Concurrent multi-session continuous batching: S=4 and S=8!
    double agg4 = 0, u4 = 0, w4 = 0, agg8 = 0, u8 = 0, w8 = 0;
    nano_bench_concurrent(e, 4, plong, 512, 64, &agg4, &u4, &w4);
    printf("[SUITE] Concurrent S=4: agg = %6.2f tok/s (%.2f tok/s/user) | %.1f W (%.2f tok/J)\n",
           agg4, u4, w4, w4 > 0.1 ? agg4 / w4 : 0.0);
    nano_bench_concurrent(e, 8, plong, 512, 64, &agg8, &u8, &w8);
    printf("[SUITE] Concurrent S=8: agg = %6.2f tok/s (%.2f tok/s/user) | %.1f W (%.2f tok/J)\n",
           agg8, u8, w8, w8 > 0.1 ? agg8 / w8 : 0.0);

    free(plong);
    nano_close(e);
    return 0;
}

// HTTP Server lives in src/nano/nano_server.c (full Mistral 5 Nano template, raw tok_id streaming tool calls, prefix checkpoint cache!)

static int cmd_serve(int argc, char **argv) {
    const char *model = NULL, *mtp = NULL, *host = "127.0.0.1", *telem = NULL, *tp_peer = NULL, *auth_file = NULL;
    int port = 8080, trunk_mode = NANO_TRUNK_Q8;
    bool stateless = false;
    uint32_t max_ctx = 32768, tp_w = 1, tp_r = 0, tp_wm = 0, max_sess = 1;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { print_usage(argv[0]); return 0; }
        else if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model = argv[++i];
        else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) mtp = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--bind") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--sessions") == 0 && i + 1 < argc) max_sess = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--trunk") == 0 && i + 1 < argc) trunk_mode = parse_trunk_mode(argv[++i]);
        else if (strcmp(argv[i], "--stateless") == 0) stateless = true;
        else if ((strcmp(argv[i], "--telemetry-jsonl") == 0 || strcmp(argv[i], "--telemetry-log") == 0) && i + 1 < argc) telem = argv[++i];
        else if (strcmp(argv[i], "--auth-token-file") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "--auth-token-file requires a path argument\n"); return 1; }
            auth_file = argv[++i];
        }
        else parse_tp_arg(argc, argv, &i, &tp_w, &tp_r, &tp_wm, &tp_peer);
    }
    if (!model) { fprintf(stderr, "Missing -m <model.gguf>\n"); return 1; }
    if (auth_file) {
        jko_auth_t precheck;
        if (jko_auth_load_file(&precheck, auth_file) != 0) return 1;
        jko_auth_clear(&precheck);
    }
    nano_config_t cfg = {
        .max_ctx = max_ctx, .max_batch = 1024, .max_sessions = max_sess,
        .trunk_mode = trunk_mode, .use_f16_router = true,
        .enable_mtp = (mtp != NULL), .enable_plu = true,
        .mtp_steps = 3, .mtp_shortlist = NANO_VOCAB, .plu_max_draft = 7,
        .tp_world = tp_w, .tp_rank = tp_r, .tp_wire_mode = tp_wm, .tp_peer = tp_peer
    };
    nano_engine_t *e = nano_open(model, mtp, &cfg);
    if (!e) return 1;
    int rc = (tp_w == 2 && tp_r == 1) ? nano_worker_loop(e) : nano_serve_http_auth(e, host, port, telem, auth_file, stateless);
    nano_close(e);
    return rc;
}

int main(int argc, char **argv) {
    if (argc < 2 || strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
        print_usage(argv[0]);
        return 0;
    }
    if (strcmp(argv[1], "verify") == 0) return cmd_verify(argc, argv);
    if (strcmp(argv[1], "run") == 0)    return cmd_run(argc, argv);
    if (strcmp(argv[1], "bench") == 0)  return cmd_bench(argc, argv);
    if (strcmp(argv[1], "suite") == 0)  return cmd_suite(argc, argv);
    if (strcmp(argv[1], "serve") == 0)  return cmd_serve(argc, argv);
    if (strcmp(argv[1], "worker") == 0) return cmd_serve(argc, argv);
    print_usage(argv[0]);
    return 1;
}
