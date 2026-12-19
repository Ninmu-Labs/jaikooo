// jaikooo-nano — Bare-Metal CLI, Benchmark Suite & OpenAI HTTP Server for Mistral 5 Nano
// Ninmu Labs — MIT License

#include "nano_engine.h"
#include "../jaikooo.h"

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
        "jaikooo-nano v1.0 — Bare-Metal Mistral 5 Nano (95B-A7B) Engine for AMD Strix Halo (gfx1151)\n"
        "Usage:\n"
        "  %s verify -m <model.gguf> [-p <prompt>] [--trunk q8|i4|i4-all]\n"
        "  %s run    -m <model.gguf> [--mtp <mtp.gguf>] [-p <prompt>] [-n <toks>] [--trunk q8|i4|i4-all] [--temp <t>] [--no-plu] [--no-mtp] [--chat]\n"
        "  %s bench  -m <model.gguf> [--mtp <mtp.gguf>] [--pp <len>] [--tg <len>] [--runs <r>] [--sessions <1..8>] [--workload prose|code|edit] [--trunk q8|i4|i4-all] [--no-plu] [--no-mtp]\n"
        "  %s serve  -m <model.gguf> [--mtp <mtp.gguf>] [--host <addr>] [--port <port>] [--ctx <n>] [--trunk q8|i4|i4-all]\n",
        argv0, argv0, argv0, argv0);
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
    const char *model = NULL;
    const char *prompt = "The capital of France is";
    int trunk_mode = NANO_TRUNK_Q8;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { print_usage(argv[0]); return 0; }
        else if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--trunk") == 0 && i + 1 < argc) trunk_mode = parse_trunk_mode(argv[++i]);
    }
    if (!model) { fprintf(stderr, "Missing -m <model.gguf>\n"); return 1; }
    nano_config_t cfg = {
        .max_ctx = 4096, .max_batch = 512, .max_sessions = 1,
        .trunk_mode = trunk_mode, .use_f16_router = (trunk_mode > 0),
        .enable_mtp = false, .enable_plu = false
    };
    nano_engine_t *e = nano_open(model, NULL, &cfg);
    if (!e) return 1;

    uint32_t toks[512];
    int n = nano_encode(e, prompt, true, toks, 512);
    printf("[oracle] Prompt: \"%s\" -> %d tokens: [", prompt, n);
    for (int i = 0; i < n; i++) printf("%u%s", toks[i], i + 1 < n ? ", " : "]\n");

    int rc = nano_verify_oracle(e, toks, (uint32_t)n);
    nano_close(e);
    return rc;
}

static int cmd_run(int argc, char **argv) {
    const char *model = NULL, *mtp = NULL;
    const char *prompt = "The capital of France is";
    int max_toks = 128, trunk_mode = NANO_TRUNK_I4_ALL, mtp_steps = 3, mtp_sl = NANO_VOCAB;
    float temp = 0.0f;
    bool chat = false, use_plu = true, use_mtp = true;
    uint32_t max_ctx = 32768;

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
    }
    if (!model) { fprintf(stderr, "Missing -m <model.gguf>\n"); return 1; }

    nano_config_t cfg = {
        .max_ctx = max_ctx, .max_batch = 1024, .max_sessions = 1,
        .trunk_mode = trunk_mode, .use_f16_router = true,
        .enable_mtp = (mtp != NULL && use_mtp), .enable_plu = use_plu,
        .mtp_steps = mtp_steps, .mtp_shortlist = mtp_sl, .plu_max_draft = 7
    };
    nano_engine_t *e = nano_open(model, mtp, &cfg);
    if (!e) return 1;

    char *fmt_buf = NULL;
    const char *in_text = prompt;
    if (chat) {
        size_t fl = strlen(prompt) + 128;
        fmt_buf = malloc(fl);
        snprintf(fmt_buf, fl, "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]%s[/INST]", prompt);
        in_text = fmt_buf;
    }

    uint32_t *toks = malloc(max_ctx * sizeof(uint32_t));
    int n = nano_encode(e, in_text, true, toks, (int)max_ctx);
    free(fmt_buf);

    nano_sample_t sp = { .temperature = temp, .top_p = 0.95f, .top_k = 40, .repeat_penalty = 1.0f, .seed = 42 };
    nano_stats_t st = {0};
    nano_generate(e, toks, (uint32_t)n, max_toks, &sp, stream_stdout_cb, NULL, &st);
    printf("\n\n[jaikooo-nano] pp=%d tok (%.1f tok/s, %.1f ms) | tg=%d tok (%.2f tok/s, AL=%.2f) | %.1f W (%.2f tok/J) | %.2f GiB GTT\n",
           st.prompt_tokens, st.prefill_tps, st.prefill_ms,
           st.generated_tokens, st.decode_tps, st.spec_accept_len,
           st.watts, st.watts > 0.1 ? st.decode_tps / st.watts : 0.0, st.gpu_gib);

    free(toks);
    nano_close(e);
    return 0;
}

static int cmd_bench(int argc, char **argv) {
    const char *model = NULL, *mtp = NULL, *workload = "prose";
    int pp_len = 512, tg_len = 128, runs = 3, sessions = 1;
    int trunk_mode = NANO_TRUNK_I4_ALL, mtp_steps = 3, mtp_sl = NANO_VOCAB;
    bool use_plu = true, use_mtp = true;
    uint32_t max_ctx = 32768;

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
        .mtp_steps = mtp_steps, .mtp_shortlist = mtp_sl, .plu_max_draft = 7
    };
    nano_engine_t *e = nano_open(model, mtp, &cfg);
    if (!e) return 1;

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
    const char *model = NULL, *mtp = NULL;
    int trunk_mode = NANO_TRUNK_I4_ALL;
    bool do_long = false, do_profile = false;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model = argv[++i];
        else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) mtp = argv[++i];
        else if (strcmp(argv[i], "--trunk") == 0 && i + 1 < argc) trunk_mode = parse_trunk_mode(argv[++i]);
        else if (strcmp(argv[i], "--long") == 0) do_long = true;
        else if (strcmp(argv[i], "--profile") == 0) do_profile = true;
    }
    if (!model) { fprintf(stderr, "Missing -m <model.gguf>\n"); return 1; }
    nano_config_t cfg = {
        .max_ctx = do_long ? 32768 : 4096, .max_batch = 1024, .max_sessions = 8,
        .trunk_mode = trunk_mode, .use_f16_router = true,
        .enable_mtp = (mtp != NULL), .enable_plu = true,
        .mtp_steps = 3, .mtp_shortlist = NANO_VOCAB, .plu_max_draft = 7
    };
    nano_engine_t *e = nano_open(model, mtp, &cfg);
    if (!e) return 1;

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
        nano_generate(e, plong, 3200, 64, &sp, NULL, NULL, &st);
        printf("[SUITE] Context 3.2k   (B=1024 WMMA): pp3200 = %7.1f tok/s | tg64 = %6.2f tok/s | AL = %.2f | %.1f W\n",
               st.prefill_tps, st.decode_tps, st.spec_accept_len, st.watts);
        nano_generate(e, plong, 30600, 64, &sp, NULL, NULL, &st);
        printf("[SUITE] Context 30.6k  (Sparse Idx ): pp30.6k= %7.1f tok/s | tg64 = %6.2f tok/s | AL = %.2f | %.1f W\n",
               st.prefill_tps, st.decode_tps, st.spec_accept_len, st.watts);
    }

    // 6. Speculative (MTP + PLU) on prose, code, tables, and code-edit (median of 3!)
    const char *prompts[4] = {
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Explain how modern unified memory architectures improve LLM inference bandwidth on APUs in two clear paragraphs.[/INST][THINK][/THINK]",
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Write a complete, clean C implementation of a lock-free ring buffer with init, push, pop, and size functions.[/INST][THINK][/THINK]```c\n",
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Create a clean Markdown comparison table of 10 sorting algorithms with columns: Algorithm, Best, Average, Worst, Space, Stable.[/INST][THINK][/THINK]\n| Algorithm |",
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Rewrite the following C struct and functions verbatim, renaming `vec3` to `vec3f` and `float` to `double`:\n```c\ntypedef struct { float x, y, z; } vec3;\nstatic inline vec3 vec3_add(vec3 a, vec3 b) { return (vec3){a.x + b.x, a.y + b.y, a.z + b.z}; }\nstatic inline vec3 vec3_sub(vec3 a, vec3 b) { return (vec3){a.x - b.x, a.y - b.y, a.z - b.z}; }\nstatic inline vec3 vec3_mul(vec3 a, float s) { return (vec3){a.x * s, a.y * s, a.z * s}; }\nstatic inline float vec3_dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }\nstatic inline vec3 vec3_cross(vec3 a, vec3 b) { return (vec3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }\nstatic inline float vec3_len(vec3 a) { return sqrtf(vec3_dot(a, a)); }\nstatic inline vec3 vec3_norm(vec3 a) { float l = vec3_len(a); return l > 0 ? vec3_mul(a, 1.0f / l) : a; }\n```\n[/INST][THINK][/THINK]```c\n"
    };
    const char *wlabels[4] = {"prose", "code", "table", "edit"};
    uint32_t wtoks[1024];
    for (int w = 0; w < 4; w++) {
        int wn = nano_encode(e, prompts[w], true, wtoks, 1024);
        double tgs[3], als[3], ws[3];
        hash_cap_t pv = {0};
        for (int r = 0; r < 3; r++) {
            nano_generate(e, wtoks, (uint32_t)wn, 128, &sp, r == 0 ? hash_tok_cb : NULL, &pv, &st);
            tgs[r] = st.decode_tps; als[r] = st.spec_accept_len; ws[r] = st.watts;
        }
        qsort(tgs, 3, sizeof(double), cmp_dbl);
        qsort(als, 3, sizeof(double), cmp_dbl);
        qsort(ws,  3, sizeof(double), cmp_dbl);
        printf("[SUITE] S=1 %-5s (MTP+PLU): tg128 = %6.2f tok/s | AL = %.2f | %.1f W (%.2f tok/J) | \"%s\"\n",
               wlabels[w], tgs[1], als[1], ws[1], ws[1] > 0.1 ? tgs[1] / ws[1] : 0.0, pv.preview);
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

// ---------- Minimal OpenAI-Compatible HTTP Server ----------

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int s) { (void)s; g_stop = 1; }

static void json_escape_append(char *dst, size_t cap, size_t *len, const char *s) {
    for (; *s && *len + 6 < cap; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') { dst[(*len)++] = '\\'; dst[(*len)++] = (char)c; }
        else if (c == '\n') { dst[(*len)++] = '\\'; dst[(*len)++] = 'n'; }
        else if (c == '\r') { dst[(*len)++] = '\\'; dst[(*len)++] = 'r'; }
        else if (c == '\t') { dst[(*len)++] = '\\'; dst[(*len)++] = 't'; }
        else if (c >= 0x20) { dst[(*len)++] = (char)c; }
    }
    dst[*len] = '\0';
}

typedef struct {
    int fd; bool stream; char *out_buf; size_t out_len, out_cap; char req_id[40];
} http_cb_ctx_t;

static bool http_tok_cb(const char *utf8, uint32_t tok_id, void *user) {
    (void)tok_id;
    http_cb_ctx_t *c = (http_cb_ctx_t *)user;
    if (c->stream) {
        char esc[512]; size_t el = 0; esc[0] = '\0';
        json_escape_append(esc, sizeof(esc), &el, utf8);
        char pkt[1024];
        int n = snprintf(pkt, sizeof(pkt),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"model\":\"mistral5-nano\","
            "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n",
            c->req_id, esc);
        return send(c->fd, pkt, (size_t)n, MSG_NOSIGNAL) > 0;
    } else {
        size_t sl = strlen(utf8);
        if (c->out_len + sl + 1 > c->out_cap) {
            c->out_cap = (c->out_cap + sl + 4096) * 2;
            c->out_buf = realloc(c->out_buf, c->out_cap);
        }
        memcpy(c->out_buf + c->out_len, utf8, sl + 1);
        c->out_len += sl;
        return true;
    }
}

static const char *find_json_str(const char *body, const char *key, char *out, size_t cap) {
    char pat[64]; snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(body, pat);
    if (!p) return NULL;
    p += strlen(pat);
    while (*p == ' ' || *p == ':' || *p == '\t' || *p == '\n') p++;
    if (*p == '[') {
        // Native OpenAI typed content array: [{"type":"text","text":"..."}]
        const char *tp = strstr(p, "\"text\"");
        if (!tp) return NULL;
        p = tp + 6;
        while (*p == ' ' || *p == ':' || *p == '\t' || *p == '\n') p++;
    }
    if (*p != '"') return NULL;
    p++;
    size_t n = 0;
    while (*p && *p != '"' && n + 1 < cap) {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n') out[n++] = '\n';
            else if (*p == 't') out[n++] = '\t';
            else if (*p == 'r') out[n++] = '\r';
            else out[n++] = *p;
        } else out[n++] = *p;
        p++;
    }
    out[n] = '\0';
    return out;
}

int nano_serve_http(nano_engine_t *e, const char *bind_addr, int port) {
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { perror("socket"); return 1; }
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr = { .sin_family = AF_INET, .sin_port = htons((uint16_t)port) };
    inet_pton(AF_INET, bind_addr, &addr.sin_addr);
    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0) { perror("bind"); close(srv); return 1; }
    listen(srv, 16);
    fprintf(stderr, "[jaikooo-nano] Serving OpenAI API on http://%s:%d\n", bind_addr, port);

    uint64_t req_seq = 0;
    while (!g_stop) {
        int fd = accept(srv, NULL, NULL);
        if (fd < 0) continue;
        char *buf = calloc(1, 131072);
        ssize_t n = recv(fd, buf, 131071, 0);
        if (n <= 0) { free(buf); close(fd); continue; }

        if (strncmp(buf, "GET /health", 11) == 0) {
            const char *r = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\n\r\n{\"status\":\"ok\"}";
            send(fd, r, strlen(r), MSG_NOSIGNAL);
        } else if (strncmp(buf, "GET /v1/models", 14) == 0) {
            const char *b = "{\"object\":\"list\",\"data\":[{\"id\":\"mistral5-nano\",\"object\":\"model\"}]}";
            char hdr[256];
            int hl = snprintf(hdr, sizeof(hdr), "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n", strlen(b));
            send(fd, hdr, (size_t)hl, MSG_NOSIGNAL);
            send(fd, b, strlen(b), MSG_NOSIGNAL);
        } else if (strstr(buf, "POST /v1/chat/completions") || strstr(buf, "POST /v1/completions")) {
            const char *body = strstr(buf, "\r\n\r\n");
            body = body ? body + 4 : "";
            char prompt[32768] = {0};
            if (!find_json_str(body, "content", prompt, sizeof(prompt)))
                find_json_str(body, "prompt", prompt, sizeof(prompt));
            bool stream = (strstr(body, "\"stream\":true") != NULL || strstr(body, "\"stream\": true") != NULL);
            int max_toks = 256;
            const char *mt = strstr(body, "\"max_tokens\"");
            if (mt) { mt = strchr(mt, ':'); if (mt) max_toks = atoi(mt + 1); }
            float temp = 0.0f;
            const char *tp = strstr(body, "\"temperature\"");
            if (tp) { tp = strchr(tp, ':'); if (tp) temp = strtof(tp + 1, NULL); }

            char formatted[34000];
            snprintf(formatted, sizeof(formatted),
                     "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]%s[/INST]", prompt);
            uint32_t *toks = malloc(32768 * sizeof(uint32_t));
            int nt = nano_encode(e, formatted, true, toks, 32768);

            http_cb_ctx_t ctx = { .fd = fd, .stream = stream, .out_buf = calloc(1, 4096), .out_cap = 4096 };
            snprintf(ctx.req_id, sizeof(ctx.req_id), "chatcmpl-nano-%llu", (unsigned long long)(++req_seq));

            if (stream) {
                const char *sh = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                send(fd, sh, strlen(sh), MSG_NOSIGNAL);
            }

            nano_sample_t sp = { .temperature = temp, .top_p = 0.95f, .top_k = 40, .repeat_penalty = 1.0f };
            nano_stats_t st = {0};
            nano_generate(e, toks, (uint32_t)nt, max_toks, &sp, http_tok_cb, &ctx, &st);
            const char *fr = (st.hit_eos) ? "stop" : "length";

            if (stream) {
                char endp[512];
                int el = snprintf(endp, sizeof(endp),
                    "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"model\":\"mistral5-nano\","
                    "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}\n\n"
                    "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"model\":\"mistral5-nano\","
                    "\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}\n\ndata: [DONE]\n\n",
                    ctx.req_id, fr, ctx.req_id, st.prompt_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens);
                send(fd, endp, (size_t)el, MSG_NOSIGNAL);
            } else {
                size_t ecap = ctx.out_len * 2 + 1024;
                char *esc = malloc(ecap); size_t el = 0; esc[0] = '\0';
                json_escape_append(esc, ecap, &el, ctx.out_buf);
                char *resp = malloc(el + 1024);
                int rl = snprintf(resp, el + 1024,
                    "{\"id\":\"%s\",\"object\":\"chat.completion\",\"model\":\"mistral5-nano\","
                    "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},\"finish_reason\":\"%s\"}],"
                    "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                    ctx.req_id, esc, fr, st.prompt_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens);
                char hdr[256];
                int hl = snprintf(hdr, sizeof(hdr), "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n", rl);
                send(fd, hdr, (size_t)hl, MSG_NOSIGNAL);
                send(fd, resp, (size_t)rl, MSG_NOSIGNAL);
                free(resp); free(esc);
            }
            free(ctx.out_buf); free(toks);
        } else {
            const char *r = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n";
            send(fd, r, strlen(r), MSG_NOSIGNAL);
        }
        free(buf); close(fd);
    }
    close(srv);
    return 0;
}

static int cmd_serve(int argc, char **argv) {
    const char *model = NULL, *mtp = NULL, *host = "127.0.0.1";
    int port = 8080, trunk_mode = NANO_TRUNK_I4_ALL;
    uint32_t max_ctx = 32768;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { print_usage(argv[0]); return 0; }
        else if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model = argv[++i];
        else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) mtp = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--trunk") == 0 && i + 1 < argc) trunk_mode = parse_trunk_mode(argv[++i]);
    }
    if (!model) { fprintf(stderr, "Missing -m <model.gguf>\n"); return 1; }
    nano_config_t cfg = {
        .max_ctx = max_ctx, .max_batch = 1024, .max_sessions = 1,
        .trunk_mode = trunk_mode, .use_f16_router = true,
        .enable_mtp = (mtp != NULL), .enable_plu = true,
        .mtp_steps = 3, .mtp_shortlist = 32768, .plu_max_draft = 7
    };
    nano_engine_t *e = nano_open(model, mtp, &cfg);
    if (!e) return 1;
    int rc = nano_serve_http(e, host, port);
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
    print_usage(argv[0]);
    return 1;
}
