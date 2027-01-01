// jaikooo-glimmer — Bare-Metal CLI & Benchmark Suite for Meta Muse Glimmer 1.5 (30B Dense + DFlash-2)
// Ninmu Labs — MIT License

#include "glimmer_engine.h"
#include "../jaikooo.h"
#include "../server/jko_auth.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_usage(const char *argv0) {
    fprintf(stderr,
        "jaikooo-glimmer v0.1.0 — Bare-Metal Muse Glimmer 1.5 (30B Dense + DFlash-2) for AMD Strix Halo (gfx1151)\n"
        "Usage:\n"
        "  %s verify -m <model.gguf> [-p <prompt>] [--tp 2 --rank 0|1 --peer <ip:port> --tp-wire fp32|bf16|q8]\n"
        "  %s run    -m <model.gguf> [--draft <dflash.gguf>] [-p <prompt>] [-n <toks>] [--df-block <2..16>] [--hot-vocab <n>] [--no-plu] [--no-df] [--chat] [--tp 2 ...]\n"
        "  %s suite  -m <model.gguf> [--draft <dflash.gguf>] [--df-block <2..16>] [--hot-vocab <n>] [--long] [--tp 2 ...]\n"
        "  %s serve  -m <model.gguf> [--draft <dflash.gguf>] [--host <addr>] [--port <port>] [--ctx <n>] [--sessions <1..4>] [--telemetry-jsonl <path>] [--auth-token-file <path>] [--stateless] [--tp 2 ...]\n"
        "  %s worker -m <model.gguf> [--ctx <n>] [--sessions <1..4>] --tp 2 --rank 1 --peer <rank0-ip:port> [--tp-wire fp32|bf16|q8]\n",
        argv0, argv0, argv0, argv0, argv0);
}

static uint32_t parse_tp_wire(const char *s) {
    if (strcmp(s, "bf16") == 0) return 1U;
    if (strcmp(s, "q8") == 0 || strcmp(s, "int8") == 0) return 2U;
    return 0U;
}

static bool parse_tp_arg(int argc, char **argv, int *i, uint32_t *tp_w, uint32_t *tp_r, uint32_t *tp_wm, const char **tp_peer) {
    if (strcmp(argv[*i], "--tp") == 0 && *i + 1 < argc) { *tp_w = (uint32_t)atoi(argv[++(*i)]); return true; }
    if (strcmp(argv[*i], "--rank") == 0 && *i + 1 < argc) { *tp_r = (uint32_t)atoi(argv[++(*i)]); return true; }
    if (strcmp(argv[*i], "--peer") == 0 && *i + 1 < argc) { *tp_peer = argv[++(*i)]; return true; }
    if (strcmp(argv[*i], "--tp-wire") == 0 && *i + 1 < argc) { *tp_wm = parse_tp_wire(argv[++(*i)]); return true; }
    return false;
}

static bool stream_cb(const char *utf8, uint32_t tok_id, void *user) {
    (void)tok_id; (void)user;
    fputs(utf8, stdout);
    fflush(stdout);
    return true;
}

static int cmd_verify(int argc, char **argv) {
    const char *model = NULL, *tp_peer = NULL, *prompt = "The capital of France is";
    uint32_t tp_w = 1, tp_r = 0, tp_wm = 0;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) prompt = argv[++i];
        else parse_tp_arg(argc, argv, &i, &tp_w, &tp_r, &tp_wm, &tp_peer);
    }
    if (!model) { fprintf(stderr, "Missing -m <model.gguf>\n"); return 1; }
    glimmer_config_t cfg = {
        .max_ctx = 4096, .max_batch = 512, .max_sessions = 1,
        .tp_world = tp_w, .tp_rank = tp_r, .tp_wire_mode = tp_wm, .tp_peer = tp_peer
    };
    glimmer_engine_t *e = glimmer_open(model, NULL, &cfg);
    if (!e) return 1;
    if (tp_w == 2 && tp_r == 1) { int rc = glimmer_worker_loop(e); glimmer_close(e); return rc; }

    uint32_t toks[512];
    int n = glimmer_encode(e, prompt, true, toks, 512);
    printf("[oracle] Prompt: \"%s\" -> %d tokens: [", prompt, n);
    for (int i = 0; i < n; i++) printf("%u%s", toks[i], i + 1 < n ? ", " : "]\n");
    int rc = glimmer_verify_oracle(e, toks, (uint32_t)n);
    glimmer_close(e);
    return rc;
}

static int cmd_run(int argc, char **argv) {
    const char *model = NULL, *draft = NULL, *tp_peer = NULL, *prompt = "The capital of France is";
    int max_toks = 128, df_block = 16, hot_vocab = GLIM_VOCAB, plu_max = 63;
    bool chat = false, use_plu = true, use_df = true, use_tree = true;
    uint32_t max_ctx = 32768, tp_w = 1, tp_r = 0, tp_wm = 0;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model = argv[++i];
        else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc) draft = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) max_toks = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--df-block") == 0 && i + 1 < argc) df_block = atoi(argv[++i]);
        else if (strcmp(argv[i], "--hot-vocab") == 0 && i + 1 < argc) hot_vocab = atoi(argv[++i]);
        else if (strcmp(argv[i], "--plu-max") == 0 && i + 1 < argc) plu_max = atoi(argv[++i]);
        else if (strcmp(argv[i], "--chat") == 0) chat = true;
        else if (strcmp(argv[i], "--no-plu") == 0) use_plu = false;
        else if (strcmp(argv[i], "--no-df") == 0) use_df = false;
        else if (strcmp(argv[i], "--no-tree") == 0) use_tree = false;
        else parse_tp_arg(argc, argv, &i, &tp_w, &tp_r, &tp_wm, &tp_peer);
    }
    if (!model) { fprintf(stderr, "Missing -m <model.gguf>\n"); return 1; }

    glimmer_config_t cfg = {
        .max_ctx = max_ctx, .max_batch = 512, .max_sessions = 1,
        .enable_dflash = (draft != NULL && use_df), .enable_plu = use_plu, .enable_tree = use_tree,
        .df_block = df_block, .df_hot_vocab = hot_vocab, .plu_max_draft = plu_max,
        .tp_world = tp_w, .tp_rank = tp_r, .tp_wire_mode = tp_wm, .tp_peer = tp_peer
    };
    glimmer_engine_t *e = glimmer_open(model, draft, &cfg);
    if (!e) return 1;
    if (tp_w == 2 && tp_r == 1) { int rc = glimmer_worker_loop(e); glimmer_close(e); return rc; }

    uint32_t *toks = malloc(max_ctx * sizeof(uint32_t));
    if (!toks) { glimmer_close(e); return 1; }
    int n = 0;
    bool ok_tok = true;
    if (chat) {
        const struct { uint32_t ctrl; const char *lit; } segs[] = {
            { GLIM_BOS_TOK,   NULL },
            { GLIM_START_TOK, "system" },
            { GLIM_MSG_TOK,   "You are a helpful coding assistant. Reasoning strength: 8." },
            { GLIM_EOT_TOK,   NULL },
            { GLIM_START_TOK, "user" },
            { GLIM_MSG_TOK,   prompt },
            { GLIM_EOT_TOK,   NULL },
            { GLIM_START_TOK, "assistant" },
        };
        for (size_t s = 0; s < sizeof(segs) / sizeof(segs[0]) && ok_tok; s++) {
            if (n >= (int)max_ctx) { ok_tok = false; break; }
            toks[n++] = segs[s].ctrl;
            if (segs[s].lit && segs[s].lit[0]) {
                int rem = (int)max_ctx - n;
                int k = glimmer_encode_plain(e, segs[s].lit, toks + n, rem);
                if (k <= 0 || k >= rem) { ok_tok = false; break; }
                n += k;
            }
        }
    } else {
        n = glimmer_encode(e, prompt, true, toks, (int)max_ctx);
        ok_tok = (n > 0 && n < (int)max_ctx);
    }
    if (!ok_tok) {
        fprintf(stderr, "[jaikooo-glimmer] Prompt exceeds context window (%u tokens)\n", max_ctx);
        free(toks);
        glimmer_close(e);
        return 1;
    }

    glimmer_sample_t sp = { .temperature = 0.0f, .seed = 42 };
    glimmer_stats_t st = {0};
    int grc = glimmer_generate(e, toks, (uint32_t)n, max_toks, &sp, stream_cb, NULL, &st);
    if (grc < 0) {
        fprintf(stderr, "\n[jaikooo-glimmer] Generation failed\n");
        free(toks);
        glimmer_close(e);
        return 1;
    }
    printf("\n\n[jaikooo-glimmer] pp=%d (%.1f tok/s, %.1f ms) | tg=%d (%.2f tok/s, AL=%.2f, df=%.1f ms, ver=%.1f ms, tp=%.1f ms) | hash=%016llx | %.2f GiB GTT | %.0f MiB RSS\n",
           st.prompt_tokens, st.prefill_tps, st.prefill_ms,
           st.generated_tokens, st.decode_tps, st.spec_accept_len, st.df_ms, st.verify_ms, st.tp_comm_ms,
           (unsigned long long)st.greedy_hash, st.gpu_gib, st.rss_mib);
    free(toks);
    glimmer_close(e);
    return 0;
}

static int cmd_suite(int argc, char **argv) {
    const char *model = NULL, *draft = NULL, *tp_peer = NULL;
    int df_block = 16, hot_vocab = GLIM_VOCAB, plu_max = 63;
    float tree_temp = 1.32f, tree_ratio = 1.12f, cascade_th = 0.0f;
    bool run_long = false, use_tree = true;
    uint32_t tp_w = 1, tp_r = 0, tp_wm = 0;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model = argv[++i];
        else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc) draft = argv[++i];
        else if (strcmp(argv[i], "--df-block") == 0 && i + 1 < argc) df_block = atoi(argv[++i]);
        else if (strcmp(argv[i], "--hot-vocab") == 0 && i + 1 < argc) hot_vocab = atoi(argv[++i]);
        else if (strcmp(argv[i], "--plu-max") == 0 && i + 1 < argc) plu_max = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tree-temp") == 0 && i + 1 < argc) tree_temp = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--tree-ratio") == 0 && i + 1 < argc) tree_ratio = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--cascade") == 0 && i + 1 < argc) cascade_th = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--no-tree") == 0) use_tree = false;
        else if (strcmp(argv[i], "--long") == 0) run_long = true;
        else parse_tp_arg(argc, argv, &i, &tp_w, &tp_r, &tp_wm, &tp_peer);
    }
    if (!model) { fprintf(stderr, "Missing -m <model.gguf>\n"); return 1; }

    uint32_t max_ctx = run_long ? 36864 : 8192;
    glimmer_config_t cfg = {
        .max_ctx = max_ctx, .max_batch = 512, .max_sessions = 1,
        .enable_dflash = (draft != NULL), .enable_plu = true, .enable_tree = use_tree,
        .tree_temp = tree_temp, .tree_ratio = tree_ratio, .cascade_thresh = cascade_th,
        .df_block = df_block, .df_hot_vocab = hot_vocab, .plu_max_draft = plu_max,
        .tp_world = tp_w, .tp_rank = tp_r, .tp_wire_mode = tp_wm, .tp_peer = tp_peer
    };
    glimmer_engine_t *e = glimmer_open(model, draft, &cfg);
    if (!e) return 1;
    if (tp_w == 2 && tp_r == 1) { int rc = glimmer_worker_loop(e); glimmer_close(e); return rc; }

    // Warm up GPU DPM clocks before timing B=1
    { double wm = 0, wt = 0; glimmer_bench_batch(e, 16, 2, &wm, &wt); }
    printf("\n=== 1. Raw Batch Scaling (no speculation) ===\n");
    uint32_t bs[] = { 1, 4, 8, 16, 32, 48, 64, 128 };
    for (size_t i = 0; i < sizeof(bs)/sizeof(bs[0]); i++) {
        double ms = 0, tps = 0;
        int steps = bs[i] <= 32 ? 8 : 3;
        glimmer_bench_batch(e, bs[i], steps, &ms, &tps);
        printf("  B=%-3u: %7.2f ms/step | %7.2f tok/s\n", bs[i], ms, tps);
    }

    printf("\n=== 2. Greedy Speculation Parity & Workload Suite (128 tok each) ===\n");
    static const char *names[6] = { "prose", "code", "json_table", "edit", "repo_edit", "chat_code" };
    static const char *prompts[6] = {
        "Explain how unified memory architecture on modern APUs reduces data movement overhead between CPU and GPU during large language model inference.",
        "Write a clean, idiomatic C23 implementation of a thread-safe lock-free SPSC ring buffer with power-of-two capacity, acquire/release memory ordering, and batch push/pop functions:\n```c\n",
        "Generate a JSON array of 12 server health records with fields host, region, cpu_pct, mem_gib, latency_ms, status, and timestamp:\n```json\n[",
        "Refactor the following Python class by renaming every occurrence of `CacheEntry` to `SlotRecord` and `max_items` to `capacity`, keeping all logic and comments intact:\n```python\nclass CacheEntry:\n    def __init__(self, key: str, value: bytes, ttl: float = 60.0):\n        self.key = key\n        self.value = value\n        self.ttl = ttl\n\nclass LRUCache:\n    def __init__(self, max_items: int = 1024):\n        self.max_items = max_items\n        self.entries: dict[str, CacheEntry] = {}\n        self.order: list[str] = []\n\n    def put(self, key: str, value: bytes) -> CacheEntry:\n        entry = CacheEntry(key, value)\n        if key in self.entries:\n            self.order.remove(key)\n        elif len(self.entries) >= self.max_items:\n            oldest = self.order.pop(0)\n            del self.entries[oldest]\n        self.entries[key] = entry\n        self.order.append(key)\n        return entry\n```\nRefactored code:\n```python\n",
        "Update this C module so `ring_push` returns `-ENOSPC` when full and `ring_pop` returns `-ENOENT` when empty, while keeping all struct definitions, helper functions, and comments unchanged:\n```c\n#include <stdint.h>\n#include <stddef.h>\n#include <errno.h>\n\ntypedef struct {\n    uint32_t head;\n    uint32_t tail;\n    uint32_t mask;\n    uint64_t *buf;\n} ring_t;\n\nstatic inline int ring_init(ring_t *r, uint64_t *storage, uint32_t cap_pow2) {\n    if (!r || !storage || cap_pow2 < 2 || (cap_pow2 & (cap_pow2 - 1))) return -EINVAL;\n    r->head = 0;\n    r->tail = 0;\n    r->mask = cap_pow2 - 1;\n    r->buf  = storage;\n    return 0;\n}\n\nstatic inline uint32_t ring_len(const ring_t *r) {\n    return r->head - r->tail;\n}\n\nstatic inline int ring_push(ring_t *r, uint64_t v) {\n    if (ring_len(r) > r->mask) return -1;\n    r->buf[r->head & r->mask] = v;\n    r->head++;\n    return 0;\n}\n\nstatic inline int ring_pop(ring_t *r, uint64_t *out) {\n    if (r->head == r->tail) return -1;\n    *out = r->buf[r->tail & r->mask];\n    r->tail++;\n    return 0;\n}\n```\nUpdated C module:\n```c\n",
        "<|start|>system<|message|>You are a helpful AI assistant.\nReasoning strength: low.\n# Valid recipients: \"self\", \"user\".<|eot|><|start|>user<|message|>Write a clean C23 function to reverse a singly linked list in-place and include a short usage example.<|eot|><|start|>assistant"
    };

    uint32_t *toks = malloc(max_ctx * sizeof(uint32_t));
    glimmer_sample_t sp = { .temperature = 0.0f, .seed = 42 };

    // Verify exact parity (spec_off == spec_on) on prose (64 tokens)
    int np0 = glimmer_encode(e, prompts[0], true, toks, (int)max_ctx);
    glimmer_stats_t st_off = {0}, st_on = {0};
    glimmer_set_spec(e, false, false);
    glimmer_reset(e);
    glimmer_generate(e, toks, (uint32_t)np0, 64, &sp, NULL, NULL, &st_off);
    glimmer_set_spec(e, draft != NULL, true);
    glimmer_reset(e);
    glimmer_generate(e, toks, (uint32_t)np0, 64, &sp, NULL, NULL, &st_on);
    printf("  [parity] spec_off=%016llx (%.2f tok/s) vs spec_on=%016llx (%.2f tok/s, AL=%.2f) -> %s\n",
           (unsigned long long)st_off.greedy_hash, st_off.decode_tps,
           (unsigned long long)st_on.greedy_hash, st_on.decode_tps, st_on.spec_accept_len,
           st_off.greedy_hash == st_on.greedy_hash ? "EXACT PASS" : "MISMATCH!");

    for (int w = 0; w < 6; w++) {
        glimmer_reset(e);
        int np = glimmer_encode(e, prompts[w], true, toks, (int)max_ctx);
        glimmer_stats_t st = {0};
        glimmer_generate(e, toks, (uint32_t)np, 128, &sp, NULL, NULL, &st);
        printf("  %-10s: %6.2f tok/s | AL=%4.2f | pp=%6.1f pp/s | df=%5.1f ms (%llu) | ver=%6.1f ms | plu=%llu | hash=%016llx\n",
               names[w], st.decode_tps, st.spec_accept_len, st.prefill_tps,
               st.df_ms, (unsigned long long)st.df_calls, st.verify_ms,
               (unsigned long long)st.plu_rounds, (unsigned long long)st.greedy_hash);
    }

    if (run_long) {
        printf("\n=== 3. Long-Context Scaling (16K & 32K prefill + 64 tok decode) ===\n");
        const uint32_t lens[2] = { 16384, 32768 };
        int base_n = glimmer_encode(e, prompts[1], true, toks, 2048);
        for (int li = 0; li < 2; li++) {
            uint32_t L = lens[li];
            if (L + 128 > max_ctx) continue;
            for (uint32_t i = (uint32_t)base_n; i < L; i++) toks[i] = toks[1 + (i % (uint32_t)(base_n - 1))];
            glimmer_reset(e);
            glimmer_stats_t st = {0};
            glimmer_generate(e, toks, L, 64, &sp, NULL, NULL, &st);
            printf("  ctx=%-5u : %6.2f tok/s | AL=%4.2f | pp=%6.1f pp/s (%.2fs) | df=%5.1f ms (%llu) | ver=%6.1f ms\n",
                   L, st.decode_tps, st.spec_accept_len, st.prefill_tps, st.prefill_ms / 1000.0,
                   st.df_ms, (unsigned long long)st.df_calls, st.verify_ms);
        }
    }

    free(toks);
    glimmer_close(e);
    return 0;
}

static int cmd_worker(int argc, char **argv) {
    const char *model = NULL, *draft = NULL, *tp_peer = NULL;
    int df_block = 16;
    uint32_t max_ctx = 32768, max_sessions = 1, tp_w = 2, tp_r = 1, tp_wm = 0;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model = argv[++i];
        else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc) draft = argv[++i];
        else if (strcmp(argv[i], "--df-block") == 0 && i + 1 < argc) df_block = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--sessions") == 0 && i + 1 < argc) max_sessions = (uint32_t)atoi(argv[++i]);
        else parse_tp_arg(argc, argv, &i, &tp_w, &tp_r, &tp_wm, &tp_peer);
    }
    if (!model || !tp_peer) { fprintf(stderr, "worker requires -m <model> --peer <ip:port>\n"); return 1; }
    glimmer_config_t cfg = {
        .max_ctx = max_ctx, .max_batch = 512, .max_sessions = max_sessions,
        .enable_dflash = (draft != NULL), .df_block = df_block,
        .tp_world = 2, .tp_rank = 1, .tp_wire_mode = tp_wm, .tp_peer = tp_peer
    };
    glimmer_engine_t *e = glimmer_open(model, draft, &cfg);
    if (!e) return 1;
    int rc = glimmer_worker_loop(e);
    glimmer_close(e);
    return rc;
}

static int cmd_serve(int argc, char **argv) {
    const char *model = NULL, *draft = NULL, *host = "127.0.0.1", *tp_peer = NULL, *telem = NULL, *auth_file = NULL;
    const char *mname = "Muse-Glimmer-1.5-30B";
    int port = 11438, df_block = 16, hot_vocab = GLIM_VOCAB, plu_max = 63;
    bool use_tree = true, stateless = false;
    uint32_t max_ctx = 65536, max_sessions = 1, tp_w = 1, tp_r = 0, tp_wm = 0;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model = argv[++i];
        else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc) draft = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--bind") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--sessions") == 0 && i + 1 < argc) max_sessions = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--df-block") == 0 && i + 1 < argc) df_block = atoi(argv[++i]);
        else if (strcmp(argv[i], "--hot-vocab") == 0 && i + 1 < argc) hot_vocab = atoi(argv[++i]);
        else if (strcmp(argv[i], "--plu-max") == 0 && i + 1 < argc) plu_max = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-tree") == 0) use_tree = false;
        else if (strcmp(argv[i], "--stateless") == 0) stateless = true;
        else if ((strcmp(argv[i], "--telemetry-jsonl") == 0 || strcmp(argv[i], "--telemetry-log") == 0) && i + 1 < argc) telem = argv[++i];
        else if (strcmp(argv[i], "--auth-token-file") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "--auth-token-file requires a path argument\n"); return 1; }
            auth_file = argv[++i];
        }
        else parse_tp_arg(argc, argv, &i, &tp_w, &tp_r, &tp_wm, &tp_peer);
    }
    if (!model) { fprintf(stderr, "serve requires -m <model.gguf>\n"); return 1; }
    if (auth_file) {
        jko_auth_t precheck;
        if (jko_auth_load_file(&precheck, auth_file) != 0) return 1;
        jko_auth_clear(&precheck);
    }
    glimmer_config_t cfg = {
        .max_ctx = max_ctx, .max_batch = 512, .max_sessions = max_sessions,
        .enable_dflash = (draft != NULL), .enable_plu = true, .enable_tree = use_tree,
        .df_block = df_block, .df_hot_vocab = hot_vocab, .plu_max_draft = plu_max,
        .tp_world = tp_w, .tp_rank = tp_r, .tp_wire_mode = tp_wm, .tp_peer = tp_peer
    };
    glimmer_engine_t *e = glimmer_open(model, draft, &cfg);
    if (!e) return 1;
    int rc = glimmer_run_server_ex(e, host, port, mname, telem, auth_file, stateless);
    glimmer_close(e);
    return rc;
}

int main(int argc, char **argv) {
    if (argc < 2) { print_usage(argv[0]); return 1; }
    if (strcmp(argv[1], "verify") == 0) return cmd_verify(argc, argv);
    if (strcmp(argv[1], "run")    == 0) return cmd_run(argc, argv);
    if (strcmp(argv[1], "suite")  == 0) return cmd_suite(argc, argv);
    if (strcmp(argv[1], "worker") == 0) return cmd_worker(argc, argv);
    if (strcmp(argv[1], "serve")  == 0) return cmd_serve(argc, argv);
    print_usage(argv[0]);
    return 1;
}
