// jaikooo-braid — Interactive Multi-Turn REPL (chat) & OpenAI-Compatible HTTP/SSE Server (serve)
// Ninmu Labs (London, UK) — MIT License

#include "ds41_engine.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_braid_stop = 0;

static void braid_sig_handler(int sig) {
    (void)sig;
    g_braid_stop = 1;
}

static bool chat_stream_cb(const char *piece, size_t len, void *ctx) {
    (void)ctx;
    if (g_braid_stop) return false;
    fwrite(piece, 1, len, stdout);
    fflush(stdout);
    return true;
}

int braid_cmd_chat(ds41_engine_t *eng, uint32_t max_tok) {
    signal(SIGINT, braid_sig_handler);
    printf("\n========================================================================\n");
    printf("  jaikooo-braid chat — %s (Ninmu Labs)\n", ds41_model_name(eng));
    printf("  Commands: /clear (reset KV) | /stats | /quit\n");
    printf("========================================================================\n\n");

    uint32_t cur_pos = 0;
    char line[16384];
    while (!g_braid_stop) {
        printf("\033[1;36mYou>\033[0m ");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        size_t n = strlen(line);
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
        if (n == 0) continue;
        if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0) break;
        if (strcmp(line, "/clear") == 0) {
            ds41_reset_kv(eng);
            cur_pos = 0;
            printf("  [KV cache cleared]\n\n");
            continue;
        }
        if (strcmp(line, "/stats") == 0) {
            ds41_stats_t s = ds41_last_stats(eng);
            printf("  [Stats] ctx=%u | prefill=%.1f tok/s | decode=%.2f tok/s | residency=%.1f%% | draft=%s\n\n",
                   cur_pos, s.prefill_tps, s.decode_tps, s.resident_pct,
                   ds41_has_draft(eng) ? "DSpark" : "off");
            continue;
        }

        printf("\033[1;32mDeepSeek>\033[0m ");
        fflush(stdout);
        ds41_stats_t st = {0};
        ds41_generate_stream(eng, line, max_tok, false, cur_pos == 0, &cur_pos, chat_stream_cb, NULL, &st);
        printf("\n\033[2m  [%u tok | %.2f tok/s | prefill %.1f tok/s | ctx %u]\033[0m\n\n",
               st.gen_tokens, st.decode_tps, st.prefill_tps, cur_pos);
    }
    return 0;
}

// ---------- Minimal Zero-Dependency JSON & HTTP/1.1 + SSE Helpers ----------

static void send_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = send(fd, buf + off, len - off, MSG_NOSIGNAL);
        if (w <= 0) break;
        off += (size_t)w;
    }
}

static size_t json_escape(const char *src, size_t len, char *dst, size_t cap) {
    size_t o = 0;
    for (size_t i = 0; i < len && o + 6 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"')       { dst[o++] = '\\'; dst[o++] = '"'; }
        else if (c == '\\') { dst[o++] = '\\'; dst[o++] = '\\'; }
        else if (c == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (c == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (c == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (c < 0x20)  { o += (size_t)snprintf(dst + o, cap - o, "\\u%04x", c); }
        else                { dst[o++] = (char)c; }
    }
    dst[o] = '\0';
    return o;
}

static const char *skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

static const char *parse_json_str(const char *p, char *out, size_t cap) {
    p = skip_ws(p);
    if (*p != '"') return NULL;
    p++;
    size_t o = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            char ch = *p;
            if      (ch == 'n')  ch = '\n';
            else if (ch == 'r')  ch = '\r';
            else if (ch == 't')  ch = '\t';
            else if (ch == 'b')  ch = '\b';
            else if (ch == 'f')  ch = '\f';
            else if (ch == 'u' && p[1] && p[2] && p[3] && p[4]) {
                unsigned cp = 0;
                sscanf(p + 1, "%4x", &cp);
                p += 4;
                if (cp < 0x80 && o + 1 < cap) out[o++] = (char)cp;
                else if (cp < 0x800 && o + 2 < cap) {
                    out[o++] = (char)(0xC0 | (cp >> 6));
                    out[o++] = (char)(0x80 | (cp & 0x3F));
                } else if (o + 3 < cap) {
                    out[o++] = (char)(0xE0 | (cp >> 12));
                    out[o++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                    out[o++] = (char)(0x80 | (cp & 0x3F));
                }
                p++;
                continue;
            }
            if (o + 1 < cap) out[o++] = ch;
            p++;
        } else {
            if (o + 1 < cap) out[o++] = *p;
            p++;
        }
    }
    out[o] = '\0';
    return (*p == '"') ? p + 1 : p;
}

// Build DeepSeek-V4.1 formatted prompt from OpenAI messages[] array + optional sampling params
static bool parse_openai_request(const char *body, char *prompt_out, size_t pcap,
                                 uint32_t *out_max_tok, bool *out_stream,
                                 ds41_sampler_cfg_t *out_sampler) {
    *out_max_tok = 512;
    *out_stream  = false;
    if (out_sampler) {
        out_sampler->temp  = 0.0f;
        out_sampler->top_p = 1.0f;
        out_sampler->top_k = 0U;
        out_sampler->min_p = 0.0f;
        out_sampler->seed  = 0ULL;
    }
    prompt_out[0] = '\0';

    const char *ms = strstr(body, "\"max_tokens\"");
    if (!ms) ms = strstr(body, "\"max_completion_tokens\"");
    if (ms) {
        const char *c = strchr(ms, ':');
        if (c) {
            int v = atoi(c + 1);
            if (v > 0 && v <= 16384) *out_max_tok = (uint32_t)v;
        }
    }
    if (out_sampler) {
        const char *f;
        if ((f = strstr(body, "\"temperature\"")) != NULL) { const char *c = strchr(f, ':'); if (c) out_sampler->temp = (float)atof(c + 1); }
        if ((f = strstr(body, "\"top_p\"")) != NULL)       { const char *c = strchr(f, ':'); if (c) out_sampler->top_p = (float)atof(c + 1); }
        if ((f = strstr(body, "\"top_k\"")) != NULL)       { const char *c = strchr(f, ':'); if (c) { int v = atoi(c + 1); if (v > 0) out_sampler->top_k = (uint32_t)v; } }
        if ((f = strstr(body, "\"min_p\"")) != NULL)       { const char *c = strchr(f, ':'); if (c) out_sampler->min_p = (float)atof(c + 1); }
        if ((f = strstr(body, "\"seed\"")) != NULL)        { const char *c = strchr(f, ':'); if (c) out_sampler->seed = (uint64_t)strtoull(c + 1, NULL, 10); }
    }
    const char *st = strstr(body, "\"stream\"");
    if (st) {
        const char *c = strchr(st, ':');
        if (c) {
            c = skip_ws(c + 1);
            if (strncmp(c, "true", 4) == 0) *out_stream = true;
        }
    }
    bool want_think = false;
    const char *th = strstr(body, "\"enable_thinking\"");
    if (!th) th = strstr(body, "\"thinking\"");
    if (th) {
        const char *c = strchr(th, ':');
        if (c) {
            c = skip_ws(c + 1);
            if (strncmp(c, "true", 4) == 0) want_think = true;
        }
    }

    size_t po = (size_t)snprintf(prompt_out, pcap, "<｜begin▁of▁sentence｜>");
    char *content = malloc(pcap);
    if (!content) return false;
    const char *arr = strstr(body, "\"messages\"");
    if (!arr) {
        // Fallback: support /v1/completions "prompt" field
        const char *pr = strstr(body, "\"prompt\"");
        if (!pr) { free(content); return false; }
        const char *c = strchr(pr, ':');
        if (!c) { free(content); return false; }
        if (!parse_json_str(c + 1, content, pcap)) { free(content); return false; }
        snprintf(prompt_out + po, pcap - po, "<｜User｜>%s<｜Assistant｜>%s",
                 content, want_think ? "<think>" : "</think>");
        free(content);
        return true;
    }
    const char *p = strchr(arr, '[');
    if (!p) { free(content); return false; }
    p++;

    bool has_any = false;
    while (*p) {
        p = skip_ws(p);
        if (*p == ']' || *p == '\0') break;
        if (*p == ',') { p++; continue; }
        if (*p != '{') { p++; continue; }
        p++;
        char role[64] = {0};
        content[0] = '\0';
        int depth = 1;
        while (*p && depth > 0) {
            p = skip_ws(p);
            if (*p == '}') { depth--; p++; break; }
            if (*p == ',') { p++; continue; }
            if (*p == '"') {
                char key[64] = {0};
                p = parse_json_str(p, key, sizeof(key));
                if (!p) break;
                p = skip_ws(p);
                if (*p == ':') p++;
                p = skip_ws(p);
                if (strcmp(key, "role") == 0 && *p == '"') {
                    p = parse_json_str(p, role, sizeof(role));
                } else if (strcmp(key, "content") == 0 && *p == '"') {
                    p = parse_json_str(p, content, pcap);
                } else {
                    // Skip arbitrary JSON value
                    if (*p == '"') {
                        char dummy[64];
                        p = parse_json_str(p, dummy, sizeof(dummy));
                    } else if (*p == '{' || *p == '[') {
                        int d = 1; p++;
                        while (*p && d > 0) {
                            if (*p == '"') { char dm[32]; p = parse_json_str(p, dm, sizeof(dm)); continue; }
                            if (*p == '{' || *p == '[') d++;
                            else if (*p == '}' || *p == ']') d--;
                            p++;
                        }
                    } else {
                        while (*p && *p != ',' && *p != '}') p++;
                    }
                }
            } else {
                p++;
            }
        }
        if (role[0] && content[0] && po + 64 < pcap) {
            has_any = true;
            int w = 0;
            if (strcmp(role, "system") == 0) {
                w = snprintf(prompt_out + po, pcap - po, "<｜System｜>%s", content);
            } else if (strcmp(role, "user") == 0) {
                w = snprintf(prompt_out + po, pcap - po, "<｜User｜>%s", content);
            } else if (strcmp(role, "assistant") == 0) {
                w = snprintf(prompt_out + po, pcap - po, "<｜Assistant｜></think>%s<｜end▁of▁sentence｜>", content);
            }
            if (w > 0) po += ((size_t)w < pcap - po) ? (size_t)w : (pcap - po - 1);
        }
    }
    free(content);
    if (!has_any) return false;
    snprintf(prompt_out + po, pcap - po, "<｜Assistant｜>%s", want_think ? "<think>" : "</think>");
    return true;
}

typedef struct {
    int        fd;
    bool       stream;
    const char *model;
    long       created;
    char      *acc;
    size_t     acc_len;
    size_t     acc_cap;
    bool       aborted;
} sse_ctx_t;

static bool serve_stream_cb(const char *piece, size_t len, void *vctx) {
    sse_ctx_t *c = (sse_ctx_t *)vctx;
    if (g_braid_stop || c->aborted) return false;
    if (c->stream) {
        char esc[1024];
        json_escape(piece, len, esc, sizeof(esc));
        char chunk[1536];
        int n = snprintf(chunk, sizeof(chunk),
                         "data: {\"id\":\"chatcmpl-braid\",\"object\":\"chat.completion.chunk\","
                         "\"created\":%ld,\"model\":\"%s\","
                         "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n",
                         c->created, c->model, esc);
        if (n > 0) {
            ssize_t w = send(c->fd, chunk, (size_t)n, MSG_NOSIGNAL);
            if (w <= 0) { c->aborted = true; return false; }
        }
    } else {
        if (c->acc_len + len + 1 > c->acc_cap) {
            size_t ncap = (c->acc_cap ? c->acc_cap * 2 : 8192) + len;
            char *nb = realloc(c->acc, ncap);
            if (!nb) return false;
            c->acc = nb;
            c->acc_cap = ncap;
        }
        memcpy(c->acc + c->acc_len, piece, len);
        c->acc_len += len;
        c->acc[c->acc_len] = '\0';
    }
    return true;
}

static void send_http_json(int fd, int code, const char *status, const char *json_body) {
    char hdr[512];
    size_t blen = strlen(json_body);
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %d %s\r\n"
                        "Content-Type: application/json\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        "Access-Control-Allow-Headers: *\r\n"
                        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                        "Content-Length: %zu\r\n"
                        "Connection: close\r\n\r\n",
                        code, status, blen);
    send_all(fd, hdr, (size_t)hlen);
    send_all(fd, json_body, blen);
}

typedef struct {
    bool            active;
    int             cfd;
    char            path[256];
    sse_ctx_t       sctx;
    ds41_session_t *sess;
} serve_slot_t;

static void finish_serve_slot(serve_slot_t *sl, const char *mname, uint32_t slot_id) {
    if (!sl || !sl->active) return;
    ds41_stats_t st = ds41_session_stats(sl->sess);
    if (sl->sctx.stream) {
        if (!sl->sctx.aborted) {
            char done[768];
            snprintf(done, sizeof(done),
                     "data: {\"id\":\"chatcmpl-braid\",\"object\":\"chat.completion.chunk\","
                     "\"created\":%ld,\"model\":\"%s\","
                     "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],"
                     "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u},"
                     "\"timings\":{\"prefill_tps\":%.1f,\"decode_tps\":%.2f}}\n\n"
                     "data: [DONE]\n\n",
                     sl->sctx.created, mname,
                     st.prompt_tokens, st.gen_tokens, st.prompt_tokens + st.gen_tokens,
                     st.prefill_tps, st.decode_tps);
            send_all(sl->cfd, done, strlen(done));
        }
    } else if (!sl->sctx.aborted) {
        size_t ecap = (sl->sctx.acc_len * 6) + 1024;
        char *esc = malloc(ecap);
        char *resp = malloc(ecap + 1024);
        if (esc && resp) {
            json_escape(sl->sctx.acc ? sl->sctx.acc : "", sl->sctx.acc_len, esc, ecap);
            snprintf(resp, ecap + 1024,
                     "{\"id\":\"chatcmpl-braid\",\"object\":\"chat.completion\","
                     "\"created\":%ld,\"model\":\"%s\","
                     "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},\"finish_reason\":\"stop\"}],"
                     "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u},"
                     "\"timings\":{\"prefill_tps\":%.1f,\"decode_tps\":%.2f}}",
                     sl->sctx.created, mname, esc,
                     st.prompt_tokens, st.gen_tokens, st.prompt_tokens + st.gen_tokens,
                     st.prefill_tps, st.decode_tps);
            send_http_json(sl->cfd, 200, "OK", resp);
        }
        free(esc);
        free(resp);
    }
    fprintf(stderr, "  [serve slot=%u] POST %s | stream=%d | %u->%u tok | prefill=%.1f tok/s | decode=%.2f tok/s\n",
            slot_id, sl->path, (int)sl->sctx.stream, st.prompt_tokens, st.gen_tokens, st.prefill_tps, st.decode_tps);
    free(sl->sctx.acc);
    sl->sctx.acc = NULL;
    ds41_session_free(sl->sess);
    sl->sess = NULL;
    close(sl->cfd);
    sl->cfd = -1;
    sl->active = false;
}

int braid_cmd_serve(ds41_engine_t *eng, const char *bind_host, int port, uint32_t max_sessions) {
    if (max_sessions < 1U) max_sessions = 1U;
    if (max_sessions > DS41_MAX_SLOTS) max_sessions = DS41_MAX_SLOTS;

    signal(SIGINT,  braid_sig_handler);
    signal(SIGTERM, braid_sig_handler);
    signal(SIGPIPE, SIG_IGN);

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket"); return 1; }
    int one = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)port);
    if (inet_pton(AF_INET, bind_host, &addr.sin_addr) != 1) addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        fprintf(stderr, "[jaikooo-braid/serve] bind(%s:%d) failed: %s\n", bind_host, port, strerror(errno));
        close(sfd);
        return 1;
    }
    if (listen(sfd, 32) != 0) { perror("listen"); close(sfd); return 1; }

    const char *mname = ds41_model_name(eng);
    printf("========================================================================\n");
    printf("  jaikooo-braid HTTP/SSE Server — http://%s:%d (Ninmu Labs)\n", bind_host, port);
    printf("  Model    : %s (DSpark=%s | Slots=1..%u Continuous Batching)\n",
           mname, ds41_has_draft(eng) ? "active" : "off", max_sessions);
    printf("  Endpoints: GET /health | GET /v1/models | POST /v1/chat/completions\n");
    printf("========================================================================\n");
    fflush(stdout);

    size_t rbuf_cap   = 2 * 1024 * 1024;
    size_t prompt_cap = 1 * 1024 * 1024;
    char *rbuf = malloc(rbuf_cap);
    char *prompt_buf = malloc(prompt_cap);
    serve_slot_t slots[DS41_MAX_SLOTS];
    memset(slots, 0, sizeof(slots));
    for (uint32_t i = 0; i < DS41_MAX_SLOTS; i++) slots[i].cfd = -1;
    uint32_t rr_cursor = 0U;

    while (!g_braid_stop) {
        uint32_t n_active = 0U;
        for (uint32_t i = 0; i < max_sessions; i++) if (slots[i].active) n_active++;

        // Drain all queued incoming HTTP connections immediately (0ms poll while slots are active!)
        for (int burst = 0; burst < 16 && !g_braid_stop; burst++) {
            struct pollfd pfd = { .fd = sfd, .events = POLLIN, .revents = 0 };
            int timeout_ms = (n_active == 0U && burst == 0) ? 250 : 0;
            int pr = poll(&pfd, 1, timeout_ms);
            if (pr <= 0 || !(pfd.revents & POLLIN)) break;

            int cfd = accept(sfd, NULL, NULL);
            if (cfd < 0) break;
            setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            struct timeval rtv = { .tv_sec = 5, .tv_usec = 0 };
            setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));

            // Read HTTP headers + Content-Length body
            size_t total = 0;
            char *hdr_end = NULL;
            size_t content_len = 0;
            while (total + 1 < rbuf_cap) {
                ssize_t r = recv(cfd, rbuf + total, rbuf_cap - 1 - total, 0);
                if (r <= 0) break;
                total += (size_t)r;
                rbuf[total] = '\0';
                if (!hdr_end) {
                    hdr_end = strstr(rbuf, "\r\n\r\n");
                    if (hdr_end) {
                        const char *cl = strcasestr(rbuf, "Content-Length:");
                        if (cl && cl < hdr_end) content_len = (size_t)atoll(cl + 15);
                    }
                }
                if (hdr_end) {
                    size_t got_body = total - (size_t)((hdr_end + 4) - rbuf);
                    if (got_body >= content_len) break;
                }
            }
            if (total == 0) { close(cfd); continue; }

            char method[16] = {0}, path[256] = {0};
            sscanf(rbuf, "%15s %255s", method, path);

            if (strcmp(method, "OPTIONS") == 0) {
                send_http_json(cfd, 200, "OK", "{}");
                close(cfd);
            } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
                ds41_stats_t s = ds41_last_stats(eng);
                char j[1024];
                snprintf(j, sizeof(j),
                         "{\"status\":\"ok\",\"engine\":\"jaikooo-braid\",\"model\":\"%s\","
                         "\"dspark\":%s,\"resident_pct\":%.1f,\"decode_tps\":%.2f,\"prefill_tps\":%.1f,"
                         "\"active_slots\":%u,\"max_slots\":%u}",
                         mname, ds41_has_draft(eng) ? "true" : "false",
                         s.resident_pct, s.decode_tps, s.prefill_tps, n_active, max_sessions);
                send_http_json(cfd, 200, "OK", j);
                close(cfd);
            } else if (strcmp(method, "GET") == 0 && (strcmp(path, "/v1/models") == 0 || strcmp(path, "/models") == 0)) {
                char j[1024];
                snprintf(j, sizeof(j),
                         "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"ninmu-labs\"}]}",
                         mname);
                send_http_json(cfd, 200, "OK", j);
                close(cfd);
            } else if (strcmp(method, "POST") == 0 &&
                       (strncmp(path, "/v1/chat/completions", 20) == 0 || strncmp(path, "/v1/completions", 15) == 0)) {
                int free_slot = -1;
                for (uint32_t i = 0; i < max_sessions; i++) {
                    if (!slots[i].active) { free_slot = (int)i; break; }
                }
                if (free_slot < 0) {
                    send_http_json(cfd, 503, "Service Unavailable",
                                   "{\"error\":\"all concurrent generation slots busy\"}");
                    close(cfd);
                    continue;
                }
                const char *body = hdr_end ? hdr_end + 4 : "";
                uint32_t max_tok = 512;
                bool stream = false;
                ds41_sampler_cfg_t samp = { .temp = 0.0f, .top_p = 1.0f, .top_k = 0U, .min_p = 0.0f, .seed = 0ULL };
                if (!parse_openai_request(body, prompt_buf, prompt_cap, &max_tok, &stream, &samp)) {
                    send_http_json(cfd, 400, "Bad Request", "{\"error\":\"missing messages or prompt\"}");
                    close(cfd);
                    continue;
                }
                if (ds41_switch_slot(eng, (uint32_t)free_slot) != 0) {
                    send_http_json(cfd, 503, "Service Unavailable",
                                   "{\"error\":\"insufficient GPU/UMA memory to allocate concurrent KV slot\"}");
                    close(cfd);
                    continue;
                }
                ds41_session_t *sess = ds41_session_create(eng, (uint32_t)free_slot, prompt_buf, max_tok, true, &samp);
                if (!sess) {
                    send_http_json(cfd, 500, "Internal Server Error", "{\"error\":\"session allocation failed\"}");
                    close(cfd);
                    continue;
                }
                serve_slot_t *sl = &slots[free_slot];
                sl->active = true;
                sl->cfd    = cfd;
                snprintf(sl->path, sizeof(sl->path), "%s", path);
                sl->sess   = sess;
                sl->sctx   = (sse_ctx_t){
                    .fd = cfd, .stream = stream, .model = mname, .created = (long)time(NULL),
                    .acc = NULL, .acc_len = 0, .acc_cap = 0, .aborted = false
                };
                if (stream) {
                    const char *shdr =
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/event-stream\r\n"
                        "Cache-Control: no-cache\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        "Connection: close\r\n\r\n";
                    send_all(cfd, shdr, strlen(shdr));
                }
                n_active++;
            } else {
                send_http_json(cfd, 404, "Not Found", "{\"error\":\"not found\"}");
                close(cfd);
            }
        }

        if (n_active == 0U) continue;

        // Round-robin step ONE active slot per outer loop so /health & new arrivals stay instant (<200ms)!
        uint32_t chosen = UINT32_MAX;
        for (uint32_t k = 0; k < max_sessions; k++) {
            uint32_t idx = (rr_cursor + k) % max_sessions;
            if (slots[idx].active) { chosen = idx; break; }
        }
        if (chosen == UINT32_MAX) continue;
        rr_cursor = (chosen + 1U) % max_sessions;

        serve_slot_t *sl = &slots[chosen];
        uint32_t quantum = (n_active == 1U) ? 32U : 12U;
        ds41_session_step(eng, sl->sess, quantum, serve_stream_cb, &sl->sctx);
        if (ds41_session_done(sl->sess) || sl->sctx.aborted) {
            finish_serve_slot(sl, mname, chosen);
        }
    }

    for (uint32_t i = 0; i < max_sessions; i++) {
        if (slots[i].active) {
            free(slots[i].sctx.acc);
            ds41_session_free(slots[i].sess);
            close(slots[i].cfd);
            slots[i].active = false;
        }
    }
    free(prompt_buf);
    free(rbuf);
    close(sfd);
    return 0;
}
