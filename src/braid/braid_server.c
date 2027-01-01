// jaikooo-braid — Interactive Multi-Turn REPL (chat) & OpenAI-Compatible HTTP/SSE Server (serve)
// Ninmu Labs (London, UK) — MIT License

#include "../jaikooo.h"
#include "../server/jko_auth.h"
#include "ds41_engine.h"

#include <arpa/inet.h>
#include <errno.h>
#include <limits.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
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
        if (ds41_generate_stream(eng, line, max_tok, false, cur_pos == 0, &cur_pos, chat_stream_cb, NULL, &st) < 0) {
            fprintf(stderr, "\n[jaikooo-braid] generation failed (prompt exceeds context or allocation failure)\n\n");
            continue;
        }
        printf("\n\033[2m  [%u tok | %.2f tok/s | prefill %.1f tok/s | ctx %u]\033[0m\n\n",
               st.gen_tokens, st.decode_tps, st.prefill_tps, cur_pos);
    }
    return 0;
}

// ============================================================================
// Dynamic String Buffer & Zero-Dependency Strict JSON Helpers
// ============================================================================

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} sbuf_t;

static void sbuf_free(sbuf_t *b) {
    free(b->data);
    b->data = NULL;
    b->len  = 0;
    b->cap  = 0;
}

static bool sbuf_reserve(sbuf_t *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return true;
    size_t ncap = b->cap ? b->cap * 2 : 256;
    while (ncap < b->len + extra + 1) ncap *= 2;
    char *nd = realloc(b->data, ncap);
    if (!nd) return false;
    b->data = nd;
    b->cap  = ncap;
    return true;
}

static bool sbuf_append(sbuf_t *b, const char *s, size_t n) {
    if (n == 0) {
        if (!b->data && !sbuf_reserve(b, 1)) return false;
        if (b->data) b->data[b->len] = '\0';
        return true;
    }
    if (!sbuf_reserve(b, n)) return false;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return true;
}

static bool sbuf_appends(sbuf_t *b, const char *s) {
    return sbuf_append(b, s, strlen(s));
}

static bool sbuf_append_json_escaped(sbuf_t *b, const char *s, size_t len) {
    if (!sbuf_reserve(b, len * 2 + 16)) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!sbuf_reserve(b, 8)) return false;
        if      (c == '"')  { b->data[b->len++] = '\\'; b->data[b->len++] = '"'; }
        else if (c == '\\') { b->data[b->len++] = '\\'; b->data[b->len++] = '\\'; }
        else if (c == '\n') { b->data[b->len++] = '\\'; b->data[b->len++] = 'n'; }
        else if (c == '\r') { b->data[b->len++] = '\\'; b->data[b->len++] = 'r'; }
        else if (c == '\t') { b->data[b->len++] = '\\'; b->data[b->len++] = 't'; }
        else if (c == '\b') { b->data[b->len++] = '\\'; b->data[b->len++] = 'b'; }
        else if (c == '\f') { b->data[b->len++] = '\\'; b->data[b->len++] = 'f'; }
        else if (c < 0x20)  { b->len += (size_t)snprintf(b->data + b->len, b->cap - b->len, "\\u%04x", c); }
        else                { b->data[b->len++] = (char)c; }
    }
    b->data[b->len] = '\0';
    return true;
}

static bool sbuf_appendf(sbuf_t *b, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) { va_end(ap2); return false; }
    if (!sbuf_reserve(b, (size_t)need)) { va_end(ap2); return false; }
    vsnprintf(b->data + b->len, b->cap - b->len, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)need;
    return true;
}

static bool send_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = send(fd, buf + off, len - off, MSG_NOSIGNAL);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

static const char *skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

static const char *find_json_balanced(const char *p, char open_c, char close_c) {
    if (!p || *p != open_c) return NULL;
    p++;
    bool in_str = false;
    int depth = 1;
    while (*p && depth > 0) {
        if (*p == '\\' && in_str && p[1]) { p += 2; continue; }
        if (*p == '"') in_str = !in_str;
        else if (!in_str) {
            if (*p == open_c) depth++;
            else if (*p == close_c) depth--;
        }
        p++;
    }
    return (depth == 0) ? p : NULL;
}

static const char *json_value_end(const char *p) {
    if (!p) return NULL;
    if (*p == '{') return find_json_balanced(p, '{', '}');
    if (*p == '[') return find_json_balanced(p, '[', ']');
    if (*p == '"') {
        for (p++; *p; p++) {
            if (*p == '"') return p + 1;
            if (*p == '\\' && p[1]) p++;
        }
        return NULL;
    }
    size_t n = strcspn(p, " \t\r\n,]}");
    return n ? p + n : NULL;
}

static const char *json_member(const char *obj, const char *key) {
    if (!obj || *obj != '{') return NULL;
    const char *p = skip_ws(obj + 1);
    size_t len = strlen(key);
    while (*p == '"') {
        const char *end = json_value_end(p);
        if (!end) break;
        bool match = ((size_t)(end - p) == len + 2) && (memcmp(p + 1, key, len) == 0);
        p = skip_ws(end);
        if (*p != ':') break;
        p = skip_ws(p + 1);
        if (match) return p;
        end = json_value_end(p);
        if (!end) break;
        p = skip_ws(end);
        if (*p != ',') break;
        p = skip_ws(p + 1);
    }
    return NULL;
}

static bool json_find_bool(const char *obj, const char *key, bool def) {
    const char *p = json_member(obj, key);
    if (!p) return def;
    size_t n = strcspn(p, " \t\r\n,]}");
    if (n == 4 && memcmp(p, "true", 4) == 0) return true;
    if (n == 5 && memcmp(p, "false", 5) == 0) return false;
    return def;
}

static float json_find_float(const char *obj, const char *key, float def) {
    const char *p = json_member(obj, key);
    if (p && ((*p >= '0' && *p <= '9') || *p == '-' || *p == '.')) return strtof(p, NULL);
    return def;
}

static int json_find_int(const char *obj, const char *key, int def) {
    const char *p = json_member(obj, key);
    if (!p || (*p != '-' && (*p < '0' || *p > '9'))) return def;
    long n = strtol(p, NULL, 10);
    if (n > INT_MAX) return INT_MAX;
    if (n < INT_MIN) return INT_MIN;
    return (int)n;
}

static uint64_t json_find_u64(const char *obj, const char *key, uint64_t def) {
    const char *p = json_member(obj, key);
    if (!p || *p < '0' || *p > '9') return def;
    return (uint64_t)strtoull(p, NULL, 10);
}

static const char *parse_json_str_sbuf(const char *p, sbuf_t *out) {
    if (!p || *p != '"') return NULL;
    p++;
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
                if (sscanf(p + 1, "%4x", &cp) == 1) {
                    p += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && p[1] == '\\' && p[2] == 'u' &&
                        p[3] && p[4] && p[5] && p[6]) {
                        unsigned low = 0;
                        if (sscanf(p + 3, "%4x", &low) == 1 && low >= 0xDC00 && low <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                            p += 6;
                        }
                    }
                    if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0xFFFD;
                    char u8[4];
                    size_t w = 0;
                    if (cp < 0x80)        { u8[w++] = (char)cp; }
                    else if (cp < 0x800)  { u8[w++] = (char)(0xC0 | (cp >> 6)); u8[w++] = (char)(0x80 | (cp & 0x3F)); }
                    else if (cp < 0x10000){ u8[w++] = (char)(0xE0 | (cp >> 12)); u8[w++] = (char)(0x80 | ((cp >> 6) & 0x3F)); u8[w++] = (char)(0x80 | (cp & 0x3F)); }
                    else                  { u8[w++] = (char)(0xF0 | (cp >> 18)); u8[w++] = (char)(0x80 | ((cp >> 12) & 0x3F)); u8[w++] = (char)(0x80 | ((cp >> 6) & 0x3F)); u8[w++] = (char)(0x80 | (cp & 0x3F)); }
                    sbuf_append(out, u8, w);
                    p++;
                    continue;
                }
            }
            sbuf_append(out, &ch, 1);
            p++;
        } else {
            const char *run = p;
            while (*p && *p != '"' && *p != '\\') p++;
            sbuf_append(out, run, (size_t)(p - run));
        }
    }
    return (*p == '"') ? p + 1 : p;
}

static const char *parse_json_str_buf(const char *p, char *out, size_t cap) {
    if (!cap) return NULL;
    out[0] = '\0';
    sbuf_t tmp = {0};
    const char *end = parse_json_str_sbuf(p, &tmp);
    if (!end) { sbuf_free(&tmp); return NULL; }
    if (tmp.data && tmp.len > 0) {
        size_t cp = tmp.len < cap - 1 ? tmp.len : cap - 1;
        memcpy(out, tmp.data, cp);
        out[cp] = '\0';
    }
    sbuf_free(&tmp);
    return end;
}

// Read OpenAI message content (plain string OR array of {"type":"text","text":"..."} parts)
static bool read_message_content_sbuf(const char *p, sbuf_t *out) {
    if (!p) return false;
    if (*p == '"') {
        size_t before = out->len;
        if (!parse_json_str_sbuf(p, out)) return false;
        return out->len > before;
    }
    if (*p != '[') return false;
    bool any = false;
    p = skip_ws(p + 1);
    while (*p && *p != ']') {
        const char *end = json_value_end(p);
        if (!end) break;
        if (*p == '{') {
            const char *type = json_member(p, "type");
            if (type && strncmp(type, "\"text\"", 6) == 0) {
                const char *tv = json_member(p, "text");
                if (tv && *tv == '"') {
                    parse_json_str_sbuf(tv, out);
                    any = true;
                }
            }
        }
        p = skip_ws(end);
        if (*p == ']') break;
        if (*p != ',') break;
        p = skip_ws(p + 1);
    }
    return any;
}

// ============================================================================
// DeepSeek-V4.1 Native Prompt & DSML Tool-Calling Formatter (Token-Level Safe)
// Matches GGUF tokenizer.chat_template verbatim while encoding all untrusted text literally!
// ============================================================================

typedef struct {
    uint32_t *toks;
    int       len;
    int       cap;
    bool      overflow;
} braid_tokvec_t;

static bool btv_push_tpl(braid_tokvec_t *tv, const jko_tokenizer_t *tok, const char *tpl) {
    if (!tv || !tok || tv->overflow) return false;
    if (!tpl || !tpl[0]) return true;
    int n = jko_tokenizer_encode_strict(tok, tpl, tv->toks + tv->len, tv->cap - tv->len, true);
    if (n < 0) { tv->overflow = true; return false; }
    tv->len += n;
    return true;
}

static bool btv_push_lit(braid_tokvec_t *tv, const jko_tokenizer_t *tok, const char *txt) {
    if (!tv || !tok || tv->overflow) return false;
    if (!txt || !txt[0]) return true;
    int n = jko_tokenizer_encode_strict(tok, txt, tv->toks + tv->len, tv->cap - tv->len, false);
    if (n < 0) { tv->overflow = true; return false; }
    tv->len += n;
    return true;
}

static bool btv_push_lit_n(braid_tokvec_t *tv, const jko_tokenizer_t *tok, const char *txt, size_t len) {
    if (!tv || !tok || tv->overflow) return false;
    if (!txt || len == 0) return true;
    char *tmp = malloc(len + 1);
    if (!tmp) { tv->overflow = true; return false; }
    memcpy(tmp, txt, len);
    tmp[len] = '\0';
    bool ok = btv_push_lit(tv, tok, tmp);
    free(tmp);
    return ok;
}

static bool append_ds41_tools_block_toks(braid_tokvec_t *tv, const jko_tokenizer_t *tok, const char *tools_arr) {
    const char *te = find_json_balanced(tools_arr, '[', ']');
    if (!te) return true;
    if (!btv_push_tpl(tv, tok,
        "\n\n## Tools\n\n"
        "You have access to a set of tools to help answer the user's question. "
        "You can invoke tools by writing a \"<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>\" block like the following:\n\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"$TOOL_NAME\">\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
        "...\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>\n"
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"$TOOL_NAME2\">\n"
        "...\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>\n"
        "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>\n\n"
        "String parameters should be specified as is and set `string=\"true\"`. "
        "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
        "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
        "Otherwise, output directly after </think> with tool calls or final response.\n\n"
        "### Available Tool Schemas\n\n")) return false;

    const char *p = skip_ws(tools_arr + 1);
    int n_tools = 0;
    while (*p && *p != ']') {
        const char *end = json_value_end(p);
        if (!end) break;
        if (*p == '{') {
            const char *fn = json_member(p, "function");
            const char *schema_s = (fn && *fn == '{') ? fn : p;
            const char *schema_e = json_value_end(schema_s);
            if (schema_s && schema_e) {
                if (n_tools > 0 && !btv_push_lit(tv, tok, "\n")) return false;
                if (!btv_push_lit_n(tv, tok, schema_s, (size_t)(schema_e - schema_s))) return false;
                n_tools++;
            }
        }
        p = skip_ws(end);
        if (*p == ',') p = skip_ws(p + 1);
    }
    return btv_push_lit(tv, tok, "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
}

// Serialize OpenAI assistant.tool_calls[] into DeepSeek-V4.1 native <｜DSML｜ calls> tokens
static bool append_ds41_assistant_tool_calls_toks(braid_tokvec_t *tv, const jko_tokenizer_t *tok, const char *tc_arr) {
    if (!tc_arr || *tc_arr != '[') return true;
    const char *p = skip_ws(tc_arr + 1);
    if (*p == ']') return true;

    if (!btv_push_tpl(tv, tok, "\n\n<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>\n")) return false;
    while (*p && *p != ']') {
        const char *end = json_value_end(p);
        if (!end) break;
        const char *fn = (*p == '{') ? json_member(p, "function") : NULL;
        const char *name_v = fn ? json_member(fn, "name") : NULL;
        const char *args_v = fn ? json_member(fn, "arguments") : NULL;
        if (name_v && *name_v == '"') {
            char fname[256] = {0};
            parse_json_str_buf(name_v, fname, sizeof(fname));
            if (!btv_push_tpl(tv, tok, "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"") ||
                !btv_push_lit(tv, tok, fname) ||
                !btv_push_lit(tv, tok, "\">\n")) return false;

            sbuf_t args_obj = {0};
            const char *obj_p = NULL;
            if (args_v && *args_v == '"') {
                parse_json_str_sbuf(args_v, &args_obj);
                if (args_obj.data) obj_p = skip_ws(args_obj.data);
            } else if (args_v && *args_v == '{') {
                obj_p = args_v;
            }
            if (obj_p && *obj_p == '{') {
                const char *kp = skip_ws(obj_p + 1);
                while (*kp == '"') {
                    sbuf_t kbuf = {0};
                    const char *kend = parse_json_str_sbuf(kp, &kbuf);
                    if (!kend) { sbuf_free(&kbuf); break; }
                    kp = skip_ws(kend);
                    if (*kp != ':') { sbuf_free(&kbuf); break; }
                    kp = skip_ws(kp + 1);
                    const char *vend = json_value_end(kp);
                    if (!vend) { sbuf_free(&kbuf); break; }

                    bool ok = true;
                    if (*kp == '"') {
                        sbuf_t vbuf = {0};
                        parse_json_str_sbuf(kp, &vbuf);
                        ok = btv_push_tpl(tv, tok, "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"") &&
                             (!kbuf.data || btv_push_lit(tv, tok, kbuf.data)) &&
                             btv_push_lit(tv, tok, "\" string=\"true\">") &&
                             (!(vbuf.data && vbuf.len > 0) || btv_push_lit_n(tv, tok, vbuf.data, vbuf.len)) &&
                             btv_push_tpl(tv, tok, "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n");
                        sbuf_free(&vbuf);
                    } else {
                        ok = btv_push_tpl(tv, tok, "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"") &&
                             (!kbuf.data || btv_push_lit(tv, tok, kbuf.data)) &&
                             btv_push_lit(tv, tok, "\" string=\"false\">") &&
                             btv_push_lit_n(tv, tok, kp, (size_t)(vend - kp)) &&
                             btv_push_tpl(tv, tok, "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n");
                    }
                    sbuf_free(&kbuf);
                    if (!ok) { sbuf_free(&args_obj); return false; }
                    kp = skip_ws(vend);
                    if (*kp == ',') kp = skip_ws(kp + 1);
                    else break;
                }
            }
            sbuf_free(&args_obj);
            if (!btv_push_tpl(tv, tok, "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>\n")) return false;
        }
        p = skip_ws(end);
        if (*p == ',') p = skip_ws(p + 1);
    }
    return btv_push_tpl(tv, tok, "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>");
}

typedef struct {
    uint32_t           max_tok;
    bool               stream;
    bool               include_usage;
    bool               want_think;
    bool               has_tools;
    bool               json_mode;
    ds41_sampler_cfg_t samp;
} braid_req_opts_t;

static bool parse_openai_request_tokens(const jko_tokenizer_t *tok, const char *raw_body,
                                        braid_tokvec_t *tv, braid_req_opts_t *opts) {
    const char *body = skip_ws(raw_body);
    if (!tok || !tv || !tv->toks || tv->cap < 32 || *body != '{') return false;
    const char *body_end = json_value_end(body);
    if (!body_end) return false;
    tv->len = 0;
    tv->overflow = false;

    memset(opts, 0, sizeof(*opts));
    opts->max_tok      = 4096;
    opts->samp.temp    = 0.0f;
    opts->samp.top_p   = 1.0f;
    opts->samp.top_k   = 0U;
    opts->samp.min_p   = 0.0f;
    opts->samp.seed    = 0ULL;

    int mt = json_find_int(body, "max_completion_tokens",
                           json_find_int(body, "max_tokens", 4096));
    if (mt < 1) mt = 1;
    if (mt > 32768) mt = 32768;
    opts->max_tok = (uint32_t)mt;

    opts->samp.temp  = json_find_float(body, "temperature", 0.0f);
    opts->samp.top_p = json_find_float(body, "top_p", 1.0f);
    int tk           = json_find_int(body, "top_k", 0);
    if (tk > 0) opts->samp.top_k = (uint32_t)tk;
    opts->samp.min_p = json_find_float(body, "min_p", 0.0f);
    opts->samp.seed  = json_find_u64(body, "seed", 0ULL);

    opts->stream = json_find_bool(body, "stream", false);
    const char *so = json_member(body, "stream_options");
    if (so && *so == '{') {
        opts->include_usage = json_find_bool(so, "include_usage", false);
    }

    opts->want_think = json_find_bool(body, "enable_thinking",
                                      json_find_bool(body, "thinking", false));

    const char *tools_arr = json_member(body, "tools");
    const char *tc_choice = json_member(body, "tool_choice");
    bool tc_none = (tc_choice && strncmp(tc_choice, "\"none\"", 6) == 0);
    if (tools_arr && *tools_arr == '[' && !tc_none) {
        const char *tp = skip_ws(tools_arr + 1);
        if (*tp != ']') opts->has_tools = true;
    }

    const char *rf = json_member(body, "response_format");
    const char *rf_schema = NULL;
    size_t rf_schema_len = 0;
    if (rf && *rf == '{') {
        const char *rft = json_member(rf, "type");
        if (rft && strncmp(rft, "\"json_object\"", 13) == 0) {
            opts->json_mode = true;
        } else if (rft && strncmp(rft, "\"json_schema\"", 13) == 0) {
            const char *js = json_member(rf, "json_schema");
            const char *sc = (js && *js == '{') ? json_member(js, "schema") : NULL;
            const char *se = sc ? json_value_end(sc) : NULL;
            if (sc && se) {
                rf_schema = sc;
                rf_schema_len = (size_t)(se - sc);
                opts->json_mode = true;
            }
        }
    }

    if (!btv_push_tpl(tv, tok, "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>")) return false;

    const char *arr = json_member(body, "messages");
    if (!arr || *arr != '[') {
        const char *pr = json_member(body, "prompt");
        if (!pr || *pr != '"') return false;
        sbuf_t ptxt = {0};
        if (!parse_json_str_sbuf(pr, &ptxt)) { sbuf_free(&ptxt); return false; }
        bool ok = btv_push_tpl(tv, tok, "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>") &&
                  (!(ptxt.data && ptxt.len > 0) || btv_push_lit_n(tv, tok, ptxt.data, ptxt.len)) &&
                  btv_push_tpl(tv, tok, "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>") &&
                  btv_push_tpl(tv, tok, opts->want_think ? "<think>" : "</think>");
        sbuf_free(&ptxt);
        return ok && !tv->overflow && tv->len > 0;
    }

    const char *first_p = skip_ws(arr + 1);
    bool first_is_sys = false;
    if (*first_p == '{') {
        char r0[32] = {0};
        parse_json_str_buf(json_member(first_p, "role"), r0, sizeof(r0));
        first_is_sys = (strcmp(r0, "system") == 0 || strcmp(r0, "developer") == 0);
    }

    bool injected_sys_extras = false;
    if (!first_is_sys && (opts->want_think || opts->has_tools || opts->json_mode)) {
        if (!btv_push_tpl(tv, tok, "<\xEF\xBD\x9C" "System\xEF\xBD\x9C>")) return false;
        if (opts->want_think &&
            !btv_push_lit(tv, tok, "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"))
            return false;
        if (opts->has_tools && !append_ds41_tools_block_toks(tv, tok, tools_arr)) return false;
        if (rf_schema) {
            if (!btv_push_lit(tv, tok, "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n") ||
                !btv_push_lit_n(tv, tok, rf_schema, rf_schema_len)) return false;
        } else if (opts->json_mode) {
            if (!btv_push_lit(tv, tok, "\n\nRespond with ONLY a single valid JSON object (no markdown fences, no extra text).")) return false;
        }
        injected_sys_extras = true;
    }

    const char *p = skip_ws(arr + 1);
    bool has_any = false;
    bool in_user_block = false;
    int  msg_idx = 0;

    while (*p && *p != ']') {
        const char *obj_end = json_value_end(p);
        if (!obj_end) break;
        if (*p == '{') {
            char role[32] = {0};
            parse_json_str_buf(json_member(p, "role"), role, sizeof(role));
            sbuf_t content = {0};
            read_message_content_sbuf(json_member(p, "content"), &content);
            const char *calls = (strcmp(role, "assistant") == 0) ? json_member(p, "tool_calls") : NULL;
            const char *rc_v  = (strcmp(role, "assistant") == 0) ? json_member(p, "reasoning_content") : NULL;

            bool ok = true;
            if (strcmp(role, "system") == 0 || strcmp(role, "developer") == 0) {
                in_user_block = false;
                ok = btv_push_tpl(tv, tok, "<\xEF\xBD\x9C" "System\xEF\xBD\x9C>");
                if (ok && msg_idx == 0 && opts->want_think && !injected_sys_extras) {
                    ok = btv_push_lit(tv, tok, "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
                }
                if (ok && content.data && content.len > 0) ok = btv_push_lit_n(tv, tok, content.data, content.len);
                if (ok && !injected_sys_extras) {
                    if (opts->has_tools) ok = append_ds41_tools_block_toks(tv, tok, tools_arr);
                    if (ok && rf_schema) {
                        ok = btv_push_lit(tv, tok, "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n") &&
                             btv_push_lit_n(tv, tok, rf_schema, rf_schema_len);
                    } else if (ok && opts->json_mode) {
                        ok = btv_push_lit(tv, tok, "\n\nRespond with ONLY a single valid JSON object (no markdown fences, no extra text).");
                    }
                    injected_sys_extras = true;
                }
                has_any = true;
            } else if (strcmp(role, "user") == 0) {
                if (!in_user_block) {
                    ok = btv_push_tpl(tv, tok, "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>");
                    in_user_block = true;
                } else {
                    ok = btv_push_lit(tv, tok, "\n\n");
                }
                if (ok && content.data && content.len > 0) ok = btv_push_lit_n(tv, tok, content.data, content.len);
                has_any = true;
            } else if (strcmp(role, "tool") == 0) {
                if (!in_user_block) {
                    ok = btv_push_tpl(tv, tok, "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>");
                    in_user_block = true;
                } else {
                    ok = btv_push_lit(tv, tok, "\n\n");
                }
                ok = ok && btv_push_lit(tv, tok, "<tool_result>") &&
                     (!(content.data && content.len > 0) || btv_push_lit_n(tv, tok, content.data, content.len)) &&
                     btv_push_lit(tv, tok, "</tool_result>");
                has_any = true;
            } else if (strcmp(role, "assistant") == 0) {
                in_user_block = false;
                ok = btv_push_tpl(tv, tok, "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>");
                if (ok && opts->want_think) {
                    ok = btv_push_tpl(tv, tok, "<think>");
                    if (ok && rc_v && *rc_v == '"') {
                        sbuf_t rcb = {0};
                        parse_json_str_sbuf(rc_v, &rcb);
                        if (rcb.data && rcb.len > 0) ok = btv_push_lit_n(tv, tok, rcb.data, rcb.len);
                        sbuf_free(&rcb);
                    }
                    ok = ok && btv_push_tpl(tv, tok, "</think>");
                } else if (ok) {
                    ok = btv_push_tpl(tv, tok, "</think>");
                }
                if (ok && content.data && content.len > 0) ok = btv_push_lit_n(tv, tok, content.data, content.len);
                if (ok && calls && *calls == '[') ok = append_ds41_assistant_tool_calls_toks(tv, tok, calls);
                ok = ok && btv_push_tpl(tv, tok, "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>");
                has_any = true;
            }
            sbuf_free(&content);
            if (!ok || tv->overflow) return false;
            msg_idx++;
        }
        p = skip_ws(obj_end);
        if (*p == ',') p = skip_ws(p + 1);
    }

    if (!has_any) return false;
    return btv_push_tpl(tv, tok, "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>") &&
           btv_push_tpl(tv, tok, opts->want_think ? "<think>" : "</think>") &&
           !tv->overflow && tv->len > 0;
}

// ============================================================================
// Incremental Streaming & Non-Streaming DSML Tool-Call + Reasoning Parser
// ============================================================================

static _Atomic uint64_t g_braid_req_seq = 1;
static _Atomic uint64_t g_braid_tc_seq  = 1;

static size_t utf8_incomplete_tail(const unsigned char *buf, size_t len) {
    if (len == 0) return 0;
    size_t back = 0;
    while (back < len && back < 3 && (buf[len - 1 - back] & 0xC0u) == 0x80u) back++;
    if (back == len) return 0;
    unsigned char lead = buf[len - 1 - back];
    size_t need = 1;
    if      ((lead & 0xE0u) == 0xC0u) need = 2;
    else if ((lead & 0xF0u) == 0xE0u) need = 3;
    else if ((lead & 0xF8u) == 0xF0u) need = 4;
    else return 0;
    size_t have = back + 1;
    return (have < need) ? have : 0;
}

typedef enum {
    PST_TEXT = 0,
    PST_DSML_IDLE,
    PST_DSML_INVOKE,
    PST_DSML_PARAM,
} parse_state_t;

typedef struct {
    int           fd;
    bool          stream;
    bool          has_tools;
    bool          in_think;
    bool          include_usage;
    bool          aborted;
    bool          emitted_text_nonws;
    char          req_id[48];
    const char   *model;
    long          created;

    parse_state_t st;
    sbuf_t        pend;
    bool          param_is_str;
    int           param_count;
    int           n_tool_calls;
    int           cur_tc_idx;
    char          cur_tc_id[48];
    char          cur_tc_name[256];
    sbuf_t        cur_tc_args;     // for non-streaming accumulation (and streaming batching)
    sbuf_t        arg_delta_buf;   // batched SSE tool_calls arguments fragment

    // Non-streaming accumulators
    sbuf_t        out_content;
    sbuf_t        out_reasoning;
    sbuf_t        out_tc_json;
} sse_ctx_t;

static void sbuf_consume(sbuf_t *b, size_t n) {
    if (n >= b->len) {
        b->len = 0;
        if (b->data) b->data[0] = '\0';
        return;
    }
    memmove(b->data, b->data + n, b->len - n);
    b->len -= n;
    b->data[b->len] = '\0';
}

static bool send_sse_delta_field(sse_ctx_t *c, const char *field, const char *raw, size_t len) {
    if (len == 0 || c->aborted) return !c->aborted;
    if (!c->stream) {
        if (strcmp(field, "reasoning_content") == 0) sbuf_append(&c->out_reasoning, raw, len);
        else sbuf_append(&c->out_content, raw, len);
        return true;
    }
    sbuf_t chunk = {0};
    sbuf_appendf(&chunk,
                 "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                 "\"created\":%ld,\"model\":\"%s\","
                 "\"choices\":[{\"index\":0,\"delta\":{\"%s\":\"",
                 c->req_id, c->created, c->model, field);
    sbuf_append_json_escaped(&chunk, raw, len);
    sbuf_appends(&chunk, "\"},\"finish_reason\":null}]}\n\n");
    bool ok = send_all(c->fd, chunk.data, chunk.len);
    sbuf_free(&chunk);
    if (!ok) c->aborted = true;
    return ok;
}

static bool flush_sse_arg_delta(sse_ctx_t *c) {
    if (c->arg_delta_buf.len == 0 || c->aborted) return !c->aborted;
    if (c->stream) {
        sbuf_t chunk = {0};
        sbuf_appendf(&chunk,
                     "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                     "\"created\":%ld,\"model\":\"%s\","
                     "\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"function\":{\"arguments\":\"",
                     c->req_id, c->created, c->model, c->cur_tc_idx);
        sbuf_append_json_escaped(&chunk, c->arg_delta_buf.data, c->arg_delta_buf.len);
        sbuf_appends(&chunk, "\"}}]},\"finish_reason\":null}]}\n\n");
        bool ok = send_all(c->fd, chunk.data, chunk.len);
        sbuf_free(&chunk);
        if (!ok) { c->aborted = true; return false; }
    }
    c->arg_delta_buf.len = 0;
    if (c->arg_delta_buf.data) c->arg_delta_buf.data[0] = '\0';
    return true;
}

static bool emit_tc_args_raw(sse_ctx_t *c, const char *s, size_t len, bool force_flush) {
    if (len > 0) {
        if (c->stream) sbuf_append(&c->arg_delta_buf, s, len);
        else           sbuf_append(&c->cur_tc_args, s, len);
    }
    if (c->stream && (force_flush || c->arg_delta_buf.len >= 48)) {
        return flush_sse_arg_delta(c);
    }
    return true;
}

static bool emit_tc_args_escaped_str(sse_ctx_t *c, const char *s, size_t len, bool force_flush) {
    if (len > 0) {
        if (c->stream) sbuf_append_json_escaped(&c->arg_delta_buf, s, len);
        else           sbuf_append_json_escaped(&c->cur_tc_args, s, len);
    }
    if (c->stream && (force_flush || c->arg_delta_buf.len >= 48)) {
        return flush_sse_arg_delta(c);
    }
    return true;
}

static bool start_tool_call(sse_ctx_t *c, const char *name) {
    c->cur_tc_idx  = c->n_tool_calls++;
    c->param_count = 0;
    snprintf(c->cur_tc_id, sizeof(c->cur_tc_id), "call_braid_%llu",
             (unsigned long long)atomic_fetch_add(&g_braid_tc_seq, 1));
    snprintf(c->cur_tc_name, sizeof(c->cur_tc_name), "%s", name);
    c->cur_tc_args.len = 0;
    if (c->cur_tc_args.data) c->cur_tc_args.data[0] = '\0';
    c->arg_delta_buf.len = 0;
    if (c->arg_delta_buf.data) c->arg_delta_buf.data[0] = '\0';

    if (c->stream) {
        sbuf_t chunk = {0};
        sbuf_appendf(&chunk,
                     "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                     "\"created\":%ld,\"model\":\"%s\","
                     "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":%d,\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":\"",
                     c->req_id, c->created, c->model, c->cur_tc_idx, c->cur_tc_id);
        sbuf_append_json_escaped(&chunk, c->cur_tc_name, strlen(c->cur_tc_name));
        sbuf_appends(&chunk, "\",\"arguments\":\"{\"}}]},\"finish_reason\":null}]}\n\n");
        bool ok = send_all(c->fd, chunk.data, chunk.len);
        sbuf_free(&chunk);
        if (!ok) { c->aborted = true; return false; }
    } else {
        sbuf_append(&c->cur_tc_args, "{", 1);
    }
    return true;
}

static bool finish_tool_call(sse_ctx_t *c) {
    if (!emit_tc_args_raw(c, "}", 1, true)) return false;
    if (!c->stream) {
        if (c->out_tc_json.len == 0) sbuf_append(&c->out_tc_json, "[", 1);
        else sbuf_append(&c->out_tc_json, ",", 1);
        sbuf_appendf(&c->out_tc_json, "{\"index\":%d,\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":\"",
                     c->cur_tc_idx, c->cur_tc_id);
        sbuf_append_json_escaped(&c->out_tc_json, c->cur_tc_name, strlen(c->cur_tc_name));
        sbuf_appends(&c->out_tc_json, "\",\"arguments\":\"");
        if (c->cur_tc_args.data) {
            sbuf_append_json_escaped(&c->out_tc_json, c->cur_tc_args.data, c->cur_tc_args.len);
        }
        sbuf_appends(&c->out_tc_json, "\"}}");
    }
    return true;
}

// Parse XML-like attribute `attr="value"` inside [tag, tag_end)
static bool extract_xml_attr(const char *tag, const char *tag_end, const char *attr, char *out, size_t cap) {
    size_t alen = strlen(attr);
    const char *p = tag;
    while (p < tag_end) {
        const char *hit = strstr(p, attr);
        if (!hit || hit >= tag_end) return false;
        const char *q = hit + alen;
        if (q < tag_end && *q == '=') {
            q++;
            if (q < tag_end && (*q == '"' || *q == '\'')) {
                char quote = *q++;
                const char *ve = q;
                while (ve < tag_end && *ve != quote) ve++;
                size_t vl = (size_t)(ve - q);
                if (vl >= cap) vl = cap - 1;
                memcpy(out, q, vl);
                out[vl] = '\0';
                return true;
            }
        }
        p = hit + 1;
    }
    return false;
}

static const char *find_tag_close(const char *buf, size_t blen) {
    bool in_q = false;
    char qch = 0;
    for (size_t i = 0; i < blen; i++) {
        char ch = buf[i];
        if (in_q) {
            if (ch == qch) in_q = false;
        } else if (ch == '"' || ch == '\'') {
            in_q = true;
            qch = ch;
        } else if (ch == '>') {
            return buf + i;
        }
    }
    return NULL;
}

static const char *find_substr(const char *hay, size_t hlen, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0 || nlen > hlen) return NULL;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        if (hay[i] == needle[0] && memcmp(hay + i, needle, nlen) == 0) return hay + i;
    }
    return NULL;
}

// Emit a completed non-string JSON parameter value (validating it starts like JSON; quoting if not)
static bool emit_nonstring_param(sse_ctx_t *c, const char *s, size_t len) {
    while (len > 0 && (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')) { s++; len--; }
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' || s[len - 1] == '\r' || s[len - 1] == '\n')) len--;
    if (len == 0) return emit_tc_args_raw(c, "null", 4, false);
    char c0 = s[0];
    bool looks_json = (c0 == '{' || c0 == '[' || c0 == '"' || c0 == '-' || (c0 >= '0' && c0 <= '9') ||
                       (len == 4 && memcmp(s, "true", 4) == 0) ||
                       (len == 5 && memcmp(s, "false", 5) == 0) ||
                       (len == 4 && memcmp(s, "null", 4) == 0));
    if (looks_json) {
        return emit_tc_args_raw(c, s, len, false);
    }
    if (!emit_tc_args_raw(c, "\"", 1, false)) return false;
    if (!emit_tc_args_escaped_str(c, s, len, false)) return false;
    return emit_tc_args_raw(c, "\"", 1, false);
}

static bool has_nonws(const char *s, size_t len) {
    for (size_t i = 0; i < len; i++) {
        if (s[i] != ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n') return true;
    }
    return false;
}

static bool parser_step(sse_ctx_t *c, bool eof) {
    static const char DSML_PFX[]   = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C";
    static const char DSML_END_P[] = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>";
    static const char DSML_END_I[] = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>";
    static const char DSML_END_C[] = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
    static const char ALT_END_P[]  = "</dsml:parameter>";
    static const char ALT_END_I[]  = "</dsml:invoke>";
    static const char ALT_END_C[]  = "</dsml:function_calls>";

    for (;;) {
        if (c->aborted) return false;
        const char *buf = c->pend.data ? c->pend.data : "";
        size_t blen = c->pend.len;

        if (c->st == PST_TEXT) {
            // Handle </think> transition first when reasoning mode is active
            if (c->in_think) {
                const char *te = find_substr(buf, blen, "</think>");
                if (te) {
                    size_t pre = (size_t)(te - buf);
                    if (pre > 0) send_sse_delta_field(c, "reasoning_content", buf, pre);
                    sbuf_consume(&c->pend, pre + 8);
                    c->in_think = false;
                    continue;
                }
                size_t hold = eof ? 0 : 8;
                if (blen > hold) {
                    size_t emit = blen - hold;
                    if (!eof) emit -= utf8_incomplete_tail((const unsigned char *)buf, emit);
                    if (emit > 0) {
                        send_sse_delta_field(c, "reasoning_content", buf, emit);
                        sbuf_consume(&c->pend, emit);
                    }
                }
                return !c->aborted;
            }

            if (c->has_tools) {
                const char *h1 = find_substr(buf, blen, DSML_PFX);
                const char *h2 = find_substr(buf, blen, "<dsml:");
                const char *h3 = find_substr(buf, blen, "<tool_call>");
                const char *hit = NULL;
                if (h1 && (!hit || h1 < hit)) hit = h1;
                if (h2 && (!hit || h2 < hit)) hit = h2;
                if (h3 && (!hit || h3 < hit)) hit = h3;
                if (hit) {
                    size_t pre = (size_t)(hit - buf);
                    if (pre > 0 && (c->emitted_text_nonws || has_nonws(buf, pre))) {
                        c->emitted_text_nonws = true;
                        send_sse_delta_field(c, "content", buf, pre);
                    }
                    sbuf_consume(&c->pend, pre);
                    c->st = PST_DSML_IDLE;
                    continue;
                }
            }

            size_t hold = eof ? 0 : (c->has_tools ? 20 : 4);
            if (blen > hold) {
                size_t emit = blen - hold;
                if (!eof) emit -= utf8_incomplete_tail((const unsigned char *)buf, emit);
                if (emit > 0) {
                    if (c->has_tools && !c->emitted_text_nonws && !has_nonws(buf, emit)) {
                        if (eof && c->n_tool_calls == 0) {
                            send_sse_delta_field(c, "content", buf, emit);
                        }
                        if (eof) sbuf_consume(&c->pend, emit);
                        return !c->aborted;
                    }
                    c->emitted_text_nonws = true;
                    send_sse_delta_field(c, "content", buf, emit);
                    sbuf_consume(&c->pend, emit);
                }
            }
            return !c->aborted;
        }

        if (c->st == PST_DSML_IDLE) {
            // Skip leading whitespace
            size_t ws = 0;
            while (ws < blen && (buf[ws] == ' ' || buf[ws] == '\t' || buf[ws] == '\r' || buf[ws] == '\n')) ws++;
            if (ws > 0) { sbuf_consume(&c->pend, ws); continue; }
            if (blen == 0) return true;

            // Consume <｜DSML｜ calls> / <dsml:function_calls> wrapper
            if (blen >= strlen(DSML_END_C) && memcmp(buf, DSML_END_C, strlen(DSML_END_C)) == 0) {
                sbuf_consume(&c->pend, strlen(DSML_END_C));
                c->st = PST_TEXT;
                continue;
            }
            if (blen >= strlen(ALT_END_C) && memcmp(buf, ALT_END_C, strlen(ALT_END_C)) == 0) {
                sbuf_consume(&c->pend, strlen(ALT_END_C));
                c->st = PST_TEXT;
                continue;
            }

            // Fallback: <tool_call>{"name":...,"arguments":...}</tool_call>
            if (blen >= 11 && memcmp(buf, "<tool_call>", 11) == 0) {
                const char *tc_end = find_substr(buf + 11, blen - 11, "</tool_call>");
                if (!tc_end && !eof) return true;
                const char *lim = tc_end ? tc_end : (buf + blen);
                const char *obj = memchr(buf + 11, '{', (size_t)(lim - (buf + 11)));
                if (obj) {
                    char fname[256] = {0};
                    parse_json_str_buf(json_member(obj, "name"), fname, sizeof(fname));
                    const char *ap = json_member(obj, "arguments");
                    const char *ae = ap ? json_value_end(ap) : NULL;
                    if (fname[0]) {
                        start_tool_call(c, fname);
                        if (ap && ae && *ap == '{' && (size_t)(ae - ap) >= 2) {
                            // Strip outer '{' and '}' since start_tool_call/finish_tool_call emit them
                            emit_tc_args_raw(c, ap + 1, (size_t)(ae - ap - 2), true);
                        } else if (ap && *ap == '"') {
                            sbuf_t tmp = {0};
                            parse_json_str_sbuf(ap, &tmp);
                            const char *tp = tmp.data ? skip_ws(tmp.data) : "";
                            size_t tlen = strlen(tp);
                            while (tlen > 0 && (tp[tlen - 1] == ' ' || tp[tlen - 1] == '\n' || tp[tlen - 1] == '\r')) tlen--;
                            if (tlen >= 2 && tp[0] == '{' && tp[tlen - 1] == '}') {
                                emit_tc_args_raw(c, tp + 1, tlen - 2, true);
                            }
                            sbuf_free(&tmp);
                        }
                        finish_tool_call(c);
                    }
                }
                sbuf_consume(&c->pend, tc_end ? (size_t)((tc_end + 12) - buf) : blen);
                c->st = PST_TEXT;
                continue;
            }

            // Look for closing '>' of current tag
            const char *gt = find_tag_close(buf, blen);
            if (!gt) {
                if (eof) { sbuf_consume(&c->pend, blen); c->st = PST_TEXT; }
                return true;
            }
            size_t tag_len = (size_t)(gt - buf) + 1;
            if (find_substr(buf, tag_len, "invoke") != NULL && buf[1] != '/') {
                char fname[256] = {0};
                if (extract_xml_attr(buf, gt, "name", fname, sizeof(fname)) && fname[0]) {
                    start_tool_call(c, fname);
                    sbuf_consume(&c->pend, tag_len);
                    c->st = PST_DSML_INVOKE;
                    continue;
                }
            }
            // Opening <｜DSML｜ calls> or unknown wrapper tag: consume and keep scanning
            sbuf_consume(&c->pend, tag_len);
            if (buf[0] != '<') c->st = PST_TEXT;
            continue;
        }

        if (c->st == PST_DSML_INVOKE) {
            size_t ws = 0;
            while (ws < blen && (buf[ws] == ' ' || buf[ws] == '\t' || buf[ws] == '\r' || buf[ws] == '\n')) ws++;
            if (ws > 0) { sbuf_consume(&c->pend, ws); continue; }
            if (blen == 0) {
                if (eof) { finish_tool_call(c); c->st = PST_TEXT; }
                return true;
            }

            const char *gt = find_tag_close(buf, blen);
            if (!gt) {
                if (eof) { finish_tool_call(c); sbuf_consume(&c->pend, blen); c->st = PST_TEXT; }
                return true;
            }
            size_t tag_len = (size_t)(gt - buf) + 1;
            if ((blen >= strlen(DSML_END_I) && memcmp(buf, DSML_END_I, strlen(DSML_END_I)) == 0) ||
                (blen >= strlen(ALT_END_I) && memcmp(buf, ALT_END_I, strlen(ALT_END_I)) == 0) ||
                (buf[0] == '<' && buf[1] == '/' && find_substr(buf, tag_len, "invoke") != NULL)) {
                finish_tool_call(c);
                sbuf_consume(&c->pend, tag_len);
                c->st = PST_DSML_IDLE;
                continue;
            }
            if (find_substr(buf, tag_len, "parameter") != NULL && buf[1] != '/') {
                char pname[256] = {0}, sflag[16] = {0};
                if (extract_xml_attr(buf, gt, "name", pname, sizeof(pname)) && pname[0]) {
                    bool is_str = true;
                    if (extract_xml_attr(buf, gt, "string", sflag, sizeof(sflag)) && strcmp(sflag, "false") == 0) {
                        is_str = false;
                    }
                    c->param_is_str = is_str;
                    if (c->param_count > 0) emit_tc_args_raw(c, ",\"", 2, false);
                    else                    emit_tc_args_raw(c, "\"", 1, false);
                    emit_tc_args_escaped_str(c, pname, strlen(pname), false);
                    emit_tc_args_raw(c, is_str ? "\":\"" : "\":", is_str ? 3 : 2, false);
                    c->param_count++;
                    sbuf_consume(&c->pend, tag_len);
                    c->st = PST_DSML_PARAM;
                    continue;
                }
            }
            // Unexpected tag inside invoke (e.g., stray </calls>): close invoke cleanly
            finish_tool_call(c);
            c->st = PST_DSML_IDLE;
            continue;
        }

        if (c->st == PST_DSML_PARAM) {
            const char *ep1 = find_substr(buf, blen, DSML_END_P);
            const char *ep2 = find_substr(buf, blen, ALT_END_P);
            const char *ep  = NULL;
            size_t ep_len   = 0;
            if (ep1 && (!ep || ep1 < ep)) { ep = ep1; ep_len = strlen(DSML_END_P); }
            if (ep2 && (!ep || ep2 < ep)) { ep = ep2; ep_len = strlen(ALT_END_P); }

            if (ep) {
                size_t vlen = (size_t)(ep - buf);
                if (c->param_is_str) {
                    emit_tc_args_escaped_str(c, buf, vlen, false);
                    emit_tc_args_raw(c, "\"", 1, true);
                } else {
                    emit_nonstring_param(c, buf, vlen);
                    flush_sse_arg_delta(c);
                }
                sbuf_consume(&c->pend, vlen + ep_len);
                c->st = PST_DSML_INVOKE;
                continue;
            }
            if (eof) {
                if (c->param_is_str) {
                    emit_tc_args_escaped_str(c, buf, blen, false);
                    emit_tc_args_raw(c, "\"", 1, true);
                } else {
                    emit_nonstring_param(c, buf, blen);
                }
                sbuf_consume(&c->pend, blen);
                finish_tool_call(c);
                c->st = PST_TEXT;
                return !c->aborted;
            }
            // Stream string parameter contents live while holding back closing-tag prefix + incomplete UTF-8!
            if (c->param_is_str && blen > 24) {
                size_t emit = blen - 24;
                emit -= utf8_incomplete_tail((const unsigned char *)buf, emit);
                if (emit > 0) {
                    emit_tc_args_escaped_str(c, buf, emit, false);
                    sbuf_consume(&c->pend, emit);
                }
            }
            return !c->aborted;
        }
    }
}

static bool serve_stream_cb(const char *piece, size_t len, void *vctx) {
    sse_ctx_t *c = (sse_ctx_t *)vctx;
    if (g_braid_stop || c->aborted) return false;
    if (!sbuf_append(&c->pend, piece, len)) { c->aborted = true; return false; }
    return parser_step(c, false);
}

static void sse_ctx_free(sse_ctx_t *c) {
    sbuf_free(&c->pend);
    sbuf_free(&c->cur_tc_args);
    sbuf_free(&c->arg_delta_buf);
    sbuf_free(&c->out_content);
    sbuf_free(&c->out_reasoning);
    sbuf_free(&c->out_tc_json);
}

static void send_http_response(int fd, bool auth_enabled, int code, const char *status, const char *ctype, const char *body, size_t blen) {
    char hdr[512];
    const char *cors = auth_enabled ? "" :
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %d %s\r\n"
                        "Content-Type: %s\r\n"
                        "%s"
                        "Content-Length: %zu\r\n"
                        "Connection: close\r\n\r\n",
                        code, status, ctype, cors, blen);
    send_all(fd, hdr, (size_t)hlen);
    if (body && blen > 0) send_all(fd, body, blen);
}

static void send_http_json(int fd, bool auth_enabled, int code, const char *status, const char *json_body) {
    send_http_response(fd, auth_enabled, code, status, "application/json", json_body, strlen(json_body));
}

static void append_braid_telemetry_jsonl(const char *path, const char *model, bool has_draft,
                                         bool stream, const ds41_stats_t *st,
                                         int n_tc, const char *finish_reason) {
    if (!path || !path[0]) return;
    FILE *f = fopen(path, "a");
    if (!f) return;
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    double spec_al = (st->draft_steps > 0) ? ((double)st->draft_accepted / (double)st->draft_steps) : 0.0;
    uint64_t exp_tot = st->expert_hits + st->expert_misses;
    double exp_pct = (exp_tot > 0) ? (100.0 * (double)st->expert_hits / (double)exp_tot) : 100.0;
    double watts = jko_sys_read_watts();
    double rss   = jko_sys_read_rss_mib();
    fprintf(f,
            "{\"ts\":%lld,\"engine\":\"jaikooo-braid\",\"model\":\"%s\",\"dspark\":%s,\"stream\":%s,"
            "\"prompt_tokens\":%u,\"generated_tokens\":%u,\"context_pos\":%u,\"prefix_cached_toks\":%u,"
            "\"prefill_ms\":%.2f,\"ttft_ms\":%.2f,\"decode_ms\":%.2f,\"prefill_tps\":%.1f,\"decode_tps\":%.2f,"
            "\"spec_al\":%.2f,\"spec_steps\":%llu,\"draft_ms\":%.2f,\"tree_steps\":%llu,\"tree_b_wins\":%llu,"
            "\"expert_hits\":%llu,\"expert_misses\":%llu,\"expert_hit_pct\":%.2f,\"engram_reads\":%llu,"
            "\"nvme_wait_ms\":%.2f,\"resident_pct\":%.1f,\"tool_calls\":%d,\"finish_reason\":\"%s\","
            "\"vram_gib\":%.2f,\"rss_mib\":%.1f,\"watts\":%.1f}\n",
            (long long)ts.tv_sec, model, has_draft ? "true" : "false", stream ? "true" : "false",
            st->prompt_tokens, st->gen_tokens, st->context_pos, st->prefix_cached_toks,
            st->prefill_ms, st->ttft_ms, st->decode_ms, st->prefill_tps, st->decode_tps,
            spec_al, (unsigned long long)st->draft_steps, st->draft_ms,
            (unsigned long long)st->tree_steps, (unsigned long long)st->tree_b_wins,
            (unsigned long long)st->expert_hits, (unsigned long long)st->expert_misses, exp_pct,
            (unsigned long long)st->engram_reads, st->nvme_wait_ms, st->resident_pct,
            n_tc, finish_reason, st->vram_gib, rss, watts > 0.0 ? watts : 0.0);
    fclose(f);
}

typedef struct {
    bool            active;
    int             cfd;
    char            path[256];
    sse_ctx_t       sctx;
    ds41_session_t *sess;
} serve_slot_t;

static void finish_serve_slot(serve_slot_t *sl, ds41_engine_t *eng, const char *mname,
                              uint32_t slot_id, const char *telemetry_log_path, bool auth_enabled) {
    if (!sl || !sl->active) return;
    if (!sl->sctx.aborted) {
        parser_step(&sl->sctx, true);
        flush_sse_arg_delta(&sl->sctx);
    }
    ds41_stats_t st = ds41_session_stats(sl->sess);
    uint32_t cached = st.prefix_cached_toks;
    if (cached > st.prompt_tokens) cached = st.prompt_tokens;
    bool hit_len = st.hit_max_tokens || st.context_exhausted;
    const char *reason = (sl->sctx.n_tool_calls > 0 && !hit_len) ? "tool_calls"
                       : (hit_len ? "length" : "stop");
    double spec_al = (st.draft_steps > 0) ? ((double)st.draft_accepted / (double)st.draft_steps) : 0.0;
    uint64_t exp_tot = st.expert_hits + st.expert_misses;
    double exp_pct = (exp_tot > 0) ? (100.0 * (double)st.expert_hits / (double)exp_tot) : 100.0;

    if (sl->sctx.stream) {
        if (!sl->sctx.aborted) {
            sbuf_t fin = {0};
            sbuf_appendf(&fin,
                         "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                         "\"created\":%ld,\"model\":\"%s\","
                         "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}\n\n",
                         sl->sctx.req_id, sl->sctx.created, mname, reason);
            if (sl->sctx.include_usage) {
                sbuf_appendf(&fin,
                             "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                             "\"created\":%ld,\"model\":\"%s\",\"choices\":[],"
                             "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
                             "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n",
                             sl->sctx.req_id, sl->sctx.created, mname,
                             st.prompt_tokens, st.gen_tokens, st.prompt_tokens + st.gen_tokens, cached);
            }
            sbuf_appends(&fin, "data: [DONE]\n\n");
            send_all(sl->cfd, fin.data, fin.len);
            sbuf_free(&fin);
        }
    } else if (!sl->sctx.aborted) {
        sbuf_t resp = {0};
        sbuf_appendf(&resp,
                     "{\"id\":\"%s\",\"object\":\"chat.completion\","
                     "\"created\":%ld,\"model\":\"%s\","
                     "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",",
                     sl->sctx.req_id, sl->sctx.created, mname);
        if (sl->sctx.out_reasoning.len > 0) {
            sbuf_appends(&resp, "\"reasoning_content\":\"");
            sbuf_append_json_escaped(&resp, sl->sctx.out_reasoning.data, sl->sctx.out_reasoning.len);
            sbuf_appends(&resp, "\",");
        }
        if (sl->sctx.n_tool_calls > 0 && sl->sctx.out_content.len == 0) {
            sbuf_appends(&resp, "\"content\":null");
        } else {
            sbuf_appends(&resp, "\"content\":\"");
            if (sl->sctx.out_content.data && sl->sctx.out_content.len > 0) {
                sbuf_append_json_escaped(&resp, sl->sctx.out_content.data, sl->sctx.out_content.len);
            }
            sbuf_appends(&resp, "\"");
        }
        if (sl->sctx.n_tool_calls > 0 && sl->sctx.out_tc_json.len > 0) {
            sbuf_appends(&resp, ",\"tool_calls\":");
            sbuf_append(&resp, sl->sctx.out_tc_json.data, sl->sctx.out_tc_json.len);
            sbuf_append(&resp, "]", 1);
        }
        sbuf_appendf(&resp,
                     "},\"finish_reason\":\"%s\"}],"
                     "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
                     "\"prompt_tokens_details\":{\"cached_tokens\":%u}},"
                     "\"timings\":{\"prefill_ms\":%.1f,\"ttft_ms\":%.1f,\"prefill_tps\":%.1f,\"decode_tps\":%.2f},"
                     "\"braid_stats\":{\"context_pos\":%u,\"prefix_cached_toks\":%u,\"spec_al\":%.2f,"
                     "\"expert_hit_pct\":%.1f,\"nvme_wait_ms\":%.1f,\"resident_pct\":%.1f}}",
                     reason,
                     st.prompt_tokens, st.gen_tokens, st.prompt_tokens + st.gen_tokens, cached,
                     st.prefill_ms, st.ttft_ms, st.prefill_tps, st.decode_tps,
                     st.context_pos, cached, spec_al, exp_pct, st.nvme_wait_ms, st.resident_pct);
        send_http_json(sl->cfd, auth_enabled, 200, "OK", resp.data);
        sbuf_free(&resp);
    }

    append_braid_telemetry_jsonl(telemetry_log_path, mname, ds41_has_draft(eng),
                                 sl->sctx.stream, &st, sl->sctx.n_tool_calls, reason);
    fprintf(stderr,
            "  [serve slot=%u] POST %s | stream=%d | %u(%u cached)->%u tok | pf=%.1f tok/s | dec=%.2f tok/s | al=%.2f | exp=%.1f%% | tc=%d | %s\n",
            slot_id, sl->path, (int)sl->sctx.stream, st.prompt_tokens, cached, st.gen_tokens,
            st.prefill_tps, st.decode_tps, spec_al, exp_pct, sl->sctx.n_tool_calls, reason);

    sse_ctx_free(&sl->sctx);
    ds41_session_free(sl->sess);
    sl->sess = NULL;
    close(sl->cfd);
    sl->cfd = -1;
    sl->active = false;
}

int braid_cmd_serve_ex(ds41_engine_t *eng, const char *bind_host, int port, uint32_t max_sessions,
                       const char *telemetry_log_path, const char *auth_token_file) {
    if (max_sessions < 1U) max_sessions = 1U;
    if (max_sessions > DS41_MAX_SLOTS) max_sessions = DS41_MAX_SLOTS;

    jko_auth_t auth;
    if (jko_auth_load_file(&auth, auth_token_file) != 0) return 1;

    g_braid_stop = 0;
    signal(SIGINT,  braid_sig_handler);
    signal(SIGTERM, braid_sig_handler);
    signal(SIGPIPE, SIG_IGN);

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket"); jko_auth_clear(&auth); return 1; }
    int one = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)port);
    if (inet_pton(AF_INET, bind_host, &addr.sin_addr) != 1) addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        fprintf(stderr, "[jaikooo-braid/serve] bind(%s:%d) failed: %s\n", bind_host, port, strerror(errno));
        close(sfd);
        jko_auth_clear(&auth);
        return 1;
    }
    if (listen(sfd, 32) != 0) { perror("listen"); close(sfd); jko_auth_clear(&auth); return 1; }

    const char *mname = ds41_model_name(eng);
    printf("========================================================================\n");
    printf("  jaikooo-braid HTTP/SSE Server — http://%s:%d (Ninmu Labs)\n", bind_host, port);
    printf("  Model    : %s (DSpark=%s | Ctx=%u | Slots=1..%u | Tools=DSML | Auth=%s)\n",
           mname, ds41_has_draft(eng) ? "active" : "off", ds41_max_ctx(eng), max_sessions,
           auth.enabled ? "bearer" : "off");
    printf("  Endpoints: GET /health | GET /v1/models | POST /v1/chat/completions | POST /v1/sessions/reset\n");
    if (telemetry_log_path && telemetry_log_path[0]) {
        printf("  Telemetry: %s\n", telemetry_log_path);
    }
    printf("========================================================================\n");
    fflush(stdout);

    size_t rbuf_cap = 4 * 1024 * 1024;
    char *rbuf = malloc(rbuf_cap);
    if (!rbuf) { close(sfd); jko_auth_clear(&auth); return 1; }
    serve_slot_t slots[DS41_MAX_SLOTS];
    memset(slots, 0, sizeof(slots));
    for (uint32_t i = 0; i < DS41_MAX_SLOTS; i++) slots[i].cfd = -1;
    uint32_t rr_cursor = 0U;
    uint64_t requests_total = 0;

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
            struct timeval rtv = { .tv_sec = 10, .tv_usec = 0 };
            setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));

            // Read HTTP headers + Content-Length body (dynamically grows up to 16 MiB)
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
                        size_t need = (size_t)((hdr_end + 4) - rbuf) + content_len + 1;
                        if (need > rbuf_cap && need <= 16U * 1024U * 1024U) {
                            size_t hdr_off = (size_t)(hdr_end - rbuf);
                            char *nb = realloc(rbuf, need);
                            if (nb) { rbuf = nb; rbuf_cap = need; hdr_end = rbuf + hdr_off; }
                        }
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

            if (auth.enabled && !jko_auth_is_exempt_route(method, path)) {
                if (!jko_auth_check_request(&auth, rbuf, total)) {
                    jko_auth_send_401(cfd);
                    close(cfd);
                    continue;
                }
            }

            if (strcmp(method, "OPTIONS") == 0) {
                send_http_response(cfd, auth.enabled, 204, "No Content", "text/plain", "", 0);
                close(cfd);
            } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
                ds41_stats_t s = ds41_last_stats(eng);
                char j[1024];
                snprintf(j, sizeof(j),
                         "{\"status\":\"ok\",\"engine\":\"jaikooo-braid\",\"model\":\"%s\","
                         "\"dspark\":%s,\"max_ctx\":%u,\"resident_pct\":%.1f,\"decode_tps\":%.2f,\"prefill_tps\":%.1f,"
                         "\"active_slots\":%u,\"max_slots\":%u,\"memory_gib\":%.1f}",
                         mname, ds41_has_draft(eng) ? "true" : "false", ds41_max_ctx(eng),
                         s.resident_pct, s.decode_tps, s.prefill_tps, n_active, max_sessions, s.vram_gib);
                send_http_json(cfd, auth.enabled, 200, "OK", j);
                close(cfd);
            } else if (strcmp(method, "GET") == 0 && strcmp(path, "/metrics") == 0) {
                ds41_stats_t s = ds41_last_stats(eng);
                double watts = jko_sys_read_watts();
                double rss   = jko_sys_read_rss_mib();
                double al    = (s.draft_steps > 0) ? ((double)s.draft_accepted / (double)s.draft_steps) : 0.0;
                char mb[1536];
                int n = snprintf(mb, sizeof(mb),
                                 "# TYPE jaikooo_braid_decode_tps gauge\njaikooo_braid_decode_tps %.2f\n"
                                 "# TYPE jaikooo_braid_prefill_ms gauge\njaikooo_braid_prefill_ms %.2f\n"
                                 "# TYPE jaikooo_braid_spec_al gauge\njaikooo_braid_spec_al %.2f\n"
                                 "# TYPE jaikooo_braid_resident_pct gauge\njaikooo_braid_resident_pct %.1f\n"
                                 "# TYPE jaikooo_braid_rss_mib gauge\njaikooo_braid_rss_mib %.1f\n"
                                 "# TYPE jaikooo_braid_watts gauge\njaikooo_braid_watts %.1f\n"
                                 "# TYPE jaikooo_braid_requests_total counter\njaikooo_braid_requests_total %llu\n",
                                 s.decode_tps, s.prefill_ms, al, s.resident_pct, rss,
                                 watts > 0.0 ? watts : 0.0, (unsigned long long)requests_total);
                send_http_response(cfd, auth.enabled, 200, "OK", "text/plain; version=0.0.4; charset=utf-8", mb, (size_t)n);
                close(cfd);
            } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/sessions/reset") == 0) {
                if (n_active == 0U) {
                    ds41_reset_all_slots(eng);
                    send_http_json(cfd, auth.enabled, 200, "OK", "{\"status\":\"reset\"}");
                } else {
                    send_http_json(cfd, auth.enabled, 409, "Conflict", "{\"error\":\"cannot reset while generation slots are active\"}");
                }
                close(cfd);
            } else if (strcmp(method, "GET") == 0 && (strcmp(path, "/v1/models") == 0 || strcmp(path, "/models") == 0)) {
                char j[1024];
                snprintf(j, sizeof(j),
                         "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"ninmu-labs\"}]}",
                         mname);
                send_http_json(cfd, auth.enabled, 200, "OK", j);
                close(cfd);
            } else if (strcmp(method, "POST") == 0 &&
                       (strncmp(path, "/v1/chat/completions", 20) == 0 || strncmp(path, "/v1/completions", 15) == 0)) {
                int free_slot = -1;
                for (uint32_t i = 0; i < max_sessions; i++) {
                    if (!slots[i].active) { free_slot = (int)i; break; }
                }
                if (free_slot < 0) {
                    send_http_json(cfd, auth.enabled, 503, "Service Unavailable",
                                   "{\"error\":\"all concurrent generation slots busy\"}");
                    close(cfd);
                    continue;
                }
                const char *body = hdr_end ? hdr_end + 4 : "";
                uint32_t mctx = ds41_max_ctx(eng);
                int tok_cap = (mctx > 16U) ? (int)(mctx - 16U) : 4096;
                braid_tokvec_t ptv = { .toks = malloc((size_t)tok_cap * sizeof(uint32_t)), .len = 0, .cap = tok_cap };
                braid_req_opts_t opts;
                if (!ptv.toks || !parse_openai_request_tokens(ds41_tokenizer(eng), body, &ptv, &opts)) {
                    free(ptv.toks);
                    send_http_json(cfd, auth.enabled, 400, "Bad Request", "{\"error\":\"missing messages or prompt\"}");
                    close(cfd);
                    continue;
                }
                if (ds41_switch_slot(eng, (uint32_t)free_slot) != 0) {
                    free(ptv.toks);
                    send_http_json(cfd, auth.enabled, 503, "Service Unavailable",
                                   "{\"error\":\"insufficient GPU/UMA memory to allocate concurrent KV slot\"}");
                    close(cfd);
                    continue;
                }
                ds41_session_t *sess = ds41_session_create_tokens(eng, (uint32_t)free_slot, ptv.toks, ptv.len,
                                                                  opts.max_tok, &opts.samp);
                free(ptv.toks);
                if (!sess) {
                    send_http_json(cfd, auth.enabled, 500, "Internal Server Error", "{\"error\":\"session allocation failed\"}");
                    close(cfd);
                    continue;
                }
                requests_total++;
                serve_slot_t *sl = &slots[free_slot];
                sl->active = true;
                sl->cfd    = cfd;
                snprintf(sl->path, sizeof(sl->path), "%s", path);
                sl->sess   = sess;
                memset(&sl->sctx, 0, sizeof(sl->sctx));
                sl->sctx.fd            = cfd;
                sl->sctx.stream        = opts.stream;
                sl->sctx.has_tools     = opts.has_tools;
                sl->sctx.in_think      = opts.want_think;
                sl->sctx.include_usage = opts.include_usage;
                sl->sctx.model         = mname;
                sl->sctx.created       = (long)time(NULL);
                snprintf(sl->sctx.req_id, sizeof(sl->sctx.req_id), "chatcmpl-braid-%llu",
                         (unsigned long long)atomic_fetch_add(&g_braid_req_seq, 1));
                if (opts.stream) {
                    char shdr[256];
                    int shn = snprintf(shdr, sizeof(shdr),
                                       "HTTP/1.1 200 OK\r\n"
                                       "Content-Type: text/event-stream\r\n"
                                       "Cache-Control: no-cache\r\n"
                                       "%s"
                                       "Connection: close\r\n\r\n",
                                       jko_cors_origin_hdr(auth.enabled));
                    if (shn > 0) send_all(cfd, shdr, (size_t)shn);
                }
                n_active++;
            } else {
                send_http_json(cfd, auth.enabled, 404, "Not Found", "{\"error\":\"not found\"}");
                close(cfd);
            }
        }

        ds41_relieve_memory(eng); // no step is in flight here, idle or not
        if (n_active == 0U) continue;

        // Round-robin step ONE active slot per outer loop so /health & new arrivals stay instant!
        uint32_t chosen = UINT32_MAX;
        for (uint32_t k = 0; k < max_sessions; k++) {
            uint32_t idx = (rr_cursor + k) % max_sessions;
            if (slots[idx].active) { chosen = idx; break; }
        }
        if (chosen == UINT32_MAX) continue;
        rr_cursor = (chosen + 1U) % max_sessions;

        serve_slot_t *sl = &slots[chosen];
        uint32_t quantum = (n_active == 1U) ? 24U : 12U;
        ds41_session_step(eng, sl->sess, quantum, serve_stream_cb, &sl->sctx);
        // Flush any pending tool_calls argument deltas at quantum boundaries so clients never idle-timeout!
        if (sl->sctx.stream && !sl->sctx.aborted) flush_sse_arg_delta(&sl->sctx);
        if (ds41_session_done(sl->sess) || sl->sctx.aborted) {
            finish_serve_slot(sl, eng, mname, chosen, telemetry_log_path, auth.enabled);
        }
    }

    for (uint32_t i = 0; i < max_sessions; i++) {
        if (slots[i].active) {
            sse_ctx_free(&slots[i].sctx);
            ds41_session_free(slots[i].sess);
            close(slots[i].cfd);
            slots[i].active = false;
        }
    }
    free(rbuf);
    close(sfd);
    jko_auth_clear(&auth);
    return 0;
}

int braid_cmd_serve(ds41_engine_t *eng, const char *bind_host, int port, uint32_t max_sessions,
                    const char *telemetry_log_path) {
    return braid_cmd_serve_ex(eng, bind_host, port, max_sessions, telemetry_log_path, NULL);
}
