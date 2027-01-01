#include "jaikooo.h"
#include "jko_auth.h"

#include <arpa/inet.h>
#include <errno.h>
#include <limits.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static _Atomic sig_atomic_t g_stop_server = 0;
static _Atomic int g_bound_port = 0;

static void handle_sigint(int sig) {
    (void)sig;
    atomic_store_explicit(&g_stop_server, 1, memory_order_relaxed);
}

int jko_serve_http_bound_port(void) {
    return atomic_load(&g_bound_port);
}

void jko_serve_http_stop(void) {
    atomic_store(&g_stop_server, 1);
}

typedef struct {
    jko_engine_t    *eng;
    jko_sysinfo_t    sys;
    const char      *web_html;
    size_t           web_html_len;
    const char      *telemetry_log_path;
    jko_auth_t       auth;
    bool             stateless;
    pthread_mutex_t  log_mu;
    pthread_mutex_t  active_mu;
    pthread_cond_t   active_cv;
    uint32_t         active_clients;
    _Atomic uint64_t requests_total;
} srv_ctx_t;

static void srv_client_done(srv_ctx_t *ctx) {
    pthread_mutex_lock(&ctx->active_mu);
    if (ctx->active_clients > 0) ctx->active_clients--;
    if (ctx->active_clients == 0) pthread_cond_broadcast(&ctx->active_cv);
    pthread_mutex_unlock(&ctx->active_mu);
}

// Read active Omarchy desktop palette (~/.local/state/omarchy/current/theme/colors.toml) into JSON.
// Optional at compile time via -DJKO_OMARCHY=0 (0 bytes overhead on non-Omarchy Linux builds).
static int read_omarchy_theme_json(char *out, size_t out_sz) {
#if !defined(JKO_OMARCHY) || JKO_OMARCHY
    char bg[32] = "#0b0f17", fg[32] = "#e6edf3", acc[32] = "#38bdf8", sel[32] = "#1e293b";
    bool found = false;
    const char *home = getenv("HOME");
    if (home && home[0]) {
        char path[512];
        snprintf(path, sizeof(path), "%s/.local/state/omarchy/current/theme/colors.toml", home);
        FILE *f = fopen(path, "r");
        if (f) {
            found = true;
            char line[256];
            while (fgets(line, sizeof(line), f)) {
                char *eq = strchr(line, '=');
                if (!eq) continue;
                *eq = '\0';
                char *k = line;
                while (*k == ' ' || *k == '\t') k++;
                char *ke = eq - 1;
                while (ke > k && (*ke == ' ' || *ke == '\t')) *ke-- = '\0';
                char *hash = strchr(eq + 1, '#');
                if (!hash) continue;
                char hex[16] = {0};
                size_t hi = 0;
                hex[hi++] = '#';
                for (int i = 1; i <= 6 && hash[i]; i++) {
                    char c = hash[i];
                    if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) hex[hi++] = c;
                    else break;
                }
                if (hi != 7) continue;
                if (strcmp(k, "background") == 0) snprintf(bg, sizeof(bg), "%s", hex);
                else if (strcmp(k, "foreground") == 0) snprintf(fg, sizeof(fg), "%s", hex);
                else if (strcmp(k, "accent") == 0) snprintf(acc, sizeof(acc), "%s", hex);
                else if (strcmp(k, "selection_background") == 0 || strcmp(k, "color0") == 0) snprintf(sel, sizeof(sel), "%s", hex);
            }
            fclose(f);
        }
    }
    return snprintf(out, out_sz,
                    "{\"omarchy\":%s,\"background\":\"%s\",\"foreground\":\"%s\",\"accent\":\"%s\",\"surface\":\"%s\"}",
                    found ? "true" : "false", bg, fg, acc, sel);
#else
    return snprintf(out, out_sz, "{\"omarchy\":false}");
#endif
}

static void append_telemetry_jsonl(srv_ctx_t *ctx, const jko_gen_stats_t *st, bool stream) {
    if (!ctx->telemetry_log_path || !ctx->telemetry_log_path[0]) return;
    pthread_mutex_lock(&ctx->log_mu);
    FILE *f = fopen(ctx->telemetry_log_path, "a");
    if (f) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        fprintf(f,
                "{\"ts\":%lld,\"model\":\"%s\",\"is_jko\":%s,\"dflash2\":%s,\"stream\":%s,"
                "\"prompt_tokens\":%d,\"generated_tokens\":%d,\"context_pos\":%u,\"prefix_cached_toks\":%u,"
                "\"prefill_ms\":%.2f,\"ttft_ms\":%.2f,\"decode_s\":%.4f,\"decode_tps\":%.2f,"
                "\"gpu_ms\":%.2f,\"eff_gbs\":%.1f,\"spec_al\":%.2f,\"spec_steps\":%llu,"
                "\"dflash_draft_ms\":%.2f,\"dflash_inject_ms\":%.2f,"
                "\"vram_gib\":%.2f,\"rss_mib\":%.1f,\"watts\":%.1f}\n",
                (long long)ts.tv_sec, st->model_name,
                st->is_jko ? "true" : "false", st->dflash2_active ? "true" : "false",
                stream ? "true" : "false",
                st->prompt_tokens, st->generated_tokens, st->context_pos, st->prefix_cached_toks,
                st->prefill_ms, st->ttft_ms, st->decode_s, st->decode_tps,
                st->gpu_ms_per_tok, st->eff_gbs, st->spec_accept_len,
                (unsigned long long)st->spec_verify_steps,
                st->dflash_draft_ms, st->dflash_inject_ms,
                st->vram_gib, st->rss_mib, st->watts);
        fclose(f);
    }
    pthread_mutex_unlock(&ctx->log_mu);
}

typedef struct {
    srv_ctx_t *ctx;
    int        fd;
} client_arg_t;

static bool send_all(int fd, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        struct pollfd pfd = { .fd = fd, .events = POLLOUT };
        int pr = poll(&pfd, 1, 200);
        if (pr == 0) {
            if (atomic_load_explicit(&g_stop_server, memory_order_relaxed)) return false;
            continue;
        }
        if (pr < 0) {
            if (errno == EINTR) {
                if (atomic_load_explicit(&g_stop_server, memory_order_relaxed)) return false;
                continue;
            }
            return false;
        }
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
        ssize_t n = send(fd, buf + sent, len - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n > 0) {
            sent += (size_t)n;
        } else if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (atomic_load_explicit(&g_stop_server, memory_order_relaxed)) return false;
            continue;
        } else {
            return false;
        }
    }
    return true;
}

// Append JSON-escaped UTF-8 string into dst (returns bytes written)
static size_t json_escape(char *dst, size_t dst_sz, const char *src) {
    size_t o = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && o + 7 < dst_sz; p++) {
        unsigned char c = *p;
        if (c == '"')       { dst[o++] = '\\'; dst[o++] = '"'; }
        else if (c == '\\') { dst[o++] = '\\'; dst[o++] = '\\'; }
        else if (c == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (c == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (c == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (c < 0x20)  { o += (size_t)snprintf(dst + o, dst_sz - o, "\\u%04x", c); }
        else                { dst[o++] = (char)c; }
    }
    dst[o] = '\0';
    return o;
}

// Parse a JSON string starting at opening quote `p`, unescaping into `out`; returns ptr past closing quote
static const char *parse_json_str(const char *p, char *out, size_t out_sz) {
    if (!p || *p != '"') return NULL;
    p++;
    size_t o = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            char c = *p;
            if      (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            else if (c == 'b') c = '\b';
            else if (c == 'f') c = '\f';
            else if (c == 'u' && p[1] && p[2] && p[3] && p[4]) {
                unsigned int cp = 0;
                if (sscanf(p + 1, "%4x", &cp) == 1) {
                    p += 4;
                    if (cp >= 0xd800 && cp <= 0xdbff && p[1] == '\\' && p[2] == 'u') {
                        unsigned low;
                        if (p[3] && p[4] && p[5] && p[6] &&
                            sscanf(p + 3, "%4x", &low) == 1 && low >= 0xdc00 && low <= 0xdfff) {
                            cp = 0x10000 + ((cp - 0xd800) << 10) + low - 0xdc00;
                            p += 6;
                        }
                    }
                    if (cp >= 0xd800 && cp <= 0xdfff) cp = 0xfffd;
                    size_t width = cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
                    if (o + width < out_sz) {
                        static const unsigned char lead[] = {0, 0, 0xc0, 0xe0, 0xf0};
                        for (size_t i = width - 1; i > 0; i--) {
                            out[o + i] = (char)(0x80 | (cp & 0x3f));
                            cp >>= 6;
                        }
                        out[o] = (char)(lead[width] | cp);
                        o += width;
                    }
                    p++;
                    continue;
                }
            }
            if (o + 1 < out_sz) out[o++] = c;
            p++;
        } else {
            if (o + 1 < out_sz) out[o++] = *p;
            p++;
        }
    }
    out[o] = '\0';
    return (*p == '"') ? (p + 1) : p;
}

// Find a balanced JSON array/object span `[`..`]` or `{`..`}` starting at `p`; returns end ptr (past close) or NULL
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

static const char *skip_space(const char *p) {
    return p + strspn(p, " \t\r\n");
}

static const char *json_value_end(const char *p) {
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
    const char *p = skip_space(obj + 1);
    size_t len = strlen(key);
    while (*p == '"') {
        const char *end = json_value_end(p);
        if (!end) break;
        bool match = (size_t)(end - p) == len + 2 && !memcmp(p + 1, key, len);
        p = skip_space(end);
        if (*p != ':') break;
        p = skip_space(p + 1);
        if (match) return p;
        end = json_value_end(p);
        if (!end) break;
        p = skip_space(end);
        if (*p != ',') break;
        p = skip_space(p + 1);
    }
    return NULL;
}

static bool json_find_bool(const char *obj, const char *key, bool def, bool *valid) {
    const char *p = json_member(obj, key);
    if (!p) return def;
    size_t n = strcspn(p, " \t\r\n,]}");
    if (n == 4 && !memcmp(p, "true", 4)) return true;
    if (n == 5 && !memcmp(p, "false", 5)) return false;
    if (valid) *valid = false;
    return def;
}

static float json_find_float(const char *obj, const char *key, float def) {
    const char *p = json_member(obj, key);
    if (p && ((*p >= '0' && *p <= '9') || *p == '-' || *p == '.')) return strtof(p, NULL);
    return def;
}

static int json_find_int(const char *obj, const char *key, int def) {
    const char *p = json_member(obj, key);
    if (!p || *p < '0' || *p > '9') return def;
    long n = strtol(p, NULL, 10);
    return n > INT_MAX ? INT_MAX : (int)n;
}

static bool read_message_content(const char *p, char *out, size_t cap) {
    out[0] = '\0';
    if (!p) return false;
    if (*p == '"') {
        parse_json_str(p, out, cap);
        return out[0] != '\0';
    }
    if (*p != '[') return false;
    size_t used = 0;
    bool has_media = false;
    p = skip_space(p + 1);
    while (*p && *p != ']') {
        const char *end = json_value_end(p);
        if (!end) return false;
        const char *type = json_member(p, "type");
        if (type && !strncmp(type, "\"text\"", 6)) {
            const char *value = json_member(p, "text");
            if (parse_json_str(value, out + used, cap - used))
                used += strlen(out + used);
        } else if (type && !strncmp(type, "\"image_url\"", 11) && json_member(p, "image_url")) {
            has_media = true;
        }
        p = skip_space(end);
        if (*p == ']') break;
        if (*p != ',') return false;
        p = skip_space(p + 1);
    }
    return used > 0 || has_media;
}

static _Atomic uint64_t g_tc_seq = 0;

static char *extract_tool_calls_json(const char *text, int *out_n_calls) {
    *out_n_calls = 0;
    if (!text || !strstr(text, "<tool_call>")) return NULL;
    size_t cap = strlen(text) * 2 + 2048;
    char *out = malloc(cap);
    if (!out) return NULL;
    size_t pos = 0;
    int n_calls = 0;
    out[pos++] = '[';
    const char *p = text;
    while ((p = strstr(p, "<tool_call>")) != NULL && n_calls < 16) {
        p += 11;
        while (!strncmp(p, "<tool_call>", 11)) p += 11;
        const char *end_tag = strstr(p, "</tool_call>");
        const char *lim = end_tag ? end_tag : (p + strlen(p));
        size_t acap = (size_t)(lim - p) * 2 + 256;
        char fname[128] = {0}, *args_raw = malloc(acap);
        if (!args_raw) break;
        memcpy(args_raw, "{}", 3);

        const char *fn_xml = strstr(p, "<function="), *obj_s = strchr(p, '{');
        if (fn_xml && fn_xml < lim && (!obj_s || fn_xml < obj_s)) {
            const char *ns = fn_xml + 10, *ne = strchr(ns, '>');
            if (ne && ne < lim) {
                size_t nl = (size_t)(ne - ns);
                if (nl >= sizeof(fname)) nl = sizeof(fname) - 1;
                memcpy(fname, ns, nl);
                size_t ap = 0;
                args_raw[ap++] = '{';
                const char *pp = ne + 1;
                int np = 0;
                while ((pp = strstr(pp, "<parameter=")) != NULL && pp < lim) {
                    const char *ks = pp + 11, *ke = strchr(ks, '>');
                    if (!ke || ke >= lim) break;
                    const char *vs = ke + 1, *ve = strstr(vs, "</parameter>");
                    if (!ve || ve > lim) break;
                    while (vs < ve && strchr(" \t\r\n", *vs)) vs++;
                    const char *ve2 = ve;
                    while (ve2 > vs && strchr(" \t\r\n", ve2[-1])) ve2--;
                    char kbuf[128] = {0}, ek[256];
                    size_t kl = (size_t)(ke - ks); if (kl >= sizeof(kbuf)) kl = sizeof(kbuf) - 1;
                    memcpy(kbuf, ks, kl);
                    json_escape(ek, sizeof(ek), kbuf);
                    size_t vl = (size_t)(ve2 - vs);
                    char *vbuf = malloc(vl + 1), *ev = malloc(vl * 2 + 16);
                    if (vbuf && ev) {
                        memcpy(vbuf, vs, vl); vbuf[vl] = '\0';
                        json_escape(ev, vl * 2 + 16, vbuf);
                        bool raw = vl && (vbuf[0] == '{' || vbuf[0] == '[' || !strcmp(vbuf, "true") || !strcmp(vbuf, "false") || !strcmp(vbuf, "null"));
                        int w = snprintf(args_raw + ap, acap - ap, raw ? "%s\"%s\":%s" : "%s\"%s\":\"%s\"",
                                         np ? "," : "", ek, raw ? vbuf : ev);
                        if (w > 0 && (size_t)w < acap - ap) { ap += (size_t)w; np++; }
                    }
                    free(vbuf); free(ev);
                    pp = ve + 12;
                }
                if (ap + 1 < acap) { args_raw[ap++] = '}'; args_raw[ap] = '\0'; }
            }
        } else if (obj_s && obj_s < lim) {
            parse_json_str(json_member(obj_s, "name"), fname, sizeof(fname));
            const char *ap = json_member(obj_s, "arguments"), *ae = ap ? json_value_end(ap) : NULL;
            if (ap && ae && ae <= lim && (size_t)(ae - ap) < acap) {
                if (*ap == '{') { memcpy(args_raw, ap, (size_t)(ae - ap)); args_raw[ae - ap] = '\0'; }
                else parse_json_str(ap, args_raw, acap);
            }
        }
        if (fname[0]) {
            char esc_name[256], *esc_args = malloc(strlen(args_raw) * 2 + 32);
            if (esc_args) {
                json_escape(esc_name, sizeof(esc_name), fname);
                json_escape(esc_args, strlen(args_raw) * 2 + 32, args_raw);
                size_t need = strlen(esc_name) + strlen(esc_args) + 160;
                if (pos + need >= cap) {
                    size_t ncap = (cap + need) * 2;
                    char *nout = realloc(out, ncap);
                    if (nout) { out = nout; cap = ncap; }
                }
                if (pos + need < cap) {
                    int w = snprintf(out + pos, cap - pos - 1,
                        "%s{\"index\":%d,\"id\":\"call_jko_%llu\",\"type\":\"function\",\"function\":{\"name\":\"%s\",\"arguments\":\"%s\"}}",
                        n_calls ? "," : "", n_calls, (unsigned long long)atomic_fetch_add(&g_tc_seq, 1), esc_name, esc_args);
                    if (w > 0 && (size_t)w < cap - pos - 1) { pos += (size_t)w; n_calls++; }
                }
                free(esc_args);
            }
        }
        free(args_raw);
        p = end_tag ? (end_tag + 12) : lim;
    }
    if (!n_calls) { free(out); return NULL; }
    out[pos++] = ']';
    out[pos] = '\0';
    *out_n_calls = n_calls;
    return out;
}

static bool append_tool_calls(const char *arr, char *content, size_t cap) {
    size_t used = strlen(content);
    const char *p = skip_space(arr + 1);
    while (*p && *p != ']') {
        const char *end = json_value_end(p);
        const char *fn = json_member(p, "function");
        const char *name = json_member(fn, "name");
        const char *args = json_member(fn, "arguments");
        if (!end || !name || *name != '"' || !args || (*args != '{' && *args != '"'))
            return false;
        const char *ne = json_value_end(name), *ae = json_value_end(args);
        if (!ne || !ae || ne - name > INT_MAX || ae - args > INT_MAX) return false;
        int n = snprintf(content + used, cap - used,
                         "%s<tool_call>\n{\"name\": %.*s, \"arguments\": ",
                         used ? "\n" : "", (int)(ne - name), name);
        if (n < 0 || (size_t)n >= cap - used) return false;
        used += (size_t)n;
        if ((size_t)(ae - args) >= cap - used) return false;
        if (*args == '"') {
            parse_json_str(args, content + used, cap - used);
            if (!content[used]) {
                if (cap - used < 3) return false;
                memcpy(content + used, "{}", 3);
            }
            used += strlen(content + used);
        } else {
            memcpy(content + used, args, (size_t)(ae - args));
            used += (size_t)(ae - args);
        }
        static const char tail[] = "}\n</tool_call>";
        if (sizeof(tail) > cap - used) return false;
        memcpy(content + used, tail, sizeof(tail));
        used += sizeof(tail) - 1;
        p = skip_space(end);
        if (*p != ',') return *p == ']';
        p = skip_space(p + 1);
    }
    return *p == ']';
}

typedef struct {
    uint32_t *toks;
    int       len;
    int       cap;
} http_tokvec_t;

__attribute__((noinline))
static bool tv_push_ctrl(http_tokvec_t *tv, const jko_tokenizer_t *tok, const char *ctrl_str) {
    uint32_t id = jko_tokenizer_lookup_special(tok, ctrl_str);
    if (id != UINT32_MAX) {
        if (tv->len >= tv->cap) return false;
        tv->toks[tv->len++] = id;
        return true;
    }
    int n = jko_tokenizer_encode_strict(tok, ctrl_str, tv->toks + tv->len, tv->cap - tv->len, false);
    if (n < 0) return false;
    tv->len += n;
    return true;
}

__attribute__((noinline))
static bool tv_push_lit(http_tokvec_t *tv, const jko_tokenizer_t *tok, const char *text) {
    if (!text || !text[0]) return true;
    int n = jko_tokenizer_encode_strict(tok, text, tv->toks + tv->len, tv->cap - tv->len, false);
    if (n < 0) return false;
    tv->len += n;
    return true;
}

static bool tv_push_lit_n(http_tokvec_t *tv, const jko_tokenizer_t *tok, const char *text, size_t len) {
    if (!text || len == 0) return true;
    char *tmp = malloc(len + 1);
    if (!tmp) return false;
    memcpy(tmp, text, len);
    tmp[len] = '\0';
    bool ok = tv_push_lit(tv, tok, tmp);
    free(tmp);
    return ok;
}

typedef enum {
    RF_NONE = 0,
    RF_JSON_OBJ = 1,
    RF_JSON_SCHEMA_OK = 2,
    RF_JSON_SCHEMA_INVALID = 3,
} rf_status_t;

// Extract OpenAI response_format fields strictly from top-level JSON object (never matching inside message text).
// Preserves explicit json_schema request state so missing/malformed/oversized schemas are rejected rather than dropped.
static rf_status_t parse_response_format(const char *root_obj, const char **out_schema, size_t *out_schema_len) {
    *out_schema     = NULL;
    *out_schema_len = 0;
    const char *rf = json_member(root_obj, "response_format");
    if (!rf) return RF_NONE;
    if (*rf != '{') return RF_JSON_SCHEMA_INVALID;
    const char *rft = json_member(rf, "type");
    if (!rft) return RF_NONE;
    if (strncmp(rft, "\"json_schema\"", 13) == 0) {
        const char *js = json_member(rf, "json_schema");
        const char *sa = (js && *js == '{') ? json_member(js, "schema") : NULL;
        const char *se = (sa && *sa == '{') ? find_json_balanced(sa, '{', '}') : NULL;
        if (!sa || !se || se <= sa || (size_t)(se - sa) >= 16384u) {
            return RF_JSON_SCHEMA_INVALID;
        }
        *out_schema     = sa;
        *out_schema_len = (size_t)(se - sa);
        return RF_JSON_SCHEMA_OK;
    }
    if (strncmp(rft, "\"json_object\"", 13) == 0) {
        return RF_JSON_OBJ;
    }
    return RF_NONE;
}

static bool request_tool_choice_none(const char *root_obj) {
    const char *tc = json_member(root_obj, "tool_choice");
    return tc && strncmp(tc, "\"none\"", 6) == 0;
}

// Validate optional top-level "tools" member strictly:
// - absent or null -> valid (*out_has_tools = false)
// - otherwise MUST be a balanced JSON array < 32 KiB of JSON tool objects (rejects {}, 42, [42], etc.)
static bool validate_tools_member(const char *root_obj, const char **out_ta, size_t *out_len, bool *out_has_tools) {
    *out_ta        = NULL;
    *out_len       = 0;
    *out_has_tools = false;
    const char *ta = json_member(root_obj, "tools");
    if (!ta) return true;
    if (strncmp(ta, "null", 4) == 0 && (!ta[4] || ta[4] == ',' || ta[4] == '}' || ta[4] == ' ' || ta[4] == '\t' || ta[4] == '\r' || ta[4] == '\n')) {
        return true;
    }
    if (*ta != '[') return false;
    const char *te = find_json_balanced(ta, '[', ']');
    if (!te || te <= ta + 1 || (size_t)(te - ta) >= 32768u) return false;
    const char *p = skip_space(ta + 1);
    int n_items = 0;
    while (p < te - 1 && *p != ']') {
        if (*p != '{') return false;
        const char *oe = find_json_balanced(p, '{', '}');
        if (!oe || oe >= te) return false;
        const char *fn = json_member(p, "function");
        const char *nm = (fn && *fn == '{') ? json_member(fn, "name") : json_member(p, "name");
        if (!nm || *nm != '"') return false;
        n_items++;
        p = skip_space(oe);
        if (*p == ',') {
            p = skip_space(p + 1);
            if (*p == ']') return false;
        } else if (*p != ']') {
            return false;
        }
    }
    if (n_items > 0 && !request_tool_choice_none(root_obj)) {
        *out_ta        = ta;
        *out_len       = (size_t)(te - ta);
        *out_has_tools = true;
    }
    return true;
}

// Assemble chat template directly as token IDs: structural delimiters are emitted as real control tokens
// while ALL untrusted message payloads (user/assistant/tool/system/tools/schema) are tokenized strictly literally.
static bool build_prompt_tokens_from_messages(
    const jko_tokenizer_t *tok,
    const char            *json,
    bool                   inkling,
    bool                   enable_thinking,
    bool                   json_mode_prefix_brace,
    http_tokvec_t         *tv) {

    const char *root = skip_space(json);
    const char *arr = json_member(root, "messages");
    if (!tok || !arr || *arr != '[' || !tv || !tv->toks || tv->cap < 32) return false;
    tv->len = 0;

    // 1. Structural system header
    if (inkling) {
        if (!tv_push_ctrl(tv, tok, "<|message_system|>") ||
            !tv_push_ctrl(tv, tok, "<|content_text|>") ||
            !tv_push_lit(tv, tok, enable_thinking ? "Thinking effort level: 1" : "Thinking effort level: 0"))
            return false;
    } else {
        if (!tv_push_ctrl(tv, tok, "<|im_start|>") ||
            !tv_push_lit(tv, tok, enable_thinking ? "system\nReasoning effort is set to high."
                                                  : "system\nReasoning effort is set to off."))
            return false;
    }

    // Fix 9: Inject validated OpenAI "tools":[...] definitions into Qwen4 native <tools> system schema (literally encoded!)
    const char *ta = NULL;
    size_t ta_len = 0;
    bool has_tools = false;
    if (!validate_tools_member(root, &ta, &ta_len, &has_tools)) return false;
    if (has_tools && ta && ta_len > 0) {
        if (!tv_push_lit(tv, tok,
                "\n\n# Tools\nYou may call one or more functions to assist with the user query.\n"
                "Function signatures within <tools></tools> XML tags:\n<tools>\n") ||
            !tv_push_lit_n(tv, tok, ta, ta_len) ||
            !tv_push_lit(tv, tok,
                "\n</tools>\n"
                "For each function call, return a json object with function name and arguments within "
                "<tool_call></tool_call> XML tags:\n<tool_call>\n"
                "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"))
            return false;
    }

    // Exp F2: Support OpenAI response_format: {"type":"json_schema", ...} & "json_object"
    const char *rf_sa = NULL;
    size_t rf_slen = 0;
    rf_status_t rf_st = parse_response_format(root, &rf_sa, &rf_slen);
    if (rf_st == RF_JSON_SCHEMA_INVALID) return false;
    if (rf_st == RF_JSON_SCHEMA_OK && rf_sa && rf_slen > 0) {
        if (!tv_push_lit(tv, tok,
                "\nRespond with ONLY valid JSON strictly conforming to this JSON Schema (no markdown fences, no extra text):\n") ||
            !tv_push_lit_n(tv, tok, rf_sa, rf_slen))
            return false;
    } else if (rf_st == RF_JSON_OBJ) {
        if (!tv_push_lit(tv, tok,
                "\nRespond with ONLY a single valid JSON object. Do not wrap in markdown fences or add extra text."))
            return false;
    }

    if (inkling) {
        if (!tv_push_ctrl(tv, tok, "<|end_message|>")) return false;
    } else {
        if (!tv_push_ctrl(tv, tok, "<|im_end|>") || !tv_push_lit(tv, tok, "\n")) return false;
    }

    // 2. Untrusted conversation messages — every payload encoded with jko_tokenizer_encode_literal!
    const char *p = skip_space(arr + 1);
    int count = 0;
    while (*p && *p != ']') {
        const char *obj_end = json_value_end(p);
        if (!obj_end) return false;
        if (*p == '{') {
            size_t obj_len = (size_t)(obj_end - p);
            char role[32] = "user";
            parse_json_str(json_member(p, "role"), role, sizeof(role));
            const char *calls = !strcmp(role, "assistant") ? json_member(p, "tool_calls") : NULL;
            size_t cap = (calls && *calls == '[') ? (obj_len * 2 + 4096) : (obj_len + 1);
            if (cap < 64) cap = 64;
            char *content = malloc(cap);
            if (!content) return false;
            bool has_content = read_message_content(json_member(p, "content"), content, cap);
            if (calls && *calls == '[' && !append_tool_calls(calls, content, cap)) {
                free(content);
                return false;
            }

            if (has_content || content[0]) {
                bool ok;
                if (inkling) {
                    const char *role_tok = !strcmp(role, "assistant") ? "<|message_model|>"
                                         : !strcmp(role, "system")    ? "<|message_system|>"
                                         : !strcmp(role, "tool")      ? "<|message_tool|>"
                                                                      : "<|message_user|>";
                    ok = tv_push_ctrl(tv, tok, role_tok) &&
                         tv_push_ctrl(tv, tok, "<|content_text|>") &&
                         tv_push_lit(tv, tok, content) &&
                         tv_push_ctrl(tv, tok, "<|end_message|>") &&
                         (strcmp(role, "assistant") != 0 || tv_push_ctrl(tv, tok, "<|content_model_end_sampling|>"));
                } else {
                    const bool is_asst = !strcmp(role, "assistant");
                    const bool is_tool = !strcmp(role, "tool");
                    const char *hdr = is_asst                 ? "assistant\n"
                                    : !strcmp(role, "system") ? "system\n"
                                    : is_tool                 ? "user\n<tool_response>\n"
                                                              : "user\n";
                    ok = tv_push_ctrl(tv, tok, "<|im_start|>") &&
                         tv_push_lit(tv, tok, hdr) &&
                         (!is_asst || (tv_push_ctrl(tv, tok, "<think>") && tv_push_ctrl(tv, tok, "</think>"))) &&
                         tv_push_lit(tv, tok, content) &&
                         (!is_tool || tv_push_lit(tv, tok, "\n</tool_response>")) &&
                         tv_push_ctrl(tv, tok, "<|im_end|>") &&
                         tv_push_lit(tv, tok, "\n");
                }
                free(content);
                if (!ok) return false;
                count++;
            } else {
                free(content);
            }
        }
        p = skip_space(obj_end);
        if (*p == ',') p = skip_space(p + 1);
        else if (*p != ']') return false;
    }

    if (count == 0) return false;

    // 3. Structural assistant generation prompt
    if (inkling) {
        if (!tv_push_ctrl(tv, tok, "<|message_model|>") ||
            !tv_push_ctrl(tv, tok, enable_thinking ? "<|content_thinking|>" : "<|content_text|>"))
            return false;
    } else {
        if (!tv_push_ctrl(tv, tok, "<|im_start|>") ||
            !tv_push_lit(tv, tok, "assistant\n") ||
            !tv_push_ctrl(tv, tok, "<think>"))
            return false;
        if (!enable_thinking && !tv_push_ctrl(tv, tok, "</think>")) return false;
    }
    if (json_mode_prefix_brace) {
        if (!tv_push_lit(tv, tok, "{")) return false;
    }
    return tv->len > 0 && tv->len <= tv->cap;
}


typedef struct {
    int         fd;
    bool        stream;
    const char *model;
    char       *accum;
    size_t      accum_len;
    size_t      accum_cap;
    int         n_stop;
    char        stop_seqs[4][32];
    char        tail[128];
    size_t      tail_len;
    bool        json_mode;
    bool        json_in_str;
    bool        json_esc;
    int         json_depth;
    char        utf8_buf[8];
    size_t      utf8_len;
    bool        stopped_by_cb;
    bool        client_disconnected;
} http_gen_cb_t;

// Compute how many trailing bytes in [buf, buf+len) belong to an incomplete UTF-8 sequence (0..3)
static size_t utf8_incomplete_tail(const unsigned char *buf, size_t len) {
    if (len == 0) return 0;
    size_t back = 0;
    while (back < len && back < 3 && (buf[len - 1 - back] & 0xC0u) == 0x80u) back++;
    if (back == len) return 0; // stray continuation bytes only; emit as-is
    unsigned char lead = buf[len - 1 - back];
    size_t need = 1;
    if ((lead & 0xE0u) == 0xC0u)      need = 2;
    else if ((lead & 0xF0u) == 0xE0u) need = 3;
    else if ((lead & 0xF8u) == 0xF0u) need = 4;
    else return 0; // ASCII or invalid lead byte
    size_t have = back + 1;
    return (have < need) ? have : 0;
}

static const char SSE_PFX[] = "data: {\"id\":\"chatcmpl-jko\",\"object\":\"chat.completion.chunk\",\"model\":\"";

static bool send_sse_content(int fd, const char *model, const char *esc) {
    size_t cap = strlen(esc) + 256;
    char *buf = malloc(cap);
    if (!buf) return false;
    int n = snprintf(buf, cap, "%s%s\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n",
                     SSE_PFX, model, esc);
    bool ok = n > 0 && (size_t)n < cap && send_all(fd, buf, (size_t)n);
    free(buf);
    return ok;
}

static bool http_token_cb(const char *piece, uint32_t tok_id, void *user) {
    (void)tok_id;
    http_gen_cb_t *g = (http_gen_cb_t *)user;
    if (g->client_disconnected || jko_sock_disconnected(g->fd)) {
        g->client_disconnected = true;
        return false;
    }
    char jbuf[256];
    bool json_done = false;
    if (g->json_mode && piece && piece[0]) {
        size_t plen = strlen(piece), cut = plen;
        for (size_t i = 0; i < plen; i++) {
            char c = piece[i];
            if (g->json_in_str) {
                if (g->json_esc) g->json_esc = false;
                else if (c == '\\') g->json_esc = true;
                else if (c == '"') g->json_in_str = false;
            } else {
                if (c == '"') g->json_in_str = true;
                else if (c == '{') g->json_depth++;
                else if (c == '}' && g->json_depth > 0) {
                    if (--g->json_depth == 0) { cut = i + 1; json_done = true; break; }
                }
            }
        }
        if (json_done && cut < plen && cut < sizeof(jbuf)) {
            memcpy(jbuf, piece, cut); jbuf[cut] = '\0'; piece = jbuf;
        }
    }
    if (g->n_stop > 0 && piece && piece[0]) {
        size_t plen = strlen(piece);
        if (plen >= sizeof(g->tail) - 1) {
            memcpy(g->tail, piece + plen - (sizeof(g->tail) - 1), sizeof(g->tail) - 1);
            g->tail_len = sizeof(g->tail) - 1;
        } else {
            if (g->tail_len + plen >= sizeof(g->tail)) {
                size_t keep = sizeof(g->tail) - 1 - plen;
                memmove(g->tail, g->tail + (g->tail_len - keep), keep);
                g->tail_len = keep;
            }
            memcpy(g->tail + g->tail_len, piece, plen);
            g->tail_len += plen;
        }
        g->tail[g->tail_len] = '\0';
        for (int si = 0; si < g->n_stop; si++) {
            if (g->stop_seqs[si][0] && strstr(g->tail, g->stop_seqs[si]) != NULL) {
                g->stopped_by_cb = true;
                return false;
            }
        }
    }
    if (json_done) g->stopped_by_cb = true;
    if (g->stream) {
        char combined[520];
        size_t plen = piece ? strlen(piece) : 0;
        size_t clen = g->utf8_len;
        if (clen > 0) memcpy(combined, g->utf8_buf, clen);
        if (clen + plen >= sizeof(combined)) plen = sizeof(combined) - 1 - clen;
        if (plen > 0) memcpy(combined + clen, piece, plen);
        clen += plen;
        size_t hold = json_done ? 0 : utf8_incomplete_tail((const unsigned char *)combined, clen);
        size_t emit_len = clen - hold;
        if (hold > 0 && hold <= sizeof(g->utf8_buf)) {
            memcpy(g->utf8_buf, combined + emit_len, hold);
            g->utf8_len = hold;
        } else {
            g->utf8_len = 0;
        }
        if (emit_len == 0) return !json_done;
        combined[emit_len] = '\0';
        char esc_piece[1024];
        json_escape(esc_piece, sizeof(esc_piece), combined);
        if (!send_sse_content(g->fd, g->model, esc_piece)) {
            g->client_disconnected = true;
            return false;
        }
        return !json_done;
    } else {
        size_t plen = strlen(piece);
        if (g->accum_len + plen + 1 > g->accum_cap) {
            size_t nc = (g->accum_cap ? g->accum_cap * 2 : 4096) + plen;
            char *nb = realloc(g->accum, nc);
            if (!nb) return false;
            g->accum = nb;
            g->accum_cap = nc;
        }
        memcpy(g->accum + g->accum_len, piece, plen);
        g->accum_len += plen;
        g->accum[g->accum_len] = '\0';
        return !json_done;
    }
}

__attribute__((noinline))
static void send_http_response(int fd, bool auth_enabled, const char *status, const char *ctype, const char *body, size_t len) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
                     "HTTP/1.1 %s\r\n"
                     "Content-Type: %s\r\n"
                     "Content-Length: %zu\r\n"
                     "%s"
                     "Connection: close\r\n\r\n",
                     status, ctype, len, jko_cors_full_hdr(auth_enabled));
    send_all(fd, hdr, (size_t)n);
    if (body && len > 0) send_all(fd, body, len);
}

static void send_json(int fd, bool auth_enabled, const char *body, size_t len) {
    send_http_response(fd, auth_enabled, "200 OK", "application/json", body, len);
}

static void *handle_client(void *arg) {
    client_arg_t *ca = (client_arg_t *)arg;
    srv_ctx_t *ctx = ca->ctx;
    int fd = ca->fd;
    free(ca);

    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    // Read HTTP headers + body (up to 1 MiB for 128K prompts & vision data-URIs!)
    size_t cap = 1048576, len = 0;
    char *req = malloc(cap);
    if (!req) goto done;

    char *hdr_end = NULL;
    size_t content_len = 0;
    int idle_ticks = 0;
    while (len + 1 < cap) {
        if (atomic_load(&g_stop_server)) break;
        struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
        int pr = poll(&pfd, 1, 100);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) {
            if (++idle_ticks >= 300) break; // 30s idle read timeout
            continue;
        }
        idle_ticks = 0;
        ssize_t r = recv(fd, req + len, cap - 1 - len, 0);
        if (r <= 0) break;
        len += (size_t)r;
        req[len] = '\0';
        if (!hdr_end) {
            hdr_end = strstr(req, "\r\n\r\n");
            if (hdr_end) {
                const char *cl = strcasestr(req, "Content-Length:");
                if (cl && cl < hdr_end) {
                    long long v = atoll(cl + 15);
                    if (v > 0) content_len = (size_t)v;
                }
            }
        }
        if (hdr_end) {
            size_t body_got = len - (size_t)((hdr_end + 4) - req);
            if (body_got >= content_len) break;
        }
    }

    if (len == 0) goto done;

    char method[16] = {0}, path[256] = {0};
    sscanf(req, "%15s %255s", method, path);

    if (ctx->auth.enabled && !jko_auth_is_exempt_route(method, path)) {
        if (!jko_auth_check_request(&ctx->auth, req, len)) {
            jko_auth_send_401(fd);
            goto done;
        }
    }

    if (strcmp(method, "OPTIONS") == 0) {
        send_http_response(fd, ctx->auth.enabled, "204 No Content", "text/plain", "", 0);
    } else if ((strcmp(method, "GET") == 0 || strcmp(method, "HEAD") == 0) &&
               (strcmp(path, "/") == 0 || strcmp(path, "/index.html") == 0)) {
        bool is_head = (strcmp(method, "HEAD") == 0);
        send_http_response(fd, ctx->auth.enabled, "200 OK", "text/html; charset=utf-8", is_head ? NULL : ctx->web_html, ctx->web_html_len);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/api/telemetry") == 0) {
        jko_gen_stats_t st;
        jko_engine_get_stats(ctx->eng, &st);
        double watts = jko_sys_read_watts();
        char esc_m[256];
        json_escape(esc_m, sizeof(esc_m), st.model_name);
        char body[1024];
        int n = snprintf(body, sizeof(body),
                         "{\"model\":\"%s\",\"cu_count\":%u,\"is_jko\":%s,\"dflash2\":%s,\"vision\":%s,"
                         "\"decode_tps\":%.2f,\"gpu_ms\":%.2f,\"eff_gbs\":%.1f,\"spec_al\":%.2f,"
                         "\"dflash_draft_ms\":%.2f,\"dflash_inject_ms\":%.2f,\"context_pos\":%u,"
                         "\"max_ctx\":%u,\"max_sessions\":%u,\"kv_pages_used\":%u,\"kv_pages_total\":%u,"
                         "\"vram_gib\":%.2f,\"rss_mib\":%.1f,\"load_s\":%.2f,\"watts\":%.1f,"
                         "\"prompt_tokens\":%d,\"generated_tokens\":%d,\"prefill_ms\":%.1f,\"xdna_npu\":%s}",
                         esc_m, ctx->sys.cu_count, st.is_jko ? "true" : "false",
                         st.dflash2_active ? "true" : "false", st.vision_active ? "true" : "false",
                         st.decode_tps, st.gpu_ms_per_tok, st.eff_gbs, st.spec_accept_len,
                         st.dflash_draft_ms, st.dflash_inject_ms, st.context_pos,
                         st.max_ctx, st.max_sessions, st.kv_pages_used, st.kv_pages_total,
                         st.vram_gib, jko_sys_read_rss_mib(), st.load_s, watts > 0 ? watts : 0.0,
                         st.prompt_tokens, st.generated_tokens, st.prefill_ms,
                         ctx->sys.has_xdna_npu ? "true" : "false");
        send_json(fd, ctx->auth.enabled, body, (size_t)n);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/sessions") == 0) {
        char sb[2048];
        int n = jko_engine_sessions_json(ctx->eng, sb, sizeof(sb));
        send_json(fd, ctx->auth.enabled, sb, (size_t)n);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/sessions/reset") == 0) {
        char sid[64] = {0};
        if (hdr_end) {
            const char *sp = strstr(hdr_end + 4, "\"session_id\"");
            if (sp) {
                const char *sq = strchr(sp + 12, '"');
                if (sq) parse_json_str(sq, sid, sizeof(sid));
            }
        }
        jko_engine_reset_session(ctx->eng, sid[0] ? sid : "*");
        const char *ok = "{\"status\":\"reset\"}";
        send_json(fd, ctx->auth.enabled, ok, strlen(ok));
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        const char *hb = "{\"status\":\"ok\",\"engine\":\"jaikooo\",\"version\":\"2.3.0\",\"vendor\":\"Ninmu Labs\"}";
        send_json(fd, ctx->auth.enabled, hb, strlen(hb));
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/api/theme") == 0) {
        char tb[256];
        int n = read_omarchy_theme_json(tb, sizeof(tb));
        send_json(fd, ctx->auth.enabled, tb, (size_t)n);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/metrics") == 0) {
        jko_gen_stats_t st;
        jko_engine_get_stats(ctx->eng, &st);
        double watts = jko_sys_read_watts();
        double rss   = jko_sys_read_rss_mib();
        char mb[1536];
        int n = snprintf(mb, sizeof(mb),
                         "# TYPE jaikooo_decode_tps gauge\njaikooo_decode_tps %.2f\n"
                         "# TYPE jaikooo_prefill_ms gauge\njaikooo_prefill_ms %.2f\n"
                         "# TYPE jaikooo_spec_al gauge\njaikooo_spec_al %.2f\n"
                         "# TYPE jaikooo_vram_gib gauge\njaikooo_vram_gib %.2f\n"
                         "# TYPE jaikooo_rss_mib gauge\njaikooo_rss_mib %.1f\n"
                         "# TYPE jaikooo_watts gauge\njaikooo_watts %.1f\n"
                         "# TYPE jaikooo_requests_total counter\njaikooo_requests_total %llu\n",
                         st.decode_tps, st.prefill_ms, st.spec_accept_len,
                         st.vram_gib, rss, watts > 0 ? watts : 0.0,
                         (unsigned long long)atomic_load(&ctx->requests_total));
        send_http_response(fd, ctx->auth.enabled, "200 OK", "text/plain; version=0.0.4; charset=utf-8", mb, (size_t)n);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
        jko_gen_stats_t st;
        jko_engine_get_stats(ctx->eng, &st);
        char esc_m[256];
        json_escape(esc_m, sizeof(esc_m), st.model_name);
        char body[512];
        int n = snprintf(body, sizeof(body),
                         "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"ninmu-labs\"}]}",
                         esc_m);
        send_http_response(fd, ctx->auth.enabled, "200 OK", "application/json", body, (size_t)n);
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/chat/completions") == 0 || strcmp(path, "/v1/completions") == 0) && hdr_end) {
        bool is_chat = (strcmp(path, "/v1/chat/completions") == 0);
        const char *body = skip_space(hdr_end + 4);
        const char *body_end = (*body == '{') ? json_value_end(body) : NULL;
        bool valid_req = body_end && !*skip_space(body_end);
        bool stream   = json_find_bool(body, "stream", false, &valid_req);
        bool thinking = json_find_bool(body, "enable_thinking", false, &valid_req);
        bool cache_prompt = json_find_bool(body, "cache_prompt", true, &valid_req);
        bool stateless = ctx->stateless || !cache_prompt;
        bool include_usage = json_find_bool(json_member(body, "stream_options"), "include_usage", false, &valid_req);
        int max_toks = json_find_int(body, "max_completion_tokens", json_find_int(body, "max_tokens", 4096));
        if (max_toks < 1) max_toks = 1;

        char session_id[64] = {0};
        const char *xh = strcasestr(req, "X-Session-Id:");
        if (xh && xh < hdr_end) {
            xh += 13;
            while (*xh == ' ' || *xh == '\t') xh++;
            size_t si = 0;
            while (*xh && *xh != '\r' && *xh != '\n' && si + 1 < sizeof(session_id)) session_id[si++] = *xh++;
            session_id[si] = '\0';
        }
        if (!session_id[0]) {
            const char *js = json_member(body, "session_id");
            if (js && *js == '"') parse_json_str(js, session_id, sizeof(session_id));
        }

        const char *tools_arr = NULL;
        size_t tools_len = 0;
        bool has_tools = false;
        if (valid_req && !validate_tools_member(body, &tools_arr, &tools_len, &has_tools)) {
            const char *err = "{\"error\":{\"message\":\"Invalid or oversized tools definition\",\"type\":\"invalid_request_error\"}}";
            send_http_response(fd, ctx->auth.enabled, "400 Bad Request", "application/json", err, strlen(err));
            goto done;
        }
        const char *rf_sa = NULL;
        size_t rf_slen = 0;
        rf_status_t rf_st = valid_req ? parse_response_format(body, &rf_sa, &rf_slen) : RF_NONE;
        if (rf_st == RF_JSON_SCHEMA_INVALID) {
            const char *err = "{\"error\":{\"message\":\"Invalid, missing, or oversized response_format json_schema\",\"type\":\"invalid_request_error\"}}";
            send_http_response(fd, ctx->auth.enabled, "400 Bad Request", "application/json", err, strlen(err));
            goto done;
        }
        if (rf_st == RF_JSON_SCHEMA_OK && has_tools) {
            const char *err = "{\"error\":{\"message\":\"response_format json_schema cannot be combined with tools\",\"type\":\"invalid_request_error\"}}";
            send_http_response(fd, ctx->auth.enabled, "400 Bad Request", "application/json", err, strlen(err));
            goto done;
        }
        char *schema_str = NULL;
        if (rf_st == RF_JSON_SCHEMA_OK) {
            schema_str = malloc(rf_slen + 1);
            if (!schema_str) {
                const char *err = "{\"error\":{\"message\":\"Out of memory copying json_schema\",\"type\":\"server_error\"}}";
                send_http_response(fd, ctx->auth.enabled, "500 Internal Server Error", "application/json", err, strlen(err));
                goto done;
            }
            memcpy(schema_str, rf_sa, rf_slen);
            schema_str[rf_slen] = '\0';
        }
        // Fail fast with 400 Bad Request if client explicitly requested an invalid/unsupported json_schema
        if (schema_str && jko_validate_json_schema(schema_str) != 0) {
            free(schema_str);
            const char *err = "{\"error\":{\"message\":\"Invalid or unsupported json_schema\",\"type\":\"invalid_request_error\"}}";
            send_http_response(fd, ctx->auth.enabled, "400 Bad Request", "application/json", err, strlen(err));
            goto done;
        }
        bool json_mode = (!schema_str && rf_st == RF_JSON_OBJ && !has_tools);

        const jko_tokenizer_t *tok = jko_engine_get_tokenizer(ctx->eng);
        uint32_t mctx = jko_engine_max_ctx(ctx->eng);
        int tok_cap = (mctx > 16) ? (int)(mctx - 16) : 4096;
        http_tokvec_t tv = { .toks = valid_req ? malloc((size_t)tok_cap * sizeof(uint32_t)) : NULL, .len = 0, .cap = tok_cap };
        bool ok_fmt = false;
        if (valid_req && tok && tv.toks) {
            if (is_chat) {
                ok_fmt = build_prompt_tokens_from_messages(tok, body, jko_engine_is_inkling2(ctx->eng),
                                                           thinking, json_mode, &tv);
            } else {
                const char *pv = json_member(body, "prompt");
                const char *pe = (pv && *pv == '"') ? json_value_end(pv) : NULL;
                if (pe && pe > pv) {
                    size_t pcap = (size_t)(pe - pv) + 1;
                    char *pbuf = malloc(pcap);
                    if (pbuf) {
                        if (parse_json_str(pv, pbuf, pcap) && pbuf[0]) {
                            ok_fmt = tv_push_lit(&tv, tok, pbuf) && tv.len > 0 && tv.len <= tv.cap;
                        }
                        free(pbuf);
                    }
                }
            }
        }
        if (!ok_fmt) {
            free(tv.toks);
            free(schema_str);
            const char *err = "{\"error\":\"Invalid or empty messages array\"}";
            send_http_response(fd, ctx->auth.enabled, "400 Bad Request", "application/json", err, strlen(err));
            goto done;
        }

        jko_gen_stats_t st_init;
        jko_engine_get_stats(ctx->eng, &st_init);
        http_gen_cb_t cb = {
            .fd = fd, .stream = (stream && !has_tools), .model = st_init.model_name,
            .accum = NULL, .accum_len = 0, .accum_cap = 0, .n_stop = 0, .tail_len = 0,
            .json_mode = json_mode
        };
        jko_sample_params_t sp_req = {0};
        sp_req.temperature    = json_find_float(body, "temperature", 0.0f);
        sp_req.top_p          = json_find_float(body, "top_p", 1.0f);
        sp_req.min_p          = json_find_float(body, "min_p", 0.0f);
        sp_req.top_k          = json_find_int(body, "top_k", 40);
        sp_req.repeat_penalty = json_find_float(body, "repeat_penalty", 1.0f);
        int seed_i = json_find_int(body, "seed", 0);
        if (seed_i > 0) sp_req.seed = (uint64_t)seed_i;
        const char *sp = json_member(body, "stop");
        if (sp) {
            if (*sp == '"') {
                parse_json_str(sp, cb.stop_seqs[0], sizeof(cb.stop_seqs[0]));
                if (cb.stop_seqs[0][0]) cb.n_stop = 1;
            } else if (*sp == '[') {
                const char *sc = sp + 1;
                while (*sc && *sc != ']' && cb.n_stop < 4) {
                    while (*sc && *sc != '"' && *sc != ']') sc++;
                    if (*sc != '"') break;
                    sc = parse_json_str(sc, cb.stop_seqs[cb.n_stop], sizeof(cb.stop_seqs[0]));
                    if (cb.stop_seqs[cb.n_stop][0]) cb.n_stop++;
                }
            }
        }
        // Stage 11B: Optional OpenAI image_url data-URI extraction when --mmproj is attached!
        // Preprocess and validate combined prompt+vision capacity BEFORE sending SSE 200 OK headers.
        float *vis_embeds = NULL;
        uint32_t vis_n_toks = 0;
        const jko_vision_t *vis = jko_engine_get_vision(ctx->eng);
        if (vis) {
            const char *iu = strstr(body, "\"image_url\"");
            if (iu) {
                const char *up = strstr(iu, "\"url\"");
                const char *uq = up ? strchr(up + 5, '"') : NULL;
                bool img_ok = false;
                if (uq) {
                    char *b64 = malloc(2097152);
                    uint8_t *img_bytes = malloc(1572864);
                    if (b64 && img_bytes && parse_json_str(uq, b64, 2097152)) {
                        int dlen = jko_vision_decode_base64(b64, strlen(b64), img_bytes, 1572864);
                        uint32_t iw = 0, ih = 0;
                        uint8_t *rgb = NULL;
                        if (dlen > 0 && jko_vision_decode_image(img_bytes, (size_t)dlen, &iw, &ih, &rgb) == 0) {
                            if (jko_engine_encode_vision_rgb(ctx->eng, rgb, iw, ih, &vis_n_toks, &vis_embeds) == 0 &&
                                vis_embeds && vis_n_toks > 0) {
                                img_ok = true;
                            }
                            free(rgb);
                        }
                    }
                    free(b64);
                    free(img_bytes);
                }
                if (!img_ok || (uint64_t)tv.len + (uint64_t)vis_n_toks + 16ULL >= (uint64_t)mctx) {
                    free(vis_embeds);
                    free(tv.toks);
                    free(schema_str);
                    const char *err = "{\"error\":{\"message\":\"Invalid image_url or combined prompt+vision tokens exceed context limit\",\"type\":\"invalid_request_error\"}}";
                    send_http_response(fd, ctx->auth.enabled, "400 Bad Request", "application/json", err, strlen(err));
                    goto done;
                }
            }
        }

        if (jko_sock_disconnected(fd)) {
            free(vis_embeds);
            free(tv.toks);
            free(schema_str);
            goto done;
        }

        atomic_fetch_add(&ctx->requests_total, 1);

        if (stream) {
            char sse_hdr[256];
            int shn = snprintf(sse_hdr, sizeof(sse_hdr),
                               "HTTP/1.1 200 OK\r\n"
                               "Content-Type: text/event-stream\r\n"
                               "Cache-Control: no-cache\r\n"
                               "%s"
                               "Connection: close\r\n\r\n",
                               jko_cors_origin_hdr(ctx->auth.enabled));
            if (shn <= 0 || !send_all(fd, sse_hdr, (size_t)shn)) cb.client_disconnected = true;
        }
        if (cb.json_mode && !cb.client_disconnected) (void)http_token_cb("{", 0, &cb);

        // Bind json_schema, sample_params, vision embeddings, and stateless mode strictly per-request under engine lock
        jko_req_opts_t req_opts = {
            .sample_params = &sp_req,
            .json_schema   = schema_str,
            .vis_embeds    = vis_embeds,
            .vis_n_tokens  = vis_n_toks,
            .stateless     = stateless,
        };
        jko_gen_stats_t st = {0};
        int gen_rc = cb.client_disconnected ? 0 : jko_engine_submit_tokens_ex(
            ctx->eng, session_id[0] ? session_id : NULL,
            tv.toks, tv.len, max_toks, &req_opts,
            http_token_cb, &cb, &st);
        free(schema_str);
        free(vis_embeds);
        free(tv.toks);
        if (cb.client_disconnected) {
            free(cb.accum);
            goto done;
        }
        if (gen_rc < 0) {
            free(cb.accum);
            if (stream) {
                const char *sse_err = "data: {\"error\":{\"message\":\"Generation failed\",\"type\":\"server_error\"}}\n\n";
                send_all(fd, sse_err, strlen(sse_err));
            } else {
                const char *err = "{\"error\":{\"message\":\"Generation failed\",\"type\":\"server_error\"}}";
                send_http_response(fd, ctx->auth.enabled, "500 Internal Server Error", "application/json", err, strlen(err));
            }
            goto done;
        }
        append_telemetry_jsonl(ctx, &st, stream);
        double watts = st.watts;
        unsigned cached = st.prefix_cached_toks;
        if (cached > (unsigned)st.prompt_tokens) cached = (unsigned)st.prompt_tokens;
        char usage[192];
        snprintf(usage, sizeof(usage),
                 "{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                 "\"prompt_tokens_details\":{\"cached_tokens\":%u}}",
                 st.prompt_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens, cached);
        const char *reason = (!cb.stopped_by_cb && (st.generated_tokens >= max_toks || st.context_exhausted)) ? "length" : "stop";

        if (stream) {
            if (cb.utf8_len > 0) {
                cb.utf8_buf[cb.utf8_len] = '\0';
                char esc_rem[64];
                json_escape(esc_rem, sizeof(esc_rem), cb.utf8_buf);
                send_sse_content(fd, st.model_name, esc_rem);
                cb.utf8_len = 0;
            }
            int n_tc = 0;
            char *tc_json = (has_tools && cb.accum) ? extract_tool_calls_json(cb.accum, &n_tc) : NULL;
            if (has_tools && cb.accum) {
                if (n_tc > 0 && tc_json) {
                    size_t csz = strlen(tc_json) + 512;
                    char *tchunk = malloc(csz);
                    if (tchunk) {
                        int tn = snprintf(tchunk, csz,
                            "%s%s\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":%s},"
                            "\"finish_reason\":null}]}\n\n", SSE_PFX, st.model_name, tc_json);
                        if (tn > 0) send_all(fd, tchunk, (size_t)tn);
                        free(tchunk);
                    }
                } else {
                    size_t ecap = cb.accum_len * 2 + 64;
                    char *ea = malloc(ecap);
                    if (ea) {
                        json_escape(ea, ecap, cb.accum);
                        send_sse_content(fd, st.model_name, ea);
                        free(ea);
                    }
                }
            }
            free(tc_json);
            char fin[2048];
            int n = snprintf(fin, sizeof(fin),
                             "%s%s\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
                             "\"jaikooo_stats\":{\"prompt_tokens\":%d,\"generated_tokens\":%d,\"context_pos\":%u,\"prefix_cached_toks\":%u,"
                             "\"prefill_ms\":%.1f,\"decode_tps\":%.2f,\"gpu_ms\":%.2f,\"eff_gbs\":%.1f,"
                             "\"spec_al\":%.2f,\"dflash_draft_ms\":%.2f,\"dflash_inject_ms\":%.2f,"
                             "\"vram_gib\":%.2f,\"rss_mib\":%.1f,\"is_jko\":%s,\"dflash2\":%s,\"watts\":%.1f}}\n\n",
                             SSE_PFX, st.model_name, n_tc > 0 ? "tool_calls" : reason,
                             st.prompt_tokens, st.generated_tokens, st.context_pos, st.prefix_cached_toks,
                             st.prefill_ms, st.decode_tps, st.gpu_ms_per_tok, st.eff_gbs,
                             st.spec_accept_len, st.dflash_draft_ms, st.dflash_inject_ms,
                             st.vram_gib, st.rss_mib,
                             st.is_jko ? "true" : "false", st.dflash2_active ? "true" : "false",
                             watts > 0 ? watts : 0.0);
            if (n > 0 && (size_t)n < sizeof(fin)) send_all(fd, fin, (size_t)n);
            if (include_usage) {
                char model[sizeof(st.model_name) * 6 + 8];
                json_escape(model, sizeof(model), st.model_name);
                n = snprintf(fin, sizeof(fin),
                             "%s%s\",\"created\":%lld,\"choices\":[],\"usage\":%s}\n\n",
                             SSE_PFX, model, (long long)time(NULL), usage);
                if (n > 0 && (size_t)n < sizeof(fin)) send_all(fd, fin, (size_t)n);
            }
            send_all(fd, "data: [DONE]\n\n", sizeof("data: [DONE]\n\n") - 1);
        } else {
            const char *ans = cb.accum ? cb.accum : "";
            int n_tc = 0;
            char *tc_json = has_tools ? extract_tool_calls_json(ans, &n_tc) : NULL;
            // In json_object mode, strip accidental markdown ```json ... ``` fences cleanly
            char *trimmed = NULL;
            if (json_mode && n_tc == 0) {
                const char *jb = strchr(ans, '{');
                const char *je = jb ? find_json_balanced(jb, '{', '}') : NULL;
                if (jb && je) {
                    size_t jl = (size_t)(je - jb);
                    trimmed = malloc(jl + 1);
                    if (trimmed) { memcpy(trimmed, jb, jl); trimmed[jl] = '\0'; ans = trimmed; }
                }
            }
            size_t esc_cap = (strlen(ans) * 2) + 64;
            char *esc_ans = malloc(esc_cap);
            json_escape(esc_ans, esc_cap, ans);
            size_t resp_cap = strlen(esc_ans) + (tc_json ? strlen(tc_json) : 0) + 1280;
            char *resp = malloc(resp_cap);
            int n = snprintf(resp, resp_cap,
                             "{\"id\":\"chatcmpl-jko\",\"object\":\"chat.completion\",\"model\":\"%s\","
                             "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":%s%s%s},"
                             "\"finish_reason\":\"%s\"}],"
                             "\"usage\":%s,"
                             "\"jaikooo_stats\":{\"prefill_ms\":%.1f,\"decode_tps\":%.2f,\"gpu_ms\":%.2f,"
                             "\"eff_gbs\":%.1f,\"spec_al\":%.2f,\"dflash_draft_ms\":%.2f,\"dflash_inject_ms\":%.2f,"
                             "\"vram_gib\":%.2f,\"rss_mib\":%.1f,\"watts\":%.1f}}",
                             st.model_name, (n_tc && tc_json) ? "null,\"tool_calls\":" : "\"",
                             (n_tc && tc_json) ? tc_json : esc_ans, (n_tc && tc_json) ? "" : "\"",
                             (n_tc && tc_json) ? "tool_calls" : reason, usage,
                             st.prefill_ms, st.decode_tps, st.gpu_ms_per_tok, st.eff_gbs, st.spec_accept_len,
                             st.dflash_draft_ms, st.dflash_inject_ms, st.vram_gib, st.rss_mib, watts);
            send_http_response(fd, ctx->auth.enabled, "200 OK", "application/json", resp, (size_t)n);
            free(resp);
            free(esc_ans);
            free(tc_json);
            free(trimmed);
        }
        free(cb.accum);
    } else {
        const char *nf = "{\"error\":\"Not found\"}";
        send_http_response(fd, ctx->auth.enabled, "404 Not Found", "application/json", nf, strlen(nf));
    }

done:
    free(req);
    close(fd);
    srv_client_done(ctx);
    return NULL;
}

int jko_serve_http_validate_auth_file(const char *auth_token_file) {
    jko_auth_t tmp;
    int rc = jko_auth_load_file(&tmp, auth_token_file);
    jko_auth_clear(&tmp);
    return rc;
}

int jko_serve_http_ex(jko_engine_t *eng, const char *bind_addr, int port, const char *web_html, size_t web_html_len,
                      const char *telemetry_log_path, const char *auth_token_file, bool stateless) {
    atomic_store(&g_stop_server, 0);
    srv_ctx_t ctx = {
        .eng = eng, .web_html = web_html, .web_html_len = web_html_len,
        .telemetry_log_path = telemetry_log_path, .stateless = stateless
    };
    if (jko_auth_load_file(&ctx.auth, auth_token_file) != 0) {
        return 1;
    }
    pthread_mutex_init(&ctx.log_mu, NULL);
    pthread_mutex_init(&ctx.active_mu, NULL);
    pthread_cond_init(&ctx.active_cv, NULL);
    jko_sys_probe(&ctx.sys);

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) {
        perror("socket");
        jko_auth_clear(&ctx.auth);
        pthread_cond_destroy(&ctx.active_cv);
        pthread_mutex_destroy(&ctx.active_mu);
        pthread_mutex_destroy(&ctx.log_mu);
        return 1;
    }
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)port);
    if (!bind_addr || strcmp(bind_addr, "0.0.0.0") == 0) addr.sin_addr.s_addr = INADDR_ANY;
    else inet_pton(AF_INET, bind_addr, &addr.sin_addr);

    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        perror("bind");
        close(sfd);
        jko_auth_clear(&ctx.auth);
        pthread_cond_destroy(&ctx.active_cv);
        pthread_mutex_destroy(&ctx.active_mu);
        pthread_mutex_destroy(&ctx.log_mu);
        return 1;
    }
    if (listen(sfd, 32) < 0) {
        perror("listen");
        close(sfd);
        jko_auth_clear(&ctx.auth);
        pthread_cond_destroy(&ctx.active_cv);
        pthread_mutex_destroy(&ctx.active_mu);
        pthread_mutex_destroy(&ctx.log_mu);
        return 1;
    }
    if (port == 0) {
        socklen_t alen = sizeof(addr);
        if (getsockname(sfd, (struct sockaddr *)&addr, &alen) == 0) {
            port = (int)ntohs(addr.sin_port);
        }
    }
    atomic_store(&g_bound_port, port);

    struct sigaction sa = {0};
    sa.sa_handler = handle_sigint;
    sigaction(SIGINT,  &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    const char *ba = bind_addr ? bind_addr : "127.0.0.1";
    printf("[jaikooo] HTTP daemon LIVE on http://%s:%d (UI %.1f KB, /v1/chat/completions, /api/telemetry, auth=%s)\n",
           ba, port, (double)web_html_len / 1024.0, ctx.auth.enabled ? "bearer" : "off");
    fflush(stdout);

    while (!atomic_load(&g_stop_server)) {
        struct pollfd pfd = { .fd = sfd, .events = POLLIN, .revents = 0 };
        int pr = poll(&pfd, 1, 100);
        if (pr <= 0) {
            if (pr < 0 && errno != EINTR) break;
            continue;
        }
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        client_arg_t *ca = malloc(sizeof(*ca));
        if (!ca) { close(cfd); continue; }
        ca->ctx = &ctx;
        ca->fd  = cfd;
        pthread_mutex_lock(&ctx.active_mu);
        ctx.active_clients++;
        pthread_mutex_unlock(&ctx.active_mu);
        pthread_t th;
        if (pthread_create(&th, NULL, handle_client, ca) == 0) {
            pthread_detach(th);
        } else {
            srv_client_done(&ctx);
            free(ca);
            close(cfd);
        }
    }

    printf("\n[jaikooo] Shutting down HTTP daemon cleanly...\n");
    atomic_store(&g_bound_port, 0);
    close(sfd);
    // Drain ALL detached handlers before releasing stack-owned ctx, auth, or returning to caller
    pthread_mutex_lock(&ctx.active_mu);
    while (ctx.active_clients > 0) {
        pthread_cond_wait(&ctx.active_cv, &ctx.active_mu);
    }
    pthread_mutex_unlock(&ctx.active_mu);
    jko_auth_clear(&ctx.auth);
    pthread_cond_destroy(&ctx.active_cv);
    pthread_mutex_destroy(&ctx.active_mu);
    pthread_mutex_destroy(&ctx.log_mu);
    return 0;
}

int jko_serve_http(jko_engine_t *eng, const char *bind_addr, int port, const char *web_html, size_t web_html_len, const char *telemetry_log_path) {
    return jko_serve_http_ex(eng, bind_addr, port, web_html, web_html_len, telemetry_log_path, NULL, false);
}
