// jaikooo-nano — Production OpenAI-Compatible HTTP/SSE Server for Mistral 5 Nano
// Native Mistral Tekken control-token template, raw tok_id-driven [THINK]/[TOOL_CALLS]/[ARGS]
// streaming state machine, longest-common-prefix rolling checkpoint cache, and JSONL telemetry.
// Ninmu Labs — MIT License

#include "nano_engine.h"
#include "../jaikooo.h"
#include "../server/jko_auth.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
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

// Mistral 5 Nano Tekken control token IDs (verified from GGUF vocab 0..37)
enum {
    TOK_BOS            = 1,
    TOK_EOS            = 2,
    TOK_INST_OPEN      = 3,
    TOK_INST_CLOSE     = 4,
    TOK_AVAIL_TOOLS_O  = 5,
    TOK_AVAIL_TOOLS_C  = 6,
    TOK_TOOL_RES_O     = 7,
    TOK_TOOL_RES_C     = 8,
    TOK_TOOL_CALLS     = 9,
    TOK_SYS_OPEN       = 17,
    TOK_SYS_CLOSE      = 18,
    TOK_ARGS           = 32,
    TOK_THINK_OPEN     = 34,
    TOK_THINK_CLOSE    = 35,
    TOK_SETTINGS_OPEN  = 36,
    TOK_SETTINGS_CLOSE = 37,
};

static _Atomic sig_atomic_t g_nano_stop = 0;
static _Atomic sig_atomic_t g_nano_cancel = 0;
static _Atomic int g_nano_bound_port = 0;

static void nano_on_sig(int s) {
    (void)s;
    atomic_store_explicit(&g_nano_stop, 1, memory_order_relaxed);
}

int nano_serve_http_bound_port(void) {
    return atomic_load(&g_nano_bound_port);
}

void nano_serve_http_stop(void) {
    atomic_store(&g_nano_stop, 1);
}

// ---------- Dynamic String Buffer & Token Vector ----------

typedef struct { char *data; size_t len, cap; bool err; } sbuf_t;

static void sbuf_free(sbuf_t *b) { free(b->data); b->data = NULL; b->len = b->cap = 0; b->err = false; }

static bool sbuf_reserve(sbuf_t *b, size_t extra) {
    if (b->err) return false;
    if (b->len + extra + 1 <= b->cap) return true;
    size_t ncap = b->cap ? b->cap * 2 : 256;
    while (ncap < b->len + extra + 1) ncap *= 2;
    char *nd = realloc(b->data, ncap);
    if (!nd) { b->err = true; return false; }
    b->data = nd; b->cap = ncap;
    return true;
}

static bool sbuf_append(sbuf_t *b, const char *s, size_t n) {
    if (!sbuf_reserve(b, n)) return false;
    if (n) memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return true;
}

static bool sbuf_appends(sbuf_t *b, const char *s) { return sbuf_append(b, s, strlen(s)); }

static bool sbuf_append_json_esc(sbuf_t *b, const char *s, size_t len) {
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
    va_start(ap, fmt); va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) { va_end(ap2); return false; }
    if (!sbuf_reserve(b, (size_t)need)) { va_end(ap2); return false; }
    vsnprintf(b->data + b->len, b->cap - b->len, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)need;
    return true;
}

typedef struct { uint32_t *toks; uint32_t len, cap; bool err; bool oom; } tokvec_t;

static void tv_push(tokvec_t *tv, uint32_t id) {
    if (!tv->toks || tv->err || tv->len >= tv->cap) { tv->err = true; return; }
    tv->toks[tv->len++] = id;
}

static void tv_push_plain(tokvec_t *tv, const nano_engine_t *e, const char *txt) {
    if (!txt || !*txt) return;
    if (!tv->toks || tv->err || tv->len >= tv->cap) { tv->err = true; return; }
    int rem = (int)(tv->cap - tv->len);
    int n = nano_encode_plain(e, txt, tv->toks + tv->len, rem);
    if (n < 0) { tv->err = true; return; }
    tv->len += (uint32_t)n;
}

static bool send_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        struct pollfd pfd = { .fd = fd, .events = POLLOUT };
        int pr = poll(&pfd, 1, 200);
        if (pr == 0) {
            if (atomic_load_explicit(&g_nano_stop, memory_order_relaxed)) return false;
            continue;
        }
        if (pr < 0) {
            if (errno == EINTR) {
                if (atomic_load_explicit(&g_nano_stop, memory_order_relaxed)) return false;
                continue;
            }
            return false;
        }
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
        ssize_t w = send(fd, buf + off, len - off, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (w > 0) {
            off += (size_t)w;
        } else if (w < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (atomic_load_explicit(&g_nano_stop, memory_order_relaxed)) return false;
            continue;
        } else {
            return false;
        }
    }
    return true;
}

// ---------- Minimal Strict JSON Parser Helpers ----------

static const char *skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

static const char *json_skip_val(const char *p) {
    p = skip_ws(p);
    if (!*p) return NULL;
    if (*p == '"') {
        for (p++; *p; p++) {
            if (*p == '\\' && p[1]) { p++; continue; }
            if (*p == '"') return p + 1;
        }
        return NULL;
    }
    if (*p == '{' || *p == '[') {
        char o = *p, c = (o == '{') ? '}' : ']';
        int depth = 1;
        bool ins = false;
        for (p++; *p && depth > 0; p++) {
            if (*p == '\\' && ins && p[1]) { p++; continue; }
            if (*p == '"') ins = !ins;
            else if (!ins) { if (*p == o) depth++; else if (*p == c) depth--; }
        }
        return (depth == 0) ? p : NULL;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
    return p;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static const char *json_parse_str(const char *p, sbuf_t *out) {
    p = skip_ws(p);
    if (*p != '"') return NULL;
    p++;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            char ch = *p++;
            if      (ch == 'n')  sbuf_append(out, "\n", 1);
            else if (ch == 'r')  sbuf_append(out, "\r", 1);
            else if (ch == 't')  sbuf_append(out, "\t", 1);
            else if (ch == 'b')  sbuf_append(out, "\b", 1);
            else if (ch == 'f')  sbuf_append(out, "\f", 1);
            else if (ch == '"' || ch == '\\' || ch == '/') sbuf_append(out, &ch, 1);
            else if (ch == 'u' && p[0] && p[1] && p[2] && p[3]) {
                int h0 = hex_val(p[0]), h1 = hex_val(p[1]), h2 = hex_val(p[2]), h3 = hex_val(p[3]);
                if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
                    uint32_t cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                    p += 4;
                    // Handle UTF-16 surrogate pair
                    if (cp >= 0xD800 && cp <= 0xDBFF && p[0] == '\\' && p[1] == 'u' && p[2] && p[3] && p[4] && p[5]) {
                        int l0 = hex_val(p[2]), l1 = hex_val(p[3]), l2 = hex_val(p[4]), l3 = hex_val(p[5]);
                        if (l0 >= 0 && l1 >= 0 && l2 >= 0 && l3 >= 0) {
                            uint32_t lo = (uint32_t)((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                p += 6;
                            }
                        }
                    }
                    char u8[4]; int un = 0;
                    if (cp < 0x80)       { u8[0] = (char)cp; un = 1; }
                    else if (cp < 0x800) { u8[0] = (char)(0xC0 | (cp >> 6)); u8[1] = (char)(0x80 | (cp & 0x3F)); un = 2; }
                    else if (cp < 0x10000) { u8[0] = (char)(0xE0 | (cp >> 12)); u8[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); u8[2] = (char)(0x80 | (cp & 0x3F)); un = 3; }
                    else { u8[0] = (char)(0xF0 | (cp >> 18)); u8[1] = (char)(0x80 | ((cp >> 12) & 0x3F)); u8[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); u8[3] = (char)(0x80 | (cp & 0x3F)); un = 4; }
                    sbuf_append(out, u8, (size_t)un);
                }
            } else sbuf_append(out, &ch, 1);
        } else {
            const char *s = p;
            while (*p && *p != '"' && *p != '\\') p++;
            sbuf_append(out, s, (size_t)(p - s));
        }
    }
    return (*p == '"') ? p + 1 : NULL;
}

// Zero-allocation JSON object key comparator (no heap allocs -> cannot fail on OOM)
static const char *json_parse_key_stack(const char *p, char *buf, size_t cap, size_t *out_len, bool *overflow) {
    *out_len = 0;
    *overflow = false;
    p = skip_ws(p);
    if (!p || *p != '"') return NULL;
    p++;
    while (*p && *p != '"') {
        char ch = *p++;
        if (ch == '\\') {
            if (!*p) return NULL;
            char e = *p++;
            if      (e == '"')  ch = '"';
            else if (e == '\\') ch = '\\';
            else if (e == '/')  ch = '/';
            else if (e == 'n')  ch = '\n';
            else if (e == 'r')  ch = '\r';
            else if (e == 't')  ch = '\t';
            else if (e == 'b')  ch = '\b';
            else if (e == 'f')  ch = '\f';
            else if (e == 'u') {
                unsigned v = 0;
                for (int i = 0; i < 4 && *p; i++) {
                    char h = *p++;
                    v <<= 4;
                    if (h >= '0' && h <= '9') v |= (unsigned)(h - '0');
                    else if (h >= 'a' && h <= 'f') v |= (unsigned)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') v |= (unsigned)(h - 'A' + 10);
                }
                if (v < 0x80u) ch = (char)v;
                else { *overflow = true; continue; }
            } else ch = e;
        }
        if (*out_len < cap) buf[(*out_len)++] = ch;
        else *overflow = true;
    }
    return (*p == '"') ? p + 1 : NULL;
}

// Find a top-level field value inside a JSON object `{...}` (zero heap allocations)
static const char *json_obj_get(const char *obj, const char *key) {
    const char *p = skip_ws(obj);
    if (!p || *p != '{') return NULL;
    p = skip_ws(p + 1);
    size_t klen = strlen(key);
    while (*p && *p != '}') {
        if (*p != '"') break;
        char kbuf[128];
        size_t kl = 0;
        bool kov = false;
        const char *after_k = json_parse_key_stack(p, kbuf, sizeof(kbuf), &kl, &kov);
        if (!after_k) return NULL;
        p = skip_ws(after_k);
        if (*p != ':') return NULL;
        p = skip_ws(p + 1);
        if (!kov && kl == klen && memcmp(kbuf, key, klen) == 0) return p;
        p = json_skip_val(p);
        if (!p) return NULL;
        p = skip_ws(p);
        if (*p == ',') p = skip_ws(p + 1);
    }
    return NULL;
}

// ---------- Exact Generated Token-ID Replay Cache (100% KV/GDP Reuse Across Turns) ----------

#define NANO_TC_CACHE_CAP   64
#define NANO_TXT_CACHE_CAP  16
#define NANO_MAX_TCS        64

typedef struct {
    char      id[40];
    char      name[64];
    char     *raw_args;
    uint32_t *toks;     // exact emitted tok_ids (name + TOK_ARGS + args)
    uint32_t  n_toks;
} tc_raw_entry_t;

typedef struct {
    char     *text;
    size_t    text_len;
    uint32_t *toks;
    uint32_t  n_toks;
} txt_tok_entry_t;

typedef struct {
    nano_engine_t  *e;
    pthread_mutex_t eng_mu;
    uint64_t        req_seq;
    const char     *telem_path;
    tc_raw_entry_t  tc_cache[NANO_TC_CACHE_CAP];
    uint32_t        tc_head;
    txt_tok_entry_t txt_cache[NANO_TXT_CACHE_CAP];
    uint32_t        txt_head;
    nano_stats_t    last_st;
    uint64_t        tot_prompt_toks;
    uint64_t        tot_cached_toks;
    jko_auth_t      auth;
    bool            stateless;
    pthread_mutex_t active_mu;
    pthread_cond_t  active_cv;
    uint32_t        active_conns;
} nano_srv_t;

static void nano_conn_done(nano_srv_t *srv) {
    pthread_mutex_lock(&srv->active_mu);
    if (srv->active_conns > 0) srv->active_conns--;
    if (srv->active_conns == 0) pthread_cond_broadcast(&srv->active_cv);
    pthread_mutex_unlock(&srv->active_mu);
}

static void tc_cache_clear(nano_srv_t *srv) {
    for (int i = 0; i < NANO_TC_CACHE_CAP; i++) {
        free(srv->tc_cache[i].raw_args);
        free(srv->tc_cache[i].toks);
        srv->tc_cache[i].raw_args = NULL;
        srv->tc_cache[i].toks = NULL;
        srv->tc_cache[i].n_toks = 0;
        srv->tc_cache[i].id[0] = '\0';
        srv->tc_cache[i].name[0] = '\0';
    }
    srv->tc_head = 0;
    for (int i = 0; i < NANO_TXT_CACHE_CAP; i++) {
        free(srv->txt_cache[i].text);
        free(srv->txt_cache[i].toks);
        srv->txt_cache[i].text = NULL;
        srv->txt_cache[i].toks = NULL;
        srv->txt_cache[i].text_len = 0;
        srv->txt_cache[i].n_toks = 0;
    }
    srv->txt_head = 0;
}

static void tc_cache_put(nano_srv_t *srv, const char *id, const char *name, const char *raw_args,
                         const uint32_t *toks, uint32_t n_toks) {
    if (!srv || !id || !*id || !name || !raw_args || !toks || n_toks == 0) return;
    uint32_t idx = srv->tc_head++ % NANO_TC_CACHE_CAP;
    free(srv->tc_cache[idx].raw_args);
    free(srv->tc_cache[idx].toks);
    snprintf(srv->tc_cache[idx].id, sizeof(srv->tc_cache[idx].id), "%s", id);
    snprintf(srv->tc_cache[idx].name, sizeof(srv->tc_cache[idx].name), "%s", name);
    srv->tc_cache[idx].raw_args = strdup(raw_args);
    srv->tc_cache[idx].toks = malloc((size_t)n_toks * sizeof(uint32_t));
    if (srv->tc_cache[idx].toks) {
        memcpy(srv->tc_cache[idx].toks, toks, (size_t)n_toks * sizeof(uint32_t));
        srv->tc_cache[idx].n_toks = n_toks;
    } else {
        srv->tc_cache[idx].n_toks = 0;
    }
}

static void txt_cache_put(nano_srv_t *srv, const char *text, size_t text_len,
                          const uint32_t *toks, uint32_t n_toks) {
    if (!srv || !text || text_len == 0 || !toks || n_toks == 0) return;
    uint32_t idx = srv->txt_head++ % NANO_TXT_CACHE_CAP;
    free(srv->txt_cache[idx].text);
    free(srv->txt_cache[idx].toks);
    srv->txt_cache[idx].text = malloc(text_len + 1);
    srv->txt_cache[idx].toks = malloc((size_t)n_toks * sizeof(uint32_t));
    if (srv->txt_cache[idx].text && srv->txt_cache[idx].toks) {
        memcpy(srv->txt_cache[idx].text, text, text_len);
        srv->txt_cache[idx].text[text_len] = '\0';
        srv->txt_cache[idx].text_len = text_len;
        memcpy(srv->txt_cache[idx].toks, toks, (size_t)n_toks * sizeof(uint32_t));
        srv->txt_cache[idx].n_toks = n_toks;
    } else {
        free(srv->txt_cache[idx].text); free(srv->txt_cache[idx].toks);
        srv->txt_cache[idx].text = NULL; srv->txt_cache[idx].toks = NULL;
        srv->txt_cache[idx].text_len = 0; srv->txt_cache[idx].n_toks = 0;
    }
}

// Compare two JSON strings ignoring ASCII whitespace outside quoted string literals.
static bool json_ws_equiv(const char *a, const char *b) {
    if (!a || !b) return false;
    bool ina = false, inb = false;
    for (;;) {
        if (!ina) while (*a == ' ' || *a == '\t' || *a == '\r' || *a == '\n') a++;
        if (!inb) while (*b == ' ' || *b == '\t' || *b == '\r' || *b == '\n') b++;
        if (*a != *b) return false;
        if (*a == '\0') return true;
        if (*a == '\\' && ina && a[1] && b[1]) {
            a++; b++;
            if (*a != *b) return false;
        } else if (*a == '"') {
            ina = !ina;
            inb = !inb;
        }
        a++; b++;
    }
}

static const tc_raw_entry_t *tc_cache_lookup(const nano_srv_t *srv, const char *id, const char *name, const char *fargs) {
    if (!srv || !id || !*id || !name || !fargs) return NULL;
    for (int i = 0; i < NANO_TC_CACHE_CAP; i++) {
        const tc_raw_entry_t *en = &srv->tc_cache[i];
        if (en->raw_args && en->toks && en->n_toks > 0 &&
            strcmp(en->id, id) == 0 && strcmp(en->name, name) == 0) {
            if (json_ws_equiv(en->raw_args, fargs)) return en;
        }
    }
    return NULL;
}

static const txt_tok_entry_t *txt_cache_lookup(const nano_srv_t *srv, const char *text, size_t text_len) {
    if (!srv || !text || text_len == 0) return NULL;
    for (int i = 0; i < NANO_TXT_CACHE_CAP; i++) {
        const txt_tok_entry_t *en = &srv->txt_cache[i];
        if (en->text && en->toks && en->n_toks > 0 &&
            en->text_len == text_len && memcmp(en->text, text, text_len) == 0) {
            return en;
        }
    }
    return NULL;
}

static bool json_extract_content(const char *val, sbuf_t *out, sbuf_t *out_thinking) {
    val = skip_ws(val);
    if (!val) return false;
    if (*val == '"') return json_parse_str(val, out) != NULL;
    if (*val == '[') {
        const char *p = skip_ws(val + 1);
        while (*p && *p != ']') {
            if (*p == '{') {
                const char *tv = json_obj_get(p, "text");
                if (tv && *tv == '"') {
                    json_parse_str(tv, out);
                } else if (out_thinking) {
                    const char *th = json_obj_get(p, "thinking");
                    if (th && *th == '"') json_parse_str(th, out_thinking);
                }
            }
            p = json_skip_val(p);
            if (!p) break;
            p = skip_ws(p);
            if (*p == ',') p = skip_ws(p + 1);
        }
        return true;
    }
    return false;
}

// ---------- Native Mistral 5 Nano Chat Template -> Exact Token Vector ----------

typedef struct {
    char  *role;
    sbuf_t content;
    sbuf_t reasoning;
    sbuf_t tool_call_id;
    const char *tool_calls_raw; // slice pointing inside request JSON
} parsed_msg_t;

static void append_tools_json(const char *tools_arr, sbuf_t *out) {
    // Reformat OpenAI tools[] -> Mistral [AVAILABLE_TOOLS][{"type": "function", "function": {...}}, ...]
    sbuf_appends(out, "[");
    const char *p = skip_ws(tools_arr);
    if (*p != '[') { sbuf_appends(out, "]"); return; }
    p = skip_ws(p + 1);
    bool first = true;
    while (*p && *p != ']') {
        const char *end = json_skip_val(p);
        if (!end) break;
        if (*p == '{') {
            const char *fn = json_obj_get(p, "function");
            if (fn && *fn == '{') {
                if (!first) sbuf_appends(out, ", ");
                first = false;
                sbuf_t name = {0}, desc = {0};
                const char *nv = json_obj_get(fn, "name");
                const char *dv = json_obj_get(fn, "description");
                const char *pv = json_obj_get(fn, "parameters");
                if (nv) json_parse_str(nv, &name);
                if (dv) json_parse_str(dv, &desc);
                if (name.err || desc.err) {
                    out->err = true;
                    sbuf_free(&name); sbuf_free(&desc);
                    return;
                }
                sbuf_appends(out, "{\"type\": \"function\", \"function\": {\"name\": \"");
                if (name.data) sbuf_append_json_esc(out, name.data, name.len);
                sbuf_appends(out, "\", \"description\": \"");
                if (desc.data) sbuf_append_json_esc(out, desc.data, desc.len);
                sbuf_appends(out, "\", \"parameters\": ");
                if (pv) {
                    const char *pe = json_skip_val(pv);
                    if (pe && pe > pv) sbuf_append(out, pv, (size_t)(pe - pv));
                    else sbuf_appends(out, "{}");
                } else {
                    sbuf_appends(out, "{}");
                }
                sbuf_appends(out, "}}");
                sbuf_free(&name); sbuf_free(&desc);
            }
        }
        p = skip_ws(end);
        if (*p == ',') p = skip_ws(p + 1);
    }
    sbuf_appends(out, "]");
}

static void build_mistral_tokens(
    const nano_srv_t *srv, const nano_engine_t *e, const char *body,
    bool enable_thinking, const char *effort,
    tokvec_t *tv, uint32_t *out_ckpt_hint)
{
    *out_ckpt_hint = 0;
    tv_push(tv, TOK_BOS);

    const char *tools_v = json_obj_get(body, "tools");
    bool has_tools = (tools_v && *skip_ws(tools_v) == '[' && *skip_ws(skip_ws(tools_v) + 1) != ']');

    const char *msgs_v = json_obj_get(body, "messages");
    if (!msgs_v || *skip_ws(msgs_v) != '[') {
        // Fallback: /v1/completions with "prompt"
        sbuf_t pr = {0};
        const char *pv = json_obj_get(body, "prompt");
        if (pv) json_parse_str(pv, &pr);
        if (pr.err) { tv->oom = tv->err = true; sbuf_free(&pr); return; }
        tv_push(tv, TOK_SETTINGS_OPEN);
        char set_j[96];
        snprintf(set_j, sizeof(set_j), "{\"reasoning_effort\": \"%s\"}", effort);
        tv_push_plain(tv, e, set_j);
        tv_push(tv, TOK_SETTINGS_CLOSE);
        tv_push(tv, TOK_INST_OPEN);
        if (pr.data) tv_push_plain(tv, e, pr.data);
        tv_push(tv, TOK_INST_CLOSE);
        if (!enable_thinking) { tv_push(tv, TOK_THINK_OPEN); tv_push(tv, TOK_THINK_CLOSE); }
        sbuf_free(&pr);
        return;
    }

    // Parse all messages first so consecutive role merging matches the Jinja template!
    parsed_msg_t *msgs = NULL;
    int n_msgs = 0, mcap = 0;
    const char *p = skip_ws(skip_ws(msgs_v) + 1);
    while (*p && *p != ']') {
        const char *end = json_skip_val(p);
        if (!end) break;
        if (*p == '{') {
            if (n_msgs >= mcap) {
                int ncap = mcap ? mcap * 2 : 16;
                parsed_msg_t *nm = realloc(msgs, (size_t)ncap * sizeof(parsed_msg_t));
                if (!nm) { tv->oom = tv->err = true; break; }
                msgs = nm;
                mcap = ncap;
            }
            parsed_msg_t *m = &msgs[n_msgs++];
            memset(m, 0, sizeof(*m));
            sbuf_t rs = {0};
            const char *rv = json_obj_get(p, "role");
            if (rv) json_parse_str(rv, &rs);
            if (rs.err) { sbuf_free(&rs); tv->oom = tv->err = true; break; }
            m->role = rs.data ? rs.data : strdup("user");
            if (!m->role) { tv->oom = tv->err = true; break; }
            const char *cv = json_obj_get(p, "content");
            const char *rc = json_obj_get(p, "reasoning_content");
            if (rc && *skip_ws(rc) == '"') json_parse_str(rc, &m->reasoning);
            if (cv) json_extract_content(cv, &m->content,
                (strcmp(m->role, "assistant") == 0 && m->reasoning.len == 0) ? &m->reasoning : NULL);
            const char *tcid = json_obj_get(p, "tool_call_id");
            if (tcid && *skip_ws(tcid) == '"') json_parse_str(tcid, &m->tool_call_id);
            if (m->content.err || m->reasoning.err || m->tool_call_id.err) {
                tv->oom = tv->err = true;
                break;
            }
            m->tool_calls_raw = json_obj_get(p, "tool_calls");
        }
        p = skip_ws(end);
        if (*p == ',') p = skip_ws(p + 1);
    }

    bool first_user = true;
    for (int i = 0; i < n_msgs && !tv->err; i++) {
        parsed_msg_t *m = &msgs[i];
        bool is_first_of_role = (i == 0 || strcmp(msgs[i - 1].role, m->role) != 0);
        bool is_last_of_role  = (i + 1 == n_msgs || strcmp(msgs[i + 1].role, m->role) != 0);

        if (strcmp(m->role, "system") == 0 || strcmp(m->role, "developer") == 0) {
            tv_push(tv, TOK_SYS_OPEN);
            if (m->content.data && m->content.len) tv_push_plain(tv, e, m->content.data);
            tv_push(tv, TOK_SYS_CLOSE);
            // Pin checkpoint hint right after system prompt (even before tools/user) if no tools!
            if (!has_tools && *out_ckpt_hint == 0 && tv->len >= 64) *out_ckpt_hint = tv->len;
        } else if (strcmp(m->role, "user") == 0) {
            if (first_user) {
                first_user = false;
                if (has_tools) {
                    sbuf_t tj = {0};
                    append_tools_json(tools_v, &tj);
                    if (tj.err) { tv->oom = tv->err = true; sbuf_free(&tj); break; }
                    tv_push(tv, TOK_AVAIL_TOOLS_O);
                    if (tj.data) tv_push_plain(tv, e, tj.data);
                    tv_push(tv, TOK_AVAIL_TOOLS_C);
                    sbuf_free(&tj);
                }
                char set_j[96];
                snprintf(set_j, sizeof(set_j), "{\"reasoning_effort\": \"%s\"}", effort);
                tv_push(tv, TOK_SETTINGS_OPEN);
                tv_push_plain(tv, e, set_j);
                tv_push(tv, TOK_SETTINGS_CLOSE);
                // Pin checkpoint right before the first [INST] so shared system+tools prefixes cache 100%!
                if (tv->len >= 64) *out_ckpt_hint = tv->len;
            }
            if (is_first_of_role) tv_push(tv, TOK_INST_OPEN);
            else if (m->content.len) tv_push_plain(tv, e, "\n\n");
            if (m->content.data && m->content.len) tv_push_plain(tv, e, m->content.data);
            if (is_last_of_role) tv_push(tv, TOK_INST_CLOSE);
        } else if (strcmp(m->role, "assistant") == 0) {
            if (m->reasoning.data && m->reasoning.len) {
                tv_push(tv, TOK_THINK_OPEN);
                tv_push_plain(tv, e, m->reasoning.data);
                tv_push(tv, TOK_THINK_CLOSE);
            } else if (!enable_thinking) {
                // Symmetric empty [THINK][/THINK] guarantees 100% prefix-cache hit across multi-turn turns!
                tv_push(tv, TOK_THINK_OPEN);
                tv_push(tv, TOK_THINK_CLOSE);
            }
            if (m->content.data && m->content.len) {
                const txt_tok_entry_t *te = txt_cache_lookup(srv, m->content.data, m->content.len);
                if (te) {
                    for (uint32_t k = 0; k < te->n_toks; k++) tv_push(tv, te->toks[k]);
                } else {
                    tv_push_plain(tv, e, m->content.data);
                }
            }
            if (m->tool_calls_raw && *skip_ws(m->tool_calls_raw) == '[') {
                const char *tp = skip_ws(skip_ws(m->tool_calls_raw) + 1);
                while (*tp && *tp != ']') {
                    const char *te = json_skip_val(tp);
                    if (!te) break;
                    if (*tp == '{') {
                        const char *fn = json_obj_get(tp, "function");
                        if (fn && *fn == '{') {
                            sbuf_t fid = {0}, fname = {0}, fargs = {0};
                            const char *iv = json_obj_get(tp, "id");
                            const char *nv = json_obj_get(fn, "name");
                            const char *av = json_obj_get(fn, "arguments");
                            if (iv && *skip_ws(iv) == '"') json_parse_str(iv, &fid);
                            if (nv) json_parse_str(nv, &fname);
                            if (av) {
                                av = skip_ws(av);
                                if (*av == '"') json_parse_str(av, &fargs);
                                else {
                                    const char *ae = json_skip_val(av);
                                    if (ae && ae > av) sbuf_append(&fargs, av, (size_t)(ae - av));
                                }
                            }
                            if (fid.err || fname.err || fargs.err) {
                                tv->oom = tv->err = true;
                                sbuf_free(&fid); sbuf_free(&fname); sbuf_free(&fargs);
                                break;
                            }
                            const char *args_str = (fargs.data && fargs.len) ? fargs.data : "{}";
                            const tc_raw_entry_t *ce = tc_cache_lookup(srv, fid.data, fname.data, args_str);
                            tv_push(tv, TOK_TOOL_CALLS);
                            if (ce) {
                                for (uint32_t k = 0; k < ce->n_toks; k++) tv_push(tv, ce->toks[k]);
                            } else {
                                if (fname.data) tv_push_plain(tv, e, fname.data);
                                tv_push(tv, TOK_ARGS);
                                tv_push_plain(tv, e, args_str);
                            }
                            sbuf_free(&fid); sbuf_free(&fname); sbuf_free(&fargs);
                        }
                    }
                    tp = skip_ws(te);
                    if (*tp == ',') tp = skip_ws(tp + 1);
                }
            }
            if (is_last_of_role) tv_push(tv, TOK_EOS);
        } else if (strcmp(m->role, "tool") == 0) {
            tv_push(tv, TOK_TOOL_RES_O);
            if (m->content.data && m->content.len) tv_push_plain(tv, e, m->content.data);
            tv_push(tv, TOK_TOOL_RES_C);
        }
    }

    if (!enable_thinking) {
        tv_push(tv, TOK_THINK_OPEN);
        tv_push(tv, TOK_THINK_CLOSE);
    }

    for (int i = 0; i < n_msgs; i++) {
        free(msgs[i].role);
        sbuf_free(&msgs[i].content);
        sbuf_free(&msgs[i].reasoning);
        sbuf_free(&msgs[i].tool_call_id);
    }
    free(msgs);
}

// ---------- Raw Token-ID Driven Streaming State Machine ----------

enum {
    PST_CONTENT = 0,
    PST_THINK   = 1,
    PST_TC_NAME = 2,
    PST_TC_ARGS = 3,
};

typedef struct { uint32_t *data; uint32_t len, cap; } u32buf_t;

static void u32buf_free(u32buf_t *b) { free(b->data); b->data = NULL; b->len = b->cap = 0; }

static void u32buf_push(u32buf_t *b, uint32_t v) {
    if (b->len >= b->cap) {
        uint32_t ncap = b->cap ? b->cap * 2 : 64;
        uint32_t *nd = realloc(b->data, (size_t)ncap * sizeof(uint32_t));
        if (!nd) return;
        b->data = nd; b->cap = ncap;
    }
    b->data[b->len++] = v;
}

typedef struct {
    char     id[40];
    sbuf_t   name;
    sbuf_t   args;
    u32buf_t toks; // exact emitted tok_ids: name_toks + TOK_ARGS + arg_toks
} emitted_tc_t;

typedef struct {
    int          fd;
    bool         stream;
    long         created;
    char         req_id[48];
    const char  *model_id;
    int          state;
    bool         client_alive;
    uint64_t     t_req0_ns;
    uint64_t     t_first_tok_ns;
    sbuf_t       content;
    u32buf_t     content_toks;
    sbuf_t       reasoning;
    emitted_tc_t tcs[NANO_MAX_TCS];
    int          n_tcs;
    int          cur_tc;
    sbuf_t       pending_name;
    u32buf_t     pending_name_toks;
    unsigned char u8[8];
    size_t        u8_len;
    int           u8_state;
    int           u8_tc;
} stream_ctx_t;

static bool sse_emit_delta(stream_ctx_t *c, const char *field, const char *txt, size_t len) {
    if (!txt || len == 0 || !c->client_alive) return c->client_alive;
    sbuf_t pkt = {0};
    sbuf_appendf(&pkt, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                       "\"choices\":[{\"index\":0,\"delta\":{\"%s\":\"",
                 c->req_id, c->created, c->model_id, field);
    sbuf_append_json_esc(&pkt, txt, len);
    sbuf_appends(&pkt, "\"},\"finish_reason\":null}]}\n\n");
    bool ok = send_all(c->fd, pkt.data, pkt.len);
    sbuf_free(&pkt);
    if (!ok) c->client_alive = false;
    return ok;
}

static bool sse_emit_tc_start(stream_ctx_t *c, int idx, const char *tc_id, const char *name) {
    if (!c->client_alive) return false;
    sbuf_t pkt = {0};
    sbuf_appendf(&pkt, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                       "\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":\"%s\","
                       "\"type\":\"function\",\"function\":{\"name\":\"",
                 c->req_id, c->created, c->model_id, idx, tc_id);
    sbuf_append_json_esc(&pkt, name, strlen(name));
    sbuf_appends(&pkt, "\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n");
    bool ok = send_all(c->fd, pkt.data, pkt.len);
    sbuf_free(&pkt);
    if (!ok) c->client_alive = false;
    return ok;
}

static bool sse_emit_tc_args(stream_ctx_t *c, int idx, const char *txt, size_t len) {
    if (!txt || len == 0 || !c->client_alive) return c->client_alive;
    sbuf_t pkt = {0};
    sbuf_appendf(&pkt, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                       "\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,"
                       "\"function\":{\"arguments\":\"",
                 c->req_id, c->created, c->model_id, idx);
    sbuf_append_json_esc(&pkt, txt, len);
    sbuf_appends(&pkt, "\"}}]},\"finish_reason\":null}]}\n\n");
    bool ok = send_all(c->fd, pkt.data, pkt.len);
    sbuf_free(&pkt);
    if (!ok) c->client_alive = false;
    return ok;
}

static bool sse_emit_for_state(stream_ctx_t *c, int st, int tc_idx, const char *txt, size_t len) {
    if (len == 0 || !c->stream) return c->client_alive;
    if (st == PST_THINK) return sse_emit_delta(c, "reasoning_content", txt, len);
    if (st == PST_TC_ARGS) {
        if (tc_idx >= 0 && tc_idx < c->n_tcs) return sse_emit_tc_args(c, tc_idx, txt, len);
        return c->client_alive;
    }
    return sse_emit_delta(c, "content", txt, len);
}

static size_t utf8_complete_prefix(const unsigned char *buf, size_t len) {
    size_t i = 0;
    while (i < len) {
        unsigned char b = buf[i];
        size_t need = 1;
        if (b < 0x80) need = 1;
        else if ((b & 0xE0) == 0xC0) need = 2;
        else if ((b & 0xF0) == 0xE0) need = 3;
        else if ((b & 0xF8) == 0xF0) need = 4;
        else need = 1; // stray continuation/invalid byte: emit immediately so stream never stalls
        if (i + need > len) break;
        i += need;
    }
    return i;
}

static bool sse_flush_utf8(stream_ctx_t *c) {
    if (!c->stream || c->u8_len == 0) { c->u8_len = 0; return c->client_alive; }
    bool ok = sse_emit_for_state(c, c->u8_state, c->u8_tc, (const char *)c->u8, c->u8_len);
    c->u8_len = 0;
    return ok;
}

static bool sse_push_utf8(stream_ctx_t *c, int st, int tc_idx, const char *bytes, size_t len) {
    if (!c->stream || len == 0) return c->client_alive;
    if (c->u8_len > 0 && (c->u8_state != st || c->u8_tc != tc_idx)) {
        if (!sse_flush_utf8(c)) return false;
    }
    c->u8_state = st;
    c->u8_tc = tc_idx;

    unsigned char tmp[512];
    size_t off = 0;
    while (off < len) {
        size_t take = len - off;
        if (c->u8_len + take > sizeof(tmp)) take = sizeof(tmp) - c->u8_len;
        if (c->u8_len > 0) memcpy(tmp, c->u8, c->u8_len);
        memcpy(tmp + c->u8_len, bytes + off, take);
        size_t tot = c->u8_len + take;
        size_t emit = utf8_complete_prefix(tmp, tot);
        if (emit > 0) {
            if (!sse_emit_for_state(c, st, tc_idx, (const char *)tmp, emit)) {
                c->u8_len = 0;
                return false;
            }
        }
        size_t rem = tot - emit;
        if (rem > sizeof(c->u8)) {
            // Impossible for valid UTF-8 (rem <= 3), safeguard against malformed tail
            if (!sse_emit_for_state(c, st, tc_idx, (const char *)(tmp + emit), rem)) {
                c->u8_len = 0;
                return false;
            }
            c->u8_len = 0;
        } else {
            if (rem > 0) memcpy(c->u8, tmp + emit, rem);
            c->u8_len = rem;
        }
        off += take;
    }
    return true;
}

static bool nano_srv_tok_cb(const char *utf8, uint32_t tok_id, void *user) {
    stream_ctx_t *c = (stream_ctx_t *)user;
    if (atomic_load_explicit(&g_nano_stop, memory_order_relaxed) ||
        atomic_load_explicit(&g_nano_cancel, memory_order_relaxed) ||
        !c->client_alive) return false;
    if (jko_sock_disconnected(c->fd)) {
        c->client_alive = false;
        return false;
    }
    if (c->t_first_tok_ns == 0) c->t_first_tok_ns = jko_now_ns();

    // Pure raw token-ID transitions (100% immune to literal strings in generated code!)
    if (tok_id == TOK_THINK_OPEN)  { if (!sse_flush_utf8(c)) return false; c->state = PST_THINK;   return true; }
    if (tok_id == TOK_THINK_CLOSE) { if (!sse_flush_utf8(c)) return false; c->state = PST_CONTENT; return true; }
    if (tok_id == TOK_TOOL_CALLS)  {
        if (!sse_flush_utf8(c)) return false;
        c->state = PST_TC_NAME;
        c->pending_name.len = 0;
        if (c->pending_name.data) c->pending_name.data[0] = '\0';
        c->pending_name_toks.len = 0;
        return true;
    }
    if (tok_id == TOK_ARGS) {
        if (!sse_flush_utf8(c)) return false;
        if (c->n_tcs < NANO_MAX_TCS) {
            int idx = c->n_tcs++;
            c->cur_tc = idx;
            char seq_copy[24];
            snprintf(seq_copy, sizeof(seq_copy), "%s", c->req_id + 14);
            snprintf(c->tcs[idx].id, sizeof(c->tcs[idx].id), "call_nano_%.20s_%u", seq_copy, (unsigned)idx);
            // Trim whitespace from tool name
            const char *nm = c->pending_name.data ? c->pending_name.data : "";
            size_t nl = c->pending_name.len;
            while (nl > 0 && (*nm == ' ' || *nm == '\n' || *nm == '\r' || *nm == '\t')) { nm++; nl--; }
            while (nl > 0 && (nm[nl - 1] == ' ' || nm[nl - 1] == '\n' || nm[nl - 1] == '\r' || nm[nl - 1] == '\t')) nl--;
            sbuf_append(&c->tcs[idx].name, nm, nl);
            for (uint32_t k = 0; k < c->pending_name_toks.len; k++) u32buf_push(&c->tcs[idx].toks, c->pending_name_toks.data[k]);
            u32buf_push(&c->tcs[idx].toks, TOK_ARGS);
            if (c->stream) {
                if (!sse_emit_tc_start(c, idx, c->tcs[idx].id, c->tcs[idx].name.data ? c->tcs[idx].name.data : ""))
                    return false;
            }
        } else {
            c->cur_tc = -1;
        }
        c->state = PST_TC_ARGS;
        return true;
    }
    // Suppress any stray Mistral control tokens (< 38)
    if (tok_id < 38) return true;

    size_t len = strlen(utf8);
    if (len == 0) return true;

    if (c->state == PST_THINK) {
        sbuf_append(&c->reasoning, utf8, len);
        if (c->stream) return sse_push_utf8(c, PST_THINK, -1, utf8, len);
    } else if (c->state == PST_TC_NAME) {
        sbuf_append(&c->pending_name, utf8, len);
        u32buf_push(&c->pending_name_toks, tok_id);
    } else if (c->state == PST_TC_ARGS) {
        if (c->cur_tc >= 0 && c->cur_tc < c->n_tcs) {
            sbuf_append(&c->tcs[c->cur_tc].args, utf8, len);
            u32buf_push(&c->tcs[c->cur_tc].toks, tok_id);
            if (c->stream) return sse_push_utf8(c, PST_TC_ARGS, c->cur_tc, utf8, len);
        }
    } else {
        sbuf_append(&c->content, utf8, len);
        u32buf_push(&c->content_toks, tok_id);
        if (c->stream) return sse_push_utf8(c, PST_CONTENT, -1, utf8, len);
    }
    return true;
}

// ---------- Multi-Threaded HTTP Server with Engine Serialization ----------

typedef struct {
    nano_srv_t *srv;
    int         fd;
} conn_job_t;

static char *read_http_request(int fd, size_t *out_len) {
    size_t cap = 65536, len = 0;
    char *buf = malloc(cap);
    if (!buf) return NULL;
    size_t hdr_end = 0, content_len = 0;
    bool have_hdr = false;

    int idle_ticks = 0;
    while (len < (32ULL << 20)) {
        if (atomic_load_explicit(&g_nano_stop, memory_order_relaxed)) break;
        struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
        int pr = poll(&pfd, 1, 100);
        if (pr < 0) { if (errno == EINTR) continue; break; }
        if (pr == 0) { if (++idle_ticks >= 300) break; continue; }
        idle_ticks = 0;
        if (len + 4096 >= cap) {
            cap *= 2;
            char *nb = realloc(buf, cap);
            if (!nb) { free(buf); return NULL; }
            buf = nb;
        }
        ssize_t r = recv(fd, buf + len, cap - len - 1, 0);
        if (r <= 0) break;
        len += (size_t)r;
        buf[len] = '\0';
        if (!have_hdr) {
            char *eoh = strstr(buf, "\r\n\r\n");
            if (eoh) {
                have_hdr = true;
                hdr_end = (size_t)(eoh - buf) + 4;
                // Case-insensitive Content-Length lookup
                for (char *h = buf; h < eoh; h++) {
                    if ((h == buf || h[-1] == '\n') && strncasecmp(h, "Content-Length:", 15) == 0) {
                        content_len = (size_t)strtoull(h + 15, NULL, 10);
                        break;
                    }
                }
            }
        }
        if (have_hdr && len >= hdr_end + content_len) break;
    }
    if (len == 0) { free(buf); return NULL; }
    *out_len = len;
    return buf;
}

static void *handle_conn(void *arg) {
    conn_job_t *job = (conn_job_t *)arg;
    nano_srv_t *srv = job->srv;
    int fd = job->fd;
    free(job);

    int nodelay = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

    size_t req_len = 0;
    char *buf = read_http_request(fd, &req_len);
    if (!buf) { close(fd); nano_conn_done(srv); return NULL; }

    char method[16] = {0}, path[256] = {0};
    sscanf(buf, "%15s %255s", method, path);

    if (srv->auth.enabled && !jko_auth_is_exempt_route(method, path)) {
        if (!jko_auth_check_request(&srv->auth, buf, req_len)) {
            jko_auth_send_401(fd);
            free(buf);
            close(fd);
            nano_conn_done(srv);
            return NULL;
        }
    }

    const char *cors_o = jko_cors_origin_hdr(srv->auth.enabled);
    if (strcmp(method, "OPTIONS") == 0) {
        char r[256];
        int rl = snprintf(r, sizeof(r),
            "HTTP/1.1 204 No Content\r\n%sContent-Length: 0\r\nConnection: close\r\n\r\n",
            srv->auth.enabled ? "" : "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\n");
        send_all(fd, r, (size_t)rl);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        pthread_mutex_lock(&srv->eng_mu);
        nano_stats_t ls = srv->last_st;
        uint64_t rseq = srv->req_seq;
        pthread_mutex_unlock(&srv->eng_mu);
        char b[512];
        int bl = snprintf(b, sizeof(b),
            "{\"status\":\"ok\",\"engine\":\"jaikooo-nano\",\"model\":\"%s\","
            "\"max_ctx\":%u,\"mtp\":%s,\"requests_total\":%llu,"
            "\"decode_tps\":%.2f,\"prefill_tps\":%.1f}",
            nano_model_name(srv->e), nano_max_ctx(srv->e),
            nano_has_mtp(srv->e) ? "true" : "false",
            (unsigned long long)rseq, ls.decode_tps, ls.prefill_tps);
        char hdr[256];
        int hl = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n%sContent-Length: %d\r\nConnection: close\r\n\r\n", cors_o, bl);
        send_all(fd, hdr, (size_t)hl);
        send_all(fd, b, (size_t)bl);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/metrics") == 0) {
        pthread_mutex_lock(&srv->eng_mu);
        nano_stats_t ls = srv->last_st;
        uint64_t rseq = srv->req_seq;
        uint64_t tp = srv->tot_prompt_toks;
        uint64_t tc = srv->tot_cached_toks;
        pthread_mutex_unlock(&srv->eng_mu);
        double watts = jko_sys_read_watts();
        double rss   = jko_sys_read_rss_mib();
        double hit_pct = tp ? (100.0 * (double)tc / (double)tp) : 0.0;
        char mb[1536];
        int ml = snprintf(mb, sizeof(mb),
            "# TYPE jaikooo_nano_decode_tps gauge\njaikooo_nano_decode_tps %.2f\n"
            "# TYPE jaikooo_nano_prefill_ms gauge\njaikooo_nano_prefill_ms %.2f\n"
            "# TYPE jaikooo_nano_prefill_tps gauge\njaikooo_nano_prefill_tps %.1f\n"
            "# TYPE jaikooo_nano_spec_al gauge\njaikooo_nano_spec_al %.2f\n"
            "# TYPE jaikooo_nano_cache_hit_pct gauge\njaikooo_nano_cache_hit_pct %.2f\n"
            "# TYPE jaikooo_nano_gpu_gib gauge\njaikooo_nano_gpu_gib %.2f\n"
            "# TYPE jaikooo_nano_rss_mib gauge\njaikooo_nano_rss_mib %.1f\n"
            "# TYPE jaikooo_nano_watts gauge\njaikooo_nano_watts %.1f\n"
            "# TYPE jaikooo_nano_requests_total counter\njaikooo_nano_requests_total %llu\n",
            ls.decode_tps, ls.prefill_ms, ls.prefill_tps, ls.spec_accept_len, hit_pct,
            ls.gpu_gib, rss, watts > 0.0 ? watts : 0.0, (unsigned long long)rseq);
        char hdr[256];
        int hl = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nContent-Length: %d\r\nConnection: close\r\n\r\n", ml);
        send_all(fd, hdr, (size_t)hl);
        send_all(fd, mb, (size_t)ml);
    } else if (strcmp(method, "GET") == 0 && (strcmp(path, "/v1/models") == 0 || strcmp(path, "/models") == 0)) {
        const char *mname = nano_model_name(srv->e);
        char b[256];
        int bl = snprintf(b, sizeof(b), "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"ninmu-labs\"}]}", mname);
        char hdr[256];
        int hl = snprintf(hdr, sizeof(hdr), "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n%sContent-Length: %d\r\nConnection: close\r\n\r\n", cors_o, bl);
        send_all(fd, hdr, (size_t)hl);
        send_all(fd, b, (size_t)bl);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/sessions/reset") == 0) {
        atomic_store(&g_nano_cancel, 1);
        pthread_mutex_lock(&srv->eng_mu);
        atomic_store(&g_nano_cancel, 0);
        nano_sessions_reset(srv->e);
        tc_cache_clear(srv);
        pthread_mutex_unlock(&srv->eng_mu);
        char r[256];
        int rl = snprintf(r, sizeof(r),
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n%sContent-Length: 31\r\nConnection: close\r\n\r\n{\"status\":\"reset\",\"reset\":true}", cors_o);
        send_all(fd, r, (size_t)rl);
    } else if (strcmp(method, "POST") == 0 &&
               (strncmp(path, "/v1/chat/completions", 20) == 0 || strncmp(path, "/v1/completions", 15) == 0)) {
        const char *body = strstr(buf, "\r\n\r\n");
        body = body ? body + 4 : "{}";

        bool cache_prompt = true;
        const char *cp_v = json_obj_get(body, "cache_prompt");
        if (cp_v) {
            const char *cp_s = skip_ws(cp_v);
            size_t cp_n = strcspn(cp_s, " \t\r\n,}");
            if (cp_n == 5 && memcmp(cp_s, "false", 5) == 0) cache_prompt = false;
            else if (!(cp_n == 4 && memcmp(cp_s, "true", 4) == 0)) {
                const char *eb = "{\"error\":{\"message\":\"cache_prompt must be a boolean\",\"type\":\"invalid_request_error\"}}";
                char eh[256];
                int ehl = snprintf(eh, sizeof(eh),
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n%sContent-Length: %zu\r\nConnection: close\r\n\r\n",
                    cors_o, strlen(eb));
                send_all(fd, eh, (size_t)ehl);
                send_all(fd, eb, strlen(eb));
                free(buf);
                close(fd);
                nano_conn_done(srv);
                return NULL;
            }
        }
        bool req_stateless = srv->stateless || !cache_prompt;

        bool stream = false;
        const char *sv = json_obj_get(body, "stream");
        if (sv && strncmp(skip_ws(sv), "true", 4) == 0) stream = true;

        bool include_usage = false;
        const char *so = json_obj_get(body, "stream_options");
        if (so && *skip_ws(so) == '{') {
            const char *iu = json_obj_get(so, "include_usage");
            if (iu && strncmp(skip_ws(iu), "true", 4) == 0) include_usage = true;
        }

        int max_toks = 4096;
        const char *mt = json_obj_get(body, "max_completion_tokens");
        if (!mt) mt = json_obj_get(body, "max_tokens");
        if (mt) { int v = atoi(skip_ws(mt)); if (v > 0) max_toks = v; }

        float temp = 0.0f, top_p = 0.95f;
        int top_k = 40;
        const char *tv_p = json_obj_get(body, "temperature");
        if (tv_p) temp = strtof(skip_ws(tv_p), NULL);
        const char *pp_p = json_obj_get(body, "top_p");
        if (pp_p) top_p = strtof(skip_ws(pp_p), NULL);
        const char *pk_p = json_obj_get(body, "top_k");
        if (pk_p) top_k = atoi(skip_ws(pk_p));

        bool enable_thinking = false;
        const char *et = json_obj_get(body, "enable_thinking");
        if (!et) et = json_obj_get(body, "thinking");
        if (et && strncmp(skip_ws(et), "true", 4) == 0) enable_thinking = true;

        char effort[16] = "low";
        const char *ef = json_obj_get(body, "reasoning_effort");
        if (ef && *skip_ws(ef) == '"') {
            sbuf_t es = {0};
            if (json_parse_str(ef, &es) && es.data) {
                if (strcmp(es.data, "high") == 0 || strcmp(es.data, "max") == 0 || strcmp(es.data, "low") == 0) {
                    snprintf(effort, sizeof(effort), "%s", es.data);
                    if (!et) enable_thinking = true;
                }
            }
            sbuf_free(&es);
        }

        uint32_t mctx = nano_max_ctx(srv->e);
        tokvec_t toks = { .toks = mctx ? malloc(mctx * sizeof(uint32_t)) : NULL, .len = 0, .cap = mctx, .err = false };
        if (!toks.toks) {
            const char *eb = "{\"error\":{\"message\":\"Out of memory allocating prompt buffer\",\"type\":\"server_error\"}}";
            char eh[256];
            int ehl = snprintf(eh, sizeof(eh),
                "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\n%sContent-Length: %zu\r\nConnection: close\r\n\r\n",
                cors_o, strlen(eb));
            send_all(fd, eh, (size_t)ehl);
            send_all(fd, eb, strlen(eb));
            free(buf);
            close(fd);
            nano_conn_done(srv);
            return NULL;
        }
        uint32_t ckpt_hint = 0;
        uint64_t t_req0 = jko_now_ns();

        pthread_mutex_lock(&srv->eng_mu);
        if (jko_sock_disconnected(fd)) {
            pthread_mutex_unlock(&srv->eng_mu);
            free(toks.toks);
            free(buf);
            close(fd);
            nano_conn_done(srv);
            return NULL;
        }
        uint64_t seq = ++srv->req_seq;
        build_mistral_tokens(req_stateless ? NULL : srv, srv->e, body, enable_thinking, effort, &toks, &ckpt_hint);
        if (toks.oom || toks.err || toks.len == 0 || toks.len >= mctx) {
            pthread_mutex_unlock(&srv->eng_mu);
            const char *status = toks.oom ? "500 Internal Server Error" : "400 Bad Request";
            char eb[256];
            int el = toks.oom
                ? snprintf(eb, sizeof(eb), "{\"error\":{\"message\":\"Out of memory building prompt\",\"type\":\"server_error\"}}")
                : snprintf(eb, sizeof(eb), "{\"error\":{\"message\":\"Prompt encoding failed or exceeds max_ctx %u\",\"type\":\"invalid_request_error\"}}", mctx);
            char eh[256];
            int ehl = snprintf(eh, sizeof(eh),
                "HTTP/1.1 %s\r\nContent-Type: application/json\r\n%sContent-Length: %d\r\nConnection: close\r\n\r\n",
                status, cors_o, el);
            send_all(fd, eh, (size_t)ehl);
            send_all(fd, eb, (size_t)el);
            free(toks.toks);
            free(buf);
            close(fd);
            nano_conn_done(srv);
            return NULL;
        }

        stream_ctx_t ctx = {0};
        ctx.fd = fd;
        ctx.stream = stream;
        ctx.created = (long)time(NULL);
        ctx.model_id = nano_model_name(srv->e);
        ctx.state = PST_CONTENT;
        ctx.client_alive = true;
        ctx.t_req0_ns = t_req0;
        ctx.cur_tc = -1;
        ctx.u8_tc = -1;
        snprintf(ctx.req_id, sizeof(ctx.req_id), "chatcmpl-nano-%llu", (unsigned long long)seq);

        if (stream) {
            char sh[256];
            int shl = snprintf(sh, sizeof(sh),
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n%sConnection: close\r\n\r\n", cors_o);
            if (shl <= 0 || !send_all(fd, sh, (size_t)shl)) ctx.client_alive = false;
        }

        nano_sample_t sp = { .temperature = temp, .top_p = top_p, .top_k = top_k, .repeat_penalty = 1.0f };
        nano_stats_t st = {0};
        if (req_stateless) nano_sessions_reset(srv->e);
        if (toks.len > 0 && toks.len < mctx && ctx.client_alive) {
            if (req_stateless) {
                nano_generate(srv->e, toks.toks, toks.len, max_toks, &sp, nano_srv_tok_cb, &ctx, &st);
            } else {
                nano_generate_cached(srv->e, toks.toks, toks.len, ckpt_hint, max_toks, &sp, nano_srv_tok_cb, &ctx, &st);
            }
        }
        if (req_stateless) nano_sessions_reset(srv->e);
        if (stream && ctx.client_alive) sse_flush_utf8(&ctx);
        double ttft_ms = (ctx.t_first_tok_ns > t_req0) ? ((double)(ctx.t_first_tok_ns - t_req0) * 1e-6) : st.prefill_ms;
        const char *fr = (!st.hit_eos) ? "length" : ((ctx.n_tcs > 0) ? "tool_calls" : "stop");

        // Record emitted content & tool-call exact tok_ids so Turn 2+ achieves 100% KV/GDP reuse (skipped in stateless mode)
        if (!req_stateless && ctx.client_alive) {
            if (ctx.content.len > 0 && ctx.content_toks.len > 0) {
                txt_cache_put(srv, ctx.content.data, ctx.content.len, ctx.content_toks.data, ctx.content_toks.len);
            }
            for (int i = 0; i < ctx.n_tcs; i++) {
                const char *nm = ctx.tcs[i].name.data ? ctx.tcs[i].name.data : "";
                const char *ag = (ctx.tcs[i].args.data && ctx.tcs[i].args.len) ? ctx.tcs[i].args.data : "{}";
                tc_cache_put(srv, ctx.tcs[i].id, nm, ag, ctx.tcs[i].toks.data, ctx.tcs[i].toks.len);
            }
        }
        srv->last_st = st;
        srv->tot_prompt_toks += (uint64_t)(st.prompt_tokens > 0 ? st.prompt_tokens : 0);
        srv->tot_cached_toks += (uint64_t)(st.prefix_cached_toks > 0 ? st.prefix_cached_toks : 0);

        // Optional JSONL telemetry record (compatible with run_braid_lh.py / run_nano_lh.py!)
        if (srv->telem_path) {
            FILE *tf = fopen(srv->telem_path, "a");
            if (tf) {
                fprintf(tf,
                    "{\"req_id\":\"%s\",\"stream\":%s,\"finish_reason\":\"%s\",\"prompt_tokens\":%d,"
                    "\"prefix_cached_toks\":%d,\"generated_tokens\":%d,\"context_pos\":%d,"
                    "\"prefill_ms\":%.2f,\"prefill_tps\":%.2f,\"decode_ms\":%.2f,\"decode_tps\":%.2f,"
                    "\"ttft_ms\":%.2f,\"spec_al\":%.3f,\"spec_steps\":%llu,\"spec_drafted\":%llu,"
                    "\"spec_accepted\":%llu,\"mtp_calls\":%llu,\"plu_rounds\":%llu,\"tool_calls\":%d,"
                    "\"hit_eos\":%s,\"context_exhausted\":%s,\"vram_gib\":%.2f,\"rss_mib\":%.1f,\"watts\":%.1f}\n",
                    ctx.req_id, stream ? "true" : "false", fr, st.prompt_tokens,
                    st.prefix_cached_toks, st.generated_tokens, st.prompt_tokens + st.generated_tokens,
                    st.prefill_ms, st.prefill_tps, st.decode_s * 1000.0, st.decode_tps,
                    ttft_ms, st.spec_accept_len, (unsigned long long)st.spec_steps,
                    (unsigned long long)st.spec_drafted, (unsigned long long)st.spec_accepted,
                    (unsigned long long)st.mtp_calls, (unsigned long long)st.plu_rounds, ctx.n_tcs,
                    st.hit_eos ? "true" : "false", st.context_exhausted ? "true" : "false",
                    st.gpu_gib, st.rss_mib, st.watts);
                fclose(tf);
            }
        }
        pthread_mutex_unlock(&srv->eng_mu);

        if (stream && ctx.client_alive) {
            sbuf_t tail = {0};
            sbuf_appendf(&tail,
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}\n\n",
                ctx.req_id, ctx.created, ctx.model_id, fr);
            if (include_usage) {
                sbuf_appendf(&tail,
                    "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                    "\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                    "\"prompt_tokens_details\":{\"cached_tokens\":%d}},"
                    "\"timings\":{\"prefill_ms\":%.2f,\"ttft_ms\":%.2f,\"prefill_tps\":%.1f,\"decode_ms\":%.2f,\"decode_tps\":%.2f},"
                    "\"jaikooo_stats\":{\"prompt_tokens\":%d,\"prefix_cached_toks\":%d,\"generated_tokens\":%d,"
                    "\"prefill_ms\":%.2f,\"prefill_tps\":%.1f,\"decode_tps\":%.2f,\"spec_al\":%.2f,\"watts\":%.1f}}\n\n",
                    ctx.req_id, ctx.created, ctx.model_id,
                    st.prompt_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens, st.prefix_cached_toks,
                    st.prefill_ms, ttft_ms, st.prefill_tps, st.decode_s * 1000.0, st.decode_tps,
                    st.prompt_tokens, st.prefix_cached_toks, st.generated_tokens,
                    st.prefill_ms, st.prefill_tps, st.decode_tps, st.spec_accept_len, st.watts);
            }
            sbuf_appends(&tail, "data: [DONE]\n\n");
            send_all(fd, tail.data, tail.len);
            sbuf_free(&tail);
        } else if (!stream && ctx.client_alive) {
            sbuf_t resp = {0};
            sbuf_appendf(&resp, "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"%s\","
                                "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",",
                         ctx.req_id, ctx.created, ctx.model_id);
            if (ctx.content.len > 0 || ctx.n_tcs == 0) {
                sbuf_appends(&resp, "\"content\":\"");
                if (ctx.content.data) sbuf_append_json_esc(&resp, ctx.content.data, ctx.content.len);
                sbuf_appends(&resp, "\"");
            } else {
                sbuf_appends(&resp, "\"content\":null");
            }
            if (ctx.reasoning.len > 0) {
                sbuf_appends(&resp, ",\"reasoning_content\":\"");
                sbuf_append_json_esc(&resp, ctx.reasoning.data, ctx.reasoning.len);
                sbuf_appends(&resp, "\"");
            }
            if (ctx.n_tcs > 0) {
                sbuf_appends(&resp, ",\"tool_calls\":[");
                for (int i = 0; i < ctx.n_tcs; i++) {
                    if (i > 0) sbuf_appends(&resp, ",");
                    sbuf_appendf(&resp, "{\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":\"", ctx.tcs[i].id);
                    if (ctx.tcs[i].name.data) sbuf_append_json_esc(&resp, ctx.tcs[i].name.data, ctx.tcs[i].name.len);
                    sbuf_appends(&resp, "\",\"arguments\":\"");
                    const char *ag = (ctx.tcs[i].args.data && ctx.tcs[i].args.len) ? ctx.tcs[i].args.data : "{}";
                    sbuf_append_json_esc(&resp, ag, strlen(ag));
                    sbuf_appends(&resp, "\"}}");
                }
                sbuf_appends(&resp, "]");
            }
            sbuf_appendf(&resp,
                "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                "\"prompt_tokens_details\":{\"cached_tokens\":%d}},"
                "\"timings\":{\"prefill_ms\":%.2f,\"ttft_ms\":%.2f,\"prefill_tps\":%.1f,\"decode_ms\":%.2f,\"decode_tps\":%.2f},"
                "\"jaikooo_stats\":{\"prompt_tokens\":%d,\"prefix_cached_toks\":%d,\"generated_tokens\":%d,"
                "\"prefill_ms\":%.2f,\"prefill_tps\":%.1f,\"decode_tps\":%.2f,\"spec_al\":%.2f,\"watts\":%.1f}}",
                fr, st.prompt_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens, st.prefix_cached_toks,
                st.prefill_ms, ttft_ms, st.prefill_tps, st.decode_s * 1000.0, st.decode_tps,
                st.prompt_tokens, st.prefix_cached_toks, st.generated_tokens,
                st.prefill_ms, st.prefill_tps, st.decode_tps, st.spec_accept_len, st.watts);
            char hdr[256];
            int hl = snprintf(hdr, sizeof(hdr),
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n%sContent-Length: %zu\r\nConnection: close\r\n\r\n",
                cors_o, resp.len);
            send_all(fd, hdr, (size_t)hl);
            send_all(fd, resp.data, resp.len);
            sbuf_free(&resp);
        }

        sbuf_free(&ctx.content);
        u32buf_free(&ctx.content_toks);
        sbuf_free(&ctx.reasoning);
        sbuf_free(&ctx.pending_name);
        u32buf_free(&ctx.pending_name_toks);
        for (int i = 0; i < ctx.n_tcs; i++) {
            sbuf_free(&ctx.tcs[i].name);
            sbuf_free(&ctx.tcs[i].args);
            u32buf_free(&ctx.tcs[i].toks);
        }
        free(toks.toks);
    } else {
        const char *r = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        send_all(fd, r, strlen(r));
    }

    free(buf);
    close(fd);
    nano_conn_done(srv);
    return NULL;
}

int nano_serve_http_auth(nano_engine_t *e, const char *bind_addr, int port,
                         const char *telemetry_jsonl, const char *auth_token_file, bool stateless) {
    atomic_store(&g_nano_stop, 0);
    atomic_store(&g_nano_cancel, 0);
    nano_srv_t srv = { .e = e, .req_seq = 0, .telem_path = telemetry_jsonl, .stateless = stateless };
    if (jko_auth_load_file(&srv.auth, auth_token_file) != 0) return 1;

    struct sigaction sa = {0};
    sa.sa_handler = nano_on_sig;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // no SA_RESTART so accept() wakes immediately on SIGINT/SIGTERM
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    int srv_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) { perror("socket"); jko_auth_clear(&srv.auth); return 1; }
    int one = 1;
    setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr = { .sin_family = AF_INET, .sin_port = htons((uint16_t)port) };
    inet_pton(AF_INET, bind_addr, &addr.sin_addr);
    if (bind(srv_fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind"); close(srv_fd); jko_auth_clear(&srv.auth); return 1;
    }
    if (listen(srv_fd, 64) != 0) {
        perror("listen"); close(srv_fd); jko_auth_clear(&srv.auth); return 1;
    }
    if (port == 0) {
        socklen_t alen = sizeof(addr);
        if (getsockname(srv_fd, (struct sockaddr *)&addr, &alen) == 0) port = (int)ntohs(addr.sin_port);
    }

    pthread_mutex_init(&srv.eng_mu, NULL);
    pthread_mutex_init(&srv.active_mu, NULL);
    pthread_cond_init(&srv.active_cv, NULL);
    atomic_store(&g_nano_bound_port, port);
    fprintf(stderr, "[jaikooo-nano] Serving OpenAI API on http://%s:%d (model=%s, ctx=%u, prefix-cache=%s, auth=%s)\n",
            bind_addr, port, nano_model_name(e), nano_max_ctx(e), srv.stateless ? "STATELESS" : "ON", srv.auth.enabled ? "bearer" : "off");

    while (!atomic_load(&g_nano_stop)) {
        struct pollfd pfd = { .fd = srv_fd, .events = POLLIN, .revents = 0 };
        int pr = poll(&pfd, 1, 100);
        if (pr <= 0) {
            if (pr < 0 && errno != EINTR) break;
            continue;
        }
        int fd = accept(srv_fd, NULL, NULL);
        if (fd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        conn_job_t *job = malloc(sizeof(*job));
        if (!job) { close(fd); continue; }
        job->srv = &srv;
        job->fd  = fd;
        pthread_mutex_lock(&srv.active_mu);
        srv.active_conns++;
        pthread_mutex_unlock(&srv.active_mu);
        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &attr, handle_conn, job) != 0) {
            nano_conn_done(&srv);
            free(job);
            close(fd);
        }
        pthread_attr_destroy(&attr);
    }

    atomic_store(&g_nano_cancel, 1);
    atomic_store(&g_nano_bound_port, 0);
    close(srv_fd);
    // Drain ALL detached handlers before freeing srv resources or returning to nano_close()
    pthread_mutex_lock(&srv.active_mu);
    while (srv.active_conns > 0) {
        pthread_cond_wait(&srv.active_cv, &srv.active_mu);
    }
    pthread_mutex_unlock(&srv.active_mu);
    pthread_mutex_lock(&srv.eng_mu);
    tc_cache_clear(&srv);
    pthread_mutex_unlock(&srv.eng_mu);
    pthread_cond_destroy(&srv.active_cv);
    pthread_mutex_destroy(&srv.active_mu);
    pthread_mutex_destroy(&srv.eng_mu);
    jko_auth_clear(&srv.auth);
    return 0;
}

int nano_serve_http_ex(nano_engine_t *e, const char *bind_addr, int port, const char *telemetry_jsonl) {
    return nano_serve_http_auth(e, bind_addr, port, telemetry_jsonl, NULL, false);
}

int nano_serve_http(nano_engine_t *e, const char *bind_addr, int port) {
    return nano_serve_http_auth(e, bind_addr, port, NULL, NULL, false);
}
