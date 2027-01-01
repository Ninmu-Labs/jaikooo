// jaikooo-glimmer — Production OpenAI-Compatible HTTP/SSE Server for Meta Muse Glimmer 1.5
// Native ATEM control-token template (<|start|>/<|message|>/<|eom|>/<|eot|> + <atem:function_calls>),
// raw tok_id-driven streaming ATEM router, schema-aware ATEM->JSON parameter conversion,
// exact multi-turn token-ID replay cache (KV prefix reuse), 8-byte UTF-8 SSE carry, and JSONL telemetry.
// Ninmu Labs — MIT License

#include "glimmer_engine.h"
#include "../jaikooo.h"
#include "../server/jko_auth.h"

#include <arpa/inet.h>
#include <ctype.h>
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
#include <strings.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static _Atomic sig_atomic_t g_glim_stop = 0;
static _Atomic sig_atomic_t g_glim_cancel = 0;
static _Atomic int g_glim_bound_port = 0;

static void glim_on_sig(int s) {
    (void)s;
    atomic_store_explicit(&g_glim_stop, 1, memory_order_relaxed);
}

int glimmer_server_bound_port(void) {
    return atomic_load(&g_glim_bound_port);
}

void glimmer_server_stop(void) {
    atomic_store(&g_glim_stop, 1);
}

// ---------- Dynamic String & Token Buffers ----------

typedef struct { char *data; size_t len, cap; bool err; } sbuf_t;
typedef struct { uint32_t *data; uint32_t len, cap; } u32buf_t;

static void sbuf_free(sbuf_t *b) { free(b->data); b->data = NULL; b->len = b->cap = 0; b->err = false; }
static void sbuf_clear(sbuf_t *b) { b->len = 0; b->err = false; if (b->data) b->data[0] = '\0'; }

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

static bool sbuf_appends(sbuf_t *b, const char *s) { return s ? sbuf_append(b, s, strlen(s)) : true; }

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

// Neutralize control sequences in caller-supplied text per Muse Glimmer template
static bool sbuf_append_atem_esc(sbuf_t *b, const char *s, size_t len) {
    for (size_t i = 0; i < len; i++) {
        if (i + 1 < len && s[i] == '<' && s[i + 1] == '|') {
            if (!sbuf_append(b, "< |", 3)) return false;
            i++;
        } else if (i + 6 < len && memcmp(s + i, "<image>", 7) == 0) {
            if (!sbuf_append(b, "< image>", 8)) return false;
            i += 6;
        } else if (i + 6 < len && memcmp(s + i, "<video>", 7) == 0) {
            if (!sbuf_append(b, "< video>", 8)) return false;
            i += 6;
        } else {
            if (!sbuf_append(b, s + i, 1)) return false;
        }
    }
    return true;
}

static bool sbuf_append_atem_header(sbuf_t *b, const char *s, size_t len) {
    sbuf_t tmp = {0};
    if (!sbuf_append_atem_esc(&tmp, s, len)) { b->err = true; sbuf_free(&tmp); return false; }
    for (size_t i = 0; i < tmp.len; i++) {
        char c = tmp.data[i];
        if (c == '\r' || c == '\n') c = ' ';
        if (!sbuf_append(b, &c, 1)) { sbuf_free(&tmp); return false; }
    }
    sbuf_free(&tmp);
    return !b->err;
}

static bool sbuf_append_atem_attr(sbuf_t *b, const char *s, size_t len) {
    sbuf_t tmp = {0};
    if (!sbuf_append_atem_header(&tmp, s, len)) { b->err = true; sbuf_free(&tmp); return false; }
    for (size_t i = 0; i < tmp.len; i++) {
        char c = tmp.data[i];
        bool ok;
        if      (c == '&')  ok = sbuf_appends(b, "&amp;");
        else if (c == '"')  ok = sbuf_appends(b, "&quot;");
        else if (c == '\'') ok = sbuf_appends(b, "&#39;");
        else if (c == '<')  ok = sbuf_appends(b, "&lt;");
        else if (c == '>')  ok = sbuf_appends(b, "&gt;");
        else                ok = sbuf_append(b, &c, 1);
        if (!ok) { sbuf_free(&tmp); return false; }
    }
    sbuf_free(&tmp);
    return !b->err;
}

static void u32buf_free(u32buf_t *b) { free(b->data); b->data = NULL; b->len = b->cap = 0; }
static void u32buf_push(u32buf_t *b, uint32_t v) {
    if (b->len >= b->cap) {
        uint32_t nc = b->cap ? b->cap * 2 : 64;
        uint32_t *nd = realloc(b->data, (size_t)nc * sizeof(uint32_t));
        if (!nd) return;
        b->data = nd; b->cap = nc;
    }
    b->data[b->len++] = v;
}

typedef struct { uint32_t *toks; uint32_t len, cap; bool err; bool oom; } tokvec_t;

static void tv_push(tokvec_t *tv, uint32_t id) {
    if (!tv->toks || tv->err || tv->len >= tv->cap) { tv->err = true; return; }
    tv->toks[tv->len++] = id;
}

static void tv_push_plain(tokvec_t *tv, const glimmer_engine_t *e, const char *txt) {
    if (!txt || !*txt) return;
    if (!tv->toks || tv->err || tv->len >= tv->cap) { tv->err = true; return; }
    int rem = (int)(tv->cap - tv->len);
    int n = glimmer_encode_plain(e, txt, tv->toks + tv->len, rem);
    if (n < 0) { tv->err = true; return; }
    tv->len += (uint32_t)n;
}

static bool send_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        struct pollfd pfd = { .fd = fd, .events = POLLOUT };
        int pr = poll(&pfd, 1, 200);
        if (pr == 0) {
            if (atomic_load_explicit(&g_glim_stop, memory_order_relaxed)) return false;
            continue;
        }
        if (pr < 0) {
            if (errno == EINTR) {
                if (atomic_load_explicit(&g_glim_stop, memory_order_relaxed)) return false;
                continue;
            }
            return false;
        }
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
        ssize_t w = send(fd, buf + off, len - off, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (w > 0) {
            off += (size_t)w;
        } else if (w < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (atomic_load_explicit(&g_glim_stop, memory_order_relaxed)) return false;
            continue;
        } else {
            return false;
        }
    }
    return true;
}

// ---------- Minimal Strict JSON Parser ----------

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
                    if (cp < 0x80)        { u8[0] = (char)cp; un = 1; }
                    else if (cp < 0x800)  { u8[0] = (char)(0xC0 | (cp >> 6)); u8[1] = (char)(0x80 | (cp & 0x3F)); un = 2; }
                    else if (cp < 0x10000){ u8[0] = (char)(0xE0 | (cp >> 12)); u8[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); u8[2] = (char)(0x80 | (cp & 0x3F)); un = 3; }
                    else                  { u8[0] = (char)(0xF0 | (cp >> 18)); u8[1] = (char)(0x80 | ((cp >> 12) & 0x3F)); u8[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); u8[3] = (char)(0x80 | (cp & 0x3F)); un = 4; }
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

// Parse OpenAI content field (either JSON string or array of {"type":"text","text":"..."})
static void extract_msg_content(const char *val, sbuf_t *out) {
    if (!val) return;
    val = skip_ws(val);
    if (*val == '"') {
        json_parse_str(val, out);
    } else if (*val == '[') {
        const char *p = skip_ws(val + 1);
        while (*p && *p != ']' && !out->err) {
            if (*p == '{') {
                const char *tp = json_obj_get(p, "type");
                sbuf_t ts = {0};
                if (tp && *skip_ws(tp) == '"') json_parse_str(tp, &ts);
                if (ts.err) { out->err = true; sbuf_free(&ts); return; }
                if (!ts.data || strcmp(ts.data, "text") == 0 || strcmp(ts.data, "input_text") == 0 || strcmp(ts.data, "output_text") == 0) {
                    const char *tx = json_obj_get(p, "text");
                    if (tx && *skip_ws(tx) == '"') json_parse_str(tx, out);
                }
                sbuf_free(&ts);
            }
            p = json_skip_val(p);
            if (!p) break;
            p = skip_ws(p);
            if (*p == ',') p = skip_ws(p + 1);
        }
    }
}

// ---------- Tool Schema Registry (For 100% Schema-Accurate ATEM -> JSON Typing) ----------

#define GLIM_MAX_PARAM_SCHEMAS 256
#define GLIM_TC_CACHE_CAP      128
#define GLIM_TXT_CACHE_CAP     64
#define GLIM_MAX_TCS           64

enum { PTYPE_UNKNOWN = 0, PTYPE_STRING = 1, PTYPE_NUMBER = 2, PTYPE_BOOL = 3, PTYPE_JSON = 4 };

typedef struct {
    char tool[64];
    char param[64];
    int  ptype;
} param_schema_t;

typedef struct {
    param_schema_t items[GLIM_MAX_PARAM_SCHEMAS];
    int            count;
} schema_reg_t;

static void schema_reg_add(schema_reg_t *reg, const char *tool, const char *param, const char *type_str) {
    if (!reg || reg->count >= GLIM_MAX_PARAM_SCHEMAS || !tool || !param || !type_str) return;
    int pt = PTYPE_UNKNOWN;
    if (strcmp(type_str, "string") == 0) pt = PTYPE_STRING;
    else if (strcmp(type_str, "integer") == 0 || strcmp(type_str, "number") == 0) pt = PTYPE_NUMBER;
    else if (strcmp(type_str, "boolean") == 0) pt = PTYPE_BOOL;
    else if (strcmp(type_str, "array") == 0 || strcmp(type_str, "object") == 0) pt = PTYPE_JSON;
    if (pt == PTYPE_UNKNOWN) return;
    param_schema_t *it = &reg->items[reg->count++];
    snprintf(it->tool, sizeof(it->tool), "%s", tool);
    snprintf(it->param, sizeof(it->param), "%s", param);
    it->ptype = pt;
}

static int schema_reg_lookup(const schema_reg_t *reg, const char *tool, const char *param) {
    if (!reg || !tool || !param) return PTYPE_UNKNOWN;
    for (int i = 0; i < reg->count; i++) {
        if (strcmp(reg->items[i].tool, tool) == 0 && strcmp(reg->items[i].param, param) == 0)
            return reg->items[i].ptype;
    }
    return PTYPE_UNKNOWN;
}

static void schema_reg_parse_params(schema_reg_t *reg, const char *tool_name, const char *params_obj) {
    if (!params_obj || *skip_ws(params_obj) != '{') return;
    const char *props = json_obj_get(params_obj, "properties");
    if (!props || *skip_ws(props) != '{') return;
    const char *p = skip_ws(props + 1);
    while (*p && *p != '}') {
        if (*p != '"') break;
        char pname[64];
        size_t pnl = 0;
        bool pnov = false;
        const char *after = json_parse_key_stack(p, pname, sizeof(pname) - 1, &pnl, &pnov);
        if (!after) break;
        pname[pnl] = '\0';
        p = skip_ws(after);
        if (*p != ':') break;
        p = skip_ws(p + 1);
        if (*p == '{') {
            const char *tv = json_obj_get(p, "type");
            if (tv && *skip_ws(tv) == '"') {
                char ts[32];
                size_t tsl = 0;
                bool tsov = false;
                if (json_parse_key_stack(tv, ts, sizeof(ts) - 1, &tsl, &tsov) && !tsov && !pnov) {
                    ts[tsl] = '\0';
                    schema_reg_add(reg, tool_name, pname, ts);
                }
            }
        }
        p = json_skip_val(p);
        if (!p) break;
        p = skip_ws(p);
        if (*p == ',') p = skip_ws(p + 1);
    }
}

// ---------- Exact Generated Token-ID Replay Cache (100% KV Prefix Reuse Across Turns) ----------

typedef struct {
    char      id[48];
    char      name[64];
    uint32_t *toks;
    uint32_t  n_toks;
} tc_raw_entry_t;

typedef struct {
    char     *text;
    size_t    text_len;
    uint32_t *toks;
    uint32_t  n_toks;
} txt_tok_entry_t;

typedef struct {
    glimmer_engine_t *e;
    const char       *model_name;
    pthread_mutex_t   eng_mu;
    uint64_t          req_seq;
    const char       *telem_path;
    tc_raw_entry_t    tc_cache[GLIM_TC_CACHE_CAP];
    uint32_t          tc_head;
    txt_tok_entry_t   txt_cache[GLIM_TXT_CACHE_CAP];
    uint32_t          txt_head;
    glimmer_stats_t   last_st;
    uint64_t          tot_prompt_toks;
    uint64_t          tot_cached_toks;
    jko_auth_t        auth;
    bool              stateless;
    pthread_mutex_t   active_mu;
    pthread_cond_t    active_cv;
    uint32_t          active_conns;
} glim_srv_t;

static void glim_conn_done(glim_srv_t *srv) {
    pthread_mutex_lock(&srv->active_mu);
    if (srv->active_conns > 0) srv->active_conns--;
    if (srv->active_conns == 0) pthread_cond_broadcast(&srv->active_cv);
    pthread_mutex_unlock(&srv->active_mu);
}

static void cache_clear(glim_srv_t *srv) {
    for (int i = 0; i < GLIM_TC_CACHE_CAP; i++) {
        free(srv->tc_cache[i].toks);
        srv->tc_cache[i].toks = NULL;
        srv->tc_cache[i].n_toks = 0;
        srv->tc_cache[i].id[0] = '\0';
        srv->tc_cache[i].name[0] = '\0';
    }
    srv->tc_head = 0;
    for (int i = 0; i < GLIM_TXT_CACHE_CAP; i++) {
        free(srv->txt_cache[i].text);
        free(srv->txt_cache[i].toks);
        srv->txt_cache[i].text = NULL;
        srv->txt_cache[i].toks = NULL;
        srv->txt_cache[i].text_len = 0;
        srv->txt_cache[i].n_toks = 0;
    }
    srv->txt_head = 0;
}

static void tc_cache_put(glim_srv_t *srv, const char *id, const char *name, const uint32_t *toks, uint32_t n_toks) {
    if (!id || !*id || !toks || n_toks == 0) return;
    tc_raw_entry_t *en = &srv->tc_cache[srv->tc_head % GLIM_TC_CACHE_CAP];
    srv->tc_head++;
    free(en->toks);
    en->toks = malloc((size_t)n_toks * sizeof(uint32_t));
    if (en->toks) memcpy(en->toks, toks, (size_t)n_toks * sizeof(uint32_t));
    en->n_toks = en->toks ? n_toks : 0;
    snprintf(en->id, sizeof(en->id), "%s", id);
    snprintf(en->name, sizeof(en->name), "%s", name ? name : "");
}

static const tc_raw_entry_t *tc_cache_find(const glim_srv_t *srv, const char *id) {
    if (!srv || !id || !*id) return NULL;
    for (int i = 0; i < GLIM_TC_CACHE_CAP; i++) {
        if (srv->tc_cache[i].n_toks > 0 && strcmp(srv->tc_cache[i].id, id) == 0)
            return &srv->tc_cache[i];
    }
    return NULL;
}

static void txt_cache_put(glim_srv_t *srv, const char *text, size_t len, const uint32_t *toks, uint32_t n_toks) {
    if (!srv || !text || len == 0 || !toks || n_toks == 0) return;
    txt_tok_entry_t *en = &srv->txt_cache[srv->txt_head % GLIM_TXT_CACHE_CAP];
    srv->txt_head++;
    free(en->text);
    free(en->toks);
    en->text = malloc(len + 1);
    en->toks = malloc((size_t)n_toks * sizeof(uint32_t));
    if (en->text && en->toks) {
        memcpy(en->text, text, len); en->text[len] = '\0';
        memcpy(en->toks, toks, (size_t)n_toks * sizeof(uint32_t));
        en->text_len = len; en->n_toks = n_toks;
    } else {
        free(en->text); free(en->toks);
        en->text = NULL; en->toks = NULL; en->text_len = 0; en->n_toks = 0;
    }
}

static const txt_tok_entry_t *txt_cache_find(const glim_srv_t *srv, const char *text, size_t len) {
    if (!srv || !text || len == 0) return NULL;
    for (int i = 0; i < GLIM_TXT_CACHE_CAP; i++) {
        if (srv->txt_cache[i].n_toks > 0 && srv->txt_cache[i].text_len == len &&
            memcmp(srv->txt_cache[i].text, text, len) == 0)
            return &srv->txt_cache[i];
    }
    return NULL;
}

// ---------- Muse Glimmer 1.5 Native ATEM Prompt Renderer ----------

static bool contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return false;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; p++) {
        if (strncasecmp(p, needle, nlen) == 0) return true;
    }
    return false;
}

// Convert OpenAI JSON arguments string `{"a": 1, "b": "hi"}` -> ATEM `<atem:function_calls>...`
static void render_json_args_to_atem(const char *fn_name, const char *args_json, sbuf_t *out) {
    sbuf_appends(out, "<atem:function_calls>\n<atem:invoke name=\"");
    sbuf_append_atem_attr(out, fn_name, strlen(fn_name));
    sbuf_appends(out, "\">\n");
    const char *p = args_json ? skip_ws(args_json) : NULL;
    if (p && *p == '{') {
        p = skip_ws(p + 1);
        while (*p && *p != '}') {
            if (*p != '"') break;
            sbuf_t k = {0};
            const char *after = json_parse_str(p, &k);
            if (k.err) { out->err = true; sbuf_free(&k); return; }
            if (!after) { sbuf_free(&k); break; }
            p = skip_ws(after);
            if (*p != ':') { sbuf_free(&k); break; }
            p = skip_ws(p + 1);
            const char *vstart = p;
            const char *vend = json_skip_val(p);
            if (!vend) { sbuf_free(&k); break; }
            sbuf_appends(out, "<atem:parameter name=\"");
            if (k.data) sbuf_append_atem_attr(out, k.data, k.len);
            sbuf_appends(out, "\">");
            if (*vstart == '"') {
                sbuf_t vs = {0};
                const char *vp = json_parse_str(vstart, &vs);
                if (vs.err) { out->err = true; sbuf_free(&vs); sbuf_free(&k); return; }
                if (vp && vs.data)
                    sbuf_append_atem_esc(out, vs.data, vs.len);
                sbuf_free(&vs);
            } else {
                const char *ve = vend;
                while (ve > vstart && (ve[-1] == ' ' || ve[-1] == '\t' || ve[-1] == '\r' || ve[-1] == '\n')) ve--;
                sbuf_append_atem_esc(out, vstart, (size_t)(ve - vstart));
            }
            sbuf_appends(out, "</atem:parameter>\n");
            sbuf_free(&k);
            p = skip_ws(vend);
            if (*p == ',') p = skip_ws(p + 1);
        }
    }
    sbuf_appends(out, "</atem:invoke>\n</atem:function_calls>");
}

// Render OpenAI `tools` JSON array in exact Muse Glimmer ATEM schema format + populate schema_reg_t
static void render_tool_defs(const char *tools_arr, sbuf_t *out, sbuf_t *first_tool_out, schema_reg_t *reg) {
    if (!tools_arr || *skip_ws(tools_arr) != '[') return;
    sbuf_t fns = {0};
    bool any = false;
    const char *p = skip_ws(tools_arr + 1);
    while (*p && *p != ']') {
        if (*p == '{') {
            const char *fn = json_obj_get(p, "function");
            const char *obj = (fn && *skip_ws(fn) == '{') ? skip_ws(fn) : p;
            const char *nv = json_obj_get(obj, "name");
            sbuf_t name = {0}, desc = {0};
            if (nv && *skip_ws(nv) == '"') json_parse_str(nv, &name);
            const char *dv = json_obj_get(obj, "description");
            if (dv && *skip_ws(dv) == '"') json_parse_str(dv, &desc);
            if (name.err || desc.err) {
                out->err = true;
                sbuf_free(&name); sbuf_free(&desc); sbuf_free(&fns);
                return;
            }
            const char *pv = json_obj_get(obj, "parameters");
            if (name.data && name.len > 0) {
                any = true;
                if (first_tool_out && first_tool_out->len == 0)
                    sbuf_append(first_tool_out, name.data, name.len);
                if (pv) schema_reg_parse_params(reg, name.data, pv);

                sbuf_appends(&fns, "\n{\"name\": \"");
                sbuf_append_json_esc(&fns, name.data, name.len);
                sbuf_appends(&fns, "\", \"description\": \"");
                if (desc.data) {
                    sbuf_t ed = {0};
                    sbuf_append_atem_esc(&ed, desc.data, desc.len);
                    if (ed.err) { out->err = true; sbuf_free(&ed); sbuf_free(&name); sbuf_free(&desc); sbuf_free(&fns); return; }
                    sbuf_append_json_esc(&fns, ed.data ? ed.data : "", ed.len);
                    sbuf_free(&ed);
                }
                sbuf_appends(&fns, "\", \"parameters\": ");
                if (pv && *skip_ws(pv) == '{') {
                    const char *ps = skip_ws(pv);
                    const char *pe = json_skip_val(ps);
                    if (pe && pe > ps) {
                        size_t plen = (size_t)(pe - ps);
                        sbuf_t ep = {0};
                        sbuf_append_atem_esc(&ep, ps, plen);
                        if (ep.err) { out->err = true; sbuf_free(&ep); sbuf_free(&name); sbuf_free(&desc); sbuf_free(&fns); return; }
                        if (ep.data && ep.len >= 2 && ep.data[ep.len - 1] == '}' &&
                            !json_obj_get(ps, "additionalProperties")) {
                            sbuf_append(&fns, ep.data, ep.len - 1);
                            sbuf_appends(&fns, ", \"additionalProperties\": false}");
                        } else if (ep.data) {
                            sbuf_append(&fns, ep.data, ep.len);
                        }
                        sbuf_free(&ep);
                    } else {
                        sbuf_appends(&fns, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
                    }
                } else {
                    sbuf_appends(&fns, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
                }
                sbuf_appends(&fns, "}");
            }
            sbuf_free(&name); sbuf_free(&desc);
            if (fns.err || (first_tool_out && first_tool_out->err)) {
                out->err = true;
                sbuf_free(&fns);
                return;
            }
        }
        p = json_skip_val(p);
        if (!p) break;
        p = skip_ws(p);
        if (*p == ',') p = skip_ws(p + 1);
    }
    if (fns.err) { out->err = true; sbuf_free(&fns); return; }
    if (!any) { sbuf_free(&fns); return; }

    sbuf_appends(out,
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
        "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n"
        "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
    if (fns.data) sbuf_append(out, fns.data, fns.len);
    sbuf_appends(out,
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message "
        "(one tool call per message) in consecutive messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
        "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    sbuf_free(&fns);
}

// Helper: find tool name for a given tool_call_id from earlier assistant messages
static void lookup_tool_name_by_id(const char *msgs_arr, const char *tcid, sbuf_t *out) {
    if (!msgs_arr || !tcid || !*tcid) return;
    const char *p = skip_ws(msgs_arr + 1);
    while (*p && *p != ']') {
        if (*p == '{') {
            const char *tcs = json_obj_get(p, "tool_calls");
            if (tcs && *skip_ws(tcs) == '[') {
                const char *q = skip_ws(tcs + 1);
                while (*q && *q != ']') {
                    if (*q == '{') {
                        const char *iv = json_obj_get(q, "id");
                        sbuf_t id = {0};
                        if (iv && *skip_ws(iv) == '"') json_parse_str(iv, &id);
                        if (id.err) { out->err = true; sbuf_free(&id); return; }
                        if (id.data && strcmp(id.data, tcid) == 0) {
                            const char *fn = json_obj_get(q, "function");
                            if (fn && *skip_ws(fn) == '{') {
                                const char *nv = json_obj_get(fn, "name");
                                if (nv && *skip_ws(nv) == '"') json_parse_str(nv, out);
                            }
                            sbuf_free(&id);
                            return;
                        }
                        sbuf_free(&id);
                    }
                    q = json_skip_val(q);
                    if (!q) break;
                    q = skip_ws(q);
                    if (*q == ',') q = skip_ws(q + 1);
                }
            }
        }
        p = json_skip_val(p);
        if (!p) break;
        p = skip_ws(p);
        if (*p == ',') p = skip_ws(p + 1);
    }
}

static void build_atem_tokens(
    const glim_srv_t *srv, const glimmer_engine_t *e, const char *body,
    int reasoning_strength, tokvec_t *tv, schema_reg_t *reg, uint32_t *out_ckpt_hint)
{
    if (out_ckpt_hint) *out_ckpt_hint = 0;
    tv_push(tv, GLIM_BOS_TOK);

    // Handle /v1/completions raw prompt
    const char *msgs = json_obj_get(body, "messages");
    if (!msgs || *skip_ws(msgs) != '[') {
        const char *pr = json_obj_get(body, "prompt");
        if (pr && *skip_ws(pr) == '"') {
            sbuf_t ps = {0};
            json_parse_str(pr, &ps);
            if (ps.err) tv->oom = tv->err = true;
            else if (ps.data) tv_push_plain(tv, e, ps.data);
            sbuf_free(&ps);
        }
        return;
    }
    msgs = skip_ws(msgs);

    // Scan messages[0] for system/developer instructions
    sbuf_t sys_instr = {0};
    const char *first_rest = skip_ws(msgs + 1);
    if (*first_rest == '{') {
        const char *rv = json_obj_get(first_rest, "role");
        sbuf_t role0 = {0};
        if (rv && *skip_ws(rv) == '"') json_parse_str(rv, &role0);
        if (role0.err) tv->oom = tv->err = true;
        if (!tv->err && role0.data && (strcmp(role0.data, "system") == 0 || strcmp(role0.data, "developer") == 0)) {
            sbuf_t raw_c = {0};
            extract_msg_content(json_obj_get(first_rest, "content"), &raw_c);
            if (raw_c.err) tv->oom = tv->err = true;
            else if (raw_c.data && raw_c.len > 0) sbuf_append_atem_esc(&sys_instr, raw_c.data, raw_c.len);
            sbuf_free(&raw_c);
            const char *nxt = json_skip_val(first_rest);
            first_rest = nxt ? skip_ws(nxt) : first_rest;
            if (*first_rest == ',') first_rest = skip_ws(first_rest + 1);
        }
        sbuf_free(&role0);
    }

    // Build system block
    const char *tools_v = json_obj_get(body, "tools");
    sbuf_t tool_defs = {0}, first_tool = {0};
    if (tools_v && *skip_ws(tools_v) == '[') {
        render_tool_defs(skip_ws(tools_v), &tool_defs, &first_tool, reg);
    }

    sbuf_t sys_body = {0};
    sbuf_appends(&sys_body, "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.");
    if (sys_instr.data && sys_instr.len > 0) {
        sbuf_appends(&sys_body, "\n\n");
        sbuf_append(&sys_body, sys_instr.data, sys_instr.len);
    }
    if (tool_defs.data && tool_defs.len > 0) {
        sbuf_appends(&sys_body, "\n\n");
        sbuf_append(&sys_body, tool_defs.data, tool_defs.len);
    }
    if (!sys_instr.data || !contains_ci(sys_instr.data, "reasoning strength:")) {
        sbuf_appendf(&sys_body, "\n\nReasoning strength: %d.", reasoning_strength);
    }
    sbuf_appends(&sys_body,
        "\n\nUse the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    if (first_tool.data && first_tool.len > 0) {
        sbuf_appends(&sys_body, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    sbuf_appends(&sys_body,
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
        "# Valid recipients: \"self\", \"commentary\"");
    if (first_tool.data && first_tool.len > 0) {
        sbuf_appends(&sys_body, ", \"[func_name] (e.g., ");
        sbuf_append_atem_header(&sys_body, first_tool.data, first_tool.len);
        sbuf_appends(&sys_body, ")\"");
    }
    sbuf_appends(&sys_body, ", \"user\".");

    if (sys_instr.err || tool_defs.err || first_tool.err || sys_body.err) {
        tv->oom = tv->err = true;
        sbuf_free(&sys_body); sbuf_free(&sys_instr); sbuf_free(&tool_defs); sbuf_free(&first_tool);
        return;
    }

    tv_push(tv, GLIM_START_TOK);
    tv_push_plain(tv, e, "system");
    tv_push(tv, GLIM_MSG_TOK);
    if (sys_body.data) tv_push_plain(tv, e, sys_body.data);
    tv_push(tv, GLIM_EOT_TOK);
    if (out_ckpt_hint && tv->len >= 16U) *out_ckpt_hint = tv->len;
    sbuf_free(&sys_body); sbuf_free(&sys_instr); sbuf_free(&tool_defs); sbuf_free(&first_tool);

    // Emit remaining messages
    const char *p = first_rest;
    while (*p && *p != ']' && !tv->err) {
        if (*p == '{') {
            sbuf_t role = {0}, content = {0};
            const char *rv = json_obj_get(p, "role");
            if (rv && *skip_ws(rv) == '"') json_parse_str(rv, &role);
            extract_msg_content(json_obj_get(p, "content"), &content);
            if (role.err || content.err) {
                tv->oom = tv->err = true;
                sbuf_free(&role); sbuf_free(&content);
                break;
            }

            // Check next message's role for <|eom|> vs <|eot|>
            const char *after_cur = json_skip_val(p);
            const char *next_m = after_cur ? skip_ws(after_cur) : NULL;
            if (next_m && *next_m == ',') next_m = skip_ws(next_m + 1);
            bool same_next_role = false;
            if (next_m && *next_m == '{' && role.data) {
                const char *nrv = json_obj_get(next_m, "role");
                sbuf_t nrole = {0};
                if (nrv && *skip_ws(nrv) == '"') json_parse_str(nrv, &nrole);
                if (nrole.err) tv->oom = tv->err = true;
                else if (nrole.data && strcmp(nrole.data, role.data) == 0) same_next_role = true;
                sbuf_free(&nrole);
                if (tv->err) { sbuf_free(&role); sbuf_free(&content); break; }
            }
            uint32_t end_tok = same_next_role ? GLIM_EOM_TOK : GLIM_EOT_TOK;

            if (role.data && (strcmp(role.data, "system") == 0 || strcmp(role.data, "developer") == 0)) {
                sbuf_t esc = {0};
                if (content.data) sbuf_append_atem_esc(&esc, content.data, content.len);
                if (esc.err) tv->oom = tv->err = true;
                else {
                    tv_push(tv, GLIM_START_TOK);
                    tv_push_plain(tv, e, role.data);
                    tv_push(tv, GLIM_MSG_TOK);
                    if (esc.data) tv_push_plain(tv, e, esc.data);
                    tv_push(tv, GLIM_EOT_TOK);
                }
                sbuf_free(&esc);
            } else if (role.data && strcmp(role.data, "user") == 0) {
                sbuf_t esc = {0};
                if (content.data) sbuf_append_atem_esc(&esc, content.data, content.len);
                if (esc.err) tv->oom = tv->err = true;
                else {
                    tv_push(tv, GLIM_START_TOK);
                    tv_push_plain(tv, e, "user");
                    tv_push(tv, GLIM_MSG_TOK);
                    if (esc.data) tv_push_plain(tv, e, esc.data);
                    tv_push(tv, GLIM_EOT_TOK);
                }
                sbuf_free(&esc);
            } else if (role.data && strcmp(role.data, "tool") == 0) {
                sbuf_t tname = {0};
                const char *nv = json_obj_get(p, "name");
                if (nv && *skip_ws(nv) == '"') json_parse_str(nv, &tname);
                if (tname.len == 0 && !tname.err) {
                    const char *tcidv = json_obj_get(p, "tool_call_id");
                    sbuf_t tcid = {0};
                    if (tcidv && *skip_ws(tcidv) == '"') json_parse_str(tcidv, &tcid);
                    if (tcid.err) tv->oom = tv->err = true;
                    else if (tcid.data) {
                        lookup_tool_name_by_id(msgs, tcid.data, &tname);
                        if (tname.len == 0 && !tname.err) {
                            const tc_raw_entry_t *ce = tc_cache_find(srv, tcid.data);
                            if (ce && ce->name[0]) sbuf_appends(&tname, ce->name);
                            else sbuf_appends(&tname, tcid.data);
                        }
                    }
                    sbuf_free(&tcid);
                }
                if (tname.len == 0 && !tname.err) sbuf_appends(&tname, "tool");
                sbuf_t hdr = {0}, body_t = {0};
                if (!tv->err && !tname.err && tname.data) {
                    sbuf_appends(&hdr, "tool ");
                    sbuf_append_atem_header(&hdr, tname.data, tname.len);
                    sbuf_appends(&body_t, "<tool_output name=\"");
                    sbuf_append_atem_attr(&body_t, tname.data, tname.len);
                    sbuf_appends(&body_t, "\">\n");
                    if (content.data) sbuf_append_atem_esc(&body_t, content.data, content.len);
                    sbuf_appends(&body_t, "\n</tool_output>");
                }
                if (tv->err || tname.err || hdr.err || body_t.err) {
                    tv->oom = tv->err = true;
                } else {
                    tv_push(tv, GLIM_START_TOK);
                    tv_push_plain(tv, e, hdr.data);
                    tv_push(tv, GLIM_MSG_TOK);
                    tv_push_plain(tv, e, body_t.data);
                    tv_push(tv, GLIM_EOT_TOK);
                }
                sbuf_free(&tname); sbuf_free(&hdr); sbuf_free(&body_t);
            } else if (role.data && strcmp(role.data, "assistant") == 0) {
                sbuf_t reas = {0};
                const char *rc = json_obj_get(p, "reasoning_content");
                if (!rc) rc = json_obj_get(p, "reasoning");
                if (rc && *skip_ws(rc) == '"') json_parse_str(rc, &reas);
                if (reas.err) tv->oom = tv->err = true;
                if (!tv->err && reas.data && reas.len > 0) {
                    tv_push(tv, GLIM_START_TOK);
                    tv_push_plain(tv, e, "assistant to=self");
                    tv_push(tv, GLIM_MSG_TOK);
                    const txt_tok_entry_t *te = txt_cache_find(srv, reas.data, reas.len);
                    if (te) {
                        for (uint32_t k = 0; k < te->n_toks; k++) tv_push(tv, te->toks[k]);
                    } else {
                        sbuf_t esc = {0};
                        sbuf_append_atem_esc(&esc, reas.data, reas.len);
                        if (esc.err) tv->oom = tv->err = true;
                        else tv_push_plain(tv, e, esc.data);
                        sbuf_free(&esc);
                    }
                    tv_push(tv, GLIM_EOM_TOK);
                }

                const char *tcs = json_obj_get(p, "tool_calls");
                bool has_tcs = (tcs && *skip_ws(tcs) == '[' && *skip_ws(skip_ws(tcs) + 1) == '{');
                if (!tv->err && has_tcs) {
                    if (content.data && content.len > 0) {
                        tv_push(tv, GLIM_START_TOK);
                        tv_push_plain(tv, e, "assistant to=commentary");
                        tv_push(tv, GLIM_MSG_TOK);
                        const txt_tok_entry_t *te = txt_cache_find(srv, content.data, content.len);
                        if (te) {
                            for (uint32_t k = 0; k < te->n_toks; k++) tv_push(tv, te->toks[k]);
                        } else {
                            sbuf_t esc = {0};
                            sbuf_append_atem_esc(&esc, content.data, content.len);
                            if (esc.err) tv->oom = tv->err = true;
                            else tv_push_plain(tv, e, esc.data);
                            sbuf_free(&esc);
                        }
                        tv_push(tv, GLIM_EOM_TOK);
                    }
                    const char *q = skip_ws(skip_ws(tcs) + 1);
                    while (*q && *q != ']' && !tv->err) {
                        const char *after_tc = json_skip_val(q);
                        const char *nxt_tc = after_tc ? skip_ws(after_tc) : NULL;
                        bool is_last_tc = (!nxt_tc || *nxt_tc != ',');
                        if (*q == '{') {
                            sbuf_t tcid = {0}, fn_name = {0}, fn_args = {0};
                            const char *iv = json_obj_get(q, "id");
                            if (iv && *skip_ws(iv) == '"') json_parse_str(iv, &tcid);
                            const char *fn = json_obj_get(q, "function");
                            if (fn && *skip_ws(fn) == '{') {
                                const char *nv = json_obj_get(fn, "name");
                                const char *av = json_obj_get(fn, "arguments");
                                if (nv && *skip_ws(nv) == '"') json_parse_str(nv, &fn_name);
                                if (av && *skip_ws(av) == '"') json_parse_str(av, &fn_args);
                                else if (av && *skip_ws(av) == '{') {
                                    const char *as = skip_ws(av);
                                    const char *ae = json_skip_val(as);
                                    if (ae && ae > as) sbuf_append(&fn_args, as, (size_t)(ae - as));
                                }
                            }
                            const char *nm = (fn_name.data && fn_name.len) ? fn_name.data : "tool";
                            sbuf_t hdr = {0};
                            sbuf_appends(&hdr, "assistant to=");
                            sbuf_append_atem_header(&hdr, nm, strlen(nm));
                            if (tcid.err || fn_name.err || fn_args.err || hdr.err) {
                                tv->oom = tv->err = true;
                            } else {
                                tv_push(tv, GLIM_START_TOK);
                                tv_push_plain(tv, e, hdr.data);
                                tv_push(tv, GLIM_MSG_TOK);
                                const tc_raw_entry_t *ce = tc_cache_find(srv, tcid.data);
                                if (ce && ce->n_toks > 0) {
                                    for (uint32_t k = 0; k < ce->n_toks; k++) tv_push(tv, ce->toks[k]);
                                } else {
                                    sbuf_t atem = {0};
                                    render_json_args_to_atem(nm, fn_args.data, &atem);
                                    if (atem.err) tv->oom = tv->err = true;
                                    else tv_push_plain(tv, e, atem.data);
                                    sbuf_free(&atem);
                                }
                                tv_push(tv, is_last_tc ? end_tok : GLIM_EOM_TOK);
                            }
                            sbuf_free(&hdr); sbuf_free(&tcid); sbuf_free(&fn_name); sbuf_free(&fn_args);
                        }
                        if (!after_tc) break;
                        q = skip_ws(after_tc);
                        if (*q == ',') q = skip_ws(q + 1);
                    }
                } else if (!tv->err) {
                    tv_push(tv, GLIM_START_TOK);
                    tv_push_plain(tv, e, "assistant to=user");
                    tv_push(tv, GLIM_MSG_TOK);
                    if (content.data && content.len > 0) {
                        const txt_tok_entry_t *te = txt_cache_find(srv, content.data, content.len);
                        if (te) {
                            for (uint32_t k = 0; k < te->n_toks; k++) tv_push(tv, te->toks[k]);
                        } else {
                            sbuf_t esc = {0};
                            sbuf_append_atem_esc(&esc, content.data, content.len);
                            if (esc.err) tv->oom = tv->err = true;
                            else tv_push_plain(tv, e, esc.data);
                            sbuf_free(&esc);
                        }
                    }
                    tv_push(tv, GLIM_EOT_TOK);
                }
                sbuf_free(&reas);
            }
            sbuf_free(&role); sbuf_free(&content);
        }
        p = json_skip_val(p);
        if (!p) break;
        p = skip_ws(p);
        if (*p == ',') p = skip_ws(p + 1);
    }

    // Generation prompt: <|start|>assistant
    tv_push(tv, GLIM_START_TOK);
    tv_push_plain(tv, e, "assistant");
}

// ---------- ATEM Tool-Call Parser (<atem:invoke> -> Schema-Typed OpenAI JSON) ----------

static void xml_unescape_attr(const char *s, size_t len, sbuf_t *out) {
    for (size_t i = 0; i < len; i++) {
        if (s[i] == '&') {
            if (i + 5 <= len && memcmp(s + i, "&amp;", 5) == 0)       { sbuf_append(out, "&", 1); i += 4; continue; }
            if (i + 6 <= len && memcmp(s + i, "&quot;", 6) == 0)      { sbuf_append(out, "\"", 1); i += 5; continue; }
            if (i + 5 <= len && memcmp(s + i, "&#39;", 5) == 0)       { sbuf_append(out, "'", 1); i += 4; continue; }
            if (i + 6 <= len && memcmp(s + i, "&apos;", 6) == 0)      { sbuf_append(out, "'", 1); i += 5; continue; }
            if (i + 4 <= len && memcmp(s + i, "&lt;", 4) == 0)        { sbuf_append(out, "<", 1); i += 3; continue; }
            if (i + 4 <= len && memcmp(s + i, "&gt;", 4) == 0)        { sbuf_append(out, ">", 1); i += 3; continue; }
        }
        sbuf_append(out, s + i, 1);
    }
}

static bool is_valid_json_number(const char *s, size_t len) {
    if (len == 0) return false;
    size_t i = 0;
    if (s[i] == '-') i++;
    if (i >= len || !isdigit((unsigned char)s[i])) return false;
    while (i < len && isdigit((unsigned char)s[i])) i++;
    if (i < len && s[i] == '.') {
        i++;
        if (i >= len || !isdigit((unsigned char)s[i])) return false;
        while (i < len && isdigit((unsigned char)s[i])) i++;
    }
    if (i < len && (s[i] == 'e' || s[i] == 'E')) {
        i++;
        if (i < len && (s[i] == '+' || s[i] == '-')) i++;
        if (i >= len || !isdigit((unsigned char)s[i])) return false;
        while (i < len && isdigit((unsigned char)s[i])) i++;
    }
    return i == len;
}

static bool is_valid_json_compound(const char *s, size_t len) {
    if (len < 2 || (s[0] != '{' && s[0] != '[')) return false;
    char *tmp = malloc(len + 1);
    if (!tmp) return false;
    memcpy(tmp, s, len); tmp[len] = '\0';
    const char *end = json_skip_val(tmp);
    bool ok = (end != NULL && *skip_ws(end) == '\0');
    free(tmp);
    return ok;
}

static bool parse_atem_invoke(
    const char *atem, size_t len, const char *fallback_name, const schema_reg_t *reg,
    sbuf_t *out_name, sbuf_t *out_args_json)
{
    if (!atem || len == 0) return false;
    const char *end = atem + len;
    const char *inv = strstr(atem, "<atem:invoke");
    if (!inv || inv >= end) return false;
    const char *tag_gt = memchr(inv, '>', (size_t)(end - inv));
    if (!tag_gt) return false;

    // Extract invoke name="..."
    const char *np = strstr(inv, "name=\"");
    if (np && np < tag_gt) {
        np += 6;
        const char *nq = memchr(np, '"', (size_t)(tag_gt - np));
        if (nq && nq > np) xml_unescape_attr(np, (size_t)(nq - np), out_name);
    }
    if (out_name->len == 0 && fallback_name && *fallback_name) {
        sbuf_appends(out_name, fallback_name);
    }
    if (out_name->len == 0) return false;

    const char *inv_end = strstr(tag_gt + 1, "</atem:invoke>");
    if (!inv_end || inv_end > end) inv_end = end;

    sbuf_appends(out_args_json, "{");
    bool first = true;
    const char *p = tag_gt + 1;
    while (p < inv_end) {
        const char *ps = strstr(p, "<atem:parameter");
        if (!ps || ps >= inv_end) break;
        const char *pgt = memchr(ps, '>', (size_t)(inv_end - ps));
        if (!pgt) break;

        sbuf_t pname = {0};
        const char *pn = strstr(ps, "name=\"");
        if (pn && pn < pgt) {
            pn += 6;
            const char *pq = memchr(pn, '"', (size_t)(pgt - pn));
            if (pq && pq > pn) xml_unescape_attr(pn, (size_t)(pq - pn), &pname);
        }
        const char *val_start = pgt + 1;
        const char *pe = strstr(val_start, "</atem:parameter>");
        if (!pe || pe > inv_end) pe = inv_end;
        size_t val_len = (size_t)(pe - val_start);

        if (pname.data && pname.len > 0) {
            if (!first) sbuf_appends(out_args_json, ",");
            first = false;
            sbuf_appends(out_args_json, "\"");
            sbuf_append_json_esc(out_args_json, pname.data, pname.len);
            sbuf_appends(out_args_json, "\":");

            int pt = schema_reg_lookup(reg, out_name->data, pname.data);
            // Compute trimmed view for scalar/JSON type checks (NEVER trim string values!)
            const char *ts = val_start;
            size_t tl = val_len;
            while (tl > 0 && (*ts == ' ' || *ts == '\t' || *ts == '\r' || *ts == '\n')) { ts++; tl--; }
            while (tl > 0 && (ts[tl - 1] == ' ' || ts[tl - 1] == '\t' || ts[tl - 1] == '\r' || ts[tl - 1] == '\n')) tl--;

            bool emit_raw = false;
            if (pt == PTYPE_STRING) {
                emit_raw = false;
            } else if (pt == PTYPE_NUMBER) {
                emit_raw = is_valid_json_number(ts, tl);
            } else if (pt == PTYPE_BOOL) {
                emit_raw = (tl == 4 && memcmp(ts, "true", 4) == 0) || (tl == 5 && memcmp(ts, "false", 5) == 0);
            } else if (pt == PTYPE_JSON) {
                emit_raw = is_valid_json_compound(ts, tl) || (tl == 4 && memcmp(ts, "null", 4) == 0);
            } else {
                // Unknown schema: raw only for valid JSON objects/arrays or exact true/false/null
                emit_raw = is_valid_json_compound(ts, tl) ||
                           (tl == 4 && memcmp(ts, "true", 4) == 0) ||
                           (tl == 5 && memcmp(ts, "false", 5) == 0) ||
                           (tl == 4 && memcmp(ts, "null", 4) == 0);
            }

            if (emit_raw) {
                sbuf_append(out_args_json, ts, tl);
            } else {
                sbuf_appends(out_args_json, "\"");
                sbuf_append_json_esc(out_args_json, val_start, val_len);
                sbuf_appends(out_args_json, "\"");
            }
        }
        sbuf_free(&pname);
        p = (pe < inv_end) ? (pe + 17) : inv_end;
    }
    sbuf_appends(out_args_json, "}");
    return true;
}

// ---------- Streaming ATEM State Machine + 8-Byte UTF-8 SSE Carry ----------

enum { AST_HEADER = 0, AST_SELF = 1, AST_USER = 2, AST_TOOL = 3, AST_WAIT_START = 4 };

typedef struct {
    char     id[48];
    sbuf_t   name;
    sbuf_t   args;
    u32buf_t toks;
} emitted_tc_t;

typedef struct {
    int            fd;
    bool           stream;
    char           req_id[64];
    long           created;
    const char    *model_id;
    const schema_reg_t *reg;

    int            state;
    bool           client_alive;
    uint64_t       t_req0_ns;
    uint64_t       t_first_tok_ns;

    sbuf_t         hdr_buf;
    sbuf_t         cur_tool_recip;
    sbuf_t         atem_buf;
    u32buf_t       atem_toks;

    sbuf_t         content;
    u32buf_t       content_toks;
    sbuf_t         reasoning;
    u32buf_t       reasoning_toks;

    emitted_tc_t   tcs[GLIM_MAX_TCS];
    int            n_tcs;

    // 8-byte UTF-8 carry buffer so multi-byte sequences never split across SSE chunks
    unsigned char  u8[8];
    size_t         u8_len;
    int            u8_state;
} stream_ctx_t;

static size_t utf8_complete_prefix(const unsigned char *buf, size_t len) {
    size_t i = 0;
    while (i < len) {
        unsigned char b = buf[i];
        size_t need = 1;
        if (b < 0x80) need = 1;
        else if ((b & 0xE0) == 0xC0) need = 2;
        else if ((b & 0xF0) == 0xE0) need = 3;
        else if ((b & 0xF8) == 0xF0) need = 4;
        else need = 1;
        if (i + need > len) break;
        i += need;
    }
    return i;
}

static bool sse_emit_text(stream_ctx_t *c, int st, const char *bytes, size_t len) {
    if (!c->stream || !c->client_alive || len == 0) return c->client_alive;
    const char *field = (st == AST_SELF) ? "reasoning_content" : "content";
    sbuf_t ev = {0};
    sbuf_appendf(&ev, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{\"%s\":\"",
                 c->req_id, c->created, c->model_id, field);
    sbuf_append_json_esc(&ev, bytes, len);
    sbuf_appends(&ev, "\"},\"finish_reason\":null}]}\n\n");
    bool ok = send_all(c->fd, ev.data, ev.len);
    sbuf_free(&ev);
    if (!ok) c->client_alive = false;
    return ok;
}

static bool sse_flush_utf8(stream_ctx_t *c) {
    if (!c->stream || c->u8_len == 0) { c->u8_len = 0; return c->client_alive; }
    bool ok = sse_emit_text(c, c->u8_state, (const char *)c->u8, c->u8_len);
    c->u8_len = 0;
    return ok;
}

static bool sse_push_utf8(stream_ctx_t *c, int st, const char *bytes, size_t len) {
    if (!c->stream || len == 0) return c->client_alive;
    if (c->u8_len > 0 && c->u8_state != st) {
        if (!sse_flush_utf8(c)) return false;
    }
    c->u8_state = st;

    unsigned char tmp[512];
    size_t off = 0;
    while (off < len) {
        size_t take = len - off;
        if (c->u8_len + take > sizeof(tmp)) take = sizeof(tmp) - c->u8_len;
        if (c->u8_len > 0) memcpy(tmp, c->u8, c->u8_len);
        memcpy(tmp + c->u8_len, bytes + off, take);
        size_t tot = c->u8_len + take;
        size_t emit = utf8_complete_prefix(tmp, tot);
        if (emit > 0 && !sse_emit_text(c, st, (const char *)tmp, emit)) { c->u8_len = 0; return false; }
        size_t rem = tot - emit;
        if (rem > sizeof(c->u8)) {
            if (!sse_emit_text(c, st, (const char *)(tmp + emit), rem)) { c->u8_len = 0; return false; }
            c->u8_len = 0;
        } else {
            if (rem > 0) memcpy(c->u8, tmp + emit, rem);
            c->u8_len = rem;
        }
        off += take;
    }
    return true;
}

static bool sse_emit_tc_full(stream_ctx_t *c, int idx, const char *id, const char *name, const char *args) {
    if (!c->stream || !c->client_alive) return c->client_alive;
    sbuf_t ev = {0};
    sbuf_appendf(&ev, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                      "\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":\"",
                 c->req_id, c->created, c->model_id, idx, id);
    sbuf_append_json_esc(&ev, name, strlen(name));
    sbuf_appends(&ev, "\",\"arguments\":\"");
    sbuf_append_json_esc(&ev, args, strlen(args));
    sbuf_appends(&ev, "\"}}]},\"finish_reason\":null}]}\n\n");
    bool ok = send_all(c->fd, ev.data, ev.len);
    sbuf_free(&ev);
    if (!ok) c->client_alive = false;
    return ok;
}

static bool finalize_atem_tool(stream_ctx_t *c) {
    if (c->state != AST_TOOL || c->atem_buf.len == 0) return true;
    if (c->n_tcs < GLIM_MAX_TCS) {
        sbuf_t nm = {0}, ag = {0};
        const char *fb = (c->cur_tool_recip.data && c->cur_tool_recip.len) ? c->cur_tool_recip.data : "";
        if (parse_atem_invoke(c->atem_buf.data, c->atem_buf.len, fb, c->reg, &nm, &ag)) {
            int idx = c->n_tcs++;
            char seq_copy[24];
            snprintf(seq_copy, sizeof(seq_copy), "%s", c->req_id + 14);
            snprintf(c->tcs[idx].id, sizeof(c->tcs[idx].id), "call_glim_%.20s_%u", seq_copy, (unsigned)idx);
            c->tcs[idx].name = nm;
            c->tcs[idx].args = ag;
            c->tcs[idx].toks = c->atem_toks;
            c->atem_toks = (u32buf_t){0};
            if (c->stream) {
                if (!sse_emit_tc_full(c, idx, c->tcs[idx].id, c->tcs[idx].name.data, c->tcs[idx].args.data))
                    return false;
            }
        } else {
            sbuf_free(&nm); sbuf_free(&ag);
        }
    }
    sbuf_clear(&c->atem_buf);
    c->atem_toks.len = 0;
    return true;
}

static bool glim_srv_tok_cb(const char *utf8, uint32_t tok_id, void *user) {
    stream_ctx_t *c = (stream_ctx_t *)user;
    if (atomic_load_explicit(&g_glim_stop, memory_order_relaxed) ||
        atomic_load_explicit(&g_glim_cancel, memory_order_relaxed) ||
        !c->client_alive) return false;
    if (jko_sock_disconnected(c->fd)) {
        c->client_alive = false;
        return false;
    }
    if (c->t_first_tok_ns == 0) c->t_first_tok_ns = jko_now_ns();

    if (tok_id == GLIM_START_TOK) {
        if (!sse_flush_utf8(c)) return false;
        if (!finalize_atem_tool(c)) return false;
        sbuf_clear(&c->hdr_buf);
        c->state = AST_HEADER;
        return true;
    }
    if (tok_id == GLIM_MSG_TOK) {
        if (!sse_flush_utf8(c)) return false;
        const char *h = c->hdr_buf.data ? c->hdr_buf.data : "";
        const char *to = strstr(h, "to=");
        if (to) {
            to += 3;
            while (*to == ' ' || *to == '\t') to++;
            size_t tl = strlen(to);
            while (tl > 0 && (to[tl - 1] == ' ' || to[tl - 1] == '\t' || to[tl - 1] == '\r' || to[tl - 1] == '\n')) tl--;
            if (tl == 4 && memcmp(to, "self", 4) == 0) {
                c->state = AST_SELF;
            } else if ((tl == 4 && memcmp(to, "user", 4) == 0) || (tl == 10 && memcmp(to, "commentary", 10) == 0)) {
                c->state = AST_USER;
            } else if (tl > 0) {
                c->state = AST_TOOL;
                sbuf_clear(&c->cur_tool_recip);
                sbuf_append(&c->cur_tool_recip, to, tl);
                sbuf_clear(&c->atem_buf);
                c->atem_toks.len = 0;
            } else {
                c->state = AST_USER;
            }
        } else {
            c->state = AST_USER;
        }
        sbuf_clear(&c->hdr_buf);
        return true;
    }
    if (tok_id == GLIM_EOM_TOK) {
        if (!sse_flush_utf8(c)) return false;
        if (!finalize_atem_tool(c)) return false;
        c->state = AST_WAIT_START;
        return true;
    }
    // Suppress any other special token IDs (>= 200000) from ever leaking into output
    if (tok_id >= 200000U) return true;

    size_t len = strlen(utf8);
    if (len == 0) return true;

    if (c->state == AST_HEADER) {
        sbuf_append(&c->hdr_buf, utf8, len);
        return true;
    }
    if (c->state == AST_WAIT_START) {
        return true;
    }
    if (c->state == AST_SELF) {
        sbuf_append(&c->reasoning, utf8, len);
        u32buf_push(&c->reasoning_toks, tok_id);
        if (c->stream) return sse_push_utf8(c, AST_SELF, utf8, len);
    } else if (c->state == AST_TOOL) {
        sbuf_append(&c->atem_buf, utf8, len);
        u32buf_push(&c->atem_toks, tok_id);
    } else {
        sbuf_append(&c->content, utf8, len);
        u32buf_push(&c->content_toks, tok_id);
        if (c->stream) return sse_push_utf8(c, AST_USER, utf8, len);
    }
    return true;
}

// ---------- Multi-Threaded HTTP Server with Engine Serialization ----------

typedef struct { glim_srv_t *srv; int fd; } conn_job_t;

static char *read_http_request(int fd, size_t *out_len) {
    size_t cap = 65536, len = 0;
    char *buf = malloc(cap);
    if (!buf) return NULL;
    size_t hdr_end = 0, content_len = 0;
    bool have_hdr = false;

    int idle_ticks = 0;
    while (len < (32ULL << 20)) {
        if (atomic_load_explicit(&g_glim_stop, memory_order_relaxed)) break;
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
    glim_srv_t *srv = job->srv;
    int fd = job->fd;
    free(job);

    int nodelay = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

    size_t req_len = 0;
    char *buf = read_http_request(fd, &req_len);
    if (!buf) { close(fd); glim_conn_done(srv); return NULL; }

    char method[16] = {0}, path[256] = {0};
    sscanf(buf, "%15s %255s", method, path);

    if (srv->auth.enabled && !jko_auth_is_exempt_route(method, path)) {
        if (!jko_auth_check_request(&srv->auth, buf, req_len)) {
            jko_auth_send_401(fd);
            free(buf);
            close(fd);
            glim_conn_done(srv);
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
        glimmer_stats_t ls = srv->last_st;
        uint64_t rseq = srv->req_seq;
        pthread_mutex_unlock(&srv->eng_mu);
        char b[512];
        int bl = snprintf(b, sizeof(b),
            "{\"status\":\"ok\",\"engine\":\"jaikooo-glimmer\",\"model\":\"%s\","
            "\"max_ctx\":%u,\"sessions\":%u,\"dflash\":%s,\"requests_total\":%llu,"
            "\"decode_tps\":%.2f,\"prefill_tps\":%.1f}",
            srv->model_name, glimmer_max_ctx(srv->e), glimmer_max_sessions(srv->e),
            glimmer_has_dflash(srv->e) ? "true" : "false",
            (unsigned long long)rseq, ls.decode_tps, ls.prefill_tps);
        char hdr[256];
        int hl = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n%sContent-Length: %d\r\nConnection: close\r\n\r\n", cors_o, bl);
        send_all(fd, hdr, (size_t)hl);
        send_all(fd, b, (size_t)bl);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/metrics") == 0) {
        pthread_mutex_lock(&srv->eng_mu);
        glimmer_stats_t ls = srv->last_st;
        uint64_t rseq = srv->req_seq;
        uint64_t tp = srv->tot_prompt_toks;
        uint64_t tc = srv->tot_cached_toks;
        pthread_mutex_unlock(&srv->eng_mu);
        double watts = glimmer_read_watts();
        double rss   = glimmer_read_rss_mib();
        double hit_pct = tp ? (100.0 * (double)tc / (double)tp) : 0.0;
        char mb[1536];
        int ml = snprintf(mb, sizeof(mb),
            "# TYPE jaikooo_glimmer_decode_tps gauge\njaikooo_glimmer_decode_tps %.2f\n"
            "# TYPE jaikooo_glimmer_prefill_ms gauge\njaikooo_glimmer_prefill_ms %.2f\n"
            "# TYPE jaikooo_glimmer_prefill_tps gauge\njaikooo_glimmer_prefill_tps %.1f\n"
            "# TYPE jaikooo_glimmer_spec_al gauge\njaikooo_glimmer_spec_al %.2f\n"
            "# TYPE jaikooo_glimmer_cache_hit_pct gauge\njaikooo_glimmer_cache_hit_pct %.2f\n"
            "# TYPE jaikooo_glimmer_gpu_gib gauge\njaikooo_glimmer_gpu_gib %.2f\n"
            "# TYPE jaikooo_glimmer_rss_mib gauge\njaikooo_glimmer_rss_mib %.1f\n"
            "# TYPE jaikooo_glimmer_watts gauge\njaikooo_glimmer_watts %.1f\n"
            "# TYPE jaikooo_glimmer_sessions gauge\njaikooo_glimmer_sessions %u\n"
            "# TYPE jaikooo_glimmer_requests_total counter\njaikooo_glimmer_requests_total %llu\n",
            ls.decode_tps, ls.prefill_ms, ls.prefill_tps, ls.spec_accept_len, hit_pct,
            ls.gpu_gib, rss, watts > 0.0 ? watts : 0.0, glimmer_max_sessions(srv->e), (unsigned long long)rseq);
        char hdr[256];
        int hl = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nContent-Length: %d\r\nConnection: close\r\n\r\n", ml);
        send_all(fd, hdr, (size_t)hl);
        send_all(fd, mb, (size_t)ml);
    } else if (strcmp(method, "GET") == 0 && (strcmp(path, "/v1/models") == 0 || strcmp(path, "/models") == 0)) {
        char b[256];
        int bl = snprintf(b, sizeof(b), "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"ninmu-labs\"}]}", srv->model_name);
        char hdr[256];
        int hl = snprintf(hdr, sizeof(hdr), "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n%sContent-Length: %d\r\nConnection: close\r\n\r\n", cors_o, bl);
        send_all(fd, hdr, (size_t)hl);
        send_all(fd, b, (size_t)bl);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/sessions/reset") == 0) {
        atomic_store(&g_glim_cancel, 1);
        pthread_mutex_lock(&srv->eng_mu);
        atomic_store(&g_glim_cancel, 0);
        glimmer_reset_all_sessions(srv->e);
        cache_clear(srv);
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
                glim_conn_done(srv);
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

        int reasoning_strength = 8; // default low (fast & crisp for Pi coding loops)
        const char *ef = json_obj_get(body, "reasoning_effort");
        if (ef && *skip_ws(ef) == '"') {
            sbuf_t es = {0};
            if (json_parse_str(ef, &es) && es.data) {
                if (strcmp(es.data, "medium") == 0) reasoning_strength = 32;
                else if (strcmp(es.data, "high") == 0) reasoning_strength = 256;
                else if (strcmp(es.data, "xhigh") == 0 || strcmp(es.data, "max") == 0) reasoning_strength = 512;
                else reasoning_strength = 8;
            }
            sbuf_free(&es);
        }

        uint32_t mctx = glimmer_max_ctx(srv->e);
        tokvec_t toks = { .toks = mctx ? malloc(mctx * sizeof(uint32_t)) : NULL, .len = 0, .cap = mctx, .err = false };
        schema_reg_t *reg = calloc(1, sizeof(*reg));
        if (!toks.toks || !reg) {
            const char *eb = "{\"error\":{\"message\":\"Out of memory allocating prompt buffer\",\"type\":\"server_error\"}}";
            char eh[256];
            int ehl = snprintf(eh, sizeof(eh),
                "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\n%sContent-Length: %zu\r\nConnection: close\r\n\r\n",
                cors_o, strlen(eb));
            send_all(fd, eh, (size_t)ehl);
            send_all(fd, eb, strlen(eb));
            free(reg);
            free(toks.toks);
            free(buf);
            close(fd);
            glim_conn_done(srv);
            return NULL;
        }
        uint64_t t_req0 = jko_now_ns();

        pthread_mutex_lock(&srv->eng_mu);
        if (jko_sock_disconnected(fd)) {
            pthread_mutex_unlock(&srv->eng_mu);
            free(reg);
            free(toks.toks);
            free(buf);
            close(fd);
            glim_conn_done(srv);
            return NULL;
        }
        uint64_t seq = ++srv->req_seq;
        uint32_t ckpt_hint = 0;
        build_atem_tokens(req_stateless ? NULL : srv, srv->e, body, reasoning_strength, &toks, reg, req_stateless ? NULL : &ckpt_hint);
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
            free(reg);
            free(toks.toks);
            free(buf);
            close(fd);
            glim_conn_done(srv);
            return NULL;
        }

        stream_ctx_t ctx = {0};
        ctx.fd = fd;
        ctx.stream = stream;
        ctx.created = (long)time(NULL);
        ctx.model_id = srv->model_name;
        ctx.reg = reg;
        ctx.state = (strncmp(path, "/v1/completions", 15) == 0) ? AST_USER : AST_HEADER;
        ctx.client_alive = true;
        ctx.t_req0_ns = t_req0;
        snprintf(ctx.req_id, sizeof(ctx.req_id), "chatcmpl-glim-%llu", (unsigned long long)seq);

        if (stream) {
            char sh[256];
            int shl = snprintf(sh, sizeof(sh),
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n%sConnection: close\r\n\r\n", cors_o);
            if (shl <= 0 || !send_all(fd, sh, (size_t)shl)) ctx.client_alive = false;
        }

        glimmer_sample_t sp = { .temperature = temp, .top_p = top_p, .top_k = top_k, .repeat_penalty = 1.0f, .seed = 42 };
        glimmer_stats_t st = {0};
        if (req_stateless) glimmer_reset_all_sessions(srv->e);
        if (ctx.client_alive) {
            glimmer_generate_ex(srv->e, toks.toks, toks.len, req_stateless ? 0U : (ckpt_hint ? ckpt_hint : 1U), max_toks, &sp, glim_srv_tok_cb, &ctx, &st);
        }
        if (req_stateless) glimmer_reset_all_sessions(srv->e);
        if (ctx.client_alive) {
            finalize_atem_tool(&ctx);
            if (stream) sse_flush_utf8(&ctx);
        }
        double ttft_ms = (ctx.t_first_tok_ns > t_req0) ? ((double)(ctx.t_first_tok_ns - t_req0) * 1e-6) : st.prefill_ms;
        const char *fr = (!st.hit_eos) ? "length" : ((ctx.n_tcs > 0) ? "tool_calls" : "stop");

        // Cache emitted tok_ids for 100% KV prefix reuse on subsequent turns (skipped in stateless mode)
        if (!req_stateless && ctx.client_alive) {
            if (ctx.reasoning.len > 0 && ctx.reasoning_toks.len > 0)
                txt_cache_put(srv, ctx.reasoning.data, ctx.reasoning.len, ctx.reasoning_toks.data, ctx.reasoning_toks.len);
            if (ctx.content.len > 0 && ctx.content_toks.len > 0)
                txt_cache_put(srv, ctx.content.data, ctx.content.len, ctx.content_toks.data, ctx.content_toks.len);
            for (int i = 0; i < ctx.n_tcs; i++) {
                tc_cache_put(srv, ctx.tcs[i].id, ctx.tcs[i].name.data, ctx.tcs[i].toks.data, ctx.tcs[i].toks.len);
            }
        }
        srv->last_st = st;
        srv->tot_prompt_toks += (uint64_t)(st.prompt_tokens > 0 ? st.prompt_tokens : 0);
        srv->tot_cached_toks += (uint64_t)(st.cached_tokens > 0 ? st.cached_tokens : 0);

        if (srv->telem_path) {
            FILE *tf = fopen(srv->telem_path, "a");
            if (tf) {
                fprintf(tf,
                    "{\"req_id\":\"%s\",\"stream\":%s,\"finish_reason\":\"%s\",\"prompt_tokens\":%d,"
                    "\"prefix_cached_toks\":%d,\"generated_tokens\":%d,\"context_pos\":%d,"
                    "\"prefill_ms\":%.2f,\"prefill_tps\":%.2f,\"decode_ms\":%.2f,\"decode_tps\":%.2f,"
                    "\"ttft_ms\":%.2f,\"spec_al\":%.3f,\"spec_steps\":%llu,\"spec_drafted\":%llu,"
                    "\"spec_accepted\":%llu,\"df_calls\":%llu,\"plu_rounds\":%llu,\"tool_calls\":%d,"
                    "\"hit_eos\":%s,\"context_exhausted\":%s,\"vram_gib\":%.2f,\"rss_mib\":%.1f,\"watts\":%.1f}\n",
                    ctx.req_id, stream ? "true" : "false", fr, st.prompt_tokens,
                    st.cached_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens,
                    st.prefill_ms, st.prefill_tps, st.decode_ms, st.decode_tps,
                    ttft_ms, st.spec_accept_len, (unsigned long long)st.spec_steps,
                    (unsigned long long)st.spec_drafted, (unsigned long long)st.spec_accepted,
                    (unsigned long long)st.df_calls, (unsigned long long)st.plu_rounds, ctx.n_tcs,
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
                    st.prompt_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens, st.cached_tokens,
                    st.prefill_ms, ttft_ms, st.prefill_tps, st.decode_ms, st.decode_tps,
                    st.prompt_tokens, st.cached_tokens, st.generated_tokens,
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
                fr, st.prompt_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens, st.cached_tokens,
                st.prefill_ms, ttft_ms, st.prefill_tps, st.decode_ms, st.decode_tps,
                st.prompt_tokens, st.cached_tokens, st.generated_tokens,
                st.prefill_ms, st.prefill_tps, st.decode_tps, st.spec_accept_len, st.watts);
            char hdr[256];
            int hl = snprintf(hdr, sizeof(hdr),
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n%sContent-Length: %zu\r\nConnection: close\r\n\r\n",
                cors_o, resp.len);
            send_all(fd, hdr, (size_t)hl);
            send_all(fd, resp.data, resp.len);
            sbuf_free(&resp);
        }

        sbuf_free(&ctx.hdr_buf);
        sbuf_free(&ctx.cur_tool_recip);
        sbuf_free(&ctx.atem_buf);
        u32buf_free(&ctx.atem_toks);
        sbuf_free(&ctx.content);
        u32buf_free(&ctx.content_toks);
        sbuf_free(&ctx.reasoning);
        u32buf_free(&ctx.reasoning_toks);
        for (int i = 0; i < ctx.n_tcs; i++) {
            sbuf_free(&ctx.tcs[i].name);
            sbuf_free(&ctx.tcs[i].args);
            u32buf_free(&ctx.tcs[i].toks);
        }
        free(reg);
        free(toks.toks);
    } else {
        const char *r = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        send_all(fd, r, strlen(r));
    }

    free(buf);
    close(fd);
    glim_conn_done(srv);
    return NULL;
}

int glimmer_run_server_ex(glimmer_engine_t *e, const char *host, int port,
                          const char *model_name, const char *telemetry_jsonl,
                          const char *auth_token_file, bool stateless) {
    atomic_store(&g_glim_stop, 0);
    atomic_store(&g_glim_cancel, 0);
    glim_srv_t srv = {
        .e = e,
        .model_name = (model_name && *model_name) ? model_name : "Muse-Glimmer-1.5-30B",
        .req_seq = 0,
        .telem_path = telemetry_jsonl,
        .stateless = stateless
    };
    if (jko_auth_load_file(&srv.auth, auth_token_file) != 0) return 1;

    struct sigaction sa = {0};
    sa.sa_handler = glim_on_sig;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    int srv_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) { perror("socket"); jko_auth_clear(&srv.auth); return 1; }
    int one = 1;
    setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr = { .sin_family = AF_INET, .sin_port = htons((uint16_t)port) };
    inet_pton(AF_INET, host, &addr.sin_addr);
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
    atomic_store(&g_glim_bound_port, port);
    fprintf(stderr, "[jaikooo-glimmer] Serving OpenAI ATEM API on http://%s:%d (model=%s, ctx=%u, sessions=%u, dflash=%s, prefix-cache=%s, auth=%s)\n",
            host, port, srv.model_name, glimmer_max_ctx(e), glimmer_max_sessions(e),
            glimmer_has_dflash(e) ? "ON" : "OFF", srv.stateless ? "STATELESS" : "ON", srv.auth.enabled ? "bearer" : "off");

    while (!atomic_load(&g_glim_stop)) {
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
            glim_conn_done(&srv);
            free(job);
            close(fd);
        }
        pthread_attr_destroy(&attr);
    }

    atomic_store(&g_glim_cancel, 1);
    atomic_store(&g_glim_bound_port, 0);
    close(srv_fd);
    // Drain ALL detached handlers before freeing srv resources or returning to glimmer_close()
    pthread_mutex_lock(&srv.active_mu);
    while (srv.active_conns > 0) {
        pthread_cond_wait(&srv.active_cv, &srv.active_mu);
    }
    pthread_mutex_unlock(&srv.active_mu);
    pthread_mutex_lock(&srv.eng_mu);
    cache_clear(&srv);
    pthread_mutex_unlock(&srv.eng_mu);
    pthread_cond_destroy(&srv.active_cv);
    pthread_mutex_destroy(&srv.active_mu);
    pthread_mutex_destroy(&srv.eng_mu);
    jko_auth_clear(&srv.auth);
    return 0;
}

int glimmer_run_server(glimmer_engine_t *e, const char *host, int port,
                       const char *model_name, const char *telemetry_jsonl) {
    return glimmer_run_server_ex(e, host, port, model_name, telemetry_jsonl, NULL, false);
}
