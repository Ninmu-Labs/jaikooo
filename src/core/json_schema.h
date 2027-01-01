/*
 * jaikooo — Bounded JSON-Schema Pushdown Automaton (Exp F2, Ninmu Labs)
 * Strict OpenAI response_format: {"type":"json_schema", ...} constrained decoding.
 * All pools, depths, and lengths are statically bounded (zero unbounded recursion).
 */
#pragma once

#include <ctype.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define JKO_JS_MAX_NODES   64
#define JKO_JS_MAX_PROPS   32
#define JKO_JS_MAX_ENUM    32
#define JKO_JS_MAX_NAME    48
#define JKO_JS_MAX_DEPTH   16

enum {
    JKO_JST_OBJ  = 1u << 0,
    JKO_JST_ARR  = 1u << 1,
    JKO_JST_STR  = 1u << 2,
    JKO_JST_NUM  = 1u << 3,
    JKO_JST_INT  = 1u << 4,
    JKO_JST_BOOL = 1u << 5,
    JKO_JST_NULL = 1u << 6,
    JKO_JST_ANY  = 0x7Fu,
};

typedef struct {
    uint8_t  type_mask;
    bool     additional_ok;
    int16_t  items_node;
    uint16_t n_props;
    uint32_t req_mask;
    char     prop_names[JKO_JS_MAX_PROPS][JKO_JS_MAX_NAME];
    int16_t  prop_node[JKO_JS_MAX_PROPS];
    uint16_t n_enum;
    char     enum_vals[JKO_JS_MAX_ENUM][JKO_JS_MAX_NAME];
} jko_js_node_t;

typedef struct {
    jko_js_node_t nodes[JKO_JS_MAX_NODES];
    uint16_t      n_nodes;
    int16_t       root;
} jko_js_schema_t;

enum {
    JKO_JSP_VALUE = 0,
    JKO_JSP_OBJ_KEY_OR_END,
    JKO_JSP_OBJ_KEY_NEED,
    JKO_JSP_OBJ_KEY,
    JKO_JSP_OBJ_COLON,
    JKO_JSP_OBJ_AFTER_VAL,
    JKO_JSP_ARR_VAL_OR_END,
    JKO_JSP_ARR_VAL_NEED,
    JKO_JSP_ARR_AFTER_VAL,
    JKO_JSP_STR,
    JKO_JSP_NUM,
    JKO_JSP_LIT,
};

typedef struct {
    int16_t  node;
    uint8_t  phase;
    uint8_t  sub;      // NUM sub-state / LIT pos / STR esc|u_rem
    uint32_t seen_mask;
    int16_t  cur_prop;
    uint8_t  buf_len;
    bool     buf_ovf;
    char     buf[JKO_JS_MAX_NAME];
} jko_js_frame_t;

typedef struct {
    const jko_js_schema_t *schema;
    jko_js_frame_t         st[JKO_JS_MAX_DEPTH];
    int                    sp;   // number of active frames (0..JKO_JS_MAX_DEPTH)
    bool                   started;
    bool                   done;
} jko_js_pda_t;

#ifdef JKO_JS_DECL_ONLY
int      jko_js_compile_shared(jko_js_schema_t *sc, const char *json);
void     jko_js_reset_shared(jko_js_pda_t *pda, const jko_js_schema_t *sc);
bool     jko_js_feed_shared(jko_js_pda_t *pda, const char *piece, size_t len);
bool     jko_js_can_accept_shared(const jko_js_pda_t *pda, const char *piece, size_t len);
uint32_t jko_js_select_tok_shared(const jko_tokenizer_t *tok, const jko_js_pda_t *pda, const float *logits, uint32_t V);
#else
/* ---------- Minimal Bounded JSON-Schema Parser ---------- */

static inline const char *js_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static inline const char *js_parse_str(const char *p, const char *end, char *out, size_t cap) {
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t o = 0;
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\') {
            if (p >= end) return NULL;
            c = *p++;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
        }
        if (out && o + 1 < cap) out[o++] = c;
    }
    if (p >= end || *p != '"') return NULL;
    if (out && cap > 0) out[o] = '\0';
    return p + 1;
}

static inline const char *js_skip_val(const char *p, const char *end, int depth) {
    if (depth > JKO_JS_MAX_DEPTH) return NULL;
    p = js_skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return js_parse_str(p, end, NULL, 0);
    if (*p == '{' || *p == '[') {
        char open = *p, close = (open == '{') ? '}' : ']';
        int d = 0;
        bool in_s = false, esc = false;
        while (p < end) {
            char c = *p++;
            if (in_s) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') in_s = false;
            } else {
                if (c == '"') in_s = true;
                else if (c == open) { d++; if (d > JKO_JS_MAX_DEPTH * 2) return NULL; }
                else if (c == close) { if (--d == 0) return p; }
            }
        }
        return NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
    return p;
}

static inline uint8_t js_type_bit(const char *t) {
    if (strcmp(t, "object") == 0)  return JKO_JST_OBJ;
    if (strcmp(t, "array") == 0)   return JKO_JST_ARR;
    if (strcmp(t, "string") == 0)  return JKO_JST_STR;
    if (strcmp(t, "number") == 0)  return JKO_JST_NUM | JKO_JST_INT;
    if (strcmp(t, "integer") == 0) return JKO_JST_INT;
    if (strcmp(t, "boolean") == 0) return JKO_JST_BOOL;
    if (strcmp(t, "null") == 0)    return JKO_JST_NULL;
    return 0;
}

static inline int16_t js_parse_node(jko_js_schema_t *sc, const char *p, const char *end, int depth) {
    if (depth >= JKO_JS_MAX_DEPTH - 1 || sc->n_nodes >= JKO_JS_MAX_NODES) return -1;
    p = js_skip_ws(p, end);
    if (p >= end || *p != '{') return -1;
    const char *obj_end = js_skip_val(p, end, depth);
    if (!obj_end) return -1;

    int16_t nid = (int16_t)sc->n_nodes++;
    jko_js_node_t *nd = &sc->nodes[nid];
    memset(nd, 0, sizeof(*nd));
    nd->items_node    = -1;
    nd->additional_ok = true;

    char req_list[JKO_JS_MAX_PROPS][JKO_JS_MAX_NAME];
    uint16_t n_req = 0;
    bool has_type = false;

    const char *q = p + 1;
    const char *lim = obj_end - 1;
    while (q < lim) {
        q = js_skip_ws(q, lim);
        if (q >= lim) break;
        if (*q == ',') { q++; continue; }
        char key[48];
        q = js_parse_str(q, lim, key, sizeof(key));
        if (!q) return -1;
        q = js_skip_ws(q, lim);
        if (q >= lim || *q != ':') return -1;
        q = js_skip_ws(q + 1, lim);
        if (q >= lim) return -1;

        if (strcmp(key, "type") == 0) {
            has_type = true;
            if (*q == '"') {
                char tv[24];
                q = js_parse_str(q, lim, tv, sizeof(tv));
                if (!q) return -1;
                uint8_t tb = js_type_bit(tv);
                if (tb == 0) return -1;
                nd->type_mask |= tb;
            } else if (*q == '[') {
                const char *ae = js_skip_val(q, lim, depth + 1);
                if (!ae) return -1;
                const char *ap = q + 1;
                int n_types = 0;
                while (ap < ae - 1) {
                    ap = js_skip_ws(ap, ae - 1);
                    if (ap >= ae - 1) break;
                    if (*ap == ',') { ap++; continue; }
                    if (*ap != '"') return -1;
                    char tv[24];
                    ap = js_parse_str(ap, ae - 1, tv, sizeof(tv));
                    if (!ap) return -1;
                    uint8_t tb = js_type_bit(tv);
                    if (tb == 0) return -1;
                    nd->type_mask |= tb;
                    n_types++;
                }
                if (n_types == 0) return -1;
                q = ae;
            } else {
                return -1;
            }
        } else if (strcmp(key, "additionalProperties") == 0) {
            if (q + 5 <= lim && memcmp(q, "false", 5) == 0) nd->additional_ok = false;
            q = js_skip_val(q, lim, depth + 1);
            if (!q) return -1;
        } else if (strcmp(key, "properties") == 0 && *q == '{') {
            const char *pe = js_skip_val(q, lim, depth + 1);
            if (!pe) return -1;
            const char *pp = q + 1;
            while (pp < pe - 1) {
                pp = js_skip_ws(pp, pe - 1);
                if (pp >= pe - 1) break;
                if (*pp == ',') { pp++; continue; }
                char pn[JKO_JS_MAX_NAME];
                pp = js_parse_str(pp, pe - 1, pn, sizeof(pn));
                if (!pp) return -1;
                pp = js_skip_ws(pp, pe - 1);
                if (pp >= pe - 1 || *pp != ':') return -1;
                pp = js_skip_ws(pp + 1, pe - 1);
                const char *ve = js_skip_val(pp, pe - 1, depth + 1);
                if (!ve) return -1;
                int16_t cid = js_parse_node(sc, pp, ve, depth + 1);
                if (cid < 0) return -1;
                nd = &sc->nodes[nid];
                if (nd->n_props < JKO_JS_MAX_PROPS) {
                    memcpy(nd->prop_names[nd->n_props], pn, JKO_JS_MAX_NAME);
                    nd->prop_node[nd->n_props] = cid;
                    nd->n_props++;
                }
                pp = ve;
            }
            q = pe;
        } else if (strcmp(key, "required") == 0 && *q == '[') {
            const char *re = js_skip_val(q, lim, depth + 1);
            if (!re) return -1;
            const char *rp = q + 1;
            while (rp < re - 1) {
                rp = js_skip_ws(rp, re - 1);
                if (rp >= re - 1) break;
                if (*rp == ',') { rp++; continue; }
                char rn[JKO_JS_MAX_NAME];
                rp = js_parse_str(rp, re - 1, rn, sizeof(rn));
                if (!rp) return -1;
                if (n_req < JKO_JS_MAX_PROPS) memcpy(req_list[n_req++], rn, JKO_JS_MAX_NAME);
            }
            q = re;
        } else if (strcmp(key, "items") == 0 && *q == '{') {
            const char *ie = js_skip_val(q, lim, depth + 1);
            if (!ie) return -1;
            int16_t iid = js_parse_node(sc, q, ie, depth + 1);
            if (iid < 0) return -1;
            nd = &sc->nodes[nid];
            nd->items_node = iid;
            q = ie;
        } else if (strcmp(key, "enum") == 0 && *q == '[') {
            const char *ee = js_skip_val(q, lim, depth + 1);
            if (!ee) return -1;
            const char *ep = q + 1;
            while (ep < ee - 1) {
                ep = js_skip_ws(ep, ee - 1);
                if (ep >= ee - 1) break;
                if (*ep == ',') { ep++; continue; }
                if (*ep == '"') {
                    char ev[JKO_JS_MAX_NAME];
                    ep = js_parse_str(ep, ee - 1, ev, sizeof(ev));
                    if (!ep) return -1;
                    if (nd->n_enum < JKO_JS_MAX_ENUM) memcpy(nd->enum_vals[nd->n_enum++], ev, JKO_JS_MAX_NAME);
                } else {
                    ep = js_skip_val(ep, ee - 1, depth + 1);
                    if (!ep) return -1;
                }
            }
            q = ee;
        } else {
            q = js_skip_val(q, lim, depth + 1);
            if (!q) return -1;
        }
    }

    nd = &sc->nodes[nid];
    if (!has_type) {
        if (nd->n_props > 0) nd->type_mask = JKO_JST_OBJ;
        else if (nd->items_node >= 0) nd->type_mask = JKO_JST_ARR;
        else if (nd->n_enum > 0) nd->type_mask = JKO_JST_STR;
        else nd->type_mask = JKO_JST_ANY;
    } else if (nd->type_mask == 0) {
        return -1;
    }
    // Match required names to property indices
    for (uint16_t r = 0; r < n_req; r++) {
        for (uint16_t i = 0; i < nd->n_props; i++) {
            if (strcmp(req_list[r], nd->prop_names[i]) == 0) {
                nd->req_mask |= (1u << i);
                break;
            }
        }
    }
    return nid;
}

static inline int jko_js_schema_compile(jko_js_schema_t *sc, const char *json_str) {
    if (!sc || !json_str) return -1;
    size_t len = strlen(json_str);
    if (len < 2 || len > 32768) return -1;
    memset(sc, 0, sizeof(*sc));
    int16_t root = js_parse_node(sc, json_str, json_str + len, 0);
    if (root < 0) return -1;
    sc->root = root;
    return 0;
}

/* ---------- Bounded Incremental Character PDA ---------- */

static inline void jko_js_pda_reset(jko_js_pda_t *pda, const jko_js_schema_t *sc) {
    memset(pda, 0, sizeof(*pda));
    pda->schema = sc;
    if (sc && sc->root >= 0) {
        pda->sp = 1;
        pda->st[0].node     = sc->root;
        pda->st[0].phase    = JKO_JSP_VALUE;
        pda->st[0].cur_prop = -1;
    }
}

static inline bool js_is_ws(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

static inline void js_pop_done_value(jko_js_pda_t *pda) {
    pda->sp--;
    if (pda->sp == 0) {
        pda->done = true;
    } else {
        jko_js_frame_t *par = &pda->st[pda->sp - 1];
        if (par->phase == JKO_JSP_OBJ_COLON) par->phase = JKO_JSP_OBJ_AFTER_VAL;
        else if (par->phase == JKO_JSP_ARR_VAL_OR_END || par->phase == JKO_JSP_ARR_VAL_NEED) par->phase = JKO_JSP_ARR_AFTER_VAL;
    }
}

static inline bool js_prefix_matches_prop(const jko_js_node_t *nd, uint32_t seen_mask, const char *buf, uint8_t len) {
    for (uint16_t i = 0; i < nd->n_props; i++) {
        if (seen_mask & (1u << i)) continue;
        if (strncmp(nd->prop_names[i], buf, len) == 0) return true;
    }
    return false;
}

static inline bool js_prefix_matches_enum(const jko_js_node_t *nd, const char *buf, uint8_t len) {
    for (uint16_t i = 0; i < nd->n_enum; i++) {
        if (strncmp(nd->enum_vals[i], buf, len) == 0) return true;
    }
    return false;
}

static inline bool jko_js_pda_step_char(jko_js_pda_t *pda, unsigned char c) {
    if (!pda || !pda->schema) return false;
    if (pda->done) return js_is_ws(c);
    if (pda->sp <= 0 || pda->sp > JKO_JS_MAX_DEPTH) return false;

    for (int iter = 0; iter < 4; iter++) {
        if (pda->done) return js_is_ws(c);
        jko_js_frame_t *f = &pda->st[pda->sp - 1];
        const jko_js_node_t *nd = (f->node >= 0 && f->node < (int16_t)pda->schema->n_nodes)
            ? &pda->schema->nodes[f->node] : NULL;
        uint8_t tm = nd ? nd->type_mask : JKO_JST_ANY;

        switch (f->phase) {
        case JKO_JSP_VALUE:
            if (js_is_ws(c)) return true;
            pda->started = true;
            if (c == '{' && (tm & JKO_JST_OBJ)) {
                f->phase = JKO_JSP_OBJ_KEY_OR_END;
                f->seen_mask = 0;
                return true;
            }
            if (c == '[' && (tm & JKO_JST_ARR)) {
                f->phase = JKO_JSP_ARR_VAL_OR_END;
                return true;
            }
            if (c == '"' && (tm & JKO_JST_STR)) {
                f->phase = JKO_JSP_STR;
                f->sub = 0; f->buf_len = 0; f->buf_ovf = false;
                return true;
            }
            if ((tm & (JKO_JST_NUM | JKO_JST_INT))) {
                if (c == '-') { f->phase = JKO_JSP_NUM; f->sub = 0; return true; }
                if (c == '0') { f->phase = JKO_JSP_NUM; f->sub = 1; return true; }
                if (c >= '1' && c <= '9') { f->phase = JKO_JSP_NUM; f->sub = 2; return true; }
            }
            if ((tm & JKO_JST_BOOL) && (c == 't' || c == 'f')) {
                f->phase = JKO_JSP_LIT;
                const char *lit = (c == 't') ? "true" : "false";
                memcpy(f->buf, lit, strlen(lit) + 1);
                f->sub = 1;
                return true;
            }
            if ((tm & JKO_JST_NULL) && c == 'n') {
                f->phase = JKO_JSP_LIT;
                memcpy(f->buf, "null", 5);
                f->sub = 1;
                return true;
            }
            return false;

        case JKO_JSP_OBJ_KEY_OR_END:
            if (js_is_ws(c)) return true;
            if (c == '}') {
                if (nd && (f->seen_mask & nd->req_mask) != nd->req_mask) return false;
                js_pop_done_value(pda);
                return true;
            }
            if (c == '"') {
                f->phase = JKO_JSP_OBJ_KEY;
                f->sub = 0; f->buf_len = 0; f->buf_ovf = false;
                return true;
            }
            return false;

        case JKO_JSP_OBJ_KEY_NEED:
            if (js_is_ws(c)) return true;
            if (c == '"') {
                f->phase = JKO_JSP_OBJ_KEY;
                f->sub = 0; f->buf_len = 0; f->buf_ovf = false;
                return true;
            }
            return false;

        case JKO_JSP_OBJ_KEY:
            if (f->sub == 1) { // escape char
                f->sub = 0;
                if (f->buf_len + 1 < JKO_JS_MAX_NAME) f->buf[f->buf_len++] = (char)c;
                else f->buf_ovf = true;
                return true;
            }
            if (c == '\\') { f->sub = 1; return true; }
            if (c < 0x20) return false;
            if (c == '"') {
                f->buf[f->buf_len] = '\0';
                int16_t found = -1;
                if (nd && !f->buf_ovf) {
                    for (uint16_t i = 0; i < nd->n_props; i++) {
                        if (strcmp(nd->prop_names[i], f->buf) == 0) { found = (int16_t)i; break; }
                    }
                }
                if (nd && nd->n_props > 0) {
                    if (found >= 0) {
                        if (f->seen_mask & (1u << found)) return false; // duplicate key
                        f->seen_mask |= (1u << found);
                    } else if (!nd->additional_ok) {
                        return false;
                    }
                }
                f->cur_prop = found;
                f->phase = JKO_JSP_OBJ_COLON;
                return true;
            }
            if (f->buf_len + 1 < JKO_JS_MAX_NAME) f->buf[f->buf_len++] = (char)c;
            else f->buf_ovf = true;
            if (nd && nd->n_props > 0 && !nd->additional_ok) {
                if (f->buf_ovf || !js_prefix_matches_prop(nd, f->seen_mask, f->buf, f->buf_len)) return false;
            }
            return true;

        case JKO_JSP_OBJ_COLON:
            if (js_is_ws(c)) return true;
            if (c == ':') {
                if (pda->sp >= JKO_JS_MAX_DEPTH) return false;
                int16_t cnode = (nd && f->cur_prop >= 0 && f->cur_prop < (int16_t)nd->n_props)
                    ? nd->prop_node[f->cur_prop] : -1;
                jko_js_frame_t *cf = &pda->st[pda->sp++];
                memset(cf, 0, sizeof(*cf));
                cf->node     = cnode;
                cf->phase    = JKO_JSP_VALUE;
                cf->cur_prop = -1;
                return true;
            }
            return false;

        case JKO_JSP_OBJ_AFTER_VAL:
            if (js_is_ws(c)) return true;
            if (c == ',') {
                // Reject trailing comma if all allowed properties are already emitted in strict mode
                if (nd && nd->n_props > 0 && !nd->additional_ok) {
                    uint32_t all_m = (nd->n_props >= 32) ? 0xFFFFFFFFu : ((1u << nd->n_props) - 1u);
                    if ((f->seen_mask & all_m) == all_m) return false;
                }
                f->phase = JKO_JSP_OBJ_KEY_NEED;
                return true;
            }
            if (c == '}') {
                if (nd && (f->seen_mask & nd->req_mask) != nd->req_mask) return false;
                js_pop_done_value(pda);
                return true;
            }
            return false;

        case JKO_JSP_ARR_VAL_OR_END:
            if (js_is_ws(c)) return true;
            if (c == ']') { js_pop_done_value(pda); return true; }
            if (pda->sp >= JKO_JS_MAX_DEPTH) return false;
            {
                jko_js_frame_t *cf = &pda->st[pda->sp++];
                memset(cf, 0, sizeof(*cf));
                cf->node     = nd ? nd->items_node : -1;
                cf->phase    = JKO_JSP_VALUE;
                cf->cur_prop = -1;
            }
            continue; // reprocess c as start of child value

        case JKO_JSP_ARR_VAL_NEED:
            if (js_is_ws(c)) return true;
            if (c == ']') return false;
            if (pda->sp >= JKO_JS_MAX_DEPTH) return false;
            {
                jko_js_frame_t *cf = &pda->st[pda->sp++];
                memset(cf, 0, sizeof(*cf));
                cf->node     = nd ? nd->items_node : -1;
                cf->phase    = JKO_JSP_VALUE;
                cf->cur_prop = -1;
            }
            continue;

        case JKO_JSP_ARR_AFTER_VAL:
            if (js_is_ws(c)) return true;
            if (c == ',') { f->phase = JKO_JSP_ARR_VAL_NEED; return true; }
            if (c == ']') { js_pop_done_value(pda); return true; }
            return false;

        case JKO_JSP_STR:
            if (f->sub >= 2) { // \uXXXX hex digits remaining: sub = 2 + remaining (2..5)
                if (!isxdigit(c)) return false;
                f->sub--;
                if (f->sub == 2) f->sub = 0;
                return true;
            }
            if (f->sub == 1) { // escape char
                if (c == 'u') { f->sub = 6; return true; }
                if (c != '"' && c != '\\' && c != '/' && c != 'b' && c != 'f' && c != 'n' && c != 'r' && c != 't')
                    return false;
                f->sub = 0;
                if (f->buf_len + 1 < JKO_JS_MAX_NAME) f->buf[f->buf_len++] = (char)c;
                else f->buf_ovf = true;
                return true;
            }
            if (c == '\\') { f->sub = 1; return true; }
            if (c < 0x20) return false;
            if (c == '"') {
                f->buf[f->buf_len] = '\0';
                if (nd && nd->n_enum > 0) {
                    bool ok = false;
                    if (!f->buf_ovf) {
                        for (uint16_t i = 0; i < nd->n_enum; i++) {
                            if (strcmp(nd->enum_vals[i], f->buf) == 0) { ok = true; break; }
                        }
                    }
                    if (!ok) return false;
                }
                js_pop_done_value(pda);
                return true;
            }
            if (f->buf_len + 1 < JKO_JS_MAX_NAME) f->buf[f->buf_len++] = (char)c;
            else f->buf_ovf = true;
            if (nd && nd->n_enum > 0) {
                if (f->buf_ovf || !js_prefix_matches_enum(nd, f->buf, f->buf_len)) return false;
            }
            return true;

        case JKO_JSP_NUM:
            if (f->sub == 0) { // after '-'
                if (c == '0') { f->sub = 1; return true; }
                if (c >= '1' && c <= '9') { f->sub = 2; return true; }
                return false;
            }
            if (f->sub == 2 && c >= '0' && c <= '9') return true;
            if ((f->sub == 1 || f->sub == 2) && c == '.' && (tm & JKO_JST_NUM)) { f->sub = 3; return true; }
            if (f->sub == 3) { if (c >= '0' && c <= '9') { f->sub = 4; return true; } return false; }
            if (f->sub == 4 && c >= '0' && c <= '9') return true;
            if ((f->sub == 1 || f->sub == 2 || f->sub == 4) && (c == 'e' || c == 'E') && (tm & JKO_JST_NUM)) { f->sub = 5; return true; }
            if (f->sub == 5) {
                if (c == '+' || c == '-') { f->sub = 6; return true; }
                if (c >= '0' && c <= '9') { f->sub = 7; return true; }
                return false;
            }
            if (f->sub == 6) { if (c >= '0' && c <= '9') { f->sub = 7; return true; } return false; }
            if (f->sub == 7 && c >= '0' && c <= '9') return true;
            // End of number -> pop and re-process delimiter c in parent!
            if (f->sub == 1 || f->sub == 2 || f->sub == 4 || f->sub == 7) {
                js_pop_done_value(pda);
                continue;
            }
            return false;

        case JKO_JSP_LIT:
            if (f->buf[f->sub] == '\0') {
                js_pop_done_value(pda);
                continue;
            }
            if ((char)c != f->buf[f->sub]) return false;
            f->sub++;
            if (f->buf[f->sub] == '\0') js_pop_done_value(pda);
            return true;
        }
    }
    return false;
}

static inline bool jko_js_pda_feed(jko_js_pda_t *pda, const char *piece, size_t len) {
    for (size_t i = 0; i < len; i++) {
        if (!jko_js_pda_step_char(pda, (unsigned char)piece[i])) return false;
    }
    return true;
}

static inline bool jko_js_pda_can_accept(const jko_js_pda_t *pda, const char *piece, size_t len) {
    if (len == 0) return false;
    jko_js_pda_t tmp = *pda;
    return jko_js_pda_feed(&tmp, piece, len);
}

static inline bool jko_js_pda_validate(const char *schema_json, const char *text) {
    if (!schema_json || !text) return false;
    jko_js_schema_t sc;
    if (jko_js_schema_compile(&sc, schema_json) != 0) return false;
    jko_js_pda_t pda;
    jko_js_pda_reset(&pda, &sc);
    if (!jko_js_pda_feed(&pda, text, strlen(text))) return false;
    // Allow trailing number completion at EOF
    if (!pda.done && pda.sp == 1 && pda.st[0].phase == JKO_JSP_NUM &&
        (pda.st[0].sub == 1 || pda.st[0].sub == 2 || pda.st[0].sub == 4 || pda.st[0].sub == 7)) {
        pda.done = true;
    }
    return pda.done;
}
#endif /* JKO_JS_DECL_ONLY */
