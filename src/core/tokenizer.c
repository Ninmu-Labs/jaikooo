#include "jaikooo.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *ptr;
    uint32_t    len;
} str_view_t;

typedef struct {
    uint64_t hash;
    uint32_t id; // UINT32_MAX = empty
} hash_slot_t;

struct jko_tokenizer {
    uint32_t     n_vocab;
    uint32_t     eos_id;
    uint32_t     im_start_id;
    uint32_t     im_end_id;
    uint32_t     think_start_id;
    uint32_t     think_end_id;
    bool         is_o200k;     // true for tokenizer.ggml.pre == "inkling2" or "o200k"
    str_view_t  *tokens;       // [n_vocab], pointing directly into mmap'd GGUF (zero copy!)
    uint8_t     *is_control;   // [n_vocab], 1 for control/special tokens (never emitted in literal mode)
    hash_slot_t *tok_ht;       // open-addressing hash table token -> id
    uint32_t     tok_ht_mask;
    hash_slot_t *merge_ht;     // open-addressing hash table "a b" -> rank
    uint32_t     merge_ht_mask;
    char         byte_to_utf8[256][4];
    uint8_t      byte_to_utf8_len[256];
    int16_t      unicode_to_byte[512]; // codepoint -> byte (0..255), -1 if invalid
};

static uint64_t fnv1a(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1;
}

static uint64_t fnv1a_pair(const char *a, size_t al, const char *b, size_t bl) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < al; i++) { h ^= (uint8_t)a[i]; h *= 1099511628211ULL; }
    h ^= (uint8_t)' '; h *= 1099511628211ULL;
    for (size_t i = 0; i < bl; i++) { h ^= (uint8_t)b[i]; h *= 1099511628211ULL; }
    return h ? h : 1;
}

static void init_gpt2_byte_tables(jko_tokenizer_t *t) {
    for (int i = 0; i < 512; i++) t->unicode_to_byte[i] = -1;
    bool printable[256] = {false};
    for (int b = 33; b <= 126; b++) printable[b] = true;
    for (int b = 161; b <= 172; b++) printable[b] = true;
    for (int b = 174; b <= 255; b++) printable[b] = true;

    int next_cp = 256;
    for (int b = 0; b < 256; b++) {
        int cp = printable[b] ? b : next_cp++;
        t->unicode_to_byte[cp] = (int16_t)b;
        if (cp < 0x80) {
            t->byte_to_utf8[b][0] = (char)cp;
            t->byte_to_utf8_len[b] = 1;
        } else {
            t->byte_to_utf8[b][0] = (char)(0xC0 | (cp >> 6));
            t->byte_to_utf8[b][1] = (char)(0x80 | (cp & 0x3F));
            t->byte_to_utf8_len[b] = 2;
        }
    }
}

static uint32_t tok_lookup(const jko_tokenizer_t *t, const char *s, size_t len) {
    if (!t || !t->tok_ht || !t->tokens || t->n_vocab == 0) return UINT32_MAX;
    uint64_t h = fnv1a(s, len);
    uint32_t idx = (uint32_t)h & t->tok_ht_mask;
    while (t->tok_ht[idx].id != UINT32_MAX) {
        if (t->tok_ht[idx].hash == h) {
            uint32_t id = t->tok_ht[idx].id;
            if (t->tokens[id].len == len && memcmp(t->tokens[id].ptr, s, len) == 0) return id;
        }
        idx = (idx + 1) & t->tok_ht_mask;
    }
    return UINT32_MAX;
}

static uint32_t merge_lookup(const jko_tokenizer_t *t, const char *a, size_t al, const char *b, size_t bl) {
    if (!t->merge_ht) return UINT32_MAX;
    uint64_t h = fnv1a_pair(a, al, b, bl);
    uint32_t idx = (uint32_t)h & t->merge_ht_mask;
    while (t->merge_ht[idx].id != UINT32_MAX) {
        if (t->merge_ht[idx].hash == h) return t->merge_ht[idx].id;
        idx = (idx + 1) & t->merge_ht_mask;
    }
    return UINT32_MAX;
}

static uint32_t next_pow2(uint32_t x) {
    uint32_t p = 1;
    while (p < x) p <<= 1;
    return p;
}

__attribute__((noinline))
static bool tr_bytes(const uint8_t *base, size_t size, size_t *pos, void *dst, size_t n) {
    if (n > size - *pos) return false;
    if (dst) memcpy(dst, base + *pos, n);
    *pos += n;
    return true;
}

__attribute__((noinline))
static bool tr_str(const uint8_t *base, size_t size, size_t *pos, const char **sp, uint64_t *sl) {
    if (!tr_bytes(base, size, pos, sl, 8) || *sl > size - *pos) return false;
    *sp = (const char *)(base + *pos);
    *pos += (size_t)*sl;
    return true;
}

// Parse tokenizer arrays directly from mmap'd GGUF file (zero string copying!)
jko_tokenizer_t *jko_tokenizer_load_gguf(const jko_gguf_t *g) {
    if (!g || !g->mmap_base || g->file_size < 24) return NULL;
    const uint8_t *base = (const uint8_t *)g->mmap_base;
    size_t size = g->file_size;
    size_t pos = 24; // after magic(4), ver(4), n_tensors(8), n_kv(8)

    jko_tokenizer_t *t = calloc(1, sizeof(*t));
    if (!t) return NULL;
    init_gpt2_byte_tables(t);
    t->eos_id = 248046;

    uint8_t *tok_types = NULL;
    uint64_t tok_types_cnt = 0;

    for (uint64_t i = 0; i < g->n_kv && pos < size; i++) {
        const char *k = NULL; uint64_t klen = 0; uint32_t vt = 0;
        if (!tr_str(base, size, &pos, &k, &klen) || !tr_bytes(base, size, &pos, &vt, 4)) goto fail;

        bool is_tokens     = (klen == 21 && memcmp(k, "tokenizer.ggml.tokens", 21) == 0);
        bool is_merges     = (klen == 21 && memcmp(k, "tokenizer.ggml.merges", 21) == 0);
        bool is_token_type = (klen == 25 && memcmp(k, "tokenizer.ggml.token_type", 25) == 0);
        bool is_eos        = (klen == 27 && memcmp(k, "tokenizer.ggml.eos_token_id", 27) == 0);
        bool is_pre        = (klen == 18 && memcmp(k, "tokenizer.ggml.pre", 18) == 0);

        if (is_eos && (vt == 4 || vt == 5)) {
            if (!tr_bytes(base, size, &pos, &t->eos_id, 4)) goto fail;
        } else if (is_pre && vt == 8) {
            const char *sp = NULL; uint64_t sl = 0;
            if (!tr_str(base, size, &pos, &sp, &sl)) goto fail;
            if ((sl == 8 && memcmp(sp, "inkling2", 8) == 0) ||
                (sl >= 5 && memcmp(sp, "o200k", 5) == 0) ||
                (sl >= 5 && memcmp(sp, "joyai", 5) == 0) ||
                (sl >= 8 && memcmp(sp, "deepseek", 8) == 0)) {
                t->is_o200k = true;
            }
        } else if (is_tokens && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!tr_bytes(base, size, &pos, &et, 4) || !tr_bytes(base, size, &pos, &cnt, 8) ||
                et != 8 || cnt == 0 || cnt > (1ULL << 24)) goto fail;
            free(t->tokens); free(t->tok_ht);
            t->n_vocab = (uint32_t)cnt;
            t->tokens  = malloc((size_t)cnt * sizeof(str_view_t));
            uint32_t ht_sz = next_pow2((uint32_t)(cnt * 2));
            t->tok_ht      = malloc((size_t)ht_sz * sizeof(hash_slot_t));
            if (!t->tokens || !t->tok_ht) goto fail;
            t->tok_ht_mask = ht_sz - 1;
            for (uint32_t s = 0; s < ht_sz; s++) t->tok_ht[s].id = UINT32_MAX;

            for (uint64_t j = 0; j < cnt; j++) {
                const char *sp = NULL; uint64_t sl = 0;
                if (!tr_str(base, size, &pos, &sp, &sl)) goto fail;
                t->tokens[j].ptr = sp;
                t->tokens[j].len = (uint32_t)sl;
                uint64_t h = fnv1a(sp, (size_t)sl);
                uint32_t slot = (uint32_t)h & t->tok_ht_mask;
                while (t->tok_ht[slot].id != UINT32_MAX) slot = (slot + 1) & t->tok_ht_mask;
                t->tok_ht[slot].hash = h;
                t->tok_ht[slot].id   = (uint32_t)j;
            }
        } else if (is_merges && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!tr_bytes(base, size, &pos, &et, 4) || !tr_bytes(base, size, &pos, &cnt, 8) ||
                et != 8 || cnt > (1ULL << 24)) goto fail;
            free(t->merge_ht); t->merge_ht = NULL;
            if (cnt > 0) {
                uint32_t ht_sz = next_pow2((uint32_t)(cnt * 2));
                t->merge_ht      = malloc((size_t)ht_sz * sizeof(hash_slot_t));
                if (!t->merge_ht) goto fail;
                t->merge_ht_mask = ht_sz - 1;
                for (uint32_t s = 0; s < ht_sz; s++) t->merge_ht[s].id = UINT32_MAX;
            }
            for (uint64_t j = 0; j < cnt; j++) {
                const char *sp = NULL; uint64_t sl = 0;
                if (!tr_str(base, size, &pos, &sp, &sl)) goto fail;
                uint64_t h = fnv1a(sp, (size_t)sl);
                uint32_t slot = (uint32_t)h & t->merge_ht_mask;
                while (t->merge_ht[slot].id != UINT32_MAX) slot = (slot + 1) & t->merge_ht_mask;
                t->merge_ht[slot].hash = h;
                t->merge_ht[slot].id   = (uint32_t)j;
            }
        } else if (is_token_type && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0, tot = 0;
            if (!tr_bytes(base, size, &pos, &et, 4) || !tr_bytes(base, size, &pos, &cnt, 8)) goto fail;
            if ((et == 4 || et == 5) && cnt > 0 && cnt <= (1ULL << 22) &&
                !__builtin_mul_overflow(cnt, 4ULL, &tot) && tot <= size - pos) {
                free(tok_types);
                tok_types = calloc((size_t)cnt, 1);
                if (!tok_types) goto fail;
                tok_types_cnt = cnt;
                for (uint64_t j = 0; j < cnt; j++) {
                    int32_t tt = 0;
                    memcpy(&tt, base + pos + (size_t)j * 4, 4);
                    if (tt == 3) tok_types[j] = 1; // GGUF CONTROL token
                }
                pos += (size_t)tot;
            } else {
                static const uint8_t sz_tbl[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
                if (et < 13 && sz_tbl[et] > 0 && !__builtin_mul_overflow(cnt, (uint64_t)sz_tbl[et], &tot) &&
                    tr_bytes(base, size, &pos, NULL, (size_t)tot)) {
                } else goto fail;
            }
        } else {
            static const uint8_t sz_tbl[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
            if (vt == 8) {
                const char *sp = NULL; uint64_t sl = 0;
                if (!tr_str(base, size, &pos, &sp, &sl)) goto fail;
            } else if (vt == 9) {
                uint32_t et = 0; uint64_t cnt = 0;
                if (!tr_bytes(base, size, &pos, &et, 4) || !tr_bytes(base, size, &pos, &cnt, 8)) goto fail;
                if (et < 13 && sz_tbl[et] > 0) {
                    uint64_t tot = 0;
                    if (__builtin_mul_overflow(cnt, (uint64_t)sz_tbl[et], &tot) || !tr_bytes(base, size, &pos, NULL, (size_t)tot)) goto fail;
                } else if (et == 8) {
                    for (uint64_t j = 0; j < cnt; j++) {
                        const char *sp = NULL; uint64_t sl = 0;
                        if (!tr_str(base, size, &pos, &sp, &sl)) goto fail;
                    }
                } else goto fail;
            } else if (vt < 13 && sz_tbl[vt] > 0) {
                if (!tr_bytes(base, size, &pos, NULL, sz_tbl[vt])) goto fail;
            } else goto fail;
        }
    }

    if (t->n_vocab == 0 || !t->tokens || !t->tok_ht) goto fail;

    t->im_start_id    = tok_lookup(t, "<|im_start|>", 12);
    t->im_end_id      = tok_lookup(t, "<|im_end|>", 10);
    if (t->im_end_id == UINT32_MAX) {
        t->im_end_id  = tok_lookup(t, "<|end_message|>", 15);
    }
    t->think_start_id = tok_lookup(t, "<think>", 7);
    if (t->think_start_id == UINT32_MAX) {
        t->think_start_id = tok_lookup(t, "<|content_thinking|>", 20);
    }
    t->think_end_id   = tok_lookup(t, "</think>", 8);
    if (t->think_end_id == UINT32_MAX) {
        t->think_end_id = tok_lookup(t, "<|content_text|>", 16);
    }

    if (t->n_vocab > 0) {
        t->is_control = calloc(t->n_vocab, 1);
        if (!t->is_control) {
            free(tok_types);
            jko_tokenizer_free(t);
            return NULL;
        }
        if (tok_types) {
            uint64_t ncopy = (tok_types_cnt < t->n_vocab) ? tok_types_cnt : t->n_vocab;
            memcpy(t->is_control, tok_types, (size_t)ncopy);
        }
        const uint32_t known_ctrl[5] = {
            t->eos_id, t->im_start_id, t->im_end_id, t->think_start_id, t->think_end_id
        };
        for (int k = 0; k < 5; k++) {
            if (known_ctrl[k] < t->n_vocab) t->is_control[known_ctrl[k]] = 1;
        }
        for (uint32_t j = 0; j < t->n_vocab; j++) {
            const char *s = t->tokens[j].ptr;
            uint32_t sl = t->tokens[j].len;
            if (sl >= 4 && s[0] == '<' && s[sl - 1] == '>' &&
                ((s[1] == '|' && s[sl - 2] == '|') ||
                 (sl >= 8 && (unsigned char)s[1] == 0xEF && (unsigned char)s[2] == 0xBD && (unsigned char)s[3] == 0x9C))) {
                t->is_control[j] = 1;
            }
#ifdef JKO_BRAID_TOK
            if ((sl == 10 && memcmp(s, "\xEF\xBD\x9C" "DSML\xEF\xBD\x9C", 10) == 0) ||
                (sl == 6 && memcmp(s, "<dsml:", 6) == 0) ||
                (sl == 7 && memcmp(s, "</dsml:", 7) == 0)) {
                t->is_control[j] = 1;
            }
#endif
        }
    }
    free(tok_types);
    return t;

fail:
    free(tok_types);
    jko_tokenizer_free(t);
    return NULL;
}

void jko_tokenizer_free(jko_tokenizer_t *t) {
    if (!t) return;
    free(t->tokens);
    free(t->is_control);
    free(t->tok_ht);
    free(t->merge_ht);
    free(t);
}

uint32_t jko_tokenizer_lookup_special(const jko_tokenizer_t *t, const char *token_str) {
    if (!t || !token_str || !token_str[0]) return UINT32_MAX;
    return tok_lookup(t, token_str, strlen(token_str));
}

bool jko_tokenizer_is_control(const jko_tokenizer_t *t, uint32_t id) {
    return t && t->is_control && id < t->n_vocab && t->is_control[id] != 0;
}

uint32_t jko_tok_eos(const jko_tokenizer_t *t)      { return t->eos_id; }
uint32_t jko_tok_im_start(const jko_tokenizer_t *t) { return t->im_start_id; }
uint32_t jko_tok_im_end(const jko_tokenizer_t *t)   { return t->im_end_id; }
uint32_t jko_tok_think_end(const jko_tokenizer_t *t){ return t->think_end_id; }
uint32_t jko_tok_think_start(const jko_tokenizer_t *t){ return t->think_start_id; }

// Encode a plain text chunk (without special tokens) via GPT-2/Qwen4 byte-level BPE.
// Returns emitted token count (>=0), or -1 on allocation failure. Sets *out_truncated if max_out reached early.
static int bpe_encode_chunk(const jko_tokenizer_t *t, const char *text, size_t len,
                            uint32_t *out, int max_out, bool forbid_control, bool *out_truncated) {
    if (len == 0) return 0;
    if (max_out <= 0) { if (out_truncated) *out_truncated = true; return 0; }
    // Map raw bytes -> GPT-2 unicode glyph symbols
    typedef struct { char *s; size_t len; } sym_t;
    sym_t *syms = malloc(len * sizeof(sym_t));
    if (!syms) return -1;
    size_t n = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t b = (uint8_t)text[i];
        uint8_t ul = t->byte_to_utf8_len[b];
        syms[n].s = malloc(ul + 1);
        if (!syms[n].s) {
            for (size_t k = 0; k < n; k++) free(syms[k].s);
            free(syms);
            return -1;
        }
        memcpy(syms[n].s, t->byte_to_utf8[b], ul);
        syms[n].s[ul] = '\0';
        syms[n].len = ul;
        n++;
    }

    // Standard greedy BPE merge loop (lowest merge rank first)
    bool oom = false;
    while (n >= 2) {
        uint32_t best_rank = UINT32_MAX;
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < n; i++) {
            uint32_t r = merge_lookup(t, syms[i].s, syms[i].len, syms[i + 1].s, syms[i + 1].len);
            if (r < best_rank) {
                if (forbid_control && t->is_control) {
                    size_t ml = syms[i].len + syms[i + 1].len;
                    char stack_m[128];
                    char *mb = (ml < sizeof(stack_m)) ? stack_m : malloc(ml + 1);
                    if (!mb) { oom = true; break; }
                    memcpy(mb, syms[i].s, syms[i].len);
                    memcpy(mb + syms[i].len, syms[i + 1].s, syms[i + 1].len);
                    uint32_t mid = tok_lookup(t, mb, ml);
                    if (mb != stack_m) free(mb);
                    if (mid < t->n_vocab && t->is_control[mid]) continue;
                }
                best_rank = r;
                best_i    = i;
            }
        }
        if (oom || best_rank == UINT32_MAX) break;

        size_t nl = syms[best_i].len + syms[best_i + 1].len;
        char *merged = malloc(nl + 1);
        if (!merged) { oom = true; break; }
        memcpy(merged, syms[best_i].s, syms[best_i].len);
        memcpy(merged + syms[best_i].len, syms[best_i + 1].s, syms[best_i + 1].len);
        merged[nl] = '\0';
        free(syms[best_i].s);
        free(syms[best_i + 1].s);
        syms[best_i].s   = merged;
        syms[best_i].len = nl;
        for (size_t j = best_i + 1; j + 1 < n; j++) syms[j] = syms[j + 1];
        n--;
    }

    int count = 0;
    for (size_t i = 0; i < n; i++) {
        if (!oom) {
            uint32_t id = tok_lookup(t, syms[i].s, syms[i].len);
            if (id != UINT32_MAX && (!forbid_control || !jko_tokenizer_is_control(t, id))) {
                if (count < max_out) out[count++] = id;
                else if (out_truncated) *out_truncated = true;
            }
        }
        free(syms[i].s);
    }
    free(syms);
    return oom ? -1 : count;
}

static inline bool is_ascii_upper(unsigned char c) { return c >= 'A' && c <= 'Z'; }
static inline bool is_ascii_lower_or_utf8(unsigned char c) { return (c >= 'a' && c <= 'z') || c >= 0x80; }
static inline bool is_ascii_letter(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80;
}
static inline bool is_ascii_digit(unsigned char c) { return c >= '0' && c <= '9'; }
static inline bool is_ascii_space(unsigned char c) { return c == ' ' || c == '\t' || c == '\v' || c == '\f'; }
static inline bool is_newline(unsigned char c)     { return c == '\n' || c == '\r'; }
static inline bool is_ws(unsigned char c)          { return is_ascii_space(c) || is_newline(c); }

#ifndef JKO_NANO_TOK
static bool is_special_at(const jko_tokenizer_t *t, const char *text, size_t i, size_t len, uint32_t *out_id, size_t *out_len) {
    size_t sl = 0;
#ifdef JKO_BRAID_TOK
    static const char *const dsml_toks[] = { "\xEF\xBD\x9C" "DSML\xEF\xBD\x9C", "<dsml:", "</dsml:" };
    for (int k = 0; k < 3; k++) {
        size_t kl = strlen(dsml_toks[k]);
        if (i + kl <= len && memcmp(text + i, dsml_toks[k], kl) == 0) { sl = kl; break; }
    }
#endif
    if (!sl) {
        if (text[i] != '<' || i + 3 >= len) return false;
        bool cand = (text[i + 1] == '|') ||
            ((unsigned char)text[i + 1] == 0xEF && (unsigned char)text[i + 2] == 0xBD && (unsigned char)text[i + 3] == 0x9C) ||
            (i + 7 <= len && memcmp(text + i, "<think>", 7) == 0) ||
            (i + 8 <= len && memcmp(text + i, "</think>", 8) == 0);
        if (!cand) return false;
        size_t max_sl = len - i;
        if (max_sl > 40) max_sl = 40;
        for (size_t s = 4; s <= max_sl; s++) {
            char c = text[i + s - 1];
            if (c == '<' || c == '\n' || c == '\r') break;
            if (c == '>') { sl = s; break; }
        }
    }
    if (!sl) return false;
    uint32_t id = tok_lookup(t, text + i, sl);
    if (id == UINT32_MAX) return false;
    if (out_id)  *out_id  = id;
    if (out_len) *out_len = sl;
    return true;
}

static size_t match_contraction(const char *s, size_t i, size_t len) {
    if (s[i] != '\'' || i + 1 >= len) return 0;
    unsigned char c1 = (unsigned char)s[i + 1];
    unsigned char l1 = (c1 >= 'A' && c1 <= 'Z') ? (unsigned char)(c1 + 32) : c1;
    if (i + 2 < len) {
        unsigned char c2 = (unsigned char)s[i + 2];
        unsigned char l2 = (c2 >= 'A' && c2 <= 'Z') ? (unsigned char)(c2 + 32) : c2;
        if ((l1 == 'r' && l2 == 'e') || (l1 == 'v' && l2 == 'e') || (l1 == 'l' && l2 == 'l')) return 3;
    }
    if (l1 == 's' || l1 == 't' || l1 == 'm' || l1 == 'd') return 2;
    return 0;
}

// o200k_base / inkling2 case-aware word matcher (Body1: U* Lw+ C?, Body2: U+ Lw* C?)
static size_t o200k_match_word(const jko_tokenizer_t *t, const char *s, size_t i, size_t len, bool parse_special) {
    unsigned char c0 = (unsigned char)s[i];
    bool can_pfx = (!is_newline(c0) && !is_ascii_letter(c0) && !is_ascii_digit(c0) &&
                    !(parse_special && is_special_at(t, s, i, len, NULL, NULL)));
    // Try Body1 (U* Lw+ C?) with prefix, then without prefix
    for (int pfx = can_pfx ? 1 : 0; pfx >= 0; pfx--) {
        size_t p = i + (size_t)pfx;
        if (p >= len || (parse_special && is_special_at(t, s, p, len, NULL, NULL))) continue;
        while (p < len && is_ascii_upper((unsigned char)s[p]) &&
               !(parse_special && is_special_at(t, s, p, len, NULL, NULL))) p++;
        size_t lw0 = p;
        while (p < len && is_ascii_lower_or_utf8((unsigned char)s[p]) &&
               !(parse_special && is_special_at(t, s, p, len, NULL, NULL))) p++;
        if (p > lw0) {
            p += match_contraction(s, p, len);
            return p;
        }
    }
    // Try Body2 (U+ Lw* C?) with prefix, then without prefix
    for (int pfx = can_pfx ? 1 : 0; pfx >= 0; pfx--) {
        size_t p = i + (size_t)pfx;
        if (p >= len || (parse_special && is_special_at(t, s, p, len, NULL, NULL))) continue;
        size_t u0 = p;
        while (p < len && is_ascii_upper((unsigned char)s[p]) &&
               !(parse_special && is_special_at(t, s, p, len, NULL, NULL))) p++;
        if (p > u0) {
            while (p < len && is_ascii_lower_or_utf8((unsigned char)s[p]) &&
                   !(parse_special && is_special_at(t, s, p, len, NULL, NULL))) p++;
            p += match_contraction(s, p, len);
            return p;
        }
    }
    return 0;
}
#endif

#ifdef JKO_NANO_TOK
// Mistral Tekken-num3 word matcher: CamelCase-aware, no English contractions!
static size_t tekken_match_word(const char *s, size_t i, size_t len) {
    size_t p = i;
    unsigned char c = (unsigned char)s[p];
    if (!is_newline(c) && !is_ascii_letter(c) && !is_ascii_digit(c) && c < 0x80) {
        if (p + 1 < len && (is_ascii_letter((unsigned char)s[p + 1]) || (unsigned char)s[p + 1] >= 0x80)) p++;
        else return 0;
    }
    size_t u0 = p;
    while (p < len && is_ascii_upper((unsigned char)s[p])) p++;
    if (p < len && is_ascii_lower_or_utf8((unsigned char)s[p])) {
        while (p < len && is_ascii_lower_or_utf8((unsigned char)s[p])) p++;
        return p;
    }
    if (p > u0) return p;
    return 0;
}
#endif

__attribute__((noinline))
static int tokenizer_encode_impl(const jko_tokenizer_t *t, const char *text, uint32_t *out, int max_out,
                                 bool parse_special, bool fail_on_trunc) {
    if (!t || !text || !out || max_out < 0) return -1;
    // Qwen2/Qwen4 GPT-2 byte-level BPE pre-tokenizer, plus o200k / inkling2 / tekken-num3 pre-tokenizer!
    size_t len = strlen(text);
    if (len == 0) return 0;
    if (max_out == 0) return fail_on_trunc ? -1 : 0;
    int total = 0;
    size_t i = 0;
    bool truncated = false;
    while (i < len && total < max_out) {
#ifdef JKO_NANO_TOK
        // Tekken-num3 pre-tokenizer (Mistral 5 Nano): plain text only (control tokens emitted by template!)
        size_t start = i;
        unsigned char c0 = (unsigned char)text[i];
        size_t we = (!is_ascii_digit(c0)) ? tekken_match_word(text, i, len) : 0;
        if (we > i) {
            i = we;
        } else if (is_ascii_digit(c0)) {
            // Right-aligned groups of 3 digits (\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})))
            size_t d_end = i;
            while (d_end < len && is_ascii_digit((unsigned char)text[d_end])) d_end++;
            size_t rem = (d_end - i) % 3;
            i += (rem ? rem : 3);
        } else if ((!is_ws(c0) && !is_ascii_letter(c0) && !is_ascii_digit(c0)) ||
                   (c0 == ' ' && i + 1 < len && !is_ws((unsigned char)text[i + 1]) &&
                    !is_ascii_letter((unsigned char)text[i + 1]) && !is_ascii_digit((unsigned char)text[i + 1]))) {
            if (c0 == ' ') i++;
            while (i < len && !is_ws((unsigned char)text[i]) &&
                   !is_ascii_letter((unsigned char)text[i]) && !is_ascii_digit((unsigned char)text[i])) i++;
            while (i < len && (is_newline((unsigned char)text[i]) || text[i] == '/')) i++;
        } else if (is_ws(c0)) {
            size_t j = i;
            size_t last_nl = SIZE_MAX;
            while (j < len && is_ws((unsigned char)text[j])) {
                if (is_newline((unsigned char)text[j])) last_nl = j;
                j++;
            }
            if (last_nl != SIZE_MAX) i = last_nl + 1;
            else if (j < len && j - i > 1) i = j - 1;
            else i = j;
        } else {
            i++;
        }
        if (i == start) i++;
        int cn = bpe_encode_chunk(t, text + start, i - start, out + total, max_out - total, !parse_special, &truncated);
        if (cn < 0) return -1;
        total += cn;
#else
        uint32_t sp_id = 0;
        size_t   sp_len = 0;
        if (parse_special && is_special_at(t, text, i, len, &sp_id, &sp_len)) {
            out[total++] = sp_id;
            i += sp_len;
            continue;
        }

        size_t start = i;
        unsigned char c0 = (unsigned char)text[i];

        if (t->is_o200k) {
            size_t we = (!is_ascii_digit(c0)) ? o200k_match_word(t, text, i, len, parse_special) : 0;
            if (we > i) {
                i = we;
            } else if (is_ascii_digit(c0)) {
                // o200k / inkling2: up to 3 consecutive digits (\p{N}{1,3})
                int nd = 0;
                while (i < len && nd < 3 && is_ascii_digit((unsigned char)text[i])) { i++; nd++; }
            } else if ((!is_ws(c0) && !is_ascii_letter(c0) && !is_ascii_digit(c0)) ||
                       (c0 == ' ' && i + 1 < len && !is_ws((unsigned char)text[i + 1]) &&
                        !is_ascii_letter((unsigned char)text[i + 1]) && !is_ascii_digit((unsigned char)text[i + 1]) &&
                        !(parse_special && is_special_at(t, text, i + 1, len, NULL, NULL)))) {
                if (c0 == ' ') i++;
                while (i < len && !is_ws((unsigned char)text[i]) &&
                       !is_ascii_letter((unsigned char)text[i]) && !is_ascii_digit((unsigned char)text[i]) &&
                       !(parse_special && is_special_at(t, text, i, len, NULL, NULL))) i++;
                while (i < len && (is_newline((unsigned char)text[i]) || text[i] == '/')) i++;
            } else if (is_ws(c0)) {
                size_t j = i;
                size_t last_nl = SIZE_MAX;
                while (j < len && is_ws((unsigned char)text[j])) {
                    if (is_newline((unsigned char)text[j])) last_nl = j;
                    j++;
                }
                if (last_nl != SIZE_MAX) i = last_nl + 1;
                else if (j < len && j - i > 1) i = j - 1;
                else i = j;
            } else {
                i++;
            }
            if (i == start) i++;
            int cn = bpe_encode_chunk(t, text + start, i - start, out + total, max_out - total, !parse_special, &truncated);
            if (cn < 0) return -1;
            total += cn;
            continue;
        }

        // 1. English contractions ('s, 't, 're, 've, 'm, 'll, 'd)
        size_t cl = match_contraction(text, i, len);
        if (cl > 0) {
            i += cl;
        }
        // 2. Single ASCII digit (\p{N})
        else if (is_ascii_digit(c0)) {
            i++;
        }
        // 3. Optional single non-letter/non-digit/non-newline prefix + letters
        else if (is_ascii_letter(c0) ||
                 (!is_newline(c0) && !is_ascii_digit(c0) && i + 1 < len &&
                  is_ascii_letter((unsigned char)text[i + 1]) &&
                  !(parse_special && is_special_at(t, text, i, len, NULL, NULL)))) {
            if (!is_ascii_letter(c0)) i++;
            while (i < len && is_ascii_letter((unsigned char)text[i]) &&
                   !(parse_special && is_special_at(t, text, i, len, NULL, NULL))) i++;
        }
        // 4. Optional single space + punctuation run + trailing newlines
        else if ((!is_ws(c0) && !is_ascii_letter(c0) && !is_ascii_digit(c0)) ||
                 (c0 == ' ' && i + 1 < len && !is_ws((unsigned char)text[i + 1]) &&
                  !is_ascii_letter((unsigned char)text[i + 1]) && !is_ascii_digit((unsigned char)text[i + 1]) &&
                  !(parse_special && is_special_at(t, text, i + 1, len, NULL, NULL)))) {
            if (c0 == ' ') i++;
            while (i < len && !is_ws((unsigned char)text[i]) &&
                   !is_ascii_letter((unsigned char)text[i]) && !is_ascii_digit((unsigned char)text[i]) &&
                   !(parse_special && is_special_at(t, text, i, len, NULL, NULL))) i++;
            while (i < len && is_newline((unsigned char)text[i])) i++;
        }
        // 5. Whitespace runs: \s*[\r\n]+ | \s+(?!\S) | \s+
        else if (is_ws(c0)) {
            size_t j = i;
            size_t last_nl = SIZE_MAX;
            while (j < len && is_ws((unsigned char)text[j])) {
                if (is_newline((unsigned char)text[j])) last_nl = j;
                j++;
            }
            if (last_nl != SIZE_MAX) {
                i = last_nl + 1;
            } else if (j < len && j - i > 1) {
                // Leave last space to attach to the next word/punct token!
                i = j - 1;
            } else {
                i = j;
            }
        } else {
            i++;
        }

        if (i == start) i++;
        int cn = bpe_encode_chunk(t, text + start, i - start, out + total, max_out - total, !parse_special, &truncated);
        if (cn < 0) return -1;
        total += cn;
#endif
    }
    if (fail_on_trunc && (truncated || i < len)) return -1;
    return total;
}

int jko_tokenizer_encode_ex(const jko_tokenizer_t *t, const char *text, uint32_t *out, int max_out, bool parse_special) {
    return tokenizer_encode_impl(t, text, out, max_out, parse_special, false);
}

int jko_tokenizer_encode_strict(const jko_tokenizer_t *t, const char *text, uint32_t *out, int max_out, bool parse_special) {
    return tokenizer_encode_impl(t, text, out, max_out, parse_special, true);
}

int jko_tokenizer_encode_literal(const jko_tokenizer_t *t, const char *text, uint32_t *out, int max_out) {
    return tokenizer_encode_impl(t, text, out, max_out, false, false);
}

int jko_tokenizer_encode(const jko_tokenizer_t *t, const char *text, uint32_t *out, int max_out) {
    return tokenizer_encode_impl(t, text, out, max_out, true, false);
}

static bool chat_push_ctrl(const jko_tokenizer_t *t, const char *ctrl, uint32_t *out, int *pos, int max_out) {
    uint32_t id = jko_tokenizer_lookup_special(t, ctrl);
    if (id != UINT32_MAX) {
        if (*pos >= max_out) return false;
        out[(*pos)++] = id;
        return true;
    }
    int n = jko_tokenizer_encode_strict(t, ctrl, out + *pos, max_out - *pos, false);
    if (n < 0) return false;
    *pos += n;
    return true;
}

static bool chat_push_lit(const jko_tokenizer_t *t, const char *text, uint32_t *out, int *pos, int max_out) {
    if (!text || !text[0]) return true;
    int n = jko_tokenizer_encode_strict(t, text, out + *pos, max_out - *pos, false);
    if (n < 0) return false;
    *pos += n;
    return true;
}

__attribute__((noinline))
int jko_tokenizer_encode_chat_prompt(
    const jko_tokenizer_t *t,
    bool                   inkling,
    bool                   enable_thinking,
    const char            *user_prompt,
    uint32_t              *out,
    int                    max_out) {

    if (!t || !user_prompt || !out || max_out <= 0) return -1;
    int pos = 0;
    if (inkling) {
        if (!chat_push_ctrl(t, "<|message_system|>", out, &pos, max_out)) return -1;
        if (!chat_push_ctrl(t, "<|content_text|>", out, &pos, max_out)) return -1;
        if (!chat_push_lit(t, enable_thinking ? "Thinking effort level: 1" : "Thinking effort level: 0", out, &pos, max_out)) return -1;
        if (!chat_push_ctrl(t, "<|end_message|>", out, &pos, max_out)) return -1;
        if (!chat_push_ctrl(t, "<|message_user|>", out, &pos, max_out)) return -1;
        if (!chat_push_ctrl(t, "<|content_text|>", out, &pos, max_out)) return -1;
        if (!chat_push_lit(t, user_prompt, out, &pos, max_out)) return -1;
        if (!chat_push_ctrl(t, "<|end_message|>", out, &pos, max_out)) return -1;
        if (!chat_push_ctrl(t, "<|message_model|>", out, &pos, max_out)) return -1;
        if (!chat_push_ctrl(t, enable_thinking ? "<|content_thinking|>" : "<|content_text|>", out, &pos, max_out)) return -1;
    } else {
        if (!chat_push_ctrl(t, "<|im_start|>", out, &pos, max_out)) return -1;
        if (!chat_push_lit(t, enable_thinking ? "system\nReasoning effort is set to high." : "system\nReasoning effort is set to off.", out, &pos, max_out)) return -1;
        if (!chat_push_ctrl(t, "<|im_end|>", out, &pos, max_out)) return -1;
        if (!chat_push_lit(t, "\n", out, &pos, max_out)) return -1;
        if (!chat_push_ctrl(t, "<|im_start|>", out, &pos, max_out)) return -1;
        if (!chat_push_lit(t, "user\n", out, &pos, max_out)) return -1;
        if (!chat_push_lit(t, user_prompt, out, &pos, max_out)) return -1;
        if (!chat_push_ctrl(t, "<|im_end|>", out, &pos, max_out)) return -1;
        if (!chat_push_lit(t, "\n", out, &pos, max_out)) return -1;
        if (!chat_push_ctrl(t, "<|im_start|>", out, &pos, max_out)) return -1;
        if (!chat_push_lit(t, "assistant\n", out, &pos, max_out)) return -1;
        if (!chat_push_ctrl(t, "<think>", out, &pos, max_out)) return -1;
        if (!enable_thinking) {
            if (!chat_push_ctrl(t, "</think>", out, &pos, max_out)) return -1;
        }
    }
    return pos;
}

int jko_tokenizer_decode(const jko_tokenizer_t *t, uint32_t id, char *buf, size_t buf_sz) {
    if (id >= t->n_vocab || buf_sz == 0) return 0;
    const uint8_t *s = (const uint8_t *)t->tokens[id].ptr;
    size_t slen = t->tokens[id].len;

    // Pass special tokens through cleanly (or empty)
    if (slen >= 4 && s[0] == '<' && (s[1] == '|' || memcmp(s, "<think>", 7) == 0 || memcmp(s, "</think>", 8) == 0)) {
        size_t cp = slen < buf_sz - 1 ? slen : buf_sz - 1;
        memcpy(buf, s, cp);
        buf[cp] = '\0';
        return (int)cp;
    }

    size_t out = 0;
    for (size_t i = 0; i < slen && out < buf_sz - 1; ) {
        int cp = 0;
        if (s[i] < 0x80) {
            cp = s[i++];
        } else if ((s[i] & 0xE0) == 0xC0 && i + 1 < slen) {
            cp = ((s[i] & 0x1F) << 6) | (s[i + 1] & 0x3F);
            i += 2;
        } else {
            buf[out++] = (char)s[i++];
            continue;
        }
        if (cp >= 0 && cp < 512 && t->unicode_to_byte[cp] >= 0) {
            buf[out++] = (char)t->unicode_to_byte[cp];
        } else if (cp < 0x80) {
            buf[out++] = (char)cp;
        }
    }
    buf[out] = '\0';
    return (int)out;
}
