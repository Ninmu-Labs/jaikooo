#include "jaikooo.h"

#include <arpa/inet.h>
#include <errno.h>
#include <limits.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop_server = 0;

static void handle_sigint(int sig) {
    (void)sig;
    g_stop_server = 1;
}

typedef struct {
    jko_engine_t    *eng;
    jko_sysinfo_t    sys;
    const char      *web_html;
    size_t           web_html_len;
    const char      *telemetry_log_path;
    pthread_mutex_t  log_mu;
    _Atomic uint64_t requests_total;
} srv_ctx_t;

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
        ssize_t n = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += (size_t)n;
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

// Extract OpenAI <tool_call>{"name":...,"arguments":...}</tool_call> blocks into OpenAI tool_calls JSON array.
// Returns number of tool calls extracted (0 if none).
static int extract_tool_calls_json(const char *text, char *out, size_t out_sz) {
    if (!text || !out || out_sz < 64) return 0;
    const char *p = text;
    size_t pos = 0;
    int n_calls = 0;
    pos += (size_t)snprintf(out + pos, out_sz - pos, "[");
    while ((p = strstr(p, "<tool_call>")) != NULL && n_calls < 8) {
        p += 11;
        while (strncmp(p, "<tool_call>", 11) == 0) p += 11;
        const char *end_tag = strstr(p, "</tool_call>");
        const char *lim = end_tag ? end_tag : (p + strlen(p));
        char fname[128] = {0};
        char args_raw[4096] = "{}";

        const char *fn_xml = strstr(p, "<function=");
        const char *obj_s  = strchr(p, '{');
        if (fn_xml && fn_xml < lim && (!obj_s || fn_xml < obj_s)) {
            // Qwen3.5 / Qwen4 native XML tool call: <function=name><parameter=k>v</parameter></function>
            const char *ns = fn_xml + 10;
            const char *ne = strchr(ns, '>');
            if (ne && ne < lim) {
                size_t nl = (size_t)(ne - ns);
                if (nl >= sizeof(fname)) nl = sizeof(fname) - 1;
                memcpy(fname, ns, nl); fname[nl] = '\0';
                size_t ap = 0;
                ap += (size_t)snprintf(args_raw + ap, sizeof(args_raw) - ap, "{");
                const char *pp = ne + 1;
                int np = 0;
                while ((pp = strstr(pp, "<parameter=")) != NULL && pp < lim) {
                    const char *ks = pp + 11;
                    const char *ke = strchr(ks, '>');
                    if (!ke || ke >= lim) break;
                    const char *vs = ke + 1;
                    const char *ve = strstr(vs, "</parameter>");
                    if (!ve || ve > lim) break;
                    while (vs < ve && (*vs == '\n' || *vs == '\r' || *vs == ' ' || *vs == '\t')) vs++;
                    const char *ve2 = ve;
                    while (ve2 > vs && (ve2[-1] == '\n' || ve2[-1] == '\r' || ve2[-1] == ' ' || ve2[-1] == '\t')) ve2--;
                    char kbuf[128] = {0}, vbuf[1024] = {0}, ek[256], ev[2048];
                    size_t kl = (size_t)(ke - ks); if (kl >= sizeof(kbuf)) kl = sizeof(kbuf) - 1;
                    size_t vl = (size_t)(ve2 - vs); if (vl >= sizeof(vbuf)) vl = sizeof(vbuf) - 1;
                    memcpy(kbuf, ks, kl); memcpy(vbuf, vs, vl);
                    json_escape(ek, sizeof(ek), kbuf);
                    json_escape(ev, sizeof(ev), vbuf);
                    bool raw_json = (vl > 0 && (vbuf[0] == '{' || vbuf[0] == '[' ||
                                     strcmp(vbuf, "true") == 0 || strcmp(vbuf, "false") == 0 ||
                                     strcmp(vbuf, "null") == 0));
                    if (raw_json)
                        ap += (size_t)snprintf(args_raw + ap, sizeof(args_raw) - ap, "%s\"%s\":%s", np > 0 ? "," : "", ek, vbuf);
                    else
                        ap += (size_t)snprintf(args_raw + ap, sizeof(args_raw) - ap, "%s\"%s\":\"%s\"", np > 0 ? "," : "", ek, ev);
                    np++;
                    pp = ve + 12;
                }
                ap += (size_t)snprintf(args_raw + ap, sizeof(args_raw) - ap, "}");
            }
        } else if (obj_s && obj_s < lim) {
            // Hermes / OpenAI JSON tool call: {"name": "...", "arguments": {...}}
            const char *obj_e = find_json_balanced(obj_s, '{', '}');
            if (obj_e) {
                size_t olen = (size_t)(obj_e - obj_s);
                char *obj = malloc(olen + 1);
                if (obj) {
                    memcpy(obj, obj_s, olen); obj[olen] = '\0';
                    const char *np = strstr(obj, "\"name\"");
                    if (np) { const char *nq = strchr(np + 6, '"'); if (nq) parse_json_str(nq, fname, sizeof(fname)); }
                    const char *ap = strstr(obj, "\"arguments\"");
                    if (ap) {
                        const char *ac = strchr(ap + 11, ':');
                        if (ac) {
                            ac++;
                            while (*ac == ' ' || *ac == '\t' || *ac == '\n' || *ac == '\r') ac++;
                            if (*ac == '{') {
                                const char *ae = find_json_balanced(ac, '{', '}');
                                if (ae && (size_t)(ae - ac) < sizeof(args_raw)) {
                                    memcpy(args_raw, ac, (size_t)(ae - ac)); args_raw[ae - ac] = '\0';
                                }
                            } else if (*ac == '"') {
                                parse_json_str(ac, args_raw, sizeof(args_raw));
                            }
                        }
                    }
                    free(obj);
                }
            }
        }
        if (fname[0]) {
            char esc_name[256], esc_args[8192];
            json_escape(esc_name, sizeof(esc_name), fname);
            json_escape(esc_args, sizeof(esc_args), args_raw);
            if (pos + 2 >= out_sz) break;
            int w = snprintf(out + pos, out_sz - pos - 1,
                "%s{\"id\":\"call_jko_%d\",\"type\":\"function\",\"function\":{\"name\":\"%s\",\"arguments\":\"%s\"}}",
                n_calls > 0 ? "," : "", n_calls, esc_name, esc_args);
            if (w < 0 || (size_t)w >= out_sz - pos - 1) {
                out[pos] = '\0';
                break;
            }
            pos += (size_t)w;
            n_calls++;
        }
        p = end_tag ? (end_tag + 12) : lim;
    }
    if (pos + 1 < out_sz) {
        out[pos++] = ']';
        out[pos] = '\0';
    }
    return n_calls;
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

static bool build_prompt_from_messages(const char *json, bool inkling, bool enable_thinking, char *out, size_t out_sz) {
    const char *arr = json_member(skip_space(json), "messages");
    if (!arr || *arr != '[') return false;

    if (out_sz < 512) return false;
    size_t pos = 0;
    pos += (size_t)snprintf(out + pos, out_sz - pos,
                            inkling ? "<|message_system|><|content_text|>Thinking effort level: %s"
                                    : "<|im_start|>system\nReasoning effort is set to %s.",
                            inkling ? (enable_thinking ? "1" : "0") : (enable_thinking ? "high" : "off"));

    // Fix 9: Inject OpenAI "tools":[...] definitions into Qwen4 native <tools> system schema
    const char *ta = json_member(json, "tools");
    if (ta && strstr(json, "\"tool_choice\":\"none\"") == NULL) {
        const char *te = find_json_balanced(ta, '[', ']');
        if (te && (size_t)(te - ta) < 32768 && pos + (size_t)(te - ta) + 512 < out_sz) {
            pos += (size_t)snprintf(out + pos, out_sz - pos,
                "\n\n# Tools\nYou may call one or more functions to assist with the user query.\n"
                "Function signatures within <tools></tools> XML tags:\n<tools>\n%.*s\n</tools>\n"
                "For each function call, return a json object with function name and arguments within "
                "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
                (int)(te - ta), ta);
        }
    }
    // Exp F2: Support OpenAI response_format: {"type":"json_schema", "json_schema":{"schema":{...}}} & "json_object"
    const char *rf_js = strstr(json, "\"json_schema\"");
    if (rf_js) {
        const char *sp_k = strstr(rf_js, "\"schema\"");
        const char *sa = sp_k ? strchr(sp_k + 8, '{') : NULL;
        const char *se = sa ? find_json_balanced(sa, '{', '}') : NULL;
        if (sa && se && (size_t)(se - sa) < 16384 && pos + (size_t)(se - sa) + 256 < out_sz) {
            pos += (size_t)snprintf(out + pos, out_sz - pos,
                "\nRespond with ONLY valid JSON strictly conforming to this JSON Schema (no markdown fences, no extra text):\n%.*s",
                (int)(se - sa), sa);
        }
    } else if (strstr(json, "\"json_object\"") != NULL) {
        pos += (size_t)snprintf(out + pos, out_sz - pos,
            "\nRespond with ONLY a single valid JSON object. Do not wrap in markdown fences or add extra text.");
    }
    pos += (size_t)snprintf(out + pos, out_sz - pos, "%s", inkling ? "<|end_message|>" : "<|im_end|>\n");

    const char *p = arr + 1;
    int count = 0;
    while (*p) {
        while (*p && *p != '{' && *p != ']') p++;
        if (*p != '{') break;
        const char *obj_end = find_json_balanced(p, '{', '}');
        if (!obj_end) break;

        size_t obj_len = (size_t)(obj_end - p);
        char role[32] = "user";
        parse_json_str(json_member(p, "role"), role, sizeof(role));
        if (pos >= out_sz) return false;
        const char *calls = !strcmp(role, "assistant") ? json_member(p, "tool_calls") : NULL;
        size_t cap = calls && *calls == '[' ? out_sz - pos : obj_len + 1;
        char *content = malloc(cap);
        if (!content) return false;
        bool has_content = read_message_content(json_member(p, "content"), content, cap);
        if (calls && *calls == '[' && !append_tool_calls(calls, content, cap)) {
            free(content);
            return false;
        }

        if (has_content || content[0]) {
            const char *fmt;
            if (!strcmp(role, "assistant"))
                fmt = inkling ? "<|message_model|><|content_text|>%s<|end_message|><|content_model_end_sampling|>"
                              : "<|im_start|>assistant\n<think></think>%s<|im_end|>\n";
            else if (!strcmp(role, "system"))
                fmt = inkling ? "<|message_system|><|content_text|>%s<|end_message|>"
                              : "<|im_start|>system\n%s<|im_end|>\n";
            else if (!strcmp(role, "tool"))
                fmt = inkling ? "<|message_tool|><|content_text|>%s<|end_message|>"
                              : "<|im_start|>user\n<tool_response>\n%s\n</tool_response><|im_end|>\n";
            else
                fmt = inkling ? "<|message_user|><|content_text|>%s<|end_message|>"
                              : "<|im_start|>user\n%s<|im_end|>\n";
            pos += (size_t)snprintf(out + pos, out_sz - pos, fmt, content);
            count++;
        }

        free(content);
        if (pos >= out_sz) return false;
        p = obj_end;
    }

    if (count == 0) return false;
    pos += (size_t)snprintf(out + pos, out_sz - pos,
                            inkling ? (enable_thinking ? "<|message_model|><|content_thinking|>" : "<|message_model|><|content_text|>")
                                    : enable_thinking ? "<|im_start|>assistant\n<think>"
                                            : "<|im_start|>assistant\n<think></think>");
    return pos < out_sz;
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
        return send_sse_content(g->fd, g->model, esc_piece) && !json_done;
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

static void send_http_response(int fd, const char *status, const char *ctype, const char *body, size_t len) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
                     "HTTP/1.1 %s\r\n"
                     "Content-Type: %s\r\n"
                     "Content-Length: %zu\r\n"
                     "Access-Control-Allow-Origin: *\r\n"
                     "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                     "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                     "Connection: close\r\n\r\n",
                     status, ctype, len);
    send_all(fd, hdr, (size_t)n);
    if (body && len > 0) send_all(fd, body, len);
}

static void send_json(int fd, const char *body, size_t len) {
    send_http_response(fd, "200 OK", "application/json", body, len);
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
    if (!req) { close(fd); return NULL; }

    char *hdr_end = NULL;
    size_t content_len = 0;
    while (len + 1 < cap) {
        ssize_t r = recv(fd, req + len, cap - 1 - len, 0);
        if (r <= 0) break;
        len += (size_t)r;
        req[len] = '\0';
        if (!hdr_end) {
            hdr_end = strstr(req, "\r\n\r\n");
            if (hdr_end) {
                const char *cl = strcasestr(req, "Content-Length:");
                if (cl && cl < hdr_end) content_len = (size_t)atoll(cl + 15);
            }
        }
        if (hdr_end) {
            size_t body_got = len - (size_t)((hdr_end + 4) - req);
            if (body_got >= content_len) break;
        }
    }

    if (len == 0) { free(req); close(fd); return NULL; }

    char method[16] = {0}, path[256] = {0};
    sscanf(req, "%15s %255s", method, path);

    if (strcmp(method, "OPTIONS") == 0) {
        send_http_response(fd, "204 No Content", "text/plain", "", 0);
    } else if ((strcmp(method, "GET") == 0 || strcmp(method, "HEAD") == 0) &&
               (strcmp(path, "/") == 0 || strcmp(path, "/index.html") == 0)) {
        bool is_head = (strcmp(method, "HEAD") == 0);
        send_http_response(fd, "200 OK", "text/html; charset=utf-8", is_head ? NULL : ctx->web_html, ctx->web_html_len);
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
        send_json(fd, body, (size_t)n);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/sessions") == 0) {
        char sb[2048];
        int n = jko_engine_sessions_json(ctx->eng, sb, sizeof(sb));
        send_json(fd, sb, (size_t)n);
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
        send_json(fd, ok, strlen(ok));
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        const char *hb = "{\"status\":\"ok\",\"engine\":\"jaikooo\",\"version\":\"2.3.0\",\"vendor\":\"Ninmu Labs\"}";
        send_json(fd, hb, strlen(hb));
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/api/theme") == 0) {
        char tb[256];
        int n = read_omarchy_theme_json(tb, sizeof(tb));
        send_json(fd, tb, (size_t)n);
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
        send_http_response(fd, "200 OK", "text/plain; version=0.0.4; charset=utf-8", mb, (size_t)n);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
        jko_gen_stats_t st;
        jko_engine_get_stats(ctx->eng, &st);
        char esc_m[256];
        json_escape(esc_m, sizeof(esc_m), st.model_name);
        char body[512];
        int n = snprintf(body, sizeof(body),
                         "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"ninmu-labs\"}]}",
                         esc_m);
        send_http_response(fd, "200 OK", "application/json", body, (size_t)n);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/chat/completions") == 0 && hdr_end) {
        const char *body = skip_space(hdr_end + 4);
        const char *body_end = (*body == '{') ? json_value_end(body) : NULL;
        bool valid_req = body_end && !*skip_space(body_end);
        bool stream   = json_find_bool(body, "stream", false, &valid_req);
        bool thinking = json_find_bool(body, "enable_thinking", false, &valid_req);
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
            const char *js = strstr(body, "\"session_id\"");
            if (js) {
                const char *sq = strchr(js + 12, '"');
                if (sq) parse_json_str(sq, session_id, sizeof(session_id));
            }
        }

        char *prompt_buf = valid_req ? malloc(1048576) : NULL;
        bool ok_fmt = valid_req && prompt_buf && build_prompt_from_messages(body, jko_engine_is_inkling2(ctx->eng),
                                                               thinking, prompt_buf, 1048576);
        if (!ok_fmt) {
            free(prompt_buf);
            const char *err = "{\"error\":\"Invalid or empty messages array\"}";
            send_http_response(fd, "400 Bad Request", "application/json", err, strlen(err));
            free(req);
            close(fd);
            return NULL;
        }

        jko_gen_stats_t st_init;
        jko_engine_get_stats(ctx->eng, &st_init);
        bool has_tools = (strstr(body, "\"tools\"") != NULL && strstr(body, "\"tool_choice\":\"none\"") == NULL);
        char *schema_str = NULL;
        const char *rf_js = strstr(body, "\"json_schema\"");
        if (rf_js && !has_tools) {
            const char *sp_k = strstr(rf_js, "\"schema\"");
            const char *sa = sp_k ? strchr(sp_k + 8, '{') : NULL;
            const char *se = sa ? find_json_balanced(sa, '{', '}') : NULL;
            if (sa && se && (size_t)(se - sa) < 16384) {
                size_t slen = (size_t)(se - sa);
                schema_str = malloc(slen + 1);
                if (schema_str) { memcpy(schema_str, sa, slen); schema_str[slen] = '\0'; }
            }
        }
        bool json_mode = (!schema_str && strstr(body, "\"json_object\"") != NULL);
        http_gen_cb_t cb = {
            .fd = fd, .stream = (stream && !has_tools), .model = st_init.model_name,
            .accum = NULL, .accum_len = 0, .accum_cap = 0, .n_stop = 0, .tail_len = 0
        };
        jko_sample_params_t sp_req = {0};
        sp_req.temperature    = json_find_float(body, "temperature", 0.0f);
        sp_req.top_p          = json_find_float(body, "top_p", 1.0f);
        sp_req.min_p          = json_find_float(body, "min_p", 0.0f);
        sp_req.top_k          = json_find_int(body, "top_k", 40);
        sp_req.repeat_penalty = json_find_float(body, "repeat_penalty", 1.0f);
        int seed_i = json_find_int(body, "seed", 0);
        if (seed_i > 0) sp_req.seed = (uint64_t)seed_i;
        const char *sp = strstr(body, "\"stop\"");
        if (sp) {
            const char *sc = strchr(sp + 6, ':');
            if (sc) {
                sc++;
                while (*sc == ' ' || *sc == '\t' || *sc == '\n' || *sc == '\r') sc++;
                if (*sc == '"') {
                    parse_json_str(sc, cb.stop_seqs[0], sizeof(cb.stop_seqs[0]));
                    if (cb.stop_seqs[0][0]) cb.n_stop = 1;
                } else if (*sc == '[') {
                    sc++;
                    while (*sc && *sc != ']' && cb.n_stop < 4) {
                        while (*sc && *sc != '"' && *sc != ']') sc++;
                        if (*sc != '"') break;
                        sc = parse_json_str(sc, cb.stop_seqs[cb.n_stop], sizeof(cb.stop_seqs[0]));
                        if (cb.stop_seqs[cb.n_stop][0]) cb.n_stop++;
                    }
                }
            }
        }
        jko_engine_set_sample_params(ctx->eng, &sp_req);
        if (json_mode && !has_tools) {
            // Wave 4 (Exp C2): Zero-overhead constrained json_object — force '{' prefix & auto-stop at depth 0!
            size_t cur_len = strlen(prompt_buf);
            if (cur_len + 2 < 1048576) { prompt_buf[cur_len] = '{'; prompt_buf[cur_len + 1] = '\0'; }
            cb.json_mode = true;
        }
        atomic_fetch_add(&ctx->requests_total, 1);

        if (stream) {
            const char *sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n";
            send_all(fd, sse_hdr, strlen(sse_hdr));
        }
        if (cb.json_mode) (void)http_token_cb("{", 0, &cb);

        // Stage 11B: Optional OpenAI image_url data-URI extraction when --mmproj is attached!
        float *vis_embeds = NULL;
        uint32_t vis_n_toks = 0;
        const jko_vision_t *vis = jko_engine_get_vision(ctx->eng);
        if (vis) {
            const char *iu = strstr(body, "\"image_url\"");
            if (iu) {
                const char *up = strstr(iu, "\"url\"");
                const char *uq = up ? strchr(up + 5, '"') : NULL;
                if (uq) {
                    char *b64 = malloc(2097152);
                    uint8_t *img_bytes = malloc(1572864);
                    if (b64 && img_bytes && parse_json_str(uq, b64, 2097152)) {
                        int dlen = jko_vision_decode_base64(b64, strlen(b64), img_bytes, 1572864);
                        uint32_t iw = 0, ih = 0;
                        uint8_t *rgb = NULL;
                        if (dlen > 0 && jko_vision_decode_image(img_bytes, (size_t)dlen, &iw, &ih, &rgb) == 0) {
                            (void)jko_vision_encode_rgb(vis, rgb, iw, ih, &vis_n_toks, &vis_embeds);
                            free(rgb);
                        }
                    }
                    free(b64);
                    free(img_bytes);
                }
            }
        }
        if (vis_embeds && vis_n_toks > 0) jko_engine_set_pending_image(ctx->eng, vis_embeds, vis_n_toks);

        jko_gen_stats_t st = {0};
        bool use_js_pda = (schema_str != NULL && jko_engine_set_json_schema(ctx->eng, schema_str) == 0);
        if ((vis_embeds && vis_n_toks > 0) || use_js_pda) {
            jko_engine_generate_session(ctx->eng, session_id[0] ? session_id : NULL, prompt_buf, max_toks, false, thinking, http_token_cb, &cb, &st);
        } else {
            jko_engine_submit_request(ctx->eng, session_id[0] ? session_id : NULL, prompt_buf, max_toks, false, thinking, http_token_cb, &cb, &st);
        }
        if (use_js_pda) jko_engine_set_json_schema(ctx->eng, NULL);
        free(schema_str);
        free(vis_embeds);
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
            char tc_json[16384];
            int n_tc = (has_tools && cb.accum) ? extract_tool_calls_json(cb.accum, tc_json, sizeof(tc_json)) : 0;
            if (has_tools && cb.accum) {
                if (n_tc > 0) {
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
            char tc_json[16384];
            int n_tc = has_tools ? extract_tool_calls_json(ans, tc_json, sizeof(tc_json)) : 0;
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
            size_t resp_cap = strlen(esc_ans) + (n_tc > 0 ? strlen(tc_json) : 0) + 1280;
            char *resp = malloc(resp_cap);
            int n = snprintf(resp, resp_cap,
                             "{\"id\":\"chatcmpl-jko\",\"object\":\"chat.completion\",\"model\":\"%s\","
                             "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":%s%s%s},"
                             "\"finish_reason\":\"%s\"}],"
                             "\"usage\":%s,"
                             "\"jaikooo_stats\":{\"prefill_ms\":%.1f,\"decode_tps\":%.2f,\"gpu_ms\":%.2f,"
                             "\"eff_gbs\":%.1f,\"spec_al\":%.2f,\"dflash_draft_ms\":%.2f,\"dflash_inject_ms\":%.2f,"
                             "\"vram_gib\":%.2f,\"rss_mib\":%.1f,\"watts\":%.1f}}",
                             st.model_name, n_tc ? "null,\"tool_calls\":" : "\"",
                             n_tc ? tc_json : esc_ans, n_tc ? "" : "\"",
                             n_tc ? "tool_calls" : reason, usage,
                             st.prefill_ms, st.decode_tps, st.gpu_ms_per_tok, st.eff_gbs, st.spec_accept_len,
                             st.dflash_draft_ms, st.dflash_inject_ms, st.vram_gib, st.rss_mib, watts);
            send_http_response(fd, "200 OK", "application/json", resp, (size_t)n);
            free(resp);
            free(esc_ans);
            free(trimmed);
        }
        free(cb.accum);
        free(prompt_buf);
    } else {
        const char *nf = "{\"error\":\"Not found\"}";
        send_http_response(fd, "404 Not Found", "application/json", nf, strlen(nf));
    }

    free(req);
    close(fd);
    return NULL;
}

int jko_serve_http(jko_engine_t *eng, const char *bind_addr, int port, const char *web_html, size_t web_html_len, const char *telemetry_log_path) {
    srv_ctx_t ctx = {
        .eng = eng, .web_html = web_html, .web_html_len = web_html_len,
        .telemetry_log_path = telemetry_log_path
    };
    pthread_mutex_init(&ctx.log_mu, NULL);
    jko_sys_probe(&ctx.sys);

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket"); return 1; }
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
        return 1;
    }
    if (listen(sfd, 32) < 0) {
        perror("listen");
        close(sfd);
        return 1;
    }

    struct sigaction sa = {0};
    sa.sa_handler = handle_sigint;
    sigaction(SIGINT,  &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    printf("========================================================================\n");
    printf("  jaikooo Linux Daemon LIVE on http://%s:%d\n", bind_addr ? bind_addr : "127.0.0.1", port);
    printf("  Web UI        : http://%s:%d/  (%.1f KB embedded vanilla HTML/CSS/JS)\n",
           bind_addr ? bind_addr : "127.0.0.1", port, (double)web_html_len / 1024.0);
    printf("  OpenAI API    : POST http://%s:%d/v1/chat/completions (SSE + JSON)\n",
           bind_addr ? bind_addr : "127.0.0.1", port);
    printf("  Telemetry API : GET  http://%s:%d/api/telemetry\n",
           bind_addr ? bind_addr : "127.0.0.1", port);
    printf("  Press Ctrl+C to stop cleanly.\n");
    printf("========================================================================\n");
    fflush(stdout);

    while (!g_stop_server) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        client_arg_t *ca = malloc(sizeof(*ca));
        ca->ctx = &ctx;
        ca->fd  = cfd;
        pthread_t th;
        if (pthread_create(&th, NULL, handle_client, ca) == 0) {
            pthread_detach(th);
        } else {
            free(ca);
            close(cfd);
        }
    }

    printf("\n[jaikooo] Shutting down HTTP daemon cleanly...\n");
    pthread_mutex_destroy(&ctx.log_mu);
    close(sfd);
    return 0;
}
