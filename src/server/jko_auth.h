#ifndef JKO_AUTH_H
#define JKO_AUTH_H

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#define JKO_AUTH_MAX_FILE  4096u
#define JKO_AUTH_MAX_TOKEN JKO_AUTH_MAX_FILE

typedef struct {
    bool   enabled;
    char   token[JKO_AUTH_MAX_TOKEN + 1];
    size_t token_len;
} jko_auth_t;

static inline void jko_auth_clear(jko_auth_t *auth) {
    if (!auth) return;
    explicit_bzero(auth, sizeof(*auth));
}

// Load a bearer token from a secret file (requires regular file with mode 0600 or 0400).
// When path is NULL (flag omitted), disables auth cleanly and returns 0.
// When path is "" (explicit empty path) or invalid (missing, non-regular, bad mode, empty/malformed/oversized),
// logs to stderr and returns -1.
static inline int jko_auth_load_file(jko_auth_t *auth, const char *path) {
    if (!auth) return -1;
    jko_auth_clear(auth);
    if (!path) return 0;
    if (!path[0]) {
        fprintf(stderr, "[jaikooo/auth] --auth-token-file path must not be empty\n");
        return -1;
    }

    const char *reason = NULL;
    char raw[JKO_AUTH_MAX_FILE + 1];
    // O_NONBLOCK prevents blocking indefinitely if path points to a FIFO before fstat rejects it
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        fprintf(stderr, "[jaikooo/auth] %s: %s\n", path, strerror(errno));
        return -1;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        fprintf(stderr, "[jaikooo/auth] %s: %s\n", path, strerror(errno));
        close(fd);
        return -1;
    }
    unsigned mode = (unsigned)(st.st_mode & 07777);
    if (!S_ISREG(st.st_mode)) {
        reason = "must be a regular file";
    } else if (mode != 0600u && mode != 0400u) {
        fprintf(stderr, "[jaikooo/auth] Refusing insecure '%s' (mode %04o; require 0600 or 0400)\n",
                path, mode);
        close(fd);
        return -1;
    } else if (st.st_size < 0 || (uint64_t)st.st_size > JKO_AUTH_MAX_FILE) {
        reason = "exceeds max token file size";
    }
    if (reason) {
        fprintf(stderr, "[jaikooo/auth] %s: %s\n", path, reason);
        close(fd);
        return -1;
    }

    size_t got = 0;
    while (got <= JKO_AUTH_MAX_FILE) {
        ssize_t n = read(fd, raw + got, (JKO_AUTH_MAX_FILE + 1) - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            fprintf(stderr, "[jaikooo/auth] %s: %s\n", path, strerror(errno));
            explicit_bzero(raw, sizeof(raw));
            close(fd);
            return -1;
        }
        if (n == 0) break;
        got += (size_t)n;
    }
    close(fd);

    size_t start = 0, end = got;
    if (got > JKO_AUTH_MAX_FILE) {
        reason = "exceeds max token file size";
    } else if (memchr(raw, '\0', got) != NULL) {
        reason = "contains embedded NUL byte";
    } else {
        while (start < end && (raw[start] == ' ' || raw[start] == '\t' || raw[start] == '\r' || raw[start] == '\n')) start++;
        while (end > start && (raw[end - 1] == ' ' || raw[end - 1] == '\t' || raw[end - 1] == '\r' || raw[end - 1] == '\n')) end--;
        size_t tlen = end - start;
        if (tlen == 0) reason = "empty token";
        else if (tlen > JKO_AUTH_MAX_TOKEN) reason = "token too long";
        else {
            for (size_t i = start; i < end; i++) {
                unsigned char c = (unsigned char)raw[i];
                if (c < 0x21u || c == 0x7Fu) { reason = "invalid token character"; break; }
            }
        }
    }
    if (reason) {
        fprintf(stderr, "[jaikooo/auth] %s: %s\n", path, reason);
        explicit_bzero(raw, sizeof(raw));
        return -1;
    }

    size_t tlen = end - start;
    memcpy(auth->token, raw + start, tlen);
    auth->token[tlen] = '\0';
    auth->token_len   = tlen;
    auth->enabled     = true;
    explicit_bzero(raw, sizeof(raw));
    return 0;
}

// Constant-time comparison against expected token (always runs exp_len iterations without early exit).
static inline bool jko_auth_ct_equal(const char *provided, size_t prov_len,
                                     const char *expected, size_t exp_len) {
    if (!provided || !expected || exp_len == 0) return false;
    volatile unsigned char diff = (prov_len != exp_len) ? 1u : 0u;
    for (size_t i = 0; i < exp_len; i++) {
        unsigned char pc = (i < prov_len) ? (unsigned char)provided[i] : 0u;
        diff |= (unsigned char)(pc ^ (unsigned char)expected[i]);
    }
    return diff == 0u;
}

// Only exact GET /health is exempt from bearer authentication when --auth-token-file is enabled.
static inline bool jko_auth_is_exempt_route(const char *method, const char *path) {
    return method && path && strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0;
}

// Validate Authorization: Bearer <token> strictly within the HTTP header block (never scanning the body).
static inline bool jko_auth_check_request(const jko_auth_t *auth, const char *raw_req, size_t raw_req_len) {
    if (!auth || !auth->enabled) return true;
    if (!raw_req || raw_req_len < 4) return false;

    const char *hdr_end = (const char *)memmem(raw_req, raw_req_len, "\r\n\r\n", 4);
    if (!hdr_end) return false;

    size_t hdr_len = (size_t)(hdr_end - raw_req);
    const char *first_crlf = (const char *)memmem(raw_req, hdr_len, "\r\n", 2);
    if (!first_crlf) return false;

    const char *p   = first_crlf + 2;
    const char *end = hdr_end + 2; // include final CRLF of last header line
    int auth_hdrs = 0;
    const char *tok_ptr = NULL;
    size_t      tok_len = 0;

    while (p < end) {
        const char *eol = (const char *)memmem(p, (size_t)(end - p), "\r\n", 2);
        if (!eol) break;
        size_t line_len = (size_t)(eol - p);
        if (line_len >= 14 && strncasecmp(p, "Authorization:", 14) == 0) {
            auth_hdrs++;
            if (auth_hdrs > 1) return false; // reject ambiguous duplicate Authorization headers
            const char *v = p + 14;
            const char *ve = eol;
            while (v < ve && (*v == ' ' || *v == '\t')) v++;
            while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
            size_t vlen = (size_t)(ve - v);
            if (vlen > 6 && strncasecmp(v, "Bearer", 6) == 0 && (v[6] == ' ' || v[6] == '\t')) {
                v += 7;
                while (v < ve && (*v == ' ' || *v == '\t')) v++;
                tok_ptr = v;
                tok_len = (size_t)(ve - v);
            }
        }
        p = eol + 2;
    }

    if (auth_hdrs != 1 || !tok_ptr || tok_len == 0) return false;
    return jko_auth_ct_equal(tok_ptr, tok_len, auth->token, auth->token_len);
}

static inline const char *jko_cors_origin_hdr(bool auth_enabled) {
    return auth_enabled ? "" : "Access-Control-Allow-Origin: *\r\n";
}

static inline const char *jko_cors_full_hdr(bool auth_enabled) {
    return auth_enabled ? "" :
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
}

// Non-blocking client-socket EOF/reset check for token callbacks (streaming & non-streaming).
static inline bool jko_sock_disconnected(int fd) {
    if (fd < 0) return true;
    char b;
    ssize_t r = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (r == 0) return true;
    if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    struct pollfd pfd = { .fd = fd, .events = POLLRDHUP, .revents = 0 };
    int pr = poll(&pfd, 1, 0);
    if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL | POLLRDHUP))) return true;
    return false;
}

static inline void jko_auth_send_401(int fd) {
    static const char body[] = "{\"error\":{\"message\":\"Unauthorized\",\"type\":\"authentication_error\"}}";
    char resp[384];
    int n = snprintf(resp, sizeof(resp),
                     "HTTP/1.1 401 Unauthorized\r\n"
                     "Content-Type: application/json\r\n"
                     "WWW-Authenticate: Bearer\r\n"
                     "Content-Length: %zu\r\n"
                     "Connection: close\r\n\r\n%s",
                     sizeof(body) - 1, body);
    if (n <= 0) return;
    size_t sent = 0, len = (size_t)n;
    while (sent < len) {
        ssize_t w = send(fd, resp + sent, len - sent, MSG_NOSIGNAL);
        if (w <= 0) break;
        sent += (size_t)w;
    }
}

#endif // JKO_AUTH_H
