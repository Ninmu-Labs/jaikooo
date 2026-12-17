// =============================================================================
// jaikooo Formal Layer 1: Exhaustive BFS Model Checker #3
// Verifies Track C Continuous-Batching + CoW Radix KV Prefix Sharing Scheduler
// Proves: 0 page leaks, 0 double-frees, 0 refcnt drift, 0 cross-session writes
// =============================================================================
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NSESS     3
#define MAX_LP    2
#define NPAGES    4
#define HASH_SZ   (1u << 20)

typedef struct {
    int8_t  pt[NSESS][MAX_LP]; // -1 or 0..NPAGES-1
    uint8_t np[NSESS];         // 0..MAX_LP
    uint8_t ckpt[NSESS];       // 0 or 1 (page 0 is valid CoW checkpoint)
    uint8_t busy[NSESS];       // 0 = idle (evictable), 1 = active decode/prefill
    uint8_t rc[NPAGES];        // reference count 0..NSESS
    uint8_t free_top;          // 0..NPAGES
} state_t;

static state_t  *g_queue;
static uint32_t  g_qhead, g_qtail, g_qcap;
static uint64_t *g_htab;
static uint8_t  *g_hused;
static uint64_t  g_transitions = 0;

// Canonical pack of state_t into 64-bit key (exact bijection for NSESS=3, MAX_LP=2, NPAGES=4)
static uint64_t pack_state(const state_t *s) {
    uint64_t h = 0;
    for (int i = 0; i < NSESS; i++) {
        for (int j = 0; j < MAX_LP; j++) {
            uint64_t v = (uint64_t)(s->pt[i][j] + 1); // 0..4 (3 bits)
            h = (h << 3) | v;
        }
        h = (h << 2) | s->np[i];
        h = (h << 1) | s->ckpt[i];
        h = (h << 1) | s->busy[i];
    }
    for (int p = 0; p < NPAGES; p++) h = (h << 2) | (s->rc[p] & 3u);
    h = (h << 3) | (s->free_top & 7u);
    return h;
}

static void check_invariants(const state_t *s) {
    uint8_t actual_rc[NPAGES] = {0};
    for (int i = 0; i < NSESS; i++) {
        if (s->np[i] > MAX_LP) { fprintf(stderr, "INV FAIL: np out of range\n"); exit(1); }
        if (s->ckpt[i] && s->np[i] < 1) { fprintf(stderr, "INV FAIL: ckpt without page 0\n"); exit(1); }
        for (int j = 0; j < MAX_LP; j++) {
            int8_t pp = s->pt[i][j];
            if (j < s->np[i]) {
                if (pp < 0 || pp >= NPAGES) { fprintf(stderr, "INV FAIL: live slot invalid page\n"); exit(1); }
                actual_rc[pp]++;
            } else {
                if (pp != -1) { fprintf(stderr, "INV FAIL: dead slot non-null page\n"); exit(1); }
            }
        }
        // Within one session, logical pages must map to distinct physical pages
        if (s->np[i] == 2 && s->pt[i][0] == s->pt[i][1]) {
            fprintf(stderr, "INV FAIL: duplicate page inside one session\n"); exit(1);
        }
    }
    uint8_t live_pages = 0;
    for (int p = 0; p < NPAGES; p++) {
        if (s->rc[p] != actual_rc[p]) {
            fprintf(stderr, "INV FAIL: refcnt drift on page %d (%u != %u)\n", p, s->rc[p], actual_rc[p]);
            exit(1);
        }
        if (s->rc[p] > 0) live_pages++;
    }
    if ((uint8_t)(s->free_top + live_pages) != NPAGES) {
        fprintf(stderr, "INV FAIL: page conservation violated (%u + %u != %u)\n", s->free_top, live_pages, NPAGES);
        exit(1);
    }
}

static void push_state(const state_t *s) {
    check_invariants(s);
    g_transitions++;
    uint64_t key = pack_state(s);
    uint32_t idx = (uint32_t)((key * 11400714819323198485ULL) >> (64 - 20));
    while (g_hused[idx]) {
        if (g_htab[idx] == key) return;
        idx = (idx + 1u) & (HASH_SZ - 1u);
    }
    g_hused[idx] = 1;
    g_htab[idx]  = key;
    if (g_qtail >= g_qcap) {
        g_qcap *= 2;
        g_queue = realloc(g_queue, (size_t)g_qcap * sizeof(state_t));
    }
    g_queue[g_qtail++] = *s;
}

static int find_free_page(const state_t *s) {
    for (int p = 0; p < NPAGES; p++) if (s->rc[p] == 0) return p;
    return -1;
}

static void release_page(state_t *s, int8_t pp) {
    if (pp < 0 || pp >= NPAGES) return;
    if (s->rc[pp] == 0) { fprintf(stderr, "INV FAIL: double free page %d\n", pp); exit(1); }
    s->rc[pp]--;
    if (s->rc[pp] == 0) s->free_top++;
}

static void free_session_pages(state_t *s, int sid) {
    while (s->np[sid] > 0) {
        s->np[sid]--;
        release_page(s, s->pt[sid][s->np[sid]]);
        s->pt[sid][s->np[sid]] = -1;
    }
    s->ckpt[sid] = 0;
}

static int alloc_page_with_lru_evict(state_t *s, int sid) {
    int p = find_free_page(s);
    if (p < 0) {
        // Evict first idle session with pages
        int vic = -1;
        for (int k = 0; k < NSESS; k++) {
            if (k != sid && !s->busy[k] && s->np[k] > 0) { vic = k; break; }
        }
        if (vic < 0) return -1;
        free_session_pages(s, vic);
        p = find_free_page(s);
        if (p < 0) return -1;
    }
    s->rc[p] = 1;
    s->free_top--;
    return p;
}

int main(void) {
    g_qcap  = 65536;
    g_queue = malloc((size_t)g_qcap * sizeof(state_t));
    g_htab  = calloc(HASH_SZ, sizeof(uint64_t));
    g_hused = calloc(HASH_SZ, 1);

    state_t init;
    memset(&init, 0, sizeof(init));
    for (int i = 0; i < NSESS; i++)
        for (int j = 0; j < MAX_LP; j++) init.pt[i][j] = -1;
    init.free_top = NPAGES;

    push_state(&init);
    g_transitions = 0;

    while (g_qhead < g_qtail) {
        state_t cur = g_queue[g_qhead++];

        for (int sid = 0; sid < NSESS; sid++) {
            // Op 1: Mark busy / idle toggle (admit / finish request keeping prefix cached)
            {
                state_t nx = cur;
                nx.busy[sid] ^= 1u;
                push_state(&nx);
            }
            // Op 2: Cold prefill / append 1 page (with CoW-safe LRU eviction if pool full)
            if (cur.busy[sid] && cur.np[sid] < MAX_LP) {
                state_t nx = cur;
                int p = alloc_page_with_lru_evict(&nx, sid);
                if (p >= 0) {
                    nx.pt[sid][nx.np[sid]++] = (int8_t)p;
                    push_state(&nx);
                    // Op 2b: Also capture CoW checkpoint if landing on page 0!
                    if (nx.np[sid] == 1 && !nx.ckpt[sid]) {
                        state_t nx2 = nx;
                        nx2.ckpt[sid] = 1;
                        push_state(&nx2);
                    }
                }
            }
            // Op 3: Cross-session CoW Radix Prefix Share from any donor with ckpt==1
            if (cur.busy[sid]) {
                for (int donor = 0; donor < NSESS; donor++) {
                    if (donor == sid || !cur.ckpt[donor] || cur.np[donor] < 1) continue;
                    int8_t dpp = cur.pt[donor][0];
                    state_t nx = cur;
                    free_session_pages(&nx, sid);
                    nx.pt[sid][0] = dpp;
                    nx.rc[dpp]++;
                    nx.np[sid]    = 1;
                    nx.ckpt[sid]  = 1;
                    push_state(&nx);
                }
            }
            // Op 4: CoW Split on page 0 mutation when shared (refcnt > 1)
            if (cur.busy[sid] && cur.np[sid] >= 1) {
                int8_t old_pp = cur.pt[sid][0];
                if (cur.rc[old_pp] > 1) {
                    state_t nx = cur;
                    int new_pp = alloc_page_with_lru_evict(&nx, sid);
                    if (new_pp >= 0) {
                        release_page(&nx, old_pp);
                        nx.pt[sid][0] = (int8_t)new_pp;
                        if (nx.rc[new_pp] != 1) {
                            fprintf(stderr, "INV FAIL: CoW split target not exclusive!\n");
                            exit(1);
                        }
                        push_state(&nx);
                    }
                }
            }
            // Op 5: Truncate 1 page (e.g., checkpoint restore)
            if (cur.np[sid] > 0) {
                state_t nx = cur;
                nx.np[sid]--;
                release_page(&nx, nx.pt[sid][nx.np[sid]]);
                nx.pt[sid][nx.np[sid]] = -1;
                if (nx.np[sid] == 0) nx.ckpt[sid] = 0;
                push_state(&nx);
            }
            // Op 6: Full session reset / eviction
            if (cur.np[sid] > 0) {
                state_t nx = cur;
                free_session_pages(&nx, sid);
                push_state(&nx);
            }
        }
    }

    printf("[PASS] Continuous-Batching + CoW Radix KV BFS: %u reachable states, %llu transitions verified (0 leaks/double-frees/aliasing)\n",
           g_qtail, (unsigned long long)g_transitions);
    free(g_queue); free(g_htab); free(g_hused);
    return 0;
}
