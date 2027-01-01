#ifndef JKO_REQ_SCOPE_H
#define JKO_REQ_SCOPE_H

#include "jaikooo.h"
#include "json_schema.h"

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

// ============================================================================
// Shared Continuous-Batching / Synchronous-Request Ownership Gate
//
// Guarantees that synchronous single-request paths (json_schema, vision,
// stochastic sampling, and external session resets) NEVER overwrite or reset
// KV state belonging to an active continuous-batching session, and cannot be
// starved by new batched arrivals.
// Strict lock ordering: e->mu -> cb_gate.mu (cb_gate.mu is a leaf lock; NEVER
// acquire e->mu while holding cb_gate.mu). jko_cb_gate_sync_enter() acquires
// and releases cb_gate.mu BEFORE the caller acquires e->mu.
// ============================================================================

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;       // wakes cbatch_worker on new work, stop, or sync_waiters == 0
    pthread_cond_t  idle_cv;  // wakes synchronous waiters when active_count == 0
    uint32_t        active_count;
    uint32_t        sync_waiters;
    bool            stop;
} jko_cb_gate_t;

static inline void jko_cb_gate_init(jko_cb_gate_t *g) {
    pthread_mutex_init(&g->mu, NULL);
    pthread_cond_init(&g->cv, NULL);
    pthread_cond_init(&g->idle_cv, NULL);
    g->active_count = 0;
    g->sync_waiters = 0;
    g->stop         = false;
}

static inline void jko_cb_gate_destroy(jko_cb_gate_t *g) {
    pthread_cond_destroy(&g->idle_cv);
    pthread_cond_destroy(&g->cv);
    pthread_mutex_destroy(&g->mu);
}

// Acquire exclusive session ownership for a synchronous request (blocks new cb admissions
// and waits until all currently active continuous-batching slots drain to 0).
static inline void jko_cb_gate_sync_enter(jko_cb_gate_t *g) {
    pthread_mutex_lock(&g->mu);
    g->sync_waiters++;
    while (g->active_count > 0) {
        pthread_cond_wait(&g->idle_cv, &g->mu);
    }
    pthread_mutex_unlock(&g->mu);
}

static inline void jko_cb_gate_sync_exit(jko_cb_gate_t *g) {
    pthread_mutex_lock(&g->mu);
    if (g->sync_waiters > 0) g->sync_waiters--;
    if (g->sync_waiters == 0) pthread_cond_broadcast(&g->cv);
    pthread_mutex_unlock(&g->mu);
}

// Called by cbatch_worker under g->mu after updating n_active; wakes sync waiters when drained.
static inline void jko_cb_gate_set_active_locked(jko_cb_gate_t *g, uint32_t n_active) {
    g->active_count = n_active;
    if (n_active == 0 && g->sync_waiters > 0) {
        pthread_cond_broadcast(&g->idle_cv);
    }
}

// ============================================================================
// Per-Request State Binding & Deterministic Restoration (under engine->mu)
// ============================================================================

typedef struct {
    bool                 active;
    bool                 prev_js_active;
    jko_sample_params_t  prev_sample;
    bool                 prev_stoch;
    uint64_t             prev_rng;
    bool                 restore_rng;
    float               *prev_img_embeds;
    uint32_t             prev_img_tokens;
    uint32_t             prev_img_base_pos;
} jko_req_scope_t;

// Compile optional per-request JSON schema off-lock on the heap (~200 KiB).
// Returns: 0 = ok (out_schema is NULL if no schema requested, or compiled ptr),
//         -1 = allocation error, -2 = invalid/unsupported schema JSON.
static inline int jko_req_scope_compile_schema(
    const jko_req_opts_t *opts,
    int (*compile_fn)(jko_js_schema_t *, const char *),
    jko_js_schema_t **out_schema) {

    *out_schema = NULL;
    if (!opts || !opts->json_schema || !opts->json_schema[0]) return 0;
    jko_js_schema_t *sc = (jko_js_schema_t *)malloc(sizeof(*sc));
    if (!sc) return -1;
    if (compile_fn(sc, opts->json_schema) != 0) {
        free(sc);
        return -2;
    }
    *out_schema = sc;
    return 0;
}

static inline void jko_req_scope_enter(
    jko_req_scope_t      *sc,
    const jko_req_opts_t *opts,
    const jko_js_schema_t *req_schema,
    void (*reset_pda_fn)(jko_js_pda_t *, const jko_js_schema_t *),
    bool                 *js_active,
    jko_js_pda_t         *js_pda,
    jko_sample_params_t  *sample_cfg,
    bool                 *stoch_active,
    uint64_t             *rng_state,
    float               **pending_img_embeds,
    uint32_t             *pending_img_tokens,
    uint32_t             *pending_img_base_pos) {

    sc->active = (opts != NULL);
    if (!opts) return;

    sc->prev_js_active    = *js_active;
    sc->prev_sample       = *sample_cfg;
    sc->prev_stoch        = stoch_active ? *stoch_active : false;
    sc->prev_rng          = rng_state ? *rng_state : 0ULL;
    sc->restore_rng       = false;
    sc->prev_img_embeds   = pending_img_embeds ? *pending_img_embeds : NULL;
    sc->prev_img_tokens   = pending_img_tokens ? *pending_img_tokens : 0u;
    sc->prev_img_base_pos = pending_img_base_pos ? *pending_img_base_pos : 0u;

    if (req_schema) {
        reset_pda_fn(js_pda, req_schema);
        *js_active = true;
    } else {
        reset_pda_fn(js_pda, NULL);
        *js_active = false;
    }
    if (opts->sample_params) {
        *sample_cfg = *opts->sample_params;
        if (rng_state && opts->sample_params->seed != 0ULL) {
            *rng_state      = opts->sample_params->seed;
            sc->restore_rng = true;
        }
    }
    if (pending_img_embeds && pending_img_tokens && pending_img_base_pos) {
        if (opts->vis_embeds && opts->vis_n_tokens > 0) {
            *pending_img_embeds   = (float *)(uintptr_t)opts->vis_embeds;
            *pending_img_tokens   = opts->vis_n_tokens;
            *pending_img_base_pos = 0u;
        } else {
            *pending_img_embeds   = NULL;
            *pending_img_tokens   = 0u;
            *pending_img_base_pos = 0u;
        }
    }
}

static inline void jko_req_scope_leave(
    const jko_req_scope_t *sc,
    void (*reset_pda_fn)(jko_js_pda_t *, const jko_js_schema_t *),
    const jko_js_schema_t *engine_schema,
    bool                  *js_active,
    jko_js_pda_t          *js_pda,
    jko_sample_params_t   *sample_cfg,
    bool                  *stoch_active,
    uint64_t              *rng_state,
    float                **pending_img_embeds,
    uint32_t              *pending_img_tokens,
    uint32_t              *pending_img_base_pos) {

    if (!sc->active) return;
    *js_active = sc->prev_js_active;
    // Always clear/rebind js_pda.schema BEFORE caller frees req_schema (zero dangling pointer!)
    reset_pda_fn(js_pda, sc->prev_js_active ? engine_schema : NULL);
    *sample_cfg = sc->prev_sample;
    if (stoch_active) *stoch_active = sc->prev_stoch;
    if (rng_state && sc->restore_rng) *rng_state = sc->prev_rng;
    if (pending_img_embeds && pending_img_tokens && pending_img_base_pos) {
        *pending_img_embeds   = sc->prev_img_embeds;
        *pending_img_tokens   = sc->prev_img_tokens;
        *pending_img_base_pos = sc->prev_img_base_pos;
    }
}

// Guard for continuous-batching worker steps under e->mu so batched steps never inherit
// legacy engine-global js_active or stochastic_active flags.
typedef struct {
    bool saved_js;
    bool saved_stoch;
} jko_cb_step_guard_t;

static inline void jko_cb_step_guard_enter(jko_cb_step_guard_t *g, bool *js_active, bool *stoch_active) {
    g->saved_js = *js_active;
    *js_active  = false;
    if (stoch_active) {
        g->saved_stoch = *stoch_active;
        *stoch_active  = false;
    } else {
        g->saved_stoch = false;
    }
}

static inline void jko_cb_step_guard_leave(const jko_cb_step_guard_t *g, bool *js_active, bool *stoch_active) {
    *js_active = g->saved_js;
    if (stoch_active) *stoch_active = g->saved_stoch;
}

#endif // JKO_REQ_SCOPE_H
