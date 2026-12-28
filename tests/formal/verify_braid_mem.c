// RAM headroom policy checks for the jaikooo-braid Tier-1 cache (no GPU or model needed).
#include "braid/braid_mem.h"

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "[FAIL] %s:%d %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

int main(void) {
    const size_t chunk = BRAID_GIB_KIB(2), head = BRAID_GIB_KIB(BRAID_HEADROOM_AUTO_GIB);

    CHECK(braid_mem_avail_kib() > 0);
    CHECK(braid_mem_can_grow(0, chunk, head));
    CHECK(braid_mem_can_grow(1, chunk, 0));
    CHECK(!braid_mem_must_shed(0, head));
    CHECK(!braid_mem_must_shed(1, 0));

    // Growth from any start, with another process taking RAM at the same time, never eats the headroom.
    for (size_t start = 0; start <= 128; start++) {
        for (size_t rival = 0; rival <= 3; rival++) {
            size_t avail = BRAID_GIB_KIB(start) + 1U;
            while (braid_mem_can_grow(avail, chunk, head)) {
                avail -= chunk;
                CHECK(avail >= head);
                size_t take = BRAID_GIB_KIB(rival);
                avail = avail > take ? avail - take : 1U;
            }
        }
    }
    // A freshly filled cache must not immediately shed, nor must one that has just shed.
    CHECK(!braid_mem_must_shed(head, head));
    // The boot race from the field: 20 GiB claimed by another server after the cache filled.
    size_t avail = head, resident = BRAID_GIB_KIB(70);
    for (int s = 0; s < 10; s++) {
        avail -= BRAID_GIB_KIB(2);
        if (braid_mem_must_shed(avail, head)) {
            while (avail < head && resident >= chunk) { avail += chunk; resident -= chunk; }
        }
        CHECK(avail >= BRAID_GIB_KIB(6));
    }
    puts("[PASS] braid RAM headroom policy");
    return 0;
}
