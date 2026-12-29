/* sc3_quasar_areas.h: how memory areas lie in the 4 GB that a program on the NPU reaches before v81. Pure arithmetic, for sc3_quasar_dev_main.c, the plan of quasar_gen.c and cli/quasar/test/areas_test.c.
 *
 * The kernel (6.x and 7.x, iommu_dma_alloc_iova) puts an area at the highest free place that is a multiple of its size rounded up to a power of two. Measured with sim-test/map/map_try.c on the
 * AYN Odin 3 (v79, 2026-12-28), engine library open: 4.15 GB in all could be had. The free places below agree with all ten tries (areas_test.c); so 3.26 GB started and 3.35 did not because of the sizes, not the sum. */
#ifndef SC3_QUASAR_AREAS_H
#define SC3_QUASAR_AREAS_H
#include <stdint.h>
#include <string.h>
#define QA_MIB 1048576ull
#define QA_KEEP 256u /* MiB that have to stay free: heap, stacks and queues of the program on the NPU, and room for an area that has to be split (area_split, sc3_quasar_dev_main.c) */
#define QA_STATE 66060288ull /* bytes: layers' states share an area up to here (63 MiB), so that it fits between the large ones; one layer's state stays whole */
enum { QA_MOST = 40, QA_ALL = 4096, QA_LOW = 64, QA_HOLE = 240, QA_HOLE_END = 256, QA_TOP = 4088 }; /* MiB; free is what lies between low and top, but for the hole */
/* Tensors of z[i] bytes into as few areas of at most `most` bytes as the simple way finds: the largest first, each into the first area with room. at[i]: its area from 0; off[i]: its place there. How many areas, or -1: too many or a tensor too large */
static inline int qa_pack(const uint64_t *z, int n, uint64_t most, int max, uint8_t *at, uint64_t *off, uint64_t *area) {
    uint8_t done[1024]; int used = 0; if (n < 0 || n > 1024) return -1;
    memset(done, 0, (size_t)n);
    for (int k = 0; k < n; k++) {
        int b = -1, a = 0; for (int i = 0; i < n; i++) if (!done[i] && (b < 0 || z[i] > z[b])) b = i; /* equal ones in their order */
        while (a < used && area[a] + z[b] > most) a++;
        if (a == used) { if (used == max || z[b] > most) return -1; area[used++] = 0; }
        at[b] = (uint8_t)a; off[b] = area[a]; area[a] += z[b]; done[b] = 1;
    }
    return used;
}
/* do areas of these sizes find a place, the largest first, with `keep` MiB to spare? left: MiB that stay free */
static inline int qa_fits(const uint64_t *area, int n, uint32_t keep, uint32_t *left) {
    static uint8_t taken[QA_ALL]; uint8_t done[QA_MOST]; uint32_t room = QA_TOP - QA_LOW - (QA_HOLE_END - QA_HOLE); if (n > QA_MOST) return 0;
    memset(taken, 0, sizeof taken); memset(taken, 1, QA_LOW); memset(taken + QA_HOLE, 1, QA_HOLE_END - QA_HOLE); memset(taken + QA_TOP, 1, QA_ALL - QA_TOP); memset(done, 0, sizeof done);
    for (int k = 0; k < n; k++) {
        int b = -1; for (int i = 0; i < n; i++) if (!done[i] && (b < 0 || area[i] > area[b])) b = i;
        done[b] = 1; if (!area[b]) continue;
        const uint64_t m = (area[b] + QA_MIB - 1u) / QA_MIB; if (m > QA_ALL) return 0; const uint32_t z = (uint32_t)m; uint32_t step = 1; while (step < z) step *= 2u;
        int64_t p = (int64_t)((QA_ALL - z) / step * step); for (; p >= 0; p -= step) { uint32_t i = 0; while (i < z && !taken[p + i]) i++; if (i == z) break; }
        if (p < 0) return 0;
        memset(taken + p, 1, z); room -= z;
    }
    if (left) *left = room;
    return room >= keep;
}
#endif
