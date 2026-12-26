/* S-C2 loader productionization (WP-B3): see sc2_loader.h. */
#include "sc2_loader.h"
#include <string.h>
#include <stdlib.h>

int sc2_loader_shape_gate(uint32_t R, uint32_t K, uint32_t nth, const char *name)
{
    (void)name;
    if (R == 0 || K == 0 || nth == 0) return -1;
    if ((K % 256u) != 0) return -1;
    if ((R % nth) != 0) return -1;
    return 0;
}

const char *sc2_loader_type_name(uint32_t type_id)
{
    switch (type_id) {
    case 0: return "F32";
    case 1: return "F16";
    case 2: return "Q4_0";
    case 3: return "Q4_1";
    case 6: return "Q5_0";
    case 7: return "Q5_1";
    case 8: return "Q8_0";
    case 9: return "Q8_1";
    case 10: return "Q2_K";
    case 11: return "Q3_K";
    case 12: return "Q4_K";
    case 13: return "Q5_K";
    case 14: return "Q6_K";
    case 30: return "BF16";
    default: return "UNKNOWN";
    }
}

int sc2_loader_type_traits(uint32_t type_id, uint64_t *block_elems, uint64_t *block_bytes)
{
    struct { uint32_t id; uint64_t e, b; } tab[] = {
        { 0, 1, 4 }, { 1, 1, 2 }, { 30, 1, 2 },
        { 2, 32, 18 }, { 3, 32, 20 }, { 6, 32, 22 }, { 7, 32, 24 },
        { 8, 32, 34 }, { 9, 32, 36 },
        { 10, 256, 84 }, { 11, 256, 110 }, { 12, 256, 144 },
        { 13, 256, 176 }, { 14, 256, 210 },
    };
    for (size_t i = 0; i < sizeof(tab) / sizeof(tab[0]); i++)
        if (tab[i].id == type_id) { *block_elems = tab[i].e; *block_bytes = tab[i].b; return 0; }
    return -1;
}

int sc2_loader_is_explicit_select(uint32_t mode)
{
    return (mode == 730u || mode == 731u || mode == 732u) ? 1 : 0;
}

int sc2_loader_mode_for_type(uint32_t type_id, uint32_t *def_mode,
                             uint32_t *alt_mode, int *alt_explicit)
{
    *alt_mode = 0; *alt_explicit = 0;
    switch (type_id) {
    case 0: *def_mode = 702; return 0;              /* F32 */
    case 2: *def_mode = 628; *alt_mode = 543; return 0; /* Q4_0 (alt 546 also shipped) */
    case 3: *def_mode = 682; *alt_mode = 731; *alt_explicit = 1; return 0; /* Q4_1 */
    case 14: *def_mode = 670; return 0;             /* Q6_K */
    default: return -1;
    }
}

int sc2_loader_layer_of(const char *name)
{
    if (!name) return 5000;
    if (strcmp(name, "token_embd.weight") == 0) return -2;
    if (strncmp(name, "blk.", 4) == 0) {
        int L = atoi(name + 4);
        return L;
    }
    if (strncmp(name, "output", 6) == 0) return 9999;
    return 5000;
}

struct plan_ent { const sc2_tensor_info_t *t; size_t idx; };
static int plan_cmp(const void *a, const void *b)
{
    const struct plan_ent *ea = (const struct plan_ent *)a;
    const struct plan_ent *eb = (const struct plan_ent *)b;
    if (ea->t->layer != eb->t->layer) return ea->t->layer < eb->t->layer ? -1 : 1;
    if (ea->idx != eb->idx) return ea->idx < eb->idx ? -1 : 1;
    return 0;
}

int sc2_loader_plan_arenas(const sc2_tensor_info_t *ts, size_t n,
                           uint64_t max_arena_bytes,
                           uint64_t *arena_sizes_out, size_t max_arenas)
{
    const uint64_t ONE_GIB = 1ull << 30;
    const uint64_t TWO_GIB = 2ull << 30;
    if (max_arena_bytes == 0 || max_arena_bytes > ONE_GIB) return -1;
    if (n == 0) return 0;
    struct plan_ent *ents = (struct plan_ent *)malloc(n * sizeof(*ents));
    if (!ents) return -1;
    for (size_t i = 0; i < n; i++) {
        ents[i].t = &ts[i]; ents[i].idx = i;
        if (ts[i].nbytes > max_arena_bytes) { free(ents); return -2; }
    }
    qsort(ents, n, sizeof(*ents), plan_cmp);
    int arenas = 1;
    uint64_t cur = 0;
    for (size_t i = 0; i < n; i++) {
        uint64_t b = ents[i].t->nbytes;
        if (cur > 0 && cur + b > max_arena_bytes) {
            if (arena_sizes_out && (size_t)(arenas - 1) < max_arenas) arena_sizes_out[arenas - 1] = cur;
            arenas++; cur = 0;
        }
        cur += b;
        if (cur >= TWO_GIB) { free(ents); return -3; } /* fd <2GiB per arena (E2b) */
    }
    if (arena_sizes_out && (size_t)(arenas - 1) < max_arenas) arena_sizes_out[arenas - 1] = cur;
    free(ents);
    return arenas;
}
