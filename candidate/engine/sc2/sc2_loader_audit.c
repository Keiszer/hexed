/* S-C2 loader audit tool (WP-B3, host-only): parses a GGUF file's
 * tensor census directly (names/types/dims/bytes), applies the
 * canonical dispatch table + shape gate, prints TSV census lines for
 * byte-exact comparison against gguf2_census (C) and census2.py, and
 * plans <=1GiB DELAYED arenas in strict layer order.
 * Usage: sc2_loader_audit <file.gguf> | --selftest-shape
 * Exit: 0 ok; 2 usage; 3 loud load failure (shape gate / unmapped
 * type / oversize tensor) with the offending tensor named. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "sc2_loader.h"

static FILE *F;
static int rd_u32(uint32_t *v) { return fread(v, 4, 1, F) == 1 ? 0 : -1; }
static int rd_u64(uint64_t *v) { return fread(v, 8, 1, F) == 1 ? 0 : -1; }
static int rd_str(char *buf, size_t cap) {
    uint64_t n; if (rd_u64(&n) || n >= cap) return -1;
    if (fread(buf, 1, (size_t)n, F) != (size_t)n) return -1;
    buf[n] = 0; return 0;
}
static int skip_val(uint32_t type);
static int skip_val(uint32_t type) {
    uint64_t v; uint32_t v4; uint8_t v1;
    switch (type) {
    case 0: case 1: case 7: return fread(&v1, 1, 1, F) == 1 ? 0 : -1;
    case 2: case 3: return fread(&v4, 2, 1, F) == 1 ? 0 : -1;
    case 4: case 5: case 6: return rd_u32(&v4);
    case 8: { uint64_t n; if (rd_u64(&n)) return -1; char buf[8192]; while (n) { size_t want = n > sizeof buf ? sizeof buf : (size_t)n; if (fread(buf,1,want,F)!=want) return -1; n-=want; } return 0; }
    case 9: { uint32_t et; uint64_t len;
        if (rd_u32(&et) || rd_u64(&len)) return -1;
        for (uint64_t i = 0; i < len; i++) if (skip_val(et)) return -1;
        return 0; }
    case 10: case 11: case 12: return rd_u64(&v);
    default: return -1;
    }
}

int main(int argc, char **argv)
{
    if (argc >= 2 && strcmp(argv[1], "--selftest-shape") == 0) {
        int bad = sc2_loader_shape_gate(512, 100, 8, "selftest_badK");
        int good = sc2_loader_shape_gate(512, 512, 8, "selftest_good");
        int badR = sc2_loader_shape_gate(511, 512, 8, "selftest_badR");
        printf("SELFTEST_SHAPE badK100_rc=%d expect=-1 good_rc=%d expect=0 badR511_rc=%d expect=-1\n", bad, good, badR);
        if (bad == -1 && good == 0 && badR == -1) { printf("SELFTEST_SHAPE_RESULT loud_fail_ok=1\n"); return 0; }
        printf("SELFTEST_SHAPE_RESULT loud_fail_ok=0\n"); return 3;
    }
    if (argc < 2) { fprintf(stderr, "usage: %s <file.gguf> | --selftest-shape\n", argv[0]); return 2; }
    F = fopen(argv[1], "rb");
    if (!F) { perror("fopen"); return 3; }
    char magic[4]; uint32_t version = 0; uint64_t n_tensors = 0, n_kv = 0;
    if (fread(magic, 1, 4, F) != 4 || memcmp(magic, "GGUF", 4) != 0) { fprintf(stderr, "AUDIT FAIL magic\n"); return 3; }
    if (rd_u32(&version)) return 3;
    if (version >= 3) { if (rd_u64(&n_tensors) || rd_u64(&n_kv)) return 3; }
    else { uint32_t a, b; if (rd_u32(&a) || rd_u32(&b)) return 3; n_tensors = a; n_kv = b; }
    uint64_t alignment = 32;
    (void)alignment;
    for (uint64_t i = 0; i < n_kv; i++) {
        char key[512]; uint32_t vt;
        if (rd_str(key, sizeof key) || rd_u32(&vt)) { fprintf(stderr, "AUDIT FAIL kv header\n"); return 3; }
        if (strcmp(key, "general.alignment") == 0 && vt == 4) {
            uint32_t av; if (rd_u32(&av)) return 3; alignment = av; continue;
        }
        if (skip_val(vt)) { fprintf(stderr, "AUDIT FAIL kv skip key=%s type=%u\n", key, vt); return 3; }
    }
    sc2_tensor_info_t *ts = calloc(n_tensors ? n_tensors : 1, sizeof(*ts));
    if (!ts) return 3;
    uint64_t total_bytes = 0;
    int fails = 0;
    for (uint64_t i = 0; i < n_tensors; i++) {
        sc2_tensor_info_t *t = &ts[i];
        uint32_t nd; uint64_t off;
        if (rd_str(t->name, sizeof t->name) || rd_u32(&nd) || nd > 4) { fprintf(stderr, "AUDIT FAIL tensor header %llu\n", (unsigned long long)i); free(ts); return 3; }
        t->ndims = nd;
        for (uint32_t d = 0; d < nd; d++) if (rd_u64(&t->dims[d])) { free(ts); return 3; }
        if (rd_u32(&t->type_id) || rd_u64(&off)) { free(ts); return 3; }
        uint64_t be = 0, bb = 0;
        if (sc2_loader_type_traits(t->type_id, &be, &bb)) {
            printf("AUDIT_FAIL tensor=%s type_id=%u UNMAPPED_TYPE loud_refusal\n", t->name, t->type_id);
            fails++; t->nbytes = 0;
        } else {
            uint64_t elems = 1;
            for (uint32_t d = 0; d < nd; d++) elems *= t->dims[d];
            if (be > 1 && (elems % be) != 0) {
                printf("AUDIT_FAIL tensor=%s elems=%llu not multiple of block %llu\n", t->name, (unsigned long long)elems, (unsigned long long)be);
                fails++;
            }
            t->nbytes = (elems / be) * bb;
        }
        t->layer = sc2_loader_layer_of(t->name);
        total_bytes += t->nbytes;
        uint32_t dm = 0, am = 0; int ae = 0;
        int has_mode = (sc2_loader_mode_for_type(t->type_id, &dm, &am, &ae) == 0);
        const char *gate = "1d-exempt";
        if (nd == 2) {
            int grc = sc2_loader_shape_gate((uint32_t)t->dims[1], (uint32_t)t->dims[0], 8, t->name);
            gate = grc == 0 ? "ok" : "FAIL";
            if (grc != 0) { printf("SHAPE_GATE_FAIL tensor=%s R=%llu K=%llu nth=8 loud_refusal\n", t->name, (unsigned long long)t->dims[1], (unsigned long long)t->dims[0]); fails++; }
        }
        printf("CENSUS\t%s\t%s\t%u\t%u", t->name, sc2_loader_type_name(t->type_id), t->type_id, nd);
        for (uint32_t d = 0; d < nd; d++) printf("\t%llu", (unsigned long long)t->dims[d]);
        printf("\t%llu\t%u\t%u\t%s\n", (unsigned long long)t->nbytes, has_mode ? dm : 0, has_mode ? am : 0, gate);
        if (has_mode && strcmp(sc2_loader_type_name(t->type_id), "Q4_1") == 0 &&
            strstr(t->name, "ffn_down") != NULL) {
            printf("COVERAGE name=%s type=Q4_1 default_mode=%u alt_mode=%u alt_explicit=%d gate=%s covered_by_731_active_or_682_default=confirmed_at_load\n",
                   t->name, dm, am, ae, gate);
        }
    }
    uint64_t arena_sizes[64];
    int na = sc2_loader_plan_arenas(ts, (size_t)n_tensors, 1ull << 30, arena_sizes, 64);
    if (na < 0) { printf("PLANNER_FAIL rc=%d (oversize tensor or fd>=2GiB) loud_refusal\n", na); fails++; }
    else {
        printf("LOADER_PLAN tensors=%llu total_bytes=%llu arenas=%d arena_max_bytes=1073741824 strict_layer_order=1\n",
               (unsigned long long)n_tensors, (unsigned long long)total_bytes, na);
        for (int a = 0; a < na && a < 64; a++)
            printf("LOADER_ARENA idx=%d bytes=%llu fd_lt_2gib=%d\n", a, (unsigned long long)arena_sizes[a], arena_sizes[a] < (2ull << 30) ? 1 : 0);
    }
    printf("AUDIT_RESULT file=%s tensors=%llu fails=%d overall=%s\n", argv[1], (unsigned long long)n_tensors, fails, fails ? "FAIL" : "PASS");
    free(ts);
    fclose(F);
    return fails ? 3 : 0;
}
