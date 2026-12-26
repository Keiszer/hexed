/* S-C2 loader productionization (WP-B3, host-side).
 *
 * Canonical mode-dispatch table (one canonical mode per GGUF type;
 * defaults are the merged-tree defaults -- no default flip):
 *   F32  (type 0)  -> 702 (default)
 *   Q4_0 (type 2)  -> 628 (default; alternates 543/546 per census traits)
 *   Q4_1 (type 3)  -> 682 (default; 731 is the explicit-select active
 *                     alternate -- Qwen3 blk.{0,1,2}.ffn_down are Q4_1)
 *   Q6_K (type 14) -> 670 (default, embedding/output class)
 * Modes 730/731/732 are EXPLICIT-SELECT ONLY: this loader never picks
 * them implicitly and the S-C2 session never runs them (session_init
 * refuses non-702/628). Any GGUF type without a byte-traits entry is
 * a loud load failure; a traits-known type with no mode entry (e.g.
 * F16/BF16) audits with mode 0 -- known caveat (review R5), not
 * exercised by synth2/Qwen3. Never a guessed kernel.
 *
 * Shape gate: GEMV (2D) tensors must satisfy K%256==0 and R%nth==0.
 * Failures are load errors. The only padding permitted is the
 * documented tiled-blob zero row padding inside writers (rows>=R are
 * zero-filled tiles), which the gate does not hide.
 *
 * Arena planner: repack direct-to-arena in <=1 GiB DELAYED arenas in
 * strict layer order; every arena fd must be <2 GiB (E2b trap). A
 * single tensor larger than one arena is a loud load failure.
 */
#ifndef ENGINE_SC2_LOADER_H
#define ENGINE_SC2_LOADER_H
#include <stdint.h>
#include <stddef.h>

/* 0 ok; -1 loud refusal (caller prints name/R/K). */
int sc2_loader_shape_gate(uint32_t R, uint32_t K, uint32_t nth, const char *name);
/* Canonical dispatch for a GGUF type id. Returns 0 and fills modes
 * (alt_mode 0 = none; alt_explicit = alt must be explicitly selected),
 * or -1 for an unmapped type (loud load failure in the audit tool). */
int sc2_loader_mode_for_type(uint32_t type_id, uint32_t *def_mode,
                             uint32_t *alt_mode, int *alt_explicit);
int sc2_loader_is_explicit_select(uint32_t mode); /* 730/731/732 */
const char *sc2_loader_type_name(uint32_t type_id);
/* Block traits for byte accounting: elems per block / bytes per block.
 * Returns 0 ok, -1 unmapped type. */
int sc2_loader_type_traits(uint32_t type_id, uint64_t *block_elems, uint64_t *block_bytes);

typedef struct {
    char name[160];
    uint32_t type_id;
    uint32_t ndims;
    uint64_t dims[4];
    uint64_t nbytes;
    int64_t layer; /* -1 global, >=0 blk layer, 9999 tail (emb=-2) */
} sc2_tensor_info_t;

/* Strict layer order rank for the planner (emb first, layers asc,
 * output tail last, everything else in between by name). */
int sc2_loader_layer_of(const char *name);
/* Plan DELAYED arenas: tensors are consumed in strict layer order
 * (stable within a layer by input order). max_arena_bytes must be
 * <=1GiB. Returns arena count >=0, or -1 loud (oversize tensor /
 * bad max). arena_sizes_out (may be NULL) receives per-arena bytes
 * (up to max_arenas entries). */
int sc2_loader_plan_arenas(const sc2_tensor_info_t *ts, size_t n,
                           uint64_t max_arena_bytes,
                           uint64_t *arena_sizes_out, size_t max_arenas);

#endif /* ENGINE_SC2_LOADER_H */
