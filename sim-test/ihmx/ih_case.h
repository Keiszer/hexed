/* TEST ONLY: integer products of the matrix unit. The host sends a case, activations, weights and bias banks in the batch's input area; results come back raw. */
#ifndef IH_CASE_H
#define IH_CASE_H
#include <stdint.h>
#define IH_FLAG 0x4948u
#define IH_ACT 0x1000u     /* in the input area and, without the case, in VTCM: activations, up to 256 KB */
#define IH_WGT 0x80000u    /* weights, up to 512 KB */
#define IH_BIAS 0x100000u  /* 4 banks of 256 bytes */
#define IH_END 0x101000u
struct ih_case { uint32_t load, store, kt, reps, ctrl[4], out_rt, act_step, wgt_step, wgt_max, banks; }; /* load, store: see ih_mul; kt: tiles deep; steps: bytes a tile; wgt_max: most tiles of weights a packet; banks: how the banks are loaded, 0 four up front as the engine does on v79 and v81, 1 to 3 other ways (cases.py, set banks), 4 each right before its cvt as on v73 */
struct ih_out { uint64_t ticks; uint32_t rc, pad; }; /* then at 256: 4 tiles of 2 KB */
#endif
