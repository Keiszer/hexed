#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT CDSPRPC_DIR; [ -n "${Q4_GGML:-}" ] || { need LLAMA_BUILD; Q4_GGML=$LLAMA_BUILD; }; export Q4_GGML # llama.cpp for the test programs
# SC3 S1 session builder (distinct artifact; never calls the shipped
# engine/sc2/build.sh, the S0 join builder, or any m2 builder, and
# never deletes or overwrites anything). Builds:
#   * DSP .so (libsc3session-v81.so) via FEX hexagon-clang cmake v81
#     from sc3_session_dsp/ linking the shipped gemv_kernels.c +
#     elem_hvx.c by linkage only (no kernel edits);
#   * host probe sc3_session_main (stub + pinned libcdsprpc 1.0.10);
#   * host verifier sc3_session_ref (plain gcc; no transport or
#     runtime-memory symbols, checked below);
# into an absent-checked build dir. TMPDIR is forced INSIDE the
# build dir on WT disk: host tmp is quota-full, so all compiler
# scratch stays off host tmp (the two lock files pre-exist and are
# only flocked by the runner). The FEX rootfs mount must pre-exist
# under a canonical non-host-tmp XDG_RUNTIME_DIR; this script never
# creates it or falls back to host tmp.
#
# Usage:
#   KEEP_MNT=1 SC3_SESSION_BUILD_DIR=$PWD/engine/sc2/build-sc3-session-<new> \
#       bash engine/sc2/build_sc3_session.sh
#   KEEP_MNT=1 BUILD_REF_ONLY=1 SC3_SESSION_BUILD_DIR=$PWD/engine/sc2/build-sc3-session-ref<N> \
#       bash engine/sc2/build_sc3_session.sh
# The FEX rootfs mount is left in place (KEEP_MNT=1); this script
# never unmounts it. Run under both DSP locks (mount/toolchain
# state is shared) -- see run REPORT commands.
set -eu
cd "$(dirname "$0")"
if [ "${KEEP_MNT:-}" != "1" ]; then
  echo "build_sc3_session: KEEP_MNT=1 required (see header)" >&2
  exit 2
fi
# --- default switches (since 2026-12-23): the fully optimized engine unless told otherwise.
#   SC3_QWEN4_QUASAR=1            Quasar with everything on; add SC3_x=0 to leave one out.
#   SC3_UNIVERSAL=1               one library for Quasar, every model that is a list of steps (SC3_STEPS) and Qwen3-1.7B; the session header picks the model.
#   no switch, or only SC3_x=0    Qwen3-1.7B with everything on.
#   any other switch              exactly the switches given, as before.
#   SC3_DEFAULTS=0                exactly the switches given, for Quasar too (comparisons).
#   SC3_QUASAR_FAST=0             Quasar's defaults as they were before 2026-12-25: without prompt batches and the
#                                 newer single-token options (older comparison builds). They are in the shared
#                                 library (SC3_UNIVERSAL=1), too; Qwen3 gives the same tokens at the same speed
#                                 with them (2026-12-25-a1-q3uni-dev).
#   SC3_DSP=v81|v79|v73           the DSP to build for (default v81: Snapdragon X2). v79: Snapdragon 8 Elite, v73: Snapdragon X, first
#                                 generation. Not run on such devices yet, only in the simulator (docs/development.md).
SC3_DSP=${SC3_DSP:-v81}
case $SC3_DSP in
  v81|v79) ;;
  v73) # four vector units: four threads. Quasar's steps are laid out for eight, so only Qwen3 is built.
    if [ "${SC3_UNIVERSAL:-0}" = "1" ] || env | grep -qE '^SC3_(QWEN4_[A-Z0-9_]+|MULTI_PD_EXTVA|PP_BATCH)=[^0]'; then echo "build_sc3_session: v73 has four vector units; Quasar's steps need eight" >&2; exit 2; fi
    export SC3_HVX4=1 ;;
  *) echo "build_sc3_session: SC3_DSP is v81, v79 or v73, not $SC3_DSP" >&2; exit 2 ;;
esac
sc3_given=$(env | grep -E '^SC3_[A-Z0-9_]+=' | grep -vE '^SC3_(SESSION_BUILD_DIR|DEFAULTS|QUASAR_FAST|DSP|HVX4|TWINS)=|=0?$' || true)
sc3_model=
if [ "${SC3_DEFAULTS:-1}" = "1" ] && [ "${BUILD_REF_ONLY:-0}" != "1" ]; then
  if [ "${SC3_UNIVERSAL:-0}" = "1" ] || [ "${SC3_QWEN4_QUASAR:-0}" = "1" ]; then sc3_model=quasar; elif [ -z "$sc3_given" ]; then sc3_model=qwen3; fi
fi
if [ -n "$sc3_model" ]; then
  sc3_on="ACTB_M3 ACTB_B P3_OPT P3_POOL P3_W2 P3_W2_ATTN P3_W3 P3_W4 P3_W5_8T P3_W6 P3_LIVE LIVE_SEQ1024 M6_ATTN M6_KV_Q8 M5_PREFILL M5_HMX_BATCH M5_HMX_RESIDENT
    P3_PF_SWIGLU_HVX P3_PF_SWIGLU_POOL P3_PF_SWIGLU_POOL_TWOGEN_BUILD P3_PF_RMSNORM_POOL P3_PF_STAGE3_CONV_HVX P3_PF_STAGE3_MBATCH P3_PF_STAGE3_ABATCH P3_PF_STAGE3_ABPACK ALL_FORMATS"
  if [ "$sc3_model" = quasar ]; then # FA_OPT, HC_OPT, GDN_OPT2, MOE_OPT, QSA_OPT, GDN_EARLY, GDN_LATE_Z, FA_EARLY and HC_EARLY follow below
    sc3_on="$sc3_on MULTI_ARENA MULTI_PD_EXTVA QWEN4_GDN QWEN4_GDN_TOKENLOOP QWEN4_GDN_OPT QWEN4_MOE QWEN4_MOE_TOKENLOOP QWEN4_MOE_POOL QWEN4_FA QWEN4_QSA QWEN4_QSA_HVX QWEN4_MIXED QWEN4_LEAN_CACHE QWEN4_HC QWEN4_CHAIN QWEN4_PLE"
    [ "${SC3_UNIVERSAL:-0}" != "1" ] || sc3_on="QWEN4_QUASAR M6_KV_Q8_KEQ $sc3_on"
  elif [ "${SC3_M6_KV_Q8:-1}" = "1" ]; then sc3_on="$sc3_on M6_KV_Q8_KEQ"; fi # the corrected 8-bit cache; its factors are for Qwen3-1.7B only
  for sc3_x in $sc3_on; do eval ": \"\${SC3_$sc3_x:=1}\"; export SC3_$sc3_x"; done
  # The fastest tested options, in the order in which they need each other: one that is switched off leaves out what needs it.
  sc3_fast=0; if [ "$sc3_model" = quasar ]; then sc3_fast=${SC3_QUASAR_FAST:-1}; fi
  # Drafting with fast checks, the lean and shared work area and the newer kernels, as they passed 30,000 generated tokens on an X2 (2026-12-26); both ways of the kernels stay in the library (QK_SWITCH), as tested.
  if [ "$sc3_fast" = "1" ] && [ "$SC3_DSP" = v81 ]; then for sc3_x in PP_SMALL DFLASH2 S_LEAN DF2_OWN QK_SCALAR QK_ACT_FAST IQ3_SCALAR PP_BYTES_FAST CALM_WAITS QK_SWITCH; do eval ": \"\${SC3_$sc3_x:=1}\"; export SC3_$sc3_x"; done; fi
  # The same for v79 as they passed on an 8 Elite (2026-12-29), without IQ3_SCALAR, which was not measured there; TWO_STAGE only acts for a model file that asks for it. PP_FIVE: six vector units, prompt batches in five shares, one a
  # thread (sc3_pp_vec.h; 11 % faster). SC3_PP_FIVE=0: seven, as on v81
  if [ "$sc3_fast" = "1" ] && [ "$SC3_DSP" = v79 ]; then for sc3_x in PP_FIVE PP_SMALL DFLASH2 S_LEAN DF2_OWN QK_SCALAR QK_ACT_FAST PP_BYTES_FAST CALM_WAITS QK_SWITCH TWO_STAGE; do eval ": \"\${SC3_$sc3_x:=1}\"; export SC3_$sc3_x"; done; fi
  echo "build_sc3_session: default switches for $sc3_model$([ "$sc3_fast" != "1" ] || echo ", with the fastest tested options")"
fi
# --- end of default switches
export HEXAGON_SDK_ROOT=$HEXAGON_SDK_ROOT
export HEXAGON_TOOLS_ROOT=$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04
CDSPRPC_DIR=$CDSPRPC_DIR
BUILD_DIR=${SC3_SESSION_BUILD_DIR:-"$PWD/build-sc3-session"}
DSP_SRC="$PWD/sc3_session_dsp"

case "$BUILD_DIR" in
  "$PWD"/build-sc3-session|"$PWD"/build-sc3-session-*)
    ;;
  *)
    echo "build_sc3_session: SC3_SESSION_BUILD_DIR must be engine/sc2/build-sc3-session[-<suffix>]: $BUILD_DIR" >&2
    exit 2
    ;;
esac
if [ -e "$BUILD_DIR" ]; then
  echo "build_sc3_session: REFUSING pre-existing build dir: $BUILD_DIR (choose a new absent-checked path)" >&2
  exit 2
fi
if [ ! -f "$CDSPRPC_DIR/libcdsprpc.so" ]; then
  echo "build_sc3_session: pinned libcdsprpc missing: $CDSPRPC_DIR/libcdsprpc.so" >&2
  exit 2
fi

RUNTIME_DIR=${XDG_RUNTIME_DIR:-}
if [ -z "$RUNTIME_DIR" ]; then
  echo "build_sc3_session: XDG_RUNTIME_DIR required (canonical non-host-tmp existing dir; no fallback)" >&2
  exit 2
fi
case "$RUNTIME_DIR" in
  /*) ;;
  *) echo "build_sc3_session: XDG_RUNTIME_DIR must be absolute canonical: $RUNTIME_DIR" >&2; exit 2 ;;
esac
RUNTIME_REAL=$(readlink -f "$RUNTIME_DIR" 2>/dev/null || true)
if [ -z "$RUNTIME_REAL" ] || [ "$RUNTIME_REAL" != "$RUNTIME_DIR" ] || [ ! -d "$RUNTIME_REAL" ]; then
  echo "build_sc3_session: XDG_RUNTIME_DIR must be a canonical existing directory: $RUNTIME_DIR" >&2
  exit 2
fi
HOST_TMP="/"; HOST_TMP="${HOST_TMP}tmp"
case "$RUNTIME_REAL" in
  "$HOST_TMP"|"$HOST_TMP"/*)
    echo "build_sc3_session: XDG_RUNTIME_DIR must not be under host tmp: $RUNTIME_REAL" >&2
    exit 2
    ;;
esac
MNT="$RUNTIME_REAL/llama-x86root"
if [ ! -d "$MNT" ] || ! mountpoint -q "$MNT"; then
  echo "build_sc3_session: required pre-existing FEX rootfs mount missing: $MNT (no mkdir/mount fallback)" >&2
  exit 2
fi
export QEMU_LD_PREFIX="$MNT"

if [ "${SC3_P3_PROF:-0}" = "1" ] && [ "${SC3_P3_PFPROF:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PROF=1 + SC3_P3_PFPROF=1 together (decode PROF and prefill PFPROF are mutually exclusive)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_SWIGLU_CHECK:-0}" = "1" ] && [ "${SC3_P3_PFPROF:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_SWIGLU_CHECK=1 without SC3_P3_PFPROF=1 (CHECK telemetry rides the 128B PFPROF publish only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_SWIGLU_CHECK:-0}" = "1" ] && [ "${SC3_P3_PROF:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_SWIGLU_CHECK=1 with SC3_P3_PROF=1" >&2
  exit 2
fi
if [ "${SC3_P3_PF_SWIGLU_CHECK:-0}" = "1" ] && [ "${SC3_P3_PF_SWIGLU_HVX:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_SWIGLU_CHECK=1 without SC3_P3_PF_SWIGLU_HVX=1" >&2
  exit 2
fi
if [ "${SC3_P3_PF_SWIGLU_HVX:-0}" = "1" ] && [ "${SC3_M5_PREFILL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_SWIGLU_HVX=1 without SC3_M5_PREFILL=1 (prefill stage-7 slot required)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_SWIGLU_HVX:-0}" = "1" ] && [ "${SC3_P3_POOL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_SWIGLU_HVX=1 without SC3_P3_POOL=1 (pool quiescence guard required)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_SWIGLU_HVX:-0}" = "1" ] && [ "${SC3_P3_W3:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_SWIGLU_HVX=1 without SC3_P3_W3=1" >&2
  exit 2
fi
if [ "${SC3_P3_PF_SWIGLU_POOL:-0}" = "1" ] && [ "${SC3_P3_PF_SWIGLU_CHECK:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_SWIGLU_POOL=1 with SC3_P3_PF_SWIGLU_CHECK=1 (CHECK pollutes pool windows; mutually exclusive)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_SWIGLU_POOL:-0}" = "1" ] && [ "${SC3_P3_PROF:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_SWIGLU_POOL=1 with SC3_P3_PROF=1 (legacy PROF stays off in pool dev builds)" >&2
  exit 2
fi
# Validated Branch B: POOL=1 without PFPROF=1 is allowed (unprof validated
# builds); dev required PFPROF only for its 128B-publish timing.
if [ "${SC3_P3_PF_SWIGLU_POOL:-0}" = "1" ] && [ "${SC3_P3_PF_SWIGLU_HVX:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_SWIGLU_POOL=1 without SC3_P3_PF_SWIGLU_HVX=1" >&2
  exit 2
fi
if [ "${SC3_P3_PF_SWIGLU_POOL_FORCE_LOCKFAIL:-0}" = "1" ] && [ "${SC3_P3_PF_SWIGLU_POOL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_SWIGLU_POOL_FORCE_LOCKFAIL=1 without SC3_P3_PF_SWIGLU_POOL=1 (NC-B1 dev negative control only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_SWIGLU_POOL_FORCE_TIMEOUT:-0}" = "1" ] && [ "${SC3_P3_PF_SWIGLU_POOL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_SWIGLU_POOL_FORCE_TIMEOUT=1 without SC3_P3_PF_SWIGLU_POOL=1 (NC-B2 dev negative control only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_SWIGLU_POOL_WAKE:-0}" = "1" ] && [ "${SC3_P3_PF_SWIGLU_POOL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_SWIGLU_POOL_WAKE=1 without SC3_P3_PF_SWIGLU_POOL=1 (wake floor dev only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_SWIGLU_POOL_FORCE_LOCKFAIL:-0}" = "1" ] && [ "${SC3_P3_PF_SWIGLU_POOL_FORCE_TIMEOUT:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_SWIGLU_POOL_FORCE_LOCKFAIL=1 with SC3_P3_PF_SWIGLU_POOL_FORCE_TIMEOUT=1 (mutually exclusive NC builds)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_SWIGLU_POOL_WAKE:-0}" = "1" ] && { [ "${SC3_P3_PF_SWIGLU_POOL_FORCE_LOCKFAIL:-0}" = "1" ] || [ "${SC3_P3_PF_SWIGLU_POOL_FORCE_TIMEOUT:-0}" = "1" ]; }; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_SWIGLU_POOL_WAKE=1 with POOL_FORCE injection (separate dev builds)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_SWIGLU_POOL_TWOGEN_BUILD:-0}" = "1" ] && [ "${SC3_P3_PF_SWIGLU_POOL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_SWIGLU_POOL_TWOGEN_BUILD=1 without SC3_P3_PF_SWIGLU_POOL=1 (two-generation build is inside the pool window)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_SWIGLU_POOL_TWOGEN_BUILD:-0}" = "1" ] && [ "${SC3_P3_PF_SWIGLU_POOL_WAKE:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_SWIGLU_POOL_TWOGEN_BUILD=1 with SC3_P3_PF_SWIGLU_POOL_WAKE=1 (mutually exclusive; wake floor already measured)" >&2
  exit 2
fi
if [ "${SC3_HMX_LIFE_PROBE:-0}" = "1" ] && [ "${SC3_P3_PFPROF:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_HMX_LIFE_PROBE=1 without SC3_P3_PFPROF=1 (dev probe telemetry rides the PFPROF publish only)" >&2
  exit 2
fi
if [ "${SC3_M5_HMX_BATCH:-0}" = "1" ] && [ "${SC3_M5_PREFILL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_M5_HMX_BATCH=1 without SC3_M5_PREFILL=1 (group batching is prefill-only)" >&2
  exit 2
fi
if [ "${SC3_M5_HMX_RESIDENT:-0}" = "1" ] && [ "${SC3_M5_PREFILL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_M5_HMX_RESIDENT=1 without SC3_M5_PREFILL=1 (chunk residency is prefill-only)" >&2
  exit 2
fi
if [ "${SC3_MULTI_ARENA:-0}" = "1" ] && [ "${SC3_P3_POOL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_MULTI_ARENA=1 without SC3_P3_POOL=1 (Q1-1 MA resolver rides the credited pool stack)" >&2
  exit 2
fi
if [ "${SC3_MULTI_ARENA:-0}" = "1" ] && [ "${SC3_M5_PREFILL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_MULTI_ARENA=1 without SC3_M5_PREFILL=1 (Q1-1 MA resolver rides HMX prefill)" >&2
  exit 2
fi
if [ "${SC3_MULTI_PD_EXTVA:-0}" = "1" ] && [ "${SC3_MULTI_ARENA:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_MULTI_PD_EXTVA=1 without SC3_MULTI_ARENA=1 (Q1-4 ext-VA rides the MA ABI)" >&2
  exit 2
fi
if [ "${SC3_QWEN4_MOE:-0}" = "1" ] && [ "${SC3_MULTI_ARENA:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_MOE=1 without SC3_MULTI_ARENA=1 (Q2-1 MoE block rides the MA ABI)" >&2
  exit 2
fi
if [ "${SC3_QWEN4_MOE_TOKENLOOP:-0}" = "1" ] && [ "${SC3_QWEN4_MOE:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_MOE_TOKENLOOP=1 without SC3_QWEN4_MOE=1 (Q2-3 token-loop requires Q2-1 MoE block)" >&2
  exit 2
fi
if [ "${SC3_QWEN4_GDN:-0}" = "1" ] && [ "${SC3_MULTI_ARENA:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_GDN=1 without SC3_MULTI_ARENA=1 (Q3-1 GDN block rides the MA ABI)" >&2
  exit 2
fi
if [ "${SC3_QWEN4_GDN_TOKENLOOP:-0}" = "1" ] && [ "${SC3_QWEN4_GDN:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_GDN_TOKENLOOP=1 without SC3_QWEN4_GDN=1 (Q3-3 token-loop requires Q3-2 GDN block)" >&2
  exit 2
fi
if [ "${SC3_QWEN4_FA:-0}" = "1" ] && [ "${SC3_MULTI_ARENA:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_FA=1 without SC3_MULTI_ARENA=1 (Q4a FA block rides the MA ABI)" >&2
  exit 2
fi
if [ "${SC3_QWEN4_QSA:-0}" = "1" ] && [ "${SC3_QWEN4_FA:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_QSA=1 without SC3_QWEN4_FA=1 (Q4b indexer stacks on FA)" >&2
  exit 2
fi
if [ "${SC3_QWEN4_GDN_OPT:-0}" = "1" ] && { [ "${SC3_QWEN4_GDN:-0}" != "1" ] || [ "${SC3_P3_W6:-0}" != "1" ] || [ "${SC3_P3_W5_8T:-0}" != "1" ]; }; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_GDN_OPT=1 without SC3_QWEN4_GDN=1, SC3_P3_W6=1 and SC3_P3_W5_8T=1 (needs the GDN block and the 8-thread pool)" >&2
  exit 2
fi
if [ "${SC3_QWEN4_GDN_OPT2:-0}" = "1" ] && [ "${SC3_QWEN4_GDN_OPT:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_GDN_OPT2=1 without SC3_QWEN4_GDN_OPT=1" >&2
  exit 2
fi
if [ "${SC3_QWEN4_LEAN_CACHE:-0}" = "1" ] && { { [ "${SC3_QWEN4_GDN:-0}" = "1" ] && [ "${SC3_QWEN4_GDN_OPT:-0}" != "1" ]; } || { [ "${SC3_QWEN4_MOE:-0}" = "1" ] && [ "${SC3_QWEN4_MOE_POOL:-0}" != "1" ]; } || { [ "${SC3_QWEN4_QSA:-0}" = "1" ] && [ "${SC3_QWEN4_QSA_HVX:-0}" != "1" ]; } || [ "${SC3_P3_OPT:-0}" != "1" ]; }; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_LEAN_CACHE=1 without SC3_P3_OPT=1 and the optimized version of every enabled Qwen4 block (GDN_OPT, MOE_POOL, QSA_HVX)" >&2
  exit 2
fi
if [ "${SC3_QWEN4_LEAN_CACHE_NEG:-0}" = "1" ] && [ "${SC3_QWEN4_LEAN_CACHE:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_LEAN_CACHE_NEG=1 without SC3_QWEN4_LEAN_CACHE=1 (negative control only)" >&2
  exit 2
fi
if [ "${SC3_QWEN4_MIXED:-0}" = "1" ] && { [ "${SC3_QWEN4_MOE_TOKENLOOP:-0}" != "1" ] || [ "${SC3_QWEN4_GDN_TOKENLOOP:-0}" != "1" ] || [ "${SC3_QWEN4_QSA:-0}" != "1" ]; }; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_MIXED=1 without SC3_QWEN4_MOE_TOKENLOOP=1, SC3_QWEN4_GDN_TOKENLOOP=1 and SC3_QWEN4_QSA=1" >&2
  exit 2
fi
if [ "${SC3_QWEN4_HC:-0}" = "1" ] && { [ "${SC3_QWEN4_MIXED:-0}" != "1" ] || [ "${SC3_QWEN4_LEAN_CACHE:-0}" != "1" ]; }; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_HC=1 without SC3_QWEN4_MIXED=1 and SC3_QWEN4_LEAN_CACHE=1" >&2
  exit 2
fi
if [ "${SC3_QWEN4_CHAIN:-0}" = "1" ] && [ "${SC3_QWEN4_HC:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_CHAIN=1 without SC3_QWEN4_HC=1" >&2
  exit 2
fi
# Quasar uses the faster attention unless SC3_QWEN4_FA_OPT is set (0 = the old one). Default since 2026-12-23.
if [ "${SC3_QWEN4_QUASAR:-0}" = "1" ] && [ "${SC3_QWEN4_FA:-0}" = "1" ]; then : "${SC3_QWEN4_FA_OPT:=1}"; export SC3_QWEN4_FA_OPT; fi
# And the integer hyper-connections unless SC3_QWEN4_HC_OPT is set (0 = the float ones). Default since 2026-12-23.
if [ "${SC3_QWEN4_QUASAR:-0}" = "1" ] && [ "${SC3_QWEN4_HC:-0}" = "1" ]; then : "${SC3_QWEN4_HC_OPT:=1}"; export SC3_QWEN4_HC_OPT; fi
# And the mix in one hand-off with the integer hyper-connections unless SC3_QWEN4_HC_EARLY is set (0 = two hand-offs). Default since 2026-12-23.
if [ "${SC3_QWEN4_QUASAR:-0}" = "1" ] && [ "${SC3_QWEN4_HC_OPT:-0}" = "1" ]; then : "${SC3_QWEN4_HC_EARLY:=1}"; export SC3_QWEN4_HC_EARLY; fi
# And the GDN step with early state loads unless SC3_QWEN4_GDN_OPT2 is set (0 = the one before). Default since 2026-12-23.
if [ "${SC3_QWEN4_QUASAR:-0}" = "1" ] && [ "${SC3_QWEN4_GDN_OPT:-0}" = "1" ]; then : "${SC3_QWEN4_GDN_OPT2:=1}"; export SC3_QWEN4_GDN_OPT2; fi
# And the MoE block as one phase unless SC3_QWEN4_MOE_OPT is set (0 = the five phases before it). Default since 2026-12-23.
if [ "${SC3_QWEN4_QUASAR:-0}" = "1" ]; then : "${SC3_QWEN4_MOE_OPT:=1}"; export SC3_QWEN4_MOE_OPT; fi
# And the indexer with direct transfers unless SC3_QWEN4_QSA_OPT is set (0 = the one before). Default since 2026-12-23.
if [ "${SC3_QWEN4_QUASAR:-0}" = "1" ] && [ "${SC3_QWEN4_QSA_HVX:-0}" = "1" ]; then : "${SC3_QWEN4_QSA_OPT:=1}"; export SC3_QWEN4_QSA_OPT; fi
# And attention over the rows the indexer selects, as the model was made, unless SC3_QWEN4_QSA_ATTN is set (0 = all rows, wrong past 2,051 tokens). Default since 2026-12-23; DSP run passed 2026-12-24.
if [ "${SC3_QWEN4_QUASAR:-0}" = "1" ] && [ "${SC3_QWEN4_QSA_HVX:-0}" = "1" ] && [ "${SC3_QWEN4_FA_OPT:-0}" = "1" ]; then : "${SC3_QWEN4_QSA_ATTN:=1}"; export SC3_QWEN4_QSA_ATTN; fi
# And the GDN step and the attention with their loads queued early, where what they need is on (SC3_QWEN4_GDN_EARLY=0 leaves out all three). Default since 2026-12-23.
if [ "${SC3_QWEN4_QUASAR:-0}" = "1" ] && [ "${SC3_QWEN4_GDN_OPT2:-0}" = "1" ] && [ "${SC3_ALL_FORMATS:-0}" = "1" ] && [ "${SC3_MULTI_ARENA:-0}" = "1" ]; then
  : "${SC3_QWEN4_GDN_EARLY:=1}"; export SC3_QWEN4_GDN_EARLY
  if [ "$SC3_QWEN4_GDN_EARLY" = "1" ]; then : "${SC3_QWEN4_GDN_LATE_Z:=1}"; export SC3_QWEN4_GDN_LATE_Z; fi
  if [ "$SC3_QWEN4_GDN_EARLY" = "1" ] && [ "${SC3_QWEN4_FA_OPT:-0}" = "1" ]; then : "${SC3_QWEN4_FA_EARLY:=1}"; export SC3_QWEN4_FA_EARLY; fi
fi
# Default for Quasar since 2026-12-25 (sc3_fast above): prompts in batches, and the newer options for single tokens. SC3_x=0 leaves one out, together with what needs it.
sc3_also() { # SWITCH NEEDED...: on by default if every needed one is on
  local x=SC3_$1 n v; shift; for n in "$@"; do v=SC3_$n; [ "${!v:-0}" = "1" ] || return 0; done; eval ": \"\${$x:=1}\""; export "$x"; }
if [ "${sc3_fast:-0}" = "1" ]; then
  sc3_also TWO_TOK ALL_FORMATS QWEN4_GDN_OPT2 QWEN4_MOE_OPT; sc3_also PP_BATCH TWO_TOK QWEN4_LEAN_CACHE; sc3_also PP_INT PP_BATCH
  sc3_also QWEN4_QSA_BLOCKS QWEN4_QSA_OPT; sc3_also QWEN4_QSA_Q8 QWEN4_QSA_BLOCKS
  sc3_also QWEN4_FA_ROWS QWEN4_FA_EARLY; sc3_also QWEN4_MOE_LEAN QWEN4_MOE_OPT; sc3_also QWEN4_MOE_STREAM QWEN4_MOE_LEAN; sc3_also QWEN4_GDN_LAZY QWEN4_GDN_LATE_Z
  sc3_also QWEN4_AHEAD QWEN4_MOE_STREAM QWEN4_GDN_LAZY QWEN4_HC_EARLY; sc3_also QWEN4_FA_TILES QWEN4_FA_ROWS QWEN4_AHEAD QWEN4_QSA_Q8
fi
if [ "${SC3_M6_KV_Q8_KEQ:-0}" = "1" ] && [ "${SC3_QWEN4_QUASAR:-0}" = "1" ] && [ "${SC3_UNIVERSAL:-0}" != "1" ]; then # Quasar has its own cache code and never uses the factors
  echo "build_sc3_session: REFUSING SC3_M6_KV_Q8_KEQ=1 with SC3_QWEN4_QUASAR=1: its factors were measured on Qwen3-1.7B only" >&2
  exit 2
fi
if [ "${SC3_ALL_FORMATS:-0}" = "1" ] && [ "${SC3_QWEN4_QUASAR:-0}" != "1" ] && [ "${SC3_P3_W6:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_ALL_FORMATS=1 without SC3_P3_W6=1 (Qwen3) or SC3_QWEN4_QUASAR=1" >&2
  exit 2
fi
if [ "${SC3_QWEN4_PLE:-0}" = "1" ] && [ "${SC3_QWEN4_QUASAR:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_PLE=1 without SC3_QWEN4_QUASAR=1" >&2
  exit 2
fi
if [ "${SC3_QWEN4_QUASAR:-0}" = "1" ] && { [ "${SC3_QWEN4_HC:-0}" != "1" ] || [ "${SC3_QWEN4_MOE_POOL:-0}" != "1" ] || [ "${SC3_QWEN4_GDN_OPT:-0}" != "1" ]; }; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_QUASAR=1 without SC3_QWEN4_HC=1, SC3_QWEN4_MOE_POOL=1 and SC3_QWEN4_GDN_OPT=1" >&2
  exit 2
fi
if [ "${SC3_QWEN4_MOE_POOL:-0}" = "1" ] && { [ "${SC3_QWEN4_MOE:-0}" != "1" ] || [ "${SC3_P3_W6:-0}" != "1" ] || [ "${SC3_P3_W5_8T:-0}" != "1" ]; }; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_MOE_POOL=1 without SC3_QWEN4_MOE=1, SC3_P3_W6=1 and SC3_P3_W5_8T=1 (needs the MoE block and the 8-thread pool)" >&2
  exit 2
fi
if [ "${SC3_QWEN4_QSA_HVX:-0}" = "1" ] && { [ "${SC3_QWEN4_QSA:-0}" != "1" ] || [ "${SC3_P3_W6:-0}" != "1" ]; }; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_QSA_HVX=1 without SC3_QWEN4_QSA=1 and SC3_P3_W6=1 (needs the scalar indexer ABI and the worker pool)" >&2
  exit 2
fi
if [ "${SC3_LIVE_SEQ32768:-0}" = "1" ] && { [ "${SC3_LIVE_SEQ1024:-0}" = "1" ] || [ "${SC3_LIVE_SEQ512:-0}" = "1" ]; }; then
  echo "build_sc3_session: REFUSING SC3_LIVE_SEQ32768=1 with SC3_LIVE_SEQ1024/SEQ512=1 (SEQ flavours are mutually exclusive)" >&2
  exit 2
fi
if [ "${SC3_M5_HMX_RESIDENT:-0}" = "1" ] && [ "${SC3_M5_HMX_BATCH:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_M5_HMX_RESIDENT=1 without SC3_M5_HMX_BATCH=1 (residency stacks on group batching)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_RMSNORM_POOL:-0}" = "1" ] && [ "${SC3_M5_PREFILL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_RMSNORM_POOL=1 without SC3_M5_PREFILL=1 (prefill s1/s6 RMSNorm only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_RMSNORM_POOL:-0}" = "1" ] && [ "${SC3_P3_POOL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_RMSNORM_POOL=1 without SC3_P3_POOL=1 (existing pool fan-out required)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_RMSNORM_POOL:-0}" = "1" ] && [ "${SC3_P3_W3:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_RMSNORM_POOL=1 without SC3_P3_W3=1" >&2
  exit 2
fi
if [ "${SC3_P3_PF_RMSNORM_POOL:-0}" = "1" ] && [ "${SC3_P3_PROF:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_RMSNORM_POOL=1 with SC3_P3_PROF=1 (legacy PROF stays off)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_RMSNORM_POOL_CHECK:-0}" = "1" ] && [ "${SC3_P3_PF_RMSNORM_POOL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_RMSNORM_POOL_CHECK=1 without SC3_P3_PF_RMSNORM_POOL=1 (D2 probe only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_RMSNORM_POOL_CHECK:-0}" = "1" ] && [ "${SC3_P3_PFPROF:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_RMSNORM_POOL_CHECK=1 without SC3_P3_PFPROF=1 (dev publish rides the 128B PFPROF publish)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_RMSNORM_POOL_FORCE_LOCKFAIL:-0}" = "1" ] && [ "${SC3_P3_PF_RMSNORM_POOL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_RMSNORM_POOL_FORCE_LOCKFAIL=1 without SC3_P3_PF_RMSNORM_POOL=1 (NC-1 dev only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_RMSNORM_POOL_FORCE_TIMEOUT:-0}" = "1" ] && [ "${SC3_P3_PF_RMSNORM_POOL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_RMSNORM_POOL_FORCE_TIMEOUT=1 without SC3_P3_PF_RMSNORM_POOL=1 (NC-2 dev only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_RMSNORM_POOL_FORCE_LOCKFAIL:-0}" = "1" ] && [ "${SC3_P3_PF_RMSNORM_POOL_FORCE_TIMEOUT:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING RMSNORM_POOL_FORCE_LOCKFAIL=1 with FORCE_TIMEOUT=1 (separate dev builds)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_RMSNORM_POOL_CHECK:-0}" = "1" ] && { [ "${SC3_P3_PF_RMSNORM_POOL_FORCE_LOCKFAIL:-0}" = "1" ] || [ "${SC3_P3_PF_RMSNORM_POOL_FORCE_TIMEOUT:-0}" = "1" ]; }; then
  echo "build_sc3_session: REFUSING RMSNORM_POOL_CHECK=1 with FORCE injection (separate dev builds)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_CONV_HVX:-0}" = "1" ] && [ "${SC3_M5_PREFILL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_CONV_HVX=1 without SC3_M5_PREFILL=1 (prefill-only fused widen)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_CONV_HVX:-0}" = "1" ] && [ "${SC3_P3_POOL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_CONV_HVX=1 without SC3_P3_POOL=1 (worker pool required)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_CONV_HVX:-0}" = "1" ] && [ "${SC3_P3_W3:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_CONV_HVX=1 without SC3_P3_W3=1" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_CONV_HVX:-0}" = "1" ] && [ "${SC3_P3_W4:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_CONV_HVX=1 without SC3_P3_W4=1" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_CONV_HVX:-0}" = "1" ] && [ "${SC3_P3_PF_SWIGLU_HVX:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_CONV_HVX=1 without SC3_P3_PF_SWIGLU_HVX=1 (widen64 idiom)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_CONV_HVX:-0}" = "1" ] && [ -z "${SC3_P3_W5_8T+x}" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_CONV_HVX=1 without declared SC3_P3_W5_8T shape (must be explicitly 0 or 1)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_CONV_HVX:-0}" = "1" ] && [ "${SC3_P3_PROF:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_CONV_HVX=1 with SC3_P3_PROF=1 (legacy PROF stays off)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_CONV_CHECK:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_CONV_HVX:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_CONV_CHECK=1 without SC3_P3_PF_STAGE3_CONV_HVX=1 (SS5 bit proof only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_CONV_CHECK:-0}" = "1" ] && [ "${SC3_P3_PFPROF:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_CONV_CHECK=1 without SC3_P3_PFPROF=1 (dev publish rides the 128B PFPROF publish)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_CONV_CHECK:-0}" = "1" ] && { [ "${SC3_P3_PF_SWIGLU_CHECK:-0}" = "1" ] || [ "${SC3_P3_PF_RMSNORM_POOL_CHECK:-0}" = "1" ]; }; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_CONV_CHECK=1 with other CHECK facets (CHECK-exclusive dev builds)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_CONV_CHECK:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_CONV_FORCE_LOCKFAIL:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_CONV_CHECK=1 with FORCE_LOCKFAIL=1 (separate dev builds)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_CONV_FORCE_LOCKFAIL:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_CONV_HVX:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_CONV_FORCE_LOCKFAIL=1 without SC3_P3_PF_STAGE3_CONV_HVX=1 (NC-S33 dev only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_CONV_FORCE_LOCKFAIL:-0}" = "1" ] && [ "${SC3_P3_PFPROF:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_CONV_FORCE_LOCKFAIL=1 without SC3_P3_PFPROF=1 (NC-S33 dev only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_MBATCH:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_CONV_HVX:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_MBATCH=1 without SC3_P3_PF_STAGE3_CONV_HVX=1 (Phase-2 bundles Phase-1B widen)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_MBATCH:-0}" = "1" ] && [ "${SC3_M5_PREFILL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_MBATCH=1 without SC3_M5_PREFILL=1 (prefill-only M-batch)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_MBATCH:-0}" = "1" ] && [ "${SC3_P3_POOL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_MBATCH=1 without SC3_P3_POOL=1 (worker pool required)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_MBATCH:-0}" = "1" ] && [ "${SC3_P3_W3:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_MBATCH=1 without SC3_P3_W3=1" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_MBATCH:-0}" = "1" ] && [ "${SC3_P3_W4:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_MBATCH=1 without SC3_P3_W4=1" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_MBATCH:-0}" = "1" ] && [ "${SC3_P3_PF_SWIGLU_HVX:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_MBATCH=1 without SC3_P3_PF_SWIGLU_HVX=1 (widen64 idiom)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_MBATCH:-0}" = "1" ] && [ -z "${SC3_P3_W5_8T+x}" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_MBATCH=1 without declared SC3_P3_W5_8T shape (must be explicitly 0 or 1)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_MBATCH:-0}" = "1" ] && [ "${SC3_P3_PROF:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_MBATCH=1 with SC3_P3_PROF=1 (legacy PROF stays off)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_MBATCH:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_CONV_CHECK:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_MBATCH=1 with SC3_P3_PF_STAGE3_CONV_CHECK=1 (separate dev builds)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_MBATCH_FORCE_LOCKFAIL:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_MBATCH:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_MBATCH_FORCE_LOCKFAIL=1 without SC3_P3_PF_STAGE3_MBATCH=1 (NC-MB1 dev only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_MBATCH_FORCE_LOCKFAIL:-0}" = "1" ] && [ "${SC3_P3_PFPROF:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_MBATCH_FORCE_LOCKFAIL=1 without SC3_P3_PFPROF=1 (NC-MB1 dev only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_MBATCH_FORCE_TIMEOUT:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_MBATCH:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_MBATCH_FORCE_TIMEOUT=1 without SC3_P3_PF_STAGE3_MBATCH=1 (NC-MB2 dev only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_MBATCH_FORCE_TIMEOUT:-0}" = "1" ] && [ "${SC3_P3_PFPROF:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_MBATCH_FORCE_TIMEOUT=1 without SC3_P3_PFPROF=1 (NC-MB2 dev only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_MBATCH_FORCE_LOCKFAIL:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_MBATCH_FORCE_TIMEOUT:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING MBATCH FORCE_LOCKFAIL+FORCE_TIMEOUT together (separate dev builds)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABATCH:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_MBATCH:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABATCH=1 without SC3_P3_PF_STAGE3_MBATCH=1 (Phase-3 bundles Phase-2 append-all ordering)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABATCH:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_CONV_HVX:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABATCH=1 without SC3_P3_PF_STAGE3_CONV_HVX=1 (Phase-3 bundles Phase-1B widen)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABATCH:-0}" = "1" ] && [ "${SC3_M5_PREFILL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABATCH=1 without SC3_M5_PREFILL=1 (prefill-only batched attention)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABATCH:-0}" = "1" ] && [ "${SC3_P3_POOL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABATCH=1 without SC3_P3_POOL=1 (worker pool required)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABATCH:-0}" = "1" ] && [ "${SC3_P3_W3:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABATCH=1 without SC3_P3_W3=1" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABATCH:-0}" = "1" ] && [ "${SC3_P3_W4:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABATCH=1 without SC3_P3_W4=1" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABATCH:-0}" = "1" ] && [ "${SC3_P3_PF_SWIGLU_HVX:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABATCH=1 without SC3_P3_PF_SWIGLU_HVX=1 (widen64 idiom)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABATCH:-0}" = "1" ] && [ -z "${SC3_P3_W5_8T+x}" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABATCH=1 without declared SC3_P3_W5_8T shape (must be explicitly 0 or 1)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABATCH:-0}" = "1" ] && [ "${SC3_P3_PROF:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABATCH=1 with SC3_P3_PROF=1 (legacy PROF stays off)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABATCH:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_CONV_CHECK:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABATCH=1 with SC3_P3_PF_STAGE3_CONV_CHECK=1 (separate dev builds)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABATCH_FORCE_LOCKFAIL:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_ABATCH:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABATCH_FORCE_LOCKFAIL=1 without SC3_P3_PF_STAGE3_ABATCH=1 (NC-AB1 dev only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABATCH_FORCE_LOCKFAIL:-0}" = "1" ] && [ "${SC3_P3_PFPROF:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABATCH_FORCE_LOCKFAIL=1 without SC3_P3_PFPROF=1 (NC-AB1 dev only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABATCH_FORCE_TIMEOUT:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_ABATCH:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABATCH_FORCE_TIMEOUT=1 without SC3_P3_PF_STAGE3_ABATCH=1 (NC-AB2 dev only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABATCH_FORCE_TIMEOUT:-0}" = "1" ] && [ "${SC3_P3_PFPROF:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABATCH_FORCE_TIMEOUT=1 without SC3_P3_PFPROF=1 (NC-AB2 dev only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABATCH_FORCE_LOCKFAIL:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_ABATCH_FORCE_TIMEOUT:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING ABATCH FORCE_LOCKFAIL+FORCE_TIMEOUT together (separate dev builds)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_ABATCH:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABPACK=1 without SC3_P3_PF_STAGE3_ABATCH=1 (epilogue pack lives inside the kind-15 task)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_MBATCH:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABPACK=1 without SC3_P3_PF_STAGE3_MBATCH=1 (Phase-3 bundles Phase-2 append-all ordering)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_CONV_HVX:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABPACK=1 without SC3_P3_PF_STAGE3_CONV_HVX=1 (Phase-3 bundles Phase-1B widen)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK:-0}" = "1" ] && [ "${SC3_M5_PREFILL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABPACK=1 without SC3_M5_PREFILL=1 (prefill-only batched attention)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK:-0}" = "1" ] && [ "${SC3_P3_POOL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABPACK=1 without SC3_P3_POOL=1 (worker pool required)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK:-0}" = "1" ] && [ "${SC3_P3_W3:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABPACK=1 without SC3_P3_W3=1" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK:-0}" = "1" ] && [ "${SC3_P3_W4:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABPACK=1 without SC3_P3_W4=1" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK:-0}" = "1" ] && [ "${SC3_P3_PF_SWIGLU_HVX:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABPACK=1 without SC3_P3_PF_SWIGLU_HVX=1 (widen64 idiom)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK:-0}" = "1" ] && [ -z "${SC3_P3_W5_8T+x}" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABPACK=1 without declared SC3_P3_W5_8T shape (must be explicitly 0 or 1)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK:-0}" = "1" ] && [ "${SC3_P3_PROF:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABPACK=1 with SC3_P3_PROF=1 (legacy PROF stays off)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_CONV_CHECK:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABPACK=1 with SC3_P3_PF_STAGE3_CONV_CHECK=1 (separate dev builds)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_AB_CHECK:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABPACK=1 with SC3_P3_PF_STAGE3_AB_CHECK=1 (separate dev builds)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK_FORCE_LOCKFAIL:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_ABPACK:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABPACK_FORCE_LOCKFAIL=1 without SC3_P3_PF_STAGE3_ABPACK=1 (NC-PK1 dev only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK_FORCE_LOCKFAIL:-0}" = "1" ] && [ "${SC3_P3_PFPROF:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABPACK_FORCE_LOCKFAIL=1 without SC3_P3_PFPROF=1 (NC-PK1 dev only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK_FORCE_TIMEOUT:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_ABPACK:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABPACK_FORCE_TIMEOUT=1 without SC3_P3_PF_STAGE3_ABPACK=1 (NC-PK2 dev only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK_FORCE_TIMEOUT:-0}" = "1" ] && [ "${SC3_P3_PFPROF:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_ABPACK_FORCE_TIMEOUT=1 without SC3_P3_PFPROF=1 (NC-PK2 dev only)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK_FORCE_LOCKFAIL:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_ABPACK_FORCE_TIMEOUT:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING ABPACK FORCE_LOCKFAIL+FORCE_TIMEOUT together (separate dev builds)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_AB_CHECK:-0}" = "1" ] && [ "${SC3_P3_POOL:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_AB_CHECK=1 without SC3_P3_POOL=1 (prefill window invariants)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_AB_CHECK:-0}" = "1" ] && [ "${SC3_P3_PF_SWIGLU_CHECK:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_AB_CHECK=1 with SC3_P3_PF_SWIGLU_CHECK=1 (separate publish vehicles)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_AB_CHECK:-0}" = "1" ] && [ "${SC3_P3_PF_RMSNORM_POOL_CHECK:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_AB_CHECK=1 with SC3_P3_PF_RMSNORM_POOL_CHECK=1 (separate publish vehicles)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_AB_CHECK:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_CONV_CHECK:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_AB_CHECK=1 with SC3_P3_PF_STAGE3_CONV_CHECK=1 (separate publish vehicles)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_AB_CHECK:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_ABATCH:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_AB_CHECK=1 with SC3_P3_PF_STAGE3_ABATCH=1 (separate dev builds)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_AB_CHECK:-0}" = "1" ] && [ "${SC3_P3_PF_STAGE3_MBATCH:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_AB_CHECK=1 with SC3_P3_PF_STAGE3_MBATCH=1 (separate dev builds)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_AB_CHECK:-0}" = "1" ] && [ "${SC3_P3_PFPROF:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_AB_CHECK=1 without SC3_P3_PFPROF=1 (publish vehicle)" >&2
  exit 2
fi
if [ "${SC3_P3_PF_STAGE3_AB_CHECK:-0}" = "1" ] && [ "${SC3_P3_PROF:-0}" = "1" ]; then
  echo "build_sc3_session: REFUSING SC3_P3_PF_STAGE3_AB_CHECK=1 with SC3_P3_PROF=1" >&2
  exit 2
fi
mkdir "$BUILD_DIR"
mkdir "$BUILD_DIR/tmp"
export TMPDIR="$BUILD_DIR/tmp"

EXTRA_CMAKE_FLAGS=""
EXTRA_CC_FLAGS=""
if [ "${SC3_ACTB_M3:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="-DSC3_ACTB_B=1"
  EXTRA_CC_FLAGS="-DSC3_ACTB_B=1"
fi
if [ "${SC3_P3_OPT:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_OPT=1"
fi
if [ "${SC3_P3_POOL:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_POOL=1"
fi
if [ "${SC3_P3_W2:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_W2=1"
fi
if [ "${SC3_P3_W2_ATTN:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_W2_ATTN=1"
fi
if [ "${SC3_P3_PROF:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PROF=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_P3_PROF=1"
fi
if [ "${SC3_P3_PFPROF:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PFPROF=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_P3_PFPROF=1"
fi
if [ "${SC3_P3_PF_SWIGLU_HVX:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_SWIGLU_HVX=1"
fi
if [ "${SC3_P3_PF_SWIGLU_CHECK:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_SWIGLU_CHECK=1"
fi
if [ "${SC3_P3_PF_SWIGLU_POOL:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_SWIGLU_POOL=1"
fi
if [ "${SC3_P3_PF_SWIGLU_POOL_FORCE_LOCKFAIL:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_SWIGLU_POOL_FORCE_LOCKFAIL=1"
fi
if [ "${SC3_P3_PF_SWIGLU_POOL_FORCE_TIMEOUT:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_SWIGLU_POOL_FORCE_TIMEOUT=1"
fi
if [ "${SC3_P3_PF_SWIGLU_POOL_WAKE:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_SWIGLU_POOL_WAKE=1"
fi
if [ "${SC3_P3_PF_SWIGLU_POOL_TWOGEN_BUILD:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_SWIGLU_POOL_TWOGEN_BUILD=1"
fi
if [ "${SC3_P3_W3:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_W3=1"
fi
if [ "${SC3_P3_W4:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_W4=1"
fi
if [ "${SC3_P3_W4_DEPTH4:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_W4_DEPTH4=1"
fi
if [ "${SC3_P3_W5_8T:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_W5_8T=1"
fi
if [ "${SC3_P3_W6:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_W6=1"
fi
if [ "${SC3_P3_LIVE:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_LIVE=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_P3_LIVE=1"
fi
if [ "${SC3_LIVE_SEQ512:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_LIVE_SEQ512=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_LIVE_SEQ512=1"
fi
if [ "${SC3_LIVE_SEQ1024:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_LIVE_SEQ1024=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_LIVE_SEQ1024=1"
fi
if [ "${SC3_LIVE_SEQ32768:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_LIVE_SEQ32768=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_LIVE_SEQ32768=1"
fi
if [ "${SC3_M6_ATTN:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_M6_ATTN=1"
fi
if [ "${SC3_M6_KV_Q8:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_M6_KV_Q8=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_M6_KV_Q8=1"
fi
if [ "${SC3_QWEN4_FA_OPT:-0}" = "1" ]; then
  [ "${SC3_QWEN4_FA:-0}" = "1" ] || { echo "build_sc3_session: REFUSING SC3_QWEN4_FA_OPT=1 without SC3_QWEN4_FA=1" >&2; exit 2; }
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_FA_OPT=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_QWEN4_FA_OPT=1"
fi
if [ "${SC3_QWEN4_MOE_OPT:-0}" = "1" ]; then
  [ "${SC3_QWEN4_QUASAR:-0}" = "1" ] || { echo "build_sc3_session: REFUSING SC3_QWEN4_MOE_OPT=1 without SC3_QWEN4_QUASAR=1" >&2; exit 2; }
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_MOE_OPT=1"
  if [ "${SC3_QWEN4_MOE_LEAN:-0}" = "1" ]; then EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_MOE_LEAN=1"; fi
fi
if [ "${SC3_MOE_ANY:-0}" = "1" ]; then
  [ "${SC3_QWEN4_QUASAR:-0}" = "1" ] && [ "${SC3_QWEN4_MOE_POOL:-0}" = "1" ] || { echo "build_sc3_session: REFUSING SC3_MOE_ANY=1 without SC3_QWEN4_QUASAR=1 and SC3_QWEN4_MOE_POOL=1" >&2; exit 2; }
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_MOE_ANY=1"
fi
if [ "${SC3_QWEN4_HC_OPT:-0}" = "1" ]; then
  [ "${SC3_QWEN4_HC:-0}" = "1" ] || { echo "build_sc3_session: REFUSING SC3_QWEN4_HC_OPT=1 without SC3_QWEN4_HC=1" >&2; exit 2; }
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_HC_OPT=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_QWEN4_HC_OPT=1"
fi
if [ "${SC3_QK_PROF:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QK_PROF=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_QK_PROF=1"
fi
# every function on a 128-byte line: whether a hardware loop ends in a bad place then no longer changes with every edit elsewhere (sim-test/loops.py)
SC3_ALIGN128="${SC3_ALIGN128:-1}"
if [ "$SC3_ALIGN128" = 1 ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_ALIGN128=1"
fi
if [ "${SC3_UNIVERSAL:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_UNIVERSAL=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_UNIVERSAL=1"
fi
if [ "${SC3_ALL_FORMATS:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_ALL_FORMATS=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_ALL_FORMATS=1"
fi
if [ "${SC3_QWEN4_GDN_EARLY:-0}" = "1" ] && { [ "${SC3_QWEN4_GDN_OPT2:-0}" != "1" ] || [ "${SC3_ALL_FORMATS:-0}" != "1" ] || [ "${SC3_MULTI_ARENA:-0}" != "1" ]; }; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_GDN_EARLY=1 without SC3_QWEN4_GDN_OPT2=1, SC3_ALL_FORMATS=1 and SC3_MULTI_ARENA=1" >&2
  exit 2
fi
if { [ "${SC3_QWEN4_GDN_LATE_Z:-0}" = "1" ] || [ "${SC3_QWEN4_FA_EARLY:-0}" = "1" ]; } && [ "${SC3_QWEN4_GDN_EARLY:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_GDN_LATE_Z=1 or SC3_QWEN4_FA_EARLY=1 without SC3_QWEN4_GDN_EARLY=1" >&2
  exit 2
fi
if [ "${SC3_QWEN4_AHEAD:-0}" = "1" ] && { [ "${SC3_QWEN4_MOE_STREAM:-0}" != "1" ] || [ "${SC3_QWEN4_GDN_LAZY:-0}" != "1" ] || [ "${SC3_QWEN4_HC_EARLY:-0}" != "1" ]; }; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_AHEAD=1 without SC3_QWEN4_MOE_STREAM=1, SC3_QWEN4_GDN_LAZY=1 and SC3_QWEN4_HC_EARLY=1" >&2
  exit 2
fi
if [ "${SC3_QWEN4_FA_TILES:-0}" = "1" ] && { [ "${SC3_QWEN4_FA_ROWS:-0}" != "1" ] || [ "${SC3_QWEN4_AHEAD:-0}" != "1" ] || [ "${SC3_QWEN4_QSA_Q8:-0}" != "1" ]; }; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_FA_TILES=1 without SC3_QWEN4_FA_ROWS=1, SC3_QWEN4_AHEAD=1 and SC3_QWEN4_QSA_Q8=1" >&2
  exit 2
fi
if [ "${SC3_QWEN4_MOE_STREAM:-0}" = "1" ] && [ "${SC3_QWEN4_MOE_LEAN:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_MOE_STREAM=1 without SC3_QWEN4_MOE_LEAN=1" >&2
  exit 2
fi
if [ "${SC3_QWEN4_GDN_LAZY:-0}" = "1" ] && [ "${SC3_QWEN4_GDN_LATE_Z:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_GDN_LAZY=1 without SC3_QWEN4_GDN_LATE_Z=1" >&2
  exit 2
fi
if [ "${SC3_QWEN4_FA_ROWS:-0}" = "1" ] && [ "${SC3_QWEN4_FA_EARLY:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_FA_ROWS=1 without SC3_QWEN4_FA_EARLY=1" >&2
  exit 2
fi
if [ "${SC3_QWEN4_FA_EARLY:-0}" = "1" ] && [ "${SC3_QWEN4_FA_OPT:-0}" != "1" ]; then
  echo "build_sc3_session: REFUSING SC3_QWEN4_FA_EARLY=1 without SC3_QWEN4_FA_OPT=1" >&2
  exit 2
fi
if [ "${SC3_QWEN4_HC_EARLY:-0}" = "1" ]; then
  if [ "${SC3_QWEN4_HC_OPT:-0}" != "1" ] || [ "${SC3_QWEN4_QUASAR:-0}" != "1" ]; then
    echo "build_sc3_session: REFUSING SC3_QWEN4_HC_EARLY=1 without SC3_QWEN4_HC_OPT=1 and SC3_QWEN4_QUASAR=1" >&2
    exit 2
  fi
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_HC_EARLY=1"
fi
if [ "${SC3_TWO_TOK:-0}" = "1" ]; then
  [ "${SC3_ALL_FORMATS:-0}" = "1" ] && [ "${SC3_QWEN4_GDN_OPT2:-0}" = "1" ] && [ "${SC3_QWEN4_MOE_OPT:-0}" = "1" ] || { echo "build_sc3_session: REFUSING SC3_TWO_TOK=1 without SC3_ALL_FORMATS=1, SC3_QWEN4_GDN_OPT2=1 and SC3_QWEN4_MOE_OPT=1" >&2; exit 2; }
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_TWO_TOK=1"; EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_TWO_TOK=1"
fi
if [ "${SC3_PP_BATCH:-0}" = "1" ]; then
  [ "${SC3_TWO_TOK:-0}" = "1" ] && [ "${SC3_QWEN4_LEAN_CACHE:-0}" = "1" ] || { echo "build_sc3_session: REFUSING SC3_PP_BATCH=1 without SC3_TWO_TOK=1 and SC3_QWEN4_LEAN_CACHE=1"; exit 2; }
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_PP_BATCH=1"; EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_PP_BATCH=1"
  [ "${SC3_PP_INT:-0}" = "1" ] && EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_PP_INT=1" # integer products in the batch steps
  # models as a list of steps (sc3_steps.h): by default in the shared library, which so runs every model. SC3_STEPS=0: without
  if [ "${SC3_UNIVERSAL:-0}" = "1" ] && [ "${sc3_fast:-0}" = "1" ] && [ "${SC3_QWEN4_AHEAD:-0}" = "1" ]; then : "${SC3_STEPS:=1}"; fi
  # The test programs built here must know it, too: it moves fields of the header
  if [ "${SC3_STEPS:-0}" = "1" ]; then EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_STEPS=1"; EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_STEPS=1 -Wno-misleading-indentation"; fi
  # experts that are read from the model file when they are needed (sc3_swap.h): on for v81 and v79, where they passed on an X2 and an 8 Elite (2026-12-29). Not measured on other chips. SC3_SWAP=0: without
  if [ "${SC3_STEPS:-0}" = "1" ] && [ "${sc3_fast:-0}" = "1" ] && { [ "$SC3_DSP" = v81 ] || [ "$SC3_DSP" = v79 ]; }; then : "${SC3_SWAP:=1}"; fi
  [ "${SC3_SWAP:-0}" = "1" ] && EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_SWAP=1"
  # several streams, DeltaProduct, experts in fewer numbers (sc3_steps.h, SC3_STEPS_MULTI): on for v81, where NemoChonk ran and QUASAR kept its bytes and its speed on an X2 (2026-12-29). Not run on other chips. SC3_STEPS_MULTI=0: without
  if [ "${SC3_STEPS:-0}" = "1" ] && [ "${sc3_fast:-0}" = "1" ] && [ "$SC3_DSP" = v81 ]; then : "${SC3_STEPS_MULTI:=1}"; fi
  [ "${SC3_STEPS_MULTI:-0}" = "1" ] && EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_STEPS_MULTI=1"
  # one token of such a model: the first weights of the next step are loaded during the norms before it (sc3_steps_ahead.h): on for v81, 0.16 ms of 39 a token less on an X2 with NemoChonk, the same scores (2026-12-29). Not run on other chips. SC3_STEPS_AHEAD=0: without
  if [ "${SC3_STEPS:-0}" = "1" ] && [ "${sc3_fast:-0}" = "1" ] && [ "$SC3_DSP" = v81 ]; then : "${SC3_STEPS_AHEAD:=1}"; fi
  [ "${SC3_STEPS_AHEAD:-0}" = "1" ] && EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_STEPS_AHEAD=1"
  [ "${SC3_PP_INT_GDN:-1}" = "0" ] && EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_PP_INT_GDN=0" # GDN's input matrix in half precision
  [ "${SC3_PP_PROF:-0}" = "1" ] && EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_PP_PROF=1" # times of the expert step's parts
fi
if [ "${SC3_M6_KV_Q8_KEQ:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_M6_KV_Q8_KEQ=1"
fi
if [ "${SC3_M5_PREFILL:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_M5_PREFILL=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_M5_PREFILL=1"
fi
if [ "${SC3_M5_HMX_BATCH:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_M5_HMX_BATCH=1"
fi
if [ "${SC3_M5_HMX_RESIDENT:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_M5_HMX_RESIDENT=1"
fi
if [ "${SC3_HMX_LIFE_PROBE:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_HMX_LIFE_PROBE=1"
fi
if [ "${SC3_P3_PF_RMSNORM_POOL:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_RMSNORM_POOL=1"
fi
if [ "${SC3_P3_PF_RMSNORM_POOL_CHECK:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_RMSNORM_POOL_CHECK=1"
fi
if [ "${SC3_P3_PF_RMSNORM_POOL_FORCE_LOCKFAIL:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_RMSNORM_POOL_FORCE_LOCKFAIL=1"
fi
if [ "${SC3_P3_PF_RMSNORM_POOL_FORCE_TIMEOUT:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_RMSNORM_POOL_FORCE_TIMEOUT=1"
fi
if [ "${SC3_P3_PF_STAGE3_CONV_HVX:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_STAGE3_CONV_HVX=1"
fi
if [ "${SC3_P3_PF_STAGE3_CONV_CHECK:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_STAGE3_CONV_CHECK=1"
fi
if [ "${SC3_P3_PF_STAGE3_CONV_FORCE_LOCKFAIL:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_STAGE3_CONV_FORCE_LOCKFAIL=1"
fi
if [ "${SC3_P3_PF_STAGE3_MBATCH:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_STAGE3_MBATCH=1"
fi
if [ "${SC3_P3_PF_STAGE3_MBATCH_FORCE_LOCKFAIL:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_STAGE3_MBATCH_FORCE_LOCKFAIL=1"
fi
if [ "${SC3_P3_PF_STAGE3_MBATCH_FORCE_TIMEOUT:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_STAGE3_MBATCH_FORCE_TIMEOUT=1"
fi
if [ "${SC3_P3_PF_STAGE3_ABATCH:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_STAGE3_ABATCH=1"
fi
if [ "${SC3_P3_PF_STAGE3_ABATCH_FORCE_LOCKFAIL:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_STAGE3_ABATCH_FORCE_LOCKFAIL=1"
fi
if [ "${SC3_P3_PF_STAGE3_ABATCH_FORCE_TIMEOUT:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_STAGE3_ABATCH_FORCE_TIMEOUT=1"
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_STAGE3_ABPACK=1"
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK_FORCE_LOCKFAIL:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_STAGE3_ABPACK_FORCE_LOCKFAIL=1"
fi
if [ "${SC3_P3_PF_STAGE3_ABPACK_FORCE_TIMEOUT:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_STAGE3_ABPACK_FORCE_TIMEOUT=1"
fi
if [ "${SC3_P3_PF_STAGE3_AB_CHECK:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_P3_PF_STAGE3_AB_CHECK=1"
fi
if [ "${SC3_MULTI_ARENA:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_MULTI_ARENA=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_MULTI_ARENA=1"
fi
if [ "${SC3_MULTI_PD_EXTVA:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_MULTI_PD_EXTVA=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_MULTI_PD_EXTVA=1"
fi
if [ "${SC3_QWEN4_MOE:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_MOE=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_QWEN4_MOE=1"
fi
if [ "${SC3_QWEN4_MOE_TOKENLOOP:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_MOE_TOKENLOOP=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_QWEN4_MOE_TOKENLOOP=1"
fi
if [ "${SC3_QWEN4_GDN:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_GDN=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_QWEN4_GDN=1"
fi
if [ "${SC3_QWEN4_GDN_TOKENLOOP:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_GDN_TOKENLOOP=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_QWEN4_GDN_TOKENLOOP=1"
fi
if [ "${SC3_QWEN4_FA:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_FA=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_QWEN4_FA=1"
fi
if [ "${SC3_QWEN4_QSA:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_QSA=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_QWEN4_QSA=1"
fi
for f in SC3_QWEN4_HC SC3_QWEN4_CHAIN SC3_QWEN4_QUASAR SC3_QWEN4_PLE; do
  if [ "${!f:-0}" = "1" ]; then EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -D$f=1"; fi
done
for f in SC3_QWEN4_MIXED SC3_QWEN4_LEAN_CACHE SC3_QWEN4_LEAN_CACHE_NEG SC3_QWEN4_HC SC3_QWEN4_CHAIN SC3_QWEN4_QUASAR SC3_QWEN4_PLE; do
  if [ "${!f:-0}" = "1" ]; then EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -D$f=1"; fi
done
if [ "${SC3_QWEN4_GDN_OPT:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_GDN_OPT=1"
  if [ "${SC3_QWEN4_GDN_OPT2:-0}" = "1" ]; then EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_GDN_OPT2=1"; fi
  if [ "${SC3_QWEN4_GDN_EARLY:-0}" = "1" ]; then EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_GDN_EARLY=1"; fi
  for f in SC3_QWEN4_GDN_LATE_Z SC3_QWEN4_FA_EARLY SC3_QWEN4_FA_ROWS SC3_QWEN4_GDN_LAZY SC3_QWEN4_MOE_STREAM SC3_QWEN4_AHEAD SC3_QWEN4_FA_TILES SC3_PP_SMALL SC3_DFLASH2 SC3_TWO_STAGE SC3_S_LEAN SC3_DF2_OWN SC3_QK_SCALAR SC3_IQ3_SCALAR SC3_PP_BYTES_FAST SC3_CALM_WAITS SC3_QK_ACT_FAST SC3_QK_SWITCH SC3_PP_FIVE; do if [ "${!f:-0}" = "1" ]; then EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -D$f=1"; fi; done
fi
if [ "${SC3_QWEN4_MOE_POOL:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_MOE_POOL=1"
fi
if [ "${SC3_QWEN4_QSA_HVX:-0}" = "1" ]; then
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_QSA_HVX=1"
fi
if [ "${SC3_QWEN4_QSA_OPT:-0}" = "1" ]; then
  [ "${SC3_QWEN4_QSA_HVX:-0}" = "1" ] || { echo "build_sc3_session: REFUSING SC3_QWEN4_QSA_OPT=1 without SC3_QWEN4_QSA_HVX=1" >&2; exit 2; }
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_QSA_OPT=1"
fi
# Pooled keys of the indexer in blocks, for long contexts. Off unless asked for.
if [ "${SC3_QWEN4_QSA_BLOCKS:-0}" = "1" ]; then
  [ "${SC3_QWEN4_QSA_OPT:-0}" = "1" ] || { echo "build_sc3_session: REFUSING SC3_QWEN4_QSA_BLOCKS=1 without SC3_QWEN4_QSA_OPT=1" >&2; exit 2; }
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_QSA_BLOCKS=1"
fi
# The indexer scores with 8-bit keys first. Off unless asked for.
if [ "${SC3_QWEN4_QSA_Q8:-0}" = "1" ]; then
  [ "${SC3_QWEN4_QSA_BLOCKS:-0}" = "1" ] || { echo "build_sc3_session: REFUSING SC3_QWEN4_QSA_Q8=1 without SC3_QWEN4_QSA_BLOCKS=1" >&2; exit 2; }
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_QSA_Q8=1"
fi
# Attention reads only the rows the indexer selects. Off unless asked for.
if [ "${SC3_QWEN4_QSA_ATTN:-0}" = "1" ]; then
  [ "${SC3_QWEN4_QSA_HVX:-0}" = "1" ] && [ "${SC3_QWEN4_FA_OPT:-0}" = "1" ] || { echo "build_sc3_session: REFUSING SC3_QWEN4_QSA_ATTN=1 without SC3_QWEN4_QSA_HVX=1 and SC3_QWEN4_FA_OPT=1" >&2; exit 2; }
  EXTRA_CMAKE_FLAGS="$EXTRA_CMAKE_FLAGS -DSC3_QWEN4_QSA_ATTN=1"
  EXTRA_CC_FLAGS="$EXTRA_CC_FLAGS -DSC3_QWEN4_QSA_ATTN=1"
fi

if [ "${BUILD_REF_ONLY:-0}" = "1" ]; then
  echo "BUILD_REF_ONLY=1 host-verifier-only build (no DSP .so, no probe binary)"
  gcc -std=c11 -O2 -Wall -Wextra -Werror $EXTRA_CC_FLAGS "$PWD/sc3_session_ref.c" -o "$BUILD_DIR/sc3_session_ref" -lm
if [ "${SC3_QWEN4_GDN:-0}" = "1" ] && [ -f "$PWD/sc3_q3_1_dev_main.c" ]; then
  if [ -z "$REPACK_OBJ" ]; then
    gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc3_repack.c" -o "$BUILD_DIR/sc3_repack.o"
    gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc2_loader.c" -o "$BUILD_DIR/sc2_loader.o"
    REPACK_OBJ="$BUILD_DIR/sc3_repack.o $BUILD_DIR/sc2_loader.o"
  fi
  gcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_q3_1_dev_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_q3_1_dev_main"
fi
if [ "${SC3_QWEN4_GDN_TOKENLOOP:-0}" = "1" ] && [ -f "$PWD/sc3_q3_3_tl_main.c" ]; then
  if [ -z "$REPACK_OBJ" ]; then
    gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc3_repack.c" -o "$BUILD_DIR/sc3_repack.o"
    gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc2_loader.c" -o "$BUILD_DIR/sc2_loader.o"
    REPACK_OBJ="$BUILD_DIR/sc3_repack.o $BUILD_DIR/sc2_loader.o"
  fi
  gcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_q3_3_tl_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_q3_3_tl_main"
fi
if [ "${SC3_QWEN4_FA:-0}" = "1" ] && [ -f "$PWD/sc3_q4a_fa_main.c" ]; then
  if [ -z "$REPACK_OBJ" ]; then
    gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc3_repack.c" -o "$BUILD_DIR/sc3_repack.o"
    gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc2_loader.c" -o "$BUILD_DIR/sc2_loader.o"
    REPACK_OBJ="$BUILD_DIR/sc3_repack.o $BUILD_DIR/sc2_loader.o"
  fi
  gcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_q4a_fa_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -I"$Q4_GGML/include" -L"$Q4_GGML/lib" -Wl,-rpath,"$Q4_GGML/lib" -lggml-cpu -lggml-base \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_q4a_fa_main"
fi
if [ "${SC3_QWEN4_QSA:-0}" = "1" ] && [ -f "$PWD/sc3_q4b_qsa_main.c" ]; then
  if [ -z "$REPACK_OBJ" ]; then
    gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc3_repack.c" -o "$BUILD_DIR/sc3_repack.o"
    gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc2_loader.c" -o "$BUILD_DIR/sc2_loader.o"
    REPACK_OBJ="$BUILD_DIR/sc3_repack.o $BUILD_DIR/sc2_loader.o"
  fi
  gcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_q4b_qsa_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -I"$Q4_GGML/include" -L"$Q4_GGML/lib" -Wl,-rpath,"$Q4_GGML/lib" -lggml-cpu -lggml-base \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_q4b_qsa_main"
fi
  echo "=== sha256 artifacts ==="
  sha256sum "$BUILD_DIR/sc3_session_ref" "$CDSPRPC_DIR/libcdsprpc.so"
  echo "built-ref-only: $BUILD_DIR/sc3_session_ref"
  exit 0
fi

mkdir "$BUILD_DIR/dsp"

SHIM="$BUILD_DIR/hexagon-link-shim"
SHIM_BODY="#!/bin/sh
exec /usr/sbin/FEXInterpreter $HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04/Tools/bin/ld.eld \"\$@\""
printf '%s\n' "$SHIM_BODY" > "$SHIM"
chmod +x "$SHIM"
if [ -x /usr/sbin/FEXInterpreter ]; then LDFLAGS="--ld-path=$SHIM"; else LDFLAGS=""; fi
# Every compile step under FEX (fex-tool.sh says why a plain launcher is not enough); the linker already is (the shim). X86= goes back.
export X86=${X86-/usr/bin/FEX}
LAUNCH=()
if [ -n "$X86" ] && [ -x "$X86" ]; then
  for v in C_COMPILER CXX_COMPILER; do LAUNCH+=("-DCMAKE_${v}_LAUNCHER=$PWD/fex-tool.sh"); done
fi
cmake -S "$DSP_SRC" -B "$BUILD_DIR/dsp" ${LAUNCH[@]+"${LAUNCH[@]}"} \
  -DCMAKE_TOOLCHAIN_FILE="$DSP_SRC/cmake-toolchain.cmake" \
  -DCMAKE_BUILD_TYPE=Release \
  -DHEXAGON_SDK_ROOT="$HEXAGON_SDK_ROOT" \
  -DHEXAGON_TOOLS_ROOT="$HEXAGON_TOOLS_ROOT" \
  -DDSP_VERSION=$SC3_DSP -DSC3_HVX4=$([ "${SC3_HVX4:-0}" = 1 ] && echo ON || echo OFF) -DSC3_TWINS=$([ "${SC3_TWINS:-0}" = 1 ] && echo ON || echo OFF) \
  -DPREBUILT_LIB_DIR=toolv21_$SC3_DSP \
  $EXTRA_CMAKE_FLAGS \
  -DCMAKE_SHARED_LINKER_FLAGS="$LDFLAGS"
cmake --build "$BUILD_DIR/dsp" -j "$(nproc)"
# No library leaves here with a long hardware loop in a place where the DSP does not always end it correctly (docs/development.md). SC3_LOOP_CHECK=0: only for experiments that never run
if [ "${SC3_LOOP_CHECK:-1}" = 1 ]; then
  LOOPS_PY="$(cd "$PWD/../../.." && pwd)/sim-test/loops.py"; OBJDUMP=$(ls -d "$HEXAGON_SDK_ROOT"/tools/HEXAGON_Tools/*/Tools/bin/hexagon-llvm-objdump 2>/dev/null | tail -n 1)
  [ -f "$LOOPS_PY" ] && [ -n "$OBJDUMP" ] || { echo "build_sc3_session: REFUSING: the check of the hardware loops needs sim-test/loops.py and hexagon-llvm-objdump" >&2; exit 3; }
  X86=; [ -x /usr/bin/FEX ] && X86=/usr/bin/FEX; STRICT=; [ "$SC3_ALIGN128" = 1 ] && STRICT=--strict
  $X86 "$OBJDUMP" -d --no-show-raw-insn "$BUILD_DIR/dsp/libsc3session-$SC3_DSP.so" > "$BUILD_DIR/loops.dis" < /dev/null
  python3 -I "$LOOPS_PY" "$BUILD_DIR/loops.dis" $STRICT --some > "$BUILD_DIR/loops.txt" || { cat "$BUILD_DIR/loops.txt" >&2; echo "build_sc3_session: REFUSING this library: a hardware loop in a dangerous place (sim-test/loop-starts.py shows good ones)" >&2; exit 3; }
  tail -n 1 "$BUILD_DIR/loops.txt"; rm -f -- "$BUILD_DIR/loops.dis"
fi
if [ -e "$BUILD_DIR/libsc3session-$SC3_DSP.so" ]; then
  echo "build_sc3_session: REFUSING overwrite: $BUILD_DIR/libsc3session-$SC3_DSP.so" >&2
  exit 2
fi
cp --no-clobber "$BUILD_DIR/dsp/libsc3session-$SC3_DSP.so" "$BUILD_DIR/libsc3session-$SC3_DSP.so"
STUB_SRC="$BUILD_DIR/dsp/engine_iface_stub.c"
STUB_INC_DIR="$BUILD_DIR/dsp"

gcc -std=c11 -O2 -Wall -I"$STUB_INC_DIR" -I"$PWD" \
  -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
  -c "$STUB_SRC" -o "$BUILD_DIR/sc3session_iface_stub.o"
# The programs below do not depend on one another: compile them side by side, at most one per core
# available (nproc follows taskset), then wait for all. An early exit waits for those still running.
# (The objects they share are still built one by one, before the first program that needs them.)
HOSTCC=(); HOSTCC_WAITED=0; HOSTCC_RC=0; HOSTCC_JOBS=$(nproc)
hostcc_wait_one() { wait "${HOSTCC[HOSTCC_WAITED]}" || HOSTCC_RC=1; HOSTCC_WAITED=$((HOSTCC_WAITED + 1)); }
hostcc() {
  while [ $((${#HOSTCC[@]} - HOSTCC_WAITED)) -ge "$HOSTCC_JOBS" ]; do hostcc_wait_one; done
  gcc "$@" & HOSTCC+=($!)
}
trap wait EXIT
REPACK_OBJ=""
if [ "${SC3_MULTI_PD_EXTVA:-0}" = "1" ]; then
  gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc3_repack.c" -o "$BUILD_DIR/sc3_repack.o"
  gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc2_loader.c" -o "$BUILD_DIR/sc2_loader.o"
  REPACK_OBJ="$BUILD_DIR/sc3_repack.o $BUILD_DIR/sc2_loader.o"
fi
FMT_OBJ=""
if [ "${SC3_ALL_FORMATS:-0}" = "1" ]; then
  FMT_OBJ="$BUILD_DIR/sc3_fmt_host.o"
  bash "$PWD/build_fmt_host.sh" "$FMT_OBJ" $EXTRA_CC_FLAGS
fi
hostcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
  -I"$STUB_INC_DIR" -I"$PWD" \
  -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
  "$PWD/sc3_session_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ $FMT_OBJ \
  -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
  -o "$BUILD_DIR/sc3_session_main"
hostcc -std=c11 -O2 -Wall -Wextra -Werror $EXTRA_CC_FLAGS "$PWD/sc3_session_ref.c" -o "$BUILD_DIR/sc3_session_ref" -lm
if [ "${SC3_QWEN4_GDN:-0}" = "1" ] && [ -f "$PWD/sc3_q3_1_dev_main.c" ]; then
  if [ -z "$REPACK_OBJ" ]; then
    gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc3_repack.c" -o "$BUILD_DIR/sc3_repack.o"
    gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc2_loader.c" -o "$BUILD_DIR/sc2_loader.o"
    REPACK_OBJ="$BUILD_DIR/sc3_repack.o $BUILD_DIR/sc2_loader.o"
  fi
  hostcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_q3_1_dev_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_q3_1_dev_main"
fi
if [ "${SC3_QWEN4_GDN_TOKENLOOP:-0}" = "1" ] && [ -f "$PWD/sc3_q3_3_tl_main.c" ]; then
  if [ -z "$REPACK_OBJ" ]; then
    gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc3_repack.c" -o "$BUILD_DIR/sc3_repack.o"
    gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc2_loader.c" -o "$BUILD_DIR/sc2_loader.o"
    REPACK_OBJ="$BUILD_DIR/sc3_repack.o $BUILD_DIR/sc2_loader.o"
  fi
  hostcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_q3_3_tl_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_q3_3_tl_main"
fi
if [ "${SC3_QWEN4_FA:-0}" = "1" ] && [ -f "$PWD/sc3_q4a_fa_main.c" ]; then
  if [ -z "$REPACK_OBJ" ]; then
    gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc3_repack.c" -o "$BUILD_DIR/sc3_repack.o"
    gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc2_loader.c" -o "$BUILD_DIR/sc2_loader.o"
    REPACK_OBJ="$BUILD_DIR/sc3_repack.o $BUILD_DIR/sc2_loader.o"
  fi
  hostcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_q4a_fa_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -I"$Q4_GGML/include" -L"$Q4_GGML/lib" -Wl,-rpath,"$Q4_GGML/lib" -lggml-cpu -lggml-base \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_q4a_fa_main"
fi
if [ "${SC3_QWEN4_QSA:-0}" = "1" ] && [ -f "$PWD/sc3_q4b_qsa_main.c" ]; then
  if [ -z "$REPACK_OBJ" ]; then
    gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc3_repack.c" -o "$BUILD_DIR/sc3_repack.o"
    gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc2_loader.c" -o "$BUILD_DIR/sc2_loader.o"
    REPACK_OBJ="$BUILD_DIR/sc3_repack.o $BUILD_DIR/sc2_loader.o"
  fi
  hostcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_q4b_qsa_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -I"$Q4_GGML/include" -L"$Q4_GGML/lib" -Wl,-rpath,"$Q4_GGML/lib" -lggml-cpu -lggml-base \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_q4b_qsa_main"
fi
if [ "${SC3_QWEN4_MIXED:-0}" = "1" ] && [ -f "$PWD/sc3_q4mix_main.c" ]; then
  if [ -z "$REPACK_OBJ" ]; then
    gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc3_repack.c" -o "$BUILD_DIR/sc3_repack.o"
    gcc -std=c11 -O2 -Wall -I"$PWD" -c "$PWD/sc2_loader.c" -o "$BUILD_DIR/sc2_loader.o"
    REPACK_OBJ="$BUILD_DIR/sc3_repack.o $BUILD_DIR/sc2_loader.o"
  fi
  hostcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_q4mix_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -I"$Q4_GGML/include" -L"$Q4_GGML/lib" -Wl,-rpath,"$Q4_GGML/lib" -lggml-cpu -lggml-base \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_q4mix_main"
fi
if [ "${SC3_QWEN4_QUASAR:-0}" = "1" ] && [ -f "$PWD/sc3_quasar_dev_main.c" ]; then
  hostcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_quasar_dev_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -I"$Q4_GGML/include" -L"$Q4_GGML/lib" -Wl,-rpath,"$Q4_GGML/lib" -lggml-cpu -lggml-base \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_quasar_dev_main"
fi
if [ "${SC3_TWO_TOK:-0}" = "1" ] && [ -f "$PWD/sc3_gdn_tok_main.c" ]; then
  hostcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_gdn_tok_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -I"$Q4_GGML/include" -L"$Q4_GGML/lib" -Wl,-rpath,"$Q4_GGML/lib" -lggml-cpu -lggml-base \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_gdn_tok_main"
fi
if [ "${SC3_TWO_TOK:-0}" = "1" ] && [ -f "$PWD/sc3_moe_tok_main.c" ]; then
  hostcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_moe_tok_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -I"$Q4_GGML/include" -L"$Q4_GGML/lib" -Wl,-rpath,"$Q4_GGML/lib" -lggml-cpu -lggml-base \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_moe_tok_main"
fi
if [ "${SC3_PP_BATCH:-0}" = "1" ] && [ -f "$PWD/sc3_pp_moe_main.c" ]; then
  hostcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_pp_moe_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -I"$Q4_GGML/include" -L"$Q4_GGML/lib" -Wl,-rpath,"$Q4_GGML/lib" -lggml-cpu -lggml-base \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_pp_moe_main"
fi
if [ "${SC3_PP_BATCH:-0}" = "1" ] && [ -f "$PWD/sc3_pp_gdn_main.c" ]; then
  hostcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_pp_gdn_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -I"$Q4_GGML/include" -L"$Q4_GGML/lib" -Wl,-rpath,"$Q4_GGML/lib" -lggml-cpu -lggml-base \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_pp_gdn_main"
fi
if [ "${SC3_PP_BATCH:-0}" = "1" ] && [ -f "$PWD/sc3_pp_chain_main.c" ]; then
  hostcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_pp_chain_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -I"$Q4_GGML/include" -L"$Q4_GGML/lib" -Wl,-rpath,"$Q4_GGML/lib" -lggml-cpu -lggml-base \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_pp_chain_main"
fi
if [ "${SC3_TWO_TOK:-0}" = "1" ] && [ -f "$PWD/sc3_hc_tok_main.c" ]; then
  hostcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_hc_tok_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -I"$Q4_GGML/include" -L"$Q4_GGML/lib" -Wl,-rpath,"$Q4_GGML/lib" -lggml-cpu -lggml-base \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_hc_tok_main"
fi
if [ "${SC3_TWO_TOK:-0}" = "1" ] && [ -f "$PWD/sc3_head_tok_main.c" ]; then
  hostcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_head_tok_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -I"$Q4_GGML/include" -L"$Q4_GGML/lib" -Wl,-rpath,"$Q4_GGML/lib" -lggml-cpu -lggml-base \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_head_tok_main"
fi
if [ "${SC3_TWO_TOK:-0}" = "1" ] && [ -f "$PWD/sc3_attn_tok_main.c" ]; then
  hostcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_attn_tok_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -I"$Q4_GGML/include" -L"$Q4_GGML/lib" -Wl,-rpath,"$Q4_GGML/lib" -lggml-cpu -lggml-base \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_attn_tok_main"
fi
if [ "${SC3_TWO_TOK:-0}" = "1" ] && [ "${SC3_QWEN4_CHAIN:-0}" = "1" ] && [ "${SC3_QWEN4_PLE:-0}" = "1" ] && [ -f "$PWD/sc3_chain_tok_main.c" ]; then
  hostcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_chain_tok_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -I"$Q4_GGML/include" -L"$Q4_GGML/lib" -Wl,-rpath,"$Q4_GGML/lib" -lggml-cpu -lggml-base \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_chain_tok_main"
fi
if [ "${SC3_TWO_TOK:-0}" = "1" ] && [ "${SC3_QWEN4_PLE:-0}" = "1" ] && [ -f "$PWD/sc3_ple_tok_main.c" ]; then
  hostcc -std=c11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_ple_tok_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -I"$Q4_GGML/include" -L"$Q4_GGML/lib" -Wl,-rpath,"$Q4_GGML/lib" -lggml-cpu -lggml-base \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_ple_tok_main"
fi
if [ "${SC3_QWEN4_PLE:-0}" = "1" ] && [ "${SC3_MULTI_PD_EXTVA:-0}" = "1" ] && [ -f "$PWD/sc3_quasar_pair_main.c" ]; then
  gcc -std=gnu11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter $EXTRA_CC_FLAGS \
    -I"$STUB_INC_DIR" -I"$PWD" \
    -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" \
    "$PWD/sc3_quasar_pair_main.c" "$BUILD_DIR/sc3session_iface_stub.o" $REPACK_OBJ \
    -I"$Q4_GGML/include" -L"$Q4_GGML/lib" -Wl,-rpath,"$Q4_GGML/lib" -lggml-cpu -lggml-base \
    -L "$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm \
    -o "$BUILD_DIR/sc3_quasar_pair_main"
fi

echo "=== ldd (cdsprpc resolution; ref must NOT link it) ==="
while [ "$HOSTCC_WAITED" -lt "${#HOSTCC[@]}" ]; do hostcc_wait_one; done
[ "$HOSTCC_RC" = 0 ] || { echo "build_sc3_session: a host compile failed" >&2; exit 1; }
ldd "$BUILD_DIR/sc3_session_main" | grep cdsprpc || true
if ldd "$BUILD_DIR/sc3_session_ref" | grep -q cdsprpc; then
  echo "build_sc3_session: REFUSING cdsprpc-linked ref tool" >&2
  exit 2
fi
echo "ref cdsprpc absent: OK"
echo "=== ref undefined-symbol check (no transport/runtime symbols) ==="
if nm -u "$BUILD_DIR/sc3_session_ref" 2>/dev/null | grep -E 'rpcmem_|fastrpc_|engine_iface_|dspqueue_' > "$BUILD_DIR/ref-nm-check.txt"; then
  echo "build_sc3_session: REFUSING ref tool with transport symbols:" >&2
  cat "$BUILD_DIR/ref-nm-check.txt" >&2
  exit 2
fi
echo "ref transport-symbol check: clean"
echo "=== sha256 artifacts ==="
sha256sum "$BUILD_DIR/sc3_session_main" "$BUILD_DIR/sc3_session_ref" "$BUILD_DIR/libsc3session-$SC3_DSP.so" "$CDSPRPC_DIR/libcdsprpc.so"
echo "built: $BUILD_DIR/sc3_session_main + sc3_session_ref + libsc3session-$SC3_DSP.so"
