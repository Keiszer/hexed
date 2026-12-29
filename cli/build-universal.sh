#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/hexed-env.sh"
# build-universal.sh OUT ENGINE_BUILD: hexrun, both model programs, the one DSP library (made with SC3_UNIVERSAL=1) and Qwen3's setup files, in one folder.
set -euo pipefail; mkdir -p "$1"; O=$(realpath "$1"); B=$(realpath "$2"); cd "$(dirname "$0")/.."
A0=${A0:-${HEXED_SETUP_DATA:?set A0 or HEXED_SETUP_DATA, see local.env.example}}; T=$(mktemp -d "$O/tmp.XXXX")
export UDEFS="-DSC3_UNIVERSAL=1 -DSC3_MULTI_ARENA=1 -DSC3_MULTI_PD_EXTVA=1 -DSC3_QWEN4_HC=1 -DSC3_QWEN4_CHAIN=1 -DSC3_QWEN4_QUASAR=1 -DSC3_QWEN4_PLE=1"
if grep -qE '^SC3_STEPS:BOOL=(ON|1)$' "$B/dsp/CMakeCache.txt"; then UDEFS="$UDEFS -DSC3_STEPS=1 -Wno-misleading-indentation"; fi # it moves fields of the header
bash cli/quasar/build-quasar.sh "$O" "$B" & p=$!; ALLFMT=1 UNIVERSAL=1 IFACE=$B/dsp bash cli/build.sh "$T"; wait $p
cp "$T/host_engine-q8" "$O/"; rm -r "${T:?}"; gcc -std=gnu11 -O2 -Wall -Wextra -Werror -Wno-misleading-indentation -o "$O/hexrun" cli/hexrun.c cli/model_info.c
S=$O/setup-qwen3-1.7b; mkdir -p "$S"; for f in session_plan.tsv header.bin kv_table.bin trig.bin rowcache.bin; do cp "$A0/2026-12-18-m6-kvq8-s4/plan-seq1024-q8/$f" "$S/"; done; cp "$A0/2026-12-18-join/plan-a1/plan/refs/A1.actf32.bin" "$S/"
