#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/hexed-env.sh"; need GGML_SRC
# build_fmt_host.sh OUT.o DEFINES... : sc3_fmt_host.c with its GGUF reader and ggml's row decoders as one object that exports only sc3_fmt_*.
# UNIT and KEEP build another file the same way: UNIT=sc3_quasar_load KEEP=sc3_ql_*.
# DEFINES must be those of the session program: they set the header layout.
set -euo pipefail; O=$1; shift; H=$(cd "$(dirname "$0")" && pwd); G=$GGML_SRC; T=$(mktemp -d "$O.XXXX"); p=()
for f in "$H/${UNIT:-sc3_fmt_host}.c" "$H/sc3_repack.c" "$H/sc2_loader.c" "$H/../../../m2/ggml_stubs.c" "$G/src/ggml-quants.c"; do gcc ${OPT:--O2} -w "$@" -I "$G/include" -I "$G/src" -I "$H" -c "$f" -o "$T/$(basename "$f" .c).o" & p+=($!); done
for x in "${p[@]}"; do wait "$x"; done
ld -r -o "$T/all.o" "$T"/*.o; objcopy -w --keep-global-symbol="${KEEP:-sc3_fmt_*}" "$T/all.o" "$O"; rm -r "$T"
