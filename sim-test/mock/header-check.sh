#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need CDSPRPC_DIR
# header-check.sh BUILD PROGRAM OUT_DIR PACK REF (absolute paths): PROGRAM's session header against the settings BUILD's library was compiled with; no DSP
set -euo pipefail; cd "$(dirname "$0")/../.."; B=candidate/engine/sc2/$1; F=$(grep -l SC3_TWO_TOK $(find $B/dsp -name flags.make) | head -n 1)
D=$(grep -hE '^C_(DEFINES|FLAGS)' "$F" | grep -oE -- '-DSC3_[A-Z0-9_]+(=[^ ]*)?' | sort -u); gcc -std=gnu11 -O1 -Wall -Werror -shared -fPIC $D -Icandidate/engine/sc2 sim-test/mock/header_check.c -o "$3/header_check.so"
LD_LIBRARY_PATH=$CDSPRPC_DIR LD_PRELOAD="$3/header_check.so" timeout 60 "$2" x "$4" "$5" 1
