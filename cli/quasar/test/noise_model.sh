#!/bin/bash
# noise_model.sh OUT_FILE HEADER_FILE LAYER...: see noise_model.c. OUT_FILE must not exist
set -euo pipefail; O=$(realpath "$1"); M=$(realpath "$2"); shift 2; cd "$(dirname "$0")/../../.."; H=candidate/engine/sc2; P=$(mktemp -p "$(dirname "$O")")
gcc -O2 -w -I$H -o "$P" cli/quasar/test/noise_model.c $H/sc3_repack.c $H/sc2_loader.c -lm -lpthread; "$P" "$M" "$O" "$@"; rm "$P"
