#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"; need CDSPRPC_DIR
# run.sh DIR SET...: (SC3_DSP=v73 for that chip) the probe on the DSP, one process a set (a fault ends only that one). DIR: ih_main, libsc3session-${SC3_DSP:-v81}.so, pack/b36, SET.bin
Z=$(realpath "$1"); shift; export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)} LD_LIBRARY_PATH=$CDSPRPC_DIR ADSP_LIBRARY_PATH=$Z
systemctl --user is-active -q blackbox || { echo "recorder is off"; exit 5; }
for s in "$@"; do rm -f -- "${Z:?}/$s.out"; rc=0; timeout -k 10 60 flock -w 600 $HEXED_DSP_LOCK flock -w 600 /tmp/hx/dsp.lock $Z/ih_main $Z/libsc3session-${SC3_DSP:-v81}.so $Z/pack/b36 $Z/$s.bin $Z/$s.out > $Z/$s.log 2>&1 || rc=$?; echo "$s rc=$rc $(grep -E 'cases|OVERALL|FAIL|CLOCK' $Z/$s.log | tr '\n' ' ' | cut -c1-200)"; done
