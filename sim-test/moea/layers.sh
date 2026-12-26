#!/bin/bash
# layers.sh REF OUT: the made-up layers for the DSP test, three at a time. REF = any_ref as built by run.sh
R=$1; O=$2; mkdir -p "$O"; export OMP_NUM_THREADS=1
one() { local n=$1; shift; echo "$n $("$R" "$O/$n.bin" 7 "$@")"; }
one q30b 128 8 2048 768 0 0 30 12 12 12 0 & one olmoe 64 8 2048 1024 0 0 30 11 11 11 0 & one odd 5 3 1024 256 256 1 1 8 14 13 12 & wait
one wide 32 2 4096 1024 1536 0 30 12 12 12 12 compact & one many 512 32 768 256 0 0 0 23 23 23 0 & one few 60 2 1536 1280 512 1 12 21 21 14 8 & wait
one quasar 256 8 2048 512 512 1 30 21 21 12 14
