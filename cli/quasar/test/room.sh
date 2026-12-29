#!/bin/bash
# room.sh OUT: room_test.c, then planted faults, which must all be found. Takes 48 MB of DMA memory for a moment, no NPU
set -u; O=${1:?}; mkdir -p "$O"; O=$(cd "$O" && pwd); cd "$(dirname "$0")" || exit 2; H=../he_room.h
make1() { mkdir -p "$O/$1/quasar/test"; sed "$2" $H > "$O/$1/quasar/he_room.h"; [ "$1" = good ] || ! cmp -s $H "$O/$1/quasar/he_room.h" || [ -n "${3:-}" ] || { echo "$1: NOT PLANTED"; return; }
    cp room_test.c "$O/$1/quasar/test/"; gcc -O2 -w -pthread ${3:-} -o "$O/$1/t" "$O/$1/quasar/test/room_test.c" 2> "$O/$1/gcc" || { echo "$1: DOES NOT BUILD $(grep -m1 error "$O/$1/gcc")"; return; }; timeout 60 "$O/$1/t" "$O/$1/d" > "$O/$1/out" 2>&1; echo "$1 rc $? $(grep -m1 FAIL "$O/$1/out")"; }
{ make1 good '' & make1 usual '' -DFAULT=1 & make1 deaf 's/if (w > w0 + HR_WAIT_MAX) return 2;//' & make1 touchy 's/^#define HR_WAIT_MAX 100000ull/#define HR_WAIT_MAX 1ull/' & make1 blind 's/ || !hr_waits()) return;/) return;/' & make1 hopeful 's/ || have + hr_gain() < need//' &
  make1 everybody 's/hr_help(must < need ? must : need, 0, 0)/hr_help(must < need ? must : need, 0, 1)/' & make1 silent 's/WEXITSTATUS(st) == 2) hr_way |= 4/WEXITSTATUS(st) == 2) hr_way |= 0/' &
  make1 long 's/soft ? HR_ASK_SOFT : HR_ASK/HR_ASK/' & make1 short 's/soft ? HR_ASK_SOFT : HR_ASK/HR_ASK_SOFT/' & wait; } > "$O/all"
grep '^good' "$O/all"; tail -1 "$O/good/out"; grep -v '^good' "$O/all" | sort; b=$(grep -v '^good' "$O/all" | grep -vcE ' rc 1 FAIL '); grep -q '^good rc 0' "$O/all" && [ "$b" = 0 ] && echo "ROOM PASS, 9 faults found" || { echo "ROOM FAIL"; exit 1; }
