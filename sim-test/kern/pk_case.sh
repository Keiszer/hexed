#!/bin/bash
# pk_case.sh mode:R:K[:byte] - pack with host_main, run the kernels in the simulator, compare with ggml's decoder; optional byte gets one bit flipped
IFS=: read -r m r k b <<< "$1"; [ -n "$b" ] && export MOCK_BUG=$b
timeout 100 $S/host_mock x.so $m $r $k 1 8 0 > $S/c-$1.log 2>&1; rc=$?
echo "$1 rc=$rc $(grep -oE 'grouped-exact ref.*max_abs_err=[^ ]+ \(tol=[^ )]+\)' $S/c-$1.log | grep -oE 'max_abs_err=.*' | tail -1) $(grep -oE 'VERDICT mode=[0-9]+ (PASS|FAIL)' $S/c-$1.log || tail -1 $S/c-$1.log | cut -c1-140)"
