#!/bin/bash
# host.sh: the meeting points and the order of combines, on the host. Uses SIMDIR.
W=$(cd "$(dirname "$0")/../.." && pwd); cd $W; O=${SIMDIR:?}/host; mkdir -p $O; T=sim-test/hc-early
/usr/bin/python3 -B - $O <<'E' || exit 1
import sys
X = 'candidate/engine/sc2/sc3_session_dsp/'; O = sys.argv[1]; p = open(X + 'sc3_hc_early.inc').read(); f = open(X + 'sc3session_impl.c').read(); i = f.index('static int sc3_chain_run(')
open(O + '/host_early.h', 'w').write(p); c = f[i:f.index('\n}\n', i) + 3]; open(O + '/chain_run.h', 'w').write(c)
a = '#ifdef SC3_QWEN4_PLE\n            && !'; assert c.count(a) == 1; import os; os.makedirs(O + '/bad', exist_ok=True); open(O + '/bad/chain_run.h', 'w').write(c.replace(a, '#if 0\n            && !'))
E
gcc -O2 -w -pthread -I$O $T/host.c -o $O/host && taskset -c 6-11 timeout 100 $O/host
gcc -O1 -w -I$O $T/chain.c -o $O/c0 && gcc -O1 -w -DSC3_QWEN4_HC_EARLY=1 -I$O $T/chain.c -o $O/c1 && gcc -O1 -w -DSC3_QWEN4_HC_EARLY=1 -I$O/bad $T/chain.c -o $O/c2 && $O/c0 > $O/c0.txt && $O/c1 > $O/c1.txt && $O/c2 > $O/c2.txt
cmp -s $O/c0.txt $O/c1.txt && ! grep -q 'pending 1' $O/c1.txt && echo "PASS chain order: $(wc -l < $O/c1.txt) ranges equal" || echo "FAIL chain order"; cmp -s $O/c0.txt $O/c2.txt && echo "FAIL planted order fault missed" || echo "PASS planted order fault caught"
