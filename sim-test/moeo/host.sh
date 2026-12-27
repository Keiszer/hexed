#!/bin/bash
# CALM=1: with SC3_CALM_WAITS; FAULT=early or never, with CALM=1: a wait that gives up wrongly, must fail. ROUNDS_: rounds, fewer for fewer cores
# host.sh: the thread meeting points and the expert selection, on the CPU, from the engine's own source
W=$(cd "$(dirname "$0")/../.." && pwd); cd $W; P=candidate/engine/sc2/sc3_session_dsp; O=${SIMDIR:?}; mkdir -p $O
/usr/bin/python3 -B - $O <<'P'
import sys
P='candidate/engine/sc2/sc3_session_dsp/'; c=open(P+'sc3_qwen4_moe_opt.c').read(); h=open(P+'sc3_qwen4_moe_opt.h').read()
def fn(sig): i=c.index(sig); return c[i:c.index('\n}\n',i)+3]
i=h.index('enum { SC3_MOEO_STAGE'); open(sys.argv[1]+'/moeo_struct.h','w').write(h[i:h.index('};\nint sc3_moeo_ok',i)+3])
i=c.index('#ifdef SC3_CALM_WAITS'); m=c[i:c.index('#endif\n',i)+7]
import os
F={'':('',''),'early':('(qurt_timer_get_ticks() - t0) > us; }','(qurt_timer_get_ticks() - t0) <= us; }'),'never':('1023u) == 0u','1023u) == 1024u')}[os.environ.get('FAULT','')]
assert not F[0] or m.count(F[0])==1; m=m.replace(*F) if F[0] else m
open(sys.argv[1]+'/moeo_run.h','w').write(m+fn('void sc3_moeo_reset(')+fn('static int meet(')+fn('int sc3_moeo_run('))
open(sys.argv[1]+'/moeo_select.h','w').write(fn('int sc3_moeo_select('))
P
gcc -O2 -w -pthread ${CALM:+-DSC3_CALM_WAITS=1} -I$O -o $O/meet sim-test/moeo/meet_test.c && gcc -O2 -w -ffp-contract=off -I$O -I$P -o $O/sel sim-test/moeo/select_test.c -lm || exit 1
timeout ${LIMIT:-100} $O/meet $ROUNDS_ & a=$!; timeout 100 $O/sel & b=$!; wait $a; x=$?; wait $b; y=$?; ((x==124)) && echo "FAIL meeting points timed out: the 8 threads need 8 free cores"; exit $((x|y))
