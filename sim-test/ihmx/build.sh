#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hexed-env.sh"
# build.sh NUMBER OUT: (SC3_DSP=v73 for that chip) the engine 3b5e1856 or later with the probe; the committed files are back afterwards whatever happens
R=$(cd "$(dirname "$0")/../.." && pwd); cd $R || exit 1; D=candidate/engine/sc2/sc3_session_dsp; O=${2:?}; mkdir -p "$O/log"; export TMPDIR=$O/log QEMU_LD_PREFIX=$FEX_MNT
git diff --quiet HEAD -- candidate cli || { echo "engine sources are changed"; exit 2; }
back() { cd $R; for f in $D/sc3_pp_session.inc $D/sc3session_impl.c candidate/engine/sc2/sc3_pp_gdn_main.c; do git show HEAD:$f > $f; done; rm -f -- $D/ih_test.inc $D/ih_case.h candidate/engine/sc2/gdn_part.c candidate/engine/sc2/ih_case.h; git diff --quiet HEAD -- candidate cli && echo "committed files are back"; }; trap back EXIT
/usr/bin/python3 -I sim-test/ihmx/apply.py || exit 3
LOGDIR=$O/log taskset -c 12-14 bash sim-test/b.sh ppbatch $1 2>&1 | tail -1; grep -hE 'error:' $O/log/*.log | head -8; B=candidate/engine/sc2/build-sc3-session-gdn$1-ppbatch
cp $B/libsc3session-${SC3_DSP:-v81}.so $O/ && cp $B/sc3_pp_gdn_main $O/ih_main && grep -q IH_OVERALL $O/ih_main && echo "both files there $(date +%T)"
