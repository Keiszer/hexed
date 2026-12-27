#!/bin/bash
# run.sh [CHIP]: sc3_kv_rows.c in the simulator against ggml's formulas; then two planted faults, which must be found
cd "$(dirname "$0")/../.."; . sim-test/chip/env.sh; c=${1:-v81}; O=${SIMDIR:?}/kvrows-$c; mkdir -p $O; X=candidate/engine; export c O X; S=$([ $c = v81 ] || echo 1)
one() { f=$1; $X86 $B/hexagon-clang $(chip_flags $c) -mhvx-length=128B -G0 $(xqf $c) -O2 -Wall -Werror -DFAULT=$f -DSC3_QWEN4_FA=1 -DSC3_QWEN4_FA_OPT=1 -I$X/sc2 -I$X/sc2/sc3_session_dsp -I$X/dsp sim-test/kvrows/main.c $X/sc2/sc3_session_dsp/sc3_kv_rows.c $X/sc2/sc3_session_dsp/sc3_qwen4_fa_opt.c $X/dsp/elem_hvx.c -o $O/t$f.elf -lhexagon -lm < /dev/null > $O/b$f.log 2>&1 || { echo "build $f: $(grep -m3 error $O/b$f.log | cut -c1-240)"; return; }
  timeout 50 $X86 $B/hexagon-sim --m$c ${TIMING:+--timing} --simulated_returnval $O/t$f.elf < /dev/null 2>&1 | grep -E '^(PASS|FAIL)' | sed "s/^/$c fault $f: /"; }
export -f one; printf '%s\n' 0 1 2 | xargs -P 3 -I{} bash -c 'one {}'
