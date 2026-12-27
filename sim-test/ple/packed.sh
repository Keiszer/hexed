#!/bin/bash
# ple/packed.sh OUT [COMMIT]: packed_test.c against sc3_ple_gather of COMMIT, then planted faults that must FAIL
O=$1; C=${2:-177f05f2}; mkdir -p $O; cd "$(dirname "$0")/../.."; F=candidate/engine/sc2/sc3_ple_host.c; bad=0
git show $C:$F | sed 's/\bsc3_ple_gather\b/old_gather/g; s/\b\(sc3_ple_read_keys\|sc3_ple_open\|sc3_ple_close\|sc3_ple_rows\)\b/old_\1/g' > $O/old.c; { echo '#include "sc3_ple_host.h"'; grep -oE '^(int|void) old_sc3_ple_[a-z_]+\([^{]*\)' $O/old.c | sed 's/$/;/'; echo 'int old_gather(const struct sc3_ple_table *t, const uint32_t rows[SC3_PLE_HEADS], float out[SC3_PLE_EMB]);'; } > $O/old.h
one() { cp $F $O/$1.c; [ $1 = none ] || python3 -I -c '
import sys; p, a, b = sys.argv[1:]; s = open(p).read(); assert s.count(a) == 1, s.count(a); open(p, "w").write(s.replace(a, b))' $O/$1.c "$2" "$3" || { bad=1; return; }
  gcc -O2 -w -Icandidate/engine/sc2 -I$O -include $O/old.h -o $O/$1 sim-test/ple/packed_test.c $O/$1.c $O/old.c -lm 2> $O/$1.log || { echo "$1: does not compile"; head -3 $O/$1.log; bad=1; return; }
  r=$($O/$1); echo "$1: $r"; if [ $1 = none ]; then [[ $r == PASS* ]] || bad=1; else [[ $r == FAIL* ]] || bad=1; fi; }
one none; one head "raw += t->row_bytes) for (size_t n" "raw += h == 3 ? 0 : t->row_bytes) for (size_t n"; one scale "q = raw + 18 * b" "q = raw + 18 * (b & 2)"; one nibble "p[16+i] = s * nl[q[2+i] >> 4]" "p[16+i] = s * nl[q[2+i] & 15]"; one finite "if (!isfinite(v[i])) return -1;" ";"
echo "PLE PACKED $([ $bad = 0 ] && echo PASS || echo FAIL)"; exit $bad
