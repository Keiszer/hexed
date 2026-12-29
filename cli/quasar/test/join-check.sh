#!/bin/bash
# join-check.sh OUT: join_test.c on scattered memory, then with three faults planted into copies of the headers, each of which it has to notice. No NPU; takes about 20 GB for some seconds at a time
set -uo pipefail; mkdir -p "$1"; O=$(realpath "$1"); cd "$(dirname "$0")/../../.."; H=candidate/engine/sc2; bad=0; G=${GB:-17}
t() { gcc -O2 -w -I"$1" -I$H -o $O/t cli/quasar/test/join_test.c && SCATTER=$G timeout 120 $O/t ${2:-4} > $O/out.txt 2>&1; }
t $H; r=$?; cat $O/out.txt; [ $r = 0 ] || { echo "JOIN CHECK FAIL"; exit 1; }
m() { rm -rf $O/h; mkdir $O/h; cp cli/quasar/test/join_test.c $H/sc3_area_join.h $H/sc3_heap_join.h $H/sc3_heap_2mb.h $O/h/; python3 -I - "$O/h/$2" "$3" "$4" <<'P' || { echo "FAIL $1: cannot be planted"; bad=1; return; }
import sys
p, a, b = sys.argv[1:]; s = open(p).read(); assert s.count(a) == 1, s.count(a); open(p, 'w').write(s.replace(a, b))
P
    gcc -O2 -w -I$O/h -o $O/t $O/h/join_test.c || { echo "FAIL $1: does not build"; bad=1; return; }; SCATTER=$G timeout 120 $O/t 4 > $O/out.txt 2>&1; if [ $? = 0 ] || ! grep -q "$5" $O/out.txt; then echo "FAIL $1: not noticed"; tail -n 3 $O/out.txt; bad=1; else echo "ok   $1: $(grep -m1 "$5" $O/out.txt | cut -c1-90)"; fi; }
m other-order sc3_heap_join.h "const int f = bad ? -1 : sj_buf(P, id, k);" "{ const uint32_t z = id[0]; id[0] = id[k - 1]; id[k - 1] = z; } const int f = bad ? -1 : sj_buf(P, id, k);" "other bytes"
m small-pages sc3_heap_join.h "if (!madvise(q, P->piece, MADV_COLLAPSE)) P->ok[i] = 1, more = 1; else ++*fails;" "for (size_t z = 0; z < P->piece; z += 4096) q[z] = 1; P->ok[i] = 1;" "not in huge pages\|NOT;"
m not-given-back sc3_area_join.h "sj_free(&aj_pool, p, n, f - 1);" "(void)n; if (((uintptr_t)p >> 21) % 2) sj_free(&aj_pool, p, n, f - 1); else { const int q = dup(f - 1); char z[32]; if (!fork()) { setsid(); sleep(8); _exit(0); } (void)q; (void)z; }" "MEMORY LOST"
rm -rf $O/h $O/t $O/out.txt; echo "JOIN CHECK $([ $bad = 0 ] && echo PASS || echo FAIL)"; exit $bad
