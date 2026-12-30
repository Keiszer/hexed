#!/bin/bash
# ppmat/ctl.sh OUT: the order of the steps with real threads (seconds, no simulator), then planted faults, which must all be caught
H=$(cd "$(dirname "$0")" && pwd); P=$(cd $H/../../candidate/engine/sc2/sc3_session_dsp && pwd); O=${1:?}; mkdir -p $O; cd $O; export P H O
bld() { gcc -std=gnu11 -O2 -w -pthread -DSC3_PPX_CTL -I$H -I$P "-DSRC=\"$2\"" -o $1 $H/ctl.c; }; export -f bld
bld good $P/sc3_pp_mat.c || exit 1; fail=0
r=$(printf '%s\n' "1 2048 12288 552 1" "33 2048 12288 456 2" "512 2048 12288 472 3" "513 2048 12288 552 4" "2048 2048 12288 552 5" "4096 2048 12288 1088 6" "2048 4096 2048 1088 7" "4095 4096 2048 456 8" "700 8192 256 1088 9" "4096 256 8192 1088 10" "2000 2048 8192 2048 11" "1 2048 32 552 12" "4096 2048 128 552 13" "1500 512 2080 1088 14" "2048 2048 12288 552 15 3" "2048 4096 2048 1088 16 0" "4096 2048 12288 552 19" "1920 4096 2048 456 23" "33 2048 12288 552 27" "2047 2048 12288 740 31" "4095 4096 2048 1088 35" "1 2048 12288 552 39" "2048 2048 12288 552 43 3" "700 512 2080 1088 47" "1920 2048 12288 552 5" "1920 4096 2048 456 7" "4096 2048 12288 740 15" "4096 4096 2048 1088 13" "1025 2048 12288 552 7" "513 4096 2048 552 7" "1 2048 12288 552 7" "2047 2048 12288 552 23" "4096 4096 2048 552 7 2" "8192 2048 12288 740 15" "8191 4096 2048 1088 13" "8192 2048 12288 552 23" "8192 4096 2048 456 7" | xargs -P 4 -I{} bash -c 'echo "{}: $(timeout 60 ./good {})"'); echo "$r"; [ $(grep -c PASS <<< "$r") = 37 ] || fail=1
bug() { IFS='~' read -r n R a b <<< "$1"; /usr/bin/python3 - "$P/sc3_pp_mat.c" $n.c "$a" "$b" <<'Y' || { echo "$n NOT PLANTED"; return; }
import sys
s=open(sys.argv[1]).read(); assert s.count(sys.argv[3])==1; open(sys.argv[2],'w').write(s.replace(sys.argv[3],sys.argv[4]))
Y
  bld $n $O/$n.c || { echo "$n DOES NOT BUILD"; return; }; for s in ${SEEDS:-3 1 7 2 11 4 15 6}; do x=$(timeout 30 ./$n ${M:-4096} 2048 $R 552 $s || echo "FAIL ended"); grep -q FAIL <<< "$x" && { echo "$n caught: $(head -1 <<< "$x")"; return; }; done; echo "$n MISSED"; }; export -f bug
r=$(while read -r l; do bug "$l" & done <<'L'
act-early~128~if (done < free_at(o, p)) return 0;~
raw-early~2048~if (a >= SC3_PPX_NRAW && !all_past(o, (a - SC3_PPX_NRAW) * NTASK + 1u)) return 0;~
unloaded~2048~if (get(&o->raw[c % SC3_PPX_NRAW]) != c + 1u) return 0;~
hmx-early~2048~if (!all_past(o, c * NTASK + 1u)) return 0;~
store-early~2048~if (done <= c - SC3_PPX_LAG) return 0;~
result-lost~2048~else out_share(o, c - SC3_PPX_LAG, tid);~else out_share(o, c - SC3_PPX_LAG, c % 7u);
hook-lost~12288~if (o->out && (c - SC3_PPX_LAG) % o->nc < o->nout) o->out(o, c - SC3_PPX_LAG, tid); else ~
hook-kept~12288~o->out = NULL;~
feed-early~2048~done >= free_at(o, p) && (rc = feed~(rc = feed
no-inputs~12288~ || (rc = pop_to(o, r, tid, o->th[tid].in[buf(o, p)]))) return rc;~) return rc;
pair-lost~12288~o->th[tid].next[buf(o, p)] = tid; }~}
chunk-unwaited~2048~if ((rc = pop_to(o, r, tid, o->th[tid].wq[c % SC3_PPX_NRAW]))) return rc;~
second-lost~2048~if (o->w2 && (c - SC3_PPX_LAG) % o->nc == o->nc - 1u) second_share~if (o->w2 && tid && (c - SC3_PPX_LAG) % o->nc == o->nc - 1u) second_share
second-early~2048~if (o->w2 && (c - SC3_PPX_LAG) % o->nc == o->nc - 1u) second_share(o, (c - SC3_PPX_LAG) / o->nc, tid);~if (o->w2 && c < n && c % o->nc == o->nc - 1u) second_share(o, c / o->nc, tid);
long-hmx~12288~if (o->one && c % o->nc < 2u && !all_past(o, (c - c % o->nc + 2u) * NTASK)) return 0;~
long-feed~12288~c < n && c % o->nc == 1u && (rc = feed~c < n && c >= o->nc && c % o->nc == 0u && (rc = feed
long-free~12288~return o->one ? p * o->nc :~return o->one ? 0u :
long-first~12288~c % o->nc != (o->one ? 2u : 0u)~c % o->nc != (o->one ? 1u : 0u)
tail~2048~(total(o) + SC3_PPX_LAG) * NTASK) return 2;~total(o) * NTASK) return 2;
L
wait); echo "$r"; [ $(grep -c ' caught' <<< "$r") = 19 ] || fail=1
# too few sets of factors: seen with one chunk a pass; too few chunks' scales
for k in "sets 1u 8u" "scales 3u 3u"; do set -- $k; gcc -std=gnu11 -O2 -w -pthread -DSC3_PPX_CTL "-DSC3_PPX_KF(p)=((p)&$2)" -DSC3_PPX_KEEP=$3 -I$H -I$P "-DSRC=\"$P/sc3_pp_mat.c\"" -o few-$1 $H/ctl.c || { echo "few-$1 DOES NOT BUILD"; fail=1; continue; }; c=; for s in $(seq 1 30); do for a in "4096 2048 128 552" "4096 2048 12288 552"; do x=$(timeout 30 ./few-$1 $a $s || echo "FAIL ended"); grep -q FAIL <<< "$x" && { c="$(head -1 <<< "$x")"; break 2; }; done; done; [ -n "$c" ] && echo "few-$1 caught: $c" || { echo "few-$1 MISSED"; fail=1; }; done
[ $fail = 0 ] && echo "CONTROL TEST PASS" || { echo "CONTROL TEST FAIL"; exit 1; }
