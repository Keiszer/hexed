#!/bin/bash
# df2/room.sh OUT [COMMIT]: room_test.c with the engine's code as it is (or as of COMMIT); then planted faults, each must FAIL. No simulator, a second or two
cd "$(dirname "$0")/../.."; O=${1:?}; mkdir -p $O; F=candidate/engine/sc2/sc3_session_dsp/sc3session_impl.c; [ -z "${2:-}" ] && cp $F $O/impl.c || git show $2:$F > $O/impl.c
one() { mkdir -p $O/$1; python3 -I - $O/impl.c $O/$1/room_code.inc $1 <<'P' || return
import re,sys
s=open(sys.argv[1]).read(); k=sys.argv[3]; out=''
for n in ('sc3_draft_room','sc3_draft_take'):
    m=re.search(r'^static void %s\(.*?^\}'%n,s,re.S|re.M)
    if m: out+=m[0]+'\n'
    elif n=='sc3_draft_take': sys.exit('sc3_draft_take not found')
calls=[l.strip() for l in s.split('\n') if re.match(r'\s*if \(c->draft(\.n|_full) && !away',l)]; assert calls
b=out; calls=' '.join(re.sub(r'/\*.*?\*/','',c) for c in calls)
if k=='next': out=out.replace('if (req->op == SC3_OP_QWEN4_DRAFT) return;','')
if k=='seven': out=out.replace('keep >= SC3_GDN_LAZY_T','keep > SC3_GDN_LAZY_T')
if k=='never': calls=re.sub(r'if \(c->draft_full.*?;','',calls)
if k=='most': out=out.replace('&& at < M ? at : M','&& at < M ? M : M')
assert k=='none' or out!=b or k=='never','fault not planted'
open(sys.argv[2],'w').write(out+'\n#define CALLS '+calls+'\n')
P
  gcc -O1 -march=armv8.2-a+fp16 -w -DSC3_MULTI_ARENA=1 -DSC3_PP_SMALL=1 -DSC3_DFLASH2=1 -DSC3_QWEN4_GDN_LAZY=1 -DSC3_CHAIN_PAIR=1 -I$O/$1 -Icandidate/engine/sc2 -o $O/$1/t sim-test/df2/room_test.c 2> $O/$1/cc.log || { echo "$1: does not compile"; head -5 $O/$1/cc.log; return; }; echo "$1: $(timeout 20 $O/$1/t | tail -n 2 | tr '\n' ' ')"; }
for k in ${CASES:-none next seven never most}; do one $k; done
