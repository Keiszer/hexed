#!/bin/bash
# faults.sh BUILD_DIR: faults that the compiler can't fold away; every one must make "same bits" fail (rounding the router sum after every vector is not one: it changes nothing in the simulator). order: two router terms added in the other order; down: one last-bit change in the experts' weighted sum; pick: experts 7 and 8 swapped; extra (KINDS=extra, with LEAN=1 STREAM=1 AHEAD=1): pieces of the next block not waited for
cd "$(dirname "$0")/../.."; W=$PWD; export W D=$1 S=${SIMDIR:?}; L=$W/sim-test/moeo
/usr/bin/python3 -B - "$S" <<'P'
import sys,os
s=open('candidate/engine/sc2/sc3_session_dsp/sc3_qwen4_moe_opt.c').read()
a='            q = ADDQ(q, MUL(Q6_Vw_vasl_VwR(Q6_V_lo_W(p), 16), ap[2u * c]));\n'; b='            q = ADDQ(q, MUL(Q6_Vw_vasl_VwR(Q6_V_hi_W(p), 16), ap[2u * c + 1u]));\n'; d='mo[q] = mac_qf(acc[q], o[q], g);'
n='    sel = sc3_moe_clamp_sel_sum(sel);\n'; assert all(s.count(x)==1 for x in (a,b,d,n))
x='if (rc > 0) o->extra[tid][i]++;'; assert s.count(x)==1
F={'extra':s.replace(x,''),'order':s.replace(a+b,b+a),
   'down':s.replace(d,d+' if (tid == 3u && q == 5u) mo[q] = Q6_V_vxor_VV(mo[q], Q6_V_vsplat_R(1));'),'pick':s.replace(n,'    { uint32_t t = ids[6]; ids[6] = ids[7]; ids[7] = t; }\n'+n)}
for k,v in F.items():
    o=sys.argv[1]+'/moeo-f-'+k; os.makedirs(o,exist_ok=True); open(o+'/fault.c','w').write(v)
P
printf '%s\n' ${KINDS:-order down pick} | xargs -P4 -I{} bash -c 'FAULT={} SIMDIR=$S/moeo-f-{} CASES=2:2:0 JOBS=1 LIMIT=400 bash sim-test/moeo/run.sh $D > sim-test/moeo/result-fault-{}.txt 2>&1; echo "{}: $(grep -cE "variant 0.*DIFFERS" sim-test/moeo/result-fault-{}.txt) caught | $(grep -hoE "one phase, variant 0[^;]*|FAIL [0-9]+ words[^;]*|error:.*" sim-test/moeo/result-fault-{}.txt sim-test/moeo/logs-{}/*.log | sort -u | tr "\n" ";" | cut -c1-200)"'
