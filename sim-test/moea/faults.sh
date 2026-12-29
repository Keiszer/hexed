#!/bin/bash
# moea/faults.sh OUT: faults planted in sc3_moe_any.c, in the choice of experts and the padding (SC3_STEPS), each a build of run.sh, which must see it. JOBS builds at once (2), ONLY=name: that one
# cut: every thread's piece of the router needs just the block it staged itself; pad: needs those of others
H=$(cd "$(dirname "$0")" && pwd); export H O=${1:?}; mkdir -p "$O"
one() { IFS='~' read -r n c a b <<< "$1"; [ "${ONLY:-$n}" = "$n" ] || return 0; r=$(SIMDIR=$O/$n STEPS=1 JOBS=1 CASES=$c FAULT="$a => $b" bash "$H/run.sh" 2>&1); [ "$(grep -c "^${c%%:*} .*FAIL" <<< "$r")" = 1 ] && echo "$n seen" || echo "$n NOT SEEN: $(tail -n 1 <<< "$r" | cut -c1-160)"; rm -rf "${O:?}/$n"; }; export -f one
r=$(xargs -P "${JOBS:-2}" -d '\n' -I{} bash -c 'one "$1"' _ {} <<'L'
sum~cut:32:4:2048:512:0:0:1:12:12:12:0~for (uint32_t k = 1u; k < h->cut; k++) a~for (uint32_t k = 2u; k < h->cut; k++) a
from~cut:32:4:2048:512:0:0:1:12:12:12:0~(uint64_t)(u / h->cut) * nb + FROM(u)~(uint64_t)(u / h->cut) * nb
staged~cut:32:4:2048:512:0:0:1:12:12:12:0~j->vtcm + FROM(u) * sc3_qk_act_bytes(h->mode, 256u)~j->vtcm
early~pad:64:4:1024:768:0:0:1:2:2:2:0:::704~|| (rc = meet(j, 3u)) != 0) return rc;~) return rc;
last~cut:32:4:2048:512:0:0:1:12:12:12:0~&j->met[4], 1u, memory_order_acq_rel) + 1u < NT~&j->met[4], 1u, memory_order_acq_rel) + 2u < NT
wide~cut:32:4:2048:512:0:0:1:12:12:12:0~if (h->xh) wide_blocks(h->x, h->xh, b0, b1);~;
rest~pad:64:4:1024:768:0:0:1:2:2:2:0:::704~= *(HVX_Vector *)(gu_of(j, e, 1) + i) = Q6_V_vzero();~= Q6_V_vzero();
first~pad:64:4:1024:768:0:0:1:2:2:2:0:::704~j->own > b * 256u ? j->own : b * 256u~(b + 1u) * 256u - 32u
L
); [ -z "$ONLY" ] || { echo "$r"; exit; }; sort <<< "$r"; f=$(grep -c ' seen$' <<< "$r"); echo "faults seen $f of 8"; [ "$f" = 8 ] && echo "MOEA FAULTS PASS" || { echo "MOEA FAULTS FAIL"; exit 1; }
