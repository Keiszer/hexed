#!/bin/bash
# df2/suite.sh: every case of run.sh that must hold, then planted faults that must FAIL. About half an hour on six cores. SIMDIR, WEIGHTS, SHORT, FEATURES as in run.sh.
H=$(cd "$(dirname "$0")" && pwd); S=${SIMDIR:?}; mkdir -p $S/long; [ -s $S/long.feat ] || python3 -I $H/long.py $FEATURES $S/long.feat; export JOBS=${JOBS:-6}
c="0:300:2:3:0 0:300:2:3:3 0:300:2:3:3:slow0 0:300:2:3:3:slow5 0:300:2:3:6:slow1 0:300:2:3:3:inf 0:300:0:3:3:nan 0:40:1:3:1 0:33:8:8:3 1:90:3:2:5 2:150:5:4:4"; CASES=$c bash $H/run.sh | tee $S/right.txt
SIMDIR=$S/long FEATURES=$S/long.feat CASES="0:2100:2:3:0 0:2049:3:3:4 0:2048:0:4:2 0:2047:1:2:6" bash $H/run.sh | tee -a $S/right.txt
LAYERS=5 CASES="0:300:3:8:0 3:200:0:5:2 4:77:1:7:7 5:250:2:6:3:slow7 2:120:16:2:6:feed" bash $H/run.sh | tee -a $S/right.txt; SIMDIR=$S/long FEATURES=$S/long.feat LAYERS=5 CASES="0:2100:8:5:5" bash $H/run.sh | tee -a $S/right.txt
c=; for f in side before factor angle gate causal slot zero back free here lost limit lists rows; do c="$c 0:300:2:3:3:$f"; done; CASES=$c bash $H/run.sh | tee $S/wrong.txt; LAYERS=3 CASES="0:300:2:3:3:stored 0:300:2:3:3:params" bash $H/run.sh | tee -a $S/wrong.txt
SIMDIR=$S/long FEATURES=$S/long.feat CASES=0:2100:2:3:0:oldest bash $H/run.sh | tee -a $S/wrong.txt
echo "DFLASH2 right: $(grep -c ' PASS ' $S/right.txt) of 21 pass; planted faults: $(grep -c ' FAIL ' $S/wrong.txt) of 18 seen"
