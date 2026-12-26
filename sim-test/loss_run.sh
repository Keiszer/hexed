#!/bin/bash
# loss_run.sh WORK MODEL IDSFILE: what each rounding costs on a real text. WORK holds loss_ref, loss_head and emb.bin. Scores: WORK/NAME.bin
W=$1 M=$2 I=$(cat "$3"); N=$(tr , '\n' <<< "$I" | wc -l)
one() { RND=$2 KVQ=$3 NUDGE=$4 NTH_=2 IDS=$I $W/loss_ref $M 0 40 $N $W/$1.res $W/emb.bin > $W/$1.log 2>&1 && RND=$2 $W/loss_head $M $W/$1.res $W/$1.bin "$I" > $W/$1.head 2>&1; echo "$1 rc=$?"; }
one exact 0 0 0 & one nudged 0 0 1 & one cache 0 1 0 & one today 256 1 0 & one new 32 1 0 & wait
