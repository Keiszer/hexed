#!/bin/bash
# lean-mutants.sh OUT MODEL ENGINE_BUILD SCORES: plants one fault after the other into a copy of the sources; lean-check.sh must then FAIL. OUT: a new folder, holds the copy. SCORES: b8.bin of lean-check.sh.
# A fault's name begins with the variant that has it
set -uo pipefail; mkdir -p "$1"; O=$(realpath "$1"); M=$(realpath "$2"); B=$(realpath "$3"); R=$(realpath "$4"); cd "$(dirname "$0")/../../.."; W=$PWD; bad=0; mkdir -p $O/w
G=cli/quasar/quasar_gen.c; D=candidate/engine/sc2/sc3_quasar_dev_main.c; P=candidate/engine/sc2/sc3_ple_host.c; H=candidate/engine/sc2/sc3_session_layout.h
m() { # name, file, text, its replacement
    [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]] || return; [ "$(cat $O/$1.ok 2>/dev/null)" = 1 ] && { echo "ok   $1 (before)"; return; }; [ -n "${PAUSE:-}" ] && [ -e "$PAUSE" ] && exit 77; mkdir -p $O/w; (cd $W && git ls-files -z cli candidate sim-test m2 | tar -c --null -T -) | tar -x -C $O/w
    python3 -I - "$O/w/$2" "$3" "$4" <<'P' || { echo "FAIL $1: cannot be planted"; bad=1; return; }
import sys
p, a, b = sys.argv[1:]; s = open(p).read(); assert s.count(a) == 1, s.count(a); open(p, 'w').write(s.replace(a, b))
P
    (cd $O/w && HEXED= TWO_TOK=1 PP_BATCH=1 S_LEAN=1 bash cli/quasar/test/mock-build.sh $O/bin $B) > $O/$1.build 2>&1 || { echo "FAIL $1: does not build"; bad=1; return; }
    REF=$R VARIANTS=${1%%-*} RESUME=1 BATCHES=8 bash $W/cli/quasar/test/lean-check.sh $O/bin $O/$1 $M > $O/$1.txt 2>&1; local r=$?; [ $r = 77 ] && exit 77; [ $r -le 1 ] || { echo "FAIL $1: ended with $r"; bad=1; return; }
    if [ $r = 0 ]; then echo "FAIL $1: not noticed"; bad=1; elif ! grep -qE '^FAIL (.* differs from |part|.*; part)' $O/$1.txt; then echo "FAIL $1: failed for another reason: $(tail -2 $O/$1.txt | tr '\n' ';')"; bad=1; else echo 1 > $O/$1.ok; echo "ok   $1: $(grep -m2 FAIL $O/$1.txt | cut -c1-110 | tr '\n' ';')"; fi; }
m packed-place $G "const size_t k = pos % pre.w; memcpy(raw" "const size_t k = pos % pre.w, k_ = k; if (rows_packed()) { if (sc3_ple_floats(&ple, pre.eng + (k_ ? k_ - 1 : 0) * pre_eng_bytes(), eng)) return -1; memcpy(raw, pre.emb + k * emb_row, emb_row); goto have; } memcpy(raw"
m packed-head $P "for (int h = 0; h < SC3_PLE_HEADS; h++, raw += t->row_bytes) for (size_t n = 0;" "for (int h = 0; h < SC3_PLE_HEADS; h++, raw += h == 3 ? 0 : t->row_bytes) for (size_t n = 0;"
m share-residual $D "if (i == n_ar && s_fd >= 0) {" "if (i == n_ar && s_fd >= 0 && !head_dir) {"
m start-bytes candidate/engine/sc2/sc3_quasar_load.c "if (g_rate > 0) pace(j);" "if (g_rate > 0 && i != 5) pace(j); else if (g_rate > 0) continue;"
m start-pause $D "if (before_open && before_open()) return 1;" "if (0) return 1;"
m start-late $D 'STEP("create the queue", -1, 0); if (dspqueue_create((int)dom, 0, 16384, 16384, NULL, NULL, NULL, &S.q)) return 1;' 'if (dspqueue_create((int)dom, 0, 16384, 16384, NULL, NULL, NULL, &S.q)) return 1; STEP("start the session: early", 0, 0); STEP("create the queue", -1, 0);'
m start-rest $G 'if (hg_wait("rest after the start of this part, seconds:", hg.rest)) {' 'if (0) {'
m start-touch cli/quasar/he_start.h "if (hg.due < t) hg.due = t; hg.due += (double)n / rate;" "if (hg.due < t) hg.due = t; hg.due += (double)n / rate / 2;"
m join-twice candidate/engine/sc2/sc3_area_join.h "ar[i] = p; jfd[i] = f + 1; made++;" "ar[i] = k == n_mat + 1 && asz[i] <= asz[ord[n_mat]] ? ar[ord[n_mat]] : p; jfd[i] = f + 1; made++;" # two areas of experts in one place
m lean-flag $D "H->ma_flags |= SC3_MA_FLAG_S_LEAN;" ";"
m lean-x $D "H->x_off -= s_cut();" ""
m lean-values $D "H->kv_v_off = SC3_S_LEAN_V;" "H->kv_v_off = SC3_S_LEAN_V + 4096u;"
echo "MUTANTS $([ $bad = 0 ] && echo PASS || echo FAIL)"; exit $bad
