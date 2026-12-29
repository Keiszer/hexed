#!/bin/bash
# dist.sh OUT ENGINE_BUILD [ENGINE_BUILD...]: puts together the folder with everything hexed needs to run, and nothing else: no source, tests or models.
# ENGINE_BUILD: a build of the shared engine library (SC3_UNIVERSAL=1); more of them for other NPUs (SC3_DSP=v79): the engine takes the one that fits. PORTABLE=1: refuse processor instructions that not every
# Snapdragon since the 8 Elite and X1 has, system functions newer than glibc 2.38, and paths of your home folder (PRIVATE_PATHS=1 lets those pass); needs LLAMA_BUILD and LLAMA_STATIC built with GGML_NATIVE=OFF (docs/development.md). WORK: where to compile. Folders of outside parts, in local.env or the environment:
# CDSPRPC_DIR (libcdsprpc), LLAMA_BUILD (llama.cpp b12977 installed, with lib/), LLAMA_SRC (its source), LLAMA_STATIC (a static build folder of it), FASTRPC_LICENSE (its licence file). Refuses an OUT that this script has not made.
# STEPS_BUILDS: builds with SC3_STEPS=1 as well (blanks between them), the first for the same NPU as ENGINE_BUILD: the universal loader for all models that are not Quasar's, in steps/. Without them hexed runs Quasar only.
# For this machine only: before giving it to others, read the terms of the Hexagon SDK; the libraries also hold paths of this machine.
set -euo pipefail; O=$(realpath -m "${1:?folder for the result}"); B=$(realpath "${2:?engine build}"); BUILDS=("$B"); for x in "${@:3}"; do BUILDS+=("$(realpath "$x")"); done; cd "$(dirname "$0")/../.."; : "${WORK:?folder to compile in}"
[[ ! -e $O || -f $O/VERSION ]] || { echo "dist: $O exists and was not made by this script"; exit 2; }
[[ -z $(git status --porcelain -uno) ]] || [[ ${DIRTY:-} == 1 ]] || { echo "dist: there are changes that are not committed (DIRTY=1 to go on)"; exit 2; }
for b in "${BUILDS[@]}"; do grep -qE '^SC3_UNIVERSAL:BOOL=(ON|1)$' "$b/dsp/CMakeCache.txt" || grep -q 'SC3_UNIVERSAL=1' "$b/dsp/CMakeCache.txt" || { echo "dist: $b is not a build of the shared library"; exit 2; }; done
SO=(); for b in "${BUILDS[@]}"; do f=("$b"/libsc3session-v*.so); [[ ${#f[@]} == 1 && -f ${f[0]} ]] || { echo "dist: one library expected in $b"; exit 2; }; for x in ${SO[@]+"${SO[@]}"}; do [[ ${x##*/} != "${f[0]##*/}" ]] || { echo "dist: ${x##*/} twice"; exit 2; }; done; SO+=("${f[0]}"); done
SB=(); SS=(); for x in ${STEPS_BUILDS:-}; do b=$(realpath "$x"); grep -qE '^SC3_STEPS:BOOL=(ON|1)$' "$b/dsp/CMakeCache.txt" || { echo "dist: $b was not built with SC3_STEPS=1"; exit 2; }; f=("$b"/libsc3session-v*.so); [[ ${#f[@]} == 1 && -f ${f[0]} ]] || { echo "dist: one library expected in $b"; exit 2; }; SB+=("$b"); SS+=("${f[0]}"); done
[[ ${#SS[@]} == 0 || ${SS[0]##*/} == "${SO[0]##*/}" ]] || { echo "dist: the first of STEPS_BUILDS is for another NPU than ENGINE_BUILD"; exit 2; }
# where the outside parts lie: from the environment or from local.env beside the source (an untracked file; HEXED_ENV names another)
E=${HEXED_ENV:-$PWD/local.env}; if [[ -f $E ]]; then set -a; . "$E"; set +a; fi
need() { local v; for v in "$@"; do [[ -n ${!v:-} ]] || { echo "dist: $v is not set (environment or $E)"; exit 2; }; done; }
need CDSPRPC_DIR LLAMA_BUILD LLAMA_SRC LLAMA_STATIC FASTRPC_LICENSE; RPC=$CDSPRPC_DIR; G=$LLAMA_BUILD/lib
LICENSE_FILE=${LICENSE_FILE:-LICENSE}; [[ -f $LICENSE_FILE ]] || { echo "dist: no LICENSE in the source (LICENSE_FILE names another)"; exit 2; }
bash cli/hexed/build.sh "$WORK/hexed" & a=$!; HEXED=1 RUN_LIBS='$ORIGIN/lib' bash cli/quasar/build-quasar.sh "$WORK/engine" "$B" & b=$!; wait $a; wait $b
# the program and its library agree on the work areas, and those differ between NPUs: every further build gets a program of its own, in vNN/. hexed-engine goes over to it (cli/dsp_chip.h)
EN=(); for ((i = 1; i < ${#BUILDS[@]}; i++)); do v=${SO[i]##*-}; v=${v%.so}; HEXED=1 RUN_LIBS='$ORIGIN/../lib' bash cli/quasar/build-quasar.sh "$WORK/engine-$v" "${BUILDS[i]}"; EN+=("$v"); done
SD=(); for ((i = 0; i < ${#SB[@]}; i++)); do v=${SS[i]##*-}; v=${v%.so}; d=steps; r=../lib; [[ $i == 0 ]] || { d=steps/$v; r=../../lib; }; HEXED=1 RUN_LIBS="\$ORIGIN/$r" bash cli/steps/build-steps.sh "$WORK/steps-$v" "${SB[i]}"; SD+=("$d"); done
bash cli/hexed/build-brew.sh "$WORK/hexed" "$LLAMA_SRC" "$LLAMA_STATIC"
N=$(mktemp -d "$(dirname "$O")/.hexed-dist.XXXXXX"); trap 'rm -rf -- "${N:?}"' EXIT; mkdir "$N"/{lib,docs,licences,extras}; install -m 755 cli/hexed/extras/npu-power.sh "$N/extras/"; mkdir -m 700 "$N/configs" # hexed keeps its settings there
install -m 755 "$WORK/hexed"/hexed{,-summon,-brew} "$WORK/engine/hexed-engine" "$N/"; strip --strip-debug "$N"/hexed{,-summon,-brew,-engine}; install -m 644 "${SO[0]}" "$N/"
XP=(); for ((i = 1; i < ${#BUILDS[@]}; i++)); do v=${EN[i-1]}; mkdir "$N/$v"; install -m 755 "$WORK/engine-$v/hexed-engine" "$N/$v/"; strip --strip-debug "$N/$v/hexed-engine"; install -m 644 "${SO[i]}" "$N/$v/"; XP+=("$N/$v/hexed-engine"); done
for ((i = 0; i < ${#SB[@]}; i++)); do v=${SS[i]##*-}; v=${v%.so}; d=$N/${SD[i]}; mkdir "$d"; install -m 755 "$WORK/steps-$v/hexed-engine" "$d/"; strip --strip-debug "$d/hexed-engine"; install -m 644 "${SS[i]}" "$d/"; XP+=("$d/hexed-engine"); done
for f in "$RPC/libcdsprpc.so.1" "$G/libggml-cpu.so.1" "$G/libggml-base.so.1"; do install -m 644 "$(realpath "$f")" "$N/lib/$(basename "$f")"; strip --strip-debug "$N/lib/$(basename "$f")"; done
install -m 644 docs/config.md docs/here.md docs/drafting.md "$N/docs/"; install -m 644 cli/hexed/dist-README.md "$N/README.md"; install -m 644 "$LICENSE_FILE" "$N/licences/hexed.txt"
install -m 644 cli/vendor/LICENSE.llama.cpp "$N/licences/llama.cpp.txt"; install -m 644 "$LLAMA_SRC/licenses/LICENSE-jsonhpp" "$N/licences/json.txt"
install -m 644 "$FASTRPC_LICENSE" "$N/licences/fastrpc.txt"
chmod 755 "$N" "$N"/{lib,docs,licences,extras}; for v in ${EN[@]+"${EN[@]}"} ${SD[@]+"${SD[@]}"}; do chmod 755 "$N/$v"; done
# every library must be found inside the folder or in the system
bad=$(ldd "$N"/hexed{,-summon,-brew,-engine} ${XP[@]+"${XP[@]}"} | grep -E 'not found|/home/' | grep -v "$N/" || true); [[ -z $bad ]] || { echo "dist: libraries from outside:"; echo "$bad"; exit 1; }
if [[ ${PORTABLE:-} == 1 ]]; then
  own=$(grep -rlaF -e "$HOME" -e "/home/$(id -un)" -- "$N" || true); [[ -z $own ]] || { echo "dist: these files name your home folder; build under another path before you pass them on:"; echo "$own"; [[ ${PRIVATE_PATHS:-} == 1 ]] || exit 1; }
  for f in "$N"/hexed{,-summon,-brew,-engine} ${XP[@]+"${XP[@]}"} "$N"/lib/*; do
    odd=$(readelf -d "$f" | grep NEEDED | grep -oE '\[.*\]' | tr -d '[]' | grep -vxE 'ld-linux-aarch64\.so\.1|lib(c|m|gcc_s|stdc\+\+|gomp|curl|yaml-0|bsd|cdsprpc|ggml-(cpu|base))\.so\.[0-9]+' | tr '\n' ' ' || true); [[ -z $odd ]] || { echo "dist: ${f##*/} needs $odd: not in the list of packages in docs/setup.md"; exit 1; }
    new=$(objdump -T "$f" | grep -oE 'GLIBC_2\.[0-9]+' | sort -Vu | awk -F. '$2 > 38' | tr '\n' ' '); sve=$(objdump -d --no-show-raw-insn "$f" | grep -cE '\b(z[0-9]+\.[bhsd]|smstart|[su]mmla|usmmla|bfdot|bfmmla)\b' || true)
    [[ -z $new && $sve == 0 ]] || { echo "dist: ${f##*/} is not portable: $sve special instructions, system functions of ${new:-none}"; exit 1; }; done; fi
{ "$N/hexed" version | head -1; echo "source: $(git rev-parse HEAD)"; for x in "${SO[@]}"; do echo "engine library ${x##*/}: $(sha256sum < "$x" | cut -c1-64)"; done; for ((i = 0; i < ${#SS[@]}; i++)); do echo "engine library ${SD[i]}/${SS[i]##*/}: $(sha256sum < "${SS[i]}" | cut -c1-64)"; done; echo "made: $(date '+%F %T')"; } > "$N/VERSION"
(cd "$N" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
# the old folder goes only when the new one is complete; the settings in it stay
if [[ -d $O/configs ]]; then cp -a "$O/configs/." "$N/configs/"; fi
if [[ -e $O ]]; then mv "$O" "$N.old"; fi; mv "$N" "$O"; trap - EXIT; if [[ -e $N.old ]]; then rm -rf -- "${N:?}.old"; fi
echo "$O:"; du -sh "$O" | cut -f1; cat "$O/VERSION"
