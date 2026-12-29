#!/bin/bash
# build.sh OUT: the program hexed, and fake_engine for tests. SANITIZE=1: with address and undefined-behaviour checks, SANITIZE=thread: with
# checks between threads. JOBS: compilers at a time (4).
set -euo pipefail; cd "$(dirname "$0")/../.."; O=${1:?folder for the result}; mkdir -p "$O"
W=(-O2 -g1 -Wall -Wextra -Wshadow -fstack-protector-strong -fPIE -D_FORTIFY_SOURCE=3 -D_GLIBCXX_ASSERTIONS); L=(-pie -Wl,-z,relro,-z,now)
case ${SANITIZE:-0} in 1) W=(-O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all); L=(-fsanitize=address,undefined);; thread) W=(-O1 -g -fsanitize=thread); L=(-fsanitize=thread);; esac
V=$(git describe --always --dirty 2>/dev/null || echo unknown); p=()
# compiles only what is older than its source or a header of this program
new=$(ls -t cli/hexed/*.h cli/quasar/he_*.h cli/model_info.h | head -1)
cc() { local o=$O/$1.o f=$2; shift 2; [[ $o -nt $f && $o -nt $new && $f != *main.cpp ]] && return; "$@" "${W[@]}" -c "$f" -o "$o" & p+=($!); if ((${#p[@]} >= ${JOBS:-4})); then wait "${p[0]}"; p=("${p[@]:1}"); fi; }
# the panel for Pi is part of the program
{ echo 'static const char PANEL_TEXT[] = R"hexedpanel('"$(cat cli/hexed/panel.ts)"; echo ')hexedpanel";'; } > "$O/panel.inc.new"; cmp -s "$O/panel.inc.new" "$O/panel.inc" || { mv "$O/panel.inc.new" "$O/panel.inc"; rm -f "$O/harness.o"; }; rm -f "$O/panel.inc.new"
C=(g++ -std=c++17); H=(-Icli/hexed -I"$O" -isystem cli/quasar/vendor-jinja); J=(-Icli/quasar/vendor-jinja -Icli/quasar -Icli/vendor/include -w); T=(-Icli/shim -Icli/vendor -Icli/vendor/include -Icli/quasar -w)
for f in settings engine_ask model_file sampler answer http service api sandbox own_pi sidebar harness server main; do cc $f cli/hexed/$f.cpp "${C[@]}" "${H[@]}" -DHEXED_VERSION="\"$V\""; done
cc hub cli/hexed/hub.cpp "${C[@]}" "${H[@]}"; cc summon cli/hexed/summon.cpp "${C[@]}" "${H[@]}"; cc fake_engine cli/hexed/test/fake_engine.cpp "${C[@]}" "${H[@]}"; cc model_info cli/model_info.c gcc -std=gnu11 -w
cc he_chat cli/quasar/he_chat.cpp "${C[@]}" "${J[@]}"; cc he_vocab cli/quasar/he_vocab.cpp "${C[@]}" "${T[@]}"; for f in llama-vocab unicode unicode-data; do cc v-$f cli/vendor/$f.cpp "${C[@]}" "${T[@]}"; done
for f in json unicode jinja/lexer jinja/parser jinja/runtime jinja/string jinja/value; do cc j-${f//\//-} cli/quasar/vendor-jinja/$f.cpp "${C[@]}" "${J[@]}"; done
for x in "${p[@]}"; do wait "$x"; done
VO=("$O"/{he_vocab,v-llama-vocab,v-unicode,v-unicode-data}.o); JO=("$O"/j-{json,unicode,jinja-lexer,jinja-parser,jinja-runtime,jinja-string,jinja-value}.o)
g++ "${L[@]}" -o "$O/hexed" "$O"/{settings,engine_ask,model_file,sampler,answer,http,service,api,sandbox,own_pi,sidebar,harness,server,main,model_info,he_chat}.o "${VO[@]}" "${JO[@]}" -lpthread
g++ "${L[@]}" -o "$O/hexed-summon" "$O"/{summon,hub,engine_ask,settings,sandbox,model_info}.o -lcurl -lpthread # hexed-brew: build-brew.sh
g++ "${L[@]}" -o "$O/fake_engine" "$O"/{fake_engine,model_info}.o "${VO[@]}" -lpthread
