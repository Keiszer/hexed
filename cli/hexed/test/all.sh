#!/bin/bash
# all.sh BUILD MODEL...: every test of hexed that needs no DSP, side by side; about a minute. BUILD as made by build.sh. Models give vocabularies and templates.
# With HERE=1 also hexed here with the installed Pi-Bolt (a minute more; needs bwrap and tmux), and with
# PLAIN_PI=FOLDER/node_modules plain Pi, too: npm install --ignore-scripts --prefix FOLDER @earendil-works/pi-coding-agent
# With LLAMA and LLAMA_BUILD also the sampler against llama.cpp; with PYTHON (one that has jinja2) also the prompts against Python's Jinja.
set -uo pipefail; cd "$(dirname "$0")/../../.."; B=$(realpath "$1"); shift; T=$(mktemp -d); trap 'rm -rf -- "${T:?}"' EXIT; n=0
run() { n=$((n + 1)); { "${@:2}"; echo "end $?"; } > "$T/$n-$1" 2>&1 & }
D=("$B"/{he_chat,he_vocab,v-llama-vocab,v-unicode,v-unicode-data,j-json,j-unicode,j-jinja-lexer,j-jinja-parser,j-jinja-runtime,j-jinja-string,j-jinja-value}.o); X=${CXXFLAGS:-}
g++ -std=c++17 -O1 -w $X -Icli/quasar/vendor-jinja -Icli/quasar -Icli/vendor/include cli/quasar/test/chat_tool.cpp "${D[@]}" -o "$T/chat_tool" & g++ -std=c++17 -O1 -w $X -Icli/hexed -Icli/quasar/vendor-jinja cli/hexed/test/answer_test.cpp "$B/answer.o" "${D[@]}" -o "$T/answer_test" & wait
g++ -std=c++17 -O1 -w $X -Icli/hexed -Icli/quasar/vendor-jinja cli/hexed/test/web_test.cpp "$B"/{sandbox,settings}.o -lpthread -o "$T/web_test" && run web "$T/web_test"
[[ ${HERE:-0} == 1 ]] && run here python3 -B cli/hexed/test/here_test.py "$B" "$@"
g++ -std=c++17 -O1 -w $X -Icli/hexed -isystem cli/quasar/vendor-jinja cli/hexed/test/text_test.cpp "$B/sandbox.o" -lpthread -o "$T/text_test" && run text "$T/text_test"
g++ -std=c++17 -O2 $X cli/hexed/test/sha_test.cpp -o "$T/sha_test" && run sha python3 -B cli/hexed/test/sha_test.py "$T/sha_test"
run summon python3 -B cli/hexed/test/hub_test.py "$B"
[[ -z ${LLAMA_BUILD:-} || ! -x $B/hexed-brew ]] || run brew "${PYTHON:-python3}" -B cli/hexed/test/brew_test.py "$B" "$LLAMA_BUILD/bin/llama-quantize" "$LLAMA/gguf-py" ${F16_MODEL:-}
[[ -z ${LLAMA:-} || ! -x $B/hexed-brew ]] || run drafter "${PYTHON:-python3}" -B cli/hexed/test/drafter_test.py "$B" "$LLAMA/gguf-py"
run cli python3 -B cli/hexed/test/cli_test.py "$B/hexed"; run page python3 -B cli/hexed/test/config_page.py "$B/hexed"; run server python3 -B cli/hexed/test/server_test.py "$B" "$1"
for m in "$@"; do run safety python3 -B cli/quasar/test/chat_safety.py "$T/chat_tool" - "$m"; run answer "$T/answer_test" "$m"; done
[[ -n ${PYTHON:-} ]] && run jinja "$PYTHON" -B cli/quasar/test/chat_jinja.py "$T/chat_tool" "$@"
if [[ -n ${LLAMA:-} ]]; then bash cli/hexed/test/sampler-build.sh "$T" && run sampler "$T/sampler_test"; fi
wait; bad=0; for f in $(ls "$T" | grep -E '^[0-9]+-' | sort -n); do echo "== ${f#*-}"; grep -v '^end ' "$T/$f" | cut -c1-700 | tail -12; grep -qx 'end 0' "$T/$f" || { bad=1; echo "   DID NOT PASS"; }; done; (( bad )) && echo "NOT ALL PASS" || echo "ALL PASS"; exit $bad
