#!/bin/bash
# chat-build.sh OUT [OLD_TREE]: chat_tool; with OLD_TREE from that tree's sources, for comparisons. SANITIZE=1: with memory checks.
set -euo pipefail; cd "$(dirname "$0")/../../.."; O=${1:?}; T=${2:-$PWD}; mkdir -p "$O"; W=(-std=c++17 -O2 -w); L=(); if [[ ${SANITIZE:-0} == 1 ]]; then W=(-std=c++17 -O1 -g -w -fsanitize=address,undefined -fno-sanitize-recover=all); L=(-fsanitize=address,undefined); fi
V=(-I"$T/cli/shim" -I"$T/cli/vendor" -I"$T/cli/vendor/include" -I"$T/cli/quasar"); J=(-I"$T/cli/quasar/vendor-jinja" -I"$T/cli/quasar" -I"$T/cli/vendor/include"); p=()
cc() { local o=$1; shift; g++ "${W[@]}" "$@" -o "$O/$o.o" & p+=($!); if ((${#p[@]} >= ${JOBS:-3})); then wait "${p[0]}"; p=("${p[@]:1}"); fi; }
D=(); [[ $T == "$PWD" ]] || D=(-DOLD)
cc tool "${J[@]}" "${D[@]}" -c cli/quasar/test/chat_tool.cpp; cc he_chat "${J[@]}" -c "$T/cli/quasar/he_chat.cpp"; cc he_vocab "${V[@]}" -c "$T/cli/quasar/he_vocab.cpp"
for f in llama-vocab unicode unicode-data; do cc v-$f "${V[@]}" -c "$T/cli/vendor/$f.cpp"; done
for f in json unicode jinja/lexer jinja/parser jinja/runtime jinja/string jinja/value; do cc j-${f//\//-} "${J[@]}" -c "$T/cli/quasar/vendor-jinja/$f.cpp"; done
for x in "${p[@]}"; do wait "$x"; done; g++ "${L[@]}" -o "$O/chat_tool" "$O"/*.o
