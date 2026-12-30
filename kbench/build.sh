#!/bin/bash
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/hexed-env.sh"; need HEXAGON_SDK_ROOT CDSPRPC_DIR GGML_SRC
# build.sh OUTDIR [host]: the DSP library and the host program; "host" builds only the host program. Compile flags of sc3_quasar_kern.c are the engine's.
set -euo pipefail; O=$1; H=$(cd "$(dirname "$0")" && pwd); mkdir -p "$O"; O=$(cd "$O" && pwd); export HEXAGON_SDK_ROOT=$HEXAGON_SDK_ROOT QEMU_LD_PREFIX=$FEX_MNT; export HEXAGON_TOOLS_ROOT=$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04; mountpoint -q $QEMU_LD_PREFIX
printf '#!/bin/sh\nexec /usr/sbin/FEXInterpreter %s/Tools/bin/ld.eld "$@"\n' "$HEXAGON_TOOLS_ROOT" > "$O/ld"; chmod +x "$O/ld"
cmake -S "$H/dsp" -B "$O/dsp" -DCMAKE_TOOLCHAIN_FILE="$H/dsp/cmake-toolchain.cmake" -DCMAKE_BUILD_TYPE=Release -DHEXAGON_SDK_ROOT="$HEXAGON_SDK_ROOT" -DHEXAGON_TOOLS_ROOT="$HEXAGON_TOOLS_ROOT" -DDSP_VERSION=v81 ${TWO:+-DSC3_TWO_TOK=1} -DPREBUILT_LIB_DIR=toolv21_v81 -DCMAKE_SHARED_LINKER_FLAGS="--ld-path=$O/ld" > "$O/cmake.log" 2>&1
cmake --build "$O/dsp" -j ${JOBS:-4} >> "$O/cmake.log" 2>&1; cp "$O/dsp/libkb-v81.so" "$O/"
gcc -O2 -Wall -I "$O/dsp" -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" -o "$O/kbench" "$H/kbench.c" "$O/dsp/kb_iface_stub.c" -L"$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm
gcc -O2 -Wall -I "$O/dsp" -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" -o "$O/kbench3" "$H/kbench3.c" "$O/dsp/kb_iface_stub.c" -L"$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm
gcc -O2 -Wall -I "$O/dsp" -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" -o "$O/kbench4" "$H/kbench4.c" "$O/dsp/kb_iface_stub.c" -L"$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm
[ -z "${TWO:-}" ] || gcc -O2 -Wall -I "$O/dsp" -I "$HEXAGON_SDK_ROOT/incs" -I "$HEXAGON_SDK_ROOT/incs/stddef" -o "$O/kbench2" "$H/kbench2.c" "$O/dsp/kb_iface_stub.c" -L"$CDSPRPC_DIR" -l:libcdsprpc.so -Wl,-rpath,"$CDSPRPC_DIR" -ldl -lpthread -lm
G=$GGML_SRC; E=$H/../candidate/engine/sc2; gcc -O2 -w -I $G/include -I $G/src -I "$E" -o "$O/ref" "$H/../sim-test/qk/qk_ref.c" "$E"/{sc3_repack,sc2_loader}.c "$H/../m2/ggml_stubs.c" $G/src/ggml-quants.c -lm -lpthread
