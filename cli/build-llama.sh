#!/bin/bash
# build-llama.sh LLAMA_SRC OUT [JOBS]: the parts of llama.cpp b12977 that hexed links, for any ARMv8.2 processor with dot product (Snapdragon 8 Elite, X and X2): without SVE, which only the X2
# among these has, and without system functions newer than glibc 2.38. Afterwards LLAMA_BUILD=OUT/shared and LLAMA_STATIC=OUT/static in local.env. About five minutes.
set -euo pipefail; L=$(realpath "$1"); mkdir -p "$2"; O=$(realpath "$2"); J=${3:-4}; F=-fno-math-errno
C=(-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod "-DCMAKE_C_FLAGS=$F" "-DCMAKE_CXX_FLAGS=$F" -DGGML_CCACHE=OFF -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF)
cmake -S "$L" -B "$O/shared-build" "${C[@]}" -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_COMMON=OFF; cmake --build "$O/shared-build" -j "$J" --target ggml-cpu ggml-base
cmake -S "$L" -B "$O/static" "${C[@]}" -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_COMMON=ON; cmake --build "$O/static" -j "$J" --target llama-common llama ggml
mkdir -p "$O/shared/lib" "$O/shared/include"; cp -a "$O"/shared-build/bin/libggml-{cpu,base}.so* "$O/shared/lib/"; cp "$L"/ggml/include/*.h "$L"/include/*.h "$O/shared/include/"; echo "llama.cpp parts in $O"
