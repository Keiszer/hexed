# Third-party code

## llama.cpp / ggml (MIT)
Copyright (c) 2023-2026 The ggml authors. Full text: `cli/vendor/LICENSE.llama.cpp`.
Used in: `cli/vendor/`, `cli/quasar/vendor-jinja/` (jinja, json, unicode), `cli/shim/llama-arch.h` (generated from
llama.cpp), parts of `he_vocab.cpp`; code and tables adapted from ggml and ggml-hexagon in the DSP sources
(DMA ring, quantization tables and laws) and in the `cmake-toolchain.cmake` files. Those files say so in their
first line.

## JSON for Modern C++ (MIT)
`cli/quasar/vendor-jinja/nlohmann/json.hpp`. Copyright (c) 2013-2025 Niels Lohmann. The notices in the file also
name Bjoern Hoehrmann, Florian Loitsch, Evan Nemerson and The Abseil Authors (a part from Abseil, Apache-2.0).

## Not included here, needed to build
Hexagon SDK and tools (Qualcomm's terms); fastrpc (Qualcomm, BSD-3-Clause); llama.cpp libraries (MIT).
