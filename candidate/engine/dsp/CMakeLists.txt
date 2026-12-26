cmake_minimum_required(VERSION 3.22.2)
project(e1-htp C CXX ASM)

if (NOT DEFINED PREBUILT_LIB_DIR)
    set(PREBUILT_LIB_DIR "toolv21_v81")
endif()
include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)

include_directories(
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/incs/stddef
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR})

# M4-1: gemv_kernels.c (factored tiled_* copies from m2_impl.c;
# m2 untouched) is linked but not yet called by e1_impl -- compile/link
# proof only, no e1 behavior change. See gemv_kernels.h.
# M4-3: elem_hvx.c (W3-W6 elementwise, engine/dsp/elem_hvx.h) is linked
# into the same .so but uncalled by e1_impl -- compile/link proof only,
# no e1/m2 behavior change. Standalone verification lives in
# engine/elem_probe/ (explicit invoke only). See the harness logs (not published).
add_library(e1-v81 SHARED
    ../e1_impl.c
    gemv_kernels.c
    elem_hvx.c
    e1_iface_skel.c)

build_idl(../e1_iface.idl e1-v81)

target_compile_definitions(e1-v81 PRIVATE NDEBUG=1 FARF_HIGH=1)
install(TARGETS e1-v81)
