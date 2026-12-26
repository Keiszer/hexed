cmake_minimum_required(VERSION 3.22.2)
project(engine-sc2-htp C CXX ASM)

if (NOT DEFINED PREBUILT_LIB_DIR)
    set(PREBUILT_LIB_DIR "toolv21_v81")
endif()
include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)

include_directories(
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/incs/stddef
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../dsp
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR})

# S-C2 engine PD (N-layer): session/transport + N-layer synthetic graph calling the
# factored gemv_kernels_run_tiled (first engine caller) and the W3/W6
# in-body folds. Links the production factored kernels + elementwise
# kernels; e1-v81 (engine/dsp/CMakeLists.txt) is a separate target and
# keeps its shipped behavior (the S-C1 kernel edits are resid_mode==0
# byte-identical by construction).
# Cal-only variant (SC2_CAL_DIMS=ON): same sources, bounded combined
# shape via compile definitions, distinct artifact name. The default
# target/artifacts are untouched when the option is off.
if (SC2_CAL_DIMS)
    set(SC2_DSP_TARGET engine-sc2-cal-v81)
else()
    set(SC2_DSP_TARGET engine-sc2-v81)
endif()

add_library(${SC2_DSP_TARGET} SHARED
    ../sc2_impl.c
    ../../dsp/gemv_kernels.c
    ../../dsp/elem_hvx.c
    engine_iface_skel.c)

build_idl(../engine_iface.idl ${SC2_DSP_TARGET})

target_compile_definitions(${SC2_DSP_TARGET} PRIVATE NDEBUG=1 FARF_HIGH=1)
# A0-cache NEGCTRL variants (disposable must-fail builds only; unset =
# normal build, byte-identical behavior). Runner builds these into
# separate dirs/artifacts (libengine-sc2-nc{1,2}-v81.so).
if (DEFINED SC2_A0_CACHE_NEGCTRL)
    target_compile_definitions(${SC2_DSP_TARGET} PRIVATE SC2_A0_CACHE_NEGCTRL=${SC2_A0_CACHE_NEGCTRL})
endif()
# VT-UP1D NEGCTRL variants (disposable must-fail builds only; unset =
# normal build, byte-identical behavior). Runner builds these into
# separate dirs/artifacts (libengine-sc2-vtoutnc{1,2,3}-v81.so):
# 1=producer-skip poison, 2=capture-drain skip, 3=strip rotate.
if (DEFINED SC2_A0_VTOUT_NEGCTRL)
    target_compile_definitions(${SC2_DSP_TARGET} PRIVATE SC2_A0_VTOUT_NEGCTRL=${SC2_A0_VTOUT_NEGCTRL})
endif()
# DEFER-UP1 NEGCTRL variants (disposable must-fail builds only; unset =
# normal build, byte-identical behavior). Runner builds these into
# separate dirs/artifacts (libengine-sc2-defernc{1,2,3}-v81.so):
# 1=producer-skip poison, 2=batch-skip, 3=slot-rotate.
if (DEFINED SC2_A0_DEFER_NEGCTRL)
    target_compile_definitions(${SC2_DSP_TARGET} PRIVATE SC2_A0_DEFER_NEGCTRL=${SC2_A0_DEFER_NEGCTRL})
endif()
# A0-PRIV-R1 bench variants (disposable measurement builds only;
# unset = production byte-identical behavior/ABI). Runner builds
# these into separate dirs/artifacts (libengine-sc2-privbench*.so).
if (DEFINED SC2_A0_PRIV_BENCH)
    target_compile_definitions(${SC2_DSP_TARGET} PRIVATE SC2_A0_PRIV_BENCH=1)
endif()
if (DEFINED SC2_A0_PRIV_NEGCTRL)
    target_compile_definitions(${SC2_DSP_TARGET} PRIVATE SC2_A0_PRIV_NEGCTRL=${SC2_A0_PRIV_NEGCTRL})
endif()
if (DEFINED SC2_A0_PRIV_SIM_FAIL)
    target_compile_definitions(${SC2_DSP_TARGET} PRIVATE SC2_A0_PRIV_SIM_FAIL=${SC2_A0_PRIV_SIM_FAIL})
endif()
if (SC2_CAL_DIMS)
    target_compile_definitions(${SC2_DSP_TARGET} PRIVATE
        SC2_CAL_SHAPE=1
        SC2_D_MODEL=2048 SC2_N_HEAD=16 SC2_N_KV_HEAD=8 SC2_HEAD_DIM=128
        SC2_FFN_DIM=2048 SC2_VOCAB=4096 SC2_SEQ_MAX=64)
endif()
install(TARGETS ${SC2_DSP_TARGET})
