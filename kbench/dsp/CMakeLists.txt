cmake_minimum_required(VERSION 3.22.2)
project(kb-htp C CXX ASM)

if (NOT DEFINED DSP_VERSION)
    set(DSP_VERSION v81)
endif()
if (NOT DEFINED PREBUILT_LIB_DIR)
    set(PREBUILT_LIB_DIR "toolv21_${DSP_VERSION}")
endif()
set(KB kb-${DSP_VERSION})
include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)

set(E ${CMAKE_CURRENT_SOURCE_DIR}/../../candidate/engine)
include_directories(
    ${E}/sc2 ${E}/sc2/sc3_session_dsp ${E}/dsp
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/incs/stddef
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR})

add_library(${KB} SHARED
    ../kb_impl.c
    ${E}/sc2/sc3_session_dsp/sc3_quasar_kern.c
    ${E}/dsp/gemv_kernels.c
    ${E}/dsp/elem_hvx.c
    kb_iface_skel.c)

build_idl(../kb_iface.idl ${KB})

target_compile_definitions(${KB} PRIVATE NDEBUG=1 FARF_HIGH=1 SC3_ALL_FORMATS=1)
if (SC3_TWO_TOK)
    target_compile_definitions(${KB} PRIVATE SC3_TWO_TOK=1)
endif()
option(FAST "The engine's fast loops: inputs in scalar registers, three tiers of IQ3" OFF)
if (FAST)
    target_compile_definitions(${KB} PRIVATE SC3_QWEN4_QUASAR=1 SC3_QK_SCALAR=1 SC3_IQ3_SCALAR=1 SC3_QK_ACT_FAST=1 SC3_QK_SWITCH=1 SC3_S_LEAN=1 SC3_TWO_STAGE=1)
endif()
install(TARGETS ${KB})
set_source_files_properties(${E}/sc2/sc3_session_dsp/sc3_quasar_kern.c PROPERTIES COMPILE_OPTIONS "-fno-lto") # as in the engine

if (DSP_VERSION STREQUAL "v73") # four vector units, and the loops split for one shift a packet, both as in the engine
    target_compile_definitions(${KB} PRIVATE KB_THREADS=4 SC3_LOOPS73=1 SC3_CHIP_NPU=1)
    target_compile_options(${KB} PRIVATE -include ${E}/dsp/sc3_chip_old.h)
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/v73)
    set(KB_LOOPS)
    foreach (f sc3_ib_loops sc3_iq2_bytes sc3_iq2_loops sc3_iq2_loops2 sc3_iq3_loops sc3_iq3_loops2 sc3_iq3s_loops)
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/v73/${f}.inc
            COMMAND ${CMAKE_COMMAND} -E env HEXAGON_SDK_ROOT=${HEXAGON_SDK_ROOT} python3 ${CMAKE_CURRENT_SOURCE_DIR}/../../sim-test/chip/split73.py ${E}/sc2/sc3_session_dsp/${f}.inc ${CMAKE_CURRENT_BINARY_DIR}/v73/${f}.inc
            DEPENDS ${E}/sc2/sc3_session_dsp/${f}.inc)
        list(APPEND KB_LOOPS ${CMAKE_CURRENT_BINARY_DIR}/v73/${f}.inc)
    endforeach()
    add_custom_target(kb_loops73 DEPENDS ${KB_LOOPS})
    add_dependencies(${KB} kb_loops73)
endif()
