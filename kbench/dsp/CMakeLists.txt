cmake_minimum_required(VERSION 3.22.2)
project(kb-htp C CXX ASM)

if (NOT DEFINED PREBUILT_LIB_DIR)
    set(PREBUILT_LIB_DIR "toolv21_v81")
endif()
include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)

set(E ${CMAKE_CURRENT_SOURCE_DIR}/../../candidate/engine)
include_directories(
    ${E}/sc2 ${E}/sc2/sc3_session_dsp ${E}/dsp
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/incs/stddef
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR})

add_library(kb-v81 SHARED
    ../kb_impl.c
    ${E}/sc2/sc3_session_dsp/sc3_quasar_kern.c
    ${E}/dsp/gemv_kernels.c
    ${E}/dsp/elem_hvx.c
    kb_iface_skel.c)

build_idl(../kb_iface.idl kb-v81)

target_compile_definitions(kb-v81 PRIVATE NDEBUG=1 FARF_HIGH=1 SC3_ALL_FORMATS=1)
if (SC3_TWO_TOK)
    target_compile_definitions(kb-v81 PRIVATE SC3_TWO_TOK=1)
endif()
install(TARGETS kb-v81)
set_source_files_properties(${E}/sc2/sc3_session_dsp/sc3_quasar_kern.c PROPERTIES COMPILE_OPTIONS "-fno-lto") # as in the engine
