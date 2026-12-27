# glmloop -- GLM-5.4 (GlmLoop) kernel plugin beside libr4d.
#
# Provides the loop-specific ops (glm_loop_mla_attn1, glm_loop_mla_attn2, glm_loop_kv_store,
# glm_loop_gate, glm_loop_blend) and DFlash2's head_dim=64 gqa=8 paged attention row.
# Device sources are gfx12 code; without a gfx12 target, only the host reference rows are built.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(glmloop LANGUAGES CXX)
  find_package(radiance REQUIRED)
  if(RAD_HIP_FOUND)
    enable_language(HIP)
  endif()
  rad_plugin_defaults()
endif()

set(GLMLOOP_COMMON
    ${CMAKE_CURRENT_SOURCE_DIR}/glmloop.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ref_glmloop.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/exports.cpp)

if(RAD_HIP_FOUND)
  rad_plugin_gpu_targets(GLMLOOP_GPU_TARGETS "^gfx12")
endif()
if(NOT RAD_HIP_FOUND OR NOT GLMLOOP_GPU_TARGETS)
  message(STATUS "glmloop: no device build for gfx12 here -- only the host reference is built")
  rad_add_plugin(glmloop kernels SOURCES ${GLMLOOP_COMMON})
else()
  get_property(glmloop_langs GLOBAL PROPERTY ENABLED_LANGUAGES)
  if(NOT "HIP" IN_LIST glmloop_langs)
    message(FATAL_ERROR "glmloop: HIP_SOURCES need `enable_language(HIP)` in this project.")
  endif()
  rad_add_plugin(glmloop kernels SOURCES ${GLMLOOP_COMMON}
                 HIP_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/glmloop.hip
                 GPU_TARGETS ${GLMLOOP_GPU_TARGETS})
  string(JOIN "," GLMLOOP_BUILD_TARGET ${GLMLOOP_GPU_TARGETS})
  target_compile_definitions(glmloop PRIVATE GLMLOOP_WITH_DEVICE=1
                             GLMLOOP_BUILD_TARGET="${GLMLOOP_BUILD_TARGET}")
endif()

target_include_directories(glmloop PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# Keep host reference rounding aligned with device kernels.
target_compile_options(glmloop PRIVATE -ffp-contract=off)
