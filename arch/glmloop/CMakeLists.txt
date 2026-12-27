if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(glmloop_arch LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()
# Target named glmloop_arch to avoid colliding with kernel plugin target glmloop.
rad_add_plugin(glmloop_arch architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/glmloop.cpp)
target_include_directories(glmloop_arch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
