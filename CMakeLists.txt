cmake_minimum_required(VERSION 3.20)
project(denseoz VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Emulated FP64 with the Ozaki-II scheme needs cuBLAS 13.7
if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.4)
    message(FATAL_ERROR "DenseOz needs CUDA 13.4 or later (found ${CMAKE_CUDA_COMPILER_VERSION})")
endif()
# The oldest architecture CUDA 13 supports runs on all newer GPUs. project() fills in the compiler's
# default, so test whether the caller chose one.
if(NOT DEFINED CACHE{CMAKE_CUDA_ARCHITECTURES} OR DENSEOZ_DEFAULT_CUDA_ARCH)
    set(DENSEOZ_DEFAULT_CUDA_ARCH ON CACHE INTERNAL "")
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()
message(STATUS "denseoz: CUDA architectures ${CMAKE_CUDA_ARCHITECTURES}")

find_package(CUDAToolkit REQUIRED)

add_library(denseoz SHARED src/handle.cpp src/engine.cu src/level3.cpp src/cholesky.cpp)
target_include_directories(denseoz PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                          $<INSTALL_INTERFACE:include>
                                   PRIVATE src)
target_link_libraries(denseoz PUBLIC CUDA::cudart CUDA::cublas PRIVATE CUDA::cublasLt CUDA::cusolver)

if(SKBUILD)  # pip install
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_denseoz_C denseoz/_ext.cpp)
    target_link_libraries(_denseoz_C PRIVATE denseoz)
    set_target_properties(_denseoz_C PROPERTIES INSTALL_RPATH "$ORIGIN" BUILD_WITH_INSTALL_RPATH TRUE)
    install(TARGETS denseoz _denseoz_C DESTINATION denseoz)
else()
    install(TARGETS denseoz DESTINATION lib)
    install(FILES include/denseoz.h DESTINATION include)
    option(DENSEOZ_BUILD_TESTS "Build the C++ tests and the benchmark" ON)
    if(DENSEOZ_BUILD_TESTS)
        enable_testing()
        add_executable(test_denseoz tests/test_denseoz.cu)
        target_link_libraries(test_denseoz PRIVATE denseoz CUDA::cusolver)
        foreach(r symm syr2k trmm potrf potrs trtri potri api)
            add_test(NAME ${r} COMMAND test_denseoz ${r} quick)
        endforeach()
        add_executable(bench_denseoz bench/bench_denseoz.cu)
        target_link_libraries(bench_denseoz PRIVATE denseoz CUDA::cusolver CUDA::nvml)
    endif()
endif()
