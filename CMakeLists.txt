cmake_minimum_required(VERSION 3.28.3)
project(fastestOT)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(FASTEST_OT_ENABLE_LARGE_TESTS
       "Register tests with instances of 20K x 40K and larger" OFF)

include(FetchContent)
include(GoogleTest)

find_package(Threads REQUIRED)
find_package(OpenMP QUIET)
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development
             OPTIONAL_COMPONENTS Development.SABIModule)

FetchContent_Declare(
        highway
        GIT_REPOSITORY https://github.com/google/highway.git
        GIT_TAG        1693ca7926ed12c5520623564e465cff97d93374
)

FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG        b66cffcd5f5d6ee34a4f96d57bf016d9a22cb023
)

FetchContent_Declare(
        emhash
        GIT_REPOSITORY https://github.com/ktprime/emhash.git
        GIT_TAG        6c816103e2233c35cdda4931673765e8b0867149
)

FetchContent_Declare(
        nanobind
        GIT_REPOSITORY https://github.com/wjakob/nanobind.git
        GIT_TAG        32304741c2b2e10ca4e813adbebcb4857f8913ef
)

# Optimization: HWY_ENABLE_EXAMPLES=OFF saves build time
set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)

# Google Test configuration
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(highway googletest emhash nanobind)

option(FASTEST_OT_ENABLE_PROFILING "Collect and print solver phase timings" OFF)
add_library(ot_core INTERFACE)
if(FASTEST_OT_ENABLE_PROFILING)
    target_compile_definitions(ot_core INTERFACE FASTEST_OT_ENABLE_PROFILING)
endif()
target_include_directories(ot_core INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/utils
        ${emhash_SOURCE_DIR}
)
target_link_libraries(ot_core INTERFACE hwy Threads::Threads)
target_compile_definitions(ot_core INTERFACE EMH_SAFE_HASH=1)


option(FASTEST_OT_NATIVE_TUNING
       "Use compile-time Highway dispatch and tune for the build CPU" OFF)

add_library(fastest_ot_simd STATIC src/simd_kernels.cc)
set_target_properties(fastest_ot_simd PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(fastest_ot_simd PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(fastest_ot_simd PRIVATE hwy)
target_link_libraries(ot_core INTERFACE fastest_ot_simd)

if(FASTEST_OT_NATIVE_TUNING)
    target_compile_definitions(fastest_ot_simd PRIVATE FASTEST_OT_STATIC_SIMD)
    if(MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
        set(FASTEST_OT_NATIVE_FLAG /arch:AVX2)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
        include(CheckCXXCompilerFlag)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
            check_cxx_compiler_flag("-mcpu=native" FASTEST_OT_HAS_NATIVE_CPU_FLAG)
            if(FASTEST_OT_HAS_NATIVE_CPU_FLAG)
                set(FASTEST_OT_NATIVE_FLAG -mcpu=native)
            endif()
        elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
            set(FASTEST_OT_NATIVE_FLAG -march=native)
        endif()
    endif()
    if(FASTEST_OT_NATIVE_FLAG)
        target_compile_options(ot_core INTERFACE ${FASTEST_OT_NATIVE_FLAG})
        target_compile_options(fastest_ot_simd PRIVATE ${FASTEST_OT_NATIVE_FLAG})
    endif()
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
    target_compile_options(ot_core INTERFACE
        -Wall -Wextra -fno-math-errno -fno-omit-frame-pointer
        $<$<CONFIG:RelWithDebInfo>:-g3>)
    target_compile_options(fastest_ot_simd PRIVATE -fno-math-errno)
endif()

# Enable testing and add test executable
enable_testing()

# Reference generator executable
add_executable(generate_test_references EXCLUDE_FROM_ALL
    tests/generate_test_references.cpp
)

target_link_libraries(generate_test_references PRIVATE ot_core)
target_include_directories(generate_test_references PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
add_custom_target(generate_test_data
    COMMAND generate_test_references
    DEPENDS generate_test_references
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Generating missing local test fixtures")

add_executable(fastestOT_test
    tests/network_simplex_test.cpp
    tests/basis_tree_test.cpp
    tests/cost_provider_test.cpp
    tests/dense_bipartite_layout_test.cpp
    tests/dense_network_simplex_test.cpp
    tests/entering_arc_search_test.cpp
    tests/simd_kernels_test.cpp
    tests/solver_runner_test.cpp
    tests/tree_arc_index_test.cpp
    tests/thread_pool_test.cpp
)

target_link_libraries(fastestOT_test PRIVATE ot_core gtest gtest_main)
if(OpenMP_CXX_FOUND)
    target_sources(fastestOT_test PRIVATE tests/bonneel_ot_test.cpp)
    target_link_libraries(fastestOT_test PRIVATE OpenMP::OpenMP_CXX)
endif()
target_include_directories(fastestOT_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
if(FASTEST_OT_ENABLE_LARGE_TESTS)
    target_compile_definitions(fastestOT_test PRIVATE FASTEST_OT_ENABLE_LARGE_TESTS)
    target_compile_definitions(generate_test_references PRIVATE FASTEST_OT_ENABLE_LARGE_TESTS)
endif()

# Apply optimization flags to test executables.
if(MSVC)
    target_compile_options(fastestOT_test PRIVATE /O2)
    target_compile_options(generate_test_references PRIVATE /O2)
else()
    target_compile_options(fastestOT_test PRIVATE -O3)
    target_compile_options(generate_test_references PRIVATE -O3 -Wall -Wextra)
endif()

# Register tests with CTest
gtest_discover_tests(fastestOT_test DISCOVERY_MODE PRE_TEST
                     WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

# Python bindings with nanobind
nanobind_add_module(_fastest_ot
    NOMINSIZE
    src/python_bindings.cpp
)
target_link_libraries(_fastest_ot PRIVATE ot_core)

# The Python package imports the extension at the wheel root.
install(TARGETS _fastest_ot LIBRARY DESTINATION . COMPONENT python
        RUNTIME DESTINATION . COMPONENT python)
install(FILES include/fastest_ot/cost_callback.h
        DESTINATION fastest_ot/include/fastest_ot COMPONENT python)

option(FASTEST_OT_BUILD_NATIVE_EXAMPLES "Build native callback example libraries" OFF)
option(FASTEST_OT_BUILD_EUCLIDEAN_TESTS
       "Build optional native/callback Euclidean correctness-test helpers" OFF)

if(FASTEST_OT_BUILD_NATIVE_EXAMPLES)
    add_library(levenshtein SHARED examples/native_costs/levenshtein.c)
    set_target_properties(levenshtein PROPERTIES PREFIX "" WINDOWS_EXPORT_ALL_SYMBOLS ON)
    target_include_directories(levenshtein PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
endif()
if(FASTEST_OT_BUILD_NATIVE_EXAMPLES OR FASTEST_OT_BUILD_EUCLIDEAN_TESTS)
    add_library(euclidean_c SHARED examples/native_costs/euclidean/euclidean.c)
    add_library(euclidean_cpp SHARED examples/native_costs/euclidean/euclidean.cpp)
    foreach(target IN ITEMS euclidean_c euclidean_cpp)
        set_target_properties(${target} PROPERTIES PREFIX "" WINDOWS_EXPORT_ALL_SYMBOLS ON)
        target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    endforeach()
endif()
if(FASTEST_OT_BUILD_EUCLIDEAN_TESTS)
    include(tests/euclidean_kernels.cmake)
endif()
