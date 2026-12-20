# Optional correctness-test helpers; none are installed.
execute_process(COMMAND "${Python_EXECUTABLE}" -c "import Cython"
                RESULT_VARIABLE cython_status ERROR_QUIET)
if(NOT cython_status EQUAL 0)
    message(FATAL_ERROR "Euclidean kernel tests need a Python interpreter with Cython installed")
endif()

set(cython_c "${CMAKE_CURRENT_BINARY_DIR}/euclidean_cython.c")
add_custom_command(OUTPUT "${cython_c}"
    COMMAND "${Python_EXECUTABLE}" -m cython -3
            "${CMAKE_CURRENT_SOURCE_DIR}/examples/native_costs/euclidean/euclidean_cython.pyx"
            --output-file "${cython_c}"
    DEPENDS examples/native_costs/euclidean/euclidean_cython.pyx VERBATIM)
Python_add_library(euclidean_cython MODULE "${cython_c}")
foreach(target IN ITEMS euclidean_c euclidean_cpp euclidean_cython)
    set_target_properties(${target} PROPERTIES PREFIX "")
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(NOT MSVC)
        target_compile_options(${target} PRIVATE -O3 ${ARCH_COMPILE_FLAGS}
            -fno-math-errno -ffp-contract=fast -fno-omit-frame-pointer)
        # Match Highway's 512-bit vectors where supported, without fast-math.
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
            target_compile_options(${target} PRIVATE -mprefer-vector-width=512)
        endif()
        target_link_libraries(${target} PRIVATE m)
    endif()
endforeach()
nanobind_add_module(_euclidean_test tests/euclidean_kernel_bridge.cpp)
target_link_libraries(_euclidean_test PRIVATE ot_core)
if(NOT MSVC)
    target_compile_options(_euclidean_test PRIVATE -O3)
endif()
