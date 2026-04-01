cmake_minimum_required(VERSION 3.24)

list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

project(TensorScriptPP VERSION 0.1.0 LANGUAGES CXX)

include(CTest)
include(cmake/CPM.cmake)

option(TENSORSCRIPTPP_BUILD_TESTS "Build unit tests" ON)
option(TENSORSCRIPTPP_BUILD_BENCH "Build benchmarks" ON)
option(TENSORSCRIPTPP_BUILD_WASM "Build the standalone WebAssembly module" ON)

set(TENSORSCRIPTPP_EIGEN_SOURCE_DIR
    ""
    CACHE PATH
    "Optional path to a local Eigen checkout")
set(TENSORSCRIPTPP_GTEST_SOURCE_DIR
    ""
    CACHE PATH
    "Optional path to a local googletest checkout")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(dev_helpers)

if(TENSORSCRIPTPP_EIGEN_SOURCE_DIR)
  set(_tsp_eigen_include "${TENSORSCRIPTPP_EIGEN_SOURCE_DIR}")
elseif(EXISTS "/home/marco/repos/eigen/Eigen")
  set(_tsp_eigen_include "/home/marco/repos/eigen")
endif()

if(_tsp_eigen_include)
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  set_target_properties(
    Eigen3::Eigen
    PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${_tsp_eigen_include}")
else()
  CPMAddPackage(
    NAME Eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG 3.4.0
    GIT_SHALLOW TRUE)
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  set_target_properties(
    Eigen3::Eigen
    PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${eigen_SOURCE_DIR}")
endif()

add_library(
  tensorscriptpp_obj
  OBJECT
  src/blas/dgemm.cpp
  src/lapack/lapack.cpp
  src/core/version.cpp
  src/backends/eigen/eigen_reference.cpp)

target_include_directories(
  tensorscriptpp_obj
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

target_link_libraries(tensorscriptpp_obj PUBLIC Eigen3::Eigen)

target_compile_definitions(
  tensorscriptpp_obj
  PRIVATE TENSORSCRIPTPP_VERSION="${PROJECT_VERSION}")
tensorscriptpp_enable_coverage(tensorscriptpp_obj)
tensorscriptpp_enable_sanitizers(tensorscriptpp_obj)

add_library(tensorscriptpp STATIC $<TARGET_OBJECTS:tensorscriptpp_obj>)
target_link_libraries(tensorscriptpp PUBLIC Eigen3::Eigen)
target_include_directories(
  tensorscriptpp
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(TENSORSCRIPTPP_BUILD_BENCH AND NOT EMSCRIPTEN)
  add_executable(tensorscriptpp_bench bench/benchmark.cpp)
  target_link_libraries(tensorscriptpp_bench PRIVATE tensorscriptpp)
  tensorscriptpp_enable_coverage(tensorscriptpp_bench)
  tensorscriptpp_enable_sanitizers(tensorscriptpp_bench)
endif()

if(TENSORSCRIPTPP_BUILD_TESTS)
  if(TENSORSCRIPTPP_GTEST_SOURCE_DIR)
    add_subdirectory("${TENSORSCRIPTPP_GTEST_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/_deps/gtest-build" EXCLUDE_FROM_ALL)
  elseif(EXISTS "/home/marco/repos/cmake-minimal/cmake-build-debug/_deps/googletest-src/CMakeLists.txt")
    add_subdirectory(
      "/home/marco/repos/cmake-minimal/cmake-build-debug/_deps/googletest-src"
      "${CMAKE_BINARY_DIR}/_deps/gtest-build"
      EXCLUDE_FROM_ALL)
  else()
    CPMAddPackage(
      NAME GTest
      GITHUB_REPOSITORY google/googletest
      VERSION 1.17.0
      OPTIONS "BUILD_GMOCK OFF" "INSTALL_GTEST OFF")
  endif()

  add_executable(tensorscriptpp_tests tests/api_test.cpp)
  target_link_libraries(
    tensorscriptpp_tests
    PRIVATE tensorscriptpp GTest::gtest_main)
  tensorscriptpp_enable_coverage(tensorscriptpp_tests)
  tensorscriptpp_enable_sanitizers(tensorscriptpp_tests)
  include(GoogleTest)
  gtest_discover_tests(tensorscriptpp_tests TEST_LIST tensorscriptpp_discovered_tests)
  if(tensorscriptpp_discovered_tests)
    set_tests_properties(
      ${tensorscriptpp_discovered_tests}
      PROPERTIES ENVIRONMENT "ASAN_OPTIONS=detect_leaks=0:halt_on_error=1;LSAN_OPTIONS=detect_leaks=0")
  endif()

  if(TARGET coverage AND TENSORSCRIPTPP_GCOVR_EXECUTABLE)
    add_custom_target(
      tensorscriptpp_coverage
      COMMAND ${CMAKE_COMMAND} -E rm -f
              ${CMAKE_BINARY_DIR}/CMakeFiles/tensorscriptpp_obj.dir/src/blas/dgemm.cpp.gcda
              ${CMAKE_BINARY_DIR}/CMakeFiles/tensorscriptpp_obj.dir/src/lapack/lapack.cpp.gcda
              ${CMAKE_BINARY_DIR}/CMakeFiles/tensorscriptpp_obj.dir/src/core/version.cpp.gcda
              ${CMAKE_BINARY_DIR}/CMakeFiles/tensorscriptpp_obj.dir/src/backends/eigen/eigen_reference.cpp.gcda
              ${CMAKE_BINARY_DIR}/CMakeFiles/tensorscriptpp_tests.dir/tests/api_test.cpp.gcda
      COMMAND ${CMAKE_CTEST_COMMAND} --test-dir ${CMAKE_BINARY_DIR} --output-on-failure
      COMMAND
        ${TENSORSCRIPTPP_GCOVR_EXECUTABLE}
        -r ${CMAKE_SOURCE_DIR}
        --filter "${CMAKE_SOURCE_DIR}/src/"
        --exclude ".*/_deps/.*"
        --exclude "/usr/.*"
        --exclude "${CMAKE_SOURCE_DIR}/tests/.*"
        --gcov-ignore-errors=no_working_dir_found
        --txt-metric line
        --txt
        ${CMAKE_BINARY_DIR}/coverage.txt
        --html-details
        ${CMAKE_BINARY_DIR}/coverage.html
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
      VERBATIM)
    add_dependencies(tensorscriptpp_coverage tensorscriptpp_tests)
    add_dependencies(coverage tensorscriptpp_coverage)
  endif()
endif()

if(TENSORSCRIPTPP_BUILD_WASM AND EMSCRIPTEN)
  function(tensorscriptpp_configure_wasm_target target output_name exported_symbols)
    target_link_libraries(${target} PRIVATE Eigen3::Eigen)
    target_include_directories(
      ${target}
      PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_target_properties(${target} PROPERTIES OUTPUT_NAME "${output_name}")
    target_link_options(
      ${target}
      PRIVATE
        "SHELL:-O3"
        "SHELL:-msimd128"
        "SHELL:--no-entry"
        "SHELL:-s STANDALONE_WASM=1"
        "SHELL:-s ALLOW_MEMORY_GROWTH=1"
        "SHELL:-s STACK_SIZE=1MB"
        "SHELL:-s EXPORTED_FUNCTIONS=${exported_symbols}"
        "SHELL:-s EXPORTED_RUNTIME_METHODS=[]")
    add_custom_command(
      TARGET ${target}
      POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_SOURCE_DIR}/ts/wasm
      COMMAND ${CMAKE_COMMAND} -E copy
              ${CMAKE_CURRENT_BINARY_DIR}/${output_name}.wasm
              ${CMAKE_SOURCE_DIR}/ts/wasm/${output_name}.wasm)
  endfunction()

  add_executable(
    tensorscriptpp_wasm
    src/wasm/tensorscriptpp_exports.cpp
    $<TARGET_OBJECTS:tensorscriptpp_obj>)
  tensorscriptpp_configure_wasm_target(
    tensorscriptpp_wasm
    "tensorscriptpp"
    "['_malloc','_free','_dgemm','_dgetrf','_dgetrs','_dgesv','_dpotrf','_tensorscriptpp_version']")

  add_executable(
    eigen_wasm
    src/wasm/eigen_exports.cpp
    src/backends/eigen/eigen_reference.cpp)
  target_compile_definitions(
    eigen_wasm
    PRIVATE
      EIGEN_DONT_VECTORIZE=1
      EIGEN_UNALIGNED_VECTORIZE=0)
  tensorscriptpp_configure_wasm_target(
    eigen_wasm
    "eigen"
    "['_malloc','_free','_dgemm','_tensorscriptpp_version']")
endif()
