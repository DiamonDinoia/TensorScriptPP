include_guard(GLOBAL)

option(TENSORSCRIPTPP_ENABLE_COVERAGE
       "Enable code coverage instrumentation for TensorScript++ and tests"
       OFF)
option(TENSORSCRIPTPP_ENABLE_SANITIZERS
       "Master switch to enable sanitizers"
       OFF)
option(TENSORSCRIPTPP_ENABLE_ASAN
       "Enable AddressSanitizer"
       ${TENSORSCRIPTPP_ENABLE_SANITIZERS})
option(TENSORSCRIPTPP_ENABLE_UBSAN
       "Enable UndefinedBehaviorSanitizer"
       ${TENSORSCRIPTPP_ENABLE_SANITIZERS})

function(tensorscriptpp_enable_coverage target)
  if(NOT TENSORSCRIPTPP_ENABLE_COVERAGE)
    return()
  endif()
  if(NOT TARGET "${target}")
    message(FATAL_ERROR "tensorscriptpp_enable_coverage called with non-existent target '${target}'")
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options("${target}" PRIVATE -O0 -g --coverage)
    target_link_options("${target}" PRIVATE --coverage)
  endif()
endfunction()

function(tensorscriptpp_enable_sanitizers target)
  if(NOT TARGET "${target}")
    message(FATAL_ERROR "tensorscriptpp_enable_sanitizers called with non-existent target '${target}'")
  endif()
  if(NOT (TENSORSCRIPTPP_ENABLE_ASAN OR TENSORSCRIPTPP_ENABLE_UBSAN))
    return()
  endif()
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    message(WARNING "Sanitizers requested, but compiler '${CMAKE_CXX_COMPILER_ID}' is not supported by this helper")
    return()
  endif()

  set(_san_flags)
  if(TENSORSCRIPTPP_ENABLE_ASAN)
    list(APPEND _san_flags -fsanitize=address)
  endif()
  if(TENSORSCRIPTPP_ENABLE_UBSAN)
    list(APPEND _san_flags -fsanitize=undefined)
  endif()

  target_compile_options("${target}" PRIVATE ${_san_flags} -fno-omit-frame-pointer)
  target_link_options("${target}" PRIVATE ${_san_flags})
endfunction()

find_program(TENSORSCRIPTPP_GCOVR_EXECUTABLE gcovr)

if(TENSORSCRIPTPP_GCOVR_EXECUTABLE)
  add_custom_target(
    coverage
    COMMAND ${CMAKE_COMMAND} -E echo
            "Configure with TENSORSCRIPTPP_ENABLE_COVERAGE=ON and build tests before running coverage"
    VERBATIM)
else()
  add_custom_target(
    coverage
    COMMAND ${CMAKE_COMMAND} -E echo
            "gcovr not found. Install gcovr to enable coverage reporting."
    VERBATIM)
endif()
