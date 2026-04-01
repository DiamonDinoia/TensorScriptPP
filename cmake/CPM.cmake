set(CPM_DOWNLOAD_VERSION 0.42.0)
set(CPM_DOWNLOAD_LOCATION
    "${CMAKE_BINARY_DIR}/cmake/CPM_${CPM_DOWNLOAD_VERSION}.cmake")

set(_cpm_candidates "")
if(DEFINED ENV{CPM_LOCAL_PATH})
  list(APPEND _cpm_candidates "$ENV{CPM_LOCAL_PATH}")
endif()

file(
  GLOB _cpm_glob_candidates
  LIST_DIRECTORIES false
  "$ENV{HOME}/repos/*/cmake/CPM.cmake"
  "$ENV{HOME}/.cpm/*/CPM.cmake"
  "$ENV{HOME}/.cpm/*/*/CPM.cmake")
list(APPEND _cpm_candidates ${_cpm_glob_candidates})

set(_cpm_local_copy "")
foreach(_candidate IN LISTS _cpm_candidates)
  if(EXISTS "${_candidate}" AND NOT _candidate STREQUAL CMAKE_CURRENT_LIST_FILE)
    set(_cpm_local_copy "${_candidate}")
    break()
  endif()
endforeach()

if(_cpm_local_copy)
  include("${_cpm_local_copy}")
elseif(NOT EXISTS "${CPM_DOWNLOAD_LOCATION}")
  file(DOWNLOAD
       "https://github.com/cpm-cmake/CPM.cmake/releases/download/v${CPM_DOWNLOAD_VERSION}/CPM.cmake"
       "${CPM_DOWNLOAD_LOCATION}"
       STATUS CPM_DOWNLOAD_STATUS
       TLS_VERIFY ON)
  list(GET CPM_DOWNLOAD_STATUS 0 CPM_DOWNLOAD_CODE)
  if(NOT CPM_DOWNLOAD_CODE EQUAL 0)
    message(FATAL_ERROR "Failed to download CPM.cmake: ${CPM_DOWNLOAD_STATUS}")
  endif()
  include("${CPM_DOWNLOAD_LOCATION}")
else()
  include("${CPM_DOWNLOAD_LOCATION}")
endif()
