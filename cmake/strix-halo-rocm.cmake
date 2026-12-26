# Loaded before compiler detection by the windows-gfx1151 preset. Also usable with cmake -P.
if (CMAKE_SCRIPT_MODE_FILE)
    cmake_minimum_required(VERSION 3.23)
endif()
if (NOT CMAKE_HOST_WIN32)
    message(FATAL_ERROR "This TheRock SDK is for Windows x64")
endif()

# Same gfx1151 nightly as lemonade-sdk/llamacpp-rocm release b1418.
set(therock_version "10.4.0a20261225")
set(therock_sha256 "6eba631bb35cc6d2c8fdf6672e2d70a7e26368f1397c4a4f27af3905e1a7df33")
get_filename_component(therock_root "${CMAKE_CURRENT_LIST_DIR}/../.cache/therock" ABSOLUTE)
set(therock_sdk "${therock_root}/${therock_version}")
set(therock_archive "therock-dist-windows-gfx1151-${therock_version}.tar.gz")
if (CMAKE_SCRIPT_MODE_FILE)
    get_filename_component(therock_bin "${CMAKE_CURRENT_LIST_DIR}/../build-hip/bin" ABSOLUTE)
else()
    if (NOT "$ENV{ROCM_PATH}" STREQUAL "${therock_sdk}")
        message(FATAL_ERROR "Use the windows-gfx1151 preset with the pinned TheRock SDK at ${therock_sdk}")
    endif()
    set(therock_bin "${CMAKE_BINARY_DIR}/bin")
endif()

file(MAKE_DIRECTORY "${therock_root}")
file(LOCK "${therock_root}/setup.lock" TIMEOUT 600)
if (NOT EXISTS "${therock_sdk}/.ready-${therock_sha256}")
    message(STATUS "Fetching and verifying ${therock_archive}")
    file(DOWNLOAD "https://nightly.repo.amd.com/rocm/core/tarball/${therock_archive}"
         "${therock_root}/${therock_archive}" EXPECTED_HASH "SHA256=${therock_sha256}" TLS_VERIFY ON SHOW_PROGRESS)
    message(STATUS "Extracting TheRock into ${therock_sdk}")
    file(ARCHIVE_EXTRACT INPUT "${therock_root}/${therock_archive}" DESTINATION "${therock_sdk}")
endif()

foreach(required IN ITEMS lib/llvm/bin/clang.exe lib/llvm/bin/clang++.exe lib/llvm/amdgcn/bitcode/hip.bc
                          lib/cmake/hip/hip-config.cmake lib/cmake/hipblas/hipblas-config.cmake
                          lib/cmake/rocblas/rocblas-config.cmake .kpack/blas_lib_gfx1151.kpack
                          bin/rocblas/library/gfx1151 bin/hipblaslt/library/gfx1151)
    if (NOT EXISTS "${therock_sdk}/${required}")
        message(FATAL_ERROR "Missing ${required} in ${therock_sdk}. Restore the SDK from the pinned archive.")
    endif()
endforeach()

# Stage the matched HIP and BLAS runtime beside the executables, ahead of driver DLLs in System32.
message(STATUS "Staging TheRock ${therock_version} for gfx1151 in ${therock_bin}")
foreach(dll IN ITEMS amdhip64_7 amd_comgr rocm_kpack hipblas rocblas rocsolver libhipblaslt origami libtensilelite-host)
    file(COPY "${therock_sdk}/bin/${dll}.dll" DESTINATION "${therock_bin}")
endforeach()
foreach(blas IN ITEMS rocblas hipblaslt)
    file(COPY "${therock_sdk}/bin/${blas}/library" DESTINATION "${therock_bin}/${blas}")
endforeach()
file(COPY "${therock_sdk}/.kpack" DESTINATION "${therock_bin}")
file(TOUCH "${therock_sdk}/.ready-${therock_sha256}")
file(LOCK "${therock_root}/setup.lock" RELEASE)
