# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

set(FAISS_TEST_SRC
  test_dealloc_invlists.cpp
  test_lowlevel_ivf.cpp
  test_ivf_index.cpp
  test_params_override.cpp
  test_pq_encoding.cpp
  test_threaded_index.cpp
  test_cppcontrib_sa_decode.cpp
  test_cppcontrib_uintreader.cpp
  test_simdlib.cpp
  test_approx_topk.cpp
  test_heap.cpp
  test_pq_code_distance.cpp
  test_hnsw.cpp
  test_NSG_compressed_graph.cpp
  test_partitioning.cpp
  test_fastscan_perf.cpp
  test_pqfs_unaligned.cpp
  test_common_ivf_empty_index.cpp
  test_ivf_early_termination.cpp
  test_utils.cpp
  test_hamming.cpp
  test_zerocopy.cpp
  test_scalar_quantizer.cpp
  test_factory_tools.cpp
  test_custom_result_handler.cpp
  test_single_query_collect_handler.cpp
  # These tests work in both static and DD modes (uniform SIMDConfig API)
  test_distances_simd.cpp
  test_simd_levels.cpp
  test_fast_scan_distance_to_code.cpp
  test_fast_scan_hacc.cpp
  test_rabitq_fastscan.cpp
  test_rabitq_batch_estimates.cpp
  test_rabitq_split_inner_product.cpp
  test_super_kmeans_foundations.cpp
  test_pipnn.cpp
)

# Tests that use POSIX APIs or have platform-specific issues on Windows
if(NOT WIN32)
  list(APPEND FAISS_TEST_SRC
    test_ondisk_ivf.cpp
    test_disable_pq_sdc_tables.cpp
  )
endif()

if(FAISS_ENABLE_SVS)
  list(APPEND FAISS_TEST_SRC test_svs.cpp)
endif()

if(FAISS_ENABLE_DISK_IVF)
  list(APPEND FAISS_TEST_SRC test_ivf_rabitq_ssd.cpp)
endif()

# DD-only tests; x86-specific raw-intrinsic tests are added separately below.
if(FAISS_OPT_LEVEL STREQUAL "dd")
  list(APPEND FAISS_TEST_SRC
    test_distances_dispatch.cpp
    test_simd_perf.cpp
  )
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64|amd64|AMD64)")
    # Enable VPOPCNT dispatch for this test. The common
    # target enables AVX2/AVX512 only.
    set_source_files_properties(test_rabitq_batch_estimates.cpp
      PROPERTIES COMPILE_DEFINITIONS COMPILE_SIMD_AVX512_VPOPCNT)
    list(APPEND FAISS_TEST_SRC
      test_rabitq_simd.cpp
      test_rabitq_simd_dd.cpp
      test_simd_levels_x86_avx2.cpp
      test_simd_levels_x86_avx512.cpp
    )
    # Set SIMD compile flags per file
    # test_simd_levels_x86_avx2.cpp and test_simd_levels_x86_avx512.cpp
    # contain raw intrinsics and need their respective SIMD flags.
    if(NOT WIN32)
      set_source_files_properties(test_simd_levels_x86_avx2.cpp
        PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mpopcnt"
      )
      set_source_files_properties(test_simd_levels_x86_avx512.cpp
        PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mpopcnt;-mavx512f;-mavx512cd;-mavx512vl;-mavx512dq;-mavx512bw"
      )
    else()
      # MSVC
      set_source_files_properties(test_simd_levels_x86_avx2.cpp
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2"
      )
      set_source_files_properties(test_simd_levels_x86_avx512.cpp
        PROPERTIES COMPILE_OPTIONS "/arch:AVX512"
      )
    endif()
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "(aarch64|arm64|ARM64)")
    list(APPEND FAISS_TEST_SRC
      test_rabitq_simd_neon.cpp
    )
  endif()
endif()

# test_sq_rvv_tail_and_semantics.cpp references
# sq_select_distance_computer<SIMDLevel::RISCV_RVV>, whose specialization is
# only instantiated by sq-rvv.cpp when the RVV implementation is compiled
# (riscv64 builds). Referencing it unconditionally breaks linking on other
# architectures — a runtime GTEST_SKIP() cannot remove the link-time symbol
# requirement — so add the source only inside the RISC-V condition. It uses
# raw RVV intrinsics (guarded in-source by __riscv && COMPILE_SIMD_RISCV_RVV).
# The faiss target's COMPILE_SIMD_RISCV_RVV is PRIVATE and does not propagate,
# so give this TU the same flags the library's RVV sources get — otherwise the
# compile-time-intrinsic cases (D5b) skip on riscv64.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "(riscv64|riscv)")
  list(APPEND FAISS_TEST_SRC test_sq_rvv_tail_and_semantics.cpp)
  set_source_files_properties(test_sq_rvv_tail_and_semantics.cpp
    PROPERTIES
      COMPILE_OPTIONS "-march=rv64gcv_zvfhmin;-mabi=lp64d"
      COMPILE_DEFINITIONS "COMPILE_SIMD_RISCV_RVV"
  )
endif()

add_executable(faiss_test ${FAISS_TEST_SRC})

if(FAISS_ENABLE_SVS)
  target_compile_definitions(faiss_test PRIVATE FAISS_ENABLE_SVS FAISS_SVS_RUNTIME_VERSION=${FAISS_SVS_RUNTIME_VERSION})
endif()

if(FAISS_ENABLE_DISK_IVF)
  # test_ivf_rabitq_ssd.cpp calls libaio, and DiskIOBackend.h includes libaio.h
  find_package(LibAIO REQUIRED)
  target_link_libraries(faiss_test PRIVATE LibAIO::LibAIO)
endif()

include(../cmake/link_to_faiss_lib.cmake)

link_to_faiss_lib(faiss_test)

# SVS SSD benchmark
if(FAISS_ENABLE_SVS)
  add_executable(bench_faiss_leanvec bench_faiss_leanvec.cpp)
  target_compile_definitions(bench_faiss_leanvec PRIVATE FAISS_ENABLE_SVS FAISS_SVS_RUNTIME_VERSION=${FAISS_SVS_RUNTIME_VERSION})
  target_compile_features(bench_faiss_leanvec PRIVATE cxx_std_20)
  link_to_faiss_lib(bench_faiss_leanvec)

  add_executable(bench_faiss_leanvec_dynamic bench_faiss_leanvec_dynamic.cpp)
  target_compile_definitions(bench_faiss_leanvec_dynamic PRIVATE FAISS_ENABLE_SVS FAISS_SVS_RUNTIME_VERSION=${FAISS_SVS_RUNTIME_VERSION})
  target_compile_features(bench_faiss_leanvec_dynamic PRIVATE cxx_std_20)
  link_to_faiss_lib(bench_faiss_leanvec_dynamic)
endif()

if (FAISS_ENABLE_PYTHON)
  add_dependencies(faiss_test faiss_example_external_module)
endif()

include(FetchContent)
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG 58d77fa8070e8cec2dc1ed015d66b454c8d78850 # release-1.12.1
  OVERRIDE_FIND_PACKAGE)
set(BUILD_GMOCK CACHE BOOL OFF)
set(INSTALL_GTEST CACHE BOOL OFF)
FetchContent_MakeAvailable(googletest)

if(NOT EXISTS ${CMAKE_FIND_PACKAGE_REDIRECTS_DIR}/gtest-config.cmake
   AND NOT EXISTS ${CMAKE_FIND_PACKAGE_REDIRECTS_DIR}/GTestConfig.cmake)
  file(
    WRITE ${CMAKE_FIND_PACKAGE_REDIRECTS_DIR}/gtest-config.cmake
    [=[
include(CMakeFindDependencyMacro)
find_dependency(googletest)
if(NOT TARGET GTest::GTest)
  add_library(GTest::GTest INTERFACE IMPORTED)
  target_link_libraries(GTest::GTest INTERFACE GTest::gtest)
endif()
if(NOT TARGET GTest::Main)
  add_library(GTest::Main INTERFACE IMPORTED)
  target_link_libraries(GTest::Main INTERFACE GTest::gtest_main)
endif()
]=])
endif()

find_package(OpenMP REQUIRED)
find_package(GTest CONFIG REQUIRED)

target_link_libraries(faiss_test PRIVATE
  OpenMP::OpenMP_CXX
  GTest::gtest_main
  $<$<BOOL:${FAISS_ENABLE_ROCM}>:hip::host>
)

# Defines `gtest_discover_tests()`.
include(GoogleTest)
if(CMAKE_CROSSCOMPILING)
  # Skip test discovery when cross-compiling: the binary cannot run on the
  # host, so gtest_discover_tests() would fail.  The build itself verifies
  # that the binary compiles and links correctly.
elseif(WIN32)
  # On Windows, defer test discovery to ctest time (PRE_TEST) instead of
  # build time (POST_BUILD) because faiss.dll is not in PATH during build.
  gtest_discover_tests(faiss_test DISCOVERY_MODE PRE_TEST)
else()
  gtest_discover_tests(faiss_test)
endif()
