cmake_minimum_required(VERSION 3.20)
project(smf VERSION 0.3.10 LANGUAGES C CXX)

# ---- C++ standard -------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---- CMake module path & optional local conda/mamba prefix ---------------
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

set(_smf_default_conda_lib "")
if(DEFINED ENV{CONDA_PREFIX} AND EXISTS "$ENV{CONDA_PREFIX}/Library")
    file(TO_CMAKE_PATH "$ENV{CONDA_PREFIX}/Library" _smf_default_conda_lib)
elseif(DEFINED ENV{CONDA_PREFIX} AND EXISTS "$ENV{CONDA_PREFIX}/include")
    file(TO_CMAKE_PATH "$ENV{CONDA_PREFIX}" _smf_default_conda_lib)
elseif(DEFINED ENV{USERPROFILE} AND EXISTS "$ENV{USERPROFILE}/mamba/envs/smfdeps/Library")
    file(TO_CMAKE_PATH "$ENV{USERPROFILE}/mamba/envs/smfdeps/Library" _smf_default_conda_lib)
endif()
if(_smf_default_conda_lib)
    list(APPEND CMAKE_PREFIX_PATH "${_smf_default_conda_lib}")
endif()

# ---- Options ------------------------------------------------------------
option(SMF_ENABLE_OPENMP       "Enable OpenMP parallelism"              ON)
set(_smf_default_use_mkl OFF)
if(_smf_default_conda_lib AND EXISTS "${_smf_default_conda_lib}/include/mkl.h")
    set(_smf_default_use_mkl ON)
endif()
option(SMF_OPENMP_OLD_RUNTIMES "Clang builds: also run on LLVM and Intel OpenMP runtimes older than the compiler" OFF)
option(SMF_USE_MKL             "Use Intel MKL instead of OpenBLAS"      ${_smf_default_use_mkl})
option(SMF_USE_METIS           "Enable METIS 5 fill-reducing ordering"  ON)
# ON: build the vendored METIS 5.2.1 + GKlib (third_party/, static, real
# thread-local GKlib state): METIS calls run concurrently
# (SMF_METIS_THREADSAFE). OFF: find_package(METIS); its calls are then
# serialised by a process-wide mutex (conda-forge's MSVC metis.dll keeps
# GKlib's state in process globals and crashes under concurrent calls).
option(SMF_VENDORED_METIS      "Build the vendored, thread-safe METIS (OFF: find_package(METIS))" ON)
option(SMF_USE_SUITESPARSE_AMD "Use the system's SuiteSparse AMD where found" ON)
# The ordering policy relies on AMD: without it every matrix above 8192 rows is
# ordered by METIS alone, and the matching ordering does not exist.
option(SMF_VENDORED_AMD        "Build the vendored AMD where the system's is not used" ON)
option(SMF_DETERMINISTIC       "Enable deterministic (reproducible) mode" OFF)
option(SMF_BUILD_TESTS         "Build unit tests"                       ON)
option(SMF_BUILD_BENCHMARKS    "Build benchmarks"                       ON)
option(SMF_SANITIZE            "Enable -fsanitize=address,undefined"    OFF)
option(SMF_BUILD_IPOPT_ADAPTER "Build smf IPOPT TSymLinearSolver adapter" OFF)
option(SMF_BUILD_C_API         "Build shared C ABI library (libsmf_c) and pkg-config file" ON)
option(SMF_BUILD_CHOLMOD_COMPARE "Build CHOLMOD comparison tests (ON if CHOLMOD found)" OFF)
option(SMF_BUILD_MA97_PLUGIN   "Build libsmf_ma97.so HSL MA97 plugin (IPOPT dynamic loader)" ON)
option(SMF_BUILD_BATCH         "Build smf_batch, a solver for many nonlinear programs of one structure" OFF)
option(SMF_REQUIRE_BENCHMARK_BASELINES "Fail configuration/execution when required benchmark baselines are missing" OFF)
set(SMF_REQUIRED_BASELINES "" CACHE STRING "Semicolon-separated list of required baseline solvers when SMF_REQUIRE_BENCHMARK_BASELINES=ON")

# ---- Compiler flags -----------------------------------------------------
if(MSVC)
    add_compile_options(/W4 /EHsc /fp:precise)
    # Vector ISA for the hand-written dense kernels (the GCC/Clang branch
    # uses -march=native). Set to "" for a baseline SSE2 build.
    set(SMF_MSVC_ARCH "AVX2" CACHE STRING "MSVC /arch: value for smf code (empty = compiler default)")
    if(SMF_MSVC_ARCH)
        add_compile_options(/arch:${SMF_MSVC_ARCH})
    endif()
    if(SMF_SANITIZE)
        add_compile_options(/fsanitize=address /Zi)
    else()
        add_compile_options($<$<CONFIG:Release>:/O2>)
    endif()
else()
    add_compile_options(-Wall -Wextra -Wpedantic -fno-fast-math)
    if(SMF_SANITIZE)
        add_compile_options(-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined)
        add_link_options(-fsanitize=address,undefined)
    else()
        # Instruction set of the build. "native" ties the binaries to the CPU
        # of the build machine (on an AVX-512 machine they then need AVX-512).
        # A library that runs elsewhere, e.g. the IPOPT plugin inside a
        # container image, wants a fixed level such as x86-64-v3 (AVX2 + FMA,
        # the level of the MSVC build above).
        set(SMF_MARCH "native" CACHE STRING "GCC/Clang -march= value for smf code (e.g. native, x86-64-v3, or none)")
        if(NOT SMF_MARCH)
            message(FATAL_ERROR "smf: SMF_MARCH is empty; give a -march value (native, x86-64-v3, ...) or 'none'")
        endif()
        string(TOLOWER "${SMF_MARCH}" _smf_march_lower)
        if(_smf_march_lower STREQUAL "none")
            add_compile_options(-O3)
        else()
            add_compile_options(-O3 -march=${SMF_MARCH})
        endif()
    endif()
endif()

if(SMF_DETERMINISTIC)
    add_compile_definitions(SMF_DETERMINISTIC=1)
endif()

# ---- BLAS & LAPACK + backend verification -------------------------------
set(SMF_HAS_OPENBLAS OFF)
set(SMF_HAS_ACCELERATE OFF)
set(SMF_BLAS_REFERENCE OFF)
set(SMF_BLAS_BACKEND_NAME "unknown")

# MKL threading layer: "sequential" keeps every MKL call (BLAS, PARDISO)
# single-threaded; "intel" links mkl_intel_thread + libiomp5 so MKL honours
# mkl_set_num_threads / MKL_NUM_THREADS (needed for multi-thread benchmarks).
set(SMF_MKL_THREADING "sequential" CACHE STRING "MKL threading layer: sequential or intel")
set_property(CACHE SMF_MKL_THREADING PROPERTY STRINGS sequential intel)

if(SMF_USE_MKL)
    if(SMF_MKL_THREADING STREQUAL "intel")
        set(_smf_mkl_thread_libs
            "${_smf_default_conda_lib}/lib/mkl_intel_thread_dll.lib"
            "${_smf_default_conda_lib}/lib/libiomp5md.lib")
    else()
        set(_smf_mkl_thread_libs "${_smf_default_conda_lib}/lib/mkl_sequential_dll.lib")
    endif()
    if(NOT BLAS_LIBRARIES AND _smf_default_conda_lib
       AND EXISTS "${_smf_default_conda_lib}/lib/mkl_intel_lp64_dll.lib"
       AND EXISTS "${_smf_default_conda_lib}/lib/mkl_sequential_dll.lib"
       AND EXISTS "${_smf_default_conda_lib}/lib/mkl_core_dll.lib")
        set(BLAS_LIBRARIES
            "${_smf_default_conda_lib}/lib/mkl_intel_lp64_dll.lib"
            ${_smf_mkl_thread_libs}
            "${_smf_default_conda_lib}/lib/mkl_core_dll.lib")
        set(LAPACK_LIBRARIES ${BLAS_LIBRARIES})
        set(BLAS_FOUND TRUE)
        set(LAPACK_FOUND TRUE)
    else()
        set(BLA_VENDOR Intel10_64lp)
        find_package(BLAS REQUIRED)
        find_package(LAPACK REQUIRED)
    endif()
    find_path(MKL_INCLUDE_DIR mkl.h
        HINTS ENV MKLROOT "${_smf_default_conda_lib}/include"
        PATH_SUFFIXES include
        PATHS /opt/intel/oneapi/mkl/latest/include /usr/include/mkl /usr/include)
    if(NOT MKL_INCLUDE_DIR)
        message(FATAL_ERROR "smf: SMF_USE_MKL=ON requested, but mkl.h was not found.")
    endif()
    set(SMF_BLAS_BACKEND_NAME "mkl")
    message(STATUS "smf: Intel MKL verified (include: ${MKL_INCLUDE_DIR}, libs: ${BLAS_LIBRARIES})")
    # cblas_dgemmtr (the successor of the deprecated cblas_dgemmt) is not in
    # every MKL >= 2025: the conda-forge 2025.3 and 2026.1 headers lack it.
    # Probe for it instead of trusting INTEL_MKL_VERSION.
    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_INCLUDES "${MKL_INCLUDE_DIR}")
    set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES})
    check_cxx_source_compiles([=[
#include <mkl.h>
int main() {
  double a = 1.0, c = 0.0;
  cblas_dgemmtr(CblasColMajor, CblasLower, CblasNoTrans, CblasTrans, 1, 1,
                -1.0, &a, 1, &a, 1, 1.0, &c, 1);
  return 0;
}
]=] SMF_MKL_HAS_GEMMTR)
    unset(CMAKE_REQUIRED_INCLUDES)
    unset(CMAKE_REQUIRED_LIBRARIES)
else()
    find_package(BLAS QUIET)
    find_package(LAPACK QUIET)
    if(BLAS_FOUND AND LAPACK_FOUND)
        set(_smf_blas_str "${BLAS_LIBRARIES}")
        if(APPLE AND _smf_blas_str MATCHES "Accelerate")
            set(SMF_HAS_ACCELERATE ON)
            set(SMF_BLAS_BACKEND_NAME "accelerate")
            message(STATUS "smf: Apple Accelerate BLAS/LAPACK found (SMF_HAS_ACCELERATE=ON, ACCELERATE_NEW_LAPACK)")
        else()
            set(SMF_BLAS_BACKEND_NAME "system")
            find_package(OpenBLAS QUIET CONFIG)
            if(OpenBLAS_FOUND)
                set(SMF_HAS_OPENBLAS ON)
                set(SMF_BLAS_BACKEND_NAME "openblas")
                message(STATUS "smf: OpenBLAS package found via config -- SMF_HAS_OPENBLAS=ON")
            endif()
            # Prefer OpenBLAS's own cblas.h over system frameworks (e.g. macOS vecLib)
            find_path(OPENBLAS_CBLAS_INCLUDE_DIR cblas.h
                HINTS
                    ${OpenBLAS_INCLUDE_DIRS}
                    "${_smf_default_conda_lib}/include"
                    "${_smf_default_conda_lib}/include/openblas"
                PATH_SUFFIXES
                    openblas
                    openblas-pthread
                PATHS
                    /opt/homebrew/opt/openblas/include
                    /usr/local/opt/openblas/include
                    /usr/include/x86_64-linux-gnu/openblas-pthread
                    /usr/include/openblas-pthread
                    /usr/include/openblas
                    /usr/include/x86_64-linux-gnu
                    /usr/local/include
                NO_CMAKE_SYSTEM_PATH
                NO_SYSTEM_ENVIRONMENT_PATH
            )
            if(NOT OPENBLAS_CBLAS_INCLUDE_DIR)
                find_path(OPENBLAS_CBLAS_INCLUDE_DIR cblas.h)
            endif()
            if(OPENBLAS_CBLAS_INCLUDE_DIR)
                include(CheckCXXSourceCompiles)
                # Generic Netlib BLAS separates libblas (Fortran) from libcblas (CBLAS).
                set(CMAKE_REQUIRED_INCLUDES "${OPENBLAS_CBLAS_INCLUDE_DIR}")
                set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES})
                check_cxx_source_compiles([=[
#include <cblas.h>
int main() {
  double a = 1.0, b = 1.0, c = 0.0;
  cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 1, 1, 1,
              1.0, &a, 1, &b, 1, 0.0, &c, 1);
  return 0;
}
]=] SMF_BLAS_HAS_CBLAS)
                if(NOT SMF_BLAS_HAS_CBLAS)
                    find_library(SMF_CBLAS_LIBRARY NAMES cblas libcblas
                        HINTS "${_smf_default_conda_lib}/lib")
                    if(SMF_CBLAS_LIBRARY)
                        list(APPEND BLAS_LIBRARIES "${SMF_CBLAS_LIBRARY}")
                        message(STATUS "smf: Separate CBLAS library found: ${SMF_CBLAS_LIBRARY}")
                    endif()
                endif()
                # Only enable direct OpenBLAS thread calls when cblas.h and the
                # linked BLAS actually provide them (generic Netlib/conda-forge
                # cblas.h does not; runtime probing handles those instead).
                set(CMAKE_REQUIRED_INCLUDES "${OPENBLAS_CBLAS_INCLUDE_DIR}")
                set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES})
                check_cxx_source_compiles([=[
#include <cblas.h>
int main() {
  int n = openblas_get_num_threads();
  openblas_set_num_threads(n > 0 ? n : 1);
  return 0;
}
]=] SMF_CBLAS_HAS_OPENBLAS_THREADS)
                unset(CMAKE_REQUIRED_INCLUDES)
                unset(CMAKE_REQUIRED_LIBRARIES)
                if(SMF_CBLAS_HAS_OPENBLAS_THREADS)
                    set(SMF_HAS_OPENBLAS ON)
                    set(SMF_BLAS_BACKEND_NAME "openblas")
                else()
                    set(SMF_HAS_OPENBLAS OFF)
                    set(SMF_BLAS_BACKEND_NAME "system")
                endif()
                message(STATUS "smf: cblas.h found at ${OPENBLAS_CBLAS_INCLUDE_DIR} (SMF_HAS_OPENBLAS=${SMF_HAS_OPENBLAS})")
            endif()
        endif()
    else()
        set(SMF_BLAS_REFERENCE ON)
        set(SMF_BLAS_BACKEND_NAME "reference")
        set(BLAS_LIBRARIES "")
        set(LAPACK_LIBRARIES "")
        message(WARNING "smf: External BLAS/LAPACK not found -- using portable reference BLAS/LAPACK (SMF_BLAS_REFERENCE=1)")
    endif()
endif()

# ---- Optional: OpenMP ---------------------------------------------------
if(SMF_ENABLE_OPENMP)
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(NOT OpenMP_CXX_FOUND)
        message(WARNING "smf: OpenMP not found -- building single-threaded.")
    endif()
endif()

# ---- AMD: the system's SuiteSparse, else the vendored copy --------------
# Decision D-001: AMD and METIS are non-fatal; warn and set flags so the
# build succeeds even in constrained environments.
set(SMF_HAS_AMD OFF)
set(SMF_LINKS_SYSTEM_AMD OFF)
if(SMF_USE_SUITESPARSE_AMD)
    find_package(SuiteSparseAMD QUIET)
    if(SuiteSparseAMD_FOUND)
        set(SMF_HAS_AMD ON)
        set(SMF_LINKS_SYSTEM_AMD ON)
        message(STATUS "smf: SuiteSparse AMD found -- SMF_HAS_AMD=ON")
    endif()
endif()
if(NOT SMF_HAS_AMD AND SMF_VENDORED_AMD)
    enable_language(C)
    add_subdirectory(third_party/amd)
    set(SMF_HAS_AMD ON)
    message(STATUS "smf: vendored AMD 3.3.3 -- SMF_HAS_AMD=ON")
elseif(NOT SMF_HAS_AMD)
    message(WARNING "smf: no AMD -- SMF_HAS_AMD=OFF; "
                    "the AMD and matching orderings will be unavailable. "
                    "Set SMF_VENDORED_AMD=ON or install libsuitesparse-dev.")
endif()

# ---- Optional: METIS 5 (soft-fail with warning) -------------------------
set(SMF_HAS_METIS OFF)
set(SMF_METIS_THREADSAFE OFF)
if(SMF_USE_METIS AND SMF_VENDORED_METIS)
    enable_language(C)
    add_subdirectory(third_party)
    set(SMF_HAS_METIS ON)
    set(SMF_METIS_THREADSAFE ON)
    message(STATUS "smf: vendored METIS 5.2.1 (thread-safe) -- SMF_HAS_METIS=ON")
elseif(SMF_USE_METIS)
    find_package(METIS QUIET)
    if(METIS_FOUND)
        set(SMF_HAS_METIS ON)
        message(STATUS "smf: METIS found -- SMF_HAS_METIS=ON (calls serialised)")
    else()
        message(WARNING "smf: METIS NOT found -- SMF_HAS_METIS=OFF; "
                        "METIS ordering will be unavailable. "
                        "Install libmetis-dev.")
    endif()
endif()

# ---- Optional: CHOLMOD (for comparison tests) ----------------------------
set(SMF_HAS_CHOLMOD OFF)
find_package(CHOLMOD QUIET)
if(CHOLMOD_FOUND)
    set(SMF_HAS_CHOLMOD ON)
    message(STATUS "smf: CHOLMOD found -- SMF_HAS_CHOLMOD=ON")
    if(NOT SMF_BUILD_CHOLMOD_COMPARE)
        set(SMF_BUILD_CHOLMOD_COMPARE ON CACHE BOOL
            "Build CHOLMOD comparison tests (auto-enabled: CHOLMOD found)" FORCE)
        message(STATUS "smf: SMF_BUILD_CHOLMOD_COMPARE auto-enabled (CHOLMOD found)")
    endif()
else()
    message(STATUS "smf: CHOLMOD NOT found -- cholmod compare test will be skipped")
    if(SMF_BUILD_CHOLMOD_COMPARE)
        message(WARNING "smf: SMF_BUILD_CHOLMOD_COMPARE=ON but CHOLMOD not found; disabling.")
        set(SMF_BUILD_CHOLMOD_COMPARE OFF CACHE BOOL "" FORCE)
    endif()
endif()

# ---- Optional: MA27 via CoinHSL (for comparison benchmarks) ----------------
set(SMF_HAS_MA27 OFF)
# COINHSL_ROOT may point at an extracted CoinHSL archive (bin/ lib/ include/).
set(COINHSL_ROOT "" CACHE PATH "Root of an extracted CoinHSL archive")
set(_smf_coinhsl_lib_hints /usr/local/lib)
set(_smf_coinhsl_inc_hints /usr/local/include/coin-or/hsl)
set(_smf_coinhsl_bin_hints "")
if(COINHSL_ROOT)
    list(APPEND _smf_coinhsl_lib_hints "${COINHSL_ROOT}/lib" "${COINHSL_ROOT}/bin")
    list(APPEND _smf_coinhsl_inc_hints "${COINHSL_ROOT}/include")
    set(_smf_coinhsl_bin_hints "${COINHSL_ROOT}/bin")
endif()
# MSVC cannot consume the MinGW .dll.a import library; prefer the MSVC
# import lib generated from coinhsl_msvc.def (coinhsl.lib) when present.
find_library(COINHSL_LIBRARY NAMES coinhsl coinhsl_msvc libcoinhsl
    HINTS ${_smf_coinhsl_lib_hints}
    DOC "CoinHSL library containing MA27")
find_path(COINHSL_INCLUDE_DIR CoinHslConfig.h
    HINTS ${_smf_coinhsl_inc_hints}
    DOC "CoinHSL include directory")
if(COINHSL_LIBRARY)
    set(SMF_HAS_MA27 ON)
    # Locate the MinGW runtime DLLs that libcoinhsl.dll depends on.
    set(SMF_COINHSL_DLL_DIR "" CACHE PATH
        "Directory containing libcoinhsl.dll and its MinGW runtime DLLs")
    if(NOT SMF_COINHSL_DLL_DIR)
        foreach(_d IN LISTS _smf_coinhsl_bin_hints)
            if(EXISTS "${_d}/libcoinhsl.dll")
                set(SMF_COINHSL_DLL_DIR "${_d}")
            endif()
        endforeach()
    endif()
    message(STATUS "smf: CoinHSL/MA27 found at ${COINHSL_LIBRARY} -- SMF_HAS_MA27=ON")
else()
    message(STATUS "smf: CoinHSL not found -- MA27 benchmark disabled")
endif()

# ---- Optional: MUMPS (for comparison benchmarks) -------------------------
set(SMF_HAS_MUMPS OFF)
find_library(DMUMPS_LIBRARY NAMES dmumps_seq dmumps
    HINTS "${_smf_default_conda_lib}/lib" /usr/lib /usr/lib/x86_64-linux-gnu
    DOC "MUMPS double-precision library")
find_path(MUMPS_INCLUDE_DIR dmumps_c.h
    HINTS "${_smf_default_conda_lib}/include" /usr/include
    DOC "MUMPS include directory")
if(DMUMPS_LIBRARY AND MUMPS_INCLUDE_DIR)
    find_library(MUMPS_COMMON_LIBRARY NAMES mumps_common_seq mumps_common
        HINTS "${_smf_default_conda_lib}/lib" /usr/lib /usr/lib/x86_64-linux-gnu)
    find_library(MPISEQ_LIBRARY NAMES mpiseq_seq mpiseq
        HINTS "${_smf_default_conda_lib}/lib" /usr/lib /usr/lib/x86_64-linux-gnu)
    find_library(PORD_LIBRARY NAMES pord
        HINTS "${_smf_default_conda_lib}/lib" /usr/lib /usr/lib/x86_64-linux-gnu)
    set(SMF_HAS_MUMPS ON)
    message(STATUS "smf: MUMPS found at ${DMUMPS_LIBRARY} -- SMF_HAS_MUMPS=ON")
else()
    message(STATUS "smf: MUMPS not found -- MUMPS benchmark disabled")
endif()

# ---- Benchmark baseline adapters: consolidated dependency interface ------
# Adapter sources are compiled into both smf_bench_common (benchmarks/) and
# test_benchmark_adapters (tests/), so discovered baseline includes, libraries
# and activation defines are carried by a single interface target.
add_library(smf_bench_baselines INTERFACE)
if(SMF_HAS_CHOLMOD AND CHOLMOD_LIBRARY AND CHOLMOD_INCLUDE_DIR)
    target_link_libraries(smf_bench_baselines INTERFACE ${CHOLMOD_LIBRARY})
    target_include_directories(smf_bench_baselines INTERFACE ${CHOLMOD_INCLUDE_DIR})
    target_compile_definitions(smf_bench_baselines INTERFACE SMF_HAS_CHOLMOD_IMPL=1)
    # Optional SuiteSparse support libraries (required by static CHOLMOD
    # builds; harmless when CHOLMOD is a shared library).
    foreach(_ss_lib suitesparseconfig amd colamd camd ccolamd)
        find_library(SMF_SS_${_ss_lib}_LIBRARY NAMES ${_ss_lib})
        if(SMF_SS_${_ss_lib}_LIBRARY)
            target_link_libraries(smf_bench_baselines INTERFACE
                ${SMF_SS_${_ss_lib}_LIBRARY})
        endif()
    endforeach()
endif()
if(SMF_HAS_MUMPS AND DMUMPS_LIBRARY AND MUMPS_INCLUDE_DIR)
    set(_smf_mumps_bench_libs ${DMUMPS_LIBRARY})
    if(MUMPS_COMMON_LIBRARY)
        list(APPEND _smf_mumps_bench_libs ${MUMPS_COMMON_LIBRARY})
    endif()
    if(PORD_LIBRARY)
        list(APPEND _smf_mumps_bench_libs ${PORD_LIBRARY})
    endif()
    if(MPISEQ_LIBRARY)
        list(APPEND _smf_mumps_bench_libs ${MPISEQ_LIBRARY})
    endif()
    target_link_libraries(smf_bench_baselines INTERFACE ${_smf_mumps_bench_libs})
    target_include_directories(smf_bench_baselines INTERFACE ${MUMPS_INCLUDE_DIR})
    target_compile_definitions(smf_bench_baselines INTERFACE SMF_HAS_MUMPS_IMPL=1)
endif()
if(SMF_USE_MKL AND MKL_INCLUDE_DIR)
    # MKL PARDISO symbols are exported by mkl_rt, already linked via BLAS.
    target_include_directories(smf_bench_baselines INTERFACE ${MKL_INCLUDE_DIR})
    target_compile_definitions(smf_bench_baselines INTERFACE SMF_HAS_MKL_PARDISO=1)
endif()
if(SMF_HAS_MA27 AND COINHSL_LIBRARY)
    target_link_libraries(smf_bench_baselines INTERFACE ${COINHSL_LIBRARY})
    target_compile_definitions(smf_bench_baselines INTERFACE SMF_HAS_MA27_IMPL=1)
endif()

# cuDSS (NVIDIA GPU direct sparse solver) comparison adapter. OFF by default;
# needs the cuDSS package (SMF_CUDSS_ROOT: include/cudss.h, lib/cudss.lib,
# bin/cudss64_*.dll) and the CUDA runtime (SMF_CUDA_RUNTIME_ROOT: include/
# cuda_runtime_api.h + crt/host_defines.h, lib/x64/cudart.lib, bin/x64/
# cudart64_*.dll, cublas64_*.dll, cublasLt64_*.dll; merge cuda_cudart,
# cuda_crt and libcublas). Both are
# available without admin rights as the redistributable archives under
# developer.download.nvidia.com/compute/{cudss,cuda}/redist. No nvcc needed.
option(SMF_BENCH_CUDSS "Build the cuDSS (GPU) benchmark adapter" OFF)
set(SMF_CUDSS_ROOT "" CACHE PATH "cuDSS package root")
set(SMF_CUDA_RUNTIME_ROOT "" CACHE PATH "CUDA runtime (cudart) package root")
set(_smf_cuda_dlls "")
if(SMF_BENCH_CUDSS)
    find_path(SMF_CUDSS_INCLUDE_DIR cudss.h HINTS "${SMF_CUDSS_ROOT}/include")
    find_library(SMF_CUDSS_LIBRARY cudss HINTS "${SMF_CUDSS_ROOT}/lib")
    find_path(SMF_CUDART_INCLUDE_DIR cuda_runtime_api.h HINTS "${SMF_CUDA_RUNTIME_ROOT}/include")
    find_library(SMF_CUDART_LIBRARY cudart HINTS "${SMF_CUDA_RUNTIME_ROOT}/lib/x64" "${SMF_CUDA_RUNTIME_ROOT}/lib64")
    if(NOT (SMF_CUDSS_INCLUDE_DIR AND SMF_CUDSS_LIBRARY AND SMF_CUDART_INCLUDE_DIR AND SMF_CUDART_LIBRARY))
        message(FATAL_ERROR "smf: SMF_BENCH_CUDSS=ON but cuDSS/cudart were not found; set SMF_CUDSS_ROOT and SMF_CUDA_RUNTIME_ROOT")
    endif()
    target_link_libraries(smf_bench_baselines INTERFACE ${SMF_CUDSS_LIBRARY} ${SMF_CUDART_LIBRARY})
    target_include_directories(smf_bench_baselines INTERFACE ${SMF_CUDSS_INCLUDE_DIR} ${SMF_CUDART_INCLUDE_DIR})
    target_compile_definitions(smf_bench_baselines INTERFACE SMF_BENCH_CUDSS=1)
    file(GLOB _smf_cuda_dlls
        "${SMF_CUDSS_ROOT}/bin/*.dll" "${SMF_CUDA_RUNTIME_ROOT}/bin/x64/*.dll"
        "${SMF_CUDA_RUNTIME_ROOT}/bin/cudart64_*.dll")
    message(STATUS "smf: cuDSS adapter enabled (${SMF_CUDSS_LIBRARY})")
endif()

# ---- Runtime dependency DLL staging (Windows) -----------------------------
# Point SMF_DEPS_DLL_DIR at a directory containing dependency DLLs
# (e.g. a conda env's Library/bin) and they are copied next to executables
# registered via smf_stage_runtime_dlls(target).
set(_smf_default_dll_dir "")
if(_smf_default_conda_lib AND EXISTS "${_smf_default_conda_lib}/bin")
    set(_smf_default_dll_dir "${_smf_default_conda_lib}/bin")
endif()
set(SMF_DEPS_DLL_DIR "${_smf_default_dll_dir}" CACHE PATH
    "Directory containing third-party runtime DLLs to stage beside executables")
function(smf_stage_runtime_dlls target)
    if(WIN32 AND _smf_cuda_dlls)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${_smf_cuda_dlls} "$<TARGET_FILE_DIR:${target}>"
            VERBATIM)
    endif()
    if(NOT (WIN32 AND SMF_DEPS_DLL_DIR AND EXISTS "${SMF_DEPS_DLL_DIR}"))
        return()
    endif()
    file(GLOB _smf_dep_dlls "${SMF_DEPS_DLL_DIR}/mkl_*.dll")
    if(_smf_dep_dlls)
        list(FILTER _smf_dep_dlls EXCLUDE REGEX
            "blacs|scalapack|cdft|tbb_thread")
    endif()
    foreach(_extra
            libiomp5md.dll libomp.dll
            cholmod.dll amd.dll camd.dll colamd.dll ccolamd.dll
            suitesparseconfig.dll
            dmumps.dll cmumps.dll smumps.dll zmumps.dll
            libblas.dll liblapack.dll libcblas.dll
            gtest.dll gtest_main.dll gmock.dll gmock_main.dll)
        if(EXISTS "${SMF_DEPS_DLL_DIR}/${_extra}")
            list(APPEND _smf_dep_dlls "${SMF_DEPS_DLL_DIR}/${_extra}")
        endif()
    endforeach()
    # The vendored METIS is static: metis.dll only for find_package(METIS).
    if(SMF_HAS_METIS AND NOT SMF_METIS_THREADSAFE AND EXISTS "${SMF_DEPS_DLL_DIR}/metis.dll")
        list(APPEND _smf_dep_dlls "${SMF_DEPS_DLL_DIR}/metis.dll")
    endif()
    # CoinHSL/MA27 ships as a MinGW/gfortran DLL; it needs its own runtime
    # stack (gfortran, openblas, winpthread, ...) staged alongside.
    if(SMF_COINHSL_DLL_DIR AND EXISTS "${SMF_COINHSL_DLL_DIR}")
        foreach(_extra
                libcoinhsl.dll libhsl.dll libopenblas.dll libgfortran-5.dll
                libgfortran-4.dll libgfortran-3.dll libgfortran.dll
                libgomp-1.dll libgcc_s_seh-1.dll libquadmath-0.dll
                libwinpthread-1.dll libstdc++-6.dll libssp-0.dll
                libatomic-1.dll libgcc_s_dw2-1.dll libgcc_s_sjlj-1.dll)
            if(EXISTS "${SMF_COINHSL_DLL_DIR}/${_extra}")
                list(APPEND _smf_dep_dlls "${SMF_COINHSL_DLL_DIR}/${_extra}")
            endif()
        endforeach()
    endif()
    if(_smf_dep_dlls)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${_smf_dep_dlls} "$<TARGET_FILE_DIR:${target}>"
            VERBATIM)
    endif()
endfunction()

# ---- Enforce required benchmark baselines when requested -----------------
if(SMF_REQUIRE_BENCHMARK_BASELINES)
    set(_smf_req_list "${SMF_REQUIRED_BASELINES}")
    if(NOT _smf_req_list)
        set(_smf_req_list "MA27;CHOLMOD;MUMPS")
    endif()
    foreach(_base IN LISTS _smf_req_list)
        string(TOUPPER "${_base}" _base_upper)
        if(_base_upper STREQUAL "MA27" AND NOT SMF_HAS_MA27)
            message(FATAL_ERROR "smf: SMF_REQUIRE_BENCHMARK_BASELINES=ON requires MA27, which was not found.")
        elseif(_base_upper STREQUAL "CHOLMOD" AND NOT SMF_HAS_CHOLMOD)
            message(FATAL_ERROR "smf: SMF_REQUIRE_BENCHMARK_BASELINES=ON requires CHOLMOD, which was not found.")
        elseif(_base_upper STREQUAL "MUMPS" AND NOT SMF_HAS_MUMPS)
            message(FATAL_ERROR "smf: SMF_REQUIRE_BENCHMARK_BASELINES=ON requires MUMPS, which was not found.")
        endif()
    endforeach()
endif()

# ---- Optional: Eigen3 (test-only reference oracle) ----
if(SMF_BUILD_TESTS)
    find_package(Eigen3 QUIET CONFIG)
    if(NOT Eigen3_FOUND)
        find_package(Eigen3 QUIET)
    endif()
endif()

# ---- GTest (required when building tests) --------------------------------
if(SMF_BUILD_TESTS)
    find_package(GTest QUIET)
    if(NOT GTest_FOUND)
        message(STATUS "smf: System GTest not found -- using in-tree GTest fallback")
        add_library(smf_gtest STATIC
            ${CMAKE_CURRENT_SOURCE_DIR}/cmake/gtest_fallback/gtest_lib.cpp)
        target_include_directories(smf_gtest PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/cmake/gtest_fallback/include)
        add_library(smf_gtest_main STATIC
            ${CMAKE_CURRENT_SOURCE_DIR}/cmake/gtest_fallback/gtest_main.cpp)
        target_link_libraries(smf_gtest_main PUBLIC smf_gtest)
        add_library(GTest::GTest ALIAS smf_gtest)
        add_library(GTest::Main ALIAS smf_gtest_main)
        add_library(GTest::gtest ALIAS smf_gtest)
        add_library(GTest::gtest_main ALIAS smf_gtest_main)
    endif()
    enable_testing()
    include(CTest)
endif()

# ---- smf placeholder static library ------------------------------------
add_library(smf STATIC
    src/smf_stub.cpp
    src/csc_matrix.cpp
    src/check_matrix.cpp
    src/dense_kernel_lapack.cpp
    src/utils/memory.cpp
    src/dense_indef.cpp
    src/ordering_amd.cpp
    src/ordering_matching.cpp
    src/ordering_metis.cpp
    src/ordering_parallel_nd.cpp
    src/ordering_core.cpp
    src/sym_graph.cpp
    src/etree.cpp
    src/supernode_detection.cpp
    src/assembly_tree.cpp
    src/symbolic_analysis.cpp
    src/frontal_matrix.cpp
    src/numeric_front.cpp
    src/blocked_indef.cpp
    src/ldlt_kernel.cpp
    src/ldlt_kernel_avx2.cpp
    src/kernel_isa.cpp
    src/ldlt_aptp.cpp
    src/multifrontal_serial.cpp
    src/phase_trace.cpp
    src/front_assembly.cpp
    src/small_front_maps.cpp
    src/vm_reserve.cpp
    src/factor_stack.cpp
    src/pivoting.cpp
    src/factor_posdef.cpp
    src/factor_indef.cpp
    src/diagnostics.cpp
    src/solve_forward.cpp
    src/solve_backward.cpp
    src/solve_interleaved.cpp
    src/solve_kernels.cpp
    src/solve_diag.cpp
    src/pivot_order.cpp
    src/ipm_session.cpp
    src/ipm_session_cache.cpp
    src/solve.cpp
    src/slack_elimination.cpp
    src/scaling.cpp
    src/scaling_matching.cpp
    src/auction_matching.cpp
    src/refinement.cpp
    src/dispatch_policy.cpp
    src/scalar_ldlt.cpp
    src/solver.cpp
    src/workspace.cpp
    src/parallel/task_tree.cpp
    src/parallel/blas_thread_guard.cpp
    src/parallel/tile_tasks.cpp
    src/parallel/determinism.cpp
    src/parallel/solve_pool.cpp
    src/parallel/top_scheduler.cpp
    src/parallel/thread_plan.cpp
    src/parallel/tree_solve.cpp
    src/coo_to_csc.cpp
    src/solve_sparse_fwd.cpp
    src/factor_access.cpp
    src/matrix_market.cpp
)

target_include_directories(smf PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(SMF_USE_MKL AND MKL_INCLUDE_DIR)
    target_include_directories(smf PUBLIC $<BUILD_INTERFACE:${MKL_INCLUDE_DIR}>)
elseif(OPENBLAS_CBLAS_INCLUDE_DIR)
    target_include_directories(smf PUBLIC $<BUILD_INTERFACE:${OPENBLAS_CBLAS_INCLUDE_DIR}>)
endif()

# Required for linking smf into shared libraries (e.g. libsmf_ma97.so)
set_property(TARGET smf PROPERTY POSITION_INDEPENDENT_CODE ON)

target_link_libraries(smf PUBLIC ${CMAKE_DL_LIBS})  # dlopen(RTLD_NOLOAD) in blas_thread_guard
# std::thread, with or without OpenMP: a library of its own before glibc 2.34
find_package(Threads REQUIRED)
target_link_libraries(smf PUBLIC ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(smf PUBLIC
    ${BLAS_LIBRARIES}
    ${LAPACK_LIBRARIES}
)

# A build for every x86-64 processor (SMF_MARCH=none, SMF_MSVC_ARCH empty)
# also holds its dense kernels for AVX2 and FMA and uses them where the
# processor has both (src/kernel_isa.hpp). No effect on a build that has AVX2
# anyway, on other processors, with MSVC's cl and with MinGW.
option(SMF_KERNEL_DISPATCH "Baseline x86-64 builds: also compile the dense kernels for AVX2 and choose at run time" ON)
if(SMF_KERNEL_DISPATCH)
    target_compile_definitions(smf PRIVATE SMF_KERNEL_DISPATCH=1)
endif()

# ldlt_factor_small_front promises the generic kernel's factor bit for bit:
# its AVX2 microkernels multiply then add / subtract (no FMA), so the
# generic loops in the same file must not be contracted into FMAs either.
# MSVC /fp:precise never contracts; GCC (C++ default -ffp-contract=fast) and
# Clang (-ffp-contract=on) would under -march=native.
if(NOT MSVC)
    set_source_files_properties(src/ldlt_kernel.cpp src/ldlt_kernel_avx2.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    # clang-cl: /fp:precise still allows contraction within an expression.
    set_source_files_properties(src/ldlt_kernel.cpp src/ldlt_kernel_avx2.cpp PROPERTIES COMPILE_OPTIONS "/clang:-ffp-contract=off")
endif()

if(SMF_ENABLE_OPENMP AND TARGET OpenMP::OpenMP_CXX)
    target_link_libraries(smf PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(smf PUBLIC SMF_PARALLEL=1)
    # cl needs /openmp:llvm for OpenMP 3 tasks (its default runtime is
    # OpenMP 2.0). clang-cl gets -fopenmp and libomp from FindOpenMP.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        target_compile_options(smf PUBLIC /openmp:llvm)
    endif()
endif()

if(TARGET smf_amd)
    target_link_libraries(smf PUBLIC smf_amd)
    target_compile_definitions(smf PRIVATE SMF_VENDORED_AMD=1)
elseif(SMF_HAS_AMD)
    target_link_libraries(smf PUBLIC SuiteSparseAMD::amd)
    get_filename_component(_amd_parent_inc "${SuiteSparseAMD_INCLUDE_DIR}" DIRECTORY)
    target_include_directories(smf PUBLIC
        $<BUILD_INTERFACE:${SuiteSparseAMD_INCLUDE_DIR}>
        $<BUILD_INTERFACE:${_amd_parent_inc}>
        $<BUILD_INTERFACE:/usr/include/suitesparse>)
endif()

if(SMF_HAS_METIS AND SMF_METIS_THREADSAFE)
    target_link_libraries(smf PUBLIC smf_metis)
    # The vendored metis.h ahead of any other on the include path (the conda
    # include dir, which also holds MKL's headers, has its own metis.h).
    target_include_directories(smf BEFORE PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/metis/include>)
elseif(SMF_HAS_METIS)
    target_link_libraries(smf PUBLIC METIS::metis)
endif()

# Propagate feature flags as compile definitions to downstream targets
target_compile_definitions(smf PUBLIC
    $<$<BOOL:${SMF_HAS_AMD}>:SMF_HAS_AMD=1>
    $<$<BOOL:${SMF_HAS_METIS}>:SMF_HAS_METIS=1>
    $<$<BOOL:${SMF_METIS_THREADSAFE}>:SMF_METIS_THREADSAFE=1>
    $<$<BOOL:${SMF_DETERMINISTIC}>:SMF_DETERMINISTIC=1>
    $<$<BOOL:${SMF_HAS_OPENBLAS}>:SMF_HAS_OPENBLAS=1>
    $<$<BOOL:${SMF_HAS_ACCELERATE}>:SMF_HAS_ACCELERATE=1>
    $<$<BOOL:${SMF_USE_MKL}>:SMF_USE_MKL=1>
    $<$<BOOL:${SMF_BLAS_REFERENCE}>:SMF_BLAS_REFERENCE=1>
    $<$<BOOL:${SMF_REQUIRE_BENCHMARK_BASELINES}>:SMF_REQUIRE_BENCHMARK_BASELINES=1>
    SMF_BLAS_BACKEND_STR="${SMF_BLAS_BACKEND_NAME}"
    SMF_VERSION_STR="${PROJECT_VERSION}"
)
target_compile_definitions(smf PRIVATE
    $<$<BOOL:${SMF_MKL_HAS_GEMMTR}>:SMF_MKL_HAS_GEMMTR=1>
)

# ---- Batch NLP solver (optional) ----------------------------------------
# smf_batch solves many nonlinear programs of one structure at a time, one per
# SIMD lane. Its lane width follows the instruction set.
if(SMF_BUILD_BATCH)
    # SMF_BATCH_DISPATCH compiles the lane solver for SSE2, AVX2 and AVX-512,
    # and the library picks the widest the machine runs, so that a package
    # built for a baseline (SMF_MARCH=none or x86-64-v3, SMF_MSVC_ARCH empty)
    # still uses wide registers. It needs x86-64 and GCC or Clang (clang-cl
    # too). Without it the lane solver has the instruction set of the build.
    set(_smf_batch_dispatch_default OFF)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$" AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        set(_smf_batch_can_dispatch ON)
        if(NOT _smf_march_lower STREQUAL "native")
            set(_smf_batch_dispatch_default ON)
        endif()
    endif()
    option(SMF_BATCH_DISPATCH "Compile smf_batch for SSE2, AVX2 and AVX-512 and choose at run time" ${_smf_batch_dispatch_default})
    if(SMF_BATCH_DISPATCH AND NOT _smf_batch_can_dispatch)
        message(FATAL_ERROR "smf: SMF_BATCH_DISPATCH needs x86-64 and GCC or Clang")
    endif()
    # A lane's result must not depend on how wide the registers are, so the
    # compiler may not fuse multiplications and additions on its own.
    if(NOT MSVC)
        set(SMF_BATCH_NO_CONTRACTION -ffp-contract=off)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        set(SMF_BATCH_NO_CONTRACTION /clang:-ffp-contract=off)
    endif()
    add_library(smf_batch STATIC
        src/batch/batch_solver.cpp
        src/batch/cache.cpp
        src/batch/condensed_kkt.cpp
        src/batch/instruction_set.cpp
        src/batch/lane_symbolic.cpp
        src/batch/model.cpp)
    target_include_directories(smf_batch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(smf_batch PUBLIC smf)
    set_property(TARGET smf_batch PROPERTY POSITION_INDEPENDENT_CODE ON)
    target_compile_options(smf_batch PRIVATE ${SMF_BATCH_NO_CONTRACTION})
    if(SMF_BATCH_DISPATCH)
        target_compile_definitions(smf_batch PRIVATE SMF_BATCH_DISPATCH=1)
        set(_smf_batch_isas SSE2 AVX2 AVX512)
    else()
        set(_smf_batch_isas NATIVE)
    endif()
    # The lane solver, once for each instruction set and number of lanes.
    foreach(_isa IN LISTS _smf_batch_isas)
        foreach(_lanes 1 2 4 8)
            string(TOLOWER "smf_batch_lanes_${_isa}_${_lanes}" _obj)
            add_library(${_obj} OBJECT src/batch/lane_solver.cpp)
            target_compile_definitions(${_obj} PRIVATE SMF_BATCH_TARGET_${_isa}=1 SMF_BATCH_LANES=${_lanes})
            target_include_directories(${_obj} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
            target_link_libraries(${_obj} PRIVATE smf)
            target_compile_options(${_obj} PRIVATE ${SMF_BATCH_NO_CONTRACTION})
            set_property(TARGET ${_obj} PROPERTY POSITION_INDEPENDENT_CODE ON)
            target_sources(smf_batch PRIVATE $<TARGET_OBJECTS:${_obj}>)
        endforeach()
    endforeach()

    # Block functions generated from CasADi expressions: one test and one benchmark.
    if(SMF_BUILD_TESTS OR SMF_BUILD_BENCHMARKS)
        find_package(Python3 QUIET COMPONENTS Interpreter)
        if(Python3_Interpreter_FOUND)
            execute_process(COMMAND ${Python3_EXECUTABLE} -c "import casadi, numpy"
                RESULT_VARIABLE _smf_casadi OUTPUT_QUIET ERROR_QUIET)
        endif()
        if(DEFINED _smf_casadi AND _smf_casadi EQUAL 0)
            set(SMF_PYTHON_HAS_CASADI TRUE)
        else()
            set(SMF_PYTHON_HAS_CASADI FALSE)
            message(STATUS "smf: Python 3 with CasADi and NumPy not found -- test_batch_casadi and bench_batch_planners disabled")
        endif()
    endif()
endif()

if(SMF_BUILD_TESTS)
    add_subdirectory(tests)
endif()

# ---- IPOPT adapter (optional) -------------------------------------------
if(SMF_BUILD_IPOPT_ADAPTER)
    target_sources(smf PRIVATE src/ipopt_adapter.cpp)
    target_compile_definitions(smf PUBLIC SMF_BUILD_IPOPT_ADAPTER=1)
endif()

# ---- C ABI shared library (libsmf_c + smf-solver.pc) --------------------
if(SMF_BUILD_C_API)
    add_library(smf_c SHARED src/smf_c.cpp
        $<$<BOOL:${SMF_OPENMP_OLD_RUNTIMES}>:src/openmp_old_runtime.cpp>)
    target_link_libraries(smf_c PRIVATE $<BUILD_INTERFACE:smf>)
    target_include_directories(smf_c PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    )
    target_compile_definitions(smf_c
        PRIVATE SMF_C_EXPORTS=1
        INTERFACE SMF_C_SHARED=1
    )
    set_target_properties(smf_c PROPERTIES
        SOVERSION 1
        VERSION   ${PROJECT_VERSION}
    )
    smf_stage_runtime_dlls(smf_c)
    if(UNIX AND NOT APPLE)
        target_link_options(smf_c PRIVATE
            "LINKER:--exclude-libs,ALL"
            "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/smf_c.map"
        )
        set_target_properties(smf_c PROPERTIES
            LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/smf_c.map"
        )
    endif()
    if(SMF_BUILD_TESTS)
        add_executable(test_c_api tests/test_c_api.cpp)
        target_link_libraries(test_c_api PRIVATE smf_c smf GTest::gtest_main)
        target_include_directories(test_c_api PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        smf_stage_runtime_dlls(test_c_api)
        if(WIN32)
            add_custom_command(TARGET test_c_api POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:smf_c> $<TARGET_FILE_DIR:test_c_api>
                VERBATIM)
        endif()
        add_test(NAME CApiTest COMMAND test_c_api)
    endif()
endif()
# ---- C ABI of smf_batch (libsmf_batch_c), for Python and other callers ----
if(TARGET smf_batch)
    add_library(smf_batch_c SHARED src/batch/smf_batch_c.cpp)
    target_link_libraries(smf_batch_c PRIVATE $<BUILD_INTERFACE:smf_batch>)
    target_include_directories(smf_batch_c PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    )
    target_compile_definitions(smf_batch_c
        PRIVATE SMF_BATCH_C_EXPORTS=1
        INTERFACE SMF_BATCH_C_SHARED=1
    )
    set_target_properties(smf_batch_c PROPERTIES
        SOVERSION 1
        VERSION   ${PROJECT_VERSION}
    )
    smf_stage_runtime_dlls(smf_batch_c)
    if(UNIX AND NOT APPLE)
        target_link_options(smf_batch_c PRIVATE
            "LINKER:--exclude-libs,ALL"
            "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/smf_batch_c.map"
        )
        set_target_properties(smf_batch_c PROPERTIES
            LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/smf_batch_c.map"
        )
    endif()
endif()

# ---- Benchmarks subdirectory --------------------------------------------
if(SMF_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# ---- Install targets ----------------------------------------------------
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(SMF_INSTALL_STATIC_LIBS
    "Install static C++ archives (smf, smf_metis, smf_amd) and C++ headers alongside the C ABI shared library"
    ON)

if(SMF_INSTALL_STATIC_LIBS)
    set(_smf_dev_install_targets smf)
    if(TARGET smf_metis)
        list(APPEND _smf_dev_install_targets smf_metis)
    endif()
    if(TARGET smf_amd)
        list(APPEND _smf_dev_install_targets smf_amd)
    endif()
    if(TARGET smf_batch)
        list(APPEND _smf_dev_install_targets smf_batch)
        set(_smf_header_filter "")
    else()
        set(_smf_header_filter PATTERN "batch" EXCLUDE PATTERN "smf_batch_c.h" EXCLUDE)
    endif()
    install(TARGETS ${_smf_dev_install_targets} EXPORT smfTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT development
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT development
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT development)
endif()
if(TARGET smf_c)
    install(TARGETS smf_c EXPORT smfTargets
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT runtime
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT runtime
                NAMELINK_COMPONENT development
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT development)
    configure_file(
        cmake/smf-solver.pc.in
        ${CMAKE_CURRENT_BINARY_DIR}/smf-solver.pc
        @ONLY)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/smf-solver.pc
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
        COMPONENT development)
endif()
if(TARGET smf_batch_c)
    install(TARGETS smf_batch_c EXPORT smfTargets
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT runtime
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT runtime
                NAMELINK_COMPONENT development
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT development)
    # smf_solver.batch compiles block functions at run time against these headers.
    set(SMF_PYTHON_INCLUDE_DIR "" CACHE STRING "Where a Python package installs the headers for block functions (empty: none)")
    if(SMF_PYTHON_INCLUDE_DIR)
        install(FILES include/smf/smf_batch_c.h
            DESTINATION ${SMF_PYTHON_INCLUDE_DIR}/smf COMPONENT runtime)
        install(FILES include/smf/batch/batch_solver.hpp include/smf/batch/registers.hpp include/smf/batch/vec.hpp
            DESTINATION ${SMF_PYTHON_INCLUDE_DIR}/smf/batch COMPONENT runtime)
    endif()
endif()
if(SMF_INSTALL_STATIC_LIBS)
    install(DIRECTORY include/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        COMPONENT development
        ${_smf_header_filter})
elseif(TARGET smf_c)
    install(FILES include/smf/smf_c.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/smf
        COMPONENT development)
endif()
if(NOT SMF_INSTALL_STATIC_LIBS AND TARGET smf_batch_c)
    # The C ABI of smf_batch and the headers block functions are compiled against.
    install(FILES include/smf/smf_batch_c.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/smf
        COMPONENT development)
    install(FILES include/smf/batch/batch_solver.hpp include/smf/batch/registers.hpp include/smf/batch/vec.hpp
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/smf/batch
        COMPONENT development)
endif()
if(TARGET smf_metis)
    # The vendored METIS/GKlib are in the installed libraries: ship their
    # licences and notices (third_party/README.md) with runtime artefacts too.
    install(FILES
        third_party/README.md
        third_party/LICENSE-Apache-2.0.txt
        third_party/metis/LICENSE
        DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/smf/third_party
        COMPONENT runtime)
    install(FILES third_party/gklib/LICENSE.txt
        DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/smf/third_party/gklib
        COMPONENT runtime)
endif()
if(TARGET smf_amd)
    # The same for the vendored AMD.
    install(FILES third_party/README.md
        DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/smf/third_party
        COMPONENT runtime)
    install(FILES third_party/amd/LICENSE.txt
        DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/smf/third_party/amd
        COMPONENT runtime)
endif()
if(SMF_BUILD_MA97_PLUGIN)
    # The plugin's MA97 interface follows hsl_ma97d.h (BSD): ship its notice.
    install(FILES third_party/LICENSE-hsl_ma97d.txt
        DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/smf/third_party
        COMPONENT runtime)
endif()
install(EXPORT smfTargets
    FILE smfTargets.cmake
    NAMESPACE smf::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/smf
    COMPONENT development)

set(SMF_LINKS_OPENMP OFF)
if(SMF_ENABLE_OPENMP AND TARGET OpenMP::OpenMP_CXX)
    set(SMF_LINKS_OPENMP ON)
endif()
set(SMF_LINKS_SYSTEM_METIS OFF)
if(SMF_HAS_METIS AND NOT SMF_METIS_THREADSAFE)
    set(SMF_LINKS_SYSTEM_METIS ON)
endif()
if(SMF_INSTALL_STATIC_LIBS)
    install(FILES cmake/FindSuiteSparseAMD.cmake cmake/FindMETIS.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/smf
        COMPONENT development)
endif()
configure_package_config_file(
    cmake/smfConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/smfConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/smf)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/smfConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY AnyNewerVersion)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/smfConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/smfConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/smf
    COMPONENT development)

# ---- HSL MA97 plugin (optional) -----------------------------------------
# Builds libsmf_ma97.so: an IPOPT-loadable shared library that implements
# the 7 HSL MA97 C interface functions backed by smf.  After install, use:
#   s_opts["linear_solver"] = "ma97";
#   s_opts["hsllib"]        = "/usr/local/lib/libsmf_ma97.so";
if(SMF_BUILD_MA97_PLUGIN)
    add_library(smf_ma97 SHARED src/smf_ma97_plugin.cpp
        $<$<BOOL:${SMF_OPENMP_OLD_RUNTIMES}>:src/openmp_old_runtime.cpp>)
    target_link_libraries(smf_ma97 PRIVATE smf)
    target_include_directories(smf_ma97 PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_target_properties(smf_ma97 PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS ON
        SOVERSION 1
        VERSION   1.0.0)
    smf_stage_runtime_dlls(smf_ma97)
    # ELF: the plugin exports its MA97 entry points only, not the symbols
    # of the static libraries in it (smf, the vendored METIS/GKlib), so a
    # host that also loads a system libmetis keeps the two copies apart.
    if(UNIX AND NOT APPLE)
        target_link_options(smf_ma97 PRIVATE "LINKER:--exclude-libs,ALL")
    endif()
    install(TARGETS smf_ma97
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT runtime
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT runtime
                NAMELINK_COMPONENT development
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT development)
    message(STATUS "smf: MA97 plugin enabled -- will build libsmf_ma97.so")
endif()


message(STATUS "")
message(STATUS "smf ${PROJECT_VERSION} configuration summary")
message(STATUS "  C++ standard  : ${CMAKE_CXX_STANDARD}")
if(NOT MSVC AND NOT SMF_SANITIZE)
    message(STATUS "  -march        : ${SMF_MARCH}")
endif()
message(STATUS "  OpenMP        : ${SMF_ENABLE_OPENMP}")
message(STATUS "  MKL           : ${SMF_USE_MKL}")
message(STATUS "  AMD found     : ${SMF_HAS_AMD} (system: ${SMF_LINKS_SYSTEM_AMD})")
message(STATUS "  METIS found   : ${SMF_HAS_METIS} (vendored, thread-safe: ${SMF_METIS_THREADSAFE})")
message(STATUS "  CHOLMOD found : ${SMF_HAS_CHOLMOD}")
message(STATUS "  MA27 (CoinHSL): ${SMF_HAS_MA27}")
message(STATUS "  MUMPS         : ${SMF_HAS_MUMPS}")
message(STATUS "  Deterministic : ${SMF_DETERMINISTIC}")
message(STATUS "  Build tests   : ${SMF_BUILD_TESTS}")
message(STATUS "  Build benchmarks: ${SMF_BUILD_BENCHMARKS}")
message(STATUS "  C API wrapper : ${SMF_BUILD_C_API}")
message(STATUS "  MA97 plugin   : ${SMF_BUILD_MA97_PLUGIN}")
if(SMF_BUILD_BATCH AND SMF_BATCH_DISPATCH)
    message(STATUS "  Batch solver  : ON (SSE2, AVX2 and AVX-512, chosen at run time)")
else()
    message(STATUS "  Batch solver  : ${SMF_BUILD_BATCH}")
endif()
message(STATUS "  CHOLMOD tests : ${SMF_BUILD_CHOLMOD_COMPARE}")
message(STATUS "  Sanitizers    : ${SMF_SANITIZE}")
message(STATUS "")
