#!/usr/bin/env bash
# Build the libraries that the wheels for older systems bundle, OpenBLAS and SuiteSparse AMD, into PREFIX.
#
#     packaging/python/build_deps.sh PREFIX
#
# For Linux with glibc 2.17 (in a manylinux2014 container) and for macOS 11, where the packaged ones do not fit: the
# AMD of CentOS 7 has another licence, and conda-forge's libraries bring the GCC runtime. Neither library needs a
# Fortran compiler here. Needs CMake and Ninja, and on macOS MACOSX_DEPLOYMENT_TARGET.
set -euo pipefail

prefix=${1:?usage: build_deps.sh PREFIX}
OPENBLAS_VERSION=${OPENBLAS_VERSION:-0.3.33}
OPENBLAS_SHA256=${OPENBLAS_SHA256:-6761af1d9f5d353ab4f0b7497be2643313b36c8f31caec0144bfef198e71e6ab}
SUITESPARSE_VERSION=7.10.1
SUITESPARSE_SHA256=9e2974e22dba26a3cffe269731339ae8e01365cfe921b06be6359902bd05862c

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

fetch() { # URL SHA256 DIRECTORY
    curl -fsSL --retry 3 -o "$work/source.tar.gz" "$1"
    if command -v sha256sum > /dev/null; then
        echo "$2  $work/source.tar.gz" | sha256sum -c -
    else
        echo "$2  $work/source.tar.gz" | shasum -a 256 -c -
    fi
    mkdir "$3"
    tar -xzf "$work/source.tar.gz" -C "$3" --strip-components=1
}

# Single-threaded, with locks: smf calls it from its own threads. DYNAMIC_ARCH picks the kernels at run time; TARGET
# is the oldest processor. Apple's own need no choice: M4 and later run a macOS that gets the wheel with Accelerate.
options=(USE_THREAD=0 USE_LOCKING=1 NOFORTRAN=1)
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) options+=(TARGET=VORTEX) ;;
    # The processors of Macs that run macOS 11, and Nehalem for Rosetta.
    Darwin-x86_64) options+=(TARGET=CORE2 DYNAMIC_ARCH=1 "DYNAMIC_LIST=NEHALEM SANDYBRIDGE HASWELL SKYLAKEX")
        # Apple's newer linker merges equal pieces of OpenBLAS's assembly kernels and leaves zeros where they were:
        # DGEMV and others then crash or give wrong results (OpenMathLib/OpenBLAS#6089).
        export LDFLAGS="${LDFLAGS:-} -Wl,-no_deduplicate" ;;
    Linux-x86_64) options+=(TARGET=PRESCOTT DYNAMIC_ARCH=1) ;;
    Linux-aarch64) options+=(TARGET=ARMV8 DYNAMIC_ARCH=1) ;;
    *) echo "build_deps.sh: unknown system $(uname -sm)" >&2; exit 1 ;;
esac
jobs=${JOBS:-$(getconf _NPROCESSORS_ONLN)}

fetch "https://github.com/OpenMathLib/OpenBLAS/releases/download/v$OPENBLAS_VERSION/OpenBLAS-$OPENBLAS_VERSION.tar.gz" \
    "$OPENBLAS_SHA256" "$work/openblas"
make -s -C "$work/openblas" -j"$jobs" "${options[@]}" libs netlib shared > "$work/openblas.log" 2>&1 ||
    { tail -n 60 "$work/openblas.log"; exit 1; }
make -s -C "$work/openblas" "${options[@]}" PREFIX="$prefix" install > /dev/null

fetch "https://github.com/DrTimothyAldenDavis/SuiteSparse/archive/refs/tags/v$SUITESPARSE_VERSION.tar.gz" \
    "$SUITESPARSE_SHA256" "$work/suitesparse"
cmake -S "$work/suitesparse" -B "$work/suitesparse-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_PREFIX_PATH="$prefix" \
    -DBLA_VENDOR=OpenBLAS \
    -DSUITESPARSE_ENABLE_PROJECTS="suitesparse_config;amd" \
    -DSUITESPARSE_USE_FORTRAN=OFF \
    -DSUITESPARSE_USE_OPENMP=OFF \
    -DBUILD_STATIC_LIBS=OFF \
    -DBUILD_TESTING=OFF
cmake --build "$work/suitesparse-build" -j"$jobs"
cmake --install "$work/suitesparse-build"
