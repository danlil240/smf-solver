# smf — Sparse Multifrontal Solver

`smf` is a C++20 sparse symmetric multifrontal direct solver inspired by HSL_MA97, supporting positive-definite Cholesky and indefinite LDLᵀ factorization with OpenMP tree-level parallelism and a clean adapter for IPOPT.

## Dependencies

- CMake ≥ 3.20
- GCC ≥ 10 or Clang ≥ 14 with C++20 support (GCC ≥ 11 for `SMF_BUILD_BATCH=ON`)
- BLAS and LAPACK (e.g. `libopenblas-dev`)
- OpenMP (included with GCC/Clang)
- SuiteSparse AMD (e.g. `libsuitesparse-dev`) — optional: without it smf builds its own copy
- METIS 5 (e.g. `libmetis-dev`) — optional but recommended
- GoogleTest (e.g. `libgtest-dev`) — required for tests

## How to build

Configure and build from the repository root with an out-of-source build directory:

```bash
cmake -S solver -B build
cmake --build build -- -j$(nproc)
```

To enable address/UB sanitizers:

```bash
cmake -S solver -B build -DSMF_SANITIZE=ON
cmake --build build -- -j$(nproc)
```

Available CMake options (all `ON` unless noted):

| Option                  | Default | Description                              |
|-------------------------|---------|------------------------------------------|
| `SMF_ENABLE_OPENMP`     | ON      | Enable OpenMP parallelism                |
| `SMF_USE_MKL`           | OFF     | Use Intel MKL instead of OpenBLAS        |
| `SMF_USE_METIS`         | ON      | Enable METIS 5 fill-reducing ordering    |
| `SMF_USE_SUITESPARSE_AMD` | ON   | Use the system's SuiteSparse AMD where found |
| `SMF_VENDORED_AMD` | ON   | Build the vendored AMD where the system's is not used |
| `SMF_DETERMINISTIC`     | OFF     | Enable reproducible (deterministic) mode |
| `SMF_KERNEL_DISPATCH`   | ON      | Builds for every x86-64 processor: hold the dense kernels for AVX2 too and choose at run time |
| `SMF_BUILD_TESTS`       | ON      | Build unit tests                         |
| `SMF_BUILD_BENCHMARKS`  | ON      | Build benchmarks                         |
| `SMF_SANITIZE`          | OFF     | Enable `-fsanitize=address,undefined`    |
| `SMF_BUILD_BATCH`       | OFF     | Build `smf_batch`, the interior-point solver for batches of similar problems (`include/smf/batch/`) |

## How to run tests

```bash
ctest --test-dir build --output-on-failure
```

With `SMF_BUILD_BATCH=ON` these include `BatchMath`, `BatchLdlt` and `BatchSolver`. `BatchCasadi` is added when CMake finds a Python 3 with CasADi and NumPy (`-DPython3_EXECUTABLE=...` selects one).
