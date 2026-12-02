# Reproducible IPOPT + `smf` AMPL-NLP Benchmark Kit

Self-contained Linux build and run scripts for evaluating **IPOPT 3.14.20** with the open-source **`smf` 0.2.3** sparse symmetric multifrontal linear solver (`MIT` + vendored `Apache-2.0` METIS/GKlib; zero GPL components, no CoinHSL licence required) on AMPL `.nl` models such as the [Mittelmann AMPL-NLP benchmark](https://plato.asu.edu/ftp/ampl-nlp.html).

## Prerequisites (Ubuntu / Debian)

```bash
sudo apt-get update && sudo apt-get install -y --no-install-recommends \
  build-essential gfortran cmake ninja-build pkg-config curl patch python3 \
  libopenblas-dev libsuitesparse-dev time
```

> **BLAS backend:** OpenBLAS is used by default (recommended on AMD Ryzen CPUs and verified at parity with Intel MKL). Pass `--mkl` to `build_ipopt_smf.sh` if you prefer linking against an existing Intel MKL installation (`$MKLROOT`).

## 1. One-Command Build

```bash
bash build_ipopt_smf.sh
```

What this does (no `sudo`, nothing written outside `./install` and `./build-ipopt-smf`):

1. Downloads and SHA-256 verifies four pinned upstream source tarballs:
   - `smf-solver v0.2.3` (`danlil240/smf-solver`)
   - `COIN-OR ThirdParty-ASL 2.1.1` + `solvers-20241108.tgz`
   - `COIN-OR Ipopt 3.14.20`
2. Builds `libsmf_c.so` and `libsmf_ma97.so` (`-O3 -march=native`, OpenMP + OpenBLAS + SuiteSparse AMD + vendored thread-safe METIS).
3. Builds `ThirdParty-ASL` so IPOPT produces a standalone AMPL `ipopt` executable.
4. Patches IPOPT 3.14.20 with `IpSmfSolverInterface` (from `smf-solver v0.2.3`, proposed upstream in [coin-or/Ipopt#872](https://github.com/coin-or/Ipopt/discussions/872)) and links `-DIPOPT_HAS_SMF` with embedded RPATHs into `./install/bin/ipopt`.
   - **What the patch touches:** Only linear-solver registration (`IpSmfSolverInterface`, `IpAlgBuilder`, `IpLinearSolvers*`, `src/Makefile.*`). It makes **zero changes** to IPOPT's interior-point algorithm, barrier strategy, tolerances, or iteration limits.
   - `smf` becomes the built-in default linear solver, prints `running with linear solver smf 0.2.3 (...)` in IPOPT logs, and is immune to stock IPOPT's uninitialized `numneg_` bug ([coin-or/Ipopt#870](https://github.com/coin-or/Ipopt/issues/870)).
5. Runs an automated smoke test on `hs071.nl` and verifies optimality and objective value.

### Useful build options

| Flag | Effect |
|---|---|
| `--prefix DIR` | Install prefix (default: `./install`) |
| `--workdir DIR` | Download & build directory (default: `./build-ipopt-smf`) |
| `--jobs N` | Parallel build jobs (default: `nproc`) |
| `--march ARCH` | `-march=` value for `smf` (default: `native`; e.g. `x86-64-v3`) |
| `--mkl` | Link against Intel MKL (`$MKLROOT`) instead of OpenBLAS |
| `--stock-ipopt` | Build **completely unmodified** IPOPT 3.14.20 + ASL + `libsmf_ma97.so` + `./install/bin/ipopt-smf` wrapper |

## 2. Running AMPL `.nl` Problems

Single problem (no `LD_LIBRARY_PATH` or `ipopt.opt` required):

```bash
./install/bin/ipopt /path/to/problem.nl -AMPL
```

Batch run over a directory of `.nl` files (mirrors Mittelmann's `/usr/bin/time` + 7200 s wall-time setup; never writes `.sol` files into `--nl-dir`):

```bash
bash run_ampl_nlp.sh \
  --ipopt ./install/bin/ipopt \
  --nl-dir /path/to/ampl_nl_dir \
  --out-dir ./results_ipopt_smf \
  --timeout 7200
```

Outputs:
- `./results_ipopt_smf/<problem>.ipo` — full IPOPT + `/usr/bin/time` log per problem
- `./results_ipopt_smf/summary.tsv` — tab-separated table (`problem`, `solved`, `wall_s`, `ipopt_s`, `iters`, `exit`) plus shifted geometric mean (10 s shift).

### Thread control

By default (`SMF_NUM_THREADS` unset), `smf` automatically uses the machine's physical performance cores (e.g. 12 on Ryzen 9 5900X, 8 P-cores on hybrid Intel CPUs) while pinning inner BLAS calls appropriately to prevent oversubscription. Pass `--threads N` to `run_ampl_nlp.sh` (or export `SMF_NUM_THREADS=N`) to fix the thread count.

### Using completely unmodified IPOPT (`libsmf_ma97.so`)

If you prefer strictly unmodified upstream IPOPT:

- Either build with `bash build_ipopt_smf.sh --stock-ipopt` and run `./install/bin/ipopt-smf problem.nl -AMPL`,
- Or point any existing IPOPT binary that supports dynamic HSL loading (`hsllib`) at the built plugin:
  ```bash
  ipopt problem.nl -AMPL linear_solver=ma97 hsllib=./install/lib/libsmf_ma97.so
  ```
  (Note: an IPOPT built against the full CoinHSL archive removes the `hsllib` option; use the default native build above in that case.)
