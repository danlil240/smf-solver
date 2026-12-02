#!/usr/bin/env bash
# Build a self-contained, reproducible IPOPT 3.14.20 (AMPL/ASL) + smf 0.2.3
# installation on Linux.
#
# By default this builds:
#   - smf-solver v0.2.3 (libsmf_c.so + libsmf_ma97.so) against OpenBLAS
#   - COIN-OR ThirdParty-ASL 2.1.1 (AMPL solver interface)
#   - COIN-OR Ipopt 3.14.20 with native linear_solver=smf compiled in as default
#
# Everything installs into --prefix (default: ./install) with embedded RPATHs,
# requiring no sudo, no LD_LIBRARY_PATH, no CoinHSL, and no ipopt.opt file.
# Pass --stock-ipopt to build completely unmodified Ipopt 3.14.20 + libsmf_ma97.so.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---- Pinned upstream releases & SHA-256 checksums --------------------------
SMF_VERSION="0.2.3"
SMF_URL="https://github.com/danlil240/smf-solver/archive/refs/tags/v${SMF_VERSION}.tar.gz"
SMF_SHA256="e3f89b9415fd14c736e9547e5cded7ad051ea520675e40988b3b5dcdaa4ad09e"

IPOPT_VERSION="3.14.20"
IPOPT_URL="https://github.com/coin-or/Ipopt/archive/refs/tags/releases/${IPOPT_VERSION}.tar.gz"
IPOPT_SHA256="43bddd6fa793b1694aa94d6129fe3e4a8d452d97a84ef5f2ff721c8047c75605"

ASL_VERSION="2.1.1"
ASL_URL="https://github.com/coin-or-tools/ThirdParty-ASL/archive/refs/tags/releases/${ASL_VERSION}.tar.gz"
ASL_SHA256="ce57f1abf517d8eee479c88f59b7150ca81b132843a794e456bbab7e3dc2e1dc"

SOLVERS_VERSION="20241108"
SOLVERS_URL="https://coin-or-tools.github.io/ThirdParty-ASL/solvers-${SOLVERS_VERSION}.tgz"
SOLVERS_SHA256="7ffe7541a5b1a347124f909a0e260c1784f698b78ff24b145d0b11be635292e5"

# ---- Defaults --------------------------------------------------------------
PREFIX="${PWD}/install"
WORKDIR="${PWD}/build-ipopt-smf"
JOBS="$(nproc 2>/dev/null || echo 4)"
MARCH="native"
STOCK_IPOPT=0
USE_MKL=0
RUN_SMOKE=1
ALLOW_NO_AMD=0

usage() {
  cat <<'EOF'
Usage: build_ipopt_smf.sh [OPTIONS]

Build a self-contained AMPL-enabled IPOPT 3.14.20 + smf 0.2.3 installation.

Options:
  --prefix DIR       Install prefix (default: ./install)
  --workdir DIR      Download & build directory (default: ./build-ipopt-smf)
  --jobs N           Parallel build jobs (default: nproc)
  --march ARCH       Compiler -march flag for smf (default: native; e.g. x86-64-v3)
  --stock-ipopt      Build unmodified Ipopt 3.14.20 + libsmf_ma97.so shim + ipopt-smf wrapper
  --mkl              Link against Intel MKL ($MKLROOT) instead of OpenBLAS
  --allow-no-amd     Continue if SuiteSparse AMD headers are not installed (not recommended)
  --no-smoke         Skip the HS071 AMPL .nl smoke test
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix)       PREFIX="$2"; shift 2 ;;
    --workdir)      WORKDIR="$2"; shift 2 ;;
    --jobs|-j)      JOBS="$2"; shift 2 ;;
    --march)        MARCH="$2"; shift 2 ;;
    --stock-ipopt)  STOCK_IPOPT=1; shift ;;
    --mkl)          USE_MKL=1; shift ;;
    --allow-no-amd) ALLOW_NO_AMD=1; shift ;;
    --no-smoke)     RUN_SMOKE=0; shift ;;
    -h|--help)      usage; exit 0 ;;
    *)              echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

mkdir -p "$PREFIX" "$WORKDIR"
PREFIX="$(cd "$PREFIX" && pwd)"
WORKDIR="$(cd "$WORKDIR" && pwd)"
DL_DIR="$WORKDIR/downloads"
SRC_DIR="$WORKDIR/src"
mkdir -p "$DL_DIR" "$SRC_DIR"

log() {
  printf '\n==> %s\n' "$*"
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

# ---- Preflight dependency check --------------------------------------------
log "Checking build prerequisites"
missing_cmds=()
for cmd in cmake gcc g++ gfortran make patch pkg-config tar python3; do
  command -v "$cmd" >/dev/null 2>&1 || missing_cmds+=("$cmd")
done
if ! command -v curl >/dev/null 2>&1 && ! command -v wget >/dev/null 2>&1; then
  missing_cmds+=("curl")
fi
if ! command -v sha256sum >/dev/null 2>&1 && ! command -v shasum >/dev/null 2>&1; then
  missing_cmds+=("sha256sum")
fi

missing_libs=()
if [[ "$USE_MKL" -eq 1 ]]; then
  if [[ -z "${MKLROOT:-}" ]] && [[ ! -d /opt/intel/oneapi/mkl/latest ]]; then
    missing_libs+=("Intel MKL (set MKLROOT or source /opt/intel/oneapi/setvars.sh)")
  fi
else
  if ! pkg-config --exists openblas 2>/dev/null \
     && ! ldconfig -p 2>/dev/null | grep -q 'libopenblas\.so' \
     && [[ ! -e /usr/lib/x86_64-linux-gnu/libopenblas.so ]] \
     && [[ ! -e /usr/lib64/libopenblas.so ]]; then
    missing_libs+=("libopenblas-dev")
  fi
fi

has_amd=0
for p in /usr/include/suitesparse/amd.h /usr/include/amd.h \
         /usr/local/include/suitesparse/amd.h /usr/local/include/amd.h; do
  if [[ -f "$p" ]]; then
    has_amd=1
    break
  fi
done
if [[ "$has_amd" -eq 0 && "$ALLOW_NO_AMD" -eq 0 ]]; then
  missing_libs+=("libsuitesparse-dev")
fi

if [[ ${#missing_cmds[@]} -gt 0 || ${#missing_libs[@]} -gt 0 ]]; then
  echo "Missing build prerequisites:" >&2
  [[ ${#missing_cmds[@]} -gt 0 ]] && echo "  Commands : ${missing_cmds[*]}" >&2
  [[ ${#missing_libs[@]} -gt 0 ]] && echo "  Libraries: ${missing_libs[*]}" >&2
  echo "" >&2
  echo "On Ubuntu/Debian, install them with:" >&2
  echo "  sudo apt-get update && sudo apt-get install -y --no-install-recommends \\" >&2
  echo "    build-essential gfortran cmake ninja-build pkg-config curl patch python3 \\" >&2
  echo "    libopenblas-dev libsuitesparse-dev time" >&2
  exit 1
fi

# ---- Download & verify helper ----------------------------------------------
sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

fetch_verified() {
  local name="$1" url="$2" expected="$3"
  local dest="$DL_DIR/$name"
  if [[ -f "$dest" ]]; then
    local got
    got="$(sha256_of "$dest")"
    if [[ "$got" == "$expected" ]]; then
      echo "  [cached] $name (sha256 ok)"
      return 0
    fi
    echo "  [stale]  $name checksum mismatch; re-downloading"
    rm -f "$dest"
  fi
  echo "  [fetch]  $url"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$url" -o "$dest.tmp"
  else
    wget -qO "$dest.tmp" "$url"
  fi
  mv "$dest.tmp" "$dest"
  local got
  got="$(sha256_of "$dest")"
  if [[ "$got" != "$expected" ]]; then
    rm -f "$dest"
    die "SHA-256 mismatch for $name: expected $expected, got $got"
  fi
  echo "  [ok]     $name (sha256 verified)"
}

log "Downloading and verifying pinned source tarballs"
fetch_verified "smf-solver-v${SMF_VERSION}.tar.gz" "$SMF_URL" "$SMF_SHA256"
fetch_verified "ThirdParty-ASL-releases-${ASL_VERSION}.tar.gz" "$ASL_URL" "$ASL_SHA256"
fetch_verified "solvers-${SOLVERS_VERSION}.tgz" "$SOLVERS_URL" "$SOLVERS_SHA256"
fetch_verified "Ipopt-releases-${IPOPT_VERSION}.tar.gz" "$IPOPT_URL" "$IPOPT_SHA256"

# ---- 1. Build & install smf-solver v0.2.3 ----------------------------------
log "Building smf-solver v${SMF_VERSION} (march=${MARCH}, mkl=${USE_MKL})"
SMF_SRC="$SRC_DIR/smf-solver-${SMF_VERSION}"
rm -rf "$SMF_SRC" "$WORKDIR/build-smf"
tar -xzf "$DL_DIR/smf-solver-v${SMF_VERSION}.tar.gz" -C "$SRC_DIR"

CMAKE_GEN_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  CMAKE_GEN_ARGS=(-G Ninja)
fi

SMF_MKL_FLAG="OFF"
[[ "$USE_MKL" -eq 1 ]] && SMF_MKL_FLAG="ON"
SMF_AMD_FLAG="ON"
[[ "$has_amd" -eq 0 ]] && SMF_AMD_FLAG="OFF"

cmake -S "$SMF_SRC/solver" -B "$WORKDIR/build-smf" "${CMAKE_GEN_ARGS[@]}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DCMAKE_INSTALL_LIBDIR=lib \
  -DSMF_USE_MKL="$SMF_MKL_FLAG" \
  -DSMF_MARCH="$MARCH" \
  -DSMF_USE_SUITESPARSE_AMD="$SMF_AMD_FLAG" \
  -DSMF_BUILD_C_API=ON \
  -DSMF_BUILD_MA97_PLUGIN=ON \
  -DSMF_INSTALL_STATIC_LIBS=OFF \
  -DSMF_BUILD_TESTS=OFF \
  -DSMF_BUILD_BENCHMARKS=OFF

cmake --build "$WORKDIR/build-smf" -j "$JOBS"
cmake --install "$WORKDIR/build-smf"

[[ -f "$PREFIX/lib/pkgconfig/smf-solver.pc" ]] || die "smf-solver.pc not installed"
[[ -f "$PREFIX/lib/libsmf_c.so" ]]             || die "libsmf_c.so not installed"
[[ -f "$PREFIX/lib/libsmf_ma97.so" ]]          || die "libsmf_ma97.so not installed"

# ---- 2. Build & install COIN-OR ThirdParty-ASL 2.1.1 -----------------------
log "Building COIN-OR ThirdParty-ASL ${ASL_VERSION} (solvers-${SOLVERS_VERSION})"
ASL_SRC="$SRC_DIR/ThirdParty-ASL-releases-${ASL_VERSION}"
rm -rf "$ASL_SRC" "$WORKDIR/build-asl"
tar -xzf "$DL_DIR/ThirdParty-ASL-releases-${ASL_VERSION}.tar.gz" -C "$SRC_DIR"
tar -xzf "$DL_DIR/solvers-${SOLVERS_VERSION}.tgz" -C "$ASL_SRC"
(cd "$ASL_SRC" && patch -p0 < errjmp.patch)

mkdir -p "$WORKDIR/build-asl"
(
  cd "$WORKDIR/build-asl"
  "$ASL_SRC/configure" \
    --prefix="$PREFIX" \
    --libdir="$PREFIX/lib" \
    CFLAGS="-O3 -fPIC"
  make -j "$JOBS"
  make install
)
[[ -f "$PREFIX/lib/pkgconfig/coinasl.pc" ]] || die "coinasl.pc not installed"

# ---- 3. Build & install COIN-OR Ipopt 3.14.20 ------------------------------
if [[ "$USE_MKL" -eq 1 ]]; then
  MKLROOT="${MKLROOT:-/opt/intel/oneapi/mkl/latest}"
  LAPACK_LFLAGS="-L${MKLROOT}/lib/intel64 -L${MKLROOT}/lib -Wl,-rpath,${MKLROOT}/lib/intel64 -Wl,-rpath,${MKLROOT}/lib -lmkl_intel_lp64 -lmkl_sequential -lmkl_core -lpthread -lm -ldl"
else
  LAPACK_LFLAGS="-lopenblas"
fi

IPOPT_SRC="$SRC_DIR/Ipopt-releases-${IPOPT_VERSION}"
rm -rf "$IPOPT_SRC" "$WORKDIR/build-ipopt"
tar -xzf "$DL_DIR/Ipopt-releases-${IPOPT_VERSION}.tar.gz" -C "$SRC_DIR"

export PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"

if [[ "$STOCK_IPOPT" -eq 0 ]]; then
  log "Patching Ipopt ${IPOPT_VERSION} with native linear_solver=smf (IpSmfSolverInterface)"
  python3 "$SMF_SRC/tools/ipopt/smf-linear-solver/apply_to_ipopt.py" "$IPOPT_SRC"

  # Align IpSmfSolverInterface's dynamic scaling & timing hooks with IPOPT's
  # Ma97SolverInterface (SWITCH_OD_ND_REUSE) so v0.2.3's cascade-scaling guard
  # activates identically to libsmf_ma97 on delay-cascade problems (e.g. qcqp1500-1c).
  python3 - "$IPOPT_SRC/src/Algorithm/LinearSolvers/IpSmfSolverInterface.cpp" <<'PYEOF'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
txt = p.read_text(encoding="utf-8")
repls = [
    ("scaling_mode_(SCALE_MODE_AUTO),", "scaling_mode_(SCALE_MODE_DYNAMIC),"),
    (
        '      "smf_scaling",\n      "Scaling strategy for smf.",\n      "auto",\n'
        '      "auto", "Native smf unscaled-first with scale-on-delay rescue",\n'
        '      "dynamic", "Start unscaled, switch to reused MC64 matching on high delays or quality increase",',
        '      "smf_scaling",\n      "Scaling strategy for smf.",\n      "dynamic",\n'
        '      "dynamic", "Start unscaled, switch to reused MC64 matching on high delays or quality increase",\n'
        '      "auto", "Native smf unscaled-first with scale-on-delay rescue",',
    ),
    (
        "      double* scale_ptr = NULL;\n\n      if( scaling_mode_ == SCALE_MODE_DYNAMIC )",
        "      double* scale_ptr = NULL;\n"
        "      const bool did_rescale = (scaling_mode_ == SCALE_MODE_DYNAMIC && dynamic_active_ && rescale_);\n\n"
        "      if( scaling_mode_ == SCALE_MODE_DYNAMIC )",
    ),
    (
        "      const int rc = smf_ipm_factor_fn_(session_, SMF_INDEF, val_, &fc, &info, scale_ptr);\n\n"
        "      /* Always update numneg_ BEFORE inertia checks (immune to coin-or/Ipopt#870). */\n"
        "      numneg_ = info.num_neg;\n"
        "      numdelay_ = info.num_delay;\n"
        "      pivtol_changed_ = false;",
        "      if( HaveIpData() ) IpData().TimingStats().LinearSystemFactorization().Start();\n"
        "      const int rc = smf_ipm_factor_fn_(session_, SMF_INDEF, val_, &fc, &info, scale_ptr);\n"
        "      if( HaveIpData() ) IpData().TimingStats().LinearSystemFactorization().End();\n\n"
        "      /* Always update numneg_ BEFORE inertia checks (immune to coin-or/Ipopt#870). */\n"
        "      numneg_ = info.num_neg;\n"
        "      pivtol_changed_ = false;",
    ),
    (
        "      if( scaling_mode_ == SCALE_MODE_DYNAMIC && !dynamic_active_ &&\n"
        "          info.num_delay > static_cast<int>(0.05 * ndim_) )\n"
        "      {\n"
        "         dynamic_active_ = true;\n"
        "         rescale_ = true;\n"
        "      }",
        "      if( scaling_mode_ == SCALE_MODE_DYNAMIC )\n"
        "      {\n"
        "         if( did_rescale ) numdelay_ = info.num_delay;\n"
        "         if( info.num_delay - numdelay_ > static_cast<int>(0.05 * ndim_) )\n"
        "         {\n"
        "            dynamic_active_ = true;\n"
        "            rescale_ = true;\n"
        "         }\n"
        "      }",
    ),
    (
        "   const int rc = smf_ipm_solve_fn_(session_, SMF_SOLVE_FULL, nrhs, rhs_vals, ndim_, &control_, &info);",
        "   if( HaveIpData() ) IpData().TimingStats().LinearSystemBackSolve().Start();\n"
        "   const int rc = smf_ipm_solve_fn_(session_, SMF_SOLVE_FULL, nrhs, rhs_vals, ndim_, &control_, &info);\n"
        "   if( HaveIpData() ) IpData().TimingStats().LinearSystemBackSolve().End();",
    ),
]
for old, new in repls:
    assert old in txt, f"Anchor not found in IpSmfSolverInterface.cpp: {old[:60]}"
    txt = txt.replace(old, new, 1)
p.write_text(txt, encoding="utf-8")
PYEOF

  SMF_CFLAGS="$(pkg-config --cflags smf-solver)"
  SMF_LIBS="$(pkg-config --libs-only-l smf-solver)"

  log "Building Ipopt ${IPOPT_VERSION} + ASL + built-in linear_solver=smf"
  mkdir -p "$WORKDIR/build-ipopt"
  (
    cd "$WORKDIR/build-ipopt"
    "$IPOPT_SRC/configure" \
      --prefix="$PREFIX" \
      --libdir="$PREFIX/lib" \
      --disable-java \
      --without-hsl \
      --without-mumps \
      --with-lapack-lflags="$LAPACK_LFLAGS" \
      CPPFLAGS="-DIPOPT_HAS_SMF ${SMF_CFLAGS}" \
      LDFLAGS="-L${PREFIX}/lib -Wl,-rpath,${PREFIX}/lib" \
      LIBS="${SMF_LIBS}"
    make -j "$JOBS"
    make install
  )
else
  log "Building unmodified stock Ipopt ${IPOPT_VERSION} + ASL (for libsmf_ma97.so shim)"
  mkdir -p "$WORKDIR/build-ipopt"
  (
    cd "$WORKDIR/build-ipopt"
    "$IPOPT_SRC/configure" \
      --prefix="$PREFIX" \
      --libdir="$PREFIX/lib" \
      --disable-java \
      --without-hsl \
      --without-mumps \
      --with-lapack-lflags="$LAPACK_LFLAGS" \
      LDFLAGS="-L${PREFIX}/lib -Wl,-rpath,${PREFIX}/lib"
    make -j "$JOBS"
    make install
  )

  cat > "$PREFIX/bin/ipopt-smf" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
BIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${BIN_DIR}/ipopt" "$@" linear_solver=ma97 "hsllib=${BIN_DIR}/../lib/libsmf_ma97.so"
EOF
  chmod +x "$PREFIX/bin/ipopt-smf"
fi

[[ -x "$PREFIX/bin/ipopt" ]] || die "AMPL ipopt executable was not built"

# ---- 4. Smoke test on HS071 (.nl) ------------------------------------------
if [[ "$RUN_SMOKE" -eq 1 ]]; then
  log "Running HS071 AMPL .nl smoke test"
  SMOKE_DIR="$WORKDIR/smoke"
  rm -rf "$SMOKE_DIR"
  mkdir -p "$SMOKE_DIR"
  if [[ -f "$SCRIPT_DIR/hs071.nl" ]]; then
    cp "$SCRIPT_DIR/hs071.nl" "$SMOKE_DIR/hs071.nl"
  else
    cat > "$SMOKE_DIR/hs071.nl" <<'EOF'
g3 0 1 0	# problem hs071
 4 2 1 0 1	# vars, constraints, objectives, ranges, eqns
 2 1	# nonlinear constraints, objectives
 0 0	# network constraints: nonlinear, linear
 4 4 4	# nonlinear vars in constraints, objectives, both
 0 0 0 1	# linear network variables; functions; arith, flags
 0 0 0 0 0	# discrete variables: binary, integer, nonlinear (b,c,o)
 8 4	# nonzeros in Jacobian, gradients
 0 0	# max name lengths: constraints, variables
 0 0 0 0 0	# common exprs: b,c,o,c1,o1
b
0 1 5
0 1 5
0 1 5
0 1 5
x4
0 1
1 5
2 5
3 1
r
2 25
4 40
C0
o2
o2
o2
v0
v1
v2
v3
C1
o54
4
o5
v0
n2
o5
v1
n2
o5
v2
n2
o5
v3
n2
O0 0
o2
o2
v0
v3
o54
3
v0
v1
v2
k3
2
4
6
J0 4
0 0
1 0
2 0
3 0
J1 4
0 0
1 0
2 0
3 0
G0 4
0 0
1 0
2 1
3 0
EOF
  fi

  SMOKE_LOG="$SMOKE_DIR/hs071.log"
  if [[ "$STOCK_IPOPT" -eq 0 ]]; then
    "$PREFIX/bin/ipopt" "$SMOKE_DIR/hs071" -AMPL >"$SMOKE_LOG" 2>&1
    grep -q "running with linear solver smf ${SMF_VERSION}" "$SMOKE_LOG" \
      || { cat "$SMOKE_LOG"; die "Smoke test did not report smf ${SMF_VERSION}"; }
  else
    SMF_PLUGIN_STATS=1 "$PREFIX/bin/ipopt-smf" "$SMOKE_DIR/hs071" -AMPL >"$SMOKE_LOG" 2>&1
    grep -q '\[smf_ma97\]' "$SMOKE_LOG" \
      || { cat "$SMOKE_LOG"; die "Smoke test did not load libsmf_ma97.so"; }
  fi
  grep -q "EXIT: Optimal Solution Found\." "$SMOKE_LOG" \
    || { cat "$SMOKE_LOG"; die "Smoke test did not reach Optimal Solution Found"; }
  grep -q "1\.7014017" "$SMOKE_LOG" \
    || { cat "$SMOKE_LOG"; die "Smoke test objective mismatch"; }

  grep -E "This is Ipopt|Objective\.\.\.|EXIT:|\[smf_ma97\]" "$SMOKE_LOG" | head -n 8
  echo "  [PASS] HS071 solved cleanly."
fi

# ---- Summary ---------------------------------------------------------------
log "Build complete"
echo "  Install prefix : $PREFIX"
echo "  AMPL binary    : $PREFIX/bin/ipopt"
echo "  smf C library  : $PREFIX/lib/libsmf_c.so"
echo "  smf MA97 shim  : $PREFIX/lib/libsmf_ma97.so"
if [[ "$STOCK_IPOPT" -eq 0 ]]; then
  echo ""
  echo "Run a single AMPL .nl problem (smf is the default linear solver):"
  echo "  $PREFIX/bin/ipopt /path/to/problem.nl -AMPL"
else
  echo "  smf wrapper    : $PREFIX/bin/ipopt-smf"
  echo ""
  echo "Run a single AMPL .nl problem via the stock IPOPT + libsmf_ma97 wrapper:"
  echo "  $PREFIX/bin/ipopt-smf /path/to/problem.nl -AMPL"
fi
echo ""
echo "Run a directory of .nl problems:"
echo "  ${SCRIPT_DIR}/run_ampl_nlp.sh --ipopt ${PREFIX}/bin/$([[ "$STOCK_IPOPT" -eq 1 ]] && echo ipopt-smf || echo ipopt) --nl-dir /path/to/nl_dir --out-dir ./results_smf"
