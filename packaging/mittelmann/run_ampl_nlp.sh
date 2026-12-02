#!/usr/bin/env bash
# Run a directory of AMPL .nl problems through an IPOPT + smf binary,
# mirroring Hans Mittelmann's AMPL-NLP benchmark harness (/usr/bin/time,
# 7200 s default limit, one .ipo log per problem, plus summary.tsv).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

IPOPT_BIN=""
NL_DIR=""
OUT_DIR="${PWD}/results_ipopt_smf"
TIMEOUT=7200
THREADS=""
PROBLEMS=""
FORCE=0
EXTRA_OPTS=()

usage() {
  cat <<'EOF'
Usage: run_ampl_nlp.sh --nl-dir DIR [OPTIONS]

Run AMPL .nl problems through IPOPT + smf, writing per-problem .ipo logs
and a tab-separated summary (summary.tsv) with shifted geometric mean (10 s).

Options:
  --nl-dir DIR       Directory containing *.nl files (required; never modified)
  --ipopt BIN        Path to AMPL ipopt binary (default: ./install/bin/ipopt)
  --out-dir DIR      Output directory for *.ipo logs and summary.tsv (default: ./results_ipopt_smf)
  --timeout SEC      Per-problem wall-time limit in seconds (default: 7200)
  --threads N        Fix SMF_NUM_THREADS and OMP_NUM_THREADS to N (default: unset = auto P-cores)
  --extra-opt K=V    Pass an extra IPOPT option (repeatable, e.g. --extra-opt smf_scaling=dynamic)
  --problems LIST    Comma-separated subset of problem names without .nl suffix
  --force            Re-run problems that already have logs in --out-dir
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ipopt)      IPOPT_BIN="$2"; shift 2 ;;
    --nl-dir)     NL_DIR="$2"; shift 2 ;;
    --out-dir)    OUT_DIR="$2"; shift 2 ;;
    --timeout)    TIMEOUT="$2"; shift 2 ;;
    --threads)    THREADS="$2"; shift 2 ;;
    --extra-opt)  EXTRA_OPTS+=("$2"); shift 2 ;;
    --problems)   PROBLEMS="$2"; shift 2 ;;
    --force)      FORCE=1; shift ;;
    -h|--help)    usage; exit 0 ;;
    *)            echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$NL_DIR" ]]; then
  echo "ERROR: --nl-dir is required." >&2
  usage >&2
  exit 2
fi
[[ -d "$NL_DIR" ]] || { echo "ERROR: --nl-dir does not exist: $NL_DIR" >&2; exit 1; }
NL_DIR="$(cd "$NL_DIR" && pwd)"

if [[ -z "$IPOPT_BIN" ]]; then
  if [[ -x "${PWD}/install/bin/ipopt" ]]; then
    IPOPT_BIN="${PWD}/install/bin/ipopt"
  elif [[ -x "${SCRIPT_DIR}/install/bin/ipopt" ]]; then
    IPOPT_BIN="${SCRIPT_DIR}/install/bin/ipopt"
  else
    echo "ERROR: --ipopt not given and ./install/bin/ipopt not found." >&2
    exit 1
  fi
fi
[[ -x "$IPOPT_BIN" ]] || { echo "ERROR: IPOPT binary is not executable: $IPOPT_BIN" >&2; exit 1; }
IPOPT_BIN="$(cd "$(dirname "$IPOPT_BIN")" && pwd)/$(basename "$IPOPT_BIN")"

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
SUMMARY="$OUT_DIR/summary.tsv"

if [[ "$FORCE" -eq 1 || ! -f "$SUMMARY" ]]; then
  printf 'problem\tsolved\twall_s\tipopt_s\titers\texit\n' > "$SUMMARY"
fi

# Collect sorted .nl files
mapfile -t NL_FILES < <(find "$NL_DIR" -maxdepth 1 \( -type f -o -type l \) -name '*.nl' | sort)
if [[ ${#NL_FILES[@]} -eq 0 ]]; then
  echo "ERROR: No *.nl files found in $NL_DIR" >&2
  exit 1
fi

# Optional subset filter
declare -A WANT=()
if [[ -n "$PROBLEMS" ]]; then
  IFS=',' read -r -a _want_list <<< "$PROBLEMS"
  for p in "${_want_list[@]}"; do
    [[ -n "$p" ]] && WANT["${p%.nl}"]=1
  done
fi

# Track already-completed problems for resume
declare -A DONE=()
if [[ "$FORCE" -eq 0 && -f "$SUMMARY" ]]; then
  while IFS=$'\t' read -r p _rest; do
    [[ "$p" == "problem" || -z "$p" ]] && continue
    DONE["$p"]=1
  done < "$SUMMARY"
fi

if [[ -n "$THREADS" ]]; then
  export SMF_NUM_THREADS="$THREADS"
  export OMP_NUM_THREADS="$THREADS"
fi

TIME_BIN=""
if [[ -x /usr/bin/time ]]; then
  TIME_BIN="/usr/bin/time"
fi

TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/ipopt_smf_run.XXXXXX")"
trap 'rm -rf "$TMP_ROOT"' EXIT

printf 'IPOPT binary : %s\n' "$IPOPT_BIN"
printf 'NL directory : %s (%d files)\n' "$NL_DIR" "${#NL_FILES[@]}"
printf 'Output dir   : %s\n' "$OUT_DIR"
printf 'Timeout      : %s s\n' "$TIMEOUT"
printf 'Threads      : %s\n' "${THREADS:-auto}"
[[ ${#EXTRA_OPTS[@]} -gt 0 ]] && printf 'Extra opts   : %s\n' "${EXTRA_OPTS[*]}"
echo ""

HARD_TIMEOUT=$((TIMEOUT + 60))

for nl_path in "${NL_FILES[@]}"; do
  base="$(basename "$nl_path" .nl)"
  if [[ -n "$PROBLEMS" && -z "${WANT[$base]:-}" ]]; then
    continue
  fi
  log_file="$OUT_DIR/${base}.ipo"
  if [[ "$FORCE" -eq 0 && -n "${DONE[$base]:-}" && -f "$log_file" ]]; then
    printf '[skip] %-18s (already in summary.tsv)\n' "$base"
    continue
  fi

  # Symlink into scratch dir so --nl-dir can be read-only and never gets .sol files
  run_dir="$TMP_ROOT/$base"
  mkdir -p "$run_dir"
  ln -s "$nl_path" "$run_dir/${base}.nl"

  cmd=("$IPOPT_BIN" "$run_dir/$base" -AMPL "max_wall_time=${TIMEOUT}" "${EXTRA_OPTS[@]}")

  t0="$(date +%s.%N)"
  set +e
  if [[ -n "$TIME_BIN" ]]; then
    timeout -k 15 "$HARD_TIMEOUT" "$TIME_BIN" "${cmd[@]}" >"$log_file" 2>&1
    rc=$?
  else
    timeout -k 15 "$HARD_TIMEOUT" "${cmd[@]}" >"$log_file" 2>&1
    rc=$?
  fi
  set -e
  t1="$(date +%s.%N)"
  wall_s="$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.3f", (b - a) }')"
  rm -rf "$run_dir"

  # Parse key fields from the .ipo log
  exit_line="$(grep -m1 '^EXIT:' "$log_file" | sed 's/^EXIT:[[:space:]]*//' | tr '\t\r\n' '   ' || true)"
  [[ -z "$exit_line" && "$rc" -eq 124 ]] && exit_line="Hard Timeout (${HARD_TIMEOUT}s)"
  [[ -z "$exit_line" ]] && exit_line="Exit code ${rc}"

  iters="$(awk '/^Number of Iterations/ { print $NF; exit }' "$log_file" || true)"
  [[ -z "$iters" ]] && iters="-"

  ipopt_s="$(awk '/^Total seconds in IPOPT/ { print $NF; exit }' "$log_file" || true)"
  [[ -z "$ipopt_s" ]] && ipopt_s="-"

  solved=0
  if [[ "$exit_line" == "Optimal Solution Found."* || "$exit_line" == "Solved To Acceptable Level."* ]]; then
    solved=1
  fi

  printf '%s\t%d\t%s\t%s\t%s\t%s\n' "$base" "$solved" "$wall_s" "$ipopt_s" "$iters" "$exit_line" >> "$SUMMARY"
  printf '%-18s  %s  wall=%8ss  ipopt=%8ss  it=%-5s  %s\n' \
    "$base" "$([[ "$solved" -eq 1 ]] && echo 'OK  ' || echo 'FAIL')" "$wall_s" "$ipopt_s" "$iters" "$exit_line"
done

echo ""
echo "=== Summary ($SUMMARY) ==="
awk -F'\t' -v fail_pen="$TIMEOUT" '
  NR == 1 { next }
  {
    n++
    t = ($2 == 1) ? ($3 + 0.0) : (fail_pen + 0.0)
    if ($2 == 1) solved++
    sum_log += log(t + 10.0)
  }
  END {
    if (n > 0) {
      sgm = exp(sum_log / n) - 10.0
      printf "Solved: %d / %d  |  Shifted geometric mean (shift=10s, fail=%ds): %.2f s\n", solved, n, fail_pen, sgm
    }
  }
' "$SUMMARY"
