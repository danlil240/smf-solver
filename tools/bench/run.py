"""Benchmark orchestration and environment inventory for SMF."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import random
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import run_wsl
import score


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _probe_command_stdout(cmd: List[str]) -> Optional[str]:
    """Best-effort command probe returning stripped stdout on rc=0, else None."""
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            stdout, _ = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return None
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    text = (stdout or "").strip()
    return text or None


_PANUA_HOLDER_LINE_RE = re.compile(r"(?i)^(\s*(?:\[PANUA\]\s*)?for\s+).+$")
_EMAIL_TOKEN_RE = re.compile(r"\S*@\S*")


def _redact_panua_license_output(text: Optional[str]) -> Optional[str]:
    """Redact license holder names and email tokens from check_license output."""
    if not text:
        return None
    redacted_lines: List[str] = []
    for line in text.splitlines():
        line = _PANUA_HOLDER_LINE_RE.sub(r"\1[REDACTED]", line)
        line = _EMAIL_TOKEN_RE.sub("[REDACTED]", line)
        redacted_lines.append(line)
    out = "\n".join(redacted_lines).strip()
    return out or None


def _probe_panua_license(panua_lib: Optional[str]) -> Optional[str]:
    """Best-effort redacted stdout summary from Panua check_license(.exe), or None."""
    if not panua_lib:
        return None
    try:
        bin_dir = pathlib.Path(panua_lib).resolve().parent.parent / "bin"
        names = ("check_license.exe", "check_license") if os.name == "nt" else ("check_license", "check_license.exe")
        for name in names:
            candidate = bin_dir / name
            if candidate.exists():
                return _redact_panua_license_output(_probe_command_stdout([str(candidate)]))
    except OSError:
        return None
    return None


def inventory_environment(build_dir: pathlib.Path) -> Dict[str, Any]:
    panua_lib = os.environ.get("SMF_PANUA_PARDISO_LIB") or None
    panua_lic = os.environ.get("PANUA_LIC_PATH") or None
    if panua_lic is None:
        default_lic = pathlib.Path.home() / "panua.lic"
        if default_lic.exists():
            panua_lic = str(default_lic)
    env_info: Dict[str, Any] = {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "cpu_count_logical": os.cpu_count() or 1,
        "blas_threads_env": {
            k: os.environ.get(k)
            for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
            if k in os.environ
        },
        # smf's pivoting policy (SMF_PIVOTING=static: the opt-in fast mode,
        # reported apart from the headline numbers).
        "smf_pivoting_env": {
            k: os.environ.get(k)
            for k in ("SMF_PIVOTING", "SMF_BENCH_PIVOTING")
            if k in os.environ
        },
        "panua_pardiso_lib": panua_lib,
        "panua_lic_path": panua_lic,
        "panua_license_check": _probe_panua_license(panua_lib),
        "gpu": _probe_command_stdout(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
        ),
        "cmake_cache": {},
    }
    cache_file = build_dir / "CMakeCache.txt"
    if cache_file.exists():
        for line in cache_file.read_text(encoding="utf-8", errors="replace").splitlines():
            for key in (
                "CMAKE_CXX_COMPILER:",
                "CMAKE_BUILD_TYPE:",
                "SMF_USE_MKL:",
                "SMF_HAS_OPENBLAS:",
                "SMF_BLAS_REFERENCE:",
                "SMF_HAS_AMD:",
                "SMF_HAS_METIS:",
                "SMF_HAS_CHOLMOD:",
                "SMF_HAS_MA27:",
                "SMF_HAS_MUMPS:",
            ):
                if line.startswith(key):
                    k, _, v = line.partition("=")
                    env_info["cmake_cache"][k.split(":")[0]] = v
    return env_info


def find_replay_binary(build_dir: pathlib.Path, explicit_binary: Optional[str]) -> Optional[pathlib.Path]:
    if explicit_binary:
        p = pathlib.Path(explicit_binary)
        return p if p.exists() else None
    candidates = [
        build_dir / "benchmarks" / "bench_replay",
        build_dir / "benchmarks" / "Release" / "bench_replay.exe",
        build_dir / "benchmarks" / "bench_replay.exe",
        build_dir / "benchmarks" / "bench_kkt_fixture_compare",
        build_dir / "benchmarks" / "Release" / "bench_kkt_fixture_compare.exe",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def replay_override_args(case: dict, seq_steps: Optional[str] = None,
                         ordering: Optional[str] = None) -> List[str]:
    """Per-case bench_replay overrides. The `ipopt` track only implies u = 1e-8;
    a case may additionally pin the smf ordering via a per-case "ordering"
    field (ad-hoc experiments only: the front-tier manifest carries no pin, so
    smf runs its plugin-equivalent defaults on the ipopt track, ruling R41).
    run.py's --ordering (all cases) wins over the per-case field, and
    --seq-steps N|all replaces bench_replay's default of 5 replayed steps on
    recorded sequences (e.g. `all` to time a whole IPOPT run's factorizations)."""
    args: List[str] = []
    pin = ordering or case.get("ordering")
    if pin:
        args += ["--ordering", str(pin)]
    if seq_steps and case.get("seq_values_path"):
        args += ["--seq-steps", str(seq_steps)]
    return args


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run SMF benchmark manifest in isolated subprocesses.")
    parser.add_argument("--manifest", required=True, help="Path to benchmark manifest JSON")
    parser.add_argument("--output", required=True, help="Output directory for JSONL and environment inventory")
    parser.add_argument("--trials", type=int, default=10, help="Number of measured trials (minimum 10 for qualification)")
    parser.add_argument("--warmups", type=int, default=2, help="Number of warmup trials")
    parser.add_argument("--require-baselines", action="store_true", help="Fail closed if required baselines are unavailable")
    parser.add_argument("--allow-short-trials", action="store_true", help="Allow <10 trials for smoke/unit testing")
    parser.add_argument("--build-dir", default="build", help="CMake build directory")
    parser.add_argument("--binary", default=None, help="Explicit benchmark runner binary")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for solver order")
    parser.add_argument("--timeout", type=float, default=300.0, help="Per-attempt subprocess timeout in seconds (nd24k rec at 1T needs ~76 s: untimed warmup + timed run)")
    parser.add_argument("--threads", default="1",
                        help="Comma-separated thread counts to sweep (e.g. 1,8,16); applied to smf, BLAS and OpenMP")
    parser.add_argument("--serial-solvers", default="ma27",
                        help="Comma-separated solvers that only run at 1 thread (no parallelism to measure)")
    parser.add_argument("--solvers", default=None, help="Comma-separated override of the manifest's solver list")
    parser.add_argument("--cases", default=None, help="Comma-separated matrix_id filter")
    parser.add_argument("--track-override", default=None, choices=score.OVERRIDE_TRACKS,
                        help="run every selected case once on this track instead of its manifest "
                             "track(s): one run per matrix_id, taking mode/sequence/settings from "
                             "its ipopt entry when it has one (per-case ordering pins dropped). "
                             "ipopt-plugin = smf with the IPOPT plugin's Control (smf only; other "
                             "solvers are skipped). See tools/bench/tracks.md")
    parser.add_argument("--seq-steps", default=None,
                        help="N|all: recorded factorizations bench_replay replays per warm sequence "
                             "(bench_replay's default is 5 evenly spaced steps)")
    parser.add_argument("--ordering", default=None,
                        choices=("amd", "metis", "matching", "auto", "auto_parallel"),
                        help="pin smf's ordering for every case (experiments only; wins over a per-case pin)")
    parser.add_argument("--runner", choices=("native", "wsl", "wsl-smf"), default="native",
                        help="'wsl' runs Linux-only solvers (ssids) through WSL2 via run_wsl.py; "
                             "'wsl-smf' also runs Linux OpenBLAS smf in WSL2 for OS-parity")
    args = parser.parse_args(argv)

    if args.trials < 10 and not args.allow_short_trials:
        print("error: qualification requires at least 10 measured trials (--trials >= 10)", file=sys.stderr)
        return 2

    manifest_path = pathlib.Path(args.manifest)
    if not manifest_path.exists():
        print(f"error: manifest not found: {manifest_path}", file=sys.stderr)
        return 2

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"error: invalid manifest JSON: {exc}", file=sys.stderr)
        return 2

    out_dir = pathlib.Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    build_dir = pathlib.Path(args.build_dir)

    env_info = inventory_environment(build_dir)
    (out_dir / "environment.json").write_text(json.dumps(env_info, indent=2) + "\n", encoding="utf-8")

    records_path = out_dir / "records.jsonl"
    if records_path.exists():
        records_path.unlink()

    cases = manifest.get("cases", [])
    if not cases:
        print("error: manifest contains no cases", file=sys.stderr)
        return 2
    if args.track_override:
        cases = score.track_override_cases(cases, args.track_override)

    solvers = args.solvers.split(",") if args.solvers else manifest.get("solvers", ["smf"])
    if args.track_override in score.OVERRIDE_TRACKS:
        skipped = [s for s in solvers if s != "smf"]
        if skipped:
            print(f"note: track {args.track_override} runs smf only; skipping {','.join(skipped)}",
                  file=sys.stderr)
        solvers = [s for s in solvers if s == "smf"]
        if not solvers:
            print(f"error: track {args.track_override} runs smf only and no smf is selected",
                  file=sys.stderr)
            return 2
    thread_list = [int(t) for t in args.threads.split(",") if t]
    if args.track_override == "ipopt-plugin" and os.environ.get("SMF_NUM_THREADS"):
        # The plugin's thread count (smf::plugin_num_threads()): SMF_NUM_THREADS,
        # else OMP_NUM_THREADS, which every run below exports as its --threads
        # value. SMF_NUM_THREADS in this environment overrides that.
        print(f"warning: SMF_NUM_THREADS={os.environ['SMF_NUM_THREADS']} overrides --threads on the "
              "ipopt-plugin track: its rows run (and record) the SMF_NUM_THREADS count",
              file=sys.stderr)
    serial_solvers = {x for x in args.serial_solvers.split(",") if x}
    case_filter = {x for x in args.cases.split(",") if x} if args.cases else None
    required_baselines = manifest.get("required_baselines", []) if args.require_baselines else []
    binary = find_replay_binary(build_dir, args.binary)

    rng = random.Random(args.seed)
    any_failure = False

    for case in cases:
        matrix_id = case["matrix_id"]
        if case_filter is not None and matrix_id not in case_filter:
            continue
        # (solver, threads) pairs that timed out or are unavailable on this
        # case: later attempts would only repeat that, so they are skipped.
        dead: set = set()
        sequence_id = case.get("sequence_id", matrix_id)
        family_id = case.get("family_id", sequence_id)
        mode = case.get("mode", "cold")
        track = case.get("track", "recommended")
        total_attempts = args.warmups + args.trials

        for threads, attempt_idx in [(t, a) for t in thread_list for a in range(total_attempts)]:
            is_warmup = attempt_idx < args.warmups
            trial_id = attempt_idx if is_warmup else (attempt_idx - args.warmups)
            ordered_solvers = list(solvers)
            rng.shuffle(ordered_solvers)

            for solver_id in ordered_solvers:
                if threads > 1 and solver_id in serial_solvers:
                    continue
                if (solver_id, threads) in dead:
                    continue
                wsl_solvers = run_wsl.WSL_SOLVERS | {"smf"} if args.runner == "wsl-smf" else run_wsl.WSL_SOLVERS
                use_wsl = args.runner in ("wsl", "wsl-smf") and solver_id in wsl_solvers
                if use_wsl or (binary is not None and binary.name.startswith("bench_replay")):
                    cmd = [
                        str(binary) if binary is not None else "bench_replay",
                        "--manifest",
                        str(manifest_path),
                        "--case",
                        matrix_id,
                        "--sequence-id",
                        sequence_id,
                        "--family-id",
                        family_id,
                        "--solver",
                        solver_id,
                        "--mode",
                        mode,
                        "--track",
                        track,
                        "--trial",
                        str(trial_id),
                        "--threads",
                        str(threads),
                        "--JsonlOut",
                        str(records_path),
                    ]
                    exported_mtype = None
                    if case.get("mtx_path"):
                        cmd.extend(["--mtx", str(case["mtx_path"])])
                    elif use_wsl and binary is not None:
                        # Built-in generated case: the Linux driver needs a file.
                        try:
                            mtx, exported_mtype = run_wsl.export_builtin_case(
                                binary, matrix_id, build_dir / "wsl_cases")
                            cmd.extend(["--mtx", str(mtx)])
                        except Exception as exc:  # noqa: BLE001
                            print(f"warning: {exc}", file=sys.stderr)
                    if case.get("matrix_type"):
                        cmd.extend(["--mtype", str(case["matrix_type"])])
                    elif exported_mtype:
                        cmd.extend(["--mtype", exported_mtype])
                    if case.get("seq_values_path"):
                        cmd.extend(["--seq-values", str(case["seq_values_path"])])
                    cmd.extend(replay_override_args(case, args.seq_steps, args.ordering))
                    if is_warmup:
                        cmd.append("--warmup")
                    t0 = time.perf_counter()
                    try:
                        env = dict(os.environ)
                        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                            env[var] = str(threads)
                        if solver_id == "smf":
                            # smf splits large fronts on its own threads; idle
                            # OpenBLAS workers only take cores from them.
                            env["OPENBLAS_NUM_THREADS"] = "1"
                        if solver_id == "panua_pardiso":
                            env.setdefault("PARDISOLICMESSAGE", "1")
                        lines_before = records_path.read_text(encoding="utf-8").count("\n") if records_path.exists() else 0
                        if use_wsl:
                            timeout_guard = max(1.0, args.timeout - 3.0)
                            if solver_id == "smf":
                                wsl_bin = args.binary if (args.binary and args.binary.startswith("/")) else None
                                cmd = run_wsl.wsl_smf_command(cmd[1:], threads, binary=wsl_bin, timeout_s=timeout_guard)
                            else:
                                cmd = run_wsl.wsl_command(cmd[1:], threads, timeout_s=timeout_guard)
                        proc = subprocess.run(
                            cmd,
                            capture_output=True,
                            text=True,
                            timeout=args.timeout,
                            env=env,
                        )
                        new_lines = []
                        if records_path.exists():
                            new_lines = records_path.read_text(encoding="utf-8").splitlines()[lines_before:]
                            if any('"outcome":"Unavailable"' in ln for ln in new_lines):
                                dead.add((solver_id, threads))
                        if use_wsl and not new_lines:
                            # No record: environment broken (dead) or a per-case driver failure.
                            outcome, why, env_dead = run_wsl.classify_no_record(
                                proc.returncode, proc.stderr or proc.stdout, solver_label=solver_id)
                            rec = run_wsl.unavailable_record(
                                case, solver_id, mode, track, trial_id, is_warmup, threads, why, outcome)
                            with records_path.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(rec) + "\n")
                            if env_dead or outcome == "Timeout":
                                dead.add((solver_id, threads))
                        if proc.returncode != 0 and not is_warmup:
                            if solver_id == "smf" or solver_id in required_baselines:
                                any_failure = True
                    except OSError as exc:
                        if not use_wsl:
                            raise
                        rec = run_wsl.unavailable_record(
                            case, solver_id, mode, track, trial_id, is_warmup, threads,
                            f"wsl.exe could not be started: {exc}")
                        with records_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec) + "\n")
                        dead.add((solver_id, threads))
                    except subprocess.TimeoutExpired:
                        if use_wsl:
                            run_wsl.kill_stray_drivers(pattern="bench_replay" if solver_id == "smf" else "ssids_replay")
                        rec = {
                            "schema_version": 1,
                            "matrix_id": matrix_id,
                            "sequence_id": sequence_id,
                            "family_id": family_id,
                            "solver_id": solver_id,
                            "mode": mode,
                            "track": track,
                            "trial_id": trial_id,
                            "warmup": is_warmup,
                            "threads": threads,
                            "outcome": "Timeout",
                            "reason": f"subprocess timed out after {args.timeout}s",
                            "wall_ms": (time.perf_counter() - t0) * 1000.0,
                            "peak_rss_bytes": -1,
                            "validation": {
                                "finite": False,
                                "eta_inf": None,
                                "omega": None,
                                "relative_residual": None,
                            },
                        }
                        with records_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec) + "\n")
                        if not use_wsl:
                            dead.add((solver_id, threads))
                        if not is_warmup and (solver_id == "smf" or solver_id in required_baselines):
                            any_failure = True
                else:
                    outcome = "Unavailable" if solver_id != "smf" else "Failed"
                    reason = "bench_replay binary not built or solver unavailable"
                    rec = {
                        "schema_version": 1,
                        "matrix_id": matrix_id,
                        "sequence_id": sequence_id,
                        "family_id": family_id,
                        "solver_id": solver_id,
                        "mode": mode,
                        "track": track,
                        "trial_id": trial_id,
                        "warmup": is_warmup,
                        "outcome": outcome,
                        "reason": reason,
                        "wall_ms": 0.0,
                        "peak_rss_bytes": -1,
                        "validation": {
                            "finite": False,
                            "eta_inf": None,
                            "omega": None,
                            "relative_residual": None,
                        },
                    }
                    with records_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    if not is_warmup and (solver_id == "smf" or solver_id in required_baselines):
                        any_failure = True

    return 1 if any_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
