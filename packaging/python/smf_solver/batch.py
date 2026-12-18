"""smf_batch from Python: many nonlinear programs of one structure, solved at once.

    min f(x; p)   subject to   row_lower <= g(x; p) <= row_upper,   x_lower <= x <= x_upper

f and g are sums of blocks written in CasADi. compile() turns them into C++ functions that work on several problems at
once (one per SIMD lane) and builds them with the system's C++ compiler; the library is kept in a cache, so the next run
loads it at once. A Structure says which variables, rows and parameters each use of a block works on; a Solver analyses
it once and solves batches of problems that differ in their numbers:

    import casadi as ca
    import numpy as np
    from smf_solver import batch

    z, p = ca.SX.sym("z", 3), ca.SX.sym("p", 1)       # [angle, rate, next angle], [time step]
    step = batch.Block("step", z, p, objective=ca.sumsqr(z[1]), rows=z[0] + p[0] * z[1] - z[2])
    blocks = batch.compile([step])

    N = 50                                            # angles 0..N, rates 0..N-1
    s = batch.Structure(num_vars=2 * N + 1, num_rows=N, num_params=1)
    k = np.arange(N)
    s.add(blocks.step, vars=np.stack([k, N + 1 + k, k + 1], axis=1), rows=k[:, None], params=np.zeros((N, 1), int))

    solver = batch.Solver(s, x_lower=..., x_upper=..., threads=8)
    r = solver.solve(start=X0, params=P)              # X0: (problems, variables), P: (problems, parameters)
    r.x, r.status, r.objective                        # one row or entry per problem
    r2 = solver.solve(params=P2, warm=r)              # from r's solutions and multipliers

Arrays with one row (or 1-D) hold the numbers of every problem; arrays with one row per problem differ between them.
Bounds of 1e19 and beyond, and infinities, are infinite. The library is libsmf_batch_c (SMF_BATCH_LIB overrides where it
is found) and is built when smf is configured with -DSMF_BUILD_BATCH=ON.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Iterable, Optional, Sequence

try:
    import numpy as np
except ModuleNotFoundError as e:
    if e.name != "numpy":
        raise
    raise ModuleNotFoundError(
        "smf_solver.batch needs NumPy (and CasADi for batch.compile); install them with "
        "pip install \"smf-solver[batch]\" or pip install numpy casadi", name=e.name) from e

from . import _find_library, _load_dll_with_dir

__all__ = [
    "Block",
    "Blocks",
    "Structure",
    "Solver",
    "Results",
    "compile",
    "write_sources",
    "load",
    "include_dir",
    "library_path",
    "instruction_set",
    "native_lanes",
    "STATUS_NAMES",
]

#: Status of a problem, by its code in Results.status.
STATUS_NAMES = ("solved", "acceptable", "max_iterations", "infeasible", "restoration_failed", "step_failed",
                "tiny_step", "invalid_number", "invalid_problem", "time_limit")
SOLVED, ACCEPTABLE, MAX_ITERATIONS, INFEASIBLE, RESTORATION_FAILED, STEP_FAILED, TINY_STEP, INVALID_NUMBER, \
    INVALID_PROBLEM, TIME_LIMIT = range(10)

_ABI_VERSION = 1


def __getattr__(name: str) -> Any:
    if name == "Block":  # needs CasADi; imported when first used
        from .casadi_blocks import Block
        return Block
    raise AttributeError(name)


# ---- The C ABI (smf/smf_batch_c.h) -----------------------------------------------------------------------------------

_c_int_p = ctypes.POINTER(ctypes.c_int)


class _BlockType(ctypes.Structure):
    _fields_ = [("num_vars", ctypes.c_int), ("num_params", ctypes.c_int), ("num_rows", ctypes.c_int),
                ("jac_nnz", ctypes.c_int), ("jac_row", _c_int_p), ("jac_col", _c_int_p),
                ("hess_nnz", ctypes.c_int), ("hess_row", _c_int_p), ("hess_col", _c_int_p),
                ("values", ctypes.c_void_p * 4), ("derivatives", ctypes.c_void_p * 4)]


class _Problem(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in ("start", "x_lower", "x_upper", "row_lower", "row_upper", "params",
                                                     "row_mult", "x_lower_mult", "x_upper_mult")]


class _Options(ctypes.Structure):
    _fields_ = [("abi_version", ctypes.c_int), ("struct_size", ctypes.c_int), ("tolerance", ctypes.c_double),
                ("max_iterations", ctypes.c_int), ("threads", ctypes.c_int), ("lanes", ctypes.c_int),
                ("attempts", ctypes.c_int), ("race", ctypes.c_int), ("max_seconds", ctypes.c_double)]


class _Result(ctypes.Structure):
    _fields_ = [("x", ctypes.c_void_p), ("row_mult", ctypes.c_void_p), ("x_lower_mult", ctypes.c_void_p),
                ("x_upper_mult", ctypes.c_void_p), ("status", ctypes.c_int), ("iterations", ctypes.c_int),
                ("restoration_iterations", ctypes.c_int), ("factorizations", ctypes.c_int), ("starts", ctypes.c_int),
                ("objective", ctypes.c_double), ("violation", ctypes.c_double), ("message", ctypes.c_char * 128)]


class _Stats(ctypes.Structure):
    _fields_ = [(n, ctypes.c_double) for n in ("seconds", "evaluate", "assemble", "factor", "solve", "line_search",
                                               "other")] + \
               [(n, ctypes.c_longlong) for n in ("rounds", "restarts", "races", "warm_retries")] + \
               [("lanes_busy", ctypes.c_double)]


def _numpy_dtype(struct: type) -> np.dtype:
    """The dtype of an array of ctypes structures, field by field at the same offsets."""
    kinds = {ctypes.c_void_p: np.uintp, ctypes.c_int: np.int32, ctypes.c_double: np.float64}
    names, formats, offsets = [], [], []
    for name, ctype in struct._fields_:
        names.append(name)
        formats.append(kinds.get(ctype, "S128" if ctype == ctypes.c_char * 128 else None))
        offsets.append(getattr(struct, name).offset)
    return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": ctypes.sizeof(struct)})


_PROBLEM_DTYPE = _numpy_dtype(_Problem)
_RESULT_DTYPE = _numpy_dtype(_Result)
_LIB: Optional[ctypes.CDLL] = None


def library_path() -> str:
    """Where libsmf_batch_c is looked for first (SMF_BATCH_LIB overrides it)."""
    return _find_library("smf_batch_c", "SMF_BATCH_LIB")


def _library() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    path = library_path()
    try:
        lib = _load_dll_with_dir(path)
    except OSError as e:
        if os.path.isfile(path):
            raise OSError(f"cannot load {path}: {e}") from e
        raise OSError(f"libsmf_batch_c not found ({path}): smf_batch needs smf built with -DSMF_BUILD_BATCH=ON; "
                      f"set SMF_LIB_DIR or SMF_BATCH_LIB to where it is ({e})") from e
    i, d, vp, s = ctypes.c_int, ctypes.c_double, ctypes.c_void_p, ctypes.c_char_p
    signatures = {
        "smf_batch_c_abi_version": (i, []),
        "smf_batch_native_lanes": (i, []),
        "smf_batch_instruction_set": (s, []),
        "smf_batch_last_error": (s, []),
        "smf_batch_status_string": (s, [i]),
        "smf_batch_structure_create": (vp, [i, i, i]),
        "smf_batch_structure_free": (None, [vp]),
        "smf_batch_structure_add_type": (i, [vp, ctypes.POINTER(_BlockType), _c_int_p]),
        "smf_batch_structure_add_blocks": (i, [vp, i, i, vp, vp, vp]),
        "smf_batch_default_options": (None, [ctypes.POINTER(_Options)]),
        "smf_batch_solver_create": (i, [vp, ctypes.POINTER(_Problem), ctypes.POINTER(_Options), ctypes.POINTER(vp)]),
        "smf_batch_solver_free": (None, [vp]),
        "smf_batch_solve": (i, [vp, i, vp, vp]),
        "smf_batch_solver_stats": (i, [vp, ctypes.POINTER(_Stats)]),
        "smf_batch_solver_info": (i, [vp, _c_int_p, _c_int_p, ctypes.POINTER(ctypes.c_longlong)]),
        "smf_batch_derivative_error": (d, [ctypes.POINTER(_BlockType), vp, vp]),
    }
    for name, (restype, argtypes) in signatures.items():
        f = getattr(lib, name)
        f.restype, f.argtypes = restype, argtypes
    if lib.smf_batch_c_abi_version() != _ABI_VERSION:
        raise OSError(f"{path} has the C ABI version {lib.smf_batch_c_abi_version()}, this module {_ABI_VERSION}")
    _LIB = lib
    return lib


def instruction_set() -> str:
    """The instruction set the solver uses on this machine: "avx512", "avx2", "sse2", "neon" or "scalar".

    On x86-64 the library holds the solver for SSE2, AVX2 and AVX-512 and takes the widest the processor runs; the
    environment variable SMF_BATCH_ISA (sse2, avx2 or avx512), set before the first use, can lower the choice.
    """
    return _library().smf_batch_instruction_set().decode()


def native_lanes() -> int:
    """Problems in one register of that instruction set: 8, 4 or 2. A Solver without lanes= puts at most this many
    problems side by side in each thread."""
    return _library().smf_batch_native_lanes()


def _check(code: int) -> None:
    if code != 0:
        message = _library().smf_batch_last_error().decode("utf-8", "replace")
        raise (ValueError if code == 1 else RuntimeError)(message or f"smf_batch error {code}")


# ---- Compiled blocks -------------------------------------------------------------------------------------------------

class BlockType:
    """One block type of a compiled library; Blocks gives them by name."""

    def __init__(self, blocks: "Blocks", index: int, name: str, ctype: _BlockType):
        self.blocks, self.index, self.name, self._ctype = blocks, index, name, ctype
        self.num_vars, self.num_params, self.num_rows = ctype.num_vars, ctype.num_params, ctype.num_rows

    def derivative_error(self, vars: Sequence[float], params: Sequence[float] = ()) -> float:
        """The largest difference between the derivatives and central differences of the values at one point, relative
        to 1 + the size of an entry: around 1e-8 to 1e-6 when the derivatives are right."""
        x = np.ascontiguousarray(vars, dtype=np.float64).reshape(-1)
        p = np.ascontiguousarray(params, dtype=np.float64).reshape(-1)
        if x.size != self.num_vars or p.size != self.num_params:
            raise ValueError(f"{self.name}: {self.num_vars} variables and {self.num_params} parameters")
        error = _library().smf_batch_derivative_error(ctypes.byref(self._ctype), x.ctypes.data if x.size else None,
                                                      p.ctypes.data if p.size else None)
        if error < 0:
            _check(1)
        return float(error)

    def __repr__(self) -> str:
        return f"<block {self.name}: {self.num_vars} variables, {self.num_params} parameters, {self.num_rows} rows>"


class Blocks:
    """Block types compiled into a shared library (compile() or load()): blocks.name or blocks["name"]."""

    def __init__(self, path: os.PathLike | str):
        _library()  # first, so that a missing smf_batch library is named before a block library
        self.path = str(path)
        lib = self._lib = _load_dll_with_dir(self.path)
        lib.smf_blocks_abi_version.restype = ctypes.c_int
        lib.smf_blocks_count.restype = ctypes.c_int
        lib.smf_blocks_name.restype, lib.smf_blocks_name.argtypes = ctypes.c_char_p, [ctypes.c_int]
        lib.smf_blocks_type.restype, lib.smf_blocks_type.argtypes = None, [ctypes.c_int, ctypes.POINTER(_BlockType)]
        if lib.smf_blocks_abi_version() != _ABI_VERSION:
            raise OSError(f"{self.path} was built for the C ABI version {lib.smf_blocks_abi_version()}; compile again")
        self.types: dict[str, BlockType] = {}
        for k in range(lib.smf_blocks_count()):
            t = _BlockType()
            lib.smf_blocks_type(k, ctypes.byref(t))
            name = lib.smf_blocks_name(k).decode()
            self.types[name] = BlockType(self, k, name, t)

    @property
    def lanes(self) -> list[int]:
        """Numbers of problems at once that every block type has functions for."""
        return [w for k, w in enumerate((1, 2, 4, 8)) if all(t._ctype.values[k] for t in self.types.values())]

    def __getitem__(self, name: str) -> BlockType:
        return self.types[name]

    def __getattr__(self, name: str) -> BlockType:
        types = self.__dict__.get("types", {})
        if name in types:
            return types[name]
        raise AttributeError(name)

    def __iter__(self):
        return iter(self.types.values())

    def __len__(self) -> int:
        return len(self.types)

    def __repr__(self) -> str:
        return f"<Blocks {', '.join(self.types)} from {self.path}>"


def load(path: os.PathLike | str) -> Blocks:
    """A block library built from write_sources() by your own build."""
    return Blocks(path)


def include_dir() -> pathlib.Path:
    """The headers that block functions are compiled against (SMF_INCLUDE_DIR overrides the search)."""
    candidates = []
    if os.environ.get("SMF_INCLUDE_DIR"):
        candidates.append(pathlib.Path(os.environ["SMF_INCLUDE_DIR"]))
    package = pathlib.Path(__file__).resolve().parent
    candidates.append(package / "include")
    lib = pathlib.Path(library_path())
    if lib.is_absolute():
        candidates.append(lib.parent.parent / "include")
    candidates.append(package.parents[2] / "solver" / "include")  # a source tree
    prefix = pathlib.Path(sys.prefix)
    candidates += [prefix / "Library" / "include", prefix / "include"]
    for c in candidates:
        if (c / "smf" / "batch" / "registers.hpp").is_file() and (c / "smf" / "smf_batch_c.h").is_file():
            return c
    raise FileNotFoundError("the smf_batch headers (smf/batch/registers.hpp) were not found; set SMF_INCLUDE_DIR")


_EXPORTS = """
#if defined(_WIN32)
#define SMF_BLOCKS_EXPORT extern "C" __declspec(dllexport)
#else
#define SMF_BLOCKS_EXPORT extern "C" __attribute__((visibility("default")))
#endif
"""


def _library_source(names: Sequence[str], namespace: str) -> str:
    types = ", ".join(f"{namespace}::{n}<>()" for n in names)
    quoted = ", ".join(f'"{n}"' for n in names)
    return "\n".join([
        "// Written by smf_solver.batch. Do not edit.",
        '#include "blocks.hpp"',
        '#include "smf/smf_batch_c.h"',
        _EXPORTS,
        "namespace {",
        f"const smf::batch::BlockType types[] = {{{types}}};",
        f"const char *const names[] = {{{quoted}}};",
        "} // namespace",
        "",
        "SMF_BLOCKS_EXPORT int smf_blocks_abi_version(void) { return SMF_BATCH_C_ABI_VERSION; }",
        f"SMF_BLOCKS_EXPORT int smf_blocks_count(void) {{ return {len(names)}; }}",
        "SMF_BLOCKS_EXPORT const char *smf_blocks_name(int k) { return names[k]; }",
        "SMF_BLOCKS_EXPORT void smf_blocks_type(int k, smf_batch_block_type_t *c) {",
        "    const smf::batch::BlockType &t = types[k];",
        "    *c = smf_batch_block_type_t{};",
        "    c->num_vars = t.num_vars;",
        "    c->num_params = t.num_params;",
        "    c->num_rows = t.num_rows;",
        "    c->jac_nnz = static_cast<int>(t.jac_row.size());",
        "    c->jac_row = t.jac_row.data();",
        "    c->jac_col = t.jac_col.data();",
        "    c->hess_nnz = static_cast<int>(t.hess_row.size());",
        "    c->hess_row = t.hess_row.data();",
        "    c->hess_col = t.hess_col.data();",
        "    for (int w = 0; w < 4; ++w) {",
        "        c->values[w] = t.functions[w].values;",
        "        c->derivatives[w] = t.functions[w].derivatives;",
        "    }",
        "}",
        ""])


def _write(path: pathlib.Path, text: str) -> None:
    """Path.write_text() with newline="\\n", which it only takes from Python 3.10 on."""
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_sources(directory: os.PathLike | str, blocks: Iterable[Any], namespace: str = "blocks") -> pathlib.Path:
    """Write blocks.hpp and blocks.cpp for a build of your own; returns the path of blocks.cpp.

    Compile blocks.cpp as C++20 into a shared library, with include_dir() on the include path, optimization on, the
    instruction set of the machines it will run on (-march=..., /arch:...), and without contracting multiplications
    and additions (-ffp-contract=off) if results must not depend on the number of lanes. Then load() it.
    """
    from .casadi_blocks import header_text
    blocks = list(blocks)
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _write(directory / "blocks.hpp", header_text(blocks, namespace))
    source = directory / "blocks.cpp"
    _write(source, _library_source([b.name for b in blocks], namespace))
    return source


def _cache_dir() -> pathlib.Path:
    if os.environ.get("SMF_BLOCKS_CACHE"):
        return pathlib.Path(os.environ["SMF_BLOCKS_CACHE"])
    if sys.platform == "win32":
        return pathlib.Path(os.environ.get("LOCALAPPDATA", pathlib.Path.home())) / "smf_solver" / "blocks"
    return pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache")) / "smf_solver" / "blocks"


@functools.lru_cache(maxsize=None)
def _visual_studio() -> Optional[pathlib.Path]:
    """Where the latest Visual Studio with the x64 C++ tools is installed, found with vswhere."""
    root = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = pathlib.Path(root) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        return None
    found = subprocess.run([str(vswhere), "-latest", "-products", "*", "-requires",
                            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                           capture_output=True, text=True, creationflags=_NO_WINDOW)
    path = found.stdout.strip()
    return pathlib.Path(path) if path and (pathlib.Path(path) / _VCVARS).is_file() else None


_VCVARS = pathlib.Path("VC") / "Auxiliary" / "Build" / "vcvars64.bat"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _msvc_environment(studio: pathlib.Path) -> tuple[str, dict]:
    """cl and the environment of Visual Studio's x64 developer prompt."""
    # vcvars64.bat adds to PATH, and cmd fails on lines over 8191 characters: a long PATH (as in Git Bash) breaks it.
    # It needs only the system's programs and vswhere, so it gets those.
    system = os.environ.get("SystemRoot", r"C:\Windows")
    installer = pathlib.Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio"
    path = [rf"{system}\System32", system, rf"{system}\System32\Wbem", rf"{system}\System32\WindowsPowerShell\v1.0",
            str(installer / "Installer")]
    base = {k: v for k, v in os.environ.items() if k.upper() != "PATH"}
    marker = "==smf environment=="
    # "&", not "&&": VsDevCmd.bat fails as a whole when one of its optional extensions does (as on some CI images),
    # while the compiler's environment is complete; that is checked below.
    out = subprocess.run(f'cmd /d /s /c ""{studio / _VCVARS}" & echo {marker}& set"', capture_output=True, text=True,
                         env=dict(base, PATH=";".join(path)), creationflags=_NO_WINDOW)
    before, found, after = out.stdout.partition(marker)
    env = dict(line.split("=", 1) for line in after.splitlines() if "=" in line)
    # A full path: Windows looks for programs in the PATH of this process, not in that of the child.
    cl = shutil.which("cl", path=env.get("PATH") or env.get("Path") or "")
    if not found or not cl or not env.get("INCLUDE") or not env.get("LIB"):
        raise RuntimeError(f"cannot set up the compiler of {studio}:\n{(before + out.stderr)[-2000:]}")
    return cl, env


def _find_compiler(compiler: Optional[str]) -> tuple[str, str, str]:
    """(command, "msvc" or "gnu", what identifies it for the cache). The command "vs:<path>" stands for cl of the
    Visual Studio at <path>, whose environment is only set up when something is compiled."""
    def kind(c: str) -> str:
        return "msvc" if pathlib.Path(c).stem.lower() in ("cl", "clang-cl") else "gnu"
    chosen = compiler or os.environ.get("SMF_BLOCKS_CXX") or os.environ.get("CXX")
    if chosen:
        return chosen, kind(chosen), shutil.which(chosen) or chosen
    if sys.platform == "win32":
        if shutil.which("cl"):
            return "cl", "msvc", shutil.which("cl")
        studio = _visual_studio()
        if studio:
            return f"vs:{studio}", "msvc", f"vs:{studio}"
    for c in ("c++", "g++", "clang++"):
        if shutil.which(c):
            return c, "gnu", shutil.which(c)
    raise RuntimeError("no C++ compiler found: install one, or name it with compile(compiler=...) or CXX")


def _default_flags(kind: str) -> list[str]:
    if kind == "msvc":
        arch = {8: ["/arch:AVX512"], 4: ["/arch:AVX2"]}.get(_library().smf_batch_native_lanes(), [])
        return ["/O2", "/fp:precise"] + arch
    machine = platform.machine().lower()
    native = "-mcpu=native" if machine in ("arm64", "aarch64") else "-march=native"
    return ["-O3", native, "-ffp-contract=off"]


@functools.lru_cache(maxsize=None)
def _processor() -> str:
    """What tells this processor's instructions from those of others of the same architecture."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
            first = f.read().split("\n\n", 1)[0]
    except OSError:
        return platform.processor() or platform.machine()
    keys = ("flags", "Features", "CPU implementer", "CPU part")  # x86 and Arm
    return "\n".join(line for line in first.splitlines() if line.split(":")[0].strip() in keys) or platform.machine()


def _target_machine(flags: Sequence[str]) -> list[str]:
    """The part of the cache key that keeps the libraries of different machines apart in a shared cache. Code for the
    "native" processor may use any of its instructions, more than instruction_set() names."""
    native = any(f.endswith("=native") for f in flags)
    return [platform.machine(), sys.platform, instruction_set(), *([_processor()] if native else [])]


def _build(compiler: str, kind: str, flags: list[str], include: pathlib.Path, directory: pathlib.Path,
           output: pathlib.Path) -> None:
    source, env = directory / "blocks.cpp", None
    if compiler.startswith("vs:"):
        compiler, env = _msvc_environment(pathlib.Path(compiler[3:]))
    if kind == "msvc":
        command = [compiler, "/nologo", "/std:c++20", "/EHsc", "/LD", *flags, f"/I{include}", str(source),
                   f"/Fo{directory}{os.sep}", f"/Fe{output}", "/link", "/NOIMPLIB", "/NOEXP"]
    else:
        command = [compiler, "-std=c++20", "-shared", "-fPIC", "-fvisibility=hidden", *flags, f"-I{include}",
                   str(source), "-o", str(output)]
    done = subprocess.run(command, cwd=directory, capture_output=True, text=True, env=env, creationflags=_NO_WINDOW)
    (directory / "build.log").write_text(" ".join(command) + "\n" + done.stdout + done.stderr, encoding="utf-8")
    if done.returncode != 0 or not output.is_file():
        raise RuntimeError(f"compiling the blocks failed:\n{' '.join(command)}\n{done.stdout}{done.stderr}"[-8000:])


def compile(blocks: Iterable[Any], *, compiler: Optional[str] = None, flags: Optional[Sequence[str]] = None,
            cache_dir: Optional[os.PathLike | str] = None, verbose: bool = False) -> Blocks:
    """Compile Block objects (from CasADi expressions) into a library and load it.

    The library is kept in a cache (SMF_BLOCKS_CACHE, by default ~/.cache/smf_solver/blocks or
    %LOCALAPPDATA%\\smf_solver\\blocks) under a hash of the code, the compiler and the flags, so compiling the same
    blocks again only loads them. compiler: the C++ compiler (default: SMF_BLOCKS_CXX, CXX, cl from Visual Studio on
    Windows, else c++, g++ or clang++); flags: instead of the optimization and instruction-set flags
    (-O3 -march=native -ffp-contract=off, or /O2 and /arch:AVX2 or /arch:AVX512 for the instruction set in use).
    """
    from .casadi_blocks import header_text
    blocks = list(blocks)
    if not blocks:
        raise ValueError("no blocks")
    include = include_dir()
    command, kind, identity = _find_compiler(compiler)
    flags = list(flags) if flags is not None else _default_flags(kind)
    header, source = header_text(blocks), _library_source([b.name for b in blocks], "blocks")
    key = hashlib.sha256()
    for part in [header, source, identity, kind, *flags, *_target_machine(flags)]:
        key.update(part.encode() + b"\0")
    for name in ("smf_batch_c.h", "batch/batch_solver.hpp", "batch/registers.hpp", "batch/vec.hpp"):
        key.update((include / "smf" / name).read_bytes())
    cache = pathlib.Path(cache_dir) if cache_dir else _cache_dir()
    target = cache / key.hexdigest()[:24]
    library = target / ("blocks.dll" if sys.platform == "win32" else "libblocks.so")
    if library.is_file():
        return Blocks(library)
    cache.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(tempfile.mkdtemp(prefix="build-", dir=cache))
    try:
        _write(work / "blocks.hpp", header)
        _write(work / "blocks.cpp", source)
        if verbose:
            print(f"smf_solver.batch: compiling {len(blocks)} block types in {work}", file=sys.stderr)
        _build(command, kind, flags, include, work, work / library.name)
        try:
            os.replace(work, target)
        except OSError:  # compiled by another process at the same time
            if not library.is_file():
                raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return Blocks(library)


# ---- Structures, solvers and results ---------------------------------------------------------------------------------

def _indices(a: Any, width: int, what: str) -> tuple[Optional[np.ndarray], int]:
    """An int32 array of rows of `width` indices, and how many rows; a 1-D array of `width` is one row."""
    if a is None:
        if width:
            raise ValueError(f"{what}: {width} indices per block are needed")
        return None, -1
    m = np.ascontiguousarray(a, dtype=np.int64)
    if m.ndim == 1 and width and m.size == width:
        m = m.reshape(1, width)
    if m.ndim == 1 and width == 1:
        m = m.reshape(-1, 1)
    if m.ndim != 2 or m.shape[1] != width:
        raise ValueError(f"{what}: expected rows of {width} indices, got the shape {np.shape(a)}")
    if m.size and (m.min() < 0 or m.max() > np.iinfo(np.int32).max):
        raise ValueError(f"{what}: an index out of range")
    return np.ascontiguousarray(m, dtype=np.int32), m.shape[0]


class Structure:
    """What all problems of a batch share: the sizes and the uses of block types. Every row is computed by exactly one
    use of a block; the objective is the sum of the blocks' objectives."""

    def __init__(self, num_vars: int, num_rows: int, num_params: int = 0):
        self.num_vars, self.num_rows, self.num_params = int(num_vars), int(num_rows), int(num_params)
        lib = _library()
        self._handle = lib.smf_batch_structure_create(self.num_vars, self.num_rows, self.num_params)
        if not self._handle:
            _check(1)
        self._types: dict[tuple[int, int], int] = {}  # (id of the Blocks, index there) -> index here
        self._libraries: list[Blocks] = []  # the functions must stay loaded
        self.num_blocks = 0

    def add(self, block: BlockType, vars: Any, rows: Any = None, params: Any = None) -> "Structure":
        """Uses of a block type: one row of `vars` (block.num_vars variable indices), `rows` and `params` per use."""
        if not isinstance(block, BlockType):
            raise TypeError("add() takes a block type of a compiled library: blocks.name")
        v, n = _indices(vars, block.num_vars, f"{block.name}: vars")
        r, nr = _indices(rows, block.num_rows, f"{block.name}: rows")
        p, np_ = _indices(params, block.num_params, f"{block.name}: params")
        counts = {c for c in (n, nr, np_) if c >= 0}
        if len(counts) != 1:
            raise ValueError(f"{block.name}: vars, rows and params need the same number of uses")
        key = (id(block.blocks), block.index)
        if key not in self._types:
            index = ctypes.c_int()
            _check(_library().smf_batch_structure_add_type(self._handle, ctypes.byref(block._ctype),
                                                           ctypes.byref(index)))
            self._types[key] = index.value
            if all(b is not block.blocks for b in self._libraries):
                self._libraries.append(block.blocks)
        count = counts.pop()
        ptr = lambda m: m.ctypes.data if m is not None else None
        _check(_library().smf_batch_structure_add_blocks(self._handle, self._types[key], count, ptr(v), ptr(r), ptr(p)))
        self.num_blocks += count
        return self

    def __del__(self) -> None:
        if getattr(self, "_handle", None) and _LIB is not None:
            _LIB.smf_batch_structure_free(self._handle)
            self._handle = None

    def __repr__(self) -> str:
        return (f"<Structure: {self.num_vars} variables, {self.num_rows} rows, {self.num_params} parameters, "
                f"{self.num_blocks} blocks of {len(self._types)} types>")


class Results:
    """The results of a batch, one row or entry per problem in the order of the problems.

    x, row_mult, x_lower_mult, x_upper_mult: solutions and multipliers (signs of IPOPT:
    gradient f + J' row_mult - x_lower_mult + x_upper_mult = 0); NaN for a problem that was not solved.
    status (codes, STATUS_NAMES), iterations, restoration_iterations, factorizations, starts, objective, violation,
    message (what is wrong with an invalid problem), stats (where the time went, summed over threads).
    """

    def __init__(self, x, row_mult, x_lower_mult, x_upper_mult, table, stats):
        self.x, self.row_mult, self.x_lower_mult, self.x_upper_mult = x, row_mult, x_lower_mult, x_upper_mult
        self.status = table["status"].astype(np.int32)
        self.iterations = table["iterations"].astype(np.int32)
        self.restoration_iterations = table["restoration_iterations"].astype(np.int32)
        self.factorizations = table["factorizations"].astype(np.int32)
        self.starts = table["starts"].astype(np.int32)
        self.objective = table["objective"].astype(np.float64)
        self.violation = table["violation"].astype(np.float64)
        self.message = [m.decode("utf-8", "replace") for m in table["message"]]
        self.stats = stats

    @property
    def ok(self) -> np.ndarray:
        """Solved to the tolerance or to the acceptable level."""
        return (self.status == SOLVED) | (self.status == ACCEPTABLE)

    @property
    def status_names(self) -> list[str]:
        return [STATUS_NAMES[s] for s in self.status]

    def __len__(self) -> int:
        return len(self.status)

    def __repr__(self) -> str:
        names, counts = np.unique(self.status, return_counts=True)
        parts = ", ".join(f"{STATUS_NAMES[n]} {c}" for n, c in zip(names, counts))
        return f"<Results of {len(self)} problems: {parts}; {self.stats.get('seconds', 0.0):.3g} s>"


class Solver:
    """Solves batches of problems of one structure. The analysis is done once, here.

    The bounds given here are the pattern: they tell which variables are fixed, which rows are equalities and which
    bounds are finite, and every problem must have bounds of the same kinds. They are also the bounds of the problems
    for which solve() is given none. Missing bounds are infinite. Options: tolerance (scaled optimality error, 1e-8),
    max_iterations (3000), max_seconds (wall time of one solve(); problems still running then stop at their last point
    with the status time_limit, or acceptable at the last point of the acceptable level, and those not begun come back
    as they came; infinite), threads (1), lanes (problems a thread solves at once: 1, 2, 4 or 8; 0 chooses), attempts
    (starts of a failing problem, 2; 1 suits a loop that replans, where a failed warm start seldom succeeds cold) and
    race (restart slow problems in idle lanes; False makes every result independent of the rest of the batch).
    """

    def __init__(self, structure: Structure, x_lower: Any = None, x_upper: Any = None, row_lower: Any = None,
                 row_upper: Any = None, *, tolerance: float = 1e-8, max_iterations: int = 3000,
                 max_seconds: float = np.inf, threads: int = 1, lanes: int = 0, attempts: int = 2, race: bool = True):
        lib = _library()
        self.structure = structure
        self.num_vars, self.num_rows, self.num_params = structure.num_vars, structure.num_rows, structure.num_params
        nv, nr = self.num_vars, self.num_rows
        self._bounds = {
            "x_lower": self._numbers(-np.inf if x_lower is None else x_lower, nv, "x_lower"),
            "x_upper": self._numbers(np.inf if x_upper is None else x_upper, nv, "x_upper"),
            "row_lower": self._numbers(-np.inf if row_lower is None else row_lower, nr, "row_lower"),
            "row_upper": self._numbers(np.inf if row_upper is None else row_upper, nr, "row_upper"),
        }
        first = {k: np.ascontiguousarray(v[0]) for k, v in self._bounds.items()}
        zeros, params = np.zeros(nv), np.zeros(max(self.num_params, 1))
        pattern = _Problem(zeros.ctypes.data, first["x_lower"].ctypes.data, first["x_upper"].ctypes.data,
                           first["row_lower"].ctypes.data, first["row_upper"].ctypes.data, params.ctypes.data)
        options = _Options()
        lib.smf_batch_default_options(ctypes.byref(options))
        options.tolerance, options.max_iterations, options.threads = float(tolerance), int(max_iterations), int(threads)
        options.lanes, options.attempts, options.race = int(lanes), int(attempts), int(bool(race))
        options.max_seconds = float(max_seconds)
        handle = ctypes.c_void_p()
        _check(lib.smf_batch_solver_create(structure._handle, ctypes.byref(pattern), ctypes.byref(options),
                                           ctypes.byref(handle)))
        self._handle = handle.value
        self._libraries = list(structure._libraries)  # the functions must stay loaded
        lanes_, size = ctypes.c_int(), ctypes.c_int()
        entries = ctypes.c_longlong()
        _check(lib.smf_batch_solver_info(self._handle, ctypes.byref(lanes_), ctypes.byref(size), ctypes.byref(entries)))
        #: problems each thread solves at once; unknowns of the factorized system; entries of its factor
        self.lanes, self.system_size, self.factor_entries = lanes_.value, size.value, entries.value
        self.options = dict(tolerance=tolerance, max_iterations=max_iterations, max_seconds=float(max_seconds),
                            threads=threads, lanes=self.lanes, attempts=attempts, race=bool(race))

    @staticmethod
    def _numbers(a: Any, width: int, what: str) -> np.ndarray:
        """A 2-D float64 array of rows of `width` numbers: one row (for every problem) or one per problem."""
        m = np.asarray(a, dtype=np.float64)
        if m.ndim == 0:
            m = np.full((1, width), float(m))
        elif m.ndim == 1:
            if m.size != width:
                raise ValueError(f"{what}: expected {width} numbers, got {m.size}")
            m = m.reshape(1, width)
        elif m.ndim != 2 or m.shape[1] != width:
            raise ValueError(f"{what}: expected rows of {width} numbers, got the shape {m.shape}")
        return np.ascontiguousarray(m)

    def solve(self, start: Any = None, params: Any = None, *, x_lower: Any = None, x_upper: Any = None,
              row_lower: Any = None, row_upper: Any = None, warm: Any = None,
              count: Optional[int] = None) -> Results:
        """Solve a batch. Every array has one row for all problems or one row per problem (count says how many problems
        when none has more than one row). warm: the Results of similar problems (one per problem or one for all), or a
        dict with their row_mult, x_lower_mult, x_upper_mult and x; their solutions (unless `start` is given) and
        multipliers start these. See smf/batch/batch_solver.hpp for how a warm start falls back to a cold one.
        """
        nv, nr, npar = self.num_vars, self.num_rows, self.num_params
        if warm is not None and not isinstance(warm, dict):
            warm = {k: getattr(warm, k) for k in ("x", "row_mult", "x_lower_mult", "x_upper_mult")}
        if start is None:
            if warm is None or warm.get("x") is None:
                raise ValueError("solve() needs a start, or warm results to start from")
            start = warm["x"]
        arrays = {
            "start": self._numbers(start, nv, "start"),
            "x_lower": self._bounds["x_lower"] if x_lower is None else self._numbers(x_lower, nv, "x_lower"),
            "x_upper": self._bounds["x_upper"] if x_upper is None else self._numbers(x_upper, nv, "x_upper"),
            "row_lower": self._bounds["row_lower"] if row_lower is None else self._numbers(row_lower, nr, "row_lower"),
            "row_upper": self._bounds["row_upper"] if row_upper is None else self._numbers(row_upper, nr, "row_upper"),
        }
        if npar:
            if params is None:
                raise ValueError(f"the structure has {npar} parameters")
            arrays["params"] = self._numbers(params, npar, "params")
        elif params is not None and np.size(params):
            raise ValueError("the structure has no parameters")
        if warm is not None:
            for name, width in (("row_mult", nr), ("x_lower_mult", nv), ("x_upper_mult", nv)):
                arrays[name] = self._numbers(warm[name], width, f"warm {name}")
        sizes = {m.shape[0] for m in arrays.values() if m.shape[0] != 1}
        if len(sizes) > 1:
            raise ValueError(f"arrays for different numbers of problems: {sorted(sizes)}")
        n = sizes.pop() if sizes else int(count or 1)
        if count is not None and n != count:
            raise ValueError(f"count is {count}, but the arrays are for {n} problems")

        problems = np.zeros(n, dtype=_PROBLEM_DTYPE)
        for name, m in arrays.items():
            stride = m.strides[0] if m.shape[0] > 1 else 0
            problems[name] = m.ctypes.data + stride * np.arange(n, dtype=np.uintp)
        x = np.full((n, nv), np.nan)
        row_mult, x_lower_mult, x_upper_mult = np.full((n, nr), np.nan), np.full((n, nv), np.nan), np.full((n, nv), np.nan)
        table = np.zeros(n, dtype=_RESULT_DTYPE)
        rows = np.arange(n, dtype=np.uintp)
        for name, m in (("x", x), ("row_mult", row_mult), ("x_lower_mult", x_lower_mult),
                        ("x_upper_mult", x_upper_mult)):
            table[name] = m.ctypes.data + m.strides[0] * rows if m.size else 0
        lib = _library()
        _check(lib.smf_batch_solve(self._handle, n, problems.ctypes.data, table.ctypes.data))
        stats = _Stats()
        _check(lib.smf_batch_solver_stats(self._handle, ctypes.byref(stats)))
        return Results(x, row_mult, x_lower_mult, x_upper_mult, table,
                       {name: getattr(stats, name) for name, _ in _Stats._fields_})

    def __del__(self) -> None:
        if getattr(self, "_handle", None) and _LIB is not None:
            _LIB.smf_batch_solver_free(self._handle)
            self._handle = None

    def __repr__(self) -> str:
        return (f"<Solver: {self.num_vars} variables, {self.num_rows} rows, {self.lanes} lanes, "
                f"{self.options['threads']} threads>")
