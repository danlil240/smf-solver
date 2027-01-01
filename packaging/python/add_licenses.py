"""Add the licence texts of the bundled libraries to repaired wheels, in place.

    python packaging/python/add_licenses.py dist/*.whl

auditwheel, delvewheel and delocate copy the libraries smf links against into the
wheel, without their licences. For each of them this adds the texts from
third_party_licenses/ to the wheel's .dist-info/licenses/, with an index,
THIRD_PARTY_NOTICES.txt. A library that LIBRARIES does not know is an error.

METIS and GKlib are not here: they are linked into smf's own libraries, and their
licences are installed by solver/CMakeLists.txt.
"""

from __future__ import annotations

import base64
import hashlib
import os
import pathlib
import re
import sys
import zipfile

TEXTS = pathlib.Path(__file__).resolve().parent / "third_party_licenses"

GCC_LICENSE = "GPL-3.0-or-later WITH GCC-exception-3.1"
GCC_TEXTS = ["gcc-gpl-3.0.txt", "gcc-runtime-library-exception-3.1.txt"]
GCC_URL = "https://gcc.gnu.org/"

# (start of the file name, name, licence, where to get it, texts)
LIBRARIES = [
    (
        r"(lib)?openblas(_\w+)?",
        "OpenBLAS, with GotoBLAS2, LAPACK and LAPACKE",
        "BSD-3-Clause AND BSD-2-Clause-Views AND BSD-3-Clause-Open-MPI",
        "https://github.com/OpenMathLib/OpenBLAS",
        ["openblas.txt", "gotoblas2.txt", "lapack.txt", "lapacke.txt"],
    ),
    (r"(lib)?amd", "SuiteSparse AMD", "BSD-3-Clause", "http://www.suitesparse.com", ["suitesparse-amd.txt"]),
    (
        r"(lib)?suitesparseconfig",
        "SuiteSparse_config",
        "BSD-3-Clause (SuiteSparse 7), no restrictions (SuiteSparse 4)",
        "http://www.suitesparse.com",
        ["suitesparse-config.txt"],
    ),
    (
        r"libgfortran",
        "GCC runtime library libgfortran, with libbacktrace",
        f"{GCC_LICENSE} AND BSD-3-Clause",
        GCC_URL,
        [*GCC_TEXTS, "libbacktrace.txt"],
    ),
    (r"libgomp", "GCC runtime library libgomp", GCC_LICENSE, GCC_URL, GCC_TEXTS),
    (r"libgcc_s", "GCC runtime library libgcc", GCC_LICENSE, GCC_URL, GCC_TEXTS),
    (
        r"libquadmath",
        "GCC runtime library libquadmath",
        "LGPL-2.1-or-later",
        GCC_URL,
        ["libquadmath-lgpl-2.1.txt", "libquadmath-sun.txt"],
    ),
    (
        r"lib(omp|iomp5md)",
        "LLVM OpenMP runtime",
        "Apache-2.0 WITH LLVM-exception",
        "https://github.com/llvm/llvm-project",
        ["llvm-openmp.txt"],
    ),
    (
        r"libc\+\+",
        "LLVM libc++",
        "Apache-2.0 WITH LLVM-exception",
        "https://github.com/llvm/llvm-project",
        ["libcxx.txt"],
    ),
    (
        r"(msvcp|vcruntime|vcomp)140(_\w+)?",
        "Microsoft Visual C++ runtime",
        "Microsoft Software License Terms, Microsoft Visual C++ 2015 - 2022 Runtime",
        "https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist",
        ["msvc-runtime.txt"],
    ),
]


def bundled_libraries(names: list[str]) -> list[str]:
    """File names of the libraries that the repair tool put in the wheel."""
    paths = [pathlib.PurePosixPath(n) for n in names if not n.endswith("/")]
    return sorted(
        p.name
        for p in paths
        if p.parent.name in ("smf_solver.libs", ".dylibs") and not p.name.startswith(".load-order")
    )


def license_files(libraries: list[str]) -> dict[str, bytes]:
    """The files to add to .dist-info/licenses/ for these libraries."""
    left = set(libraries)
    notices = ["This wheel bundles the following libraries. Their licence texts are in third_party/.\n"]
    texts: list[str] = []
    for pattern, name, license_, url, library_texts in LIBRARIES:
        # After the name comes a version, the repair tool's hash or the extension.
        files = [f for f in libraries if re.match(rf"{pattern}[-.]", f)]
        if not files:
            continue
        left -= set(files)
        texts += library_texts
        notices += [f"Name: {name}", f"License: {license_}", f"Availability: {url}", "Files:"]
        notices += [f"  {f}" for f in files]
        notices += ["Texts:", *(f"  third_party/{t}" for t in library_texts), ""]
    if left:
        sys.exit(f"No licence known for {sorted(left)}: add it to LIBRARIES in {__file__}")
    result = {"THIRD_PARTY_NOTICES.txt": "\n".join(notices).encode()}
    result.update({f"third_party/{t}": (TEXTS / t).read_bytes() for t in texts})
    return result


def add_licenses(wheel: pathlib.Path) -> None:
    output = wheel.with_suffix(".tmp")
    with zipfile.ZipFile(wheel) as zin:
        names = zin.namelist()
        libraries = bundled_libraries(names)
        if not libraries:
            sys.exit(f"{wheel}: no bundled libraries; run this after the wheel is repaired")
        record = next(n for n in names if n.endswith(".dist-info/RECORD"))
        licenses = record[: -len("RECORD")] + "licenses/"
        if licenses + "THIRD_PARTY_NOTICES.txt" in names:
            sys.exit(f"{wheel}: already has the licences of its libraries")
        files = license_files(libraries)

        rows = zin.read(record).decode().rstrip("\n") + "\n"
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as zout:
            for info in zin.infolist():
                if info.filename != record:
                    zout.writestr(info, zin.read(info))
            for name, data in files.items():
                zout.writestr(licenses + name, data)
                digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
                rows += f"{licenses}{name},sha256={digest},{len(data)}\n"
            zout.writestr(zin.getinfo(record), rows)
    os.replace(output, wheel)
    print(f"{wheel}: added the licences of {', '.join(libraries)}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: add_licenses.py WHEEL...")
    for arg in sys.argv[1:]:
        add_licenses(pathlib.Path(arg))
