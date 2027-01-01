"""Let the libraries of a repaired macOS wheel use the OpenMP runtime of a conda environment.

    python share_openmp.py dist/*.whl          (before add_licenses.py; needs the package wheel)

LLVM's OpenMP runtime ends the program when a second copy of it starts. In a conda environment NumPy, MUMPS and others
use the copy in <environment>/lib, so smf looks there first and takes the one in the wheel only if there is none.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import tempfile

# From smf_solver/_libs or smf_solver/.dylibs: <environment>/lib, above python3.x/site-packages, then the wheel's copy.
SEARCH = ["@loader_path/../../../..", "@loader_path/../.dylibs"]
NAME = "@rpath/libomp.dylib"


def run(*command: str) -> str:
    return subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout


def share_openmp(wheel: pathlib.Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run(sys.executable, "-m", "wheel", "unpack", "-d", tmp, str(wheel))
        (root,) = pathlib.Path(tmp).iterdir()
        package = root / "smf_solver"
        changed = []
        for lib in sorted([*package.glob("_libs/*.dylib"), *package.glob(".dylibs/*.dylib")]):
            if lib.name == "libomp.dylib":
                run("install_name_tool", "-id", NAME, str(lib))
            else:
                old = set(re.findall(r"^\s+(\S*/libomp\.dylib) ", run("otool", "-L", str(lib)), re.M))
                if not old:
                    continue
                for path in old:
                    run("install_name_tool", "-change", path, NAME, str(lib))
                for path in SEARCH:
                    run("install_name_tool", "-add_rpath", path, str(lib))
                changed.append(lib.name)
            run("codesign", "--force", "--sign", "-", str(lib))
        if not changed:
            sys.exit(f"{wheel}: no library uses libomp.dylib; run this after delocate")
        run(sys.executable, "-m", "wheel", "pack", "-d", str(wheel.parent), str(root))
    print(f"{wheel}: {', '.join(changed)} look for the OpenMP runtime of the environment first")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: share_openmp.py WHEEL...")
    for arg in sys.argv[1:]:
        share_openmp(pathlib.Path(arg))
