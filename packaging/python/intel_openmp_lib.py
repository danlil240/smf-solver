"""Make an import library for libiomp5md.dll, the name of Intel's OpenMP runtime.

    python intel_openmp_lib.py libiomp5md.dll libiomp5md.lib          (in a Visual Studio prompt; needs pefile)

The libiomp5md.lib of conda-forge's llvm-openmp is a copy of libomp.lib: what links to it loads libomp.dll.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile

import pefile


def main(dll: str, lib: str) -> None:
    exports = [s.name.decode() for s in pefile.PE(dll).DIRECTORY_ENTRY_EXPORT.symbols if s.name]
    with tempfile.TemporaryDirectory() as tmp:
        definition = pathlib.Path(tmp) / "exports.def"
        definition.write_text("\n".join([f"LIBRARY {pathlib.Path(dll).name}", "EXPORTS", *(f"  {e}" for e in exports)]))
        subprocess.run(["lib", "/nologo", f"/def:{definition}", "/machine:x64", f"/out:{lib}"], check=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: intel_openmp_lib.py DLL LIB")
    main(*sys.argv[1:])
