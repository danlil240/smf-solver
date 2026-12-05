"""Block types for smf_batch from CasADi expressions: packaging/python/smf_solver/casadi_blocks.py.

This file loads that module for the scripts and tests of this tree, which run without the package installed.
"""
import importlib.util
import pathlib

_path = pathlib.Path(__file__).resolve().parents[2] / "packaging" / "python" / "smf_solver" / "casadi_blocks.py"
_spec = importlib.util.spec_from_file_location("_smf_casadi_blocks", _path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

Block, header_text, write_header = _module.Block, _module.header_text, _module.write_header
