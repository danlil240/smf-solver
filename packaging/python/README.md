# `smf-solver`

Prebuilt Python wheels for [smf](https://github.com/danlil240/smf-solver), a C++20 sparse symmetric multifrontal direct linear solver (Cholesky / LDLᵀ with exact inertia) designed for interior-point optimizers such as IPOPT, CasADi, and cyipopt.

Each wheel bundles self-contained `libsmf_c` (versioned C ABI for native `linear_solver="smf"`) and `libsmf_ma97` (drop-in MA97 plugin for stock IPOPT builds, such as PyPI `casadi` wheels and conda-forge `cyipopt`), licensed under MIT / Apache-2.0.

## Installation

```bash
pip install smf-solver
```

## Usage with `CasADi`

With stock PyPI `casadi` wheels (uses `libsmf_ma97` via IPOPT's `hsllib` loader — no HSL license required):

```python
import casadi as ca
import smf_solver

opts = smf_solver.casadi_options(native=False)
solver = ca.nlpsol("solver", "ipopt", nlp, opts)
```

With an IPOPT build that includes native `linear_solver="smf"`:

```python
opts = smf_solver.casadi_options(native=True, num_threads=0)
solver = ca.nlpsol("solver", "ipopt", nlp, opts)
```

## Usage with `cyipopt`

PyPI only has a source distribution of `cyipopt`, so the usual binary install is conda-forge, with `smf-solver` added by pip in the same environment:

```bash
conda install -c conda-forge cyipopt
pip install smf-solver
```

```python
import cyipopt
import smf_solver

nlp = cyipopt.Problem(...)

# Stock conda-forge cyipopt / IPOPT:
for k, v in smf_solver.ipopt_options(native=False).items():
    nlp.add_option(k, v)

# IPOPT built with native linear_solver="smf":
for k, v in smf_solver.ipopt_options(native=True, num_threads=0).items():
    nlp.add_option(k, v)
```

Set `SMF_NUM_THREADS` (or `OMP_NUM_THREADS`) to control thread count, and `SMF_PLUGIN_STATS=1` to confirm `smf` is serving factorizations.

## Building from source

```bash
pip install ./packaging/python
```

For portable Linux x86_64 wheels, pass `-DSMF_MARCH=x86-64-v3`:

```bash
CMAKE_ARGS="-DSMF_MARCH=x86-64-v3" pip wheel ./packaging/python -w dist/
```
