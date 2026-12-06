"""Block types for smf_batch from CasADi expressions.

    import casadi as ca
    from smf_solver.casadi_blocks import Block, write_header

    z, p = ca.SX.sym("z", 3), ca.SX.sym("p", 1)               # [angle, rate, next angle], [time step]
    step = Block("step", z, p, objective=ca.sumsqr(z[1]), rows=z[0] + p[0] * z[1] - z[2])
    write_header("pendulum_blocks.hpp", [step], namespace="pendulum")

writes a C++ header with `template <int W> smf::batch::BlockType pendulum::step()`. Its functions compute up to W problems
at once and are differentiated and simplified by CasADi. The program that uses the header says which variables, rows and
parameters of the whole problem each use of the block works on (smf/batch/batch_solver.hpp). From Python, smf_solver.batch
compiles the blocks and solves with them.
"""
import pathlib
import re

try:
    import casadi as ca
except ModuleNotFoundError as e:
    if e.name != "casadi":
        raise
    raise ModuleNotFoundError(
        "smf_solver.batch needs CasADi to compile blocks; install it with "
        "pip install \"smf-solver[batch]\" or pip install casadi", name=e.name) from e

# What a CasADi instruction becomes: a, b are its inputs.
_OPS = {
    "ASSIGN": "{a}", "ADD": "r::add({a}, {b})", "SUB": "r::sub({a}, {b})", "MUL": "r::mul({a}, {b})", "DIV": "r::div({a}, {b})",
    "NEG": "r::neg({a})", "TWICE": "r::add({a}, {a})", "SQ": "r::mul({a}, {a})", "INV": "r::div(r::set<W>(1.0), {a})",
    "POW": "r::pow({a}, {b})", "CONSTPOW": "r::pow({a}, {b})", "ATAN2": "r::atan2({a}, {b})", "HYPOT": "r::hypot({a}, {b})",
    "LT": "r::lt({a}, {b})", "LE": "r::le({a}, {b})", "EQ": "r::eq({a}, {b})", "NE": "r::ne({a}, {b})", "NOT": "r::logic_not({a})",
    "AND": "r::logic_and({a}, {b})", "OR": "r::logic_or({a}, {b})", "IF_ELSE_ZERO": "r::if_else_zero({a}, {b})",
    "FMIN": "r::min({a}, {b})", "FMAX": "r::max({a}, {b})", "FABS": "r::abs({a})", "SIGN": "r::sign({a})",
}
_OPS.update({n: f"r::{n.lower()}({{a}})" for n in ("SQRT", "SIN", "COS", "TAN", "ASIN", "ACOS", "ATAN", "SINH", "COSH", "TANH",
                                                  "ASINH", "ACOSH", "ATANH", "EXP", "EXPM1", "LOG", "LOG1P")})
_NAMES = {getattr(ca, n): n[3:] for n in dir(ca) if n.startswith("OP_")}


class Block:
    """A function of the SX vectors `vars` and `params`: a term of the objective and some rows. Either may be missing."""

    def __init__(self, name, vars, params=None, objective=None, rows=None):
        if not re.fullmatch(r"[A-Za-z]\w*", name):
            raise ValueError(f"{name!r} is not a C++ name")
        self.name = name
        self.vars = z = ca.vec(vars)
        self.params = p = ca.SX(0, 1) if params is None else ca.vec(params)
        self.objective = f = ca.SX(0) if objective is None else ca.densify(ca.SX(objective))
        self.rows = g = ca.SX(0, 1) if rows is None else ca.densify(ca.vec(ca.SX(rows)))
        if f.numel() != 1:
            raise ValueError(f"{name}: the objective is not a scalar")
        weight, mult = ca.SX.sym("weight"), ca.SX.sym("mult", g.numel())
        self.jac = ca.jacobian(g, z) if g.numel() else ca.SX(0, z.numel())
        self.hess = ca.tril(ca.hessian(weight * f + ca.dot(mult, g) if g.numel() else weight * f, z)[0])
        options = {"cse": True}
        self.values = ca.Function(name + "_values", [z, p], [f, g], options)
        self.derivatives = ca.Function(name + "_derivatives", [z, p, weight, mult],
                                       [ca.densify(ca.gradient(f, z)), _nonzeros(self.jac), _nonzeros(self.hess)], options)

    def declaration(self):
        (jr, jc), (hr, hc) = self.jac.sparsity().get_triplet(), self.hess.sparsity().get_triplet()
        ints = lambda v: "{" + ", ".join(map(str, v)) + "}"
        return "\n".join([
            f"/// {self.vars.numel()} variables, {self.params.numel()} parameters, {self.rows.numel()} rows; "
            f"{self.values.n_instructions()} and {self.derivatives.n_instructions()} operations.",
            f"template <int W = smf::batch::kNativeLanes> smf::batch::BlockType {self.name}() {{",
            "    smf::batch::BlockType t;",
            f"    t.num_vars = {self.vars.numel()};",
            f"    t.num_params = {self.params.numel()};",
            f"    t.num_rows = {self.rows.numel()};",
            f"    t.jac_row = {ints(jr)};",
            f"    t.jac_col = {ints(jc)};",
            f"    t.hess_row = {ints(hr)};",
            f"    t.hess_col = {ints(hc)};",
            *[f"    {'if constexpr (W >= ' + str(w) + ') ' if w > 1 else ''}t.functions[{k}] = "
              f"{{&detail::{self.name}_values<{w}>, &detail::{self.name}_derivatives<{w}>}};" for k, w in enumerate((1, 2, 4, 8))],
            "    return t;",
            "}"])


def _nonzeros(m):
    return ca.vertcat(*m.nonzeros()) if m.nnz() else ca.SX(0, 1)


def _statements(fn):
    """The instructions of an SX function as (values read, values written, C++ code)."""
    steps = [(_NAMES[fn.instruction_id(k)], fn.instruction_input(k), fn.instruction_output(k)) for k in range(fn.n_instructions())]
    # sin and cos of the same value are computed together, where the first of them is.
    first, waiting = {}, {}
    for k, (op, i, o) in enumerate(steps):
        if op in ("SIN", "COS"):
            other = waiting.pop((i[0], "COS" if op == "SIN" else "SIN"), None)
            if other is None:
                waiting[i[0], op] = k
            else:
                first[k] = first[other] = other
        if op != "OUTPUT":
            for name in ("SIN", "COS"):
                waiting.pop((o[0], name), None)
    out = []
    for k, (op, i, o) in enumerate(steps):
        a, b, r = (f"a{i[0]}" if i else ""), (f"a{i[-1]}" if i else ""), (f"a{o[0]}" if o else "")
        if op == "CONST":
            out.append(([], [r], f"{r} = r::set<W>({fn.instruction_constant(k)!r});"))
        elif op == "INPUT":
            out.append(([], [r], f"{r} = r::load<W>(arg[{i[0]}] + {i[1]} * W);"))
        elif op == "OUTPUT":
            out.append(([a], [], f"r::store(res[{o[0]}] + {o[1]} * W, {a});"))
        elif k in first:
            s, c = f"s{first[k]}", f"c{first[k]}"
            if first[k] == k:
                out.append(([a], [s, c], f"r::sincos({a}, {s}, {c});"))
            part = s if op == "SIN" else c
            out.append(([part], [r], f"{r} = {part};"))
        elif op in _OPS:
            out.append((sorted({a, b}), [r], f"{r} = " + _OPS[op].format(a=a, b=b) + ";"))
        else:
            raise ValueError(f"{fn.name()}: no code for the CasADi operation {op}")
    return out


# Statements per C++ function. Some compilers stop optimizing beyond a few thousand, and all of them become slow.
_PART = 1000


def _function(fn):
    """An SX function in C++: one function, or several that pass each other values in an array."""
    code = _statements(fn)
    parts = [code[k:k + _PART] for k in range(0, len(code), _PART)] or [[]]
    # A value that a later part reads has a place in that array from its definition to its last use.
    written, uses = {}, {}  # the statement that wrote each name last; per such statement and name, the parts that read it
    for q, part in enumerate(parts):
        for k, (reads, writes, _) in enumerate(part):
            for v in reads:
                uses.setdefault((written[v], v), set()).add(q)
            for v in writes:
                written[v] = (q, k)
    place, free, size, ending = {}, [], 0, {}
    for q, part in enumerate(parts):
        free += ending.pop(q - 1, [])
        for k, (_, writes, _) in enumerate(part):
            for v in writes:
                last = max(uses.get(((q, k), v), {q}))
                if last > q:
                    if not free:
                        free, size = [size], size + 1
                    place[(q, k), v] = free.pop()
                    ending.setdefault(last, []).append(place[(q, k), v])
    out, written = [], {}
    for q, part in enumerate(parts):
        body, names = [], set()
        for k, (reads, writes, text) in enumerate(part):
            for v in reads:
                if v not in names:  # written by an earlier part
                    body.append(f"{v} = r::load<W>(w + {place[written[v], v]} * W);")
                    names.add(v)
            body.append(text)
            for v in writes:
                written[v] = (q, k)
                names.add(v)
                if (written[v], v) in place:
                    body.append(f"r::store(w + {place[written[v], v]} * W, {v});")
        names = sorted(names, key=lambda v: (v[0], int(v[1:])))
        single = len(parts) == 1
        out += [f"template <int W> {'void ' + fn.name() if single else 'SMF_BATCH_NOINLINE void ' + fn.name() + '_' + str(q)}"
                f"(const double *const *arg, double *const *res{'' if single else ', double *w'}) {{",
                "    namespace r = smf::batch::registers;"]
        out += ["    r::Register<W> " + ", ".join(names[k:k + 16]) + ";" for k in range(0, len(names), 16)]
        text = "\n".join(body)
        out += [f"    static_cast<void>({v});" for v, use in (("arg", "arg["), ("res", "res["), ("w", "(w + ")) if use not in text and not (single and v == "w")]
        out += ["    " + s for s in body] + ["}"]
    if len(parts) > 1:
        out += [f"template <int W> void {fn.name()}(const double *const *arg, double *const *res) {{", f"    alignas(64) double w[{max(size, 1)} * W];"]
        out += [f"    {fn.name()}_{q}<W>(arg, res, w);" for q in range(len(parts))] + ["}"]
    return "\n".join(out) + "\n"


def header_text(blocks, namespace="blocks"):
    """The C++ header of the blocks."""
    names = [b.name for b in blocks]
    if len(set(names)) != len(names):
        raise ValueError("two blocks with the same name")
    out = ["#pragma once", "// Written by casadi_blocks.py. Do not edit.", "",
           '#include "smf/batch/batch_solver.hpp"', '#include "smf/batch/registers.hpp"', "",
           f"namespace {namespace} {{", "", "namespace detail {", ""]
    for b in blocks:
        out += [_function(b.values), _function(b.derivatives)]
    out += ["} // namespace detail", ""]
    for b in blocks:
        out += [b.declaration(), ""]
    out += [f"}} // namespace {namespace}", ""]
    return "\n".join(out)


def write_header(path, blocks, namespace="blocks"):
    """Write the blocks to a C++ header."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header_text(blocks, namespace), encoding="utf-8", newline="\n")
