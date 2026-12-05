#include "batch/model.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace smf::batch {

namespace {

[[noreturn]] void bad(const std::string &what) { throw std::invalid_argument("smf::batch: " + what); }

std::string number(const char *what, std::size_t i) { return std::string(what) + " " + std::to_string(i); }

// Entries (row, col) of a block type, each within its range and only once.
void check_pattern(const std::vector<int> &row, const std::vector<int> &col, int rows, int cols, bool lower,
                   const std::string &where) {
    if (row.size() != col.size()) bad(where + ": different numbers of rows and columns");
    std::vector<std::pair<int, int>> seen;
    for (std::size_t e = 0; e < row.size(); ++e) {
        if (row[e] < 0 || row[e] >= rows || col[e] < 0 || col[e] >= cols) bad(where + ": entry out of range");
        if (lower && row[e] < col[e]) bad(where + ": entry above the diagonal");
        seen.emplace_back(row[e], col[e]);
    }
    std::sort(seen.begin(), seen.end());
    if (std::adjacent_find(seen.begin(), seen.end()) != seen.end()) bad(where + ": the same entry twice");
}

} // namespace

unsigned char Model::kind(double lower, double upper) {
    if (lower == upper) return Fixed;
    return static_cast<unsigned char>((lower > -kInfinity ? Lower : Free) | (upper < kInfinity ? Upper : Free));
}

std::string Model::sizes(const Problem &p, int num_vars, int num_rows, int num_params) {
    const auto v = static_cast<std::size_t>(num_vars), r = static_cast<std::size_t>(num_rows),
               q = static_cast<std::size_t>(num_params);
    if (p.start.size() != v || p.x_lower.size() != v || p.x_upper.size() != v) return "wrong number of variables";
    if (p.row_lower.size() != r || p.row_upper.size() != r) return "wrong number of rows";
    if (p.params.size() != q) return "wrong number of parameters";
    if (!p.row_mult.empty() || !p.x_lower_mult.empty() || !p.x_upper_mult.empty()) {
        if (p.row_mult.size() != r || p.x_lower_mult.size() != v || p.x_upper_mult.size() != v)
            return "wrong number of multipliers";
        for (std::size_t i = 0; i < r; ++i)
            if (!std::isfinite(p.row_mult[i])) return number("the multiplier is not a number for row", i);
        for (std::size_t i = 0; i < v; ++i)
            if (!std::isfinite(p.x_lower_mult[i]) || !std::isfinite(p.x_upper_mult[i]))
                return number("a multiplier is not a number for variable", i);
    }
    for (std::size_t i = 0; i < v; ++i) {
        if (!std::isfinite(p.start[i])) return number("the start is not a number for variable", i);
        if (!(p.x_lower[i] <= p.x_upper[i])) return number("the lower bound is above the upper one for variable", i);
        if (p.x_lower[i] >= kInfinity || p.x_upper[i] <= -kInfinity)
            return number("no value is allowed for variable", i);
    }
    for (std::size_t i = 0; i < r; ++i) {
        if (!(p.row_lower[i] <= p.row_upper[i])) return number("the lower bound is above the upper one for row", i);
        if (p.row_lower[i] >= kInfinity || p.row_upper[i] <= -kInfinity)
            return number("no value is allowed for row", i);
    }
    for (std::size_t i = 0; i < q; ++i)
        if (!std::isfinite(p.params[i])) return number("not a number: parameter", i);
    return {};
}

std::string Model::mismatch(const Problem &p) const {
    std::string s = sizes(p, num_vars, num_rows, num_params);
    if (!s.empty()) return s;
    for (std::size_t i = 0; i < var_kind_.size(); ++i)
        if (kind(p.x_lower[i], p.x_upper[i]) != var_kind_[i])
            return number("another kind of bounds than in the pattern for variable", i);
    for (std::size_t i = 0; i < row_kind_.size(); ++i)
        if (kind(p.row_lower[i], p.row_upper[i]) != row_kind_[i])
            return number("another kind of bounds than in the pattern for row", i);
    return {};
}

Model::Model(const Structure &st, const Problem &pattern)
    : num_vars(st.num_vars), num_rows(st.num_rows), num_params(st.num_params), types(st.types) {
    if (num_vars < 1 || num_rows < 0 || num_params < 0) bad("a structure needs at least one variable");
    if (st.types.empty() || st.blocks.empty()) bad("a structure needs at least one block");
    for (std::size_t t = 0; t < types.size(); ++t) {
        const BlockType &b = types[t];
        const std::string where = number("block type", t);
        if (b.num_vars < 1 || b.num_rows < 0 || b.num_params < 0) bad(where + ": wrong sizes");
        for (const BlockFunctions &f : b.functions)
            if (!f.values != !f.derivatives) bad(where + ": a function is missing");
        check_pattern(b.jac_row, b.jac_col, b.num_rows, b.num_vars, false, where + ", Jacobian");
        check_pattern(b.hess_row, b.hess_col, b.num_vars, b.num_vars, true, where + ", Hessian");
    }
    for (const int w : {1, 2, 4, 8})
        if (std::all_of(types.begin(), types.end(),
                        [&](const BlockType &b) { return b.with_lanes(w).values != nullptr; }))
            lanes.push_back(w);
    if (lanes.empty()) bad("no number of lanes that all block types have functions for");
    const std::string wrong = sizes(pattern, num_vars, num_rows, num_params);
    if (!wrong.empty()) bad("pattern: " + wrong);

    // Kinds of bounds, and the new numbers.
    for (int v = 0; v < num_vars; ++v)
        var_kind_.push_back(
            kind(pattern.x_lower[static_cast<std::size_t>(v)], pattern.x_upper[static_cast<std::size_t>(v)]));
    for (int r = 0; r < num_rows; ++r)
        row_kind_.push_back(
            kind(pattern.row_lower[static_cast<std::size_t>(r)], pattern.row_upper[static_cast<std::size_t>(r)]));
    std::vector<int> new_var(var_kind_.size()), new_row(row_kind_.size());
    const auto number_all = [](const std::vector<unsigned char> &kinds, bool fixed_first, std::vector<int> &to_new,
                               std::vector<int> &to_old) {
        int first = 0;
        for (const bool fixed : {fixed_first, !fixed_first}) {
            for (std::size_t i = 0; i < kinds.size(); ++i)
                if ((kinds[i] == Fixed) == fixed) {
                    to_new[i] = static_cast<int>(to_old.size());
                    to_old.push_back(static_cast<int>(i));
                }
            if (fixed == fixed_first) first = static_cast<int>(to_old.size());
        }
        return first;
    };
    num_free = number_all(var_kind_, false, new_var, old_var);
    num_eq = number_all(row_kind_, true, new_row, old_row);
    num_ineq = num_rows - num_eq;
    for (int k = 0; k < num_free; ++k) {
        const unsigned char q = var_kind_[static_cast<std::size_t>(old_var[static_cast<std::size_t>(k)])];
        if (q & Lower) x_lower.push_back(k);
        if (q & Upper) x_upper.push_back(k);
    }
    for (int k = 0; k < num_ineq; ++k) {
        const unsigned char q = row_kind_[static_cast<std::size_t>(old_row[static_cast<std::size_t>(num_eq + k)])];
        if (q & Lower) s_lower.push_back(k);
        if (q & Upper) s_upper.push_back(k);
    }

    // Blocks, and where the entries of their derivatives go.
    std::vector<int> row_uses(row_kind_.size(), 0), var_seen(var_kind_.size(), -1);
    struct Entry {
        int major, minor, place;
        bool operator<(const Entry &o) const {
            return major != o.major ? major < o.major : minor != o.minor ? minor < o.minor : place < o.place;
        }
    };
    std::vector<Entry> jac, hess;
    for (std::size_t u = 0; u < st.blocks.size(); ++u) {
        const Block &b = st.blocks[u];
        const std::string where = number("block", u);
        if (b.type < 0 || b.type >= static_cast<int>(types.size())) bad(where + ": no such type");
        const BlockType &t = types[static_cast<std::size_t>(b.type)];
        if (b.vars.size() != static_cast<std::size_t>(t.num_vars) ||
            b.rows.size() != static_cast<std::size_t>(t.num_rows) ||
            b.params.size() != static_cast<std::size_t>(t.num_params))
            bad(where + ": other sizes than its type");
        uses.push_back({b.type, static_cast<int>(var_at.size()), static_cast<int>(row_at.size()),
                        static_cast<int>(param_at.size()), static_cast<int>(jac_at.size()),
                        static_cast<int>(hess_at.size())});
        for (const int v : b.vars) {
            if (v < 0 || v >= num_vars) bad(where + ": no such variable");
            if (var_seen[static_cast<std::size_t>(v)] == static_cast<int>(u)) bad(where + ": the same variable twice");
            var_seen[static_cast<std::size_t>(v)] = static_cast<int>(u);
            var_at.push_back(new_var[static_cast<std::size_t>(v)]);
        }
        for (const int r : b.rows) {
            if (r < 0 || r >= num_rows) bad(where + ": no such row");
            if (++row_uses[static_cast<std::size_t>(r)] > 1)
                bad(number("more than one block computes row", static_cast<std::size_t>(r)));
            row_at.push_back(new_row[static_cast<std::size_t>(r)]);
        }
        for (const int p : b.params) {
            if (p < 0 || p >= num_params) bad(where + ": no such parameter");
            param_at.push_back(p);
        }
        const Use &s = uses.back();
        const auto var = [&](int k) { return var_at[static_cast<std::size_t>(s.vars + k)]; };
        for (std::size_t e = 0; e < t.jac_row.size(); ++e) {
            const int col = var(t.jac_col[e]);
            if (col < num_free)
                jac.push_back(
                    {row_at[static_cast<std::size_t>(s.rows + t.jac_row[e])], col, static_cast<int>(jac_at.size())});
            jac_at.push_back(-1);
        }
        for (std::size_t e = 0; e < t.hess_row.size(); ++e) {
            const int a = var(t.hess_row[e]), c = var(t.hess_col[e]);
            if (a < num_free && c < num_free)
                hess.push_back({std::min(a, c), std::max(a, c), static_cast<int>(hess_at.size())});
            hess_at.push_back(-1);
        }
    }
    for (std::size_t r = 0; r < row_uses.size(); ++r)
        if (!row_uses[r]) bad(number("no block computes row", r));

    std::sort(jac.begin(), jac.end());
    for (const Entry &e : jac) {
        jac_at[static_cast<std::size_t>(e.place)] = num_jac++;
        jac_row.push_back(e.major);
        jac_col.push_back(e.minor);
        num_jac_eq += e.major < num_eq;
    }
    std::sort(hess.begin(), hess.end());
    for (const Entry &e : hess) {
        if (hess_col.empty() || hess_col.back() != e.major || hess_row.back() != e.minor) {
            hess_col.push_back(e.major);
            hess_row.push_back(e.minor);
            ++num_hess;
        }
        hess_at[static_cast<std::size_t>(e.place)] = num_hess - 1;
    }
    for (int &e : jac_at)
        if (e < 0) e = num_jac;
    for (int &e : hess_at)
        if (e < 0) e = num_hess;
    ineq_ptr.assign(static_cast<std::size_t>(num_ineq) + 1, 0);
    for (int e = num_jac_eq; e < num_jac; ++e)
        ++ineq_ptr[static_cast<std::size_t>(jac_row[static_cast<std::size_t>(e)] - num_eq) + 1];
    ineq_ptr[0] = num_jac_eq;
    for (std::size_t i = 1; i < ineq_ptr.size(); ++i) ineq_ptr[i] += ineq_ptr[i - 1];
}

} // namespace smf::batch
