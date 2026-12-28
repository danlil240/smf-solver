#include "smf/check_matrix.hpp"

#include "prefault.hpp"
#include <algorithm>
#include <cstddef>
#include <vector>

namespace smf {

void copy_clean_input(const CscLower& A, CscLower& out) {
    out.n = A.n;
    reserve_prefaulted(out.row_idx, A.row_idx.size());
    reserve_prefaulted(out.values, A.values.size());
    out.col_ptr = A.col_ptr;
    out.row_idx = A.row_idx;
    out.values = A.values;
}

CleanedPattern clean_lower_csc(const CscLower& A, Info& info, bool check, bool copy_clean) {
    CleanedPattern result;

    // Validate n
    if (A.n < 0) {
        info.status = ErrorCode::IllegalValue;
        return result;
    }
    const Int  n    = A.n;
    const auto n_sz = static_cast<std::size_t>(n);

    // col_ptr must have exactly n+1 entries
    if (A.col_ptr.size() != n_sz + 1u) {
        info.status = ErrorCode::IllegalValue;
        return result;
    }

    // col_ptr[0] must be zero
    if (A.col_ptr[0] != 0) {
        info.status = ErrorCode::IllegalValue;
        return result;
    }

    // col_ptr must be monotonically non-decreasing
    const Int *cp = A.col_ptr.data();
    int decreasing = 0;
    for (Int j = 0; j < n; ++j) decreasing |= cp[j + 1] < cp[j] ? 1 : 0;
    if (decreasing != 0) {
        info.status = ErrorCode::IllegalValue;
        return result;
    }

    const Int  nnz    = A.col_ptr[n_sz];
    const auto nnz_sz = static_cast<std::size_t>(nnz);

    // row_idx and values sizes must match nnz
    if (A.row_idx.size() != nnz_sz || A.values.size() != nnz_sz) {
        info.status = ErrorCode::IllegalValue;
        return result;
    }

    // Fast path: a single O(nnz) validation pass detects the common case of
    // already-clean input (sorted unique rows, all in range). Avoids the
    // per-column Entry sort/dedup machinery and copies the arrays wholesale
    // instead of pushing entries one by one. Missing diagonals are only
    // counted (the slow path does not insert them either).
    //
    // Columns are short, so the sortedness test runs over the whole index
    // array at once (vectorizable): it counts the places where a row index
    // does not increase, and the pattern is sorted when all of them are
    // column boundaries. A sorted column is in range when its first row is
    // >= j and its last < n.
    int missing_diag = 0;
    const Int *ri = A.row_idx.data();
    Int steps_down = 0;     // k in 1 .. nnz-1 with ri[k] <= ri[k-1]
    if (check)
        for (Int k = 1; k < nnz; ++k) steps_down += ri[k] <= ri[k - 1] ? 1 : 0;
    Int boundary_down = 0;  // those at a column's first entry
    int out = 0;
    for (Int j = 0; j < n; ++j) {
        const Int k0 = cp[j];
        const Int k1 = cp[j + 1];
        if (k0 == k1) {
            ++missing_diag;
            continue;
        }
        // Sorted rows >= j: the diagonal, when present, is the first entry.
        const Int r0 = ri[k0];
        missing_diag += r0 != j ? 1 : 0;
        if (check) {
            boundary_down += (k0 > 0 && r0 <= ri[k0 - 1]) ? 1 : 0;
            out |= ((r0 < j) | (ri[k1 - 1] >= n)) ? 1 : 0;
        }
    }
    // check = false: clean by contract.
    const bool clean = !check || (out == 0 && steps_down == boundary_down);

    if (clean) {
        result.clean.n = n;
        if (copy_clean) copy_clean_input(A, result.clean);
        result.missing_diag = missing_diag;
        result.was_clean = true;
        info.matrix_duplicates = 0;
        info.matrix_out_of_range = 0;
        info.matrix_missing_diag = missing_diag;
        return result;
    }

    // Initialise output
    result.original_to_clean.assign(nnz_sz, -1);
    result.clean.n = n;
    result.clean.col_ptr.resize(n_sz + 1u);
    result.clean.col_ptr[0] = 0;

    // Per-column working buffer
    struct Entry {
        Int    row;
        double val;
        Int    orig_k;
    };
    std::vector<Entry> entries;

    Int clean_idx = 0;

    for (Int j = 0; j < n; ++j) {
        entries.clear();

        const Int col_start = A.col_ptr[static_cast<std::size_t>(j)];
        const Int col_end   = A.col_ptr[static_cast<std::size_t>(j) + 1u];

        for (Int k = col_start; k < col_end; ++k) {
            const Int    i = A.row_idx[static_cast<std::size_t>(k)];
            const double v = A.values[static_cast<std::size_t>(k)];

            // i < j also catches i < 0 because j >= 0
            if (i < j || i >= n) {
                ++result.out_of_range;
                // original_to_clean[k] stays -1
            } else {
                entries.push_back({i, v, k});
            }
        }

        // Sort valid entries by row (ascending)
        std::sort(entries.begin(), entries.end(),
                  [](const Entry& a, const Entry& b) noexcept {
                      return a.row < b.row;
                  });

        // Single-pass deduplication: merge runs with same row index
        bool        has_diagonal = false;
        std::size_t pos          = 0u;

        while (pos < entries.size()) {
            // Accumulate all entries in this row-run
            std::size_t run_end = pos + 1u;
            double      sum_val = entries[pos].val;

            while (run_end < entries.size() &&
                   entries[run_end].row == entries[pos].row) {
                sum_val += entries[run_end].val;
                ++result.duplicates;
                ++run_end;
            }

            // Emit the surviving merged entry
            const Int clean_pos = clean_idx;
            result.clean.row_idx.push_back(entries[pos].row);
            result.clean.values.push_back(sum_val);

            // Map every original entry in the run to this clean position
            for (std::size_t m = pos; m < run_end; ++m) {
                result.original_to_clean[
                    static_cast<std::size_t>(entries[m].orig_k)] = clean_pos;
            }

            if (entries[pos].row == j) {
                has_diagonal = true;
            }

            ++clean_idx;
            pos = run_end;
        }

        // Column without any diagonal entry counts as missing
        if (!has_diagonal) {
            ++result.missing_diag;
        }

        result.clean.col_ptr[static_cast<std::size_t>(j) + 1u] = clean_idx;
    }

    // Propagate counts to caller's Info struct
    info.matrix_duplicates   = result.duplicates;
    info.matrix_out_of_range = result.out_of_range;
    info.matrix_missing_diag = result.missing_diag;

    return result;
}

} // namespace smf
