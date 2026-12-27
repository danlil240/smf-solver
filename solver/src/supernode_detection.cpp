#include "smf/supernode.hpp"
#include <algorithm>
#include <cstdint>

namespace smf
{

    // Relaxed amalgamation bound: a merge is taken when it adds at most
    // kAmalgamateFreeZeros stored zeros, or when the merged node stays at
    // most kAmalgamateMaxZeroShare zeros. Tuned on optim20 (one-shot solves,
    // where merging tiny nodes saves per-node overhead) against the IPOPT
    // KKT sequences (factor -14%, solve -19% vs unbounded merging).
    static constexpr LongInt kAmalgamateFreeZeros = 16;
    static constexpr double kAmalgamateMaxZeroShare = 0.3;

    // Amalgamation::CostModel (see cb_merge_pays): the cost of moving one
    // word of a contribution block, in flops, and the smallest contribution
    // block (rows) the rule considers. Tuned on the front-tier tuning split
    // at 1 thread: 2 and 4 gave the same factor times, 8 and 16 doubled
    // TSOPF_FS_b300_c2's flops, and 2 stores less (TSOPF_FS_b300: +22% factor
    // entries against +37%). Blocks of 32 or 64 rows gained nothing more
    // and padded small KKTs (kkt_pde_opt: +50% entries at 32); from 128 the
    // fronts of small problems stay as the Smf rule leaves them.
    static constexpr double kCostWordFlops = 2.0;
    static constexpr LongInt kCostMinBlock = 128;

    // Cost model of merging a child front into its parent (Amalgamation::
    // CostModel). The child has pc pivots and a contribution block of qc
    // rows, the parent's front fp rows (its pivots, those of the children
    // merged into it so far, and the rows below). The child's block lies
    // inside the parent's front, so merging pads each child column with
    // z = fp - qc explicit zeros.
    // Saved: the child's front is no longer zeroed (fc^2 / 2 words), its
    // block no longer copied out (qc^2) and extend-added (qc^2 / 2 read,
    // qc^2 / 2 read-modify-write); the parent's front grows by pc rows,
    // pc fp + pc^2 / 2 more words to zero. Net: pc z - 3 qc^2 words.
    // Added: the child's pivots now update the whole merged front, pc z
    // (pc + fp + qc) flops more (F(p, q) = p^3/3 + p^2 q + p q^2 for p
    // pivots over q rows below; the difference is exactly zero for z = 0).
    // Merge when the flops added cost less than the words saved.
    static bool cb_merge_pays(LongInt pc, LongInt qc, LongInt fp)
    {
        if (qc < kCostMinBlock)
            return false;
        const double alpha = kCostWordFlops;
        const double z = static_cast<double>(std::max<LongInt>(fp - qc, 0));
        const double dpc = static_cast<double>(pc);
        const double dqc = static_cast<double>(qc);
        const double added = dpc * z * (dpc + static_cast<double>(fp) + dqc + alpha);
        return added < 3.0 * alpha * dqc * dqc;
    }

    // Column counts by Gilbert, Ng & Peyton (1994), as CSparse's cs_counts:
    // each row subtree contributes only through its skeleton (leaves) and
    // least common ancestors, found with path-compressed union-find, so the
    // cost is O(nnz(A) alpha(n)) instead of one step per entry of L (the
    // row-subtree walk this replaces cost 20% of analysis on bmwcra_1).
    // Needs parent[j] > j, true for the etree of a permuted matrix.
    // for_each_below(j, f) calls f(i) for every row i > j of column j of the
    // strict lower triangle, in any order (the result does not depend on
    // it). work: 4n ints; delta (the counts) n ints.
    template <class ForEachBelow>
    static void gnp_column_counts(Int n, const Int *parent, const Int *post, Int *delta,
                                  Int *work, ForEachBelow &&for_each_below)
    {
        const auto sn = static_cast<std::size_t>(n);
        std::fill(work, work + 4 * sn, -1);
        Int *ancestor = work;
        Int *maxfirst = ancestor + sn;
        Int *prevleaf = maxfirst + sn;
        Int *first = prevleaf + sn;
        for (Int k = 0; k < n; ++k)
        {
            Int j = post[k];
            delta[j] = (first[j] == -1) ? 1 : 0; // leaf
            for (; j != -1 && first[j] == -1; j = parent[j])
                first[j] = k;
        }
        for (Int i = 0; i < n; ++i)
            ancestor[i] = i;
        for (Int k = 0; k < n; ++k)
        {
            const Int j = post[k];
            if (parent[j] != -1)
                --delta[parent[j]];
            for_each_below(j, [&](Int i) {
                if (first[j] <= maxfirst[i])
                    return; // j is not a leaf of row subtree i
                maxfirst[i] = first[j];
                const Int jprev = prevleaf[i];
                prevleaf[i] = j;
                ++delta[j]; // A(i, j) is in the skeleton
                if (jprev == -1)
                    return; // first leaf of row subtree i
                Int q = jprev;
                while (q != ancestor[q])
                    q = ancestor[q];
                for (Int s = jprev; s != q;)
                {
                    const Int sparent = ancestor[s];
                    ancestor[s] = q;
                    s = sparent;
                }
                --delta[q]; // q = lca(jprev, j) was counted twice
            });
            if (parent[j] != -1)
                ancestor[j] = parent[j];
        }
        for (Int j = 0; j < n; ++j)
            if (parent[j] != -1)
                delta[parent[j]] += delta[j];
    }

    std::vector<Int> filled_column_counts_from_rows(Int n, const Int *row_ptr,
                                                    const Int *row_cols,
                                                    const EliminationTree &etree)
    {
        const auto sn = static_cast<std::size_t>(n);

        // Column form of the strict lower triangle: rows i > j of column j.
        std::vector<Int> cp(sn + 1, 0);
        for (Int i = 0; i < n; ++i)
            for (Int p = row_ptr[i]; p < row_ptr[i + 1]; ++p)
                if (row_cols[p] < i)
                    ++cp[static_cast<std::size_t>(row_cols[p]) + 1];
        for (std::size_t j = 0; j < sn; ++j)
            cp[j + 1] += cp[j];
        std::vector<Int> ci(static_cast<std::size_t>(cp[sn]));
        {
            std::vector<Int> next(cp.begin(), cp.end() - 1);
            for (Int i = 0; i < n; ++i)
                for (Int p = row_ptr[i]; p < row_ptr[i + 1]; ++p)
                    if (row_cols[p] < i)
                        ci[static_cast<std::size_t>(next[static_cast<std::size_t>(row_cols[p])]++)] = i;
        }

        std::vector<Int> w(4 * sn);
        std::vector<Int> delta(sn);
        gnp_column_counts(n, etree.parent.data(), etree.postorder.data(), delta.data(), w.data(),
                          [&](Int j, auto &&f) {
                              for (Int p = cp[static_cast<std::size_t>(j)];
                                   p < cp[static_cast<std::size_t>(j) + 1]; ++p)
                                  f(ci[static_cast<std::size_t>(p)]);
                          });
        return delta;
    }

    void filled_column_counts_from_adjacency(Int n, const Int *xadj, const Int *adj,
                                             const Int *perm, const Int *iperm,
                                             const Int *parent, const Int *postorder,
                                             Int *colcount, Int *work)
    {
        // Column j of P A P^T below the diagonal: the neighbours of old
        // vertex perm[j] numbered above j. No permuted copy is formed.
        gnp_column_counts(n, parent, postorder, colcount, work, [&](Int j, auto &&f) {
            const Int v = perm[j];
            for (Int p = xadj[v]; p < xadj[v + 1]; ++p)
            {
                const Int i = iperm[adj[p]];
                if (i > j)
                    f(i);
            }
        });
    }

    std::size_t symbolic_tree_counts_work_size(Int n, std::size_t nz_adj)
    {
        return 6 * static_cast<std::size_t>(n) + 1 + nz_adj / 2;
    }

    Int symbolic_tree_counts(Int n, const Int *xadj, const Int *adj, const Int *perm,
                             const Int *iperm, const SymbolicTree &out, Int *work)
    {
        const auto sn = static_cast<std::size_t>(n);
        Int *const parent = out.parent;
        Int *up_ptr = work;              // n + 1
        Int *size = up_ptr + sn + 1;     // n: columns in j's subtree
        Int *depth = size + sn;          // n: longest path from j to a leaf
        Int *ancestor = depth + sn;      // n
        Int *first = ancestor + sn;      // n: first descendant, postordered
        Int *prev = first + sn;          // n
        Int *up = prev + sn;             // nz_adj / 2

        // Liu's algorithm over the rows of P A P^T (etree_from_adjacency).
        // The neighbours numbered above a vertex, its column, are kept in
        // `up` for the counts. (Splitting each list without a branch first
        // and climbing from a buffer took 1.2-1.4x the time of this loop.)
        // A subtree is complete when it is linked to its parent, so sizes
        // and depths come along.
        Int nu = 0;
        Int max_depth = 0;
        for (Int k = 0; k < n; ++k)
        {
            const Int v = perm[k];
            const Int nu0 = nu;
            Int size_k = 1;
            Int depth_k = 0;
            parent[k] = -1;
            ancestor[k] = n; // unlinked; like k itself, it ends a climb below
            for (Int p = xadj[v], p1 = xadj[v + 1]; p < p1; ++p)
            {
                Int r = iperm[adj[p]];
                if (r > k)
                {
                    up[nu++] = r;
                    continue;
                }
                Int a = ancestor[r];
                while (a < k)
                {
                    ancestor[r] = k;
                    r = a;
                    a = ancestor[r];
                }
                if (a == n)
                {
                    parent[r] = k;
                    ancestor[r] = k;
                    size_k += size[r];
                    depth_k = std::max(depth_k, depth[r] + 1);
                }
            }
            up_ptr[k] = nu0;
            out.above[k] = nu - nu0;
            size[k] = size_k;
            depth[k] = depth_k;
            max_depth = std::max(max_depth, depth_k);
        }
        up_ptr[sn] = nu;

        // Postorder from the subtree sizes, as etree_postorder, from the
        // last column down: a column's parent has its position already, so
        // the relabelled tree and the start values of the counts (below)
        // come in the same pass.
        Int *const parent1 = out.parent_post;
        Int *const delta = out.colcount_post;
        Int *back = depth; // depth is done
        Int root_back = n - 1;
        for (Int j = n - 1; j >= 0; --j)
        {
            const Int p = parent[j];
            Int &b = p >= 0 ? back[p] : root_back;
            const Int pos = b;
            b = pos - size[j];
            back[j] = pos - 1;
            out.postorder[pos] = j;
            out.inv_postorder[j] = pos;
            parent1[pos] = p >= 0 ? out.inv_postorder[p] : -1;
            first[pos] = pos - size[j] + 1;
            delta[pos] = size[j] == 1 ? 1 : 0;
            ancestor[pos] = pos;
            prev[pos] = -1;
        }

        // Column counts as gnp_column_counts, on the postordered numbering
        // (columns, parents and the union-find; rows i keep their label,
        // which only indexes prev). Column k's subtree is first[k] .. k, so its
        // first descendant needs no walk, and the last leaf seen in
        // row subtree i, prev[i], also answers the skeleton test: k is a new
        // leaf unless prev[i] lies in k's subtree. A count is final once its
        // column is done, because the common ancestors corrected later lie
        // above every column done so far.
        for (Int k = 0; k < n; ++k)
        {
            const Int j = out.postorder[k];
            const Int first_k = first[k];
            Int count = delta[k];
            for (Int t = up_ptr[j], t1 = up_ptr[j + 1]; t < t1; ++t)
            {
                const Int i = up[t];
                const Int kprev = prev[i];
                if (kprev >= first_k)
                    continue; // k is not a leaf of row subtree i
                prev[i] = k;
                ++count; // A(i, k) is in the skeleton
                if (kprev < 0)
                    continue; // first leaf of row subtree i
                Int q = kprev;
                while (q != ancestor[q])
                    q = ancestor[q];
                for (Int s = kprev; s != q;)
                {
                    const Int up_s = ancestor[s];
                    ancestor[s] = q;
                    s = up_s;
                }
                --delta[q]; // q = lca(kprev, k) was counted twice
            }
            delta[k] = count;
            out.colcount[j] = count;
            const Int p = parent1[k];
            if (p >= 0)
            {
                delta[p] += count - 1;
                ancestor[k] = p;
            }
        }
        return max_depth;
    }

    // Compute exact simplicial column counts |L_{*w}| of the Cholesky factor.
    // Characterization (Liu 1990): i in Struct(L_{*w}) iff A(i,k) != 0 for some
    // k whose etree path to i passes through w.  For each row i we therefore
    // walk the path k -> i from every column k containing i, crediting row i
    // to each vertex on the path.  mark[w] == i means row i was already
    // credited to column w; walks for a given i stop at the first credited
    // vertex because the whole suffix up to i is then already credited as
    // well.  Grouping the walks per i (outer loop) is what makes this
    // early-stop dedup valid.  Time O(nnz + union-of-path lengths).
    static std::vector<Int> filled_col_counts(Int n,
                                                const std::vector<Int> &col_ptr,
                                                const std::vector<Int> &row_idx,
                                                const EliminationTree &etree)
    {
        const auto sn = static_cast<std::size_t>(n);

        // Transpose lower CSC -> upper CSR: for each row i, the columns k < i
        // with A(i,k) != 0 (subdiagonal entries only; diagonals skipped).
        std::vector<Int> ucol(sn + 1, 0);
        for (Int k = 0; k < n; ++k)
            for (Int p = col_ptr[static_cast<std::size_t>(k)];
                 p < col_ptr[static_cast<std::size_t>(k) + 1]; ++p)
            {
                const Int i = row_idx[static_cast<std::size_t>(p)];
                if (i > k)
                    ++ucol[static_cast<std::size_t>(i) + 1];
            }
        for (Int i = 0; i < n; ++i)
            ucol[static_cast<std::size_t>(i) + 1] +=
                ucol[static_cast<std::size_t>(i)];
        std::vector<Int> urow(static_cast<std::size_t>(ucol[sn]));
        {
            std::vector<Int> pos(ucol.begin(),
                                   ucol.begin() + static_cast<std::ptrdiff_t>(n));
            for (Int k = 0; k < n; ++k)
                for (Int p = col_ptr[static_cast<std::size_t>(k)];
                     p < col_ptr[static_cast<std::size_t>(k) + 1]; ++p)
                {
                    const Int i = row_idx[static_cast<std::size_t>(p)];
                    if (i > k)
                        urow[static_cast<std::size_t>(
                            pos[static_cast<std::size_t>(i)]++)] = k;
                }
        }

        return filled_column_counts_from_rows(n, ucol.data(), urow.data(), etree);
    }

    std::vector<Supernode> detect_fundamental_supernodes(Int n,
                                                         const std::vector<Int> &col_ptr,
                                                         const std::vector<Int> &row_idx,
                                                         const EliminationTree &etree)
    {
        if (n == 0)
            return {};

        // Count etree children for each node
        std::vector<Int> nchildren(static_cast<std::size_t>(n), 0);
        for (Int j = 0; j < n; ++j)
        {
            const Int p = etree.parent[static_cast<std::size_t>(j)];
            if (p >= 0)
                ++nchildren[static_cast<std::size_t>(p)];
        }

        // Filled column counts |L_{*j}| (structure of the factor, not of A).
        // Using original column counts fragments large ordered separators into
        // singleton supernodes; filled counts recover the true fundamental
        // supernodes (Liu-Ng-Peyton): j continues the supernode of j-1 iff
        //   (1) etree.parent[j-1] == j
        //   (2) j-1 is j's only etree child
        //   (3) |L_{*j-1}| == |L_{*j}| + 1
        std::vector<Int> colcount =
            filled_col_counts(n, col_ptr, row_idx, etree);

        std::vector<Int> snode_id(static_cast<std::size_t>(n), -1);
        std::vector<Int> snode_start; // first column of each supernode
        snode_start.reserve(static_cast<std::size_t>(n));
        for (Int j = 0; j < n; ++j)
        {
            bool new_snode = (j == 0);
            if (!new_snode)
            {
                const Int par_prev = etree.parent[static_cast<std::size_t>(j - 1)];
                new_snode = (par_prev != j) ||
                            (nchildren[static_cast<std::size_t>(j)] != 1) ||
                            (colcount[static_cast<std::size_t>(j - 1)] !=
                             colcount[static_cast<std::size_t>(j)] + 1);
            }
            if (new_snode)
            {
                snode_id[static_cast<std::size_t>(j)] = static_cast<Int>(snode_start.size());
                snode_start.push_back(j);
            }
            else
            {
                snode_id[static_cast<std::size_t>(j)] = static_cast<Int>(snode_start.size()) - 1;
            }
        }

        const Int nsn = static_cast<Int>(snode_start.size());
        std::vector<Supernode> result(static_cast<std::size_t>(nsn));
        for (Int s = 0; s < nsn; ++s)
        {
            result[static_cast<std::size_t>(s)].col_start = snode_start[static_cast<std::size_t>(s)];
            result[static_cast<std::size_t>(s)].col_end =
                (s + 1 < nsn) ? snode_start[static_cast<std::size_t>(s) + 1] : n;
            result[static_cast<std::size_t>(s)].parent = -1;
        }

        // Build supernode tree: parent of SN s = SN containing etree.parent[last col of s]
        for (Int s = 0; s < nsn; ++s)
        {
            const Int last_col = result[static_cast<std::size_t>(s)].col_end - 1;
            const Int par_col = etree.parent[static_cast<std::size_t>(last_col)];
            if (par_col < 0)
                continue;
            const Int par_sn = snode_id[static_cast<std::size_t>(par_col)];
            result[static_cast<std::size_t>(s)].parent = par_sn;
        }

        return result;
    }

    std::vector<Supernode> amalgamate_supernodes(std::vector<Supernode> supernodes, Int nemin)
    {
        if (nemin <= 1)
            return supernodes;

        const Int nsn = static_cast<Int>(supernodes.size());

        // Single bottom-up pass: parents always have larger indices than
        // children (etree property), so cascading merges settle in one sweep.
        // new_parent[c] tracks each node's current effective parent; dead
        // supernodes are skipped through when the final tree is rebuilt.
        std::vector<Int> new_parent(static_cast<std::size_t>(nsn));
        std::vector<char> dead(static_cast<std::size_t>(nsn), 0);
        for (Int s = 0; s < nsn; ++s)
            new_parent[static_cast<std::size_t>(s)] =
                supernodes[static_cast<std::size_t>(s)].parent;

        for (Int s = 0; s < nsn; ++s)
        {
            if (dead[static_cast<std::size_t>(s)])
                continue;
            const Int p = new_parent[static_cast<std::size_t>(s)];
            if (p < 0 || dead[static_cast<std::size_t>(p)])
                continue;

            if (supernodes[static_cast<std::size_t>(s)].width() < nemin &&
                supernodes[static_cast<std::size_t>(p)].width() < nemin &&
                supernodes[static_cast<std::size_t>(s)].col_end ==
                    supernodes[static_cast<std::size_t>(p)].col_start)
            {
                // Merge s into p: absorb s's column range. s's children (all
                // already visited: smaller indices) keep pointing at s; the
                // parent resolution below skips through dead nodes to p.
                supernodes[static_cast<std::size_t>(p)].col_start =
                    supernodes[static_cast<std::size_t>(s)].col_start;
                dead[static_cast<std::size_t>(s)] = 1;
            }
        }

        // Collect survivors (sorted by col_start preserves postorder)
        std::vector<Int> valid;
        valid.reserve(static_cast<std::size_t>(nsn));
        for (Int s = 0; s < nsn; ++s)
            if (!dead[static_cast<std::size_t>(s)])
                valid.push_back(s);

        const Int nr = static_cast<Int>(valid.size());

        // Resolve each node's effective parent through dead supernodes
        std::vector<Int> orig_to_ri(static_cast<std::size_t>(nsn), -1);
        for (Int i = 0; i < nr; ++i)
            orig_to_ri[static_cast<std::size_t>(valid[static_cast<std::size_t>(i)])] = i;

        std::vector<Supernode> result(static_cast<std::size_t>(nr));
        for (Int i = 0; i < nr; ++i)
        {
            const Int s = valid[static_cast<std::size_t>(i)];
            result[static_cast<std::size_t>(i)].col_start = supernodes[static_cast<std::size_t>(s)].col_start;
            result[static_cast<std::size_t>(i)].col_end = supernodes[static_cast<std::size_t>(s)].col_end;
            result[static_cast<std::size_t>(i)].parent = -1;
        }

        for (Int i = 0; i < nr; ++i)
        {
            const Int s = valid[static_cast<std::size_t>(i)];
            Int par = new_parent[static_cast<std::size_t>(s)];
            while (par >= 0 && dead[static_cast<std::size_t>(par)])
                par = new_parent[static_cast<std::size_t>(par)];
            if (par < 0)
                continue;
            const Int ri_par = orig_to_ri[static_cast<std::size_t>(par)];
            result[static_cast<std::size_t>(i)].parent = ri_par;
        }

        return result;
    }

    namespace
    {
        // A supernode during amalgamate_relaxed. fill: true factor entries of
        // the columns merged so far. parent: fundamental parent. below: rows
        // below its last column, which no merge changes. group: the survivor
        // it ends up in, itself for a survivor (-1 until known). groups,
        // subtree_cols: survivors and columns of its subtree.
        struct MergeNode
        {
            LongInt fill;
            Int parent;
            Int nelim;
            Int below;
            Int group;
            Int groups;
            Int subtree_cols;
        };
        static_assert(sizeof(MergeNode) == 8 * sizeof(Int));
    } // namespace

    std::size_t amalgamate_relaxed_work_size(Int n)
    {
        return 11 * static_cast<std::size_t>(n) + 2;
    }

    void amalgamate_relaxed(Int n, const Int *parent, const Int *colcount, Int nemin,
                            std::vector<Int> &order, std::vector<Supernode> &snodes,
                            const std::uint8_t *keep_with_parent, Int *work,
                            Amalgamation rule)
    {
        order.resize(static_cast<std::size_t>(n));
        snodes.clear();
        if (n == 0)
            return;
        const auto sn = static_cast<std::size_t>(n);

        // Every temporary lives in one block: the caller's, or an own one.
        std::vector<Int> own;
        if (work == nullptr)
        {
            own.resize(amalgamate_relaxed_work_size(n));
            work = own.data();
        }
        Int *nchildren = work;                 // n
        Int *snode_at = nchildren + sn;        // n: supernode that starts at a column
        Int *first = snode_at + sn;            // nsn + 1 <= n + 1
        // Supernodes (nsn <= n of 8 ints), 8-byte aligned past first.
        Int *node_base = first + sn + 1;
        if ((reinterpret_cast<std::uintptr_t>(node_base) % alignof(MergeNode)) != 0)
            ++node_base;
        MergeNode *node = reinterpret_cast<MergeNode *>(node_base);

        // Fundamental supernodes of the postordered numbering. A column's
        // children all precede it, so its child count is final on arrival.
        std::fill(nchildren, nchildren + n, 0);
        Int nsn = 0;
        for (Int j = 0; j < n; ++j)
        {
            const bool new_snode = (j == 0) || (parent[j - 1] != j) || (nchildren[j] != 1) ||
                                   (colcount[j - 1] != colcount[j] + 1);
            if (new_snode)
            {
                snode_at[j] = nsn;
                first[nsn++] = j;
            }
            if (parent[j] >= 0)
                ++nchildren[parent[j]];
        }
        first[nsn] = n;
        for (Int s = 0; s < nsn; ++s)
        {
            // The parent of a last column starts a supernode: were it
            // inside one, the column before it, its only child, would be in
            // the same supernode. Counts fall by one per column inside a
            // supernode, which sums them in closed form.
            const Int last = first[s + 1] - 1;
            const Int pc = parent[last];
            const LongInt width = first[s + 1] - first[s];
            node[s].fill = width * colcount[last] + width * (width - 1) / 2;
            node[s].parent = pc >= 0 ? snode_at[pc] : -1;
            node[s].nelim = static_cast<Int>(width);
            node[s].below = colcount[last] - 1;
            node[s].group = s;
            node[s].groups = 0;
            node[s].subtree_cols = static_cast<Int>(width);
        }

        // Merge bottom-up (children have smaller indices).
        //
        // Both must have fewer than nemin columns (MA97's rule), and, as in
        // CHOLMOD's relaxed supernodes, the merged node may carry only a
        // bounded share of explicit zeros. Its rows are its columns plus the
        // rows below the parent's last column (a child's structure is inside
        // the parent's), so for k columns and q such rows the front stores
        // k (k + q) values (column-major, the pivot block's upper triangle
        // included), of which the column counts are true fill. Without the
        // bound, KKT trees of tiny supernodes doubled the factor with zeros
        // (pde_control_120: 2.46M stored values vs 1.27M), which every solve
        // then streams through.
        const auto merges = [&](Int s, const MergeNode &c, const MergeNode &p) {
            // Forced merges (keep_with_parent): a flagged column whose parent
            // lies in another fundamental supernode is its supernode's last
            // column (inside one, parent[j] == j + 1).
            if (keep_with_parent != nullptr && keep_with_parent[first[s + 1] - 1] != 0)
                return true;
            if (nemin <= 1)
                return false;
            const bool small = c.nelim < nemin && p.nelim < nemin;
            if (small || rule == Amalgamation::SmfPlusCholmod)
            {
                const auto stored = [](LongInt cols, LongInt below) { return cols * (cols + below); };
                const LongInt k = static_cast<LongInt>(c.nelim) + p.nelim;
                const LongInt entries = stored(k, p.below);
                const LongInt zeros = entries - c.fill - p.fill;
                const LongInt added = entries - stored(c.nelim, c.below) - stored(p.nelim, p.below);
                if (small && !(added > kAmalgamateFreeZeros &&
                               static_cast<double>(zeros) >
                                   kAmalgamateMaxZeroShare * static_cast<double>(entries)))
                    return true;
                if (rule == Amalgamation::SmfPlusCholmod)
                {
                    // CHOLMOD's default relaxation (nrelax 4/16/48, zrelax
                    // 0.8/0.1/0.05), independent of the nemin gate (nemin 1 still means
                    // no amalgamation).
                    const double z = static_cast<double>(zeros) / static_cast<double>(entries);
                    return k <= 4 || added <= 0 || (k <= 16 && z < 0.8) || (k <= 48 && z < 0.1) ||
                           z < 0.05;
                }
            }
            return rule == Amalgamation::CostModel &&
                   cb_merge_pays(c.nelim, c.below, static_cast<LongInt>(p.nelim) + p.below);
        };
        Int ng = 0;
        for (Int s = 0; s < nsn; ++s)
        {
            MergeNode &c = node[s];
            if (c.parent < 0)
            {
                ng += ++c.groups;
                continue;
            }
            MergeNode &p = node[c.parent];
            if (merges(s, c, p))
            {
                c.group = -1;
                p.nelim += c.nelim;
                p.fill += c.fill;
            }
            else
                ++c.groups;
            p.groups += c.groups;
            p.subtree_cols += c.subtree_cols;
        }

        // Number the survivors in the postorder of their tree, roots and
        // children in increasing index, without a search: from the last one
        // down, each takes its place from the back of its parent's range (as
        // etree_postorder), in groups and in columns. A merged node's parent
        // has a larger index, so its group is known on arrival.
        snodes.resize(static_cast<std::size_t>(ng));
        Int *new_id = nchildren;               // nsn (nchildren is done)
        Int *col_next = snode_at;              // nsn (snode_at is done)
        Int root_id = ng;
        Int root_col = n;
        for (Int s = nsn - 1; s >= 0; --s)
        {
            MergeNode &x = node[s];
            const Int g = x.parent >= 0 ? node[x.parent].group : -1; // parent group
            if (x.group < 0)
            {
                x.group = g;
                continue;
            }
            // In a placed group, groups and subtree_cols are the ends of the
            // ranges still free for its children.
            Int &id_end = g >= 0 ? node[g].groups : root_id;
            Int &col_end = g >= 0 ? node[g].subtree_cols : root_col;
            const Int id = id_end - 1;
            const Int end = col_end;
            const Int start = end - x.nelim;
            id_end -= x.groups;
            col_end -= x.subtree_cols;
            snodes[static_cast<std::size_t>(id)] = {start, end, g >= 0 ? new_id[g] : -1};
            new_id[s] = id;
            col_next[s] = start;
            x.groups = id;
            x.subtree_cols = start;
        }

        // Columns of each group in increasing input index.
        for (Int s = 0; s < nsn; ++s)
        {
            const Int g = node[s].group;
            Int pos = col_next[g];
            for (Int j = first[s]; j < first[s + 1]; ++j)
                order[static_cast<std::size_t>(pos++)] = j;
            col_next[g] = pos;
        }
    }

    void build_children_csr(std::span<const Supernode> snodes,
                            std::vector<Int> &child_ptr, std::vector<Int> &child_idx)
    {
        const std::size_t nsn = snodes.size();
        child_ptr.assign(nsn + 1, 0);
        // Pass 1: count each parent's children.
        for (std::size_t s = 0; s < nsn; ++s)
        {
            const Int par = snodes[s].parent;
            if (par >= 0)
                ++child_ptr[static_cast<std::size_t>(par) + 1];
        }
        for (std::size_t s = 0; s < nsn; ++s)
            child_ptr[s + 1] += child_ptr[s];
        child_idx.resize(static_cast<std::size_t>(child_ptr[nsn]));
        // Pass 2: fill each parent's slots from the back while visiting the
        // children in increasing index, which leaves them in descending order.
        // child_ptr[par + 1] serves as the moving end and is restored after.
        for (std::size_t s = 0; s < nsn; ++s)
        {
            const Int par = snodes[s].parent;
            if (par >= 0)
            {
                const Int slot = --child_ptr[static_cast<std::size_t>(par) + 1];
                child_idx[static_cast<std::size_t>(slot)] = static_cast<Int>(s);
            }
        }
        // Each end pointer child_ptr[p + 1] was decremented down to p's
        // start, i.e. now holds the original child_ptr[p]: shift down by one.
        const Int total = static_cast<Int>(child_idx.size());
        for (std::size_t s = 0; s < nsn; ++s)
            child_ptr[s] = child_ptr[s + 1];
        child_ptr[nsn] = total;
    }

} // namespace smf
