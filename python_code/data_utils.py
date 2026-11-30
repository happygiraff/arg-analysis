import pandas as pd
import json
import tskit
import numpy as np


# ===============================================================
# general
# ===============================================================
def haplotype_columns(df):
    """Columns named with a number (5, 6, ..., or "5", "6", ...), in numeric order."""
    cols = [c for c in df.columns if str(c).isdigit()]
    return sorted(cols, key=int)


def mutation_rate_from_provenance(ts):
    """The rate passed to msprime.sim_mutations, read from the provenance records."""
    rates = []
    for p in ts.provenances():
        record = json.loads(p.record)
        params = record.get("parameters", {})
        if params.get("command") == "sim_mutations":
            rates.append(params.get("rate"))
    return rates


def mutation_branches(tree, states):
    """Branches where the reconstruction changes state: (child node, parent node)."""
    return [(u, tree.parent(u)) for u in states
            if tree.parent(u) != -1 and states[u] != states[tree.parent(u)]]


# ===============================================================
# clade correlation
# ===============================================================
def clade_correlations(tree, carrier, *, include_singletons=True, include_root=True):
    """
    Correlation between a SNP and every clade of a tree, without building the
    membership matrix. Gives the same result as
    correlate_clades(*clade_membership(tree, ...)[::2], carrier) but much faster.

    Parameters
    ----------
    tree : tskit.Tree
    carrier : array-like
        0/1 value per sample, in tree.tree_sequence.samples() order.
    include_singletons, include_root : bool
        Same meaning as in clade_membership.

    Returns
    -------
    node_ids : np.ndarray
        Nodes in postorder (same order as clade_membership).
    correlations : np.ndarray
        Pearson (phi) correlation between the carrier vector and "is below this node";
        NaN where it is undefined (e.g. the root, whose clade is every sample).
    """
    sample_ids = tree.tree_sequence.samples()
    y = np.asarray(carrier)
    if y.shape != (len(sample_ids),):
        raise ValueError("Provide one carrier value per sample.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Carrier array must contain only 0 and 1.")
    n, c = len(y), int(y.sum())
    if c == 0 or c == n:
        raise ValueError("Carrier array must contain both carriers and non-carriers.")

    is_carrier = dict(zip(sample_ids.tolist(), y.tolist()))
    carriers_below = {}
    node_ids, correlations = [], []
    for u in tree.nodes(order="postorder"):
        # carriers below u = u itself (if it is a carrier sample) + carriers below each child
        carriers_below[u] = is_carrier.get(u, 0) + sum(carriers_below[ch] for ch in tree.children(u))
        b = tree.num_samples(u)                       # samples below u
        if not (include_singletons or b >= 2) or not (include_root or not tree.is_root(u)):
            continue
        a = carriers_below[u]
        denom = np.sqrt(b * (n - b) * c * (n - c))
        node_ids.append(u)
        correlations.append((a * n - b * c) / denom if denom > 0 else np.nan)
    return np.array(node_ids, dtype=np.int32), np.array(correlations)


def clade_membership(tree, *, include_singletons=True, include_root=True):
    """Return node IDs and a binary sample-membership matrix for a tree.

    Not needed for the correlation (use clade_correlations); kept for when you
    want the matrix itself, e.g. for plotting which samples sit under which nodes.

    Parameters
    ----------
    tree : tskit.Tree
        Tree whose clades will be represented.
    include_singletons : bool, optional
        Include nodes with exactly one descendant sample. Defaults to True.
    include_root : bool, optional
        Include the root node as a clade. Defaults to True.

    Returns
    -------
    node_ids : numpy.ndarray
        IDs of the nodes represented by the rows.
    sample_ids : numpy.ndarray
        IDs of the samples represented by the columns.
    membership : numpy.ndarray
        Binary matrix where each row indicates which samples belong to a node.
    """
    sample_ids = tree.tree_sequence.samples()
    column = {int(s): j for j, s in enumerate(sample_ids)}

    node_ids = np.array([
        u for u in tree.nodes(order="postorder")
        if (include_singletons or tree.num_samples(u) >= 2)
        and (include_root or not tree.is_root(u))
    ], dtype=np.int32)

    membership = np.zeros(
        (len(node_ids), len(sample_ids)), dtype=np.uint8
    )

    for i, u in enumerate(node_ids):
        columns = [column[s] for s in tree.samples(int(u))]
        membership[i, columns] = 1

    return node_ids, sample_ids, membership


# ===============================================================
# LD
# ===============================================================
def eligible_ld_sites(ts, positions):
    """
    Sites of `ts` at the given positions, e.g. the SNPs Relate was given
    (masked SNPs are left out, so they never tag each other).

    Returns
    -------
    eligible_positions : np.ndarray, sorted (tree-sequence sites are ordered by position)
    eligible_ids : np.ndarray of site IDs in `ts`
    """
    wanted = set(np.asarray(positions).tolist())
    sites = [site for site in ts.sites() if site.position in wanted]
    eligible_positions = np.array([site.position for site in sites])
    eligible_ids = np.array([site.id for site in sites], dtype=int)
    return eligible_positions, eligible_ids


def ld_window_stats(ts, position, eligible_positions, eligible_ids, window_bp=500_000, top=10):
    """
    r^2 between the site at `position` and every eligible site within +/- window_bp,
    leaving out the focal site itself.

    Returns
    -------
    dict with n_retained_snps, max_r2, ld_score (sum of r^2), top10_r2_sum
    (NaN when there are no eligible sites or no finite r^2)
    """
    focal_site = ts.site(position=position)

    left = np.searchsorted(eligible_positions, position - window_bp, side="left")
    right = np.searchsorted(eligible_positions, position + window_bp, side="right")

    # eligible SNPs in the window, excluding the focal SNP itself
    retained_ids = eligible_ids[left:right]
    retained_ids = retained_ids[retained_ids != focal_site.id]

    out = {"n_retained_snps": len(retained_ids), "max_r2": np.nan,
           "ld_score": np.nan, f"top{top}_r2_sum": np.nan}
    if len(retained_ids) == 0:
        return out

    ld_values = ts.ld_matrix(
        sites=[[focal_site.id], retained_ids.tolist()],
        mode="site",
        stat="r2",
    )
    r2 = np.asarray(ld_values).reshape(-1)
    valid_r2 = r2[np.isfinite(r2)]
    if valid_r2.size == 0:
        return out

    k = min(top, valid_r2.size)
    out["max_r2"] = valid_r2.max()
    out["ld_score"] = valid_r2.sum()
    out[f"top{top}_r2_sum"] = np.partition(valid_r2, valid_r2.size - k)[-k:].sum()
    return out


def ld_window_table(ts, positions, eligible_positions, eligible_ids, window_bp=500_000, top=10):
    """ld_window_stats for many positions, as a DataFrame with a "SNP position" column."""
    rows = [{"SNP position": p,
             **ld_window_stats(ts, p, eligible_positions, eligible_ids, window_bp, top)}
            for p in positions]
    return pd.DataFrame(rows)


# ===============================================================
# slow reference versions, for depricated
# ===============================================================
def correlate_clades(membership, carrier):
    """Correlate each clade's sample membership with binary carrier status.

    Slow reference for clade_correlations. Returns a Pearson correlation for
    every row of ``membership``. Rows that have no variation across samples
    receive ``NaN``.
    """
    X = np.asarray(membership, dtype=float)
    y = np.asarray(carrier, dtype=float)

    if X.ndim != 2 or y.shape != (X.shape[1],):
        raise ValueError("Provide one carrier value per membership column.")
    if not np.isin(X, [0, 1]).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Membership and carrier arrays must contain only 0 and 1.")

    X_centered = X - X.mean(axis=1, keepdims=True)
    y_centered = y - y.mean()

    if np.linalg.norm(y_centered) == 0:
        raise ValueError("Carrier array must contain both carriers and non-carriers.")

    denominator = (
        np.linalg.norm(X_centered, axis=1)
        * np.linalg.norm(y_centered)
    )

    correlations = np.full(X.shape[0], np.nan)
    np.divide(
        X_centered @ y_centered,
        denominator,
        out=correlations,
        where=denominator > 0,
    )
    return correlations


def calculate_r(a, b):
    """Pearson r between two 0/1 genotype lists. Slow reference for ld_window_stats."""
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("Lists must have the same nonzero length.")

    mean_a = sum(a) / len(a)
    mean_b = sum(b) / len(b)

    numerator = sum((x - mean_a) * (y - mean_b)
                    for x, y in zip(a, b))

    denominator = (
        sum((x - mean_a)**2 for x in a)
        * sum((y - mean_b)**2 for y in b)
    ) ** 0.5

    if denominator == 0:
        raise ValueError("r is undefined when either site has no variation.")

    return numerator / denominator


def ld_score(focal, snps):
    """Sum of r^2 between a focal SNP and a list of SNPs. Slow reference for ld_window_stats."""
    return sum(calculate_r(focal, snp)**2 for snp in snps)