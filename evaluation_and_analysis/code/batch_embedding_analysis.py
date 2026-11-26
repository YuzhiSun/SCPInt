
"""
Batch embedding analysis utilities for scProteo-style AnnData objects.

Expected inputs:
- adata.obsm["X_scProteo"]: biology embedding
- adata.obsm["batch_em"]: batch embedding
- adata.obs["batch"]: batch label

Main use cases:
A) frozen vs fresh
B) pSCoPE / SCoPE2 / shotgun
C) technology effect vs preparation effect comparison

Notes
-----
1. If preparation-state and technology analyses come from different AnnData objects
   (or different model training runs), do NOT compare raw centroid distances directly.
   Prefer scale-free metrics such as:
       - standardized effect size
       - PERMANOVA R^2
       - bootstrap CI
2. For cell-type-resolved analysis, pass celltype_key="your_cell_type_column".
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist, squareform, cdist
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors


# -----------------------------
# Core helpers
# -----------------------------

def _get_array(x):
    if hasattr(x, "toarray"):
        return x.toarray()
    return np.asarray(x)


def get_embedding(adata, key: str = "batch_em") -> np.ndarray:
    return _get_array(adata.obsm[key])


def get_obs_series(adata, key: str) -> pd.Series:
    return pd.Series(adata.obs[key].values, index=adata.obs_names, name=key)


def subset_by_labels(adata, batch_key: str, labels: Sequence[str]):
    mask = adata.obs[batch_key].isin(labels).values
    return adata[mask].copy()


def balanced_indices(labels: np.ndarray, groups: Sequence[str], rng: np.random.Generator):
    idx_by_group = {g: np.where(labels == g)[0] for g in groups}
    n = min(len(v) for v in idx_by_group.values())
    sampled = []
    for g in groups:
        sampled.extend(rng.choice(idx_by_group[g], size=n, replace=True))
    return np.array(sampled)


def _rms_radius(X: np.ndarray, centroid: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((X - centroid) ** 2, axis=1))))


def centroid_dispersion_table(
    X: np.ndarray,
    labels: Sequence,
) -> pd.DataFrame:
    labels = np.asarray(labels)
    rows = []
    for g in pd.unique(labels):
        idx = np.where(labels == g)[0]
        Xg = X[idx]
        centroid = Xg.mean(axis=0)
        rows.append(
            {
                "group": g,
                "n_cells": len(idx),
                "within_dispersion": _rms_radius(Xg, centroid),
            }
        )
    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)


def pairwise_centroid_statistics(
    X: np.ndarray,
    labels: Sequence,
) -> pd.DataFrame:
    labels = np.asarray(labels)
    groups = list(pd.unique(labels))
    centroids = {g: X[labels == g].mean(axis=0) for g in groups}
    dispersions = {
        g: _rms_radius(X[labels == g], centroids[g])
        for g in groups
    }

    rows = []
    for i, g1 in enumerate(groups):
        for g2 in groups[i + 1 :]:
            dist = float(np.linalg.norm(centroids[g1] - centroids[g2]))
            pooled = np.sqrt((dispersions[g1] ** 2 + dispersions[g2] ** 2) / 2.0)
            effect = dist / pooled if pooled > 0 else np.nan
            rows.append(
                {
                    "group1": g1,
                    "group2": g2,
                    "centroid_distance": dist,
                    "standardized_effect_size": effect,
                    "dispersion_group1": dispersions[g1],
                    "dispersion_group2": dispersions[g2],
                }
            )
    return pd.DataFrame(rows)


def bootstrap_pair_effect(
    X: np.ndarray,
    labels: Sequence,
    group1: str,
    group2: str,
    n_boot: int = 500,
    random_state: int = 0,
) -> pd.DataFrame:
    labels = np.asarray(labels)
    keep = np.isin(labels, [group1, group2])
    X = X[keep]
    labels = labels[keep]

    rng = np.random.default_rng(random_state)
    rows = []
    for b in range(n_boot):
        idx = balanced_indices(labels, [group1, group2], rng)
        xb = X[idx]
        yb = labels[idx]
        stats = pairwise_centroid_statistics(xb, yb).iloc[0].to_dict()
        stats["bootstrap_id"] = b
        rows.append(stats)
    return pd.DataFrame(rows)


def bootstrap_pair_effect_by_celltype(
    X: np.ndarray,
    labels: Sequence,
    cell_types: Sequence,
    group1: str,
    group2: str,
    n_boot: int = 300,
    min_cells_per_group_per_type: int = 1,
    random_state: int = 0,
) -> pd.DataFrame:
    """
    Balanced bootstrap within each cell type, then aggregate across cell types.
    Useful when cell type composition differs across batches.
    """
    labels = np.asarray(labels)
    cell_types = np.asarray(cell_types)
    rng = np.random.default_rng(random_state)

    valid_ct = []
    for ct in pd.unique(cell_types):
        m = cell_types == ct
        n1 = np.sum(labels[m] == group1)
        n2 = np.sum(labels[m] == group2)
        if n1 >= min_cells_per_group_per_type and n2 >= min_cells_per_group_per_type:
            valid_ct.append(ct)

    if len(valid_ct) == 0:
        raise ValueError("No cell type has enough cells in both groups.")

    rows = []
    for b in range(n_boot):
        idx_all = []
        for ct in valid_ct:
            m = np.where(cell_types == ct)[0]
            m1 = m[labels[m] == group1]
            m2 = m[labels[m] == group2]
            n = min(len(m1), len(m2))
            idx_all.extend(rng.choice(m1, size=n, replace=True))
            idx_all.extend(rng.choice(m2, size=n, replace=True))
        idx_all = np.array(idx_all)
        stats = pairwise_centroid_statistics(X[idx_all], labels[idx_all]).iloc[0].to_dict()
        stats["bootstrap_id"] = b
        rows.append(stats)
    return pd.DataFrame(rows)


def pairwise_distance_matrix_from_centroids(
    X: np.ndarray,
    labels: Sequence,
) -> pd.DataFrame:
    labels = np.asarray(labels)
    groups = list(pd.unique(labels))
    centroids = {g: X[labels == g].mean(axis=0) for g in groups}
    mat = pd.DataFrame(index=groups, columns=groups, dtype=float)
    for g1 in groups:
        for g2 in groups:
            if g1 == g2:
                mat.loc[g1, g2] = 0.0
            else:
                mat.loc[g1, g2] = np.linalg.norm(centroids[g1] - centroids[g2])
    return mat


# -----------------------------
# PERMANOVA (Euclidean embedding-based implementation)
# -----------------------------

def _gower_center_from_euclidean_embedding(X: np.ndarray) -> np.ndarray:
    """
    Compute Gower-centered matrix G from Euclidean embedding X.
    Equivalent to using the Euclidean distance matrix in PERMANOVA.
    """
    D = squareform(pdist(X, metric="euclidean"))
    A = -0.5 * (D ** 2)
    n = X.shape[0]
    Hc = np.eye(n) - np.ones((n, n)) / n
    G = Hc @ A @ Hc
    return G


def _hat_matrix(X: np.ndarray) -> np.ndarray:
    return X @ np.linalg.pinv(X.T @ X) @ X.T


def _term_design_matrix(meta: pd.DataFrame, factors: Sequence[str]) -> np.ndarray:
    parts = [np.ones((len(meta), 1))]
    for f in factors:
        d = pd.get_dummies(meta[f].astype("category"), drop_first=True)
        if d.shape[1] > 0:
            parts.append(d.values.astype(float))
    return np.concatenate(parts, axis=1)


def permanova_sequential_terms(
    X_embed: np.ndarray,
    meta: pd.DataFrame,
    factors: Sequence[str],
    n_perm: int = 999,
    random_state: int = 0,
) -> pd.DataFrame:
    """
    Sequential PERMANOVA for Euclidean embedding.
    Factors are tested in the provided order.

    Output columns:
    - term
    - df
    - ss
    - pseudo_F
    - sequential_R2
    - partial_R2
    - p_value
    """
    rng = np.random.default_rng(random_state)
    G = _gower_center_from_euclidean_embedding(X_embed)
    n = G.shape[0]
    I = np.eye(n)

    # observed sequential SS
    X_prev = np.ones((n, 1))
    H_prev = _hat_matrix(X_prev)

    full_X = _term_design_matrix(meta, factors)
    H_full = _hat_matrix(full_X)
    SS_res_full = np.einsum("ij,ji->", I - H_full, G)
    df_res_full = n - np.linalg.matrix_rank(full_X)
    SS_total = np.trace(G)

    rows = []
    for term in factors:
        used_terms = [r["term"] for r in rows] + [term]
        X_curr = _term_design_matrix(meta, used_terms)
        H_curr = _hat_matrix(X_curr)

        ss_term = float(np.einsum("ij,ji->", H_curr - H_prev, G))
        df_term = int(np.linalg.matrix_rank(X_curr) - np.linalg.matrix_rank(X_prev))
        pseudo_F = (ss_term / df_term) / (SS_res_full / df_res_full)
        sequential_R2 = ss_term / SS_total
        partial_R2 = ss_term / (ss_term + SS_res_full)

        rows.append(
            {
                "term": term,
                "df": df_term,
                "ss": ss_term,
                "pseudo_F": pseudo_F,
                "sequential_R2": sequential_R2,
                "partial_R2": partial_R2,
            }
        )

        X_prev = X_curr
        H_prev = H_curr

    # permutation p-values: permute sample labels in metadata
    perm_F = {term: [] for term in factors}
    for _ in range(n_perm):
        perm_idx = rng.permutation(n)
        meta_perm = meta.iloc[perm_idx].reset_index(drop=True)

        X_prev_p = np.ones((n, 1))
        H_prev_p = _hat_matrix(X_prev_p)

        full_X_p = _term_design_matrix(meta_perm, factors)
        H_full_p = _hat_matrix(full_X_p)
        SS_res_full_p = np.einsum("ij,ji->", I - H_full_p, G)
        df_res_full_p = n - np.linalg.matrix_rank(full_X_p)

        built_terms = []
        for term in factors:
            built_terms.append(term)
            X_curr_p = _term_design_matrix(meta_perm, built_terms)
            H_curr_p = _hat_matrix(X_curr_p)

            ss_term_p = float(np.einsum("ij,ji->", H_curr_p - H_prev_p, G))
            df_term_p = int(np.linalg.matrix_rank(X_curr_p) - np.linalg.matrix_rank(X_prev_p))
            Fp = (ss_term_p / df_term_p) / (SS_res_full_p / df_res_full_p)
            perm_F[term].append(Fp)

            X_prev_p = X_curr_p
            H_prev_p = H_curr_p

    out = pd.DataFrame(rows)
    pvals = []
    for _, r in out.iterrows():
        term = r["term"]
        p = (1 + np.sum(np.asarray(perm_F[term]) >= r["pseudo_F"])) / (1 + n_perm)
        pvals.append(p)
    out["p_value"] = pvals
    return out


def one_factor_permanova(
    X_embed: np.ndarray,
    group_labels: Sequence,
    n_perm: int = 999,
    random_state: int = 0,
) -> pd.DataFrame:
    meta = pd.DataFrame({"group": pd.Categorical(group_labels)})
    return permanova_sequential_terms(
        X_embed=X_embed,
        meta=meta,
        factors=["group"],
        n_perm=n_perm,
        random_state=random_state,
    )


# -----------------------------
# Local batch-effect score
# -----------------------------

def local_batch_effect_score(
    X_bio: np.ndarray,
    X_batch: np.ndarray,
    batch_labels: Sequence,
    k: int = 30,
) -> np.ndarray:
    """
    For each cell:
        score = mean distance in batch embedding to cross-batch neighbors in biology space
                - mean distance to same-batch neighbors in biology space

    Interpretation:
    - large positive: in the same biological neighborhood, the other batch is far away in batch space,
      suggesting stronger local batch effect
    - near zero: weaker local batch effect
    """
    batch_labels = np.asarray(batch_labels)
    n = X_bio.shape[0]
    k = min(k, n - 1)

    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(X_bio)
    idx = nn.kneighbors(return_distance=False)[:, 1:]

    scores = np.full(n, np.nan)
    for i in range(n):
        nbr = idx[i]
        same = nbr[batch_labels[nbr] == batch_labels[i]]
        other = nbr[batch_labels[nbr] != batch_labels[i]]

        if len(same) >= 2 and len(other) >= 2:
            d_same = np.linalg.norm(X_batch[same] - X_batch[i], axis=1).mean()
            d_other = np.linalg.norm(X_batch[other] - X_batch[i], axis=1).mean()
            scores[i] = d_other - d_same
    return scores


# -----------------------------
# QC associations
# -----------------------------

def distance_to_reference_centroid(
    X: np.ndarray,
    labels: Sequence,
    reference_label: str,
) -> np.ndarray:
    labels = np.asarray(labels)
    ref_centroid = X[labels == reference_label].mean(axis=0)
    return np.linalg.norm(X - ref_centroid, axis=1)


def projection_onto_batch_axis(
    X: np.ndarray,
    labels: Sequence,
    reference_label: str,
    target_label: str,
) -> np.ndarray:
    labels = np.asarray(labels)
    ref = X[labels == reference_label].mean(axis=0)
    tar = X[labels == target_label].mean(axis=0)
    axis = tar - ref
    axis_norm = np.linalg.norm(axis)
    if axis_norm == 0:
        return np.zeros(X.shape[0])
    axis = axis / axis_norm
    return (X - ref) @ axis


def qc_correlation_table(
    adata,
    score: np.ndarray,
    qc_cols: Sequence[str],
) -> pd.DataFrame:
    rows = []
    for col in qc_cols:
        vals = pd.to_numeric(adata.obs[col], errors="coerce").values
        mask = np.isfinite(score) & np.isfinite(vals)
        if mask.sum() < 10:
            rows.append({"qc_metric": col, "spearman_rho": np.nan, "p_value": np.nan, "n": int(mask.sum())})
            continue
        rho, p = spearmanr(score[mask], vals[mask])
        rows.append({"qc_metric": col, "spearman_rho": rho, "p_value": p, "n": int(mask.sum())})
    return pd.DataFrame(rows).sort_values("p_value", na_position="last").reset_index(drop=True)


# -----------------------------
# Cell-type resolved analysis
# -----------------------------

def celltype_pairwise_effects(
    X: np.ndarray,
    labels: Sequence,
    cell_types: Sequence,
    group1: str,
    group2: str,
    min_cells_per_group: int = 1,
) -> pd.DataFrame:
    labels = np.asarray(labels)
    cell_types = np.asarray(cell_types)

    rows = []
    for ct in pd.unique(cell_types):
        m = cell_types == ct
        n1 = np.sum(labels[m] == group1)
        n2 = np.sum(labels[m] == group2)
        if n1 < min_cells_per_group or n2 < min_cells_per_group:
            continue

        Xct = X[m]
        yct = labels[m]
        stats = pairwise_centroid_statistics(Xct, yct)
        if stats.shape[0] != 1:
            warnings.warn(f"{ct}: expected exactly one pair but found {stats.shape[0]}")
            continue
        r = stats.iloc[0].to_dict()
        r["cell_type"] = ct
        r["n_group1"] = int(n1)
        r["n_group2"] = int(n2)
        rows.append(r)

    return pd.DataFrame(rows).sort_values("standardized_effect_size", ascending=False)


def celltype_local_batch_effect(
    adata,
    celltype_key: str,
    batch_key: str = "batch",
    bio_key: str = "X_scProteo",
    batch_emb_key: str = "batch_em",
    k: int = 30,
    min_cells: int = 30,
) -> pd.DataFrame:
    X_bio = get_embedding(adata, bio_key)
    X_batch = get_embedding(adata, batch_emb_key)
    batch_labels = get_obs_series(adata, batch_key).values
    cell_types = get_obs_series(adata, celltype_key).values

    score = local_batch_effect_score(X_bio, X_batch, batch_labels, k=k)
    rows = []
    for ct in pd.unique(cell_types):
        m = cell_types == ct
        if np.sum(m) < min_cells:
            continue
        rows.append(
            {
                "cell_type": ct,
                "n_cells": int(np.sum(m)),
                "mean_local_batch_effect": float(np.nanmean(score[m])),
                "median_local_batch_effect": float(np.nanmedian(score[m])),
            }
        )
    return pd.DataFrame(rows).sort_values("mean_local_batch_effect", ascending=False)


# -----------------------------
# Displacement vector consistency
# -----------------------------

def displacement_vectors_by_celltype(
    X: np.ndarray,
    labels: Sequence,
    cell_types: Sequence,
    reference_label: str,
    target_label: str,
    min_cells_per_group: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns
    -------
    vector_table:
        one row per cell type with displacement vector length and cosine to global axis
    cosine_matrix:
        pairwise cosine similarity between cell-type displacement vectors
    """
    labels = np.asarray(labels)
    cell_types = np.asarray(cell_types)

    global_ref = X[labels == reference_label].mean(axis=0)
    global_tar = X[labels == target_label].mean(axis=0)
    global_vec = global_tar - global_ref
    global_norm = np.linalg.norm(global_vec)

    vectors = {}
    rows = []
    for ct in pd.unique(cell_types):
        m = cell_types == ct
        n_ref = np.sum(labels[m] == reference_label)
        n_tar = np.sum(labels[m] == target_label)
        if n_ref < min_cells_per_group or n_tar < min_cells_per_group:
            continue
        v = X[m & (labels == target_label)].mean(axis=0) - X[m & (labels == reference_label)].mean(axis=0)
        vnorm = np.linalg.norm(v)
        cos_global = np.nan
        if vnorm > 0 and global_norm > 0:
            cos_global = float(np.dot(v, global_vec) / (vnorm * global_norm))
        vectors[ct] = v
        rows.append(
            {
                "cell_type": ct,
                "vector_norm": vnorm,
                "cosine_to_global_axis": cos_global,
                "n_ref": int(n_ref),
                "n_target": int(n_tar),
            }
        )

    vector_table = pd.DataFrame(rows).sort_values("cosine_to_global_axis", ascending=False)

    if len(vectors) == 0:
        return vector_table, pd.DataFrame()

    cts = list(vectors.keys())
    mat = pd.DataFrame(index=cts, columns=cts, dtype=float)
    for a in cts:
        for b in cts:
            va, vb = vectors[a], vectors[b]
            na, nb = np.linalg.norm(va), np.linalg.norm(vb)
            if na == 0 or nb == 0:
                mat.loc[a, b] = np.nan
            else:
                mat.loc[a, b] = float(np.dot(va, vb) / (na * nb))
    return vector_table, mat


# -----------------------------
# Plotting helpers
# -----------------------------

def plot_centroid_distance_heatmap(distance_df: pd.DataFrame, title: str = "Centroid distance heatmap"):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(distance_df.values)
    ax.set_xticks(range(distance_df.shape[1]))
    ax.set_yticks(range(distance_df.shape[0]))
    ax.set_xticklabels(distance_df.columns, rotation=45, ha="right")
    ax.set_yticklabels(distance_df.index)
    ax.set_title(title)
    for i in range(distance_df.shape[0]):
        for j in range(distance_df.shape[1]):
            ax.text(j, i, f"{distance_df.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    return fig, ax


def plot_dendrogram_from_centroids(distance_df: pd.DataFrame, title: str = "Batch similarity dendrogram"):
    condensed = squareform(distance_df.values, checks=False)
    Z = linkage(condensed, method="average")
    fig, ax = plt.subplots(figsize=(6, 4))
    dendrogram(Z, labels=distance_df.index.tolist(), ax=ax)
    ax.set_ylabel("Centroid distance")
    ax.set_title(title)
    plt.tight_layout()
    return fig, ax


def plot_dispersion_vs_distance(
    pair_stats: pd.DataFrame,
    dispersion_df: pd.DataFrame,
    title: str = "Between-group distance and within-group dispersion",
):
    fig, ax = plt.subplots(figsize=(6, 4))

    # within-group dispersion
    ax.scatter(
        np.arange(len(dispersion_df)),
        dispersion_df["within_dispersion"].values,
        marker="o",
        s=80,
        label="Within-group dispersion",
    )
    for i, (_, r) in enumerate(dispersion_df.iterrows()):
        ax.text(i, r["within_dispersion"], str(r["group"]), fontsize=9, ha="center", va="bottom")

    # between-group distances
    x0 = len(dispersion_df) + 1
    for i, (_, r) in enumerate(pair_stats.iterrows()):
        ax.scatter(
            x0 + i,
            r["centroid_distance"],
            marker="s",
            s=80,
            label="Between-group distance" if i == 0 else None,
        )
        ax.text(
            x0 + i,
            r["centroid_distance"],
            f'{r["group1"]}-{r["group2"]}',
            fontsize=9,
            ha="center",
            va="bottom",
            rotation=30,
        )

    ax.set_xticks([])
    ax.set_ylabel("Distance")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    return fig, ax


# -----------------------------
# High-level workflows
# -----------------------------

def analyze_preparation_state(
    adata,
    batch_key: str = "batch",
    batch_emb_key: str = "batch_em",
    bio_key: str = "X_scProteo",
    fresh_label: str = "fresh",
    frozen_label: str = "frozen",
    celltype_key: Optional[str] = None,
    qc_cols: Optional[Sequence[str]] = None,
    k_local: int = 30,
    n_perm: int = 999,
    n_boot: int = 500,
    random_state: int = 0,
) -> Dict[str, pd.DataFrame]:
    """
    Frozen vs fresh workflow.
    """
    ad = subset_by_labels(adata, batch_key, [fresh_label, frozen_label])

    X_batch = get_embedding(ad, batch_emb_key)
    X_bio = get_embedding(ad, bio_key)
    y = get_obs_series(ad, batch_key).values

    out = {}
    out["dispersion"] = centroid_dispersion_table(X_batch, y)
    out["pairwise_stats"] = pairwise_centroid_statistics(X_batch, y)
    out["permanova"] = one_factor_permanova(X_batch, y, n_perm=n_perm, random_state=random_state)
    out["bootstrap_pair"] = bootstrap_pair_effect(
        X_batch, y, fresh_label, frozen_label, n_boot=n_boot, random_state=random_state
    )

    # per-cell scores
    prep_distance = distance_to_reference_centroid(X_batch, y, reference_label=fresh_label)
    prep_projection = projection_onto_batch_axis(X_batch, y, reference_label=fresh_label, target_label=frozen_label)
    local_score = local_batch_effect_score(X_bio, X_batch, y, k=k_local)

    out["cell_scores"] = pd.DataFrame(
        {
            "cell_id": ad.obs_names,
            "batch": y,
            "distance_to_fresh_centroid": prep_distance,
            "projection_on_fresh_to_frozen_axis": prep_projection,
            "local_batch_effect_score": local_score,
        }
    )

    if qc_cols:
        out["qc_corr_distance_to_fresh"] = qc_correlation_table(ad, prep_distance, qc_cols)
        out["qc_corr_projection"] = qc_correlation_table(ad, prep_projection, qc_cols)
        out["qc_corr_local_score"] = qc_correlation_table(ad, local_score, qc_cols)

    if celltype_key is not None:
        cell_types = get_obs_series(ad, celltype_key).values
        out["celltype_effects"] = celltype_pairwise_effects(
            X_batch, y, cell_types, fresh_label, frozen_label
        )
        out["celltype_local_effect"] = celltype_local_batch_effect(
            ad, celltype_key=celltype_key, batch_key=batch_key, bio_key=bio_key,
            batch_emb_key=batch_emb_key, k=k_local
        )
        vec_table, cosine_mat = displacement_vectors_by_celltype(
            X_batch, y, cell_types, reference_label=fresh_label, target_label=frozen_label
        )
        out["celltype_displacement_vectors"] = vec_table
        out["celltype_displacement_cosine"] = cosine_mat

        out["bootstrap_pair_celltype_balanced"] = bootstrap_pair_effect_by_celltype(
            X_batch,
            y,
            cell_types,
            fresh_label,
            frozen_label,
            n_boot=max(200, n_boot // 2),
            random_state=random_state,
        )

    return out


def analyze_technology_platforms(
    adata,
    batch_key: str = "batch",
    batch_emb_key: str = "batch_em",
    bio_key: str = "X_scProteo",
    platform_labels: Sequence[str] = ("pSCoPE", "SCoPE2", "shotgun"),
    reference_platform: str = "SCoPE2",
    qc_cols: Optional[Sequence[str]] = None,
    n_perm: int = 999,
    n_boot: int = 500,
    random_state: int = 0,
) -> Dict[str, pd.DataFrame]:
    """
    Technology platform workflow.
    """
    ad = subset_by_labels(adata, batch_key, platform_labels)
    X_batch = get_embedding(ad, batch_emb_key)
    y = get_obs_series(ad, batch_key).values

    out = {}
    out["dispersion"] = centroid_dispersion_table(X_batch, y)
    out["pairwise_stats"] = pairwise_centroid_statistics(X_batch, y)
    out["distance_matrix"] = pairwise_distance_matrix_from_centroids(X_batch, y)
    out["permanova"] = one_factor_permanova(X_batch, y, n_perm=n_perm, random_state=random_state)

    # Reference-centered per-cell scores
    ref_dist = distance_to_reference_centroid(X_batch, y, reference_label=reference_platform)
    out["cell_scores"] = pd.DataFrame(
        {
            "cell_id": ad.obs_names,
            "platform": y,
            f"distance_to_{reference_platform}_centroid": ref_dist,
        }
    )

    # Pairwise bootstrap CIs
    boot_rows = []
    for i, g1 in enumerate(platform_labels):
        for g2 in platform_labels[i + 1 :]:
            boot = bootstrap_pair_effect(X_batch, y, g1, g2, n_boot=n_boot, random_state=random_state)
            boot["contrast"] = f"{g1} vs {g2}"
            boot_rows.append(boot)
    out["bootstrap_pairwise"] = pd.concat(boot_rows, axis=0, ignore_index=True)

    if qc_cols:
        out["qc_corr_distance_to_reference"] = qc_correlation_table(ad, ref_dist, qc_cols)

    return out


def summarize_bootstrap_ci(
    boot_df: pd.DataFrame,
    metric_cols: Sequence[str] = ("centroid_distance", "standardized_effect_size"),
    group_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    if group_cols is None:
        if "contrast" in boot_df.columns:
            group_cols = ["contrast"]
        elif {"group1", "group2"}.issubset(set(boot_df.columns)):
            group_cols = ["group1", "group2"]
        else:
            group_cols = []

    rows = []
    grouped = [((), boot_df)] if len(group_cols) == 0 else boot_df.groupby(list(group_cols))
    for key, g in grouped:
        row = {}
        if len(group_cols) > 0:
            if len(group_cols) == 1:
                row[group_cols[0]] = key
            else:
                for k, v in zip(group_cols, key):
                    row[k] = v
        for m in metric_cols:
            row[f"{m}_mean"] = g[m].mean()
            row[f"{m}_ci_low"] = g[m].quantile(0.025)
            row[f"{m}_ci_high"] = g[m].quantile(0.975)
        rows.append(row)
    return pd.DataFrame(rows)


def compare_preparation_vs_technology(
    prep_results: Dict[str, pd.DataFrame],
    tech_results: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Compare scale-free effect sizes across experiments.
    Use this when prep-state and technology come from separate datasets.
    """
    prep_pair = prep_results["pairwise_stats"].copy()
    prep_perm = prep_results["permanova"].copy()
    prep_boot = summarize_bootstrap_ci(prep_results["bootstrap_pair"])

    tech_pair = tech_results["pairwise_stats"].copy()
    tech_perm = tech_results["permanova"].copy()
    tech_boot = summarize_bootstrap_ci(tech_results["bootstrap_pairwise"], group_cols=["contrast"])

    rows = []
    # preparation effect
    rows.append(
        {
            "effect_type": "Preparation state",
            "contrast": f'{prep_pair.iloc[0]["group1"]} vs {prep_pair.iloc[0]["group2"]}',
            "standardized_effect_size": prep_pair.iloc[0]["standardized_effect_size"],
            "centroid_distance": prep_pair.iloc[0]["centroid_distance"],
            "permanova_R2": prep_perm.iloc[0]["sequential_R2"],
            "permanova_partial_R2": prep_perm.iloc[0]["partial_R2"],
            "boot_effect_ci": f'{prep_boot.iloc[0]["standardized_effect_size_ci_low"]:.3f} - {prep_boot.iloc[0]["standardized_effect_size_ci_high"]:.3f}',
        }
    )

    # technology effects
    for _, r in tech_pair.iterrows():
        boot_row = tech_boot.loc[tech_boot["contrast"] == f'{r["group1"]} vs {r["group2"]}']
        if boot_row.empty:
            boot_ci = np.nan
        else:
            boot_ci = f'{boot_row.iloc[0]["standardized_effect_size_ci_low"]:.3f} - {boot_row.iloc[0]["standardized_effect_size_ci_high"]:.3f}'
        rows.append(
            {
                "effect_type": "Technology",
                "contrast": f'{r["group1"]} vs {r["group2"]}',
                "standardized_effect_size": r["standardized_effect_size"],
                "centroid_distance": r["centroid_distance"],
                "permanova_R2": tech_perm.iloc[0]["sequential_R2"],
                "permanova_partial_R2": tech_perm.iloc[0]["partial_R2"],
                "boot_effect_ci": boot_ci,
            }
        )

    out = pd.DataFrame(rows).sort_values(
        ["effect_type", "standardized_effect_size"], ascending=[True, False]
    ).reset_index(drop=True)
    return out


def compare_two_factors_in_one_adata(
    adata,
    factor1_key: str,
    factor2_key: str,
    batch_emb_key: str = "batch_em",
    n_perm: int = 999,
    random_state: int = 0,
) -> pd.DataFrame:
    """
    If technology and preparation state are available in the SAME adata.obs,
    use this function to quantify which factor explains more variance in batch embedding.

    Example:
        compare_two_factors_in_one_adata(
            adata,
            factor1_key="technology",
            factor2_key="prep_state",
        )
    """
    X_batch = get_embedding(adata, batch_emb_key)
    meta = adata.obs[[factor1_key, factor2_key]].copy()
    res = permanova_sequential_terms(
        X_embed=X_batch,
        meta=meta,
        factors=[factor1_key, factor2_key,],
        n_perm=n_perm,
        random_state=random_state,
    )
    return res


# -----------------------------
# Example usage
# -----------------------------
EXAMPLE = r"""
# Example 1: frozen vs fresh
prep_res = analyze_preparation_state(
    prep_adata,
    batch_key="batch",
    batch_emb_key="batch_em",
    bio_key="X_scProteo",
    fresh_label="fresh",
    frozen_label="frozen",
    celltype_key="cell_type",   # remove if unavailable
    qc_cols=["missingness", "protein_count", "peptide_count", "TIC"],
    n_perm=999,
    n_boot=500,
    random_state=42,
)

print(prep_res["pairwise_stats"])
print(prep_res["permanova"])
print(summarize_bootstrap_ci(prep_res["bootstrap_pair"]))

# If you want cell-type-balanced CI:
if "bootstrap_pair_celltype_balanced" in prep_res:
    print(summarize_bootstrap_ci(prep_res["bootstrap_pair_celltype_balanced"]))

# Example 2: technology platforms
tech_res = analyze_technology_platforms(
    tech_adata,
    batch_key="batch",
    batch_emb_key="batch_em",
    bio_key="X_scProteo",
    platform_labels=["pSCoPE", "SCoPE2", "shotgun"],
    reference_platform="SCoPE2",
    qc_cols=["missingness", "protein_count", "peptide_count", "TIC"],
    n_perm=999,
    n_boot=500,
    random_state=42,
)

print(tech_res["pairwise_stats"])
print(tech_res["permanova"])
print(summarize_bootstrap_ci(tech_res["bootstrap_pairwise"], group_cols=["contrast"]))

# Plot technology centroid distance heatmap
fig, ax = plot_centroid_distance_heatmap(
    tech_res["distance_matrix"],
    title="Technology centroid distance heatmap"
)
plt.show()

# Dendrogram
fig, ax = plot_dendrogram_from_centroids(
    tech_res["distance_matrix"],
    title="Technology similarity dendrogram"
)
plt.show()

# Example 3: compare prep effect vs technology effect
comparison = compare_preparation_vs_technology(prep_res, tech_res)
print(comparison)

# Example 4: if both factors exist in one adata.obs
# adata.obs["technology"] = ...
# adata.obs["prep_state"] = ...
# res2 = compare_two_factors_in_one_adata(
#     adata,
#     factor1_key="technology",
#     factor2_key="prep_state",
#     batch_emb_key="batch_em",
#     n_perm=999,
#     random_state=42,
# )
# print(res2)
"""
