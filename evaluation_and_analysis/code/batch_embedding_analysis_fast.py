
from __future__ import annotations

from typing import Dict, Optional, Sequence
import numpy as np
import pandas as pd

# These functions are expected to come from batch_embedding_analysis.py
from batch_embedding_analysis import (
    subset_by_labels,
    get_embedding,
    get_obs_series,
    centroid_dispersion_table,
    pairwise_centroid_statistics,
    pairwise_distance_matrix_from_centroids,
    distance_to_reference_centroid,
    bootstrap_pair_effect,
    qc_correlation_table,
)


def one_factor_permanova_fast(
    X_embed: np.ndarray,
    group_labels: Sequence,
    n_perm: int = 999,
    random_state: int = 0,
) -> pd.DataFrame:
    """
    Faster one-factor PERMANOVA for Euclidean embeddings.

    This avoids building the full n x n distance/Gower matrix and is much faster
    for large cell numbers. Appropriate for one-factor tests on batch embeddings.
    """
    X = np.asarray(X_embed, dtype=float)
    y = np.asarray(group_labels)
    rng = np.random.default_rng(random_state)

    # center once
    X = X - X.mean(axis=0, keepdims=True)
    n, d = X.shape
    groups = pd.unique(y)
    g = len(groups)

    if g < 2:
        raise ValueError("At least two groups are required for PERMANOVA.")
    if n <= g:
        raise ValueError("Number of samples must be larger than number of groups.")

    total_ss = float(np.sum(X ** 2))

    def _between_ss(labels):
        ssb = 0.0
        for grp in pd.unique(labels):
            idx = labels == grp
            ng = int(np.sum(idx))
            mu = X[idx].mean(axis=0)
            ssb += ng * float(np.sum(mu ** 2))
        return ssb

    ss_between = _between_ss(y)
    ss_within = total_ss - ss_between

    df_between = g - 1
    df_within = n - g

    pseudo_F = (ss_between / df_between) / (ss_within / df_within)
    sequential_R2 = ss_between / total_ss
    partial_R2 = ss_between / (ss_between + ss_within)

    perm_F = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        yp = rng.permutation(y)
        ssb_p = _between_ss(yp)
        ssw_p = total_ss - ssb_p
        perm_F[i] = (ssb_p / df_between) / (ssw_p / df_within)

    p_value = (1 + np.sum(perm_F >= pseudo_F)) / (1 + n_perm)

    return pd.DataFrame(
        [{
            "term": "group",
            "df": df_between,
            "ss": ss_between,
            "pseudo_F": pseudo_F,
            "sequential_R2": sequential_R2,
            "partial_R2": partial_R2,
            "p_value": p_value,
        }]
    )


def balanced_subsample_adata(
    adata,
    group_key: str,
    groups: Optional[Sequence[str]] = None,
    max_cells_per_group: int = 2000,
    random_state: int = 0,
):
    """
    Balanced downsampling per group before expensive analysis.
    """
    rng = np.random.default_rng(random_state)
    obs = adata.obs[group_key].astype(str)
    if groups is None:
        groups = pd.unique(obs)

    keep_idx = []
    for g in groups:
        idx = np.where(obs.values == g)[0]
        if len(idx) == 0:
            continue
        n_take = min(len(idx), max_cells_per_group)
        take = rng.choice(idx, size=n_take, replace=False)
        keep_idx.extend(take.tolist())

    keep_idx = np.array(sorted(keep_idx))
    return adata[keep_idx].copy()


def analyze_technology_platforms_optimized(
    adata,
    batch_key: str = "batch",
    batch_emb_key: str = "batch_em",
    bio_key: str = "X_scProteo",
    platform_labels: Sequence[str] = ("pSCoPE", "SCoPE2", "shotgun"),
    reference_platform: str = "SCoPE2",
    qc_cols: Optional[Sequence[str]] = None,
    n_perm: int = 199,
    n_boot: int = 100,
    random_state: int = 0,
    max_cells_per_platform: Optional[int] = 2000,
    use_fast_permanova: bool = True,
    do_bootstrap: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    A faster version of analyze_technology_platforms.

    Practical defaults:
    - n_perm=199
    - n_boot=100
    - max_cells_per_platform=2000

    For exploratory analysis, this is usually enough.
    For final figures, increase n_perm and n_boot only after the pattern is stable.
    """
    ad = subset_by_labels(adata, batch_key, platform_labels)

    if max_cells_per_platform is not None:
        ad = balanced_subsample_adata(
            ad,
            group_key=batch_key,
            groups=platform_labels,
            max_cells_per_group=max_cells_per_platform,
            random_state=random_state,
        )

    X_batch = get_embedding(ad, batch_emb_key)
    y = get_obs_series(ad, batch_key).values

    out = {}
    out["dispersion"] = centroid_dispersion_table(X_batch, y)
    out["pairwise_stats"] = pairwise_centroid_statistics(X_batch, y)
    out["distance_matrix"] = pairwise_distance_matrix_from_centroids(X_batch, y)

    if use_fast_permanova:
        out["permanova"] = one_factor_permanova_fast(
            X_batch,
            y,
            n_perm=n_perm,
            random_state=random_state,
        )
    else:
        from batch_embedding_analysis import one_factor_permanova
        out["permanova"] = one_factor_permanova(
            X_batch,
            y,
            n_perm=n_perm,
            random_state=random_state,
        )

    ref_dist = distance_to_reference_centroid(X_batch, y, reference_label=reference_platform)
    out["cell_scores"] = pd.DataFrame(
        {
            "cell_id": ad.obs_names,
            "platform": y,
            f"distance_to_{reference_platform}_centroid": ref_dist,
        }
    )

    if do_bootstrap:
        boot_rows = []
        for i, g1 in enumerate(platform_labels):
            for g2 in platform_labels[i + 1 :]:
                keep = np.isin(y, [g1, g2])
                X_pair = X_batch[keep]
                y_pair = y[keep]
                boot = bootstrap_pair_effect(
                    X_pair,
                    y_pair,
                    g1,
                    g2,
                    n_boot=n_boot,
                    random_state=random_state,
                )
                boot["contrast"] = f"{g1} vs {g2}"
                boot_rows.append(boot)
        out["bootstrap_pairwise"] = pd.concat(boot_rows, axis=0, ignore_index=True)
    else:
        out["bootstrap_pairwise"] = pd.DataFrame()

    if qc_cols:
        out["qc_corr_distance_to_reference"] = qc_correlation_table(ad, ref_dist, qc_cols)

    out["analysis_info"] = pd.DataFrame([{
        "n_cells_after_subsample": ad.n_obs,
        "max_cells_per_platform": max_cells_per_platform,
        "n_perm": n_perm,
        "n_boot": n_boot,
        "use_fast_permanova": use_fast_permanova,
        "do_bootstrap": do_bootstrap,
    }])

    return out
