"""Differential protein and ordered trend analysis for the human IPC-EN clusters."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import false_discovery_control, mannwhitneyu


def differential_proteins(adata, clusters=("0", "1", "2")):
    """Compare each cluster with the rest and adjust all valid p-values together."""
    labels = adata.obs['leiden'].astype(str)
    missing_clusters = set(clusters) - set(labels)
    if missing_clusters:
        raise ValueError(f"缺少聚类 {sorted(missing_clusters)}，请先运行上方 Leiden 聚类。")

    # 只比较 0/1/2；显式从 X 取值，并复制以保留原数据
    ipcen_de_adata = adata[labels.isin(clusters)].copy()
    ipcen_de_adata.obs['leiden'] = pd.Categorical(
        ipcen_de_adata.obs['leiden'].astype(str), categories=clusters, ordered=True
    )
    if not ipcen_de_adata.var_names.is_unique:
        raise ValueError("var_names 存在重复蛋白名，请先明确唯一蛋白标识后再分析。")
    de_X = ipcen_de_adata.X
    if sparse.issparse(de_X):
        de_X = de_X.toarray()
    de_X = np.array(de_X, dtype=float, copy=True)
    if np.isinf(de_X).any():
        raise ValueError("X 含有无穷值，请先检查表达矩阵。")
    # NaN 不当作 0；检验与均值计算均忽略 NaN
    cluster_labels = ipcen_de_adata.obs['leiden'].astype(str).to_numpy()
    protein_names = ipcen_de_adata.var_names.to_numpy()
    de_tables = []
    for cluster in clusters:
        in_cluster = cluster_labels == cluster
        x_in, x_rest = de_X[in_cluster], de_X[~in_cluster]
        n_in = np.isfinite(x_in).sum(axis=0)
        n_rest = np.isfinite(x_rest).sum(axis=0)
        valid = (n_in >= 2) & (n_rest >= 2)
        if not valid.any():
            raise ValueError(f"簇 {cluster} 无可检验蛋白：每侧至少需要 2 个有效表达值。")
        result = mannwhitneyu(
            x_in[:, valid], x_rest[:, valid], axis=0,
            alternative='two-sided', method='asymptotic', nan_policy='omit'
        )
        mean_in = np.nanmean(x_in[:, valid], axis=0)
        mean_rest = np.nanmean(x_rest[:, valid], axis=0)
        table = pd.DataFrame({
            'cluster': cluster,
            'protein': protein_names[valid],
            'n_in': n_in[valid],
            'n_rest': n_rest[valid],
            'mean_in': mean_in,
            'mean_rest': mean_rest,
            'mean_diff': mean_in - mean_rest,
            'rank_biserial': 2 * result.statistic / (n_in[valid] * n_rest[valid]) - 1,
            'pval': result.pvalue,
        })
        de_tables.append(table)

    ipcen_de_all = pd.concat(de_tables, ignore_index=True)
    ipcen_de_all['padj'] = np.nan
    valid_p = np.isfinite(ipcen_de_all['pval'])
    ipcen_de_all.loc[valid_p, 'padj'] = false_discovery_control(
        ipcen_de_all.loc[valid_p, 'pval'].to_numpy(), method='bh'
    )
    ipcen_de_all['abs_effect'] = ipcen_de_all['rank_biserial'].abs()
    ipcen_de_all = ipcen_de_all.sort_values(
        ['cluster', 'padj', 'abs_effect'], ascending=[True, True, False]
    ).reset_index(drop=True)
    return ipcen_de_all


def pairwise_protein_trends(adata, cluster_order):
    """Test the adjacent pairs and endpoints for all proteins, then derive trends."""
    if len(cluster_order) != 3 or len(set(cluster_order)) != 3:
        raise ValueError("cluster_order 需要三个不同的簇（字符串）。")
    pair_labels = adata.obs['leiden'].astype(str)
    if not set(cluster_order).issubset(set(pair_labels)):
        raise ValueError("指定的簇不存在，请检查 Leiden 结果及 cluster_order。")
    ipcen_pair_adata = adata[pair_labels.isin(cluster_order)].copy()
    ipcen_pair_adata.obs['leiden'] = pd.Categorical(
        ipcen_pair_adata.obs['leiden'].astype(str), categories=cluster_order, ordered=True
    )
    if not ipcen_pair_adata.var_names.is_unique:
        raise ValueError("蛋白标识 var_names 必须唯一。")
    pair_X = ipcen_pair_adata.X
    pair_X = pair_X.toarray() if sparse.issparse(pair_X) else pair_X
    pair_X = np.array(pair_X, dtype=float, copy=True)
    if np.isinf(pair_X).any():
        raise ValueError("X 含无穷值，请先检查表达矩阵。")
    pair_groups = ipcen_pair_adata.obs['leiden'].astype(str).to_numpy()
    pair_proteins = ipcen_pair_adata.var_names.to_numpy()
    a, b, c = cluster_order
    comparisons = [(a, b), (b, c), (a, c)]
    pair_tables = []
    for start, end in comparisons:
        x_start, x_end = pair_X[pair_groups == start], pair_X[pair_groups == end]
        n_start, n_end = np.isfinite(x_start).sum(axis=0), np.isfinite(x_end).sum(axis=0)
        valid = (n_start >= 2) & (n_end >= 2)
        if not valid.any():
            raise ValueError(f"{start}→{end} 无可检验蛋白：每侧至少需要 2 个非缺失值。")
        # end 放在第一个参数，保证 U 效应量正值代表沿 start→end 升高
        result = mannwhitneyu(
            x_end[:, valid], x_start[:, valid], axis=0,
            alternative='two-sided', method='asymptotic', nan_policy='omit'
        )
        mean_start = np.nanmean(x_start[:, valid], axis=0)
        mean_end = np.nanmean(x_end[:, valid], axis=0)
        pair_tables.append(pd.DataFrame({
            'comparison': f'{start}_to_{end}', 'protein': pair_proteins[valid],
            'n_start': n_start[valid], 'n_end': n_end[valid],
            'mean_start': mean_start, 'mean_end': mean_end,
            'mean_diff': mean_end - mean_start,
            'rank_biserial': 2 * result.statistic / (n_start[valid] * n_end[valid]) - 1,
            'pval': result.pvalue,
        }))
    ipcen_pairwise_all = pd.concat(pair_tables, ignore_index=True)
    ipcen_pairwise_all['padj'] = np.nan
    finite_p = np.isfinite(ipcen_pairwise_all['pval'])
    if finite_p.any():
        ipcen_pairwise_all.loc[finite_p, 'padj'] = false_discovery_control(
            ipcen_pairwise_all.loc[finite_p, 'pval'].to_numpy(), method='bh'
        )
    ipcen_pairwise_all['abs_effect'] = ipcen_pairwise_all['rank_biserial'].abs()
    ipcen_pairwise_all = ipcen_pairwise_all.sort_values(
        ['comparison', 'padj', 'abs_effect'], ascending=[True, True, False]
    ).reset_index(drop=True)

    # 每个蛋白一行，合并各簇均值和各比较的统计量，方便检查两个相邻步骤
    ipcen_cluster_means = pd.DataFrame(index=pd.Index(pair_proteins, name='protein'))
    for cluster in cluster_order:
        values = pair_X[pair_groups == cluster]
        count = np.isfinite(values).sum(axis=0)
        ipcen_cluster_means[f'mean_{cluster}'] = np.divide(
            np.nansum(values, axis=0), count,
            out=np.full(len(pair_proteins), np.nan), where=count > 0
        )
    ipcen_trend_all = ipcen_cluster_means.copy()
    for start, end in comparisons:
        comparison = f'{start}_to_{end}'
        stats = ipcen_pairwise_all.loc[
            ipcen_pairwise_all['comparison'] == comparison,
            ['protein', 'mean_diff', 'rank_biserial', 'pval', 'padj']
        ].set_index('protein').add_suffix(f'_{comparison}')
        ipcen_trend_all = ipcen_trend_all.join(stats)
    step_names = [f'{a}_to_{b}', f'{b}_to_{c}']
    delta_cols = [f'mean_diff_{step}' for step in step_names]
    effect_cols = [f'rank_biserial_{step}' for step in step_names]
    padj_cols = [f'padj_{step}' for step in step_names]
    increasing = ipcen_trend_all[delta_cols].gt(0).all(axis=1)
    decreasing = ipcen_trend_all[delta_cols].lt(0).all(axis=1)
    ipcen_trend_all['trend'] = np.select(
        [increasing, decreasing], ['increasing', 'decreasing'], default='non_monotonic_or_untested'
    )
    ipcen_trend_all['max_step_padj'] = ipcen_trend_all[padj_cols].max(axis=1, skipna=False)
    ipcen_trend_all['min_step_padj'] = ipcen_trend_all[padj_cols].min(axis=1, skipna=False)
    ipcen_trend_all['min_abs_step_effect'] = ipcen_trend_all[effect_cols].abs().min(axis=1, skipna=False)
    ipcen_trend_all = ipcen_trend_all.reset_index()
    return ipcen_pairwise_all, ipcen_trend_all, effect_cols


def filter_trend_candidates(
    trends, effect_cols, *, padj_max=0.05, require_both_steps=True,
    min_step_effect=0.0, direction="both",
):
    """Apply the original ordered trend criteria to the full protein table."""
    if not 0 <= padj_max <= 1 or not 0 <= min_step_effect <= 1:
        raise ValueError("padj_max 和 min_step_effect 必须在 0–1 之间。")
    if direction not in {'increasing', 'decreasing', 'both'}:
        raise ValueError("direction 请选择 increasing/decreasing/both。")
    trend_candidates = trends.copy()
    # 要求均值和秩效应在两步中的方向一致；NaN 不会通过筛选
    up = (trend_candidates['trend'] == 'increasing') & trend_candidates[effect_cols].gt(0).all(axis=1)
    down = (trend_candidates['trend'] == 'decreasing') & trend_candidates[effect_cols].lt(0).all(axis=1)
    trend_candidates = trend_candidates[up | down]
    criterion = 'max_step_padj' if require_both_steps else 'min_step_padj'
    trend_candidates = trend_candidates[
        (trend_candidates[criterion] <= padj_max)
        & (trend_candidates['min_abs_step_effect'] >= min_step_effect)
    ]
    if direction != 'both':
        trend_candidates = trend_candidates[trend_candidates['trend'] == direction]
    return trend_candidates.sort_values(
        [criterion, 'min_abs_step_effect'], ascending=[True, False]
    ).reset_index(drop=True)


def plot_selected_trends(adata, candidates, proteins, cluster_order, *, output_dir=None):
    """Plot cluster means and standard errors, with optional individual SVGs."""
    proteins = list(proteins)
    selected = candidates.set_index("protein")
    missing = [name for name in proteins if name not in selected.index]
    if missing:
        raise ValueError(f"蛋白未通过当前趋势筛选：{', '.join(missing)}")
    plot_order = list(reversed(cluster_order))
    groups = adata.obs["leiden"].astype(str).to_numpy()
    expression = adata[:, proteins].X
    if sparse.issparse(expression):
        expression = expression.toarray()
    expression = np.asarray(expression, dtype=float)

    fig, axes = plt.subplots(1, len(proteins), figsize=(3.4 * len(proteins), 2.8),
                             squeeze=False, layout="constrained")
    positions = np.arange(len(plot_order))
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    for col, (ax, protein) in enumerate(zip(axes[0], proteins)):
        means, sems = [], []
        for cluster in plot_order:
            values = expression[groups == cluster, col]
            values = values[np.isfinite(values)]
            means.append(values.mean())
            sems.append(values.std(ddof=1) / np.sqrt(len(values)))
        # The displayed cluster order is the reverse of the tested order.
        direction = selected.at[protein, "trend"]
        color = "tab:red" if direction == "decreasing" else "tab:blue"
        _draw_trend_panel(ax, protein, positions, plot_order, means, sems, color)
        if output_dir is not None:
            panel, panel_ax = plt.subplots(figsize=(3.4, 2.8), layout="constrained")
            try:
                _draw_trend_panel(panel_ax, protein, positions, plot_order, means, sems, color)
                with plt.rc_context({"svg.fonttype": "none"}):
                    panel.savefig(output_dir / f"IPCEN_trend_{protein}.svg")
            finally:
                plt.close(panel)
    return fig


def _draw_trend_panel(ax, protein, positions, plot_order, means, sems, color):
    ax.grid(False, which="both", axis="both")
    ax.errorbar(positions, means, yerr=sems, marker="o", capsize=3, color=color)
    ax.set_xticks(positions, plot_order)
    ax.set_title(protein)
    ax.set_xlabel("Leiden cluster (assumed order)")
    ax.set_ylabel("Expression in X (mean ± SEM)")
