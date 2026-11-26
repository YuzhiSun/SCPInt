import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
from plottable import Table, ColumnDefinition
from plottable.cmap import normed_cmap
from plottable.plots import bar


def plot_results_table(df: pd.DataFrame,
                       min_max_scale: bool = False,
                       fig_width_multiplier: float = 1.5,
                       show: bool = True,
                       save_dir: str | None = None) -> Table:
    """自定义版 plot_results_table，完全兼容你的自定义 DataFrame"""

    # 1. 统一格式：method 作为 index
    if "method" in df.columns:
        df = df.set_index("method")

    # 2. 可选：每列 min-max 归一化（与原包参数一致）
    if min_max_scale:
        df = (df - df.min()) / (df.max() - df.min())

    plot_df = df.astype(np.float64).copy()

    # 3. 按 overall 降序排序（原包默认行为）
    plot_df = plot_df.sort_values(by="overall", ascending=False)
    plot_df["Method"] = plot_df.index

    # 4. 定义每列的指标类型（严格匹配你的列名）
    metric_type = {
        "isolated_labels": "Bio conserv",
        "nmi": "Bio conserv",
        "ari": "Bio conserv",
        "silhouette_label": "Bio conserv",
        "clisi": "Bio conserv",
        "ilisi": "Batch corr",
        "kbet": "Batch corr",
        "graph_conn": "Batch corr",
        "bio_conserv": "Aggregate score",
        "batch_corr": "Aggregate score",
        "overall": "Aggregate score",
    }

    # 分离普通指标列（圆圈）和聚合分数列（柱状图）
    other_cols = [col for col in plot_df.columns
                  if col != "Method" and metric_type.get(col) in ["Bio conserv", "Batch corr"]]
    score_cols = [col for col in plot_df.columns
                  if col != "Method" and metric_type.get(col) == "Aggregate score"]

    # 颜色映射函数（与原包完全一致）
    cmap_fn = lambda col_data: normed_cmap(col_data, cmap=mpl.cm.PRGn, num_stds=2.5)

    # 构建列定义
    column_definitions = [
        ColumnDefinition("Method", width=1.5, textprops={"ha": "left", "weight": "bold"}),
    ]

    # 普通指标 → 圆圈样式
    column_definitions += [
        ColumnDefinition(
            col,
            title=col.replace(" ", "\n", 1),
            width=1,
            textprops={"ha": "center", "bbox": {"boxstyle": "circle", "pad": 0.25}},
            cmap=cmap_fn(plot_df[col]),
            group=metric_type.get(col, ""),
            formatter="{:.2f}",
        )
        for col in other_cols
    ]

    # 聚合分数 → 柱状图样式
    column_definitions += [
        ColumnDefinition(
            col,
            width=1,
            title=col.replace(" ", "\n", 1),
            plot_fn=bar,
            plot_kw={
                "cmap": mpl.cm.YlGnBu,
                "plot_bg_bar": False,
                "annotate": True,
                "height": 0.9,
                "formatter": "{:.2f}",
            },
            group=metric_type.get(col, ""),
            border="left" if i == 0 else None,
        )
        for i, col in enumerate(score_cols)
    ]

    # 绘图（与原包完全一致的样式）
    with mpl.rc_context({"svg.fonttype": "none"}):
        num_embeds = len(plot_df)
        fig, ax = plt.subplots(figsize=(len(plot_df.columns) * fig_width_multiplier, 3 + 0.3 * num_embeds))

        tab = Table(
            plot_df,
            cell_kw={"linewidth": 0, "edgecolor": "k"},
            column_definitions=column_definitions,
            ax=ax,
            row_dividers=True,
            footer_divider=True,
            textprops={"fontsize": 10, "ha": "center"},
            row_divider_kw={"linewidth": 1, "linestyle": (0, (1, 5))},
            col_label_divider_kw={"linewidth": 1, "linestyle": "-"},
            column_border_kw={"linewidth": 1, "linestyle": "-"},
            index_col="Method",
        ).autoset_fontcolors(colnames=plot_df.columns)

    if show:
        plt.show()


    if save_dir is not None:
        fig.savefig(save_dir, facecolor=ax.get_facecolor(), dpi=300)

    return tab



def plot_results_table2(df: pd.DataFrame,
                       min_max_scale: bool = False,
                       fig_width_multiplier: float = 1.5,
                       show: bool = True,
                       save_dir: str | None = None) -> Table:
    """自定义版 plot_results_table，完全兼容你的自定义 DataFrame"""

    # 1. 统一格式：method 作为 index
    if "method" in df.columns:
        df = df.set_index("method")

    # 2. 可选：每列 min-max 归一化（与原包参数一致）
    if min_max_scale:
        df = (df - df.min()) / (df.max() - df.min())

    plot_df = df.astype(np.float64).copy()

    # 3. 按 overall 降序排序（原包默认行为）
    plot_df = plot_df.sort_values(by="overall", ascending=False)
    plot_df["Method"] = plot_df.index

    # 4. 定义每列的指标类型（严格匹配你的列名）
    metric_type = {
        "isolated_labels": "Bio conserv",
        "nmi": "Bio conserv",
        "ari": "Bio conserv",
        "silhouette_label": "Bio conserv",
        "clisi": "Bio conserv",
        "ilisi": "Batch corr",
        "kbet": "Batch corr",
        "graph_conn": "Batch corr",
        "bio_conserv": "Aggregate score",
        "batch_corr": "Aggregate score",
        "overall": "Aggregate score",
    }

    # 分离普通指标列（圆圈）和聚合分数列（柱状图）
    other_cols = [col for col in plot_df.columns
                  if col != "Method" and metric_type.get(col) in ["Bio conserv", "Batch corr"]]
    score_cols = [col for col in plot_df.columns
                  if col != "Method" and metric_type.get(col) == "Aggregate score"]

    # 颜色映射函数
    # min_max_scale=True 时，数值已经按列缩放到 0-1。这里使用固定的
    # 0-1 颜色归一化范围，保证不同列、不同 DataFrame 中相同的缩放后
    # 数值对应同一个颜色。
    if min_max_scale:
        fixed_norm = mpl.colors.Normalize(vmin=0.0, vmax=1.0)
        cmap_fn = lambda col_data: mpl.cm.ScalarMappable(
            norm=fixed_norm,
            cmap=mpl.cm.PRGn,
        ).to_rgba
    else:
        cmap_fn = lambda col_data: normed_cmap(col_data, cmap=mpl.cm.PRGn, num_stds=2.5)

    # 构建列定义
    column_definitions = [
        ColumnDefinition("Method", width=1.5, textprops={"ha": "left", "weight": "bold"}),
    ]

    # 普通指标 → 圆圈样式
    column_definitions += [
        ColumnDefinition(
            col,
            title=col.replace(" ", "\n", 1),
            width=1,
            textprops={"ha": "center", "bbox": {"boxstyle": "circle", "pad": 0.25}},
            cmap=cmap_fn(plot_df[col]),
            group=metric_type.get(col, ""),
            formatter="{:.2f}",
        )
        for col in other_cols
    ]

    # 聚合分数 → 柱状图样式
    column_definitions += [
        ColumnDefinition(
            col,
            width=1,
            title=col.replace(" ", "\n", 1),
            plot_fn=bar,
            plot_kw={
                "cmap": mpl.cm.YlGnBu,
                "plot_bg_bar": False,
                "annotate": True,
                "height": 0.9,
                "formatter": "{:.2f}",
            },
            group=metric_type.get(col, ""),
            border="left" if i == 0 else None,
        )
        for i, col in enumerate(score_cols)
    ]

    # 绘图（与原包完全一致的样式）
    with mpl.rc_context({"svg.fonttype": "none"}):
        num_embeds = len(plot_df)
        fig, ax = plt.subplots(figsize=(len(plot_df.columns) * fig_width_multiplier, 3 + 0.3 * num_embeds))

        tab = Table(
            plot_df,
            cell_kw={"linewidth": 0, "edgecolor": "k"},
            column_definitions=column_definitions,
            ax=ax,
            row_dividers=True,
            footer_divider=True,
            textprops={"fontsize": 10, "ha": "center"},
            row_divider_kw={"linewidth": 1, "linestyle": (0, (1, 5))},
            col_label_divider_kw={"linewidth": 1, "linestyle": "-"},
            column_border_kw={"linewidth": 1, "linestyle": "-"},
            index_col="Method",
        ).autoset_fontcolors(colnames=plot_df.columns)

    if show:
        plt.show()


    if save_dir is not None:
        fig.savefig(save_dir, facecolor=ax.get_facecolor(), dpi=300)

    return tab
