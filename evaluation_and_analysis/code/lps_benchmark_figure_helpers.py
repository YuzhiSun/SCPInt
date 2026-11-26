"""Local state assignment and enrichment plotting for the LPS benchmark figures."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def relabel_frame(frame, threshold=0.70):
    result = frame.copy()
    table = pd.crosstab(result['leiden'].astype(str), result['celltype']).reindex(
        columns=['LPS', 'untreated'], fill_value=0)
    table.columns = ['LPS_count', 'untreated_count']
    denominator = table.sum(axis=1).where(lambda x: x > 0, np.nan)
    table['LPS_proportion'] = table.LPS_count / denominator
    table['untreated_proportion'] = table.untreated_count / denominator
    table['assigned_state'] = 'Undetermined'
    table.loc[table.LPS_proportion.ge(threshold), 'assigned_state'] = 'Inflammatory'
    table.loc[table.untreated_proportion.ge(threshold), 'assigned_state'] = 'Normal'
    table['threshold'] = threshold
    table['total_cells'] = result['leiden'].astype(str).value_counts().reindex(table.index)
    result['integrate_type'] = result['leiden'].astype(str).map(table.assigned_state)
    assert result['integrate_type'].notna().all()
    return result, table.reset_index().rename(columns={'leiden': 'cluster'})


def plot_gprofiler_unique_enrichment(
    significant, output_dir, background_label, top_n=20, *,
    svg_filename, figure_width=None, show_all_sizes=False, group_by_source=False,
):
    """Plot reviewed terms and export the figure as SVG."""
    import textwrap
    output_dir=Path(output_dir)
    if significant.empty:
        fig,ax=plt.subplots(figsize=(8 if figure_width is None else figure_width, 3));ax.axis('off')
        ax.text(.5,.55,'No significant LPS/inflammation-related terms selected',ha='center',fontsize=12)
        ax.text(.5,.32,background_label,ha='center',fontsize=10)
    else:
        shown=significant.sort_values('p_value').head(top_n).iloc[::-1].copy()
        fig,ax=plt.subplots(figsize=(11 if figure_width is None else figure_width, max(4, .42 * len(shown))))
        if group_by_source:
            source_names = shown['source'].replace({'GO:CC': 'CC'})
            source_order = list(dict.fromkeys(source_names))
            x_positions = source_names.map({source: i for i, source in enumerate(source_order)})
            ax.set_xticks(range(len(source_order)), source_order)
            ax.set_xlim(-.45, len(source_order) - .55)
        else:
            x_positions = shown['negative_log10_of_adjusted_p_value']
        points=ax.scatter(x_positions,np.arange(len(shown)),
                          s=35+15*shown['intersection_size'],
                          c=shown['negative_log10_of_adjusted_p_value'],cmap='viridis')
        ax.set_yticks(range(len(shown)),[textwrap.fill(f'{row["name"]} [{row["source"]}]' +
                                        (' [indirect]' if row.get('relevance_rank', 0) >= 2 else ''),
                                        60 if figure_width is None else max(22, int(figure_width * 7)))
                                        for _, row in shown.iterrows()])
        ax.set_xlabel('Term category' if group_by_source else '−log10(g:SCS-adjusted P)')
        title = 'scProInt unique Inflammatory-higher proteins | g:Profiler'
        if figure_width is None:
            ax.set_title(f'{title}\n{background_label}', fontsize=11)
        else:
            wrap = max(20, int(figure_width * 12))
            fig.suptitle(textwrap.fill(title, wrap) + '\n' +
                         textwrap.fill(background_label, wrap), fontsize=11)
        sizes = sorted(shown['intersection_size'].astype(int).unique())
        legend_sizes = sizes if show_all_sizes else sorted({sizes[0], sizes[-1]})
        handles = [
            ax.scatter([], [], s=35 + 15 * count, c='gray',
                       label=f"{count} {'gene' if count == 1 else 'genes'}")
            for count in legend_sizes
        ]
        if show_all_sizes and figure_width is not None:
            fig.legend(handles=handles, title='Intersection size', loc='lower center',
                       bbox_to_anchor=(.5, .015), ncol=min(4, len(handles)),
                       columnspacing=1.1, handletextpad=.45, frameon=False)
        else:
            ax.legend(handles=handles, title='Intersection size', loc='upper center',
                      bbox_to_anchor=(.5, -.20 if figure_width is None else -.30),
                      ncol=min(4, len(handles)) if show_all_sizes else 2, frameon=False)
        fig.colorbar(points,ax=ax,fraction=.035,pad=.03,label='−log10(adjusted P)')
        ax.grid(axis='x',alpha=.15)
    if figure_width is None or significant.empty:
        fig.tight_layout()
    else:
        fig.subplots_adjust(left=.49, right=.89, top=.77, bottom=.29)
    fig.savefig(output_dir / svg_filename, dpi=300, bbox_inches='tight')
    plt.show();plt.close(fig)
    return fig
