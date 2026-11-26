"""Local analysis methods for the LPS 70% threshold figures."""

from itertools import combinations
from pathlib import Path
import hashlib

from anndata.utils import make_index_unique
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.metrics import adjusted_rand_score

INPUT_SHA256 = {'analysis_lps/lps.h5ad': '9938e2b9178f3194d276550ccbf2fe2d5b452d3bb5c2f48f91e4587dc19e66ff',
 'analysis_lps/LPS_threshold70_Specht_tsne_values.csv': '67050fe2148c8bcca78e943938f3fc7b47733905b82ca0d08f5e0cb8d8bdeb79',
 'Huffman/huffman4.h5ad': '0e0493c46d6f369740318aca6553f31836a5fb9b5422d9cec82967f5c7c99152',
 'Huffman/idmapping_huffman.tsv': '3ce3c799e41f6e92422e878e184d922c69e862a68d76e6678d7be1b35fe19e31',
 'Specht/specht_zscore.h5ad': 'aef74df2f21ad00beb20065dd1294ffbeb1dc2b62e8535dd12474b21195fa59f',
 'Specht/idmapping_specht.tsv': '27a205d538e6499dd6d2f0ea69d5a60929043c852783d9782a8aaf2d9acbcbef',
 'lps_ann.h5ad': '053ea80fd876fdb56d9206d2ac0c03ac873f2d7b65ae98f4df9e3cb08aabf045'}

HUFFMAN_RECOVERED_SYMBOLS = {'O88569': ('Hnrnpa2b1', 'Hnrpa2b1'),
 'P10126': ('Eef1a1', 'Eef1a'),
 'P16045': ('Lgals1', 'Gbp'),
 'P17742': ('Ppia',),
 'P20152': ('Vim',),
 'P29341': ('Pabpc1',),
 'P49312': ('Hnrnpa1',),
 'P60710': ('Actb',),
 'P61979': ('Hnrnpk',),
 'P99024': ('Tubb5',),
 'Q3THE2': ('Myl12b',),
 'Q9CZU6': ('Cs',),
 'Q9DBJ1': ('Pgam1',)}


class LPSIndependentValidation:
    """Prepare the analyses and plots used by the 70% threshold notebook."""

    STATE_ASSIGNMENT_THRESHOLD = 0.70

    def __init__(self, data_dir):
        self.data_dir = Path(data_dir).resolve()
        for relative_path, expected in INPUT_SHA256.items():
            path = self.data_dir / relative_path
            checksum = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    checksum.update(chunk)
            if checksum.hexdigest() != expected:
                raise ValueError(f'Input checksum mismatch: {relative_path}')
        self.SEEDS = [0, 1, 2, 3, 4, 5, 42, 123, 2024, 2025]
        self.PRIMARY_SEED = 0
        self.STATE_ORDER = ['Normal', 'Inflammatory', 'Undetermined']


    def load_integration_data(self):
        """Load the saved SCPInt embedding."""
        self.lps = sc.read_h5ad((self.data_dir / 'analysis_lps/lps.h5ad'))

    def exclude_monocytes(self):
        """Exclude monocytes from the analysis."""
        self.lps = self.lps[self.lps.obs['celltype'] != 'Monocyte'].copy()

    def validate_celltype_labels(self):
        """Validate source labels and cell IDs."""
        self.LABELS = {'LPS': 'LPS', 'untreated': 'untreated', 'Macrophage': 'Macrophage'}
        if self.lps.n_obs == 0 or not self.lps.obs_names.is_unique:
            raise ValueError('Expected nonempty data with unique cell IDs.')
        if self.lps.obs['celltype'].isna().any():
            raise ValueError('The celltype column contains missing values.')
        self.observed_labels = set(self.lps.obs['celltype'].unique())
        if self.observed_labels != set(self.LABELS.values()):
            raise ValueError(f'Unexpected celltype labels: {self.observed_labels!r}.')

    def assign_cluster_states(self, obs, cluster_key, seed):
        """Assign states using the labeled reference proportions in each cluster."""
        clusters = obs[cluster_key]
        if clusters.isna().any() or len(clusters) == 0:
            raise ValueError(f'{cluster_key} is empty or has missing labels.')
        frame = pd.DataFrame({'cluster': clusters.astype(str), 'is_lps': obs['celltype'].eq(self.LABELS['LPS']).astype(int), 'is_untreated': obs['celltype'].eq(self.LABELS['untreated']).astype(int)}, index=obs.index)
        table = frame.groupby('cluster', observed=True, sort=True).agg(total_cells=('cluster', 'size'), LPS_count=('is_lps', 'sum'), untreated_count=('is_untreated', 'sum'))
        denominator = table['LPS_count'] + table['untreated_count']
        valid_denominator = denominator.where(denominator > 0, np.nan)
        table['LPS_proportion'] = table['LPS_count'] / valid_denominator
        table['untreated_proportion'] = table['untreated_count'] / valid_denominator
        table['assigned_state'] = 'Undetermined'
        table.loc[table['LPS_proportion'].ge(self.STATE_ASSIGNMENT_THRESHOLD), 'assigned_state'] = 'Inflammatory'
        table.loc[table['untreated_proportion'].ge(self.STATE_ASSIGNMENT_THRESHOLD), 'assigned_state'] = 'Normal'
        states = clusters.astype(str).map(table['assigned_state'])
        if states.isna().any() or not states.isin(self.STATE_ORDER).all():
            raise ValueError(f'Seed {seed} contains undefined states.')
        if table['total_cells'].sum() != len(obs) or (table['total_cells'] <= 0).any():
            raise ValueError('Cluster counts are inconsistent or include an empty cluster.')
        table = table.reset_index()
        table.insert(0, 'seed', seed)
        return (table, pd.Series(pd.Categorical(states, categories=self.STATE_ORDER), index=obs.index))

    def run_leiden_assignments(self):
        """Run Leiden on the fixed neighbor graph and use seed 0 as the primary result."""
        self.composition_tables = []
        for self.seed in self.SEEDS:
            self.cluster_key = f'leiden_seed_{self.seed}'
            self.state_key = f'integrate_type_seed_{self.seed}'
            sc.tl.leiden(self.lps, resolution=0.2, random_state=self.seed, key_added=self.cluster_key)
            (self.composition, self.states) = self.assign_cluster_states(self.lps.obs, self.cluster_key, self.seed)
            self.lps.obs[self.state_key] = self.states
            self.composition_tables.append(self.composition)
        self.cluster_composition_all_seeds = pd.concat(self.composition_tables, ignore_index=True)
        self.lps.obs['leiden'] = self.lps.obs[f'leiden_seed_{self.PRIMARY_SEED}'].copy()
        self.lps.uns['leiden'] = self.lps.uns[f'leiden_seed_{self.PRIMARY_SEED}'].copy()
        self.lps.obs['integrate_type'] = self.lps.obs[f'integrate_type_seed_{self.PRIMARY_SEED}'].copy()
        self.lps.uns.pop('integrate_type_colors', None)
        self.lps.uns.pop('leiden_colors', None)

    def evaluate_reproducibility(self):
        """Compute cluster ARI and state agreement for the stability figure."""
        self.leiden_pairwise_ari = pd.DataFrame([{'seed_a': a, 'seed_b': b, 'cluster_ARI': adjusted_rand_score(self.lps.obs[f'leiden_seed_{a}'], self.lps.obs[f'leiden_seed_{b}'])} for (a, b) in combinations(self.SEEDS, 2)])
        self.reference_states = self.lps.obs[f'integrate_type_seed_{self.PRIMARY_SEED}'].astype(str)
        self.state_rows = []
        for self.seed in self.SEEDS:
            self.states = self.lps.obs[f'integrate_type_seed_{self.seed}'].astype(str)
            self.undetermined_count = int(self.states.eq('Undetermined').sum())
            self.state_rows.append({'seed': self.seed, 'reference_seed': self.PRIMARY_SEED, 'total_cells': self.lps.n_obs, 'n_clusters': self.lps.obs[f'leiden_seed_{self.seed}'].nunique(), 'state_agreement_vs_seed_0': float(self.states.eq(self.reference_states).mean()), 'state_ARI_vs_seed_0': adjusted_rand_score(self.reference_states, self.states), 'Undetermined_count': self.undetermined_count, 'Undetermined_proportion': self.undetermined_count / self.lps.n_obs})
        self.state_assignment_reproducibility = pd.DataFrame(self.state_rows)

    def plot_reproducibility(self, *, panel_labels=True):
        """Plot sensitivity to the Leiden random seed on a fixed graph."""
        def panel_title(letter, title):
            return f'{letter}  {title}' if panel_labels else title

        seeds = self.SEEDS
        labels = [f'{seed}*' if seed == self.PRIMARY_SEED else str(seed) for seed in seeds]
        cluster_ari = pd.DataFrame(np.eye(len(seeds)), index=seeds, columns=seeds)
        for row in self.leiden_pairwise_ari.itertuples(index=False):
            cluster_ari.loc[row.seed_a, row.seed_b] = row.cluster_ARI
            cluster_ari.loc[row.seed_b, row.seed_a] = row.cluster_ARI
        states = pd.DataFrame({
            seed: self.lps.obs[f'integrate_type_seed_{seed}'].astype(str)
            for seed in seeds
        })
        self.state_pairwise_agreement = pd.DataFrame([
            [states[a].eq(states[b]).mean() for b in seeds] for a in seeds
        ], index=seeds, columns=seeds)
        self.state_counts_all_seeds = pd.DataFrame({
            seed: states[seed].value_counts().reindex(self.STATE_ORDER, fill_value=0)
            for seed in seeds
        }).T
        self.state_counts_all_seeds.index.name = 'seed'
        fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
        for ax, matrix, title, colorbar_label, vmin in [
            (axes[0, 0], cluster_ari, panel_title('A', 'Cluster agreement across seeds'), 'Adjusted Rand index', -1),
            (axes[0, 1], self.state_pairwise_agreement, panel_title('B', 'State agreement across seeds'), 'Same named state (fraction)', 0),
        ]:
            im = ax.imshow(matrix.to_numpy(), cmap='viridis', vmin=vmin, vmax=1)
            ax.set(xticks=np.arange(len(seeds)), yticks=np.arange(len(seeds)),
                   xticklabels=labels, yticklabels=labels, xlabel='Seed', ylabel='Seed', title=title)
            ax.tick_params(axis='x', labelrotation=45)
            for i in range(len(seeds)):
                for j in range(len(seeds)):
                    value = matrix.iloc[i, j]
                    color = 'white' if im.norm(value) < 0.55 else 'black'
                    ax.text(j, i, f'{value:.2f}', ha='center', va='center', fontsize=7, color=color)
            fig.colorbar(im, ax=ax, shrink=0.8, label=colorbar_label)

        summary = self.state_assignment_reproducibility.set_index('seed').loc[seeds]
        y = np.arange(len(seeds))
        ax = axes[1, 0]
        agreement = summary['state_agreement_vs_seed_0'].to_numpy()
        state_ari = summary['state_ARI_vs_seed_0'].to_numpy()
        ax.barh(y - 0.18, agreement, height=0.34, color='#2878B5', label='Same named state')
        ax.barh(y + 0.18, state_ari, height=0.34, color='#E69535', label='State ARI')
        worst = summary.drop(index=self.PRIMARY_SEED)['state_agreement_vs_seed_0'].idxmin()
        for i, value in enumerate(agreement):
            suffix = '  lowest' if seeds[i] == worst else ''
            ax.text(value + 0.01, y[i] - 0.18, f'{value:.1%}{suffix}', va='center', fontsize=8)
        ax.set(yticks=y, yticklabels=labels, xlim=(min(0, state_ari.min()), 1.28),
               xticks=[0, 0.25, 0.5, 0.75, 1], xlabel='Agreement / ARI', ylabel='Seed',
               title=panel_title('C', f'State reproducibility vs seed {self.PRIMARY_SEED}'))
        ax.invert_yaxis()
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8)

        ax = axes[1, 1]
        proportions = self.state_counts_all_seeds.div(self.lps.n_obs)
        left = np.zeros(len(seeds))
        for state, color in zip(self.STATE_ORDER, ['#2878B5', '#D55E00', '#999999']):
            values = proportions[state].to_numpy()
            ax.barh(y, values, left=left, color=color, label=state, height=0.7)
            for i, value in enumerate(values):
                if value >= 0.035:
                    ax.text(left[i] + value / 2, i, f'{value:.1%}', ha='center', va='center',
                            fontsize=8, color='white')
            left += values
        ax.set(yticks=y, yticklabels=labels, xlim=(0, 1),
               xticks=[0, 0.25, 0.5, 0.75, 1], xticklabels=['0%', '25%', '50%', '75%', '100%'],
               xlabel='Fraction of all cells', ylabel='Seed', title=panel_title('D', 'State composition by seed'))
        ax.invert_yaxis()
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8)
        fig.suptitle(f'Random-seed reproducibility on a fixed neighbor graph (n = {self.lps.n_obs:,} cells)\n'
                     f'* Primary seed {self.PRIMARY_SEED}; diagonal and reference self-comparison = 1 by definition',
                     fontsize=13)
        return fig

    def load_validation_sources(self):
        """Validate the primary states and load local validation inputs."""
        self.required_state_columns = ['leiden', 'integrate_type'] + [f'{prefix}_seed_{seed}' for seed in [0, 1, 2, 3, 4, 5, 42, 123, 2024, 2025] for prefix in ['leiden', 'integrate_type']]
        self.missing_columns = set(self.required_state_columns) - set(self.lps.obs.columns)
        if self.missing_columns:
            raise RuntimeError(f'Missing clustering results: {sorted(self.missing_columns)}.')
        if not self.lps.obs_names.is_unique or self.lps.obs[self.required_state_columns].isna().any().any():
            raise ValueError('Integrated cell IDs are duplicated or cluster/state labels are missing.')
        assert self.lps.obs['leiden'].astype(str).equals(self.lps.obs['leiden_seed_0'].astype(str))
        assert self.lps.obs['integrate_type'].astype(str).equals(self.lps.obs['integrate_type_seed_0'].astype(str))
        assert self.lps.obs['integrate_type'].isin(['Normal', 'Inflammatory', 'Undetermined']).all()
        self.huffman_source = sc.read_h5ad((self.data_dir / 'Huffman/huffman4.h5ad'))
        self.specht_full = sc.read_h5ad((self.data_dir / 'Specht/specht_zscore.h5ad'))
        self.embedding_input = sc.read_h5ad((self.data_dir / 'lps_ann.h5ad'), backed='r')
        if list(self.lps.var_names) != list(self.embedding_input.var_names):
            raise ValueError('The LPS features or their order differ from the embedding input.')
        for (self.label, self.obj) in [('Huffman', self.huffman_source), ('Specht', self.specht_full)]:
            if not self.obj.var_names.is_unique:
                raise ValueError(f'{self.label} source protein IDs are duplicated.')

    def identify_specht_specific_proteins(self):
        """Reconstruct feature mappings and verify the held-out proteins."""
        self.huffman_idmap = pd.read_csv((self.data_dir / 'Huffman/idmapping_huffman.tsv'), sep='\t')
        self.specht_idmap = pd.read_csv((self.data_dir / 'Specht/idmapping_specht.tsv'), sep='\t')
        self.huffman_annotation = self.reconstruct_feature_annotations(self.huffman_source, self.huffman_idmap, 'huffman')
        self.specht_annotation = self.reconstruct_feature_annotations(self.specht_full, self.specht_idmap, 'specht')
        self.reconstructed_overlap = set(self.huffman_annotation['integration_feature_name']) & set(self.specht_annotation['integration_feature_name'])
        self.embedding_proteins = self.embedding_input.var_names.astype(str).tolist()
        assert self.reconstructed_overlap == set(self.embedding_proteins), 'The reconstructed feature overlap differs from the embedding input.'
        assert len(self.embedding_proteins) == self.lps.n_vars
        self.unmapped_huffman = set(self.huffman_annotation.loc[self.huffman_annotation['mapping_status'] == 'unmapped', 'UniProt_ID'])
        self.recovered_ids = set(HUFFMAN_RECOVERED_SYMBOLS)
        if not self.unmapped_huffman.issubset(self.recovered_ids):
            raise ValueError(f'Huffman proteins with missing mappings: {self.unmapped_huffman - self.recovered_ids}.')
        self.huffman_measured_symbols = set().union(*[set(x) for x in self.huffman_annotation['all_mapping_symbols']])
        self.huffman_measured_symbols |= {gene.upper() for genes in HUFFMAN_RECOVERED_SYMBOLS.values() for gene in genes}
        self.huffman_measured_symbols -= {'NONE', 'NAN', ''}
        self.specht_annotation['is_specht_specific'] = self.specht_annotation['mapping_status'].eq('unique') & ~self.specht_annotation['Gene_symbol'].isin(self.huffman_measured_symbols)
        self.embedding_rows = self.specht_annotation['integration_feature_name'].isin(self.embedding_proteins)
        self.embedding_source_symbols = set(self.specht_annotation.loc[self.embedding_rows, 'Gene_symbol'])
        self.specht_annotation.loc[self.specht_annotation['Gene_symbol'].isin(self.embedding_source_symbols), 'is_specht_specific'] = False
        self.specific_annotation = self.specht_annotation.loc[self.specht_annotation['is_specht_specific']].copy()
        self.specht_specific_ids = self.specific_annotation['UniProt_ID'].tolist()
        self.specht_specific_proteins = sorted(set(self.specific_annotation['Gene_symbol']))
        assert len(set(self.specht_specific_proteins) & set(self.embedding_proteins)) == 0
        assert not set(self.specific_annotation['integration_feature_name']) & set(self.embedding_proteins)
        assert not set(self.specht_specific_ids) & set(self.specht_annotation.loc[self.embedding_rows, 'UniProt_ID'])
        assert not set(self.specht_specific_proteins) & self.huffman_measured_symbols
        if not self.specht_specific_ids:
            raise ValueError('No verified held-out proteins were found.')
        self.specific_annotation = self.specific_annotation.join(self.specht_full.var.add_prefix('source_'), on='UniProt_ID')
        self.specific_annotation['all_mapping_symbols'] = self.specific_annotation['all_mapping_symbols'].map(lambda x: ';'.join(x))

    def reconstruct_feature_annotations(self, obj, mapping, dataset):
        original_ids = pd.DataFrame({'original_id': obj.var_names.astype(str)})
        joined = original_ids.merge(mapping, left_on='original_id', right_on='From', how='left', sort=False)
        joined = joined.drop_duplicates(subset='original_id', keep='first').set_index('original_id').loc[original_ids['original_id']]
        symbols = joined['To'].copy()
        if dataset == 'specht':
            symbols = symbols.fillna('None')
        symbols = symbols.str.upper()
        integration_names = make_index_unique(pd.Index(symbols.astype(str)))
        target_sets = mapping.groupby('From')['To'].agg(lambda x: sorted(set(x.dropna().astype(str).str.upper())))
        table = pd.DataFrame({'UniProt_ID': original_ids['original_id'].to_numpy(), 'Gene_symbol': symbols.to_numpy(), 'integration_feature_name': integration_names.to_numpy()})
        table['all_mapping_symbols'] = table['UniProt_ID'].map(target_sets).map(lambda x: x if isinstance(x, list) else [])
        table['mapping_status'] = table['all_mapping_symbols'].map(lambda x: 'unmapped' if len(x) == 0 or x == ['NONE'] else 'ambiguous' if len(x) > 1 else 'unique')
        table.loc[table['Gene_symbol'].isna() | table['Gene_symbol'].isin(['NONE', 'NAN', '']), 'mapping_status'] = 'unmapped'
        return table

    def dense_values(self, value):
        return value.toarray() if sparse.issparse(value) else np.asarray(value)

    def bh_adjust(self, pvalues):
        values = np.asarray(pvalues, dtype=float)
        adjusted = np.full(values.shape, np.nan)
        keep = np.flatnonzero(np.isfinite(values))
        if not len(keep):
            return adjusted
        order = keep[np.argsort(values[keep], kind='stable')]
        m = len(order)
        ranked = values[order] * m / np.arange(1, m + 1)
        adjusted[order] = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
        return adjusted
