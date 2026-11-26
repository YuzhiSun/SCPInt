"""Plot style and colors for the batch embedding figures."""

import matplotlib as mpl
import matplotlib.pyplot as plt

TECH_COLOR = '#2E86AB'

PREP_COLOR = '#A23B72'

CATEGORICAL_COLORS = [
    '#4E79A7', '#F28E2B', '#E15759', '#76B7B2',
    '#59A14F', '#EDC948', '#B07AA1', '#FF9DA7',
    '#9C755F', '#BAB0AC'
]

def set_publication_style():
    """Apply the publication figure style."""
    plt.rcParams.update({
        'font.sans-serif': ['Arial', 'Helvetica'],
        'font.size': 9,
        'axes.linewidth': 0.8,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'grid.linewidth': 0.5,
        'grid.alpha': 0.3,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1
    })

def create_gradient_colors(base_color: str, n_colors: int, reverse: bool = False) -> list:
    """Build a gradient from the base color."""
    base_rgb = mpl.colors.to_rgb(base_color)

    colors = []
    for i in range(n_colors):
        if reverse:
            r = base_rgb[0] * (1 - i / (n_colors - 1))
            g = base_rgb[1] * (1 - i / (n_colors - 1))
            b = base_rgb[2] + 0.2 * (i / (n_colors - 1))
        else:
            r = base_rgb[0] + 0.3 * (i / (n_colors - 1))
            g = base_rgb[1] + 0.2 * (i / (n_colors - 1))
            b = base_rgb[2] * (1 - i / (n_colors - 1))

        # Clamp the RGB channels to the display range.
        r = max(0, min(1, r))
        g = max(0, min(1, g))
        b = max(0, min(1, b))

        colors.append(mpl.colors.to_hex((r, g, b)))

    return colors
