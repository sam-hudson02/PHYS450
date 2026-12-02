"""Eigenvalues against disorder strength, as a scatter."""

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from plotting.common import PLOTS_DIR, get_axes
from results import EvalsComparison


def plot_evals_comparison(cmp: EvalsComparison, ax: Axes | None = None) -> Figure:
    """Scatter every eigenvalue (in units of gamma_1) at its disorder strength."""
    fig, ax = get_axes(ax, (8, 6))
    for ds, evals in zip(cmp.disorder_strengths, cmp.evals):
        evals = np.asarray(evals)
        ax.scatter([ds] * len(evals), evals / cmp.info.gamma_1, color="red", s=1, alpha=0.5)
    ax.set_xlabel("Disorder Strength (meV)")
    ax.set_ylabel("Eigenvalues (eV)")
    ax.set_title(
        f"Eigenvalues vs Disorder Strength\nMagnetic Field: Bx={cmp.info.bx} T, By={cmp.info.by} T"
    )
    ax.grid(False)
    return fig


def evals_comparison_path(cmp: EvalsComparison, root: str = PLOTS_DIR) -> str:
    return f"{root}/evals_comparison/evals_Bx{cmp.info.bx}_N{cmp.info.n}.png"
