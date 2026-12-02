"""Probability density |psi|^2 against atomic site, for one or several states."""

import numpy as np
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from plotting.common import PLOTS_DIR, get_axes
from results import RunInfo, States


def plot_prob_dist(psi: np.ndarray, info: RunInfo, ax: Axes | None = None) -> Figure:
    """Plot |psi|^2 against atomic site j = 1 .. 2n."""
    fig, ax = get_axes(ax, (8, 6))
    j_max = 2 * info.n + 1
    j = np.arange(1, j_max)
    ax.bar(j, np.abs(psi) ** 2, width=0.8, color="blue", alpha=0.7, label=r"$|\psi|^2$")
    ax.set_xlabel("j")
    ax.set_ylabel(r"$|\psi|^2$")
    ax.set_title(
        f"Edge State Probability Density\nMagnetic Field: Bx={info.bx} T, By={info.by} T"
    )
    ax.set_xticks(np.arange(0, j_max, 20))
    ax.legend()
    return fig


def prob_dist_path(info: RunInfo, i: int, root: str = PLOTS_DIR) -> str:
    return f"{root}/edge_state_Bx{info.bx}_N{info.n}_{i}.png"


def plot_multi_prob_dist(states: States, ax: Axes | None = None) -> Figure:
    """Plot |psi|^2 of several states stacked on top of each other."""
    fig, ax = get_axes(ax, (8, 6))
    info = states.info
    j_max = 2 * info.n + 1
    j = np.arange(1, j_max)  # atomic sites
    bottom = np.zeros(j_max - 1)
    cmap = colormaps["Set1"]
    for i, psi in enumerate(states.vecs):
        psi_sq = np.abs(psi) ** 2
        e = states.energies[i] / info.gamma_1
        ax.bar(
            j,
            psi_sq,
            width=0.8,
            bottom=bottom,
            color=cmap(i % cmap.N),
            alpha=0.7,
            label=rf"$\epsilon / \gamma_1$ = {e:.2e}",
        )
        bottom += psi_sq
    ax.set_xlabel("j")
    ax.set_ylabel(r"$|\psi|^2$")
    ax.set_title(f"Probability Densities\nMagnetic Field: Bx={info.bx:.2f} T")
    ax.set_xticks(np.arange(0, j_max, 20))
    ax.legend()
    return fig


def multi_prob_dist_path(states: States, root: str = PLOTS_DIR) -> str:
    info = states.info
    return f"{root}/{info.file_label}/prob_dist/prob_dist_Bx{info.bx:.2f}.png"
