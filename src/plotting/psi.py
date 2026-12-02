"""Wavefunction amplitude on each sublattice, per cell."""

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from plotting.common import PLOTS_DIR, get_axes
from results import RunInfo


def plot_psi(psi: np.ndarray, info: RunInfo, ax: Axes | None = None) -> Figure:
    """
    Plot a wavefunction as a bar graph, with the A and B sites of each cell
    next to each other. Only the real part is shown.
    """
    fig, ax = get_axes(ax, (10, 4))
    m = np.arange(1, info.n + 1)  # cell index
    values_a = np.real(psi[0::2])
    values_b = np.real(psi[1::2])
    width = 0.35

    ax.bar(m - width / 2, values_a, width=width, color="gray", edgecolor="black")
    ax.bar(m + width / 2, values_b, width=width, color="white", edgecolor="black")

    ax.set_xlim(0.5, len(m) + 0.5)
    ax.set_xlabel(r"cell index $m$", fontsize=14)
    ax.set_ylim(-0.8, 0.8)
    ax.set_yticks([-1, 0, 1])
    ax.set_xticks(m)
    ax.set_xticklabels(m)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1)
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend([r"a sites", r"b sites"])
    ax.set_title(
        f"Edge State Wavefunction\nMagnetic Field: Bx={info.bx} T, By={info.by} T"
    )
    return fig


def psi_path(info: RunInfo, i: int, root: str = PLOTS_DIR) -> str:
    return f"{root}/psi_edge/edge_state_Bx{info.bx}_N{info.n}_{i}.png"
