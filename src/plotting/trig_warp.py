"""Contour plot of one band over (q_x, q_y), with local extrema marked."""

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from plotting.common import PLOTS_DIR, get_axes
from results import TrigWarp


def find_local_extrema(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Find strict local minima and maxima of a 2D array against all 8 neighbours.
    Edge points are never reported.
    Returns:
        (minima, maxima): integer index arrays of shape (k, 2).
    """
    rows, cols = z.shape
    centre = z[1:-1, 1:-1]
    neighbours = [
        z[1 + di : rows - 1 + di, 1 + dj : cols - 1 + dj]
        for di in (-1, 0, 1)
        for dj in (-1, 0, 1)
        if (di, dj) != (0, 0)
    ]
    is_min = np.all([centre < nb for nb in neighbours], axis=0)
    is_max = np.all([centre > nb for nb in neighbours], axis=0)
    return np.argwhere(is_min) + 1, np.argwhere(is_max) + 1


def _trig_warp_levels() -> tuple[list[float], list[float]]:
    label_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    # sub levels 0.02, 0.04, 0.06, 0.08, 0.12, 0.14, ...
    sub_levels = [0.001]
    for i in range(0, 10):
        base = i / 10
        for k in range(1, 5):
            sub_levels.append(base + k * 0.02)
    return label_levels, sub_levels


def plot_trig_warp(tw: TrigWarp, ax: Axes | None = None) -> Figure:
    """Contour plot of one band over (q_x, q_y), with local extrema marked."""
    fig, ax = get_axes(ax, (8, 6))
    QX, QY = np.meshgrid(tw.qx, tw.qy, indexing="ij")
    Z = tw.energies[:, :, tw.band_index]
    label_levels, sub_levels = _trig_warp_levels()

    # minima as down triangles, maxima as up triangles
    minima, maxima = find_local_extrema(Z)
    for idx, marker in ((minima, "v"), (maxima, "^")):
        if len(idx):
            ax.plot(
                QX[idx[:, 0], idx[:, 1]],
                QY[idx[:, 0], idx[:, 1]],
                ls="none",
                marker=marker,
                color="black",
                markersize=5,
            )

    cf = ax.contourf(QX, QY, Z, levels=400, cmap="viridis")
    ax.contour(QX, QY, Z, levels=sub_levels, colors="black", linewidths=0.5)
    cs_l = ax.contour(QX, QY, Z, levels=label_levels, colors="black", linewidths=1)
    ax.clabel(cs_l, inline=True, fontsize=8, fmt="%.1f")
    fig.colorbar(cf, ax=ax, label=r"$\epsilon$")

    ax.set_xlabel(r"$q_x / q_c$")
    ax.set_ylabel(r"$q_y / q_c$")
    ax.set_title(f"Bx={tw.info.bx} T")
    ax.grid(False)
    return fig


def trig_warp_path(tw: TrigWarp, root: str = PLOTS_DIR) -> str:
    return f"{root}/{tw.info.file_label}/trig_warp/trig_warp_Bx{tw.info.bx}.png"
