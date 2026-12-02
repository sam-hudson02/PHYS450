"""Plots for Simulation results.

Each plot_* function draws a result onto a matplotlib Axes and returns the
Figure. Pass ``ax`` to draw into an existing figure (subplots, a GUI canvas);
leave it out to get a new standalone Figure. Nothing here saves or shows a
figure: call save_figure with the matching *_path function for that.

Figures are created with matplotlib.figure.Figure rather than pyplot, so no
GUI backend or global pyplot state is involved.
"""

import os

import numpy as np
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from results import (
    BandStructure,
    DensityOfStates,
    EnergyGapSweep,
    EvalsComparison,
    RunInfo,
    States,
    TrigWarp,
)

PLOTS_DIR = "./plots"


def _axes(ax: Axes | None, figsize: tuple[float, float]) -> tuple[Figure, Axes]:
    if ax is not None:
        return ax.figure, ax
    fig = Figure(figsize=figsize)
    return fig, fig.add_subplot()


def save_figure(fig: Figure, path: str, dpi: float | None = None) -> str:
    """Save a figure, creating parent directories as needed. Returns the path."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    print(f"Saving figure as {path}")
    if dpi is None:
        fig.savefig(path)
    else:
        fig.savefig(path, dpi=dpi)
    return path


# --- Band structure ------------------------------------------------------


def plot_band_structure(
    bands: BandStructure,
    hitrate: int = 10,
    band_index: list[int] | None = None,
    ax: Axes | None = None,
) -> Figure:
    """
    Plot every ``hitrate``-th band pair, counted outwards from zero energy.
    Args:
        bands: Result of Simulation.band_structure.
        hitrate: Plot one pair out of every ``hitrate`` pairs.
        band_index: Indices (in plotted-pair order) to highlight in blue.
            Defaults to [0, 1] with a Bernal fault, otherwise none.
        ax: Axes to draw on.
    """
    fig, ax = _axes(ax, (7, 5))
    if not band_index:
        # highlight the two pairs closest to zero energy if bernal fault is present
        band_index = [0, 1] if bands.info.bernal_fault else []

    energies = bands.energies
    to_plot = energies.shape[1] // (2 * hitrate)
    mid = energies.shape[1] // 2
    for n in range(to_plot):
        band = n * hitrate
        upper_band = mid + band
        lower_band = mid - band - 1
        if n in band_index:
            style = {"color": "blue", "lw": 1.1, "alpha": 1.0}
        else:
            style = {"color": "black", "lw": 1.0, "alpha": 1.0}
        ax.plot(bands.qx, energies[:, upper_band], **style)
        ax.plot(bands.qx, energies[:, lower_band], **style)

    ax.set_xlabel(r"$q_x / q_c$", fontsize=12)
    ax.set_ylabel(r"$\epsilon / \gamma_1$", fontsize=12)
    ax.set_title(f"$B_x = {bands.info.bx:.2f}$T", fontsize=13)
    ax.axhline(0, color="gray", lw=0.6, ls="--")  # zero-energy line
    ax.set_xlim(0, 1.5)
    ax.set_ylim(-2, 2)
    ax.grid(False)
    fig.tight_layout()
    return fig


def band_structure_path(bands: BandStructure, root: str = PLOTS_DIR) -> str:
    info = bands.info
    return (
        f"{root}/{info.file_label}/band_structure/"
        f"band_structure_Bx{info.bx:.2f}_{info.disorder_label}.png"
    )


# --- Energy gap vs disorder ----------------------------------------------


def plot_energy_gap(sweep: EnergyGapSweep, ax: Axes | None = None) -> Figure:
    """Plot mean energy gap against disorder strength, both in meV."""
    fig, ax = _axes(ax, (7, 5))
    to_mev = 1e3
    strengths = sweep.disorder_strengths * to_mev
    style = {"color": "black", "ecolor": "black", "elinewidth": 1, "capsize": 4}

    # onsite as triangles, hopping as circles
    ax.errorbar(
        strengths,
        sweep.onsite_mean * to_mev,
        yerr=sweep.onsite_err * to_mev,
        fmt="^",
        label="Onsite Disorder",
        **style,
    )
    ax.errorbar(
        strengths,
        sweep.hopping_mean * to_mev,
        yerr=sweep.hopping_err * to_mev,
        fmt="o",
        label="Hopping Disorder",
        **style,
    )
    ax.set_xlabel(r"$\delta$ (meV)", fontsize=12)
    ax.set_ylabel(r"$E_g$ (meV)", fontsize=12)
    ax.set_title(
        f"Energy Gap vs Disorder Strength\n$B_x = {sweep.info.bx}$T, N={sweep.info.n}",
        fontsize=13,
    )
    ax.grid(False)
    fig.tight_layout()
    return fig


def energy_gap_path(sweep: EnergyGapSweep, root: str = PLOTS_DIR) -> str:
    return f"{root}/{sweep.info.file_label}/eg_disorder/EG_RMG_{sweep.info.bx}.png"


# --- Wavefunctions -------------------------------------------------------


def plot_psi(psi: np.ndarray, info: RunInfo, ax: Axes | None = None) -> Figure:
    """
    Plot a wavefunction as a bar graph, with the A and B sites of each cell
    next to each other. Only the real part is shown.
    """
    fig, ax = _axes(ax, (10, 4))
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


def plot_prob_dist(psi: np.ndarray, info: RunInfo, ax: Axes | None = None) -> Figure:
    """Plot |psi|^2 against atomic site j = 1 .. 2n."""
    fig, ax = _axes(ax, (8, 6))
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
    fig, ax = _axes(ax, (8, 6))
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


# --- Density of states ---------------------------------------------------


def plot_dos(dos: DensityOfStates, ax: Axes | None = None) -> Figure:
    fig, ax = _axes(ax, (8, 6))
    ax.plot(dos.energies, dos.dos, color="blue", lw=1.5)
    ax.set_xlabel(r"$\epsilon / \gamma_1$")
    ax.set_ylabel(r"$\langle g(\epsilon) \rangle (1 / \gamma_1 a^2)$")
    ax.set_title(f"Density of States\nBx={dos.info.bx:.2f} T")
    ax.set_xlim(-dos.max_e, dos.max_e)
    ax.grid(False)
    return fig


def dos_path(dos: DensityOfStates, root: str = PLOTS_DIR) -> str:
    info = dos.info
    return f"{root}/{info.file_label}/dos/dos_Bx{info.bx:.2f}_{info.disorder_label}.png"


# --- Eigenvalues vs disorder ---------------------------------------------


def plot_evals_comparison(cmp: EvalsComparison, ax: Axes | None = None) -> Figure:
    """Scatter every eigenvalue (in units of gamma_1) at its disorder strength."""
    fig, ax = _axes(ax, (8, 6))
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


# --- Trigonal warping ----------------------------------------------------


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
    fig, ax = _axes(ax, (8, 6))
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
