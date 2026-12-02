"""Energy gap against disorder strength, onsite and hopping."""

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from plotting.common import PLOTS_DIR, get_axes
from results import EnergyGapSweep


def plot_energy_gap(sweep: EnergyGapSweep, ax: Axes | None = None) -> Figure:
    """Plot mean energy gap against disorder strength, both in meV."""
    fig, ax = get_axes(ax, (7, 5))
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
