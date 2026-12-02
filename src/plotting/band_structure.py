"""Band structure plot: energy against q_x for each band pair."""

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from plotting.common import PLOTS_DIR, get_axes
from results import BandStructure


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
    fig, ax = get_axes(ax, (7, 5))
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
