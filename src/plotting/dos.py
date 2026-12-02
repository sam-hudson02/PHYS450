"""Density of states plot."""

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from plotting.common import PLOTS_DIR, get_axes
from results import DensityOfStates


def plot_dos(dos: DensityOfStates, ax: Axes | None = None) -> Figure:
    fig, ax = get_axes(ax, (8, 6))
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
