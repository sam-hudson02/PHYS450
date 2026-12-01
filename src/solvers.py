import numpy as np

from ham import Hamiltonian


class Solver:
    """Diagonalise a Hamiltonian and extract states near zero energy.

    The solver reads the Hamiltonian's current matrix on every call, so it
    stays valid after update_q, update_mag or update_disorder.
    """

    def __init__(self, ham: Hamiltonian):
        self.ham = ham

    def eigh(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Solve the Hamiltonian.
        Returns:
            tuple[np.ndarray, np.ndarray]: Eigenvalues (ascending), eigenvectors
            as columns.
        """
        return np.linalg.eigh(self.ham.matrix())

    def evals(self) -> np.ndarray:
        return np.linalg.eigvalsh(self.ham.matrix())

    def evecs(self) -> np.ndarray:
        return self.eigh()[1]

    def zero_energy_states(
        self, start: int = 0, end: int = 0
    ) -> tuple[list[np.ndarray], list[complex]]:
        """
        Get pairs of states either side of zero energy.

        Pair k is the (k+1)-th state above the middle of the spectrum and the
        (k+1)-th state below it. Pairs start..end are returned, interleaved as
        positive, negative, positive, negative, ...
        Args:
            start (int): First pair index.
            end (int): Last pair index (inclusive).
        Returns:
            tuple[list[np.ndarray], list[complex]]: Eigenvectors, eigenvalues.
        """
        evals, evecs = self.eigh()
        zero_states_vec = []
        zero_states_e = []
        middle_pos = self.ham.n
        middle_neg = self.ham.n - 1

        for i in range(start, end + 1):
            zero_states_vec.append(evecs[:, middle_pos + i])
            zero_states_vec.append(evecs[:, middle_neg - i])
            zero_states_e.append(evals[middle_pos + i])
            zero_states_e.append(evals[middle_neg - i])

        return zero_states_vec, zero_states_e

    def egap(self) -> float:
        """Energy gap between the two states closest to zero energy."""
        _, energies = self.zero_energy_states()
        return np.abs(energies[0] - energies[1])
