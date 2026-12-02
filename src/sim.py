"""Numerical calculations on a Hamiltonian.

Every method returns a result object from results.py. Nothing here plots or
writes files; see plotting.py for that.
"""

import numpy as np
from alive_progress import alive_bar

from ham import DisorderType, Hamiltonian
from results import (
    BandStructure,
    DensityOfStates,
    EnergyGapSweep,
    EvalsComparison,
    RunInfo,
    States,
    TrigWarp,
)
from solvers import Solver


class Simulation:
    def __init__(self, ham: Hamiltonian):
        self.ham = ham
        self.solver = Solver(ham)

    def band_structure(self, samples: int, max_qx_qc: float = 1.5) -> BandStructure:
        energies = np.zeros((samples, 2 * self.ham.n))
        max_qx = max_qx_qc * self.ham.qc
        qxs = np.linspace(0, max_qx, samples)
        with alive_bar(samples, title="Computing bands") as bar:
            for i, qx in enumerate(qxs):
                q = np.array([qx, 0])
                matrix = self.ham.update_q(q)
                evals = np.linalg.eigvalsh(matrix)
                energies[i, :] = np.sort(evals) / self.ham.hop[1]
                bar()
        return BandStructure(
            info=RunInfo.from_ham(self.ham),
            qx=qxs / self.ham.qc,
            energies=energies,
        )

    def eg_disorder(
        self, max_disorder_strength: float = 10, samples: int = 20
    ) -> EnergyGapSweep:
        strengths = []
        onsite_mean, onsite_err = [], []
        hopping_mean, hopping_err = [], []
        for i in range(11):
            disorder_strength = (max_disorder_strength / 10) * i
            egs_onsite: list[float] = []
            egs_hopping: list[float] = []
            for _ in range(samples):
                self.ham.update_disorder(
                    disorder_type=DisorderType.ONSITE,
                    disorder_strength=disorder_strength,
                )
                egs_onsite.append(self.solver.egap())
                self.ham.update_disorder(
                    disorder_type=DisorderType.HOPPING,
                    disorder_strength=disorder_strength,
                )
                egs_hopping.append(self.solver.egap())

            strengths.append(disorder_strength)

            mean_onsite = float(np.mean(egs_onsite))
            onsite_mean.append(mean_onsite)
            onsite_err.append(float(np.std(egs_onsite)) / np.sqrt(samples))
            print(
                f"Onsite Disorder Strength: {disorder_strength} eV, Mean EG: {mean_onsite} eV"
            )

            mean_hopping = float(np.mean(egs_hopping))
            hopping_mean.append(mean_hopping)
            hopping_err.append(float(np.std(egs_hopping)) / np.sqrt(samples))
            print(
                f"Hopping Disorder Strength: {disorder_strength} eV, Mean EG: {mean_hopping} eV"
            )
        return EnergyGapSweep(
            info=RunInfo.from_ham(self.ham),
            disorder_strengths=np.array(strengths),
            onsite_mean=np.array(onsite_mean),
            onsite_err=np.array(onsite_err),
            hopping_mean=np.array(hopping_mean),
            hopping_err=np.array(hopping_err),
        )

    def edge_states(self) -> States:
        vecs, energies = self.solver.zero_energy_states()
        return States(info=RunInfo.from_ham(self.ham), vecs=vecs, energies=energies)

    def compare_evals(
        self, max_disorder_strength: float = 50, samples: int = 200, passes: int = 400
    ) -> EvalsComparison:
        collected_evals = []
        disorder_strengths = []
        with alive_bar(samples * passes, title="Collecting eigenvalues") as bar:
            for i in range(samples):
                group = []
                disorder_strength = (max_disorder_strength / samples) * i
                for _ in range(passes):
                    self.ham.update_disorder(disorder_strength=disorder_strength)
                    evals = self.solver.evals()
                    group.extend(evals)
                    bar()
                collected_evals.append(group)
                disorder_strengths.append(disorder_strength)
        return EvalsComparison(
            info=RunInfo.from_ham(self.ham),
            disorder_strengths=disorder_strengths,
            evals=collected_evals,
        )

    def dos_at_e(self, e: float, evals: np.ndarray) -> float:
        fac = 0.005
        loz = fac * self.ham.hop[1]
        total = 0
        for eval in evals:
            total += loz / ((e - eval) ** 2 + loz**2)
        return total / (np.pi * self.ham.n * 2)

    def dos(
        self,
        energy_range: float = 1.0,
        steps: int = 500,
        r: int = 1,
        max_qx_qc: float = 10,
        q_steps: int = 1000,
    ) -> DensityOfStates:
        q_range = max_qx_qc * self.ham.qc
        qxs = np.linspace(0, q_range, q_steps)
        e_range = energy_range
        es = np.linspace(-e_range, e_range, steps)
        dos_values = np.zeros(steps)
        q_step = max_qx_qc / q_steps

        """
        # iterate over relizations of disorder
        for run in range(r):
            print(f"Calculating DOS: Realization {run+1} of {r}")
            self.ham.update_disorder()
            with alive_bar(steps, title="Calculating DOS") as bar:
                # scan over energy range for each realization of disorder
                for i, e in enumerate(es):
                    # integrate over qx for each energy value
                    e_actual = e * self.ham.hop[1]
                    for qx in qxs:
                        q = np.array([qx, 0])
                        self.ham.update_q(q)
                        evals = self.solver.evals()
                        dos_values[i] += self.dos_at_e(e_actual, evals)
                    bar()
        dos_values /= r
        dos_values /= self.ham.d
        dos_values *= q_step
        """

        with alive_bar(q_steps, title="Calculating DOS") as bar:
            for qx in qxs:
                q = np.array([qx, 0])
                self.ham.update_q(q)
                for _ in range(r):
                    self.ham.update_disorder()
                    evals = self.solver.evals()
                    for i, e in enumerate(es):
                        e_actual = e * self.ham.hop[1]
                        dos_values[i] += self.dos_at_e(e_actual, evals)
                bar()
        dos_values /= r
        dos_values /= self.ham.gamma_1
        dos_values *= q_step
        return DensityOfStates(
            info=RunInfo.from_ham(self.ham), energies=es, dos=dos_values, max_e=e_range
        )

    def prob_edge(self, ham: Hamiltonian, num_pairs: int = 2, start: int = 0) -> States:
        qx = 0 * self.ham.qc
        ham.update_q(np.array([qx, 0]))
        vecs, energies = Solver(ham).zero_energy_states(num_pairs, start)
        return States(info=RunInfo.from_ham(self.ham), vecs=vecs, energies=energies)

    def trig_warp(self, ham: Hamiltonian, band_index: int | None = None) -> TrigWarp:
        qxs = np.linspace(-1.5 * self.ham.qc, 1.5 * self.ham.qc, 500)
        qys = np.linspace(-1.5 * self.ham.qc, 1.5 * self.ham.qc, 500)
        energies = np.zeros((len(qxs), len(qys), 2 * self.ham.n))
        solver = Solver(ham)
        for i, qx in enumerate(qxs):
            for j, qy in enumerate(qys):
                q = np.array([qx, qy])
                ham.update_q(q)
                evals = solver.evals()
                energies[i, j, :] = evals
        if band_index is None:
            # take lowest energy as band index
            band_index = ham.n
        return TrigWarp(
            info=RunInfo.from_ham(self.ham),
            qx=qxs / self.ham.qc,
            qy=qys / self.ham.qc,
            energies=energies,
            band_index=band_index,
        )
