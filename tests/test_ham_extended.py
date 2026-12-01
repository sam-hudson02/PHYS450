"""Tests for the extended functionality of the Hamiltonian class.

Covers the solvers, update methods, magnetic field coupling, extra hopping
terms, zero-energy states and the analytic threshold formulas.
"""

import numpy as np
import pytest
from scipy.constants import e as eC
from scipy.constants import h
from scipy.constants import hbar as hbar_SI

from ham import DisorderType, Hamiltonian

Q = np.array([1e8, 2e8])
MAG = np.array([50.0, 10.0])
FLUX_0 = h / eC


# --- Solvers -------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"q": Q, "mag": MAG},
        {"q": Q, "onsite": 0.04, "bernal_fault": True, "bernal_layer": 2},
    ],
)
def test_eigh_solves_eigenproblem(kwargs):
    ham = Hamiltonian(n=6, **kwargs)
    m = ham.matrix()
    evals, evecs = ham.eigh()
    assert np.all(np.diff(evals) >= 0)
    np.testing.assert_allclose(evecs.conj().T @ evecs, np.eye(12), atol=1e-12)
    np.testing.assert_allclose(m @ evecs, evecs * evals, atol=1e-12)


def test_evals_and_evecs_match_eigh():
    ham = Hamiltonian(n=5, q=Q, mag=MAG)
    evals, evecs = ham.eigh()
    np.testing.assert_allclose(ham.evals(), evals)
    np.testing.assert_allclose(ham.evecs(), evecs)


# --- Spectrum ------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"q": Q},
        {"q": Q, "mag": MAG},
        {"q": Q, "bernal_fault": True, "bernal_layer": 3},
        {
            "q": Q,
            "disorder_type": DisorderType.HOPPING,
            "disorder_strength": 0.1,
        },
    ],
)
def test_spectrum_is_chiral_symmetric(kwargs):
    # Every term couples an A site to a B site, so eigenvalues come in +-E pairs.
    evals = Hamiltonian(n=7, **kwargs).evals()
    np.testing.assert_allclose(evals, -evals[::-1], atol=1e-12)


def test_staggered_onsite_keeps_spectrum_symmetric():
    # A +delta / -delta mass gaps the spectrum but keeps +-E pairs.
    evals = Hamiltonian(n=7, q=Q, onsite=0.05).evals()
    np.testing.assert_allclose(evals, -evals[::-1], atol=1e-12)


def test_onsite_disorder_breaks_spectrum_symmetry():
    # Disorder shifts both sublattices of a layer the same way.
    np.random.seed(7)
    evals = Hamiltonian(
        n=7, q=Q, disorder_type=DisorderType.ONSITE, disorder_strength=0.1
    ).evals()
    assert not np.allclose(evals, -evals[::-1])


def test_pristine_spectrum_at_q_zero():
    # At q = 0 only the B_i A_{i+1} dimers are coupled: n-1 pairs at +-gamma_1,
    # plus two zero modes on the uncoupled A_1 and B_N sites.
    n = 6
    ham = Hamiltonian(n=n)
    gamma_1 = ham.hop[1]
    expected = np.sort(
        np.concatenate([[-gamma_1] * (n - 1), [0.0, 0.0], [gamma_1] * (n - 1)])
    )
    np.testing.assert_allclose(ham.evals(), expected, atol=1e-12)


def test_zero_modes_localised_on_outer_sites():
    n = 6
    ham = Hamiltonian(n=n)
    vecs, energies = ham.zero_energy_states()
    np.testing.assert_allclose(energies, 0, atol=1e-12)
    weight = sum(np.abs(v) ** 2 for v in vecs)
    # Total weight of the two zero modes sits entirely on A_1 and B_N.
    assert weight[0] == pytest.approx(1)
    assert weight[2 * n - 1] == pytest.approx(1)
    assert weight.sum() == pytest.approx(2)


def test_bernal_fault_adds_zero_modes_at_q_zero():
    # The fault decouples B_i and A_{i+1}, giving two extra zero modes.
    n, layer = 8, 3
    evals = Hamiltonian(n=n, bernal_fault=True, bernal_layer=layer).evals()
    assert np.sum(np.isclose(evals, 0, atol=1e-12)) == 4


# --- Zero-energy states and gap ------------------------------------------


def test_zero_energy_states_order_and_count():
    n = 6
    ham = Hamiltonian(n=n, q=Q, onsite=0.03)
    evals, evecs = ham.eigh()
    vecs, energies = ham.zero_energy_states(start=0, end=2)
    assert len(vecs) == len(energies) == 6
    for k in range(3):
        assert energies[2 * k] == evals[n + k]
        assert energies[2 * k + 1] == evals[n - 1 - k]
        np.testing.assert_allclose(vecs[2 * k], evecs[:, n + k])
        np.testing.assert_allclose(vecs[2 * k + 1], evecs[:, n - 1 - k])


def test_egap_is_zero_for_pristine_q_zero():
    assert Hamiltonian(n=6).egap() == pytest.approx(0, abs=1e-12)


def test_egap_equals_twice_onsite_at_q_zero():
    # Staggered onsite energy puts +delta on A_1 and -delta on B_N.
    onsite = 0.04
    ham = Hamiltonian(n=6, onsite=onsite)
    assert ham.egap() == pytest.approx(2 * onsite)


def test_egap_matches_middle_eigenvalues():
    n = 6
    ham = Hamiltonian(n=n, q=Q, mag=MAG, onsite=0.02)
    evals = ham.evals()
    assert ham.egap() == pytest.approx(evals[n] - evals[n - 1])


# --- Update methods ------------------------------------------------------


def test_update_q_matches_fresh_construction():
    ham = Hamiltonian(n=5, mag=MAG, onsite=0.02)
    returned = ham.update_q(Q)
    fresh = Hamiltonian(n=5, q=Q, mag=MAG, onsite=0.02)
    np.testing.assert_array_equal(ham.q, Q)
    np.testing.assert_allclose(ham.matrix(), fresh.matrix())
    np.testing.assert_allclose(returned, ham.matrix())


def test_update_mag_matches_fresh_construction():
    ham = Hamiltonian(n=5, q=Q, bernal_fault=True, bernal_layer=1)
    returned = ham.update_mag(MAG)
    fresh = Hamiltonian(n=5, q=Q, mag=MAG, bernal_fault=True, bernal_layer=1)
    np.testing.assert_array_equal(ham.mag, MAG)
    np.testing.assert_allclose(ham.matrix(), fresh.matrix())
    np.testing.assert_allclose(returned, ham.matrix())


def test_disorder_persists_across_updates():
    np.random.seed(3)
    ham = Hamiltonian(n=5, disorder_type=DisorderType.BOTH, disorder_strength=0.1)
    onsite = ham.onsite_disorder_array.copy()
    hopping = ham.hopping_disorder_array.copy()
    ham.update_q(Q)
    ham.update_mag(MAG)
    np.testing.assert_array_equal(ham.onsite_disorder_array, onsite)
    np.testing.assert_array_equal(ham.hopping_disorder_array, hopping)
    np.testing.assert_allclose(np.diag(ham.matrix()), np.repeat(onsite, 2))


def test_update_disorder_redraws_arrays():
    np.random.seed(4)
    ham = Hamiltonian(n=5, disorder_type=DisorderType.BOTH, disorder_strength=0.1)
    old_onsite = ham.onsite_disorder_array.copy()
    old_hopping = ham.hopping_disorder_array.copy()
    ham.update_disorder()
    assert not np.allclose(ham.onsite_disorder_array, old_onsite)
    assert not np.allclose(ham.hopping_disorder_array, old_hopping)
    np.testing.assert_allclose(
        np.diag(ham.matrix()), np.repeat(ham.onsite_disorder_array, 2)
    )


def test_update_disorder_changes_type_and_strength():
    np.random.seed(5)
    n = 5
    ham = Hamiltonian(n=n)
    ham.update_disorder(disorder_type=DisorderType.HOPPING, disorder_strength=0.2)
    assert ham.disorder_type == DisorderType.HOPPING
    assert ham.disorder_strength == 0.2
    assert np.all(np.abs(ham.hopping_disorder_array) <= 0.2)
    m = ham.matrix()
    # Hopping disorder only: diagonal stays zero, dimer couplings shift.
    np.testing.assert_allclose(np.diag(m), 0)
    for i in range(n - 1):
        expected = ham.hop[1] + ham.hopping_disorder_array[i]
        assert m[2 * i + 1, 2 * i + 2] == pytest.approx(expected)


def test_update_disorder_with_zero_strength_matches_clean():
    ham = Hamiltonian(n=5, q=Q, disorder_type=DisorderType.BOTH, disorder_strength=0.1)
    ham.update_disorder(disorder_strength=0.0)
    np.testing.assert_allclose(ham.matrix(), Hamiltonian(n=5, q=Q).matrix())


def test_bernal_fault_keeps_disordered_hopping():
    np.random.seed(6)
    n, layer = 6, 2
    ham = Hamiltonian(
        n=n,
        disorder_type=DisorderType.HOPPING,
        disorder_strength=0.1,
        bernal_fault=True,
        bernal_layer=layer,
    )
    expected = ham.hop[1] + ham.hopping_disorder_array[layer]
    i = layer
    assert ham.matrix()[2 * i, 2 * (i + 1) + 1] == pytest.approx(expected)


# --- Magnetic field ------------------------------------------------------


def test_get_pi_without_field_is_q():
    ham = Hamiltonian(n=5)
    for i in range(5):
        assert ham._get_pi(Q, np.zeros(2), i) == Q[0] + 1j * Q[1]


def test_get_pi_field_shift_formula():
    n = 5
    ham = Hamiltonian(n=n)
    bx, by = MAG
    for i in range(n):
        zn = (i - (n - 1) / 2) * ham.d
        shift = eC * zn / hbar_SI
        expected = (Q[0] + shift * by) + 1j * (Q[1] - shift * bx)
        assert ham._get_pi(Q, MAG, i) == pytest.approx(expected)


def test_get_pi_field_shift_is_antisymmetric_about_centre():
    n = 5
    ham = Hamiltonian(n=n)
    q_complex = Q[0] + 1j * Q[1]
    # Middle layer sits at z = 0 and feels no shift.
    assert ham._get_pi(Q, MAG, 2) == pytest.approx(q_complex)
    for i in range(n):
        shift_i = ham._get_pi(Q, MAG, i) - q_complex
        shift_mirror = ham._get_pi(Q, MAG, n - 1 - i) - q_complex
        assert shift_i == pytest.approx(-shift_mirror)


def test_get_pi_mag_dep_false_ignores_field():
    ham = Hamiltonian(n=5)
    assert ham._get_pi(Q, MAG, 0, mag_dep=False) == Q[0] + 1j * Q[1]


def test_field_enters_intralayer_terms():
    n = 4
    ham = Hamiltonian(n=n, q=Q, mag=MAG)
    m = ham.matrix()
    for i in range(n):
        pi = ham._get_pi(Q, MAG, i)
        assert m[2 * i + 1, 2 * i] == pytest.approx(ham.hbar_ev * ham.v * pi)
        assert m[2 * i, 2 * i + 1] == pytest.approx(
            ham.hbar_ev * ham.v * np.conj(pi)
        )


# --- Extra hopping -------------------------------------------------------


@pytest.mark.parametrize("mag_dep", [True, False])
def test_extra_hopping_vanishes_at_q_zero_without_field(mag_dep):
    # All extra terms are proportional to pi, which is zero here.
    plain = Hamiltonian(n=5)
    extra = Hamiltonian(n=5, extra_hop=True, mag_dep=mag_dep)
    np.testing.assert_allclose(extra.matrix(), plain.matrix())


def test_extra_hopping_changes_matrix_at_finite_q():
    plain = Hamiltonian(n=5, q=Q)
    extra = Hamiltonian(n=5, q=Q, extra_hop=True)
    assert not np.allclose(extra.matrix(), plain.matrix())


def test_extra_hopping_mag_dep_controls_field_coupling():
    # With q = 0 and mag_dep=False, extra terms see no field and vanish.
    plain = Hamiltonian(n=5, mag=MAG)
    no_dep = Hamiltonian(n=5, mag=MAG, extra_hop=True, mag_dep=False)
    with_dep = Hamiltonian(n=5, mag=MAG, extra_hop=True, mag_dep=True)
    np.testing.assert_allclose(no_dep.matrix(), plain.matrix())
    assert not np.allclose(with_dep.matrix(), plain.matrix())


def test_extra_hopping_matrix_elements():
    n = 4
    ham = Hamiltonian(n=n, q=Q, mag=MAG, extra_hop=True)
    m = ham.matrix()
    _, gamma_3, gamma_4 = ham.extra_hop_terms
    v_3, v_4 = ham.fermi_v(gamma_3), ham.fermi_v(gamma_4)
    for i in range(n - 1):
        pi_half = ham._get_pi(Q, MAG, i + 0.5)
        # gamma_4: A_i A_{i+1} and B_i B_{i+1}
        assert m[2 * i, 2 * i + 2] == pytest.approx(
            -ham.hbar_ev * v_4 * np.conj(pi_half)
        )
        assert m[2 * i + 1, 2 * i + 3] == pytest.approx(
            -ham.hbar_ev * v_4 * np.conj(pi_half)
        )
        # gamma_3: A_i B_{i+1}
        assert m[2 * i, 2 * i + 3] == pytest.approx(ham.hbar_ev * v_3 * pi_half)


# --- Analytic quantities -------------------------------------------------


def test_fermi_v():
    ham = Hamiltonian(n=3)
    assert ham.fermi_v(ham.hop[0]) == pytest.approx(ham.v)
    assert ham.fermi_v(3.16) == pytest.approx(np.sqrt(3) * 3.16 * ham.a / (2 * ham.hbar_ev))


def test_flux_all():
    n = 10
    ham = Hamiltonian(n=n, mag=np.array([40.0, 7.0]))
    assert ham.flux_all() == pytest.approx(ham.a * ham.d * (n - 1) * 40.0)


def test_soliton_threshold_flux():
    # At the threshold the flux through the stack is 2 gamma_1 Phi_0 / (sqrt(3) pi gamma_0).
    ham = Hamiltonian(n=10)
    ham.update_mag(np.array([ham.soliton_threshold(), 0.0]))
    gamma_0, gamma_1 = ham.hop
    expected = 2 * gamma_1 * FLUX_0 / (np.sqrt(3) * np.pi * gamma_0)
    assert ham.flux_all() == pytest.approx(expected)


@pytest.mark.parametrize("n", [3, 10, 50])
def test_zero_energy_threshold_is_n_times_soliton_threshold(n):
    ham = Hamiltonian(n=n)
    assert ham.zero_energy_threshold() == pytest.approx(n * ham.soliton_threshold())


def test_zero_energy_threshold_bernal_matches_sub_stacks():
    # Each side of the fault behaves like an independent stack.
    n, layer = 20, 7
    ham = Hamiltonian(n=n, bernal_fault=True, bernal_layer=layer)
    bx_1, bx_2 = ham.zero_energy_threshold_bernal()
    n_1, n_2 = n - (layer + 1), layer + 1
    assert bx_1 == pytest.approx(Hamiltonian(n=n_1).zero_energy_threshold())
    assert bx_2 == pytest.approx(Hamiltonian(n=n_2).zero_energy_threshold())


def test_soliton_collision_threshold():
    n, layer = 20, 7
    ham = Hamiltonian(n=n, bernal_fault=True, bernal_layer=layer)
    z = ((layer + 1) - (n - 1) / 2) * ham.d
    expected = FLUX_0 * ham.qc / abs(2 * np.pi * z)
    assert ham.soliton_collision_threshold() == pytest.approx(expected)
