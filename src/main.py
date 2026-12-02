import numpy as np

import plotting
import utils
from ham import DisorderType, Hamiltonian
from sim import Simulation


def save_band_structure(sim: Simulation, hitrate: int = 1, band_index=None) -> None:
    bands = sim.band_structure(samples=400)
    fig = plotting.plot_band_structure(bands, hitrate=hitrate, band_index=band_index)
    plotting.save_figure(fig, plotting.band_structure_path(bands), dpi=300)


def egap():
    bernal = True
    bernal_layer = 7
    mags = [0, 50, 100, 150, 200]
    onsite_energy = 0.381 / 10
    ham = Hamiltonian(n=20, bernal_fault=bernal, bernal_layer=bernal_layer, onsite=onsite_energy)
    sim = Simulation(ham)
    for bx in mags:
        mag = np.array([bx, 0])  # Magnetic field in Tesla
        ham.update_mag(mag)
        sweep = sim.eg_disorder(max_disorder_strength=0.01, samples=1000)
        fig = plotting.plot_energy_gap(sweep)
        plotting.save_figure(fig, plotting.energy_gap_path(sweep), dpi=300)

def band_structure_prob():
    mags = [0.1, 25, 50, 75, 100, 125, 150, 200, 250, 300, 10000]
    disorder_strength = 0.1
    disorder_type = DisorderType.ONSITE
    bernal = True
    bernal_layer = 7 
    n = 20
    start_pair = 0
    end_pair = 0
    # highlight second band pair blue
    band_index = [0]
    mag = np.array([0, 0])  # Magnetic field in Tesla
    onsite_energy = 0.381 / 10
    ham = Hamiltonian(n=n, disorder_type=disorder_type, disorder_strength=disorder_strength,
                        bernal_fault=bernal, bernal_layer=bernal_layer, onsite=onsite_energy)
    sim = Simulation(ham)
    zero_energy_bx = utils.zero_energy_threshold(ham)
    soliton_bx = utils.soliton_threshold(ham)
    soliton_bx_colision = utils.soliton_collision_threshold(ham)
    print(f"soliton threshold: {soliton_bx:.2f} T")
    print(f"soliton collision threshold: {soliton_bx_colision:.2f} T")
    mags.append(soliton_bx)
    mags.append(soliton_bx_colision)
    mags.append(zero_energy_bx)

    for bx in mags:
        mag = np.array([bx, 0])  # Magnetic field in Tesla
        ham.update_mag(mag)
        save_band_structure(sim, band_index=band_index)
        states = sim.prob_edge(ham, start_pair, end_pair)
        fig = plotting.plot_multi_prob_dist(states)
        plotting.save_figure(fig, plotting.multi_prob_dist_path(states))

def band_structure():
    q = np.array([0, 0])
    mag = np.array([25, 0]) # Magnetic field in Tesla
    ham = Hamiltonian(n=20, mag=mag, q=q)
    sim = Simulation(ham)
    save_band_structure(sim)


def dos():
    onsite_energy = 0.381 / 10
    disorder_strength = 0.1
    disorder_type = DisorderType.ONSITE
    q = np.array([0, 0])
    r = 10
    mag = np.array([50, 0]) # Magnetic field in Tesla
    bernal = True
    bernal_layer = 7
    ham = Hamiltonian(n=20, disorder_type=disorder_type, disorder_strength=disorder_strength,
                      mag=mag, q=q, bernal_fault=bernal, bernal_layer=bernal_layer, 
                      onsite=onsite_energy)
    sim = Simulation(ham)
    result = sim.dos(energy_range=1, r=r, q_steps=1000, max_qx_qc=10, steps=500)
    fig = plotting.plot_dos(result)
    plotting.save_figure(fig, plotting.dos_path(result), dpi=300)

def check_ham():
    n = 20
    extra_hop = False
    mag_dep = True
    bx = 0
    bernal = True
    bernal_layer = 7
    mag = np.array([bx, 0]) # Magnetic field in Tesla
    ham = Hamiltonian(n=n, mag=mag, extra_hop=extra_hop, mag_dep=mag_dep,
                      bernal_fault=bernal, bernal_layer=bernal_layer)
    sim = Simulation(ham)
    print("Hamiltonian check:")
    print(ham._matrix)
    save_band_structure(sim)

def trig_warp():
    bxs = [0, 25]
    for bx in bxs:
        n = 20
        extra_hop = True
        mag_dep = True
        mag = np.array([bx, 0]) # Magnetic field in Tesla
        ham = Hamiltonian(n=n, mag=mag, extra_hop=extra_hop, mag_dep=mag_dep)
        sim = Simulation(ham)
        save_band_structure(sim)
        tw = sim.trig_warp(ham)
        fig = plotting.plot_trig_warp(tw)
        plotting.save_figure(fig, plotting.trig_warp_path(tw), dpi=300)

def main():
    np.set_printoptions(precision=3, suppress=True, linewidth=400)
    #band_structure()
    #egap()
    #dos()
    band_structure_prob()
    #check_ham()
    #trig_warp()

if __name__ == "__main__":
    main()
