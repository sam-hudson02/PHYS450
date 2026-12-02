# Report figures

One config per figure, or per group of panels where the Hamiltonian
differs between panels. Run them all from the repository root:

    uv run python src/main.py run configs/report/*.toml

Plots go to `./plots/figNN/`.

## Layer numbering

The report's "fault between layers m and m+1" counts layers from 0, the
same as `bernal_layer = m`. Checked against figures 14 and 15: their legend
energies (±1.96e-08 at 126.66 T, ±1.02e-05 at 200 T, ±5.88e-01 at
2197.18 T) and peak sites (j = 49, 52) match `bernal_layer = 15` exactly.

## Not generated here

| Figure | Why |
|---|---|
| 1, 2, 3, 5, 6 | Taken from other papers |
| 4 | Monolayer graphene bands; made by `src/graphene.py`, not the CLI |
| 7 | SSH model; no SSH code in this repository |

## Notes on individual figures

- **12, 13:** show the states below the fault, which are the second pair
  from zero energy (`prob_edge.start = end = 1`), highlighted as band
  pair 1. Matches the legend energies in figure 12 exactly.
- **13:** 113.33 T is the collision field measured to the fault layer m
  (z_m). `soliton_collision_threshold` uses z_{m+1} (126.66 T, figure 14),
  so 113.33 is written as a number.
- **14:** the caption repeats figure 12's fields; the figure and the text
  use 43.94, 126.66 and 200 T, which is what this config runs.
- **16:** the DOS uses the corrected 2D method, so it will not match the
  old figure: peak heights and the y-axis scale differ. See
  `notes/physics/mphys-preprint/dos-method.md`.
- **16, 17:** the fault is "between layers 6 and 7", so `bernal_layer = 6`.
  The old `main.py` used 7 for these; change it here if 7 was right.
