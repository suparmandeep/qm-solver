"""
run_day2.py
-----------
Generate and save all visualizations for every potential.
Run with:
    python run_day2.py

Outputs go to the results/ folder.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')          # headless — no display required

from solver     import solve
from potentials import (infinite_square_well, harmonic_oscillator,
                        finite_square_well, double_well)
from visualize  import (plot_wavefunctions, plot_probability,
                        plot_energy_spectrum, plot_summary,
                        plot_double_well)

import os
os.makedirs('results', exist_ok=True)

print("=" * 56)
print("  QM Solver  —  Day 2  :  Generating plots")
print("=" * 56)


# ── 1. Infinite Square Well ───────────────────────────────
print("\n[1/4]  Infinite Square Well")
L  = 10.0
V  = infinite_square_well(L=L)
x, En, psi = solve(V, x_min=-6, x_max=6, N=1000, num_states=6)

plot_summary(x, En, psi, V,
             title="Particle in a Box  (L = 10, ℏ = m = 1)",
             num_states=6,
             save_path="results/01_infinite_square_well.png")
print("  Summary saved.")

plot_wavefunctions(x, En, psi, V, num_states=6,
                   title="Particle in a Box — Wavefunctions",
                   save_path="results/01b_isw_wavefunctions.png")
print("  Wavefunctions saved.")


# ── 2. Harmonic Oscillator ────────────────────────────────
print("\n[2/4]  Harmonic Oscillator")
omega = 1.0
V  = harmonic_oscillator(omega=omega)
x, En, psi = solve(V, x_min=-8, x_max=8, N=1000, num_states=8)

plot_summary(x, En, psi, V,
             title="Harmonic Oscillator  (ω = 1, ℏ = m = 1)",
             num_states=7,
             save_path="results/02_harmonic_oscillator.png")
print("  Summary saved.")

plot_probability(x, En, psi, V, num_states=7,
                 title="Harmonic Oscillator — Probability Densities",
                 save_path="results/02b_ho_probability.png")
print("  Probability densities saved.")


# ── 3. Finite Square Well ─────────────────────────────────
print("\n[3/4]  Finite Square Well")
V  = finite_square_well(V0=10.0, L=4.0)
x, En, psi = solve(V, x_min=-10, x_max=10, N=1000, num_states=6)

plot_summary(x, En, psi, V,
             title="Finite Square Well  (V₀ = 10, L = 4)",
             num_states=6,
             save_path="results/03_finite_square_well.png")
print("  Summary saved.")


# ── 4. Double Well ────────────────────────────────────────
print("\n[4/4]  Double Well")
V  = double_well(a=0.1, b=1.0)
x, En, psi = solve(V, x_min=-8, x_max=8, N=1000, num_states=8)

plot_summary(x, En, psi, V,
             title="Double Well  (V = 0.1x⁴ − x²)",
             num_states=6,
             save_path="results/04_double_well.png")
print("  Summary saved.")

plot_double_well(x, En, psi, V,
                 title="Double Well — Quantum Tunneling",
                 save_path="results/04b_double_well_tunneling.png")
print("  Tunneling plot saved.")


# ── 5. Energy Spectrum Comparison ────────────────────────
print("\n[5/5]  Energy spectrum comparison")

# recompute all to have comparable num_states
En_box = solve(infinite_square_well(L=10), x_min=-6, x_max=6, N=1000, num_states=7)[1]
En_ho  = solve(harmonic_oscillator(omega=1), x_min=-8, x_max=8, N=1000, num_states=7)[1]
En_fsw = solve(finite_square_well(V0=10, L=4), x_min=-10, x_max=10, N=1000, num_states=6)[1]
En_dw  = solve(double_well(a=0.1, b=1.0), x_min=-8, x_max=8, N=1000, num_states=7)[1]

plot_energy_spectrum({
    "Particle\nin Box":     En_box,
    "Harmonic\nOscillator": En_ho,
    "Finite\nSquare Well":  En_fsw,
    "Double\nWell":         En_dw,
}, title="Energy Level Comparison — All Potentials",
   save_path="results/05_energy_comparison.png")
print("  Comparison saved.")


# ── Summary ───────────────────────────────────────────────
print("\n" + "=" * 56)
print("  All plots saved to  results/")
print("  Files:")
for f in sorted(os.listdir('results')):
    size = os.path.getsize(f'results/{f}') // 1024
    print(f"    {f}  ({size} KB)")
print("=" * 56)
