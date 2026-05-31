"""
verify.py
---------
Checks that everything in the project is working correctly.
Run with:
    python verify.py
"""

import numpy as np
import sys

print()
print("╔══════════════════════════════════════════════════════╗")
print("║         QM Solver — Full Verification Check         ║")
print("╚══════════════════════════════════════════════════════╝")

passed = 0
failed = 0

def check(name, condition, note=""):
    global passed, failed
    if condition:
        print(f"  ✓  {name}")
        passed += 1
    else:
        print(f"  ✗  {name}  ← FAILED  {note}")
        failed += 1


# ─────────────────────────────────────────────
#  1. Imports
# ─────────────────────────────────────────────
print("\n── 1. Module Imports ─────────────────────────────────")

try:
    from solver import solve, validate, build_hamiltonian
    check("solver.py", True)
except Exception as e:
    check("solver.py", False, str(e))

try:
    from potentials import (infinite_square_well, harmonic_oscillator,
                            finite_square_well, double_well, step_potential,
                            morse_potential, kronig_penney, custom_potential)
    check("potentials.py  (all 8 potentials)", True)
except Exception as e:
    check("potentials.py", False, str(e))

try:
    from visualize import (plot_wavefunctions, plot_probability,
                           plot_energy_spectrum, plot_summary, plot_double_well)
    check("visualize.py", True)
except Exception as e:
    check("visualize.py", False, str(e))

try:
    from evolve import (gaussian_packet, left_well_state,
                        run_time_series, tunneling_time,
                        expand_in_eigenbasis, time_evolve_state)
    check("evolve.py", True)
except Exception as e:
    check("evolve.py", False, str(e))


# ─────────────────────────────────────────────
#  2. Solver Accuracy
# ─────────────────────────────────────────────
print("\n── 2. Physics Accuracy ───────────────────────────────")

# Harmonic oscillator: Eₙ = ω(n + 0.5)
omega = 1.0
V  = harmonic_oscillator(omega=omega)
x, En, psi = solve(V, x_min=-8, x_max=8, N=1000, num_states=6)
E_ana = [omega * (n + 0.5) for n in range(6)]
errors_ho = [abs(En[n] - E_ana[n]) / E_ana[n] * 100 for n in range(6)]
check("Harmonic oscillator  (error < 0.1%)",
      all(e < 0.1 for e in errors_ho),
      f"max error = {max(errors_ho):.4f}%")

# Infinite square well: Eₙ = n²π²/2L²
L  = 10.0
V  = infinite_square_well(L=L)
x, En, psi = solve(V, x_min=-6, x_max=6, N=1000, num_states=5)
E_ana_box = [(n**2 * np.pi**2) / (2 * L**2) for n in range(1, 6)]
errors_box = [abs(En[n] - E_ana_box[n]) / E_ana_box[n] * 100 for n in range(5)]
check("Infinite square well  (error < 0.2%)",
      all(e < 0.2 for e in errors_box),
      f"max error = {max(errors_box):.4f}%")


# ─────────────────────────────────────────────
#  3. Wavefunction Properties
# ─────────────────────────────────────────────
print("\n── 3. Wavefunction Properties ────────────────────────")

V  = harmonic_oscillator(omega=1.0)
x, En, psi = solve(V, x_min=-8, x_max=8, N=1000, num_states=5)

# Check normalization: ∫|ψₙ|²dx = 1
norms = [np.trapezoid(psi[:, n]**2, x) for n in range(5)]
check("Normalization  ∫|ψₙ|²dx = 1  (all states)",
      all(abs(n - 1.0) < 1e-6 for n in norms),
      f"norms = {[round(n,8) for n in norms]}")

# Check orthogonality: ∫ψₘψₙdx = 0 for m≠n
overlaps = []
for m in range(5):
    for n in range(m+1, 5):
        ov = abs(np.trapezoid(psi[:, m] * psi[:, n], x))
        overlaps.append(ov)
check("Orthogonality  ∫ψₘψₙdx = 0  (m≠n)",
      all(ov < 1e-10 for ov in overlaps),
      f"max overlap = {max(overlaps):.2e}")

# Check zero-point energy
check("Zero-point energy  E₀ = ω/2 = 0.5",
      abs(En[0] - 0.5) < 0.001,
      f"E₀ = {En[0]:.6f}")


# ─────────────────────────────────────────────
#  4. All 8 Potentials
# ─────────────────────────────────────────────
print("\n── 4. All 8 Potentials Solve Without Error ───────────")

potential_tests = [
    ("Infinite square well",  infinite_square_well(L=10),      -6,  6),
    ("Harmonic oscillator",   harmonic_oscillator(omega=1),     -8,  8),
    ("Finite square well",    finite_square_well(V0=10, L=4),  -10, 10),
    ("Double well",           double_well(a=0.1, b=1.0),        -8,  8),
    ("Step potential",        step_potential(V0=5.0),           -8,  8),
    ("Morse potential",       morse_potential(D=10, a=1.0),     -3, 12),
    ("Kronig-Penney",         kronig_penney(V0=5, n_cells=4),    0, 12),
    ("Custom  x**4 - 2*x**2", custom_potential("x**4 - 2*x**2"), -5,  5),
]

for name, V_test, xlo, xhi in potential_tests:
    try:
        x_t, En_t, psi_t = solve(V_test, x_min=xlo, x_max=xhi,
                                  N=800, num_states=4)
        ok = len(En_t) == 4 and np.all(np.isfinite(En_t))
        check(name, ok)
    except Exception as e:
        check(name, False, str(e))


# ─────────────────────────────────────────────
#  5. Time Evolution
# ─────────────────────────────────────────────
print("\n── 5. Time Evolution ─────────────────────────────────")

V  = harmonic_oscillator(omega=1.0)
x, En, psi = solve(V, x_min=-8, x_max=8, N=1000, num_states=30)
psi0 = gaussian_packet(x, x0=3.0, sigma=1.0)

times, prob_traj, mean_x, delta_x = run_time_series(
    psi0, En, psi, x, t_max=2*np.pi, num_frames=100
)

# Norm should stay = 1 at all times (unitarity)
norms_t = [np.trapezoid(prob_traj[:, i], x) for i in range(100)]
check("Unitarity  ∫|ψ(x,t)|²dx = 1  (all time steps)",
      all(abs(n - 1.0) < 1e-6 for n in norms_t),
      f"max deviation = {max(abs(n-1) for n in norms_t):.2e}")

# ⟨x⟩(t) should match x₀cos(ωt)
x_analytical = 3.0 * np.cos(1.0 * times)
max_err = np.max(np.abs(mean_x - x_analytical))
check("⟨x⟩(t) matches x₀cos(ωt)  (coherent state)",
      max_err < 0.05,
      f"max deviation = {max_err:.4f}")

# Δx should be constant = 1/√2
delta_x_err = np.std(delta_x)
check("Δx constant = 1/√2  (coherent state doesn't spread)",
      delta_x_err < 0.01,
      f"std(Δx) = {delta_x_err:.6f}")


# ─────────────────────────────────────────────
#  6. Tunneling
# ─────────────────────────────────────────────
print("\n── 6. Tunneling ──────────────────────────────────────")

V  = double_well(a=0.1, b=1.0)
x, En, psi = solve(V, x_min=-8, x_max=8, N=1000, num_states=10)

tau, dE = tunneling_time(En)
check("Tunnel splitting ΔE > 0",
      dE > 0,
      f"ΔE = {dE:.5f}")
check("Tunneling period τ = π/ΔE",
      abs(tau - np.pi / dE) < 1e-10,
      f"τ = {tau:.3f}")

# Run tunneling evolution — P_left should drop to ~0 at τ/2
psi0_left = left_well_state(psi)
times_dw, prob_dw, _, _ = run_time_series(
    psi0_left, En, psi, x, t_max=tau, num_frames=100
)
left_mask = x < 0
P_left_end = np.trapezoid(prob_dw[left_mask, -1], x[left_mask])
check("P(left well) ≈ 0 at t = τ  (full tunneling)",
      P_left_end < 0.05,
      f"P_left(τ) = {P_left_end:.4f}")


# ─────────────────────────────────────────────
#  7. Output Files
# ─────────────────────────────────────────────
print("\n── 7. Project Files Exist ────────────────────────────")
import os

required_files = [
    "solver.py", "potentials.py", "visualize.py",
    "evolve.py", "custom.py",
    "main.py", "run_day2.py", "run_day3.py",
    "run_day4.py", "run_all.py",
    "README.md", "requirements.txt", ".gitignore",
    "QM_Solver_Tutorial.ipynb",
]

for f in required_files:
    check(f, os.path.exists(f))


# ─────────────────────────────────────────────
#  Final Score
# ─────────────────────────────────────────────
total = passed + failed
print()
print("╔══════════════════════════════════════════════════════╗")
print(f"║  Result:  {passed}/{total} checks passed", end="")
padding = 40 - len(f"{passed}/{total} checks passed")
print(" " * padding + "║")

if failed == 0:
    print("║  ✓ Everything is working perfectly!                  ║")
    print("║  Your QM solver is correct and complete.             ║")
else:
    print(f"║  ✗ {failed} check(s) failed — see details above         ║")
print("╚══════════════════════════════════════════════════════╝")
print()

if failed > 0:
    sys.exit(1)
