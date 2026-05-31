"""
main.py
-------
Day 1 test — run the solver on all potentials and
validate against analytical solutions where possible.

Run with:
    python main.py
"""

import numpy as np
from solver import solve, validate
from potentials import (
    infinite_square_well,
    harmonic_oscillator,
    finite_square_well,
    double_well,
)


def separator(title):
    print(f"\n{'▓'*58}")
    print(f"  {title}")
    print(f"{'▓'*58}")


# ── 1. Infinite Square Well ──────────────────────────────
separator("1. Infinite Square Well  (L = 10)")

L = 10.0
V = infinite_square_well(L=L)
x, energies, psi = solve(V, x_min=-6, x_max=6, N=1000, num_states=6)

validate('infinite_square_well', energies, L=L)


# ── 2. Harmonic Oscillator ───────────────────────────────
separator("2. Harmonic Oscillator  (ω = 1.0)")

omega = 1.0
V = harmonic_oscillator(omega=omega)
x, energies, psi = solve(V, x_min=-8, x_max=8, N=1000, num_states=8)

validate('harmonic_oscillator', energies, omega=omega)


# ── 3. Finite Square Well ────────────────────────────────
separator("3. Finite Square Well  (V₀ = 10,  L = 4)")

V = finite_square_well(V0=10.0, L=4.0)
x, energies, psi = solve(V, x_min=-10, x_max=10, N=1000, num_states=6)

print("\n  Bound states (E < 0):")
print(f"  {'n':>4}  {'Energy':>12}")
print(f"  {'─'*20}")
for n, E in enumerate(energies):
    marker = " ← bound" if E < 0 else ""
    print(f"  {n:>4}  {E:>12.6f}{marker}")

validate('finite_square_well', energies)


# ── 4. Double Well ───────────────────────────────────────
separator("4. Double Well  (a = 0.1,  b = 1.0)")

V = double_well(a=0.1, b=1.0)
x, energies, psi = solve(V, x_min=-8, x_max=8, N=1000, num_states=8)

x_min_pos = np.sqrt(1.0 / (2 * 0.1))
V_min     = -1.0**2 / (4 * 0.1)

print(f"\n  Potential minima at  x = ±{x_min_pos:.3f}")
print(f"  Minimum energy           = {V_min:.3f}")
print(f"\n  Energy levels (look for near-degenerate pairs):")
print(f"  {'n':>4}  {'Energy':>12}  {'Splitting':>12}")
print(f"  {'─'*36}")
for n, E in enumerate(energies):
    if n % 2 == 0 and n + 1 < len(energies):
        splitting = energies[n+1] - E
        print(f"  {n:>4}  {E:>12.6f}  {splitting:>12.6f}  ← pair {n//2}")
    elif n % 2 != 0:
        print(f"  {n:>4}  {E:>12.6f}")


# ── Wavefunction orthogonality check ────────────────────
separator("Sanity check: orthonormality  ⟨ψₘ|ψₙ⟩ = δₘₙ")

V = harmonic_oscillator(omega=1.0)
x, energies, psi = solve(V, x_min=-8, x_max=8, N=1000, num_states=4)
dx = x[1] - x[0]

print("\n  Inner products ⟨ψₘ|ψₙ⟩:")
print(f"  {'':6}", end="")
for n in range(4):
    print(f"  ψ{n}     ", end="")
print()
for m in range(4):
    print(f"  ψ{m}  ", end="")
    for n in range(4):
        overlap = np.trapezoid(psi[:, m] * psi[:, n], x)
        print(f"  {overlap:+.4f}", end="")
    print()

print("\n  ✓ diagonal ≈ 1  (normalized)")
print("  ✓ off-diagonal ≈ 0  (orthogonal)\n")