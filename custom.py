"""
custom.py
---------
Interactive CLI tool — type any V(x) formula, get plots instantly.

Run with:
    python custom.py

You can also pass a formula directly:
    python custom.py "x**4 - 3*x**2"
"""

import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from solver     import solve
from potentials import custom_potential
from visualize  import plot_summary

# ── preset examples shown at startup ─────────────────────
EXAMPLES = [
    ("Anharmonic oscillator",  "0.5*x**2 + 0.05*x**4",        -8,  8),
    ("Double well variant",    "x**4 - 4*x**2",                -4,  4),
    ("V-shaped (linear)",      "abs(x)",                       -8,  8),
    ("Periodic (optical lat)", "5*sin(x)**2",                  -10, 10),
    ("Smoothed Coulomb",       "-1/sqrt(x**2 + 0.5)",          -8,  8),
    ("Asymmetric double well", "0.1*x**4 - x**2 + 0.3*x",     -6,  6),
]


def print_banner():
    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║         QM Solver — Custom Potential Explorer        ║")
    print("╠══════════════════════════════════════════════════════╣")
    print("║  Enter any V(x) formula using Python / numpy math    ║")
    print("║  Available: sin, cos, exp, sqrt, abs, tanh, pi, e    ║")
    print("║  numpy available as  np.*                            ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()


def print_examples():
    print("  Preset examples (enter the number to use one):")
    print()
    for i, (name, formula, xmin, xmax) in enumerate(EXAMPLES, 1):
        print(f"    [{i}]  {name:<28}  V(x) = {formula}")
    print()


def get_params():
    """Interactively ask for domain and number of states."""
    print()
    x_min = input("  x_min  (default -8) : ").strip() or "-8"
    x_max = input("  x_max  (default  8) : ").strip() or "8"
    N     = input("  grid points N (default 1000) : ").strip() or "1000"
    ns    = input("  number of states (default 6) : ").strip() or "6"
    return float(x_min), float(x_max), int(N), int(ns)


def run_solver(formula, x_min, x_max, N, num_states, show=True, save=None):
    """Build potential, solve, and plot."""
    print(f"\n  Solving:  V(x) = {formula}")
    print(f"  Domain:   [{x_min}, {x_max}]   N = {N}   states = {num_states}")

    try:
        V = custom_potential(formula)
    except ValueError as e:
        print(f"\n  ✗ Error building potential: {e}")
        return

    try:
        x, energies, psi = solve(V, x_min=x_min, x_max=x_max,
                                 N=N, num_states=num_states)
    except Exception as e:
        print(f"\n  ✗ Solver error: {e}")
        return

    print(f"\n  Energy levels:")
    print(f"  {'n':>4}  {'Eₙ':>12}")
    print(f"  {'─'*20}")
    for n, E in enumerate(energies):
        print(f"  {n:>4}  {E:>12.5f}")

    fig, _ = plot_summary(x, energies, psi, V,
                          title=f"V(x) = {formula}",
                          num_states=num_states,
                          save_path=save)
    if show:
        plt.show()

    return fig


def main():
    # ── if formula passed as CLI argument ─────────────────
    if len(sys.argv) > 1:
        formula = " ".join(sys.argv[1:])
        matplotlib.use('Agg') if not sys.stdout.isatty() else None
        run_solver(formula, -8, 8, 1000, 6, show=True)
        return

    # ── interactive mode ──────────────────────────────────
    print_banner()
    print_examples()

    while True:
        raw = input("  Enter formula (or number, or 'q' to quit):\n  > ").strip()

        if raw.lower() in ('q', 'quit', 'exit'):
            print("\n  Goodbye!\n")
            break

        if not raw:
            continue

        # Preset selected by number
        if raw.isdigit() and 1 <= int(raw) <= len(EXAMPLES):
            name, formula, x_min, x_max = EXAMPLES[int(raw) - 1]
            print(f"\n  Selected: {name}")
            print(f"  Formula:  {formula}")
            custom_params = input("  Customise domain/states? (y/n, default n): ").strip()
            if custom_params.lower() == 'y':
                x_min, x_max, N, ns = get_params()
            else:
                N, ns = 1000, 6
        else:
            formula = raw
            x_min, x_max, N, ns = get_params()

        run_solver(formula, x_min, x_max, N, ns, show=True)

        again = input("\n  Try another? (y/n, default y): ").strip()
        if again.lower() == 'n':
            print("\n  Goodbye!\n")
            break
        print()


if __name__ == '__main__':
    main()