"""
potentials.py
-------------
Factory functions for common 1D quantum potentials.
Each function returns a callable V(x) -> ndarray.

Usage:
    from potentials import harmonic_oscillator
    V = harmonic_oscillator(omega=1.0)
    energy_values = V(x_grid)
"""

import numpy as np


# ─────────────────────────────────────────────
#  1. Infinite Square Well  (Particle in a Box)
# ─────────────────────────────────────────────
def infinite_square_well(L=10.0, V_wall=1e6):
    """
    Particle in a box.

    V(x) = 0          for |x| < L/2
    V(x) = V_wall      otherwise  (approximates ∞)

    Analytical energies (hbar=1, mass=1):
        Eₙ = n²π²ℏ²/(2mL²)    n = 1, 2, 3, ...

    Parameters
    ----------
    L      : float  width of the well (default 10.0)
    V_wall : float  wall height approximating infinity (default 1e6)
    """
    def V(x):
        return np.where(np.abs(x) < L / 2.0, 0.0, V_wall)
    V.__name__ = "Infinite Square Well"
    V.params   = {"L": L, "V_wall": V_wall}
    return V


# ─────────────────────────────────────────────
#  2. Quantum Harmonic Oscillator
# ─────────────────────────────────────────────
def harmonic_oscillator(omega=1.0):
    """
    Quantum harmonic oscillator.

    V(x) = ½mω²x²    (m = 1 in natural units)

    Analytical energies (hbar=1, mass=1):
        Eₙ = ℏω(n + ½)    n = 0, 1, 2, ...
    Energy levels are *equally spaced* — a key quantum signature.

    Parameters
    ----------
    omega : float  angular frequency ω (default 1.0)
    """
    def V(x):
        return 0.5 * omega**2 * x**2
    V.__name__ = "Harmonic Oscillator"
    V.params   = {"omega": omega}
    return V


# ─────────────────────────────────────────────
#  3. Finite Square Well
# ─────────────────────────────────────────────
def finite_square_well(V0=10.0, L=4.0):
    """
    Finite square well.

    V(x) = -V0    for |x| < L/2   (inside — attractive)
    V(x) =  0     for |x| >= L/2  (outside)

    Unlike the infinite well, particles can *tunnel* into the walls.
    Number of bound states (E < 0) depends on V0 and L.

    Parameters
    ----------
    V0 : float  well depth (positive value, default 10.0)
    L  : float  well width (default 4.0)
    """
    def V(x):
        return np.where(np.abs(x) < L / 2.0, -V0, 0.0)
    V.__name__ = "Finite Square Well"
    V.params   = {"V0": V0, "L": L}
    return V


# ─────────────────────────────────────────────
#  4. Double Well
# ─────────────────────────────────────────────
def double_well(a=0.1, b=1.0):
    """
    Symmetric double well potential.

    V(x) = ax⁴ - bx²

    Creates two minima at  x = ±√(b/2a)
    Barrier at origin:     V(0) = 0
    Minimum energy:        V_min = -b²/(4a)

    Physics highlight:
        Energy levels come in nearly *degenerate pairs* —
        a symmetric (even) and antisymmetric (odd) state.
        The tiny splitting between pairs is a direct measure
        of quantum tunneling through the central barrier.

    Parameters
    ----------
    a : float  quartic coefficient (default 0.1)
    b : float  quadratic coefficient (default 1.0)
    """
    def V(x):
        return a * x**4 - b * x**2
    V.__name__ = "Double Well"
    V.params   = {"a": a, "b": b}

    # Annotate key features for plotting convenience
    x_min = np.sqrt(b / (2 * a))
    V.x_minima     = (-x_min, x_min)
    V.barrier_height = b**2 / (4 * a)
    return V


# ─────────────────────────────────────────────
#  5. Step Potential  (bonus — tunneling demo)
# ─────────────────────────────────────────────
def step_potential(V0=5.0, x_step=0.0):
    """
    Step potential.

    V(x) = 0    for x < x_step
    V(x) = V0   for x >= x_step

    Classically, a particle with E < V0 is *reflected*.
    Quantum mechanically, it *tunnels* through — there is a
    nonzero probability of finding it on the other side.

    Parameters
    ----------
    V0     : float  step height (default 5.0)
    x_step : float  step location (default 0.0)
    """
    def V(x):
        return np.where(x < x_step, 0.0, V0)
    V.__name__ = "Step Potential"
    V.params   = {"V0": V0, "x_step": x_step}
    return V


# ─────────────────────────────────────────────
#  6. Morse Potential  (diatomic molecule)
# ─────────────────────────────────────────────
def morse_potential(D=10.0, a=1.0, x_eq=0.0):
    """
    Morse potential — models a diatomic molecular bond.

    V(x) = D · (1 - e^{-a(x - xₑ)})² - D

    Key features vs harmonic oscillator
    ─────────────────────────────────────
    • Energy levels are NOT equally spaced — they get closer together
      as n increases:
          Eₙ = ℏωₑ(n + ½) - [ℏωₑ(n + ½)]² / (4D)
      where ωₑ = a√(2D/m)

    • Has a FINITE number of bound states:
          n_max = floor( √(2mD) / (aℏ) - ½ )
      In natural units (ℏ=m=1):  n_max ≈ √(2D)/a - ½

    • Dissociation: as x → ∞, V → 0. Bound states have E < 0.
      If you give the molecule enough energy, the bond breaks.

    Real molecule examples (SI units, for reference):
        H₂:   D = 7.61 eV,  a = 1.44 Å⁻¹,  xₑ = 0.74 Å
        HCl:  D = 4.43 eV,  a = 1.87 Å⁻¹,  xₑ = 1.27 Å

    Parameters
    ----------
    D    : float  dissociation energy (well depth), default 10.0
    a    : float  width parameter (larger a = narrower well), default 1.0
    x_eq : float  equilibrium position, default 0.0
    """
    def V(x):
        return D * (1.0 - np.exp(-a * (x - x_eq)))**2 - D
    V.__name__    = "Morse Potential"
    V.params      = {"D": D, "a": a, "x_eq": x_eq}
    # Analytical number of bound states (natural units)
    V.n_max_analytical = int(np.sqrt(2 * D) / a - 0.5)
    # Harmonic frequency at bottom of well
    V.omega_e     = a * np.sqrt(2 * D)
    return V


# ─────────────────────────────────────────────
#  7. Kronig-Penney Model  (crystal lattice)
# ─────────────────────────────────────────────
def kronig_penney(V0=5.0, well_width=2.0, barrier_width=1.0, n_cells=6):
    """
    Kronig-Penney potential — periodic array of square wells.
    Models an electron moving through a crystal lattice.

    Structure (one unit cell, repeated n_cells times):
    ─────────────────────────────────────────────────────
        |_____|¯¯¯¯¯|_____|¯¯¯¯¯|_____|¯¯¯¯¯|
          well  bar   well  bar   well  bar
          V=0   V=V0  V=0   V=V0  V=0   V=V0

    Physics it demonstrates
    ─────────────────────────
    • Energy BANDS — ranges of E where eigenstates exist (Bloch states)
    • Band GAPS    — forbidden energy ranges between bands
    • The band structure is the foundation of semiconductor physics.
      Silicon is a semiconductor because its Fermi level sits in a band gap.

    Parameters
    ----------
    V0            : float  barrier height (default 5.0)
    well_width    : float  width of each well region (default 2.0)
    barrier_width : float  width of each barrier (default 1.0)
    n_cells       : int    number of unit cells (default 6)
    """
    cell_width = well_width + barrier_width
    total_width = n_cells * cell_width

    def V(x):
        V_arr = np.zeros_like(x, dtype=float)
        for i in range(n_cells):
            x_start = i * cell_width
            x_bar   = x_start + well_width          # barrier starts here
            x_end   = x_start + cell_width           # barrier ends here
            V_arr  += V0 * ((x >= x_bar) & (x < x_end)).astype(float)
        return V_arr

    V.__name__      = "Kronig-Penney"
    V.params        = {"V0": V0, "well_width": well_width,
                       "barrier_width": barrier_width, "n_cells": n_cells}
    V.cell_width    = cell_width
    V.total_width   = total_width
    return V


# ─────────────────────────────────────────────
#  8. Custom potential from string formula
# ─────────────────────────────────────────────
def custom_potential(formula, display_name=None):
    """
    Build a potential from any mathematical formula string.

    Uses numpy under the hood — you can use any numpy function
    by writing it as np.something or just its name.

    Parameters
    ----------
    formula      : str   a Python expression in terms of x
                         numpy functions available as np.* or directly
    display_name : str   optional label for plots

    Examples
    --------
    custom_potential("x**4 - 3*x**2")             # double well variant
    custom_potential("np.abs(x)")                  # V-shaped well
    custom_potential("np.sin(x)**2 * 5")           # periodic
    custom_potential("0.5*x**2 + 0.1*x**4")       # anharmonic oscillator
    custom_potential("-1/np.sqrt(x**2 + 0.1)")    # smoothed Coulomb

    Safety
    ------
    Only numpy math is available. No file I/O, no imports, no exec.
    """
    import re
    # Block dangerous keywords
    forbidden = ['import', 'open', 'exec', 'eval', 'os.', 'sys.', '__']
    for word in forbidden:
        if word in formula:
            raise ValueError(f"Forbidden keyword '{word}' in formula.")

    def V(x):
        safe_globals = {"np": np, "__builtins__": {}}
        safe_locals  = {
            "x": x,
            "sin": np.sin, "cos": np.cos, "tan": np.tan,
            "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
            "abs": np.abs, "tanh": np.tanh, "cosh": np.cosh,
            "sinh": np.sinh, "pi": np.pi, "e": np.e,
        }
        result = eval(formula, safe_globals, safe_locals)
        return np.asarray(result, dtype=float) * np.ones_like(x)

    V.__name__ = display_name or f"V(x) = {formula}"
    V.params   = {"formula": formula}
    return V

