"""
solver.py
---------
Numerical solver for the 1D time-independent Schrödinger equation:

    -ℏ²/2m · ψ''(x) + V(x)ψ(x) = Eψ(x)

Method: Finite Difference → Matrix Eigenvalue Problem
    Replace ψ''(x) with the 3-point stencil:
        ψ''(xᵢ) ≈ [ψᵢ₊₁ - 2ψᵢ + ψᵢ₋₁] / dx²

    This turns H into a real symmetric tridiagonal matrix,
    solved efficiently by numpy.linalg.eigh.

Conventions: natural units  ℏ = 1,  m = 1  (overridable)

Quick start:
    from solver import solve
    from potentials import harmonic_oscillator

    V = harmonic_oscillator(omega=1.0)
    x, energies, psi = solve(V, x_min=-8, x_max=8, N=1000, num_states=6)
"""

import numpy as np


# ─────────────────────────────────────────────────────────
#  Core: Build Hamiltonian
# ─────────────────────────────────────────────────────────
def build_hamiltonian(x, potential_fn, hbar=1.0, mass=1.0):
    """
    Construct the Hamiltonian matrix H = T + V.

    Kinetic energy T (tridiagonal):
    ─────────────────────────────────
    From the finite difference approximation of d²/dx²:

        T_ii       =  ℏ²/(m·dx²)      ← diagonal
        T_i,i±1    = -ℏ²/(2m·dx²)     ← off-diagonal

    Potential energy V (diagonal):
    ─────────────────────────────────
        V_ii = V(xᵢ)

    Parameters
    ----------
    x            : ndarray  spatial grid, shape (N,)
    potential_fn : callable V(x) -> ndarray, shape (N,)
    hbar         : float    ℏ (default 1.0)
    mass         : float    m (default 1.0)

    Returns
    -------
    H : ndarray, shape (N, N)  real symmetric Hamiltonian
    """
    N  = len(x)
    dx = x[1] - x[0]

    c = hbar**2 / (2.0 * mass * dx**2)   # common prefactor

    # Kinetic energy — tridiagonal
    main_diag =  np.full(N,    2.0 * c)  # ℏ²/(m·dx²)
    off_diag  =  np.full(N-1, -c)        # -ℏ²/(2m·dx²)

    T = (np.diag(main_diag)
       + np.diag(off_diag, k=1)
       + np.diag(off_diag, k=-1))

    # Potential energy — diagonal
    V_mat = np.diag(potential_fn(x))

    return T + V_mat


# ─────────────────────────────────────────────────────────
#  Core: Normalize
# ─────────────────────────────────────────────────────────
def normalize(psi, x):
    """
    Normalize wavefunction so that ∫|ψ(x)|² dx = 1.
    Uses the trapezoidal rule for numerical integration.

    Parameters
    ----------
    psi : ndarray  wavefunction, shape (N,)
    x   : ndarray  spatial grid,  shape (N,)

    Returns
    -------
    psi_norm : ndarray  normalized wavefunction, shape (N,)
    """
    norm = np.sqrt(np.trapezoid(psi**2, x))
    return psi / norm


# ─────────────────────────────────────────────────────────
#  Main solver
# ─────────────────────────────────────────────────────────
def solve(potential_fn, x_min=-10.0, x_max=10.0, N=1000,
          hbar=1.0, mass=1.0, num_states=10):
    """
    Solve the 1D time-independent Schrödinger equation.

    Hψ = Eψ    where H = T + V

    Parameters
    ----------
    potential_fn : callable
        V(x) -> ndarray.  Any function from potentials.py.
    x_min, x_max : float
        Spatial domain boundaries.
        Rule of thumb: extend well beyond the classically allowed region.
    N : int
        Number of grid points.  N=1000 is a good default.
        Higher N → more accuracy, but O(N²) memory for H.
    hbar : float
        Reduced Planck constant (default 1.0, natural units).
    mass : float
        Particle mass (default 1.0, natural units).
    num_states : int
        Number of lowest eigenstates to compute and return.

    Returns
    -------
    x : ndarray, shape (N,)
        Spatial grid.
    energies : ndarray, shape (num_states,)
        Energy eigenvalues E₀ ≤ E₁ ≤ E₂ ≤ ...
    psi : ndarray, shape (N, num_states)
        Normalized wavefunctions.  psi[:, n] is the n-th state.
        Columns are orthonormal: ∫ψₘ*(x)ψₙ(x)dx = δₘₙ

    Notes
    -----
    np.linalg.eigh is used (not eig) because H is real and symmetric.
    It is faster, more numerically stable, and guarantees real eigenvalues.
    """
    x = np.linspace(x_min, x_max, N)
    H = build_hamiltonian(x, potential_fn, hbar=hbar, mass=mass)

    # Solve eigenvalue problem — eigh returns values in ascending order
    energies, psi = np.linalg.eigh(H)

    # Keep only the lowest num_states
    energies = energies[:num_states]
    psi      = psi[:, :num_states]

    # Normalize each eigenstate
    for n in range(num_states):
        psi[:, n] = normalize(psi[:, n], x)

    return x, energies, psi


# ─────────────────────────────────────────────────────────
#  Validation: compare to analytical solutions
# ─────────────────────────────────────────────────────────
def validate(potential_name, energies, **params):
    """
    Compare numerical energies against known analytical solutions.
    Prints a formatted table showing numerical vs analytical values
    and percentage error for each eigenstate.

    Supported potentials
    --------------------
    'infinite_square_well'  — needs param L (well width)
    'harmonic_oscillator'   — needs param omega

    Parameters
    ----------
    potential_name : str
    energies       : ndarray   from solve()
    **params       : physical parameters of the potential

    Example
    -------
    validate('harmonic_oscillator', energies, omega=1.0)
    """
    hbar = params.get('hbar', 1.0)
    mass = params.get('mass', 1.0)

    print(f"\n{'═'*58}")
    print(f"  Validation → {potential_name}")
    print(f"{'═'*58}")
    print(f"  {'n':>4}  {'E_numerical':>14}  {'E_analytical':>14}  {'error %':>9}")
    print(f"{'─'*58}")

    if potential_name == 'infinite_square_well':
        L = params.get('L', 10.0)
        for n, E_num in enumerate(energies, start=1):
            E_ana = (n**2 * np.pi**2 * hbar**2) / (2.0 * mass * L**2)
            err   = abs(E_num - E_ana) / abs(E_ana) * 100
            print(f"  {n:>4}  {E_num:>14.6f}  {E_ana:>14.6f}  {err:>8.5f}%")

    elif potential_name == 'harmonic_oscillator':
        omega = params.get('omega', 1.0)
        for n, E_num in enumerate(energies):
            E_ana = hbar * omega * (n + 0.5)
            err   = abs(E_num - E_ana) / abs(E_ana) * 100
            print(f"  {n:>4}  {E_num:>14.6f}  {E_ana:>14.6f}  {err:>8.5f}%")

    else:
        print(f"  No analytical solution available for '{potential_name}'.")
        print(f"  Numerical energies:")
        for n, E in enumerate(energies):
            print(f"  {n:>4}  {E:>14.6f}")

    print(f"{'═'*58}\n")
