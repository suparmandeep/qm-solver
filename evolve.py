"""
evolve.py
---------
Time evolution of quantum states using the exact spectral method.

Theory
------
Once we have eigenstates {φₙ} and eigenvalues {Eₙ} from solver.py,
ANY initial state ψ(x,0) can be expanded in the energy basis:

    ψ(x,0) = Σₙ cₙ φₙ(x)       cₙ = ⟨φₙ|ψ(x,0)⟩ = ∫φₙ*(x) ψ(x,0) dx

The time-dependent Schrödinger equation then gives the exact solution:

    ψ(x,t) = Σₙ cₙ e^{-iEₙt/ℏ} φₙ(x)

No approximation beyond our finite grid — this is numerically exact.

Key insight: only the *phase* of each component rotates in time.
The probability of measuring energy Eₙ — which is |cₙ|² — never changes.
This is conservation of energy.

Functions
---------
gaussian_packet          build a displaced Gaussian initial state
expand_in_eigenbasis     project ψ₀ onto eigenstates → coefficients cₙ
time_evolve_state        evolve ψ₀ forward to time t
expectation_x            ⟨x⟩(t)  — mean position
expectation_x2           ⟨x²⟩(t) — used for computing uncertainty Δx
tunneling_time           τ = πℏ/ΔE for the double well
run_time_series          evolve over many time steps, return full trajectory
"""

import numpy as np


# ─────────────────────────────────────────────────────────
#  Initial state builders
# ─────────────────────────────────────────────────────────

def gaussian_packet(x, x0=0.0, sigma=1.0, k0=0.0):
    """
    Normalised Gaussian wavepacket.

        ψ(x) = (πσ²)^{-1/4} · exp[-(x-x₀)²/(2σ²)] · exp(ik₀x)

    Parameters
    ----------
    x     : ndarray   spatial grid
    x0    : float     centre position  (default 0)
    sigma : float     width / spatial spread  (default 1)
    k0    : float     initial momentum  (default 0, packet at rest)

    Notes
    -----
    For the harmonic oscillator (ω=1, m=1, ℏ=1), setting sigma = 1.0
    gives a *coherent state* — the packet oscillates without spreading.
    Any other sigma causes the packet to breathe (expand and contract).
    """
    envelope = np.exp(-(x - x0)**2 / (2 * sigma**2))
    phase    = np.exp(1j * k0 * x)
    psi      = envelope * phase
    # normalise with trapezoidal rule
    norm     = np.sqrt(np.trapezoid(np.abs(psi)**2, x))
    return psi / norm


def left_well_state(psi_eigenstates):
    """
    Build the state localised in the LEFT well of the double well.

    This is the superposition (ψ₀ + ψ₁)/√2, where:
      ψ₀ is the symmetric (even)  ground state
      ψ₁ is the antisymmetric (odd) first excited state

    Starting from this state, the particle will tunnel to the right
    well and back, oscillating with period τ = πℏ/ΔE.

    Parameters
    ----------
    psi_eigenstates : ndarray, shape (N, num_states)
                      output of solver.solve()
    Returns
    -------
    psi_left : ndarray, shape (N,)  complex-valued initial state
    """
    psi0 = psi_eigenstates[:, 0].astype(complex)
    psi1 = psi_eigenstates[:, 1].astype(complex)
    return (psi0 + psi1) / np.sqrt(2)


def right_well_state(psi_eigenstates):
    """
    Build the state localised in the RIGHT well: (ψ₀ - ψ₁)/√2
    """
    psi0 = psi_eigenstates[:, 0].astype(complex)
    psi1 = psi_eigenstates[:, 1].astype(complex)
    return (psi0 - psi1) / np.sqrt(2)


# ─────────────────────────────────────────────────────────
#  Core: expand initial state in eigenbasis
# ─────────────────────────────────────────────────────────

def expand_in_eigenbasis(psi_init, psi_eigenstates, x):
    """
    Project ψ(x,0) onto the energy eigenstates to get coefficients cₙ.

        cₙ = ⟨φₙ|ψ₀⟩ = ∫ φₙ*(x) · ψ₀(x) dx

    Parameters
    ----------
    psi_init        : ndarray, shape (N,)          initial state (complex)
    psi_eigenstates : ndarray, shape (N, M)         eigenstates from solver
    x               : ndarray, shape (N,)           spatial grid

    Returns
    -------
    coeffs : ndarray, shape (M,)   complex coefficients cₙ

    Note: Σ|cₙ|² = 1 (completeness / normalisation check)
    """
    num_states = psi_eigenstates.shape[1]
    coeffs = np.zeros(num_states, dtype=complex)

    for n in range(num_states):
        phi_n    = psi_eigenstates[:, n].astype(complex)
        coeffs[n] = np.trapezoid(np.conj(phi_n) * psi_init, x)

    return coeffs


# ─────────────────────────────────────────────────────────
#  Core: time evolution
# ─────────────────────────────────────────────────────────

def time_evolve_state(coeffs, energies, psi_eigenstates, t, hbar=1.0):
    """
    Compute the wavefunction at time t using the spectral decomposition.

        ψ(x,t) = Σₙ cₙ · e^{-iEₙt/ℏ} · φₙ(x)

    Parameters
    ----------
    coeffs          : ndarray, shape (M,)          expansion coefficients
    energies        : ndarray, shape (M,)          energy eigenvalues
    psi_eigenstates : ndarray, shape (N, M)         eigenstates
    t               : float                         time
    hbar            : float                         ℏ (default 1.0)

    Returns
    -------
    psi_t : ndarray, shape (N,)  complex wavefunction at time t
    """
    # Each eigenstate picks up a time-dependent phase e^{-iEₙt/ℏ}
    phases = np.exp(-1j * energies * t / hbar)           # shape (M,)
    # Weighted sum over all eigenstates
    psi_t  = psi_eigenstates.astype(complex) @ (coeffs * phases)  # shape (N,)
    return psi_t


# ─────────────────────────────────────────────────────────
#  Observables
# ─────────────────────────────────────────────────────────

def expectation_x(psi_t, x):
    """
    Mean position ⟨x⟩ = ∫ ψ*(x,t) · x · ψ(x,t) dx = ∫ x |ψ|² dx
    """
    prob = np.abs(psi_t)**2
    return np.trapezoid(x * prob, x)


def expectation_x2(psi_t, x):
    """
    ⟨x²⟩ = ∫ x² |ψ|² dx
    Used to compute position uncertainty: Δx = sqrt(⟨x²⟩ - ⟨x⟩²)
    """
    prob = np.abs(psi_t)**2
    return np.trapezoid(x**2 * prob, x)


def position_uncertainty(psi_t, x):
    """
    Position uncertainty Δx = √(⟨x²⟩ - ⟨x⟩²)
    For a coherent state in a harmonic oscillator, Δx stays constant.
    For a non-coherent Gaussian, Δx oscillates — the packet breathes.
    """
    x2  = expectation_x2(psi_t, x)
    xav = expectation_x(psi_t, x)
    return np.sqrt(max(x2 - xav**2, 0.0))


def norm_check(psi_t, x):
    """
    ∫|ψ(x,t)|² dx — should stay = 1 for all t (unitarity check).
    """
    return np.trapezoid(np.abs(psi_t)**2, x)


# ─────────────────────────────────────────────────────────
#  Double well: tunneling time
# ─────────────────────────────────────────────────────────

def tunneling_time(energies, hbar=1.0):
    """
    Tunneling oscillation period for a double well.

        τ = πℏ / ΔE      where ΔE = E₁ − E₀

    Physical meaning:
        Starting in the left well at t=0, the particle is fully
        in the RIGHT well at t = τ/2, and back at t = τ.

    This is exactly the ammonia inversion period in the NH₃ molecule.

    Parameters
    ----------
    energies : ndarray   energy eigenvalues from solver
    hbar     : float     ℏ (default 1.0)

    Returns
    -------
    tau    : float   full oscillation period
    delta_E: float   tunnel splitting E₁ - E₀
    """
    delta_E = energies[1] - energies[0]
    tau     = np.pi * hbar / delta_E
    return tau, delta_E


# ─────────────────────────────────────────────────────────
#  Run full time series
# ─────────────────────────────────────────────────────────

def run_time_series(psi_init, energies, psi_eigenstates, x,
                    t_max, num_frames=200, hbar=1.0):
    """
    Evolve ψ(x,0) over [0, t_max] and record the trajectory.

    Parameters
    ----------
    psi_init        : ndarray, shape (N,)   initial state (complex)
    energies        : ndarray, shape (M,)   eigenvalues
    psi_eigenstates : ndarray, shape (N,M)  eigenstates
    x               : ndarray, shape (N,)   spatial grid
    t_max           : float                 end time
    num_frames      : int                   number of time steps to record
    hbar            : float                 ℏ

    Returns
    -------
    times        : ndarray, shape (num_frames,)      time values
    prob_traj    : ndarray, shape (N, num_frames)    |ψ(x,t)|² at each frame
    mean_x_traj  : ndarray, shape (num_frames,)      ⟨x⟩(t)
    delta_x_traj : ndarray, shape (num_frames,)      Δx(t)
    """
    coeffs = expand_in_eigenbasis(psi_init, psi_eigenstates, x)
    times  = np.linspace(0, t_max, num_frames)

    prob_traj    = np.zeros((len(x), num_frames))
    mean_x_traj  = np.zeros(num_frames)
    delta_x_traj = np.zeros(num_frames)

    for i, t in enumerate(times):
        psi_t              = time_evolve_state(coeffs, energies, psi_eigenstates, t, hbar)
        prob_traj[:, i]    = np.abs(psi_t)**2
        mean_x_traj[i]     = expectation_x(psi_t, x)
        delta_x_traj[i]    = position_uncertainty(psi_t, x)

    return times, prob_traj, mean_x_traj, delta_x_traj