"""
build_notebook.py
-----------------
Generates QM_Solver_Tutorial.ipynb programmatically.
Run with:
    python build_notebook.py
"""

import nbformat as nbf
import json

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python",
        "version": "3.10.0"
    }
}

cells = []

def md(text):
    return nbf.v4.new_markdown_cell(text)

def code(text):
    return nbf.v4.new_code_cell(text)


# ── Title ──────────────────────────────────────────────────────────────────
cells.append(md("""# ⚛️ Quantum Mechanics Numerical Solver
### IISER Kolkata — Summer Project 2026

This notebook walks through solving the **1D time-independent Schrödinger equation** numerically, building up from scratch to animations and real molecular potentials.

$$-\\frac{\\hbar^2}{2m}\\frac{d^2\\psi}{dx^2} + V(x)\\psi(x) = E\\psi(x)$$

**What you'll cover:**
- How a differential equation becomes a matrix problem  
- Energy levels and wavefunctions for 6 potentials  
- Time evolution and quantum tunneling  
- Real molecular physics (Morse potential)  
- Crystal band structure (Kronig-Penney)  
- Interactive sliders to explore parameters live
"""))


# ── Setup ──────────────────────────────────────────────────────────────────
cells.append(md("## 0. Setup"))

cells.append(code("""%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['figure.dpi'] = 120
matplotlib.rcParams['figure.facecolor'] = 'white'

# Import our modules
from solver     import solve, validate
from potentials import (infinite_square_well, harmonic_oscillator,
                        finite_square_well, double_well,
                        morse_potential, kronig_penney, custom_potential)
from visualize  import plot_summary, plot_wavefunctions, plot_probability
from evolve     import (gaussian_packet, left_well_state, run_time_series,
                        tunneling_time)

print("✓ All modules loaded")
print(f"  NumPy      {np.__version__}")
print(f"  Matplotlib {matplotlib.__version__}")
"""))


# ── Section 1 ──────────────────────────────────────────────────────────────
cells.append(md("""---
## 1. The Method: Finite Differences

The key idea is to **discretize** the spatial domain into N grid points:

$$x_0, x_1, x_2, \\ldots, x_{N-1} \\quad \\text{with spacing } dx = \\frac{x_{max}-x_{min}}{N-1}$$

The second derivative becomes a matrix operation:

$$\\psi''(x_i) \\approx \\frac{\\psi_{i+1} - 2\\psi_i + \\psi_{i-1}}{dx^2}$$

This turns the Schrödinger equation into:

$$H\\vec{\\psi} = E\\vec{\\psi}$$

where $H$ is a **real symmetric tridiagonal matrix** — solved instantly by `numpy.linalg.eigh`.
"""))

cells.append(code("""# Let's see what the Hamiltonian matrix looks like for a tiny grid
from solver import build_hamiltonian

x_tiny = np.linspace(-3, 3, 8)
V_tiny = harmonic_oscillator(omega=1.0)
H_tiny = build_hamiltonian(x_tiny, V_tiny)

print("Hamiltonian matrix (8x8 grid, harmonic oscillator):")
print("(tridiagonal kinetic T  +  diagonal potential V)")
print()
np.set_printoptions(precision=2, suppress=True)
print(H_tiny)
"""))


# ── Section 2 ──────────────────────────────────────────────────────────────
cells.append(md("""---
## 2. Particle in a Box (Infinite Square Well)

$$V(x) = 0 \\text{ (inside)}, \\quad V(x) = \\infty \\text{ (outside)}$$

**Analytical solution:**
$$E_n = \\frac{n^2 \\pi^2 \\hbar^2}{2mL^2}, \\quad n = 1, 2, 3, \\ldots$$

Energy grows as $n^2$ — second level is 4× the first, third is 9×.
"""))

cells.append(code("""L = 10.0
V = infinite_square_well(L=L)
x, En, psi = solve(V, x_min=-6, x_max=6, N=1000, num_states=6)

# Validate against analytical solution
validate('infinite_square_well', En, L=L)
"""))

cells.append(code("""plot_summary(x, En, psi, V,
            title=f"Particle in a Box  (L = {L})",
            num_states=6)
plt.show()
"""))


# ── Section 3 ──────────────────────────────────────────────────────────────
cells.append(md("""---
## 3. Quantum Harmonic Oscillator

$$V(x) = \\frac{1}{2}m\\omega^2 x^2$$

**Analytical solution:**
$$E_n = \\hbar\\omega\\left(n + \\frac{1}{2}\\right), \\quad n = 0, 1, 2, \\ldots$$

Two key features:
- **Equally spaced** energy levels (spacing = $\\hbar\\omega$)
- **Zero-point energy** $E_0 = \\hbar\\omega/2 \\neq 0$ — the particle can never be at rest (Heisenberg uncertainty principle)
"""))

cells.append(code("""omega = 1.0
V = harmonic_oscillator(omega=omega)
x, En, psi = solve(V, x_min=-8, x_max=8, N=1000, num_states=8)

validate('harmonic_oscillator', En, omega=omega)
"""))

cells.append(code("""fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Wavefunctions
ax = axes[0]
V_vals = V(x)
ax.plot(x, np.clip(V_vals, -1, En[7]+1), 'k-', lw=2, label='V(x)')
colors = plt.cm.plasma(np.linspace(0.1, 0.85, 8))
sp = (En[7] - En[0]) / 7
for i in range(8):
    E = En[i]; c = colors[i]
    ps = psi[:, i] / (np.max(np.abs(psi[:, i])) or 1) * sp * 0.4 + E
    ax.axhline(E, color=c, lw=0.8, ls='--', alpha=0.5)
    ax.plot(x, ps, color=c, lw=1.6)
    ax.fill_between(x, ps, E, where=(ps>=E), alpha=0.25, color=c)
    ax.fill_between(x, ps, E, where=(ps<E),  alpha=0.12, color=c)
ax.set_title('Wavefunctions ψₙ(x)', fontsize=11)
ax.set_xlabel('x'); ax.set_ylabel('Energy')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

# Energy level spacing — should be constant = ω
ax = axes[1]
spacings = np.diff(En)
ax.bar(range(len(spacings)), spacings, color=colors[1:], alpha=0.8)
ax.axhline(omega, color='black', lw=1.5, linestyle='--', label=f'ω = {omega}  (analytical)')
ax.set_xlabel('n  (lower level)', fontsize=11)
ax.set_ylabel('Eₙ₊₁ − Eₙ  (level spacing)', fontsize=11)
ax.set_title('Equally Spaced Levels — Hallmark of HO', fontsize=11)
ax.legend(); ax.set_ylim(0, 1.5)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

plt.suptitle('Quantum Harmonic Oscillator', fontsize=13)
plt.tight_layout()
plt.show()
"""))


# ── Section 4 ──────────────────────────────────────────────────────────────
cells.append(md("""---
## 4. Finite Square Well — Quantum Tunneling into Walls

$$V(x) = -V_0 \\text{ (inside)}, \\quad V(x) = 0 \\text{ (outside)}$$

Unlike the infinite well, wavefunctions **don't die at the boundary** — they decay exponentially into the classically forbidden region. This is quantum tunneling.

A particle with $E < 0$ is bound, but has a nonzero probability of being found *outside* the well.
"""))

cells.append(code("""V = finite_square_well(V0=10.0, L=4.0)
x, En, psi = solve(V, x_min=-10, x_max=10, N=1000, num_states=6)

bound = En < 0
print(f"Bound states (E < 0): {np.sum(bound)}")
for n, E in enumerate(En):
    tag = ' ← bound' if E < 0 else ' ← unbound'
    print(f"  E{n} = {E:.4f}{tag}")
"""))

cells.append(code("""plot_summary(x, En[:6], psi[:, :6], V,
            title="Finite Square Well  (V₀=10, L=4)\\nNotice wavefunctions leaking into walls",
            num_states=6)
plt.show()
"""))


# ── Section 5 ──────────────────────────────────────────────────────────────
cells.append(md("""---
## 5. Double Well — Tunneling Between Wells

$$V(x) = ax^4 - bx^2$$

This creates two minima. Classically, a particle in one well stays there forever.

**Quantum mechanically**, the wavefunction leaks through the barrier. Energy levels come in **near-degenerate pairs** — a symmetric and antisymmetric state. The energy splitting between the pair:

$$\\Delta E = E_1 - E_0$$

directly gives the **tunneling time**:

$$\\tau = \\frac{\\pi\\hbar}{\\Delta E}$$

This is the mechanism behind the **ammonia clock** — NH₃ inverts 24 billion times per second.
"""))

cells.append(code("""V = double_well(a=0.1, b=1.0)
x, En, psi = solve(V, x_min=-8, x_max=8, N=1000, num_states=8)

print("Energy levels (look for near-degenerate pairs):")
print(f"  {'n':>3}  {'Energy':>10}  {'Splitting':>12}")
print("  " + "─"*32)
for i in range(0, 8, 2):
    if i+1 < len(En):
        split = En[i+1] - En[i]
        tau   = np.pi / split
        print(f"  {i:>3}  {En[i]:>10.5f}  {split:>10.5f}  τ={tau:.1f}")
        print(f"  {i+1:>3}  {En[i+1]:>10.5f}")
"""))

cells.append(code("""plot_summary(x, En[:6], psi[:, :6], V,
            title="Double Well  V(x) = 0.1x⁴ − x²\\nNear-degenerate pairs from tunneling",
            num_states=6)
plt.show()
"""))


# ── Section 6 ──────────────────────────────────────────────────────────────
cells.append(md("""---
## 6. Time Evolution — Watching Quantum Mechanics in Motion

Once we have eigenstates $\\{\\phi_n\\}$ and eigenvalues $\\{E_n\\}$, the exact time evolution is:

$$\\psi(x,t) = \\sum_n c_n \\, e^{-iE_n t/\\hbar} \\, \\phi_n(x)$$

where $c_n = \\langle\\phi_n|\\psi(x,0)\\rangle$.

**Key insight**: only the *phase* rotates — $|c_n|^2$ never changes (energy conservation).

### 6a. Coherent State in Harmonic Oscillator
A Gaussian displaced to $x_0=3$ with $\\sigma=1$ is a **coherent state** — it oscillates without spreading, exactly like a classical pendulum.
"""))

cells.append(code("""omega = 1.0
V = harmonic_oscillator(omega=omega)
x, En, psi = solve(V, x_min=-8, x_max=8, N=1000, num_states=30)

psi0 = gaussian_packet(x, x0=3.0, sigma=1.0)
T_classical = 2 * np.pi / omega

times, prob_traj, mean_x, delta_x = run_time_series(
    psi0, En, psi, x, t_max=2*T_classical, num_frames=300
)

fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)

ax = axes[0]
ax.plot(times, mean_x, lw=2, color=plt.cm.plasma(0.65), label='⟨x⟩(t) numerical')
ax.plot(times, 3*np.cos(omega*times), 'k--', lw=1.3, label='x₀cos(ωt) analytical')
ax.set_ylabel('⟨x⟩'); ax.legend(fontsize=9)
ax.set_title('Coherent state oscillates like a classical pendulum', fontsize=10)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.grid(True, ls='--', alpha=0.25)

ax = axes[1]
ax.plot(times, delta_x, lw=2, color=plt.cm.plasma(0.20), label='Δx(t) numerical')
ax.axhline(1/np.sqrt(2), color='k', lw=1.3, ls='--', label='1/√2 (constant — coherent state)')
ax.set_xlabel('Time  t'); ax.set_ylabel('Δx')
ax.set_title('Position uncertainty stays constant — packet never spreads', fontsize=10)
ax.legend(fontsize=9)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.grid(True, ls='--', alpha=0.25)

plt.tight_layout()
plt.show()
"""))

cells.append(md("""### 6b. Quantum Tunneling in Double Well

Starting in the left well, we watch the particle tunnel through the barrier and back.
"""))

cells.append(code("""V_dw = double_well(a=0.1, b=1.0)
x, En_dw, psi_dw = solve(V_dw, x_min=-8, x_max=8, N=1000, num_states=20)

tau, delta_E = tunneling_time(En_dw)
print(f"Tunnel splitting  ΔE = {delta_E:.5f}")
print(f"Tunneling period  τ  = {tau:.2f}")
print(f"(particle starts in left well, fully tunnels to right in τ/2 = {tau/2:.2f})")
"""))

cells.append(code("""psi0_left = left_well_state(psi_dw)
times_dw, prob_dw, mean_x_dw, _ = run_time_series(
    psi0_left, En_dw, psi_dw, x, t_max=2.5*tau, num_frames=400
)

left_mask  = x < 0
right_mask = x >= 0
P_left  = np.trapezoid(prob_dw[left_mask,  :], x[left_mask],  axis=0)
P_right = np.trapezoid(prob_dw[right_mask, :], x[right_mask], axis=0)

fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
c0 = plt.cm.plasma(0.20); c1 = plt.cm.plasma(0.65)

ax = axes[0]
ax.plot(times_dw, P_left,  color=c0, lw=2, label='P(left well)')
ax.plot(times_dw, P_right, color=c1, lw=2, label='P(right well)')
ax.axhline(0.5, color='gray', lw=0.8, ls=':')
for k in range(1, 6):
    ax.axvline(k*tau/2, color='gray', lw=0.7, ls='--', alpha=0.4)
ax.set_ylabel('Probability'); ax.set_ylim(-0.05, 1.05)
ax.set_title(f'Quantum Tunneling   τ = {tau:.1f},  ΔE = {delta_E:.4f}', fontsize=11)
ax.legend(fontsize=9)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.grid(True, ls='--', alpha=0.25)

ax = axes[1]
ax.plot(times_dw, mean_x_dw, color=plt.cm.plasma(0.45), lw=2, label='⟨x⟩(t)')
ax.axhline(0, color='gray', lw=0.7)
ax.set_xlabel('Time  t'); ax.set_ylabel('⟨x⟩')
ax.legend(fontsize=9)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.grid(True, ls='--', alpha=0.25)

plt.tight_layout()
plt.show()
"""))


# ── Section 7 ──────────────────────────────────────────────────────────────
cells.append(md("""---
## 7. Morse Potential — Real Diatomic Molecules

$$V(x) = D\\left(1 - e^{-a(x-x_e)}\\right)^2 - D$$

This models a real chemical bond (H₂, HCl, CO).

Key differences from harmonic oscillator:
- Energy levels **get closer together** as $n$ increases (anharmonicity)
- **Finite** number of bound states — molecule can dissociate
- Asymmetric: steep repulsion on left, flat dissociation on right
"""))

cells.append(code("""D, a = 10.0, 1.0
V = morse_potential(D=D, a=a, x_eq=0.0)
x, En, psi = solve(V, x_min=-3, x_max=12, N=1200, num_states=20)

En_bound = En[En < 0]
psi_bound = psi[:, :len(En_bound)]

print(f"Dissociation energy D = {D}")
print(f"Width parameter    a  = {a}")
print(f"ωₑ                    = {V.omega_e:.4f}")
print(f"Bound states (analytical): {V.n_max_analytical + 1}")
print(f"Bound states (numerical):  {len(En_bound)}")
print()
print("Energy levels and spacing:")
for n in range(len(En_bound)):
    sp = f"  spacing={En_bound[n]-En_bound[n-1]:.3f}" if n > 0 else ""
    print(f"  E{n} = {En_bound[n]:.4f}{sp}")
"""))

cells.append(code("""plot_summary(x, En_bound, psi_bound, V,
            title=f"Morse Potential  (D={D}, a={a})\\n"
                  f"Anharmonic — levels get closer as n increases",
            num_states=len(En_bound))
plt.show()
"""))


# ── Section 8 ──────────────────────────────────────────────────────────────
cells.append(md("""---
## 8. Kronig-Penney — Crystal Band Structure

A periodic array of square wells models an electron in a crystal lattice:

$$V(x) = \\begin{cases} 0 & \\text{inside well} \\\\ V_0 & \\text{inside barrier} \\end{cases} \\quad \\text{(repeating)}$$

This produces **energy bands** (allowed) and **band gaps** (forbidden) — the foundation of semiconductor physics. Silicon is a semiconductor because its highest filled electron band is separated from the next empty band by a gap of ~1.1 eV.
"""))

cells.append(code("""V_kp = kronig_penney(V0=5.0, well_width=2.0, barrier_width=1.0, n_cells=6)
x_kp, En_kp, psi_kp = solve(V_kp, x_min=0, x_max=V_kp.total_width,
                             N=1200, num_states=18)

# Find band gaps: large jumps in energy spacing
gaps     = np.diff(En_kp[:18])
thresh   = np.mean(gaps) * 1.8
gap_idx  = np.where(gaps > thresh)[0]

print("Energy levels with band gap markers:")
for n, E in enumerate(En_kp[:18]):
    tag = f"  ← GAP above (ΔE={gaps[n]:.2f})" if n < 17 and gaps[n] > thresh else ""
    print(f"  E{n:>2} = {E:.3f}{tag}")
"""))

cells.append(code("""fig, ax = plt.subplots(figsize=(13, 6))
V_vals = V_kp(x_kp)
ax.plot(x_kp, V_vals, color='#1a1a2e', lw=1.8, zorder=6)
ax.fill_between(x_kp, V_vals, -0.5, alpha=0.08, color='#1a1a2e')

colors_kp = plt.cm.plasma(np.linspace(0.10, 0.82, 12))
sp = (En_kp[11] - En_kp[0]) / 11

for i in range(12):
    E   = En_kp[i]; c = colors_kp[i]
    ps  = psi_kp[:, i]
    amp = np.max(np.abs(ps)) or 1
    ps_s = ps / amp * sp * 0.38 + E
    base = np.full_like(x_kp, E)
    ax.axhline(E, color=c, lw=0.8, ls='--', alpha=0.4)
    ax.plot(x_kp, ps_s, color=c, lw=1.3)
    ax.fill_between(x_kp, ps_s, base, where=(ps_s>=base), alpha=0.20, color=c)
    ax.fill_between(x_kp, ps_s, base, where=(ps_s<base),  alpha=0.10, color=c)

# Shade band gaps
for idx in gap_idx:
    ax.axhspan(En_kp[idx]+0.05, En_kp[idx+1]-0.05,
               alpha=0.12, color='red')
    ax.text(V_kp.total_width + 0.2,
            (En_kp[idx] + En_kp[idx+1]) / 2,
            f'Gap\nΔE={gaps[idx]:.2f}',
            va='center', ha='left', fontsize=8, color='#cc0000')

ax.set_title('Kronig-Penney Model — Bloch States in a Crystal Lattice\n'
             'Red regions = band gaps (forbidden energies)', fontsize=11)
ax.set_xlabel('x  (position in crystal)'); ax.set_ylabel('Energy')
ax.set_xlim(-0.5, V_kp.total_width + 3)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.grid(ls='--', alpha=0.18)
plt.tight_layout()
plt.show()
"""))


# ── Section 9 ──────────────────────────────────────────────────────────────
cells.append(md("""---
## 9. Interactive Exploration — Try Your Own Potential

Use the cell below to explore any potential you like.  
Just change the `formula` string and re-run the cell.

**Examples to try:**
```python
formula = "0.5*x**2 + 0.05*x**4"      # anharmonic oscillator
formula = "abs(x)"                      # V-shape
formula = "5*sin(x)**2"                 # periodic lattice
formula = "x**4 - 3*x**2"              # asymmetric double well
formula = "-1/sqrt(x**2 + 0.5)"        # smoothed Coulomb (hydrogen-like)
formula = "0.5*x**2 + 0.3*x**3"        # tilted parabola
```
"""))

cells.append(code("""# ── Change these values and re-run ──────────────────────────
formula    = "0.5*x**2 + 0.05*x**4"   # potential formula
x_min      = -8                         # left boundary
x_max      =  8                         # right boundary
num_states =  6                         # number of eigenstates
# ─────────────────────────────────────────────────────────────

V = custom_potential(formula)
x_c, En_c, psi_c = solve(V, x_min=x_min, x_max=x_max,
                          N=1000, num_states=num_states)

print(f"V(x) = {formula}")
print(f"\\nEnergy levels:")
for n, E in enumerate(En_c):
    print(f"  E{n} = {E:.5f}")

plot_summary(x_c, En_c, psi_c, V,
             title=f"Custom Potential:  V(x) = {formula}",
             num_states=num_states)
plt.show()
"""))


# ── Section 10: widgets ────────────────────────────────────────────────────
cells.append(md("""---
## 10. Interactive Widgets — Sliders

Run the cell below for live sliders. Move the sliders to see how changing parameters affects the energy levels and wavefunctions in real time.

> **Note:** requires `ipywidgets`. Install with:  `pip install ipywidgets`
"""))

cells.append(code("""try:
    import ipywidgets as widgets
    from IPython.display import display

    out = widgets.Output()

    def update_ho(omega=1.0, num_states=6, x_range=8.0):
        with out:
            out.clear_output(wait=True)
            V  = harmonic_oscillator(omega=omega)
            x, En, psi = solve(V, x_min=-x_range, x_max=x_range,
                               N=800, num_states=num_states)
            fig, ax = plt.subplots(figsize=(9, 5))
            V_vals = np.clip(V(x), -1, En[-1] + 1)
            ax.plot(x, V_vals, 'k-', lw=2)
            sp = (En[-1] - En[0]) / max(num_states - 1, 1)
            cls = plt.cm.plasma(np.linspace(0.1, 0.85, num_states))
            for i in range(num_states):
                E  = En[i]; c = cls[i]
                ps = psi[:, i] / (np.max(np.abs(psi[:, i])) or 1) * sp * 0.4 + E
                ax.axhline(E, color=c, lw=0.8, ls='--', alpha=0.5)
                ax.plot(x, ps, color=c, lw=1.6)
                ax.fill_between(x, ps, E, where=(ps>=E), alpha=0.25, color=c)
                ax.fill_between(x, ps, E, where=(ps<E),  alpha=0.12, color=c)
                ax.text(x_range+0.1, E, f'E{i}={E:.2f}', va='center',
                        fontsize=7.5, color=c)
            ax.set_title(f'Harmonic Oscillator  ω={omega:.1f}', fontsize=11)
            ax.set_xlabel('x'); ax.set_ylabel('Energy')
            ax.set_xlim(-x_range, x_range + 1.8)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            plt.tight_layout(); plt.show()

    w = widgets.interactive(update_ho,
        omega      = widgets.FloatSlider(value=1.0, min=0.2, max=3.0, step=0.1,
                                         description='ω'),
        num_states = widgets.IntSlider(value=6, min=2, max=10, step=1,
                                       description='states'),
        x_range    = widgets.FloatSlider(value=8.0, min=4.0, max=12.0, step=0.5,
                                         description='x range'))
    display(w)

except ImportError:
    print("ipywidgets not installed.")
    print("Run:  pip install ipywidgets")
    print("Then restart the kernel and re-run this cell.")
"""))

cells.append(code("""try:
    import ipywidgets as widgets
    from IPython.display import display

    out2 = widgets.Output()

    def update_dw(a=0.1, b=1.0):
        V  = double_well(a=a, b=b)
        x, En, psi = solve(V, x_min=-8, x_max=8, N=800, num_states=8)
        tau_val = np.pi / (En[1] - En[0]) if En[1] != En[0] else float('inf')

        with out2:
            out2.clear_output(wait=True)
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

            ax = axes[0]
            V_vals = np.clip(V(x), min(En)-0.5, max(En)+0.5)
            ax.plot(x, V_vals, 'k-', lw=2)
            sp = (En[5] - En[0]) / 5
            cls = plt.cm.plasma(np.linspace(0.1, 0.85, 6))
            for i in range(6):
                E  = En[i]; c = cls[i]
                ps = psi[:, i] / (np.max(np.abs(psi[:, i])) or 1) * sp*0.4 + E
                ax.axhline(E, color=c, lw=0.8, ls='--', alpha=0.5)
                ax.plot(x, ps, color=c, lw=1.5)
                ax.fill_between(x, ps, E, where=(ps>=E), alpha=0.25, color=c)
            ax.set_title(f'Double Well  a={a:.2f}, b={b:.2f}', fontsize=10)
            ax.set_xlabel('x'); ax.set_ylabel('Energy')
            ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

            ax = axes[1]
            pairs = [(En[i+1]-En[i]) for i in range(0, 6, 2)]
            taus  = [np.pi/p if p > 0 else 0 for p in pairs]
            ax.bar([f'pair {i}' for i in range(3)], pairs,
                   color=cls[1::2], alpha=0.85)
            ax.set_ylabel('Tunnel splitting  ΔE', fontsize=10)
            ax.set_title(f'τ₀ = {taus[0]:.1f}  (ground state pair)', fontsize=10)
            ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

            plt.tight_layout(); plt.show()

    w2 = widgets.interactive(update_dw,
        a = widgets.FloatSlider(value=0.1, min=0.02, max=0.5, step=0.02,
                                description='a (quartic)'),
        b = widgets.FloatSlider(value=1.0, min=0.2,  max=3.0, step=0.1,
                                description='b (barrier)'))
    display(w2)

except ImportError:
    print("ipywidgets not installed — run: pip install ipywidgets")
"""))


# ── Section 11: summary ────────────────────────────────────────────────────
cells.append(md("""---
## 11. Project Summary

### What you built from scratch

| Module | What it does |
|--------|-------------|
| `potentials.py` | 8 potential energy functions |
| `solver.py` | Finite difference Hamiltonian + eigenvalue solver |
| `evolve.py` | Exact time evolution via spectral decomposition |
| `visualize.py` | 5 publication-quality plot types |
| `custom.py` | Interactive CLI — solve any V(x) formula |

### Physics covered

| Topic | Potential | Key result |
|-------|-----------|------------|
| Quantum confinement | Infinite square well | $E_n \\propto n^2$ |
| Zero-point energy | Harmonic oscillator | $E_0 = \\hbar\\omega/2 \\neq 0$ |
| Tunneling into walls | Finite square well | Exponential decay in forbidden region |
| Tunneling between wells | Double well | $\\tau = \\pi\\hbar/\\Delta E$ |
| Coherent states | HO time evolution | $\\langle x\\rangle(t) = x_0\\cos(\\omega t)$ |
| Anharmonicity | Morse potential | Levels compress near dissociation |
| Band structure | Kronig-Penney | Energy bands + band gaps |

### What to explore next

- **2D Schrödinger equation** — hydrogen atom, 2D harmonic oscillator
- **Variational method** — approximate ground states analytically
- **Perturbation theory** — compare numerical vs perturbative corrections
- **Scattering** — transmission and reflection coefficients
- **Wigner function** — phase-space representation of quantum states
"""))


# ── Assemble notebook ──────────────────────────────────────────────────────
nb.cells = cells

output_path = 'QM_Solver_Tutorial.ipynb'
with open(output_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print(f"✓ Notebook written → {output_path}")
print(f"  Cells: {len(cells)}")
print()
print("To open:")
print("  jupyter notebook QM_Solver_Tutorial.ipynb")
print("  OR")
print("  jupyter lab QM_Solver_Tutorial.ipynb")