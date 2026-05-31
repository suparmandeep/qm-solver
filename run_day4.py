"""
run_day4.py
-----------
Day 4 — Morse Potential + Kronig-Penney Band Structure

Generates:
  results/04a_morse_summary.png          3-panel summary for Morse potential
  results/04b_morse_anharmonicity.png    energy level spacing showing anharmonicity
  results/04c_morse_dissociation.png     bound states vs dissociation energy D
  results/04d_kp_wavefunctions.png       Kronig-Penney wavefunctions in crystal
  results/04e_kp_band_structure.png      energy bands and gaps
  results/04f_custom_examples.png        gallery of 4 custom potentials

Run with:
    python run_day4.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from solver     import solve
from potentials import (morse_potential, kronig_penney, custom_potential,
                        harmonic_oscillator)
from visualize  import plot_summary, plot_wavefunctions

os.makedirs('results', exist_ok=True)
CMAP = plt.cm.plasma


def sep(msg):
    print(f"\n{'═'*58}\n  {msg}\n{'═'*58}")


def colors(n):
    return [CMAP(0.10 + 0.72 * i / max(n - 1, 1)) for i in range(n)]


# ═══════════════════════════════════════════════════════════════
#  1.  MORSE POTENTIAL — summary + validation
# ═══════════════════════════════════════════════════════════════
sep("1 / 6   Morse Potential — summary")

D, a = 10.0, 1.0
V_morse = morse_potential(D=D, a=a, x_eq=0.0)

# Bound states only (E < 0)
x, En_m, psi_m = solve(V_morse, x_min=-3, x_max=12, N=1200, num_states=20)
bound_mask = En_m < 0
n_bound    = np.sum(bound_mask)
En_bound   = En_m[:n_bound]
psi_bound  = psi_m[:, :n_bound]

print(f"\n  D = {D},  a = {a}")
print(f"  Analytical bound states:  n_max = {V_morse.n_max_analytical}")
print(f"  Numerical  bound states:  {n_bound}")
print(f"  ωₑ = {V_morse.omega_e:.4f}")

plot_summary(x, En_bound, psi_bound, V_morse,
             title=f"Morse Potential  (D = {D}, a = {a})\n"
                   f"Diatomic molecule — {n_bound} bound states",
             num_states=min(n_bound, 8),
             save_path="results/04a_morse_summary.png")
print("  Saved → results/04a_morse_summary.png")


# ═══════════════════════════════════════════════════════════════
#  2.  MORSE vs HO — anharmonicity plot
# ═══════════════════════════════════════════════════════════════
sep("2 / 6   Morse anharmonicity vs Harmonic Oscillator")

omega_e = V_morse.omega_e   # ≈ 4.47 for D=10, a=1

# Analytical Morse energies:  Eₙ = ωₑ(n+½) - ωₑ²(n+½)²/(4D) - D
n_vals     = np.arange(n_bound)
E_morse_ana = (omega_e * (n_vals + 0.5)
               - (omega_e * (n_vals + 0.5))**2 / (4 * D)
               - D)

# HO energies with same frequency
E_ho_ana    = omega_e * (n_vals + 0.5) - D    # shifted to same zero

# Level spacings
spacing_morse = np.diff(En_bound)
spacing_ana   = np.diff(E_morse_ana)
spacing_ho    = np.full(len(spacing_morse), omega_e)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.patch.set_facecolor('white')

# ── Left: energy levels comparison ─────────────────────────────
ax = axes[0]
c_m  = CMAP(0.20)
c_ho = CMAP(0.65)

for n, (E_m, E_h) in enumerate(zip(En_bound[:10], E_ho_ana[:10])):
    ax.hlines(E_m,  0.1, 0.45, colors=c_m,  linewidth=2.0)
    ax.hlines(E_h,  0.55, 0.90, colors=c_ho, linewidth=2.0)
    ax.text(0.07, E_m,  f'n={n}', va='center', ha='right', fontsize=8, color=c_m)
    ax.text(0.93, E_h,  f'n={n}', va='center', ha='left',  fontsize=8, color=c_ho)

ax.text(0.275, En_bound[0] - 0.8, 'Morse', ha='center', fontsize=10,
        color=c_m, fontweight='bold')
ax.text(0.725, E_ho_ana[0] - 0.8, 'Harmonic', ha='center', fontsize=10,
        color=c_ho, fontweight='bold')

# Dissociation line
ax.axhline(0, color='gray', lw=1.0, linestyle='--', alpha=0.6)
ax.text(0.92, 0.3, 'dissociation', ha='right', fontsize=8, color='gray')

ax.set_xlim(0, 1)
ax.set_xticks([])
ax.set_ylabel('Energy  E', fontsize=11)
ax.set_title('Energy Levels Comparison\n(same ωₑ)', fontsize=11, pad=8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_visible(False)
ax.grid(axis='y', linestyle='--', alpha=0.2)

# ── Right: level spacing vs n ───────────────────────────────────
ax = axes[1]
ax.plot(n_vals[:-1], spacing_morse, 'o-', color=c_m,  linewidth=2,
        markersize=5, label='Morse (numerical)')
ax.plot(n_vals[:-1], spacing_ana,   's--', color=c_m,  linewidth=1.2,
        markersize=4, alpha=0.5, label='Morse (analytical)')
ax.axhline(omega_e, color=c_ho, linewidth=2,
           linestyle='-', label=f'Harmonic  ωₑ = {omega_e:.2f}')

ax.set_xlabel('Quantum number  n', fontsize=11)
ax.set_ylabel('Level spacing  Eₙ₊₁ − Eₙ', fontsize=11)
ax.set_title('Anharmonicity: Spacing Shrinks with n\n'
             '(molecule approaches dissociation)', fontsize=11, pad=8)
ax.legend(fontsize=9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(linestyle='--', alpha=0.25)

fig.suptitle('Morse vs Harmonic Oscillator', fontsize=13, y=1.01)
fig.tight_layout()
fig.savefig('results/04b_morse_anharmonicity.png', dpi=150,
            bbox_inches='tight', facecolor='white')
plt.close(fig)
print("  Saved → results/04b_morse_anharmonicity.png")


# ═══════════════════════════════════════════════════════════════
#  3.  MORSE — bound states vs D (dissociation energy)
# ═══════════════════════════════════════════════════════════════
sep("3 / 6   Bound states vs dissociation energy D")

D_vals     = np.linspace(1, 30, 40)
n_bound_num = []
n_bound_ana = []

for D_val in D_vals:
    V_tmp = morse_potential(D=D_val, a=1.0)
    _, En_tmp, _ = solve(V_tmp, x_min=-3, x_max=14, N=900, num_states=30)
    n_bound_num.append(int(np.sum(En_tmp < 0)))
    n_bound_ana.append(V_tmp.n_max_analytical + 1)

fig, ax = plt.subplots(figsize=(9, 4.5))
fig.patch.set_facecolor('white')

ax.step(D_vals, n_bound_num, color=CMAP(0.20), linewidth=2.2,
        where='post', label='Numerical (this solver)')
ax.step(D_vals, n_bound_ana, color=CMAP(0.65), linewidth=1.5,
        where='post', linestyle='--', label='Analytical  ⌊√(2D)/a⌋')

ax.set_xlabel('Dissociation energy  D', fontsize=11)
ax.set_ylabel('Number of bound states', fontsize=11)
ax.set_title('Morse Potential — Bound States vs Well Depth  (a = 1)',
             fontsize=12, pad=8)
ax.legend(fontsize=9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(linestyle='--', alpha=0.25)
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))

fig.tight_layout()
fig.savefig('results/04c_morse_dissociation.png', dpi=150,
            bbox_inches='tight', facecolor='white')
plt.close(fig)
print("  Saved → results/04c_morse_dissociation.png")


# ═══════════════════════════════════════════════════════════════
#  4.  KRONIG-PENNEY — wavefunctions
# ═══════════════════════════════════════════════════════════════
sep("4 / 6   Kronig-Penney — wavefunctions in crystal")

V_kp = kronig_penney(V0=5.0, well_width=2.0, barrier_width=1.0, n_cells=6)
x_lo = 0.0
x_hi = V_kp.total_width
x_kp, En_kp, psi_kp = solve(V_kp, x_min=x_lo, x_max=x_hi,
                             N=1200, num_states=18)

fig, ax = plt.subplots(figsize=(13, 7))
fig.patch.set_facecolor('white')

# Draw potential
V_kp_vals = V_kp(x_kp)
ax.fill_between(x_kp, V_kp_vals, -0.5, alpha=0.12, color='#1a1a2e')
ax.plot(x_kp, V_kp_vals, color='#1a1a2e', linewidth=1.8, zorder=6)

# Draw first 12 eigenstates
n_show = 12
cls    = colors(n_show)
if n_show > 1:
    sp = (En_kp[n_show-1] - En_kp[0]) / (n_show - 1)
else:
    sp = 1.0

for i in range(n_show):
    E   = En_kp[i]
    ps  = psi_kp[:, i]
    amp = np.max(np.abs(ps)) or 1.0
    ps_s = ps / amp * sp * 0.40 + E
    base = np.full_like(x_kp, E)
    c    = cls[i]
    ax.axhline(E, color=c, lw=0.8, linestyle='--', alpha=0.4)
    ax.plot(x_kp, ps_s, color=c, linewidth=1.4, zorder=5)
    ax.fill_between(x_kp, ps_s, base,
                    where=(ps_s >= base), alpha=0.22, color=c)
    ax.fill_between(x_kp, ps_s, base,
                    where=(ps_s < base),  alpha=0.11, color=c)
    ax.text(x_hi + 0.1, E, f'n={i}  E={E:.2f}',
            va='center', ha='left', fontsize=7.5, color=c)

# Mark cell boundaries
for cell in range(V_kp.params['n_cells'] + 1):
    xc = cell * V_kp.cell_width
    ax.axvline(xc, color='gray', lw=0.6, linestyle=':', alpha=0.4)

ax.set_title('Kronig-Penney Model  —  Electron in a Crystal Lattice\n'
             f'V₀ = 5,  well = 2,  barrier = 1,  {V_kp.params["n_cells"]} unit cells',
             fontsize=12, pad=8)
ax.set_xlabel('x  (position in crystal)', fontsize=11)
ax.set_ylabel('Energy  E', fontsize=11)
ax.set_xlim(x_lo - 0.3, x_hi + 3.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(linestyle='--', alpha=0.18)

fig.tight_layout()
fig.savefig('results/04d_kp_wavefunctions.png', dpi=150,
            bbox_inches='tight', facecolor='white')
plt.close(fig)
print("  Saved → results/04d_kp_wavefunctions.png")


# ═══════════════════════════════════════════════════════════════
#  5.  KRONIG-PENNEY — band structure
# ═══════════════════════════════════════════════════════════════
sep("5 / 6   Kronig-Penney — band gaps")

fig, axes = plt.subplots(1, 2, figsize=(13, 6))
fig.patch.set_facecolor('white')

# ── Left: energy levels showing bands and gaps ───────────────
ax = axes[0]
n_levels = 18
band_colors  = [CMAP(0.15), CMAP(0.40), CMAP(0.62), CMAP(0.82)]

# Group levels into bands (look for large gaps)
gaps      = np.diff(En_kp[:n_levels])
gap_thresh = np.mean(gaps) * 1.8          # gap > 1.8× mean spacing = band gap

bands = []
current = [0]
for i, g in enumerate(gaps):
    if g > gap_thresh:
        bands.append(current)
        current = [i + 1]
    else:
        current.append(i + 1)
bands.append(current)

for b_idx, band in enumerate(bands):
    c = band_colors[b_idx % len(band_colors)]
    for n in band:
        E = En_kp[n]
        ax.hlines(E, 0.1, 0.9, colors=c, linewidth=3.0, zorder=4)
    # Shade the band
    if len(band) > 1:
        E_lo_band = En_kp[band[0]]
        E_hi_band = En_kp[band[-1]]
        ax.axhspan(E_lo_band - 0.05, E_hi_band + 0.05,
                   alpha=0.08, color=c)
        ax.text(0.92, (E_lo_band + E_hi_band) / 2,
                f'Band {b_idx+1}', va='center', ha='left',
                fontsize=9, color=c)

# Shade gaps
for i in range(len(bands) - 1):
    E_gap_lo = En_kp[bands[i][-1]]
    E_gap_hi = En_kp[bands[i+1][0]]
    ax.axhspan(E_gap_lo + 0.05, E_gap_hi - 0.05,
               alpha=0.12, color='red')
    gap_size = E_gap_hi - E_gap_lo
    ax.text(0.5, (E_gap_lo + E_gap_hi) / 2,
            f'Gap  ΔE = {gap_size:.2f}',
            va='center', ha='center', fontsize=8.5, color='#cc0000')

ax.set_xlim(0, 1.3)
ax.set_xticks([])
ax.set_ylabel('Energy  E', fontsize=11)
ax.set_title('Energy Bands and Gaps\n(foundation of semiconductor physics)',
             fontsize=11, pad=8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_visible(False)
ax.grid(axis='y', linestyle='--', alpha=0.2)

# ── Right: gap size vs V0 ────────────────────────────────────
ax = axes[1]
V0_vals   = np.linspace(1, 15, 25)
gap1_vals = []

for V0_val in V0_vals:
    V_tmp = kronig_penney(V0=V0_val, well_width=2.0,
                          barrier_width=1.0, n_cells=6)
    x_tmp = V_tmp.total_width
    _, En_tmp, _ = solve(V_tmp, x_min=0, x_max=x_tmp,
                         N=1000, num_states=14)
    g_tmp = np.diff(En_tmp[:14])
    g_thresh = np.mean(g_tmp) * 1.8
    g_idx = np.where(g_tmp > g_thresh)[0]
    if len(g_idx) > 0:
        gap1_vals.append(g_tmp[g_idx[0]])
    else:
        gap1_vals.append(0)

ax.plot(V0_vals, gap1_vals, 'o-', color=CMAP(0.30),
        linewidth=2.0, markersize=5)
ax.set_xlabel('Barrier height  V₀', fontsize=11)
ax.set_ylabel('First band gap  ΔE', fontsize=11)
ax.set_title('Band Gap Grows with Barrier Height\n'
             '(stronger lattice = larger gap)', fontsize=11, pad=8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(linestyle='--', alpha=0.25)

fig.suptitle('Kronig-Penney Band Structure', fontsize=13, y=1.01)
fig.tight_layout()
fig.savefig('results/04e_kp_band_structure.png', dpi=150,
            bbox_inches='tight', facecolor='white')
plt.close(fig)
print("  Saved → results/04e_kp_band_structure.png")


# ═══════════════════════════════════════════════════════════════
#  6.  CUSTOM POTENTIAL GALLERY
# ═══════════════════════════════════════════════════════════════
sep("6 / 6   Custom potential gallery")

custom_cases = [
    ("Anharmonic Oscillator\n0.5x² + 0.05x⁴",  "0.5*x**2 + 0.05*x**4",  -7,  7, 6),
    ("V-Shape  |x|",                             "abs(x)",                 -7,  7, 6),
    ("Periodic  5sin²(x)",                       "5*sin(x)**2",            -10, 10, 8),
    ("Asymmetric Double Well\n0.1x⁴-x²+0.3x",   "0.1*x**4 - x**2 + 0.3*x", -5, 5, 6),
]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.patch.set_facecolor('white')
axes = axes.flatten()

for idx, (title, formula, xmin, xmax, ns) in enumerate(custom_cases):
    ax  = axes[idx]
    V   = custom_potential(formula)
    x_c, En_c, psi_c = solve(V, x_min=xmin, x_max=xmax, N=1000, num_states=ns)
    cls = colors(ns)

    V_vals = np.clip(V(x_c), min(En_c) - 1, max(En_c) + 1)
    ax.plot(x_c, V_vals, color='#1a1a2e', linewidth=2.0, zorder=6)
    ax.fill_between(x_c, V_vals, min(En_c) - 1,
                    alpha=0.07, color='#1a1a2e')

    if ns > 1:
        sp = (En_c[-1] - En_c[0]) / (ns - 1)
    else:
        sp = 1.0

    for i in range(ns):
        E    = En_c[i]
        ps   = psi_c[:, i]
        amp  = np.max(np.abs(ps)) or 1.0
        ps_s = ps / amp * sp * 0.38 + E
        base = np.full_like(x_c, E)
        c    = cls[i]
        ax.axhline(E, color=c, lw=0.8, linestyle='--', alpha=0.45)
        ax.plot(x_c, ps_s, color=c, linewidth=1.4, zorder=5)
        ax.fill_between(x_c, ps_s, base,
                        where=(ps_s >= base), alpha=0.25, color=c)
        ax.fill_between(x_c, ps_s, base,
                        where=(ps_s < base),  alpha=0.12, color=c)
        ax.text(xmax + (xmax - xmin) * 0.02, E,
                f'E{i}={E:.2f}', va='center', ha='left',
                fontsize=7, color=c)

    ax.set_title(title, fontsize=10, pad=6)
    ax.set_xlabel('x', fontsize=9)
    ax.set_ylabel('E', fontsize=9)
    ax.set_xlim(xmin, xmax + (xmax - xmin) * 0.18)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(linestyle='--', alpha=0.2)
    ax.tick_params(labelsize=8)

fig.suptitle('Custom Potential Gallery', fontsize=14, y=1.01)
fig.tight_layout()
fig.savefig('results/04f_custom_examples.png', dpi=150,
            bbox_inches='tight', facecolor='white')
plt.close(fig)
print("  Saved → results/04f_custom_examples.png")


# ── Summary ──────────────────────────────────────────────────
print(f"\n{'═'*58}")
print("  Day 4 complete. New files in results/:")
for f in sorted(f for f in os.listdir('results') if '04' in f):
    size = os.path.getsize(f'results/{f}') // 1024
    print(f"    {f:<46}  {size:>4} KB")
print(f"{'═'*58}")