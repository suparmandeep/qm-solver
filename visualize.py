"""
visualize.py
------------
Publication-quality plots for QM solver output.
All functions accept the direct output of solver.solve().

Functions
---------
plot_wavefunctions      classic textbook: V(x) + ψₙ sitting on energy levels
plot_probability        same layout but |ψₙ|² filled under the curve
plot_energy_spectrum    atomic-physics style energy level diagram
plot_summary            2-panel: wavefunctions + probability side by side
plot_double_well        special plot showing symmetric/antisymmetric pair splitting

Quick start:
    from solver import solve
    from potentials import harmonic_oscillator
    from visualize import plot_summary

    V  = harmonic_oscillator(omega=1.0)
    x, En, psi = solve(V, x_min=-8, x_max=8, N=1000, num_states=6)
    plot_summary(x, En, psi, V, title="Harmonic Oscillator")
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec


# ─────────────────────────────────────────────────────────────────────────────
#  Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

CMAP = plt.cm.plasma   # consistent color palette across all plots


def _colors(n):
    """n visually distinct colors from plasma, avoiding the very dark/bright ends."""
    return [CMAP(0.10 + 0.70 * i / max(n - 1, 1)) for i in range(n)]


def _style(ax, title=None, xlabel=None, ylabel=None):
    """Clean, minimal axis style."""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, linestyle='--', alpha=0.25, zorder=0)
    ax.tick_params(labelsize=9)
    if title:   ax.set_title(title, fontsize=12, pad=10, fontweight='normal')
    if xlabel:  ax.set_xlabel(xlabel, fontsize=11)
    if ylabel:  ax.set_ylabel(ylabel, fontsize=11)


def _scale_psi(psi_col, energies, scale=0.42):
    """
    Scale ψₙ so its peak equals `scale` × mean level spacing.
    Keeps wavefunctions readable without overlapping adjacent levels.
    """
    if len(energies) > 1:
        spacing = (energies[-1] - energies[0]) / (len(energies) - 1)
    else:
        spacing = 1.0
    amp = np.max(np.abs(psi_col)) or 1.0
    return psi_col / amp * spacing * scale


def _clip_V(V_vals, energies, margin=0.6):
    """
    Clip very large V values (e.g. infinite-well walls at 1e6) so the
    interesting region is visible. Preserves exact values elsewhere.
    """
    E_lo = min(np.nanmin(energies), np.nanmin(V_vals[np.abs(V_vals) < 1e4]))
    E_hi = np.nanmax(energies)
    span = max(E_hi - E_lo, 1.0)
    return np.clip(V_vals, E_lo - margin * span, E_hi + margin * span)


def _save(fig, path):
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  Saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
#  1. Wavefunction plot  (the classic textbook visual)
# ─────────────────────────────────────────────────────────────────────────────

def plot_wavefunctions(x, energies, psi, potential_fn,
                       num_states=None, title="Wavefunctions ψₙ(x)",
                       save_path=None):
    """
    Draw the standard QM textbook picture:
        • V(x) as a filled background curve
        • Dashed horizontal lines at each energy level Eₙ
        • ψₙ(x) scaled and shifted up to sit on its energy level
        • Positive lobes filled darker, negative lobes lighter

    Parameters
    ----------
    x, energies, psi : outputs of solver.solve()
    potential_fn     : the same V callable passed to solve()
    num_states       : how many levels to draw (default: all in energies)
    title            : plot title string
    save_path        : if given, save figure to this path (e.g. 'results/ho.png')

    Returns
    -------
    fig, ax
    """
    n = num_states or len(energies)
    n = min(n, len(energies))
    colors = _colors(n)

    V_raw  = potential_fn(x)
    V_disp = _clip_V(V_raw, energies[:n])

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor('white')

    # ── Potential ──────────────────────────────────────────────────────────
    ax.plot(x, V_disp, color='#1a1a2e', linewidth=2.2, zorder=6, label='V(x)')
    ax.fill_between(x, V_disp, np.min(V_disp) - 1,
                    alpha=0.08, color='#1a1a2e', zorder=1)

    # ── States ─────────────────────────────────────────────────────────────
    legend_patches = [mpatches.Patch(color='#1a1a2e', label='V(x)')]

    for i in range(n):
        E     = energies[i]
        psi_s = _scale_psi(psi[:, i], energies[:n]) + E   # shift up to Eᵢ
        base  = np.full_like(x, E)
        c     = colors[i]

        # energy level line
        ax.axhline(E, color=c, linestyle='--', linewidth=0.9,
                   alpha=0.55, zorder=3)

        # wavefunction curve
        ax.plot(x, psi_s, color=c, linewidth=1.8, zorder=5)

        # fill lobes
        ax.fill_between(x, psi_s, base,
                        where=(psi_s >= base), alpha=0.30, color=c, zorder=4)
        ax.fill_between(x, psi_s, base,
                        where=(psi_s < base),  alpha=0.15, color=c, zorder=4)

        # energy label on the right
        ax.text(x[-1] + 0.15, E, f'E{i} = {E:.3f}',
                va='center', ha='left', fontsize=8.5, color=c)

        legend_patches.append(mpatches.Patch(color=c, label=f'ψ{i}'))

    # ── Axes ───────────────────────────────────────────────────────────────
    _style(ax, title=title, xlabel='x  (natural units)', ylabel='Energy  E')
    ax.legend(handles=legend_patches, fontsize=8.5, loc='upper left',
              framealpha=0.7, ncol=2)

    # make room for the right-side labels
    ax.set_xlim(x[0], x[-1] + (x[-1] - x[0]) * 0.12)

    fig.tight_layout()
    _save(fig, save_path)
    return fig, ax


# ─────────────────────────────────────────────────────────────────────────────
#  2. Probability density plot  |ψₙ(x)|²
# ─────────────────────────────────────────────────────────────────────────────

def plot_probability(x, energies, psi, potential_fn,
                     num_states=None, title="Probability Densities |ψₙ(x)|²",
                     save_path=None):
    """
    Same layout as plot_wavefunctions but draws |ψₙ|² instead of ψₙ.
    The filled area under each curve IS the probability of finding
    the particle in that region.

    Because |ψ|² ≥ 0, there is only one fill direction (upward from Eₙ).
    This makes quantum number and node structure especially clear.
    """
    n = num_states or len(energies)
    n = min(n, len(energies))
    colors = _colors(n)

    V_raw  = potential_fn(x)
    V_disp = _clip_V(V_raw, energies[:n])

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor('white')

    ax.plot(x, V_disp, color='#1a1a2e', linewidth=2.2, zorder=6, label='V(x)')
    ax.fill_between(x, V_disp, np.min(V_disp) - 1,
                    alpha=0.08, color='#1a1a2e', zorder=1)

    legend_patches = [mpatches.Patch(color='#1a1a2e', label='V(x)')]

    for i in range(n):
        E      = energies[i]
        prob   = psi[:, i]**2
        # scale: peak of |ψ|² → same height as wavefunction scale
        if len(energies) > 1:
            spacing = (energies[-1] - energies[0]) / (len(energies) - 1)
        else:
            spacing = 1.0
        amp    = np.max(prob) or 1.0
        prob_s = prob / amp * spacing * 0.42 + E
        base   = np.full_like(x, E)
        c      = colors[i]

        ax.axhline(E, color=c, linestyle='--', linewidth=0.9,
                   alpha=0.55, zorder=3)
        ax.plot(x, prob_s, color=c, linewidth=1.8, zorder=5)
        ax.fill_between(x, prob_s, base, alpha=0.35, color=c, zorder=4)

        ax.text(x[-1] + 0.15, E, f'E{i} = {E:.3f}',
                va='center', ha='left', fontsize=8.5, color=c)

        legend_patches.append(mpatches.Patch(color=c, label=f'|ψ{i}|²'))

    _style(ax, title=title, xlabel='x  (natural units)', ylabel='Energy  E')
    ax.legend(handles=legend_patches, fontsize=8.5, loc='upper left',
              framealpha=0.7, ncol=2)
    ax.set_xlim(x[0], x[-1] + (x[-1] - x[0]) * 0.12)

    fig.tight_layout()
    _save(fig, save_path)
    return fig, ax


# ─────────────────────────────────────────────────────────────────────────────
#  3. Energy spectrum  (atomic physics style)
# ─────────────────────────────────────────────────────────────────────────────

def plot_energy_spectrum(spectra_dict, title="Energy Level Comparison",
                         save_path=None):
    """
    Atomic-physics style energy level diagram.
    Compare energy spectra from multiple potentials side by side.

    Parameters
    ----------
    spectra_dict : dict  { 'label': energies_array }
        e.g. {'Harmonic': En_ho, 'Box': En_box, 'Double Well': En_dw}

    Example
    -------
    plot_energy_spectrum({
        'Harmonic\\nOscillator': En_ho,
        'Particle\\nin Box':     En_box,
        'Double\\nWell':         En_dw,
    }, title="Energy Spectra Comparison")
    """
    labels   = list(spectra_dict.keys())
    energies = list(spectra_dict.values())
    ncols    = len(labels)
    colors   = _colors(ncols)

    fig, axes = plt.subplots(1, ncols, figsize=(3.5 * ncols, 7),
                             sharey=False)
    fig.patch.set_facecolor('white')

    if ncols == 1:
        axes = [axes]

    for col, (label, En, ax, c) in enumerate(zip(labels, energies, axes, colors)):
        for n, E in enumerate(En):
            ax.hlines(E, 0.15, 0.85, colors=c, linewidth=2.2, zorder=4)
            ax.text(0.88, E, f'n={n}', va='center', ha='left',
                    fontsize=8, color=c)
            ax.text(0.12, E, f'{E:.2f}', va='center', ha='right',
                    fontsize=7.5, color='#444444')

        ax.set_xlim(0, 1.3)
        ax.set_xticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.tick_params(left=True, labelsize=9)
        ax.set_title(label, fontsize=11, pad=10, color=c)
        if col == 0:
            ax.set_ylabel('Energy  E', fontsize=11)
        else:
            ax.set_ylabel('')

    fig.suptitle(title, fontsize=13, y=1.01, fontweight='normal')
    fig.tight_layout()
    _save(fig, save_path)
    return fig, axes


# ─────────────────────────────────────────────────────────────────────────────
#  4. Summary panel  (wavefunctions + probability density side by side)
# ─────────────────────────────────────────────────────────────────────────────

def plot_summary(x, energies, psi, potential_fn,
                 num_states=None, title="",
                 save_path=None):
    """
    3-panel summary figure:
        Left   — wavefunctions ψₙ(x) on energy levels
        Center — probability densities |ψₙ(x)|²
        Right  — energy spectrum (level diagram)

    This is the go-to function for a quick full picture of any potential.
    """
    n = num_states or len(energies)
    n = min(n, len(energies))
    colors = _colors(n)

    V_raw  = potential_fn(x)
    V_disp = _clip_V(V_raw, energies[:n])

    fig = plt.figure(figsize=(15, 7), layout='constrained')
    fig.patch.set_facecolor('white')
    gs  = GridSpec(1, 3, figure=fig, wspace=0.38)

    ax_psi   = fig.add_subplot(gs[0, 0])
    ax_prob  = fig.add_subplot(gs[0, 1])
    ax_spec  = fig.add_subplot(gs[0, 2])

    # ── shared V(x) drawing ────────────────────────────────────────────────
    def draw_V(ax):
        ax.plot(x, V_disp, color='#1a1a2e', linewidth=2.0, zorder=6)
        ax.fill_between(x, V_disp, np.min(V_disp) - 1,
                        alpha=0.07, color='#1a1a2e', zorder=1)

    if len(energies) > 1:
        spacing = (energies[:n][-1] - energies[:n][0]) / (n - 1)
    else:
        spacing = 1.0

    # ── left: wavefunctions ─────────────────────────────────────────────────
    draw_V(ax_psi)
    for i in range(n):
        E     = energies[i]
        psi_s = _scale_psi(psi[:, i], energies[:n]) + E
        base  = np.full_like(x, E)
        c     = colors[i]
        ax_psi.axhline(E, color=c, linestyle='--', lw=0.9, alpha=0.5)
        ax_psi.plot(x, psi_s, color=c, linewidth=1.6, zorder=5)
        ax_psi.fill_between(x, psi_s, base,
                            where=(psi_s >= base), alpha=0.28, color=c)
        ax_psi.fill_between(x, psi_s, base,
                            where=(psi_s < base),  alpha=0.13, color=c)
        ax_psi.text(x[-1] + 0.1, E, f'E{i}={E:.2f}',
                    va='center', ha='left', fontsize=7.5, color=c)

    _style(ax_psi, title="Wavefunctions ψₙ(x)",
           xlabel='x', ylabel='Energy  E')
    ax_psi.set_xlim(x[0], x[-1] + (x[-1] - x[0]) * 0.14)

    # ── center: probability densities ───────────────────────────────────────
    draw_V(ax_prob)
    for i in range(n):
        E      = energies[i]
        prob   = psi[:, i]**2
        amp    = np.max(prob) or 1.0
        prob_s = prob / amp * spacing * 0.42 + E
        base   = np.full_like(x, E)
        c      = colors[i]
        ax_prob.axhline(E, color=c, linestyle='--', lw=0.9, alpha=0.5)
        ax_prob.plot(x, prob_s, color=c, linewidth=1.6, zorder=5)
        ax_prob.fill_between(x, prob_s, base, alpha=0.35, color=c)
        ax_prob.text(x[-1] + 0.1, E, f'E{i}={E:.2f}',
                     va='center', ha='left', fontsize=7.5, color=c)

    _style(ax_prob, title="Probability Densities |ψₙ(x)|²",
           xlabel='x', ylabel='')
    ax_prob.set_xlim(x[0], x[-1] + (x[-1] - x[0]) * 0.14)
    ax_prob.set_yticklabels([])

    # ── right: energy spectrum ───────────────────────────────────────────────
    for i in range(n):
        E = energies[i]
        c = colors[i]
        ax_spec.hlines(E, 0.1, 0.9, colors=c, linewidth=2.5, zorder=4)
        ax_spec.text(0.92, E, f'n={i}', va='center', ha='left',
                     fontsize=8, color=c)
        ax_spec.text(0.08, E, f'{E:.2f}', va='center', ha='right',
                     fontsize=7.5, color='#555555')

    ax_spec.set_xlim(0, 1.35)
    ax_spec.set_xticks([])
    ax_spec.spines['top'].set_visible(False)
    ax_spec.spines['right'].set_visible(False)
    ax_spec.spines['bottom'].set_visible(False)
    ax_spec.tick_params(left=True, labelsize=9)
    ax_spec.grid(True, axis='y', linestyle='--', alpha=0.25)
    ax_spec.set_title("Energy Spectrum", fontsize=12, pad=10)
    ax_spec.set_ylabel('Energy  E', fontsize=11)
    ax_spec.yaxis.set_label_position('right')
    ax_spec.yaxis.tick_right()

    if title:
        fig.suptitle(title, fontsize=14, y=1.02, fontweight='normal')

    _save(fig, save_path)
    return fig, (ax_psi, ax_prob, ax_spec)


# ─────────────────────────────────────────────────────────────────────────────
#  5. Double well — tunneling visualization
# ─────────────────────────────────────────────────────────────────────────────

def plot_double_well(x, energies, psi, potential_fn,
                     title="Double Well: Quantum Tunneling",
                     save_path=None):
    """
    Special 3-panel figure for the double well potential.

    Panel 1 — ground-state pair (ψ₀ symmetric, ψ₁ antisymmetric)
               with the potential overlaid
    Panel 2 — |ψ₀|² and |ψ₁|² showing probability in each well
    Panel 3 — localized states: (ψ₀ ± ψ₁)/√2
               These are the states a particle is in when it
               *starts* in one well — before tunneling.

    The tunnel splitting  ΔE = E₁ − E₀  governs how long tunneling takes:
        τ = πℏ / ΔE
    """
    V_raw  = potential_fn(x)
    V_disp = _clip_V(V_raw, energies[:4])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    fig.patch.set_facecolor('white')

    c0 = CMAP(0.15)   # ground state color
    c1 = CMAP(0.50)   # first excited color
    cL = CMAP(0.25)   # left-localized
    cR = CMAP(0.70)   # right-localized

    # ── Panel 1: ψ₀ and ψ₁ on the potential ──────────────────────────────
    ax = axes[0]
    ax.plot(x, V_disp, color='#1a1a2e', linewidth=2.0, zorder=6, label='V(x)')
    ax.fill_between(x, V_disp, np.min(V_disp) - 0.5,
                    alpha=0.07, color='#1a1a2e')

    for i, (c, lbl) in enumerate(zip([c0, c1], ['ψ₀  (symmetric)', 'ψ₁  (antisymmetric)'])):
        E     = energies[i]
        psi_s = _scale_psi(psi[:, i], energies[:4]) + E
        base  = np.full_like(x, E)
        ax.axhline(E, color=c, linestyle='--', lw=1.0, alpha=0.5)
        ax.plot(x, psi_s, color=c, linewidth=1.8, label=lbl, zorder=5)
        ax.fill_between(x, psi_s, base, where=(psi_s >= base),
                        alpha=0.28, color=c)
        ax.fill_between(x, psi_s, base, where=(psi_s < base),
                        alpha=0.13, color=c)
        ax.text(x[-1] + 0.15, E, f'E{i}={E:.3f}', va='center',
                ha='left', fontsize=8, color=c)

    splitting = energies[1] - energies[0]
    ax.set_title(f"Ground-state pair\nΔE = {splitting:.4f}", fontsize=11, pad=8)
    _style(ax, xlabel='x', ylabel='Energy  E')
    ax.legend(fontsize=8.5, loc='upper center', framealpha=0.7)
    ax.set_xlim(x[0], x[-1] + (x[-1] - x[0]) * 0.14)

    # ── Panel 2: probability densities ────────────────────────────────────
    ax = axes[1]
    ax.plot(x, V_disp, color='#1a1a2e', linewidth=2.0, zorder=6)
    ax.fill_between(x, V_disp, np.min(V_disp) - 0.5,
                    alpha=0.07, color='#1a1a2e')

    if len(energies) > 1:
        sp = (energies[3] - energies[0]) / 3 if len(energies) > 3 else 1.0
    else:
        sp = 1.0

    for i, (c, lbl) in enumerate(zip([c0, c1], ['|ψ₀|²', '|ψ₁|²'])):
        E     = energies[i]
        prob  = psi[:, i]**2
        amp   = np.max(prob) or 1.0
        ps    = prob / amp * sp * 0.42 + E
        base  = np.full_like(x, E)
        ax.axhline(E, color=c, linestyle='--', lw=1.0, alpha=0.5)
        ax.plot(x, ps, color=c, linewidth=1.8, label=lbl, zorder=5)
        ax.fill_between(x, ps, base, alpha=0.35, color=c)

    ax.set_title("Probability densities\n(delocalized over both wells)", fontsize=11, pad=8)
    _style(ax, xlabel='x', ylabel='')
    ax.legend(fontsize=8.5, loc='upper center', framealpha=0.7)
    ax.set_xlim(x[0], x[-1] + (x[-1] - x[0]) * 0.14)
    ax.set_yticklabels([])

    # ── Panel 3: localized states ──────────────────────────────────────────
    ax = axes[2]
    ax.plot(x, V_disp, color='#1a1a2e', linewidth=2.0, zorder=6)
    ax.fill_between(x, V_disp, np.min(V_disp) - 0.5,
                    alpha=0.07, color='#1a1a2e')

    # Localized = superposition of symmetric + antisymmetric
    psi_L = (psi[:, 0] + psi[:, 1]) / np.sqrt(2)   # peaks in LEFT well
    psi_R = (psi[:, 0] - psi[:, 1]) / np.sqrt(2)   # peaks in RIGHT well
    E_avg = (energies[0] + energies[1]) / 2.0

    for psi_loc, c, lbl in [(psi_L, cL, 'Left well'), (psi_R, cR, 'Right well')]:
        prob  = psi_loc**2
        amp   = np.max(prob) or 1.0
        ps    = prob / amp * sp * 0.42 + E_avg
        base  = np.full_like(x, E_avg)
        ax.plot(x, ps, color=c, linewidth=1.8, label=lbl, zorder=5)
        ax.fill_between(x, ps, base, alpha=0.35, color=c)

    ax.axhline(E_avg, color='gray', linestyle='--', lw=0.9, alpha=0.5)
    ax.set_title("Localized states  (ψ₀ ± ψ₁)/√2\n(particle starts in one well)", fontsize=11, pad=8)
    _style(ax, xlabel='x', ylabel='')
    ax.legend(fontsize=8.5, loc='upper center', framealpha=0.7)
    ax.set_xlim(x[0], x[-1] + (x[-1] - x[0]) * 0.14)
    ax.set_yticklabels([])

    fig.suptitle(title, fontsize=13, y=1.02, fontweight='normal')
    fig.tight_layout()
    _save(fig, save_path)
    return fig, axes