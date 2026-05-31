"""
run_day3.py
-----------
Day 3 — Time Evolution & Tunneling Animations

Generates:
  results/03_ho_expectation.png         ⟨x⟩(t) and Δx(t) for harmonic oscillator
  results/03_dw_tunneling_plot.png      Left-well probability vs time for double well
  results/03_dw_tunneling_time.png      Tunnel splitting vs barrier height
  results/anim_harmonic.gif             Gaussian wavepacket oscillating in HO
  results/anim_double_well.gif          Particle tunneling between wells

Run with:
    python run_day3.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.gridspec import GridSpec

from solver     import solve
from potentials import harmonic_oscillator, double_well
from evolve     import (gaussian_packet, left_well_state,
                        expand_in_eigenbasis, time_evolve_state,
                        run_time_series, tunneling_time,
                        expectation_x, norm_check)

os.makedirs('results', exist_ok=True)

CMAP   = plt.cm.plasma
C_PROB = CMAP(0.20)   # probability density color
C_MEAN = CMAP(0.65)   # ⟨x⟩ marker color
C_DW0  = CMAP(0.20)   # double well left
C_DW1  = CMAP(0.65)   # double well right


def sep(msg):
    print(f"\n{'═'*56}\n  {msg}\n{'═'*56}")


# ═══════════════════════════════════════════════════════════
#  1.  HARMONIC OSCILLATOR  —  static plots
# ═══════════════════════════════════════════════════════════
sep("1 / 5   Harmonic Oscillator — ⟨x⟩(t) and Δx(t)")

omega = 1.0
V_ho  = harmonic_oscillator(omega=omega)
x, En_ho, psi_ho = solve(V_ho, x_min=-8, x_max=8, N=1000, num_states=30)

# Coherent Gaussian displaced to x₀ = 3 (sigma=1 → coherent state)
psi0_coh = gaussian_packet(x, x0=3.0, sigma=1.0, k0=0.0)

# Classical period T = 2π/ω
T_classical = 2 * np.pi / omega
t_max       = 2 * T_classical       # run for 2 full periods

times, prob_traj, mean_x, delta_x = run_time_series(
    psi0_coh, En_ho, psi_ho, x,
    t_max=t_max, num_frames=300
)

fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
fig.patch.set_facecolor('white')

# ── ⟨x⟩(t) ────────────────────────────────────────────────
ax = axes[0]
ax.plot(times, mean_x, color=C_MEAN, linewidth=2.0, label='⟨x⟩(t)  numerical')
# Analytical: ⟨x⟩(t) = x₀ cos(ωt)  for a coherent state
ax.plot(times, 3.0 * np.cos(omega * times),
        color='#1a1a2e', linewidth=1.2, linestyle='--',
        label=f'x₀ cos(ωt)  analytical')
ax.axhline(0, color='gray', lw=0.7, alpha=0.4)

# mark classical turning points
for tp in [T_classical / 2, T_classical, 3 * T_classical / 2, 2 * T_classical]:
    ax.axvline(tp, color='gray', lw=0.8, linestyle=':', alpha=0.5)

ax.set_ylabel('⟨x⟩', fontsize=11)
ax.set_title('Coherent State in Harmonic Oscillator  (x₀ = 3, σ = 1, ω = 1)',
             fontsize=12, pad=8)
ax.legend(fontsize=9, loc='upper right')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle='--', alpha=0.25)

# ── Δx(t) ─────────────────────────────────────────────────
ax = axes[1]
ax.plot(times, delta_x, color=C_PROB, linewidth=2.0, label='Δx(t)  numerical')
# Coherent state: Δx = 1/√2 = 0.707 (constant — does NOT spread)
ax.axhline(1 / np.sqrt(2), color='#1a1a2e', linewidth=1.2,
           linestyle='--', label='1/√2  (coherent state, constant)')
ax.set_ylabel('Δx  (position uncertainty)', fontsize=11)
ax.set_xlabel('Time  t', fontsize=11)
ax.legend(fontsize=9, loc='upper right')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle='--', alpha=0.25)

fig.tight_layout()
fig.savefig('results/03_ho_expectation.png', dpi=150, bbox_inches='tight',
            facecolor='white')
plt.close(fig)
print("  Saved → results/03_ho_expectation.png")
plt.show()

###
# ═══════════════════════════════════════════════════════════
#  2.  DOUBLE WELL  —  left-well probability vs time
# ═══════════════════════════════════════════════════════════
sep("2 / 5   Double Well — tunneling probability P_left(t)")

a, b    = 0.1, 1.0
V_dw    = double_well(a=a, b=b)
x, En_dw, psi_dw = solve(V_dw, x_min=-8, x_max=8, N=1000, num_states=20)

tau, delta_E = tunneling_time(En_dw)
print(f"  Tunnel splitting  ΔE = {delta_E:.5f}")
print(f"  Tunneling period  τ  = {tau:.3f}")

psi0_left = left_well_state(psi_dw)

# Split x into left and right halves
left_mask  = x < 0
right_mask = x >= 0

# Run for 2.5 full tunneling periods
t_max_dw = 2.5 * tau
times_dw, prob_dw, mean_x_dw, _ = run_time_series(
    psi0_left, En_dw, psi_dw, x,
    t_max=t_max_dw, num_frames=400
)

# Integrate probability in each half at every timestep
P_left  = np.trapezoid(prob_dw[left_mask,  :], x[left_mask],  axis=0)
P_right = np.trapezoid(prob_dw[right_mask, :], x[right_mask], axis=0)

fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
fig.patch.set_facecolor('white')

# ── P_left and P_right ─────────────────────────────────────
ax = axes[0]
ax.plot(times_dw, P_left,  color=C_DW0, linewidth=2.0, label='P(left well)')
ax.plot(times_dw, P_right, color=C_DW1, linewidth=2.0, label='P(right well)')
ax.axhline(0.5, color='gray', lw=0.8, linestyle=':', alpha=0.6)

# Mark τ/2 crossings
for k in range(1, 6):
    ax.axvline(k * tau / 2, color='gray', lw=0.8, linestyle='--', alpha=0.4)

ax.set_ylabel('Probability', fontsize=11)
ax.set_ylim(-0.05, 1.05)
ax.set_title(f'Quantum Tunneling in Double Well  (a={a}, b={b})\n'
             f'ΔE = {delta_E:.4f},  τ = {tau:.2f}', fontsize=12, pad=8)
ax.legend(fontsize=9, loc='upper right')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle='--', alpha=0.25)

# Annotate τ
ax.annotate('', xy=(tau, 0.92), xytext=(0, 0.92),
            arrowprops=dict(arrowstyle='<->', color='#444', lw=1.5))
ax.text(tau / 2, 0.95, f'τ = {tau:.2f}', ha='center', fontsize=9, color='#444')

# ── ⟨x⟩(t) ─────────────────────────────────────────────────
ax = axes[1]
ax.plot(times_dw, mean_x_dw, color=C_MEAN, linewidth=2.0, label='⟨x⟩(t)')
ax.axhline(0, color='gray', lw=0.7, alpha=0.4)
for k in range(1, 6):
    ax.axvline(k * tau / 2, color='gray', lw=0.8, linestyle='--', alpha=0.4)

# Analytical: ⟨x⟩ oscillates between ±x_min
x_min_pos = float(np.sqrt(b / (2 * a)))
ax.set_ylabel('⟨x⟩  (mean position)', fontsize=11)
ax.set_xlabel('Time  t', fontsize=11)
ax.legend(fontsize=9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle='--', alpha=0.25)

fig.tight_layout()
fig.savefig('results/03_dw_tunneling_plot.png', dpi=150, bbox_inches='tight',
            facecolor='white')
plt.close(fig)
print("  Saved → results/03_dw_tunneling_plot.png")


# ═══════════════════════════════════════════════════════════
#  3.  DOUBLE WELL  —  ΔE vs barrier height
# ═══════════════════════════════════════════════════════════
sep("3 / 5   Tunnel splitting ΔE vs barrier height")

b_vals     = np.linspace(0.3, 2.5, 30)
delta_E_vals = []
tau_vals     = []

for b_val in b_vals:
    V_tmp = double_well(a=0.1, b=b_val)
    _, En_tmp, _ = solve(V_tmp, x_min=-10, x_max=10, N=800, num_states=4)
    dE = En_tmp[1] - En_tmp[0]
    delta_E_vals.append(dE)
    tau_vals.append(np.pi / dE)

delta_E_vals = np.array(delta_E_vals)
tau_vals     = np.array(tau_vals)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
fig.patch.set_facecolor('white')

ax = axes[0]
ax.semilogy(b_vals, delta_E_vals, color=C_MEAN, linewidth=2.2)
ax.set_xlabel('Barrier parameter  b', fontsize=11)
ax.set_ylabel('Tunnel splitting  ΔE  (log scale)', fontsize=11)
ax.set_title('Tunnel Splitting vs Barrier Height\n'
             'V(x) = 0.1x⁴ − bx²', fontsize=11, pad=8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle='--', alpha=0.3)

# Annotate: as barrier grows, ΔE drops exponentially → longer tunneling time
ax.annotate('Deeper barrier\n→ slower tunneling',
            xy=(2.0, delta_E_vals[22]), xytext=(1.3, delta_E_vals[22] * 5),
            fontsize=8.5, color='#444',
            arrowprops=dict(arrowstyle='->', color='#888', lw=1.2))

ax = axes[1]
ax.semilogy(b_vals, tau_vals, color=C_DW0, linewidth=2.2)
ax.set_xlabel('Barrier parameter  b', fontsize=11)
ax.set_ylabel('Tunneling period  τ = πℏ/ΔE  (log scale)', fontsize=11)
ax.set_title('Tunneling Period vs Barrier Height', fontsize=11, pad=8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle='--', alpha=0.3)

fig.suptitle('Quantum Tunneling: Higher Barrier = Exponentially Slower',
             fontsize=12, y=1.02)
fig.tight_layout()
fig.savefig('results/03_dw_tunneling_time.png', dpi=150, bbox_inches='tight',
            facecolor='white')
plt.close(fig)
print("  Saved → results/03_dw_tunneling_time.png")


# ═══════════════════════════════════════════════════════════
#  4.  ANIMATION — Harmonic oscillator coherent state
# ═══════════════════════════════════════════════════════════
sep("4 / 5   Animation: Gaussian wavepacket in HO")

NUM_FRAMES = 80
t_max_anim = 2 * np.pi / omega          # one full classical period

times_anim, prob_anim, mean_x_anim, dx_anim = run_time_series(
    psi0_coh, En_ho, psi_ho, x,
    t_max=t_max_anim, num_frames=NUM_FRAMES
)

# Precompute V for background
V_ho_vals = V_ho(x)
V_disp    = np.clip(V_ho_vals, -1, np.max(En_ho[:8]))

fig, ax = plt.subplots(figsize=(9, 5))
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#0d1117')

# Static: potential
ax.plot(x, V_disp, color='#8b949e', linewidth=1.5, alpha=0.7, zorder=3)

# Energy levels (faint)
for n in range(6):
    ax.axhline(En_ho[n], color='#30363d', lw=0.8, zorder=2)

# Dynamic: probability density (filled + line)
prob_scale = (En_ho[5] - En_ho[0]) * 1.2
init_prob  = prob_anim[:, 0] / (np.max(prob_anim[:, 0]) or 1) * prob_scale + En_ho[0] - 0.3

fill_obj = ax.fill_between(x, En_ho[0] - 0.3, init_prob,
                           color=C_PROB, alpha=0.55, zorder=5)
line_obj, = ax.plot(x, init_prob, color=CMAP(0.85), linewidth=1.6, zorder=6)
mean_line = ax.axvline(mean_x_anim[0], color=C_MEAN, lw=1.5,
                       linestyle='--', alpha=0.8, zorder=7)
time_text = ax.text(0.03, 0.96, '', transform=ax.transAxes,
                    color='#e6edf3', fontsize=10, va='top')
norm_text = ax.text(0.03, 0.88, '', transform=ax.transAxes,
                    color='#8b949e', fontsize=8.5, va='top')

ax.set_xlim(-7, 7)
ax.set_ylim(En_ho[0] - 1.2, En_ho[6] + 0.5)
ax.set_xlabel('x', color='#8b949e', fontsize=11)
ax.set_ylabel('Energy  /  |ψ|² (scaled)', color='#8b949e', fontsize=11)
ax.set_title('Coherent State — Harmonic Oscillator', color='#e6edf3',
             fontsize=12, pad=8)
ax.tick_params(colors='#8b949e')
for spine in ax.spines.values():
    spine.set_edgecolor('#30363d')


def update_ho(frame):
    global fill_obj
    prob  = prob_anim[:, frame]
    p_sc  = prob / (np.max(prob) or 1) * prob_scale + En_ho[0] - 0.3
    line_obj.set_ydata(p_sc)
    fill_obj.remove()
    fill_obj = ax.fill_between(x, En_ho[0] - 0.3, p_sc,
                               color=C_PROB, alpha=0.55, zorder=5)
    mean_line.set_xdata([mean_x_anim[frame], mean_x_anim[frame]])
    t = times_anim[frame]
    time_text.set_text(f't = {t:.2f}   (T = {t_max_anim:.2f})')
    norm = np.trapezoid(prob, x)
    norm_text.set_text(f'norm = {norm:.6f}')
    return line_obj, mean_line, time_text, norm_text


ani = FuncAnimation(fig, update_ho, frames=NUM_FRAMES,
                    interval=60, blit=False)
ani.save('results/anim_harmonic.gif',
         writer=PillowWriter(fps=20), dpi=100)
plt.close(fig)
print("  Saved → results/anim_harmonic.gif")


# ═══════════════════════════════════════════════════════════
#  5.  ANIMATION — Double well tunneling
# ═══════════════════════════════════════════════════════════
sep("5 / 5   Animation: Double well tunneling")

NUM_FRAMES_DW = 80
a_dw, b_dw = 0.1, 1.0
V_dw2      = double_well(a=a_dw, b=b_dw)
x, En_dw2, psi_dw2 = solve(V_dw2, x_min=-8, x_max=8, N=1000, num_states=20)

tau_dw, dE_dw = tunneling_time(En_dw2)
psi0_dw       = left_well_state(psi_dw2)

times_dw_anim, prob_dw_anim, mean_x_dw_anim, _ = run_time_series(
    psi0_dw, En_dw2, psi_dw2, x,
    t_max=tau_dw,           # exactly one full tunneling period
    num_frames=NUM_FRAMES_DW
)

V_dw2_vals = V_dw2(x)
V_dw2_disp = np.clip(V_dw2_vals, -2.5, 2.5)

fig, (ax_main, ax_bar) = plt.subplots(
    2, 1, figsize=(9, 6),
    gridspec_kw={'height_ratios': [4, 1]},
)
fig.patch.set_facecolor('#0d1117')
for a in [ax_main, ax_bar]:
    a.set_facecolor('#0d1117')

ax_main.plot(x, V_dw2_disp, color='#8b949e', linewidth=1.8, zorder=3)
ax_main.fill_between(x, V_dw2_disp, -3, alpha=0.08, color='#8b949e')
ax_main.axhline(En_dw2[0], color='#30363d', lw=0.8)
ax_main.axhline(En_dw2[1], color='#30363d', lw=0.8)
ax_main.axvline(0, color='#30363d', lw=1.0, linestyle=':')

E_base  = (En_dw2[0] + En_dw2[1]) / 2
p_scale = abs(En_dw2[1] - En_dw2[0]) * 6
init_p  = prob_dw_anim[:, 0] / (np.max(prob_dw_anim[:, 0]) or 1) * p_scale + E_base

fill_dw = ax_main.fill_between(x, E_base, init_p,
                               color=C_DW0, alpha=0.55, zorder=5)
line_dw, = ax_main.plot(x, init_p, color=CMAP(0.35), linewidth=1.6, zorder=6)
mean_dw  = ax_main.axvline(mean_x_dw_anim[0], color=C_MEAN,
                           lw=1.5, linestyle='--', alpha=0.85, zorder=7)
title_dw = ax_main.set_title('', color='#e6edf3', fontsize=12, pad=8)

ax_main.set_xlim(-7, 7)
ax_main.set_ylim(-2.8, 2.0)
ax_main.set_ylabel('Energy', color='#8b949e', fontsize=10)
ax_main.tick_params(colors='#8b949e')

# Tunnel progress bar
left_mask2  = x < 0
right_mask2 = x >= 0

P_L0 = np.trapezoid(prob_dw_anim[left_mask2, 0],  x[left_mask2])
bar_L = ax_bar.barh([''], [P_L0],        color=C_DW0, height=0.5, label='Left well')
bar_R = ax_bar.barh([''], [1 - P_L0], left=[P_L0], color=C_DW1, height=0.5, label='Right well')
ax_bar.set_xlim(0, 1)
ax_bar.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax_bar.set_xticklabels(['0%', '25%', '50%', '75%', '100%'],
                       color='#8b949e', fontsize=8)
ax_bar.tick_params(left=False, colors='#8b949e')
ax_bar.set_xlabel('Probability in each well', color='#8b949e', fontsize=9)
ax_bar.legend(loc='upper right', fontsize=8,
              facecolor='#161b22', labelcolor='#e6edf3', edgecolor='#30363d')
for spine in ax_bar.spines.values():
    spine.set_edgecolor('#30363d')
for spine in ax_main.spines.values():
    spine.set_edgecolor('#30363d')


def update_dw(frame):
    global fill_dw
    prob = prob_dw_anim[:, frame]
    p_sc = prob / (np.max(prob) or 1) * p_scale + E_base
    line_dw.set_ydata(p_sc)
    fill_dw.remove()

    # Color shifts from left (purple) → right (orange) based on mean position
    frac  = (mean_x_dw_anim[frame] + 4) / 8
    frac  = np.clip(frac, 0, 1)
    color = CMAP(0.15 + 0.55 * frac)
    fill_dw = ax_main.fill_between(x, E_base, p_sc,
                                   color=color, alpha=0.55, zorder=5)
    mean_dw.set_xdata([mean_x_dw_anim[frame], mean_x_dw_anim[frame]])
    t = times_dw_anim[frame]
    title_dw.set_text(f'Double Well Tunneling    t = {t:.2f}  /  τ = {tau_dw:.2f}'
                      f'    ΔE = {dE_dw:.4f}')

    P_L = np.trapezoid(prob[left_mask2],  x[left_mask2])
    P_R = np.trapezoid(prob[right_mask2], x[right_mask2])
    bar_L[0].set_width(P_L)
    bar_R[0].set_x(P_L)
    bar_R[0].set_width(P_R)
    return line_dw, mean_dw, title_dw


ani_dw = FuncAnimation(fig, update_dw, frames=NUM_FRAMES_DW,
                        interval=80, blit=False)
ani_dw.save('results/anim_double_well.gif',
            writer=PillowWriter(fps=15), dpi=100)
plt.close(fig)
print("  Saved → results/anim_double_well.gif")


# ── Summary ───────────────────────────────────────────────
print(f"\n{'═'*56}")
print("  Day 3 complete. Files in results/:")
for f in sorted(f for f in os.listdir('results') if '03' in f or 'anim' in f):
    size = os.path.getsize(f'results/{f}') // 1024
    print(f"    {f:<42}  {size:>4} KB")
print(f"{'═'*56}")