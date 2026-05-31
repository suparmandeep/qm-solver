# ⚛️ QM Solver — 1D Quantum Mechanics Numerical Solver
[![Open in nbviewer](https://img.shields.io/badge/render-nbviewer-orange?logo=jupyter)](https://nbviewer.org/github/suparmandeep/qm-solver/blob/main/QM_Solver_Tutorial.ipynb)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suparmandeep/qm-solver/blob/main/QM_Solver_Tutorial.ipynb)

A Python toolkit that numerically solves the **1D time-independent Schrödinger equation** using the finite difference method. Built as a summer project at IISER Kolkata.

$$-\frac{\hbar^2}{2m}\frac{d^2\psi}{dx^2} + V(x)\psi(x) = E\psi(x)$$

---

## 📸 Results

| Harmonic Oscillator | Double Well Tunneling |
|---|---|
| ![Harmonic Oscillator](results/02_harmonic_oscillator.png) | ![Double Well](results/04b_double_well_tunneling.png) |

| Morse Potential | Kronig-Penney Band Structure |
|---|---|
| ![Morse](results/04a_morse_summary.png) | ![KP](results/04e_kp_band_structure.png) |

---

## ✨ Features

- **8 built-in potentials** — infinite well, harmonic oscillator, finite well, double well, step, Morse, Kronig-Penney, custom
- **Exact time evolution** via spectral decomposition — no approximation
- **Animations** — coherent state oscillation + quantum tunneling GIFs
- **Validation** against analytical solutions (error < 0.15%)
- **Interactive Jupyter notebook** with ipywidgets sliders
- **Custom potential CLI** — type any V(x) formula and solve instantly
- Modular, well-documented code — easy to extend

---

## 📁 Project Structure

```
qm-solver/
│
├── potentials.py          # 8 V(x) definitions
├── solver.py              # Hamiltonian builder + eigenvalue solver
├── evolve.py              # Time evolution engine
├── visualize.py           # 5 publication-quality plot types
├── custom.py              # Interactive CLI tool
│
├── main.py                # Day 1: validation tables
├── run_day2.py            # Day 2: static plots
├── run_day3.py            # Day 3: animations + tunneling
├── run_day4.py            # Day 4: Morse + Kronig-Penney
├── run_all.py             # Run everything at once
│
├── build_notebook.py      # Generates the Jupyter notebook
├── QM_Solver_Tutorial.ipynb  # Interactive tutorial (34 cells)
│
├── requirements.txt
├── .gitignore
└── results/               # Auto-generated output (gitignored)
```

---

## 🚀 Getting Started

### Install
```bash
pip install -r requirements.txt
```

### Run all scripts
```bash
python run_all.py
```

### Open interactive notebook
```bash
jupyter notebook QM_Solver_Tutorial.ipynb
```

### Explore custom potentials
```bash
python custom.py
```

---

## 🧪 Validation

| Potential | Formula | Max error |
|---|---|---|
| Harmonic Oscillator | $E_n = \hbar\omega(n+\frac{1}{2})$ | 0.003% |
| Infinite Square Well | $E_n = n^2\pi^2\hbar^2/2mL^2$ | 0.15% |

---

## 📊 Potentials

| # | Potential | Formula | Key Physics |
|---|---|---|---|
| 1 | Infinite Square Well | $V=0$ inside, $\infty$ outside | $E_n \propto n^2$ |
| 2 | Harmonic Oscillator | $\frac{1}{2}m\omega^2x^2$ | Equally spaced levels |
| 3 | Finite Square Well | $-V_0$ inside, $0$ outside | Tunneling into walls |
| 4 | Double Well | $ax^4 - bx^2$ | Tunneling, $\tau=\pi\hbar/\Delta E$ |
| 5 | Step Potential | $0$ or $V_0$ | Reflection & transmission |
| 6 | Morse Potential | $D(1-e^{-a(x-x_e)})^2-D$ | Anharmonicity, dissociation |
| 7 | Kronig-Penney | Periodic wells | Band gaps, semiconductors |
| 8 | Custom | Any formula | You decide |

---

## 🔧 Add Your Own Potential

```python
# In potentials.py
def my_potential(param=1.0):
    def V(x):
        return param * x**4 - x**2
    V.__name__ = "My Potential"
    return V

# Use it anywhere
from solver import solve
from visualize import plot_summary

V = my_potential(param=0.1)
x, En, psi = solve(V, x_min=-8, x_max=8, N=1000, num_states=6)
plot_summary(x, En, psi, V, title="My Potential")
```

---

## 📚 References

- Griffiths, D.J. — *Introduction to Quantum Mechanics* (2nd ed.)
- Thijssen, J.M. — *Computational Physics* (Cambridge University Press)
- Koonin, S.E. — *Computational Physics*

---

## 🛠️ Built With

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.x-013243?logo=numpy)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-11557c)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-orange?logo=jupyter)

---

## 👤 Author

Mandeep
BS-MS, IISER Kolkata
Summer Project 2026

---

## 📄 License

MIT License — free to use, modify, and share.
"# qm-solver" 
