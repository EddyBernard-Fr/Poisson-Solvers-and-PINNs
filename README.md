# Poisson Solvers and Physics-Informed Neural Networks

**A numerical study of the Poisson equation using finite differences, finite elements, and physics-informed neural networks (PINNs).**

This project combines mathematical analysis, Python implementations, automated tests, and reproducible experiments. The goal is to understand **accuracy, convergence, computational cost, and practical limitations** of classical numerical methods and PINNs on a common model problem.

The work develops in three stages:

1. **One-dimensional Poisson problem:** finite differences, piecewise-linear finite elements, error estimates, conditioning, and dense/sparse/banded linear solvers.
2. **Two-dimensional Poisson problem:** five-point finite differences, triangular $P_1$ finite elements, stiffness-matrix assembly, quadrature, and convergence studies.
3. **Physics-informed neural networks:** automatic differentiation, soft and exact Dirichlet conditions, Adam and L-BFGS optimization, checkpointing, and a final comparison with the classical solvers.

## Model problem

The main benchmark solves

$$
\begin{cases}
-\Delta u(x,y)=2\pi^2\sin(\pi x)\sin(\pi y), & (x,y)\in(0,1)^2,\\
u=0, & (x,y)\in\partial(0,1)^2.
\end{cases}
$$

Its exact solution is

$$
u(x,y)=\sin(\pi x)\sin(\pi y).
$$

This manufactured solution makes it possible to measure the approximation errors directly.

## Implemented methods

| Method | Implementation | Main features |
| --- | --- | --- |
| **Finite differences (FD)** | Five-point discretization of $-\Delta$ | Sparse Kronecker-sum matrix and sparse linear solve; bilinear reconstruction for common-grid validation |
| **Finite elements (FEM)** | Continuous piecewise-affine $P_1$ elements on a structured triangular mesh | Barycentric basis functions, local stiffness matrices, global assembly, triangle quadrature, and piecewise-affine reconstruction |
| **PINN** | Fully connected `2-32-32-32-1` network with `tanh` activations | PyTorch automatic differentiation of the Laplacian, PDE residual loss, boundary penalties or exact homogeneous Dirichlet conditions, Adam and L-BFGS |

The PINN architecture has **2,241 trainable parameters**. In the exact-boundary variant, the network output is multiplied by $16x(1-x)y(1-y)$, which vanishes on the four sides of the unit square.

## Numerical results

The benchmark uses a common **51 × 51 validation grid**. The principal indicators are:

- $E_\infty$: maximum absolute error **on the grid**;
- **RMSE**: square root of the mean squared error **on the grid**;
- **wall-clock time**: linear-system assembly/solution for FD and FEM, versus network training for PINNs.

Selected results from one recorded run:

| Method | Resolution / training | Grid $E_\infty$ | Grid RMSE | Computation time |
| --- | ---: | ---: | ---: | ---: |
| FD + bilinear interpolation | $n=32$ | `1.510e-3` | `4.408e-4` | `0.00279 s` |
| FEM $P_1$ | $n=32$ | `3.519e-3` | `1.488e-3` | `1.134 s` |
| FD + bilinear interpolation | $n=64$ | `3.893e-4` | `1.129e-4` | `0.00963 s` |
| FEM $P_1$ | $n=64$ | `9.081e-4` | `3.798e-4` | `4.590 s` |
| PINN + Adam | 3,000 Adam updates | `3.950e-4` | `1.266e-4` | `27.69 s` |
| PINN + Adam + L-BFGS | Adam + 20 L-BFGS `step` calls | `4.145e-4` | `1.564e-4` | `28.84 s` |

The complete measurements, including all four mesh sizes $n=8,16,32,64$, are provided in [`results/generated/benchmark_df_ef_pinn.csv`](results/generated/benchmark_df_ef_pinn.csv).

**Important observation:** L-BFGS reduces the PINN's sampled PDE-residual loss from approximately `1.310e-3` to `3.023e-4`, yet the grid maximum error increases slightly (`3.950e-4` to `4.145e-4`). Reducing a loss evaluated at finitely many collocation points does not automatically improve accuracy on a separate validation grid.

### Convergence on the common validation grid

![Finite-difference, finite-element and PINN error comparison](figures/generated/benchmark_erreurs_vs_h.png)

### Computational time versus accuracy

![Computation time versus discrete maximum error](figures/generated/benchmark_temps_vs_erreur.png)

### Spatial distribution of the errors

![Error maps for finite differences, finite elements and PINNs](figures/generated/benchmark_cartes_erreurs.png)

### How to interpret the comparison

- The grid errors are **discrete** metrics, **not** continuous $L^2$, $H^1$, or exact uniform norms.
- FD and FEM are compared using different, explicitly stated reconstructions: **bilinear** for FD, **piecewise affine** for FEM $P_1$.
- The reported FD/FEM costs include assembling or constructing and solving their systems; PINN costs include training **from scratch**. The measurements do not compare equivalent computational tasks in every possible application.
- The selected PINN experiment uses fixed collocation points and one random seed. Timings depend on the machine, library versions, and implementation. The results should not be interpreted as a general ranking of numerical methods.

## Project structure

```text
src/poisson_project/
    problems.py              # Exact solutions and source terms (NumPy)
    problems_torch.py        # Exact solution and source term (PyTorch)
    finite_differences.py    # Finite-difference solvers
    finite_elements.py       # P1 finite-element solvers
    quadrature.py            # Triangle integration rules
    reconstruction.py        # Bilinear FD and piecewise-affine FEM reconstruction
    pinn.py                  # Networks, automatic Laplacian, PDE residual
    sampling.py              # Collocation and boundary-point generation
    training.py              # PINN losses, Adam and L-BFGS training
    checkpoints.py           # Save/restore models and optimizers
    evaluation_pinn.py       # Validation grid and PINN errors
experiments/                  # Scripts for convergence and benchmark experiments
tests/                        # Automated numerical and mathematical checks
results/generated/            # CSV results and selected arrays
figures/generated/            # Benchmark figures
reports/                      # Detailed mathematical reports (French)
pyproject.toml                 # Python package configuration
README.md
```

## Installation

Use a recent Python 3 version in a virtual environment. From the project root:

```bash
python -m venv .venv
```

Activate it on Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install the project and the experiment/test dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev,pinn]"
```

> **Package configuration:** the command above uses the `dev` and `pinn` optional dependency groups. Check that they are defined in your local `pyproject.toml` before publication. If the extras are named differently, adjust this command accordingly.

## Running the tests

```bash
python -m pytest -q
```

The tests cover analytical solutions and boundary values, finite-difference and FEM construction, quadrature, network derivatives and residuals, optimizer updates, checkpoint continuation, and reconstruction consistency.

## Reproducing the experiments

Run commands from the **repository root**:

```bash
# FD convergence in two dimensions
python experiments/step2_convergence_2d.py

# P1 finite-element convergence
python experiments/step2_fem_convergence.py

# Soft Dirichlet penalty comparison
python experiments/step3_penalty_comparison.py

# Common Adam checkpoint, followed by optimizer comparison
python experiments/step3_pretrain_checkpoint.py
python experiments/step3_optimizer_comparison.py

# Final FD / FEM / PINN benchmark
python experiments/step4_benchmark_df_ef_pinn.py
```

Experiment outputs are written to `results/generated/` and `figures/generated/`. The full benchmark trains the PINN from its initial parameters and can take longer than the classical linear solves. Training checkpoints are intentionally excluded from version control; they can be regenerated with the scripts.

## Mathematical reports

The accompanying reports are in French and include definitions, propositions, proofs, numerical methods, experiments, and limitations:

- [Stage 1 — 1D Poisson: finite differences and finite elements](reports/step1_poisson_1d.pdf)
- [Stage 2 — 2D Poisson: finite differences, $P_1$ FEM and quadrature](reports/step2_poisson_2d.pdf)
- [Stage 3 — PINNs and the final benchmark](reports/step3_pinn_benchmark.pdf)

## Scope and next steps

This is a focused scientific-computing study of a model Poisson equation, not a general-purpose PDE library. Natural extensions include other geometries and boundary conditions, higher-order elements, multiple random seeds, adaptive collocation, and comparisons under matched computational budgets.
