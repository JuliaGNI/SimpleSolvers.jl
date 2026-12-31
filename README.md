# SimpleSolvers

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://JuliaGNI.github.io/SimpleSolvers.jl/stable)
[![Latest](https://img.shields.io/badge/docs-latest-blue.svg)](https://JuliaGNI.github.io/SimpleSolvers.jl/latest)
[![PkgEval Status](https://juliaci.github.io/NanosoldierReports/pkgeval_badges/S/SimpleSolvers.svg)](https://juliaci.github.io/NanosoldierReports/pkgeval_badges/S/SimpleSolvers.html)
[![Build Status](https://github.com/JuliaGNI/SimpleSolvers.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaGNI/SimpleSolvers.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/JuliaGNI/SimpleSolvers.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaGNI/SimpleSolvers.jl)
[![DOI](https://zenodo.org/badge/doi/10.5281/zenodo.4317189.svg)](https://doi.org/10.5281/zenodo.4317189)
[![Aqua QA](https://juliatesting.github.io/Aqua.jl/dev/assets/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

SimpleSolvers.jl provides direct linear solvers, nonlinear root-finding solvers, line-search
algorithms, and derivative evaluators under a unified problem-and-solver interface built on
`GeometricBase`. It combines low-overhead pure-Julia implementations for generic array and numeric
types with wrappers for external libraries and optional package extensions.

## Installation

SimpleSolvers.jl requires Julia 1.12 or later. Install it from the Julia REPL:

```julia
using Pkg
Pkg.add("SimpleSolvers")
```

Optional package extensions activate automatically when you load the corresponding package
alongside `SimpleSolvers`:

- `RecursiveFactorization`: enables `RecursiveLU` for `Float32` and `Float64` matrices.
- `Sparspak`: enables `SparspakLU` for sparse direct LU factorizations on generic element types.
- `NeuralNetworkParameters`: enables `GradientAutodiff`, `GradientFiniteDifferences`, and
  `GradientFunction` on `NetworkParameters` trees.

## Features

- **Unified solver interface**: `solve`, `solve!`, `solve_with_status`, `solve_with_status!`,
  `Options`, `config`, `problem`, `solution`, `update!`, and `SolverState`, built on
  `GeometricBase`.
- **Direct linear solvers** (`LinearProblem`, `LinearSolver`, `factorize!`):
  - Dense LU: pure-Julia `LU` (with static-matrix caches for small systems and generic
    floating-point support), `LapackLU`, and `RecursiveLU` (via `RecursiveFactorization`).
  - Rank-revealing minimum-norm solvers: `PivotedQR`, `LapackPivotedQR`, `SVDSolver`, and
    `LapackSVDSolver`.
  - Sparse direct LU: `UmfpackLU` (`Float64` and `ComplexF64`) and `SparspakLU` (generic element
    types, via `Sparspak`).
- **Nonlinear solvers** (`NonlinearProblem`, `NonlinearSolver`, `NonlinearSolverState`,
  `NonlinearSolverStatus`, `assess_convergence`):
  - `NewtonSolver` (`Newton` and `QuasiNewton`),
  - `PicardSolver` (`Picard`) residual-safeguarded fixed-point iteration,
  - `DogLegSolver` (`DogLeg`) trust-region method.
- **Line search and bracketing** (`Linesearch`, `LinesearchProblem`, `LinesearchStatus`,
  `LinesearchOutcome`, `bracket_minimum`): `Static`, `Backtracking`, `Bisection`, `Quadratic`,
  `BierlaireQuadratic`, and `StrongWolfe`.
- **Derivative evaluation and diagnostics**:
  - Gradients: `Gradient`, `GradientAutodiff`, `GradientFiniteDifferences`, `GradientFunction`,
    and `check_gradient`.
  - Jacobians: `Jacobian`, `JacobianAutodiff`, `JacobianFiniteDifferences`, `JacobianFunction`,
    `check_jacobian`, and `print_jacobian`.
  - Hessians: `Hessian`, `HessianAutodiff`, `HessianFunction`, and `check_hessian`.

## Quick Start

### Linear Systems

Solve $Ax = b$ directly or reuse a pre-allocated `LinearSolver` in place:

```julia
using SimpleSolvers

A = [1.0 2.0 3.0; 5.0 7.0 11.0; 13.0 17.0 19.0]
b = [1.0, 2.0, 3.0]
lp = LinearProblem(A, b)

# One-shot solve
x = solve(LU(), lp)

# Reuse a pre-allocated solver in place
ls = LinearSolver(LapackLU(), lp)
solve!(x, ls, lp)
```

### Nonlinear Systems

Solve $F(x) = 0$ with `solve`, or allocate a solver and `SolverState` once for repeated in-place
solves:

```julia
using SimpleSolvers

F!(y, x, params) = (y .= x .^ 2 .- 2)
prob = NonlinearProblem(F!, zeros(1))

# One-shot solve with Newton's method and a backtracking line search
x = solve([1.0], prob, Newton(); linesearch = Backtracking())

# Reuse a pre-allocated solver and state in place
x0 = [1.0]
solver = NewtonSolver(x0, prob; linesearch = StrongWolfe())
state = SolverState(solver)
solve!(x0, solver, state)
```

## Documentation

Full API reference and manuals are available for the
[stable release](https://JuliaGNI.github.io/SimpleSolvers.jl/stable) and the
[latest development version](https://JuliaGNI.github.io/SimpleSolvers.jl/latest). The manual
covers gradients, Jacobians, Hessians, line-search methods and conditions, convergence and
stopping criteria, trust-region methods, linear solvers, and references.

## References

If you use SimpleSolvers.jl in your work, please consider citing it by

```bibtex
@misc{Kraus:2020:SimpleSolvers,
  title={SimpleSolvers.jl: Simple linear and nonlinear solvers in Julia},
  author={Kraus, Michael},
  year={2020},
  howpublished={\url{https://github.com/JuliaGNI/SimpleSolvers.jl}},
  doi={10.5281/zenodo.4317189}
}
```

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and git
hooks.
