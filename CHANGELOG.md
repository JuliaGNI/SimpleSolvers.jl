# Changelog

All notable changes to SimpleSolvers.jl are documented here.

## [Unreleased]

### Changed

- **Allocation tests take the minimum of warm readings through `min_allocated`.** Added
  `test/helpers/allocations.jl` defining `min_allocated` (one warm-up call followed by the minimum
  of 5 warm `@allocated` readings behind a function barrier, with unit tests and a positive control
  in `test/base/jacobian.jl`), and migrated all 16 allocation assertions across
  `test/base/jacobian.jl`, `test/linear/linear_solvers.jl`, `test/linesearch/linesearch.jl`, and
  `test/nonlinear/nonlinear_solver.jl` to read through it. Stateful `solve!` checks in
  `test/linesearch/linesearch.jl` and `test/nonlinear/nonlinear_solver.jl` reset the initial
  iterate before each reading, and the aliased `UmfpackLU` `ldiv!` check resets the right-hand side
  before each reading. No source file changes.
- **Standardised `test/quality/explicit_imports.jl`.** Enabled `all_explicit_imports_are_public`
  and `all_qualified_accesses_are_public` with explicit owner-annotated ignore lists, narrowed
  `no_stale_explicit_imports` to ignore only `:SparseMatrixCSC` (relates to #210, still tracked as
  `@test_broken`), and added dedicated `test_explicit_imports` checks for all three package
  extensions (`SimpleSolversNeuralNetworkParametersExt`, `SimpleSolversRecursiveFactorizationExt`,
  and `SimpleSolversSparspakExt`). No source file changes.

## [0.14.5] — 2026-12-11

### Changed

- **A cancelled step of `Dependents.yml` gives an inconclusive row.** When a step of a dependent
  is cancelled, as after the job's timeout, the row names the cancelled step as inconclusive, and
  the job fails. Before, `.github/dependents.jl` stopped with "cannot classify" and wrote no row.
  An excluded dependent stays excluded.

### Fixed

- **The `JacobianAutodiff` functor `jac(J, x, params)` is allocation-free.** With more inputs than
  the ForwardDiff chunk threshold (12), `ForwardDiff.jacobian!` runs in chunk mode and calls
  `reshape(result, m, n)`, which allocates a 48-byte array object on every call (measured on
  Julia 1.13), that is once per Jacobian evaluation. A dense `Matrix` Jacobian is now passed
  wrapped in the internal `SimpleSolvers.FixedShapeMatrix`, whose `reshape` to its own size
  returns itself; a view or a sparse matrix is passed as it is. For `n = 16`, 24 and 48 the
  evaluation allocates 0 bytes instead of 48, at unchanged time. An integration whose nonlinear
  system has more than 12 unknowns no longer allocates per Jacobian evaluation. The functor
  returns `J`, as before.

## [0.14.4] — 2026-11-14

### Changed

- **The `[compat]` lower bounds are ones that resolve and pass the test suite on Julia 1.12**
  (compat only; the code does not change). The CI `Downgrade` job resolves `Project.toml` and
  `test/Project.toml` together at their lower bounds and runs the suite there. Fixes K18.
  - `ForwardDiff` `0.10` → `0.10.26`: `ForwardDiff` 0.10.0–0.10.25 require `NaNMath` 0.2.2–0.3,
    and this package requires `NaNMath` 1.
  - `Sparspak` `0.3` → `0.3.10`: the extension calls
    `Sparspak.SparseCSCInterface.sparspaklu!` with the keyword `allow_pattern_change`.
    `SparseCSCInterface` first exists in 0.3.3, and the keyword first exists in 0.3.10.
  - `RecursiveFactorization` `0.2` → `0.2.15`: with 0.2.0 and with 0.2.13 the resolved
    dependency stack contains `ArrayInterface` 3, which does not precompile on Julia 1.12.
    With 0.2.14, `factorize!` of `RecursiveLU` on a 50×50 matrix allocates 33632 bytes, and the
    test asserts zero allocations; 0.2.15 allocates nothing.
  - In `test/Project.toml`, `Aqua` `0.8` → `0.8.14`: the piracy check of earlier releases reads
    the field `TypeName.mt`, which Julia 1.12 removes. 0.8.14 is the first release that reads
    `Core.methodtable` instead.
  - In `test/Project.toml`, `JET` `0.9, 0.10, 0.11, 0.12` → `0.10.1, 0.11, 0.12`: JET 0.9
    requires Julia 1.11, and JET 0.10.0 throws `unhandled LimitedAccuracy` in `report_opt` of
    `solve!`; 0.10.1 is the first release that calls `ignorelimited` there.
- **A pull request that changes `src/`, `ext/` or `Project.toml` runs the `core` tests of the 9
  direct dependents against the pull request** (`.github/workflows/Dependents.yml`, advisory). The
  list is `.github/dependents.toml`, written by `harness dependents`. Each dependent has a setup
  step (`Pkg.develop` of this package) and a test step. A dependent whose setup or tests fail runs
  again against `main`: a failure that `main` does not have fails the job as a regression, failed
  tests on both are reported as known red, a failed setup against `main` is reported as
  inconclusive and also fails the job, and a version outside a dependent's `[compat]` is reported
  as excluded.

### Fixed

- **The `UmfpackLU` solve is allocation-free on Julia 1.14 too.** From 1.14, the UMFPACK
  factorization of `SparseArrays` no longer holds its scratch space, and its `ldiv!` allocates
  that space on each call unless the keyword `workspace` passes one. The
  `SparseFactorizationCache` now carries a workspace for `UmfpackLU` from 1.14 and passes it; on
  1.12 and 1.13 its `workspace` is `nothing`, and the factorization keeps its own. On 1.14.0-alpha2,
  `ldiv!` with the 24×24 `Float64` matrix of the test allocated 1360 bytes per call and now
  allocates none. Fixes K17.
- **The `UmfpackLU` solve with `x === b` is allocation-free.** It used the two-argument
  `ldiv!(F, x)` of `SparseArrays`, which copies `x` into a new array on every call: at
  `n = 384`, 3136 bytes on 1.12 and 1.13, and 3328 bytes on 1.14.0-alpha2. The cache now holds that copy, `rhs` beside `workspace` in its `ws` field, and
  the solve allocates none on Julia 1.12, 1.13 and 1.14.0-alpha2. `SparseFactorizationCache`, which
  is not exported, takes a third type parameter for that field, so its four-argument constructor
  `SparseFactorizationCache{T, FT}(F, n, info, factorized)` no longer exists;
  `SparseFactorizationCache{T}(F, n)` is unchanged.
- **The `directions!` doctest rounds `direction₁` as it rounds `direction₂`.** The last digit of
  its first component differs between `aarch64` and the `x86_64` runners of CI.

## [0.14.3] — 2026-10-24

### Changed

- **Julia 1.12 is the floor** (`[compat] julia = "1.12"`, from 1.11). A patch release, because no
  API changes: a caller on Julia 1.11 can no longer install this version.
  The test in `test/quality/jet.jl` that checks the `Float32` and `Float16` line searches no
  longer binds `one(T)` to a local outside the merit closure, a form that existed because a
  closure capturing `T` inferred `one(T)` as `Any` on Julia 1.11: on 1.12.7 `JET.report_opt`
  of `solve_with_status` reports nothing for the closure that calls `one(T)` itself.
- **`SufficientDecreaseCondition` and `CurvatureCondition` check their numeric argument with
  `throw(AssertionError(...))` instead of `@assert`** (the constructor check `τ ≥ 0` and
  `0 < c < 1`; the error type and message are unchanged). `@assert` builds an interpolated
  message through a type barrier, which types the `AssertionError` argument `Any`, and JET 0.12,
  which requires Julia 1.12, reports that construction as a runtime dispatch in
  `solve_with_status` of `Backtracking` and `StrongWolfe` and in `solve!` of the nonlinear
  solvers, on every construction of the condition.

## [0.14.2]

### Changed

- **CI uploads coverage from the `Julia 1 - ubuntu-latest` job** instead of `Julia min`, and a
  test job saves the Julia cache only when it succeeds.
- **The `[compat]` entry admits `NeuralNetworkParameters = "0.4.2, 0.5"`** (compat only; this
  package's behaviour does not change), so that downstream packages that move to
  NeuralNetworkParameters 0.5 can load the weak-dependency extension with it. The extension and
  its tests pass unchanged against 0.5.0 and 0.4.2.
- `Pkg.test()` no longer runs the doctests. `test/quality/doctests.jl` is now the group `doctests`, which an empty `ARGS` does not run; `Pkg.test(test_args = ["doctests"])` runs it. In CI the Doctests job stays their runner, so the test matrix no longer runs them a second time.

### Documentation

- **Documentation no longer requires a TeX toolchain.** The dogleg TikZ figures have moved to the
  GeometricFigures package and are published as SVGs. The trust-region page links to these
  published figures, and `docs/make.jl` drops the TeX build step and loads the GeometricFigures
  stylesheet `figures.css`, which shows the figure of the active Documenter theme. The
  Makefile and TikZ sources in `docs/src/trust_region/` and `docs/src/tikz/` are gone. Building
  documentation locally and the GitHub Documenter workflow no longer require pdflatex or poppler.
- The light and dark plots on the line-search pages now switch with the Documenter theme, through
  `figures.css`, and no longer with the browser's `prefers-color-scheme`. The two
  `prefers-color-scheme` image rules in `docs/src/assets/extra_styles.css` are gone.

## [0.14.1]

### Added

- **`GradientFiniteDifferences(F, ps::NetworkParameters)`** computes finite-difference gradients
  directly on a neural-network parameter set, capturing the layout in a closure so that finite
  differences run on the flat vector while `F` sees the shape it was written for. The element
  type comes from `ps` itself, matching [`GradientAutodiff(F, ps::NetworkParameters)`](@ref).

### Changed

- **Test infrastructure reorganized:** Tests now organize to mirror the package structure, with
  dependencies isolated in `test/Project.toml`. Doctests run everywhere as part of the suite
  with `manual = true`, removing the `SIMPLESOLVERS_DOCTESTS` environment variable gate.
  `runtests.jl` selects test groups via command-line arguments (`core` or `slow`; empty runs both).
  The JET file runs again (see the `test/quality/jet.jl` entry below).
  The print-statement tests run again and are `@test_broken` (issue #195). The benchmark and
  profile scripts, which hold no test, move from `test/` to `scripts/`. Two test files now fix
  their random seed.
- **`test/nonlinear/nonlinear_solver.jl` asserts `!needs_refresh(state)` directly**, not
  `== false`, so a non-`Bool` result fails the test. No source file changes.
- **`test/Project.toml` no longer carries `[compat]` entries for dependencies of the root
  `Project.toml`**: ForwardDiff, LinearAlgebra, NaNMath, NeuralNetworkParameters,
  RecursiveFactorization, SparseArrays, Sparspak and StaticArrays. The test environment contains
  the package, so the root's bounds apply there; a copy could only repeat or narrow them.
  Test-only entries are unchanged.
- **The six allocation tests skipped under `--check-bounds=yes` or code coverage name issue
  #207** on their lines (`test/linesearch/linesearch.jl`, `test/nonlinear/nonlinear_solver.jl`).
- **An ExplicitImports guard runs in the `core` group.** `test/quality/explicit_imports.jl`
  fails on an import or a qualified access through a module other than the owner of the name,
  and on a self-qualified access. Its stale-import check is `@test_broken` (issue #210), see the
  entry below. The checks for implicit imports and for non-public names are off. ExplicitImports
  1.15 is a new test dependency.
- **`test/linesearch/linesearch.jl` drops unused locals.** No source file changes.
- **`test/quality/jet.jl` checks the hot path, not the whole package.** It holds one
  `JET.report_opt` line per entry point and element type, and no `JET.report_package` line:
  `report_package` still finds reports (issue #196), and the file does not assert on them. The
  entry points are the functions whose allocations the tests bound: `factorize!` and `ldiv!` of
  `LapackLU`, `RecursiveLU`, `PivotedQR` and `SVDSolver`, `ldiv!` of `UmfpackLU` (also analysed
  at the element types that the `SparspakLU` tests pass to the same method),
  `report_linesearch_status`, `solve_with_status` of each line search (`StrongWolfe`: at most
  64 bytes, the others zero), and `solve!` of a nonlinear solver with a state. Each line asserts
  that JET finds no runtime dispatch in SimpleSolvers or in the extension that the call reaches.
  On a Julia version that JET does not support, the file records one `@test_skip`. No source file
  changes.
- **`test/quality/explicit_imports.jl` loads Sparspak, and its stale-import check is
  `@test_broken` (issue #210).** `test/quality/jet.jl` loads Sparspak before this file runs, so the
  check now sees `SimpleSolversSparspakExt`, whose import of `SparseMatrixCSC` is unused. Loading
  Sparspak in the file itself gives the same result whatever ran before it. The check is off in
  `test_explicit_imports` and runs on its own line as `check_no_stale_explicit_imports`, so until
  #210 is fixed the suite does not detect a new stale import anywhere in the package. One test of
  this file goes from pass to broken.
- **The `[compat]` floors are raised to `GeometricBase = "0.15.0"` and
  `NeuralNetworkParameters = "0.4.2"`**, because GeometricBase 0.15 declares its stubs public and
  requires Julia 1.11, and NeuralNetworkParameters 0.4.2 is its first release that allows
  GeometricBase 0.15. The `julia = "1.11"` floor is unchanged. GeometricBase 0.14 users keep
  0.14.0.

### Fixed

- **`outer!(O, x, y)` now runs on device arrays** because it uses a broadcast `O .= x .*
  transpose(y)` instead of scalar element-wise operations. Such operations fail on GPU arrays
  when `allowscalar(false)` is set — the standard condition for ensuring GPU code respects the
  device. Shape mismatches now throw `DimensionMismatch` instead of raising an assertion,
  providing better diagnostics. This unblocks `GeometricOptimizers` 0.9's own device-safety
  fixes.

## [0.14.0]

### Changed

- `src/linear/lu_solver.jl` and `src/nonlinear/nonlinear_solver_state.jl` are now Unicode
  NFC-normalised. They stored `Ā` and `ȳ` as a base letter plus a combining mark, inherited from
  macOS rather than chosen. Nothing about the compiled code changes — Julia's parser normalises
  identifiers to NFC — but a `grep` pattern or an editor search typed in NFC now matches, where
  before it silently matched nothing. Both files are byte-equal to the NFC normalisation of their
  predecessor. One docstring line changes along with the identifiers — `update!`'s summary names
  `ȳ`, which recomposes with the field it describes — and no other string literal is affected.

  Both files carry doctests, and no changed line falls inside a doctest block; the doctests contain
  no barred name at all. `x̄` has no precomposed codepoint and could not have changed either way;
  `ȳ` and `Ā` do have one, and they are what recomposed.

**`Pkg.test()` now runs the doctests.** They were checked only by the documentation build and by
`CI.yml`'s pinned `Doctests` job, so a green local suite was no evidence that the examples in the
docstrings still worked. `test/doctest.jl` runs `doctest(SimpleSolvers; manual = false)` and
`test/runtests.jl` includes it as a final testset.

They stay off the CI test matrix, and that is deliberate rather than an oversight: doctest output
depends on the Julia version and on the architecture — the last ULP of an `ldiv!` result differs
between `x86_64` and `aarch64` — so a matrix entry that disagrees reports a real difference that is
not a defect. The guard is `ENV["CI"]`, and `SIMPLESOLVERS_DOCTESTS=true` forces them on anywhere,
that matrix included. The manual pages under `docs/src` are excluded, because they need the
documentation environment's own packages; the documentation build is what checks those.

`Documenter` is therefore a test dependency now, in `[extras]` and `[targets] test`. It is not a
runtime dependency and does not appear in `[deps]`.

### Breaking Changes

Code that passed `PivotedQR()` or `SVDSolver()` still compiles and still returns the minimum-norm solution, but now runs the pure-Julia kernel, which is slower on the four LAPACK element types. Callers who want the LAPACK kernel add the `Lapack` prefix. Both names were introduced one release ago, so the blast radius is small.

### Added

**Two new pure-Julia rank-revealing linear solvers.**

Version 0.13.3 added `PivotedQR` and `SVDSolver`, both LAPACK-backed and both restricted to `Float32`/`Float64`/`ComplexF32`/`ComplexF64`. NonlinearIntegrators computes in `Float16`, which LAPACK does not have, so neither was reachable from that work. `LU` already covered `Float16` because it is written in plain Julia loops; QR and SVD had no counterpart.

The naming now mirrors `LU`/`LapackLU` exactly — the plain name is the self-contained Julia implementation, the `Lapack` prefix delegates:

| method | kernel | element types |
|---|---|---|
| `PivotedQR` | pure Julia Businger–Golub QR plus a second QR for the complete orthogonal step | any `AbstractFloat` or `Complex{<:AbstractFloat}` |
| `LapackPivotedQR` | `geqp3` + `tzrzf` — this is 0.13.3's `PivotedQR`, renamed | `BlasFloat` |
| `SVDSolver` | pure Julia one-sided Jacobi | any `AbstractFloat` or `Complex{<:AbstractFloat}` |
| `LapackSVDSolver` | `gesdd` — this is 0.13.3's `SVDSolver`, renamed | `BlasFloat` |

See **Breaking Changes** above for the impact on existing code that uses `PivotedQR()` or `SVDSolver()`.

**What a caller gets that they did not have:**

1. **`Float16` and `BigFloat` rank-deficient systems are solvable.** A `Float16` Newton solve with a rank-deficient Jacobian now converges to the minimum-norm root through `Newton`, `QuasiNewton` and `DogLeg`. Verified in the test suite. Both methods prescale the matrix by a power of two before factorizing, which is what keeps every norm and dot product below `Float16`'s overflow at `65504`; the solution carries the factor back. A matrix whose entries are all subnormal, and one small enough that the reciprocal of a singular value overflows while the solution itself is representable, are both covered by the test suite.

2. **Both new methods are allocation-free in `factorize!` AND `ldiv!`**, for any `isbitstype` element type. Neither LAPACK-backed method is: their Julia wrappers allocate their own factors and workspace, and `ormrz` alone asks for 98496 bytes on every `LapackPivotedQR` solve. `BigFloat` is excluded — its arithmetic allocates per operation.

3. **`PivotedQR` reports the rank a Kahan matrix hides, where `LapackPivotedQR` does not.** Measured, reproducible, and now tabulated in `rank`'s docstring:

   | n | θ | `PivotedQR` | `LapackPivotedQR` | either SVD, and `LinearAlgebra.rank` | margin |
   |---|---|---|---|---|---|
   | 70 | 1.15 | 69 | 70 | 69 | 2·10⁴ |
   | 90 | 1.15 | 89 | 90 | 89 | 10⁸ |

   The cause is the pivot search. `geqp3` carries running column norms and downdates them; `PivotedQR` recomputes them exactly at every step, which costs a constant factor and here keeps the pivot order that exposes the small direction. It is a result on one adversarial family, not a guarantee.

   The margin is how far the smallest `|R_ii|` sits below the tolerance, and it is what makes a row worth quoting. The effect is visible over a much wider band of `n` and `θ`, but most of that band is a near miss — at `n = 90`, `θ = 1.35` the margin is `1.2`, which is a rounding difference between two Julia versions rather than a property of the algorithm. Only these two rows are pinned in the test suite.

**One caveat worth stating for `Float16`:** the inner products of a Jacobi rotation are summed in `Float32` for a `Float16` matrix. Summed in `Float16`, the sweep cannot drive the columns closer to orthogonal than `32 · eps(Float16)` — coarser than `rank_tolerance(SVDSolver(), Float16)` itself, i.e. the singular values would carry an error the size of the threshold deciding which of them are zero. Storage, results and the reported singular values stay in `Float16`. `rank_tolerance`'s docstring gained a `Float16` section: the default `sqrt(eps(Float16))` is `0.031` and the margins around it are one order rather than the eight a `Float64` caller has.

**Unchanged:** `default_linear_solver_method` still never returns a rank-revealing method — that remains a deliberate decision, documented in its docstring. No new dependency: GenericLinearAlgebra was read as a reference only.

### Fixed

`factorize!` on a rank-revealing solver now clears the cache's `factorized` flag before it decomposes, not only after. Previously a `factorize!` that threw on its second or later call left the flag set from the first, so `rank`, `singular_values` and `ldiv!` went on answering for the matrix before it, with no indication that the factorization they describe had failed. Present since these methods arrived in 0.13.3; this release adds a new way to reach it, since the one-sided Jacobi sweep in `SVDSolver` raises when it does not converge.

The documentation builds again. `docs/make.jl` compiles the two dogleg figures from their TikZ
sources before Documenter runs, and the workflow installed no TeX toolchain, so every build since
the workflows were unified died with `pdflatex: No such file or directory` before Documenter saw a
single page — which meant no documentation change had been checked on CI for as long as that
lasted. The workflow now installs `texlive-latex-base`, `texlive-latex-extra`, `texlive-pictures`
and `poppler-utils`.

**If you build the documentation locally you now need `poppler`, not ImageMagick.**
`docs/src/trust_region/Makefile` rasterises with `pdftocairo` instead of `convert`, because
ImageMagick's default policy on Ubuntu refuses to read a PDF and patching `policy.xml` on the
runner is the more fragile of the two fixes. The `-transp` flag is load bearing: by default
`pdftocairo` fills the background opaque white, and the dark-theme figure draws its content in
white, so without the flag every label and the trust region circle vanishes into that background.

The same Makefile now calls `pdflatex` without `-shell-escape`. Neither TikZ source uses a feature
that needs the flag, and the documentation workflow runs this make step on every pull request, in a
job whose environment carries `DOCUMENTER_KEY`. With the flag in place, a `\write18` added to one of
the tracked sources would have run there. Both figures rasterise byte-identically without it.

`SVDSolver`'s documentation no longer overstates what its cache holds. `_decompose!`'s docstring said
that `A = UΣV*` "stays exact" and that the loss of `U*U = I` is something "no caller can observe".
Neither held. The columns beyond the rank are zeroed while the singular values they belong to are
kept, so what the cache reconstructs is the rank-`r` truncation — the discarded values sit at or
below the rank tolerance times the largest — and `cache(lsolver)` hands back the whole `SVDCache`, so
`U` is reachable through it. Documentation only: no behaviour changes, and `ldiv!` was always
correct, because it zeroes those coordinates before the second product.

## [0.13.3]

### Added

**Two rank-revealing linear solvers, `PivotedQR` and `SVDSolver`.** Every method here until now
has been an LU, and an LU has exactly one answer for a singular matrix: a `SingularException`.
That is the right answer when a singular matrix means something has gone wrong — a Jacobian
that has lost a row, a model that is not identifiable — and the wrong one when the deficiency
*is* the problem: a residual with a continuous symmetry, an over-parametrised ansatz, a
constraint implied by the others. Such a system is still consistent, so solutions exist; there
is simply a whole affine family of them and no LU can pick one.

These two return the **minimum-norm** member of that family. On a consistent system that is an
exact solution with no component along the null space at all; on an inconsistent one it is the
minimum-norm least-squares solution, the same thing `pinv(A; rtol) * b` computes.

| | decomposition | reports |
|---|---|---|
| `PivotedQR` | complete orthogonal, `geqp3` + `tzrzf` — LAPACK's `gelsy` split into a `factorize!` and an `ldiv!` | the numerical rank |
| `SVDSolver` | singular value decomposition, `gesdd` | the rank **and** the spectrum, via `SimpleSolvers.singular_values` |

Both are `LinearSolverMethod`s like any other: `factorize!`, `LinearAlgebra.ldiv!`, `solve!`
and `solve` behave the same way, and either can be handed to a `NewtonSolver` or a
`DogLegSolver` as its `linear_solver_method`. `LinearAlgebra.rank` reads the numerical rank
back off a factorization that has already been computed, so it costs nothing on top of the
solve — which makes "how many degrees of freedom does my residual actually see?" a question
answerable in passing rather than a separate experiment.

One caveat on that number, and on the minimum-norm property that rests on it: `SVDSolver`
counts singular values, so its rank is `LinearAlgebra.rank(A; rtol)` exactly. `PivotedQR` reads
the `R` diagonal, which *bounds* the singular values without equalling them, so there are
matrices — a Kahan matrix is the classical one — where the pivoting never exposes the small
direction and the reported rank comes out too high. Everything downstream is then computed for
the rank that was found, not the one the spectrum has. Where the rank itself is the result
rather than a step toward one, ask `SVDSolver`.

Which to choose follows the ratio of solves to factorizations rather than the size of the
matrix. `PivotedQR` has the cheaper factorization and the more expensive solve, `SVDSolver`
the reverse — so one solve per factorization, which is what a Newton step is, favours
`PivotedQR` on the sum: by 3.2× at `n = 13`, and by 2.2–2.7× from `n = 40` to `n = 384`.
Neither `factorize!` is allocation-free, unlike every LU here;
`SVDSolver`'s `ldiv!` is, and `PivotedQR`'s is not. The measured table is in `PivotedQR`'s
docstring and the script that produced it is `scripts/benchmark_rank_revealing.jl`.

**The rank tolerance is an option**, `PivotedQR(; rtol = …)`, and `missing` — the default —
resolves it to `sqrt(eps(real(T)))` from whichever element type the method is handed. That is
looser than `LinearAlgebra.rank`'s `n * eps`, deliberately: `SimpleSolvers.rank_tolerance`
gives the reasoning. It is the one number that decides whether a direction is dropped or
amplified, and on a matrix with no gap in its spectrum it is the whole answer, so it is
documented rather than buried.

**`default_linear_solver_method` is unchanged, and that is a decision rather than an
oversight.** A dense `Float32`/`Float64` matrix still resolves to `LapackLU`. For almost every
caller a singular matrix is a bug and the exception is how they find out; a minimum-norm step
returned by default would replace that report with a plausible-looking wrong answer, on
exactly the problems where it matters most. Rank tolerance is opted into.

Both are restricted to LAPACK's four element types — `Float32`, `Float64`, `ComplexF32`,
`ComplexF64` — and to square matrices. The rectangular least-squares problem these
decompositions also solve is not exposed, because the rest of the `LinearSolver` interface is
built around one dimension.

## [0.13.2]

**The parameter-set seam moves here from `GeometricOptimizers`.** Three methods that package
carried — the two `Gradient` constructors that take a set of neural network parameters, and
`alloc_h` for one — are this package's functions taking a `NeuralNetworkParameters` type, so it
owned neither side of any of their signatures. They are in a package extension here now, which is
where a method on somebody else's type belongs when the *function* is yours. This is
`GeometricOptimizers` issue
[#16](https://github.com/JuliaGNI/GeometricOptimizers.jl/issues/16), and goal 2 of the ecosystem
plan — "no type piracy in the GML ecosystem" — of which this is three of eight sites.

### Added

- **`ext/SimpleSolversNeuralNetworkParametersExt.jl`**, on a new weak dependency
  `NeuralNetworkParameters = "0.2.5"`, with three methods:

  | method | what it does |
  |---|---|
  | `GradientAutodiff(F, ps::ParameterSet)` | flattens `ps` once, captures the layout in a closure, hands `ForwardDiff` the flat vector |
  | `GradientFunction(F, ∇F!, ps::ParameterSet)` | the same, with `∇F!` called on the flattened parameters |
  | `alloc_h(ps::ParameterSet)` | `NaN`s of the size of the Hessian, sized by `flatlength` of a *zero* of `ps` |

  Each body is what `GeometricOptimizers` 0.6.0 had, with two changes. `alloc_h` writes `_zero` out
  as the `mapparameters(zero, ·)` it was — the part of it that was that package's, `_zero` on a
  lift, stays there as an owned method on `Manifold` — and takes its element type from
  `parameter_eltype` rather than from a `{T}` bound, so it reaches a mixed-precision set instead of
  failing to dispatch on one. It also allocates through `_nan`, so a non-floating-point set gets the
  explaining error rather than a `NaN` conversion failure.

  A weak dependency and not a hard one: `NeuralNetworkParameters` costs nothing to a caller who does
  not load it, and this package has no use for a parameter set otherwise. The extension loads
  automatically for anyone who has both — `GeometricOptimizers` does, so the methods reach it
  unchanged.

  The *element type comes from the parameters* rather than defaulting to `Float64`, which is the
  behaviour `ParameterHandling` had and which silently promoted a `Float32` network; and a
  `NeuralNetworkParameters.ParameterLayout` is a **value**, not the chain of closures that version
  returned, so it is type stable, storable and comparable.

- **`GradientAutodiff(F, x::AbstractMatrix)`**, in the package proper rather than the extension.
  `ForwardDiff` differentiates with respect to a vector, so `x` is flattened and `F` composed with
  the `reshape` that puts a candidate back. `GeometricOptimizers` had this as
  `GradientAutodiff(F, x::Matrix{T})`, which was piracy on the same grounds; `AbstractMatrix` rather
  than `Matrix` so that a package with its own matrix-like iterate falls through to it, or takes
  precedence with a method of its own — which is what that package still does for a `Manifold`,
  where the reconstruction is the manifold's constructor and not a `reshape`.

- **`test/network_parameters_tests.jl`**, which asserts all four here rather than only downstream.
  It checks the gradient against `ForwardDiff` on the flat form in both shapes a caller holds (a
  bare `NamedTuple` and a `NetworkParameters`), that `Float32` survives, that `alloc_h` is sized by
  the flattening and not by the entry count — `length(ps)` is the number of layers, 2 where the
  answer is 11 — and, with `which`, that each method's module *is* the extension. That last one is
  the property the move was for: without it a method that drifted back downstream would still pass
  every behavioural test here.

### Changed

- **`ext/SimpleSolversNeuralNetworkParametersExt.jl` takes `NetworkParameters`.**
  `NeuralNetworkParameters` 0.3.0 removes `ParameterSet`, the union these three methods were written
  on. `GradientAutodiff(F, ps)`, `GradientFunction(F, ∇F!, ps)` and `alloc_h(ps)` are unchanged in
  behaviour; a caller holding a bare `NamedTuple` wraps it, which shares the leaf arrays. Compat is
  `NeuralNetworkParameters = "0.3"`.

- **The tests were narrowed with the methods.** `test/network_parameters_tests.jl` had arrived with
  the extension, when the three methods took `ParameterSet`, and kept driving the bare-`NamedTuple`
  path after they stopped accepting one — so `GradientAutodiff(F, nt)` and `alloc_h(nt)` were a
  `MethodError` and the suite could not pass. Registry-blocked CI is why nothing said so: with
  `Unsatisfiable requirements` failing at `buildpkg`, a real test failure and a resolver failure are
  the same red X. Those cases are `@test_throws MethodError` now, which states the narrowing rather
  than contradicting it, beside a case showing that `NetworkParameters(nt)` shares the leaf arrays.

## [0.13.1]

### Changed

- **Julia 1.11 is the minimum**, up from the 1.10 LTS. It is what retires the two items below, and
  it is the floor the rest of this family of packages moves to in the same wave.

### Removed

- **`SimpleSolvers.HAS_PREALLOCATED_GETRF`** — the feature check that chose between the two
  `getrf!` forms — together with the fallback branch it guarded. Internal and unexported, but it
  carried a docstring, so it is named here rather than left to the item below;
  `test/linear_solver_tests.jl` pins it as gone.

### Fixed

- **`factorize!` is allocation-free for `LapackLU` on every supported version.** A
  `HAS_PREALLOCATED_GETRF` constant (`src/linear/lapack_lu_solver.jl`) selected between
  `LAPACK.getrf!(A, ipiv)` and the one-argument `getrf!(A)`, whose freshly allocated pivot vector
  then had to be copied into the cache. The two-argument form arrived *after* the 1.10 LTS, so the
  fallback was the LTS's alone — and it cost one `O(n)` allocation per factorization, **3.3 kB at
  `n = 384`**, in the *default* linear solver (see `default_linear_solver_method`) of every
  `NewtonSolver` and `DogLegSolver`. In a time-stepping loop that is once per Newton step of every
  time step.

  The constant's own docstring said what it would take: *"when the compat floor reaches 1.11 this
  constant and its `else` branch delete cleanly."* They do, and they have.

  Both figures re-measured on an Apple M4 Max rather than carried over. The fallback's cost is the
  pivot vector `LAPACK.getrf!(A)` returns: on Julia 1.10.11, `@allocated` on that call at `n = 384` is
  **3360 bytes**, and `hasmethod(LAPACK.getrf!, Tuple{Matrix{Float64},Vector{BlasInt}})` is `false`
  there and `true` from 1.11. After this change, on 1.11.9 at the same size, `factorize!` and `ldiv!`
  both measure **0**.

  Three test sites become unconditional assertions rather than version-dependent ones, which is
  strictly stronger than what they asserted before:

  | site | was | is |
  |---|---|---|
  | `test/linear_solver_tests.jl` | `== 0` or `< sizeof(Mbig) ÷ 4` | `@test (@allocated factorize!(sbig, Mbig)) == 0` |
  | `test/linesearch_tests.jl` | `skip` on two conditions | `skip` on `AS_A_CALLER_COMPILES_IT` alone |
  | `test/nonlinear_solver_tests.jl` | `DogLegSolver` skipped on two | the same `skip` as `PicardSolver` |

### Documentation

- **`LapackLU` is documented as delegating to LAPACK's `getrf`, which is what it calls.**
  `docs/src/linear/linear_solvers.md` said `LinearAlgebra.lu!` — precisely what it does *not*
  call, since `lu!` would allocate an `LU` to wrap the result.

- **Comments and docstrings throughout `src/` describe the package as it is.** Some twenty sites
  narrated a previous release ("these used to be the same field", "it used to be the other way
  round") where the *reason* was the point; each states that reason directly now. The regression
  annotations in `test/` are untouched: naming the bug an assertion guards is why the assertion
  exists.

- **`directions!` no longer cites Julia 1.10** for the `aarch64` value of `direction₂`. Re-measured:
  1.11.9, 1.12.7 and 1.13.0-rc3 all give `-0.22882877718014286` / `0.22882877718014286`.

## [0.13.0]

Three linear-solver backends, the sparse plumbing they need, and a better default.

Reported from downstream by
[PoissonBrackets.jl](https://github.com/JuliaGNI/PoissonBrackets.jl), where the question was
whether the factorization `LapackLU` had already cut from 74 % of an implicit step to ~14 %
was worth attacking further, and whether a sparse Jacobian could reach a linear solver at all.

### The default is now `LapackLU`, not `LU`

`LU()` was the default for every `NewtonSolver` and `DogLegSolver`. Its allocation-free
`MMatrix` path stops at `N_STATIC_THRESHOLD = 10`; above that it is a scalar triple loop with
no blocking. Measured on an Apple M4 Max against OpenBLAS, `factorize!` in microseconds:

| n | `LU(static=false)` | `LapackLU` | `RecursiveLU` |
|---:|---:|---:|---:|
| 12 | 0.24 | 0.63 | **0.14** |
| 64 | 22.9 | 10.8 | **6.65** |
| 128 | 182 | 59.6 | **42.5** |
| 384 | 6526 | **531** | 961 |
| 768 | 51109 | **1613** | 7349 |

and the scalar triangular solve is a further 3.5–4.5× behind `getrs` throughout. So any
caller with `n > 10` who did not know to pass `linear_solver_method` was on the slow path —
which is how the downstream 74 % happened in the first place.

`default_linear_solver_method(A)` now picks per *Jacobian prototype*, storage as well as
element type: `LapackLU` for a dense LAPACK element type, `LU` for any other dense one,
`UmfpackLU` for a sparse `Float64`/`ComplexF64`, and an `ArgumentError` for any other sparse
one — a sparse matrix is never densified for you. `LU()` remains the documented choice for a
dense `BigFloat`, `Rational` or static matrix, and passing it explicitly still works, sparse
matrix or not.

One consequence worth naming: `LapackLU`'s `factorize!` allocates the pivot vector on a Julia
without `LAPACK.getrf!(A, ipiv)` — the 1.10 LTS — so on that version a nonlinear solve now
pays one `O(n)` allocation per factorization where the old `LU` default paid none. 3.3 kB at
`n = 384`, against a factorization that is 12× faster. `ldiv!` is allocation-free on every
version, and on 1.11 and later so is `factorize!`.

This is a behaviour change — `getrf`'s pivot order differs from `LU`'s, so results move in the
last floating-point bits. It is why this is a minor release. The 3062 nonlinear-solver tests
pass unchanged.

### `RecursiveLU`, `UmfpackLU`, `SparspakLU`

```julia
solve!(x, prob, Newton(); linear_solver_method = RecursiveLU())
```

- **`RecursiveLU`** (extension, needs RecursiveFactorization.jl) — a pure-Julia recursive
  blocked dense LU. Faster than `LapackLU` for roughly `10 < n ≲ 200`, slower above it. It is
  an extension because its dependency is heavy and because the crossover is
  BLAS-dependent: with AppleAccelerate loaded, `LapackLU` wins from about `n = 64` upward.
  Restricted to `Float32`/`Float64` — RecursiveFactorization has no complex support — so it is
  *narrower* than `LapackLU`, and never selected automatically. Allocation-free on every Julia
  version.
- **`UmfpackLU`** (no extension, no new dependency: UMFPACK ships inside `SparseArrays`) — the
  sparse default for `Float64`/`ComplexF64`, and restricted to them: SuiteSparse converts a
  32-bit matrix in `lu`/`lu!` but has no 32-bit solve, and it does not handle `BigFloat` or
  `Rational` at all. For every other element type `default_linear_solver_method` **raises**,
  naming `SparspakLU()` (keeps the matrix sparse) and the dense method that would discard the
  sparsity — a sparse matrix is never densified for you, because that throws away structure the
  caller built on purpose and is their decision rather than a fallback's. On a
  periodic banded matrix at `n = 384`, 76 µs
  to factorize and 3.5 µs to solve, against `LapackLU`'s 525 + 22 on the same matrix densified
  — about 7×, rising to ~12× at `n = 1024` and a wash at `n = 64`.
- **`SparspakLU`** (extension, needs Sparspak.jl) — for the element types UMFPACK refuses.
  `BigFloat` works; `Rational{BigInt}` works *exactly*. Its factorization is the faster of the
  two by ~1.4× but its triangular solve is ~9× slower, which reverses that in a nonlinear
  solve, so `UmfpackLU` is the default where both apply.

Three things are deliberate:

- **`RecursiveLU` shares everything but the factorization with `LapackLU`.** RecursiveFactorization
  writes LAPACK-layout factors with LAPACK's pivot convention, so the cache, the `getrs`
  triangular solve, `singular_index` and all five `solve!` forms are common code — the new
  `PivotedLUMethod`/`PivotedLUCache` — and the extension is about twenty lines with `_getrf!`
  as its only hook. `LapackLU`'s behaviour, including the `HAS_PREALLOCATED_GETRF` branch for
  the 1.10 LTS, is unchanged.
- **RecursiveFactorization's threaded path is not exposed.** Under `julia -t12` on Julia 1.13
  it reproduced every sequential timing up to `n = 384`, so it does not parallelize at these
  sizes, and then stalled at `n = 512` with the workers parked in a condition wait inside
  LoopVectorization, on a factorization that takes 2.5 ms sequentially. `Val(false)` is
  hardcoded.
- **`SparspakLU` reports singularity that Sparspak itself does not.** Sparspak factorizes a
  singular matrix without complaint and the solve then returns non-finite numbers. `ldiv!`
  checks and raises `SingularException` — `O(n)` against an `O(nnz·fill)` factorization. Two
  consequences are documented on the method and cannot be papered over: `singular_index` is a
  flag rather than a pivot index, and it stays `0` until a solve has failed, so
  `DogLegSolver`'s pre-solve check for a singular Jacobian cannot fire. Prefer `UmfpackLU`
  with `DogLeg`.

### A sparse Jacobian can now reach the linear solver

It could not before, at seven separate points. `NewtonSolver` and `DogLegSolver` take a
`jacobian_prototype`, whose storage and sparsity pattern are adopted by the Jacobian, the
`LinearProblem` and the solver cache:

```julia
solver = NewtonSolver(x, y; F = F!, DF! = DF!, jacobian_prototype = J0)
```

- `fill_nan!`, `copy_matrix!` and `add_to_diagonal!` replace the broadcasts and the `diagind`
  view that assumed dense storage. The sparse methods touch stored entries only, so the
  pattern — structural information the symbolic factorization depends on — survives being
  cleared and refilled. `copy_matrix!` refuses a *differing* pattern rather than silently
  reallocating, and `add_to_diagonal!` returns immediately for the default
  `regularization_factor = 0`, which is a small free win for the dense path too.
- The `LinearSolver` is now built from the Jacobian prototype rather than from `y`.
  `LinearSolver(method, ::AbstractVector)` allocates a dense `zeros(T, n, n)`, so the
  constructors were building the prototype and then throwing it away. As a side effect a
  non-square Jacobian is now refused by `checksquare` instead of silently sizing the solver
  from `length(y)`.
- `alloc_rhs` keeps right-hand sides and solutions dense. `alloc_x(A[:, 1])` gave a *sparse*
  vector for a sparse matrix, and since `NaN * 0 != 0` the broadcast had to store every entry
  anyway — strictly worse than the `Vector` it should have been.
- `LU` now densifies a sparse input, as `LapackLU` already did. Before, it built a sparse cache
  and then threw from inside `factorize!`'s scalar loops on the first structurally-zero
  position it wrote to — a failure a long way from its cause.
- A sparse prototype requires an explicit `DF!`. `JacobianAutodiff` and
  `JacobianFiniteDifferences` produce dense matrices, so that combination is refused at
  construction rather than failing on the first iteration.

### Two things found by putting this to work downstream

- **`zero_like`.** The line search keeps a private Jacobian buffer, built as
  `zero(jacobianmatrix(cache))`. For a `SparseMatrixCSC` that returns a matrix with *no stored
  entries*, so the caller's `DF!` had nowhere to assemble into and the buffer's pattern no
  longer matched the solver's. `zero_like` keeps the pattern. This only ever bit a step that
  actually needed the line search, which is why the first sparse tests passed.
- **`UmfpackLU` can be silently wrong on a block-structured matrix.** A sparse direct solver
  relaxes pivoting to preserve sparsity, and on a matrix whose blocks have very different norms
  UMFPACK's ordering is not always up to it: on the `2N × 2N` Newton matrix of a mixed
  two-field formulation it returned a solution wrong by a factor of 150 — linear residual
  `2000×` the right-hand side — with `issuccess` returning `true`. `SparspakLU` and dense
  `LapackLU` both solved the same matrices correctly, and UMFPACK is accurate to `1e-14` on
  synthetic banded matrices at condition number `1e7`, so this is about the block structure
  rather than conditioning. Documented on the method, with the advice to check a residual on a
  new problem class. `UmfpackLU` stays the sparse default: it is the right choice for the
  banded, mesh-like patterns a discretisation usually produces.

### Extensions

The package gains an `ext/` directory and its first `[weakdeps]`. The convention, for anyone
adding a backend: the method *type* lives in `src/` so it is nameable and exported whether or
not the backend is loaded, with a stub that says what to import; the cache and methods live in
`ext/`. The stub dispatches on `::AbstractArray` and the extension on `::AbstractMatrix{T}`,
one step more specific, so loading the extension *adds* a method rather than overwriting one —
method overwriting is an error during precompilation.

`SparseArrays` becomes a dependency. It is a standard library, so this costs nothing, and it
is what makes `UmfpackLU` available without an extension at all.

## [0.12.2]

Additive: a LAPACK-backed linear solver alongside the existing one.

### `LapackLU`

Reported from downstream by
[PoissonBrackets.jl](https://github.com/JuliaGNI/PoissonBrackets.jl).

#### The gap

`LU` is a self-contained scalar implementation. That is the right default: it works for any
number type, it uses a static-matrix cache for small systems and so allocates nothing, and
for the sizes SimpleSolvers is usually pointed at it is perfectly fast.

It does not scale. The factorization is `n³/3` bounds-checked scalar operations with no
blocking, so once the systems are large the cost is dominated by an inner loop that LAPACK
would run an order of magnitude faster. Profiling a Newton step of a spline discretisation
with a dense `384 × 384` Jacobian found **74 % of the step inside `factorize!`** — about
17 ms, against 0.6 ms for the same factorization through `LinearAlgebra.lu!`.

The downstream package worked around it by defining its own `LinearSolverMethod`. That the
extension points made this possible is good; that every such caller has to write the same
thirty lines is not.

#### What was added

```julia
solve!(x, prob, Newton(); linear_solver_method = LapackLU())
```

`LapackLU` implements the same interface as `LU` — `LinearSolverCache`, `factorize!` in both
its one- and two-argument forms, `ldiv!`, every `solve!` form and `solve` — and delegates the
factorization to `LinearAlgebra.lu!`. It is restricted to the element types LAPACK provides
(`Float32`, `Float64`, `ComplexF32`, `ComplexF64`) and says so by name when handed anything
else; any `AbstractMatrix` storage is accepted, and the cache holds a plain `Matrix`, which
is what LAPACK can be pointed at.

Nothing changes for existing code: `LU()` remains the default everywhere.

Two details are deliberate:

- The factorization is **not** checked in `factorize!`. A singular matrix is reported by
  `ldiv!`, when the factorization is actually used, so that a quasi-Newton method that
  refactorizes speculatively is not interrupted by a matrix it may never solve with.
- `factorize!` and `ldiv!` are allocation-free once the `LinearSolver` exists, as they are
  for `LU`. That is why the cache holds `getrf`'s pieces — the working matrix, the pivot
  vector, `info` — rather than a `LinearAlgebra.LU` object: `LU` is immutable, so going
  through `lu!` would allocate a fresh pivot vector and a fresh boxed wrapper on every
  refactorization. Small next to an `O(n³)` factorization, but a nonlinear solve inside a
  time-stepping loop refactorizes on every step of every step. `factorization(lsolver)`
  hands out a `LinearAlgebra.LU` view of those arrays when one is actually wanted.

  `LAPACK.getrf!(A, ipiv)` arrived after the 1.10 LTS, so on 1.10 `factorize!` fills the
  cache's pivot vector from a per-call temporary and costs one `O(n)` allocation. The
  `O(n²)` working matrix is reused on every version, and `ldiv!` is allocation-free on
  every version, `getrs!` having always taken the pivot vector as an argument. The
  distinction is feature-detected, as `SimpleSolvers.HAS_PREALLOCATED_GETRF`, rather than
  pinned to a version number, and the compat entry stays at `julia = "1.10"`.
- `ldiv!` takes any one-based vector, as `LU`'s does. `getrs` needs a contiguous one, so a
  non-contiguous vector — a stride-2 view, say — goes through a scratch copy instead of
  becoming a "matrix does not have contiguous columns" error that `LU` would not raise.

### `singular_index`

Whether the last `factorize!` hit a zero pivot was previously read off the `LU` cache's
`info` field directly, by `DogLegSolver` — which meant `DogLeg` could not actually use any
other `LinearSolverMethod`, including `LapackLU`. That state is now behind
`SimpleSolvers.singular_index(lsolver)`, which every `LinearSolverMethod` implements and
which `ldiv!` also uses to build its `SingularException`. `DogLeg` accepts any linear solver
method again.

## [0.12.1]

Additive: the one form of `solve_with_status!` that a solve in a loop actually wants.

### `solve_with_status!` can reuse the caller's state

Reported from downstream by
[GeometricIntegrators.jl](https://github.com/JuliaGNI/GeometricIntegrators.jl).

#### The gap

0.12.0 made the status the channel by which a rejected line search reaches its caller — `solve!` no
longer warns from inside its iteration, so a caller that wants to know reads
`NonlinearSolverStatus`. `solve_with_status!` is how it does that without holding a
`NonlinearSolverState`.

But both of its methods *build* the state:

```julia
solve_with_status!(x, s, params)                # allocates a NonlinearSolverState
solve_with_status!(x, prob, method, params)     # allocates a solver and a state
```

whereas `solve!` has had a state-taking method since the state existed, and the docstrings tell a
caller in a loop to build one solver and reuse it. So the caller with the strongest reason to read
a status — a time-stepping loop, which runs one solve per step and is exactly where a per-solve
allocation is worth avoiding — was the one caller `solve_with_status!` had nothing for. It had to
write the two lines out by hand:

```julia
solve!(x, s, state, params)
status(s, state)
```

which is not merely inconvenient. `status(s, state)` is unexported, so the pattern reaches past the
public surface for something the package already computes; and the two lines can drift apart, which
is the failure `solve_with_status!` exists to prevent. Measured downstream: of the 33
`NonlinearSolver` call sites in GeometricIntegrators and GeometricIntegratorsBase, 26 are live, and
22 of *those* are of this shape — every one of them inside an `integrate_step!`. The other 7 are
dead code (the `vprk` integrators, reachable only through a `VPRK.jl` whose every `include` is
commented out and which is itself never included), and the 4 live sites that keep the
state-building form have no state to reuse: DIRK's per-stage solvers are handed a
`NullSolverState` by their `SingleStageSolvers` wrapper, and a `ProjectionIntegrator` has no
`solverstate` field at all.

#### Added

- `solve_with_status!(x, s, state, params=NullParameters())`. It is the two lines above, and the
  existing `solve_with_status!(x, s, params)` is now one line on top of it rather than a second
  copy of them — the same collapse the 0.11.0 constructors made, and for the same reason.
- The state is left holding the outcome, so a later `status(s, state)` returns what the call
  returned. That is asserted rather than implied: the two readings cannot disagree, and a second
  solve through the same state reports the same outcome, which is what "reuse" has to mean.
- `solve_with_status!(x, prob, method, args...)` now forwards its positional arguments the way
  `solve!(x, prob, method, args...)` always has, so the state form is reachable through the
  problem-taking wrapper too. `solve!`'s docstring documents those arguments as "either nothing at
  all, the `params` of the problem, or a `NonlinearSolverState` followed by `params`"; a caller who
  carried that sentence across to `solve_with_status!` used to get a `MethodError`.

### The status is built once per solve

`solve!` builds a `NonlinearSolverStatus` at the end of its loop to report on itself, and
`solve_with_status!` used to ask `status(s, state)` for a second one afterwards — five `l2norm`
passes per solve spent reproducing a value that had just been discarded, on precisely the path
whose reason for existing is to keep per-solve work out of a caller's loop.

Both now share one body, `SimpleSolvers._solve_core!`, which returns the status the loop already
built; `solve!` returns `x` and `solve_with_status!` returns the status. The value is the same one
either way, and the assertion above — that `status(s, state)` afterwards agrees with what the call
returned — is what keeps it so.

This is what makes the downstream conversion free. Without it, moving a call site from `solve!` to
`solve_with_status!` bought the status at the price of a second `NonlinearSolverStatus` per solve —
which in a time-stepping loop is per step, and is larger than the state allocation the section
above sets out to remove. It also keeps reading the state *afterwards* legitimate, which one
downstream caller still needs: PGLRK's stage solves run inside a merit function that `bisection`
calls once per trial λ, so only the accepted λ's status may reach the integrator's failure hook,
and that one is read off the persistent state after the fact.

Dispatch does not move, and no form's observable behaviour changes. The added method is strictly
more specific than the `params` one it sits beside (`NonlinearSolverState` against the untyped
`params`), so no existing call changes which method it reaches; the `args...` wrapper accepts
strictly more than the `params` one it replaces; and `solve!` returns what it always did.

## [0.12.0]

Three defects reported from downstream by
[GeometricOptimizers.jl](https://github.com/JuliaGNI/GeometricOptimizers.jl), filed there as **D3**,
**D4** and **D6**, and the two reporting defects a review of that work turned up. **Breaking**: a
`NonlinearSolver` no longer emits line-search warnings from inside its iteration,
`NonlinearSolverStatus` gains a field, and a `LinesearchMethod` now implements `solve_with_status`
rather than `solve`.

### A line search bounds the step it returns

[Issue D6](https://github.com/JuliaGNI/GeometricOptimizers.jl/blob/main/CHANGELOG.md), the upstream
half of GeometricOptimizers' **A1b**.

#### The gap

`Quadratic` and `BierlaireQuadratic` fit a polynomial to `φ` and step to its stationary point. The
fits already confine that point to the bracket — what nothing confined was the **bracket**.
`bracket_minimum_with_fixed_point` and `_triple_point_core` double their probe step up to
`DEFAULT_BRACKETING_nmax = 100` times, so from `s = 1e-2` the right endpoint can in principle reach
`1e28`. Measured downstream on the `St(20,3)²` SVD problem, `Quadratic` returned `α = 4.3e7` on a
direction of norm 5.54 — a step of `‖αδ‖ = 2.4e8` — and did it again two steps later on a
steepest-descent direction, so the behaviour belongs to the search and not to its input.
`bracket_minimum`, and hence `Bisection`, has the same shape.

Why this went unreported for so long is the part worth stating, because it is also what makes it a
`SimpleSolvers` defect rather than a downstream one. In a Euclidean problem it is self-correcting:
`f(x + αp)` grows with `α` — as `α²` for a quadratic — so the search's own decrease test throws the
step out and no one ever sees it. On a **compact** manifold it is not. `φ` is bounded there, and at
`α = 1e9` it can be genuinely *lower* than at `α = 0`, so the search reports `LINESEARCH_DECREASED`
on a step that is nine orders of magnitude too long and is telling the truth. **The merit is not a
bound on the step**, and the bound that does exist — for a manifold solver, the `2π` of a rotation
divided by `‖δ‖` — is not something the search can measure.

#### Added

- Every `LinesearchMethod` now returns `α ≤ αmax`, a sixth clause of the contract in
  `LinesearchMethod`, with two ways to set that ceiling. `SimpleSolvers.linesearch_αmax` is the one
  definition of the policy, as `check_anchor` is of the anchor policy.
- **The method's own ceiling**, the `αmax` field, is generalised from `StrongWolfe` — which has
  carried exactly this field, with exactly this meaning, since before the bracketing searches were
  found to need one — to `Bisection`, `Quadratic` and `BierlaireQuadratic`. All four default to the
  new `SimpleSolvers.DEFAULT_LINESEARCH_αmax`, which *is* `DEFAULT_WOLFE_αmax = 65536.0`; the latter
  is now defined as the former so the two cannot drift. An absolute number is the right shape
  because `α` scales an already-chosen direction and is therefore a step-length *fraction* of order
  one — the same argument `BierlaireQuadratic` already makes for its bracket-width `ε`.
- **The caller's ceiling** is an optional `αmax` field of `params`:
  `solve_with_status(ls, one(T), (x = x, αmax = 2π / norm(δ)))`. It is read through the same
  compile-time `hasproperty` guard as `params.φ₀`, so a caller that supplies nothing pays nothing,
  and it is *not* a keyword, so `solve_with_status(ls, α, params)` keeps the signature that the
  contract names as the extension point — a third-party method (GeometricOptimizers'
  `DecayingStatic`) is unaffected either way.

  It has to be per call because the scale it comes from changes with `‖δ‖` at every solver step, and
  it has to be an *input* rather than a clamp on the returned `α`: clamping afterwards yields a step
  the search never evaluated, whose `LinesearchStatus` then describes a different step than the one
  taken. As an input, the bracketing stops at the ceiling — so the evaluations beyond it are saved,
  not merely wasted — the merit is measured there, and the status describes the step handed back.
- All six methods honour it, including the two with no ceiling of their own: `Backtracking` clamps
  its trial step and bounds its opt-in expansion phase, and `Static` clamps its fixed `α`.
  `check_anchor` clamps too, so the ceiling holds on the returns that never search.
- `SimpleSolvers.capped_status` is what a search reports when the ceiling binds, and it is
  deliberately **not** a new `LinesearchOutcome`: the merit is evaluated at `αmax` and classified by
  the same `τ` rule as any other returned step. A ceiling is not a failure — on the compact merit
  where this arises the step genuinely decreases `φ` — and a caller that supplied a ceiling can
  compare it against `steplength`. Adding an outcome would have changed `NLINESEARCH_OUTCOMES`, the
  tally in `NonlinearSolverState`, and every downstream read of it, to say something the caller
  already knows.
- The ceiling bounds where the merit is **evaluated**, not only what is returned. Each bracketer's
  *first* probe is bounded as well as its loop's, so a ceiling smaller than the bracketing step
  `DEFAULT_BRACKETING_s` is not stepped over before the bound is first tested — one evaluation, but
  on a problem where a step past the ceiling is meaningless it is precisely the evaluation the
  ceiling exists to avoid. Asserted for all six methods by recording every `α` the merit is asked
  for.
- The bracketing helpers gained cores that report the truncation — `_bracket_core`,
  `_bracket_minimum_core`, `_bracket_minimum_with_fixed_point_core`, and a `:capped` status
  alongside `_triple_point_core`'s `:flat`/`:unbracketable`. This is the third use of the
  split that `bisection`/`_bisection_core` and `triple_point_finder`/`_triple_point_core` already
  make; the public functions keep the return types they document. The distinction earns its keep:
  handing a truncated bracket to the fits would be worse than useless, because `Quadratic`'s
  curvature guard sees a monotone-decreasing interval, falls back to bisecting it, and returns a
  midpoint strictly worse than the endpoint.
- A ceiling at or *below* the bracketing step `s` is truncated where it is reached, and not one
  probe past it. Every bracketer clamps its first probe to `αmax`, so when the ceiling is the
  smaller of the two that probe *is* the ceiling — and the loop's probe then lands on the same
  point. Comparing it with itself is a tie, and a tie satisfies `BracketMinimumCriterion`
  (`yc ≥ yb`), so the truncation was reported as `:ok`: a turning point that is one point counted
  twice. The `:capped` route was therefore unreachable below `s`, which for `Bisection` — whose
  `s` is `clamp(|α|, 0.01, 1)`, i.e. `1` for the usual trial step — meant *every* caller ceiling
  at or below one, the regime a caller with a geometric bound of its own is in and the one the
  table below identifies as the one that closes A1b. On `φ(α) = 1 - α` under `Bisection`, a
  ceiling of `1.0` returned `α = 0.32` and one of `0.5` returned `α = 0.16` — a third of the step
  the caller allowed, on a merit that falls monotonically to it — for 15 merit evaluations, and
  `LINESEARCH_EXHAUSTED`, a reported *failure*, at `0.005`. All five ceilings now return the
  ceiling itself as `LINESEARCH_DECREASED` for four evaluations. `_bracket_minimum_core` returns
  the truncation directly rather than through `_bracket_core` in that case, which also stops the
  ceiling from being evaluated twice, and `_triple_point_core` — which classified it correctly all
  along, since it tests `xₖ₊₁ > xₖ` — no longer pays for the value it already has. Nothing on the
  default path moves: with `αmax = Inf` the branch is dead, and with the method's own `65536` the
  first probe is never the ceiling.
- `Bisection`'s negative-step retry brackets through `_bracket_minimum_core` rather than the public
  `bracket_minimum`, which reports a truncated bracket as an ordinary one — it was the one path in
  the method that could not reach `capped_status`, and would have bisected `φ′` over an interval on
  which it keeps its sign.
- A ceiling at or *below* the bracketing start is answered without a search. `_triple_point_core`
  bounds its first probe with `δ = min(δ, αmax - x₀)`, which is not positive when `αmax ≤ x₀`, so
  every probe landed at or *left* of the start: on `f(α) = 1 - α`, `αmax == x₀` reported `:flat`
  after two evaluations — that no line search can decrease the merit here, about a search that was
  never allowed to look — and `αmax < x₀` spent twelve halving a negative `δ` first. It now
  reports `:capped` for no evaluations at all. `BierlaireQuadratic` guarded this before it called,
  which is why nothing leaked; the guard belongs where the `αmax` argument is.
- The two optional `params` fields are read through the same guard. `φ₀` used `haskey` while
  `αmax` used `hasproperty`, which agree on a `NamedTuple` and on nothing else: a plain struct had
  its ceiling honoured and then raised a `MethodError` from inside the merit. Both use
  `hasproperty` now, which is what the rest of the closure requires anyway — it reaches `params.x`
  and `params.parameters` by property access, so a `Dict`, the one thing `haskey` bought, could
  never have worked. `NullParameters` and any struct do.
- `Quadratic` no longer pays a derivative evaluation for a search the ceiling then cancels. It
  chose its bracketing start — the `φ′(α₀)` of issue #164 — before testing whether the ceiling
  left anything to search, so a trial step at or beyond the ceiling, which is the common case
  once a caller supplies one, cost a full `Jacobian` for the ``\|F\|^2`` merit and discarded the
  answer. The ceiling is tested first; the answer is the same on either side of the minimiser.
- `trials` counts what the search really spent. The bracketing cores now report their evaluation
  count alongside their status, and the three searches that bracket carry it into the
  [`LinesearchStatus`](@ref) — as does `capped_status`, and as do the four returns that measure
  the merit at the step they hand back. The field was documented as a lower bound for those
  methods, and on the capped path, where the bracketing *is* the search, the bound was vacuous:
  `Bisection` reported `1` after eight merit evaluations and `Quadratic` reported `0` after two,
  which is the value `Static` reports for evaluating nothing at all. `Quadratic`'s fixed `n += 2`
  per fit round goes with it — it was a proxy for the two endpoint merits from when the
  bracketer's cost was invisible, and those are exactly the evaluations now counted for real.
  `Backtracking` and `StrongWolfe` are unchanged and still exact.

#### Changed (behavioural)

One case changes at default options: a merit that keeps decreasing to the right. It used to exhaust
the bracketing budget and be reported as `LINESEARCH_EXHAUSTED` with the caller's `α` handed back;
it now stops at the ceiling and returns it, reported as `LINESEARCH_DECREASED` because the merit
there really is lower. That is the better answer of the two — `EXHAUSTED` on a merit that descends
is the least informative outcome the enum has — and it is why `:unbracketable` is now reachable only
with the ceiling switched off (`αmax = Inf`) or on a leftward, flipped search. One test expectation
moved with it, and the old behaviour is asserted alongside the new one at `αmax = Inf`.

Nothing else moves unless the ceiling binds: on the `(α-1)²` fixtures the step, the outcome and the
merit-evaluation count are identical with and without a generous `params.αmax`, and the six
per-method evaluation canaries and every zero-allocation assertion stand unedited. A ceiling in
`params` allocates nothing, which is asserted for all six methods.

`Bisection` gains a field and is no longer a singleton, but `Bisection()`, `Bisection(T)`,
`Bisection{T}()` and `Bisection(T, ::SolverMethod)` all still construct one; `show` and `isapprox`
report the field, as they already did for `StrongWolfe`.

The default ceiling is obtained through the new `SimpleSolvers.default_linesearch_αmax(T)`, which
saturates it at `floatmax(T)`. `DEFAULT_LINESEARCH_αmax` is ``2^{16}`` and `floatmax(Float16)` is
`65504`, so the plain `T(DEFAULT_LINESEARCH_αmax)` overflowed to `Inf` — a `Float16` line search
carried no ceiling at all, i.e. the defect the field exists to fix was absent in the one precision
`armijo_ulps`, `linesearch_iterations` and `default_precision` all special-case. `change_precision`
saturates a finite ceiling for the same reason through `SimpleSolvers.convert_αmax`, and leaves an
explicit `Inf` alone: that one is not an overflow but a statement. This was `StrongWolfe`'s alone
before and is fixed for it too.

#### Measured

Downstream, on GeometricOptimizers' SVD problem, `_BFGS` + `Cayley`, over the eight starting points
of `scripts/retraction_accuracy.jl` (cap 20 000). *On the manifold* means the run ended with
`check ≤ 1e-12`, that package's own `MANIFOLD_TOLERANCE`; it is the criterion that matters here
because A1b's failure is a solve that reports success from a point that is no longer on `St(20,3)`:

| search | ceiling | seeds ending on the manifold | worst `check` |
|---|---|---|---|
| `Quadratic` | none (before) | 4 of 8 | 1.3 |
| `Quadratic` | 65536 (the default) | 4 of 8 | 2.8 |
| `Quadratic` | 100 | 4 of 8 | 1.2 |
| `Quadratic` | 10 | 7 of 8 | 4.1e-9 |
| `Quadratic` | 1 | **8 of 8** | **6.2e-14** |
| `BierlaireQuadratic` | none (before) | 2 of 8 | 0.92 |
| `BierlaireQuadratic` | 65536 (the default) | 4 of 8 | 0.38 |
| `BierlaireQuadratic` | 100 | 4 of 8 | 76 |
| `BierlaireQuadratic` | 10 | 7 of 8 | 4.7e-9 |
| `BierlaireQuadratic` | 1 | **8 of 8** | **6.4e-14** |

Read that honestly: **the default ceiling does not fix A1b.** At `‖δ‖ ≈ 5.5` a step of `α = 65536`
is still `‖αδ‖ = 3.6e5`, five orders above the `2π` at which a rotation stops going anywhere, so
most of the runs that diverged still diverge — and the value they diverge *to* is noise, which is
why the `check` column moves in both directions across the top three rows of each block and why
`BierlaireQuadratic`'s 2-of-8 → 4-of-8 at the default is worth no more than that. What the default
reliably does is remove the unbounded extrapolation (`α = 4.3e7` is gone) and bound the bracketing
cost for everyone.

What *fixes* A1b is a ceiling of the right **magnitude**, and the bottom row of each block is the
evidence that one exists and that this is the mechanism for it: at `αmax = 1`, i.e. `‖αδ‖` of a few
and so of order `2π`, all eight starting points converge cleanly onto the manifold, from 4 and 2.
Which is exactly why the caller's half is not optional — `2π/‖δ‖` is geometry, it changes at every
step, and no property of `φ` reveals it. The ceiling GeometricOptimizers should pass is theirs to
choose; this change is what lets them pass one.

Everything else downstream is unmoved. GeometricIntegrators' Runge-Kutta suite passes (107
assertions), and `LotkaVolterra2d` over 1000 steps is **bit-identical** for `Gauss(1)`, `Gauss(2)`,
`Gauss(3)`, `ImplicitMidpoint` and `SRK3`. On the SVD sweep the Euclidean-scaled rows are unchanged
to the digit; the single exception is `_DFP` + `Bisection` + `Cayley`, which moves from 110 to 111
iterations — the ceiling binding once, on the same compact merit, in the search the report did not
name.

### Every convergence and stopping criterion is documented in one place

`docs/src/convergence.md` is a new page. The criteria themselves are unchanged; what did not exist
was a statement of them that a reader could follow end to end, since they were spread across a
dozen docstrings on unexported functions.

It covers three things. **The line search**: the round-off resolution ``\tau`` every criterion is
expressed against, all six `LinesearchOutcome`s with the test that produces each, the anchor policy,
``\alpha_\mathrm{min}``, the new ``\alpha_\mathrm{max}``, and the six clauses of the contract.
**The nonlinear solver**: the three residuals, the shared `residual_small` gate that both
convergence branches require and both give-up branches negate — which is *why* converging and
stagnating are mutually exclusive — the four flags of `assess_convergence`, the four distinct ways a
solve ends without converging, and the full `meets_stopping_criteria` disjunction. **The channel
between them**: how a `LinesearchStatus` becomes a `flag_stall!`, a forced Jacobian refresh, a
per-solve tally, and finally the clause that names the cause in the solver's own failure message.

Two distinctions get stated outright because conflating either makes a solve report the wrong cause:
`LINESEARCH_FLOOR` claims that *no* line search can progress here (and the outer iteration acts on
it) whereas `LINESEARCH_EXHAUSTED` claims only that this one did not; and `LINESEARCH_NO_DESCENT`
is a Jacobian problem, not a tolerance problem. The page closes with a table of every `Options`
field that participates, its default, and which criterion it governs.

### `Bisection` converges onto a minimum, never onto a maximum

The sibling of the entry below, and the second of the two routes by which `Bisection` could claim
`LINESEARCH_FLOOR` without having earned it. That entry closed the route through a *failed* bracket;
this one closes the route through a **successful** one.

#### The gap

`Bisection` drives on the *sign* of `φ′`, so it converges to whichever crossing the sign of `φ′` at
its left endpoint selects — and that sign is invariant under the halving. `y₀` is reassigned only on
the branch where `y₀ * y > 0`, so it never changes sign and `y₁` keeps the opposite one throughout.
From `φ′(lo) < 0` the interval shrinks onto a `- → +` crossing, which is a minimum; from
`φ′(lo) > 0` onto a `+ → -` crossing, which is a **maximum**.

Nothing ruled the second out. `bracket_minimum` brackets a minimum in **value** — it samples `φ` and
never `φ′` — so on a non-convex ray its interval can enclose several stationary points and its left
endpoint can sit past one of them. Landing on a maximum was not caught: the step was classified by
the merit like any other, so it came back as `LINESEARCH_DECREASED` when it happened to improve `φ`
and as `LINESEARCH_FLOOR` when it did not. The second is the overclaim, because `LINESEARCH_FLOOR`
is a claim about the *direction* — that no line search can progress along it — which the outer
iteration acts on through `flag_stall!` and `max_stalls`. GeometricOptimizers observed exactly this
(`_BFGS` + `Bisection` + `Geodesic`: `LINESEARCH_FLOOR` reported with `φ(1) = φ(0)`, and the step
taken regardless).

#### Fixed

- `_bisection_core` returns the value of `f` at the (sorted) **left endpoint** as a fourth element.
  It is returned rather than recomputed because its sign is the invariant above, so it names which
  kind of crossing the bisection is heading for before the bisection has finished heading there.
- `SimpleSolvers._bisect_for_minimum` is what `Bisection` now bisects through. When
  `φ′(lo) > 0` it discards the interval and bisects `[0, lo]` instead, which brackets a minimum **by
  construction**: `check_anchor` has already established `φ′(0) < 0`, and `φ′(lo) > 0` supplies the
  opposite sign at the other end. The minimum it then finds is the *earlier* one, nearer the anchor,
  which is the one a line search wants. The same condition also repairs a `BISECTION_NOBRACKET`
  whose interval ascends at `lo` — there too a minimum lies in `(0, lo)`.
- The repair's verdict **replaces** the first bisection's rather than being merged with it, unlike
  the negative-step retry below. The two disagree here because the bracket was in the wrong place,
  which is precisely what the orientation detected — not because `φ′` is inconsistent with `φ`.

#### Cost

**None on a ray that does not need it.** The orientation is read off a value `_bisection_core`
computes anyway, so a correctly oriented bracket is recognised without one extra evaluation of `φ′`
— which for the `‖F‖²` merit of a `NonlinearSolver` is a full Jacobian. Only the pathological ray
pays, and it pays for one further bisection. Asserted directly: over three intervals the repaired
path returns the same step, the same verdict and the same evaluation count as the unrepaired one,
and makes the same number of derivative evaluations.

The overshoot branch is oriented by construction and always was — it bisects `[0, α]` with
`φ′(0) < 0` at the left end — so it is unaffected; it now says so through the same helper rather
than by implication.

#### Measured

On `φ(α) = (α-1)²` with `φ′` given its own shape (a minimum at `0.3`, a maximum at `2.0`) — the
realistic case, since `Bisection` bisects `φ′` while bracketing on `φ` and the two disagree exactly
when something is wrong — `bracket_minimum` returns `[0.64, 2.56]`, which ascends at `0.64` and
descends at `2.56`. Bisecting it lands on `α = 2.0`, the maximum, where `φ(2) = φ(0)` exactly:
`LINESEARCH_FLOOR`, the downstream symptom reproduced. Repaired, the search returns `α = 0.3` with
`LINESEARCH_DECREASED` and `φ = 0.49` against `φ(0) = 1.0`.

The orientation is not exotic. Over 300 random starting points on the `exp(x)(x³ − 5x² + 2x) + 2`
root-finding fixture with `Bisection` as the `NewtonSolver` line search — a genuinely non-convex
merit, so `bracket_minimum`'s interval really can enclose more than one stationary point — **13 of
the 300 solves now converge to a different root** than before. Not a worse one: all 300 converge in
both cases, the same eight distinct roots are reached, and the distribution of `|F|` at the returned
iterate is bit-identical (median `6.7e-16`, 95th percentile `1.4e-13`, worst `2.7e-12`, all 300
below `1e-10`). Total iterations drop from 698 to 687, with the worst case unchanged at 4. So on a
merit with one minimum nothing moves at all, and on one with several the search now picks among them
by orientation rather than by whichever the value-bracket happened to enclose.

### `Bisection` no longer reports success when it cannot bracket

#### The gap

`_bisection_core` returned `(α, converged::Bool, n)` and set `converged = true` on the branch that
handles *no sign change between the endpoints*:

```julia
if y₀ * y₁ > zero(y₀)                                  # no sign change
    report_bisection_nobracket(α₀, α₁, y₀, y₁, config)
    return (abs(y₀) ≤ abs(y₁) ? α₀ : α₁), true, n      # ← converged = true
end
```

The intent was that a flat derivative at a minimum is benign. The effect was that the core could
not tell *"found the root"* from *"gave up"*, and the endpoint of a bracket that never existed was
handed on as if it were the located line minimiser.

That claim then propagated. `Bisection` bisects ``\varphi'`` but brackets on ``\varphi``, so the
two disagree exactly when something is wrong — a stale or regularized Jacobian, an inexact linear
solve, a non-smooth merit. In that case the returned endpoint typically does not improve the merit
either, and the search classified it as `LINESEARCH_FLOOR`: *"no line search can make progress
here"*. The outer iteration acts on that (`flag_stall!`, then `max_stalls`), so a failure to
bracket was being read as a property of the problem. Downstream it contributed to a diverging
`_BFGS` + `Bisection` + `Geodesic` run in which the step was taken regardless.

#### Changed

- `_bisection_core` now returns a `BisectionOutcome` — `BISECTION_CONVERGED`,
  `BISECTION_NOBRACKET` or `BISECTION_EXHAUSTED` — in place of the `Bool`. Internal, like the
  `Symbol` that `_triple_point_core` returns. The `α` it returns is unchanged in every case.
- `bisection` dispatches on it, so a spent budget and a failed bracket get the wording that fits
  each (*"I did not narrow the interval far enough"* versus *"there is no root in it at all"*;
  only the first is fixed by a larger budget).
- The `Bisection` **line search** classifies a failed bracket by the merit alone, with
  `LINESEARCH_FLOOR` disallowed: `LINESEARCH_DECREASED` when the returned step still beats
  ``\varphi(0)`` by more than ``\tau``, `LINESEARCH_EXHAUSTED` when it does not. `LINESEARCH_FLOOR`
  is now reachable only from a bisection that actually converged. The retry from the ``\alpha = 0``
  anchor carries its own verdict through for the same reason; it used to be discarded.
- The standalone `bisection`'s no-bracket warning moved from `verbosity ≥ 2` to `≥ 1`. It sat at 2
  only because of the benign line-search case, and the line search no longer routes through
  `bisection` — it calls `_bisection_core` and reports through its `LinesearchStatus`. For a
  caller asking for a root, "there is no root in your interval" is a genuine failure.

### A line search reports to its caller, not to the user

#### The gap

The `maxlog` caps on the line-search warnings were keyed on the *source location* of the `@warn`,
so they were process-global and were never reset between `solve!` calls. Once spent, a message was
gone for the rest of the session, including for later solves of entirely different problems — a
genuine line-search failure in the tenth solve of a run was silent. This mattered because the log
was the only channel by which a rejected line search was visible at all.

The caps were a symptom. The channel split already existed — `solve_with_status` returns a
`LinesearchStatus` and emits nothing, `solve` adds `linesearch_warnings` — but `solver_step!`
called `solve_with_status` and then `linesearch_warnings` *anyway*, once per outer iteration. A
solve that cannot make progress asks the line search for an impossible decrease at every one of its
iterations, so that call is what turned one diagnosis into thousands of identical messages, and the
caps existed to hold it back.

#### Changed

- `solver_step!` no longer calls `linesearch_warnings`. A line search now reports to its *caller*
  through `LinesearchStatus`, and to the *user* only when the user called `solve(ls, α)` directly.
  One direct call yields one message, so there is nothing left to rate limit and the three
  `maxlog` caps in `report_linesearch_status` are **removed** rather than reimplemented.
- One deliberate loss: a solver at `verbosity ≥ 2` no longer gets `curvature_diagnostic` per
  iteration, which cost a full Jacobian evaluation each time.

#### Added

- `NonlinearSolverState` tallies the `LinesearchOutcome` of every step (`record_linesearch!`),
  reset per solve by `initialize!` exactly like `stalls`.
- `NonlinearSolverStatus` carries a snapshot of that tally, read with `linesearch_outcomes`,
  `linesearch_failures` and `dominant_linesearch_outcome`. This is the programmatic channel the
  package lacked: a caller that wants to *act* on a rejected line search — restart an approximate
  Hessian, fall back to steepest descent — reads the status instead of scraping the log. Not
  exported, per the convention the other status predicates follow.
- The stagnation and no-progress messages of `nonlinear_solver_warnings` name what the line search
  reported and how often ("the line search reported `LINESEARCH_NO_DESCENT` on 194 of the 200
  step(s)"), so a failed solve names the cause and not only the symptom. A solve that converged
  despite line-search failures says the same at `verbosity ≥ 2`, as an `@info` — but only for a
  failure other than `LINESEARCH_FLOOR`. The last step of a converged solve reaches the merit's
  round-off floor as a matter of course, so counting it announced that *every* healthy solve "did
  not go smoothly", which is exactly the noise `linesearch_reason` exists to avoid.

### A line search is implemented by `solve_with_status`, and `solve` is derived

The layering above held for the six built-in methods because each implemented `solve_with_status`
and defined the same three-line `solve` on top of it. It did not hold for anyone else: the *generic*
fallback ran the other way — `solve_with_status(ls, α, params) = LinesearchStatus(solve(ls, α,
params))` — so a third-party method that implemented only `solve` was reached through `solve` from
inside every iteration of a solve and emitted its messages there, which is the one thing the
contract in `LinesearchMethod` promises does not happen. And now without a `maxlog` to bound it.

- `solve(ls::Linesearch, α, params)` is **one derived definition** for every method:
  `solve_with_status`, then `linesearch_warnings`, then `steplength`. The six identical per-method
  definitions are gone, and so is the "Solve method missing" stub they were dispatched around. `α`
  is converted to the element type of the `Linesearch`, so `solve(ls, 1)` now works.
- The generic `solve_with_status` raises instead of deriving a status from `solve`, naming the
  method and the signature it owes. **Breaking** for a `LinesearchMethod` that implements only
  `solve`; such a method moves its body into `solve_with_status` and gets `solve` back for free.
  (GeometricOptimizers' `DecayingStatic` implements both and is unaffected.)
- `Bisection` reports the merit it *measured* at the step it hands back. Two of its returns — no
  bracket at all, and a bisection that landed on a non-positive step — filled the `φ` field of the
  `LinesearchStatus` with `φ(0)`, which `linesearch_exhausted_reason` then interpolated as "the
  merit changed by 0.0" for a merit nothing had evaluated. For `φ(α) = 1 − α` it reported
  `α = 1.0, φ(α) = 1.0` where the value is `0.0`. Costs one merit evaluation on a path that has
  already failed. The `check_anchor` returns still report `φ(0)`, deliberately: the point of an
  ascent or stationary anchor is that no trial step is worth an evaluation.

### The solver's own report backs off instead of going silent

`nonlinear_solver_warnings` fires once per `solve!` and is the one place a cross-solve cap is still
needed — a time-stepping loop over an unattainable tolerance would otherwise report at every step.
Its three repeatable messages are now gated on `should_report!`, which reports the 1st, 2nd, 4th,
8th … occurrence of a diagnosis rather than the first three and then nothing ever again. Keys
include the dominant line-search outcome, so a solve that starts failing for a *new* reason is
reported at once.

Be clear about the trade: a *repeating* diagnosis is reported on occurrences 1, 2, 4, 8, 16 …, so
occurrence 10 is silent and occurrence 16 is not. Every occurrence is not promised — that would be
the flood back. `verbosity = 0` still silences a solver completely, and the status is still the way
to act on an outcome rather than read about it. `reset_warning_counts!` clears the counters.

## [0.11.0]

Four independent changes. **Breaking**: `Backtracking` loses its `α₀` key and its positional
constructor, and gains an opt-in expansion phase. Additive: a `NonlinearProblem` can be solved
without assembling a solver by hand, and a `NonlinearSolver` reports — and, on request, stops —
a solve that is *not progressing*, the case
[issue #173](https://github.com/JuliaGNI/SimpleSolvers.jl/issues/173) found next to the
`max_stalls` machinery of 0.10.0. Fixed: the nonlinear solvers looked for `NaN` where they
should have looked for any non-finite value, so an *overflowed* residual passed every guard
they have —
[issue #130](https://github.com/JuliaGNI/SimpleSolvers.jl/issues/130) — and could be reported
as convergence.

### Convenience entry points for solving a `NonlinearProblem`

[Issue #159](https://github.com/JuliaGNI/SimpleSolvers.jl/issues/159).

#### The gap

`NonlinearProblem` was exported but was not usable as an argument anywhere: no solver constructor
accepted one, so a hand-built problem forced the seven-argument low-level constructor, with the
linear problem, the linear solver, the line search and the cache all supplied by the caller. The
`NewtonSolver` docstring had advertised the missing capability — *"can be called with a
`NonlinearProblem` or with a `Callable`"* — since before it existed. Nor was there a `solve`/`solve!`
taking a problem and a method, which both of the other subsystems have: `solve(lu, ls)` on the
linear side, `solve(prob, method, α, params, config)` on the line-search side.

#### Added

- `NewtonSolver(x, nlp::NonlinearProblem, y = zero(x))` and the same form for `PicardSolver` and
  `DogLegSolver`, hence also `NonlinearSolver(method, x, nlp)`. The residual prototype `y` only
  supplies a size and a type — nothing computed from it survives — so it defaults to `zero(x)`,
  which is what a square system needs, and every system here is square because the Jacobian gets
  factorized. (`zero` and not `similar`: `alloc_j` broadcasts over `y`, so an uninitialized
  prototype throws an `UndefRefError` for an element type whose `similar` leaves undefined
  references, such as `BigFloat`.) A Jacobian stored in the problem takes precedence over autodiff,
  exactly as the `DF!` keyword does.
- `solve!(x, prob, method, args...; kwargs...)`, which builds the solver and overwrites `x` with the
  solution, and `solve(x₀, prob, method, args...; kwargs...)`, which returns the solution as a new
  array and leaves `x₀` alone — `solve!`'s signature minus the bang. The trailing positional
  arguments go through to the solver-level `solve!`, so they are the problem's `params`, optionally
  preceded by a `NonlinearSolverState`; the keywords are the constructor's plus `Options`'.
- `solve_with_status!(x, s)` and `solve_with_status!(x, prob, method, params; kwargs...)`, returning
  the `NonlinearSolverStatus` instead of the solution. A wrapper discards the solver it built, so
  `status(s, state)` — which needs both — is otherwise out of reach; this builds the state itself.
  The `!` is honest here, unlike in the line search's `solve_with_status`, whose `α` is a number.

Each wrapper call constructs a solver (a Jacobian with its ForwardDiff configuration, a
factorization cache, the line-search buffers), so this is the convenience path and not the one for a
loop: that should still build one `NonlinearSolver` and reuse it. The docstrings say so.

#### Changed

The three `(x, F, y)` constructors are now one-line delegations to their `NonlinearProblem`
counterparts — the assembly recipe they each carried a copy of exists once per solver now. No
behaviour change: `NonlinearProblem(F, DF!, x, y)` stores `J = DF!`, so the resulting
`resolve_jacobian` call is the one they made before.

### `Backtracking` can lengthen a step

`Backtracking` can now lengthen a step, and no longer carries a field that pretended to
configure one. Both halves of [issue #174](https://github.com/JuliaGNI/SimpleSolvers.jl/issues/174).

#### The defects

**`Backtracking.α₀` was never read.** It was stored, documented as *"the initial step size α"*,
printed by `show`, compared by `isapprox` and converted by `change_precision` — but neither
`solve` nor `solve_with_status` ever looked at it. The trial step was, and remains, the `α`
argument. `Backtracking(; α₀ = 10.0)` therefore configured nothing.

**The search could only shrink.** A backtracking search returns the trial step it was given
whenever that step is acceptable, so on a direction whose natural scale is *larger* than the
trial step it pins `α` at the caller's ceiling on every iteration. On the SVD test problem of
JuliaGNI/GeometricOptimizers.jl#31 that cost a DFP direction — which wants `α ≈ 11` throughout —
**49 679** iterations against **134** for `Bisection`, whose rightward bracketing is immune. It
is a property of the search, not of DFP: BFGS, already scaled like a Newton step, is unaffected
(113 against 143). Handing the same `Backtracking` a trial step of 3 instead of 1 is worth a
factor of 217, which is precisely the knob `α₀` appeared to offer and did not.

#### Fixed

- **Breaking**: the `α₀` key of `Backtracking` and the constant `SimpleSolvers.DEFAULT_ARMIJO_α₀`
  are removed, along with the positional `Backtracking{T}(α₀, c₁, c₂, p[, τ_ulps])` form. The
  trial step now has exactly one source, the `α` argument of `solve`/`solve_with_status`. No
  behaviour changes, because nothing read the field.
- `Backtracking` gained an **expansion phase**, behind a new `expand` key that is `false` by
  default: with it set, an accepted *first* trial step is lengthened while each longer trial
  still satisfies the sufficient decrease condition and strictly improves the merit. A shrunken
  step is never expanded again — the longer steps below it have already been rejected. Two
  further keys tune it, `q` (an upper bound on the growth factor per round, the counterpart of
  `p`) and `nexpand` (the cap on expansion trials, applied from *within* the
  `linesearch_max_iterations` of `Options` rather than beside it, so the whole search still
  spends at most that many merit evaluations). This is the one place where a line search leaves
  the interval `[0, α]` the caller offered: the largest step it can try is `q^nexpand · α`, a
  thousand times the trial step on the defaults. A trial whose merit is not finite is rejected at
  the cost of that one evaluation, but a merit that *throws* outside its domain is the caller's
  to guard — one more reason the phase is opt-in.
- The step it grows to is chosen by a new `SimpleSolvers.backtracking_extrapolation`, from the
  *same* quadratic model through `φ(0)`, `φ'(0)` and `φ(α)` that `backtracking_interpolation`
  uses on the way down. All three values are already known when the trial step is accepted, so
  the decision whether to expand at all costs no merit evaluation: a direction scaled like a
  Newton step is at its model minimum and returns after the single trial the shrink-only search
  would have made. That is what allowed the phase to be worth having at all — for the merit of a
  `NonlinearSolver`, one evaluation is a full residual evaluation. It is also why the phase does
  not consult the curvature condition, which would cost a full Jacobian per trial; `StrongWolfe`
  remains the method for that.

#### Measured

On the `St(20,3)²` SVD problem of GeometricOptimizers (`test/optimizer_convergence/svd_optim.jl`,
seed 1234), iterations to convergence:

| method + retraction | `Backtracking` | `Backtracking(; expand = true)` | `Bisection` |
|---|---|---|---|
| `_DFP` + Geodesic | 49 679 | **830** | 134 |
| `_DFP` + Cayley | 29 081 | **1 237** | 96 |
| `_BFGS` + Geodesic | 113 | 93 | 143 |
| `_BFGS` + Cayley | 136 | 118 | 93 |

The `Backtracking` column reproduces 0.10.1's numbers exactly, which is the check that the
default path is untouched. The well-scaled `_BFGS` rows are not merely unharmed but slightly
better, because an occasional step *is* longer than the trial one. `_DFP` is still behind
`Bisection` on iteration count, but ahead of it on wall clock (0.2 s against 0.5 s for
Geodesic): a `Bisection` iteration spends of the order of 580 merit evaluations against
`Backtracking`'s 25.

On `nexpand`, the same problem: `1` is too few for `_DFP` (it does not converge within 60 000
iterations), `2` and above all do, hence the default of 3. On `q`, the range 4–100 is a plateau
rather than a cliff — `q = 100` reaches 594/398 on the two `_DFP` rows — and the default of 10 is
the conservative point on it rather than the best on this one problem.

**Behaviour is unchanged unless `expand = true`.** No expectation of the 0.10.1 test suite was
adjusted to make this pass — every iteration count, `trials` count and zero-allocation assertion
stands as it was, and the only edits to the test files are new cases and the addition of
`Backtracking(T; expand = true)` to loops that already ran over every method. `NewtonSolver`'s
default line search still shrinks only. GeometricIntegrators' Runge-Kutta suite
passes (128 assertions) with bit-identical trajectories for `Gauss(1)`…`Gauss(4)`. To fix an
under-scaled direction, ask for it:
`NewtonSolver(x, F, y; linesearch = Backtracking(T; expand = true))`.

### Solves that get nowhere

`max_stalls` (0.10.0) catches a solve whose **iterate has frozen**: the step has fallen below the
round-off level of `x` while the residual is not small, so no progress is possible along the
current direction. Issue #173 reports the case next to it — the iterate keeps moving perfectly
normally while the residual sits on a floor far above the requested tolerance. No existing
criterion can fire, by construction: `iterate_settled` is false because the step is not small,
`residual_small` is false because the residual is not either, and `stalled_step` needs both. Such
a solve spends `max_iterations` in full and reports `"Solver took 1000 iterations."`, which names
a symptom and no cause.

The floor there was set by the *problem* — an under-parameterised network ansatz, whose
approximation error put `‖F‖` at 2e-6, six orders of magnitude above the tolerance the solver was
asked for. That is not round-off, so no `eps(T)`-scaled tolerance can bound it, and the remedy is
one level up from the solver: raise `f_abstol` above the achievable residual, or improve the
approximation until its floor lies below the tolerance you need. Which is exactly what the report
now says.

- `SimpleSolvers.record_progress!` keeps, per solve, the residual as of the last iteration that
  counted as *progress* and the number of iterations since, so
  `SimpleSolvers.iterations_since_progress` measures how long the residual has been going
  nowhere. The reference is monotone — the best residual so far — so an iteration that undoes the
  previous one's progress does not reset the clock. Like `record_stall!` it is an increment
  rather than a predicate, so it owns its counter: an iteration that never records leaves it at
  zero, exactly as `stall_number` does. `SimpleSolvers.record_iteration!` is the one function
  that takes both measurements, from a single `residuals` call, and `solve!` calls it once per
  iteration.
- **The report is unconditional.** A solve that spends its whole budget without converging and
  without progressing over at least half of it — and over at least `F_STALL_REPORT_MINIMUM`
  iterations, below which the proportion is not evidence of anything — now says so, naming the
  residual it achieved, the
  tolerance it was asked for, how many iterations it went without improving, and that the iterate
  did *not* freeze — which is what distinguishes a floor of the problem from the round-off floor
  `max_stalls` reports. It replaces the bare iteration count rather than adding to it, and, like
  the stagnation message, is gated on `verbosity ≥ 1` and capped with `maxlog`. The bare count
  gained a `maxlog` too: it had none, so a time-stepping caller got one per step — and it is now
  also replaced by the *stagnation* message, which had been added alongside it since 0.10.0. The
  three are mutually exclusive, most specific first.
- **The stopping criterion is opt-in**, through two new `Options` fields: `f_stall_window`
  (default `0`, disabled) gives up after that many iterations without progress, and
  `f_stall_factor` (default `0.5`) is the drop that counts as progress. `SimpleSolvers.no_progress`
  is the predicate, gated on `!residual_small` exactly as `stalled_step` is, so giving up and
  converging remain mutually exclusive; `SimpleSolvers.isnotprogressing` reads it off the status.

The asymmetry is deliberate. The threshold is a policy, not a test: an iteration converging
linearly with rate ρ improves by ρ^W over a window W, so a window of 50 at the default factor
abandons every ρ > 0.986, and a `PicardSolver` on a stiff problem is slower than that. There is no
value that is right for every problem — so the *diagnosis*, which is consulted only about a solve
that has already spent its budget and therefore decides nothing, is free; while the *stopping*,
which can cut short a solve that would have succeeded, is the caller's to ask for. Set it once the
report has told you the floor is real.

Behaviour at default options is unchanged except for what is printed: no solve stops earlier than
it did, and `f_stall_window = 0` makes `no_progress` constant `false`.

### `NaN` was only half of it

Every guard the nonlinear solvers had against a trial iterate leaving the region where the
problem is representable tested `isnan`, and `isnan` is false for `Inf`. Issue #130 asks whether
that detection works, on the example `f(x) = 5|x-2|³ - 1/|x|` — whose singularity produces `Inf`
at `x = 0`, not `NaN`, so for its own fixture the answer was no. Nothing downstream of the guards
caught it either: `rfₐ > f_abstol_break` cannot, since `f_abstol_break` defaults to `Inf` and
`Inf > Inf` is false. The line searches had never had this gap — `check_anchor` has always tested
`isfinite` — and neither did the `Optimizer` removed in 0.8.0, which tested `isnan(f) || isinf(f)`.
The solvers were the only ones left looking for half the problem.

The distinction the fix turns on is that a non-finite **direction** and a non-finite **residual**
are not the same failure:

- A non-finite **direction is rejected**, as a `NaN` one always was. It cannot be recovered from:
  `nan_recovery!` damps by a factor and `Inf * nan_factor` is `Inf`, so the loop would spend its
  whole budget reproducing the same trial iterate. Rejecting it first is also what makes the
  damping sound — past that guard the direction is finite, so every halving really does shorten
  the step. Previously such a step was not rejected and not damped: the line search saw an
  infinite directional derivative, returned `LINESEARCH_NO_DESCENT`, and the solve made no
  progress without saying why.
- A non-finite **trial residual is damped**, exactly as a `NaN` one was. `nan_recovery!`,
  `report_dogleg_nan` and the dogleg trust-region rejection now all test `isfinite`.
- `havenan` is now `SimpleSolvers.havenonfinite` and tests all three residuals for finiteness.
  It is unexported and internal, so there is no deprecation.

Three defects next to it are fixed with it, the first of which is the serious one:

- **`residual_small` could report convergence on an overflowed solve.** It guarded only
  `isnan(r₀)`, so an infinite `‖F(x₀)‖` made the relative term `f_reltol * Inf = Inf` and the
  gate vacuously true — a residual of `1e10` counted as small, and the solve claimed success
  wherever it happened to land. An overflowed initial residual is no more a usable reference
  scale than an uninitialized one, and is now treated the same way.
- **`iterate_settled` counted an infinite step as a frozen iterate**, since `Inf ≤ ‖x‖·x_suctol`
  holds once `‖x‖` has overflowed too. An iterate that jumped to infinity has neither converged
  nor stagnated; it has broken down, which is what `havenonfinite` is for.
- **`nan_recovery!` at `nan_max_iterations = 0` left its cache untouched**, so the post-condition
  its docstring advertises — that `solution(cache)` and `value(cache)` hold this step's trial and
  its residual — was false. The `PicardSolver` step documents that it reads that cache instead of
  re-evaluating `F`, so it tested a stale residual and committed a stale iterate from the
  *previous* solver step. One trial is now always evaluated and the damping happens before the
  trial it is for, so the budget bounds the damping rather than the evaluation and the cached
  residual always belongs to the direction the cache holds. The Picard step additionally refuses
  to commit a trial whose *residual* is not finite, as `DogLegSolver` already did on radius
  underflow.

Behaviour on any solve that stays finite is unchanged, and the guards cost the same as before —
one pass over the residual either way. Where it changes, it changes in the direction of saying
so: a non-finite direction now raises `NonlinearSolverException` where it used to stall silently,
which a caller driving `solve!` in a time-stepping loop will see as an exception rather than as a
step that quietly achieved nothing. Downstream trajectories are bit-identical
(GeometricIntegrators × GeometricProblems, five integrators over 1000 steps, plus a collisional
initial condition with no root).

## [0.10.1]

Compile-time and allocation fixes. No behaviour change: the same messages, at the same `verbosity`
gates, with the same `maxlog` caps, and every test from 0.10.0 passes unedited.

### The defect

`SimpleSolvers.linesearch_warnings` is called from `solver_step!` on every iteration of every
solve, and its arguments are a `Linesearch` — which carries the closure types of its
`LinesearchProblem` — and a `NamedTuple` of parameters. It is therefore re-specialized for every
*problem* a solver is built for, and because the four `@warn` sites lived directly in its body,
so did all of their `Base.CoreLogging` and string-interpolation code: re-inferred and
re-codegen'd from scratch for each one. 0.9.2 had two short `@warn`s inline in `Backtracking`'s
`solve`; the 0.10.0 rewrite multiplied the message code roughly fivefold without changing where
it is specialized, so what had been a tolerable per-solver cost became the dominant one.

This is invisible in steady-state timings — a solve takes about a millisecond — and shows up
only where many solvers with distinct residual closures are built in one session. On
GeometricIntegrators' Runge-Kutta test suite, which builds one implicit integrator per tableau
(`Gauss(1)` … `Gauss(8)`, the `LobattoIII` and `Radau` families, `PGLRK`), it cost **76 s of the
suite's 145 s** — more than the whole rest of the line search and the Newton step together, and
96.9 % of the suite was compilation.

### Fixed

- The messages moved behind a `@noinline` function barrier,
  `SimpleSolvers.report_linesearch_status(status, name::Symbol, config::Options)`, which mentions
  no closure type and is therefore compiled exactly **once per element type for the whole
  session** instead of once per solver. `linesearch_warnings` remains the only place a line
  search emits messages, and is now a thin wrapper around the barrier plus the
  verbosity-2-gated `curvature_diagnostic` (which genuinely needs the `Linesearch` and the
  parameters, and costs nothing). The Runge-Kutta suite above went to **67 s**, with all 107
  assertions passing — recovering the entire regression. `nonlinear_solver_warnings` and
  `print_status` already had this shape, which is why they never cost anything.
- The same idiom was applied to every other message whose enclosing function is specialized on a
  merit closure or on a solver, so that no reporting site in the package grows with the number of
  solvers built: `curvature_diagnostic`'s message (`report_curvature_violation`, which is called
  from `linesearch_warnings` itself and was therefore the last per-solver message on that path),
  the two `bisection` messages (`report_bisection_nonconvergence`, `report_bisection_nobracket`),
  the three `DogLeg` ones (`report_dogleg_singular`, `report_dogleg_nan`,
  `report_dogleg_underflow`), `nan_recovery!`'s (`report_nan_direction`) and the `NewtonSolver`
  constructor's (`report_static_refactorize`). These messages are short, so the saving beyond
  `report_linesearch_status` is small; the point is that the whole package now has one idiom for
  reporting and no site that grows per solver.
- `linesearch_warnings` filters the two silent outcomes (`LINESEARCH_DECREASED`,
  `LINESEARCH_UNKNOWN`) before calling the barrier as well as inside it, so the path a healthy
  solve takes on every iteration does not make a call that would copy the 27-field `Options` for
  the callee.
- The `LINESEARCH_FLOOR` message's `αmin` clause and both wordings of the `LINESEARCH_EXHAUSTED`
  message are interpolated *inside* their `@warn` rather than into a temporary before the verbosity
  gate. Julia evaluates a `@warn` message only once the gate and `maxlog` have both passed, and a
  solve that cannot progress reports the same outcome on every iteration, so the temporaries were
  built and discarded once per iteration: 272 B per call for `EXHAUSTED` at *every* verbosity once
  its `maxlog = 3` was spent, and 704 B per call for `FLOOR` at `verbosity = 2`. Present since
  0.10.0.
- **A converged solve no longer touches the heap** for any solver or line search (up to
  ForwardDiff's own chunk-mode Jacobian, which allocates array wrappers above `n = 12`):
  - `BierlaireQuadratic`: 256 B per solve → 0. `_bierlaire_fit` both captured and mutated its
    evaluation counter in the merit closure, which boxes it and makes the `trials` of every
    `LinesearchStatus` built from the fit inferred-`Any`; and `triple_point_finder`'s
    `Union{Symbol,Tuple}` return had to be boxed. The bracketing loop moved into a type-stable
    `_triple_point_core` returning `(a, b, c, status)`, the same split `bisection` and
    `_bisection_core` already use; `triple_point_finder` keeps its documented return.
  - `StrongWolfe`: 256 B and 12 allocations per line search → 48 B and one. `wolfe_status` now
    takes the evaluation counter rather than capturing it, and the one-slot memo of φ and φ′ is a
    single holder instead of four `Ref`s. One allocation per line search remains by design: the
    closures that read the memo are handed to `_wolfe_zoom` and to the condition objects, so it
    cannot stay on the stack.

The barriers are internal and unexported. The contract is pinned down in both directions, and
without counting specializations: `test/linesearch_tests.jl` checks the *types* in
`report_linesearch_status`' signature, which bounds its specialization set to one per element type
by construction rather than sampling a couple of closures, and `test/logging_code.jl` scans the
lowered code of every reporter and every per-solver caller for `Base.CoreLogging`, asserting that
the messages are in the barriers and nowhere else. Since the verbosity gates moved with the
messages, the four reporters whose gate can be reached from a constructed problem — the two
`bisection` ones and `DogLeg`'s singular-Jacobian and NaN-merit ones — are additionally driven at
their documented verbosity and one below, so that a wrong gate in a future edit is not silent. The
message texts whose interpolation moved are pinned by text, and a silent reporter is asserted to
allocate nothing.

The allocation fixes are pinned by their *causes* rather than by byte counts, because the suite runs
under the `--check-bounds=yes` that `julia-actions/julia-runtest` passes, which inhibits the inlining
that keeps these closures off the heap and makes any fixed number meaningless: `test/lowered_code.jl`
scans lowered code for the `Core.Box` that a captured-and-mutated local produces, for every
line-search and solver kernel, and the returns whose boxing propagated are `@inferred`. Both hold
however the session was started. The end-to-end byte counts are asserted too, and skipped when the
session does not compile the package the way a caller does.

### Changed

- **The minimum Julia version is now 1.10** (was 1.6). 1.6 has been out of support for some time,
  CI has tested only 1.10 and newer for a while so the old bound was not exercised by anything,
  and both GeometricIntegratorsBase and GeometricIntegrators already require 1.10, so nothing
  downstream can be on less.

## [0.10.0]

Robustness release for the `Backtracking` line search. Downstream packages
(GeometricIntegrators, GeometricProblems, ChargedParticleDynamics) were flooded by

```
Backtracking line search did not satisfy the sufficient decrease condition within 1000
iterations. Returning the last trial step α = 2.220446049250313e-16.
```

— thousands of messages per test run — and could not silence it through the public API.

### The defect

`2.220446049250313e-16 == eps(1.0) == 1.0·0.5^52`, so the ladder always exited via its
`α ≤ eps` guard after ~53 trials; the "within 1000 iterations" in the message was never
true, and neither was the implied diagnosis. The sufficient decrease condition
`φ(α) ≤ φ(0) + c₁·α·φ'(0)` demands a decrease *proportional to* `α` with no round-off
allowance, so once `c₁·α·|φ'(0)|` falls below one ulp of `φ(0)` — at
`α* = eps/(4c₁) ≈ 5.55e-13` for the `‖F‖²` merit of a Newton step — the right-hand side
rounds back up to `φ(0)` and the accept/reject decision is made by *rounding alone*. Two
failure modes followed:

- when the trial point stopped moving above `α*`, the condition "succeeded" at `α ≈ 2.3e-13`
  purely because the frozen merit tied a rounded right-hand side. The returned step did not
  move `x` at all, and **nothing was reported**;
- otherwise the ladder ran to `α = eps` and emitted the warning above.

Either way the outer iterate froze, the solve spun to `max_iterations`, and a second
misleading warning (`"Solver took 1000 iterations."`) followed. The underlying user-visible
cause is an `f_abstol` below the residual's own round-off floor — unsatisfiable, and *not*
rescued by `f_reltol`, which is anchored at `‖F(x₀)‖` and therefore becomes *tighter* the
better the initial guess is.

### Added

- `LinesearchStatus`, `LinesearchOutcome` (`LINESEARCH_DECREASED`, `LINESEARCH_FLOOR`,
  `LINESEARCH_EXHAUSTED`, `LINESEARCH_NO_DESCENT`, `LINESEARCH_STATIONARY`,
  `LINESEARCH_UNKNOWN`) and `solve_with_status` are exported; the accompanying predicates and
  accessors `issufficient`, `isfloor`, `steplength`, `outcome` and `trials` are *not*, since
  they are generic names a package doing `using SimpleSolvers` may want for itself — reach them
  as `SimpleSolvers.steplength` and so on. `solve_with_status`
  returns the step length *plus* why the search stopped, which the step length alone cannot
  express — a tiny `α` may be the right answer or all that is left after the merit turned out
  to be irreducible. All six built-in methods report a genuine outcome (see the contract section
  below); the generic `LINESEARCH_UNKNOWN` fallback remains for user-defined methods.
  `SimpleSolvers.linesearch_warnings` is now the single place a line search emits messages.
- `Backtracking` gained a `τ_ulps` keyword (default 4): the round-off *resolution* of the merit,
  `τ = τ_ulps·ulp(φ(0))`, from which the smallest *informative* step
  `αmin = τ/(c₁|φ'(0)|) = 2·τ_ulps·α*` is derived. Because `αmin` is a factor `2·τ_ulps` above
  `α*`, the search does not enter the region where the test is decided by rounding — unless
  `backtracking_αmin`'s upper clamp at `√eps(T)` binds, which it does for a very flat merit in
  double precision and for essentially any merit in `Float16`. Trial steps below `α*` are safe
  there because the condition reduces to plain monotonicity (see below), and such an accept is
  classified `LINESEARCH_FLOOR`. `τ_ulps = 0` recovers the exact condition. New (unexported)
  `armijo_tolerance`, `backtracking_αmin`, `backtracking_interpolation`, and the constants
  `DEFAULT_ARMIJO_τ_ULPS` and `BACKTRACKING_SHRINK_MIN`.
- `SufficientDecreaseCondition` gained a keyword-only `τ` field (default `zero(T)`, i.e. the
  exact former condition) and a two-argument call form `sdc(α, fα)` taking a merit value the
  caller already computed, so neither `Backtracking` nor `StrongWolfe` evaluates the merit twice
  per trial. `StrongWolfe` keeps `τ = 0`. The condition is
  `fα ≤ min(f₀, f₀ + cαd₀ + τ)`: the allowance may reduce the decrease *demanded*, but it never
  accepts a step whose merit exceeds `f₀`.
- `armijo_ulps(T[, c₁])` makes the round-off resolution **precision-aware**, and is what every
  method now uses in place of the bare `DEFAULT_ARMIJO_τ_ULPS`. `τ` must be at least ~an ulp of
  `φ(0)` to recognise a merit at its round-off floor, and far below the `2c₁·φ(0)` the condition
  demands at `α = 1` to leave that condition meaningful; the two are compatible only while
  `eps(T) ≪ 2c₁`. That holds by ~10 orders of magnitude in `Float64` and by a factor 400 in
  `Float32`, so the nominal 4 ulps stands in both and their behaviour is bit-identical to before.
  It fails outright in `Float16`, where `eps(T) = 9.8e-4` already exceeds `2c₁ = 2e-4`: the
  nominal `τ` was *twenty times* the demanded decrease, which degenerated the Armijo test to
  plain monotonicity at every `α` and — worse — classified a genuine two-ulp decrease as
  `LINESEARCH_FLOOR`, which `solver_step!` feeds to `flag_stall!`, so a *converging* half-precision
  solve could be reported as stagnated. The cap (`ARMIJO_τ_DEMAND_FRACTION = 0.01`, i.e. `τ` may
  distort the demanded decrease by at most one percent) drops `Float16` to ~2e-3 ulps, in effect
  the exact condition. Nothing is lost: the floor is still detected without `τ`, both by the
  condition degenerating to `φ(α) ≤ φ(0)` at a small enough trial step and by `Backtracking`'s
  two-consecutive-bit-identical-merits check. `Backtracking` applies the cap in its inner
  constructor, so every path in — including `change_precision` and an explicitly oversized
  `τ_ulps` — gets a resolution the element type can support.
- `Options` gained `linesearch_max_iterations` (default `linesearch_iterations(T)`: 60 for
  `Float64`, 31 for `Float32`, 18 for `Float16`) and `max_stalls` (default `MAX_STALLS = 2`).
- `SimpleSolvers.with_config(ls, config)` returns a `Linesearch` with the problem and method of
  `ls` but different `Options`.
- `NonlinearSolverStatus` is exported; `SimpleSolvers.isconverged`, `isstalled` and
  `status(solver, state)` are not, `status` least of all — a downstream package that does
  `using SimpleSolvers` and defines its own `status` would get a method-definition error rather
  than a shadowing warning. `solve!` returns `x`, not a status, so
  `SimpleSolvers.status(solver, state)` is how a caller inspects the outcome — in particular
  whether a solve *converged* or merely *stagnated* at the residual floor.
- `SimpleSolvers.residual_small`, `iterate_settled`, `stalled_step`, `record_stall!`,
  `flag_stall!`, `stall_number` and `needs_refresh`.

### Changed (behavioural)

- **`Backtracking` no longer decides the sufficient decrease condition by rounding.** It now
  checks the anchor up front (a non-descent or non-finite `φ'(0)` returns the caller's `α`
  immediately instead of shrinking 53 times to find out, consistent with `StrongWolfe`; a
  stationary `φ'(0) = 0` is benign and reported only at `verbosity ≥ 2`), stops at `αmin`
  rather than `eps`, detects a bit-frozen merit, and shrinks by safeguarded quadratic/cubic
  interpolation confined to `[0.1α, p·α]` instead of a fixed factor `p`. `Backtracking.p` is
  therefore now an *upper bound* on the shrink factor, so the trial sequence is pointwise never
  longer than before. Warnings report the true trial count and the true reason. The
  round-off-floor and stationary-anchor outcomes are reported only at `verbosity ≥ 2` — both are
  the *expected* final state of a converged solve, so warning about them at the default
  verbosity would mean warning about success (measured on GeometricProblems, gating them at
  `verbosity ≥ 1` newly surfaced one message each on three previously-silent solves). The
  remaining outcomes are rate-limited with `maxlog`.
- **A line search now shares its solver's `Options`.** Every solver used to build its
  `Linesearch` with an `Options` constructed from nothing but defaults, so
  `NewtonSolver(…; verbosity = 0)` did *not* silence the line search (downstream packages had
  to swallow the messages with a `NullLogger`) and a user-supplied iteration budget never
  reached the inner ladder. `config(linesearch(s)) === config(s)` now holds for `NewtonSolver`,
  `PicardSolver` and `DogLegSolver`, in every constructor arity.
- **`max_iterations` no longer doubles as the line-search budget.** It bounds only the outer
  nonlinear iteration; the `Backtracking` ladder, the `StrongWolfe` bracketing and zoom phases
  and `bisection` are bounded by `linesearch_max_iterations`. The default therefore drops from
  1000 to 60 for `Float64` — unobservable, since all of these loops terminate on their own
  floor long before either bound. `Quadratic` and `BierlaireQuadratic` are bounded by the same
  field: the (unexported) `max_number_of_quadratic_linesearch_iterations` and the constants
  `MAX_NUMBER_OF_ITERATIONS_FOR_QUADRATIC_LINESEARCH[_SINGLE_PRECISION]` are removed, so their
  budget is now settable by the user like every other line search's.

  This is the one place where the split *is* observable, and it is an improvement. Their budget
  rises from 20 to 60 (`Float64`) and from 5 to 31/18 (`Float32`/`Float16`), which lets them
  resolve the one-dimensional subproblem further. Measured over 300 random starting points on
  the `exp(x)(x³ − 5x² + 2x) + 2` root-finding fixture with `BierlaireQuadratic` as the
  `NewtonSolver` line search, the `Float64` 95th-percentile distance from the root drops from
  1.9e6 to 0.5 `eps` with a fresh Jacobian and from 6.0e6 to 1.6 `eps` with `refactorize = 5`
  (median 8599 → 0.50). Note that most of that gain comes from fixing the single-point stall
  described below, not from the budget itself: the intermediate figures (9.7e3 and 8.5e4 `eps`)
  were solves hitting the raised cap through the stall.
- **A stagnating solve now stops after `max_stalls` steps instead of running to
  `max_iterations`.** A step is *stalled* when it did not move the iterate while the residual is
  not small — the exact logical complement of the existing `x_converged` gate, so stagnation
  and convergence are mutually exclusive by construction. This is diagnosed from the step
  actually taken, so it also covers a `Static` step along an underflowed direction, a collapsed
  `DogLeg` trust-region radius and a locally expanding `Picard` map; a line search that reports
  `LINESEARCH_FLOOR` or `LINESEARCH_NO_DESCENT` additionally flags it one iteration earlier.
  A counter (rather than a one-shot stop) is used because the step *after* a stalled one is
  deliberately attempted under better conditions — see the next entry. `max_stalls = typemax(Int)`
  restores the old behaviour. The two misleading warnings are replaced by one message naming the
  achieved residual, the requested tolerance and both remedies, rate-limited with `maxlog` so
  that a caller looping `solve!` per time step does not see it once per step.
- **A stalled step forces a fresh Jacobian on the next step.** `maybe_refactorize!` gained a
  `stalled` keyword, supplied by `solver_step!` from the new `SimpleSolvers.needs_refresh(state)`.
  Without it, a quasi-Newton solver with `refactorize = r` would rebuild the same direction from
  the same stale Jacobian for up to `r - 1` further steps and reproduce the same negligible step,
  so `max_stalls = 2` could give up at the second of those for a reason a fresh Jacobian would
  have fixed. Now the second consecutive stall is one a freshly evaluated Jacobian did *not* fix,
  which makes `max_stalls = 2` conclusive for every `refactorize` rather than only for
  `refactorize = 1`. `DogLegSolver` folds the same signal into its existing `force_refresh`.
- **`LINESEARCH_NO_DESCENT` is acted on rather than only reported.** An ascent anchor is a
  stale-Jacobian symptom whose remedy is to refresh the Jacobian, so `solver_step!` now leaves the
  iterate where it is — moving along a direction the line search has rejected outright would only
  make the retry start from a worse point — and records a stall, which triggers exactly that
  refresh. Previously the full step was taken along the ascent direction, the iterate moved (so
  nothing counted it as a stall), and the solve ran to `max_iterations`. The line search itself
  still returns `α > 0` as its contract requires; whether to use it is the caller's decision.
- **`solve!` tests the stopping criteria before the first step.** An initial guess that already
  satisfies them is no longer perturbed by a full solver step (Jacobian, factorization, and a
  line search asked to improve an already-exact residual). Only the absolute branch is
  reachable at iteration 0, so this fires exactly when `‖F(x₀)‖ ≤ f_abstol`; with the default
  `f_abstol = 0` that means an exact root. Two consequences: with `min_iterations = 0` and
  `f_abstol > 0` an already-satisfying guess now takes **zero** steps instead of one, and
  `f_abstol_break` can now fire before any step. `min_iterations ≥ 1` is unaffected.
- The line search no longer re-evaluates the merit at the `α = 0` anchor: `solver_step!` passes
  the residual the solver has already computed as `params.φ₀`, saving one `F` evaluation per
  solver step. A caller driving `solver_step!` by hand from a state whose `value` is stale must
  not supply it.
- `StrongWolfe` no longer evaluates the merit twice per trial step. Both its expansion loop and
  its zoom phase called the one-argument `sdc(α)` immediately after computing `φ(α)`, and the
  status construction re-evaluated `φ` at the accepted step; all three now reuse the value in
  scope (`_wolfe_zoom` returns `(α, φ, n)`). For a `NonlinearSolver` each of those was a full
  residual evaluation.
- `LinesearchStatus.trials` is now the true merit-evaluation count for every method.
  `Bisection`, `Quadratic` and `BierlaireQuadratic` reported a hardcoded `0`, so the
  round-off-floor message read "in 0 trial step(s)", and `StrongWolfe` counted only its expansion
  loop. `LinesearchStatus.αmin` remains a shrinking-ladder quantity and is documented as
  `zero` — "not applicable" — for the bracketing and minimising searches, which no longer print
  it.
- `Base.show(::Backtracking)` includes `τ_ulps`; `Base.show(::NonlinearSolverStatus)` appends a
  `stalls` line only when it is nonzero, so the printout of a fresh status is unchanged.
- Passing `linesearch = …` to `PicardSolver`/`DogLegSolver` is still an error, but now raises a
  `MethodError` rather than an `Options` error.

### The line-search contract (standardised across all six methods)

Investigating a crash in `BierlaireQuadratic` (below) showed the six line searches differing
along eight independent axes — only some of them principled. Every method reached through
`solve`/`solve_with_status` now guarantees:

1. **It never throws.** A situation it cannot handle is *reported*, never raised: a line search
   must not abort the enclosing solve. `triple_point_finder`, `bracket_minimum` and
   `bracket_minimum_with_fixed_point` return `nothing` instead of calling `error(...)` (four
   sites), and each method maps that onto a `LinesearchOutcome`.
2. **It returns `α > 0`.** Never the `α = 0` anchor (which freezes the outer iterate) and never a
   negative step. `Quadratic` and `Bisection` used to return negative steps — measured at up to
   `α = -3` for `Bisection`, in 49 of ~3750 calls with `refactorize = 5` — because both inherit a
   direction flip from `bracket_minimum`. That was emergent rather than designed: `α` scales a
   direction that has already been chosen, an ascending anchor arises *only* from a stale Jacobian
   (zero occurrences with `refactorize = 1` over 3727 calls), and the correct response to
   staleness is to refresh the Jacobian, which `maybe_refactorize!` already does. The flip stays
   in `bracket_minimum` itself, which is a general-purpose minimum bracketer; only the line-search
   layer restricts it. Verified: 0 negative steps in ~45 000 calls, down from 49.
3. **All six implement `solve_with_status`; `solve` is a thin wrapper.** Previously only
   `Backtracking` did, which meant `solver_step!`'s `isfloor(lsstatus) && flag_stall!(state)` was
   dead code for five of six methods — stall detection now works whatever line search is chosen.
   This also collapses six inline warning sites into `linesearch_warnings`, giving one message
   site and one verbosity policy (`Bisection` warned at `≥ 1` where `BierlaireQuadratic` warned at
   `≥ 2` for the same class of event).
4. **A non-finite or ascending anchor is reported, not assumed away** — the new (unexported)
   `check_anchor` is the single definition of that policy, used by every method. This closes an
   `AssertionError` in `StrongWolfe`: a `NaN` derivative is not `≥ zero(T)`, so it slipped past
   the descent check into `SufficientDecreaseCondition`'s `@assert !isnan(d₀)` and aborted the
   solve. `StrongWolfe` could also return `α = 0` from its zoom phase, despite a comment claiming
   otherwise.
5. **Cost is bounded independently of the merit's scale.**

Deliberately *not* standardised: the meaning of the input `α` and what each method guarantees
about the step, because there are two families — condition-satisfying and `α`-relative
(`Backtracking`, `StrongWolfe`, `Static`) versus minimising and `α`-independent (`Bisection`,
`Quadratic`, `BierlaireQuadratic`, which check no Wolfe condition). Documented on
`LinesearchMethod`.

`LINESEARCH_DECREASED` is documented as "the merit decreased by more than `τ`" rather than
"satisfies the `SufficientDecreaseCondition`", since the minimising searches never test one.

### Fixed: `BierlaireQuadratic` could abort a solve, or stall until its budget ran out

**The crash.** `triple_point_finder` raised
`The function f must be decreasing at 0.0` — 3 of 300 random starts — aborting the whole solve.
Two distinct causes, both measured: an **ascent anchor** (`φ′(0) = +2.06e-15` for `Float64`,
`+1.10e-02` for `Float32`, both with `refactorize = 5`), because the entry point never checked
`φ′(0)` while claiming in a comment that the `α = 0` anchor was "guaranteed decreasing"; and a
**merit flat to round-off** (`φ(δ) − φ(0) = 0` exactly, `Float32`, `refactorize = 1`). The
response was wrong for both: halving `δ` five times and then erroring. Halving answers an
*overshoot*; for an ascent direction nothing helps, and for a round-off-limited probe a smaller
`δ` is strictly less informative. `triple_point_finder` now halves only when the rise exceeds
`4 eps(f(x₀))`, so a flat merit costs 2 evaluations instead of 12 followed by a throw.

**The stall.** `φ(α) = c·(α−1)²` cost 15 / **70** / 14 merit evaluations at `c` = 1 / 1e-6 /
1e-12 — a 5× swing from a pure rescaling, with the middle case exhausting its budget. It was
stuck on a single point, evaluating `α = 0.99999999999999911` thirty-plus times in a row: when
`χ` lands on `b`, both branch tests are false, so the triple becomes `c ← b` with `b` unchanged,
the next fit is degenerate, and the `(a+c)/2` fallback plus the anti-stalling shift map back onto
`b` while `c − a` never shrinks. `shift_χ_to_avoid_stalling` exists to prevent exactly this and
does not. The fit now bisects the wider sub-interval whenever `χ` coincides with a bracket point,
making `c − a` contract strictly every iteration. Cost is now 15/16/16/15/15 across merit scales
`1e-12 … 1e12`, and no `α` is evaluated more than twice.

This was also the cause of the poor accuracy that the previous entry attributed to the raised
iteration budget: those solves were hitting the cap, not converging poorly. Over 300 random
starts the `Float64` 95th-percentile distance to the root improves from **9.7e3 to 0.5 `eps`**
with a fresh Jacobian and from **8.5e4 to 1.6 `eps`** with `refactorize = 5` (median 8599 → 0.50),
so the `tolfac` on the two `BierlaireQuadratic` fixture rows is back to the 2 `eps` every other
method meets.

The merit-space comparisons in the `BierlaireQuadratic` termination test now use the shared
round-off allowance `τ = armijo_tolerance(φ₀, τ_ulps)` instead of `ε`. One absolute constant used
to govern three incommensurable quantities — a bracket width in `α` and two merit differences.
This is correctness-neutral (the returned `α` was already scale-invariant, and the `α`-space width
term is the binding one); it removes a latent hazard rather than fixing observed behaviour.

Internal `solve` overloads that were algorithm steps rather than entry points
(`solve(ls, a, b, c, params, n)`, `solve(ls, α₀, params, n)`, `solve(ls, α₀, α₁, params)`) are now
private helpers, so `solve`/`solve_with_status` is unambiguously the public entry point.

### Changed (breaking)

- `Quadratic` and `Bisection` no longer return negative steps. The test that pinned the old
  behaviour asserted `solve(ls, 0.0) ≈ -1.0`. A result that is still non-positive after the
  retry from the `α = 0` anchor is reported as `LINESEARCH_FLOOR` (not `LINESEARCH_NO_DESCENT`,
  which would contradict the anchor check that already passed).
- `bracket_minimum` and `bracket_minimum_with_fixed_point` return `Union{Nothing,…}` instead of
  throwing, and `triple_point_finder` returns `Union{Symbol,…}`. **`bracket_minimum` is
  exported**, so `a, b = bracket_minimum(f, x)` on an unbracketable `f` now raises
  `MethodError: iterate(::Nothing)` where it used to raise a descriptive error, and code that
  relied on the throw to detect failure now proceeds silently. The other two are not exported.
  `triple_point_finder` distinguishes its two failures — `:flat` (the merit does not resolve a
  decrease, mapped to `LINESEARCH_FLOOR`) from `:unbracketable` (there *is* a decrease that
  could not be bracketed, mapped to `LINESEARCH_EXHAUSTED`) — because conflating them makes the
  outer iteration count a *descending* merit as stagnation.
- Removed the unexported `max_number_of_quadratic_linesearch_iterations` and the constants
  `MAX_NUMBER_OF_ITERATIONS_FOR_QUADRATIC_LINESEARCH` and its `_SINGLE_PRECISION` sibling; both
  quadratic searches now use `Options.linesearch_max_iterations`.
- Removed the `solve(::Linesearch{<:Bisection}, α₀, α₁, params)` overload and the
  `BierlaireQuadratic` `solve(ls, α₀, params, iteration_number)` overloads, which made the
  public `solve` name ambiguous; `solve`/`solve_with_status` with a single `α` is the entry
  point. The private `_bisect_on`, `_bierlaire_fit` and `_quadratic_search` replace them.
- `DEFAULT_ARMIJO_τ_ULPS` and `armijo_tolerance` moved from `linesearch/backtracking.jl` to
  `base/options.jl` so that `bracketing/` can use them, and `armijo_tolerance`'s second argument
  widened from `::T` to `::Real`. Both are unexported.
- `assess_convergence` returns a **4-tuple** `(x_converged, f_converged, f_increased, stalled)`.
  Existing `a, b, _ = assess_convergence(…)` destructurings keep working unchanged.
- `NonlinearSolverStatus` gained the fields `stalls::Int` and `stalled::Bool`;
  `NonlinearSolverState` gained `stalls::Int` and `stallflag::Bool`. Positional construction of
  either changes accordingly.
- `Backtracking` gained a fifth field `τ_ulps::T`. The positional inner constructor defaults
  it, so `Backtracking{T}(α₀, c₁, c₂, p)` still works.

## [0.9.2]

### Fixed

- `Quadratic`: a `Float16` fix in the quadratic line search.

## [0.9.1]

### Changed (breaking)

- The default line search of `NewtonSolver(x, F, y; …)` is `Backtracking` again, reverting the
  change to `StrongWolfe` made in 0.9.0. Pass `linesearch=StrongWolfe(T)` to opt in to the
  strong Wolfe conditions.

## [0.9.0]

Pre-1.0 breaking release from the 2026-07 code-review remediation. The bulk is bug
fixes to exported-yet-untested paths; the entries below are the user-visible
breaking and additive changes. (Behavioral bug fixes that do not change a public
signature are not enumerated here.)

### Removed (breaking)

- **Exported names that were undefined or dead on arrival:** `LUSolverLAPACK`,
  `BracketingMethod`, `IterativeMethod`, `algorithm`, `result`, `state`, `status`,
  `minimizer`, `gradient`, `hessian`, `print_hessian`. All were exported but either
  undefined (`UndefVarError`) or non-functional; nothing working could depend on them.
  They can be re-exported when actually implemented.
- Exported `NonlinearMethod` (removed); `NonlinearSolverMethod` is now exported in its
  place. `LinesearchMethod` is now a direct subtype of `SolverMethod`
  (was `<: NonlinearMethod`).
- The `minimum` export (and the corresponding `import Base.minimum`): no method for it
  was ever defined here. The optimizer subsystem it belonged to now lives in a separate
  package, and the dangling references to it (docstrings, an orphaned TikZ diagram) were
  removed.
- Phantom type parameters: `AT` from `NonlinearSolver`; the eltype `T` from
  `NonlinearProblem` (now `NonlinearProblem{TF,TJ}`).
- The `NonlinearProblem{T}(F, [J,] n₁, n₂)` size-only convenience constructors
  (zero callers; the `{T}`=eltype syntax is invalid after dropping the phantom `T`).
- The dead `NonlinearPreconditioner` type and the `DEFAULT_Δ_REDUCTION` constant.
- The `QuasiNewtonSolver` type alias and export (it was just
  `NonlinearSolver{T,Newton{false}}`, i.e. the same solver as `NewtonSolver` with a
  different `refactorize` default). There is now a single `NewtonSolver` type
  (`NonlinearSolver{T,Newton}`); build a quasi-Newton solver with
  `NewtonSolver(…; refactorize=n)` (or via `NonlinearSolver(QuasiNewton(n), …)`).
  ([issue #149](https://github.com/JuliaGNI/SimpleSolvers.jl/issues/149))
- The error-swallowing fallbacks `initialize!(x...)`, the 1-arg
  `solver_step!(::NonlinearSolver)`, and the generic two-arg `Gradient` functor;
  unsupported calls now raise a proper `MethodError`.
- The `Options.g_restol` field (and its `g_restol(::Options)` accessor). Its role — the
  residual tolerance in the convergence check — is now filled by `f_reltol`
  (defaulting to `√eps(T)`, `g_restol`'s former value), which additionally scales with
  the initial residual. `Options(; g_restol=…)` is no longer a valid keyword.

### Changed (breaking)

- The concrete nonlinear-solver method types were renamed to drop the `Method` suffix:
  `NewtonMethod` → `Newton`, `QuasiNewtonMethod` → `QuasiNewton` and
  `PicardMethod` → `Picard`. The old names are gone; update
  `NonlinearSolver(NewtonMethod(), …)` call sites to `Newton()` (etc.).
- `Newton` no longer carries a type parameter (was `Newton{QT}` with
  `QuasiNewton = Newton{false}`): the Newton/quasi-Newton distinction is entirely
  captured by the existing `refactorize::Int` field, so `Newton` is now a plain
  struct with `Newton(refactorize=1)` (mirroring `DogLeg`). `QuasiNewton` is kept
  as a convenience constructor `QuasiNewton(refactorize=5) = Newton(refactorize)`.
  `Newton{true}`/`Newton{false}` no longer parse.
  ([issue #149](https://github.com/JuliaGNI/SimpleSolvers.jl/issues/149))
- The default line search of `NewtonSolver(x, F, y; …)` changed from `Backtracking`
  to `StrongWolfe` (the only line search that genuinely enforces the strong curvature
  condition). Pass `linesearch=Backtracking(T)` to restore the previous behavior.
  (`DogLegSolver` is a trust-region method and does not run the stored line search, so
  its default is unaffected; `PicardSolver` takes no line search.)
  **Reverted in 0.9.1** — the default is `Backtracking` again; see below.
- `CurvatureCondition`'s `mode` is now a positional `Val{:Standard}()`/`Val{:Strong}()`
  argument (was a runtime `mode::Symbol` keyword) — inference-stable.
- `DogLegSolver` now uses a carried, ρ-based trust-region radius (N&W Alg. 4.1; new
  `DogLegCache` `trust_radius[!]` accessors) and `solver_step!(::DogLegSolver)` no
  longer takes a `Δ` keyword. (Like `Newton`, DogLeg still accepts a `refactorize`
  keyword, `refactorize > 1` reusing the Jacobian and its factorization between steps
  for a quasi-Newton-style dogleg method.)
- `DogLegSolver` no longer accepts a `linesearch` keyword. DogLeg is a trust-region
  method: its `solver_step!` sets the step length via the trust-region radius and never
  consults a line search, so the keyword was silently ignored (and the inherited
  `Static`-line-search warning falsely implied it mattered). Passing `linesearch=…` is
  now an error rather than a no-op; the structurally mandatory field is filled with a
  trivial `Static` step. Same fix as the `QuasiNewton`/`Picard` silently-ignored-keyword
  cases.
- `PicardSolver` is now a residual-safeguarded fixed-point iteration and no longer
  accepts a `linesearch` keyword (`d = −F` is not a descent direction for the `‖F‖²`
  merit, so a line search would be silently ignored; passing one is now an error).
- `alloc_x`/`alloc_g`/`alloc_h`/`alloc_j` reject non-floating-point element types with
  a clear error instead of a cryptic `InexactError`.
- `LinearProblem(A, y)` now stores *copies* of `A` and `y`, so the problem is usable
  right after construction. (It used to NaN-initialize both, silently discarding the
  arguments' values until an explicit `update!`.) The size-only constructors still
  allocate with `NaN`s.
- `Quadratic` and `BierlaireQuadratic` now validate their constructor parameters
  (like `Backtracking` and `StrongWolfe`); invalid values (e.g. `ε ≤ 0`,
  `s_reduction ≥ 1`) raise an `AssertionError` instead of being accepted.
- The single-step bracketing line searches (`Bisection`, `Quadratic`,
  `BierlaireQuadratic`) now fold the caller's trial step `α` into bracketing instead
  of discarding it (issue #164). In each case the `α = 0` anchor (where a descent
  direction is guaranteed decreasing) is kept as the safe fallback, and `α` is probed
  via one extra derivative evaluation:
    - `Bisection`: if `φ′(α) ≥ 0` the interval `[0, α]` is used directly as the
      bracket, otherwise `α` seeds the bracketing step scale (clamped to
      `[DEFAULT_BRACKETING_s, 1]`);
    - `Quadratic`/`BierlaireQuadratic`: bracketing starts at `α` when `φ′(α) < 0`
      (`α` on the descent side, minimiser to its right), otherwise at `0`.
  The returned step still converges to the line minimiser, but is no longer
  independent of `α`.
- Internal: the (unexported) `bracket_minimum_with_fixed_point` returns the
  bracket *with the merit values at its endpoints*, `(a, b, f(a), f(b))`; both
  quadratic line searches iterate instead of recursing and no longer re-evaluate
  the merit at points whose values are already known (2–3 fewer merit
  evaluations per interpolation iteration). The internal
  `SufficientDecreaseCondition`/`CurvatureCondition` value fields were renamed
  (`f`→`f₀`, `d`→`d₀`) so they no longer differ from the callable fields
  (`F`/`D`) only by letter case.

### Added

- `StrongWolfe` line search (Nocedal & Wright Alg. 3.5/3.6, bracket + zoom): the only
  line search that genuinely enforces the strong curvature condition.
- `solve(ls::LinearSolver, args...)`: allocating counterpart of `solve!` for a
  prebuilt `LinearSolver` (previously only `solve(::LU, …)` existed, so a
  pre-factorized solver could not be used through `solve`).
- An LU implementation of the (long-documented) `solve!(x, lsolver, b)` form that
  solves against the stored factorization; it used to unconditionally throw
  "no method implemented".
- Aqua.jl, JET.jl, and construct-every-export smoke tests as CI quality gates.
- The diagnostics helpers `check_gradient`, `check_hessian`, `check_jacobian` and
  `print_jacobian` (and their `NewtonSolver` forwarders) gained an
  optional leading `io::IO` argument (defaulting to `stdout`), so their output can be
  redirected or captured. `print_jacobian` now renders via `show(io, "text/plain", J)`
  instead of `display(J)`: the terminal output is identical but is now deterministic and
  honours the given `io` (a rich frontend gets plain text rather than an HTML table).
- `Options` gains `dogleg_radius_initial`, `dogleg_radius_max`, `dogleg_radius_shrink`
  and `dogleg_radius_expand` fields (defaulting to `DOGLEG_Δ_INITIAL = 1.0`,
  `DOGLEG_Δ_MAX = 1e2`, `DOGLEG_Δ_SHRINK = 0.25` and `DOGLEG_Δ_EXPAND = 2.0`), so the
  `DogLegSolver`'s trust-region radius bounds and its shrink/expand factors can be
  tuned for problems whose natural scale differs from 1 (the solver now reads these
  from `Options` instead of the hard-coded constants).

### Fixed (highlights)

See `bugs.md` for the full list. Notable correctness fixes: backtracking no longer
stalls to a denormal when enforcing the curvature condition; stagnation is no longer
reported as convergence (residual-gated criteria); the DogLeg cluster (verbosity-gated
termination, wrong directional derivative, stationary-point NaN, unbounded recursion,
trust radius now reset on solver reuse, undefined (NaN) trial merits rejected by
shrinking the radius instead of rescaling the dogleg directions); non-square
finite-difference Jacobians; precision-aware FD step `8√eps(T)`; singular linear
systems now throw `SingularException` instead of returning NaN;
`default_precision(T)` is now defined for all `AbstractFloat`s (used to error for
`Float16`/`BigFloat`); `NonlinearSolver(QuasiNewton(n), …)` now honors `n`
(the method's `refactorize` field used to be silently discarded in favor of the
default 5); `DogLegSolver(x, y; F=…)` follows the same friendly `F=missing`
pattern as the other solvers; and numerous broken convenience entry points and
docstrings.

Follow-up verification pass (independent re-review of the implemented algorithms):
the `StrongWolfe` line search no longer returns an unvalidated, freshly-doubled step
on the rare bracketing-exhaustion path (reachable with a small `max_iterations` or
`αmax = Inf`); it now returns the last trial step that satisfied sufficient decrease,
restoring its documented "never worse than Armijo" guarantee. The internal
`bracket_minimum_with_fixed_point` now stops at the *turning point* (where the merit
stops decreasing) rather than only where it climbs back above the fixed left anchor
`f(a)`, so the `Quadratic` line search no longer errors on merits whose right tail
stays below `f(a)` (e.g. one that dips to a minimum then only asymptotes back up).
The DogLeg solver no longer freezes when the carried trust-region radius underflows:
a step that enters with a collapsed radius (`Δ ≤ eps`) now resets the radius and
forces a fresh Jacobian, so it makes progress instead of silently spinning to
`max_iterations`. This is reachable in quasi-Newton mode (`refactorize > 1`), where a
stale Jacobian's steepest-descent direction need not reduce `‖F‖²`; the default
`refactorize = 1` (Jacobian refreshed every step) is unaffected.
The `Quadratic` line search's near-stationary early return now returns the bracket
point `a` at which the derivative was actually tested rather than the loop's start
`α` (they differ only when the bracketer flipped because the start was not on the
descent side). Plus minor cleanups: a dead assignment removed from `bisection`, and
the `triple_point_finder` docstring corrected to state its actual (non-strict on the
left) bracket guarantee.

Second review pass (seven further correctness fixes):
- `DogLegSolver` no longer moves the iterate to a worse point when the trust-region radius
  underflows without an acceptable step. On underflow it committed the last (rejected) trial
  as long as its merit was finite — even if that trial *increased* `‖F‖²` — violating
  monotonicity (reachable in quasi-Newton mode where a stale Jacobian's dogleg legs ascend
  the merit). It now commits the last trial only if it actually decreased the merit,
  otherwise the iterate is left unchanged (a stall the residual-gated test reports as
  non-converged). The step magnitude at underflow is `O(eps)`, so the practical effect is
  small, but the monotonicity guarantee now holds.
- `PicardSolver`'s residual-monotonicity damping loop no longer (a) re-evaluates `F` at the
  full step `α = 1` — that residual is reused from the NaN safeguard, saving one `F`
  evaluation per Picard step — nor (b) commits an *unchecked* step. The loop was bounded by
  `config.max_iterations` and, on count-exhaustion (reachable with a small
  `max_iterations`), applied an `α` shrunk one factor past the last evaluated step, so the
  committed iterate's residual was never checked. It is now bounded by the step underflow
  (`α ≤ eps`, independent of `max_iterations`) and always commits the last actually-evaluated
  iterate, preserving the `‖F(x + αd)‖ ≤ ‖F(x)‖` guarantee.
- `LinearSolver`/`LU` now **restrict the element type to floating-point** — real
  (`AbstractFloat`) or complex (`Complex{<:AbstractFloat}`). A non-float input (integer,
  rational, …) is rejected at construction with a clear `ArgumentError` instead of being
  silently promoted to `Float64`. Previously an integer matrix was promoted, but the
  promoted solver was only partially usable (`factorize!`/`ldiv!`/`solve!` were locked to
  the promoted type, so reusing it with the original integer arguments threw a `MethodError`
  or hit the `ldiv! not implemented` stub). Since the package only ever solves real/complex
  float problems, rejecting non-float input up front is clearer than promoting. ⚠ Breaking:
  `LinearSolver(LU(), A)` for an integer/rational `A` now errors; convert with `float.(A)`
  (or `complex(float.(A))`) first.
- Convergence assessment now uses the standard **`atol + rtol·‖F₀‖` residual test**. The
  successive-change criteria were gated on a fixed *absolute* residual `rfₐ ≤ g_restol`
  (`≈ √eps`), so a well-scaled solve whose residual floors at a large absolute value
  (a large-magnitude or ill-conditioned `F`, e.g. `F(x) = 10¹⁰·(x²−2)`) could never be
  reported as converged and ran to `max_iterations`. The gate is now
  `rfₐ ≤ f_abstol + f_reltol·‖F(x₀)‖`, with `atol = f_abstol` and `rtol = f_reltol`
  relative to the initial residual, so the tolerance follows the problem scale while a
  step that stalls near its initial residual is still rejected. The (previously unused)
  `Options.f_reltol` field now holds the relative tolerance and defaults to `√eps(T)`
  (was `2eps(T)`); the redundant `g_restol` field was removed (see *Removed (breaking)*).
  Note the default `f_abstol = 0` makes the default gate purely relative — there is no
  longer a fixed `√eps` absolute floor for problems whose `‖F(x₀)‖ < 1`; set `f_abstol`
  to restore one. `NonlinearSolverState` gained an `initial_residual` field (set by
  `initialize!`) to carry `‖F(x₀)‖`; the relative term is dropped (leaving the absolute
  `f_abstol` test) until the state is initialized.
- `Backtracking` no longer returns `α = 0` when the sufficient-decrease condition
  cannot be met within `max_iterations`. Returning the `α₀ = 0` anchor froze the outer
  iterate (`x .+= 0 .* d`) and spun the solve to `max_iterations`; it now returns the
  last trial step actually evaluated and stops shrinking once `α ≤ eps` instead of
  driving `α` to a denormal over all iterations.
- The custom LU solver's bare-RHS forms `solve!(x, lsolver, b)` / `solve(lsolver, b)`
  (which solve against the *stored* factorization) now throw an `ArgumentError` when the
  solver has never been factorized, instead of silently returning garbage (`ldiv!` would
  gather `b[perms[i]] = b[0]` on the zero-initialized `perms`).
- The `DogLegSolver` degrades gracefully on a singular Jacobian: with the default
  `regularization_factor = 0`, a singular factorization used to make the Newton-leg
  `ldiv!` throw a `SingularException` and abort the whole solve *before* the
  steepest-descent leg was formed. The steepest-descent (Cauchy) direction is now
  computed first and reused as the Newton leg when the factorization is singular, so the
  dogleg step degenerates to the Cauchy step — the graceful degradation the method exists
  to provide. (A plain `Newton`/`QuasiNewton` solve still throws, having no fallback.)

### Internal

- Source-file reorganization (no API or behavioral change): the solver-method type
  definitions were moved out of the standalone `src/base/methods.jl` (file removed) to
  live alongside the solvers that consume them — the `NonlinearSolverMethod` supertype
  in `nonlinear_solver.jl`, `Newton`/`QuasiNewton` (and the
  `DEFAULT_ITERATIONS_QUASI_NEWTON_SOLVER` constant) in `newton_solver.jl`, `Picard` in
  `picard_solver.jl`, and `DogLeg` in `dogleg_solver.jl`. The exported names and their
  behavior are unchanged.
- The `src/linesearch/backtracking/` subdirectory was flattened into `src/linesearch/`
  (the backtracking condition files now live alongside the other line searches). No API
  or behavioral change.
- `StrongWolfe` now composes the shared `SufficientDecreaseCondition` and
  `CurvatureCondition(…, Val(:Strong))` (issue #166) instead of re-implementing the
  Wolfe inequalities inline; the evaluation count and behavior are unchanged.
