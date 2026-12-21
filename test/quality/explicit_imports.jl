using ExplicitImports
using NeuralNetworkParameters
using RecursiveFactorization
using SimpleSolvers
using Sparspak
using Test

# Each name in an ignore tuple carries its owner in a comment.
const NON_PUBLIC_IMPORTS = (
    :getcolptr,         # SparseArrays
)

const NON_PUBLIC_QUALIFIED = (
    :RefValue,          # Base
    :GradientConfig,    # ForwardDiff
    :HessianConfig,     # ForwardDiff
    :JacobianConfig,    # ForwardDiff
    :gradient!,         # ForwardDiff
    :hessian!,          # ForwardDiff
    :jacobian!,         # ForwardDiff
    :BlasFloat,         # LinearAlgebra
    :BlasInt,           # LinearAlgebra
    :geqp3!,            # LinearAlgebra.LAPACK
    :gesdd!,            # LinearAlgebra.LAPACK
    :getrf!,            # LinearAlgebra.LAPACK
    :getrs!,            # LinearAlgebra.LAPACK
    :ormqr!,            # LinearAlgebra.LAPACK
    :ormrz!,            # LinearAlgebra.LAPACK
    :trtrs!,            # LinearAlgebra.LAPACK
    :tzrzf!,            # LinearAlgebra.LAPACK
    :UMFPACK,           # SparseArrays
    :UmfpackWS         # SparseArrays.UMFPACK
)

const NNP_NON_PUBLIC_IMPORTS = (
    :_nan,              # SimpleSolvers
    :alloc_h           # SimpleSolvers
)

const RECURSIVE_NON_PUBLIC_IMPORTS = (
    :BlasInt,           # LinearAlgebra
    :LinearSolverCache, # SimpleSolvers
    :PivotedLUCache,    # SimpleSolvers
    :_getrf!,           # SimpleSolvers
    :_pivoted_lu_cache # SimpleSolvers
)

const RECURSIVE_NON_PUBLIC_QUALIFIED = (
    :lu!,               # RecursiveFactorization
)

const SPARSPAK_NON_PUBLIC_IMPORTS = (
    :LinearSolverCache,         # SimpleSolvers
    :SparseFactorizationCache,  # SimpleSolvers
    :_sparse_ldiv!,             # SimpleSolvers
    :cache,                     # SimpleSolvers
    :checkpattern,              # SimpleSolvers
    :checksparse,               # SimpleSolvers
    :sparspaklu,                # Sparspak.SparseCSCInterface
    :sparspaklu!               # Sparspak.SparseCSCInterface
)

const SPARSPAK_STALE_IMPORTS = (
    :SparseMatrixCSC,           # SparseArrays (issue #210)
)

# `test_explicit_imports(SimpleSolvers; ...)` also walks extensions already loaded in the worker
# process, so extension ignore tuples are merged here; each extension is checked with its own
# scoped ignore tuples below.
test_explicit_imports(
    SimpleSolvers;
    no_stale_explicit_imports = (; ignore = SPARSPAK_STALE_IMPORTS),
    # `src/SimpleSolvers.jl` loads `Distances`, `ForwardDiff`, `LinearAlgebra`, `Printf`,
    # `SparseArrays` and `StaticArrays` with a bare `using`.
    no_implicit_imports = false,
    all_explicit_imports_are_public = (;
        ignore = (NON_PUBLIC_IMPORTS..., NNP_NON_PUBLIC_IMPORTS...,
        RECURSIVE_NON_PUBLIC_IMPORTS..., SPARSPAK_NON_PUBLIC_IMPORTS...)),
    all_qualified_accesses_are_public = (;
        ignore = (NON_PUBLIC_QUALIFIED..., RECURSIVE_NON_PUBLIC_QUALIFIED...))
)
@test_broken check_no_stale_explicit_imports(SimpleSolvers) === nothing  # #210

const NNP_EXT = Base.get_extension(SimpleSolvers, :SimpleSolversNeuralNetworkParametersExt)
@test NNP_EXT isa Module
test_explicit_imports(
    NNP_EXT;
    all_explicit_imports_are_public = (; ignore = NNP_NON_PUBLIC_IMPORTS)
)

const RECURSIVE_EXT = Base.get_extension(
    SimpleSolvers, :SimpleSolversRecursiveFactorizationExt)
@test RECURSIVE_EXT isa Module
test_explicit_imports(
    RECURSIVE_EXT;
    all_explicit_imports_are_public = (; ignore = RECURSIVE_NON_PUBLIC_IMPORTS),
    all_qualified_accesses_are_public = (; ignore = RECURSIVE_NON_PUBLIC_QUALIFIED)
)

const SPARSPAK_EXT = Base.get_extension(SimpleSolvers, :SimpleSolversSparspakExt)
@test SPARSPAK_EXT isa Module
test_explicit_imports(
    SPARSPAK_EXT;
    no_stale_explicit_imports = (; ignore = SPARSPAK_STALE_IMPORTS),
    all_explicit_imports_are_public = (; ignore = SPARSPAK_NON_PUBLIC_IMPORTS)
)
