"""
    Jacobian

Abstract type. `struct`s that are derived from this need an associated functor that computes the Jacobian of a function (in-place).

# Implementation

When a custom `Jacobian` is implemented, a functor is needed:

```julia
function (j::Jacobian)(g::AbstractMatrix, x::AbstractVector) end
```

# Examples

Examples include:
- [`JacobianFunction`](@ref)
- [`JacobianAutodiff`](@ref)
- [`JacobianFiniteDifferences`](@ref)
"""
abstract type Jacobian{T} end

"""
    check_jacobian([io], J)

Check the condition number, determinant, max and min value of the Jacobian `J`.

Output is written to `io` (defaulting to `stdout`).

!!! info
    Here the Jacobian `J` is a matrix. It is not a [`Jacobian`](@ref) object.

```jldoctest; setup = :(using SimpleSolvers)
julia> J = [1. √2.; √2. 3.];

julia> SimpleSolvers.check_jacobian(J)
Condition Number of Jacobian: 13.9282
Determinant of Jacobian:      1.0
minimum(|Jacobian|):          1.0
maximum(|Jacobian|):          3.0
```
"""
function check_jacobian(io::IO, J::AbstractMatrix; digits = 5)
    println(io, "Condition Number of Jacobian: ", round(cond(J); digits = digits))
    println(io, "Determinant of Jacobian:      ", round(det(J); digits = digits))
    println(io, "minimum(|Jacobian|):          ", round(minimum(abs, J); digits = digits))
    println(io, "maximum(|Jacobian|):          ", round(maximum(abs, J); digits = digits))
    println(io)
end

check_jacobian(J::AbstractMatrix; kwargs...) = check_jacobian(stdout, J; kwargs...)

"""
    print_jacobian([io], J)

Display the Jacobian `J` as an aligned `text/plain` table.

Output is written to `io` (defaulting to `stdout`).

!!! info
    Here the Jacobian `J` is a matrix. It is not a [`Jacobian`](@ref) object.
"""
function print_jacobian(io::IO, J::AbstractMatrix)
    show(io, MIME("text/plain"), J)
    println(io)
end

print_jacobian(J::AbstractMatrix) = print_jacobian(stdout, J)

"""
    JacobianFunction <: Jacobian

A `struct` that realizes a [`Jacobian`](@ref) by explicitly supplying a function taken from the [`NonlinearProblem`](@ref).

# Functor

```jldoctest; setup = :(using SimpleSolvers; using SimpleSolvers: NullParameters)

f(y, x, params) = y .= [1. √2.; √2. 3.] * x
∇f(j, x, params) = j .= [1. √2.; √2. 3.]

jac = JacobianFunction(f, ∇f, Float64)
j = zeros(Float64, 2, 2)
x = ones(Float64, 2)

jac(j, x, NullParameters())

# output

2×2 Matrix{Float64}:
 1.0      1.41421
 1.41421  3.0
```
"""
struct JacobianFunction{T, FT <: Callable, JT <: Callable} <: Jacobian{T}
    F::FT
    J!::JT
end

function JacobianFunction(F::FT, J!::JT, T::DataType) where {FT <: Callable, JT <: Callable}
    JacobianFunction{T, FT, JT}(F, J!)
end

JacobianFunction{T}(F::Callable, J!::Callable) where {T} = JacobianFunction(F, J!, T)

function JacobianFunction(F::Callable, J::Callable, ::AbstractArray{T}) where {T}
    JacobianFunction(F, J, T)
end

function (jac::JacobianFunction)(j::AbstractMatrix, x::AbstractVector, params)
    jac.J!(j, x, params)
end

"""
    JacobianAutodiff <: Jacobian

A `struct` that realizes [`Jacobian`](@ref) by using `ForwardDiff`.

# Keys

The `struct` stores:
- `F`: a function that has to be differentiated.
- `Jconfig`: result of applying `ForwardDiff.JacobianConfig`.
- `ty`: vector that is used for evaluating `ForwardDiff.jacobian!`

# Constructors

```julia
JacobianAutodiff(F, x::AbstractVector)
JacobianAutodiff{T}(F, nx::Integer)
```

# Functor

The functor does:

```julia
function (jac::JacobianAutodiff)(J, x, params)
    ForwardDiff.jacobian!(fixedshape(J), (y, x) -> jac.F(y, x, params), jac.ty, x, jac.Jconfig)
    J
end
```

`fixedshape` wraps a dense `J` in a [`FixedShapeMatrix`](@ref), so that an evaluation allocates
nothing, and returns any other `J` as it is.
"""
struct JacobianAutodiff{
    T, FT <: Callable, JT <: ForwardDiff.JacobianConfig, YT <: AbstractVector{T}} <:
       Jacobian{T}
    F::FT
    Jconfig::JT
    ty::YT

    function JacobianAutodiff(F::CT, x::YT, y::YT) where {
            T, YT <: AbstractArray{T}, CT <: Callable}
        isempty(methods(F, Tuple{typeof(y), typeof(x), Any})) &&
            error("The function needs to have the following signature: F(y, x, params).")

        Jconfig = ForwardDiff.JacobianConfig(nothing, y, x)
        new{T, typeof(F), typeof(Jconfig), YT}(F, Jconfig, y)
    end
end

function JacobianAutodiff{T}(F::Callable, nx::Integer, ny::Integer) where {T}
    tx = zeros(T, nx)
    ty = zeros(T, ny)
    JacobianAutodiff(F, tx, ty)
end

JacobianAutodiff{T}(F, n::Integer) where {T} = JacobianAutodiff{T}(F, n, n)
function JacobianAutodiff(F::Callable, x::AbstractVector{T}) where {T}
    JacobianAutodiff{T}(F, length(x))
end

"""
    FixedShapeMatrix(J::Matrix)

Wrap the dense Jacobian `J` for `ForwardDiff.jacobian!`, which writes through the wrapper into
`J`.

In chunk mode, for more inputs than the chunk size, `ForwardDiff.jacobian!` reshapes the
Jacobian to its own size, and `reshape` of an `Array` allocates a new array object on every
call. The `reshape` of this wrapper to its own size returns the wrapper itself, so an
evaluation of [`JacobianAutodiff`](@ref) allocates nothing.
"""
struct FixedShapeMatrix{T} <: AbstractMatrix{T}
    parent::Matrix{T}
end

Base.size(A::FixedShapeMatrix) = size(A.parent)
Base.IndexStyle(::Type{<:FixedShapeMatrix}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(A::FixedShapeMatrix, i::Int) = A.parent[i]
Base.@propagate_inbounds function Base.setindex!(A::FixedShapeMatrix, v, i::Int)
    A.parent[i] = v
    A
end

function Base.reshape(A::FixedShapeMatrix, dims::Tuple{Int, Int})
    dims == size(A) ||
        throw(DimensionMismatch("a FixedShapeMatrix of size $(size(A)) cannot be reshaped to $(dims)"))
    A
end

fixedshape(J::Matrix) = FixedShapeMatrix(J)
fixedshape(J::AbstractMatrix) = J

function (jac::JacobianAutodiff{T})(J::AbstractMatrix{T}, x::AbstractVector{T}, params) where {T}
    F_closure(y, x) = jac.F(y, x, params)
    ForwardDiff.jacobian!(fixedshape(J), F_closure, jac.ty, x, jac.Jconfig)
    J
end

function Base.:(==)(j1::JacobianAutodiff{T1}, j2::JacobianAutodiff{T2}) where {T1, T2}
    (
        j1.F == j2.F &&
        j1.ty == j2.ty &&
        T1 == T2
    )
end

@doc raw"""
    JacobianFiniteDifferences <: Jacobian

A `struct` that realizes [`Jacobian`](@ref) by using finite differences.

# Keys

The `struct` stores:
- `F`: a function that has to be differentiated.
- `ϵ`: small constant on whose basis the finite differences are computed.
- `f1`: ``f`` evaluated at ``x - \epsilon_j e_j`` with ``\epsilon_j = \epsilon|x_j| + \epsilon`` for all ``j``.
- `f2`: ``f`` evaluated at ``x + \epsilon_j e_j`` with ``\epsilon_j = \epsilon|x_j| + \epsilon`` for all ``j``.
- `e`: auxiliary vector used for computing finite differences. It's of the form ``e_1 = \begin{bmatrix} 1 & 0 & \cdots & 0 \end{bmatrix}^T``.
- `tx`: auxiliary vector used for computing finite differences. It stores the offset in the `x` vector.

# Constructor(s)

```julia
JacobianFiniteDifferences{T}(F, nx::Integer, ny::Integer; ϵ)
```

By default for `ϵ` is [`default_ϵ`](@ref)`(T)`.

# Functor

The functor does:

```julia
for j in eachindex(x)
    ϵⱼ = jac.ϵ * abs(x[j]) + jac.ϵ
    fill!(jac.e, 0)
    jac.e[j] = 1
    jac.tx .= x .- ϵⱼ .* jac.e
    jac.F(jac.f1, jac.tx, params)
    jac.tx .= x .+ ϵⱼ .* jac.e
    jac.F(jac.f2, jac.tx, params)
    for i in eachindex(jac.f1)
        J[i,j] = (jac.f2[i] - jac.f1[i]) / (2ϵⱼ)
    end
end
```
"""
struct JacobianFiniteDifferences{T, FT <: Callable} <: Jacobian{T}
    F::FT
    ϵ::T
    f1::Vector{T}
    f2::Vector{T}
    e::Vector{T}
    tx::Vector{T}
end

function JacobianFiniteDifferences{T}(F::Callable, nx::Integer, ny::Integer; ϵ = default_ϵ(T)) where {T}
    f1 = zeros(T, ny)
    f2 = zeros(T, ny)
    e = zeros(T, nx)
    tx = zeros(T, nx)
    JacobianFiniteDifferences{T, typeof(F)}(F, ϵ, f1, f2, e, tx)
end

function JacobianFiniteDifferences{T}(F, n; kwargs...) where {T}
    JacobianFiniteDifferences{T}(F, n, n; kwargs...)
end
function JacobianFiniteDifferences(F::Callable, x::AbstractVector{T}) where {T}
    JacobianFiniteDifferences{T}(F, length(x))
end

function (jac::JacobianFiniteDifferences{T})(J::AbstractMatrix{T}, x::AbstractVector{T}, params) where {T}
    local ϵⱼ::T

    for j in eachindex(x)
        ϵⱼ = jac.ϵ * abs(x[j]) + jac.ϵ
        fill!(jac.e, 0)
        jac.e[j] = 1
        jac.tx .= x .- ϵⱼ .* jac.e
        jac.F(jac.f1, jac.tx, params)
        jac.tx .= x .+ ϵⱼ .* jac.e
        jac.F(jac.f2, jac.tx, params)
        for i in eachindex(jac.f1)
            J[i, j] = (jac.f2[i] - jac.f1[i]) / (2ϵⱼ)
        end
    end
    J
end

function Base.:(==)(j1::JacobianFiniteDifferences{T1}, j2::JacobianFiniteDifferences{T2}) where {
        T1, T2}
    (
        j1.F == j2.F &&
        j1.ϵ == j2.ϵ &&
        j1.f1 == j2.f1 &&
        j1.f2 == j2.f2 &&
        j1.e == j2.e &&
        j1.tx == j2.tx &&
        T1 == T2
    )
end

@doc raw"""
    Jacobian{T}(F, nx, ny; mode = :autodiff, kwargs...)

Construct a [`Jacobian`](@ref) of element type `T` for a function `F` mapping `nx`
inputs to `ny` outputs, selecting the backend via the `mode` keyword:

- `mode = :autodiff` (default) builds a [`JacobianAutodiff`](@ref) (ForwardDiff).
- `mode = :finitedifferences` builds a [`JacobianFiniteDifferences`](@ref); any
  remaining keyword arguments (e.g. `ϵ`) are forwarded to it.

The convenience forms `Jacobian{T}(F, n)`, `Jacobian(F, x)` and
`Jacobian(F, x, y)` forward here.
"""
function Jacobian{T}(F::Callable, nx::Integer, ny::Integer;
        mode::Symbol = :autodiff, kwargs...) where {T}
    if mode == :autodiff
        JacobianAutodiff{T}(F, nx, ny)
    elseif mode == :finitedifferences
        JacobianFiniteDifferences{T}(F, nx, ny; kwargs...)
    else
        error("Unknown Jacobian mode $(mode); use :autodiff or :finitedifferences.")
    end
end

Jacobian{T}(F::Callable, n::Integer; kwargs...) where {T} = Jacobian{T}(F, n, n; kwargs...)

function Jacobian(F::Callable, x::AbstractVector{T}; kwargs...) where {T}
    Jacobian{T}(F, length(x); kwargs...)
end
function Jacobian(F::Callable, x::AbstractVector{T}, y::AbstractVector{T}; kwargs...) where {T}
    Jacobian{T}(F, length(x), length(y); kwargs...)
end
