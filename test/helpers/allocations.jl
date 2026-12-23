# Allocation measurement helper shared across the test suite.
#
# `min_allocated` takes the minimum of `n` (default 5) warm `@allocated` readings behind a function
# barrier so that an occasional runtime or cross-thread spike does not fail an allocation assertion.

function min_allocated(n::Int, f::F, args...; kw...) where {F}
    n >= 1 || throw(ArgumentError("min_allocated requires n >= 1, got $n"))
    f(args...; kw...)
    bytes = typemax(Int)
    for _ in 1:n
        bytes = min(bytes, @allocated f(args...; kw...))
    end
    return bytes
end
min_allocated(f::F, args...; kw...) where {F} = min_allocated(5, f, args...; kw...)
