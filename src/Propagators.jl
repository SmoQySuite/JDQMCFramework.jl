@doc raw"""
    abstract type AbstractPropagator{T<:AbstractField, E<:AbstractField} end

Abstract type to represent imaginary-time propagator matrix ``B_l``. All specific propagator
types inherit from this abstract type. In the above `T` is the data type of the matrix elements
of the exponentiated kinetic energy matrix ``e^{-\Delta\tau K_l}`` appearing in ``B_l``, and `E` is the data type of the
matrix elements appearing in the diagonal exponentiated potential energy matrix ``e^{-\Delta\tau V_l}``.
"""
abstract type AbstractPropagator{T<:AbstractField, E<:AbstractField} end


@doc raw"""
    abstract type AbstractExactPropagator{T<:AbstractField, E<:AbstractField} <: AbstractPropagator{T,E} end

Abstract type to represent imaginary time propagator matrices ``B`` defined with an exactly
exponentiated hopping matrix ``K``.
"""
abstract type AbstractExactPropagator{T<:AbstractField, E<:AbstractField} <: AbstractPropagator{T,E} end


@doc raw"""
    abstract type AbstractChkbrdPropagator{T<:AbstractField, E<:AbstractField} <: AbstractPropagator{T,E} end

Abstract type to represent imaginary time propagator matrices ``B`` defined with the exponentiated
hopping matrix ``K`` represented by the checkerboard approximation.
"""
abstract type AbstractChkbrdPropagator{T<:AbstractField, E<:AbstractField} <: AbstractPropagator{T,E} end


@doc raw"""
Abstract type to represent imaginary time propagator matrices ``B`` defined such that the exponentiated
hopping matrix ``K`` is represented by the product of a checkerboard approximation matrix and
a dense matrix.
"""
abstract type AbstractMixedPropagator{T<:AbstractField, E<:AbstractField} <: AbstractPropagator{T,E} end


@doc raw"""
    SymExactPropagator{T<:AbstractField, E<:AbstractField} <: AbstractExactPropagator{T,E}

Represents imaginary time propagator matrix using the symmetric form
```math
B_l = e^{-\Delta\tau K_l/2} e^{-\Delta\tau V_l} e^{-\Delta\tau K_l/2},
```
where ``K_l`` is the strictly off-diagonal hopping matrix and ``V_l``
is the diagonal total on-site energy matrix.

# Fields

- `expmΔτV::Vector{E}`: A vector representing the diagonal exponentiated on-site energy matrix ``e^{-\Delta\tau V_l}.``
- `expmΔτKo2::Matrix{T}`: The exponentiated hopping matrix ``e^{-\Delta\tau K_l/2}.``
- `exppΔτKo2::Matrix{T}`: Inverse of the exponentiated hopping matrix ``e^{+\Delta\tau K_l/2}.``
"""
struct SymExactPropagator{T<:AbstractField, E<:AbstractField} <: AbstractExactPropagator{T,E}
    
    "A vector representing the diagonal exponentiated on-site energy matrix `exp(-Δτ⋅Vₗ)`."
    expmΔτV::Vector{E}

    "The exponentiated hopping matrix `exp(-Δτ⋅Kₗ/2)`."
    expmΔτKo2::Matrix{T}

    "Inverse of the exponentiated hopping matrix `exp(+Δτ⋅Kₗ/2)`."
    exppΔτKo2::Matrix{T}
end


@doc raw"""
    AsymExactPropagator{T<:AbstractField, E<:AbstractField} <: AbstractExactPropagator{T,E}

Represents imaginary time propagator matrix using the asymmetric form
```math
B_l = e^{-\Delta\tau V_l} e^{-\Delta\tau K_l},
```
where ``K_l`` is the strictly off-diagonal hopping matrix and ``V_l``
is the diagonal total on-site energy matrix.

# Fields

- `expmΔτV::Vector{E}`: A vector representing the diagonal exponentiated on-site energy matrix ``e^{-\Delta\tau V_l}.``
- `expmΔτK::Matrix{T}`: The exponentiated hopping matrix ``e^{-\Delta\tau K_l}.``
- `exppΔτK::Matrix{T}`: Inverse of the exponentiated hopping matrix ``e^{+\Delta\tau K_l}.``
"""
struct AsymExactPropagator{T<:AbstractField, E<:AbstractField} <: AbstractExactPropagator{T,E}
    
    "A vector representing the diagonal exponentiated on-site energy matrix `exp(-Δτ⋅Vₗ)`."
    expmΔτV::Vector{E}

    "The exponentiated hopping matrix `exp(-Δτ⋅Kₗ)`."
    expmΔτK::Matrix{T}

    "Inverse of the exponentiated hopping matrix `exp(+Δτ⋅Kₗ)`."
    exppΔτK::Matrix{T}
end


@doc raw"""
    SymChkbrdPropagator{T<:AbstractField, E<:AbstractField} <: AbstractChkbrdPropagator{T,E}

Represents imaginary time propagator matrix using the symmetric form
```math
B_l = e^{-\Delta\tau K_l/2} e^{-\Delta\tau V_l} [e^{-\Delta\tau K_l/2}]^\dagger,
```
where ``K_l`` is the strictly off-diagonal hopping matrix and ``V_l``
is the diagonal total on-site energy matrix. The exponentiated hopping
matrix ``e^{-\Delta\tau K/2}`` is represented by the checkerboard approximation.

# Fields

- `expmΔτV::Vector{E}`: A vector representing the diagonal exponentiated on-site energy matrix ``e^{-\Delta\tau V_l}.``
- `expmΔτKo2::CheckerboardMatrix{T}`: The exponentiated hopping matrix ``e^{-\Delta\tau K_l/2}`` represented by the checkerboard approximation.
"""
struct SymChkbrdPropagator{T<:AbstractField, E<:AbstractField} <: AbstractChkbrdPropagator{T,E}
    
    "A vector representing the diagonal exponentiated on-site energy matrix `exp(-Δτ⋅Vₗ)`."
    expmΔτV::Vector{E}

    "The exponentiated hopping matrix `exp(-Δτ⋅Kₗ/2)` represented by the checkerboard approximation."
    expmΔτKo2::CheckerboardMatrix{T}
end


@doc raw"""
    AsymChkbrdPropagator{T<:AbstractField, E<:AbstractField} <: AbstractChkbrdPropagator{T,E}

Represents imaginary time propagator matrix using the asymmetric form
```math
B_l = e^{-\Delta\tau V_l} e^{-\Delta\tau K_l},
```
where ``K_l`` is the strictly off-diagonal hopping matrix and ``V_l``
is the diagonal total on-site energy matrix. The exponentiated hopping
matrix ``e^{-\Delta\tau K}`` is represented by the checkerboard approximation.

# Fields

- `expmΔτV::Vector{E}`: The vector representing the diagonal exponentiated on-site energy matrix ``e^{-\Delta\tau V_l}.``
- `expmΔτK::CheckerboardMatrix{T}`: The exponentiated hopping matrix ``e^{-\Delta\tau K_l}`` represented by the checkerboard approximation.
"""
struct AsymChkbrdPropagator{T<:AbstractField, E<:AbstractField} <: AbstractChkbrdPropagator{T,E}
    
    "The vector representing the diagonal exponentiated on-site energy matrix `exp(-Δτ⋅Vₗ)`."
    expmΔτV::Vector{E}

    "The exponentiated hopping matrix `exp(-Δτ⋅Kₗ/2)` represented by the checkerboard approximation."
    expmΔτK::CheckerboardMatrix{T}
end


@doc raw"""
    SymMixedPropagator{T<:AbstractField, E<:AbstractField} <: AbstractMixedPropagator{T,E}

Represents imaginary time propagator matrix using the symmetric form
```math
B_l = e^{-\Delta\tau K_{d,l}/2} e^{-\Delta\tau K_{c,l}/2} e^{-\Delta\tau V_l} [e^{-\Delta\tau K_{c,l}/2}]^\dagger e^{-\Delta\tau K_{d,l}/2},
```
where ``K_{c,l}`` is the part of the hopping matrix represented by the checkerboard approximation and
``K_{d,l}`` is the part of the hopping matrix represented by a dense matrix, such that ``K = K_d + K_c``.
``V_l`` is the diagonal total on-site energy matrix.

# Fields

- `expmΔτV::Vector{E}`: The vector representing the diagonal exponentiated on-site energy matrix ``e^{-\Delta\tau V_l}.``
- `expmΔτKo2c::CheckerboardMatrix{T}`: The part of the exponentiated hopping matrix ``e^{-\Delta\tau K_{c,l}/2}`` represented by the checkerboard approximation.
- `expmΔτKo2d::Matrix{T}`: The part of the exponentiated hopping matrix ``e^{-\Delta\tau K_{d,l}/2}`` represented by a dense matrix.
- `exppΔτKo2d::Matrix{T}`: The part of the exponentiated hopping matrix ``e^{+\Delta\tau K_{d,l}/2}`` represented by a dense matrix.
"""
struct SymMixedPropagator{T<:AbstractField, E<:AbstractField} <: AbstractMixedPropagator{T,E}

    "The vector representing the diagonal exponentiated on-site energy matrix `exp(-Δτ⋅Vₗ)`."
    expmΔτV::Vector{E}

    "The part of the exponentiated hopping matrix `exp(-Δτ⋅Kₗ/2)` represented by the checkerboard approximation."
    expmΔτKo2c::CheckerboardMatrix{T}

    "The part of the exponentiated hopping matrix `exp(-Δτ⋅Kₗ/2)` represented by a dense matrix."
    expmΔτKo2d::Matrix{T}

    "The part of the exponentiated hopping matrix `exp(+Δτ⋅Kₗ/2)` represented by a dense matrix."
    exppΔτKo2d::Matrix{T}
end


@doc raw"""
    AsymMixedPropagator{T<:AbstractField, E<:AbstractField} <: AbstractMixedPropagator{T,E}

Represents imaginary time propagator matrix using the asymmetric form
```math
B_l = e^{-\Delta\tau V_l} e^{-\Delta\tau K_{c,l}} e^{-\Delta\tau K_{d,l}},
```
where ``K_{c,l}`` is the part of the hopping matrix represented by the checkerboard approximation and
``K_{d,l}`` is the part of the hopping matrix represented by a dense matrix, such that ``K = K_d + K_c``.
``V_l`` is the diagonal total on-site energy matrix.

# Fields

- `expmΔτV::Vector{E}`: The vector representing the diagonal exponentiated on-site energy matrix ``e^{-\Delta\tau V_l}.``
- `expmΔτKc::CheckerboardMatrix{T}`: The part of the exponentiated hopping matrix ``e^{-\Delta\tau K_{c,l}}`` represented by the checkerboard approximation.
- `expmΔτKd::Matrix{T}`: The part of the exponentiated hopping matrix ``e^{-\Delta\tau K_{d,l}}`` represented by a dense matrix.
- `exppΔτKd::Matrix{T}`: The part of the exponentiated hopping matrix ``e^{+\Delta\tau K_{d,l}}`` represented by a dense matrix.
"""
struct AsymMixedPropagator{T<:AbstractField, E<:AbstractField} <: AbstractMixedPropagator{T,E}

    "The vector representing the diagonal exponentiated on-site energy matrix `exp(-Δτ⋅Vₗ)`."
    expmΔτV::Vector{E}

    "The part of the exponentiated hopping matrix `exp(-Δτ⋅Kₗ)` represented by the checkerboard approximation."
    expmΔτKc::CheckerboardMatrix{T}

    "The part of the exponentiated hopping matrix `exp(-Δτ⋅Kₗ)` represented by a dense matrix."
    expmΔτKd::Matrix{T}

    "The part of the exponentiated hopping matrix `exp(+Δτ⋅Kₗ)` represented by a dense matrix."
    exppΔτKd::Matrix{T}
end


@doc raw"""
    SymPropagator{T<:AbstractField,E<:AbstractField}

Union of propagator types formed using a symmetric Trotter decomposition.
"""
const SymPropagator{T<:AbstractField,E<:AbstractField} = Union{
    SymExactPropagator{T,E},
    SymChkbrdPropagator{T,E},
    SymMixedPropagator{T,E}
}


@doc raw"""
    AsymPropagator{T<:AbstractField,E<:AbstractField}

Union of propagator types formed using an asymmetric Trotter decomposition.
"""
const AsymPropagator{T<:AbstractField,E<:AbstractField} = Union{
    AsymExactPropagator{T,E},
    AsymChkbrdPropagator{T,E},
    AsymMixedPropagator{T,E}
}


@doc raw"""
    size(B::AbstractPropagator)

    size(B::AbstractPropagator, dim)

Return the size of a propagator.
"""
size(B::AbstractPropagator) = (length(B.expmΔτV), length(B.expmΔτV))
function size(B::AbstractPropagator, dim::Integer)
    dim < 1 && throw(BoundsError(size(B), dim))
    return dim <= 2 ? length(B.expmΔτV) : 1
end


@doc raw"""
    ishermitian(B::AbstractPropagator)

Return whether a propagator is Hermitian or not.
"""
ishermitian(B::AbstractPropagator) = false
ishermitian(B::SymPropagator{<:AbstractField, <:Real}) = true


@doc raw"""
    copyto!(B′::P, B::P) where {P<:AbstractPropagator}

Copy the propagator `B` to `B′`.
"""
function copyto!(B′::P, B::P) where {P<:AbstractPropagator}

    _copyto!(B′, B)
    return nothing
end     

function _copyto!(B′::SymExactPropagator{T,E}, B::SymExactPropagator{T,E}) where {T,E}

    copyto!(B′.expmΔτV, B.expmΔτV)
    copyto!(B′.expmΔτKo2, B.expmΔτKo2)
    copyto!(B′.exppΔτKo2, B.exppΔτKo2)

    return nothing
end

function _copyto!(B′::AsymExactPropagator{T,E}, B::AsymExactPropagator{T,E}) where {T,E}

    copyto!(B′.expmΔτV, B.expmΔτV)
    copyto!(B′.expmΔτK, B.expmΔτK)
    copyto!(B′.exppΔτK, B.exppΔτK)

    return nothing
end

function _copyto!(B′::SymChkbrdPropagator{T,E}, B::SymChkbrdPropagator{T,E}) where {T,E}

    copyto!(B′.expmΔτV, B.expmΔτV)
    copyto!(B′.expmΔτKo2, B.expmΔτKo2)

    return nothing
end

function _copyto!(B′::AsymChkbrdPropagator{T,E}, B::AsymChkbrdPropagator{T,E}) where {T,E}

    copyto!(B′.expmΔτV, B.expmΔτV)
    copyto!(B′.expmΔτK, B.expmΔτK)

    return nothing
end

function _copyto!(B′::SymMixedPropagator{T,E}, B::SymMixedPropagator{T,E}) where {T,E}

    copyto!(B′.expmΔτV, B.expmΔτV)
    copyto!(B′.expmΔτKo2c, B.expmΔτKo2c)
    copyto!(B′.expmΔτKo2d, B.expmΔτKo2d)
    copyto!(B′.exppΔτKo2d, B.exppΔτKo2d)

    return nothing
end

function _copyto!(B′::AsymMixedPropagator{T,E}, B::AsymMixedPropagator{T,E}) where {T,E}

    copyto!(B′.expmΔτV, B.expmΔτV)
    copyto!(B′.expmΔτKc, B.expmΔτKc)
    copyto!(B′.expmΔτKd, B.expmΔτKd)
    copyto!(B′.exppΔτKd, B.exppΔτKd)

    return nothing
end


@doc raw"""
    eltype(B::AbstractPropagator{T,E}) where {T,E}

Return the effective matrix element type of the propagator `B`.
"""
eltype(::AbstractPropagator{T,E}) where {T,E} = T <: AbstractFloat ? E : T


# Check that the element type of the output matrix `A` can hold the result of a product involving the factors `B` and `C`,
# i.e. that `A` is complex unless every factor is real. Comparisons are made against the global constant `ComplexFloat`
# rather than writing `Complex{<:AbstractFloat}` inline, as the latter constructs a `UnionAll` type at runtime,
# which allocates memory on each call.
const ComplexFloat = Complex{<:AbstractFloat}
_valid_output_eltype(A, B) = eltype(A) <: ComplexFloat || eltype(B) <: AbstractFloat
_valid_output_eltype(A, B, C) = eltype(A) <: ComplexFloat || (eltype(B) <: AbstractFloat && eltype(C) <: AbstractFloat)


@doc raw"""
    mul!(
        A::AbstractVecOrMat, B::AbstractPropagator, C::AbstractVecOrMat;
        M::AbstractVecOrMat = similar(A)
    )

Calculate the product ``A := B \cdot C``, where ``B`` is a propagator matrix represented
by an instance of a type inheriting from [`AbstractPropagator`](@ref).
The keyword argument `M` is used to avoid dynamic memory allocations.
"""
function mul!(
    A::AbstractVecOrMat, B::AbstractPropagator, C::AbstractVecOrMat;
    M::AbstractVecOrMat = similar(A)
)

    @assert _valid_output_eltype(A, B, C)
    _mul!(A, B, C, M = M)

    return nothing
end

@doc raw"""
    mul!(
        A::AbstractVecOrMat, C::AbstractVecOrMat, B::AbstractPropagator;
        M::AbstractVecOrMat = similar(A)
    )

Calculate the matrix product ``A := C \cdot B``, where ``B`` is a propagator matrix
represented by an instance of a type inheriting from [`AbstractPropagator`](@ref).
The keyword argument `M` is used to avoid dynamic memory allocations.
"""
function mul!(
    A::AbstractVecOrMat, C::AbstractVecOrMat, B::AbstractPropagator;
    M::AbstractVecOrMat = similar(A)
)

    @assert _valid_output_eltype(A, B, C)
    _mul!(A, C, B, M = M)

    return nothing
end

function _mul!(
    A::AbstractVecOrMat, B::SymExactPropagator, C::AbstractVecOrMat;
    M::AbstractVecOrMat = similar(A)
)

    expmΔτV = Diagonal(B.expmΔτV)
    mul!(M, B.expmΔτKo2, C) # exp(-Δτ⋅K/2)⋅C
    lmul!(expmΔτV, M) # exp(-Δτ⋅V)⋅exp(-Δτ⋅K/2)⋅C
    mul!(A, B.expmΔτKo2, M) # A = B⋅C = exp(-Δτ⋅K/2)⋅exp(-Δτ⋅V)⋅exp(-Δτ⋅K/2)⋅C

    return nothing
end

function _mul!(
    A::AbstractVecOrMat, B::AsymExactPropagator, C::AbstractVecOrMat;
    kwargs... # ignored
)

    expmΔτV = Diagonal(B.expmΔτV)
    mul!(A, B.expmΔτK, C) # exp(-Δτ⋅K)⋅C
    lmul!(expmΔτV, A) # A = B⋅C = exp(-Δτ⋅V)⋅[exp(-Δτ⋅K)⋅C]

    return nothing
end

function _mul!(
    A::AbstractVecOrMat, B::SymMixedPropagator, C::AbstractVecOrMat;
    M::AbstractVecOrMat = similar(A)
)

    expmΔτV = Diagonal(B.expmΔτV)
    expmΔτKo2cᵀ = adjoint(B.expmΔτKo2c)
    mul!(M, B.expmΔτKo2d, C) # exp(-Δτ⋅Kd/2)⋅C
    lmul!(expmΔτKo2cᵀ, M) # exp(-Δτ⋅Kc/2)ᵀ⋅[exp(-Δτ⋅Kd/2)⋅C]
    lmul!(expmΔτV, M) # exp(-Δτ⋅V)⋅[exp(-Δτ⋅Kc/2)ᵀ⋅exp(-Δτ⋅Kd/2)⋅C]
    lmul!(B.expmΔτKo2c, M) # exp(-Δτ⋅Kc/2)⋅exp(-Δτ⋅V)⋅exp(-Δτ⋅Kc/2)ᵀ⋅exp(-Δτ⋅Kd/2)⋅C
    mul!(A, B.expmΔτKo2d, M) # A = B⋅C = exp(-Δτ⋅Kd/2)⋅[exp(-Δτ⋅Kc/2)⋅exp(-Δτ⋅V)⋅exp(-Δτ⋅Kc/2)ᵀ⋅exp(-Δτ⋅Kd/2)⋅C]

    return nothing
end

function _mul!(
    A::AbstractVecOrMat, B::AsymMixedPropagator, C::AbstractVecOrMat;
    kwargs... # ignored
)

    expmΔτV = Diagonal(B.expmΔτV)
    mul!(A, B.expmΔτKd, C) # exp(-Δτ⋅Kd)⋅C
    lmul!(B.expmΔτKc, A) # exp(-Δτ⋅Kc)⋅[exp(-Δτ⋅Kd)⋅C]
    lmul!(expmΔτV, A) # A = B⋅C = exp(-Δτ⋅V)⋅[exp(-Δτ⋅Kc)⋅exp(-Δτ⋅Kd)⋅C]

    return nothing
end

function _mul!(
    A::AbstractVecOrMat, B::AbstractChkbrdPropagator, C::AbstractVecOrMat;
    kwargs... # ignored
)
    # call _lmul! directly, as the public lmul! would allocate its unused M workspace
    copyto!(A, C)
    _lmul!(B, A)

    return nothing
end

function _mul!(
    A::AbstractVecOrMat, C::AbstractVecOrMat, B::SymExactPropagator;
    M::AbstractVecOrMat = similar(A)
)

    expmΔτV = Diagonal(B.expmΔτV)
    mul!(M, C, B.expmΔτKo2) # C⋅exp(-Δτ⋅K/2)
    rmul!(M, expmΔτV) # C⋅exp(-Δτ⋅K/2)⋅exp(-Δτ⋅V)
    mul!(A, M, B.expmΔτKo2) # A := B⋅C = C⋅exp(-Δτ⋅K/2)⋅exp(-Δτ⋅V)⋅exp(-Δτ⋅K/2)

    return nothing
end

function _mul!(
    A::AbstractVecOrMat, C::AbstractVecOrMat, B::AsymExactPropagator;
    M::AbstractVecOrMat = similar(A)
)

    expmΔτV = Diagonal(B.expmΔτV)
    mul!(M, C, expmΔτV) # C⋅exp(-Δτ⋅V)
    mul!(A, M, B.expmΔτK) # A := C⋅B = [C⋅exp(-Δτ⋅V)]⋅exp(-Δτ⋅K)

    return nothing
end

function _mul!(
    A::AbstractVecOrMat, C::AbstractVecOrMat, B::SymMixedPropagator;
    M::AbstractVecOrMat = similar(A)
)

    expmΔτV = Diagonal(B.expmΔτV)
    expmΔτKo2cᵀ = adjoint(B.expmΔτKo2c)
    mul!(M, C, B.expmΔτKo2d) # C⋅exp(-Δτ⋅Kd/2)
    rmul!(M, B.expmΔτKo2c) # [C⋅exp(-Δτ⋅Kd/2)]⋅exp(-Δτ⋅Kc/2)
    rmul!(M, expmΔτV) # [C⋅exp(-Δτ⋅Kd/2)⋅exp(-Δτ⋅Kc/2)]⋅exp(-Δτ⋅V)
    rmul!(M, expmΔτKo2cᵀ) # [C⋅exp(-Δτ⋅Kd/2)⋅exp(-Δτ⋅Kc/2)⋅exp(-Δτ⋅V)]⋅exp(-Δτ⋅Kc/2)ᵀ
    mul!(A, M, B.expmΔτKo2d) # A = C⋅B = [C⋅exp(-Δτ⋅Kd/2)⋅exp(-Δτ⋅Kc/2)⋅exp(-Δτ⋅V)⋅exp(-Δτ⋅Kc/2)ᵀ]⋅exp(-Δτ⋅Kd/2)

    return nothing
end

function _mul!(
    A::AbstractVecOrMat, C::AbstractVecOrMat, B::AsymMixedPropagator;
    M::AbstractVecOrMat = similar(A)
)
    # A = C⋅B = C⋅exp(-Δτ⋅V)⋅exp(-Δτ⋅Kc)⋅exp(-Δτ⋅Kd)
    expmΔτV = Diagonal(B.expmΔτV)
    mul!(M, C, expmΔτV) # C⋅exp(-Δτ⋅V)
    rmul!(M, B.expmΔτKc) # [C⋅exp(-Δτ⋅V)]⋅exp(-Δτ⋅Kc)
    mul!(A, M, B.expmΔτKd) # A = C⋅B = [C⋅exp(-Δτ⋅V)⋅exp(-Δτ⋅Kc)]⋅exp(-Δτ⋅Kd)

    return nothing
end

function _mul!(
    A::AbstractVecOrMat, C::AbstractVecOrMat, B::AbstractChkbrdPropagator;
    kwargs... # ignore
)

    # call _rmul! directly, as the public rmul! would allocate its unused M workspace
    copyto!(A, C)
    _rmul!(A, B)

    return nothing
end


@doc raw"""
    lmul!(
        B::AbstractPropagator, A::AbstractVecOrMat;
        M::AbstractVecOrMat = similar(A)
    )

Calculate the matrix product ``A := B \cdot A``, where ``B`` is a propagator matrix
represented by an instance of a type inheriting from [`AbstractPropagator`](@ref).
The keyword argument `M` is used to avoid dynamic memory allocations.
"""
function lmul!(
    B::AbstractPropagator, A::AbstractVecOrMat;
    M::AbstractVecOrMat = similar(A)
)

    @assert _valid_output_eltype(A, B)
    _lmul!(B, A, M = M)

    return nothing
end

function _lmul!(
    B::SymExactPropagator, A::AbstractVecOrMat;
    M::AbstractVecOrMat = similar(A)
)

    expmΔτV = Diagonal(B.expmΔτV)
    mul!(M, B.expmΔτKo2, A) # exp(-Δτ⋅K/2)⋅A
    lmul!(expmΔτV, M) # exp(-Δτ⋅V)⋅exp(-Δτ⋅K/2)⋅A
    mul!(A, B.expmΔτKo2, M) # A := B⋅A = exp(-Δτ⋅K/2)⋅exp(-Δτ⋅V)⋅exp(-Δτ⋅K/2)⋅A
    
    return nothing
end

function _lmul!(
    B::AsymExactPropagator, A::AbstractVecOrMat;
    M::AbstractVecOrMat = similar(A)
)

    expmΔτV = Diagonal(B.expmΔτV)
    mul!(M, B.expmΔτK, A) # exp(-Δτ⋅K)⋅A
    mul!(A, expmΔτV, M) # A := B⋅A = exp(-Δτ⋅V)⋅[exp(-Δτ⋅K)⋅A]

    return nothing
end

function _lmul!(
    B::SymChkbrdPropagator, A::AbstractVecOrMat;
    kwargs... # ignore
)

    expmΔτKo2ᵀ = adjoint(B.expmΔτKo2)
    expmΔτV = Diagonal(B.expmΔτV)
    lmul!(expmΔτKo2ᵀ, A) # exp(-Δτ⋅K/2)ᵀ⋅A
    lmul!(expmΔτV, A) # exp(-Δτ⋅V)⋅exp(-Δτ⋅K/2)ᵀ⋅A
    lmul!(B.expmΔτKo2, A) # A := B⋅A = exp(-Δτ⋅K/2)⋅exp(-Δτ⋅V)⋅exp(-Δτ⋅K/2)ᵀ⋅A

    return nothing
end

function _lmul!(
    B::AsymChkbrdPropagator, A::AbstractVecOrMat;
    kwargs... # ignore
)

    expmΔτV = Diagonal(B.expmΔτV)
    lmul!(B.expmΔτK, A) # exp(-Δτ⋅K)⋅A
    lmul!(expmΔτV, A) # A := B⋅A = exp(-Δτ⋅V)⋅[exp(-Δτ⋅K)⋅A]

    return nothing
end

function _lmul!(
    B::SymMixedPropagator, A::AbstractVecOrMat;
    M::AbstractVecOrMat = similar(A)
)

    expmΔτV = Diagonal(B.expmΔτV)
    expmKo2cᵀ = adjoint(B.expmΔτKo2c)
    # A = B⋅A = [exp(-Δτ⋅Kd/2)·exp(-Δτ⋅Kc/2)⋅exp(-Δτ⋅V)⋅exp(-Δτ⋅Kc/2)ᵀ⋅exp(-Δτ⋅Kd/2)]⋅A
    mul!(M, B.expmΔτKo2d, A) # exp(-Δτ⋅Kd/2)⋅A
    lmul!(expmKo2cᵀ, M) # exp(-Δτ⋅Kc/2)ᵀ⋅[exp(-Δτ⋅Kd/2)⋅A]
    lmul!(expmΔτV, M) # exp(-Δτ⋅V)⋅[exp(-Δτ⋅Kc/2)ᵀ⋅exp(-Δτ⋅Kd/2)⋅A]
    lmul!(B.expmΔτKo2c, M) # exp(-Δτ⋅Kc/2)⋅[exp(-Δτ⋅V)⋅exp(-Δτ⋅Kc/2)ᵀ⋅exp(-Δτ⋅Kd/2)⋅A]
    mul!(A, B.expmΔτKo2d, M) # A = B⋅A = exp(-Δτ⋅Kd/2)·[exp(-Δτ⋅Kc/2)⋅exp(-Δτ⋅V)⋅exp(-Δτ⋅Kc/2)ᵀ⋅exp(-Δτ⋅Kd/2)⋅A]

    return nothing
end

function _lmul!(
    B::AsymMixedPropagator, A::AbstractVecOrMat;
    M::AbstractVecOrMat = similar(A)
)

    expmΔτV = Diagonal(B.expmΔτV)
    # A = B⋅A = [exp(-Δτ⋅V)⋅exp(-Δτ⋅Kc)⋅exp(-Δτ⋅Kd)]⋅A
    mul!(M, B.expmΔτKd, A) # exp(-Δτ⋅Kd)⋅A
    lmul!(B.expmΔτKc, M) # exp(-Δτ⋅Kc)⋅[exp(-Δτ⋅Kd)⋅A]
    mul!(A, expmΔτV, M) # B⋅A = exp(-Δτ⋅V)⋅[exp(-Δτ⋅Kc)⋅exp(-Δτ⋅Kd)⋅A]

    return nothing
end


@doc raw"""
    rmul!(
        A::AbstractVecOrMat, B::AbstractPropagator;
        M::AbstractVecOrMat = similar(A)
    )

Calculate the matrix product ``A := A \cdot B``, where ``B`` is a propagator matrix
represented by an instance of a type inheriting from [`AbstractPropagator`](@ref).
The keyword argument `M` is used to avoid dynamic memory allocations.
"""
function rmul!(
    A::AbstractVecOrMat, B::AbstractPropagator;
    M::AbstractVecOrMat = similar(A)
)

    @assert _valid_output_eltype(A, B)
    _rmul!(A, B, M = M)

    return nothing
end

function _rmul!(
    A::AbstractVecOrMat, B::SymExactPropagator;
    M::AbstractVecOrMat = similar(A)
)
    
    expmΔτV = Diagonal(B.expmΔτV)
    mul!(M, A, B.expmΔτKo2) # A⋅exp(-Δτ⋅K/2)
    rmul!(M, expmΔτV) # A⋅exp(-Δτ⋅K/2)⋅exp(-Δτ⋅V)
    mul!(A, M, B.expmΔτKo2) # A := A⋅B = A⋅exp(-Δτ⋅K/2)⋅exp(-Δτ⋅V)⋅exp(-Δτ⋅K/2)
    
    return nothing
end

function _rmul!(
    A::AbstractVecOrMat, B::AsymExactPropagator;
    M::AbstractVecOrMat = similar(A)
)

    expmΔτV = Diagonal(B.expmΔτV)
    mul!(M, A, expmΔτV) # A⋅exp(-Δτ⋅V)
    mul!(A, M, B.expmΔτK) # A := A⋅B = [A⋅exp(-Δτ⋅V)]⋅exp(-Δτ⋅K)

    return nothing
end

function _rmul!(
    A::AbstractVecOrMat, B::SymChkbrdPropagator;
    kwargs... # ignore
)

    expmΔτV = Diagonal(B.expmΔτV)
    expmΔτKo2ᵀ = adjoint(B.expmΔτKo2)
    rmul!(A, B.expmΔτKo2) # A⋅exp(-Δτ⋅K/2)
    rmul!(A, expmΔτV) # A⋅exp(-Δτ⋅K/2)⋅exp(-Δτ⋅V)
    rmul!(A, expmΔτKo2ᵀ) # A := A⋅B = A⋅exp(-Δτ⋅K/2)⋅exp(-Δτ⋅V)⋅exp(-Δτ⋅K/2)ᵀ

    return nothing
end

function _rmul!(
    A::AbstractVecOrMat, B::AsymChkbrdPropagator;
    kwargs... # ignore
)

    expmΔτV = Diagonal(B.expmΔτV)
    rmul!(A, expmΔτV) # A⋅exp(-Δτ⋅V)
    rmul!(A, B.expmΔτK) # A := A⋅B = [A⋅exp(-Δτ⋅V)]⋅exp(-Δτ⋅K)

    return nothing
end

function _rmul!(
    A::AbstractVecOrMat, B::SymMixedPropagator;
    M::AbstractVecOrMat = similar(A)
)
    # A := A⋅B = A⋅[exp(-Δτ⋅Kd/2)·exp(-Δτ⋅Kc/2)⋅exp(-Δτ⋅V)⋅exp(-Δτ⋅Kc/2)ᵀ⋅exp(-Δτ⋅Kd/2)]
    expmΔτV = Diagonal(B.expmΔτV)
    expmΔτKo2cᵀ = adjoint(B.expmΔτKo2c)
    mul!(M, A, B.expmΔτKo2d)
    rmul!(M, B.expmΔτKo2c)
    rmul!(M, expmΔτV)
    rmul!(M, expmΔτKo2cᵀ)
    mul!(A, M, B.expmΔτKo2d)

    return nothing
end

function _rmul!(
    A::AbstractVecOrMat, B::AsymMixedPropagator;
    M::AbstractVecOrMat = similar(A)
)

    # A = A⋅B = A⋅[exp(-Δτ⋅V)⋅exp(-Δτ⋅Kc)⋅exp(-Δτ⋅Kd)]
    expmΔτV = Diagonal(B.expmΔτV)
    mul!(M, A, expmΔτV)
    rmul!(M, B.expmΔτKc)
    mul!(A, M, B.expmΔτKd)

    return nothing
end


@doc raw"""
    ldiv!(
        A::AbstractVecOrMat, B::AbstractPropagator, C::AbstractVecOrMat;
        M::AbstractVecOrMat = similar(A)
    )

Calculate the matrix product ``A := B^{-1} \cdot C``, where ``B`` is a propagator matrix
represented by an instance of a type inheriting from [`AbstractPropagator`](@ref).
The keyword argument `M` is used to avoid dynamic memory allocations.
"""
function ldiv!(
    A::AbstractVecOrMat, B::AbstractPropagator, C::AbstractVecOrMat;
    M::AbstractVecOrMat = similar(A)
)

    @assert _valid_output_eltype(A, B)
    copyto!(A, C)
    ldiv!(B, A, M = M)

    return nothing
end

@doc raw"""
    ldiv!(
        B::AbstractPropagator, A::AbstractVecOrMat;
        M::AbstractVecOrMat = similar(A)
    )

Calculate the matrix product ``A := B^{-1} \cdot A``, where ``B`` is a propagator matrix
represented by an instance of a type inheriting from [`AbstractPropagator`](@ref).
The keyword argument `M` is used to avoid dynamic memory allocations.
"""
function ldiv!(
    B::AbstractPropagator, A::AbstractVecOrMat;
    M::AbstractVecOrMat = similar(A)
)

    @assert _valid_output_eltype(A, B)
    _ldiv!(B, A, M = M)

    return nothing
end

function _ldiv!(
    B::SymExactPropagator, A::AbstractVecOrMat;
    M::AbstractVecOrMat = similar(A)
)

    expmΔτV = Diagonal(B.expmΔτV)
    mul!(M, B.exppΔτKo2, A) # exp(+Δτ⋅K/2)⋅A
    ldiv!(expmΔτV, M) # exp(+Δτ⋅V)⋅exp(+Δτ⋅K/2)⋅A
    mul!(A, B.exppΔτKo2, M) # A := B⁻¹⋅A = exp(+Δτ⋅K/2)⋅exp(+Δτ⋅V)⋅exp(+Δτ⋅K/2)⋅A
    
    return nothing
end

function _ldiv!(
    B::AsymExactPropagator, A::AbstractVecOrMat;
    M::AbstractVecOrMat = similar(A)
)

    expmΔτV = Diagonal(B.expmΔτV)
    ldiv!(M, expmΔτV, A) # exp(+Δτ⋅V)⋅A
    mul!(A, B.exppΔτK, M) # A := B⁻¹⋅A = exp(+Δτ⋅K)⋅[exp(+Δτ⋅V)⋅A]
    
    return nothing
end

function _ldiv!(
    B::SymChkbrdPropagator, A::AbstractVecOrMat;
    kwargs...
)
    
    expmΔτKo2ᵀ = adjoint(B.expmΔτKo2)
    expmΔτV = Diagonal(B.expmΔτV)
    ldiv!(B.expmΔτKo2, A) # exp(+Δτ⋅K/2)⋅A
    ldiv!(expmΔτV, A) # exp(+Δτ⋅V)⋅exp(+Δτ⋅K/2)⋅A
    ldiv!(expmΔτKo2ᵀ, A) # A := B⁻¹⋅A = [exp(+Δτ⋅K/2)]ᵀ⋅exp(+Δτ⋅V)⋅exp(+Δτ⋅K/2)⋅A
    
    return nothing
end

function _ldiv!(
    B::AsymChkbrdPropagator, A::AbstractVecOrMat;
    kwargs...
)

    expmΔτV = Diagonal(B.expmΔτV)
    ldiv!(expmΔτV, A) # exp(+Δτ⋅V)⋅A
    ldiv!(B.expmΔτK, A) # A := B⁻¹⋅A = exp(+Δτ⋅K)⋅[exp(+Δτ⋅V)⋅A]
    
    return nothing
end

function _ldiv!(
    B::SymMixedPropagator, A::AbstractVecOrMat;
    M::AbstractVecOrMat = similar(A)
)

    # A := B⁻¹⋅A = [exp(-Δτ⋅Kd/2)⋅exp(-Δτ⋅Kc/2)⋅exp(-Δτ⋅V)⋅exp(-Δτ⋅Kc/2)ᵀ⋅exp(-Δτ⋅Kd/2)]⁻¹⋅A
    #            = [exp(+Δτ⋅Kd/2)⋅exp(+Δτ⋅Kc/2)ᵀ⋅exp(+Δτ⋅V)⋅exp(+Δτ⋅Kc/2)⋅exp(+Δτ⋅Kd/2)]⋅A
    expmΔτV = Diagonal(B.expmΔτV)
    expmΔτKo2cᵀ = adjoint(B.expmΔτKo2c)
    mul!(M, B.exppΔτKo2d, A)
    ldiv!(B.expmΔτKo2c, M)
    ldiv!(expmΔτV, M)
    ldiv!(expmΔτKo2cᵀ, M)
    mul!(A, B.exppΔτKo2d, M)

    return nothing
end

function _ldiv!(
    B::AsymMixedPropagator, A::AbstractVecOrMat;
    M::AbstractVecOrMat = similar(A)
)

    # A := B⁻¹⋅A = [exp(-Δτ⋅V)⋅exp(-Δτ⋅Kc)⋅exp(-Δτ⋅Kd)]⁻¹⋅A
    #            = exp(+Δτ⋅Kd)⋅exp(+Δτ⋅Kc)⋅exp(+Δτ⋅V)⋅A
    expmΔτV = Diagonal(B.expmΔτV)
    ldiv!(M, expmΔτV, A) # exp(+Δτ⋅V)⋅A
    ldiv!(B.expmΔτKc, M) # exp(+Δτ⋅Kc)⋅exp(+Δτ⋅V)⋅A
    mul!(A, B.exppΔτKd, M) # exp(+Δτ⋅Kd)⋅exp(+Δτ⋅Kc)⋅exp(+Δτ⋅V)⋅A

    return nothing
end


@doc raw"""
    rdiv!(
        A::AbstractVecOrMat, C::AbstractVecOrMat, B::AbstractPropagator;
        M::AbstractVecOrMat = similar(A)
    )

Calculate the matrix product ``A := C \cdot B^{-1}``, where ``B`` is a propagator matrix
represented by an instance of a type inheriting from [`AbstractPropagator`](@ref).
The keyword argument `M` is used to avoid dynamic memory allocations.
"""
function rdiv!(
    A::AbstractVecOrMat, C::AbstractVecOrMat, B::AbstractPropagator;
    M::AbstractVecOrMat = similar(A)
)

    @assert _valid_output_eltype(A, B)
    copyto!(A, C)
    rdiv!(A, B, M = M)
end

@doc raw"""
    rdiv!(
        A::AbstractVecOrMat, B::AbstractPropagator;
        M::AbstractVecOrMat = similar(A)
    )

Calculate the matrix product ``A := A \cdot B^{-1}``, where ``B`` is a propagator matrix
represented by an instance of a type inheriting from [`AbstractPropagator`](@ref).
The keyword argument `M` is used to avoid dynamic memory allocations.
"""
function rdiv!(
    A::AbstractVecOrMat, B::AbstractPropagator;
    M::AbstractVecOrMat = similar(A)
)

    @assert _valid_output_eltype(A, B)
    _rdiv!(A, B, M = M)

    return nothing
end

function _rdiv!(
    A::AbstractVecOrMat, B::SymExactPropagator;
    M::AbstractVecOrMat = similar(A)
)

    expmΔτV = Diagonal(B.expmΔτV)
    mul!(M, A, B.exppΔτKo2) # A⋅exp(+Δτ⋅K/2)
    rdiv!(M, expmΔτV) # A⋅exp(+Δτ⋅K/2)⋅exp(+Δτ⋅V)
    mul!(A, M, B.exppΔτKo2) # A := A⋅B⁻¹ = A⋅exp(+Δτ⋅K/2)⋅exp(+Δτ⋅V)⋅exp(+Δτ⋅K/2)
    
    return nothing
end

function _rdiv!(
    A::AbstractVecOrMat, B::AsymExactPropagator;
    M::AbstractVecOrMat = similar(A)
)

    expmΔτVᵀ = transpose(B.expmΔτV)
    mul!(M, A, B.exppΔτK) # A⋅exp(+Δτ⋅K)
    @. A = M / expmΔτVᵀ # A := A⋅B⁻¹ = [A⋅exp(+Δτ⋅K)]⋅exp(+Δτ⋅V)

    return nothing
end

function _rdiv!(
    A::AbstractVecOrMat, B::SymChkbrdPropagator;
    kwargs...
)

    expmΔτKo2ᵀ = adjoint(B.expmΔτKo2)
    expmΔτV = Diagonal(B.expmΔτV)
    rdiv!(A, expmΔτKo2ᵀ) # A⋅[exp(+Δτ⋅K/2)]ᵀ
    rdiv!(A, expmΔτV) # A⋅[exp(+Δτ⋅K/2)]ᵀ⋅exp(+Δτ⋅V)
    rdiv!(A, B.expmΔτKo2) # A := A⋅B⁻¹ = A⋅[exp(+Δτ⋅K/2)]ᵀ⋅exp(+Δτ⋅V)⋅exp(+Δτ⋅K/2)
    
    return nothing
end

function _rdiv!(
    A::AbstractVecOrMat, B::AsymChkbrdPropagator;
    kwargs...
)

    expmΔτV = Diagonal(B.expmΔτV)
    rdiv!(A, B.expmΔτK) # A⋅exp(+ΔτK)
    rdiv!(A, expmΔτV) # A := A⋅B⁻¹ = [A⋅exp(+ΔτK)]⋅exp(+Δτ⋅V)

    return nothing
end

function _rdiv!(
    A::AbstractVecOrMat, B::SymMixedPropagator;
    M::AbstractVecOrMat = similar(A)
)

    # A := A⋅B⁻¹ = A⋅[exp(-Δτ⋅Kd/2)⋅exp(-Δτ⋅Kc/2)⋅exp(-Δτ⋅V)⋅exp(-Δτ⋅Kc/2)ᵀ⋅exp(-Δτ⋅Kd/2)]⁻¹
    #            = A⋅exp(+Δτ⋅Kd/2)⋅exp(+Δτ⋅Kc/2)ᵀ⋅exp(+Δτ⋅V)⋅exp(+Δτ⋅Kc/2)⋅exp(+Δτ⋅Kd/2)
    expmΔτV = Diagonal(B.expmΔτV)
    expmΔτKo2cᵀ = adjoint(B.expmΔτKo2c)
    mul!(M, A, B.exppΔτKo2d) # A⋅exp(+Δτ⋅Kd/2)
    rdiv!(M, expmΔτKo2cᵀ) # [A⋅exp(+Δτ⋅Kd/2)]⋅exp(+Δτ⋅Kc/2)ᵀ
    rdiv!(M, expmΔτV) # [A⋅exp(+Δτ⋅Kd/2)⋅exp(+Δτ⋅Kc/2)ᵀ]⋅exp(+Δτ⋅V)⋅
    rdiv!(M, B.expmΔτKo2c) # [A⋅exp(+Δτ⋅Kd/2)⋅exp(+Δτ⋅Kc/2)ᵀ⋅exp(+Δτ⋅V)]⋅exp(+Δτ⋅Kc/2)
    mul!(A, M, B.exppΔτKo2d) # [A⋅exp(+Δτ⋅Kd/2)⋅exp(+Δτ⋅Kc/2)ᵀ⋅exp(+Δτ⋅V)⋅exp(+Δτ⋅Kc/2)]⋅exp(+Δτ⋅Kd/2)

    return nothing
end

function _rdiv!(
    A::AbstractVecOrMat, B::AsymMixedPropagator;
    M::AbstractVecOrMat = similar(A)
)
    
    # A := A⋅B⁻¹ = A⋅[exp(-Δτ⋅V)⋅exp(-Δτ⋅Kc)⋅exp(-Δτ⋅Kd)]⁻¹
    #            = A⋅exp(+Δτ⋅Kd)⋅exp(+Δτ⋅Kc)⋅exp(+Δτ⋅V)
    expmΔτVᵀ = transpose(B.expmΔτV)
    mul!(M, A, B.exppΔτKd) # A⋅exp(+Δτ⋅Kd)
    rdiv!(M, B.expmΔτKc) # [A⋅exp(+Δτ⋅Kd)]⋅exp(+Δτ⋅Kc)
    @. A = M / expmΔτVᵀ # A := A⋅B⁻¹ = [A⋅exp(+Δτ⋅Kd)⋅exp(+Δτ⋅Kc)]⋅exp(+Δτ⋅V)

    return nothing
end