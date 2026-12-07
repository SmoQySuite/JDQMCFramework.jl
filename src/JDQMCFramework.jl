module JDQMCFramework

using LinearAlgebra
using FastLapackInterface
using Checkerboard
using StableLinearAlgebra

# importing functions to be overloaded
import Base: size, copyto!, iterate, eltype, length, resize!
import LinearAlgebra: mul!, lmul!, rmul!, ldiv!, rdiv!, ishermitian

@doc raw"""
    AbstractField{T<:AbstractFloat}

Real or complex floating-point number types with precision `T`, i.e. `Union{T, Complex{T}}`.
The bare `AbstractField` (without a parameter) covers every precision, for example `Float64`,
`ComplexF32`, and `BigFloat`, but excludes integer and rational types.
"""
const AbstractField{T<:AbstractFloat} = Union{T, Complex{T}}

# various utility functions
include("utility_functions.jl")
export eval_length_imaginary_axis # calculate length of imaginary time axis Lτ given β and Δτ
export exp! # exponentiate matrix while avoiding dynamic memory allocations
export build_hopping_matrix! # construct the hopping matrix given a neighbor table and vector of hopping amplitudes

# define types to represent propagator matrices, allowing for both symmetric and asymmetric propagators,
# and also the use of either the exact exponentiated hopping matrix or the checkerboard approximation
include("Propagators.jl")
export AbstractPropagator
export AbstractExactPropagator, AbstractChkbrdPropagator, AbstractMixedPropagator
export SymExactPropagator, AsymExactPropagator
export SymChkbrdPropagator, AsymChkbrdPropagator
export SymMixedPropagator, AsymMixedPropagator
export SymPropagator, AsymPropagator

# defines FermionGreensCalculator type to simplify the process of calculating
# single-particle fermion Green's function matrices
include("FermionGreensCalculator.jl")
export FermionGreensCalculator
export resize!

# implements core routines that are useful in writing a DQMC code
include("dqmc_routines.jl")
export propagate_equaltime_greens!, stabilize_equaltime_greens!, calculate_equaltime_greens!
export initialize_unequaltime_greens!, propagate_unequaltime_greens!, stabilize_unequaltime_greens!
export local_update_det_ratio, local_update_greens!

# Implement method for partially wrapping the Green's function matrix.
include("partially_wrap_greens.jl")
export partially_wrap_greens_forward!, partially_wrap_greens_reverse!

end