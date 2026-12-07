@doc raw"""
    partially_wrap_greens_reverse!(
        G::AbstractMatrix{H},
        B::AbstractPropagator,
        M::AbstractMatrix{H} = similar(G)
    ) where {H<:AbstractField}

If the propagator `B` is represented in the symmetric form
```math
B_l = \Gamma_l(\Delta\tau/2) \cdot \Lambda_l(\Delta\tau) \cdot \Gamma_l^\dagger(\Delta\tau/2)
```
with ``\tau = l \cdot \Delta\tau,`` where ``\Gamma(\Delta\tau/2) = e^{-\Delta\tau K_l/2}`` and ``\Lambda(\Delta\tau) = e^{-\Delta\tau V_l}``,
then apply the transformation
```math
\tilde{G}(\tau,\tau) = \Gamma^{-1}_l(\Delta\tau/2) \cdot G(\tau,\tau) \cdot \Gamma_l(\Delta\tau/2)
```
to the equal-time Green's function matrix `G` in-place.
"""
function partially_wrap_greens_reverse!(
    G::AbstractMatrix{H},
    B::AbstractPropagator,
    M::AbstractMatrix{H} = similar(G)
) where {H<:AbstractField}

    # only apply transformation if symmetric/hermitian definition for propagator is being used
    _partially_wrap_greens_reverse!(G, B, M) # G̃(τ,τ) = Γ⁻¹[l]⋅G(τ,τ)⋅Γ[l]

    return nothing
end

# perform the G̃(τ,τ) = Γ⁻¹[l]⋅G(τ,τ)⋅Γ[l] transformation in the case the Γ[l]=exp(-Δτ⋅K[l]/2) is the exactly exponentiated hopping matrix
function _partially_wrap_greens_reverse!(G::AbstractMatrix{H}, B::SymExactPropagator, M::AbstractMatrix{H}) where {H<:AbstractField}

    (; expmΔτKo2, exppΔτKo2) = B
    mul!(M, G, expmΔτKo2) # G(τ,τ)⋅Γ[l]
    mul!(G, exppΔτKo2, M) # G̃(τ,τ) = Γ⁻¹[l]⋅G(τ,τ)⋅Γ[l]

    return nothing
end

# perform the G̃(τ,τ) = Γ⁻¹[l]⋅G(τ,τ)⋅Γ[l] transformation in the case the Γ[l] is the checkerboard approximation of exp(-Δτ⋅K[l]/2)
function _partially_wrap_greens_reverse!(G::AbstractMatrix, B::SymChkbrdPropagator, ignore...)

    (; expmΔτKo2) = B
    rmul!(G, expmΔτKo2) # G(τ,τ)⋅Γ[l]
    ldiv!(expmΔτKo2, G) # G̃(τ,τ) = Γ⁻¹[l]⋅G(τ,τ)⋅Γ[l]

    return nothing
end

# perform the G̃(τ,τ) = Γ⁻¹[l]⋅G(τ,τ)⋅Γ[l] transformation in the case the Γ[l] is represented by both dense and checkerboard matrices
function _partially_wrap_greens_reverse!(G::AbstractMatrix{H}, B::SymMixedPropagator, M::AbstractMatrix{H}) where {H<:AbstractField}

    # B = exp(-Δτ⋅Kd/2)⋅exp(-Δτ⋅Kc/2)⋅exp(-Δτ⋅V)⋅exp(-Δτ⋅Kc/2)ᵀ⋅exp(-Δτ⋅Kd/2)
    # G̃(τ,τ) = exp(+Δτ⋅Kc/2)⋅exp(+Δτ⋅Kd/2)⋅G(τ,τ)⋅exp(-Δτ⋅Kd/2)⋅exp(-Δτ⋅Kc/2)
    (; expmΔτKo2d, exppΔτKo2d, expmΔτKo2c) = B
    mul!(M, G, expmΔτKo2d) # G(τ,τ)⋅exp(-Δτ⋅Kd/2)
    mul!(G, exppΔτKo2d, M) # exp(+Δτ⋅Kd/2)⋅[G(τ,τ)⋅exp(-Δτ⋅Kd/2)]
    rmul!(G, expmΔτKo2c) # [exp(+Δτ⋅Kd/2)⋅G(τ,τ)⋅exp(-Δτ⋅Kd/2)]⋅exp(-Δτ⋅Kc/2)
    ldiv!(expmΔτKo2c, G) # exp(+Δτ⋅Kc/2)⋅[exp(+Δτ⋅Kd/2)⋅G(τ,τ)⋅exp(-Δτ⋅Kd/2)⋅exp(-Δτ⋅Kc/2)]


    return nothing
end

# do nothing for asymmetric propagator
function _partially_wrap_greens_reverse!(G::AbstractMatrix, B::AsymPropagator, ignore...)

    return nothing
end


@doc raw"""
    partially_wrap_greens_forward!(
        G::AbstractMatrix{H},
        B::AbstractPropagator,
        M::AbstractMatrix{H} = similar(G)
    ) where {H<:AbstractField}

If the propagator `B` is represented in the symmetric form
```math
B_l = \Gamma_l(\Delta\tau/2) \cdot \Lambda_l(\Delta\tau) \cdot \Gamma_l^\dagger(\Delta\tau/2)
```
with ``\tau = l \cdot \Delta\tau,`` where ``\Gamma(\Delta\tau/2) = e^{-\Delta\tau K_l/2}`` and ``\Lambda(\Delta\tau) = e^{-\Delta\tau V_l}``,
then apply the transformation
```math
G(\tau,\tau) = \Gamma_l(\Delta\tau/2) \cdot \tilde{G}(\tau,\tau) \cdot \Gamma_l^{-1}(\Delta\tau/2)
```
to the equal-time Green's function matrix `G` in-place.
"""
function partially_wrap_greens_forward!(
    G::AbstractMatrix{H},
    B::AbstractPropagator,
    M::AbstractMatrix{H} = similar(G)
) where {H<:AbstractField}

    # only apply transformation if symmetric/hermitian definition for propagator is being used
    _partially_wrap_greens_forward!(G, B, M) # G(τ,τ) = Γ[l]⋅G̃(τ,τ)⋅Γ⁻¹[l]

    return nothing
end

# perform the G(τ,τ) = Γ[l]⋅G̃(τ,τ)⋅Γ⁻¹[l] transformation in the case Γ[l]=exp(-Δτ⋅K[l]/2) is the exactly exponentiated hopping matrix
function _partially_wrap_greens_forward!(G::AbstractMatrix{H}, B::SymExactPropagator, M::AbstractMatrix{H}) where {H<:AbstractField}

    (; expmΔτKo2, exppΔτKo2) = B
    mul!(M, G, exppΔτKo2) # G̃(τ,τ)⋅Γ⁻¹[l]
    mul!(G, expmΔτKo2, M) # G(τ,τ) = Γ[l]⋅G̃(τ,τ)⋅Γ⁻¹[l]

    return nothing
end

# perform the G(τ,τ) = Γ[l]⋅G̃(τ,τ)⋅Γ⁻¹[l] transformation in the case the Γ[l] is the checkerboard approximation of exp(-Δτ⋅K[l]/2)
function _partially_wrap_greens_forward!(G::AbstractMatrix, B::SymChkbrdPropagator, ignore...)

    (; expmΔτKo2) = B
    rdiv!(G, expmΔτKo2) # G̃(τ,τ)⋅Γ⁻¹[l]
    lmul!(expmΔτKo2, G) # G(τ,τ) = Γ[l]⋅G̃(τ,τ)⋅Γ⁻¹[l]

    return nothing
end

# perform the G(τ,τ) = Γ[l]⋅G̃(τ,τ)⋅Γ⁻¹[l] transformation in the case Γ[l] is represented by dense and checkerboard matrices
function _partially_wrap_greens_forward!(G::AbstractMatrix{H}, B::SymMixedPropagator, M::AbstractMatrix{H}) where {H<:AbstractField}

    # B = exp(-Δτ⋅Kd/2)⋅exp(-Δτ⋅Kc/2)⋅exp(-Δτ⋅V)⋅exp(-Δτ⋅Kc/2)ᵀ⋅exp(-Δτ⋅Kd/2)
    # G(τ,τ) = exp(-Δτ⋅Kd/2)⋅exp(-Δτ⋅Kc/2)⋅G̃(τ,τ)⋅exp(+Δτ⋅Kc/2)⋅exp(+Δτ⋅Kd/2)
    (; expmΔτKo2d, exppΔτKo2d, expmΔτKo2c) = B
    lmul!(expmΔτKo2c, G) # exp(-Δτ⋅Kc/2)⋅G̃(τ,τ)
    rdiv!(G, expmΔτKo2c) # [exp(-Δτ⋅Kc/2)⋅G̃(τ,τ)]⋅exp(+Δτ⋅Kc/2)
    mul!(M, expmΔτKo2d, G) # exp(-Δτ⋅Kd/2)⋅[exp(-Δτ⋅Kc/2)⋅G̃(τ,τ)⋅exp(+Δτ⋅Kc/2)]
    mul!(G, M, exppΔτKo2d) # G(τ,τ) = [exp(-Δτ⋅Kd/2)⋅exp(-Δτ⋅Kc/2)⋅G̃(τ,τ)⋅exp(+Δτ⋅Kc/2)]⋅exp(+Δτ⋅Kd/2)

    return nothing
end

# do nothing for asymmetric propagator
function _partially_wrap_greens_forward!(G::AbstractMatrix, B::AsymPropagator, ignore...)

    return nothing
end

# The methods below propagate a partially wrapped equal-time Green's function matrix by one
# imaginary time slice. They are used by propagate_equaltime_greens! and stabilize_equaltime_greens!
# when called with `partially_wrapped = true`. Writing the propagator in the symmetric form
# B[l] = Γ[l]⋅Λ[l]⋅Γ[l]ᵀ, where Γ[l] = exp(-Δτ⋅K[l]/2) and Λ[l] = exp(-Δτ⋅V[l]),
# the partially wrapped Green's function is G̃(τ,τ) = Γ⁻¹[l]⋅G(τ,τ)⋅Γ[l].
# For the asymmetric form B[l] = Λ[l]⋅exp(-Δτ⋅K[l]), the factor Λ[l] that local updates act on is already
# the leftmost factor, so no partial wrapping is needed, G̃(τ,τ) = G(τ,τ), and these methods reduce to
# the usual propagation relations.
# Note that Γᵀ denotes the adjoint here, which is how the checkerboard factors are applied elsewhere.
# For the exact propagators K[l] is Hermitian, so Γᵀ[l] = Γ[l].

# Below τ = Δτ⋅l, where l is the time slice of the propagator B = B[l] passed in.

# Given G = G(τ-Δτ,τ-Δτ), compute G̃(τ,τ):
# G̃(τ,τ) = Γ⁻¹[l]⋅B[l]⋅G(τ-Δτ,τ-Δτ)⋅B⁻¹[l]⋅Γ[l] = Λ[l]⋅Γᵀ[l]⋅G(τ-Δτ,τ-Δτ)⋅Γᵀ⁻¹[l]⋅Λ⁻¹[l]
function _propagate_wrapped_forward!(G::AbstractMatrix{H}, B::SymExactPropagator, M::AbstractMatrix{H}) where {H<:AbstractField}

    (; expmΔτV, expmΔτKo2, exppΔτKo2) = B
    expmΔτVᵀ = transpose(expmΔτV)
    mul!(M, expmΔτKo2, G) # Γ[l]⋅G(τ-Δτ,τ-Δτ)
    mul!(G, M, exppΔτKo2) # Γ[l]⋅G(τ-Δτ,τ-Δτ)⋅Γ⁻¹[l]
    @. G = expmΔτV * G / expmΔτVᵀ # G̃(τ,τ) = Λ[l]⋅Γ[l]⋅G(τ-Δτ,τ-Δτ)⋅Γ⁻¹[l]⋅Λ⁻¹[l]

    return nothing
end

function _propagate_wrapped_forward!(G::AbstractMatrix{H}, B::SymChkbrdPropagator, ignore...) where {H<:AbstractField}

    (; expmΔτV, expmΔτKo2) = B
    expmΔτVᵀ = transpose(expmΔτV)
    expmΔτKo2ᵀ = adjoint(expmΔτKo2)
    lmul!(expmΔτKo2ᵀ, G) # Γᵀ[l]⋅G(τ-Δτ,τ-Δτ)
    rdiv!(G, expmΔτKo2ᵀ) # Γᵀ[l]⋅G(τ-Δτ,τ-Δτ)⋅Γᵀ⁻¹[l]
    @. G = expmΔτV * G / expmΔτVᵀ # G̃(τ,τ) = Λ[l]⋅Γᵀ[l]⋅G(τ-Δτ,τ-Δτ)⋅Γᵀ⁻¹[l]⋅Λ⁻¹[l]

    return nothing
end

function _propagate_wrapped_forward!(G::AbstractMatrix{H}, B::SymMixedPropagator, M::AbstractMatrix{H}) where {H<:AbstractField}

    # Γ[l] = exp(-Δτ⋅Kd/2)⋅exp(-Δτ⋅Kc/2), so Γᵀ[l] = exp(-Δτ⋅Kc/2)ᵀ⋅exp(-Δτ⋅Kd/2)
    (; expmΔτV, expmΔτKo2c, expmΔτKo2d, exppΔτKo2d) = B
    expmΔτVᵀ = transpose(expmΔτV)
    expmΔτKo2cᵀ = adjoint(expmΔτKo2c)
    mul!(M, expmΔτKo2d, G) # exp(-Δτ⋅Kd/2)⋅G(τ-Δτ,τ-Δτ)
    mul!(G, M, exppΔτKo2d) # exp(-Δτ⋅Kd/2)⋅G(τ-Δτ,τ-Δτ)⋅exp(+Δτ⋅Kd/2)
    lmul!(expmΔτKo2cᵀ, G) # Γᵀ[l]⋅G(τ-Δτ,τ-Δτ)⋅exp(+Δτ⋅Kd/2)
    rdiv!(G, expmΔτKo2cᵀ) # Γᵀ[l]⋅G(τ-Δτ,τ-Δτ)⋅Γᵀ⁻¹[l]
    @. G = expmΔτV * G / expmΔτVᵀ # G̃(τ,τ) = Λ[l]⋅Γᵀ[l]⋅G(τ-Δτ,τ-Δτ)⋅Γᵀ⁻¹[l]⋅Λ⁻¹[l]

    return nothing
end

# For asymmetric propagators B[l] = Λ[l]⋅exp(-Δτ⋅K[l]) no partial wrapping is needed, so G̃(τ,τ) = G(τ,τ)
function _propagate_wrapped_forward!(G::AbstractMatrix{H}, B::AsymPropagator, M::AbstractMatrix{H}) where {H<:AbstractField}

    lmul!(B, G, M = M) # B[l]⋅G(τ-Δτ,τ-Δτ)
    rdiv!(G, B, M = M) # G̃(τ,τ) = G(τ,τ) = B[l]⋅G(τ-Δτ,τ-Δτ)⋅B⁻¹[l]

    return nothing
end

# Given G = G̃(τ,τ), compute G(τ-Δτ,τ-Δτ):
# G(τ-Δτ,τ-Δτ) = B⁻¹[l]⋅Γ[l]⋅G̃(τ,τ)⋅Γ⁻¹[l]⋅B[l] = Γᵀ⁻¹[l]⋅Λ⁻¹[l]⋅G̃(τ,τ)⋅Λ[l]⋅Γᵀ[l]
function _propagate_wrapped_reverse!(G::AbstractMatrix{H}, B::SymExactPropagator, M::AbstractMatrix{H}) where {H<:AbstractField}

    (; expmΔτV, expmΔτKo2, exppΔτKo2) = B
    expmΔτVᵀ = transpose(expmΔτV)
    @. G = G * expmΔτVᵀ / expmΔτV # Λ⁻¹[l]⋅G̃(τ,τ)⋅Λ[l]
    mul!(M, exppΔτKo2, G) # Γ⁻¹[l]⋅Λ⁻¹[l]⋅G̃(τ,τ)⋅Λ[l]
    mul!(G, M, expmΔτKo2) # G(τ-Δτ,τ-Δτ) = Γ⁻¹[l]⋅Λ⁻¹[l]⋅G̃(τ,τ)⋅Λ[l]⋅Γ[l]

    return nothing
end

function _propagate_wrapped_reverse!(G::AbstractMatrix{H}, B::SymChkbrdPropagator, ignore...) where {H<:AbstractField}

    (; expmΔτV, expmΔτKo2) = B
    expmΔτVᵀ = transpose(expmΔτV)
    expmΔτKo2ᵀ = adjoint(expmΔτKo2)
    @. G = G * expmΔτVᵀ / expmΔτV # Λ⁻¹[l]⋅G̃(τ,τ)⋅Λ[l]
    ldiv!(expmΔτKo2ᵀ, G) # Γᵀ⁻¹[l]⋅Λ⁻¹[l]⋅G̃(τ,τ)⋅Λ[l]
    rmul!(G, expmΔτKo2ᵀ) # G(τ-Δτ,τ-Δτ) = Γᵀ⁻¹[l]⋅Λ⁻¹[l]⋅G̃(τ,τ)⋅Λ[l]⋅Γᵀ[l]

    return nothing
end

function _propagate_wrapped_reverse!(G::AbstractMatrix{H}, B::SymMixedPropagator, M::AbstractMatrix{H}) where {H<:AbstractField}

    # Γ[l] = exp(-Δτ⋅Kd/2)⋅exp(-Δτ⋅Kc/2), so Γᵀ⁻¹[l] = exp(+Δτ⋅Kd/2)⋅exp(-Δτ⋅Kc/2)ᵀ⁻¹
    (; expmΔτV, expmΔτKo2c, expmΔτKo2d, exppΔτKo2d) = B
    expmΔτVᵀ = transpose(expmΔτV)
    expmΔτKo2cᵀ = adjoint(expmΔτKo2c)
    @. G = G * expmΔτVᵀ / expmΔτV # Λ⁻¹[l]⋅G̃(τ,τ)⋅Λ[l]
    ldiv!(expmΔτKo2cᵀ, G) # exp(-Δτ⋅Kc/2)ᵀ⁻¹⋅Λ⁻¹[l]⋅G̃(τ,τ)⋅Λ[l]
    rmul!(G, expmΔτKo2cᵀ) # exp(-Δτ⋅Kc/2)ᵀ⁻¹⋅Λ⁻¹[l]⋅G̃(τ,τ)⋅Λ[l]⋅exp(-Δτ⋅Kc/2)ᵀ
    mul!(M, exppΔτKo2d, G) # Γᵀ⁻¹[l]⋅Λ⁻¹[l]⋅G̃(τ,τ)⋅Λ[l]⋅exp(-Δτ⋅Kc/2)ᵀ
    mul!(G, M, expmΔτKo2d) # G(τ-Δτ,τ-Δτ) = Γᵀ⁻¹[l]⋅Λ⁻¹[l]⋅G̃(τ,τ)⋅Λ[l]⋅Γᵀ[l]

    return nothing
end

# For asymmetric propagators B[l] = Λ[l]⋅exp(-Δτ⋅K[l]) no partial wrapping is needed, so G̃(τ,τ) = G(τ,τ)
function _propagate_wrapped_reverse!(G::AbstractMatrix{H}, B::AsymPropagator, M::AbstractMatrix{H}) where {H<:AbstractField}

    ldiv!(B, G, M = M) # B⁻¹[l]⋅G̃(τ,τ)
    rmul!(G, B, M = M) # G(τ-Δτ,τ-Δτ) = B⁻¹[l]⋅G̃(τ,τ)⋅B[l]

    return nothing
end
