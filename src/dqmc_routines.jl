@doc raw"""
    calculate_equaltime_greens!(
        G::AbstractMatrix{T},
        fgc::FermionGreensCalculator{T,E}
    )::Tuple{E,T} where {T<:AbstractField, E<:AbstractFloat}

Calculate the equal-time Green's function ``G(0,0) = G(\beta,\beta) = [I + B(\beta,0)]^{-1}`` using a numerically stable procedure.
This method also returns ``\log(\vert \det G \vert)`` and ``\textrm{sign}(\det G).``
Note that this routine requires `fgc.l == 1` or `fgc.l == fgc.Lτ`.
"""
function calculate_equaltime_greens!(
    G::AbstractMatrix{T},
    fgc::FermionGreensCalculator{T,E}
)::Tuple{E,T} where {T<:AbstractField, E<:AbstractFloat}

    (; forward, l, Lτ, N_stab, ldr_ws) = fgc
    @assert l == 1 || l == Lτ

    # get B(β,0)
    if forward
        B_β0 = fgc.F[1]::LDR{T,E}
    else
        B_β0 = fgc.F[N_stab]::LDR{T,E}
    end

    # calculate G(0,0) = [I + B(β,0)]⁻¹
    logdetG, sgndetG = inv_IpA!(G, B_β0, ldr_ws)

    return logdetG, sgndetG
end

@doc raw"""
    calculate_equaltime_greens!(
        G::AbstractMatrix{H},
        fgc::FermionGreensCalculator{H,R},
        B::AbstractVector{P}
    )::Tuple{R,H} where {H<:AbstractField, R<:AbstractFloat, P<:AbstractPropagator}

Calculate the equal-time Green's function ``G(0,0) = G(\beta,\beta) = [I + B(\beta,0)]^{-1}`` using a numerically stable procedure.
Also re-calculate the ``\bar{B}_n`` matrices and the LDR matrix factorizations representing
either ``B(\tau,0)`` or ``B(\beta,\tau)`` stored in `fgc.F`. This routine is useful for implementing global updates where every
propagator matrix ``B_l`` has been modified, and the equal-time Green's function needs to be re-calculated from scratch.
This method also returns ``\log(\vert \det G \vert)`` and ``\textrm{sign}(\det G).``
Note that this routine requires `fgc.l == 1` or `fgc.l == fgc.Lτ`.
"""
function calculate_equaltime_greens!(
    G::AbstractMatrix{H},
    fgc::FermionGreensCalculator{H,R},
    B::AbstractVector{P}
)::Tuple{R,H} where {H<:AbstractField, R<:AbstractFloat, P<:AbstractPropagator}

    # iterate over imaginary time
    for l in fgc
        # re-calculate B_bar matrices and matrix factorizations B(τ,0) or B(β,τ) as needed
        update_factorizations!(fgc, B)
    end
    
    # calculate equal-time Green's function matrix G(0,0) = G(β,β)
    logdetG, sgndetG = calculate_equaltime_greens!(G, fgc)
    
    return logdetG, sgndetG
end


@doc raw"""
    propagate_equaltime_greens!(
        G::AbstractMatrix{T},
        fgc::FermionGreensCalculator{T,E},
        B::AbstractVector{P};
        # KEYWORD ARGUMENTS
        partially_wrapped::Bool = false
    ) where {T<:AbstractField, E<:AbstractFloat, P<:AbstractPropagator}

Propagate the equal-time Green's function matrix `G` from the previous imaginary time slice to the current
imaginary time slice `fgc.l`. If iterating over imaginary time in the forward direction (`fgc.forward = true`)
the relationship
```math
G(\tau+\Delta\tau,\tau+\Delta\tau) = B_{l+1} \cdot G(\tau,\tau) \cdot B_{l+1}^{-1}
```
is used, and if iterating over imaginary time in the reverse direction (`fgc.forward = false`)
the relationship
```math
G(\tau-\Delta\tau,\tau-\Delta\tau)= B_{l}^{-1} \cdot G(\tau,\tau) \cdot B_{l}
```
is used instead, where the ``B_l`` propagator is given by `B[l]`.

# Partially wrapped sweeps

Setting `partially_wrapped = true` is an optimization for sweeps through imaginary time that perform
local updates, and is used together with `partially_wrapped = true` in [`stabilize_equaltime_greens!`](@ref).
If the propagators are represented in the symmetric form
``B_l = \Gamma_l \Lambda_l \Gamma_l^\dagger,`` where ``\Gamma_l = e^{-\Delta\tau K_l/2}``
and ``\Lambda_l = e^{-\Delta\tau V_l},`` then during the sweep `G` holds the partially wrapped
Green's function matrix
```math
\tilde{G}(\tau,\tau) = \Gamma_l^{-1} \cdot G(\tau,\tau) \cdot \Gamma_l
```
for the current imaginary time slice `fgc.l`, which is the matrix local updates to ``\Lambda_l`` act on.
Neighboring factors of ``\Gamma`` then cancel, so the forward and reverse propagation relations become
```math
\begin{align*}
\tilde{G}(\tau+\Delta\tau,\tau+\Delta\tau) = & \Lambda_{l+1} \Gamma_{l+1}^\dagger \Gamma_l
    \cdot \tilde{G}(\tau,\tau) \cdot \Gamma_l^{-1} \Gamma_{l+1}^{-\dagger} \Lambda_{l+1}^{-1} \\
\tilde{G}(\tau-\Delta\tau,\tau-\Delta\tau) = & \Gamma_{l-1}^{-1} \Gamma_l^{-\dagger} \Lambda_l^{-1}
    \cdot \tilde{G}(\tau,\tau) \cdot \Lambda_l \Gamma_l^\dagger \Gamma_{l-1}
\end{align*}
```
This avoids calling [`partially_wrap_greens_reverse!`](@ref) and [`partially_wrap_greens_forward!`](@ref)
at every time slice, and halves the number of matrix multiplications by ``\Gamma`` factors.

The conversion to and from the partially wrapped representation happens automatically at the start and end of each sweep.
Before the first call to `propagate_equaltime_greens!` in a sweep, and after the last call to
[`stabilize_equaltime_greens!`](@ref) in a sweep, `G` is the regular equal-time Green's function matrix ``G(\tau,\tau)``,
exactly as when `partially_wrapped = false`.
Therefore `partially_wrapped` must take the same value in all calls to `propagate_equaltime_greens!`
and `stabilize_equaltime_greens!` within a single sweep, but it may change from one sweep to the next.
Within a sweep, code that needs ``G(\tau,\tau)`` at every time slice, such as making measurements, should use `partially_wrapped = false`.
For asymmetric propagators ``B_l = \Lambda_l e^{-\Delta\tau K_l}``, the factor ``\Lambda_l`` is already the leftmost factor, so no partial wrapping is needed, ``\tilde{G}(\tau,\tau) = G(\tau,\tau)``, and `partially_wrapped = true` gives the same results as `partially_wrapped = false`.
"""
function propagate_equaltime_greens!(
    G::AbstractMatrix{T},
    fgc::FermionGreensCalculator{T,E},
    B::AbstractVector{P};
    # KEYWORD ARGUMENTS
    partially_wrapped::Bool = false
) where {T<:AbstractField, E<:AbstractFloat, P<:AbstractPropagator}

    (; n_stab, l, Lτ, forward) = fgc
    ldr_ws = fgc.ldr_ws::LDRWorkspace{T,E}
    M = ldr_ws.M::Matrix{T}

    # get stabilization interval info
    n, l′ = stabilization_interval(fgc)

    # if iterating from l=1 => l=Lτ
    if forward
        B_l = B[l]::P
        if partially_wrapped
            # G̃(l-1,l-1) ==> G(l-1,l-1), unless at the start of the sweep where G = G(0,0) already
            if l > 1
                _partially_wrap_greens_forward!(G, B[l-1]::P, M) # G(l-1,l-1) = Γ[l-1]⋅G̃(l-1,l-1)⋅Γ⁻¹[l-1]
            end
            # G̃(l,l) = Γ⁻¹[l]⋅B[l]⋅G(l-1,l-1)⋅B⁻¹[l]⋅Γ[l]
            _propagate_wrapped_forward!(G, B_l, M) # G̃(l,l) = Γ⁻¹[l]⋅B[l]⋅G(l-1,l-1)⋅B⁻¹[l]⋅Γ[l]
        else
            # G(l,l) = B[l]⋅G(l-1,l-1)⋅B⁻¹[l]
            lmul!(B_l, G, M = M)
            rdiv!(G, B_l, M = M)
        end
    # if iterating from l=Lτ => l=1
    elseif l == Lτ
        # start of reverse sweep: G = G(β,β) already; if partially_wrapped, G̃(β,β) = Γ⁻¹[Lτ]⋅G(β,β)⋅Γ[Lτ]
        if partially_wrapped
            _partially_wrap_greens_reverse!(G, B[l]::P, M) # G̃(β,β) = Γ⁻¹[Lτ]⋅G(β,β)⋅Γ[Lτ]
        end
    # Note: if l′=n_stab, stabilize_equaltime_greens!() already computed G(l,l) (or G̃(l,l)) at l+1.
    elseif l′ != n_stab
        B_lp1 = B[l+1]::P
        if partially_wrapped
            # G(l,l) = B⁻¹[l+1]⋅Γ[l+1]⋅G̃(l+1,l+1)⋅Γ⁻¹[l+1]⋅B[l+1], then G̃(l,l) = Γ⁻¹[l]⋅G(l,l)⋅Γ[l]
            _propagate_wrapped_reverse!(G, B_lp1, M) # G(l,l) = B⁻¹[l+1]⋅Γ[l+1]⋅G̃(l+1,l+1)⋅Γ⁻¹[l+1]⋅B[l+1]
            _partially_wrap_greens_reverse!(G, B[l]::P, M) # G̃(l,l) = Γ⁻¹[l]⋅G(l,l)⋅Γ[l]
        else
            # G(l,l) = B⁻¹[l+1]⋅G(l+1,l+1)⋅B[l+1]
            ldiv!(B_lp1, G, M = M)
            rmul!(G, B_lp1, M = M)
        end
    end

    return nothing
end


@doc raw"""
    stabilize_equaltime_greens!(
        G::AbstractMatrix{T},
        logdetG::E, sgndetG::T,
        fgc::FermionGreensCalculator{T,E},
        B::AbstractVector{P};
        # KEYWORD ARGUMENTS
        update_B̄::Bool=true,
        partially_wrapped::Bool=false
    )::Tuple{E,T,E,E} where {T<:AbstractField, E<:AbstractFloat, P<:AbstractPropagator}

Stabilize the equal-time Green's function as iterating through imaginary time ``\tau = \Delta\tau \cdot l.``
For a given imaginary time slice `fgc.l`, this routine should be called *after* all changes to the ``B_l``
propagator have been made.
When iterating through imaginary time in the forward direction (`fgc.forward = true`), this function
re-computes
```math
G(\tau,\tau) = [I + B(\tau,0)B(\beta,\tau)]^{-1}
```
when at imaginary time slice `fgc.l` every `fgc.n_stab` imaginary time slices.
When iterating through imaginary time in the reverse direction (`fgc.forward = false`), this function
instead re-computes
```math
G(\tau-\Delta\tau,\tau-\Delta\tau) = [I + B(\tau-\Delta\tau,0)B(\beta,\tau-\Delta\tau)]^{-1}
```
for `fgc.l`.

This method returns four values.
The first two values returned are ``\log(\vert \det G(\tau,\tau) \vert)`` and ``\textrm{sign}(\det G(\tau,\tau))``.
The latter two are the maximum error in a Green's function corrected by numerical stabilization ``\vert \delta G \vert``,
and the error in the phase of the determinant corrected by numerical stabilization ``\delta\theta,``
relative to naive propagation of the Green's function matrix in imaginary time occurring instead.
If no stabilization was performed, then ``\vert \delta G \vert = 0`` and ``\delta \theta = 0.``

This method also computes the LDR matrix factorizations
representing ``B(\tau, 0)`` or ``B(\beta, \tau-\Delta\tau)`` when iterating through imaginary
time ``\tau = \Delta\tau \cdot l`` in the forward and reverse directions respectively.
If `update_B̄ = true`, then the ``\bar{B}_n`` matrices are re-calculated as needed, but if
`update_B̄ = false,` then they are left unchanged.

If `partially_wrapped = true`, then `G` holds the partially wrapped equal-time Green's function matrix
``\tilde{G}(\tau,\tau) = \Gamma_l^{-1} \cdot G(\tau,\tau) \cdot \Gamma_l`` during a sweep,
as described in [`propagate_equaltime_greens!`](@ref), which must also be called with `partially_wrapped = true`.
Re-computed Green's function matrices are converted to the partially wrapped representation,
except at the last time slice of a sweep, where `G` is left as the regular equal-time Green's function matrix.
In this case ``\vert \delta G \vert`` measures the error in ``\tilde{G}(\tau,\tau)``,
except at the last time slice of a sweep, where it measures the error in ``G(\tau,\tau)``.
"""
function stabilize_equaltime_greens!(
    G::AbstractMatrix{T},
    logdetG::E, sgndetG::T,
    fgc::FermionGreensCalculator{T,E},
    B::AbstractVector{P};
    # KEYWORD ARGUMENTS
    update_B̄::Bool=true,
    partially_wrapped::Bool=false
)::Tuple{E,T,E,E} where {T<:AbstractField, E<:AbstractFloat, P<:AbstractPropagator}

    (; l, Lτ, forward, n_stab, N_stab, G′) = fgc
    F = fgc.F::Vector{LDR{T,E}}
    ldr_ws = fgc.ldr_ws::LDRWorkspace{T,E}

    # get stabilization interval info
    n, l′ = stabilization_interval(fgc)

    # initialize error corrected by stabilization in Green's function
    # and error in phase of determinant
    δG = zero(E)
    δθ = zero(E)

    # boolean specifying whether or not stabilization was performed
    stabilized = false

    # record initial sign of determinant
    sgndetG′ = sgndetG

    # update B(τ,0) if iterating forward or B(β,τ-Δτ) if iterating backwards
    if update_B̄
        # also re-calculate B_bar matrices
        update_factorizations!(fgc, B)
    else
        # do not update B_bar matrices
        update_factorizations!(fgc)
    end

    # if iterating from l=1 => l=Lτ
    if forward
        # if at last time slice calculate G(β,β)
        if l == Lτ
            # record initial G′(β,β) = G(β,β) before stabilization
            copyto!(G′, G)
            # if partially_wrapped, G̃′(β,β) ==> G′(β,β) = Γ[Lτ]⋅G̃′(β,β)⋅Γ⁻¹[Lτ], as G(β,β) is not partially wrapped at the end of the sweep
            if partially_wrapped
                B_l = B[l]::P
                _partially_wrap_greens_forward!(G′, B_l, ldr_ws.M) # G′(β,β) = Γ[Lτ]⋅G̃′(β,β)⋅Γ⁻¹[Lτ]
            end
            # G(β,β) = [I + B(β,0)]⁻¹
            B_β0 = F[N_stab]::LDR{T,E}
            logdetG, sgndetG = inv_IpA!(G, B_β0, ldr_ws)
            # record that stabilization was performed
            stabilized = true
        # if at boundary of stabilization interval calculate G(τ,τ)
        elseif l′ == n_stab && N_stab > 1
            # record initial G′(τ,τ) = G(τ,τ) before stabilization
            copyto!(G′, G)
            # calculate G(τ,τ) = [I + B(τ,0)⋅B(β,τ)]⁻¹
            B_βτ = F[n+1]::LDR{T,E}
            B_τ0 = F[n]::LDR{T,E}
            logdetG, sgndetG = inv_IpUV!(G, B_τ0, B_βτ, ldr_ws)
            # if partially_wrapped, G̃(τ,τ) = Γ⁻¹[l]⋅G(τ,τ)⋅Γ[l]
            if partially_wrapped
                B_l = B[l]::P
                _partially_wrap_greens_reverse!(G, B_l, ldr_ws.M) # G̃(τ,τ) = Γ⁻¹[l]⋅G(τ,τ)⋅Γ[l]
            end
            # record that stabilization was performed
            stabilized = true
        end
    # if iterating from l=Lτ => l=1
    else
        # if at first time slice calculate G(0,0) = G(β,β)
        if l == 1
            B_l = B[l]::P
            if partially_wrapped
                # perform naive propagation G′(0,0) = B⁻¹[l]⋅Γ[l]⋅G̃(τ,τ)⋅Γ⁻¹[l]⋅B[l],
                # as G(0,0) is not partially wrapped at the end of the sweep
                copyto!(G′, G)
                _propagate_wrapped_reverse!(G′, B_l, ldr_ws.M) # G′(0,0) = B⁻¹[l]⋅Γ[l]⋅G̃(τ,τ)⋅Γ⁻¹[l]⋅B[l]
            else
                # perform naive propagation G′(τ-Δτ,τ-Δτ) = B⁻¹[l]⋅G(τ,τ)⋅B[l]
                mul!(G′, G, B_l, M = ldr_ws.M) # G(τ,τ)⋅B[l]
                ldiv!(B_l, G′, M = ldr_ws.M) # B⁻¹[l]⋅G(τ,τ)⋅B[l]
            end
            # G(0,0) = [I + B(β,0)]⁻¹
            B_β0 = F[1]::LDR{T,E}
            logdetG, sgndetG = inv_IpA!(G, B_β0, ldr_ws)
            # record that stabilization was performed
            stabilized = true
        # if at boundary of stabilization interval calculate G(τ-Δτ,τ-Δτ)
        elseif l′ == 1 && N_stab > 1
            B_l = B[l]::P
            if partially_wrapped
                # perform naive propagation G̃′(τ-Δτ,τ-Δτ) = Γ⁻¹[l-1]⋅B⁻¹[l]⋅Γ[l]⋅G̃(τ,τ)⋅Γ⁻¹[l]⋅B[l]⋅Γ[l-1]
                B_lm1 = B[l-1]::P
                copyto!(G′, G)
                _propagate_wrapped_reverse!(G′, B_l, ldr_ws.M) # G′(τ-Δτ,τ-Δτ) = B⁻¹[l]⋅Γ[l]⋅G̃(τ,τ)⋅Γ⁻¹[l]⋅B[l]
                _partially_wrap_greens_reverse!(G′, B_lm1, ldr_ws.M) # G̃′(τ-Δτ,τ-Δτ) = Γ⁻¹[l-1]⋅G′(τ-Δτ,τ-Δτ)⋅Γ[l-1]
            else
                # perform naive propagation G′(τ-Δτ,τ-Δτ) = B⁻¹[l]⋅G(τ,τ)⋅B[l]
                mul!(G′, G, B_l, M = ldr_ws.M) # G(τ,τ)⋅B[l]
                ldiv!(B_l, G′, M = ldr_ws.M) # B⁻¹[l]⋅G(τ,τ)⋅B[l]
            end
            # calculate G(τ-Δτ,τ-Δτ) = [I + B(τ-Δτ,0)⋅B(β,τ-Δτ)]⁻¹
            B_β_τmΔτ = F[n]::LDR{T,E}
            B_τmΔτ_0 = F[n-1]::LDR{T,E}
            logdetG, sgndetG = inv_IpUV!(G, B_τmΔτ_0, B_β_τmΔτ, ldr_ws)
            # if partially_wrapped, G̃(τ-Δτ,τ-Δτ) = Γ⁻¹[l-1]⋅G(τ-Δτ,τ-Δτ)⋅Γ[l-1]
            if partially_wrapped
                B_lm1 = B[l-1]::P
                _partially_wrap_greens_reverse!(G, B_lm1, ldr_ws.M) # G̃(τ-Δτ,τ-Δτ) = Γ⁻¹[l-1]⋅G(τ-Δτ,τ-Δτ)⋅Γ[l-1]
            end
            # record that stabilization was performed
            stabilized = true
        end
    end

    # calculate error corrected by stabilization
    if stabilized
        ΔG = G′
        @. ΔG = abs(G′-G)
        δG = maximum(real, ΔG)
        δθ = angle(sgndetG′/sgndetG)
    end
    
    return (logdetG, sgndetG, δG, δθ)
end


@doc raw"""
    initialize_unequaltime_greens!(
        Gτ0::AbstractMatrix{T},
        G0τ::AbstractMatrix{T},
        Gττ::AbstractMatrix{T},
        G00::AbstractMatrix{T}
    ) where {T<:Number}

Initialize the Green's function matrices ``G(\tau,0),`` ``G(0,\tau),`` and ``G(\tau,\tau)`` for ``\tau = 0``
based on the matrix ``G(0,0).``
"""
function initialize_unequaltime_greens!(
    Gτ0::AbstractMatrix{T},
    G0τ::AbstractMatrix{T},
    Gττ::AbstractMatrix{T},
    G00::AbstractMatrix{T}
) where {T<:Number}

    # G(τ=0,τ=0) = G(0,0)
    copyto!(Gττ, G00)

    # G(τ=0,0) = G(0,0)
    copyto!(Gτ0, G00)

    # G(0,τ=0) = -(I-G(0,0))
    copyto!(G0τ, I)
    @. G0τ = -(G0τ - G00)

    return nothing
end


@doc raw"""
    propagate_unequaltime_greens!(
        Gτ0::AbstractMatrix{T},
        G0τ::AbstractMatrix{T},
        Gττ::AbstractMatrix{T},
        fgc::FermionGreensCalculator{T,E},
        B::AbstractVector{P}
    ) where {T<:AbstractField, E<:AbstractFloat, P<:AbstractPropagator}

Propagate the Green's function matrices ``G(\tau,0)``, ``G(0,\tau)`` and ``G(\tau,\tau)``
from the previous imaginary time slice to the current
imaginary time slice `fgc.l`. If iterating over imaginary time in the forward direction (`fgc.forward = true`)
the relationships
```math
\begin{align}
G(\tau,0)    = & B_{l} \cdot G(\tau-\Delta\tau, 0) \\
G(0,\tau)    = & G(0, \tau-\Delta\tau) \cdot B^{-1}_{l} \\
G(\tau,\tau) = & B_{l} \cdot G(\tau-\Delta\tau, \tau-\Delta\tau) \cdot B_{l}^{-1}
\end{align}
```
are used, and if iterating over imaginary time in the reverse direction (`fgc.forward = false`)
the relationships
```math
\begin{align}
G(\tau,0)    = & B_{l+1}^{-1} \cdot G(\tau+\Delta\tau, 0) \\
G(0,\tau)    = & G(0, \tau + \Delta\tau) \cdot B_{l+1} \\
G(\tau,\tau) = & B_{l+1}^{-1} \cdot G(\tau+\Delta\tau, \tau+\Delta\tau) \cdot B_{l+1}
\end{align}
```
are used instead, where the ``B_l`` propagator is given by `B[l]`.
"""
function propagate_unequaltime_greens!(
    Gτ0::AbstractMatrix{T},
    G0τ::AbstractMatrix{T},
    Gττ::AbstractMatrix{T},
    fgc::FermionGreensCalculator{T,E},
    B::AbstractVector{P}
) where {T<:AbstractField, E<:AbstractFloat, P<:AbstractPropagator}

    (; n_stab, l, Lτ, forward) = fgc
    ldr_ws = fgc.ldr_ws::LDRWorkspace{T,E}
    M = ldr_ws.M::Matrix{T}

    # get stabilization interval info
    n, l′ = stabilization_interval(fgc)

    # if iterating from l=1 => l=Lτ
    if forward

        # G(l,l) = B[l]⋅G(l-1,l-1)⋅B⁻¹[l]
        B_l = B[l]::P
        lmul!(B_l, Gττ, M = M)
        rdiv!(Gττ, B_l, M = M)

        # G(l,0) = B[l]⋅G(l-1,0)
        lmul!(B_l, Gτ0, M = M)

        # G(0,l) = G(0,l-1)⋅B⁻¹[l]
        rdiv!(G0τ, B_l, M = M)

    # if beginning iteration from l=Lτ => l=1, initialize unequal-time Green's function matrices
    elseif l == Lτ

        # G(τ=β,0) = (I - G(0,0))
        copyto!(Gτ0, I)
        @. Gτ0 = (Gτ0 - Gττ)

        # G(0,τ=β) = -G(0,0)
        @. G0τ = -Gττ

    # if iterating from l=Lτ => l=1.
    # Note: if `fgc.l` corresponds to the "end" of a stabilization interval (l′=n_stab), then
    # when the equal-time Green's function was previously re-computed at `fgc.l+1` in the stabilize_equaltime_greens!()
    # routine, it already calculated G(l,l), so we don't need to propagate to G(l,l) here.
    elseif !(l′ == n_stab)

        # G(l,l) = B⁻¹[l+1]⋅G(l+1,l+1)⋅B[l+1]
        B_lp1 = B[l+1]::P
        ldiv!(B_lp1, Gττ, M = M)
        rmul!(Gττ, B_lp1, M = M)

        # G(l, 0) = B⁻¹[l+1]⋅G(l+1,0)
        ldiv!(B_lp1, Gτ0, M = M)

        # G(0, l) = G(0,l+1)⋅B[l+1]
        rmul!(G0τ, B_lp1, M = M)
    end

    return nothing
end


@doc raw"""
    stabilize_unequaltime_greens!(
        Gτ0::AbstractMatrix{T},
        G0τ::AbstractMatrix{T},
        Gττ::AbstractMatrix{T},
        logdetG::E, sgndetG::T,
        fgc::FermionGreensCalculator{T,E},
        B::AbstractVector{P};
        # KEYWORD ARGUMENTS
        update_B̄::Bool=true
    )::Tuple{E,T,E,E} where {T<:AbstractField, E<:AbstractFloat, P<:AbstractPropagator}

Stabilize the Green's function matrices ``G(\tau,0)``, ``G(0,\tau)`` and ``G(\tau,\tau)``
as iterating through imaginary time ``\tau = \Delta\tau \cdot l.``
For a given imaginary time slice `fgc.l`, this routine should be called *after* all changes to the ``B_l``
propagator have been made.
When iterating through imaginary time in the forward direction (`fgc.forward = true`), this function
re-computes
```math
\begin{align}
G(\tau,0)    = & [B^{-1}(\tau,0) + B(\beta,\tau)]^{-1} \\
G(0, \tau)   = & [B^{-1}(\beta,\tau) + B(\tau,0)]^{-1} \\
G(\tau,\tau) = & [I + B(\tau,0)B(\beta,\tau)]^{-1}
\end{align}
```
when at imaginary time slice `fgc.l` every `fgc.n_stab` imaginary time slices.
When iterating through imaginary time in the reverse direction (`fgc.forward = false`), this function
instead re-computes
```math
\begin{align*}
G(\tau-\Delta\tau,0)               = & [B^{-1}(\tau-\Delta\tau,0) + B(\beta,\tau-\Delta\tau)]^{-1} \\
G(0,\tau-\Delta\tau)               = & [B^{-1}(\beta,\tau-\Delta\tau) + B(\tau-\Delta\tau,0)]^{-1} \\
G(\tau-\Delta\tau,\tau-\Delta\tau) = & [I + B(\tau-\Delta\tau,0)B(\beta,\tau-\Delta\tau)]^{-1}
\end{align*}
```
for `fgc.l`.

This method returns four values.
The first two values returned are ``\log(\vert \det G(\tau,\tau) \vert)`` and ``\textrm{sign}(\det G(\tau,\tau))``.
The latter two are the maximum error in a Green's function corrected by numerical stabilization ``\vert \delta G \vert``,
and the error in the phase of the determinant corrected by numerical stabilization ``\delta\theta,``
relative to naive propagation of the Green's function matrix in imaginary time occurring instead.
If no stabilization was performed, then ``\vert \delta G \vert = 0`` and ``\delta \theta = 0.``

This method also computes the LDR matrix factorizations
representing ``B(\tau, 0)`` or ``B(\beta, \tau-\Delta\tau)`` when iterating through imaginary
time ``\tau = \Delta\tau \cdot l`` in the forward and reverse directions respectively.
If `update_B̄ = true`, then the ``\bar{B}_n`` matrices are re-calculated as needed, but if
`update_B̄ = false,` then they are left unchanged.
"""
function stabilize_unequaltime_greens!(
    Gτ0::AbstractMatrix{T},
    G0τ::AbstractMatrix{T},
    Gττ::AbstractMatrix{T},
    logdetG::E, sgndetG::T,
    fgc::FermionGreensCalculator{T,E},
    B::AbstractVector{P};
    # KEYWORD ARGUMENTS
    update_B̄::Bool=true
)::Tuple{E,T,E,E} where {T<:AbstractField, E<:AbstractFloat, P<:AbstractPropagator}

    (; l, Lτ, forward, n_stab, N_stab, G′) = fgc
    ΔG = G′
    F = fgc.F::Vector{LDR{T,E}}
    ldr_ws = fgc.ldr_ws::LDRWorkspace{T,E}

    # get stabilization interval info
    n, l′ = stabilization_interval(fgc)

    # initialize error corrected by stabilization in Green's function
    # and error in phase of determinant
    δG = zero(E)
    δθ = zero(E)

    # boolean specifying whether or not stabilization was performed
    stabilized = false

    # record initial sign of determinant
    sgndetG′ = sgndetG

    # update B(τ,0) if iterating forward or B(β,τ-Δτ) if iterating backwards
    if update_B̄
        # also re-calculate B_bar matrices
        update_factorizations!(fgc, B)
    else
        # do not update B_bar matrices
        update_factorizations!(fgc)
    end

    # if iterating from l=1 => l=Lτ
    if forward
        # if at last time slice calculate G(β,β)
        if l == Lτ
            # record initial G′(β,β) = G(β,β) before stabilization
            copyto!(G′, Gττ)
            # G(0,0) = G(β,β) = [I + B(β,0)]⁻¹
            B_β0 = F[N_stab]::LDR{T,E}
            logdetG, sgndetG = inv_IpA!(Gττ, B_β0, ldr_ws)
            # update numerical error
            @. ΔG = G′ - Gττ
            δG = max(δG, maximum(abs, ΔG))
            # G(β, 0) = I - G(0,0)
            copyto!(Gτ0, I)
            @. Gτ0 = Gτ0 - Gττ
            # G(0, β) = -G(0,0)
            @. G0τ = -Gττ
            # record that stabilization was performed
            stabilized = true
        # if at boundary of stabilization interval calculate G(τ,τ)
        elseif l′ == n_stab && N_stab > 1
            # record initial G′(τ,τ) = G(τ,τ) before stabilization
            copyto!(G′, Gττ)
            # calculate G(τ,τ) = [I + B(τ,0)⋅B(β,τ)]⁻¹
            B_βτ = F[n+1]::LDR{T,E}
            B_τ0 = F[n]::LDR{T,E}
            logdetG, sgndetG = inv_IpUV!(Gττ, B_τ0, B_βτ, ldr_ws)
            # update numerical error
            @. ΔG = G′ - Gττ
            δG = max(δG, maximum(abs, ΔG))
            # calculate G(τ,0) = [B⁻¹(τ,0) + B(β,τ)]⁻¹
            copyto!(G′, Gτ0)
            inv_invUpV!(Gτ0, B_τ0, B_βτ, ldr_ws)
            # update numerical error
            @. ΔG = G′ - Gτ0
            δG = max(δG, maximum(abs, ΔG))
            # calculate G(0,τ) = -[B⁻¹(β,τ) + B(τ,0)]⁻¹
            copyto!(G′, G0τ)
            inv_invUpV!(G0τ, B_βτ, B_τ0, ldr_ws)
            @. G0τ = -G0τ
            # update numerical error
            @. ΔG = G′ - G0τ
            δG = max(δG, maximum(abs, ΔG))
            # record that stabilization was performed
            stabilized = true
        end
    # if iterating from l=Lτ => l=1
    else
        # if at first time slice calculate G(0,0) = G(β,β)
        if l == 1
            # perform naive propagation G′(τ-Δτ,τ-Δτ) = B⁻¹[l]⋅G(τ,τ)⋅B[l]
            B_l = B[l]::P
            mul!(G′, Gττ, B_l, M = ldr_ws.M) # G(τ,τ)⋅B[l]
            ldiv!(B_l, G′, M = ldr_ws.M) # B⁻¹[l]⋅G(τ,τ)⋅B[l]
            # G(0,0) = [I + B(β,0)]⁻¹
            B_β0 = F[1]::LDR{T,E}
            logdetG, sgndetG = inv_IpA!(Gττ, B_β0, ldr_ws)
            # update numerical error
            @. ΔG = G′ - Gττ
            δG = max(δG, maximum(abs, ΔG))
            # G(β, 0) = I - G(0,0)
            copyto!(Gτ0, I)
            @. Gτ0 = Gτ0 - Gττ
            # G(0, β) = -G(0,0)
            @. G0τ = -Gττ
            # record that stabilization was performed
            stabilized = true
        # if at boundary of stabilization interval calculate G(τ-Δτ,τ-Δτ)
        elseif l′ == 1 && N_stab > 1
            # perform naive propagation G′(τ-Δτ,τ-Δτ) = B⁻¹[l]⋅G(τ,τ)⋅B[l]
            B_l = B[l]::P
            mul!(G′, Gττ, B_l, M = ldr_ws.M) # G(τ,τ)⋅B[l]
            ldiv!(B_l, G′, M = ldr_ws.M) # B⁻¹[l]⋅G(τ,τ)⋅B[l]
            # calculate G(τ-Δτ,τ-Δτ) = [I + B(τ-Δτ,0)⋅B(β,τ-Δτ)]⁻¹
            B_β_τmΔτ = F[n]::LDR{T,E}
            B_τmΔτ_0 = F[n-1]::LDR{T,E}
            logdetG, sgndetG = inv_IpUV!(Gττ, B_τmΔτ_0, B_β_τmΔτ, ldr_ws)
            # update numerical error
            @. ΔG = G′ - Gττ
            δG = max(δG, maximum(abs, ΔG))
            # perform naive propagation G′(τ-Δτ,0) = B⁻¹[l]⋅G(τ,0)
            ldiv!(G′, B_l, Gτ0, M = ldr_ws.M)
            # calculate G(τ-Δτ,0) = [B⁻¹(τ-Δτ,0) + B(β,τ-Δτ)]⁻¹
            inv_invUpV!(Gτ0, B_τmΔτ_0, B_β_τmΔτ, ldr_ws)
            # update numerical error
            @. ΔG = G′ - Gτ0
            δG = max(δG, maximum(abs, ΔG))
            # perform naive propagation G′(0,τ-Δτ) = G(0,τ)⋅B[l]
            mul!(G′, G0τ, B_l, M = ldr_ws.M)
            # calculate G(0,τ-Δτ) = -[B⁻¹(β,τ-Δτ) + B(τ-Δτ,0)]⁻¹
            inv_invUpV!(G0τ, B_β_τmΔτ, B_τmΔτ_0, ldr_ws)
            @. G0τ = -G0τ
            # update numerical error
            @. ΔG = G′ - G0τ
            δG = max(δG, maximum(abs, ΔG))
            # record that stabilization was performed
            stabilized = true
        end
    end

    # calculate error corrected by stabilization
    if stabilized
        δθ = angle(sgndetG′/sgndetG)
    end
    
    return (logdetG, sgndetG, δG, δθ)
end


@doc raw"""
    stabilize_unequaltime_greens!(
        Gτ0::AbstractMatrix{T},
        G0τ::AbstractMatrix{T},
        Gττ::AbstractMatrix{T},
        G00::AbstractMatrix{T},
        logdetG::E, sgndetG::T,
        fgc::FermionGreensCalculator{T,E},
        B::AbstractVector{P};
        # KEYWORD ARGUMENTS
        update_B̄::Bool=true
    )::Tuple{E,T,E,E} where {T<:AbstractField, E<:AbstractFloat, P<:AbstractPropagator}

Stabilize the Green's function matrices ``G(\tau,0)``, ``G(0,\tau),`` ``G(\tau,\tau)`` and ``G(0,0)``
while iterating through imaginary time ``\tau = \Delta\tau \cdot l.``
For a given imaginary time slice `fgc.l`, this routine should be called *after* all changes to the ``B_l``
propagator have been made.
When iterating through imaginary time in the forward direction (`fgc.forward = true`), this function
re-computes
```math
\begin{align}
G(\tau,0)    = & [B^{-1}(\tau,0) + B(\beta,\tau)]^{-1} \\
G(0, \tau)   = & [B^{-1}(\beta,\tau) + B(\tau,0)]^{-1} \\
G(\tau,\tau) = & [I + B(\tau,0)B(\beta,\tau)]^{-1} \\
G(0, 0)      = & [I + B(\beta,\tau)B(\tau,0)]^{-1} \\
\end{align}
```
when at imaginary time slice `fgc.l` every `fgc.n_stab` imaginary time slices.
When iterating through imaginary time in the reverse direction (`fgc.forward = false`), this function
instead re-computes
```math
\begin{align*}
G(\tau-\Delta\tau,0)               = & [B^{-1}(\tau-\Delta\tau,0) + B(\beta,\tau-\Delta\tau)]^{-1} \\
G(0,\tau-\Delta\tau)               = & [B^{-1}(\beta,\tau-\Delta\tau) + B(\tau-\Delta\tau,0)]^{-1} \\
G(\tau-\Delta\tau,\tau-\Delta\tau) = & [I + B(\tau-\Delta\tau,0)B(\beta,\tau-\Delta\tau)]^{-1} \\
G(0,0)                             = & [I + B(\beta,\tau-\Delta\tau)B(\tau-\Delta\tau,0)]^{-1}
\end{align*}
```
for `fgc.l`.

This method returns four values.
The first two values returned are ``\log(\vert \det G(\tau,\tau) \vert)`` and ``\textrm{sign}(\det G(\tau,\tau))``.
The latter two are the maximum error in a Green's function corrected by numerical stabilization ``\vert \delta G \vert``,
and the error in the phase of the determinant corrected by numerical stabilization ``\delta\theta,``
relative to naive propagation of the Green's function matrix in imaginary time occurring instead.
If no stabilization was performed, then ``\vert \delta G \vert = 0`` and ``\delta \theta = 0.``

This method also computes the LDR matrix factorizations
representing ``B(\tau, 0)`` or ``B(\beta, \tau-\Delta\tau)`` when iterating through imaginary
time ``\tau = \Delta\tau \cdot l`` in the forward and reverse directions respectively.
If `update_B̄ = true`, then the ``\bar{B}_n`` matrices are re-calculated as needed, but if
`update_B̄ = false,` then they are left unchanged.
"""
function stabilize_unequaltime_greens!(
    Gτ0::AbstractMatrix{T},
    G0τ::AbstractMatrix{T},
    Gττ::AbstractMatrix{T},
    G00::AbstractMatrix{T},
    logdetG::E, sgndetG::T,
    fgc::FermionGreensCalculator{T,E},
    B::AbstractVector{P};
    # KEYWORD ARGUMENTS
    update_B̄::Bool=true
)::Tuple{E,T,E,E} where {T<:AbstractField, E<:AbstractFloat, P<:AbstractPropagator}

    (; l, Lτ, forward, n_stab, N_stab, G′) = fgc
    ΔG = G′
    F = fgc.F::Vector{LDR{T,E}}
    ldr_ws = fgc.ldr_ws::LDRWorkspace{T,E}

    # get stabilization interval info
    n, l′ = stabilization_interval(fgc)

    # initialize error corrected by stabilization in Green's function
    # and error in phase of determinant
    δG = zero(E)
    δθ = zero(E)

    # boolean specifying whether or not stabilization was performed
    stabilized = false

    # record initial sign of determinant
    sgndetG′ = sgndetG

    # update B(τ,0) if iterating forward or B(β,τ-Δτ) if iterating backwards
    if update_B̄
        # also re-calculate B_bar matrices
        update_factorizations!(fgc, B)
    else
        # do not update B_bar matrices
        update_factorizations!(fgc)
    end

    # if iterating from l=1 => l=Lτ
    if forward
        # if at last time slice calculate G(β,β)
        if l == Lτ
            # record initial G′(β,β) = G(β,β) before stabilization
            copyto!(G′, Gττ)
            # G(0,0) = G(β,β) = [I + B(β,0)]⁻¹
            B_β0 = F[N_stab]::LDR{T,E}
            logdetG, sgndetG = inv_IpA!(Gττ, B_β0, ldr_ws)
            copyto!(G00, Gττ)
            # update numerical error
            @. ΔG = G′ - Gττ
            δG = max(δG, maximum(abs, ΔG))
            # G(β, 0) = I - G(0,0)
            copyto!(Gτ0, I)
            @. Gτ0 = Gτ0 - Gττ
            # G(0, β) = -G(0,0)
            @. G0τ = -Gττ
            # record that stabilization was performed
            stabilized = true
        # if at boundary of stabilization interval calculate G(τ,τ)
        elseif l′ == n_stab && N_stab > 1
            # record initial G′(τ,τ) = G(τ,τ) before stabilization
            copyto!(G′, Gττ)
            # calculate G(τ,τ) = [I + B(τ,0)⋅B(β,τ)]⁻¹
            B_βτ = F[n+1]::LDR{T,E}
            B_τ0 = F[n]::LDR{T,E}
            logdetG, sgndetG = inv_IpUV!(Gττ, B_τ0, B_βτ, ldr_ws)
            # update numerical error
            @. ΔG = G′ - Gττ
            δG = max(δG, maximum(abs, ΔG))
            # calculate G(0,0) = [I + B(β,τ)⋅B(τ,0)]⁻¹
            logdetG00, sgndetG00 = inv_IpUV!(G00, B_βτ, B_τ0, ldr_ws)
            # calculate G(τ,0) = [B⁻¹(τ,0) + B(β,τ)]⁻¹
            copyto!(G′, Gτ0)
            inv_invUpV!(Gτ0, B_τ0, B_βτ, ldr_ws)
            # update numerical error
            @. ΔG = G′ - Gτ0
            δG = max(δG, maximum(abs, ΔG))
            # calculate G(0,τ) = -[B⁻¹(β,τ) + B(τ,0)]⁻¹
            copyto!(G′, G0τ)
            inv_invUpV!(G0τ, B_βτ, B_τ0, ldr_ws)
            @. G0τ = -G0τ
            # update numerical error
            @. ΔG = G′ - G0τ
            δG = max(δG, maximum(abs, ΔG))
            # record that stabilization was performed
            stabilized = true
        end
    # if iterating from l=Lτ => l=1
    else
        # if at first time slice calculate G(0,0) = G(β,β)
        if l == 1
            # perform naive propagation G′(τ-Δτ,τ-Δτ) = B⁻¹[l]⋅G(τ,τ)⋅B[l]
            B_l = B[l]::P
            mul!(G′, Gττ, B_l, M = ldr_ws.M) # G(τ,τ)⋅B[l]
            ldiv!(B_l, G′, M = ldr_ws.M) # B⁻¹[l]⋅G(τ,τ)⋅B[l]
            # G(0,0) = [I + B(β,0)]⁻¹
            B_β0 = F[1]::LDR{T,E}
            logdetG, sgndetG = inv_IpA!(Gττ, B_β0, ldr_ws)
            copyto!(G00, Gττ)
            # update numerical error
            @. ΔG = G′ - Gττ
            δG = max(δG, maximum(abs, ΔG))
            # G(β, 0) = I - G(0,0)
            copyto!(Gτ0, I)
            @. Gτ0 = Gτ0 - Gττ
            # G(0, β) = -G(0,0)
            @. G0τ = -Gττ
            # record that stabilization was performed
            stabilized = true
        # if at boundary of stabilization interval calculate G(τ-Δτ,τ-Δτ)
        elseif l′ == 1 && N_stab > 1
            # perform naive propagation G′(τ-Δτ,τ-Δτ) = B⁻¹[l]⋅G(τ,τ)⋅B[l]
            B_l = B[l]::P
            mul!(G′, Gττ, B_l, M = ldr_ws.M) # G(τ,τ)⋅B[l]
            ldiv!(B_l, G′, M = ldr_ws.M) # B⁻¹[l]⋅G(τ,τ)⋅B[l]
            # calculate G(τ-Δτ,τ-Δτ) = [I + B(τ-Δτ,0)⋅B(β,τ-Δτ)]⁻¹
            B_β_τmΔτ = F[n]::LDR{T,E}
            B_τmΔτ_0 = F[n-1]::LDR{T,E}
            logdetG, sgndetG = inv_IpUV!(Gττ, B_τmΔτ_0, B_β_τmΔτ, ldr_ws)
            # update numerical error
            @. ΔG = G′ - Gττ
            δG = max(δG, maximum(abs, ΔG))
            # calculate G(0,0) = [I + B(β,τ-Δτ)⋅B(τ-Δτ,0)]⁻¹
            logdetG00, sgndetG00 = inv_IpUV!(G00, B_β_τmΔτ, B_τmΔτ_0, ldr_ws)
            # perform naive propagation G′(τ-Δτ,0) = B⁻¹[l]⋅G(τ,0)
            ldiv!(G′, B_l, Gτ0, M = ldr_ws.M)
            # calculate G(τ-Δτ,0) = [B⁻¹(τ-Δτ,0) + B(β,τ-Δτ)]⁻¹
            inv_invUpV!(Gτ0, B_τmΔτ_0, B_β_τmΔτ, ldr_ws)
            # update numerical error
            @. ΔG = G′ - Gτ0
            δG = max(δG, maximum(abs, ΔG))
            # perform naive propagation G′(0,τ-Δτ) = G(0,τ)⋅B[l]
            mul!(G′, G0τ, B_l, M = ldr_ws.M)
            # calculate G(0,τ-Δτ) = -[B⁻¹(β,τ-Δτ) + B(τ-Δτ,0)]⁻¹
            inv_invUpV!(G0τ, B_β_τmΔτ, B_τmΔτ_0, ldr_ws)
            @. G0τ = -G0τ
            # update numerical error
            @. ΔG = G′ - G0τ
            δG = max(δG, maximum(abs, ΔG))
            # record that stabilization was performed
            stabilized = true
        end
    end

    # calculate error corrected by stabilization
    if stabilized
        δθ = angle(sgndetG′/sgndetG)
    end
    
    return (logdetG, sgndetG, δG, δθ)
end


@doc raw"""
    local_update_det_ratio(
        G::AbstractMatrix,
        B::AbstractPropagator,
        V′::T, i::Int, Δτ::E
    ) where {T<:Number, E<:AbstractFloat}

Calculate the determinant ratio ``R_{l,i}`` associated with a local update to the equal-time
Green's function ``G(\tau,\tau).`` Also returns ``\Delta_{l,i},`` which is defined below.
Specifically, this function returns the tuple ``(R_{l,i}, \Delta_{l,i})``.

# Arguments

- `G::AbstractMatrix`: Equal-time Green's function matrix ``G(\tau,\tau).``
- `B::AbstractPropagator`: Represents the propagator matrix ``B_l,`` where ``\tau = \Delta\tau \cdot l.``
- `V′::T`: The new value for the ``V^{\prime}_{l,i,i}`` matrix element in the diagonal on-site energy matrix ``V_l.``
- `i::Int`: Diagonal matrix element index in ``V_l`` being updated.
- `Δτ::E`: Discretization in imaginary time ``\Delta\tau.``

# Algorithm

The propagator matrix ``B_l`` above is given by
```math
B_l = \Lambda_l \cdot \Gamma_l(\Delta\tau),
```
where, assuming we are working in the orbital basis, ``\Gamma_l(\Delta\tau) = e^{-\Delta\tau K_l}``
represents the exponentiated hopping matrix ``K_l``, and ``\Lambda_l = e^{-\Delta\tau V_l}`` represents
the exponentiated diagonal on-site energy matrix ``V_l.``

Given a proposed update to the ``(i,i)`` matrix element of the diagonal on-site energy matrix ``V_l``,
(``V_{l,i,i} \rightarrow V^\prime_{l,i,i}),`` the corresponding determinant ratio associated
with this proposed update is given by
```math
R_{l,i} = \frac{\det G(\tau,\tau)}{\det G^\prime(\tau,\tau)} = 1+\Delta_{i,i}(\tau,i)\left(1-G_{i,i}(\tau,\tau)\right),
```
where
```math
\Delta_{l,i} = \frac{\Lambda^\prime_{l,i,i}}{\Lambda_{l,i,i}} - 1 = e^{-\Delta\tau (V^\prime_{l,i,i} - V_{l,i,i})} - 1.
```
This routine returns the scalar quantities ``R_{l,i}`` and ``\Delta_{l,i}.``

Note that if the propagator matrix is instead represented using the symmetric form
```math
B_l = \Gamma_l(\Delta\tau/2) \cdot \Lambda_l \cdot \Gamma^\dagger_l(\Delta\tau/2),
```
then the matrix `G` needs to instead represent the transformed equal-time Green's function matrix
```math
\tilde{G}(\tau,\tau) = \Gamma_l^{-1}(\Delta\tau/2) \cdot G(\tau,\tau) \cdot \Gamma_l(\Delta\tau/2).
```
"""
function local_update_det_ratio(
    G::AbstractMatrix,
    B::AbstractPropagator,
    V′::T, i::Int, Δτ::E
) where {T<:Number, E<:AbstractFloat}

    Λ = B.expmΔτV
    Δ = exp(-Δτ*V′)/Λ[i] - 1
    R = 1 + Δ * (1 - G[i,i])

    return (R, Δ)
end


@doc raw"""
    local_update_det_ratio(
        G::AbstractMatrix,
        ΔV::T, i::Int, Δτ::E
    ) where {T<:Number, E<:AbstractFloat}

Calculate the determinant ratio ``R_{l,i}`` associated with a local update to the equal-time Green's function ``G(\tau,\tau).``
This function also returns the tuple of values ``(R_{l,i}, \Delta_{l,i})``, which are defined above.

# Arguments

- `G::AbstractMatrix`: Equal-time Green's function matrix ``G(\tau,\tau).``
- `B::AbstractPropagator`: Represents the propagator matrix ``B_l,`` where ``\tau = \Delta\tau \cdot l.``
- `ΔV::T`: The change ``\Delta V_{l,i,i} = (V^{\prime}_{l,i,i}-V^{\phantom\prime}_{l,i,i})`` in the matrix element in the diagonal on-site energy matrix ``V_l.``
- `i::Int`: Diagonal matrix element index in ``V_l`` being updated.
- `Δτ::E`: Discretization in imaginary time ``\Delta\tau.``
"""
function local_update_det_ratio(
    G::AbstractMatrix,
    ΔV::T, i::Int, Δτ::E
) where {T<:Number, E<:AbstractFloat}

    Δ = expm1(-Δτ*ΔV)
    R = 1 + Δ * (1 - G[i,i])

    return (R, Δ)
end


@doc raw"""
    local_update_greens!(
        G::AbstractMatrix{T}, logdetG::E, sgndetG::T,
        B::AbstractPropagator,
        R::T, Δ::F, i::Int,
        u::AbstractVector{T}, v::AbstractVector{T}
    )::Tuple{E,T} where {T<:AbstractField, F<:AbstractField, E<:AbstractFloat}

Update the equal-time Green's function matrix `G` resulting from a local update in-place.

# Arguments

- `G::AbstractMatrix{T}`: Equal-time Green's function matrix ``G(\tau,\tau)`` that will be updated in-place.
- `logdetG::E`: The log of the absolute value of the initial Green's function matrix, ``\log( \vert \det G(\tau,\tau) \vert ).``
- `sgndetG::T`: The sign/phase of the determinant of the initial Green's function matrix, ``\textrm{sign}( \det G(\tau,\tau) ).``
- `B::AbstractPropagator{T,E}`: Propagator that needs to be updated to reflect accepted local update.
- `R::T`: The determinant ratio ``R_{l,i} = \frac{\det G(\tau,\tau)}{\det G^\prime(\tau,\tau)}.``
- `Δ::F`: Change in the exponentiated on-site energy matrix, ``\Delta_{l,i} = e^{-\Delta\tau (V^\prime_{l,(i,i)} - V_{l,(i,i)})} - 1.``
- `i::Int`: Matrix element of diagonal on-site energy matrix ``V_l`` that is being updated.
- `u::AbstractVector{T}`: Vector of length `size(G,1)` that is used to avoid dynamic memory allocations.
- `v::AbstractVector{T}`: Vector of length `size(G,2)` that is used to avoid dynamic memory allocations.

# Algorithm

The equal-time Green's function matrix is updated using the relationship
```math
G_{j,k}^{\prime}\left(\tau,\tau\right)=G_{j,k}\left(\tau,\tau\right)-\frac{1}{R_{l,i}}G_{j,i}\left(\tau,\tau\right)\Delta_{l,i}\left(\delta_{i,k}-G_{i,k}\left(\tau,\tau\right)\right).
```
The ``B_l`` propagator `B` is also updated.
Additionally, this method returns ``\log( \vert \det G^\prime(\tau,\tau) \vert )`` and ``\textrm{sign}( \det G^\prime(\tau,\tau) ).``

An important note is that if the propagator matrices are represented in a symmetric form, then `G′` and `G` need to correspond
to the transformed equal-time Green's function matrices ``\tilde{G}^\prime(\tau,\tau)`` and ``\tilde{G}(\tau,\tau).``
Refer to the [`local_update_det_ratio`](@ref) docstring for more information.
"""
function local_update_greens!(
    G::AbstractMatrix{T}, logdetG::E, sgndetG::T,
    B::AbstractPropagator,
    R::T, Δ::F, i::Int,
    u::AbstractVector{T}, v::AbstractVector{T}
)::Tuple{E,T} where {T<:AbstractField, F<:AbstractField, E<:AbstractFloat}

    # get diagonal exponentiated potential energy matrix exp(-Δτ⋅V)
    expmΔτV = B.expmΔτV

    # u = G[:,i] <== column vector
    G0i = @view G[:,i]
    copyto!(u, G0i)

    # vᵀ = G[i,:] - I[i,:] <== row vector
    vt = adjoint(v)
    Gi0 = @view G[i,:]
    copyto!(vt, Gi0)
    v[i] = v[i] - 1

    # G′ = G + (Δ/R)⋅[u⨂vᵀ] = G + (Δ/R)⋅G[:,i]⨂(G[i,:] - I[i,:])
    # where ⨂ denotes an outer product
    BLAS.ger!(Δ/R, u, v, G)

    # R = det(M′)/det(M) = det(G)/det(G′) ==> R⁻¹ = det(G′)/det(G)
    # ==> log(|R|) = log(|det(M′)|) - log(|det(M)|) = log(|det(G)|) - log(|det(G′)|)
    # ==> log(|det(G′)|) = log(|det(G)|) - log(|R|) = log(|det(G)|) + log(|R⁻¹|)
    invR = inv(R)
    logdetG′ = logdetG + log(abs(invR))
    sgndetG′ = sign(invR) * sgndetG

    # update the diagonal exponentiated on-site energy matrix appearing in propagator
    # (1 + Δ[i,l]) × exp(-Δτ⋅V[i,l]) = (1 + [exp(-Δτ⋅V′[i,l])/exp(-Δτ⋅V[i,l])-1]) × exp(-Δτ⋅V[i,l])
    #                                = exp(-Δτ⋅V′[i,l])/exp(-Δτ⋅V[i,l]) × exp(-Δτ⋅V[i,l])
    #                                = exp(-Δτ⋅V′[i,l])
    expmΔτV[i] = (1+Δ) * expmΔτV[i]

    return (logdetG′, sgndetG′)
end