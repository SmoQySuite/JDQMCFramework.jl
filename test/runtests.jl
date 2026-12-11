using JDQMCFramework
using Test
using LinearAlgebra
using LatticeUtilities
using Checkerboard

# fermi function
function fermi(ϵ, β)

    return (1-tanh(β/2*ϵ))/2
end

# calculate exact analytic value for the retarded imaginary Green's function
function retarded_greens(τ,β,ϵ,U)
    
    gτ = similar(ϵ)
    @. gτ = inv(exp(τ*ϵ) + exp((τ-β)*ϵ))
    Gτ = U * Diagonal(gτ) * adjoint(U)
    logdetGτ, sgndetGτ = logabsdet(Diagonal(gτ))
    
    return Gτ, logdetGτ, sgndetGτ
end

# calculate exact analytic value for the advanced imaginary Green's function
function advanced_greens(τ,β,ϵ,U)
    
    gτ = similar(ϵ)
    @. gτ = -inv(exp(-τ*ϵ) + exp(-(τ-β)*ϵ))
    Gτ = U * Diagonal(gτ) * adjoint(U)
    logdetGτ, sgndetGτ = logabsdet(Diagonal(gτ))
    
    return Gτ, logdetGτ, sgndetGτ
end

@testset "JDQMCFramework.jl" begin
    
    # model parameters
    t = 1.0 # hopping amplitude
    t′ = -0.1 # nearest-neighbor hopping amplitude
    μ = 1.0 # chemical potential
    L = 6 # lattice size
    β = 3.7 # inverse temperature
    Δτ = 0.1 # discretization in imaginary time
    n_stab = 10 # frequency of numerical stabilization

    # calculate length of imaginary time axis
    Lτ = eval_length_imaginary_axis(β,Δτ)

    # construct neighbor table for square lattice
    unit_cell = UnitCell(lattice_vecs = [[1.,0.],[0.,1.]], basis_vecs = [[0.,0.]])
    lattice = Lattice(L = [L,L], periodic = [true,true])
    bond_px = Bond(orbitals = (1,1), displacement = [1,0])
    bond_py = Bond(orbitals = (1,1), displacement = [0,1])
    bond_pxpy = Bond(orbitals = (1,1), displacement = [1,1])
    bond_pxny = Bond(orbitals = (1,1), displacement = [1,-1])
    nt_nn = build_neighbor_table([bond_px, bond_py], unit_cell, lattice)
    nt_nnn = build_neighbor_table([bond_pxpy, bond_pxny], unit_cell, lattice)
    nt_all = hcat(nt_nn, nt_nnn)

    # calculate number of sites in lattice
    N = nsites(unit_cell, lattice)

    # all hoppings on lattice
    t_nn = fill(t, 2*N)
    t_nnn = fill(t′, 2*N)
    t_all = vcat(t_nn, t_nnn)

    # build nearest-neighbor hopping matrix
    K_nn = zeros(eltype(t_nn), N, N)
    build_hopping_matrix!(K_nn, nt_nn, t_nn)

    # build next-nearest-neighbor hopping matrix
    K_nnn = zeros(eltype(t_nnn), N, N)
    build_hopping_matrix!(K_nnn, nt_nnn, t_nnn)

    # build total hopping matrix
    K = K_nn + K_nnn

    # build diagonal on-site energy matrix
    V = fill(-μ, N)

    # construct Hamiltonian matrix
    H = K + Diagonal(V)
    ϵ, U = eigen(H)

    # calculate exact unequal time Green's function
    G_ret = zeros(typeof(t), N, N, Lτ+1)
    G_adv = zeros(typeof(t), N, N, Lτ+1)
    for l in 0:Lτ
        G_ret[:,:,l+1] = retarded_greens(Δτ*l, β, ϵ, U)[1]
        G_adv[:,:,l+1] = advanced_greens(Δτ*l, β, ϵ, U)[1]
    end

    # calculate equal-time Green's function matrix
    G, logdetG, sgndetG = retarded_greens(0, β, ϵ, U)

    # define exact exponentiated potential and kinetic energy matrices
    expnΔτV = exp.(-Δτ*V)
    expmΔτK = exp(-Δτ*K)
    exppΔτK = exp(+Δτ*K)

    # construct symmetric exact propagator
    B_sym_exact = SymExactPropagator(expnΔτV, expmΔτK, exppΔτK)

    # test multiplies
    G′ = copy(G)
    lmul!(B_sym_exact, G′)
    ldiv!(B_sym_exact, G′)
    @test G′ ≈ G

    G′ = copy(G)
    mul!(G′, B_sym_exact, G)
    ldiv!(B_sym_exact, G′)
    @test G′ ≈ G

    G′ = copy(G)
    mul!(G′, G, B_sym_exact)
    rdiv!(G′, B_sym_exact)
    @test G′ ≈ G

    G′ = copy(G)
    rmul!(G′, B_sym_exact)
    rdiv!(G′, B_sym_exact)
    @test G′ ≈ G

    # construct asymmetric checkerboard propagator
    expnΔτK_chkbrd = CheckerboardMatrix(nt_all, t_all, Δτ)
    B_asym_chkbrd = AsymChkbrdPropagator(expnΔτV, expnΔτK_chkbrd)

    # test multiplies
    G′ = copy(G)
    lmul!(B_asym_chkbrd, G′)
    ldiv!(B_asym_chkbrd, G′)
    @test G′ ≈ G

    G′ = copy(G)
    mul!(G′, B_asym_chkbrd, G)
    ldiv!(B_asym_chkbrd, G′)
    @test G′ ≈ G

    G′ = copy(G)
    mul!(G′, G, B_asym_chkbrd)
    rdiv!(G′, B_asym_chkbrd)
    @test G′ ≈ G

    G′ = copy(G)
    rmul!(G′, B_asym_chkbrd)
    rdiv!(G′, B_asym_chkbrd)
    @test G′ ≈ G

    # construct symmetric checkerboard propagator
    expnΔτKo2_chkbrd = CheckerboardMatrix(nt_all, t_all, Δτ/2)
    B_sym_chkbrd = SymChkbrdPropagator(expnΔτV, expnΔτKo2_chkbrd)

    # test multiplies
    G′ = copy(G)
    lmul!(B_sym_chkbrd, G′)
    ldiv!(B_sym_chkbrd, G′)
    @test G′ ≈ G

    G′ = copy(G)
    mul!(G′, B_sym_chkbrd, G)
    ldiv!(B_sym_chkbrd, G′)
    @test G′ ≈ G

    G′ = copy(G)
    mul!(G′, G, B_sym_chkbrd)
    rdiv!(G′, B_sym_chkbrd)
    @test G′ ≈ G

    G′ = copy(G)
    rmul!(G′, B_sym_chkbrd)
    rdiv!(G′, B_sym_chkbrd)
    @test G′ ≈ G

    # construct mixed asymmetric propagator
    expnΔτKc = CheckerboardMatrix(nt_nn, t_nn, Δτ)
    expnΔτKd = exp(-Δτ*K_nnn)
    exppΔτKd = exp(+Δτ*K_nnn)
    B_asym_mixed = AsymMixedPropagator(expnΔτV, expnΔτKc, expnΔτKd, exppΔτKd)
    
    # test multiplies
    G′ = copy(G)
    lmul!(B_asym_mixed, G′)
    ldiv!(B_asym_mixed, G′)
    @test G′ ≈ G

    G′ = copy(G)
    mul!(G′, B_asym_mixed, G)
    ldiv!(B_asym_mixed, G′)
    @test G′ ≈ G

    G′ = copy(G)
    mul!(G′, G, B_asym_mixed)
    rdiv!(G′, B_asym_mixed)
    @test G′ ≈ G

    G′ = copy(G)
    rmul!(G′, B_asym_mixed)
    rdiv!(G′, B_asym_mixed)
    @test G′ ≈ G

    # construct mixed symmetric propagator
    expnΔτKo2c = CheckerboardMatrix(nt_nn, t_nn, Δτ/2)
    expnΔτKo2d = exp(-Δτ/2*K_nnn)
    exppΔτKo2d = exp(+Δτ/2*K_nnn)
    B_sym_mixed = SymMixedPropagator(expnΔτV, expnΔτKo2c, expnΔτKo2d, exppΔτKo2d)
    
    # test multiplies
    G′ = copy(G)
    lmul!(B_sym_mixed, G′)
    ldiv!(B_sym_mixed, G′)
    @test G′ ≈ G

    G′ = copy(G)
    mul!(G′, B_sym_mixed, G)
    ldiv!(B_sym_mixed, G′)
    @test G′ ≈ G

    G′ = copy(G)
    mul!(G′, G, B_sym_mixed)
    rdiv!(G′, B_sym_mixed)
    @test G′ ≈ G

    G′ = copy(G)
    rmul!(G′, B_sym_mixed)
    rdiv!(G′, B_sym_mixed)
    @test G′ ≈ G

    # test partially wrap Green's functions with symmetric checkerboard propagator
    G′ = copy(G)
    partially_wrap_greens_reverse!(G′, B_sym_chkbrd)
    partially_wrap_greens_forward!(G′, B_sym_chkbrd)
    @test G′ ≈ G

    # test partially wrap Green's functions with symmetric mixed propagator
    G′ = copy(G)
    partially_wrap_greens_reverse!(G′, B_sym_mixed)
    partially_wrap_greens_forward!(G′, B_sym_mixed)
    @test G′ ≈ G

    # test partially wrap Green's functions with symmetric exact propagator
    G′ = copy(G)
    partially_wrap_greens_reverse!(G′, B_sym_exact)
    partially_wrap_greens_forward!(G′, B_sym_exact)
    @test G′ ≈ G

    # test copyto! for every propagator type, copying into a propagator built from different values
    B_asym_exact = AsymExactPropagator(expnΔτV, expmΔτK, exppΔτK)
    expnΔτV′ = exp.(-Δτ*(V .+ 1))
    B_copy_pairs = (
        (B_sym_exact, SymExactPropagator(expnΔτV′, exp(-Δτ*K), exp(+Δτ*K))),
        (B_asym_exact, AsymExactPropagator(expnΔτV′, exp(-2Δτ*K), exp(+2Δτ*K))),
        (B_sym_chkbrd, SymChkbrdPropagator(expnΔτV′, CheckerboardMatrix(nt_all, 2*t_all, Δτ/2))),
        (B_asym_chkbrd, AsymChkbrdPropagator(expnΔτV′, CheckerboardMatrix(nt_all, 2*t_all, Δτ))),
        (B_sym_mixed, SymMixedPropagator(
            expnΔτV′, CheckerboardMatrix(nt_nn, 2*t_nn, Δτ/2), exp(-Δτ*K_nnn), exp(+Δτ*K_nnn)
        )),
        (B_asym_mixed, AsymMixedPropagator(
            expnΔτV′, CheckerboardMatrix(nt_nn, 2*t_nn, Δτ), exp(-2Δτ*K_nnn), exp(+2Δτ*K_nnn)
        )),
    )
    for (B, B′) in B_copy_pairs
        copyto!(B′, B)
        # check both the forward and the inverse propagator were copied
        G′, G″ = copy(G), copy(G)
        lmul!(B, G′)
        lmul!(B′, G″)
        @test G″ ≈ G′
        G′, G″ = copy(G), copy(G)
        ldiv!(B, G′)
        ldiv!(B′, G″)
        @test G″ ≈ G′
    end

    # define vector of asymmetric exact propagators
    Bup = AsymExactPropagator{eltype(expmΔτK),eltype(expnΔτV)}[]; # spin up propagators
    Bdn = AsymExactPropagator{eltype(expmΔτK),eltype(expnΔτV)}[]; # spin down propagators
    for l in 1:Lτ
        B_l = AsymExactPropagator(expnΔτV, expmΔτK, exppΔτK)
        push!(Bup, B_l)
        push!(Bdn, B_l)
    end

    @test eltype(Bup[1]) == eltype(expmΔτK)

    # initialize FermionGreensCalculator struct
    fgc_up = FermionGreensCalculator(Bup, β, Δτ, n_stab+1)
    fgc_dn = FermionGreensCalculator(Bdn, β, Δτ, n_stab+1)

    # calculate equal-time Green's function
    Gup = zeros(typeof(t), N, N)
    Gdn = zeros(typeof(t), N, N)
    logdetGup, sgndetGup = calculate_equaltime_greens!(Gup, fgc_up)
    logdetGdn, sgndetGdn = calculate_equaltime_greens!(Gdn, fgc_dn)

    # test that spin up equal-time Green's function is correct
    @test G ≈ Gup
    @test logdetG ≈ logdetGup
    @test sgndetG ≈ sgndetGup

    # test that spin down equal-time Green's function is correct
    @test G ≈ Gdn
    @test logdetG ≈ logdetGdn
    @test sgndetG ≈ sgndetGdn

    # initialize copy FermionGreensCalculator
    fgc = FermionGreensCalculator(fgc_up)
    @test typeof(fgc) <: FermionGreensCalculator

    # copy FermionGreensCalculator
    copyto!(fgc, fgc_dn)
    @test typeof(fgc) <: FermionGreensCalculator

    # resize FermionGreensCalculator struct
    logdetGup, sgndetGup = resize!(fgc_up, Gup, logdetGup, sgndetGup, Bup, n_stab)
    logdetGdn, sgnderGdn = resize!(fgc_dn, Gdn, logdetGdn, sgndetGdn, Bdn, n_stab)
    @test fgc_up.n_stab == n_stab
    @test fgc_dn.n_stab == n_stab
    @test logdetG ≈ logdetGup
    @test sgndetG ≈ sgndetGup
    @test logdetG ≈ logdetGdn
    @test sgndetG ≈ sgndetGdn

    # copy FermionGreensCalculator with resizing
    copyto!(fgc, fgc_up)
    @test fgc.n_stab == n_stab

    # Iterate over imaginary time τ=Δτ⋅l.
    @testset for l in fgc_up

        # Propagate Green's function matrix to current imaginary time G(l,l).
        propagate_equaltime_greens!(Gup, fgc_up, Bup)
        propagate_equaltime_greens!(Gdn, fgc_dn, Bdn)

        # LOCAL UPDATES OR EVALUATION OF DERIVATIVE OF FERMIONIC ACTION WOULD GO HERE

        # test that spin up equal-time Green's function is correct
        @test G ≈ Gup
        @test logdetG ≈ logdetGup
        @test sgndetG ≈ sgndetGup

        # test that spin down equal-time Green's function is correct
        @test G ≈ Gdn
        @test logdetG ≈ logdetGdn
        @test sgndetG ≈ sgndetGdn

        # Periodically re-calculate the Green's function matrix for numerical stability.
        # If not performing updates, but just evaluating the derivative of the action, then
        # set update_B̄=false to avoid wasting CPU time re-computing B_barₙ matrices.
        logdetGup, sgndetGup, δGup, δθup = stabilize_equaltime_greens!(Gup, logdetGup, sgndetGup, fgc_up, Bup, update_B̄=true)
        logdetGdn, sgndetGdn, δGdn, δθdn = stabilize_equaltime_greens!(Gdn, logdetGdn, sgndetGdn, fgc_dn, Bdn, update_B̄=true)

        # Keep up and down spin Green's functions synchronized as iterating over imaginary time.
        iterate(fgc_dn, fgc_up)
    end

    # Iterate over imaginary time τ=Δτ⋅l.
    @testset for l in fgc_up

        # Propagate Green's function matrix to current imaginary time G(l,l).
        propagate_equaltime_greens!(Gup, fgc_up, Bup)
        propagate_equaltime_greens!(Gdn, fgc_dn, Bdn)

        # LOCAL UPDATES OR EVALUATION OF DERIVATIVE OF FERMIONIC ACTION WOULD GO HERE

        # test that spin up equal-time Green's function is correct
        @test G ≈ Gup
        @test logdetG ≈ logdetGup
        @test sgndetG ≈ sgndetGup

        # test that spin down equal-time Green's function is correct
        @test G ≈ Gdn
        @test logdetG ≈ logdetGdn
        @test sgndetG ≈ sgndetGdn

        # Periodically re-calculate the Green's function matrix for numerical stability.
        # If not performing updates, but just evaluating the derivative of the action, then
        # set update_B̄=false to avoid wasting CPU time re-computing B_barₙ matrices.
        logdetGup, sgndetGup, δGup, δθup = stabilize_equaltime_greens!(Gup, logdetGup, sgndetGup, fgc_up, Bup, update_B̄=false)
        logdetGdn, sgndetGdn, δGdn, δθdn = stabilize_equaltime_greens!(Gdn, logdetGdn, sgndetGdn, fgc_dn, Bdn, update_B̄=false)

        # Keep up and down spin Green's functions synchronized as iterating over imaginary time.
        iterate(fgc_dn, fgc_up)
    end

    # initialize unequal-time Green's functions
    Gup_τ0 = similar(Gdn)
    Gup_0τ = similar(Gdn)
    Gup_ττ = similar(Gdn)
    Gdn_τ0 = similar(Gdn)
    Gdn_0τ = similar(Gdn)
    Gdn_ττ = similar(Gdn)
    initialize_unequaltime_greens!(Gup_τ0, Gup_0τ, Gup_ττ, Gup)
    initialize_unequaltime_greens!(Gdn_τ0, Gdn_0τ, Gdn_ττ, Gdn)

    # Iterate over imaginary time τ=Δτ⋅l.
    @testset for l in fgc_up

        # Propagate Green's function matrix to current imaginary time G(l,l).
        propagate_unequaltime_greens!(Gup_τ0, Gup_0τ, Gup_ττ, fgc_up, Bup)
        propagate_unequaltime_greens!(Gdn_τ0, Gdn_0τ, Gdn_ττ, fgc_dn, Bdn)

        # LOCAL UPDATES OR EVALUATION OF DERIVATIVE OF FERMIONIC ACTION WOULD GO HERE

        # test that spin up unequal-time Green's function is correct
        G_τ0 = @view G_ret[:,:,l+1]
        G_0τ = @view G_adv[:,:,l+1]
        @test G ≈ Gup_ττ
        @test G_τ0 ≈ Gup_τ0
        @test G_0τ ≈ Gup_0τ
        @test G ≈ Gdn_ττ
        @test G_τ0 ≈ Gdn_τ0
        @test G_0τ ≈ Gdn_0τ

        # Periodically re-calculate the Green's function matrix for numerical stability.
        # If not performing updates, but just evaluating the derivative of the action, then
        # set update_B̄=false to avoid wasting CPU time re-computing B_barₙ matrices.
        logdetGup, sgndetGup, δGup, δθup = stabilize_unequaltime_greens!(Gup_τ0, Gup_0τ, Gup_ττ, logdetGup, sgndetGup, fgc_up, Bup, update_B̄=false)
        logdetGdn, sgndetGdn, δGdn, δθdn = stabilize_unequaltime_greens!(Gdn_τ0, Gdn_0τ, Gdn_ττ, logdetGdn, sgndetGdn, fgc_dn, Bdn, update_B̄=false)

        # Keep up and down spin Green's functions synchronized as iterating over imaginary time.
        iterate(fgc_dn, fgc_up)
    end

    # initialize unequal-time Green's functions
    initialize_unequaltime_greens!(Gup_τ0, Gup_0τ, Gup_ττ, Gup)
    initialize_unequaltime_greens!(Gdn_τ0, Gdn_0τ, Gdn_ττ, Gdn)

    # Iterate over imaginary time τ=Δτ⋅l.
    @testset for l in fgc_up

        # Propagate Green's function matrix to current imaginary time G(l,l).
        propagate_unequaltime_greens!(Gup_τ0, Gup_0τ, Gup_ττ, fgc_up, Bup)
        propagate_unequaltime_greens!(Gdn_τ0, Gdn_0τ, Gdn_ττ, fgc_dn, Bdn)

        # LOCAL UPDATES OR EVALUATION OF DERIVATIVE OF FERMIONIC ACTION WOULD GO HERE

        # test that spin up unequal-time Green's function is correct
        G_τ0 = @view G_ret[:,:,l+1]
        G_0τ = @view G_adv[:,:,l+1]
        @test G ≈ Gup_ττ
        @test G_τ0 ≈ Gup_τ0
        @test G_0τ ≈ Gup_0τ
        @test G ≈ Gdn_ττ
        @test G_τ0 ≈ Gdn_τ0
        @test G_0τ ≈ Gdn_0τ

        # Periodically re-calculate the Green's function matrix for numerical stability.
        # If not performing updates, but just evaluating the derivative of the action, then
        # set update_B̄=false to avoid wasting CPU time re-computing B_barₙ matrices.
        logdetGup, sgndetGup, δGup, δθup = stabilize_unequaltime_greens!(Gup_τ0, Gup_0τ, Gup_ττ, logdetGup, sgndetGup, fgc_up, Bup, update_B̄=true)
        logdetGdn, sgndetGdn, δGdn, δθdn = stabilize_unequaltime_greens!(Gdn_τ0, Gdn_0τ, Gdn_ττ, logdetGdn, sgndetGdn, fgc_dn, Bdn, update_B̄=true)

        # Keep up and down spin Green's functions synchronized as iterating over imaginary time.
        iterate(fgc_dn, fgc_up)
    end


    # initialize unequal-time Green's functions
    Gup_00 = Gup
    Gdn_00 = Gdn
    initialize_unequaltime_greens!(Gup_τ0, Gup_0τ, Gup_ττ, Gup_00)
    initialize_unequaltime_greens!(Gdn_τ0, Gdn_0τ, Gdn_ττ, Gdn_00)

    # Iterate over imaginary time τ=Δτ⋅l.
    @testset for l in fgc_up

        # Propagate Green's function matrix to current imaginary time G(l,l).
        propagate_unequaltime_greens!(Gup_τ0, Gup_0τ, Gup_ττ, fgc_up, Bup)
        propagate_unequaltime_greens!(Gdn_τ0, Gdn_0τ, Gdn_ττ, fgc_dn, Bdn)

        # LOCAL UPDATES OR EVALUATION OF DERIVATIVE OF FERMIONIC ACTION WOULD GO HERE

        # test that spin up unequal-time Green's function is correct
        G_τ0 = @view G_ret[:,:,l+1]
        G_0τ = @view G_adv[:,:,l+1]
        @test G ≈ Gup_ττ
        @test G ≈ Gup_00
        @test G_τ0 ≈ Gup_τ0
        @test G_0τ ≈ Gup_0τ
        @test G ≈ Gdn_ττ
        @test G ≈ Gdn_00
        @test G_τ0 ≈ Gdn_τ0
        @test G_0τ ≈ Gdn_0τ

        # Periodically re-calculate the Green's function matrix for numerical stability.
        # If not performing updates, but just evaluating the derivative of the action, then
        # set update_B̄=false to avoid wasting CPU time re-computing B_barₙ matrices.
        logdetGup, sgndetGup, δGup, δθup = stabilize_unequaltime_greens!(Gup_τ0, Gup_0τ, Gup_ττ, Gup_00, logdetGup, sgndetGup, fgc_up, Bup, update_B̄=false)
        logdetGdn, sgndetGdn, δGdn, δθdn = stabilize_unequaltime_greens!(Gdn_τ0, Gdn_0τ, Gdn_ττ, Gdn_00, logdetGdn, sgndetGdn, fgc_dn, Bdn, update_B̄=false)

        # Keep up and down spin Green's functions synchronized as iterating over imaginary time.
        iterate(fgc_dn, fgc_up)
    end

    # initialize unequal-time Green's functions
    initialize_unequaltime_greens!(Gup_τ0, Gup_0τ, Gup_ττ, Gup_00)
    initialize_unequaltime_greens!(Gdn_τ0, Gdn_0τ, Gdn_ττ, Gdn_00)

    # Iterate over imaginary time τ=Δτ⋅l.
    @testset for l in fgc_up

        # Propagate Green's function matrix to current imaginary time G(l,l).
        propagate_unequaltime_greens!(Gup_τ0, Gup_0τ, Gup_ττ, fgc_up, Bup)
        propagate_unequaltime_greens!(Gdn_τ0, Gdn_0τ, Gdn_ττ, fgc_dn, Bdn)

        # LOCAL UPDATES OR EVALUATION OF DERIVATIVE OF FERMIONIC ACTION WOULD GO HERE

        # test that spin up unequal-time Green's function is correct
        G_τ0 = @view G_ret[:,:,l+1]
        G_0τ = @view G_adv[:,:,l+1]
        @test G ≈ Gup_ττ
        @test G ≈ Gup_00
        @test G_τ0 ≈ Gup_τ0
        @test G_0τ ≈ Gup_0τ
        @test G ≈ Gdn_ττ
        @test G ≈ Gdn_00
        @test G_τ0 ≈ Gdn_τ0
        @test G_0τ ≈ Gdn_0τ

        # Periodically re-calculate the Green's function matrix for numerical stability.
        # If not performing updates, but just evaluating the derivative of the action, then
        # set update_B̄=false to avoid wasting CPU time re-computing B_barₙ matrices.
        logdetGup, sgndetGup, δGup, δθup = stabilize_unequaltime_greens!(Gup_τ0, Gup_0τ, Gup_ττ, Gup_00, logdetGup, sgndetGup, fgc_up, Bup, update_B̄=false)
        logdetGdn, sgndetGdn, δGdn, δθdn = stabilize_unequaltime_greens!(Gdn_τ0, Gdn_0τ, Gdn_ττ, Gdn_00, logdetGdn, sgndetGdn, fgc_dn, Bdn, update_B̄=false)

        # Keep up and down spin Green's functions synchronized as iterating over imaginary time.
        iterate(fgc_dn, fgc_up)
    end

    # Regression test: with n_stab > Lτ there is a single stabilization interval that ends at
    # l = Lτ before reaching l′ = n_stab. G(β,β) computed at the end of a forward sweep must
    # reflect changes made to the propagators during that sweep, as happens with local updates.
    B_1int = [AsymExactPropagator(expnΔτV, expmΔτK, exppΔτK) for l in 1:Lτ]
    fgc_1int = FermionGreensCalculator(B_1int, β, Δτ, Lτ+5)
    @test fgc_1int.N_stab == 1
    G_1int = zeros(typeof(t), N, N)
    logdetG_1int, sgndetG_1int = calculate_equaltime_greens!(G_1int, fgc_1int)
    @test fgc_1int.forward && fgc_1int.l == 1

    # change the chemical potential in every propagator before the forward sweep
    μ′ = μ + 0.5
    V′ = fill(-μ′, N)
    ϵ′, U′ = eigen(K + Diagonal(V′))
    G_exact′, logdetG_exact′, sgndetG_exact′ = retarded_greens(0, β, ϵ′, U′)
    for B_l in B_1int
        copyto!(B_l, AsymExactPropagator(exp.(-Δτ*V′), expmΔτK, exppΔτK))
    end

    # forward sweep, where G(β,β) is recomputed from scratch at l = Lτ
    for l in fgc_1int
        propagate_equaltime_greens!(G_1int, fgc_1int, B_1int)
        logdetG_1int, sgndetG_1int, δG_1int, δθ_1int = stabilize_equaltime_greens!(
            G_1int, logdetG_1int, sgndetG_1int, fgc_1int, B_1int, update_B̄=true
        )
    end
    @test G_1int ≈ G_exact′
    @test logdetG_1int ≈ logdetG_exact′
    @test sgndetG_1int ≈ sgndetG_exact′

    # test local updates in double and single precision, using a single time slice
    # system where G = [I + B]⁻¹ so that the exact result can be computed directly
    for Tf in (Float64, Float32)
        Δτ_lu = Tf(Δτ)
        V_lu = Tf.(V)
        expmΔτK_lu = Tf.(exp(-Δτ*K))
        B_lu = AsymExactPropagator(exp.(-Δτ_lu*V_lu), expmΔτK_lu, Tf.(exp(+Δτ*K)))
        G_lu = inv(I + Diagonal(B_lu.expmΔτV) * expmΔτK_lu)
        logdetG_lu, sgndetG_lu = logabsdet(G_lu)

        # propose changing the on-site energy on one site
        i_lu = 3
        ΔV_lu = Tf(0.7)
        V′_lu = V_lu[i_lu] + ΔV_lu
        V_lu_new = copy(V_lu)
        V_lu_new[i_lu] = V′_lu
        G_lu_new = inv(I + Diagonal(exp.(-Δτ_lu*V_lu_new)) * expmΔτK_lu)
        logdetG_lu_new, sgndetG_lu_new = logabsdet(G_lu_new)
        R_lu_exact = sgndetG_lu/sgndetG_lu_new * exp(logdetG_lu - logdetG_lu_new)

        # determinant ratio from both methods
        R1_lu, Δ1_lu = local_update_det_ratio(G_lu, B_lu, V′_lu, i_lu, Δτ_lu)
        R2_lu, Δ2_lu = local_update_det_ratio(G_lu, ΔV_lu, i_lu, Δτ_lu)
        @test R1_lu isa Tf && Δ1_lu isa Tf
        @test R2_lu isa Tf && Δ2_lu isa Tf
        @test R1_lu ≈ R_lu_exact
        @test R2_lu ≈ R_lu_exact
        @test Δ1_lu ≈ Δ2_lu

        # accept the update
        u_lu = zeros(Tf, N)
        v_lu = zeros(Tf, N)
        logdetG_lu′, sgndetG_lu′ = local_update_greens!(
            G_lu, logdetG_lu, sgndetG_lu, B_lu, R1_lu, Δ1_lu, i_lu, u_lu, v_lu
        )
        @test G_lu ≈ G_lu_new
        @test logdetG_lu′ ≈ logdetG_lu_new
        @test sgndetG_lu′ ≈ sgndetG_lu_new
        @test B_lu.expmΔτV[i_lu] ≈ exp(-Δτ_lu*V′_lu)
    end

    # test size of propagators follows the AbstractMatrix convention
    @test size(B_sym_exact) == (N, N)
    @test size(B_sym_exact, 1) == N
    @test size(B_sym_exact, 2) == N
    @test size(B_sym_exact, 3) == 1
    @test_throws BoundsError size(B_sym_exact, 0)

    # test exp! in double and single precision, real and complex, using the default tolerance
    for Tm in (Float64, Float32, ComplexF64, ComplexF32)
        H_exp = Tm.(K)
        α_exp = real(Tm)(-Δτ)
        exppαH_exp = similar(H_exp)
        expmαH_exp = similar(H_exp)
        exp!(exppαH_exp, copy(H_exp), α_exp)
        @test exppαH_exp ≈ exp(α_exp*H_exp)
        exp!(exppαH_exp, expmαH_exp, copy(H_exp), α_exp)
        @test exppαH_exp ≈ exp(α_exp*H_exp)
        @test expmαH_exp ≈ exp(-α_exp*H_exp)
    end

    # test that starting a loop over a FermionGreensCalculator after a previous loop exited early throws
    B_brk = [AsymExactPropagator(expnΔτV, expmΔτK, exppΔτK) for l in 1:Lτ]
    fgc_brk = FermionGreensCalculator(B_brk, β, Δτ, n_stab)
    @test fgc_brk.forward && fgc_brk.l == 1
    for l in fgc_brk
        l == 5 && break
    end
    @test fgc_brk.forward && fgc_brk.l == 5
    @test_throws ArgumentError iterate(fgc_brk)
    # completed loops alternate between forward and reverse sweeps
    fgc_brk.l = 1
    slices_brk = Int[]
    for l in fgc_brk
        push!(slices_brk, l)
    end
    @test slices_brk == 1:Lτ
    @test !fgc_brk.forward && fgc_brk.l == Lτ
    empty!(slices_brk)
    for l in fgc_brk
        push!(slices_brk, l)
    end
    @test slices_brk == Lτ:-1:1
    @test fgc_brk.forward && fgc_brk.l == 1

    # test that generic iteration code yields Int time slices, while eltype still gives the matrix type
    @test eltype(fgc_brk) == eltype(expmΔτK)
    @test length(fgc_brk) == Lτ
    slices_collect = collect(fgc_brk)
    @test eltype(slices_collect) == Int
    @test slices_collect == 1:Lτ
    @test [l for l in fgc_brk] == Lτ:-1:1
    @test fgc_brk.forward && fgc_brk.l == 1

    # test that mul! with a checkerboard propagator does not allocate an N×N workspace matrix
    # when one is passed in as M
    alloc_mul_BC(A, B, C, M) = @allocated mul!(A, B, C, M = M)
    alloc_mul_CB(A, C, B, M) = @allocated mul!(A, C, B, M = M)
    A_alloc, M_alloc = similar(G), similar(G)
    for B in (B_sym_chkbrd, B_asym_chkbrd)
        alloc_mul_BC(A_alloc, B, G, M_alloc) # compile before measuring
        alloc_mul_CB(A_alloc, G, B, M_alloc)
        @test alloc_mul_BC(A_alloc, B, G, M_alloc) < sizeof(G)
        @test alloc_mul_CB(A_alloc, G, B, M_alloc) < sizeof(G)
        # check the products are still correct
        mul!(A_alloc, B, G, M = M_alloc)
        G′ = copy(G)
        lmul!(B, G′)
        @test A_alloc ≈ G′
        mul!(A_alloc, G, B, M = M_alloc)
        G′ = copy(G)
        rmul!(G′, B)
        @test A_alloc ≈ G′
    end

    # test rdiv! for the asymmetric exact and mixed propagators against the dense inverse,
    # for real and complex matrices
    B_asym_exact_dense = Diagonal(expnΔτV) * expmΔτK
    B_asym_mixed_dense = Diagonal(expnΔτV) * copyto!(zeros(N, N), expnΔτKc) * expnΔτKd
    for (B, B_dense) in ((B_asym_exact, B_asym_exact_dense), (B_asym_mixed, B_asym_mixed_dense))
        for G_rdiv in (copy(G), complex.(G, G))
            G′ = copy(G_rdiv)
            rdiv!(G′, B, M = similar(G_rdiv))
            @test G′ ≈ G_rdiv / B_dense
            G″ = similar(G_rdiv)
            rdiv!(G″, G_rdiv, B, M = similar(G_rdiv))
            @test G″ ≈ G_rdiv / B_dense
        end
    end

    # test that sweeps with partially_wrapped = true match sweeps that call partially_wrap_greens_reverse!
    # and partially_wrap_greens_forward! explicitly, for all propagator types, including local updates
    # and propagators whose hopping matrix varies with imaginary time
    # the element type of the exponentiated on-site energies is set by TV, so complex propagators can also be built
    function build_wrap_test_propagators(kind, sym, TV = Float64)
        B_wt = AbstractPropagator[]
        for l in 1:Lτ
            s_l = 1 + 0.1*sin(l) # scale hopping by time slice
            expnΔτV_l = TV.(exp.(-Δτ*(V .+ 0.2 .* sin.(l .+ (1:N)))))
            if kind == :exact && sym
                push!(B_wt, SymExactPropagator(expnΔτV_l, exp(-Δτ/2*s_l*K), exp(+Δτ/2*s_l*K)))
            elseif kind == :exact
                push!(B_wt, AsymExactPropagator(expnΔτV_l, exp(-Δτ*s_l*K), exp(+Δτ*s_l*K)))
            elseif kind == :chkbrd && sym
                push!(B_wt, SymChkbrdPropagator(expnΔτV_l, CheckerboardMatrix(nt_all, s_l*t_all, Δτ/2)))
            elseif kind == :chkbrd
                push!(B_wt, AsymChkbrdPropagator(expnΔτV_l, CheckerboardMatrix(nt_all, s_l*t_all, Δτ)))
            elseif kind == :mixed && sym
                push!(B_wt, SymMixedPropagator(
                    expnΔτV_l, CheckerboardMatrix(nt_nn, s_l*t_nn, Δτ/2),
                    exp(-Δτ/2*s_l*K_nnn), exp(+Δτ/2*s_l*K_nnn)
                ))
            else
                push!(B_wt, AsymMixedPropagator(
                    expnΔτV_l, CheckerboardMatrix(nt_nn, s_l*t_nn, Δτ),
                    exp(-Δτ*s_l*K_nnn), exp(+Δτ*s_l*K_nnn)
                ))
            end
        end
        return [B for B in B_wt] # narrow to concrete element type
    end

    @testset "partially wrapped sweeps: $kind, symmetric = $sym, n_stab = $n_stab_wt" for kind in (:exact, :chkbrd, :mixed), sym in (true, false), n_stab_wt in (4, Lτ+3)
        B_ref = build_wrap_test_propagators(kind, sym)
        B_wr = build_wrap_test_propagators(kind, sym)
        fgc_ref = FermionGreensCalculator(B_ref, β, Δτ, n_stab_wt)
        fgc_wr = FermionGreensCalculator(B_wr, β, Δτ, n_stab_wt)
        G_ref = zeros(N, N)
        G_wr = zeros(N, N)
        logdetG_ref, sgndetG_ref = calculate_equaltime_greens!(G_ref, fgc_ref)
        logdetG_wr, sgndetG_wr = calculate_equaltime_greens!(G_wr, fgc_wr)
        A_wt, u_wt, v_wt = zeros(N, N), zeros(N), zeros(N)
        max_err = 0.0
        max_δG_ref = 0.0
        max_δG_wr = 0.0
        # with n_stab > Lτ the Green's function is only stabilized at the end of each sweep,
        # so round-off accumulates over the whole sweep in both the reference and partially wrapped calculations
        tol_wt = n_stab_wt < Lτ ? 1e-8 : 1e-3
        # two sweeps, one forward and one reverse, followed by a third forward sweep
        for sweep in 1:3
            for l in fgc_ref
                # reference: propagate, then partially wrap explicitly
                propagate_equaltime_greens!(G_ref, fgc_ref, B_ref)
                partially_wrap_greens_reverse!(G_ref, B_ref[l], A_wt)
                # partially wrapped: propagate only
                propagate_equaltime_greens!(G_wr, fgc_wr, B_wr, partially_wrapped = true)
                max_err = max(max_err, maximum(abs, G_wr - G_ref))
                # perform a local update on both
                i = mod1(l + sweep, N)
                R_ref, Δ_ref = local_update_det_ratio(G_ref, 0.7, i, Δτ)
                R_wr, Δ_wr = local_update_det_ratio(G_wr, 0.7, i, Δτ)
                @test isapprox(R_wr, R_ref, rtol = tol_wt)
                logdetG_ref, sgndetG_ref = local_update_greens!(G_ref, logdetG_ref, sgndetG_ref, B_ref[l], R_ref, Δ_ref, i, u_wt, v_wt)
                logdetG_wr, sgndetG_wr = local_update_greens!(G_wr, logdetG_wr, sgndetG_wr, B_wr[l], R_wr, Δ_wr, i, u_wt, v_wt)
                # reference: undo the partial wrap explicitly, then stabilize
                partially_wrap_greens_forward!(G_ref, B_ref[l], A_wt)
                logdetG_ref, sgndetG_ref, δG_ref, δθ_ref = stabilize_equaltime_greens!(G_ref, logdetG_ref, sgndetG_ref, fgc_ref, B_ref)
                logdetG_wr, sgndetG_wr, δG_wr, δθ_wr = stabilize_equaltime_greens!(G_wr, logdetG_wr, sgndetG_wr, fgc_wr, B_wr, partially_wrapped = true)
                max_δG_ref = max(max_δG_ref, δG_ref)
                max_δG_wr = max(max_δG_wr, δG_wr)
                @test logdetG_wr ≈ logdetG_ref
                @test sgndetG_wr ≈ sgndetG_ref
                iterate(fgc_wr, fgc_ref)
            end
            # at the end of a sweep G is the regular Green's function in both cases
            @test G_wr ≈ G_ref
            @test fgc_wr.forward == fgc_ref.forward && fgc_wr.l == fgc_ref.l
        end
        @test max_err < tol_wt
        @test max_δG_wr < tol_wt
        # the partially wrapped calculation accumulates no more round-off error than the reference calculation
        @test max_δG_wr < 2*max_δG_ref + 1e-10
        # the partially wrapped sweeps give the same Green's function as computing it from scratch
        G_fresh = zeros(N, N)
        calculate_equaltime_greens!(G_fresh, FermionGreensCalculator(B_wr, β, Δτ, n_stab_wt), B_wr)
        @test G_wr ≈ G_fresh
    end

    # test that the partial wrapping functions and partially wrapped sweeps accept AbstractMatrix arguments, such as views
    for B in (B_sym_exact, B_asym_exact, B_sym_chkbrd, B_asym_chkbrd, B_sym_mixed, B_asym_mixed)
        G_mat = copy(G)
        G_big, M_big = zeros(N+1, N+1), zeros(N+1, N+1)
        G_view, M_view = view(G_big, 1:N, 1:N), view(M_big, 1:N, 1:N)
        copyto!(G_view, G)
        partially_wrap_greens_reverse!(G_mat, B)
        partially_wrap_greens_reverse!(G_view, B, M_view)
        @test G_view ≈ G_mat
        partially_wrap_greens_forward!(G_mat, B)
        partially_wrap_greens_forward!(G_view, B, M_view)
        @test G_view ≈ G_mat
        @test G_view ≈ G
    end
    B_view = build_wrap_test_propagators(:mixed, true)
    fgc_view = FermionGreensCalculator(B_view, β, Δτ, 4)
    G_view_big = zeros(N+1, N+1)
    G_view = view(G_view_big, 1:N, 1:N)
    logdetG_view, sgndetG_view = calculate_equaltime_greens!(G_view, fgc_view)
    G_view_start = copy(G_view)
    for l in fgc_view
        propagate_equaltime_greens!(G_view, fgc_view, B_view, partially_wrapped = true)
        logdetG_view, sgndetG_view, δG_view, δθ_view = stabilize_equaltime_greens!(
            G_view, logdetG_view, sgndetG_view, fgc_view, B_view, partially_wrapped = true
        )
        @test δG_view < 1e-8
    end
    @test G_view ≈ G_view_start

    # test that a real output matrix is rejected when the propagator is complex
    B_cmplx = AsymExactPropagator(complex.(expnΔτV), expmΔτK, exppΔτK)
    @test_throws AssertionError mul!(similar(G), B_cmplx, G, M = similar(G))
    @test_throws AssertionError mul!(similar(G), G, B_cmplx, M = similar(G))
    @test_throws AssertionError mul!(similar(G), B_sym_exact, complex.(G), M = similar(G))
    @test_throws AssertionError lmul!(B_cmplx, copy(G), M = similar(G))
    @test_throws AssertionError rmul!(copy(G), B_cmplx, M = similar(G))
    @test_throws AssertionError ldiv!(B_cmplx, copy(G), M = similar(G))
    @test_throws AssertionError rdiv!(copy(G), B_cmplx, M = similar(G))

    # The functions below measure memory allocations behind a function barrier, so that only allocations made by the
    # routines being tested are counted. Each routine is called once before measuring, so compilation is not counted.

    # allocations made by each of the propagator multiplication routines, given a workspace matrix M
    function propagator_allocations(B, A, C, M)
        mul!(A, B, C, M = M); mul!(A, C, B, M = M)
        lmul!(B, A, M = M); rmul!(A, B, M = M)
        ldiv!(B, A, M = M); ldiv!(A, B, C, M = M)
        rdiv!(A, B, M = M); rdiv!(A, C, B, M = M)
        partially_wrap_greens_forward!(A, B, M); partially_wrap_greens_reverse!(A, B, M)
        return (
            mul_BC = (@allocated mul!(A, B, C, M = M)),
            mul_CB = (@allocated mul!(A, C, B, M = M)),
            lmul = (@allocated lmul!(B, A, M = M)),
            rmul = (@allocated rmul!(A, B, M = M)),
            ldiv = (@allocated ldiv!(B, A, M = M)),
            ldiv_BC = (@allocated ldiv!(A, B, C, M = M)),
            rdiv = (@allocated rdiv!(A, B, M = M)),
            rdiv_CB = (@allocated rdiv!(A, C, B, M = M)),
            wrap_forward = (@allocated partially_wrap_greens_forward!(A, B, M)),
            wrap_reverse = (@allocated partially_wrap_greens_reverse!(A, B, M))
        )
    end

    # total allocations made by each equal-time Green's function routine over one sweep through imaginary time,
    # where a local update is performed on every time slice
    function equaltime_sweep_allocations!(G, logdetG, sgndetG, u, v, fgc, B, partially_wrapped)
        a = (propagate = 0, det_ratio = 0, local_update = 0, stabilize = 0)
        for l in fgc
            a_propagate = @allocated propagate_equaltime_greens!(G, fgc, B, partially_wrapped = partially_wrapped)
            i = mod1(l, size(G, 1))
            a_det_ratio = @allocated local_update_det_ratio(G, B[l], 0.1, i, Δτ)
            R, Δ = local_update_det_ratio(G, 0.1, i, Δτ)
            a_det_ratio += @allocated local_update_det_ratio(G, 0.1, i, Δτ)
            a_local_update = @allocated (logdetG, sgndetG) = local_update_greens!(G, logdetG, sgndetG, B[l], R, Δ, i, u, v)
            a_stabilize = @allocated (logdetG, sgndetG, δG, δθ) = stabilize_equaltime_greens!(
                G, logdetG, sgndetG, fgc, B, partially_wrapped = partially_wrapped
            )
            a = (
                propagate = a.propagate + a_propagate, det_ratio = a.det_ratio + a_det_ratio,
                local_update = a.local_update + a_local_update, stabilize = a.stabilize + a_stabilize
            )
        end
        return a, logdetG, sgndetG
    end

    # total allocations made by each unequal-time Green's function routine over one sweep through imaginary time
    function unequaltime_sweep_allocations!(Gτ0, G0τ, Gττ, G00, logdetG, sgndetG, fgc, B, with_G00)
        a = (initialize = (@allocated initialize_unequaltime_greens!(Gτ0, G0τ, Gττ, G00)), propagate = 0, stabilize = 0)
        for l in fgc
            a_propagate = @allocated propagate_unequaltime_greens!(Gτ0, G0τ, Gττ, fgc, B)
            if with_G00
                a_stabilize = @allocated (logdetG, sgndetG, δG, δθ) = stabilize_unequaltime_greens!(
                    Gτ0, G0τ, Gττ, G00, logdetG, sgndetG, fgc, B
                )
            else
                a_stabilize = @allocated (logdetG, sgndetG, δG, δθ) = stabilize_unequaltime_greens!(
                    Gτ0, G0τ, Gττ, logdetG, sgndetG, fgc, B
                )
            end
            a = (initialize = a.initialize, propagate = a.propagate + a_propagate, stabilize = a.stabilize + a_stabilize)
        end
        return a, logdetG, sgndetG
    end

    @testset "no allocations: $kind, symmetric = $sym, TV = $TV" for kind in (:exact, :chkbrd, :mixed), sym in (true, false), TV in (Float64, ComplexF64)

        B_na = build_wrap_test_propagators(kind, sym, TV)
        H = eltype(B_na[1])

        # propagator multiplication routines, for both real and complex matrices when the propagator is real
        for Tm in unique((H, complex(H)))
            A_na, C_na, M_na = Matrix{Tm}(I, N, N), Tm.(G), zeros(Tm, N, N)
            a = propagator_allocations(B_na[1], A_na, C_na, M_na)
            @test a == map(zero, a)
        end

        # equal-time Green's function routines, iterating over imaginary time with and without partial wrapping,
        # with n_stab both smaller and larger than Lτ
        @testset "equal-time, n_stab = $n_stab_na, partially_wrapped = $pw" for n_stab_na in (4, Lτ+3), pw in (false, true)
            fgc_na = FermionGreensCalculator(B_na, β, Δτ, n_stab_na)
            G_na = zeros(H, N, N)
            u_na, v_na = zeros(H, N), zeros(H, N)
            logdetG_na, sgndetG_na = calculate_equaltime_greens!(G_na, fgc_na)
            @test (@allocated calculate_equaltime_greens!(G_na, fgc_na)) == 0
            # two sweeps to compile, then measure a forward and a reverse sweep
            for sweep in 1:4
                a, logdetG_na, sgndetG_na = equaltime_sweep_allocations!(
                    G_na, logdetG_na, sgndetG_na, u_na, v_na, fgc_na, B_na, pw
                )
                if sweep > 2
                    @test a == map(zero, a)
                end
            end
            # recalculating the Green's function from scratch
            calculate_equaltime_greens!(G_na, fgc_na, B_na)
            @test (@allocated calculate_equaltime_greens!(G_na, fgc_na, B_na)) == 0
            # copying a FermionGreensCalculator
            fgc_na′ = FermionGreensCalculator(fgc_na)
            copyto!(fgc_na′, fgc_na)
            @test (@allocated copyto!(fgc_na′, fgc_na)) == 0
        end

        # unequal-time Green's function routines, with and without G(0,0) being updated
        @testset "unequal-time, with G00 = $with_G00" for with_G00 in (false, true)
            fgc_na = FermionGreensCalculator(B_na, β, Δτ, 4)
            G00_na = zeros(H, N, N)
            logdetG_na, sgndetG_na = calculate_equaltime_greens!(G00_na, fgc_na)
            Gτ0_na, G0τ_na, Gττ_na = similar(G00_na), similar(G00_na), similar(G00_na)
            for sweep in 1:4
                initialize_unequaltime_greens!(Gτ0_na, G0τ_na, Gττ_na, G00_na)
                a, logdetG_na, sgndetG_na = unequaltime_sweep_allocations!(
                    Gτ0_na, G0τ_na, Gττ_na, G00_na, logdetG_na, sgndetG_na, fgc_na, B_na, with_G00
                )
                if sweep > 2
                    @test a == map(zero, a)
                end
            end
        end
    end
end
