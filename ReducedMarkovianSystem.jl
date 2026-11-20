"""
    deformed_generator_reduced_markovian(H_m, H_p, L_A, γ; L_p = L_A)

Column-stacked deformed (two-sided) master equation of the reduced Markovian system,

    ρ̄̇ = -i(H_m ρ̄ - ρ̄ H_p) + γ(L_A ρ̄ L_p† - ½L_A†L_A ρ̄ - ½ρ̄ L_p†L_p),

as a sparse matrix. `L_p` is the jump operator acting from the right, which differs from `L_A`
when the estimated parameter also enters the jump operator.
`H_m = H_p` and `L_p = L_A` give the Lindblad Liouvillian with γ𝒟[L_A].
"""
function deformed_generator_reduced_markovian(
    H_m::AbstractMatrix,
    H_p::AbstractMatrix,
    L_A::AbstractMatrix,
    γ::Real;
    L_p::AbstractMatrix = L_A)

    dim_S = size(H_m, 1)
    id_S = sparse(I, dim_S, dim_S)

    # jump operators acting from the left and from the right
    L_loss   = sqrt(γ) * L_A
    L_loss_p = sqrt(γ) * L_p

    return sparse(
        -1im * kron(id_S, H_m)
        + 1im * kron(transpose(H_p), id_S)
        + kron(conj(L_loss_p), L_loss)
        - 0.5 * kron(id_S, L_loss'*L_loss)
        - 0.5 * kron(transpose(L_loss_p'*L_loss_p), id_S)
    )
end



############    Unraveling QFI      ############
"""
    unrav_QFI_HD_reduced_system_finiteEff(H_A, dH_A, L_A, psi0_A, Tfinal, γ; kwargs...)

Simulates the homodyne unraveling of the reduced Markovian system (decay rate `γ`) monitored with efficiency
`η ≤ 1` and returns the classical FI of the photocurrent together with the QFI of the
conditional state. The initial state is the pure state `psi0_A`.

# Keyword arguments
- `η = 1.0`: detection efficiency.
- `phase = 0.0`: homodyne angle Φ.
- `Ntraj`, `dt`, `N_returns`: as usual.

# Returns
    `(t_vec, FI, QFI)`.
"""
function unrav_QFI_HD_reduced_system_finiteEff(
    H_A::AbstractMatrix,
    dH_A::AbstractMatrix,
    L_A::AbstractMatrix,
    psi0_A::AbstractVector,
    Tfinal::Real,
    γ::Real;
    η::Real = 1.0,
    Ntraj::Int = 1000,
    dt::Float64 = 1e-4,
    phase::Float64 = 0.0,
    N_returns::Int = 300
    )

    return _unrav_QFI_HD_finiteEff(H_A, dH_A, [sqrt(γ) * L_A], psi0_A, Tfinal;
                                   η = [η], Ntraj = Ntraj, dt = dt, phase = [phase],
                                   N_returns = N_returns, desc = "Reduced HD finite-η trajectories")
end


"""
    unrav_QFI_HD_reduced_system(...)

Unit-efficiency analog of [`unrav_QFI_HD_reduced_system_finiteEff`](@ref). Simulates the unraveling
(homodyne measurement) for the reduced markovian system and calculates the classical FI of the trajectory
as well as the QFI of the conditional pure state.
"""
function unrav_QFI_HD_reduced_system(
    H_A::AbstractMatrix,
    dH_A::AbstractMatrix,
    L_A::AbstractMatrix,
    psi0_A::AbstractVector,
    Tfinal::Real,
    γ::Real;
    Ntraj::Int = 1000,
    dt::Float64 = 1e-4,
    phase::Float64 = 0.0,
    N_returns::Int = 300
    )

    return _unrav_QFI_HD(H_A, dH_A, [sqrt(γ) * L_A], psi0_A, Tfinal;
                         Ntraj = Ntraj, dt = dt, phase = [phase], N_returns = N_returns,
                         desc = "Reduced HD trajectories")
end



"""
    unrav_QFI_PD_reduced_system_finiteEff(H_A, dH_A, L_A, psi0_A, Tfinal, γ; kwargs...)

Photon-counting unraveling of the reduced Markovian system (decay rate `γ`) monitored with efficiency
`η ≤ 1`, propagating the conditional (mixed) density matrix. The undetected fraction
`(1-η)` contributes as unconditional dissipation.

# Returns
    `(t_vec, FI, QFI)`.
"""
function unrav_QFI_PD_reduced_system_finiteEff(
    H_A::AbstractMatrix,
    dH_A::AbstractMatrix,
    L_A::AbstractMatrix,
    psi0_A::AbstractVector,
    Tfinal::Real,
    γ::Real;
    η::Real = 1.0,
    Ntraj::Int = 1000,
    dt::Float64 = 1e-4,
    N_returns::Int = 300
    )

    return _unrav_QFI_PD_finiteEff(H_A, dH_A, [sqrt(γ) * L_A], psi0_A, Tfinal;
                                   η = [η], Ntraj = Ntraj, dt = dt, N_returns = N_returns,
                                   desc = "Reduced PD finite-η trajectories")
end



"""
    unrav_QFI_PD_reduced_system(H_A, dH_A, L_A, psi0_A, Tfinal, γ; kwargs...)

Unit-efficiency analog of [`unrav_QFI_PD_reduced_system_finiteEff`](@ref).
Simulates the photon-counting unraveling of the reduced Markovian system
(decay rate `γ`) via pure-state propagation and returns the classical FI of the detection
record together with the QFI of the conditional pure state.

# Returns
    `(t_vec, FI, QFI)`.
"""
function unrav_QFI_PD_reduced_system(
    H_A::AbstractMatrix,
    dH_A::AbstractMatrix,
    L_A::AbstractMatrix,
    psi0_A::AbstractVector,
    Tfinal::Real,
    γ::Real;
    Ntraj::Int = 1000,
    dt::Float64 = 1e-4,
    N_returns::Int = 300
    )

    return _unrav_QFI_PD(H_A, dH_A, [sqrt(γ) * L_A], psi0_A, Tfinal;
                         Ntraj = Ntraj, dt = dt, N_returns = N_returns,
                         desc = "Reduced PD trajectories")
end
