"""
    build_combined_system(H_A, L_A, N_fock, g, κ, ω; dH_A=nothing, liouvillian=false, H_A_right=H_A)

Everything needed for the Markovian embedding of "system ⊗ `M` independent damped pseudomodes",

    H_tot = H_A ⊗ 𝟙_C + Σⱼ ωⱼ aⱼ†aⱼ + Σⱼ gⱼ (L_A aⱼ† + L_A† aⱼ),     loss operators √κⱼ aⱼ,

on the space `system ⊗ C₁ ⊗ … ⊗ C_M`, every cavity truncated at `N_fock`. 
The mode-resolved parameters `g`, `κ`, `ω` are length-`M` vectors. 

# Keyword arguments
- `dH_A`: derivative `∂H_A/∂θ` of the system Hamiltonian with respect to the estimated
  parameter θ. Provides `dH_tot`.
- `liouvillian`: also build the column-stacked Liouvillian superoperator.
- `H_A_right`: system Hamiltonian acting from the right. The default `H_A_right = H_A` gives the Lindblad Liouvillian.
  `H_A_right ≠ H_A` gives the deformed generator of [`ultimate_QFI_combined_system`](@ref). It requires `liouvillian = true`.

# Returns
A `NamedTuple` with
- `M`, `dim_A`, `dim_C = N_fock^M`, `dim_tot = dim_A*dim_C`, `sub_dims = [dim_A, N_fock, …]`
- `id_A`, `id_C`: sparse identities on the system and on all cavities
- `A_ops[j] = 𝟙_A ⊗ aⱼ` and `L_loss[j] = √κⱼ 𝟙_A ⊗ aⱼ`
- `H_tot`, and `dH_tot = dH_A ⊗ 𝟙_C` (`nothing` without `dH_A`)
- `liouvillian`: the (deformed) generator above (`nothing` unless `liouvillian = true`)
"""
function build_combined_system(
    H_A::AbstractMatrix,
    L_A::AbstractMatrix,
    N_fock::Int,
    g::AbstractVector{<:Real},
    κ::AbstractVector{<:Real},
    ω::AbstractVector{<:Real};
    dH_A::Union{Nothing,AbstractMatrix} = nothing,
    liouvillian::Bool = false,
    H_A_right::AbstractMatrix = H_A)

    M = length(g)
    (length(κ) == M && length(ω) == M) ||
        throw(ArgumentError("g, κ and ω must all have the same length M = $M."))
    (H_A_right === H_A || liouvillian) ||
        throw(ArgumentError("H_A_right only enters the generator; set liouvillian = true."))

    dim_A = size(H_A, 1)
    id_A  = sparse(I, dim_A, dim_A)

    # Single-cavity bosonic annihilation operator
    a     = spdiagm(1 => sqrt.(1:N_fock-1))
    dim_C = N_fock^M
    id_C  = sparse(I, dim_C, dim_C)

    # Mode operators, Hamiltonian parts and loss operators on system ⊗ cavities, summed over modes
    A_ops  = Vector{SparseMatrixCSC{ComplexF64,Int}}(undef, M)
    H_cav  = spzeros(ComplexF64, dim_A*dim_C, dim_A*dim_C)
    H_int  = spzeros(ComplexF64, dim_A*dim_C, dim_A*dim_C)
    L_loss = Vector{SparseMatrixCSC{ComplexF64,Int}}(undef, M)
    for j = 1:M
        a_j    = _embed_cavity_op(a, N_fock, j, M)
        adag_j = sparse(a_j')
        A_ops[j]  = kron(id_A, a_j)
        H_cav    += kron(id_A, ω[j] * adag_j * a_j)
        H_int    += g[j] * (kron(L_A, adag_j) + kron(sparse(L_A'), a_j))
        L_loss[j] = kron(id_A, sqrt(κ[j]) * a_j)
    end

    dim_tot = dim_A * dim_C
    H_tot   = kron(H_A, id_C) + H_cav + H_int
    dH_tot  = dH_A === nothing ? nothing : kron(dH_A, id_C)

    # Column-stacking Liouvillian superoperator
    L_super = nothing
    if liouvillian
        id_tot = sparse(I, dim_tot, dim_tot)
        H_tot_right = H_A_right === H_A ? H_tot : kron(H_A_right, id_C) + H_cav + H_int

        # Dissipator summed over the independent pseudomode baths
        dissipator = spzeros(ComplexF64, dim_tot^2, dim_tot^2)
        for j = 1:M
            Lj  = L_loss[j]
            LdL = Lj' * Lj
            dissipator += kron(conj(Lj), Lj) -
                          0.5 * kron(id_tot, LdL) -
                          0.5 * kron(transpose(LdL), id_tot)
        end
        L_super = sparse(
            -1im * kron(id_tot, H_tot)
            + 1im * kron(transpose(H_tot_right), id_tot)
            + dissipator)
    end

    return (M = M, dim_A = dim_A, dim_C = dim_C, dim_tot = dim_tot,
            sub_dims = vcat(dim_A, fill(N_fock, M)), id_A = id_A, id_C = id_C,
            A_ops = A_ops, L_loss = L_loss, H_tot = H_tot, dH_tot = dH_tot,
            liouvillian = L_super)
end



############    Homodyne detection      ############
"""
    unrav_QFI_HD_combined_system_finiteEff(H_A, dH_A, L_A, psi0_A, Tfinal, N_fock, g, κ, ω; kwargs...)

Homodyne unraveling of system + `M` independent pseudomodes, each cavity monitored by its own homodyne detector with 
efficiency `ηⱼ`. The joint (system + all cavities) conditional state is generally mixed, its QFI and the 
optional reduced observables are computed by partial traces.

# Optional output flags
- `heom_benchmark`: QFI of the reduced system state (all cavities traced out).
- `save_cavity_QFI`: QFI of each reduced cavity state — `N_returns × M` matrix.
- `save_entang_entropy`: von Neumann entropy `S(ρ_cavityⱼ) = −tr(ρⱼ ln ρⱼ)` of each reduced
  cavity — `N_returns × M` matrix.

# Returns
    `(t_vec, FI, QFI[, QFI_S][, QFI_C][, Entropy])` — requested optional outputs appended
    in this order.
"""
function unrav_QFI_HD_combined_system_finiteEff(
    H_A::AbstractMatrix,
    dH_A::AbstractMatrix,
    L_A::AbstractMatrix,
    psi0_A::AbstractVector,
    Tfinal::Real,
    N_fock::Int,
    g::AbstractVector{<:Real},
    κ::AbstractVector{<:Real},
    ω::AbstractVector{<:Real};
    η::AbstractVector{<:Real} = ones(length(g)),
    Ntraj::Int = 1000,
    dt::Float64 = 1e-4,
    phase::AbstractVector{<:Real} = zeros(length(g)),
    N_returns::Int = 300,
    save_cavity_QFI::Bool = false,
    save_entang_entropy::Bool = false,
    heom_benchmark::Bool = false
    )

    M = length(g)
    (length(κ) == M && length(ω) == M && length(phase) == M && length(η) == M) ||
        throw(ArgumentError("g, κ, ω, phase and η must all have the same length M = $M."))

    # Hamiltonian and per-mode loss operators on system ⊗ cavities
    sys = build_combined_system(H_A, L_A, N_fock, g, κ, ω; dH_A = dH_A)

    # Initial combined state
    psi0_C = zeros(ComplexF64, sys.dim_C); psi0_C[1] = 1.0 + 0.0im
    psi0_tot = kron(psi0_A, psi0_C)

    return _unrav_QFI_HD_finiteEff(sys.H_tot, sys.dH_tot, sys.L_loss, psi0_tot, Tfinal;
                                   η = η, Ntraj = Ntraj, dt = dt, phase = phase, N_returns = N_returns,
                                   sub_dims = sys.sub_dims, save_cavity_QFI = save_cavity_QFI,
                                   save_entang_entropy = save_entang_entropy,
                                   heom_benchmark = heom_benchmark,
                                   desc = "Combined HD finite-η trajectories (M=$M)")
end



"""
    unrav_QFI_HD_combined_system(...)

Unit-efficiency analog of [`unrav_QFI_HD_combined_system`](@ref). Simulates the
homodyne unraveling for a system coupled to `M` independent pseudomodes and 
computes the classical FI of the joint photocurrent record together with the QFI 
of the conditional pure state of system + all cavities.

# Remarks
    The mode-resolved parameters are length-`M` vectors: `g` (couplings gⱼ), `κ` (decay
    rates κⱼ), `ω` (frequencies ωⱼ) and `phase` (homodyne angles Φⱼ).
    Every cavity is truncated at the same `N_fock` (cavity Hilbert space `N_fock^M`).

# Optional output flags
- `heom_benchmark`: also returns the QFI of the reduced system state (all cavities
  traced out).
- `save_cavity_QFI`: also returns the QFI of each reduced cavity state — an
  `N_returns × M` matrix (column `j` = cavity `j`, all other subsystems traced out).
- `save_entang_entropy`: also returns the entanglement entropy of each cavity vs. the rest
  (system + the other cavities) — an `N_returns × M` matrix (column `j` = cavity `j`).
- `save_occupation`: also returns the mean occupation number `⟨nⱼ⟩ = ⟨ψ|aⱼ†aⱼ|ψ⟩` of each
  pseudomode — an `N_returns × M` matrix (column `j` = cavity `j`), averaged over trajectories.
- `save_sys_occupation`: also returns the mean system occupation `⟨n_S⟩ = ⟨ψ|n_S ⊗ I_C|ψ⟩`
  as an `N_returns` vector (averaged over trajectories), where `n_S` is the system number
  operator given by `sys_number_op` (must be diagonal in the computational basis). The default
  `Diagonal(0:dim_A-1)` counts the system level index; for a qubit with amplitude damping pass
  `sys_number_op = Sz + I/2` (excited-state population).

# Returns
    `(t_vec, FI, QFI[, QFI_S][, QFI_C][, Entropy][, Occupation][, SysOccupation])` — only the
    requested optional outputs are appended, in this order.
"""
function unrav_QFI_HD_combined_system(
    H_A::AbstractMatrix,
    dH_A::AbstractMatrix,
    L_A::AbstractMatrix,
    psi0_A::AbstractVector,
    Tfinal::Real,
    N_fock::Int,
    g::AbstractVector{<:Real},
    κ::AbstractVector{<:Real},
    ω::AbstractVector{<:Real};
    Ntraj::Int = 1000,
    dt::Float64 = 1e-4,
    phase::AbstractVector{<:Real} = zeros(length(g)),
    N_returns::Int = 300,
    save_cavity_QFI::Bool = false,
    save_entang_entropy::Bool = false,
    heom_benchmark::Bool = false,
    save_occupation::Bool = false,
    save_sys_occupation::Bool = false,
    sys_number_op::AbstractMatrix = Diagonal(ComplexF64.(0:size(H_A, 1) - 1))
    )

    M = length(g)
    (length(κ) == M && length(ω) == M && length(phase) == M) ||
        throw(ArgumentError("g, κ, ω and phase must all have the same length M = $M."))

    # Hamiltonian and per-mode loss operators on system ⊗ cavities
    sys   = build_combined_system(H_A, L_A, N_fock, g, κ, ω; dH_A = dH_A)
    dim_A = sys.dim_A
    id_A  = sys.id_A
    id_C  = sys.id_C

    psi0_C = zeros(ComplexF64, sys.dim_C); psi0_C[1] = 1.0 + 0.0im
    psi0_tot = kron(psi0_A, psi0_C)

    # Per-mode occupation-number diagonals nⱼ = aⱼ†aⱼ on system ⊗ cavities.
    n_diags = [Float64[] for _ = 1:M]
    if save_occupation
        number_1 = spdiagm(0 => collect(0.0:(N_fock-1)))
        for j = 1:M
            n_full     = kron(id_A, _embed_cavity_op(number_1, N_fock, j, M))
            n_diags[j] = real.(diag(n_full))
        end
    end

    # System number-operator diagonal n_S ⊗ I_C on system ⊗ cavities
    n_sys_diag = Float64[]
    if save_sys_occupation
        size(sys_number_op) == (dim_A, dim_A) ||
            throw(ArgumentError("sys_number_op must be $dim_A × $dim_A (system Hilbert space)."))
        n_sys_diag = real.(diag(kron(sparse(sys_number_op), id_C)))
    end

    return _unrav_QFI_HD(sys.H_tot, sys.dH_tot, sys.L_loss, psi0_tot, Tfinal;
                         Ntraj = Ntraj, dt = dt, phase = phase, N_returns = N_returns,
                         sub_dims = sys.sub_dims, save_cavity_QFI = save_cavity_QFI,
                         save_entang_entropy = save_entang_entropy, heom_benchmark = heom_benchmark,
                         save_occupation = save_occupation, save_sys_occupation = save_sys_occupation,
                         n_diags = n_diags, n_sys_diag = n_sys_diag,
                         desc = "Combined system trajectories (M=$M)")
end



############    Photodetection      ############
"""
    unrav_QFI_PD_combined_system_finiteEff(H_A, dH_A, L_A, psi0_A, Tfinal, N_fock, g, κ, ω; kwargs...)

Photon-counting unraveling of system + `M` independent pseudomodes, each cavity leakage
monitored by its own photon counter with efficiency `ηⱼ`, propagating the conditional
(mixed) density matrix. Optional reduced observables are computed via `_partial_trace`.

# Optional output flags (same as the pure version)
- `heom_benchmark`, `save_cavity_QFI`, `save_entang_entropy`. As for the homodyne
  finite-efficiency version, the entropy is the local von Neumann entropy of each reduced
  cavity (the global state is mixed).

# Returns
    `(t_vec, FI, QFI[, QFI_S][, QFI_C][, Entropy])`.
"""
function unrav_QFI_PD_combined_system_finiteEff(
    H_A::AbstractMatrix,
    dH_A::AbstractMatrix,
    L_A::AbstractMatrix,
    psi0_A::AbstractVector,
    Tfinal::Real,
    N_fock::Int,
    g::AbstractVector{<:Real},
    κ::AbstractVector{<:Real},
    ω::AbstractVector{<:Real};
    η::AbstractVector{<:Real} = ones(length(g)),
    Ntraj::Int = 1000,
    dt::Float64 = 1e-4,
    N_returns::Int = 300,
    save_cavity_QFI::Bool = false,
    save_entang_entropy::Bool = false,
    heom_benchmark::Bool = false
    )

    M = length(g)
    (length(κ) == M && length(ω) == M && length(η) == M) ||
        throw(ArgumentError("g, κ, ω and η must all have the same length M = $M."))

    # Hamiltonian and per-mode loss operators on system ⊗ cavities
    sys = build_combined_system(H_A, L_A, N_fock, g, κ, ω; dH_A = dH_A)

    psi0_C = zeros(ComplexF64, sys.dim_C); psi0_C[1] = 1.0 + 0.0im
    psi0_tot = kron(psi0_A, psi0_C)

    return _unrav_QFI_PD_finiteEff(sys.H_tot, sys.dH_tot, sys.L_loss, psi0_tot, Tfinal;
                                   η = η, Ntraj = Ntraj, dt = dt, N_returns = N_returns,
                                   sub_dims = sys.sub_dims, save_cavity_QFI = save_cavity_QFI,
                                   save_entang_entropy = save_entang_entropy,
                                   heom_benchmark = heom_benchmark,
                                   desc = "Combined PD finite-η trajectories (M=$M)")
end




"""
    unrav_QFI_PD_combined_system(H_A, dH_A, L_A, psi0_A, Tfinal, N_fock, g, κ, ω; kwargs...)

Unit-efficiency analog of [`unrav_QFI_PD_combined_system`](@ref). Photon-counting unraveling
of system + `M` independent pseudomodes (each cavity leakage monitored by its own photon counter)
via pure-state propagation, returning the classical FI of the joint detection record and the QFI of the conditional
pure state of system + all cavities.


# Optional output flags (same as the homodyne version)
- `heom_benchmark`, `save_cavity_QFI`, `save_entang_entropy` as for the homodyne
  unit-efficiency version

# Returns
    `(t_vec, FI, QFI[, QFI_S][, QFI_C][, Entropy])`.
"""
function unrav_QFI_PD_combined_system(
    H_A::AbstractMatrix,
    dH_A::AbstractMatrix,
    L_A::AbstractMatrix,
    psi0_A::AbstractVector,
    Tfinal::Real,
    N_fock::Int,
    g::AbstractVector{<:Real},
    κ::AbstractVector{<:Real},
    ω::AbstractVector{<:Real};
    Ntraj::Int = 1000,
    dt::Float64 = 1e-4,
    N_returns::Int = 300,
    save_cavity_QFI::Bool = false,
    save_entang_entropy::Bool = false,
    heom_benchmark::Bool = false
    )

    M = length(g)
    (length(κ) == M && length(ω) == M) ||
        throw(ArgumentError("g, κ and ω must all have the same length M = $M."))

    # Hamiltonian and per-mode loss operators on system ⊗ cavities
    sys = build_combined_system(H_A, L_A, N_fock, g, κ, ω; dH_A = dH_A)

    psi0_C = zeros(ComplexF64, sys.dim_C); psi0_C[1] = 1.0 + 0.0im
    psi0_tot = kron(psi0_A, psi0_C)

    return _unrav_QFI_PD(sys.H_tot, sys.dH_tot, sys.L_loss, psi0_tot, Tfinal;
                         Ntraj = Ntraj, dt = dt, N_returns = N_returns,
                         sub_dims = sys.sub_dims, save_cavity_QFI = save_cavity_QFI,
                         save_entang_entropy = save_entang_entropy, heom_benchmark = heom_benchmark,
                         desc = "Combined PD trajectories (M=$M)")
end



"""
    bright_dark_dynamics_combined_system(H_A, L_A, rho0_S, times, N_fock, g, κ, ω; kwargs...)

Unconditional pseudomode dynamics resolved into the bright and
dark mode combinations. The observables are linear in `ρ`, so the 
trajectory average equals the unconditional evolution. 

# Keyword arguments
- `sys_number_op`: system observable reported as `n_sys` (default: the Fock-number diagonal
  `diag(0:dim_A-1)`).

# Returns
`(n_sys, n_modes, C_re, C_im, n_bright, n_dark)` with
- `n_sys`   : `⟨n_S⟩(t)`                                     — length `length(times)`
- `n_modes` : per-mode occupation `⟨nⱼ⟩(t)`                   — `(length(times) × M)`
- `C_re`, `C_im`: real/imaginary part of the mode correlation matrix `C_{jl} = ⟨aⱼ†a_l⟩`
                  — `(length(times) × M × M)`; the off-diagonal is the inter-mode coherence
                  that the per-mode occupations alone do not contain
- `n_bright`: `⟨B†B⟩(t) = ĝ' C ĝ`                             — length `length(times)`
- `n_dark`  : `Σⱼ⟨nⱼ⟩ − ⟨B†B⟩`, the population of the whole dark subspace
"""
function bright_dark_dynamics_combined_system(
    H_A::AbstractMatrix,
    L_A::AbstractMatrix,
    rho0_S::AbstractMatrix,
    times::AbstractVector,
    N_fock::Int,
    g::AbstractVector{<:Real},
    κ::AbstractVector{<:Real},
    ω::AbstractVector{<:Real};
    sys_number_op::AbstractMatrix = Diagonal(ComplexF64.(0:size(H_A, 1) - 1)),
    abstol::Real = 1e-10,
    reltol::Real = 1e-10)

    M = length(g)
    (length(κ) == M && length(ω) == M) ||
        throw(ArgumentError("g, κ and ω must all have the same length M = $M."))
    norm(g) > 0 || throw(ArgumentError("g must not be identically zero (bright mode undefined)."))

    dim_A = size(H_A, 1)
    size(sys_number_op) == (dim_A, dim_A) ||
        throw(ArgumentError("sys_number_op must be $dim_A × $dim_A (system Hilbert space)."))

    # Mode operators on system ⊗ cavities and the column-stacking Liouvillian
    sys         = build_combined_system(H_A, L_A, N_fock, g, κ, ω; liouvillian = true)
    dim_C       = sys.dim_C
    id_C        = sys.id_C
    dim_tot     = sys.dim_tot
    A_ops       = sys.A_ops
    liouvillian = sys.liouvillian

    # Initial state
    rho0_C = zeros(ComplexF64, dim_C, dim_C)
    rho0_C[1, 1] = 1.0
    rho0_vec = vec(kron(rho0_S, rho0_C))

    f!(du, u, p, t) = mul!(du, liouvillian, u)
    prob = ODEProblem(f!, rho0_vec, (times[1], times[end]))
    sol  = solve(prob, Tsit5(), abstol=abstol, reltol=reltol, saveat=times)

    # Observables: ⟨a_j†a_l⟩ = tr(aⱼ†a_l ρ) and ⟨n_S⟩ = tr(n_S⊗I_C ρ)
    corr_ops   = [sparse(A_ops[j]') * A_ops[l] for j = 1:M, l = 1:M]
    n_sys_op   = kron(sparse(sys_number_op), id_C)
    ghat       = collect(float.(g)) ./ norm(g)

    nt       = length(times)
    n_sys    = zeros(Float64, nt)
    n_modes  = zeros(Float64, nt, M)
    C_re     = zeros(Float64, nt, M, M)
    C_im     = zeros(Float64, nt, M, M)
    n_bright = zeros(Float64, nt)
    n_dark   = zeros(Float64, nt)

    for t_idx = 1:nt
        ρ = reshape(sol.u[t_idx], (dim_tot, dim_tot))
        n_sys[t_idx] = real(tr(n_sys_op * ρ))
        for j = 1:M, l = 1:M
            c = tr(corr_ops[j, l] * ρ)
            C_re[t_idx, j, l] = real(c)
            C_im[t_idx, j, l] = imag(c)
        end
        for j = 1:M
            n_modes[t_idx, j] = C_re[t_idx, j, j]
        end
        # Bright population ⟨B†B⟩ = ĝ' C ĝ, the dark subspace holds the rest.
        nb = 0.0
        for j = 1:M, l = 1:M
            nb += ghat[j] * ghat[l] * C_re[t_idx, j, l]
        end
        n_bright[t_idx] = nb
        n_dark[t_idx]   = sum(@view n_modes[t_idx, :]) - nb
    end

    return n_sys, n_modes, C_re, C_im, n_bright, n_dark
end
