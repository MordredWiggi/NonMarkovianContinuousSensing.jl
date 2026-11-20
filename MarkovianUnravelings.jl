############    Markovian unraveling kernels      ############
# Trajectory kernels for the continuous monitoring of the Markovian master equation
#
#     ρ̇ = -i[H, ρ] + Σⱼ 𝒟[Ls[j]]ρ,
#
# for homodyne detection and photodetection, shared by the unravelings of the combined system (CombinedSystem.jl)
# and of the reduced Markovian system (ReducedMarkovianSystem.jl).
# For each detection scheme, there is a kernel for unit-efficiency detection (evolving pure states), 
# and one for finite-efficiency detection (evolving mixed states).


"""
    _unrav_QFI_HD_finiteEff(H, dH, Ls, ψ0, Tfinal; kwargs...)

Kernel of the finite-efficiency homodyne unravelings of the combined and the reduced Markovian system.
Starting from the pure state `ψ0`, the emission of every jump operator `Ls[j]` is
monitored by its own homodyne detector with efficiency `η[j]` and angle `phase[j]`.
"""
function _unrav_QFI_HD_finiteEff(
    H::AbstractMatrix,
    dH::AbstractMatrix,
    Ls::AbstractVector,
    ψ0::AbstractVector,
    Tfinal::Real;
    η::AbstractVector{<:Real},
    Ntraj::Int,
    dt::Float64,
    phase::AbstractVector{<:Real},
    N_returns::Int,
    sub_dims::AbstractVector{<:Integer} = [size(H, 1)],
    save_cavity_QFI::Bool = false,
    save_entang_entropy::Bool = false,
    heom_benchmark::Bool = false,
    desc::AbstractString = "HD finite-η trajectories"
    )

    M       = length(Ls)
    dim_tot = size(H, 1)

    H_dense  = Matrix(H)
    dH_dense = Matrix(dH)
    I_tot    = Matrix{ComplexF64}(I, dim_tot, dim_tot)

    # Per-mode dense operators and homodyne constants
    L_dense = [Matrix{ComplexF64}(Ls[j])  for j = 1:M]
    L_dag   = [Matrix{ComplexF64}(Ls[j]') for j = 1:M]
    exp_ip  = [exp(1im * phase[j])  for j = 1:M]
    exp_mip = [exp(-1im * phase[j]) for j = 1:M]
    O_op    = [exp_mip[j]*L_dense[j] + exp_ip[j]*L_dag[j] for j = 1:M]
    Lc      = [exp_mip[j]*L_dense[j] for j = 1:M]

    # Deterministic part of the Kraus operator
    L_dag_L_sum = zeros(ComplexF64, dim_tot, dim_tot)
    for j = 1:M
        L_dag_L_sum .+= L_dag[j] * L_dense[j]
    end
    deterministic_M = I_tot - 1im * H_dense * dt - 0.5 * L_dag_L_sum * dt
    dM = -1im * dH_dense * dt

    # Initial state
    ρ0_tot = Matrix{ComplexF64}(ψ0 * ψ0')

    Ntime = Int(floor(Tfinal/dt))
    save_steps = round.(Int, range(1, stop=Ntime, length=N_returns))
    t_vec = save_steps .* dt

    progress_channel = RemoteChannel(() -> Channel{Bool}(Ntraj))
    progress_task = @async run_progress(progress_channel, Ntraj; desc=desc)

    result = @distributed (+) for ktraj = 1:Ntraj
        ρ = copy(ρ0_tot)
        τ = zeros(ComplexF64, dim_tot, dim_tot)

        FisherT    = zeros(Float64, N_returns)
        QFisherT   = zeros(Float64, N_returns)
        QFisherT_S = zeros(Float64, N_returns)       # heom_benchmark
        QFisherT_C = zeros(Float64, N_returns, M)    # save_cavity_QFI
        EntropyT   = zeros(Float64, N_returns, M)    # save_entang_entropy

        M_op = similar(deterministic_M)

        save_idx = 1
        for jt = 1:Ntime
            # Kraus operator
            copyto!(M_op, deterministic_M)
            for j = 1:M
                dW = sqrt(dt) * randn()
                dJ = sqrt(η[j]) * real(tr(O_op[j] * ρ)) * dt + dW
                @. M_op += sqrt(η[j]) * Lc[j] * dJ
            end

            new_ρ = M_op * ρ * M_op'
            τ_new = M_op * τ * M_op' + M_op * ρ * dM' + dM * ρ * M_op'

            # Undetected fraction of each mode's emission
            for j = 1:M
                if η[j] < 1
                    new_ρ .+= (1 - η[j]) * dt * (L_dense[j] * ρ * L_dag[j])
                    τ_new .+= (1 - η[j]) * dt * (L_dense[j] * τ * L_dag[j])
                end
            end

            w = real(tr(new_ρ))
            ρ = new_ρ / w
            ρ = (ρ + ρ') / 2
            τ = τ_new / w

            if save_idx <= N_returns && jt == save_steps[save_idx]
                tr_τ = tr(τ)
                FisherT[save_idx] = real(tr_τ)^2

                D = τ - tr_τ * ρ
                D = (D + D') / 2
                QFisherT[save_idx] = compute_QFI(Matrix{ComplexF64}(ρ), Matrix{ComplexF64}(D))

                if heom_benchmark
                    ρ_S = _partial_trace(ρ, sub_dims, 1)
                    τ_S = _partial_trace(τ, sub_dims, 1)
                    D_S = τ_S - tr(τ_S) * ρ_S
                    D_S = (D_S + D_S') / 2
                    QFisherT_S[save_idx] = compute_QFI(ρ_S, D_S)
                end

                if save_cavity_QFI || save_entang_entropy
                    for j = 1:M
                        ρ_C = _partial_trace(ρ, sub_dims, 1 + j)
                        if save_cavity_QFI
                            τ_C = _partial_trace(τ, sub_dims, 1 + j)
                            D_C = τ_C - tr(τ_C) * ρ_C
                            D_C = (D_C + D_C') / 2
                            QFisherT_C[save_idx, j] = compute_QFI(ρ_C, D_C)
                        end
                        if save_entang_entropy
                            evals = max.(real.(eigvals(Hermitian(ρ_C))), 0.0)
                            s = sum(evals); s > 0 && (evals ./= s)
                            EntropyT[save_idx, j] = -sum(λ * log(λ) for λ in evals if λ > 1e-15)
                        end
                    end
                end
                save_idx += 1
            end
        end

        put!(progress_channel, true)
        cols = Any[FisherT, QFisherT]
        heom_benchmark      && push!(cols, QFisherT_S)
        save_cavity_QFI     && push!(cols, QFisherT_C)
        save_entang_entropy && push!(cols, EntropyT)
        hcat(cols...)
    end
    wait(progress_task)

    output = (t_vec, result[:, 1] / Ntraj, result[:, 2] / Ntraj)
    col_idx = 3
    if heom_benchmark
        output = (output..., result[:, col_idx] / Ntraj)
        col_idx += 1
    end
    if save_cavity_QFI
        output = (output..., result[:, col_idx:col_idx+M-1] / Ntraj)
        col_idx += M
    end
    if save_entang_entropy
        output = (output..., result[:, col_idx:col_idx+M-1] / Ntraj)
        col_idx += M
    end
    return output
end


"""
    _unrav_QFI_HD(H, dH, Ls, ψ0, Tfinal; kwargs...)

Kernel of the unit-efficiency homodyne unravelings of the combined and the reduced Markovian system.
Starting from the pure state `ψ0`, the emission of every jump operator `Ls[j]` is
monitored by its own homodyne detector with angle `phase[j]`.
"""
function _unrav_QFI_HD(
    H::AbstractMatrix,
    dH::AbstractMatrix,
    Ls::AbstractVector,
    ψ0::AbstractVector,
    Tfinal::Real;
    Ntraj::Int,
    dt::Float64,
    phase::AbstractVector{<:Real},
    N_returns::Int,
    sub_dims::AbstractVector{<:Integer} = [size(H, 1)],
    save_cavity_QFI::Bool = false,
    save_entang_entropy::Bool = false,
    heom_benchmark::Bool = false,
    save_occupation::Bool = false,
    save_sys_occupation::Bool = false,
    n_diags::AbstractVector = [Float64[] for _ = 1:length(Ls)],
    n_sys_diag::AbstractVector{<:Real} = Float64[],
    desc::AbstractString = "HD trajectories"
    )

    M       = length(Ls)
    dim_tot = size(H, 1)

    H_dense  = Matrix(H)
    dH_dense = Matrix(dH)
    I_tot    = Matrix(I, dim_tot, dim_tot)

    # Per-mode dense operators and homodyne constants
    L_dense = [Matrix(Ls[j])  for j = 1:M]
    L_dag   = [Matrix(Ls[j]') for j = 1:M]
    exp_ip  = [exp(1im * phase[j])  for j = 1:M]
    exp_mip = [exp(-1im * phase[j]) for j = 1:M]
    # Generalized quadrature Oⱼ = cⱼ e^{-iΦⱼ} + cⱼ† e^{iΦⱼ}
    L_term  = [exp_mip[j]*L_dense[j] + exp_ip[j]*L_dag[j] for j = 1:M]
    Lc      = [exp_mip[j]*L_dense[j] for j = 1:M]

    # Deterministic part of the Kraus operator
    L_dag_L_sum = zeros(ComplexF64, dim_tot, dim_tot)
    for j = 1:M
        L_dag_L_sum .+= L_dag[j] * L_dense[j]
    end
    deterministic_M = I_tot - 1im * H_dense * dt - 0.5 * L_dag_L_sum * dt
    dM = -1im * dH_dense * dt

    Ntime = Int(floor(Tfinal/dt))
    save_steps = round.(Int, range(1, stop=Ntime, length=N_returns))
    t_vec = save_steps .* dt

    progress_channel = RemoteChannel(() -> Channel{Bool}(Ntraj))
    progress_task = @async run_progress(progress_channel, Ntraj; desc=desc)

    result = @distributed (+) for ktraj = 1:Ntraj
        normalized_psi = copy(ψ0)
        phi = zero(ψ0)  # Derivative of the unnormalized state

        FisherT    = zeros(Float64, N_returns)
        QFisherT   = zeros(Float64, N_returns)
        QFisherT_S = zeros(Float64, N_returns)       # Only used if heom_benchmark
        QFisherT_C = zeros(Float64, N_returns, M)    # Only used if save_cavity_QFI (per cavity)
        EntropyT   = zeros(Float64, N_returns, M)    # Only used if save_entang_entropy (per cavity)
        OccupT     = zeros(Float64, N_returns, M)    # Only used if save_occupation (per cavity)
        SysOccupT  = zeros(Float64, N_returns)       # Only used if save_sys_occupation (system)

        M_op = similar(deterministic_M)

        save_idx = 1

        for jt = 1:Ntime
            # Kraus operator
            copyto!(M_op, deterministic_M)
            for j = 1:M
                dW = sqrt(dt) * randn()
                dJ = real(normalized_psi' * L_term[j] * normalized_psi) * dt + dW
                @. M_op += Lc[j] * dJ
            end

            new_psi = M_op * normalized_psi
            norm_psi = norm(new_psi)

            # Propagation of the derivative (phi)
            phi = (dM * normalized_psi + M_op * phi) / norm_psi

            normalized_psi = new_psi / norm_psi

            if save_idx <= N_returns && jt == save_steps[save_idx]
                # Classical FI of the joint photocurrent
                classical_fi_incr = real(normalized_psi' * phi + phi' * normalized_psi)
                FisherT[save_idx] = classical_fi_incr^2

                # QFI of the conditional composite state (system + all cavities)
                dpsi = phi - 0.5 * classical_fi_incr * normalized_psi
                QFisherT[save_idx] = 4 * real(dpsi' * dpsi + (dpsi' * normalized_psi)^2)

                # QFI of the conditional reduced system state (HEOM benchmark)
                if heom_benchmark
                    Ψ_S = _subsystem_factor(normalized_psi, sub_dims, 1)
                    Φ_S = _subsystem_factor(phi,            sub_dims, 1)
                    QFisherT_S[save_idx] = _reduced_QFI(Ψ_S, Φ_S)
                end

                # Per-cavity reduced QFI and/or entanglement entropy (cavity j ↔ subsystem 1+j)
                if save_cavity_QFI || save_entang_entropy
                    for j = 1:M
                        Ψ_C = _subsystem_factor(normalized_psi, sub_dims, 1 + j)
                        if save_cavity_QFI
                            Φ_C = _subsystem_factor(phi, sub_dims, 1 + j)
                            QFisherT_C[save_idx, j] = _reduced_QFI(Ψ_C, Φ_C)
                        end
                        if save_entang_entropy
                            # Singular values of the Schmidt factor
                            sv = svdvals(Ψ_C)
                            EntropyT[save_idx, j] = -sum(s^2 * log(s^2) for s in sv if s > 1e-15)
                        end
                    end
                end

                # Mean occupations from the diagonal number operators (per-mode ⟨nⱼ⟩ and system ⟨n_S⟩)
                if save_occupation || save_sys_occupation
                    p2 = abs2.(normalized_psi)
                    if save_occupation
                        for j = 1:M
                            OccupT[save_idx, j] = sum(p2 .* n_diags[j])
                        end
                    end
                    if save_sys_occupation
                        SysOccupT[save_idx] = sum(p2 .* n_sys_diag)
                    end
                end
                save_idx += 1
            end
        end

        put!(progress_channel, true)
        cols = Any[FisherT, QFisherT]
        heom_benchmark      && push!(cols, QFisherT_S)
        save_cavity_QFI     && push!(cols, QFisherT_C)
        save_entang_entropy && push!(cols, EntropyT)
        save_occupation     && push!(cols, OccupT)
        save_sys_occupation && push!(cols, SysOccupT)
        hcat(cols...)
    end
    wait(progress_task)

    output = (t_vec, result[:, 1] / Ntraj, result[:, 2] / Ntraj)
    col_idx = 3
    if heom_benchmark
        output = (output..., result[:, col_idx] / Ntraj)
        col_idx += 1
    end
    if save_cavity_QFI
        output = (output..., result[:, col_idx:col_idx+M-1] / Ntraj)
        col_idx += M
    end
    if save_entang_entropy
        output = (output..., result[:, col_idx:col_idx+M-1] / Ntraj)
        col_idx += M
    end
    if save_occupation
        output = (output..., result[:, col_idx:col_idx+M-1] / Ntraj)
        col_idx += M
    end
    if save_sys_occupation
        output = (output..., result[:, col_idx] / Ntraj)
        col_idx += 1
    end
    return output
end


"""
    _unrav_QFI_PD_finiteEff(H, dH, Ls, ψ0, Tfinal; kwargs...)

Kernel of the finite-efficiency photodetection unravelings of the combined and the reduced Markovian system.
Starting from the pure state `ψ0`, the emission of every jump operator `Ls[j]` is
monitored by its own photodetector with efficiency `η[j]`.
"""
function _unrav_QFI_PD_finiteEff(
    H::AbstractMatrix,
    dH::AbstractMatrix,
    Ls::AbstractVector,
    ψ0::AbstractVector,
    Tfinal::Real;
    η::AbstractVector{<:Real},
    Ntraj::Int,
    dt::Float64,
    N_returns::Int,
    sub_dims::AbstractVector{<:Integer} = [size(H, 1)],
    save_cavity_QFI::Bool = false,
    save_entang_entropy::Bool = false,
    heom_benchmark::Bool = false,
    desc::AbstractString = "PD finite-η trajectories"
    )

    M       = length(Ls)
    dim_tot = size(H, 1)

    H_dense  = Matrix(H)
    dH_dense = Matrix(dH)
    I_tot    = Matrix{ComplexF64}(I, dim_tot, dim_tot)

    L_dense = [Matrix{ComplexF64}(Ls[j])  for j = 1:M]
    L_dag   = [Matrix{ComplexF64}(Ls[j]') for j = 1:M]
    cdc     = [L_dag[j] * L_dense[j] for j = 1:M]   # Lⱼ†Lⱼ

    L_dag_L_sum = zeros(ComplexF64, dim_tot, dim_tot)
    for j = 1:M
        L_dag_L_sum .+= cdc[j]
    end
    M0  = I_tot - 1im * H_dense * dt - 0.5 * L_dag_L_sum * dt
    dM0 = -1im * dH_dense * dt

    ρ0_tot = Matrix{ComplexF64}(ψ0 * ψ0')

    Ntime = Int(floor(Tfinal/dt))
    save_steps = round.(Int, range(1, stop=Ntime, length=N_returns))
    t_vec = save_steps .* dt

    progress_channel = RemoteChannel(() -> Channel{Bool}(Ntraj))
    progress_task = @async run_progress(progress_channel, Ntraj; desc=desc)

    result = @distributed (+) for ktraj = 1:Ntraj
        ρ = copy(ρ0_tot)
        τ = zeros(ComplexF64, dim_tot, dim_tot)

        FisherT    = zeros(Float64, N_returns)
        QFisherT   = zeros(Float64, N_returns)
        QFisherT_S = zeros(Float64, N_returns)
        QFisherT_C = zeros(Float64, N_returns, M)
        EntropyT   = zeros(Float64, N_returns, M)

        p = zeros(Float64, M)

        save_idx = 1
        for jt = 1:Ntime
            p_tot = 0.0
            for j = 1:M
                p[j] = η[j] * real(tr(cdc[j] * ρ)) * dt
                p_tot += p[j]
            end

            r = rand()
            if r < p_tot && p_tot > 1e-15
                # a photon is detected, pick which mode clicked
                jc  = M
                acc = 0.0
                for j = 1:M
                    acc += p[j]
                    if r < acc
                        jc = j
                        break
                    end
                end
                new_ρ = L_dense[jc] * ρ * L_dag[jc]
                τ_new = L_dense[jc] * τ * L_dag[jc]
            else                                       
                # no click
                new_ρ = M0 * ρ * M0'
                τ_new = M0 * τ * M0' + M0 * ρ * dM0' + dM0 * ρ * M0'
                for j = 1:M
                    if η[j] < 1
                        new_ρ .+= (1 - η[j]) * dt * (L_dense[j] * ρ * L_dag[j])
                        τ_new .+= (1 - η[j]) * dt * (L_dense[j] * τ * L_dag[j])
                    end
                end
            end

            w = real(tr(new_ρ))
            ρ = new_ρ / w
            ρ = (ρ + ρ') / 2
            τ = τ_new / w

            if save_idx <= N_returns && jt == save_steps[save_idx]
                tr_τ = tr(τ)
                FisherT[save_idx] = real(tr_τ)^2

                D = τ - tr_τ * ρ
                D = (D + D') / 2
                QFisherT[save_idx] = compute_QFI(Matrix{ComplexF64}(ρ), Matrix{ComplexF64}(D))

                if heom_benchmark
                    ρ_S = _partial_trace(ρ, sub_dims, 1)
                    τ_S = _partial_trace(τ, sub_dims, 1)
                    D_S = τ_S - tr(τ_S) * ρ_S
                    D_S = (D_S + D_S') / 2
                    QFisherT_S[save_idx] = compute_QFI(ρ_S, D_S)
                end

                if save_cavity_QFI || save_entang_entropy
                    for j = 1:M
                        ρ_C = _partial_trace(ρ, sub_dims, 1 + j)
                        if save_cavity_QFI
                            τ_C = _partial_trace(τ, sub_dims, 1 + j)
                            D_C = τ_C - tr(τ_C) * ρ_C
                            D_C = (D_C + D_C') / 2
                            QFisherT_C[save_idx, j] = compute_QFI(ρ_C, D_C)
                        end
                        if save_entang_entropy
                            evals = max.(real.(eigvals(Hermitian(ρ_C))), 0.0)
                            s = sum(evals); s > 0 && (evals ./= s)
                            EntropyT[save_idx, j] = -sum(λ * log(λ) for λ in evals if λ > 1e-15)
                        end
                    end
                end
                save_idx += 1
            end
        end

        put!(progress_channel, true)
        cols = Any[FisherT, QFisherT]
        heom_benchmark      && push!(cols, QFisherT_S)
        save_cavity_QFI     && push!(cols, QFisherT_C)
        save_entang_entropy && push!(cols, EntropyT)
        hcat(cols...)
    end
    wait(progress_task)

    output = (t_vec, result[:, 1] / Ntraj, result[:, 2] / Ntraj)
    col_idx = 3
    if heom_benchmark
        output = (output..., result[:, col_idx] / Ntraj)
        col_idx += 1
    end
    if save_cavity_QFI
        output = (output..., result[:, col_idx:col_idx+M-1] / Ntraj)
        col_idx += M
    end
    if save_entang_entropy
        output = (output..., result[:, col_idx:col_idx+M-1] / Ntraj)
        col_idx += M
    end
    return output
end


"""
    _unrav_QFI_PD(H, dH, Ls, ψ0, Tfinal; kwargs...)

Kernel of the unit-efficiency photodetection unravelings of the combined and the reduced Markovian system.
Starting from the pure state `ψ0`, the emission of every jump operator `Ls[j]` is
monitored by its own photodetector with perfect efficiency.
"""
function _unrav_QFI_PD(
    H::AbstractMatrix,
    dH::AbstractMatrix,
    Ls::AbstractVector,
    ψ0::AbstractVector,
    Tfinal::Real;
    Ntraj::Int,
    dt::Float64,
    N_returns::Int,
    sub_dims::AbstractVector{<:Integer} = [size(H, 1)],
    save_cavity_QFI::Bool = false,
    save_entang_entropy::Bool = false,
    heom_benchmark::Bool = false,
    desc::AbstractString = "PD trajectories"
    )

    M       = length(Ls)
    dim_tot = size(H, 1)

    H_dense  = Matrix(H)
    dH_dense = Matrix(dH)
    I_tot    = Matrix{ComplexF64}(I, dim_tot, dim_tot)

    L_dense = [Matrix{ComplexF64}(Ls[j])  for j = 1:M]
    L_dag   = [Matrix{ComplexF64}(Ls[j]') for j = 1:M]
    cdc     = [L_dag[j] * L_dense[j] for j = 1:M]   # Lⱼ†Lⱼ

    L_dag_L_sum = zeros(ComplexF64, dim_tot, dim_tot)
    for j = 1:M
        L_dag_L_sum .+= cdc[j]
    end
    M0  = I_tot - 1im * H_dense * dt - 0.5 * L_dag_L_sum * dt
    dM0 = -1im * dH_dense * dt

    Ntime = Int(floor(Tfinal/dt))
    save_steps = round.(Int, range(1, stop=Ntime, length=N_returns))
    t_vec = save_steps .* dt

    progress_channel = RemoteChannel(() -> Channel{Bool}(Ntraj))
    progress_task = @async run_progress(progress_channel, Ntraj; desc=desc)

    result = @distributed (+) for ktraj = 1:Ntraj
        ψ = Vector{ComplexF64}(copy(ψ0))
        φ = zeros(ComplexF64, dim_tot)

        FisherT    = zeros(Float64, N_returns)
        QFisherT   = zeros(Float64, N_returns)
        QFisherT_S = zeros(Float64, N_returns)
        QFisherT_C = zeros(Float64, N_returns, M)
        EntropyT   = zeros(Float64, N_returns, M)

        p = zeros(Float64, M)

        save_idx = 1
        for jt = 1:Ntime
            p_tot = 0.0
            for j = 1:M
                p[j] = real(ψ' * cdc[j] * ψ) * dt
                p_tot += p[j]
            end

            r = rand()
            if r < p_tot && p_tot > 1e-15
                # a photon is detected, pick which mode clicked
                jc  = M
                acc = 0.0
                for j = 1:M
                    acc += p[j]
                    if r < acc
                        jc = j
                        break
                    end
                end
                new_ψ  = L_dense[jc] * ψ
                norm_ψ = norm(new_ψ)
                φ = (L_dense[jc] * φ) / norm_ψ
                ψ = new_ψ / norm_ψ
            else                                 
                # no click
                new_ψ  = M0 * ψ
                norm_ψ = norm(new_ψ)
                φ = (dM0 * ψ + M0 * φ) / norm_ψ
                ψ = new_ψ / norm_ψ
            end

            if save_idx <= N_returns && jt == save_steps[save_idx]
                classical_fi_incr = real(ψ' * φ + φ' * ψ)
                FisherT[save_idx] = classical_fi_incr^2
                dψ = φ - 0.5 * classical_fi_incr * ψ
                QFisherT[save_idx] = 4 * real(dψ' * dψ + (dψ' * ψ)^2)

                if heom_benchmark
                    Ψ_S = _subsystem_factor(ψ, sub_dims, 1)
                    Φ_S = _subsystem_factor(φ, sub_dims, 1)
                    QFisherT_S[save_idx] = _reduced_QFI(Ψ_S, Φ_S)
                end

                if save_cavity_QFI || save_entang_entropy
                    for j = 1:M
                        Ψ_C = _subsystem_factor(ψ, sub_dims, 1 + j)
                        if save_cavity_QFI
                            Φ_C = _subsystem_factor(φ, sub_dims, 1 + j)
                            QFisherT_C[save_idx, j] = _reduced_QFI(Ψ_C, Φ_C)
                        end
                        if save_entang_entropy
                            sv = svdvals(Ψ_C)
                            EntropyT[save_idx, j] = -sum(s^2 * log(s^2) for s in sv if s > 1e-15)
                        end
                    end
                end
                save_idx += 1
            end
        end

        put!(progress_channel, true)
        cols = Any[FisherT, QFisherT]
        heom_benchmark      && push!(cols, QFisherT_S)
        save_cavity_QFI     && push!(cols, QFisherT_C)
        save_entang_entropy && push!(cols, EntropyT)
        hcat(cols...)
    end
    wait(progress_task)

    output = (t_vec, result[:, 1] / Ntraj, result[:, 2] / Ntraj)
    col_idx = 3
    if heom_benchmark
        output = (output..., result[:, col_idx] / Ntraj)
        col_idx += 1
    end
    if save_cavity_QFI
        output = (output..., result[:, col_idx:col_idx+M-1] / Ntraj)
        col_idx += M
    end
    if save_entang_entropy
        output = (output..., result[:, col_idx:col_idx+M-1] / Ntraj)
        col_idx += M
    end
    return output
end
