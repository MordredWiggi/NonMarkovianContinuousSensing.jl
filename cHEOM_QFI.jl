"""
    (t, FI, QFI) = cHEOM_QFI_PD(...)

Simulates the conditioned cHEOM of a generic system coupled to `M` independent pseudomodes under
photon counting and computes the unraveling QFI
# Remarks
    The mode-resolved parameters are passed as length-`M` vectors: `g` (couplings gⱼ),
    `κ` (decay rates κⱼ), `ω` (frequencies ωⱼ) and `η` (detector efficiencies ηⱼ, default
    all 1).
# Returns
    `(t_vec, FI, QFI)` — time grid, classical FI, quantum FI (all vectors of
    length `num_return_points`), averaged over the trajectories that did not diverge
    (a diverging trajectory is reported with `@error` and left out).
"""
function cHEOM_QFI_PD(
    H_A::AbstractMatrix{ComplexF64},        # System Hamiltonian
    dH_A::AbstractMatrix{ComplexF64},       # ∂_λ H_A
    L::AbstractMatrix{ComplexF64},          # System coupling operator to the pseudomodes
    ρ0::AbstractMatrix{ComplexF64},         # Initial system density matrix
    Tfinal::Real,                           # Final time
    N_trunc::Int64,                         # Truncation depth (triangular trunc)
    g::AbstractVector{<:Real},              # Couplings gⱼ           (length M)
    κ::AbstractVector{<:Real},              # Decay rates κⱼ         (length M)
    ω::AbstractVector{<:Real};              # Frequencies ωⱼ         (length M)
    η::AbstractVector{<:Real} = ones(length(g)),  # Efficiencies ηⱼ  (length M)
    Ntraj::Int64 = 1000,                    # Number of trajectories
    dt::Float64 = 1e-5,                     # Euler timestep
    num_return_points::Int64 = 300          # Number of stored time points
    )

    M = length(g)
    M >= 1 || throw(ArgumentError("Need at least one pseudomode (length(g) ≥ 1)."))
    (length(κ) == M && length(ω) == M && length(η) == M) ||
        throw(ArgumentError("g, κ, ω and η must all have the same length M = $M."))
    N_trunc >= 1 || throw(ArgumentError("N_trunc must be ≥ 1."))

    dim  = size(H_A, 1)
    L_d  = L'
    twoM = 2M

    # Precompute hierarchy bookkeeping
    ados  = auxiliaryIndices(twoM, N_trunc)
    Nados = length(ados)

    index_map = Dict{Vector{Int}, Int}()
    for (i, k) in enumerate(ados)
        index_map[k] = i
    end

    # Neighbour tables
    up_n  = zeros(Int, Nados, M)   # (n+eⱼ, m)
    dn_n  = zeros(Int, Nados, M)   # (n-eⱼ, m)
    up_m  = zeros(Int, Nados, M)   # (n, m+eⱼ)
    dn_m  = zeros(Int, Nados, M)   # (n, m-eⱼ)
    up_nm = zeros(Int, Nados, M)   # (n+eⱼ, m+eⱼ)
    adj   = zeros(Int, Nados)      # (m, n)  adjoint partner
    n_idx = zeros(Int, Nados, M)   # nⱼ of each ADO
    m_idx = zeros(Int, Nados, M)   # mⱼ of each ADO
    decay_factor = zeros(ComplexF64, Nados)

    for (i, k) in enumerate(ados)
        for j = 1:M
            n_idx[i, j] = k[j]
            m_idx[i, j] = k[M+j]

            kk = copy(k); kk[j]   += 1; up_n[i, j] = get(index_map, kk, 0)
            kk = copy(k); kk[j]   -= 1; dn_n[i, j] = get(index_map, kk, 0)
            kk = copy(k); kk[M+j] += 1; up_m[i, j] = get(index_map, kk, 0)
            kk = copy(k); kk[M+j] -= 1; dn_m[i, j] = get(index_map, kk, 0)
            kk = copy(k); kk[j] += 1; kk[M+j] += 1; up_nm[i, j] = get(index_map, kk, 0)

            decay_factor[i] += κ[j] / 2 * (k[j] + k[M+j]) + 1im * ω[j] * (k[j] - k[M+j])
        end
        adj[i] = index_map[vcat(k[M+1:twoM], k[1:M])]
    end

    idx_00   = index_map[zeros(Int, twoM)]
    idx_ejej = [up_nm[idx_00, j] for j = 1:M]

    # Constant per-mode quantities
    g2     = [g[j]^2          for j = 1:M]
    κog2   = [κ[j] / g2[j]    for j = 1:M]
    ηκog2  = [η[j] * κog2[j]  for j = 1:M]

    Ntime = Int(floor(Tfinal / dt))
    save_steps = round.(Int, range(1, stop=Ntime, length=num_return_points))
    t_vec = save_steps .* dt

    progress_channel = RemoteChannel(() -> Channel{Bool}(Ntraj))
    progress_task = @async run_progress(progress_channel, Ntraj; desc="Trajectories HEOM PD multimode (M=$M)")

    trajectories_data = @distributed (vcat) for ktraj = 1:Ntraj

        # Flat hierarchy grids for ρ^(n,m) and τ^(n,m)
        ρ  = [zeros(ComplexF64, dim, dim) for _ = 1:Nados]
        τ  = [zeros(ComplexF64, dim, dim) for _ = 1:Nados]
        dρ = [zeros(ComplexF64, dim, dim) for _ = 1:Nados]
        dτ = [zeros(ComplexF64, dim, dim) for _ = 1:Nados]
        copy!(ρ[idx_00], ρ0)

        FisherT  = zeros(Float64, num_return_points)
        QFisherT = zeros(Float64, num_return_points)

        # Workspace matrices
        U_ρ  = zeros(ComplexF64, dim, dim)   # no-click drift for ρ
        U_τ  = zeros(ComplexF64, dim, dim)   # no-click drift for τ
        D_00 = zeros(ComplexF64, dim, dim)   # state-derivative operator at (0,0)
        tmp1 = zeros(ComplexF64, dim, dim)   # scratch for matrix products
        tmp2 = zeros(ComplexF64, dim, dim)   # scratch for matrix products

        # Per-mode detection rates
        Λ = zeros(Float64, M)

        save_idx = 1

        for jt = 1:Ntime
            # Per-mode detection rates Λⱼ and total click probability
            ΛΗsum = 0.0    # Σⱼ ηⱼΛⱼ  (used in the no-click drift)
            p_tot = 0.0    # Σⱼ ηⱼΛⱼ dt
            for j = 1:M
                iee  = idx_ejej[j]
                Λ[j] = iee != 0 ? max(κog2[j] * real(tr(ρ[iee])), 0.0) : 0.0
                ΛΗsum += η[j] * Λ[j]
                p_tot += η[j] * Λ[j] * dt
            end

            r = rand()
            if r < p_tot && p_tot > 1e-15
                # Photon detected, choose which mode
                jclick = M
                acc = 0.0
                for j = 1:M
                    acc += η[j] * Λ[j] * dt
                    if r < acc
                        jclick = j
                        break
                    end
                end
                prefactor = κog2[jclick] / Λ[jclick]

                for i = 1:Nados
                    iup = up_nm[i, jclick]
                    if iup != 0
                        @. dρ[i] = prefactor * ρ[iup]
                        @. dτ[i] = prefactor * τ[iup]
                    else
                        fill!(dρ[i], 0)
                        fill!(dτ[i], 0)
                    end
                end

                for i = 1:Nados
                    copy!(ρ[i], dρ[i])
                    copy!(τ[i], dτ[i])
                end

            else
                # No click, deterministic Euler step
                for i = 1:Nados
                    ρ_nm = ρ[i];  τ_nm = τ[i]
                    df   = decay_factor[i]

                    # -i[H_A, ·] and the pseudomode decay/frequency factor
                    mul!(tmp1, H_A, ρ_nm);  mul!(tmp2, ρ_nm, H_A)
                    @. U_ρ = -1im * (tmp1 - tmp2) - df * ρ_nm
                    mul!(tmp1, H_A, τ_nm);  mul!(tmp2, τ_nm, H_A)
                    @. U_τ = -1im * (tmp1 - tmp2) - df * τ_nm

                    # additional source term τ
                    mul!(tmp1, dH_A, ρ_nm);  mul!(tmp2, ρ_nm, dH_A)
                    @. U_τ -= 1im * (tmp1 - tmp2)

                    # no-click backaction Σⱼ ηⱼΛⱼ · ρ
                    @. U_ρ += ΛΗsum * ρ_nm
                    @. U_τ += ΛΗsum * τ_nm

                    # hierarchy coupling
                    for j = 1:M
                        nj = n_idx[i, j]
                        if nj > 0
                            gjn = g2[j] * nj
                            idn = dn_n[i, j]
                            mul!(tmp1, L, ρ[idn]);  @. U_ρ += gjn * tmp1
                            mul!(tmp1, L, τ[idn]);  @. U_τ += gjn * tmp1
                        end
                        mj = m_idx[i, j]
                        if mj > 0
                            gjm = g2[j] * mj
                            idm = dn_m[i, j]
                            mul!(tmp1, ρ[idm], L_d);  @. U_ρ += gjm * tmp1
                            mul!(tmp1, τ[idm], L_d);  @. U_τ += gjm * tmp1
                        end

                        iun = up_n[i, j]
                        if iun != 0
                            ρu = ρ[iun];  τu = τ[iun]
                            mul!(tmp1, ρu, L_d);  mul!(tmp2, L_d, ρu);  @. U_ρ += tmp1 - tmp2
                            mul!(tmp1, τu, L_d);  mul!(tmp2, L_d, τu);  @. U_τ += tmp1 - tmp2
                        end
                        ium = up_m[i, j]
                        if ium != 0
                            ρu = ρ[ium];  τu = τ[ium]
                            mul!(tmp1, L, ρu);  mul!(tmp2, ρu, L);  @. U_ρ += tmp1 - tmp2
                            mul!(tmp1, L, τu);  mul!(tmp2, τu, L);  @. U_τ += tmp1 - tmp2
                        end

                        # photon-counting term -ηⱼκⱼ/gⱼ² · ρ^(n+eⱼ,m+eⱼ)
                        iunm = up_nm[i, j]
                        if iunm != 0
                            @. U_ρ -= ηκog2[j] * ρ[iunm]
                            @. U_τ -= ηκog2[j] * τ[iunm]
                        end
                    end

                    @. dρ[i] = U_ρ * dt
                    @. dτ[i] = U_τ * dt
                end

                # Apply Euler step
                for i = 1:Nados
                    @. ρ[i] += dρ[i]
                    @. τ[i] += dτ[i]
                end
            end

            # Enforce cHEOM symmetry (X^(n,m))† = X^(m,n)
            for i = 1:Nados
                ia = adj[i]
                if ia == i
                    copy!(tmp1, ρ[i]);  @. ρ[i] = (tmp1 + tmp1') / 2
                    copy!(tmp2, τ[i]);  @. τ[i] = (tmp2 + tmp2') / 2
                elseif i < ia
                    copy!(tmp1, ρ[i]);  copy!(tmp2, ρ[ia])
                    @. ρ[i]  = (tmp1 + tmp2') / 2
                    @. ρ[ia] = (tmp2 + tmp1') / 2
                    copy!(tmp1, τ[i]);  copy!(tmp2, τ[ia])
                    @. τ[i]  = (tmp1 + tmp2') / 2
                    @. τ[ia] = (tmp2 + tmp1') / 2
                end
            end

            # renormalise Tr[ρ^(0,0)] = 1
            tr_ρ00 = tr(ρ[idx_00])
            if abs(tr_ρ00) < 1e-10 || !isfinite(abs(tr_ρ00))
                @error "Trajectory $ktraj diverged at time $(jt*dt) with tr(ρ^(0,0)) = $tr_ρ00. Filling remaining points with NaN. Reduce dt or increase truncation."
                FisherT[save_idx:end]  .= NaN
                QFisherT[save_idx:end] .= NaN
                break
            end
            for i = 1:Nados
                @. ρ[i] /= tr_ρ00
            end
            ρ_00 = ρ[idx_00]
            copy!(tmp1, ρ_00);  @. ρ_00 = (tmp1 + tmp1') / 2

            # Calculate FI and QFI at the current time step if it is a save point
            if save_idx <= num_return_points && jt == save_steps[save_idx]
                τ_00   = τ[idx_00]
                tr_τ00 = tr(τ_00)

                # classical FI of trajectory
                FisherT[save_idx] = real(tr_τ00)^2

                # State-derivative D^(0,0)
                @. D_00 = τ_00 - tr_τ00 * ρ_00
                copy!(tmp1, D_00);  @. D_00 = (tmp1 + tmp1') / 2

                # QFI for final strong measurement
                QFisherT[save_idx] = compute_QFI(ρ_00, D_00)
                save_idx += 1
            end
        end

        put!(progress_channel, true)
        [hcat(FisherT, QFisherT)]
    end
    wait(progress_task)

    final_FisherT  = zeros(Float64, num_return_points)
    final_QFisherT = zeros(Float64, num_return_points)
    vals_F  = zeros(Float64, Ntraj)
    vals_QF = zeros(Float64, Ntraj)

    for i = 1:num_return_points
        for ktraj = 1:Ntraj
            vals_F[ktraj]  = trajectories_data[ktraj][i, 1]
            vals_QF[ktraj] = trajectories_data[ktraj][i, 2]
        end
        final_FisherT[i]  = _mean_finite(vals_F)
        final_QFisherT[i] = _mean_finite(vals_QF)
    end

    return (t_vec, final_FisherT, final_QFisherT)
end





"""
    (t, FI, QFI) = cHEOM_QFI_HD(...)

Simulates the conditioned cHEOM of a generic system coupled to `M` independent pseudomodes under
homodyne detection and computes the classical FI of the photocurrent together with the
QFI of the conditional system state.
# Remarks:
    The mode-resolved parameters are passed as length-`M` vectors:
    `g` (couplings gⱼ), `κ` (decay rates κⱼ), `ω` (frequencies ωⱼ), `Φ` (homodyne angles Φⱼ)
    and `η` (detector efficiencies ηⱼ, default all 1). 
# Returns
    `(t_vec, FI, QFI)` — time grid, classical FI, quantum FI (all vectors of
    length `num_return_points`), averaged over the trajectories that did not diverge
    (a diverging trajectory is reported with `@error` and left out).
"""
function cHEOM_QFI_HD(
    H_A::AbstractMatrix{ComplexF64},        # System Hamiltonian
    dH_A::AbstractMatrix{ComplexF64},       # ∂_λ H_A
    L::AbstractMatrix{ComplexF64},          # System coupling operator to the pseudomodes
    ρ0::AbstractMatrix{ComplexF64},         # Initial system density matrix
    Tfinal::Real,                           # Final time
    N_trunc::Int64,                         # Truncation level (Σⱼ(nⱼ+mⱼ) ≤ N_trunc)
    g::AbstractVector{<:Real},              # Couplings gⱼ           (length M)
    κ::AbstractVector{<:Real},              # Decay rates κⱼ         (length M)
    ω::AbstractVector{<:Real},              # Frequencies ωⱼ         (length M)
    Φ::AbstractVector{<:Real};              # Homodyne angles Φⱼ     (length M)
    η::AbstractVector{<:Real} = ones(length(g)),  # Efficiencies ηⱼ  (length M)
    Ntraj::Int64 = 1000,                    # Number of trajectories
    dt::Float64 = 1e-5,                     # Time step for Euler-Maruyama
    num_return_points::Int64 = 300          # Number of stored time points
    )

    M = length(g)
    M >= 1 || throw(ArgumentError("Need at least one pseudomode (length(g) ≥ 1)."))
    (length(κ) == M && length(ω) == M && length(Φ) == M && length(η) == M) ||
        throw(ArgumentError("g, κ, ω, Φ and η must all have the same length M = $M."))
    N_trunc >= 1 || throw(ArgumentError("N_trunc must be ≥ 1."))

    dim  = size(H_A, 1)
    L_d  = L'
    twoM = 2M

    # Precompute hierarchy bookkeeping
    ados  = auxiliaryIndices(twoM, N_trunc)
    Nados = length(ados)

    index_map = Dict{Vector{Int}, Int}()
    for (i, k) in enumerate(ados)
        index_map[k] = i
    end

    # Neighbour tables
    up_n = zeros(Int, Nados, M)   # (n+eⱼ, m)
    dn_n = zeros(Int, Nados, M)   # (n-eⱼ, m)
    up_m = zeros(Int, Nados, M)   # (n, m+eⱼ)
    dn_m = zeros(Int, Nados, M)   # (n, m-eⱼ)
    adj  = zeros(Int, Nados)      # (m, n)  adjoint partner ((ρ^(n,m))† = ρ^(m,n))
    n_idx = zeros(Int, Nados, M)  # nⱼ of each ADO
    m_idx = zeros(Int, Nados, M)  # mⱼ of each ADO
    decay_factor = zeros(ComplexF64, Nados)

    for (i, k) in enumerate(ados)
        for j = 1:M
            n_idx[i, j] = k[j]
            m_idx[i, j] = k[M+j]

            kk = copy(k); kk[j]   += 1; up_n[i, j] = get(index_map, kk, 0)
            kk = copy(k); kk[j]   -= 1; dn_n[i, j] = get(index_map, kk, 0)
            kk = copy(k); kk[M+j] += 1; up_m[i, j] = get(index_map, kk, 0)
            kk = copy(k); kk[M+j] -= 1; dn_m[i, j] = get(index_map, kk, 0)

            decay_factor[i] += κ[j] / 2 * (k[j] + k[M+j]) + 1im * ω[j] * (k[j] - k[M+j])
        end
        adj[i] = index_map[vcat(k[M+1:twoM], k[1:M])]
    end

    idx_00  = index_map[zeros(Int, twoM)]
    idx_ej0 = [up_n[idx_00, j] for j = 1:M]   # index of (eⱼ, 0)
    idx_0ej = [up_m[idx_00, j] for j = 1:M]   # index of (0, eⱼ)

    # Constant per-mode quantities
    g2     = [g[j]^2            for j = 1:M]
    c_sqrt = [sqrt(η[j] * κ[j]) for j = 1:M]
    expiΦ  = [exp(1im * Φ[j])   for j = 1:M]
    expmiΦ = [exp(-1im * Φ[j])  for j = 1:M]
    prefj  = [1im * c_sqrt[j] / g[j] for j = 1:M]

    Ntime = Int(floor(Tfinal / dt))
    save_steps = round.(Int, range(1, stop=Ntime, length=num_return_points))
    t_vec = save_steps .* dt

    progress_channel = RemoteChannel(() -> Channel{Bool}(Ntraj))
    progress_task = @async run_progress(progress_channel, Ntraj; desc="Trajectories HEOM HD multimode (M=$M)")

    trajectories_data = @distributed (vcat) for ktraj = 1:Ntraj

        # Flat hierarchy grids for ρ^(n,m) and τ^(n,m)
        ρ  = [zeros(ComplexF64, dim, dim) for _ = 1:Nados]
        τ  = [zeros(ComplexF64, dim, dim) for _ = 1:Nados]
        dρ = [zeros(ComplexF64, dim, dim) for _ = 1:Nados]
        dτ = [zeros(ComplexF64, dim, dim) for _ = 1:Nados]
        copy!(ρ[idx_00], ρ0)

        FisherT  = zeros(Float64, num_return_points)
        QFisherT = zeros(Float64, num_return_points)

        # Workspace matrices
        U_ρ  = zeros(ComplexF64, dim, dim)   # deterministic drift for ρ
        U_τ  = zeros(ComplexF64, dim, dim)   # deterministic drift for τ
        S_ρ  = zeros(ComplexF64, dim, dim)   # Σⱼ stochastic backaction·dWⱼ for ρ
        S_τ  = zeros(ComplexF64, dim, dim)   # Σⱼ stochastic backaction·dWⱼ for τ
        D_00 = zeros(ComplexF64, dim, dim)   # state-derivative operator at (0⃗,0⃗)
        tmp1 = zeros(ComplexF64, dim, dim)   # scratch for matrix products
        tmp2 = zeros(ComplexF64, dim, dim)   # scratch for matrix products

        # Per-mode scratch
        dW        = zeros(Float64, M)
        O_exp     = zeros(Float64, M)        # ⟨X_{Φⱼ}⟩
        coef_up_n = zeros(ComplexF64, M)     # coefficient multiplying ρ^(n+eⱼ,m) in S
        coef_up_m = zeros(ComplexF64, M)     # coefficient multiplying ρ^(n,m+eⱼ) in S

        save_idx = 1

        for jt = 1:Ntime
            S_scalar = 0.0
            for j = 1:M
                ie = idx_ej0[j];  i0 = idx_0ej[j]
                t_e = ie != 0 ? tr(ρ[ie]) : zero(ComplexF64)
                t_0 = i0 != 0 ? tr(ρ[i0]) : zero(ComplexF64)
                O_exp[j] = real((expmiΦ[j] * t_e - expiΦ[j] * t_0) / (1im * g[j]))

                dW[j] = sqrt(dt) * randn()
                coef_up_m[j] =  dW[j] * prefj[j] * expiΦ[j]
                coef_up_n[j] = -dW[j] * prefj[j] * expmiΦ[j]
                S_scalar    -= c_sqrt[j] * O_exp[j] * dW[j]
            end

            # Deterministic drift U and stochastic backaction S for every ADO
            for i = 1:Nados
                ρ_nm = ρ[i];  τ_nm = τ[i]
                df   = decay_factor[i]

                # -i[H_A, ·] and the pseudomode decay/frequency factor
                mul!(tmp1, H_A, ρ_nm);  mul!(tmp2, ρ_nm, H_A)
                @. U_ρ = -1im * (tmp1 - tmp2) - df * ρ_nm
                mul!(tmp1, H_A, τ_nm);  mul!(tmp2, τ_nm, H_A)
                @. U_τ = -1im * (tmp1 - tmp2) - df * τ_nm

                # additionalsource term τ
                mul!(tmp1, dH_A, ρ_nm);  mul!(tmp2, ρ_nm, dH_A)
                @. U_τ -= 1im * (tmp1 - tmp2)

                # scalar part of the stochastic backaction (-Σⱼ √(ηⱼκⱼ)⟨X_{Φⱼ}⟩dWⱼ · ρ)
                @. S_ρ = S_scalar * ρ_nm
                @. S_τ = S_scalar * τ_nm

                # per-mode coupling (drift) and up-neighbour stochastic terms
                for j = 1:M
                    nj = n_idx[i, j]
                    if nj > 0
                        gjn = g2[j] * nj
                        idn = dn_n[i, j]
                        mul!(tmp1, L, ρ[idn]);  @. U_ρ += gjn * tmp1
                        mul!(tmp1, L, τ[idn]);  @. U_τ += gjn * tmp1
                    end
                    mj = m_idx[i, j]
                    if mj > 0
                        gjm = g2[j] * mj
                        idm = dn_m[i, j]
                        mul!(tmp1, ρ[idm], L_d);  @. U_ρ += gjm * tmp1
                        mul!(tmp1, τ[idm], L_d);  @. U_τ += gjm * tmp1
                    end

                    iun = up_n[i, j]
                    if iun != 0
                        ρu = ρ[iun];  τu = τ[iun]
                        mul!(tmp1, ρu, L_d);  mul!(tmp2, L_d, ρu);  @. U_ρ += tmp1 - tmp2
                        mul!(tmp1, τu, L_d);  mul!(tmp2, L_d, τu);  @. U_τ += tmp1 - tmp2
                        cn = coef_up_n[j]
                        @. S_ρ += cn * ρu
                        @. S_τ += cn * τu
                    end
                    ium = up_m[i, j]
                    if ium != 0
                        ρu = ρ[ium];  τu = τ[ium]
                        mul!(tmp1, L, ρu);  mul!(tmp2, ρu, L);  @. U_ρ += tmp1 - tmp2
                        mul!(tmp1, L, τu);  mul!(tmp2, τu, L);  @. U_τ += tmp1 - tmp2
                        cm = coef_up_m[j]
                        @. S_ρ += cm * ρu
                        @. S_τ += cm * τu
                    end
                end

                dρ_i = dρ[i];  dτ_i = dτ[i]
                @. dρ_i = U_ρ * dt + S_ρ
                @. dτ_i = U_τ * dt + S_τ
            end

            # Euler-Maruyama update
            for i = 1:Nados
                @. ρ[i] += dρ[i]
                @. τ[i] += dτ[i]
            end

            # Force cHEOM symmetry
            for i = 1:Nados
                ia = adj[i]
                if ia == i
                    copy!(tmp1, ρ[i]);  @. ρ[i] = (tmp1 + tmp1') / 2
                    copy!(tmp2, τ[i]);  @. τ[i] = (tmp2 + tmp2') / 2
                elseif i < ia
                    copy!(tmp1, ρ[i]);  copy!(tmp2, ρ[ia])
                    @. ρ[i]  = (tmp1 + tmp2') / 2
                    @. ρ[ia] = (tmp2 + tmp1') / 2
                    copy!(tmp1, τ[i]);  copy!(tmp2, τ[ia])
                    @. τ[i]  = (tmp1 + tmp2') / 2
                    @. τ[ia] = (tmp2 + tmp1') / 2
                end
            end

            # renormalise Tr[ρ^(0,0)] = 1
            tr_ρ00 = tr(ρ[idx_00])
            if abs(tr_ρ00) < 1e-10 || !isfinite(abs(tr_ρ00))
                @error "Trajectory $ktraj diverged at time $(jt*dt) with tr(ρ^(0,0)) = $tr_ρ00. Filling remaining points with NaN. Reduce dt or increase truncation."
                FisherT[save_idx:end]  .= NaN
                QFisherT[save_idx:end] .= NaN
                break
            end
            for i = 1:Nados
                @. ρ[i] /= tr_ρ00
            end
            ρ_00 = ρ[idx_00]
            copy!(tmp1, ρ_00);  @. ρ_00 = (tmp1 + tmp1') / 2

            # Calculate FI and QFI at the current time step if it is a save point
            if save_idx <= num_return_points && jt == save_steps[save_idx]
                τ_00   = τ[idx_00]
                tr_τ00 = tr(τ_00)

                # classical FI of trajectory
                FisherT[save_idx] = real(tr_τ00)^2

                # State-derivative operator D^(0,0)
                @. D_00 = τ_00 - tr_τ00 * ρ_00
                copy!(tmp1, D_00);  @. D_00 = (tmp1 + tmp1') / 2

                # QFI strong final measurement
                QFisherT[save_idx] = compute_QFI(ρ_00, D_00)
                save_idx += 1
            end
        end

        put!(progress_channel, true)
        [hcat(FisherT, QFisherT)]
    end
    wait(progress_task)


    final_FisherT  = zeros(Float64, num_return_points)
    final_QFisherT = zeros(Float64, num_return_points)

    vals_F  = zeros(Float64, Ntraj)
    vals_QF = zeros(Float64, Ntraj)

    for i = 1:num_return_points
        for ktraj = 1:Ntraj
            vals_F[ktraj]  = trajectories_data[ktraj][i, 1]
            vals_QF[ktraj] = trajectories_data[ktraj][i, 2]
        end

        final_FisherT[i]  = _mean_finite(vals_F)
        final_QFisherT[i] = _mean_finite(vals_QF)
    end

    return (t_vec, final_FisherT, final_QFisherT)
end