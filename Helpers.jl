"""
Calculate the Quantum Fisher Information (QFI) for a given density matrix ρ 
and a state-derivative operator D according to 
QFI = 2 * sum_{λ_i, λ_j} |<i|D|j>|^2 / (λ_i + λ_j) 
where λ_i are the eigenvalues of ρ and |i> are the corresponding eigenvectors. 
This corresponds to the QFI of a strong measurement on the state ρ.
"""
function compute_QFI(ρ::AbstractMatrix{ComplexF64}, D::AbstractMatrix{ComplexF64})
    evals, evecs = eigen(Hermitian(ρ))

    # Ensure eigenvalues are non-negative and normalized to sum to 1
    evals = max.(real.(evals), 0.0)
    evals ./= sum(evals)

    D_rot = evecs' * D * evecs

    qfi = 0.0
    for i in eachindex(evals), j in eachindex(evals)
        denom = evals[i] + evals[j]
        denom > 1e-12 && (qfi += 2.0 * abs2(D_rot[i, j]) / denom)
    end
    return qfi
end


"""
    _mean_finite(vals)

Mean over the trajectories that did not diverge (diverged ones carry NaN), NaN if all diverged.
"""
function _mean_finite(vals::AbstractVector{<:Real})
    finite = filter(!isnan, vals)
    return isempty(finite) ? NaN : sum(finite) / length(finite)
end


"""
    _partial_trace(A, sub_dims, keep)

Partial trace of the operator `A` (size `prod(sub_dims) × prod(sub_dims)`) over every
subsystem except `keep`. `sub_dims` lists the subsystem dimensions in `kron` order. 
Returns the reduced operator on subsystem `keep` as a dense `Matrix{ComplexF64}`.
"""
function _partial_trace(A::AbstractMatrix, sub_dims::AbstractVector{<:Integer}, keep::Int)
    n    = length(sub_dims)
    dims = collect(Int, sub_dims)

    # Strides for kron ordering: subsystem 1 outermost.
    stride = ones(Int, n)
    for s = n-1:-1:1
        stride[s] = stride[s+1] * dims[s+1]
    end

    dk  = dims[keep]
    env = [s for s = 1:n if s != keep]          # subsystems being traced out
    envdims = Tuple(dims[env])

    ρk = zeros(ComplexF64, dk, dk)
    for a = 0:dk-1, b = 0:dk-1
        acc = zero(ComplexF64)
        for ecart in CartesianIndices(envdims)
            Irow = a * stride[keep]
            Icol = b * stride[keep]
            for (k, s) in enumerate(env)
                e = ecart[k] - 1
                Irow += e * stride[s]
                Icol += e * stride[s]
            end
            acc += A[Irow+1, Icol+1]
        end
        ρk[a+1, b+1] = acc
    end
    return ρk
end


"""
    _embed_cavity_op(op, N_fock, j, M)

Embed a single-cavity operator `op` (size `N_fock × N_fock`) into the `M`-cavity tensor
space `C₁ ⊗ … ⊗ C_M` (every cavity truncated at `N_fock`), acting non-trivially only on
cavity `j`. Returns a sparse operator of dimension `N_fock^M`. The cavity ordering follows
the `kron` convention `C₁ ⊗ … ⊗ C_M`.
"""
function _embed_cavity_op(op::AbstractMatrix, N_fock::Int, j::Int, M::Int)
    left  = sparse(I, N_fock^(j-1), N_fock^(j-1))
    right = sparse(I, N_fock^(M-j), N_fock^(M-j))
    return kron(left, kron(sparse(op), right))
end


"""
    _subsystem_factor(psi, sub_dims, keep)

Reshape the composite pure state `psi` so that subsystem `keep` becomes the row index and
all remaining subsystems are collapsed into the column index, i.e. return the matrix `Ψ`
with `Ψ[a, r] = ⟨a, r|ψ⟩`. `sub_dims` lists the subsystem dimensions in `kron` order. 
The reduced density matrix of subsystem `keep` is then `Ψ Ψ†`, and its singular values are 
the Schmidt coefficients of the bipartition `keep | rest`.
"""
function _subsystem_factor(psi::AbstractVector, sub_dims::AbstractVector{<:Integer}, keep::Int)
    ncomp = length(sub_dims)
    T     = reshape(psi, reverse(sub_dims)...)   # Julia axis 1 = fastest = sub_dims[end]
    ax    = ncomp - keep + 1                      # axis of `keep` in the reversed tensor
    perm  = vcat(ax, setdiff(1:ncomp, ax))        # bring `keep` axis to the front
    Tp    = permutedims(T, perm)
    return reshape(Tp, sub_dims[keep], :)
end


"""
    _reduced_QFI(Ψ, Φ)

QFI of a reduced subsystem from the Schmidt factors of the conditional state `ψ` and its
parameter-derivative `φ`.
Builds the reduced state `ρ = Ψ Ψ†`, the reduced state-derivative
`τ = Φ Ψ† + Ψ Φ†`, the state-derivative operator `D = τ - tr(τ) ρ`, and returns the QFI.
"""
function _reduced_QFI(Ψ::AbstractMatrix{ComplexF64}, Φ::AbstractMatrix{ComplexF64})
    ρ = Ψ * Ψ'
    ρ = (ρ + ρ') / 2
    τ = Φ * Ψ' + Ψ * Φ'
    τ = (τ + τ') / 2
    D = τ - real(tr(τ)) * ρ
    D = (D + D') / 2
    return compute_QFI(Matrix{ComplexF64}(ρ), Matrix{ComplexF64}(D))
end


"""
    unconditional_QFI_HEOM(H_A, dH_A, L, ρ0, times, N_trunc, g, κ, ω)

Unconditional QFI of the reduced system state, i.e. the η = 0 limit of [`cHEOM_QFI_HD`](@ref),
from the deterministic HEOM. The state hierarchy ρ^(n,m) and its derivative τ^(n,m) are propagated
via the HEOM Liouvillian of `BuildHEOM`, using an adaptive solver instead of fixed Euler steps.
# Returns
    `QFI` — vector of length `length(times)`.
"""
function unconditional_QFI_HEOM(
    H_A::AbstractMatrix,
    dH_A::AbstractMatrix,
    L::AbstractMatrix,
    ρ0::AbstractMatrix,
    times::AbstractVector,
    N_trunc::Int,
    g::AbstractVector{<:Real},
    κ::AbstractVector{<:Real},
    ω::AbstractVector{<:Real})

    dim = size(H_A, 1)
    L_HEOM = BuildHEOM(H_A, ω, κ, g, L, N_trunc)
    n = size(L_HEOM, 1)

    # ∂_λℒ acts as -i[∂_λH_A, ·] on every ADO (row stacking)
    Id = spdiagm(0 => ones(ComplexF64, dim))
    dH_sp = sparse(ComplexF64.(dH_A))
    dH_comm = -im * (kron(dH_sp, Id) - kron(Id, sparse(transpose(dH_sp))))
    dL_HEOM = kron(spdiagm(0 => ones(ComplexF64, n ÷ dim^2)), dH_comm)
    gen = [L_HEOM spzeros(ComplexF64, n, n); dL_HEOM L_HEOM]

    # Initial hierarchy: ρ^(0⃗,0⃗) = ρ0 (row stacking), all ADOs and τ⃗ zero
    u0 = zeros(ComplexF64, 2n)
    u0[1:dim^2] = vec(transpose(ρ0))

    function f!(du, u, p, t)
        mul!(du, gen, u)
    end

    prob = ODEProblem(f!, u0, (0.0, times[end]))
    sol  = solve(prob, Tsit5(), abstol=1e-10, reltol=1e-10, saveat=times)

    QFI = zeros(Float64, length(times))
    for t_idx in eachindex(times)
        u = sol.u[t_idx]
        ρ = Matrix{ComplexF64}(transpose(reshape(u[1:dim^2], dim, dim)))
        τ = Matrix{ComplexF64}(transpose(reshape(u[n+1:n+dim^2], dim, dim)))
        ρ = (ρ + ρ') / 2
        τ = (τ + τ') / 2
        D = τ - real(tr(τ)) * ρ
        QFI[t_idx] = compute_QFI(ρ, (D + D') / 2)
    end
    return QFI
end


"""
Worker for HEOM hierarchy depth convergence check via unconditional QFI.
Returns the unconditional QFI over time as convergence metric, on the same time grid as
`cHEOM_QFI_HD(...; dt, num_return_points)`.
Last argument is N_trunc (appended by check_HEOM_convergence).
"""
function unconditional_QFI_worker(H_A, dH_A, L, ρ0, Tfinal, g, κ, ω, dt, num_return_points, N_trunc)
    # Handle single and multimode cases
    gv = collect(g isa Number ? [g] : g)
    κv = collect(κ isa Number ? [κ] : κ)
    ωv = collect(ω isa Number ? [ω] : ω)

    # Time grid of cHEOM_QFI_HD
    Ntime = Int(floor(Tfinal / dt))
    times = round.(Int, range(1, stop=Ntime, length=num_return_points)) .* dt

    return unconditional_QFI_HEOM(H_A, dH_A, L, ρ0, times, N_trunc, gv, κv, ωv)
end

"""
Worker for boson truncation convergence check via the ultimate QFI.
Returns the ultimate QFI over time as convergence metric.
Last argument is N_fock (appended by check_HEOM_convergence).
"""
function ultimate_QFI_worker(H_m, H_p, L_A, rho0_S, times, g, κ, ω, dp, N_fock)
    # Handle single and multimode cases
    gv = collect(g isa Number ? [g] : g)
    κv = collect(κ isa Number ? [κ] : κ)
    ωv = collect(ω isa Number ? [ω] : ω)

    QFI = ultimate_QFI_combined_system(H_m, H_p, L_A, rho0_S, times, N_fock, gv, κv, ωv, dp)
    return QFI
end

"""
Worker for HEOM hierarchy depth convergence check via the ultimate QFI from the deformed HEOM.
Returns the ultimate QFI over time as convergence metric.
Last argument is N_trunc (appended by check_HEOM_convergence).
"""
function ultimate_QFI_HEOM_worker(H_m, H_p, L_A, rho0_S, times, g, κ, ω, dp, N_trunc)
    # Handle single and multimode cases
    gv = collect(g isa Number ? [g] : g)
    κv = collect(κ isa Number ? [κ] : κ)
    ωv = collect(ω isa Number ? [ω] : ω)

    QFI = ultimate_QFI_HEOM(H_m, H_p, L_A, rho0_S, times, N_trunc, gv, κv, ωv, dp)
    return QFI
end


function run_progress(channel, total; desc::AbstractString="Progress",
                      dt::Real = parse(Float64, get(ENV, "PROGRESS_DT", "30")))
    io = stdout
    statusfile = get(ENV, "PROGRESS_STATUS", "")
    write_status(msg) = isempty(statusfile) ? nothing :
        (try; open(f -> println(f, msg), statusfile, "w"); catch; end)

    onCluster = haskey(ENV, "SLURM_JOB_ID") 
    if !onCluster
        p = Progress(total; desc=string(desc, ": "), showspeed=true, output=io)
        for _ in 1:total
            take!(channel)
            next!(p)
        end
    else
        # format a duration in seconds as "HhMMm" (e.g. 3665s -> "1h01m"); NaN/Inf -> "  n/a"
        fmt_hm(s) = (isnan(s) || isinf(s)) ? "  n/a" :
                    @sprintf("%dh%02dm", floor(Int, s / 3600), floor(Int, mod(s, 3600) / 60))
        done = 0; t0 = time(); tlast = t0
        @printf(io, "[%s] start: %d trajectories\n", desc, total); flush(io)
        for _ in 1:total
            take!(channel); done += 1
            now = time()
            if now - tlast >= dt || done == total
                el = now - t0
                rate = el > 0 ? done / el : 0.0
                eta = rate > 0 ? (total - done) / rate : NaN
                msg = @sprintf("[%s] %d/%d (%5.1f%%)  elapsed %s  %6.2f traj/s  eta %s",
                               desc, done, total, 100done/total, fmt_hm(el), rate, fmt_hm(eta))
                println(io, msg); flush(io)
                write_status(msg)
                tlast = now
            end
        end
    end
end
