############    Ultimate QFI as a function of time Q̄(t)      ############

"""
    ultimate_QFI_HEOM(H_m, H_p, L_A, rho0_S, times, N_trunc, g, κ, ω, dp)

Computes the ultimate QFI as a function of time via the
finite-difference deformed HEOM.
# Returns
    `fisher_ultimate` — the ultimate QFI, a vector of length `length(times)`.
"""
function ultimate_QFI_HEOM(
    H_m::AbstractMatrix,
    H_p::AbstractMatrix,
    L_A::AbstractMatrix,
    rho0_S::AbstractMatrix,
    times::AbstractVector,
    N_trunc::Int,
    g::AbstractVector{<:Real},
    κ::AbstractVector{<:Real},
    ω::AbstractVector{<:Real},
    dp::Real;
    ode_kwargs...)

    deformed_gen_mp = BuildHEOM(H_m, ω, κ, g, L_A, N_trunc; H_right = H_p)

    # Initial state ρ^(0,0) = rho0_S (row stacking), all ADOs zero
    dim_S = size(H_m, 1)
    rho0_vec = zeros(ComplexF64, size(deformed_gen_mp, 1))
    rho0_vec[1:dim_S^2] = vec(transpose(rho0_S))

    return ultimate_QFI_from_generator_over_time(deformed_gen_mp, rho0_vec, times, dp, dim_S; ode_kwargs...)
end



"""
    ultimate_QFI_combined_system(H_m, H_p, L_A, rho0_S, times, N_fock, g, κ, ω, dp)

Computes the ultimate QFI as a function of time for the combined system (system + `M` pseudomodes)
via the finite-difference deformed master equation.
# Returns
    `fisher_ultimate` — the ultimate QFI, a vector of length `length(times)`.
"""
function ultimate_QFI_combined_system(
    H_m::AbstractMatrix,
    H_p::AbstractMatrix,
    L_A::AbstractMatrix,
    rho0_S::AbstractMatrix,
    times::AbstractVector,
    N_fock::Int,
    g::AbstractVector{<:Real},
    κ::AbstractVector{<:Real},
    ω::AbstractVector{<:Real},
    dp::Real)

    # Deformed generator: ρ̇ = -i H_m ρ + i ρ H_p + 𝒟ρ
    sys_mp = build_combined_system(H_m, L_A, N_fock, g, κ, ω; liouvillian = true, H_A_right = H_p)
    dim_C   = sys_mp.dim_C
    dim_tot = sys_mp.dim_tot
    deformed_gen_mp = sys_mp.liouvillian

    # Initial state: system in rho0_S, all cavities in vacuum
    rho0_C = zeros(ComplexF64, dim_C, dim_C)
    rho0_C[1, 1] = 1.0
    rho0_tot = kron(rho0_S, rho0_C)
    rho0_vec = vec(rho0_tot)

    return ultimate_QFI_from_generator_over_time(deformed_gen_mp, rho0_vec, times, dp, dim_tot)
end


"""
    ultimate_QFI_reduced_markovian_system(H_m, H_p, L_A, rho0_S, times, γ, dp; ode_kwargs...)

Computes the ultimate QFI of the reduced markovian system using the finite-difference method
from the deformed master equation.
"""
function ultimate_QFI_reduced_markovian_system(
    H_m::AbstractMatrix,
    H_p::AbstractMatrix,
    L_A::AbstractMatrix,
    rho0_S::AbstractMatrix,
    times::AbstractVector,
    γ::Real,
    dp::Real;
    ode_kwargs...)

    dim_S = size(H_m, 1)
    deformed_gen_mp = deformed_generator_reduced_markovian(H_m, H_p, L_A, γ)
    rho0_vec = vec(rho0_S)

    return ultimate_QFI_from_generator_over_time(deformed_gen_mp, rho0_vec, times, dp, dim_S; ode_kwargs...)
end



"""
    ultimate_QFI_from_generator_over_time(deformed_gen, u0, times, dp, dim)

Ultimate QFI from a finite-difference deformed generator, shared by all ultimate-QFI functions.
`deformed_gen` propagates the two-sided operator ρ̄ , starting from the vectorized initial state
`u0`. Its trace is the overlap of the global (system + environment) states,
`Θ = Tr ρ̄ = ⟨Ψ(θ + dp/2)|Ψ(θ - dp/2)⟩`, and

    QFI = -8 ln|Θ| / dp² + O(dp²).

The trace is taken over the leading `dim × dim` block of the state vector (its first `dim²`
entries), which serves both the column-stacked Lindblad generators (whole vector) and the
row-stacked HEOM (system block ρ̄ ^(0⃗,0⃗)).
The keywords `alg`, `abstol`, `reltol` select the ODE solver.
# Returns
    `fisher_ultimate` — the ultimate QFI, a vector of length `length(times)`.
"""
function ultimate_QFI_from_generator_over_time(
    deformed_gen::AbstractMatrix,
    u0::AbstractVector,
    times::AbstractVector,
    dp::Real,
    dim::Int;
    alg = Tsit5(),
    abstol::Real = 1e-10,
    reltol::Real = 1e-10)

    function f!(du, u, p, t)
        mul!(du, deformed_gen, u)
    end

    prob = ODEProblem(f!, u0, (times[1], times[end]))
    sol  = solve(prob, alg, abstol=abstol, reltol=reltol, saveat=times, save_idxs=1:(dim+1):dim^2)

    fisher_ultimate = zeros(Float64, length(times))
    for t_idx in eachindex(times)
        tr_mp = sum(sol.u[t_idx])
        fisher_ultimate[t_idx] = -8 * log(abs(tr_mp)) / dp^2
    end

    return fisher_ultimate
end




############    Asymptotic rate of the ultimate QFI      ############

"""
    ultimate_QFI_rate_HEOM(H, dH, L_A, g, κ, ω; kwargs...)

Asymptotic rate r̄ of the ultimate QFI from the leading eigenvalue of the deformed HEOM generator.
At every depth, [`ultimate_QFI_rate`](@ref) is evaluated on the deformed HEOM generator, with dp set from
the r̄ of the previous depth.

The hierarchy depth starts at `depth0` and grows in steps of `depth_step` until r̄ changes by less
than `rtol` (relative) between two successive depths, r̄ > 0.

`depth_hook(:enter, depth)` is called before each depth is built and must return `true` to go on;
`false` stops at the previous depth (not converged). `depth_hook(:exit, depth)` follows every depth
that was entered, also when it throws.

Returns the fields of [`ultimate_QFI_rate`](@ref) at the final depth, plus `depth`, `converged`, and
the histories `depth_history`, `rbar_history`, `gap_history` over all depths tried.
"""
function ultimate_QFI_rate_HEOM(H::AbstractMatrix, dH::AbstractMatrix, L_A::AbstractMatrix,
                                g::AbstractVector{<:Real}, κ::AbstractVector{<:Real},
                                ω::AbstractVector{<:Real}; kwargs...)
    nidx, nS2 = 2 * length(g), size(H, 1)^2
    return _rate_until_converged(depth -> _deformed_HEOM(H, dH, L_A, g, κ, ω, depth),
                                 (v, d_from, d_to) -> _warm_start_vector(v, nidx, d_from, d_to, nS2);
                                 kwargs...)
end


"""
    ultimate_QFI_rate_combined_system(H, dH, L_A, g, κ, ω; kwargs...)

Asymptotic rate r̄ of the ultimate QFI from the deformed generator of the combined system (system +
`M` pseudomodes), by the same procedure as [`ultimate_QFI_rate_HEOM`](@ref), whose other keywords and
returned fields it shares. `depth` stands for the Fock cutoff `N_fock` of every mode throughout, also
in `depth_max`, `depth_hook` and `depth_history`.
"""
function ultimate_QFI_rate_combined_system(H::AbstractMatrix, dH::AbstractMatrix, L_A::AbstractMatrix,
                                           g::AbstractVector{<:Real}, κ::AbstractVector{<:Real},
                                           ω::AbstractVector{<:Real};
                                           depth0::Int = 4, depth_step::Int = 2, kwargs...)
    dim_A, M = size(H, 1), length(g)
    return _rate_until_converged(N_fock -> _deformed_combined_system(H, dH, L_A, g, κ, ω, N_fock),
                                 (v, N_from, N_to) -> _warm_start_vector_combined(v, dim_A, M, N_from, N_to);
                                 depth0 = depth0, depth_step = depth_step, kwargs...)
end


"""
    ultimate_QFI_rate_reduced_markovian(H, dH, L_A, γ; kwargs...)

Asymptotic rate r̄ of the ultimate QFI of the reduced Markovian system
ρ̇ = -i[H, ρ] + γ𝒟[L_A]ρ, for `H` linear in the estimated parameter with derivative `dH`.
`kwargs` are those of `ultimate_QFI_rate`. Since the reduced Markovian system does not require the convergence
of a truncation, it directly calls `ultimate_QFI_rate` instead of `_rate_until_converged`.
The result carries `depth = 0` and `converged = true`for uniform handling next to [`ultimate_QFI_rate_HEOM`](@ref) and [`ultimate_QFI_rate_combined_system`](@ref).
"""
function ultimate_QFI_rate_reduced_markovian(
    H::AbstractMatrix,
    dH::AbstractMatrix,
    L_A::AbstractMatrix,
    γ::Real;
    kwargs...)

    deformed = δ -> deformed_generator_reduced_markovian(H - (δ / 2) * dH, H + (δ / 2) * dH, L_A, γ)
    res = ultimate_QFI_rate(deformed; kwargs...)
    return merge(res, (depth = 0, converged = true, depth_history = Int[],
                       rbar_history = Float64[], gap_history = Float64[]))
end



"""
    _rate_until_converged(deformed_at, warm_start_vector; kwargs...)

The loop over the truncation `depth` of `ultimate_QFI_rate_HEOM` and `ultimate_QFI_rate_combined_system`.
`deformed_at(depth)` is the corresponding deformed generator and
`warm_start_vector(v, d_from, d_to)` the start vector at truncation `d_to` from a vector `v` at `d_from`.
"""
function _rate_until_converged(deformed_at, warm_start_vector;
                               depth0::Int = 8, depth_step::Int = 4, depth_max::Int = 80,
                               rtol::Real = 1e-7, nev_gap::Int = 6, sigma_gap::Real = 0.05,
                               dp::Union{Nothing,Real} = nothing, dp_pilot::Real = 1e-4,
                               fd_frac::Real = 1e-4, dp_max::Real = 1e-2, tol::Real = 1e-12,
                               gap_tol::Real = tol, dense_max::Int = 1000,
                               method::Symbol = :shiftinvert, krylovdim::Int = 60,
                               gap_krylovdim::Int = krylovdim, parallel_pair::Bool = false,
                               warm_start::Bool = false, depth_hook = nothing,
                               tag::AbstractString = "", verbose::Bool = false)
    depths, rs, gaps = Int[], Float64[], Float64[]
    depth  = depth0
    r_prev = nothing
    x_gap  = nothing                                     # start vector of the ℒ₀ Arnoldi (warm_start)
    while true
        if depth_hook !== nothing && !depth_hook(:enter, depth)
            r_prev === nothing && error("$(tag)depth_hook refused the first depth $depth")
            @warn "$(tag)depth $depth refused by depth_hook; stopping at depth $(depths[end]) " *
                  "(last two r̄: $(rs[max(1, end-1):end]))"
            return merge(r_prev, (depth = depths[end], converged = false, depth_history = depths,
                                  rbar_history = rs, gap_history = gaps))
        end
        t0 = time()
        r = try
            ultimate_QFI_rate(deformed_at(depth);
                              rbar_guess = isempty(rs) ? NaN : rs[end], dp = dp, dp_pilot = dp_pilot,
                              fd_frac = fd_frac, dp_max = dp_max, nev_gap = nev_gap,
                              sigma_gap = sigma_gap, tol = tol, gap_tol = gap_tol,
                              dense_max = dense_max, method = method, krylovdim = krylovdim,
                              gap_krylovdim = gap_krylovdim, parallel_pair = parallel_pair,
                              gap_x0 = x_gap, return_gap_vectors = warm_start)
        finally
            depth_hook !== nothing && depth_hook(:exit, depth)
        end
        x_gap  = nothing
        vsum   = get(r, :gap_vectors, nothing)
        r      = Base.structdiff(r, NamedTuple{(:gap_vectors,)})
        stable = r.gap > 0
        push!(depths, depth); push!(rs, r.rbar); push!(gaps, r.gap)
        r_prev = r
        verbose && (@printf("    %sdepth %3d  dim %8d  r̄ = %.10g  (dp = %.3g)  gap = %.6g  %.1f s  %d threads  peak RSS %.1f GB%s\n",
                            tag, depth, r.dim, r.rbar, r.dp, r.gap, time() - t0, KRYLOV_THREADS[],
                            Sys.maxrss() / 2^30, stable ? "" : "  (unstable truncation)"); flush(stdout))

        converged = length(rs) >= 2 && stable && r.rbar > 0 && abs(r.rbar - rs[end-1]) <= rtol * abs(r.rbar)
        if converged || depth + depth_step > depth_max
            converged || @warn "$(tag)rate not converged in the truncation by depth_max = $depth_max " *
                               "(last two r̄: $(rs[max(1, end-1):end]), stable = $stable)"
            return merge(r, (depth = depth, converged = converged, depth_history = depths,
                             rbar_history = rs, gap_history = gaps))
        end
        (vsum !== nothing && stable) &&
            (x_gap = warm_start_vector(vsum, depth, depth + depth_step))
        vsum = nothing
        depth += depth_step
    end
end


"""
    ultimate_QFI_rate(deformed_generator; rbar_guess=NaN, dp=nothing, dp_pilot=1e-4, fd_frac=1e-4,
                      dp_max=1e-2, nev_gap=6, sigma_gap=0.05, tol=1e-12, dense_max=1000,
                      method=:shiftinvert, krylovdim=60)

Asymptotic rate r̄ = 4 ∂λ₁∂λ₂ Re σ₀ |_{λ₁=λ₂=λ} of the ultimate QFI by finite differences of the leading
eigenvalue σ₀ of the deformed generator.
`deformed_generator(dp)` is the generator with the parameter at λ - dp/2 acting from the left and at
λ + dp/2 from the right, so `deformed_generator(0)` is the trace-preserving ℒ₀.

- `gap`: the Liouvillian gap of ℒ₀, with `eigs_lead` its `nev_gap` leading
  eigenvalues besides 0, sorted by real part.
- `dp = nothing` chooses dp from r̄ dp²/8 = `fd_frac` × gap (capped at `dp_max`), with r̄ the estimate
  `rbar_guess` if it is positive, else the finite difference at `dp_pilot`. A fixed dp is biased by
  O((dp r̄)²/gap r̄).
- `rbar`: the Richardson extrapolation of the finite differences `rbar_fd` at dp and `rbar_fd_half`
  at dp/2, with σ₀ at both in `sigma0` and `sigma0_half`.
- `method = :krylovkit` replaces shift-invert by KrylovKit's Arnoldi for the rightmost eigenvalues
  ([`HEOM_funcs.leading_eigenpairs`](@ref), `krylovdim` vectors). Generators of dimension ≤ `dense_max` stay dense.
- `parallel_pair = true` computes σ₀(dp) and σ₀(dp/2) in two concurrent tasks
- `gap_tol` (default `tol`) tolerance of the eigenvalues of ℒ₀, which only give the gap (for
  dp and the stability check) and, with Arnoldi, the start vector of the σ₀ iterations.
  `gap_krylovdim` (default `krylovdim`) is the Arnoldi dimension for them.
- `gap_x0` starts the Arnoldi iterations for the eigenvalues of ℒ₀ (`nothing`: seeded random). With
  `return_gap_vectors`, the result also carries `gap_vectors`, the sum of the normalised eigenvectors
  of ℒ₀ found (`nothing` without Arnoldi), from which [`ultimate_QFI_rate_HEOM`](@ref) starts the
  next depth.
"""
function ultimate_QFI_rate(deformed_generator; rbar_guess::Real = NaN,
                           dp::Union{Nothing,Real} = nothing, dp_pilot::Real = 1e-4,
                           fd_frac::Real = 1e-4, dp_max::Real = 1e-2, nev_gap::Int = 6,
                           sigma_gap::Real = 0.05, tol::Real = 1e-12, gap_tol::Real = tol,
                           dense_max::Int = 1000, method::Symbol = :shiftinvert,
                           krylovdim::Int = 60, gap_krylovdim::Int = krylovdim,
                           parallel_pair::Bool = false, gap_x0 = nothing,
                           return_gap_vectors::Bool = false)
    L0 = deformed_generator(0.0)
    n  = size(L0, 1)
    method === :krylovkit && GC.gc()                     # free the build buffers before the Arnoldi basis
    method in (:shiftinvert, :krylovkit) ||
        throw(ArgumentError("unknown method $method, use :shiftinvert or :krylovkit"))
    m = n <= dense_max ? :dense : method
    s = HEOM_funcs.liouvillian_gap(L0; drop_zero = true, nev = nev_gap + 1, method = m, sigma = sigma_gap,
                                   tol = gap_tol, krylovdim = gap_krylovdim, x0 = gap_x0,
                                   maxiter = m === :krylovkit ? 1000 : 100_000)
    Δ, λ_lead, v0, vsum = s.gap, s.eigs, s.v0, s.vsum
    s = nothing
    return_gap_vectors || (vsum = nothing)
    L0 = nothing; GC.gc()                                # release ℒ₀ and its factorisation
    eig_kw = (tol = tol, dense_max = dense_max, method = method, krylovdim = krylovdim, krylov_x0 = v0)

    fdres = if dp === nothing && !(Δ > 0)
        _rate_fd_nan()
    else
        r_est = (dp !== nothing || rbar_guess > 0) ? rbar_guess :
                _ultimate_rate_fd(deformed_generator, dp_pilot; gap = Δ, eig_kw...)[2]
        _rate_fd_pair(deformed_generator, r_est, Δ; dp = dp, fd_frac = fd_frac, dp_max = dp_max,
                      parallel_pair = parallel_pair, eig_kw...)
    end
    res = (rbar = fdres.rbar_fd_rich, rbar_fd = fdres.rbar_fd, rbar_fd_half = fdres.rbar_fd_half,
           dp = fdres.dp, sigma0 = fdres.sigma0, sigma0_half = fdres.sigma0_half,
           eigs_lead = λ_lead, gap = Δ, dim = n)
    return return_gap_vectors ? merge(res, (gap_vectors = vsum,)) : res
end


"""
    _ultimate_rate_fd(deformed_generator, dp; tol=1e-12, dense_max=1000, method=:shiftinvert,
                      krylovdim=60, krylov_x0=nothing, gap=NaN)

Leading eigenvalue σ₀ of `deformed_generator(dp)`.
`method = :krylovkit` takes σ₀ as the rightmost eigenvalue from Arnoldi started at `krylov_x0`
(best the steady state of ℒ₀) instead of shift-invert around 0. A wrong eigenvalue from Arnoldi lies
near or below -`gap`, far from σ₀ ≈ -r̄dp²/8, and is warned about if `gap` is given.
Returns `(σ₀, rbar_fd)`.
"""
function _ultimate_rate_fd(deformed_generator, dp::Real; tol::Real = 1e-12, dense_max::Int = 1000,
                           method::Symbol = :shiftinvert, krylovdim::Int = 60, krylov_x0 = nothing,
                           gap::Real = NaN)
    Ld = deformed_generator isa AbstractMatrix ? deformed_generator : deformed_generator(dp)
    (method === :krylovkit && !(deformed_generator isa AbstractMatrix)) && GC.gc()   # free the build buffers
    if size(Ld, 1) <= dense_max
        λ = eigvals(Matrix(Ld))
        σ = λ[argmin(abs.(λ))]
    elseif method === :krylovkit
        σ = HEOM_funcs.leading_eigenpairs(Ld; nev = 1, method = :krylovkit, x0 = krylov_x0,
                                          krylovdim = krylovdim, tol = tol, maxiter = 1000)[1][1]
        (isfinite(gap) && !(abs(real(σ)) < gap / 2)) &&
            @warn "Arnoldi σ₀ = $σ at dp = $dp is not small against the gap $gap: probably not " *
                  "the eigenvalue continued from 0"
    elseif method === :shiftinvert
        σ = HEOM_funcs.leading_eigenpairs(Ld; nev = 1, method = :shiftinvert, sigma = 0.0, tol = tol,
                                          maxiter = 10_000)[1][1]
    else
        throw(ArgumentError("unknown method $method, use :shiftinvert or :krylovkit"))
    end
    Ld = nothing; GC.gc()
    return σ, -8 * real(σ) / dp^2
end


# dp for the finite-difference rate: the eigenvalue shift r̄ dp²/8 is set to `fd_frac` times the gap,
# with `rbar` an estimate of r̄, which keeps the O(dp²) bias of the stencil at ~`fd_frac`. `method`, `krylovdim` and
# `krylov_x0` select the eigensolver of `_ultimate_rate_fd`. `parallel_pair` solves for σ₀(dp) and
# σ₀(dp/2) in two concurrent tasks. The two generators are built one after the
# other first, so that the index buffers of only one build exist at a time.
function _rate_fd_pair(deformed_generator, rbar::Real, gap::Real;
                       dp::Union{Nothing,Real} = nothing, fd_frac::Real = 1e-4,
                       dp_max::Real = 1e-2, tol::Real = 1e-12, dense_max::Int = 1000,
                       method::Symbol = :shiftinvert, krylovdim::Int = 60, krylov_x0 = nothing,
                       parallel_pair::Bool = false)
    if dp === nothing
        if !(rbar > 0 && isfinite(gap) && gap > 0)
            @warn "finite-difference rate skipped: needs r̄ > 0 and a finite gap (r̄ = $rbar, gap = $gap); pass dp"
            return _rate_fd_nan()
        end
        dp = min(dp_max, sqrt(8 * fd_frac * gap / rbar))
    end
    eig_kw = (tol = tol, dense_max = dense_max, method = method, krylovdim = krylovdim,
              krylov_x0 = krylov_x0, gap = gap)
    if parallel_pair
        L1 = deformed_generator(dp);     GC.gc()
        L2 = deformed_generator(dp / 2); GC.gc()
        rate_fd(L, d) = try _ultimate_rate_fd(L, d; eig_kw...) finally _krylov_solves!(-1) end
        _krylov_solves!(2)
        t1 = Threads.@spawn rate_fd($L1, $dp)
        t2 = Threads.@spawn rate_fd($L2, $(dp / 2))
        L1 = L2 = nothing
        (σ1, r1), (σ2, r2) = fetch(t1), fetch(t2)
    else
        σ1, r1 = _ultimate_rate_fd(deformed_generator, dp; eig_kw...)
        σ2, r2 = _ultimate_rate_fd(deformed_generator, dp / 2; eig_kw...)
    end
    # σ₀ ∝ dp² up to O(fd_frac): a ratio far from 4 means one of the two Arnoldi runs missed σ₀
    (method === :krylovkit && !(abs(real(σ1) / (4 * real(σ2)) - 1) < 1e-2)) &&
        @warn "σ₀(dp)/σ₀(dp/2) = $(real(σ1) / real(σ2)) instead of ≈ 4 (dp = $dp)"
    return (dp = Float64(dp), sigma0 = σ1, rbar_fd = r1, sigma0_half = σ2, rbar_fd_half = r2,
            rbar_fd_rich = (4 * r2 - r1) / 3)
end



############    Some helpers and settings     ############


# Deformed HEOM at hierarchy depth `depth`: H - δ/2 ∂H from the left, H + δ/2 ∂H from the right.
_deformed_HEOM(H, dH, L_A, g, κ, ω, depth) =
    δ -> BuildHEOM(H - (δ / 2) * dH, ω, κ, g, L_A, depth; H_right = H + (δ / 2) * dH)

# Deformed generator at Fock cutoff `N_fock`: H - δ/2 ∂H from the left, H + δ/2 ∂H from the right.
_deformed_combined_system(H, dH, L_A, g, κ, ω, N_fock) =
    δ -> build_combined_system(H - (δ / 2) * dH, L_A, N_fock, g, κ, ω; liouvillian = true,
                               H_A_right = H + (δ / 2) * dH).liouvillian

# Start vector of the ℒ₀ Arnoldi at depth `d_to` from a vector `v` of depth `d_from` (`nidx` hierarchy
# indices, `nS2` entries per ADO): `v` zero-padded into the ADO layout of `BuildHEOM`, with
# `_with_random_part`.
function _warm_start_vector(v::AbstractVector, nidx::Int, d_from::Int, d_to::Int, nS2::Int;
                            random_frac::Real = 0.1)
    length(v) == nS2 * binomial(d_from + nidx, nidx) ||
        throw(DimensionMismatch("length $(length(v)) is not a depth-$d_from hierarchy with $nidx indices"))
    w = zeros(ComplexF64, nS2 * binomial(d_to + nidx, nidx))
    i = 0
    for (j, k) in enumerate(HEOM_funcs.auxiliaryIndices(nidx, d_to))
        sum(k) <= d_from || continue
        w[(j-1)*nS2+1:j*nS2] .= @view v[i*nS2+1:(i+1)*nS2]
        i += 1
    end
    return _with_random_part(w, random_frac)
end

# Start vector of the ℒ₀ Arnoldi at Fock cutoff `N_to` from a vector `v` at `N_from`: `v` zero-padded,
# with `_with_random_part`. `v` is the column-stacked ρ on system ⊗ C₁ ⊗ … ⊗ C_M, in which C_M runs
# fastest, so one index of ρ has the dimensions (C_M, …, C₁, system). The Fock states are in ascending
# order, so those of `N_from` are the first `N_from` of every mode.
function _warm_start_vector_combined(v::AbstractVector, dim_A::Int, M::Int, N_from::Int, N_to::Int;
                                     random_frac::Real = 0.1)
    dims(N) = (ntuple(_ -> N, M)..., dim_A)
    length(v) == prod(dims(N_from))^2 ||
        throw(DimensionMismatch("length $(length(v)) is not a cutoff-$N_from state with $M modes and system dimension $dim_A"))
    w = zeros(ComplexF64, (dims(N_to)..., dims(N_to)...))
    old = Base.OneTo.(dims(N_from))
    w[old..., old...] = reshape(v, (dims(N_from)..., dims(N_from)...))
    return _with_random_part(vec(w), random_frac)
end

# Normalised `w` plus a seeded random part of norm `random_frac`, which keeps modes that are new at a
# larger truncation (e.g. spurious unstable ones) in the Krylov space.
function _with_random_part(w::AbstractVector, random_frac::Real)
    r = randn(MersenneTwister(1234), ComplexF64, length(w))
    return w ./ norm(w) .+ (random_frac / norm(r)) .* r
end

# Fields of the finite-difference rate when it is not evaluated.
_rate_fd_nan() = (dp = NaN, sigma0 = complex(NaN), rbar_fd = NaN, sigma0_half = complex(NaN),
                  rbar_fd_half = NaN, rbar_fd_rich = NaN)

# Krylov settings
const KRYLOV_THREADS = Ref(Threads.nthreads())
const _KRYLOV_SOLVES = Ref(0)
const _KRYLOV_LOCK   = ReentrantLock()

_apply_krylov_threads() = KrylovKit.set_num_threads(max(1, KRYLOV_THREADS[] ÷ max(1, _KRYLOV_SOLVES[])))

function set_krylov_threads(n::Integer)
    lock(_KRYLOV_LOCK) do
        KRYLOV_THREADS[] = clamp(Int(n), 1, Threads.nthreads())
        _apply_krylov_threads()
    end
    return nothing
end

function _krylov_solves!(d::Int)
    lock(_KRYLOV_LOCK) do
        _KRYLOV_SOLVES[] += d
        _apply_krylov_threads()
    end
    return nothing
end
