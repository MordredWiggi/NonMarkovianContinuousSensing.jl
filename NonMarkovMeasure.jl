module NonMarkovMeasure

using LinearAlgebra
using SparseArrays
using OrdinaryDiffEq

include(joinpath(@__DIR__, "HEOM_funcs.jl"))
using .HEOM_funcs: BuildHEOM

export blp_measure


function _propagate_stream(f!, Lmat, d, ops0::Vector{Matrix{ComplexF64}},
                           times::AbstractVector; abstol = 1e-9, reltol = 1e-9)
    d2   = d * d
    N    = size(Lmat, 1)
    Ncol = length(ops0)
    r00  = 1:d2

    u0 = zeros(ComplexF64, N, Ncol)
    for (c, op) in enumerate(ops0)
        @views u0[r00, c] .= vec(permutedims(op))
    end

    rhs!(du, u, p, t) = mul!(du, Lmat, u)
    prob  = ODEProblem(rhs!, u0, (first(times), last(times)))
    integ = init(prob, Tsit5(); abstol = abstol, reltol = reltol,
                 save_everystep = false, save_start = false, save_end = false)

    blocks = Vector{Matrix{ComplexF64}}(undef, Ncol)
    for (ti, t) in enumerate(times)
        while integ.t < t
            step!(integ)
        end
        u = integ(t)
        for c = 1:Ncol
            blocks[c] = Matrix{ComplexF64}(permutedims(reshape(u[r00, c], d, d)))
        end
        f!(ti, t, blocks)
    end
    return nothing
end


"""
    _gellmann_basis(d) -> Vector{Matrix{ComplexF64}}

Orthonormal traceless Hermitian basis {G_a} (generalized Gell-Mann matrices),
normalized to Tr(G_a G_b) = 2 δ_ab.  For d = 2 these are the Pauli matrices σx,σy,σz.
"""
function _gellmann_basis(d::Int)
    B = Matrix{ComplexF64}[]
    # symmetric off-diagonal
    for j = 1:d, k = (j+1):d
        G = zeros(ComplexF64, d, d); G[j, k] = 1; G[k, j] = 1
        push!(B, G)
    end
    # antisymmetric off-diagonal
    for j = 1:d, k = (j+1):d
        G = zeros(ComplexF64, d, d); G[j, k] = -1im; G[k, j] = 1im
        push!(B, G)
    end
    # diagonal
    for l = 1:(d-1)
        G = zeros(ComplexF64, d, d)
        c = sqrt(2 / (l * (l + 1)))
        for j = 1:l
            G[j, j] = c
        end
        G[l+1, l+1] = -l * c
        push!(B, G)
    end
    return B   # length d²-1, Tr(G_a G_b) = 2 δ_ab
end

"""
    _fibonacci_sphere(n) -> Vector{NTuple{3,Float64}}

Fibonacci sphere — quasi-uniform unit vectors on S² (for the d = 2 BLP optimization).
"""
function _fibonacci_sphere(n::Int)
    pts = Vector{NTuple{3,Float64}}(undef, n)
    φ = π * (3 - sqrt(5))
    for i = 0:(n-1)
        z = 1 - 2 * (i + 0.5) / n
        r = sqrt(max(0.0, 1 - z^2))
        θ = φ * i
        pts[i+1] = (r * cos(θ), r * sin(θ), z)
    end
    return pts
end



"""
    blp_measure(H_S, L, g, κ, ω; kwargs...) -> (N_BLP, t, D_opt, bloch_opt)

Breuer–Laine–Piilo non-Markovianity measure [see Phys. Rev. Lett. 103, 210401 (2009)].
The total backflow of the trace distance `D(ρ₁,ρ₂) = ½‖ρ₁-ρ₂‖₁` between two states evolving
under the same unconditional HEOM.
The maximization is restricted to orthogonal pure-state pairs, which is provably
optimal (Wißmann et al., PRA 86, 062108 (2012)). 
  * `d = 2` (qubit): exhaustive scan of antipodal Bloch pairs, using the closed form
    `D(t) = sqrt(n̂ᵀ 𝒢(t) n̂)` with `𝒢(t)_{ab} = ½ Re Tr[Λ_t(σ_a) Λ_t(σ_b)]`.
  * `d > 2`: random sampling of orthogonal pure pairs (heuristic; increase `n_dirs`).

`g, κ, ω` may be scalars (single Lorentzian) or length-`M` vectors (multi-mode bath).

# Keyword arguments
- `N_trunc`   : HEOM truncation, Σⱼ(nⱼ+mⱼ) ≤ N_trunc            (default 6)
- `Tfinal`    : final time                                       (default 20.0)
- `dt`        : time step of the sampling grid on [0, Tfinal]    (default 0.05)
- `n_dirs`    : Bloch-sphere directions (d=2) or random pairs (d>2) (default 4000)
- `abstol`, `reltol` : ODE solver tolerances                     (default 1e-9)

# Returns
- `N_BLP`     : the measure
- `t`         : time grid
- `D_opt`     : optimal trace-distance trajectory D(t)
- `bloch_opt` : optimal initial Bloch direction (d=2) or `nothing` (d>2)
"""
function blp_measure(H_S::AbstractMatrix, L::AbstractMatrix,
                     g, κ, ω;
                     N_trunc::Int = 6, Tfinal::Real = 20.0, dt::Real = 1e-2,
                     n_dirs::Int = 4000, abstol::Real = 1e-9, reltol::Real = 1e-9)

    H = Matrix{ComplexF64}(H_S); Lm = Matrix{ComplexF64}(L)
    gv = Float64.(g isa Number ? [g] : collect(g))
    κv = Float64.(κ isa Number ? [κ] : collect(κ))
    ωv = Float64.(ω isa Number ? [ω] : collect(ω))
    d  = size(H, 1)

    times = collect(range(0.0, Float64(Tfinal), step = Float64(dt)))
    Lmat  = BuildHEOM(H, ωv, κv, gv, Lm, N_trunc)

    basis = _gellmann_basis(d)
    nb    = length(basis)
    nt    = length(times)

    if d == 2
        dirs  = _fibonacci_sphere(n_dirs)
        accN  = zeros(Float64, n_dirs)
        prevD = zeros(Float64, n_dirs)
        𝒢     = zeros(Float64, nb, nb)
        Gcache = Array{Float64}(undef, nb, nb, nt)

        # Propagate once, accumulate every direction's backflow on the fly and
        # cache the Gram matrix at each step.
        _propagate_stream(Lmat, d, basis, times; abstol = abstol, reltol = reltol) do ti, t, B
            for a = 1:nb, b = a:nb
                v = 0.5 * real(tr(B[a] * B[b]))
                𝒢[a, b] = v; 𝒢[b, a] = v
            end
            @views Gcache[:, :, ti] .= 𝒢
            notfirst = ti != 1
            @inbounds for di = 1:n_dirs
                nx, ny, nz = dirs[di]
                q = nx*(𝒢[1,1]*nx + 𝒢[1,2]*ny + 𝒢[1,3]*nz) +
                    ny*(𝒢[2,1]*nx + 𝒢[2,2]*ny + 𝒢[2,3]*nz) +
                    nz*(𝒢[3,1]*nx + 𝒢[3,2]*ny + 𝒢[3,3]*nz)
                D = sqrt(max(0.0, q))
                notfirst && (accN[di] += max(0.0, D - prevD[di]))
                prevD[di] = D
            end
        end

        di_opt = argmax(accN)
        best_N = accN[di_opt]
        best_n = dirs[di_opt]

        # Reconstruct the optimal D(t) trajectory from the cached Gram matrices
        D_opt = zeros(Float64, nt)
        nx, ny, nz = best_n
        @inbounds for ti = 1:nt
            q = nx*(Gcache[1,1,ti]*nx + Gcache[1,2,ti]*ny + Gcache[1,3,ti]*nz) +
                ny*(Gcache[2,1,ti]*nx + Gcache[2,2,ti]*ny + Gcache[2,3,ti]*nz) +
                nz*(Gcache[3,1,ti]*nx + Gcache[3,2,ti]*ny + Gcache[3,3,ti]*nz)
            D_opt[ti] = sqrt(max(0.0, q))
        end
        return best_N, times, D_opt, collect(best_n)
    else
        # General d: sample orthogonal pure pairs Δ0 = |ψ1⟩⟨ψ1| - |ψ2⟩⟨ψ2|
        C = Vector{Vector{Float64}}(undef, n_dirs)
        for j = 1:n_dirs
            ψ1 = randn(ComplexF64, d); ψ1 ./= norm(ψ1)
            ψ2 = randn(ComplexF64, d); ψ2 .-= (ψ1' * ψ2) * ψ1; ψ2 ./= norm(ψ2)
            Δ0 = ψ1 * ψ1' - ψ2 * ψ2'
            C[j] = [0.5 * real(tr(Δ0 * G)) for G in basis]   # Tr G_aG_b = 2δ
        end

        accN  = zeros(Float64, n_dirs)
        prevD = zeros(Float64, n_dirs)
        _propagate_stream(Lmat, d, basis, times; abstol = abstol, reltol = reltol) do ti, t, B
            notfirst = ti != 1
            for j = 1:n_dirs
                c = C[j]
                Δ = zeros(ComplexF64, d, d)
                for a = 1:nb
                    Δ .+= c[a] .* B[a]
                end
                Δ = (Δ + Δ') / 2
                D = 0.5 * sum(abs, eigvals(Hermitian(Δ)))
                notfirst && (accN[j] += max(0.0, D - prevD[j]))
                prevD[j] = D
            end
        end

        j_opt  = argmax(accN)
        best_N = accN[j_opt]
        best_c = C[j_opt]

        # Recompute optimal D(t) for the winning pair
        D_opt = zeros(Float64, nt)
        _propagate_stream(Lmat, d, basis, times; abstol = abstol, reltol = reltol) do ti, t, B
            Δ = zeros(ComplexF64, d, d)
            for a = 1:nb
                Δ .+= best_c[a] .* B[a]
            end
            Δ = (Δ + Δ') / 2
            D_opt[ti] = 0.5 * sum(abs, eigvals(Hermitian(Δ)))
        end
        return best_N, times, D_opt, nothing
    end
end

end