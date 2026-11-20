module HEOM_funcs
export BuildHEOM, check_HEOM_convergence
export leading_eigenpairs, liouvillian_gap

using SparseArrays
using LinearAlgebra
using Arpack
using OrdinaryDiffEq
using Distributed
using ProgressMeter
using Random
using KrylovKit

"""
Helper function to append a sparse block to the full Liouvillian.
"""
function _append_sparse_block!(II, JJ, VV, blk::SparseMatrixCSC, row_off::Int, col_off::Int, scale::Number=1)
   rows = rowvals(blk)
   vals = nonzeros(blk)
   for col in 1:size(blk, 2)
      for idx in nzrange(blk, col)
         push!(II, rows[idx] + row_off)
         push!(JJ, col + col_off)
         push!(VV, scale * vals[idx])
      end
   end
end


"""
    auxiliaryIndices(D, kmax)

Enumerate every multi-index `k ∈ ℕ₀^D` with `sum(k) ≤ kmax`, as a `Vector{Vector{Int}}`, in
lexicographic order. Layout of the hierarchy: `k = [→n; →m]` (first M entries →n, last M entries
→m), so `D = 2M`. The all-zero index is always the first element. This is the order of the ADO
blocks of [`BuildHEOM`](@ref) and of the cHEOM (cHEOM_QFI.jl); for `M = 1` it is `(n, m)` with
n outer, m inner.
"""
function auxiliaryIndices(D::Int, kmax::Int)
   result = Vector{Vector{Int}}()
   buf = zeros(Int, D)
   _auxiliary_fill!(result, buf, 1, D, kmax)
   return result
end

function _auxiliary_fill!(result::Vector{Vector{Int}}, buf::Vector{Int}, pos::Int, D::Int, remaining::Int)
   if pos == D
      for v = 0:remaining
         buf[D] = v
         push!(result, copy(buf))
      end
      buf[D] = 0
      return
   end
   for v = 0:remaining
      buf[pos] = v
      _auxiliary_fill!(result, buf, pos + 1, D, remaining - v)
   end
   buf[pos] = 0
   return
end


"""
    BuildHEOM(H, ω, κ, g, L, kmax; H_right = H)

Matrix form of the HEOM Liouvillian for M independent pseudomodes [see Phys. Rev. A 110, 042201 (2024)],
coupled through the system operator `L`. It is the reduced dynamics of

    H_SE = H + Σⱼ [ωⱼ aⱼ†aⱼ + gⱼ (aⱼ L† + aⱼ† L)],   loss Σⱼ κⱼ 𝒟[aⱼ],   𝒟[a]ρ = aρa† - ½{a†a, ρ},

i.e. of the bath correlation functions `αⱼ(τ) = gⱼ² exp[-iωⱼτ - κⱼ/2τ]`, τ ≥ 0.

Parameters
- `H`    : system Hamiltonian
- `ω, κ, g` : length-`M` vectors of pseudomode frequencies, decay rates and real couplings
           (scalars are accepted and promoted to vectors for a single mode)
- `L`    : system coupling operator
- `kmax` : hierarchy truncation, `Σⱼ (nⱼ + mⱼ) ≤ kmax`
- `H_right`: system Hamiltonian acting from the right. The diagonal blocks then carry
           `-i(H ρ - ρ H_right)` instead of `-i[H, ρ]`, all hierarchy couplings are unchanged. The
           default `H_right = H` gives the HEOM Liouvillian, `H_right ≠ H` the deformed HEOM
           generator of `ultimate_QFI_HEOM`.

The ADO blocks ρ^(→n,→m) are ordered as `auxiliaryIndices(2M, kmax)`, and each is row
stacked, `vec(ρ)[(row-1)·d + col] = ρ[row, col]`, so the system block ρ^(0⃗,0⃗) occupies the
first `dim(H)²` entries.
"""
function BuildHEOM(H, ω, κ, g, L, kmax; H_right = H)
   ωv = ω isa Number ? [ω] : collect(ω)
   κv = κ isa Number ? [κ] : collect(κ)
   gvec = g isa Number ? [g] : collect(g)
   M = length(gvec)
   (length(ωv) == M && length(κv) == M) ||
      throw(ArgumentError("ω, κ and g must all have the same length M = $M."))

   l = size(H, 1)
   sizeBlock = l * l
   twoM = 2M
   ados = auxiliaryIndices(twoM, kmax)
   Nados = length(ados)
   index_map = Dict{Vector{Int}, Int}(k => i for (i, k) in enumerate(ados))
   totalDim = sizeBlock * Nados

   Id = spdiagm(0 => ones(ComplexF64, l))

   L_sp  = sparse(ComplexF64.(L))
   Lt    = sparse(transpose(ComplexF64.(L)))
   Ldag  = sparse(ComplexF64.(L'))
   Ldagt = sparse(transpose(ComplexF64.(L')))

   H_comm = -im * (kron(sparse(ComplexF64.(H)), Id) - kron(Id, sparse(transpose(ComplexF64.(H_right)))))
   Id_blk = spdiagm(0 => ones(ComplexF64, sizeBlock))

   # Constant per-mode coupling blocks (row stacking), identical for every mode j:
   C      = kron(L_sp, Id) - kron(Id, Lt)        # L ρ - ρ L     (up in m: (n,m)->(n,m+eⱼ))
   C_t    = kron(Id, Ldagt) - kron(Ldag, Id)     # ρ L† - L† ρ   (up in n: (n,m)->(n+eⱼ,m))
   D_blk  = kron(Id, Ldagt)                       # ρ L†          (down in m, × gⱼ² mⱼ)
   Dt_blk = kron(L_sp, Id)                         # L ρ           (down in n, × gⱼ² nⱼ)
   g2 = gvec .^ 2

   II = Int[]; JJ = Int[]; VV = ComplexF64[]
   nnz_est = Nados * (nnz(H_comm) + sizeBlock) + 4 * M * Nados * max(nnz(C), nnz(D_blk))
   sizehint!(II, nnz_est); sizehint!(JJ, nnz_est); sizehint!(VV, nnz_est)

   for (i, k) in enumerate(ados)
      row_off = (i - 1) * sizeBlock

      # Diagonal block: -i(H· - ·H_right) - (Σⱼ iωⱼ(nⱼ-mⱼ) + κⱼ/2 (nⱼ+mⱼ))
      df = zero(ComplexF64)
      for j = 1:M
         df += ωv[j] * im * (k[j] - k[M+j]) + (k[j] + k[M+j]) * κv[j] / 2
      end
      B_i = H_comm - df * Id_blk
      _append_sparse_block!(II, JJ, VV, B_i, row_off, row_off)

      for j = 1:M
         nj = k[j]; mj = k[M+j]

         # down in n: (n,m) <- (n-eⱼ, m)   coefficient gⱼ² nⱼ · (L ρ)
         if nj > 0
            kk = copy(k); kk[j] -= 1
            col_off = (index_map[kk] - 1) * sizeBlock
            _append_sparse_block!(II, JJ, VV, g2[j] * Dt_blk, row_off, col_off, nj)
         end
         # down in m: (n,m) <- (n, m-eⱼ)   coefficient gⱼ² mⱼ · (ρ L†)
         if mj > 0
            kk = copy(k); kk[M+j] -= 1
            col_off = (index_map[kk] - 1) * sizeBlock
            _append_sparse_block!(II, JJ, VV, g2[j] * D_blk, row_off, col_off, mj)
         end
         # up in n: (n,m) <- (n+eⱼ, m)     coefficient (ρ L† - L† ρ)
         kk = copy(k); kk[j] += 1
         iup_n = get(index_map, kk, 0)
         iup_n != 0 && _append_sparse_block!(II, JJ, VV, C_t, row_off, (iup_n - 1) * sizeBlock)
         # up in m: (n,m) <- (n, m+eⱼ)     coefficient (L ρ - ρ L)
         kk = copy(k); kk[M+j] += 1
         iup_m = get(index_map, kk, 0)
         iup_m != 0 && _append_sparse_block!(II, JJ, VV, C, row_off, (iup_m - 1) * sizeBlock)
      end
   end

   return sparse(II, JJ, VV, totalDim, totalDim)
end



"""
Returns (Sx, Sy, Sz) for spin j (dimension d = 2j+1).
Convention: Basis |m> with m = j, j-1, ..., -j.
"""
function spin_matrices(j::Real)
   d = Int(2*j + 1)
   mvals = collect(j:-1:-j)                     # m = j, ..., -j
   Splus = zeros(ComplexF64, d, d)
   for i in 2:d
      m = mvals[i]
      Splus[i-1, i] = sqrt(j*(j+1) - m*(m+1))
   end
   Sminus = adjoint(Splus)
   Sx = (Splus + Sminus) / 2
   Sy = (Splus - Sminus) / (2im)
   Sz = Diagonal(ComplexF64.(mvals))
   return Sx, Sy, Sz
end



"""
Check HEOM truncation convergence.
`worker_func` must return the desired quantity for a given system parameter set 'args_list'.
Compares the result at `kmax` and `kmax+1`; returns the converged truncation depth`.
"""
function check_HEOM_convergence(worker_func, args_list, k_init::Int; rel_threshold::Float64=1e-5, abs_threshold::Float64=1e-5)
   depth = k_init
   num_args = length(args_list)

   println("Start initial convergence check for depth $depth and $(depth+1) parallel...")

   args_0_list = [(args..., depth) for args in args_list]
   args_1_list = [(args..., depth + 1) for args in args_list]
   combined_args = vcat(args_0_list, args_1_list) 

   combined_vals = @showprogress pmap(x -> worker_func(x...), combined_args)
   val_curr = combined_vals[1:num_args]
   val_next = combined_vals[num_args+1:end]

   while true
      rel_diff = 0.0
      abs_diff = 0.0
      for i in 1:num_args
         d = abs.(val_curr[i] .- val_next[i]) ./ max.(abs.(val_curr[i]), 1e-12)
         abs_d = abs.(val_curr[i] .- val_next[i])
         rel_diff = max(rel_diff, maximum(d))
         abs_diff = max(abs_diff, maximum(abs_d))
      end

      if rel_diff < rel_threshold || abs_diff < abs_threshold
         println("Converged at truncation depth $depth with max relative change = $(round(rel_diff; digits=5)) and max absolute change = $abs_diff")
         break
      end
      depth += 1
      println("Not converged, increasing truncation depth to $depth (max relative change = $(round(rel_diff; digits=5)) and max absolute change = $abs_diff)")

      val_curr = val_next
      args_next_list = [(args..., depth + 1) for args in args_list]
      val_next = @showprogress pmap(x -> worker_func(x...), args_next_list)
   end
   return depth
end




############    Liouvillian gap      ############

# (L - σ)⁻¹ as an operator for Arpack's regular mode, so that the LU can be built with a
# fill-reducing ordering of our choice
struct ShiftInvertOp{T,F} <: AbstractMatrix{T}
   F::F
   n::Int
end
ShiftInvertOp(F::Factorization{T}) where {T} = ShiftInvertOp{T,typeof(F)}(F, size(F, 1))
Base.size(A::ShiftInvertOp) = (A.n, A.n)
Base.getindex(::ShiftInvertOp, ::Int, ::Int) = error("ShiftInvertOp only supports mul!")
LinearAlgebra.mul!(y::AbstractVector, A::ShiftInvertOp, x::AbstractVector) = ldiv!(y, A.F, x)

const UMFPACK_ORDERINGS = (cholmod = 0, amd = 1, metis = 3, best = 4)
const JL_UMFPACK_STRATEGY = 6     # UMFPACK_STRATEGY (zero based 5); not exported by SparseArrays

# UMFPACK LU of A with the fill-reducing `ordering` (one of UMFPACK_ORDERINGS)
function ordered_lu(A::SparseMatrixCSC, ordering::Symbol)
   haskey(UMFPACK_ORDERINGS, ordering) ||
      throw(ArgumentError("unknown ordering $ordering, use one of $(keys(UMFPACK_ORDERINGS))"))
   control = SparseArrays.UMFPACK.get_umfpack_control(eltype(A), Int)
   control[SparseArrays.UMFPACK.JL_UMFPACK_ORDERING] = UMFPACK_ORDERINGS[ordering]
   control[JL_UMFPACK_STRATEGY] = 0                  # auto
   return lu(A; control = control)
end

# Eigenvalues of L closest to σ, by Arpack on (L - σ)⁻¹ with the LU ordered by `ordering`. The
# factorisation is freed before returning instead of waiting for the GC.
function shiftinvert_eigenvalues(L::AbstractMatrix, sigma, ordering::Symbol; nev, tol, maxiter, ncv)
   T = promote_type(eltype(L), typeof(sigma), ComplexF64)
   A = SparseMatrixCSC{T,Int}(L) - T(sigma) * I
   F = ordered_lu(A, ordering)
   A = nothing
   try
      μ, _ = eigs(ShiftInvertOp(F); nev = nev, which = :LM, tol = tol, maxiter = maxiter,
                  ncv = ncv, ritzvec = false)
      return T(sigma) .+ 1 ./ μ
   finally
      finalize(F.numeric)
      finalize(F.symbolic)
   end
end

"""
    leading_eigenpairs(L; nev=6, method=:shiftinvert, sigma=1e-10+1e-10im, tol=1e-12,
                       maxiter=100_000, ncv=0, krylovdim=200, seed=1234, x0=nothing, ordering=:default)

The `nev` eigenvalues of `L` with the largest real part, sorted by decreasing `real`, and their
eigenvectors, as `(λ, vecs)` (`vecs === nothing` where the method does not give them).

`method` selects how they are obtained:
- `:shiftinvert` (default) – Arpack with shift-invert around `sigma`.
- `:dense` – full dense diagonalisation, without eigenvectors.
- `:krylovkit` – KrylovKit's Arnoldi with `EigSorter(real; rev=true)`.

`krylovdim`, `seed` and `x0` only affect `:krylovkit`; it starts from `x0`, or else from a vector drawn
from a RNG seeded by `seed`.
`ordering` only affects `:shiftinvert`: the fill-reducing ordering of the UMFPACK LU of `L - σ`.
`:default` is Arpack's own shift-invert (UMFPACK's AMD ordering); `:metis` (nested dissection),
`:cholmod` (AMD, or METIS when AMD fills in badly), `:amd` and `:best` build the LU here and free it
right after the solve, without eigenvectors.
"""
function leading_eigenpairs(L::AbstractMatrix; nev::Int = 6, method::Symbol = :shiftinvert,
                            sigma = 1e-10 + 1e-10im, tol::Real = 1e-12,
                            maxiter::Int = 100_000, ncv::Int = 0,
                            krylovdim::Int = 200, seed::Int = 1234, x0 = nothing,
                            ordering::Symbol = :default)
   n = size(L, 1)
   if method === :dense
      return sort(eigvals(Matrix(L)); by = real, rev = true)[1:min(nev, n)], nothing
   elseif method === :krylovkit
      x = x0 === nothing ? randn(MersenneTwister(seed), ComplexF64, n) : Vector{ComplexF64}(x0)
      orth = KrylovKit.get_num_threads() > 1 ? KrylovKit.ClassicalGramSchmidt2() : KrylovKit.KrylovDefaults.orth
      vals, V, info = KrylovKit.eigsolve(L, x, nev, KrylovKit.EigSorter(real; rev = true);
                                         krylovdim = min(n, max(krylovdim, nev + 10)), tol = tol,
                                         maxiter = maxiter, issymmetric = false, ishermitian = false,
                                         orth = orth)
      info.converged < nev &&
         @warn("KrylovKit converged only $(info.converged)/$nev eigenvalues in $(info.numiter) " *
               "iterations (normres = $(maximum(info.normres))); raise krylovdim/maxiter")
      p = sortperm(vals; by = real, rev = true)
      return ComplexF64.(vals[p]), V[p]
   elseif method === :shiftinvert
      nc = ncv > 0 ? min(n, ncv) : min(n, max(20, 4 * nev))
      if ordering !== :default
         vals = shiftinvert_eigenvalues(L, sigma, ordering; nev = nev, tol = tol, maxiter = maxiter, ncv = nc)
         return sort(collect(vals); by = real, rev = true), nothing
      end
      vals, V = eigs(L; nev = nev, sigma = sigma, tol = tol, maxiter = maxiter, ncv = nc)
      p = sortperm(vals; by = real, rev = true)
      return vals[p], [V[:, j] for j in p]
   end
   throw(ArgumentError("unknown method $method, use :shiftinvert, :krylovkit or :dense"))
end


"""
    liouvillian_gap(L; drop_zero=false, zero_tol=1e-8, nev=6, kwargs...)

Asymptotic decay rate `-Re λ` of `L` from its `nev` leading eigenvalues, returned as
`(gap, λ, eigs, v0, vsum)` with `λ` the eigenvalue it comes from and `eigs` the eigenvalues found.

Keep `drop_zero = false` for a symmetry block that does *not* contain the steady state.

Set `drop_zero = true` to discard the stationary eigenvalue, the one of smallest modulus, of a block
that holds it. It warns if that modulus is above `max(zero_tol, tol)`, i.e. if 0 was not found.
`sigma` then has to be real and positive (default 0.05): at the default `sigma` of
[`leading_eigenpairs`](@ref), ℒ - σ is singular to working precision and the gap comes out with
random errors. With `method = :krylovkit`, `v0` is the stationary eigenvector and `vsum` the sum of
all normalised eigenvectors found (both `nothing` otherwise).

Remaining keyword arguments are forwarded to [`leading_eigenpairs`](@ref).
"""
function liouvillian_gap(L::AbstractMatrix; drop_zero::Bool = false, zero_tol::Real = 1e-8,
                         nev::Int = 6, method::Symbol = :shiftinvert, tol::Real = 1e-12,
                         sigma = drop_zero ? 0.05 : 1e-10 + 1e-10im, kwargs...)
   (drop_zero && !(sigma isa Real && sigma > 0)) && throw(ArgumentError("sigma must be positive, got $sigma"))
   λ, vecs = leading_eigenpairs(L; nev = nev, method = method, tol = tol, sigma = sigma, kwargs...)
   v0, vsum = nothing, nothing
   if drop_zero
      i0 = argmin(abs.(λ))
      abs(λ[i0]) <= max(zero_tol, tol) ||
         @warn "did not find the stationary eigenvalue (closest to 0: $(λ[i0])); raise nev or krylovdim"
      if method === :krylovkit
         v0   = vecs[i0]
         vsum = sum(v -> v ./ norm(v), vecs)
      end
      deleteat!(λ, i0)
   end
   isempty(λ) && error("no eigenvalue left among the $nev leading ones; increase nev")
   return (gap = -real(λ[1]), λ = λ[1], eigs = λ[1:min(drop_zero ? nev - 1 : nev, length(λ))],
           v0 = v0, vsum = vsum)
end


end
