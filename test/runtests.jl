using Test
using LinearAlgebra
using NonMarkovianContinuousSensing

const NMCS = NonMarkovianContinuousSensing      # for the functions that are not exported

@testset "NonMarkovianContinuousSensing" begin
    Sx, Sy, Sz = spin_matrices(1/2)
    Sm     = Sx - im * Sy                       # σ₋ = |↓⟩⟨↑| in the basis |↑⟩, |↓⟩
    ψ_up   = ComplexF64[1, 0]
    ψ_plus = ComplexF64[1, 1] / sqrt(2)

    @testset "KrylovKit threads set at load time" begin
        @test NMCS.KRYLOV_THREADS[] == Threads.nthreads()
    end

    @testset "spin matrices" begin
        @test Sx * Sy - Sy * Sx ≈ im * Sz
        @test real.(diag(Sz)) ≈ [0.5, -0.5]     # basis m = j, ..., -j
        for j in (1/2, 1, 3/2)
            X, Y, Z = spin_matrices(j)
            d = Int(2j + 1)
            @test size(X) == size(Y) == size(Z) == (d, d)
            @test X ≈ X' && Y ≈ Y' && Z ≈ Z'
            @test X * Y - Y * X ≈ im * Z
            @test Y * Z - Z * Y ≈ im * X
            @test Z * X - X * Z ≈ im * Y
            @test X^2 + Y^2 + Z^2 ≈ j * (j + 1) * Matrix(I, d, d)
        end
    end

    @testset "QFI of a state" begin
        # pure |+⟩ rotated by Sz: QFI = 4 Var(Sz) = 1
        ρ = ψ_plus * ψ_plus'
        @test NMCS.compute_QFI(ρ, -im * (Sz * ρ - ρ * Sz)) ≈ 1.0
        # mixed state with Bloch vector (0.6, 0, 0) rotated about z: QFI = 0.6² = 0.36
        ρm = Matrix{ComplexF64}(I / 2 + 0.6 * Sx)
        @test NMCS.compute_QFI(ρm, -im * (Sz * ρm - ρm * Sz)) ≈ 0.36
    end

    @testset "HEOM indices and Liouvillian" begin
        for (D, kmax) in ((2, 4), (4, 3))
            ks = NMCS.auxiliaryIndices(D, kmax)
            @test length(ks) == binomial(kmax + D, D)
            @test first(ks) == zeros(Int, D)
            @test allunique(ks)
            @test all(k -> sum(k) <= kmax && all(>=(0), k), ks)
        end

        # one pseudomode at depth 6: dimension, trace preservation, stationary eigenvalue 0
        Lh = BuildHEOM(2.0 * Sz, [1.5], [1.0], [0.5], Sm, 6)
        @test size(Lh, 1) == 4 * binomial(6 + 2, 2)
        w = zeros(ComplexF64, size(Lh, 1))
        w[1:4] .= vec(Matrix{ComplexF64}(I, 2, 2))
        @test norm(transpose(w) * Lh) < 1e-12               # d/dt tr ρ^(0⃗,0⃗) = 0
        λ0, _ = NMCS.leading_eigenpairs(Lh; nev = 1, method = :shiftinvert)   # Arpack
        @test abs(λ0[1]) < 1e-10
        gap_dense = liouvillian_gap(Lh; drop_zero = true, nev = 6, method = :dense).gap
        gap_kk    = liouvillian_gap(Lh; drop_zero = true, nev = 6, method = :krylovkit).gap
        @test gap_dense > 0
        @test isapprox(gap_kk, gap_dense; rtol = 1e-8)
    end

    @testset "Liouvillian gap of amplitude damping" begin
        # eigenvalues 0, -γ and -γ/2 ± iΩ: the gap is γ/2
        γ, Ω = 1.0, 2.0
        Lg = NMCS.deformed_generator_reduced_markovian(Ω * Sz, Ω * Sz, Sm, γ)
        s = liouvillian_gap(Lg; drop_zero = true, nev = 4, method = :dense)
        @test s.gap ≈ γ / 2
        @test abs(imag(s.λ)) ≈ Ω
    end

    @testset "pseudomode embedding" begin
        sys = build_combined_system(2.0 * Sz, Sm, 3, [0.5, 0.5], [1.0, 1.0], [1.9, 2.1]; liouvillian = true)
        @test sys.dim_tot == 2 * 3^2
        @test sys.sub_dims == [2, 3, 3]
        w = vec(Matrix{ComplexF64}(I, sys.dim_tot, sys.dim_tot))
        @test norm(transpose(w) * sys.liouvillian) < 1e-12  # trace preserving
    end

    @testset "bright and dark mode" begin
        # Two identical modes with equal couplings: the dark mode decouples and stays empty.
        times = collect(0.0:0.25:5.0)
        ρ_up  = ψ_up * ψ_up'
        deg = bright_dark_dynamics_combined_system(2.0 * Sz, Sm, ρ_up, times, 3, [0.5, 0.5], [1.0, 1.0], [2.0, 2.0])
        det = bright_dark_dynamics_combined_system(2.0 * Sz, Sm, ρ_up, times, 3, [0.5, 0.5], [1.0, 1.0], [1.9, 2.1])
        @test size(det[2]) == (length(times), 2)
        @test maximum(abs, deg[6]) < 1e-10
        @test maximum(det[6]) > 1e-3
    end

    @testset "BLP measure" begin
        # Resonant pseudomode with J(Ω) = 4g²/κ = γ: the qubit decay is non-Markovian iff κ < 4γ.
        γ, Ω = 1.0, 2.0
        N_blp(κ) = blp_measure(Ω * Sz, Sm, [sqrt(γ * κ) / 2], [κ], [Ω]; n_dirs = 500)[1]
        @test N_blp(0.5) > 0.1
        @test N_blp(10.0) < 1e-6
    end

    @testset "HEOM convergence check" begin
        args = [(2.0 * Sz, Sz, Sm, ψ_plus * ψ_plus', 2.0, [0.5], [1.0], [1.5], 1e-2, 5)]
        depth = check_HEOM_convergence(NMCS.unconditional_QFI_worker, args, 2)
        @test depth isa Int && depth >= 2
        q, q_next = (NMCS.unconditional_QFI_worker(args[1]..., d) for d in (depth, depth + 1))
        @test maximum(abs, q - q_next) < 1e-5 || maximum(abs.(q - q_next) ./ max.(abs.(q), 1e-12)) < 1e-5
    end

    @testset "ultimate QFI rate: HEOM vs pseudomode embedding" begin
        Ω, κ, γ = 2.0, 1.0, 1.0
        H, dH, L = Ω * Sx, Sx, Sx - im * Sy
        g, κs, ωs = [sqrt(γ * κ / 2)], [κ], [-0.5]
        kw = (depth0 = 4, depth_step = 1, depth_max = 20, rtol = 1e-6, nev_gap = 2,
              method = :krylovkit, krylovdim = 30, gap_krylovdim = 60, tol = 1e-12, gap_tol = 1e-4)
        rh = ultimate_QFI_rate_HEOM(H, dH, L, g, κs, ωs; kw...)
        re = ultimate_QFI_rate_combined_system(H, dH, L, g, κs, ωs; kw...)
        @test rh.converged && re.converged
        @test isapprox(rh.rbar, re.rbar; rtol = 1e-4)
    end

    @testset "ultimate QFI rate: dense, Arpack and KrylovKit agree" begin
        # dense_max = 0 forces the sparse eigensolvers even for these small generators
        Ω, κ, γ = 2.0, 1.0, 1.0
        g, κs, ωs = [sqrt(γ * κ / 2)], [κ], [-0.5]
        kw = (depth0 = 6, depth_step = 1, depth_max = 20, rtol = 1e-7)
        r_dense = ultimate_QFI_rate_HEOM(Ω * Sx, Sx, Sm, g, κs, ωs; kw...)
        r_si    = ultimate_QFI_rate_HEOM(Ω * Sx, Sx, Sm, g, κs, ωs; kw..., method = :shiftinvert, dense_max = 0)
        r_kk    = ultimate_QFI_rate_HEOM(Ω * Sx, Sx, Sm, g, κs, ωs; kw..., method = :krylovkit, dense_max = 0,
                                         krylovdim = 30)
        @test r_dense.converged && r_si.converged && r_kk.converged
        @test isapprox(r_si.rbar, r_dense.rbar; rtol = 1e-6)
        @test isapprox(r_kk.rbar, r_dense.rbar; rtol = 1e-6)
    end

    @testset "ultimate QFI over time: HEOM vs pseudomode embedding" begin
        Ω, κ, γ, dp = 2.0, 1.0, 1.0, 1e-3
        H, dH = Ω * Sx, Sx
        g, κs, ωs = [sqrt(γ * κ / 2)], [κ], [-0.5]
        times = collect(0.0:0.5:10.0)
        ρ0 = ψ_up * ψ_up'
        Q_HEOM = ultimate_QFI_HEOM(H - dp/2 * dH, H + dp/2 * dH, Sm, ρ0, times, 12, g, κs, ωs, dp)
        Q_PM   = ultimate_QFI_combined_system(H - dp/2 * dH, H + dp/2 * dH, Sm, ρ0, times, 12, g, κs, ωs, dp)
        @test abs(Q_HEOM[1]) < 1e-6
        @test isapprox(Q_HEOM, Q_PM; rtol = 1e-6)
    end

    @testset "ultimate QFI rate = late-time slope of Q̄(t) (Markovian)" begin
        Ω, γ, dp = 2.0, 1.0, 1e-3
        H, dH = Ω * Sx, Sx
        r = ultimate_QFI_rate_reduced_markovian(H, dH, Sm, γ)
        Q = ultimate_QFI_reduced_markovian_system(H - dp/2 * dH, H + dp/2 * dH, Sm, ψ_up * ψ_up',
                                                  [0.0, 30.0, 40.0], γ, dp)
        @test r.rbar > 0
        @test isapprox((Q[3] - Q[2]) / 10, r.rbar; rtol = 1e-4)
    end

    @testset "η = 0: unconditional dynamics from cHEOM, HEOM and embedding" begin
        # Without detection one trajectory is deterministic, the record carries no information and
        # the QFI is that of the unconditional reduced state.
        H, dH = 2.0 * Sz, Sz
        g, κs, ωs = [0.5], [1.0], [1.5]
        ρ0 = ψ_plus * ψ_plus'
        T, dt, n = 4.0, 1e-4, 9
        t, FI, QFI = cHEOM_QFI_HD(H, dH, Sm, ρ0, T, 6, g, κs, ωs, [0.0];
                                  η = [0.0], Ntraj = 1, dt = dt, num_return_points = n)
        Q_exact = NMCS.unconditional_QFI_HEOM(H, dH, Sm, ρ0, t, 6, g, κs, ωs)   # adaptive ODE solver
        te, FIe, _, QFI_S = unrav_QFI_HD_combined_system_finiteEff(H, dH, Sm, ψ_plus, T, 6, g, κs, ωs;
                                η = [0.0], Ntraj = 1, dt = dt, N_returns = n, heom_benchmark = true)
        @test te == t
        @test maximum(FI) < 1e-5 && maximum(FIe) < 1e-5
        @test isapprox(QFI, Q_exact; rtol = 5e-3)                # Euler steps of size dt
        @test isapprox(QFI_S, Q_exact; rtol = 1e-3)
    end

    @testset "unraveling functions run" begin
        # Short runs of every unraveling: output sizes, finite and non-negative values
        H, dH = 2.0 * Sz, Sz
        g, κs, ωs = [0.5], [1.0], [1.5]
        ρ0 = ψ_up * ψ_up'
        T, dt, n, N = 0.5, 1e-3, 5, 4
        runs = [
            cHEOM_QFI_HD(H, dH, Sm, ρ0, T, 3, g, κs, ωs, [0.0]; η = [0.7], Ntraj = N, dt = dt, num_return_points = n),
            cHEOM_QFI_PD(H, dH, Sm, ρ0, T, 3, g, κs, ωs; η = [0.7], Ntraj = N, dt = dt, num_return_points = n),
            unrav_QFI_HD_combined_system(H, dH, Sm, ψ_up, T, 3, g, κs, ωs; Ntraj = N, dt = dt, N_returns = n),
            unrav_QFI_HD_combined_system_finiteEff(H, dH, Sm, ψ_up, T, 3, g, κs, ωs;
                                                   η = [0.7], Ntraj = N, dt = dt, N_returns = n),
            unrav_QFI_PD_combined_system(H, dH, Sm, ψ_up, T, 3, g, κs, ωs; Ntraj = N, dt = dt, N_returns = n),
            unrav_QFI_PD_combined_system_finiteEff(H, dH, Sm, ψ_up, T, 3, g, κs, ωs;
                                                   η = [0.7], Ntraj = N, dt = dt, N_returns = n),
            unrav_QFI_HD_reduced_system(H, dH, Sm, ψ_up, T, 1.0; Ntraj = N, dt = dt, N_returns = n),
            unrav_QFI_HD_reduced_system_finiteEff(H, dH, Sm, ψ_up, T, 1.0; η = 0.7, Ntraj = N, dt = dt, N_returns = n),
            unrav_QFI_PD_reduced_system(H, dH, Sm, ψ_up, T, 1.0; Ntraj = N, dt = dt, N_returns = n),
            unrav_QFI_PD_reduced_system_finiteEff(H, dH, Sm, ψ_up, T, 1.0; η = 0.7, Ntraj = N, dt = dt, N_returns = n),
        ]
        for (t, FI, QFI) in runs
            @test length(t) == length(FI) == length(QFI) == n
            @test all(isfinite, FI) && all(isfinite, QFI)
            @test all(>=(0), FI)
            @test all(>=(-1e-12), QFI)    # a vanishing pure-state QFI can come out as -1e-17 by rounding
        end
    end
end
