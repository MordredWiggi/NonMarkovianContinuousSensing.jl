using Test
using LinearAlgebra
using NonMarkovianContinuousSensing

const NMCS = NonMarkovianContinuousSensing

@testset "NonMarkovianContinuousSensing" begin
    Sx, Sy, Sz = spin_matrices(1/2)
    Sm     = Sx - im * Sy                       # σ₋ = |↓⟩⟨↑| in the basis |↑⟩, |↓⟩
    ψ_up   = ComplexF64[1, 0]
    ψ_plus = ComplexF64[1, 1] / sqrt(2)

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
        @test norm(transpose(w) * Lh) < 1e-12
        λ0, _ = NMCS.leading_eigenpairs(Lh; nev = 1, method = :shiftinvert)
        @test abs(λ0[1]) < 1e-10
        gap_dense = liouvillian_gap(Lh; drop_zero = true, nev = 6, method = :dense).gap
        gap_kk    = liouvillian_gap(Lh; drop_zero = true, nev = 6, method = :krylovkit).gap
        @test gap_dense > 0
        @test isapprox(gap_kk, gap_dense; rtol = 1e-8)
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

    @testset "η = 0: unconditional dynamics from cHEOM, HEOM and embedding" begin
        # Without detection one trajectory is deterministic, the record carries no information and
        # the QFI is that of the unconditional reduced state.
        H, dH = 2.0 * Sz, Sz
        g, κs, ωs = [0.5], [1.0], [1.5]
        ρ0 = ψ_plus * ψ_plus'
        T, dt, n = 4.0, 1e-4, 9
        t, FI, QFI = cHEOM_QFI_HD(H, dH, Sm, ρ0, T, 6, g, κs, ωs, [0.0];
                                  η = [0.0], Ntraj = 1, dt = dt, num_return_points = n)
        Q_exact = NMCS.unconditional_QFI_HEOM(H, dH, Sm, ρ0, t, 6, g, κs, ωs)
        te, FIe, _, QFI_S = unrav_QFI_HD_combined_system_finiteEff(H, dH, Sm, ψ_plus, T, 6, g, κs, ωs;
                                η = [0.0], Ntraj = 1, dt = dt, N_returns = n, heom_benchmark = true)
        @test te == t
        @test maximum(FI) < 1e-5 && maximum(FIe) < 1e-5
        @test isapprox(QFI, Q_exact; rtol = 5e-3)                # Euler steps of size dt
        @test isapprox(QFI_S, Q_exact; rtol = 1e-3)
    end
end
