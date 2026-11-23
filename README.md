# NonMarkovianContinuousSensing.jl

Quantum Fisher information (QFI) of continuously monitored open quantum systems coupled to
non-Markovian environments. The package computes

- the **unraveling QFI** of a continuous measurement (homodyne detection or photon counting) of the
  environment, i.e. the Fisher information of the measurement record plus the QFI of the conditional
  system state, from the **conditional HEOM (cHEOM)** or from a **Markovian pseudomode embedding**;
- the **ultimate QFI** Q̄(t) of system and environment together, which bounds every measurement
  strategy, and its **asymptotic rate** r̄ = lim Q̄(t)/t;
- the same quantities for the **Markovian reference** (system decaying into a flat bath), and tools
  around them: the HEOM Liouvillian, Liouvillian gaps, the BLP measure of non-Markovianity and the
  bright/dark-mode populations of a multimode bath.

It accompanies the paper *Non-Markovianity as a Resource for Continuous Sensing* (see
[Citation](#citation)).

## Installation

The package is installed from GitHub
```julia
using Pkg
Pkg.add(url = "https://github.com/<github-user>/NonMarkovianContinuousSensing.jl")
```


## Example

A qubit `H = Ω σ_z` whose frequency `Ω` is estimated. The qubit decays through `L = σ₋` into a single
Lorentzian pseudomode, resonant with the qubit, whose output field is monitored by homodyne detection.

```julia
using Distributed
addprocs(4)                                   # optional: parallelization for the trajectories
@everywhere using NonMarkovianContinuousSensing

Ω, γ, κ = 2.0, 1.0, 0.5
Sx, Sy, Sz = spin_matrices(1/2)
H, dH = Ω * Sz, Sz
L  = Sx - im * Sy
ψ0 = ComplexF64[1, 0]                         # initial state |↑⟩
ρ0 = ψ0 * ψ0'

# One pseudomode at ω = Ω
g, κs, ωs = [sqrt(γ * κ) / 2], [κ], [Ω]

# 1. Homodyne detection HEOM
T = 20.0
t, FI, QFI = cHEOM_QFI_HD(H, dH, L, ρ0, T, 4, g, κs, ωs, [0.0];
                          η = [1.0], Ntraj = 200, dt = 1e-3, num_return_points = 200)
F_nonMarkov = FI .+ QFI

# 2. Markovian reference: qubit decaying into a flat bath
_, FI_M, QFI_M = unrav_QFI_HD_reduced_system_finiteEff(H, dH, L, ψ0, T, γ;
                                                       η = 1.0, Ntraj = 200, dt = 1e-3, N_returns = 200)
F_Markov = FI_M .+ QFI_M

# 3. Ultimate QFI via the deformed HEOM
dp = 1e-4
Q_ult = ultimate_QFI_HEOM(H - dp/2 * dH, H + dp/2 * dH, L, ρ0, t, 8, g, κs, ωs, dp)

# 4. Asymptotic rate r̄ = lim Q̄(t)/t 
r = ultimate_QFI_rate_HEOM(Ω * Sx, Sx, L, g, κs, ωs; depth0 = 4, depth_step = 1)
r.rbar, r.converged, r.depth
r_flat = ultimate_QFI_rate_reduced_markovian(Ω * Sx, Sx, L, γ).rbar
```


## Model and conventions

- **Environment.** The system (Hamiltonian `H`, dimension `d`) couples through the operator `L` to `M`
  damped bosonic pseudomodes,

      H_SE = H + Σⱼ [ωⱼ aⱼ†aⱼ + gⱼ (aⱼ L† + aⱼ† L)],   loss Σⱼ κⱼ 𝒟[aⱼ], with 𝒟[aⱼ]O = aⱼOaⱼ† - {aⱼ†aⱼ,O}/2

  i.e. to a bath with correlation functions αⱼ(τ) = gⱼ² exp(-iωⱼτ - κⱼτ/2) and the Lorentzian spectral
  density Jⱼ(ω) = gⱼ² κⱼ / ((ω - ωⱼ)² + κⱼ²/4). The mode parameters `g`, `κ`, `ω` (and the detection
  parameters `η`, `Φ`) are always length-`M` vectors, also for `M = 1`. Units with ħ = 1.
- **Estimated parameter.** θ enters the system Hamiltonian `H`.
- **Detection.** The output of every pseudomode is monitored by its own detector, with efficiency `ηⱼ`
  and, for homodyne detection (`HD`), local-oscillator phase `Φⱼ`, `PD` is photon counting. Functions
  ending in `_finiteEff` propagate mixed conditional states and allow `η < 1`, while those without the suffix
  assume `η = 1` and propagate pure states.
- **Outputs.** The unraveling functions return `(t, FI, QFI)`: the time grid, the Fisher information of
  the measurement record and the QFI of the conditional state, each averaged over the trajectories.
  Their sum `FI .+ QFI` is the unraveling QFI. Optional outputs are appended as described in the
  docstrings (`?unrav_QFI_HD_combined_system`).
- **Truncation.** The HEOM keeps the auxiliary density operators with Σⱼ(nⱼ + mⱼ) ≤ `k_max`, while the pseudomode embedding truncates every mode at `N_fock`. Check convergence in the truncation, e.g. with `check_HEOM_convergence`. The rate functions raise the truncation themselves until r̄ is converged.

## Functions

| Task | Functions |
|---|---|
| Unraveling QFI, conditional HEOM | `cHEOM_QFI_HD`, `cHEOM_QFI_PD` |
| Unraveling QFI, pseudomode embedding | `unrav_QFI_HD_combined_system`, `unrav_QFI_HD_combined_system_finiteEff`, `unrav_QFI_PD_combined_system`, `unrav_QFI_PD_combined_system_finiteEff` |
| Unraveling QFI, Markovian reference | `unrav_QFI_HD_reduced_system`, `unrav_QFI_HD_reduced_system_finiteEff`, `unrav_QFI_PD_reduced_system`, `unrav_QFI_PD_reduced_system_finiteEff` |
| Ultimate QFI Q̄(t) | `ultimate_QFI_HEOM`, `ultimate_QFI_combined_system`, `ultimate_QFI_reduced_markovian_system` |
| Asymptotic rate r̄ | `ultimate_QFI_rate_HEOM`, `ultimate_QFI_rate_combined_system`, `ultimate_QFI_rate_reduced_markovian` |
| Building blocks | `BuildHEOM`, `build_combined_system`, `spin_matrices`, `liouvillian_gap`, `check_HEOM_convergence` |
| Bath characterisation | `blp_measure`, `bright_dark_dynamics_combined_system` |

Internal helpers such as `compute_QFI`, `unconditional_QFI_HEOM` or `leading_eigenpairs` are
available as `NonMarkovianContinuousSensing.compute_QFI` etc.

## Parallelization

The trajectory averages are distributed over all [Distributed.jl](https://docs.julialang.org/en/v1/stdlib/Distributed/)
workers, without workers they run on the main process. Load the package on every worker:

```julia
using Distributed
addprocs(8)
@everywhere using NonMarkovianContinuousSensing, LinearAlgebra
@everywhere BLAS.set_num_threads(1)
```

Workers started with `addprocs(n)` on the same machine use the active project. Workers on other nodes
(e.g. through `SlurmClusterManager`) need it passed explicitly:
`addprocs(manager; exeflags = `--project=$(Base.active_project())`)`.

## Tests

```julia
using Pkg
Pkg.test("NonMarkovianContinuousSensing")
```

The tests compare the independent routes against each other (cHEOM, HEOM and pseudomode embedding;
dense, Arpack and KrylovKit eigensolvers) and against analytic limits. They take a few minutes.

## Citation

If you use this package, please cite

> J. C. Schumann, R. Mattes, A. Cabot, I. Lesanovsky, and P. Solanki,
> *Non-Markovianity as a Resource for Continuous Sensing* (2026).

<!-- TODO: add the arXiv identifier / DOI of the paper -->

## License

MIT, see [LICENSE](LICENSE).
