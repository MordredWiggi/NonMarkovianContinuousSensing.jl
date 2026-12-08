# NonMarkovianContinuousSensing.jl

Quantum Fisher information (QFI) of continuously monitored open quantum systems coupled to
non-Markovian environments. The package computes

- the **non-Markovian unraveling QFI** $\tilde{\mathcal{Q}}$ of a continuous measurement (e.g. homodyne detection or photon counting) of the environment, i.e. the Fisher information of the measurement record plus the QFI of the conditional
  system state, from the **conditional HEOM (cHEOM)** (or from a Markovian pseudomode embedding as a benchmark).
- the **ultimate QFI** $\mathcal{Q}_U(t)$ of system and environment together, which bounds every measurement
  strategy, and its **asymptotic rate** $\bar{r} = \lim \mathcal{Q}_U(t)/t$;
- the same quantities for the **Markovian reference system**, and tools
  around them: the HEOM Liouvillian, Liouvillian gaps, the BLP measure of non-Markovianity and the
  bright/dark-mode populations of a multimode bath.

It accompanies the paper *Non-Markovianity as a Resource for Continuous Sensing* (see
[Citation](#citation)).

## Installation

The package can be installed from GitHub
```julia
using Pkg
Pkg.add(url = "https://github.com/<github-user>/NonMarkovianContinuousSensing.jl")
```


## Model and conventions

- **Environment.** The system with Hamiltonian $H_S$ couples through the operator $L$ to $M$
  damped bosonic pseudomodes described by
  $$
  H_{SC} = H_S + \sum_{j=1}^M \omega_j a_j^\dagger a_j + \sum_{j=1}^M g_j(L a_j^\dagger + L^\dagger a_j)\;.
  $$
  The pseudomodes lose excitations to their residual Markovian baths, described by Lindblad dissipators $\mathcal{D}[\sqrt{\kappa_j}a_j]$ with $\mathcal{D}[O]\rho= O\rho O^\dagger - \{O^\dagger O, \rho\}/2$, which amounts to a bath of the system with correlation function 
  $$
  \alpha(\tau) = \sum_{j=1}^M \alpha_j(\tau) \qquad \alpha_j(\tau) = g_j^2 e^{-i\omega_j\tau - \kappa_j \tau/2}\;.
  $$
  This is equivalent to a spectral density composed of a sum of Lorentzians
  $$
  J(\omega) = \sum_{j=1}^M J_j(\tau) \qquad J_j(\tau) = \frac{g_j^2 \kappa_j}{(\omega-\omega_j)^2 + \kappa_j^2/4}\;.
  $$
  The mode parameters $g_j$, $\kappa_j$, $\omega_j$ (and the detection
  parameters $\eta_j$, $\Phi_j$) are always passed as length-$M$ vectors. Units with $\hbar=1$.
- **Estimated parameter.** The unknown parameter $\lambda$ enters the system Hamiltonian $H_S=H_S(\lambda)$.
- **Detection.** The output of every pseudomode is monitored by its own detector, with efficiency $\eta_j$
  and, for homodyne detection (`HD`), local-oscillator phase $\Phi_j$, `PD` is photon counting. Functions
  ending in `_finiteEff` propagate mixed conditional states and allow $\eta<1$, while those without the suffix
  assume $\eta=1$ and propagate pure states.
- **Outputs.** The unraveling functions return `(t, FI, QFI)`: the time grid, the Fisher information of
  the measurement record and the QFI of the conditional state, each averaged over the trajectories.
  Their sum `FI .+ QFI` is the unraveling QFI. Optional outputs are appended as described in the
  docstrings (e.g. in `unrav_QFI_HD_combined_system`).
- **Truncation.** The HEOM keeps the auxiliary density operators with $\sum_j (n_j + m_j) \le k_\text{max}$, while the pseudomode embedding truncates every mode at $N_\text{max}$. Check convergence in the truncation, e.g. with `check_HEOM_convergence`. The rate functions raise the truncation themselves until $\bar{r}$ is converged.

## Example

A simple qubit with $H_S = \Omega \sigma_z/2$ whose frequency $\Omega$ is estimated. The qubit decays through $L=\sigma_-$ into a single
Lorentzian pseudomode, resonant with the qubit, whose output field is monitored by homodyne detection.

```julia
using Distributed
addprocs(12)
@everywhere using NonMarkovianContinuousSensing

Ω, γ, κ = 2.0, 1.0, 0.5
Sx, Sy, Sz = spin_matrices(1/2)
H, dH = Ω * Sz, Sz
L  = Sx - im * Sy
ψ0 = ComplexF64[1, 0]                         # initial state |↑⟩
ρ0 = ψ0 * ψ0'

# One pseudomode at ω = Ω
g, κs, ωs = [sqrt(γ * κ) / 2], [κ], [Ω]

# 1. Unraveling QFI under homodyne detection, from the conditional HEOM
T = 20.0
t, FI, QFI = cHEOM_QFI_HD(H, dH, L, ρ0, T, 4, g, κs, ωs, [0.0];
                          η = [1.0], Ntraj = 1000, dt = 1e-4, num_return_points = 200)
Q_unr = FI .+ QFI                             # FI of the record + QFI of the conditional state

# 2. Ultimate QFI via the deformed HEOM
dp = 1e-4
Q_U = ultimate_QFI_HEOM(H - dp/2 * dH, H + dp/2 * dH, L, ρ0, t, 8, g, κs, ωs, dp)
```

<p align="center">
  <img src="readme_example.png" width="700" alt="Time-rescaled unraveling QFI of the example under homodyne detection, its two components and the ultimate QFI">
</p>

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

Internal helpers such as `unconditional_QFI_HEOM`, `leading_eigenpairs`, ... are
available as `NonMarkovianContinuousSensing.leading_eigenpairs` etc.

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

The tests compare the independent routes against each other (cHEOM, HEOM and pseudomode embedding). They take a few minutes.

## Citation

If you found the code helpful for your research or if you use this package, please cite

> J. C. Schumann, R. Mattes, A. Cabot, P. Solanki, and I. Lesanovsky,
> *Non-Markovianity as a Resource for Continuous Sensing* (2026).

<!-- TODO: add the arXiv identifier / DOI of the paper -->

## License

MIT, see [LICENSE](LICENSE).
