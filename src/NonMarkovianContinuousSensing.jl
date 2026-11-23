module NonMarkovianContinuousSensing
using LinearAlgebra
using Distributed
using ProgressMeter
using Printf
using OrdinaryDiffEq
using SparseArrays
using Random
using KrylovKit
using Arpack

# General HEOM functions
include("HEOM_funcs.jl")

# Shared helpers
include("Helpers.jl")

# cHEOM QFI functions
include("cHEOM_QFI.jl")

# Trajectory kernels of the Markovian unravelings (combined and reduced system)
include("MarkovianUnravelings.jl")

# Markovian embedding combined system + pseudomode
include("CombinedSystem.jl")

# Reduced system with fully Markovian bath
include("ReducedMarkovianSystem.jl")

# Ultimate system-environment QFI and its asymptotic rate
include("UltimateQFI.jl")

# BLP measure of non-Markovianity
include("NonMarkovMeasure.jl")

export BuildHEOM, spin_matrices, check_HEOM_convergence, liouvillian_gap
export cHEOM_QFI_HD, cHEOM_QFI_PD
export build_combined_system, unrav_QFI_HD_combined_system_finiteEff, unrav_QFI_HD_combined_system,
       unrav_QFI_PD_combined_system_finiteEff, unrav_QFI_PD_combined_system, bright_dark_dynamics_combined_system
export unrav_QFI_HD_reduced_system_finiteEff, unrav_QFI_HD_reduced_system,
       unrav_QFI_PD_reduced_system_finiteEff, unrav_QFI_PD_reduced_system
export ultimate_QFI_HEOM, ultimate_QFI_combined_system, ultimate_QFI_reduced_markovian_system,
       ultimate_QFI_rate_HEOM, ultimate_QFI_rate_combined_system, ultimate_QFI_rate_reduced_markovian
export blp_measure

function __init__()
    KRYLOV_THREADS[] = Threads.nthreads()
end

end