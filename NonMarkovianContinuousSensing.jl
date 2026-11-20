module NonMarkovianContinuousSensing
using LinearAlgebra
using Distributed
using ProgressMeter
using Printf
using OrdinaryDiffEq
using SparseArrays
using Random
using KrylovKit

# General HEOM functions
include("HEOM_funcs.jl")
using .HEOM_funcs: BuildHEOM, auxiliaryIndices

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

end
