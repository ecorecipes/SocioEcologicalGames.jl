using Test
using SocioEcologicalGames
using JuMP
using LinearAlgebra
using Random
using Statistics
using Tables

@testset "SocioEcologicalGames" begin
    # Must run BEFORE loading weak-dependency packages so MissingGameExtensionError
    # stubs are genuinely exercised.
    include("test_extension_stubs.jl")

    using AdaptiveManagement: AdaptiveManagement
    using DecisionAnalysis: DecisionAnalysis
    using HiGHS: HiGHS
    using JSON: JSON
    using ResilienceCore: ResilienceCore

    include("test_normal_form.jl")
    include("test_p2_gaps.jl")
    include("test_stackelberg.jl")
    include("test_dynamic_games.jl")
    include("test_cooperative.jl")
    include("test_ostrom_cpr.jl")
    include("test_mechanisms.jl")
    include("test_principal_agent.jl")
    include("test_mcda_social.jl")
    include("test_extensions.jl")
    include("test_algebraic_laws.jl")
    include("test_validation.jl")
    include("test_docstrings.jl")
    include("test_aqua.jl")
    include("test_jet.jl")
end
