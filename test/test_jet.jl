using JET
using SocioEcologicalGames
using Test

@testset "JET static analysis" begin
    JET.test_package(SocioEcologicalGames; target_modules = (SocioEcologicalGames,), toplevel_logger = nothing)
end
