# Typed domain exceptions for SocioEcologicalGames (ADR 0013 & ADR 0009).
# Note: never define or export `:ConvergenceError` (reserved across sibling packages).

"""
    GameTheoryError <: Exception

Abstract root exception type for domain errors raised by `SocioEcologicalGames`. Concrete
subtypes are [`InfeasibleCoreError`](@ref), [`MechanismError`](@ref),
[`EquilibriumError`](@ref), and [`MissingGameExtensionError`](@ref).
"""
abstract type GameTheoryError <: Exception end

"""
    InfeasibleCoreError(message; least_core_epsilon = nothing)

Raised when a cooperative game has an empty core (failing Bondareva–Shapley balancedness)
or empty imputation set, or when a core or nucleolus linear programme fails to solve.
Carries `least_core_epsilon` when available.
"""
struct InfeasibleCoreError <: GameTheoryError
    message::String
    least_core_epsilon::Union{Nothing,Float64}
    function InfeasibleCoreError(message::AbstractString;
                                 least_core_epsilon::Union{Nothing,Real}=nothing)
        eps = least_core_epsilon === nothing ? nothing : Float64(least_core_epsilon)
        return new(String(message), eps)
    end
end

function Base.showerror(io::IO, e::InfeasibleCoreError)
    print(io, "InfeasibleCoreError: ", e.message)
    if e.least_core_epsilon !== nothing
        print(io, " (least-core epsilon = ", round(e.least_core_epsilon; sigdigits=6), ")")
    end
    return nothing
end

"""
    MechanismError(message; reason = :infeasible)

Raised when a conservation mechanism design problem (VCG reverse auction, discriminatory
auction, PES screening contract, or biodiversity offset calculation) is infeasible,
violates incentive-compatibility or participation constraints, or contains an unpriced
pivotal monopolist.
"""
struct MechanismError <: GameTheoryError
    message::String
    reason::Symbol
    function MechanismError(message::AbstractString; reason::Symbol=:infeasible)
        return new(String(message), reason)
    end
end

function Base.showerror(io::IO, e::MechanismError)
    print(io, "MechanismError: ", e.message)
    if e.reason !== :unknown
        print(io, " (reason: :", e.reason, ")")
    end
    return nothing
end

"""
    EquilibriumError(message; solver = :unknown)

Raised when an equilibrium solver (such as [`lemke_howson`](@ref),
[`solve_stackelberg`](@ref), [`solve_markov_game`](@ref), or [`cpr_equilibria`](@ref))
encounters an infeasible subproblem, singular pivot, or fails to reach the requested
tolerance within the iteration budget.
"""
struct EquilibriumError <: GameTheoryError
    message::String
    solver::Symbol
    function EquilibriumError(message::AbstractString; solver::Symbol=:unknown)
        return new(String(message), solver)
    end
end

function Base.showerror(io::IO, e::EquilibriumError)
    print(io, "EquilibriumError: ", e.message)
    if e.solver !== :unknown
        print(io, " (solver: :", e.solver, ")")
    end
    return nothing
end

"""
    MissingGameExtensionError(operation::Symbol, package::Symbol)

Raised when an optional weak-dependency extension entry point (`operation`) is called before
its companion `package` (`DecisionAnalysis`, `ResilienceCore`, or `AdaptiveManagement`) has
been loaded via `using <package>`.
"""
struct MissingGameExtensionError <: GameTheoryError
    operation::Symbol
    package::Symbol
end

function Base.showerror(io::IO, e::MissingGameExtensionError)
    print(io, "MissingGameExtensionError: `", e.operation,
          "` requires the weak-dependency package `", e.package, "`; run `using ",
          e.package, "` first.")
    return nothing
end
