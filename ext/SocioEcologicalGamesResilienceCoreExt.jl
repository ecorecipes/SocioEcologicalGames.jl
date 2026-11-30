module SocioEcologicalGamesResilienceCoreExt

using LinearAlgebra: norm
using ResilienceCore: ResilienceCore, ContinuousJacobian, DerivationEvent, ModelLedger
using SocioEcologicalGames: SocioEcologicalGames, CoreResult, FishWarEquilibrium,
                            OstromCPRModel, StackelbergSolution, cpr_equilibria,
                            cpr_jacobian, cpr_rhs

function _select_cpr_equilibrium(model::OstromCPRModel)
    eqs = cpr_equilibria(model)
    # Prefer stable interior equilibrium, then stable full_cooperation, then any stable
    for target in (:interior, :full_cooperation, :full_defection)
        for e in eqs
            if e.is_stable && e.regime === target
                return copy(e.state)
            end
        end
    end
    for e in eqs
        e.is_stable && return copy(e.state)
    end
    return throw(ArgumentError("no stable equilibrium found for OstromCPRModel; pass an explicit state `u` to ResilienceCore.linearise"))
end

function ResilienceCore.linearise(model::OstromCPRModel,
                                  u::Union{Nothing,AbstractVector{<:Real}}=nothing;
                                  t::Real=0.0, tol::Real=1e-7, check::Bool=true,
                                  equilibrium::Union{Nothing,AbstractVector{<:Real}}=nothing)
    u_vec = u === nothing ? _select_cpr_equilibrium(model) : Float64.(u)
    tf = Float64(t)
    if check
        res = cpr_rhs(model, u_vec, tf)
        r_inf = norm(res, Inf)
        scale = max(1.0, norm(u_vec, Inf))
        r_inf <= Float64(tol) * scale ||
            throw(ArgumentError("OstromCPRModel state u = $u_vec is not an equilibrium (‖f(u)‖∞ = $r_inf > $(Float64(tol) * scale)); pass check = false to linearise anyway"))
    end
    J = cpr_jacobian(model, u_vec)
    eq = equilibrium === nothing ? u_vec : Float64.(equilibrium)
    return ContinuousJacobian(J, eq)
end

# ------------------------------------------------------------------------------
# Provenance Derivation Events & Ledgers
# ------------------------------------------------------------------------------

function ResilienceCore.derivation_events(model::OstromCPRModel;
                                          name::Symbol=:ostrom_cpr_model,
                                          note::AbstractString="")
    eqs = cpr_equilibria(model)
    n_stable = count(e -> e.is_stable, eqs)
    witness = Dict{Symbol,Any}(:K => model.K,
                               :r => model.r,
                               :n_users => model.n_users,
                               :ostracism_max => model.ostracism_max,
                               :n_equilibria => length(eqs),
                               :n_stable_equilibria => n_stable,
                               :bistable => n_stable >= 2)
    summary_note = isempty(note) ?
                   "Ostrom CPR model (K = $(model.K), omega_max = $(model.ostracism_max), $n_stable stable equilibrium branch(es))" :
                   String(note)
    ev = DerivationEvent(:derive, name;
                         inputs=Symbol[:ostrom_cpr_parameters],
                         witness=witness,
                         verification=:checked_runtime,
                         error_bound=0.0,
                         note=summary_note)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(model::OstromCPRModel;
                                          name::Symbol=:ostrom_cpr_model,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(model; name, note)
    meta = Dict{Symbol,Any}(:source => :ostrom_cpr_model,
                            :ostracism_max => model.ostracism_max)
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(eq::FishWarEquilibrium;
                                          name::Symbol=:great_fish_war,
                                          note::AbstractString="")
    witness = Dict{Symbol,Any}(:n_players => eq.model.n_players,
                               :alpha => eq.model.alpha,
                               :nash_steady_state => eq.nash_steady_state,
                               :coop_steady_state => eq.coop_steady_state,
                               :biomass_ratio => eq.biomass_ratio,
                               :yield_ratio => eq.yield_ratio,
                               :welfare_dissipation => eq.welfare_dissipation)
    summary_note = isempty(note) ?
                   "Levhari-Mirman Great Fish War (N = $(eq.model.n_players), biomass ratio = $(round(eq.biomass_ratio; digits=4)))" :
                   String(note)
    ev = DerivationEvent(:derive, name;
                         inputs=Symbol[:great_fish_war_model],
                         witness=witness,
                         verification=:checked_runtime,
                         error_bound=0.0,
                         note=summary_note)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(eq::FishWarEquilibrium;
                                          name::Symbol=:great_fish_war,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(eq; name, note)
    meta = Dict{Symbol,Any}(:source => :great_fish_war,
                            :n_players => eq.model.n_players)
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(sol::StackelbergSolution;
                                          name::Symbol=:stackelberg_sse,
                                          note::AbstractString="")
    witness = Dict{Symbol,Any}(:follower_action => sol.follower_action_name,
                               :leader_payoff => sol.leader_payoff,
                               :follower_payoff => sol.follower_payoff,
                               :is_pure => sol.is_pure)
    summary_note = isempty(note) ?
                   "Strong Stackelberg Equilibrium (follower :$(sol.follower_action_name), u_L = $(round(sol.leader_payoff; digits=4)))" :
                   String(note)
    ev = DerivationEvent(:derive, name;
                         inputs=Symbol[:stackelberg_game],
                         witness=witness,
                         verification=:checked_runtime,
                         error_bound=0.0,
                         note=summary_note)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(sol::StackelbergSolution;
                                          name::Symbol=:stackelberg_sse,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(sol; name, note)
    meta = Dict{Symbol,Any}(:source => :stackelberg_sse,
                            :follower_action => sol.follower_action_name)
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(res::CoreResult;
                                          name::Symbol=:cooperative_core,
                                          note::AbstractString="")
    witness = Dict{Symbol,Any}(:nonempty => res.nonempty,
                               :least_core_epsilon => res.least_core_epsilon,
                               :max_excess => res.max_excess,
                               :n_players => length(res.player_names))
    summary_note = isempty(note) ?
                   "Cooperative core check (nonempty = $(res.nonempty), eps* = $(round(res.least_core_epsilon; digits=4)))" :
                   String(note)
    ev = DerivationEvent(:derive, name;
                         inputs=Symbol[:cooperative_game],
                         witness=witness,
                         verification=:checked_runtime,
                         error_bound=0.0,
                         note=summary_note)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(res::CoreResult;
                                          name::Symbol=:cooperative_core,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(res; name, note)
    meta = Dict{Symbol,Any}(:source => :cooperative_core, :nonempty => res.nonempty)
    return ModelLedger(name, evs, meta)
end

end # module SocioEcologicalGamesResilienceCoreExt
