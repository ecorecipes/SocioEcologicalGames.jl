module SocioEcologicalGamesDecisionAnalysisExt

using DecisionAnalysis: DecisionAnalysis
using LinearAlgebra: dot
using SocioEcologicalGames: SocioEcologicalGames, CPRSimulation,
    ConservationEnforcementGame, EnforcementSolution,
    GoodhartAuditResult, GovernanceAction, MultitaskAgencyGame,
    MultitaskAgencySolution, NoIntervention, OstromCPRModel,
    StackelbergGame, StackelbergSolution, apply_action, outcome,
    simulate_cpr, solve_multitask_agency, with_parameters

function _normalise_named_pairs(items, label::AbstractString)
    if items isa NamedTuple
        isempty(items) && throw(ArgumentError("$label must not be empty"))
        return Pair{Symbol, Any}[Symbol(k) => v for (k, v) in pairs(items)]
    end
    out = Pair{Symbol, Any}[]
    for item in items
        item isa Pair ||
            throw(ArgumentError("$label must be a NamedTuple or collection of `name => value` pairs"))
        push!(out, Symbol(first(item)) => last(item))
    end
    isempty(out) && throw(ArgumentError("$label must not be empty"))
    nms = Symbol[first(p) for p in out]
    allunique(nms) || throw(ArgumentError("$label names must be distinct: $nms"))
    return out
end

function _extract_leader_vector(strat, m::Int, action_labels::Vector{Symbol})
    if strat isa StackelbergSolution
        length(strat.leader_strategy) == m ||
            throw(ArgumentError("StackelbergSolution strategy length $(length(strat.leader_strategy)) != $m"))
        return strat.leader_strategy
    elseif strat isa EnforcementSolution
        length(strat.coverage) == m ||
            throw(ArgumentError("EnforcementSolution coverage length $(length(strat.coverage)) != $m"))
        return strat.coverage
    elseif strat isa AbstractVector{<:Real}
        length(strat) == m ||
            throw(ArgumentError("strategy vector length $(length(strat)) != $m"))
        return Float64.(strat)
    elseif strat isa Integer
        (1 <= strat <= m) ||
            throw(ArgumentError("pure leader action index $strat out of range 1:$m"))
        v = zeros(Float64, m)
        v[Int(strat)] = 1.0
        return v
    elseif strat isa Union{Symbol, AbstractString}
        sym = Symbol(strat)
        idx = findfirst(==(sym), action_labels)
        idx === nothing &&
            throw(ArgumentError("unknown leader action :$sym; available $action_labels"))
        v = zeros(Float64, m)
        v[idx] = 1.0
        return v
    end
    return throw(ArgumentError("unsupported leader strategy type $(typeof(strat))"))
end

function _eval_leader_payoff(game::StackelbergGame, strat, tol::Float64)
    m, n = size(game.leader_payoff)
    x = _extract_leader_vector(strat, m, game.leader_actions)
    f_vals = vec(transpose(game.follower_payoff) * x)
    f_max = maximum(f_vals)
    # Strong Stackelberg tie-breaking among follower best responses
    best_uL = -Inf
    for j in 1:n
        if f_vals[j] >= f_max - tol
            uL = dot(x, view(game.leader_payoff, :, j))
            if uL > best_uL
                best_uL = uL
            end
        end
    end
    return best_uL
end

function _eval_leader_payoff(ceg::ConservationEnforcementGame, strat, tol::Float64)
    K = length(ceg.site_names)
    c = _extract_leader_vector(strat, K, ceg.site_names)
    f_vals = Float64[
        ceg.poacher_reward[j] -
            c[j] * ceg.detection_prob[j] *
            (ceg.poacher_reward[j] + ceg.poacher_penalty[j]) for j in 1:K
    ]
    f_max = maximum(f_vals)
    best_uL = -Inf
    for j in 1:K
        if f_vals[j] >= f_max - tol
            uL = c[j] * ceg.detection_prob[j] *
                (ceg.ranger_interdiction_bonus[j] + ceg.ecological_value[j]) -
                ceg.ecological_value[j]
            if uL > best_uL
                best_uL = uL
            end
        end
    end
    return best_uL
end

function _stackelberg_decision_problem(
        strategies, scenarios; belief = nothing,
        baseline::Union{
            Nothing, Symbol,
            AbstractString,
        } = nothing,
        tol::Real = 1.0e-9
    )
    strat_pairs = _normalise_named_pairs(strategies, "strategies")
    sc_pairs = _normalise_named_pairs(scenarios, "scenarios")
    act_names = Symbol[first(p) for p in strat_pairs]
    sc_names = Symbol[first(p) for p in sc_pairs]
    nA = length(strat_pairs)
    nS = length(sc_pairs)
    tf = Float64(tol)
    Q = Matrix{Float64}(undef, nA, nS)

    for s in 1:nS
        sc = last(sc_pairs[s])
        (sc isa StackelbergGame || sc isa ConservationEnforcementGame) ||
            throw(ArgumentError("scenario :$(sc_names[s]) must be a StackelbergGame or ConservationEnforcementGame, got $(typeof(sc))"))
        for a in 1:nA
            Q[a, s] = _eval_leader_payoff(sc, last(strat_pairs[a]), tf)
        end
    end

    pt = DecisionAnalysis.PayoffTable(act_names, sc_names, Q)
    bel = belief === nothing ?
        DecisionAnalysis.FiniteBelief(sc_names, fill(1.0 / nS, nS)) : belief
    base_sym = baseline === nothing ? nothing : Symbol(baseline)
    return DecisionAnalysis.DecisionProblem(pt, bel; baseline = base_sym)
end

function _apply_cpr_action(model::OstromCPRModel, action)
    if action isa NoIntervention
        return model
    elseif action isa GovernanceAction || action isa NamedTuple
        return apply_action(model, action)
    end
    return throw(ArgumentError("unsupported CPR governance action type $(typeof(action))"))
end

function _eval_cpr_utility(sim::CPRSimulation, utility)
    if utility isa Function
        return Float64(utility(sim))
    end
    o = outcome(sim)
    if utility === :final_resource
        return Float64(o.final_resource)
    elseif utility === :final_cooperators
        return Float64(o.final_cooperators)
    elseif utility === :mean_resource
        return Float64(o.mean_resource)
    elseif utility === :mean_cooperators
        return Float64(o.mean_cooperators)
    elseif utility === :mean_welfare
        return Float64(o.mean_welfare)
    elseif utility === :total_harvest
        return Float64(o.total_harvest)
    elseif utility === :cooperation_sustained
        return Float64(o.cooperation_sustained)
    end
    return throw(ArgumentError("unsupported utility :$utility; use :final_resource, :final_cooperators, :mean_resource, :mean_cooperators, :mean_welfare, :total_harvest, :cooperation_sustained, or a callable f(sim) -> Real"))
end

function _governance_decision_problem(
        model::OstromCPRModel, actions, scenarios;
        utility::Union{Symbol, Function} = :final_resource,
        tspan::Tuple{Real, Real} = (0.0, 200.0), dt::Real = 0.05,
        belief = nothing,
        baseline::Union{
            Nothing, Symbol,
            AbstractString,
        } = nothing
    )
    act_pairs = _normalise_named_pairs(actions, "actions")
    sc_pairs = _normalise_named_pairs(scenarios, "scenarios")
    act_names = Symbol[first(p) for p in act_pairs]
    sc_names = Symbol[first(p) for p in sc_pairs]
    nA = length(act_pairs)
    nS = length(sc_pairs)
    Q = Matrix{Float64}(undef, nA, nS)

    for s in 1:nS
        θ = last(sc_pairs[s])
        θ isa NamedTuple ||
            throw(ArgumentError("scenario :$(sc_names[s]) must be a NamedTuple of OstromCPRModel parameter overrides"))
        m_s = with_parameters(model, θ)
        for a in 1:nA
            m_as = _apply_cpr_action(m_s, last(act_pairs[a]))
            sim = simulate_cpr(m_as; tspan, dt)
            Q[a, s] = _eval_cpr_utility(sim, utility)
        end
    end

    pt = DecisionAnalysis.PayoffTable(act_names, sc_names, Q)
    bel = belief === nothing ?
        DecisionAnalysis.FiniteBelief(sc_names, fill(1.0 / nS, nS)) : belief
    base_sym = baseline === nothing ? nothing : Symbol(baseline)
    return DecisionAnalysis.DecisionProblem(pt, bel; baseline = base_sym)
end

function _goodhart_blackwell_audit(
        game::MultitaskAgencyGame,
        proxy_exp::DecisionAnalysis.Experiment,
        ref_exp::DecisionAnalysis.Experiment;
        deficiency_scale::Real = 4.0,
        nonnegative_slopes::Bool = false
    )
    kappa = Float64(deficiency_scale)
    (isfinite(kappa) && kappa >= 0.0) ||
        throw(ArgumentError("deficiency_scale must be finite and nonnegative, got $deficiency_scale"))
    delta = Float64(DecisionAnalysis.deficiency(proxy_exp, ref_exp))
    garb = DecisionAnalysis.is_garbling(proxy_exp, ref_exp)
    ref_sol = solve_multitask_agency(game; allow_audit = true, nonnegative_slopes)
    no_audit_sol = solve_multitask_agency(game; allow_audit = false, nonnegative_slopes)

    eff_sigma, proxy_sol = if delta >= 1.0 - 1.0e-12
        (Inf, no_audit_sol)
    else
        infl_var = kappa * delta / (1.0 - delta)
        sigma_eff = if game.sigma_audit > 0.0
            game.sigma_audit * sqrt(1.0 + infl_var)
        else
            delta <= 0.0 ? 0.0 : max(game.sigma_obs, 1.0) * sqrt(infl_var)
        end
        game_proxy = MultitaskAgencyGame(;
            v_obs = game.v_obs,
            v_res = game.v_res,
            c_11 = game.c_11,
            c_12 = game.c_12,
            c_22 = game.c_22,
            g_11 = game.g_11,
            g_12 = game.g_12,
            h_1 = game.h_1,
            h_2 = game.h_2,
            sigma_obs = game.sigma_obs,
            sigma_audit = sigma_eff,
            noise_cov = game.noise_cov,
            risk_aversion = game.risk_aversion,
            intrinsic_obs = game.intrinsic_obs,
            intrinsic_res = game.intrinsic_res,
            reservation_utility = game.reservation_utility
        )
        (sigma_eff, solve_multitask_agency(game_proxy; allow_audit = true, nonnegative_slopes))
    end

    w_loss = ref_sol.total_surplus - proxy_sol.total_surplus
    if w_loss < 0.0 && w_loss > -1.0e-12
        w_loss = 0.0
    end

    return GoodhartAuditResult(
        delta,
        garb,
        eff_sigma,
        ref_sol,
        proxy_sol,
        no_audit_sol,
        proxy_sol.beta_obs - ref_sol.beta_obs,
        proxy_sol.beta_audit - ref_sol.beta_audit,
        ref_sol.e_res - proxy_sol.e_res,
        w_loss,
        proxy_sol.coerced_resilience_induced
    )
end

end # module SocioEcologicalGamesDecisionAnalysisExt
