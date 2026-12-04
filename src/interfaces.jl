# Ecosystem interfaces: EcologicalInterfaces adapter verbs, weak-dependency extension
# stubs (zero precompilation method overwrites), Tables.jl row tables, and Base.show displays.

# ------------------------------------------------------------------------------
# Typed Governance Action (EcologicalInterfaces.AbstractEcologicalAction)
# ------------------------------------------------------------------------------

"""
    GovernanceAction(name, updates::NamedTuple)
    GovernanceAction(updates::NamedTuple)

An `EcologicalInterfaces.AbstractEcologicalAction` encoding an institutional or regulatory
intervention (for example strengthening social ostracism `ostracism_max = 2.0`, lowering
enforcement threshold `ostracism_threshold = 0.35`, or tightening cooperative effort limits
`e_c = 0.30`) applied to an [`OstromCPRModel`](@ref) or [`GreatFishWarModel`](@ref) via
`apply_action`.
"""
struct GovernanceAction{NT <: NamedTuple} <: AbstractEcologicalAction
    name::Symbol
    updates::NT
    function GovernanceAction(
            name::Union{Symbol, AbstractString},
            updates::NT
        ) where {NT <: NamedTuple}
        return new{NT}(Symbol(name), updates)
    end
end
GovernanceAction(updates::NamedTuple) = GovernanceAction(:governance, updates)

# ------------------------------------------------------------------------------
# EcologicalInterfaces Adapter Verbs
# ------------------------------------------------------------------------------

function with_parameters(model::OstromCPRModel, θ::NamedTuple)
    return OstromCPRModel(;
        r = get(θ, :r, model.r),
        K = get(θ, :K, model.K),
        n_users = get(θ, :n_users, model.n_users),
        e_c = get(θ, :e_c, model.e_c),
        e_d = get(θ, :e_d, model.e_d),
        alpha = get(θ, :alpha, model.alpha),
        q = get(θ, :q, model.q),
        price = get(θ, :price, model.price),
        wage = get(θ, :wage, model.wage),
        ostracism_max = get(θ, :ostracism_max, model.ostracism_max),
        ostracism_steepness = get(
            θ, :ostracism_steepness,
            model.ostracism_steepness
        ),
        ostracism_threshold = get(
            θ, :ostracism_threshold,
            model.ostracism_threshold
        ),
        adaptation_rate = get(θ, :adaptation_rate, model.adaptation_rate),
        initial_state = get(θ, :initial_state, model.initial_state)
    )
end

function apply_action(model::OstromCPRModel, action::GovernanceAction)
    return with_parameters(model, action.updates)
end
apply_action(model::OstromCPRModel, action::NamedTuple) = with_parameters(model, action)

function simulate(
        model::OstromCPRModel; rng::AbstractRNG = Xoshiro(1),
        tspan::Tuple{Real, Real} = (0.0, 200.0), dt::Real = 0.05
    )
    _ = rng
    return simulate_cpr(model; tspan, dt)
end

function outcome(sim::CPRSimulation)
    n = length(sim.times)
    i0 = max(1, div(n, 2))
    r_tail = view(sim.resource, i0:n)
    fc_tail = view(sim.cooperators, i0:n)
    w_tail = Float64[
        sim.cooperators[k] * sim.payoff_cooperator[k] +
            (1.0 - sim.cooperators[k]) * sim.payoff_defector[k] for k in i0:n
    ]
    return (;
        final_resource = sim.resource[end],
        final_cooperators = sim.cooperators[end],
        mean_resource = mean(r_tail),
        mean_cooperators = mean(fc_tail),
        mean_welfare = mean(w_tail),
        total_harvest = mean(view(sim.harvest, i0:n)),
        cooperation_sustained = sim.cooperators[end] >= 0.5 ? 1.0 : 0.0,
    )
end

function parameter_draws(model::OstromCPRModel)
    return (;
        r = [model.r], K = [model.K], ostracism_max = [model.ostracism_max],
        ostracism_threshold = [model.ostracism_threshold],
    )
end

draw_weights(::OstromCPRModel) = Float64[1.0]

# GreatFishWarModel adapter verbs
function with_parameters(model::GreatFishWarModel, θ::NamedTuple)
    α = get(θ, :alpha, model.alpha)
    β = get(θ, :beta, model.beta)
    pnames = get(θ, :player_names, model.player_names)
    if β isa Real
        return GreatFishWarModel(model.n_players, α, β; player_names = pnames)
    end
    return GreatFishWarModel(α, β; player_names = pnames)
end

function apply_action(model::GreatFishWarModel, action::GovernanceAction)
    return with_parameters(model, action.updates)
end
apply_action(model::GreatFishWarModel, action::NamedTuple) = with_parameters(model, action)

function simulate(
        model::GreatFishWarModel; rng::AbstractRNG = Xoshiro(1),
        x0::Real = 0.5, horizon::Integer = 50, regime::Symbol = :nash
    )
    _ = rng
    return simulate_fish_war(model; x0, horizon, regime)
end

function outcome(sim::FishWarSimulation)
    return (;
        final_biomass = sim.biomass[end],
        min_biomass = minimum(sim.biomass),
        mean_harvest = mean(sum(sim.harvests; dims = 2)),
        mean_discounted_utility = mean(sim.discounted_utility),
        total_discounted_utility = sum(sim.discounted_utility),
    )
end

function parameter_draws(model::GreatFishWarModel)
    return (; alpha = [model.alpha], mean_beta = [mean(model.beta)])
end

draw_weights(::GreatFishWarModel) = Float64[1.0]

# ------------------------------------------------------------------------------
# Weak-Dependency Extension Stubs (Zero Precompilation Method Overwrites)
# ------------------------------------------------------------------------------

"""
    stackelberg_decision_problem(strategies, scenarios; belief = nothing,
                                 baseline = nothing, tol = 1e-9)

Wrap candidate leader strategies (`strategies`: a `NamedTuple` or collection of
`name => strategy` pairs, where each `strategy` is a mixed-strategy vector, marginal patrol
coverage vector, pure action index/label, [`StackelbergSolution`](@ref), or
[`EnforcementSolution`](@ref)) evaluated across uncertain follower/ecological scenarios
(`scenarios`: `name => StackelbergGame` or `name => ConservationEnforcementGame`) into a
`DecisionAnalysis.DecisionProblem`.

In each scenario, the follower responds with its exact best response (applying Strong
Stackelberg tie-breaking in favour of the leader) and the resulting leader payoff populates
`DecisionAnalysis.PayoffTable`.

Implemented by `SocioEcologicalGamesDecisionAnalysisExt` when `DecisionAnalysis` is loaded;
throws [`MissingGameExtensionError`](@ref) otherwise.
"""
function stackelberg_decision_problem(
        strategies, scenarios; belief = nothing,
        baseline::Union{
            Nothing, Symbol,
            AbstractString,
        } = nothing,
        tol::Real = 1.0e-9
    )
    ext = Base.get_extension(SocioEcologicalGames, :SocioEcologicalGamesDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingGameExtensionError(:stackelberg_decision_problem, :DecisionAnalysis))
    return ext._stackelberg_decision_problem(strategies, scenarios; belief, baseline, tol)
end

"""
    governance_decision_problem(model::OstromCPRModel, actions, scenarios;
                                utility = :final_resource, tspan = (0.0, 200.0),
                                dt = 0.05, belief = nothing, baseline = nothing)

Evaluate candidate Ostrom CPR governance interventions (`actions`: `name => action` pairs
where each `action` is a [`GovernanceAction`](@ref), `NamedTuple` of parameter updates, or
`no_intervention`) across uncertain socio-ecological parameter `scenarios` (`name => θ`
`NamedTuple`s) and construct a `DecisionAnalysis.DecisionProblem`.

`utility` may be `:final_resource`, `:final_cooperators`, `:mean_resource`,
`:mean_welfare`, `:total_harvest`, `:cooperation_sustained`, or a callable
`f(sim::CPRSimulation) -> Real`.

Implemented by `SocioEcologicalGamesDecisionAnalysisExt` when `DecisionAnalysis` is loaded;
throws [`MissingGameExtensionError`](@ref) otherwise.
"""
function governance_decision_problem(
        model::OstromCPRModel, actions, scenarios;
        utility::Union{Symbol, Function} = :final_resource,
        tspan::Tuple{Real, Real} = (0.0, 200.0), dt::Real = 0.05,
        belief = nothing,
        baseline::Union{
            Nothing, Symbol,
            AbstractString,
        } = nothing
    )
    ext = Base.get_extension(SocioEcologicalGames, :SocioEcologicalGamesDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingGameExtensionError(:governance_decision_problem, :DecisionAnalysis))
    return ext._governance_decision_problem(
        model, actions, scenarios; utility, tspan, dt,
        belief, baseline
    )
end

"""
    goodhart_blackwell_audit(game::MultitaskAgencyGame, proxy_exp, ref_exp;
                             deficiency_scale = 4.0,
                             nonnegative_slopes = false) -> GoodhartAuditResult

Evaluate how replacing a reference resilience audit `ref_exp` (`DecisionAnalysis.Experiment`)
with a degraded proxy audit `proxy_exp` affects optimal linear contracts and Goodhart
effort diversion in `game`.

Computes the Le Cam / Blackwell deficiency ``\\delta = \\text{deficiency}(\\text{proxy\\_exp},
\\text{ref\\_exp})`` and `is_garbling(proxy_exp, ref_exp)`, inflates the effective audit
noise variance according to
``\\sigma_{\\mathrm{audit,eff}}^2(\\delta) = \\sigma_{\\mathrm{audit}}^2 (1 + \\kappa \\delta /
(1 - \\delta))`` (with ``\\kappa = \\text{deficiency\\_scale}``, falling back to the no-audit
regime when ``\\delta \\to 1``), and solves both reference and degraded agency games.

Implemented by `SocioEcologicalGamesDecisionAnalysisExt` when `DecisionAnalysis` is loaded;
throws [`MissingGameExtensionError`](@ref) otherwise.
"""
function goodhart_blackwell_audit(
        game::MultitaskAgencyGame, proxy_exp, ref_exp;
        deficiency_scale::Real = 4.0,
        nonnegative_slopes::Bool = false
    )
    ext = Base.get_extension(SocioEcologicalGames, :SocioEcologicalGamesDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingGameExtensionError(:goodhart_blackwell_audit, :DecisionAnalysis))
    return ext._goodhart_blackwell_audit(
        game, proxy_exp, ref_exp; deficiency_scale, nonnegative_slopes
    )
end

"""
    fishery_game_to_mdp(model::GreatFishWarModel;
                        biomass_grid = collect(0.05:0.05:1.0),
                        harvest_fractions = collect(0.05:0.05:0.85),
                        mode = :cooperative, opponent_harvest_rate = nothing,
                        per_player = true, process_noise = 0.0,
                        horizon = nothing, baseline = nothing)
    fishery_game_to_mdp(game::DiscreteMarkovGame; mode = :best_response,
                        player = 1, opponent_policy = nothing,
                        horizon = nothing, baseline = nothing)

Convert a transboundary stochastic resource game ([`GreatFishWarModel`](@ref) or
[`DiscreteMarkovGame`](@ref)) into an `AdaptiveManagement.EcologicalMDP` representing
either:

- `mode = :cooperative`: the joint cooperative sole-owner planner benchmark (maximising
  cooperative harvest utility); or
- `mode = :best_response`: a single nation's best-response MDP holding rival nations'
  harvest policy fixed (defaulting to the analytical MPNE harvest rate for
  `GreatFishWarModel`).

Implemented by `SocioEcologicalGamesAdaptiveManagementExt` when `AdaptiveManagement` is
loaded; throws [`MissingGameExtensionError`](@ref) otherwise.
"""
function fishery_game_to_mdp(
        model::GreatFishWarModel;
        biomass_grid::AbstractVector{<:Real} = collect(0.05:0.05:1.0),
        harvest_fractions::AbstractVector{<:Real} = collect(0.05:0.05:0.85),
        mode::Symbol = :cooperative,
        opponent_harvest_rate::Union{Nothing, Real} = nothing,
        per_player::Bool = true, process_noise::Real = 0.0,
        horizon::Union{Nothing, Integer} = nothing,
        baseline::Union{Nothing, Symbol} = nothing
    )
    ext = Base.get_extension(
        SocioEcologicalGames,
        :SocioEcologicalGamesAdaptiveManagementExt
    )
    ext === nothing &&
        throw(MissingGameExtensionError(:fishery_game_to_mdp, :AdaptiveManagement))
    return ext._fishery_game_to_mdp(
        model; biomass_grid, harvest_fractions, mode,
        opponent_harvest_rate, per_player, process_noise,
        horizon, baseline
    )
end

function fishery_game_to_mdp(
        game::DiscreteMarkovGame; mode::Symbol = :best_response,
        player::Integer = 1, opponent_policy = nothing,
        horizon::Union{Nothing, Integer} = nothing,
        baseline::Union{Nothing, Symbol} = nothing
    )
    ext = Base.get_extension(
        SocioEcologicalGames,
        :SocioEcologicalGamesAdaptiveManagementExt
    )
    ext === nothing &&
        throw(MissingGameExtensionError(:fishery_game_to_mdp, :AdaptiveManagement))
    return ext._markov_game_to_mdp(game; mode, player, opponent_policy, horizon, baseline)
end

# ------------------------------------------------------------------------------
# Tables.jl Row Interfaces
# ------------------------------------------------------------------------------

Tables.istable(::Type{ReplicatorSimulation}) = true
Tables.rowaccess(::Type{ReplicatorSimulation}) = true
function Tables.rows(sim::ReplicatorSimulation)
    return [
        (;
            time = sim.times[k], mean_fitness = sim.mean_fitness[k],
            dominant_strategy = sim.strategy_names[argmax(view(sim.states, k, :))],
            max_frequency = maximum(view(sim.states, k, :)),
        ) for k in eachindex(sim.times)
    ]
end

Tables.istable(::Type{FishWarSimulation}) = true
Tables.rowaccess(::Type{FishWarSimulation}) = true
function Tables.rows(sim::FishWarSimulation)
    T = size(sim.harvests, 1)
    return [
        (;
            period = sim.times[t], biomass = sim.biomass[t],
            total_harvest = sum(view(sim.harvests, t, :)),
            next_biomass = sim.biomass[t + 1],
        ) for t in 1:T
    ]
end

Tables.istable(::Type{CPRSimulation}) = true
Tables.rowaccess(::Type{CPRSimulation}) = true
function Tables.rows(sim::CPRSimulation)
    return [
        (;
            time = sim.times[k], resource = sim.resource[k], cooperators = sim.cooperators[k],
            harvest = sim.harvest[k], payoff_cooperator = sim.payoff_cooperator[k],
            payoff_defector = sim.payoff_defector[k], ostracism = sim.ostracism[k],
        )
            for k in eachindex(sim.times)
    ]
end

Tables.istable(::Type{AuctionResult}) = true
Tables.rowaccess(::Type{AuctionResult}) = true
function Tables.rows(res::AuctionResult)
    return [
        (;
            landowner = res.bids[i].landowner, selected = res.selected[i],
            true_cost = res.bids[i].true_cost, bid = res.bids[i].bid,
            benefit = res.bids[i].benefit, payment = res.payments[i],
            surplus = res.landowner_surplus[i],
        ) for i in eachindex(res.bids)
    ]
end

Tables.istable(::Type{PROMETHEEResult}) = true
Tables.rowaccess(::Type{PROMETHEEResult}) = true
function Tables.rows(res::PROMETHEEResult)
    return [
        (;
            rank = r, alternative = res.alternatives[idx], phi_plus = res.phi_plus[idx],
            phi_minus = res.phi_minus[idx], phi_net = res.phi_net[idx],
        )
            for (r, idx) in enumerate(res.ranking)
    ]
end

Tables.istable(::Type{ELECTREResult}) = true
Tables.rowaccess(::Type{ELECTREResult}) = true
function Tables.rows(res::ELECTREResult)
    kset = Set{Int}(res.kernel)
    return [
        (;
            alternative = res.alternatives[i], in_kernel = (i in kset),
            outranks_count = count(view(res.outranking, i, :)),
            outranked_by_count = count(view(res.outranking, :, i)),
        )
            for i in eachindex(res.alternatives)
    ]
end

Tables.istable(::Type{SocialChoiceResult}) = true
Tables.rowaccess(::Type{SocialChoiceResult}) = true
function Tables.rows(res::SocialChoiceResult)
    return [
        (; rank = r, alternative = res.alternatives[idx], score = res.scores[idx])
            for (r, idx) in enumerate(res.ranking)
    ]
end

# ------------------------------------------------------------------------------
# Clean Base.show Displays (Compact + Plain Text / Markdown / HTML)
# ------------------------------------------------------------------------------

_fmt_num(x::AbstractFloat) = isfinite(x) ? string(round(x; sigdigits = 5)) : string(x)
_fmt_num(x::Integer) = string(x)
_fmt_num(x::Bool) = x ? "yes" : "no"
_fmt_num(x::Symbol) = String(x)
_fmt_num(x) = string(x)

function _print_plain_tbl(
        io::IO, title::AbstractString, header::Vector{String},
        rows::Vector{Vector{String}}
    )
    println(io, title)
    widths = [
        maximum(length, vcat(header[j], [r[j] for r in rows]))
            for j in eachindex(header)
    ]
    println(
        io, "  ",
        join(
            (
                j == 1 ? rpad(header[j], widths[j]) : lpad(header[j], widths[j])
                    for j in eachindex(header)
            ), "  "
        )
    )
    println(io, "  ", join(("-"^widths[j] for j in eachindex(header)), "  "))
    for r in rows
        println(
            io, "  ",
            join(
                (
                    j == 1 ? rpad(r[j], widths[j]) : lpad(r[j], widths[j])
                        for j in eachindex(header)
                ), "  "
            )
        )
    end
    return nothing
end

function _print_md_tbl(
        io::IO, title::AbstractString, header::Vector{String},
        rows::Vector{Vector{String}}
    )
    println(io, "**", title, "**\n")
    println(io, "| ", join(header, " | "), " |")
    println(io, "|:--", repeat("|--:", length(header) - 1), "|")
    for r in rows
        println(io, "| ", join(r, " | "), " |")
    end
    return nothing
end

function _print_html_tbl(
        io::IO, title::AbstractString, header::Vector{String},
        rows::Vector{Vector{String}}
    )
    println(io, "<p><strong>", title, "</strong></p>")
    println(
        io, "<table><thead><tr>",
        join(
            (
                "<th style=\"text-align:$(j == 1 ? "left" : "right");\">$(header[j])</th>"
                    for j in eachindex(header)
            )
        ), "</tr></thead><tbody>"
    )
    for r in rows
        println(
            io, "<tr>",
            join(
                (
                    "<td style=\"text-align:$(j == 1 ? "left" : "right");\">$(r[j])</td>"
                        for j in eachindex(header)
                )
            ), "</tr>"
        )
    end
    println(io, "</tbody></table>")
    return nothing
end

function Base.show(io::IO, g::BimatrixGame)
    return print(
        io, "BimatrixGame(", size(g.A, 1), "×", size(g.A, 2), ", players=",
        g.players, ")"
    )
end

function Base.show(io::IO, g::NormalFormGame)
    return print(
        io, "NormalFormGame(", length(g.payoffs), " players, shape=",
        size(g.payoffs[1]), ")"
    )
end

function Base.show(io::IO, eq::NashEquilibrium)
    return print(
        io, "NashEquilibrium(", eq.is_pure ? "pure" : "mixed", ", payoffs=",
        [_fmt_num(p) for p in eq.payoffs], ", welfare=", _fmt_num(eq.welfare), ")"
    )
end

function Base.show(io::IO, g::StackelbergGame)
    return print(
        io, "StackelbergGame(", size(g.leader_payoff, 1), "×",
        size(g.leader_payoff, 2), ")"
    )
end

function Base.show(io::IO, s::StackelbergSolution)
    leader_str = if s.is_pure
        if s.leader_action_name !== nothing
            string(":", s.leader_action_name)
        elseif s.leader_action !== nothing
            string("#", s.leader_action)
        else
            "pure"
        end
    else
        "mixed"
    end
    return print(
        io, "StackelbergSolution(leader=", leader_str, ", follower=:",
        s.follower_action_name, ", u_L=", _fmt_num(s.leader_payoff), ", u_F=",
        _fmt_num(s.follower_payoff), ")"
    )
end

function Base.show(io::IO, ceg::ConservationEnforcementGame)
    return print(
        io, "ConservationEnforcementGame(", length(ceg.site_names),
        " sites, budget=", _fmt_num(ceg.patrol_budget), ")"
    )
end

function Base.show(io::IO, sol::EnforcementSolution)
    return print(
        io, "EnforcementSolution(target=:", sol.target_site_name,
        ", u_L=", _fmt_num(sol.leader_payoff), ", u_F=",
        _fmt_num(sol.poacher_payoff), ")"
    )
end

function Base.show(io::IO, m::GreatFishWarModel)
    return print(
        io, "GreatFishWarModel(N=", m.n_players, ", alpha=", _fmt_num(m.alpha),
        ", mean_beta=", _fmt_num(mean(m.beta)), ")"
    )
end

function Base.show(io::IO, eq::FishWarEquilibrium)
    return print(
        io, "FishWarEquilibrium(N=", eq.model.n_players, ", x*_NE=",
        _fmt_num(eq.nash_steady_state), ", x*_coop=",
        _fmt_num(eq.coop_steady_state), ", ratio=", _fmt_num(eq.biomass_ratio),
        ")"
    )
end

function Base.show(io::IO, g::CooperativeGame)
    return print(
        io, "CooperativeGame(n=", g.n_players, ", v(N)=",
        _fmt_num(g.values[end]), ")"
    )
end

function Base.show(io::IO, c::CoreResult)
    return print(
        io, "CoreResult(nonempty=", c.nonempty, ", eps*=",
        _fmt_num(c.least_core_epsilon), ")"
    )
end

function Base.show(io::IO, m::OstromCPRModel)
    return print(
        io, "OstromCPRModel(K=", _fmt_num(m.K), ", r=", _fmt_num(m.r),
        ", omega_max=", _fmt_num(m.ostracism_max), ")"
    )
end

function Base.show(io::IO, res::AuctionResult)
    return print(
        io, "AuctionResult(:", res.mechanism, ", winners=", length(res.winners),
        "/", length(res.bids), ", benefit=", _fmt_num(res.total_benefit),
        ", payment=", _fmt_num(res.total_payment), ")"
    )
end

function Base.show(io::IO, res::PROMETHEEResult)
    return print(
        io, "PROMETHEEResult(", length(res.alternatives), " alts, top=:",
        res.ranked_alternatives[1], ")"
    )
end

function Base.show(io::IO, res::ELECTREResult)
    return print(
        io, "ELECTREResult(", length(res.alternatives), " alts, kernel=",
        res.kernel_alternatives, ")"
    )
end

function Base.show(io::IO, res::SocialChoiceResult)
    return print(
        io, "SocialChoiceResult(:", res.method, ", ", length(res.alternatives),
        " alts, winner=", res.winner, ")"
    )
end

function Base.show(io::IO, g::MultitaskAgencyGame)
    return print(
        io, "MultitaskAgencyGame(v=(", _fmt_num(g.v_obs), ", ", _fmt_num(g.v_res),
        "), c_12=", _fmt_num(g.c_12), ", r=", _fmt_num(g.risk_aversion), ")"
    )
end

function Base.show(io::IO, s::MultitaskAgencySolution)
    return print(
        io, "MultitaskAgencySolution(beta=(", _fmt_num(s.beta_obs), ", ",
        _fmt_num(s.beta_audit), "), e=(", _fmt_num(s.e_obs), ", ",
        _fmt_num(s.e_res), "), surplus=", _fmt_num(s.total_surplus),
        ", coerced=", s.coerced_resilience_induced, ")"
    )
end

function Base.show(io::IO, r::GoodhartAuditResult)
    return print(
        io, "GoodhartAuditResult(deficiency=", _fmt_num(r.deficiency),
        ", welfare_loss=", _fmt_num(r.welfare_loss_from_proxy),
        ", coerced=", r.coerced_resilience_induced, ")"
    )
end

function _tbl_data(eq::FishWarEquilibrium)
    title = "FishWarEquilibrium (N = $(eq.model.n_players), alpha = $(_fmt_num(eq.model.alpha)))"
    header = [
        "quantity", "MPNE (non-cooperative)", "Cooperative planner",
        "Ratio (NE / Coop)",
    ]
    rows = Vector{String}[
        [
            "Escapement fraction", _fmt_num(eq.nash_escapement_rate),
            _fmt_num(eq.coop_escapement_rate),
            _fmt_num(eq.nash_escapement_rate / eq.coop_escapement_rate),
        ],
        [
            "Total harvest fraction",
            _fmt_num(1.0 - eq.nash_escapement_rate),
            _fmt_num(1.0 - eq.coop_escapement_rate),
            _fmt_num(
                (1.0 - eq.nash_escapement_rate) /
                    (1.0 - eq.coop_escapement_rate)
            ),
        ],
        [
            "Steady-state biomass x*", _fmt_num(eq.nash_steady_state),
            _fmt_num(eq.coop_steady_state), _fmt_num(eq.biomass_ratio),
        ],
        [
            "Steady-state yield C*", _fmt_num(eq.nash_steady_yield),
            _fmt_num(eq.coop_steady_yield), _fmt_num(eq.yield_ratio),
        ],
        [
            "Consumption-equiv. retention", "-", "-",
            _fmt_num(eq.welfare_dissipation),
        ],
    ]
    return title, header, rows
end

function _tbl_data(res::AuctionResult)
    title = "AuctionResult (:$(res.mechanism), $(length(res.winners))/$(length(res.bids)) winners, benefit = $(_fmt_num(res.total_benefit)), payment = $(_fmt_num(res.total_payment)))"
    header = ["landowner", "won", "true_cost", "bid", "benefit", "payment", "surplus"]
    rows = Vector{String}[
        [
            String(res.bids[i].landowner), _fmt_num(res.selected[i]),
            _fmt_num(res.bids[i].true_cost), _fmt_num(res.bids[i].bid),
            _fmt_num(res.bids[i].benefit), _fmt_num(res.payments[i]),
            _fmt_num(res.landowner_surplus[i]),
        ] for i in eachindex(res.bids)
    ]
    return title, header, rows
end

function _tbl_data(res::PROMETHEEResult)
    title = "PROMETHEEResult ($(length(res.alternatives)) alternatives × $(length(res.criteria)) criteria)"
    header = ["rank", "alternative", "phi+", "phi-", "phi_net"]
    rows = Vector{String}[
        [
            string(r), String(res.alternatives[idx]),
            _fmt_num(res.phi_plus[idx]), _fmt_num(res.phi_minus[idx]),
            _fmt_num(res.phi_net[idx]),
        ]
            for (r, idx) in enumerate(res.ranking)
    ]
    return title, header, rows
end

for T in (:FishWarEquilibrium, :AuctionResult, :PROMETHEEResult)
    @eval begin
        function Base.show(io::IO, ::MIME"text/plain", x::$T)
            t, h, r = _tbl_data(x)
            return _print_plain_tbl(io, t, h, r)
        end
        function Base.show(io::IO, ::MIME"text/markdown", x::$T)
            t, h, r = _tbl_data(x)
            return _print_md_tbl(io, t, h, r)
        end
        function Base.show(io::IO, ::MIME"text/html", x::$T)
            t, h, r = _tbl_data(x)
            return _print_html_tbl(io, t, h, r)
        end
    end
end
