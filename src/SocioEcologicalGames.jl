"""
    SocioEcologicalGames

Game theory, coupled socio-ecological dynamics, conservation mechanism design, cooperative
cost-sharing, and multi-stakeholder outranking / social-choice governance in Julia 1.13:

- **Non-cooperative normal-form & evolutionary games** (Nash 1950; Lemke & Howson 1964;
  Maynard Smith & Price 1973; Taylor & Jonker 1978): [`BimatrixGame`](@ref),
  [`NormalFormGame`](@ref), [`pure_nash_equilibria`](@ref),
  [`mixed_nash_support_enumeration`](@ref), [`lemke_howson`](@ref),
  [`best_responses`](@ref), [`is_nash_equilibrium`](@ref), [`social_welfare`](@ref),
  [`price_of_anarchy`](@ref), [`price_of_stability`](@ref), [`replicator_rhs`](@ref),
  [`simulate_replicator`](@ref), [`is_ess`](@ref), and [`find_ess`](@ref).
- **Stackelberg leader–follower & green-security conservation enforcement** (Conitzer &
  Sandholm 2006; Fang, Stone & Tambe 2015): [`StackelbergGame`](@ref),
  [`stackelberg_subproblem`](@ref), [`solve_stackelberg`](@ref),
  [`solve_stackelberg_pure`](@ref), [`ConservationEnforcementGame`](@ref),
  [`solve_enforcement_game`](@ref), and [`enforcement_nash_benchmark`](@ref).
- **Transboundary dynamic & stochastic resource games** (Levhari & Mirman 1980; Shapley
  1953): [`GreatFishWarModel`](@ref), [`solve_fish_war`](@ref), [`fish_war_value`](@ref),
  [`simulate_fish_war`](@ref), [`DiscreteMarkovGame`](@ref), [`solve_markov_game`](@ref),
  and [`discretize_fish_war_game`](@ref).
- **Cooperative games & conservation cost-sharing** (Shapley 1953; Schmeidler 1969; Nash
  1950): [`CooperativeGame`](@ref), [`cost_savings_game`](@ref), [`shapley_value`](@ref),
  [`banzhaf_index`](@ref), [`is_superadditive`](@ref), [`is_convex_game`](@ref),
  [`core_membership`](@ref), [`in_core`](@ref), [`solve_core_allocation`](@ref),
  [`nucleolus`](@ref), and [`nash_bargaining`](@ref).
- **Ostrom Common-Pool Resource (CPR) & social-norm dynamics** (Sethi & Somanathan 1996;
  Tavoni, Schlüter & Levin 2012): [`OstromCPRModel`](@ref), [`cpr_ostracism`](@ref),
  [`cpr_payoffs`](@ref), [`cpr_rhs`](@ref), [`cpr_jacobian`](@ref), [`simulate_cpr`](@ref),
  [`cpr_equilibria`](@ref), and [`cpr_hysteresis`](@ref).
- **Conservation mechanism design** (Clarke 1971; Groves 1973; Stoneham et al. 2003;
  Ferraro 2008; Moilanen et al. 2009): [`ConservationBid`](@ref),
  [`reverse_auction_vcg`](@ref), [`reverse_auction_discriminatory`](@ref),
  [`pes_contract_design`](@ref), and [`biodiversity_offset_ratio`](@ref).
- **Multitask principal–agent contracts & Goodhart proxy-gaming** (Holmström & Milgrom
  1991): [`MultitaskAgencyGame`](@ref), [`MultitaskAgencySolution`](@ref),
  [`GoodhartAuditResult`](@ref), [`agent_best_response`](@ref),
  [`multitask_surplus`](@ref), [`solve_multitask_agency`](@ref), and
  [`goodhart_blackwell_audit`](@ref).
- **Outranking MCDA & multi-stakeholder social choice** (Brans & Vincke 1985; Roy 1968;
  Schulze 2011): [`promethee`](@ref), [`electre_i`](@ref), [`pairwise_preferences`](@ref),
  [`pairwise_preferences_from_scores`](@ref), [`condorcet_winner`](@ref),
  [`borda_count`](@ref), and [`schulze_ranking`](@ref).

Solver-agnostic `JuMP` formulations accept any compatible `MathOptInterface` optimiser.
Optional weak-dependency extensions connect to `DecisionAnalysis`, `ResilienceCore`, and
`AdaptiveManagement`.
"""
module SocioEcologicalGames

import EcologicalInterfaces: with_parameters, apply_action, simulate, outcome,
    parameter_draws, draw_weights, AbstractEcologicalAction,
    NoIntervention, no_intervention
using JuMP: JuMP
using LinearAlgebra: Symmetric, dot, eigen, eigvals, issuccess, lu, norm, svdvals
using Logging: @warn
using Random: AbstractRNG, Xoshiro
using Statistics: mean
using Tables: Tables

# Domain exceptions
export GameTheoryError, InfeasibleCoreError, MechanismError, EquilibriumError,
    MissingGameExtensionError

# Re-exported EcologicalInterfaces adapter verbs & traits
export with_parameters, apply_action, simulate, outcome, parameter_draws, draw_weights,
    AbstractEcologicalAction, NoIntervention, no_intervention

# Non-cooperative normal-form & evolutionary games
export BimatrixGame, NormalFormGame, NashEquilibrium, ReplicatorSimulation,
    AnarchyAuditResult, PigouvianTransferResult,
    expected_payoffs, best_responses, is_nash_equilibrium, pure_nash_equilibria,
    mixed_nash_support_enumeration, lemke_howson, social_welfare,
    optimal_social_welfare, price_of_anarchy, price_of_stability,
    normal_form_from_simulator, minimum_pigouvian_transfer,
    replicator_rhs, simulate_replicator, is_ess, find_ess

# Stackelberg leader–follower & conservation enforcement games
export StackelbergGame, StackelbergSolution, ConservationEnforcementGame,
    EnforcementSolution, stackelberg_subproblem, solve_stackelberg,
    solve_stackelberg_pure, to_stackelberg_game, solve_enforcement_game,
    enforcement_nash_benchmark

# Transboundary dynamic & stochastic resource games
export GreatFishWarModel, FishWarEquilibrium, FishWarSimulation, DiscreteMarkovGame,
    MarkovGameSolution, solve_fish_war, fish_war_value, simulate_fish_war,
    solve_markov_game, discretize_fish_war_game

# Cooperative games & conservation cost-sharing
export CooperativeGame, CoreResult, NashBargainingSolution, coalition_ordering,
    coalition_value, characteristic_vector, cost_savings_game,
    cooperative_game_from_simulator, shapley_value,
    banzhaf_index, is_superadditive, is_convex_game, core_membership, in_core,
    solve_core_allocation, nucleolus, nash_bargaining

# Ostrom CPR & social-norm dynamics
export OstromCPRModel, CPRSimulation, CPREquilibrium, CPRHysteresisCurve,
    cpr_ostracism, cpr_payoffs, cpr_rhs, cpr_jacobian, simulate_cpr,
    cpr_equilibria, cpr_hysteresis

# Conservation mechanism design: VCG/discriminatory reverse auctions, PES & offsets
export ConservationBid, AuctionResult, PESContractMenu, BiodiversityOffsetResult,
    reverse_auction_vcg, reverse_auction_discriminatory, pes_contract_design,
    biodiversity_offset_ratio

# Multitask principal-agent & Goodhart proxy-gaming
export MultitaskAgencyGame, MultitaskAgencySolution, GoodhartAuditResult,
    agent_best_response, multitask_surplus, solve_multitask_agency

# Outranking MCDA & multi-stakeholder social choice
export PROMETHEEResult, ELECTREResult, SocialChoiceResult, promethee, electre_i,
    pairwise_preferences, pairwise_preferences_from_scores, condorcet_winner,
    borda_count, schulze_ranking

# Adapter actions & weak-dependency extension entry points
export GovernanceAction, stackelberg_decision_problem, governance_decision_problem,
    goodhart_blackwell_audit, fishery_game_to_mdp

include("errors.jl")
include("normal_form.jl")
include("stackelberg.jl")
include("dynamic_games.jl")
include("cooperative.jl")
include("ostrom_cpr.jl")
include("mechanisms.jl")
include("principal_agent.jl")
include("mcda_social.jl")
include("interfaces.jl")

end # module SocioEcologicalGames
