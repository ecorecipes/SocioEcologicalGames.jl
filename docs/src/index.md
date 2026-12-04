# SocioEcologicalGames.jl

**`SocioEcologicalGames.jl`** is the `ecorecipes` Julia
1.13 package for non-cooperative and evolutionary game theory, Stackelberg conservation
enforcement, transboundary dynamic resource games, cooperative conservation cost-sharing,
Ostrom common-pool resource social-norm tipping, truthful conservation mechanism design,
and multi-stakeholder outranking and social-choice governance.

## Overview

- **Non-cooperative normal-form & evolutionary games** (Nash 1950; Lemke & Howson 1964;
  Maynard Smith & Price 1973; Taylor & Jonker 1978): [`BimatrixGame`](@ref),
  [`NormalFormGame`](@ref), [`pure_nash_equilibria`](@ref),
  [`mixed_nash_support_enumeration`](@ref), [`lemke_howson`](@ref),
  [`best_responses`](@ref), [`is_nash_equilibrium`](@ref), [`social_welfare`](@ref),
  [`price_of_anarchy`](@ref), [`price_of_stability`](@ref), [`replicator_rhs`](@ref),
  [`simulate_replicator`](@ref), [`is_ess`](@ref), and [`find_ess`](@ref).
- **Stackelberg leader–follower & conservation enforcement** (Conitzer & Sandholm 2006;
  Fang, Stone & Tambe 2015): [`StackelbergGame`](@ref), [`stackelberg_subproblem`](@ref),
  [`solve_stackelberg`](@ref), [`solve_stackelberg_pure`](@ref),
  [`ConservationEnforcementGame`](@ref), [`solve_enforcement_game`](@ref), and
  [`enforcement_nash_benchmark`](@ref).
- **Transboundary dynamic & stochastic resource games** (Levhari & Mirman 1980; Shapley
  1953): [`GreatFishWarModel`](@ref), [`solve_fish_war`](@ref), [`fish_war_value`](@ref),
  [`simulate_fish_war`](@ref), [`DiscreteMarkovGame`](@ref), [`solve_markov_game`](@ref),
  and [`discretize_fish_war_game`](@ref).
- **Cooperative games & conservation cost-sharing** (Shapley 1953; Schmeidler 1969; Nash
  1950): [`CooperativeGame`](@ref), [`cost_savings_game`](@ref), [`shapley_value`](@ref),
  [`banzhaf_index`](@ref), [`is_superadditive`](@ref), [`is_convex_game`](@ref),
  [`core_membership`](@ref), [`in_core`](@ref), [`solve_core_allocation`](@ref),
  [`nucleolus`](@ref), and [`nash_bargaining`](@ref).
- **Ostrom CPR & social-norm dynamics** (Sethi & Somanathan 1996; Tavoni, Schlüter & Levin
  2012): [`OstromCPRModel`](@ref), [`cpr_ostracism`](@ref), [`cpr_payoffs`](@ref),
  [`cpr_rhs`](@ref), [`cpr_jacobian`](@ref), [`simulate_cpr`](@ref),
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

## Architecture and ecosystem integration

`SocioEcologicalGames.jl` provides solver-agnostic `JuMP` formulations for linear and
mixed-integer game subproblems, allowing users to supply any compatible `MathOptInterface`
optimiser (such as `HiGHS`). Optional weak-dependency extensions integrate seamlessly with:

- `DecisionAnalysis.jl` ([`stackelberg_decision_problem`](@ref),
  [`governance_decision_problem`](@ref), and [`goodhart_blackwell_audit`](@ref)).
- `ResilienceCore.jl` (`ResilienceCore.linearise(::OstromCPRModel)` returning an exact
  analytical `ContinuousJacobian`, plus `derivation_events` / `derivation_ledger`).
- `AdaptiveManagement.jl` ([`fishery_game_to_mdp`](@ref) mapping transboundary resource
  games into `AdaptiveManagement.EcologicalMDP`).

```@docs
SocioEcologicalGames
```
