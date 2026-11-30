# SocioEcologicalGames.jl

[![CI](https://github.com/ecorecipes/SocioEcologicalGames.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/ecorecipes/SocioEcologicalGames.jl/actions/workflows/CI.yml)

**`SocioEcologicalGames.jl`** is a Julia 1.13 package in the `ecorecipes` ecosystem for
game-theoretic modelling of coupled human–environment systems, conservation enforcement,
transboundary resource extraction, cooperative conservation cost-sharing, mechanism design,
and multi-stakeholder ecological governance.

## Capabilities

- **Non-cooperative normal-form & evolutionary games**: `BimatrixGame`, `NormalFormGame`,
  `pure_nash_equilibria`, exact `mixed_nash_support_enumeration`, lexicographic
  `lemke_howson`, `best_responses`, `is_nash_equilibrium`, `social_welfare`,
  `price_of_anarchy`, `price_of_stability`, `replicator_rhs`, simplex-preserving RK4
  `simulate_replicator`, and exact Maynard Smith & Price (1973) `is_ess` / `find_ess`.
- **Stackelberg leader–follower & conservation enforcement**: `StackelbergGame`,
  solver-agnostic `JuMP` Conitzer–Sandholm multiple-LP Strong Stackelberg Equilibrium
  (`stackelberg_subproblem`, `solve_stackelberg`), pure-strategy `solve_stackelberg_pure`,
  and green-security `ConservationEnforcementGame` (`solve_enforcement_game`,
  `enforcement_nash_benchmark`).
- **Transboundary dynamic & stochastic resource games**: exact closed-form Levhari & Mirman
  (1980) `GreatFishWarModel` (`solve_fish_war`, `fish_war_value`, `simulate_fish_war`) and
  general 2-player finite-state `DiscreteMarkovGame` coupled Bellman solver
  (`solve_markov_game`, `discretize_fish_war_game`).
- **Cooperative games & conservation cost-sharing**: `CooperativeGame`, `cost_savings_game`,
  exact `shapley_value`, raw and normalised `banzhaf_index`, `is_superadditive`,
  `is_convex_game`, `core_membership` / `in_core`, Bondareva–Shapley least-core LP
  (`solve_core_allocation`), exact iterative lexicographic-LP `nucleolus` (and
  prenucleolus), and weighted `nash_bargaining`.
- **Ostrom Common-Pool Resource (CPR) & social-norm dynamics**: `OstromCPRModel` following
  Sethi & Somanathan (1996) and Tavoni, Schlüter & Levin (2012) with built-in RK4
  `simulate_cpr`, exact analytical `cpr_jacobian`, full equilibrium enumeration
  `cpr_equilibria`, and ostracism tipping/hysteresis curves (`cpr_hysteresis`).
- **Conservation mechanism design**: dominant-strategy truthful VCG reverse conservation
  auctions (`reverse_auction_vcg`), discriminatory pay-as-bid auctions
  (`reverse_auction_discriminatory`), adverse-selection principal–agent PES screening menus
  (`pes_contract_design`), and No-Net-Loss `biodiversity_offset_ratio`.
- **Outranking MCDA & multi-stakeholder social choice**: Brans & Vincke (1985) `promethee`
  (I & II, six generalised criteria), Roy (1968) `electre_i` (concordance, discordance, and
  graph kernel), `condorcet_winner`, `borda_count`, and Floyd–Warshall widest-path
  `schulze_ranking`.

## Architecture & ecosystem extensions

`SocioEcologicalGames.jl` follows **ADR 0009**: strictly Catlab-free core and
solver-agnostic `JuMP` (bring your own LP/MILP solver such as `HiGHS.Optimizer`).
Optional weak-dependency extensions activate automatically on `using`:

- `DecisionAnalysis.jl`: `stackelberg_decision_problem` and `governance_decision_problem`.
- `ResilienceCore.jl`: `ResilienceCore.linearise(::OstromCPRModel)` returning
  `ContinuousJacobian` (enabling all continuous-time resilience metrics on coupled
  human–resource equilibria) plus `derivation_events` and `derivation_ledger`.
- `AdaptiveManagement.jl`: `fishery_game_to_mdp` mapping `GreatFishWarModel` and
  `DiscreteMarkovGame` benchmarks into `AdaptiveManagement.EcologicalMDP`.

## Quick start

```julia
using SocioEcologicalGames
using HiGHS

# Levhari & Mirman (1980) 2-country Great Fish War
eq = solve_fish_war(GreatFishWarModel(2, 0.6, 0.9))

# Green-security Stackelberg ranger patrol deterrence
ceg = ConservationEnforcementGame(;
    site_names = [:core_forest, :river_basin, :savanna, :buffer_zone],
    ecological_value = [10.0, 8.0, 6.0, 4.0],
    poacher_reward = [8.0, 7.0, 5.0, 4.0],
    poacher_penalty = [5.0, 4.0, 4.0, 3.0],
    detection_prob = [0.85, 0.90, 0.80, 0.95],
    patrol_budget = 1.0,
)
sol = solve_enforcement_game(ceg; optimizer = HiGHS.Optimizer)
```

## Licence

MIT Licence — see [`LICENSE`](LICENSE).
