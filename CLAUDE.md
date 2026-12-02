# SocioEcologicalGames.jl

Game theory, coupled socio-ecological common-pool resource dynamics, conservation mechanism
design, cooperative cost-sharing, and multi-stakeholder outranking and social-choice
governance in Julia 1.13.

## Place in the ecosystem

`SocioEcologicalGames.jl` is the Catlab-free core strategic-interaction, governance, and
social-choice layer of the `ecorecipes` ecosystem (ADR 0009):

- **Hard `[deps]`**: `EcologicalInterfaces` (via `[sources]` GitHub URL), `JuMP`
  (solver-agnostic; never a solver in `[deps]`), `Tables`, and Julia standard libraries
  (`LinearAlgebra`, `Logging`, `Random`, `Statistics`).
- **Solver-agnostic and ODE-solver-free core**: `HiGHS` lives only in `[extras]` and
  `vignettes/Project.toml`; built-in fixed-step RK4 integrates both replicator and Ostrom
  CPR ODEs without requiring `OrdinaryDiffEq` in `[deps]`.
- **Weak-dependency extensions (`ext/`)**:
  - `DecisionAnalysis` → `SocioEcologicalGamesDecisionAnalysisExt`
    (`stackelberg_decision_problem`, `governance_decision_problem`).
  - `ResilienceCore` → `SocioEcologicalGamesResilienceCoreExt`
    (`ResilienceCore.linearise(::OstromCPRModel)` returning exact analytical
    `ContinuousJacobian`, plus `derivation_events` / `derivation_ledger`).
  - `AdaptiveManagement` → `SocioEcologicalGamesAdaptiveManagementExt`
    (`fishery_game_to_mdp` for both `GreatFishWarModel` and `DiscreteMarkovGame`).
- **Zero precompilation method overwrites**: public extension stubs dispatch via
  `Base.get_extension(SocioEcologicalGames, ...)` and throw `MissingGameExtensionError`
  when the weakdep is unloaded.

## Invariants that must not be broken

- **Strictly Catlab-free (ADR 0009)**: zero `Catlab`, `GATlab`, or `ACSets` in `[deps]`,
  `[weakdeps]`, `[extras]`, `docs/`, or `vignettes/`. Never define or export `:compose`,
  `:otimes`, `:id`, `:mcopy`, `:delete`, `:braid`, `:dom`, `:codom`, `:regret`, `:regrets`,
  or `:ConvergenceError` (enforced by `test/test_docstrings.jl`).
- **Keep every `[sources]` entry a GitHub URL** (except `{path = ".."}` in `docs/` and
  `vignettes/` for the package itself).
- **Immutability**: every game, model, equilibrium, auction result, and simulation struct
  is immutable and defensively copies caller arrays on construction.
- **Exact mathematical laws (`test/test_algebraic_laws.jl`)**:
  - Open-game Stackelberg leader dominance: `u_L^SSE ≥ u_L^NE` and `u_L^SSE ≥ u_L^pure`.
  - Shapley axioms (Efficiency, Symmetry, Null-Player, Linearity/Additivity) to `< 1e-12`;
    every convex game satisfies `in_core(g, shapley_value(g)) == true`.
  - VCG dominant-strategy truthfulness: unilateral misreporting `b_i ≠ c_i` never increases
    any landowner's quasi-linear surplus `p_i - c_i x_i`.
  - Replicator simplex invariance (`max |∑ x_i(t) - 1| < 1e-14`) and PROMETHEE zero-sum net
    flows (`|∑ φ(a_i)| < 1e-13`).
  - Schulze Condorcet consistency, monotonicity, and strict beatpath transitivity.
- **No `Core.Box` closures**: enforced by `test/test_docstrings.jl`.
- **Typed exceptions (ADR 0013)**: concrete subtypes of `GameTheoryError`
  (`InfeasibleCoreError`, `MechanismError`, `EquilibriumError`,
  `MissingGameExtensionError`); invalid arguments raise `ArgumentError`; never call bare
  `error(...)`.

## Cross-language validation

- `validation/games_reference.R` (R `CoopGame` 0.2.2, `EvolutionaryGames` 0.1.2, `RMCDA`
  0.3.1, `deSolve` 1.42) and `validation/scipy_games_reference.py` (Python `numpy` 2.0.2 &
  `scipy` 1.13.1) write provenance-stamped JSON fixtures to `test/fixtures/validation/`.
- `test/test_validation.jl` reads only those JSON fixtures, keeping `Pkg.test()` 100% pure
  Julia with zero R or Python runtime dependency. Never copy GPL R source code into the
  package (see `validation/README.md`).

## Commands

```sh
julia +1.13 --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia +1.13 scripts/render_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl [--check]
julia +1.13 --project=docs docs/make.jl --no-deploy
```

## Style

`Runic.jl` (checked via `julia --project=@runic -m Runic --check --diff .`); `snake_case` functions, `CamelCase` types, leading
underscore for internals; British spelling in prose and American in identifiers; no emojis.
Every exported name owned by `SocioEcologicalGames` has a docstring (`test/test_docstrings.jl`)
and appears in `docs/src/api/*.md` (strict Documenter build).
