# Cross-language validation against R (`CoopGame`, `EvolutionaryGames`, `RMCDA`, `deSolve`) and Python (`numpy`, `scipy`)

Independent numerical cross-validation of `SocioEcologicalGames.jl` against:

1. **R `CoopGame` 0.2.2** (`shapleyValue`, `banzhafValue`, `normalizedBanzhafValue`,
   `nucleolus`, `prenucleolus`, `belongsToCore`, `isConvexGame`, `isSuperadditiveGame`) on
   four cooperative benchmarks: the classic Maschler–Peleg–Shapley 3-player game, a convex
   3-player transboundary watershed cost-savings game, a 4-player ecological corridor game,
   and an empty-core 3-player majority game.
2. **R `EvolutionaryGames` 0.1.2 & `deSolve` 1.42** (`ESS`, `Replicator` integrated via
   LSODA `rtol = 1e-11, atol = 1e-13`) on five evolutionary games (Hawk–Dove, Prisoner's
   Dilemma, Stag Hunt, winning-bonus Rock–Paper–Scissors, and zero-sum Rock–Paper–Scissors).
3. **R `RMCDA` 0.3.1** (`apply.PROMETHEE`) on a 4 × 4 marine protected area zoning matrix.
4. **R `deSolve` 1.42** (`ode`, LSODA `rtol = 1e-11, atol = 1e-13`) on the coupled Ostrom /
   Tavoni–Schlüter–Levin Common-Pool Resource (CPR) ODEs across three dynamical regimes:
   the sustainable full-cooperation basin, the tragedy-of-the-commons defection basin, and a
   coupled interior coexistence equilibrium.
5. **Python `numpy` 2.0.2 / `scipy` 1.13.1** (independent equation-level implementations)
   for bimatrix support-enumeration Nash equilibria, Conitzer & Sandholm (2006) Strong
   Stackelberg Equilibrium via `scipy.optimize.linprog` (`highs`) on 2 × 2 and green-security
   enforcement games ($M = 1$ and $M = 2$), Levhari & Mirman (1980) Great Fish War exact
   analytical solutions ($N = 1, 2, 3, 5$ and asymmetric discount factors), brute-force $2^8$
   VCG reverse conservation auction Clarke pivot payments, non-square 5 × 4 PROMETHEE II and
   ELECTRE I (`:range` and `:vector`), the Schulze (2011) 45-voter 5-candidate beatpath
   benchmark, and central finite-difference Ostrom CPR Jacobians.

The scripts in this directory write provenance-stamped JSON fixtures into
`test/fixtures/validation/`; `test/test_validation.jl` reads only those JSON fixtures so
`Pkg.test()` remains 100% pure Julia with zero R or Python runtime dependency.

**Licence boundary:** R `CoopGame`, `EvolutionaryGames`, `RMCDA`, and `deSolve` are licensed
under the GPL, whereas `SocioEcologicalGames.jl` is licensed under the MIT licence. Zero R
source code is copied or translated into this repository; only public API numerical outputs
are compared through the fixture JSON files.

## Versions used

- **R**: `R version 4.6.0 (2026-04-24)`, `CoopGame` 0.2.2, `EvolutionaryGames` 0.1.2,
  `RMCDA` 0.3.1, `deSolve` 1.42, `jsonlite` 2.0.0.
- **Python**: Python 3.9.6, `numpy` 2.0.2, `scipy` 1.13.1 (`validation/requirements.txt`).
- **Julia**: Julia 1.13.4, `SocioEcologicalGames.jl` 0.1.0, `JuMP` 1.32.1, `HiGHS` 1.27.0.

## How to reproduce

From the package root:

```sh
Rscript validation/games_reference.R
python3 validation/scipy_games_reference.py
julia +1.13 --project -e 'using Pkg; Pkg.test()'
```

## Results

### 1. R `CoopGame` 0.2.2 versus `SocioEcologicalGames.jl`

| Benchmark | Shapley max diff | Banzhaf max diff | Norm. Banzhaf diff | Nucleolus max diff | Core / Convex / Superadd. |
|:--|--:|--:|--:|--:|:--|
| Maschler–Peleg–Shapley 3-player | `0.0` | `0.0` | `0.0` | `3.6e-15` | Exact match (Shapley ∉ Core, Nuc ∈ Core) |
| Watershed cost-savings 3-player | `0.0` | `0.0` | `0.0` | `0.0` | Exact match (convex; both ∈ Core) |
| Ecological corridor 4-player | `0.0` | `0.0` | `0.0` | `1.8e-14` | Exact match |
| Majority voting 3-player | `0.0` | `0.0` | `0.0` | `1.1e-16` | Exact match (empty Core) |

### 2. R `EvolutionaryGames` 0.1.2, `RMCDA` 0.3.1, & `deSolve` 1.42 versus `SocioEcologicalGames.jl`

| Benchmark | Reference | Max abs. diff | Notes |
|:--|:--|--:|:--|
| ESS enumeration (5 games) | `EvolutionaryGames::ESS` | Exact set match | Hawk–Dove, PD, Stag Hunt, RPS (stable & zero-sum) |
| Hawk–Dove replicator ($t \in [0, 20]$) | `deSolve` LSODA (`Replicator`) | `1.8e-11` | Built-in RK4 (`dt = 0.01`); simplex drift `2.0e-15` |
| Biased 3-strategy RPS replicator ($t \in [0, 20]$) | `deSolve` LSODA (`Replicator`) | `2.3e-11` | Built-in RK4 (`dt = 0.01`); simplex drift `1.0e-15` |
| PROMETHEE II 4 × 4 MPA matrix ($\phi^+, \phi^-, \phi$) | `RMCDA::apply.PROMETHEE` | `5.8e-16` | Range-scaled V-shape (`:vshape`, `p = :range`) |
| Ostrom CPR cooperation basin ($t \in [0, 120]$) | `deSolve` LSODA | `6.8e-10` ($R$), `4.0e-12` ($f_c$) | Built-in RK4 (`dt = 0.02`) |
| Ostrom CPR defection basin ($t \in [0, 120]$) | `deSolve` LSODA | `2.6e-10` ($R$), `7.6e-13` ($f_c$) | Built-in RK4 (`dt = 0.02`) |
| Ostrom CPR interior coexistence ($t \in [0, 120]$) | `deSolve` LSODA | `4.8e-10` ($R$), `5.9e-12` ($f_c$) | Built-in RK4 (`dt = 0.02`) |

### 3. Python `numpy` 2.0.2 / `scipy` 1.13.1 versus `SocioEcologicalGames.jl`

| Benchmark | Reference method | Max abs. diff |
|:--|:--|--:|
| Bimatrix support-enumeration Nash (4 games) | Exact linear indifference systems | `< 1e-13` |
| Stackelberg SSE 2 × 2 (Conitzer & Sandholm 2006) | `scipy.optimize.linprog` (`highs`) | `0.0` |
| Conservation enforcement 4-site ($M = 1$) & 5-site ($M = 2$) | `scipy.optimize.linprog` (`highs`) | `0.0` |
| Levhari–Mirman Great Fish War ($N = 1, 2, 3, 5$ & asym.) | Closed-form equations | `0.0` |
| VCG reverse auction (`:target` 95 & `:welfare` $\lambda = 0.9, K = 4$) | Brute-force $2^8$ subset enumeration | `0.0` |
| PROMETHEE II 5 × 4 (`:usual`, `:vshape`, `:level`, `:linear`) | `numpy` direct implementation | `0.0` |
| ELECTRE I 5 × 4 (`:range` & `:vector` concordance & discordance) | `numpy` direct implementation | `0.0` |
| Schulze 45-voter 5-candidate beatpath benchmark | Floyd–Warshall widest-path | `0.0` (`E > A > C > B > D`) |
| Ostrom CPR analytical vs central FD Jacobian ($h = 10^{-6}$) | Central finite differences | `1.6e-9` |

## Convention differences and upstream findings

1. **R `RMCDA` 0.3.1 `apply.PROMETHEE` non-square matrix dimension bug**:
   Cross-validation revealed that `RMCDA 0.3.1::apply.PROMETHEE` evaluates Brans & Vincke
   (1985) Type III range-scaled V-shape preferences (`preference_fn = :vshape, p = :range`)
   accurately on square $m = c$ decision matrices (matching `SocioEcologicalGames.promethee`
   to `5.8e-16`), but emits a vector-recycling warning on non-square $m \ne c$ matrices
   because its entering-flow vector has length `ncol` instead of `nrow`. Non-square
   PROMETHEE II is therefore cross-validated against Python `numpy` (`0.0` diff) in addition
   to the square 4 × 4 `RMCDA` check.
2. **R `RMCDA` 0.3.1 `apply.ELECTRE1` concordance monotonicity discrepancy**:
   Black-box probing of `RMCDA 0.3.1::apply.ELECTRE1` revealed violations of Roy (1968)
   criterion-wise concordance monotonicity (for example returning `C[2, 4] = 0.25` when
   alternative 2 strictly outperforms alternative 4 on 3 of 4 equally weighted criteria, and
   `C[1, 3] = 1.0` when alternative 1 is strictly worse than alternative 3 on criterion 1).
   `SocioEcologicalGames.electre_i` implements exact Roy (1968) concordance and both
   `:range` and `:vector` discordance, validated to `0.0` max abs. diff against independent
   Python `numpy` reference calculations.
3. **Cooperative game coalition ordering (`:cardinality` vs `:bitmask`)**:
   `CooperativeGame` accepts vectors in `:cardinality` order by default (singletons first,
   then pairs, ..., grand coalition — identical to standard textbooks and R `CoopGame`'s
   `createBitMatrix`), while storing values internally in bitmask order for $O(1)$
   coalition lookups and supporting `ordering = :bitmask`, callable functions, and
   dictionaries directly.
