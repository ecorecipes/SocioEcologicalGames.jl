# Categorical Blueprint (`CategoricalSocioEcologicalGames.jl`)

`SocioEcologicalGames.jl` follows **ADR 0009**: the core package is strictly Catlab-free
(zero `Catlab`, `GATlab`, or `ACSets` dependencies, and zero use of reserved ecosystem
identifiers such as `compose`, `otimes`, `id`, `mcopy`, `delete`, `braid`, `dom`, `codom`,
`regret`, `regrets`, or `ConvergenceError`), while exposing exact game-theoretic,
coalitional, mechanism-design, and social-choice laws that lift directly into a thin
companion layer **`CategoricalSocioEcologicalGames.jl`**.

This page documents the four mathematical structures verified directly by algebraic law
tests in `test/test_algebraic_laws.jl`.

---

## 1. Open Games and Bidirectional Optics (Ghani, Hedges, Winschel & Zahn 2018)

Every strategic interaction in `SocioEcologicalGames.jl` — simultaneous
[`BimatrixGame`](@ref) / [`NormalFormGame`](@ref), sequential leader–follower
[`StackelbergGame`](@ref) / [`ConservationEnforcementGame`](@ref), and multi-stage
[`DiscreteMarkovGame`](@ref) — corresponds to a morphism in the symmetric monoidal category
$\mathbf{OpenGame}$ of **open games** (Ghani, Hedges, Winschel & Zahn 2018, *Compositional
Game Theory*, LICS 2018).

An open game $\mathcal{G} : (X, S) \to (Y, R)$ consists of:

- a **strategy set** $\Sigma$ (for example, probability simplices $\Delta^{m-1}$ or
  marginal patrol polytopes $\{c \in [0, 1]^K : \sum_i c_i \le M\}$),
- a **play** function $P : \Sigma \times X \to Y$ propagating actions forward (covariant
  pass),
- a **coplay** function $C : \Sigma \times X \times R \to S$ propagating utilities /
  continuation values backward (contravariant pass — an explicit **lens / optic**), and
- a **best-response equilibrium relation**
  $B : X \times (Y \to R) \to \mathcal{P}(\Sigma \times \Sigma)$ whose fixed points
  $\sigma \in B(x, k)(\sigma)$ define Nash and subgame-perfect / Markov-perfect equilibria.

Two structural invariants follow directly from open-game composition:

1. **Sequential (Stackelberg) versus parallel (simultaneous Nash) composition**:
   A [`BimatrixGame`](@ref) composes two decision lenses in parallel ($\otimes$), whereas a
   [`StackelbergGame`](@ref) composes the leader's commitment lens sequentially ahead of
   the follower's best-response lens. Because the leader can always commit to its Nash
   equilibrium mixed strategy, the Strong Stackelberg Equilibrium ([`solve_stackelberg`](@ref))
   satisfies the exact leader-dominance inequality
   ```math
   u_L^{\mathrm{SSE}} \;\ge\; u_L^{\mathrm{NE}} \qquad\text{and}\qquad
   u_L^{\mathrm{SSE}} \;\ge\; u_L^{\mathrm{pure}}
   ```
   across every bimatrix game (verified across random and green-security games in
   `test/test_algebraic_laws.jl`).
2. **Dynamic Bellman coplay (`DiscreteMarkovGame` and `GreatFishWarModel`)**:
   In [`solve_markov_game`](@ref) and [`solve_fish_war`](@ref), the backward coplay map
   carries discounted continuation values $V_p(x')$ back to the current stage game
   $Q_p(s, a_1, a_2) = R_p(s, a_1, a_2) + \gamma \sum_{s'} T(s' \mid s, a_1, a_2) V_p(s')$,
   matching the exact closed-form Levhari–Mirman value function
   $V_i(x) = \frac{1}{1 - \alpha \beta_i} \ln x + B_i$ and proving strict cooperative
   welfare dominance over non-cooperative play for all $N \ge 2$ via the weighted AM–GM
   inequality.

---

## 2. Linear Valuation Functors on Cooperative Games (Shapley Axioms & Core Inclusion)

The space $\mathcal{G}_N \cong \mathbb{R}^{2^n - 1}$ of transferable-utility
[`CooperativeGame`](@ref)s on a fixed player set $N$ forms a real vector space under
pointwise coalition addition $(v + w)(S) = v(S) + w(S)$ and scalar scaling.

The Shapley operator $\phi : \mathcal{G}_N \to \mathbb{R}^N$ ([`shapley_value`](@ref)) is
the **unique linear map** satisfying four axioms (verified to `< 1e-12` in
`test/test_algebraic_laws.jl`):

- **Efficiency**: $\sum_{i=1}^n \phi_i(v) = v(N)$,
- **Symmetry**: symmetric players $i, j$ receive $\phi_i(v) = \phi_j(v)$,
- **Null-player**: if $v(S \cup \{i\}) = v(S)$ for all $S$, then $\phi_i(v) = 0$,
- **Additivity / Linearity**: $\phi(v + w) = \phi(v) + \phi(w)$ and
  $\phi(\alpha v) = \alpha \phi(v)$.

On the convex sub-cone of **supermodular (convex) games** ([`is_convex_game`](@ref)),
Shapley's (1971) theorem guarantees that $\phi(v)$ is the barycentre of all marginal-vector
extreme points of the Core, so `in_core(game, shapley_value(game))` holds identically. When
convexity fails, [`solve_core_allocation`](@ref) tests Bondareva–Shapley balancedness via
the least-core LP and [`nucleolus`](@ref) computes the unique lexicographic minimax-excess
selector inside every non-empty Core.

---

## 3. VCG Mechanism Design as Dominant-Strategy Incentive Compatibility

In [`reverse_auction_vcg`](@ref), the conservation agency implements an affine-maximising
social choice function $x^*(b) \in \arg\min_{x \in \mathcal{X}} \sum_i b_i x_i$ (target
mode) or $\arg\max_{x \in \mathcal{X}} \sum_i (\lambda e_i - b_i) x_i$ (welfare mode)
paired with Clarke pivot transfers $p_i(b) = b_i + \bigl(W^*_{-i}(b_{-i}) - W^*(b)\bigr)$
(target) or $p_i(b) = b_i + \bigl(W^*(b) - W^*_{-i}(b_{-i})\bigr)$ (welfare).

Because the pivot term $W^*_{-i}(b_{-i})$ is independent of landowner $i$'s report $b_i$,
landowner $i$'s quasi-linear payoff $p_i(b) - c_i x_i^*(b)$ aligns identically with total
social welfare, enforcing **dominant-strategy incentive compatibility (DSIC)**:

```math
p_i(c_i, b_{-i}) - c_i\, x_i^*(c_i, b_{-i}) \;\ge\;
p_i(b_i', b_{-i}) - c_i\, x_i^*(b_i', b_{-i})
\qquad \forall b_i' \ge 0,\; \forall b_{-i}.
```

---

## 4. Conservation Laws in Evolutionary Dynamics, Outranking Flows, and Tropical Social Choice

Three exact algebraic conservation and semiring laws link the dynamical and governance
modules:

1. **Replicator tangent-simplex invariance ([`replicator_rhs`](@ref), [`simulate_replicator`](@ref))**:
   The replicator vector field $\dot{x}_i = x_i\bigl((A x)_i - \frac{x^\top A x}{\sum_k x_k}\bigr)$
   lies identically in the hyperplane $\ker(\mathbf{1}^\top)$, so explicit RK4 preserves
   $\sum_i x_i(t) = 1$ to `< 1e-14`.
2. **PROMETHEE skew-symmetric flow conservation ([`promethee`](@ref))**:
   The net outranking flow $\phi(a) = \frac{1}{m - 1} \sum_{b \ne a} (\pi(a, b) - \pi(b, a))$
   is the row-divergence of the skew-symmetric preference flow matrix $\Pi - \Pi^\top$, so
   $\sum_{a=1}^m \phi(a) \equiv 0$ identically across all six generalised criteria.
3. **Schulze widest-path closure in the max–min tropical semiring ([`schulze_ranking`](@ref))**:
   Computing strongest beatpaths $p[i, j] = \max_{k} \min(p[i, k], p[k, j])$ is the exact
   Kleene transitive closure of the directed majority graph over the **max–min
   (bottleneck / tropical) semiring** $(\mathbb{R}_{\ge 0}, \max, \min, 0, \infty)$,
   guaranteeing strict transitivity of $i \succ j \iff p[i, j] > p[j, i]$, Condorcet
   consistency, and monotonicity.

---

## 5. Mapping Core Primitives to `CategoricalSocioEcologicalGames.jl`

| `SocioEcologicalGames.jl` (Catlab-free core) | `CategoricalSocioEcologicalGames.jl` (Catlab layer) |
|---|---|
| [`BimatrixGame`](@ref) & [`NormalFormGame`](@ref) | Parallel tensor product ($\otimes$) of simultaneous open games |
| [`StackelbergGame`](@ref) & [`ConservationEnforcementGame`](@ref) | Sequential composition of leader commitment & follower best-response optics |
| [`GreatFishWarModel`](@ref) & [`DiscreteMarkovGame`](@ref) | Iterated coalgebraic open game with Bellman continuation coplay |
| [`CooperativeGame`](@ref) & [`shapley_value`](@ref) | Linear valuation functor $\mathcal{G}_N \to \mathbb{R}^N$ preserving core convexity |
| [`reverse_auction_vcg`](@ref) & [`pes_contract_design`](@ref) | Truthful mechanism morphisms satisfying DSIC / Bayesian IC |
| [`OstromCPRModel`](@ref) & `ResilienceCore.linearise` | Coupled socio-ecological dynamical system & tangent-bundle linearisation |
| [`schulze_ranking`](@ref) & [`promethee`](@ref) | Max–min semiring Kleene closure & skew-symmetric outranking flow graph |
