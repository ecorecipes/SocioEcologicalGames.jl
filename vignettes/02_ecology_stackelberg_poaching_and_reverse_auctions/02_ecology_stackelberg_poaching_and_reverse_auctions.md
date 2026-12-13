# Green-Security Stackelberg Deterrence and Truthful Reverse Conservation Auctions
Simon Frost

- [About this case study](#about-this-case-study)
- [Part 1: Green-security Stackelberg ranger
  patrols](#part-1-green-security-stackelberg-ranger-patrols)
  - [Patrol robustness under illegal-market uncertainty
    (`DecisionAnalysis.jl`)](#patrol-robustness-under-illegal-market-uncertainty-decisionanalysisjl)
- [Part 2: BushTender-inspired reverse conservation auctions (VCG
  vs. discriminatory)](#part-2-bushtender-inspired-reverse-conservation-auctions-vcg-vs-discriminatory)
  - [Computational verification of the VCG Truthfulness
    Theorem](#computational-verification-of-the-vcg-truthfulness-theorem)

## About this case study

Conservation agencies routinely operate as a **leader** or **mechanism
designer** facing strategic private actors:

1.  **Green-security wildlife enforcement** (Conitzer & Sandholm 2006;
    Fang, Stone & Tambe 2015): ranger patrols are observed over time by
    poachers who adaptively choose where to target illegal harvesting.
    Committing strategically to an optimal mixed patrol schedule — a
    **Strong Stackelberg Equilibrium (SSE)** — steers a best-responding
    poacher onto the lowest-value site and strictly outperforms both
    naive uniform patrols and simultaneous-move Nash play, even when the
    ranger’s optimal patrol frequencies coincide with the
    simultaneous-move Nash mix.
2.  **Reverse conservation auctions & Payments for Ecosystem Services
    (PES)** (Clarke 1971; Groves 1973; Stoneham et al. 2003; Ferraro
    2008): private landowners hold private information about their
    opportunity costs of habitat stewardship. Comparing an exact
    **Vickrey–Clarke–Groves (VCG)** reverse auction against a
    **BushTender-style discriminatory (pay-as-bid)** auction clarifies
    the fundamental conservation trade-off between **dominant-strategy
    truthfulness** and **information-rent expenditure**.

## Part 1: Green-security Stackelberg ranger patrols

Consider a protected-area network with four distinct habitats
(`core_forest`, `river_basin`, `savanna`, and `buffer_zone`) differing
in conservation value $V_i$, illegal poacher revenue $R_i$, interdiction
fine $P_i$, ranger interdiction bonus $B_i$, and patrol detection
probability $d_i$.

``` julia
using SocioEcologicalGames
using DecisionAnalysis
using HiGHS
using LinearAlgebra
using Plots
include(joinpath("..", "_common.jl"))

sites = [:core_forest, :river_basin, :savanna, :buffer_zone]
ceg = ConservationEnforcementGame(;
    site_names=sites,
    ecological_value=[10.0, 8.0, 6.0, 4.0],
    poacher_reward=[8.0, 7.0, 5.0, 4.0],
    poacher_penalty=[5.0, 4.0, 4.0, 3.0],
    ranger_interdiction_bonus=[2.0, 1.5, 1.0, 0.5],
    detection_prob=[0.85, 0.90, 0.80, 0.95],
    patrol_budget=1.0)

sse = solve_enforcement_game(ceg; optimizer=HiGHS.Optimizer)
nb = enforcement_nash_benchmark(ceg)
ne_mix = nb.equilibria[1]

# Evaluate uniform patrol (c = [0.25, 0.25, 0.25, 0.25]) under poacher best response
sg = to_stackelberg_game(ceg)
c_unif = fill(0.25, 4)
j_unif = argmax(vec(transpose(sg.follower_payoff) * c_unif))
uL_unif = dot(c_unif, view(sg.leader_payoff, :, j_unif))
sse_pure = solve_stackelberg_pure(sg)

md_table(["Patrol regime", "core_forest", "river_basin", "savanna", "buffer_zone",
          "Poacher target", "Ranger payoff U_L"],
         [["Uniform patrol", c_unif..., sites[j_unif], uL_unif],
          ["Pure Stackelberg", sse_pure.leader_strategy..., sse_pure.follower_action_name,
           sse_pure.leader_payoff],
          ["Simultaneous Nash", ne_mix.strategies[1]..., :mixed, ne_mix.payoffs[1]],
          ["Mixed Stackelberg (SSE)", sse.coverage..., sse.target_site_name,
           sse.leader_payoff]];
         digits=3)
```

| Patrol regime | core_forest | river_basin | savanna | buffer_zone | Poacher target | Ranger payoff U_L |
|:---|---:|---:|---:|---:|---:|---:|
| Uniform patrol | 0.25 | 0.25 | 0.25 | 0.25 | `core_forest` | -7.45 |
| Pure Stackelberg | 1 | 0 | 0 | 0 | `river_basin` | -8 |
| Simultaneous Nash | 0.399 | 0.344 | 0.196 | 0.061 | `mixed` | -4.659 |
| Mixed Stackelberg (SSE) | 0.399 | 0.344 | 0.196 | 0.061 | `buffer_zone` | -3.738 |

Look at how the four regimes compare and where the commitment gain comes
from:

- **Uniform patrolling** (`25%` per site) leaves the highest-value
  `core_forest` severely under-protected; poachers strike `core_forest`,
  yielding ranger payoff `U_L` = -7.45.
- **Pure Stackelberg commitment** (`100%` on `core_forest`) simply
  displaces poaching to `river_basin`, yielding `U_L` = -8.0.
- **Simultaneous Nash play** and **Mixed Strong Stackelberg Equilibrium
  (SSE)** prescribe the **exact same marginal patrol frequencies**
  (0.399 on `core_forest`, 0.344 on `river_basin`, 0.196 on `savanna`,
  and 0.061 on `buffer_zone`). In an unconstrained single-unit security
  game where every site lies in the attacker’s best-response set, both
  equilibria solve the same indifference equations for the poacher
  (Korzhyk, Conitzer & Parr 2011).
- Why, then, does SSE achieve **`U_L` = -3.738** versus **`U_L` =
  -4.659** under simultaneous Nash — a **+0.921 unit (19.8% damage
  reduction)** advantage (and **+3.712 units**, or 49.8%, over uniform
  patrolling)? The gain comes entirely from **public commitment and
  favourable tie-breaking**: under simultaneous Nash play, the poacher
  randomises across all four sites (`:mixed`) to keep the ranger
  indifferent, hitting high-value habitats with positive probability.
  Under SSE, the ranger commits publicly to the coverage vector and the
  indifferent poacher breaks ties in the ranger’s favour by targeting
  the lowest-value `buffer_zone` exclusively — an outcome the ranger can
  enforce strictly by shifting an infinitesimal patrol mass
  $\varepsilon > 0$ off `buffer_zone` onto the other three sites.

How do marginal returns scale as the agency expands its ranger force
from $M = 0.5$ to $M = 3.5$ patrol units across a 5-site landscape?

``` julia
budgets = collect(0.5:0.25:3.5)
uL_vals = Float64[]
uF_vals = Float64[]
for M in budgets
    ceg_m = ConservationEnforcementGame(;
        site_names=[:core_forest, :river_basin, :savanna, :wetland, :buffer_zone],
        ecological_value=[12.0, 10.0, 8.0, 6.0, 5.0],
        poacher_reward=[9.0, 8.0, 7.0, 5.0, 4.0],
        poacher_penalty=[5.0, 5.0, 4.0, 4.0, 3.0],
        ranger_interdiction_bonus=[2.0, 2.0, 1.5, 1.0, 1.0],
        detection_prob=[0.80, 0.85, 0.90, 0.85, 0.95],
        patrol_budget=M)
    s = solve_enforcement_game(ceg_m; optimizer=HiGHS.Optimizer)
    push!(uL_vals, s.leader_payoff)
    push!(uF_vals, s.poacher_payoff)
end

plt_enf = Plots.plot(layout=(1, 2), size=(760, 340))
Plots.bar!(plt_enf[1], string.(sites), sse.coverage; label="Stackelberg SSE",
           color=:seagreen, alpha=0.85)
Plots.plot!(plt_enf[1], string.(sites), ne_mix.strategies[1]; label="Simultaneous Nash",
            color=:darkorange, marker=:diamond, lw=2.5)
Plots.ylabel!(plt_enf[1], "Marginal patrol probability c_i")
Plots.title!(plt_enf[1], "Optimal patrol allocation (M = 1)")

Plots.plot!(plt_enf[2], budgets, uL_vals; label="Ranger utility U_L", color=:steelblue,
            marker=:circle)
Plots.plot!(plt_enf[2], budgets, uF_vals; label="Poacher utility U_F", color=:firebrick,
            ls=:dash, marker=:square)
Plots.hline!(plt_enf[2], [0.0]; color=:gray, ls=:dot, label="Zero-profit deterrence line")
Plots.xlabel!(plt_enf[2], "Patrol force budget M (units)")
Plots.ylabel!(plt_enf[2], "Expected utility")
Plots.title!(plt_enf[2], "Deterrence returns to patrol capacity")
png_figure(plt_enf)
```

![](02_ecology_stackelberg_poaching_and_reverse_auctions_files/figure-commonmark/cell-3-output-1.png)

Notice that around $M \approx 2.75$ patrol units, the poacher’s maximum
expected payoff crosses **below zero** — achieving complete economic
deterrence across the entire 5-site reserve.

### Patrol robustness under illegal-market uncertainty (`DecisionAnalysis.jl`)

Wildlife managers rarely know illegal poaching rewards with certainty.
Using `stackelberg_decision_problem` (from
`SocioEcologicalGamesDecisionAnalysisExt`), we evaluate five candidate
patrol schedules across three black-market price scenarios (`low_price`,
`baseline_price`, `price_spike`):

``` julia
ceg_low = ConservationEnforcementGame(;
    site_names=sites, ecological_value=ceg.ecological_value,
    poacher_reward=[5.0, 5.0, 4.5, 4.0], poacher_penalty=ceg.poacher_penalty,
    ranger_interdiction_bonus=ceg.ranger_interdiction_bonus,
    detection_prob=ceg.detection_prob, patrol_budget=1.0)
ceg_spike = ConservationEnforcementGame(;
    site_names=sites, ecological_value=ceg.ecological_value,
    poacher_reward=[14.0, 8.0, 5.0, 4.0], poacher_penalty=ceg.poacher_penalty,
    ranger_interdiction_bonus=ceg.ranger_interdiction_bonus,
    detection_prob=ceg.detection_prob, patrol_budget=1.0)

sse_low = solve_enforcement_game(ceg_low; optimizer=HiGHS.Optimizer)
sse_spike = solve_enforcement_game(ceg_spike; optimizer=HiGHS.Optimizer)

dp_patrol = stackelberg_decision_problem(
    [:sse_low => sse_low, :sse_baseline => sse, :sse_spike => sse_spike,
     :nash_mix => ne_mix.strategies[1], :uniform => c_unif],
    [:low_price => ceg_low, :baseline_price => ceg, :price_spike => ceg_spike];
    belief=DecisionAnalysis.FiniteBelief([:low_price, :baseline_price, :price_spike],
                                         [0.25, 0.50, 0.25]),
    baseline=:uniform)

labelled_table("Patrol strategy / Price state", dp_patrol.payoff.actions,
               dp_patrol.payoff.states, dp_patrol.payoff.Q; digits=3)
```

| Patrol strategy / Price state | `low_price` | `baseline_price` | `price_spike` |
|:------------------------------|------------:|-----------------:|--------------:|
| `sse_low`                     |      -3.182 |           -7.273 |        -7.273 |
| `sse_baseline`                |      -3.738 |           -3.738 |        -5.931 |
| `sse_spike`                   |          -4 |           -5.563 |        -3.961 |
| `nash_mix`                    |      -3.738 |           -3.738 |        -5.931 |
| `uniform`                     |      -5.862 |            -7.45 |         -7.45 |

``` julia
res_meu = DecisionAnalysis.decide(dp_patrol, DecisionAnalysis.MaxExpectedUtility())
res_mm = DecisionAnalysis.decide(dp_patrol, DecisionAnalysis.Maximin())
res_mr = DecisionAnalysis.decide(dp_patrol, DecisionAnalysis.MinimaxRegret())
evpi_val = DecisionAnalysis.evpi(dp_patrol)
chosen_score(r) = r.scores[findfirst(==(DecisionAnalysis.first_choice(r)), r.actions)]

md_table(["Decision criterion", "Recommended patrol", "Criterion score / EVPI"],
         [["MaxExpectedUtility", DecisionAnalysis.first_choice(res_meu),
           chosen_score(res_meu)],
          ["Maximin (worst-case robust)", DecisionAnalysis.first_choice(res_mm),
           chosen_score(res_mm)],
          ["MinimaxRegret", DecisionAnalysis.first_choice(res_mr), chosen_score(res_mr)],
          ["EVPI (value of market intelligence)", :perfect_info, evpi_val]];
         digits=3)
```

| Decision criterion | Recommended patrol | Criterion score / EVPI |
|:---|---:|---:|
| MaxExpectedUtility | `sse_baseline` | -4.286 |
| Maximin (worst-case robust) | `sse_spike` | -5.563 |
| MinimaxRegret | `sse_spike` | 1.825 |
| EVPI (value of market intelligence) | `perfect_info` | 0.632 |

Observe the operational trade-off exposed by `DecisionAnalysis`: because
`:nash_mix` and `:sse_baseline` share the same baseline coverage vector
and `stackelberg_decision_problem` evaluates every patrol schedule
against a Stackelberg best-responding poacher, those two rows are
identical across all three price states. Under the prior belief
`[0.25, 0.50, 0.25]`, `MaxExpectedUtility` selects `:sse_baseline` (tied
with `:nash_mix` at -4.286), yet its payoff degrades sharply to -5.931
during an illegal-market price spike. Both robust criteria — `Maximin`
(-5.563 worst case) and `MinimaxRegret` (1.825 maximum regret) — switch
to `:sse_spike`, which protects the high-value core aggressively when
prices surge, while `evpi` values perfect market intelligence at 0.632
expected conservation units.

## Part 2: BushTender-inspired reverse conservation auctions (VCG vs. discriminatory)

Inspired by Victoria’s **BushTender** conservation auction (Stoneham et
al. 2003, *Ecological Economics* 47:109–123), eight heterogeneous
landholders submit bids to manage remnant native woodland scored by a
Biodiversity Benefits Index ($e_i$). We compare:

1.  **VCG target auction** (`reverse_auction_vcg`, target
    $E_{\mathrm{target}} = 95$ biodiversity units): winners receive
    exact Clarke pivot payments guaranteeing dominant-strategy truthful
    bidding ($b_i = c_i$).
2.  **Discriminatory pay-as-bid auction**
    (`reverse_auction_discriminatory`, `:benefit_cost_ratio` and exact
    `:milp`) under two behavioral regimes: naive truthful bidding
    ($b_i = c_i$) versus strategic bid-shading ($b_i = 1.25 c_i$, where
    landowners shade bids upward to capture rent in a pay-as-bid
    auction).

``` julia
truthful_bids = ConservationBid[
    ConservationBid(:oak_ridge, 18.0, 18.0, 24.0),
    ConservationBid(:river_flat, 25.0, 25.0, 35.0),
    ConservationBid(:creek_bend, 14.0, 14.0, 16.0),
    ConservationBid(:box_ironbark, 32.0, 32.0, 40.0),
    ConservationBid(:granite_hill, 22.0, 22.0, 25.0),
    ConservationBid(:mallee_north, 29.0, 29.0, 31.0),
    ConservationBid(:heath_south, 19.0, 19.0, 18.0),
    ConservationBid(:wetland_east, 36.0, 36.0, 38.0),
]

# Strategic 25% bid-shading under a pay-as-bid discriminatory auction
shaded_bids = [ConservationBid(b.landowner, b.true_cost, 1.25 * b.true_cost, b.benefit)
               for b in truthful_bids]

vcg_res = reverse_auction_vcg(truthful_bids, 95.0; optimizer=HiGHS.Optimizer, mode=:target)
disc_truth_bcr = reverse_auction_discriminatory(truthful_bids, vcg_res.total_payment;
                                                mode=:benefit_cost_ratio)
disc_shade_bcr = reverse_auction_discriminatory(shaded_bids, vcg_res.total_payment;
                                                mode=:benefit_cost_ratio)
disc_shade_milp = reverse_auction_discriminatory(shaded_bids, vcg_res.total_payment;
                                                 mode=:milp, optimizer=HiGHS.Optimizer)

md_table(["Auction mechanism", "Winners", "Total benefit", "Agency spend",
          "True social cost", "Information rent"],
         [["VCG target = 95 (truthful)", length(vcg_res.winners), vcg_res.total_benefit,
           vcg_res.total_payment, vcg_res.total_true_cost, vcg_res.information_rent],
          ["Discriminatory BCR (truthful)", length(disc_truth_bcr.winners),
           disc_truth_bcr.total_benefit, disc_truth_bcr.total_payment,
           disc_truth_bcr.total_true_cost, disc_truth_bcr.information_rent],
          ["Discriminatory BCR (25% shading)", length(disc_shade_bcr.winners),
           disc_shade_bcr.total_benefit, disc_shade_bcr.total_payment,
           disc_shade_bcr.total_true_cost, disc_shade_bcr.information_rent],
          ["Discriminatory MILP (25% shading)", length(disc_shade_milp.winners),
           disc_shade_milp.total_benefit, disc_shade_milp.total_payment,
           disc_shade_milp.total_true_cost, disc_shade_milp.information_rent]];
         digits=2)
```

| Auction mechanism | Winners | Total benefit | Agency spend | True social cost | Information rent |
|:---|---:|---:|---:|---:|---:|
| VCG target = 95 (truthful) | 3 | 99 | 87 | 75 | 12 |
| Discriminatory BCR (truthful) | 3 | 99 | 75 | 75 | 0 |
| Discriminatory BCR (25% shading) | 3 | 75 | 71.25 | 57 | 14.25 |
| Discriminatory MILP (25% shading) | 3 | 84 | 81.25 | 65 | 16.25 |

### Computational verification of the VCG Truthfulness Theorem

Let us sweep the bid of a winning landowner (`:river_flat`, true cost
$c_2 = 25$) and a losing landowner (`:mallee_north`, true cost
$c_6 = 29$) from $0.2 c_i$ to $1.8 c_i$ under VCG, plotting their exact
quasi-linear payoff $u_i(b_i) = p_i - c_i x_i$:

``` julia
mults = collect(0.2:0.05:1.8)
u_win = Float64[]
u_lose = Float64[]
for m in mults
    b_alt1 = copy(truthful_bids)
    b0 = truthful_bids[2]
    b_alt1[2] = ConservationBid(b0.landowner, b0.true_cost, m * b0.true_cost, b0.benefit)
    push!(u_win, reverse_auction_vcg(b_alt1, 95.0; optimizer=HiGHS.Optimizer,
                                     reserve_cost=150.0).landowner_surplus[2])

    b_alt2 = copy(truthful_bids)
    b6 = truthful_bids[6]
    b_alt2[6] = ConservationBid(b6.landowner, b6.true_cost, m * b6.true_cost, b6.benefit)
    push!(u_lose, reverse_auction_vcg(b_alt2, 95.0; optimizer=HiGHS.Optimizer,
                                      reserve_cost=150.0).landowner_surplus[6])
end

plt_vcg = Plots.plot(layout=(1, 2), size=(760, 340))
Plots.plot!(plt_vcg[1], mults, u_win; label="Winner (:river_flat, c=25)",
            color=:seagreen, lw=2.5)
Plots.plot!(plt_vcg[1], mults, u_lose; label="Non-winner (:mallee_north, c=29)",
            color=:steelblue, lw=2.5, ls=:dash)
Plots.vline!(plt_vcg[1], [1.0]; color=:firebrick, ls=:dot, label="Truthful bid (b_i = c_i)")
Plots.xlabel!(plt_vcg[1], "Reported bid ratio b_i / c_i")
Plots.ylabel!(plt_vcg[1], "Landowner surplus p_i - c_i x_i")
Plots.title!(plt_vcg[1], "VCG dominant-strategy truthfulness")

# PES adverse-selection screening menu & biodiversity offset multipliers
prob_grid = collect(0.1:0.1:0.8)
pes_qH = [pes_contract_design(; benefit_value=10.0, low_cost=2.0, high_cost=5.0,
                              prob_low=ν).high_cost_effort for ν in prob_grid]
pes_rent = [pes_contract_design(; benefit_value=10.0, low_cost=2.0, high_cost=5.0,
                                prob_low=ν).low_cost_rent for ν in prob_grid]
Plots.plot!(plt_vcg[2], prob_grid, pes_qH; label="High-cost effort q_H* (distorted)",
            color=:darkorange, marker=:circle)
Plots.hline!(plt_vcg[2], [2.0]; color=:gray, ls=:dot, label="First-best q_H^FB = 2.0")
Plots.xlabel!(plt_vcg[2], "Prior share of low-cost landowners ν")
Plots.ylabel!(plt_vcg[2], "Contracted high-cost effort q_H*")
Plots.title!(plt_vcg[2], "PES screening distortion (Ferraro 2008)")
png_figure(plt_vcg)
```

![](02_ecology_stackelberg_poaching_and_reverse_auctions_files/figure-commonmark/cell-7-output-1.png)

Notice the sharp step in the VCG surplus curve: under-bidding
(`b_i < c_i`) either leaves payoff unchanged or forces a non-winner to
win at a payment *below* true cost (negative surplus!), while
over-bidding (`b_i > c_i`) risks losing the contract altogether —
truthful bidding (`b_i = c_i`) attains the global maximum for every
landowner.

Finally, for development impacts requiring No-Net-Loss compensation with
a 25-year woodland maturation lag, `15%` restoration failure
probability, and `1.2x` leakage uncertainty, `biodiversity_offset_ratio`
quantifies the exact composite offset multiplier:

``` julia
off = biodiversity_offset_ratio(10.0; equivalence_ratio=1.25, time_lag=25.0,
                                discount_rate=0.03, failure_prob=0.15,
                                uncertainty_factor=1.20)
md_table(["Offset component", "Multiplier / Units"],
         [["Impact lost (habitat ha)", off.impact_units],
          ["Like-for-like equivalence ratio", off.like_for_like_ratio],
          ["25-year maturation lag (3%/yr)", off.time_lag_multiplier],
          ["Restoration failure buffer (p_f = 0.15)", off.failure_risk_multiplier],
          ["Uncertainty / leakage buffer", off.uncertainty_multiplier],
          ["Composite No-Net-Loss ratio", off.composite_ratio],
          ["Required offset area (habitat ha)", off.required_offset_units]];
         digits=3)
```

| Offset component                        | Multiplier / Units |
|:----------------------------------------|-------------------:|
| Impact lost (habitat ha)                |                 10 |
| Like-for-like equivalence ratio         |               1.25 |
| 25-year maturation lag (3%/yr)          |              2.094 |
| Restoration failure buffer (p_f = 0.15) |              1.176 |
| Uncertainty / leakage buffer            |                1.2 |
| Composite No-Net-Loss ratio             |              3.695 |
| Required offset area (habitat ha)       |             36.949 |
