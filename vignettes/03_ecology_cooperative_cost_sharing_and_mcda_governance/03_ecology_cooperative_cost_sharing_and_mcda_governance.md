# Cooperative Watershed Cost-Sharing and Multi-Stakeholder Marine Zoning
Simon Frost

- [About this case study](#about-this-case-study)
- [Part 1: Transboundary river-basin restoration
  cost-sharing](#part-1-transboundary-river-basin-restoration-cost-sharing)
  - [When the Shapley value leaves the Core: non-convex multi-basin
    cooperation](#when-the-shapley-value-leaves-the-core-non-convex-multi-basin-cooperation)
- [Part 2: Multi-stakeholder Marine Protected Area (MPA)
  zoning](#part-2-multi-stakeholder-marine-protected-area-mpa-zoning)
  - [Outranking analysis: PROMETHEE I & II and ELECTRE
    I](#outranking-analysis-promethee-i--ii-and-electre-i)
  - [Multi-stakeholder voting: Condorcet, Borda, and Schulze
    beatpath](#multi-stakeholder-voting-condorcet-borda-and-schulze-beatpath)

## About this case study

Large-scale ecological restoration and spatial zoning depend not only on
optimal biological targets, but on **fair, coalitionally stable
cost-sharing** and **transparent multi-criteria conflict resolution**:

1.  **Transboundary watershed restoration cost-sharing** (Shapley 1953;
    Schmeidler 1969; Nash 1950): upstream, midstream, and estuary
    jurisdictions save substantial resources by coordinating riparian
    buffers and nutrient abatement jointly rather than acting alone. We
    contrast a **convex** three-jurisdiction watershed game (where the
    Shapley value lies inside the Core) against a **non-convex**
    coalition structure (Maschler–Peleg–Shapley benchmark) where the
    Shapley value triggers a blocking coalition while the **Nucleolus**
    stabilises the grand coalition, and compare both with the **Banzhaf
    index** and **asymmetric Nash Bargaining**.
2.  **Multi-stakeholder Marine Protected Area (MPA) zoning** (Brans &
    Vincke 1985; Roy 1968; Schulze 2011): five candidate spatial zoning
    plans are evaluated across four ecological and socio-economic
    criteria using **PROMETHEE I & II** and **ELECTRE I**, and then
    aggregated across five stakeholder groups using **Condorcet**,
    **Borda**, and **Schulze beatpath** social-choice rules.

## Part 1: Transboundary river-basin restoration cost-sharing

Consider three jurisdictions along a river basin — `headwaters`,
`valley`, and `delta` — tasked with meeting a joint water-quality and
wetland-restoration mandate. Stand-alone compliance costs are
`[40, 50, 60]` (\$M), whereas coordinated joint projects reduce total
cost to `78` (`headwaters + valley`), `85` (`headwaters + delta`), `90`
(`valley + delta`), and `105` (\$M) for the grand coalition — generating
`45` (\$M) in cooperative cost savings.

``` julia
using SocioEcologicalGames
using HiGHS
using LinearAlgebra
using Plots
include(joinpath("..", "_common.jl"))

jurisdictions = [:headwaters, :valley, :delta]
# Coalition cost function c(S) in cardinality order: {1}, {2}, {3}, {1,2}, {1,3}, {2,3}, {1,2,3}
costs_ws = CooperativeGame(3, [40.0, 50.0, 60.0, 78.0, 85.0, 90.0, 105.0];
                           player_names=jurisdictions)
savings_ws = cost_savings_game(costs_ws)

sh_ws = shapley_value(savings_ws)
bz_ws = banzhaf_index(savings_ws; normalized=true, scale_to_grand=true)
cr_ws = solve_core_allocation(savings_ws; optimizer=HiGHS.Optimizer)
nuc_ws = nucleolus(savings_ws; optimizer=HiGHS.Optimizer)
nb_ws = nash_bargaining([0.0, 0.0, 0.0], 45.0; weights=[0.25, 0.35, 0.40],
                        player_names=jurisdictions)

standalone = [40.0, 50.0, 60.0]

md_table(["Solution concept", "headwaters (sav / pay)", "valley (sav / pay)",
          "delta (sav / pay)", "In Core?", "Max excess"],
         [["Shapley value", "$(round(sh_ws[1]; digits=2)) / $(round(standalone[1]-sh_ws[1]; digits=2))",
           "$(round(sh_ws[2]; digits=2)) / $(round(standalone[2]-sh_ws[2]; digits=2))",
           "$(round(sh_ws[3]; digits=2)) / $(round(standalone[3]-sh_ws[3]; digits=2))",
           in_core(savings_ws, sh_ws), core_membership(savings_ws, sh_ws).max_excess],
          ["Norm. Banzhaf", "$(round(bz_ws[1]; digits=2)) / $(round(standalone[1]-bz_ws[1]; digits=2))",
           "$(round(bz_ws[2]; digits=2)) / $(round(standalone[2]-bz_ws[2]; digits=2))",
           "$(round(bz_ws[3]; digits=2)) / $(round(standalone[3]-bz_ws[3]; digits=2))",
           in_core(savings_ws, bz_ws), core_membership(savings_ws, bz_ws).max_excess],
          ["Least-Core LP", "$(round(cr_ws.allocation[1]; digits=2)) / $(round(standalone[1]-cr_ws.allocation[1]; digits=2))",
           "$(round(cr_ws.allocation[2]; digits=2)) / $(round(standalone[2]-cr_ws.allocation[2]; digits=2))",
           "$(round(cr_ws.allocation[3]; digits=2)) / $(round(standalone[3]-cr_ws.allocation[3]; digits=2))",
           cr_ws.nonempty, cr_ws.max_excess],
          ["Nucleolus", "$(round(nuc_ws[1]; digits=2)) / $(round(standalone[1]-nuc_ws[1]; digits=2))",
           "$(round(nuc_ws[2]; digits=2)) / $(round(standalone[2]-nuc_ws[2]; digits=2))",
           "$(round(nuc_ws[3]; digits=2)) / $(round(standalone[3]-nuc_ws[3]; digits=2))",
           in_core(savings_ws, nuc_ws), core_membership(savings_ws, nuc_ws).max_excess],
          ["Weighted Nash (0.25/0.35/0.40)", "$(round(nb_ws.payoffs[1]; digits=2)) / $(round(standalone[1]-nb_ws.payoffs[1]; digits=2))",
           "$(round(nb_ws.payoffs[2]; digits=2)) / $(round(standalone[2]-nb_ws.payoffs[2]; digits=2))",
           "$(round(nb_ws.payoffs[3]; digits=2)) / $(round(standalone[3]-nb_ws.payoffs[3]; digits=2))",
           in_core(savings_ws, nb_ws.payoffs),
           core_membership(savings_ws, nb_ws.payoffs).max_excess]];
         digits=3)
```

| Solution concept | headwaters (sav / pay) | valley (sav / pay) | delta (sav / pay) | In Core? | Max excess |
|:---|---:|---:|---:|---:|---:|
| Shapley value | 12.83 / 27.17 | 15.33 / 34.67 | 16.83 / 43.17 | yes | -12.167 |
| Norm. Banzhaf | 12.86 / 27.14 | 15.33 / 34.67 | 16.81 / 43.19 | yes | -12.143 |
| Least-Core LP | 12.5 / 27.5 | 12.5 / 37.5 | 20.0 / 40.0 | yes | -12.5 |
| Nucleolus | 12.5 / 27.5 | 15.0 / 35.0 | 17.5 / 42.5 | yes | -12.5 |
| Weighted Nash (0.25/0.35/0.40) | 11.25 / 28.75 | 15.75 / 34.25 | 18.0 / 42.0 | yes | -11.25 |

Because `is_convex_game(savings_ws) == true` (diminishing marginal
restoration costs), Shapley’s (1971) theorem guarantees that the Shapley
value lies strictly inside the Core (`max_excess = -12.167 < 0`), so no
pair of jurisdictions has an incentive to defect from the basin-wide
treaty.

### When the Shapley value leaves the Core: non-convex multi-basin cooperation

In real conservation negotiations, bilateral deals can be strongly
synergistic relative to adding a third party (violating convexity). In
the classic non-convex Maschler–Peleg–Shapley savings structure
`v = [0, 0, 0, 60, 48, 30, 72]`:

``` julia
nonconvex = CooperativeGame(3, [0.0, 0.0, 0.0, 60.0, 48.0, 30.0, 72.0];
                            player_names=[:upstream, :midstream, :estuary])
sh_nc = shapley_value(nonconvex)
nuc_nc = nucleolus(nonconvex; optimizer=HiGHS.Optimizer)
cm_sh = core_membership(nonconvex, sh_nc)
cm_nuc = core_membership(nonconvex, nuc_nc)

fmt_block(b) = isempty(b) ? "none" : string(b)

md_table(["Allocation (v = [0,0,0,60,48,30,72])", "upstream", "midstream", "estuary",
          "In Core?", "Max excess", "Blocking coalitions"],
         [["Shapley value", sh_nc..., cm_sh.in_core, cm_sh.max_excess,
           fmt_block(cm_sh.blocking_coalitions)],
          ["Nucleolus", nuc_nc..., cm_nuc.in_core, cm_nuc.max_excess,
           fmt_block(cm_nuc.blocking_coalitions)]];
         digits=2)
```

| Allocation (v = \[0,0,0,60,48,30,72\]) | upstream | midstream | estuary | In Core? | Max excess | Blocking coalitions |
|:---|---:|---:|---:|---:|---:|---:|
| Shapley value | 32 | 23 | 17 | \- | 5 | \[\[1, 2\]\] |
| Nucleolus | 40 | 22 | 10 | yes | -2 | none |

Here the Shapley value `[32, 23, 17]` gives `{upstream, midstream}` only
`55 < 60`, so those two jurisdictions can block the agreement
(`max_excess = +5.0`). The **Nucleolus** `[40, 22, 10]` reallocates
surplus to eliminate every blocking coalition simultaneously
(`max_excess = -2.0` across all three bilateral pairs!), making it the
unique maximally stable treaty allocation.

``` julia
plt_coop = Plots.plot(layout=(1, 2), size=(760, 340))
x_pos = 1:3
Plots.bar!(plt_coop[1], x_pos .- 0.2, sh_ws; bar_width=0.25, label="Shapley",
           color=:steelblue)
Plots.bar!(plt_coop[1], x_pos .+ 0.05, nuc_ws; bar_width=0.25, label="Nucleolus",
           color=:seagreen)
Plots.bar!(plt_coop[1], x_pos .+ 0.3, bz_ws; bar_width=0.25, label="Norm. Banzhaf",
           color=:darkorange)
Plots.xticks!(plt_coop[1], x_pos, string.(jurisdictions))
Plots.ylabel!(plt_coop[1], "Allocated cost savings (\$M)")
Plots.title!(plt_coop[1], "Convex watershed game (all in Core)")

Plots.bar!(plt_coop[2], x_pos .- 0.15, sh_nc; bar_width=0.3, label="Shapley (blocked!)",
           color=:firebrick, alpha=0.85)
Plots.bar!(plt_coop[2], x_pos .+ 0.15, nuc_nc; bar_width=0.3, label="Nucleolus (in Core)",
           color=:seagreen, alpha=0.85)
Plots.xticks!(plt_coop[2], x_pos, ["upstream", "midstream", "estuary"])
Plots.ylabel!(plt_coop[2], "Allocated surplus (\$M)")
Plots.title!(plt_coop[2], "Non-convex game: Shapley vs. Nucleolus")
png_figure(plt_coop)
```

![](03_ecology_cooperative_cost_sharing_and_mcda_governance_files/figure-commonmark/cell-4-output-1.png)

## Part 2: Multi-stakeholder Marine Protected Area (MPA) zoning

A coastal planning authority must choose among five MPA zoning designs
(`no_take`, `seasonal`, `zoned_mix`, `artisanal`, `corridor`) scored on
four criteria: `biodiversity` (0–100 index), `fishery_yield` (0–100),
`ecotourism` (0–100), and `compliance` (0–100), with policy weights
`[0.35, 0.25, 0.20, 0.20]`.

``` julia
alts = [:no_take, :seasonal, :zoned_mix, :artisanal, :corridor]
crits = [:biodiversity, :fishery_yield, :ecotourism, :compliance]
M_mpa = [92.0 60.0 70.0 80.0;
         75.0 88.0 72.0 65.0;
         82.0 74.0 86.0 78.0;
         65.0 92.0 64.0 85.0;
         88.0 68.0 80.0 74.0]
w_mpa = [0.35, 0.25, 0.20, 0.20]

labelled_table("Zoning plan / Criterion", alts, crits, M_mpa; digits=1)
```

| Zoning plan / Criterion | `biodiversity` | `fishery_yield` | `ecotourism` | `compliance` |
|:---|---:|---:|---:|---:|
| `no_take` | 92 | 60 | 70 | 80 |
| `seasonal` | 75 | 88 | 72 | 65 |
| `zoned_mix` | 82 | 74 | 86 | 78 |
| `artisanal` | 65 | 92 | 64 | 85 |
| `corridor` | 88 | 68 | 80 | 74 |

### Outranking analysis: PROMETHEE I & II and ELECTRE I

``` julia
pr_lin = promethee(M_mpa, w_mpa; preference_fn=:linear, q=4.0, p=18.0,
                   alternatives=alts, criteria=crits)
pr_us = promethee(M_mpa, w_mpa; preference_fn=:usual, alternatives=alts, criteria=crits)
el = electre_i(M_mpa, w_mpa; c_threshold=0.60, d_threshold=0.55,
               alternatives=alts, criteria=crits)

md_table(["Zoning plan", "PROMETHEE φ⁺ (linear)", "PROMETHEE φ⁻ (linear)",
          "Net flow φ (linear)", "Net flow φ (usual)", "ELECTRE I kernel?"],
         [[alts[i], pr_lin.phi_plus[i], pr_lin.phi_minus[i], pr_lin.phi_net[i],
           pr_us.phi_net[i], i in el.kernel] for i in 1:5];
         digits=3)
```

| Zoning plan | PROMETHEE φ⁺ (linear) | PROMETHEE φ⁻ (linear) | Net flow φ (linear) | Net flow φ (usual) | ELECTRE I kernel? |
|:---|---:|---:|---:|---:|---:|
| `no_take` | 0.26 | 0.255 | 0.004 | 0.1 | yes |
| `seasonal` | 0.221 | 0.346 | -0.124 | -0.25 | \- |
| `zoned_mix` | 0.321 | 0.168 | 0.154 | 0.2 | yes |
| `artisanal` | 0.277 | 0.408 | -0.131 | -0.1 | yes |
| `corridor` | 0.271 | 0.173 | 0.097 | 0.05 | \- |

Verify the exact zero-sum net-flow law
(`abs(sum(pr_lin.phi_net)) < 1e-14`)! Both PROMETHEE II (linear and
usual preference functions) and ELECTRE I identify `:zoned_mix` as a top
consensus plan — balancing strong biodiversity (`82`), the highest
ecotourism score (`86`), and solid fishery yield (`74`) and compliance
(`78`) without triggering high discordance on any single stakeholder
criterion.

### Multi-stakeholder voting: Condorcet, Borda, and Schulze beatpath

Suppose five coastal stakeholder groups (weighted by representation:
`12` conservation NGOs, `10` commercial fishers, `9` artisanal
cooperatives, `8` tourism operators, and `6` indigenous co-management
councils — `45` total delegates) submit strict preference rankings over
the five zoning plans. Notice how cycling preferences across
conservation vs. fishery interests create a genuine social-choice
conflict:

``` julia
# Rankings over 1=:no_take, 2=:seasonal, 3=:zoned_mix, 4=:artisanal, 5=:corridor
stakeholder_ballots = [
    [1, 5, 3, 2, 4],  # Conservation NGOs (weight 12)
    [2, 4, 3, 5, 1],  # Commercial fishers (weight 10)
    [4, 3, 2, 5, 1],  # Artisanal cooperatives (weight 9)
    [3, 5, 1, 2, 4],  # Ecotourism operators (weight 8)
    [5, 3, 1, 4, 2],  # Indigenous co-managers (weight 6)
]
stakeholder_weights = [12.0, 10.0, 9.0, 8.0, 6.0]

d_mpa = pairwise_preferences(stakeholder_ballots, 5; weights=stakeholder_weights)
cw = condorcet_winner(d_mpa; alternatives=alts)
bc = borda_count(d_mpa; alternatives=alts)
sc = schulze_ranking(d_mpa; alternatives=alts)

md_table(["Method", "1st", "2nd", "3rd", "4th", "5th", "Winner"],
         [["PROMETHEE II (linear)", pr_lin.ranked_alternatives..., pr_lin.ranked_alternatives[1]],
          ["Borda count", bc.ranked_alternatives..., bc.winner],
          ["Schulze beatpath", sc.ranked_alternatives..., sc.winner],
          ["Condorcet winner", "-", "-", "-", "-", "-", cw]];
         digits=3)
```

| Method | 1st | 2nd | 3rd | 4th | 5th | Winner |
|:---|---:|---:|---:|---:|---:|---:|
| PROMETHEE II (linear) | `zoned_mix` | `corridor` | `no_take` | `seasonal` | `artisanal` | `zoned_mix` |
| Borda count | `zoned_mix` | `corridor` | `seasonal` | `no_take` | `artisanal` | `zoned_mix` |
| Schulze beatpath | `zoned_mix` | `corridor` | `no_take` | `seasonal` | `artisanal` | `zoned_mix` |
| Condorcet winner | \- | \- | \- | \- | \- | `zoned_mix` |

``` julia
plt_mcda = Plots.plot(layout=(1, 2), size=(760, 340))
ord = pr_lin.ranking
Plots.bar!(plt_mcda[1], string.(alts[ord]), pr_lin.phi_net[ord];
           label="PROMETHEE II φ(a)", color=[:seagreen, :steelblue, :darkorange, :gray, :firebrick])
Plots.hline!(plt_mcda[1], [0.0]; color=:black, ls=:dot, label="")
Plots.ylabel!(plt_mcda[1], "Net outranking flow φ")
Plots.title!(plt_mcda[1], "PROMETHEE II net flows (sum = 0)")

Plots.bar!(plt_mcda[2], string.(alts), bc.scores; label="Borda points", color=:steelblue,
           alpha=0.8)
Plots.ylabel!(plt_mcda[2], "Weighted Borda score")
Plots.title!(plt_mcda[2], "Stakeholder Borda scores (Schulze winner: $(sc.winner))")
png_figure(plt_mcda)
```

![](03_ecology_cooperative_cost_sharing_and_mcda_governance_files/figure-commonmark/cell-8-output-1.png)

Every governance lens — PROMETHEE II net outranking flow, ELECTRE I’s
non-outranked kernel, Borda scoring, Condorcet pairwise majority, and
Schulze’s widest-path beatpath ranking — converges on `:zoned_mix` as
the robust compromise zoning plan, while also making explicit how each
stakeholder group’s veto thresholds and pairwise margins shape the
ranking of runner-up plans (`:corridor` vs. `:no_take`
vs. `:artisanal`).
