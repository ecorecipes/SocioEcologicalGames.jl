# The Great Fish War and Ostrom Common-Pool Resource Social-Norm Tipping
Simon Frost

- [About this case study](#about-this-case-study)
- [Part 1: Levhari & Mirman (1980) Great Fish
  War](#part-1-levhari--mirman-1980-great-fish-war)
  - [Dynamic-programming benchmark via
    `AdaptiveManagement.jl`](#dynamic-programming-benchmark-via-adaptivemanagementjl)
- [Part 2: Ostrom CPR social-norm bistability and
  hysteresis](#part-2-ostrom-cpr-social-norm-bistability-and-hysteresis)
  - [Coupled human–resource resilience via `ResilienceCore.jl` and
    governance choice via
    `DecisionAnalysis.jl`](#coupled-humanresource-resilience-via-resiliencecorejl-and-governance-choice-via-decisionanalysisjl)

## About this case study

Shared renewable ecosystems face two fundamental strategic dilemmas.
First, when multiple sovereign fleets harvest a migratory or
transboundary stock without binding catch quotas, each nation discounts
the future stock value captured by rivals and over-harvests even under
full rationality. Second, inside local common-pool resource (CPR)
communities, informal social norms and graduated sanctions (Ostrom 1990)
can sustain cooperation — yet only above a critical social-norm
threshold, creating alternative stable states and hysteresis.

This case study brings together both classic ecological–economic models
in `SocioEcologicalGames.jl`:

1.  **Levhari & Mirman (1980)** (*The Great Fish War*, *Bell Journal of
    Economics* 11:322–334): exact closed-form $N$-nation Markov-Perfect
    Nash Equilibrium (MPNE) harvest rates, biomass depletion, and
    welfare dissipation for $N \in \{1, 2, 3, 5\}$, together with
    `AdaptiveManagement.jl` dynamic-programming benchmarks
    (`fishery_game_to_mdp`) and stochastic Markov-game equilibrium
    solving (`solve_markov_game`).
2.  **Sethi & Somanathan (1996)** and **Tavoni, Schlüter & Levin
    (2012)** (*The survival of the conformist*, *J. Theor. Biol.*
    299:152–161): coupled resource biomass $R(t)$ and cooperator-norm
    frequency $f_c(t)$ under logistic social ostracism $\omega(f_c)$,
    revealing exact bistability, tipping thresholds, hysteresis, full
    `ResilienceCore.jl` stability and transient-reactivity analysis
    (`ResilienceCore.linearise`), and `DecisionAnalysis.jl` governance
    evaluation (`governance_decision_problem`).

## Part 1: Levhari & Mirman (1980) Great Fish War

In the discrete-time Levhari–Mirman fishery, $N$ countries harvest
$c_{i,t} > 0$ from a shared stock evolving as

$$x_{t+1} = \Bigl(x_t - \sum_{i=1}^N c_{i,t}\Bigr)^\alpha, \qquad 0 < \alpha < 1,$$

with logarithmic utility $u_i(c_i) = \ln(c_i)$ and discount factor
$\beta \in (0, 1)$. Under a cooperative sole-owner planner, the optimal
escapement fraction is $\gamma_{\mathrm{coop}} = \alpha\beta$ and
steady-state biomass is
$x^*_{\mathrm{coop}} = (\alpha\beta)^{\alpha / (1 - \alpha)}$. Under
non-cooperative Markov-Perfect Nash play across $N$ symmetric nations,
each country accounts only for its own future benefit from conserved
stock, driving escapement down to

$$\gamma_{\mathrm{NE}}(N) = \frac{\alpha\beta}{N - (N - 1)\alpha\beta}, \qquad
x^*_{\mathrm{NE}}(N) = \gamma_{\mathrm{NE}}(N)^{\alpha / (1 - \alpha)}.$$

``` julia
using SocioEcologicalGames
using AdaptiveManagement
using DecisionAnalysis
using LinearAlgebra
using Plots
using ResilienceCore
include(joinpath("..", "_common.jl"))

α, β = 0.6, 0.9
ns = [1, 2, 3, 5]
eqs = [solve_fish_war(GreatFishWarModel(N, α, β)) for N in ns]

md_table(["Nations (N)", "Escapement γ_NE", "Per-nation harvest θ_i", "Total harvest",
          "Biomass x*_NE", "Biomass ratio (NE/Coop)", "Cons.-equiv. retention"],
         [[N, eq.nash_escapement_rate, eq.nash_harvest_rates[1],
           1.0 - eq.nash_escapement_rate, eq.nash_steady_state, eq.biomass_ratio,
           eq.welfare_dissipation] for (N, eq) in zip(ns, eqs)];
         digits=4)
```

| Nations (N) | Escapement γ_NE | Per-nation harvest θ_i | Total harvest | Biomass x\*\_NE | Biomass ratio (NE/Coop) | Cons.-equiv. retention |
|:---|---:|---:|---:|---:|---:|---:|
| 1 | 0.54 | 0.46 | 0.46 | 0.3968 | 1 | 1 |
| 2 | 0.3699 | 0.3151 | 0.6301 | 0.2249 | 0.5669 | 0.8785 |
| 3 | 0.2812 | 0.2396 | 0.7188 | 0.1492 | 0.3759 | 0.7265 |
| 5 | 0.1901 | 0.162 | 0.8099 | 0.0829 | 0.2089 | 0.517 |

For $\alpha = 0.6, \beta = 0.9$, the cooperative sole owner ($N = 1$)
leaves `54.0%` of the stock as escapement and maintains steady-state
biomass $x^*_{\mathrm{coop}} = 0.3968$. Adding a single non-cooperative
rival ($N = 2$) reduces escapement to `36.99%` and cuts steady-state
biomass to `0.2249` (`56.7%` of the cooperative stock), with
consumption- equivalent welfare retention falling to `87.85%`. With
$N = 5$ competing fleets, escapement collapses to `19.01%` and
steady-state biomass falls to `0.0829` — just `20.9%` of the cooperative
benchmark — while consumption-equivalent welfare drops to `51.7%` of the
cooperative optimum.

``` julia
x0 = 0.50
sim_coop = simulate_fish_war(GreatFishWarModel(2, α, β); x0, horizon=25, regime=:cooperative)
sim_n2 = simulate_fish_war(GreatFishWarModel(2, α, β); x0, horizon=25, regime=:nash)
sim_n5 = simulate_fish_war(GreatFishWarModel(5, α, β); x0, horizon=25, regime=:nash)

plt_fw = Plots.plot(layout=(1, 2), size=(760, 340))
Plots.plot!(plt_fw[1], sim_coop.times, sim_coop.biomass; label="Cooperative (N=1)",
            color=:seagreen, lw=2.5)
Plots.plot!(plt_fw[1], sim_n2.times, sim_n2.biomass; label="MPNE (N=2)",
            color=:darkorange, lw=2.5, ls=:dash)
Plots.plot!(plt_fw[1], sim_n5.times, sim_n5.biomass; label="MPNE (N=5)",
            color=:firebrick, lw=2.5, ls=:dot)
Plots.xlabel!(plt_fw[1], "Period t")
Plots.ylabel!(plt_fw[1], "Stock biomass x(t)")
Plots.title!(plt_fw[1], "Transboundary stock trajectories")

n_sweep = collect(1:10)
b_ratios = [solve_fish_war(GreatFishWarModel(N, α, β)).biomass_ratio for N in n_sweep]
w_ret = [solve_fish_war(GreatFishWarModel(N, α, β)).welfare_dissipation for N in n_sweep]
Plots.plot!(plt_fw[2], n_sweep, b_ratios; label="Biomass ratio x*_NE / x*_coop",
            color=:steelblue, marker=:circle)
Plots.plot!(plt_fw[2], n_sweep, w_ret; label="Cons.-equiv. welfare retention",
            color=:purple, marker=:diamond, ls=:dash)
Plots.xlabel!(plt_fw[2], "Number of competing nations N")
Plots.ylabel!(plt_fw[2], "Fraction of cooperative benchmark")
Plots.title!(plt_fw[2], "Dynamic tragedy of the commons")
png_figure(plt_fw)
```

![](01_ecology_levhari_mirman_fish_war_and_ostrom_cpr_files/figure-commonmark/cell-3-output-1.png)

### Dynamic-programming benchmark via `AdaptiveManagement.jl`

Using the `AdaptiveManagement` weak-dependency extension
(`fishery_game_to_mdp`), we can convert the 2-country Levhari–Mirman
fishery into discrete `EcologicalMDP`s for both the cooperative planner
and a single nation’s best-response against its rival’s MPNE harvest
rate, and also solve the full 2-player discrete stochastic game with
recruitment noise (`process_noise = 0.08`) via `solve_markov_game`:

``` julia
fw2 = GreatFishWarModel(2, α, β; player_names=[:fleet_north, :fleet_south])
eq2 = solve_fish_war(fw2)

bgrid = collect(0.05:0.05:1.0)
h_coop = collect(0.10:0.02:0.76)
h_br = collect(0.10:0.02:0.55)

mdp_coop = fishery_game_to_mdp(fw2; biomass_grid=bgrid, harvest_fractions=h_coop,
                               mode=:cooperative)
mdp_br = fishery_game_to_mdp(fw2; biomass_grid=bgrid, harvest_fractions=h_br,
                             mode=:best_response)

pol_coop = AdaptiveManagement.value_iteration(mdp_coop; tol=1e-9)
pol_br = AdaptiveManagement.policy_iteration(mdp_br)

idx50 = findfirst(x -> isapprox(x, 0.50; atol=1e-9), bgrid)
v_ana_coop = fish_war_value(eq2, 0.50; regime=:cooperative)[1]
v_ana_ne = fish_war_value(eq2, 0.50; regime=:nash)[1]

# Also solve discrete 2-player stochastic Markov game with 8% recruitment volatility
dmg = discretize_fish_war_game(fw2; biomass_grid=collect(0.10:0.10:0.80),
                               harvest_fractions=[0.15, 0.25, 0.35],
                               process_noise=0.08)
msol = solve_markov_game(dmg; tol=1e-7, max_iter=600, equilibrium_selector=:symmetric)

md_table(["Benchmark at x0 = 0.50", "Exact analytical", "AdaptiveManagement MDP", "Harvest fraction"],
         [["Cooperative planner (total h)", v_ana_coop, pol_coop.values[idx50],
           h_coop[pol_coop.policy[idx50]]],
          ["Best-response vs MPNE (per-nation h)", v_ana_ne, pol_br.values[idx50],
           h_br[pol_br.policy[idx50]]],
          ["Stochastic Markov game (σ=0.08)", "-", msol.values_1[5],
           dot(msol.policy_1[5, :], [0.15, 0.25, 0.35])]];
         digits=4)
```

| Benchmark at x0 = 0.50 | Exact analytical | AdaptiveManagement MDP | Harvest fraction |
|:---|---:|---:|---:|
| Cooperative planner (total h) | -23.4371 | -23.4486 | 0.46 |
| Best-response vs MPNE (per-nation h) | -24.7325 | -24.7895 | 0.32 |
| Stochastic Markov game (σ=0.08) | \- | -26.1182 | 0.35 |

The discrete `EcologicalMDP` policy matches the exact analytical harvest
fractions (`0.46` cooperative total vs `0.315` per-nation MPNE) to the
grid spacing (`0.02`), and the coupled stochastic Markov game converges
cleanly (`bellman_residual < 1e-7`) to a symmetric stationary
equilibrium.

## Part 2: Ostrom CPR social-norm bistability and hysteresis

Now consider a community of $N = 50$ harvesters sharing a renewable
stock ($r = 0.5$, $K = 100$) following **Sethi & Somanathan (1996)** and
**Tavoni, Schlüter & Levin (2012)**. Cooperators restrain individual
harvesting effort to $e_c = 0.30$, whereas defectors exert $e_d = 0.85$.
Defectors face a smooth social ostracism sanction
$\omega(f_c) = \omega_{\max} / (1 + \exp(-s(f_c - f_0)))$ that grows
with the prevalence of norm-abiding cooperators $f_c(t)$.

``` julia
cpr = OstromCPRModel()
cpr_eqs = cpr_equilibria(cpr)

md_table(["Regime", "Resource R*", "Cooperators f_c*", "Stable", "Spectral abscissa"],
         [[e.regime, e.state[1], e.state[2], e.is_stable, e.spectral_abscissa]
          for e in cpr_eqs];
         digits=4)
```

| Regime             | Resource R\* | Cooperators f_c\* | Stable | Spectral abscissa |
|:-------------------|-------------:|------------------:|-------:|------------------:|
| `collapsed`        |            0 |                 0 |     \- |            0.1016 |
| `collapsed`        |            0 |                 1 |     \- |            0.2867 |
| `full_defection`   |      20.3267 |                 0 |    yes |           -0.0195 |
| `full_cooperation` |      57.3485 |                 1 |    yes |           -0.2679 |
| `interior`         |      24.3732 |            0.1286 |     \- |             0.033 |

At the baseline sanction strength $\omega_{\max} = 1.4$, the
socio-ecological system is strictly **bistable**:

- **Sustainable stewardship** ($R^* = 57.35$, $f_c^* = 1.0$, stable):
  nearly triple the depleted biomass.
- **Tragedy of the commons** ($R^* = 20.33$, $f_c^* = 0.0$, stable):
  complete norm erosion and chronic stock depletion.
- **Tipping saddle** ($R^* = 24.37$, $f_c^* = 0.129$, unstable):
  separates the two basins of attraction.

Sweeping $\omega_{\max} \in [0, 2.6]$ upward from a defection-trapped
state (`low_fc = 0.05`) and downward from a cooperative community
(`high_fc = 0.95`) traces a wide hysteresis loop:

``` julia
omega_grid = collect(0.0:0.1:2.6)
hc = cpr_hysteresis(cpr, omega_grid; tspan=(0.0, 300.0), dt=0.05)

sim_sustain = simulate_cpr(cpr; tspan=(0.0, 150.0), dt=0.05, u0=[45.0, 0.35])
sim_collapse = simulate_cpr(cpr; tspan=(0.0, 150.0), dt=0.05, u0=[45.0, 0.08])

plt_cpr = Plots.plot(layout=(1, 2), size=(760, 340))
Plots.plot!(plt_cpr[1], hc.values, hc.backward_resource; label="Backward (from cooperation)",
            color=:seagreen, lw=2.5, marker=:circle, ms=3)
Plots.plot!(plt_cpr[1], hc.values, hc.forward_resource; label="Forward (from defection)",
            color=:firebrick, lw=2.5, ls=:dash, marker=:square, ms=3)
Plots.xlabel!(plt_cpr[1], "Max ostracism strength ω_max")
Plots.ylabel!(plt_cpr[1], "Steady-state resource R*")
Plots.title!(plt_cpr[1], "Social-norm hysteresis loop")

Plots.plot!(plt_cpr[2], sim_sustain.times, sim_sustain.resource;
            label="u0 = (45, 0.35) → stewardship", color=:seagreen, lw=2.5)
Plots.plot!(plt_cpr[2], sim_collapse.times, sim_collapse.resource;
            label="u0 = (45, 0.08) → tragedy", color=:firebrick, lw=2.5, ls=:dash)
Plots.xlabel!(plt_cpr[2], "Time t")
Plots.ylabel!(plt_cpr[2], "Resource biomass R(t)")
Plots.title!(plt_cpr[2], "Bistable trajectories at ω_max = 1.4")
png_figure(plt_cpr)
```

![](01_ecology_levhari_mirman_fish_war_and_ostrom_cpr_files/figure-commonmark/cell-6-output-1.png)

Notice the stark asymmetry of institutional tipping: an existing
cooperative community survives social-norm weakening down to
$\omega_{\max} \approx 0.6$ before collapsing, whereas once trapped in
full defection, rebuilding cooperation requires boosting sanctioning
strength above $\omega_{\max} \approx 2.1$.

### Coupled human–resource resilience via `ResilienceCore.jl` and governance choice via `DecisionAnalysis.jl`

A partial-sanctioning regime
($\omega_{\max} = 0.60, s = 8.0, f_0 = 0.20$) creates a genuinely
coupled **interior coexistence equilibrium**
($R^* = 48.90, f_c^* = 0.808$) where both ecological and social
perturbations feed back into one another. Linearising both the
full-cooperation equilibrium and the coupled interior equilibrium via
`ResilienceCore.linearise` unlocks the full suite of `ResilienceCore`
metrics:

``` julia
cpr_int = with_parameters(cpr, (; ostracism_max=0.60, ostracism_steepness=8.0,
                                ostracism_threshold=0.20))
J_coop = ResilienceCore.linearise(cpr)
J_int = ResilienceCore.linearise(cpr_int)

amp_coop, t_coop = ResilienceCore.max_amplification(J_coop)
amp_int, t_int = ResilienceCore.max_amplification(J_int)

md_table(["ResilienceCore metric", "Full cooperation (ω=1.4)", "Coupled interior (ω=0.60)"],
         [["Equilibrium R*", J_coop.equilibrium[1], J_int.equilibrium[1]],
          ["Equilibrium f_c*", J_coop.equilibrium[2], J_int.equilibrium[2]],
          ["Asymptotic resilience (-Re λ_max)", ResilienceCore.resilience(J_coop),
           ResilienceCore.resilience(J_int)],
          ["Reactivity (initial growth rate)", ResilienceCore.reactivity(J_coop),
           ResilienceCore.reactivity(J_int)],
          ["Max transient amplification", amp_coop, amp_int],
          ["Time to peak amplification", t_coop, t_int],
          ["Stochastic invariability", ResilienceCore.stochastic_invariability(J_coop),
           ResilienceCore.stochastic_invariability(J_int)],
          ["Press sensitivity norm", ResilienceCore.press_sensitivity(J_coop),
           ResilienceCore.press_sensitivity(J_int)]];
         digits=4)
```

| ResilienceCore metric | Full cooperation (ω=1.4) | Coupled interior (ω=0.60) |
|:---|---:|---:|
| Equilibrium R\* | 57.3485 | 48.8989 |
| Equilibrium f_c\* | 1 | 0.8083 |
| Asymptotic resilience (-Re λ_max) | 0.2679 | 0.1027 |
| Reactivity (initial growth rate) | 6.4492 | 4.9499 |
| Max transient amplification | 17.8565 | 27.9701 |
| Time to peak amplification | 3.6 | 7.5 |
| Stochastic invariability | 0.0002 | 0 |
| Press sensitivity norm | 182.3362 | 606.7436 |

Notice the ecological warning signal revealed by `ResilienceCore`: the
coupled interior equilibrium has less than half the asymptotic
resilience (`0.1027` vs `0.2679`), markedly higher press sensitivity,
and larger transient amplification (`max_amplification > 1`) caused by
the non-normal feedback between biomass depletion and norm defection.

Finally, for a community currently trapped in the low-cooperation basin
($u_0 = [22, 0.08]$), we wrap three institutional reform options across
uncertain ecological regeneration rates into a
`DecisionAnalysis.DecisionProblem`:

``` julia
cpr_trapped = with_parameters(cpr, (; initial_state=[22.0, 0.08]))
dp_gov = governance_decision_problem(
    cpr_trapped,
    [:status_quo => no_intervention,
     :modest_monitoring => GovernanceAction(:modest, (; ostracism_max=1.6)),
     :institutional_reform => GovernanceAction(:reform, (; ostracism_max=2.6))],
    [:slow_recovery => (; r=0.45), :baseline_growth => (; r=0.50),
     :fast_recovery => (; r=0.55)];
    utility=:final_resource, tspan=(0.0, 250.0), dt=0.1, baseline=:status_quo)

labelled_table("Governance policy / Growth state", dp_gov.payoff.actions,
               dp_gov.payoff.states, dp_gov.payoff.Q; digits=2)
```

| Governance policy / Growth state | `slow_recovery` | `baseline_growth` | `fast_recovery` |
|:---|---:|---:|---:|
| `status_quo` | 52.61 | 20.37 | 27.57 |
| `modest_monitoring` | 52.61 | 23.65 | 27.57 |
| `institutional_reform` | 52.61 | 57.35 | 61.23 |

Because `:modest_monitoring` ($\omega_{\max} = 1.6$) remains below the
upper hysteresis tipping threshold ($\approx 2.1$), it leaves the
community trapped in defection under both baseline and fast growth
(`R* = 23.65–27.57`), whereas `:institutional_reform`
($\omega_{\max} = 2.6$) breaks the trap across every ecological scenario
(`R* = 52.61–61.23`) — dominating unanimously under
`MaxExpectedUtility()`, `Maximin()`, and `MinimaxRegret()`.
