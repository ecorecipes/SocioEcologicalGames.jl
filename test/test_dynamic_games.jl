@testset "Dynamic and stochastic resource games" begin
    # 1. Levhari & Mirman (1980) exact analytical checks
    α, β = 0.6, 0.9
    m1 = GreatFishWarModel(1, α, β)
    eq1 = solve_fish_war(m1)
    @test eq1.nash_escapement_rate ≈ α * β
    @test eq1.nash_steady_state ≈ eq1.coop_steady_state
    @test eq1.biomass_ratio ≈ 1.0
    @test eq1.welfare_dissipation ≈ 1.0

    # N = 2 classic formulas: gamma_NE = αβ / (2 - αβ), theta_i = (1 - αβ) / (2 - αβ)
    m2 = GreatFishWarModel(2, α, β; player_names = [:fleet_A, :fleet_B])
    eq2 = solve_fish_war(m2)
    @test eq2.nash_escapement_rate ≈ (α * β) / (2.0 - α * β)
    @test all(θ -> θ ≈ (1.0 - α * β) / (2.0 - α * β), eq2.nash_harvest_rates)
    @test eq2.nash_steady_state < eq2.coop_steady_state
    @test 0.0 < eq2.biomass_ratio < 1.0
    @test 0.0 < eq2.welfare_dissipation < 1.0
    @test all(>(0.0), eq2.welfare_gap)

    # Tragedy of the commons worsens strictly with N = 1 < 2 < 3 < 5
    ratios = [
        solve_fish_war(GreatFishWarModel(N, α, β)).biomass_ratio
            for N in (1, 2, 3, 5)
    ]
    @test issorted(ratios; rev = true)
    @test ratios[1] ≈ 1.0
    @test ratios[end] < 0.25

    # Forward simulation converges to analytical steady-state biomass & exact Bellman value
    sim_ne = simulate_fish_war(m2; x0 = 0.5, horizon = 250, regime = :nash)
    sim_co = simulate_fish_war(m2; x0 = 0.5, horizon = 250, regime = :cooperative)
    @test isapprox(sim_ne.biomass[end], eq2.nash_steady_state; atol = 1.0e-10)
    @test isapprox(sim_co.biomass[end], eq2.coop_steady_state; atol = 1.0e-10)
    @test isapprox(
        sim_ne.discounted_utility, fish_war_value(eq2, 0.5; regime = :nash);
        atol = 1.0e-7
    )
    @test isapprox(
        sim_co.discounted_utility, fish_war_value(eq2, 0.5; regime = :cooperative);
        atol = 1.0e-7
    )
    @test Tables.istable(typeof(sim_ne))
    @test length(Tables.rows(sim_ne)) == 250

    # Asymmetric discount factors
    m_asym = GreatFishWarModel(0.55, [0.85, 0.92])
    eq_asym = solve_fish_war(m_asym)
    # More impatient player (0.85) harvests a larger share than patient player (0.92)
    @test eq_asym.nash_harvest_rates[1] > eq_asym.nash_harvest_rates[2]
    sim_asym = simulate_fish_war(m_asym; x0 = 0.4, horizon = 250, regime = :nash)
    @test isapprox(
        sim_asym.discounted_utility, fish_war_value(eq_asym, 0.4; regime = :nash);
        atol = 1.0e-7
    )

    # EcologicalInterfaces adapter verbs on GreatFishWarModel
    m2_low = with_parameters(m2, (; alpha = 0.5))
    @test m2_low.alpha == 0.5
    @test outcome(simulate(m2; horizon = 30)).final_biomass > 0.0

    # 2. General DiscreteMarkovGame & coupled Bellman value iteration
    dmg = discretize_fish_war_game(
        m2; biomass_grid = collect(0.1:0.1:0.8),
        harvest_fractions = [0.15, 0.25, 0.35],
        process_noise = 0.05
    )
    msol = solve_markov_game(
        dmg; tol = 1.0e-7, max_iter = 600, damping = 0.5,
        equilibrium_selector = :symmetric
    )
    @test msol.converged
    @test msol.bellman_residual <= 1.0e-7
    # Symmetric game => symmetric value functions across players
    @test isapprox(msol.values_1, msol.values_2; atol = 1.0e-6)
    # Value strictly increases with stock biomass
    @test issorted(msol.values_1)

    # Display checks
    @test occursin("GreatFishWarModel", sprint(show, m2))
    @test occursin("FishWarEquilibrium", sprint(show, MIME("text/plain"), eq2))
    @test occursin("|", sprint(show, MIME("text/markdown"), eq2))
    @test occursin("<table>", sprint(show, MIME("text/html"), eq2))
end
