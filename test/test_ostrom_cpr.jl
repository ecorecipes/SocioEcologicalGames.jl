@testset "Ostrom CPR and social-norm dynamics" begin
    m = OstromCPRModel()
    eqs = cpr_equilibria(m)
    regimes = [e.regime for e in eqs]
    @test :full_cooperation in regimes
    @test :full_defection in regimes
    @test :interior in regimes

    eq_coop = only(filter(e -> e.regime === :full_cooperation, eqs))
    eq_def = only(filter(e -> e.regime === :full_defection, eqs))
    eq_sad = only(filter(e -> e.regime === :interior, eqs))
    @test eq_coop.is_stable
    @test eq_def.is_stable
    @test !eq_sad.is_stable
    @test eq_coop.state[1] > 2.5 * eq_def.state[1]
    @test norm(cpr_rhs(m, eq_coop.state, 0.0), Inf) < 1.0e-12
    @test norm(cpr_rhs(m, eq_def.state, 0.0), Inf) < 1.0e-12
    @test norm(cpr_rhs(m, eq_sad.state, 0.0), Inf) < 1.0e-10

    # Bistability: two initial conditions converge to opposite attractors
    sim_high = simulate_cpr(m; tspan = (0.0, 250.0), dt = 0.05, u0 = [50.0, 0.7])
    sim_low = simulate_cpr(m; tspan = (0.0, 450.0), dt = 0.05, u0 = [25.0, 0.05])
    @test isapprox(sim_high.resource[end], eq_coop.state[1]; atol = 1.0e-3)
    @test sim_high.cooperators[end] > 0.999
    @test isapprox(sim_low.resource[end], eq_def.state[1]; atol = 1.0e-3)
    @test sim_low.cooperators[end] < 0.01

    # Analytical Jacobian matches central finite differences to < 1e-7
    u_probe = [42.0, 0.55]
    J_exact = cpr_jacobian(m, u_probe)
    h = 1.0e-6
    J_fd = hcat(
        (cpr_rhs(m, u_probe .+ [h, 0.0]) .- cpr_rhs(m, u_probe .- [h, 0.0])) ./
            (2h),
        (cpr_rhs(m, u_probe .+ [0.0, h]) .- cpr_rhs(m, u_probe .- [0.0, h])) ./
            (2h)
    )
    @test isapprox(J_exact, J_fd; atol = 1.0e-7)

    # Hysteresis loop over ostracism strength exhibits clear bistable window
    hc = cpr_hysteresis(m, collect(0.0:0.2:2.6); tspan = (0.0, 250.0), dt = 0.05)
    @test count(hc.bistable_mask) >= 5
    @test hc.forward_cooperators[1] < 0.05
    @test hc.forward_cooperators[end] > 0.95
    @test hc.backward_cooperators[end] > 0.95
    @test hc.backward_cooperators[1] < 0.05

    # Coupled interior stable coexistence regime
    m_int = with_parameters(
        m,
        (;
            ostracism_max = 0.6, ostracism_steepness = 8.0,
            ostracism_threshold = 0.2,
        )
    )
    int_stable = filter(e -> e.regime === :interior && e.is_stable, cpr_equilibria(m_int))
    @test length(int_stable) == 1
    @test 0.5 < int_stable[1].state[2] < 0.95

    # EcologicalInterfaces adapter verbs & Tables
    act = GovernanceAction(:boost_sanctions, (; ostracism_max = 2.5))
    m_act = apply_action(m, act)
    @test m_act.ostracism_max == 2.5
    o = outcome(simulate(m; tspan = (0.0, 100.0), dt = 0.1))
    @test o.final_resource > 50.0
    @test o.cooperation_sustained == 1.0
    @test !isempty(parameter_draws(m))
    @test draw_weights(m) == [1.0]
    @test Tables.istable(typeof(sim_high))
    @test length(Tables.rows(sim_high)) == length(sim_high.times)
    @test occursin("OstromCPRModel", sprint(show, m))
end
