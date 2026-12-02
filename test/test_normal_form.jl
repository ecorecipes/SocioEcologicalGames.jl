@testset "Normal-form and evolutionary games" begin
    # 1. Prisoner's Dilemma: unique strict pure Nash equilibrium (Defect, Defect)
    pd = BimatrixGame([3.0 0.0; 5.0 1.0]; actions = [:cooperate, :defect])
    pne_pd = pure_nash_equilibria(pd)
    @test length(pne_pd) == 1
    @test pne_pd[1].strategies[1] == [0.0, 1.0]
    @test pne_pd[1].strategies[2] == [0.0, 1.0]
    @test pne_pd[1].payoffs == [1.0, 1.0]
    @test pne_pd[1].is_pure
    @test is_nash_equilibrium(pd, [0.0, 1.0], [0.0, 1.0])
    @test !is_nash_equilibrium(pd, [1.0, 0.0], [1.0, 0.0])
    @test best_responses(pd, [1.0, 0.0]; player = 1) == [2]
    @test best_responses(pd, [0.0, 1.0]; player = 2) == [2]
    @test optimal_social_welfare(pd) == 6.0
    @test price_of_anarchy(pd) ≈ 3.0
    @test price_of_stability(pd) ≈ 3.0

    # 2. Battle of the Sexes: 2 pure + 1 mixed NE
    bos = BimatrixGame(
        [3.0 0.0; 0.0 2.0], [2.0 0.0; 0.0 3.0];
        row_actions = [:opera, :football], col_actions = [:opera, :football]
    )
    eqs_bos = mixed_nash_support_enumeration(bos)
    @test length(eqs_bos) == 3
    @test count(e -> e.is_pure, eqs_bos) == 2
    @test count(e -> !e.is_pure, eqs_bos) == 1
    mixed_bos = only(filter(e -> !e.is_pure, eqs_bos))
    @test isapprox(mixed_bos.strategies[1], [0.6, 0.4]; atol = 1.0e-12)
    @test isapprox(mixed_bos.strategies[2], [0.4, 0.6]; atol = 1.0e-12)
    @test isapprox(mixed_bos.payoffs, [1.2, 1.2]; atol = 1.0e-12)
    @test price_of_stability(bos; equilibria = eqs_bos) ≈ 1.0
    @test price_of_anarchy(bos; equilibria = eqs_bos) ≈ 5.0 / 2.4

    # 3. Lemke-Howson finds valid Nash equilibria across all initial labels
    for lbl in 1:4
        lh = lemke_howson(bos; initial_label = lbl)
        @test is_nash_equilibrium(bos, lh.strategies[1], lh.strategies[2]; tol = 1.0e-9)
    end
    mp = BimatrixGame([1.0 -1.0; -1.0 1.0], [-1.0 1.0; 1.0 -1.0])
    eq_mp = lemke_howson(mp; initial_label = 1)
    @test isapprox(eq_mp.strategies[1], [0.5, 0.5]; atol = 1.0e-10)
    @test isapprox(eq_mp.strategies[2], [0.5, 0.5]; atol = 1.0e-10)
    @test isempty(pure_nash_equilibria(mp))
    @test length(mixed_nash_support_enumeration(mp)) == 1

    # 4. 3-player NormalFormGame (3-country public-good tragedy)
    U1 = zeros(2, 2, 2)
    U2 = zeros(2, 2, 2)
    U3 = zeros(2, 2, 2)
    # Action 1 = conserve (cost 2, adds +1.5 to all), Action 2 = exploit (cost 0)
    for a1 in 1:2, a2 in 1:2, a3 in 1:2
        n_coop = (a1 == 1) + (a2 == 1) + (a3 == 1)
        pub = 1.5 * n_coop
        U1[a1, a2, a3] = pub - (a1 == 1 ? 2.0 : 0.0)
        U2[a1, a2, a3] = pub - (a2 == 1 ? 2.0 : 0.0)
        U3[a1, a2, a3] = pub - (a3 == 1 ? 2.0 : 0.0)
    end
    nfg = NormalFormGame([U1, U2, U3]; players = [:north, :central, :south])
    pne3 = pure_nash_equilibria(nfg)
    @test length(pne3) == 1
    @test pne3[1].strategies == [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
    @test is_nash_equilibrium(nfg, pne3[1].strategies)
    @test best_responses(nfg, [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], 1) == [2]
    @test optimal_social_welfare(nfg) ≈ 7.5
    @test social_welfare(nfg, [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]) ≈ 7.5
    @test length(pure_nash_equilibria(NormalFormGame(pd))) == 1

    # 5. Evolutionary games: ESS & Replicator dynamics
    A_hd = [-1.0 4.0; 0.0 2.0] # Hawk-Dove: unique mixed ESS (2/3, 1/3)
    @test is_ess(A_hd, [2.0 / 3.0, 1.0 / 3.0])
    @test !is_ess(A_hd, [1.0, 0.0])
    @test !is_ess(A_hd, [0.0, 1.0])
    ess_hd = find_ess(A_hd)
    @test length(ess_hd) == 1
    @test isapprox(ess_hd[1], [2.0 / 3.0, 1.0 / 3.0]; atol = 1.0e-10)

    # Zero-sum RPS has NO ESS (cycling); winning-bonus RPS has unique interior ESS
    A_rps0 = [0.0 -1.0 1.0; 1.0 0.0 -1.0; -1.0 1.0 0.0]
    @test !is_ess(A_rps0, [1 / 3, 1 / 3, 1 / 3])
    @test isempty(find_ess(A_rps0))
    A_rps_s = [0.0 -1.0 2.0; 2.0 0.0 -1.0; -1.0 2.0 0.0]
    @test is_ess(A_rps_s, [1 / 3, 1 / 3, 1 / 3])

    # Boundary-face ESS check: strict pure vs weakly dominated alternative best response
    A_weak = [1.0 1.0; 1.0 0.0] # (1,0) is NE with alt BR (0,1); (0-1)'A(0-1) = -1 < 0 => ESS
    @test is_ess(A_weak, [1.0, 0.0])
    A_non_ess = [1.0 1.0; 1.0 2.0] # (1,0) is NE with alt BR (0,1); invader gets 2 > 1 => NOT ESS
    @test !is_ess(A_non_ess, [1.0, 0.0])

    sim = simulate_replicator(
        A_hd, [0.1, 0.9]; tspan = (0.0, 30.0), dt = 0.02,
        strategy_names = [:hawk, :dove]
    )
    @test sim.max_simplex_drift < 1.0e-14
    @test isapprox(sim.states[end, :], [2.0 / 3.0, 1.0 / 3.0]; atol = 1.0e-5)
    @test Tables.istable(typeof(sim))
    @test length(Tables.rows(sim)) == length(sim.times)

    # Error handling & show
    @test_throws ArgumentError BimatrixGame([1.0 2.0], reshape([1.0, 2.0], 2, 1))
    @test_throws ArgumentError lemke_howson(pd; initial_label = 10)
    @test occursin("BimatrixGame", sprint(show, pd))
    @test occursin("NormalFormGame", sprint(show, nfg))
    @test occursin("NashEquilibrium", sprint(show, pne_pd[1]))
end
