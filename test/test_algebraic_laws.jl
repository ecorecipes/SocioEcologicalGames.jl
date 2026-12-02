@testset "Algebraic and game-theoretic laws" begin
    rng = Xoshiro(2026)

    # 1. Open-Game Stackelberg Dominance: u_L^SSE >= u_L^NE across random & structured games
    @testset "Stackelberg leader utility dominates simultaneous Nash (u_L^SSE >= u_L^NE)" begin
        for _ in 1:15
            m = rand(rng, 2:4)
            n = rand(rng, 2:4)
            A = randn(rng, m, n)
            B = randn(rng, m, n)
            bg = BimatrixGame(A, B)
            sg = StackelbergGame(bg)
            sse = solve_stackelberg(sg; optimizer = HiGHS.Optimizer)
            lh = lemke_howson(bg; initial_label = 1)
            @test is_nash_equilibrium(bg, lh.strategies[1], lh.strategies[2]; tol = 1.0e-8)
            @test sse.leader_payoff >= lh.payoffs[1] - 1.0e-7
            # Mixed SSE also dominates pure Stackelberg commitment
            sse_pure = solve_stackelberg_pure(sg)
            @test sse.leader_payoff >= sse_pure.leader_payoff - 1.0e-7
        end
    end

    # 2. Exact Shapley Axioms (< 1e-12) & Convex Game Core Inclusion
    @testset "Shapley axioms (Efficiency, Symmetry, Null-player, Additivity) and Convex-in-Core" begin
        v1 = [
            0.0, 0.0, 0.0, 0.0, 10.0, 15.0, 20.0, 12.0, 18.0, 25.0, 45.0, 55.0, 60.0,
            65.0, 100.0,
        ]
        v2 = [2.0, 2.0, 5.0, 0.0, 6.0, 9.0, 2.0, 9.0, 2.0, 5.0, 15.0, 6.0, 9.0, 9.0, 15.0]
        g1 = CooperativeGame(4, v1)
        g2 = CooperativeGame(4, v2)
        g_sum = CooperativeGame(4, v1 .+ v2)
        g_scaled = CooperativeGame(4, 2.5 .* v1)

        φ1 = shapley_value(g1)
        φ2 = shapley_value(g2)
        φ_sum = shapley_value(g_sum)
        φ_scaled = shapley_value(g_scaled)

        # Efficiency
        @test abs(sum(φ1) - coalition_value(g1, [1, 2, 3, 4])) < 1.0e-12
        @test abs(sum(φ2) - coalition_value(g2, [1, 2, 3, 4])) < 1.0e-12
        # Linearity / Additivity
        @test norm(φ_sum - (φ1 .+ φ2), Inf) < 1.0e-12
        @test norm(φ_scaled - (2.5 .* φ1), Inf) < 1.0e-12
        # Symmetry: in g2 players 1 and 2 are completely symmetric
        @test abs(φ2[1] - φ2[2]) < 1.0e-12
        # Null player: in g2 player 4 adds 0 to every coalition
        @test abs(φ2[4]) < 1.0e-12

        # Convex games ALWAYS have Shapley value in the Core (Shapley 1971)
        for trial in 1:8
            # Convex game generator: v(S) = (sum_{i in S} a_i)^2 (strictly supermodular)
            a = rand(rng, 4) .+ 0.5
            gc = CooperativeGame(4, S -> (sum(a[i] for i in S))^2)
            @test is_convex_game(gc)
            @test is_superadditive(gc)
            @test in_core(gc, shapley_value(gc); tol = 1.0e-9)
        end
    end

    # 3. VCG Dominant-Strategy Incentive Compatibility (Truthfulness Theorem)
    @testset "VCG dominant-strategy truthfulness under unilateral misreporting" begin
        base_bids = [
            ConservationBid(:p1, 18.0, 18.0, 24.0),
            ConservationBid(:p2, 25.0, 25.0, 35.0),
            ConservationBid(:p3, 14.0, 14.0, 16.0),
            ConservationBid(:p4, 32.0, 32.0, 40.0),
            ConservationBid(:p5, 22.0, 22.0, 25.0),
            ConservationBid(:p6, 29.0, 29.0, 31.0),
        ]

        # Test target mode across ALL 6 bidders and 12 misreport multipliers (under- & over-bidding)
        res_truth_t = reverse_auction_vcg(
            base_bids, 75.0; optimizer = HiGHS.Optimizer,
            mode = :target, reserve_cost = 120.0
        )
        for i in eachindex(base_bids)
            u_truth = res_truth_t.landowner_surplus[i]
            for mult in (0.0, 0.25, 0.5, 0.75, 0.9, 1.05, 1.2, 1.5, 2.0, 3.0)
                alt = copy(base_bids)
                b0 = base_bids[i]
                alt[i] = ConservationBid(
                    b0.landowner, b0.true_cost, mult * b0.true_cost,
                    b0.benefit
                )
                res_alt = reverse_auction_vcg(
                    alt, 75.0; optimizer = HiGHS.Optimizer,
                    mode = :target, reserve_cost = 120.0
                )
                @test res_alt.landowner_surplus[i] <= u_truth + 1.0e-7
            end
        end

        # Test welfare mode truthfulness too
        res_truth_w = reverse_auction_vcg(
            base_bids, 0.9; optimizer = HiGHS.Optimizer,
            mode = :welfare, max_winners = 3
        )
        for i in eachindex(base_bids)
            u_truth = res_truth_w.landowner_surplus[i]
            for mult in (0.0, 0.5, 0.85, 1.15, 1.5, 2.5)
                alt = copy(base_bids)
                b0 = base_bids[i]
                alt[i] = ConservationBid(
                    b0.landowner, b0.true_cost, mult * b0.true_cost,
                    b0.benefit
                )
                res_alt = reverse_auction_vcg(
                    alt, 0.9; optimizer = HiGHS.Optimizer,
                    mode = :welfare, max_winners = 3
                )
                @test res_alt.landowner_surplus[i] <= u_truth + 1.0e-7
            end
        end
    end

    # 4. Replicator Simplex Invariance (< 1e-14)
    @testset "Replicator tangent-simplex invariance" begin
        for n in (2, 3, 4)
            A = randn(rng, n, n)
            x0 = rand(rng, n) .+ 0.2
            x0 ./= sum(x0)
            @test abs(sum(replicator_rhs(A, x0))) < 1.0e-14
            sim = simulate_replicator(A, x0; tspan = (0.0, 20.0), dt = 0.01)
            @test sim.max_simplex_drift < 1.0e-14
        end
    end

    # 5. PROMETHEE Zero-Sum Net Flows & Schulze Condorcet / Monotonicity / Clone Invariants
    @testset "PROMETHEE zero-sum net flows and Schulze social-choice axioms" begin
        M = rand(rng, 6, 5) .* 100.0
        w = rand(rng, 5) .+ 0.1
        for fn in (:usual, :ushape, :vshape, :level, :linear, :gaussian)
            pr = promethee(M, w; preference_fn = fn, q = 5.0, p = 25.0)
            @test abs(sum(pr.phi_net)) < 1.0e-13
        end

        # Schulze Condorcet consistency & monotonicity
        ballots = [[1, 3, 2, 4], [2, 1, 4, 3], [3, 1, 2, 4], [1, 2, 3, 4], [4, 2, 1, 3]]
        cw = condorcet_winner(ballots, 4)
        @test cw === :alt_1
        sc = schulze_ranking(ballots, 4)
        @test sc.winner === cw
        # Monotonicity: raising winner alt_1 on a ballot where it was lower cannot hurt it
        ballots_boost = copy(ballots)
        ballots_boost[5] = [1, 4, 2, 3]
        @test schulze_ranking(ballots_boost, 4).winner === :alt_1
        # Transitivity of Schulze beatpath relation p[i,j] > p[j,i]
        p = sc.strongest_paths
        for i in 1:4, j in 1:4, k in 1:4
            if p[i, j] > p[j, i] && p[j, k] > p[k, j]
                @test p[i, k] > p[k, i]
            end
        end
    end

    # 6. Levhari-Mirman Exact Cooperative Dominance (Weighted AM-GM Identity)
    @testset "Levhari-Mirman cooperative welfare strictly dominates MPNE for N >= 2" begin
        for N in (2, 3, 5, 10), α in (0.4, 0.6, 0.75), β in (0.8, 0.92)
            eq = solve_fish_war(GreatFishWarModel(N, α, β))
            @test eq.nash_steady_state < eq.coop_steady_state
            @test 0.0 < eq.welfare_dissipation < 1.0
            @test all(g -> g > 0.0, eq.welfare_gap)
        end
    end
end
