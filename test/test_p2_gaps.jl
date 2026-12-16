@testset "Priority 2 feature gaps: simulator adapters, N-player PoA/guardrails, Pigouvian transfers" begin
    # --------------------------------------------------------------------------
    # 1. normal_form_from_simulator & BimatrixGame(NormalFormGame)
    # --------------------------------------------------------------------------
    @testset "normal_form_from_simulator" begin
        # 2-player coupled transboundary conservation simulator (habitat vs focal)
        # Models shared-pool spillover where unilateral focal gives private boost (+0.11)
        # while collapsing neighbor's native species.
        sim2 = (a1, a2) -> begin
            if a1 == :habitat && a2 == :habitat
                return (0.3036, 0.3036)
            elseif a1 == :focal && a2 == :habitat
                return (0.4120, 0.0500)
            elseif a1 == :habitat && a2 == :focal
                return (0.0500, 0.4120)
            else
                return (0.1764, 0.1764)
            end
        end
        nfg2 = normal_form_from_simulator(
            sim2, [[:habitat, :focal], [:habitat, :focal]];
            players = [:patch_A, :patch_B]
        )
        @test nfg2 isa NormalFormGame
        @test nfg2.players == [:patch_A, :patch_B]
        @test nfg2.actions == [[:habitat, :focal], [:habitat, :focal]]
        @test nfg2.payoffs[1][1, 1] ≈ 0.3036
        @test nfg2.payoffs[1][2, 1] ≈ 0.4120
        @test nfg2.payoffs[2][1, 2] ≈ 0.4120
        @test nfg2.payoffs[1][2, 2] ≈ 0.1764

        bg2 = BimatrixGame(nfg2)
        @test bg2 isa BimatrixGame
        @test bg2.A == nfg2.payoffs[1]
        @test bg2.B == nfg2.payoffs[2]
        @test bg2.row_actions == [:habitat, :focal]
        @test bg2.players == (:patch_A, :patch_B)

        # 3-player watershed commons simulator with raw state output + payoff_fn
        sim3_state = (e1, e2, e3) -> begin
            total_effort = e1 + e2 + e3
            stock = max(0.0, 12.0 - 2.0 * total_effort)
            return (stock = stock, efforts = (e1, e2, e3))
        end
        payoff3 = st -> ntuple(p -> st.efforts[p] * st.stock - 0.5 * st.efforts[p]^2, 3)
        nfg3 = normal_form_from_simulator(
            sim3_state, ([1.0, 2.0], [1.0, 2.0], [1.0, 2.0]);
            players = [:upstream, :midstream, :downstream],
            action_labels = [[:low, :high], [:low, :high], [:low, :high]],
            payoff_fn = payoff3
        )
        @test length(nfg3.payoffs) == 3
        @test size(nfg3.payoffs[1]) == (2, 2, 2)
        @test nfg3.actions[1] == [:low, :high]
        # At (1, 1, 1): stock = 6.0, payoff_p = 1*6 - 0.5 = 5.5
        @test nfg3.payoffs[1][1, 1, 1] ≈ 5.5
        # At (2, 2, 2): stock = 0.0, payoff_p = 0 - 2.0 = -2.0
        @test nfg3.payoffs[3][2, 2, 2] ≈ -2.0

        # Error checks
        @test_throws ArgumentError normal_form_from_simulator(sim2, Any[])
        @test_throws ArgumentError normal_form_from_simulator(sim2, [Symbol[], [:a]])
        @test_throws ArgumentError normal_form_from_simulator(
            (a, b) -> (1.0,), [[:a], [:b]]
        )
        @test_throws ArgumentError normal_form_from_simulator(
            (a, b) -> (NaN, 1.0), [[:a], [:b]]
        )
        @test_throws ArgumentError BimatrixGame(nfg3)
    end

    # --------------------------------------------------------------------------
    # 2. cooperative_game_from_simulator
    # --------------------------------------------------------------------------
    @testset "cooperative_game_from_simulator" begin
        # Direct coalition simulator (3-patch metapopulation restoration synergy)
        coal_sim = S -> (biomass = length(S)^2 * 1.5, cost = 0.5 * length(S))
        cg_direct = cooperative_game_from_simulator(
            coal_sim, 3;
            player_names = [:north, :central, :south],
            value_fn = st -> st.biomass - st.cost
        )
        @test cg_direct isa CooperativeGame
        @test coalition_value(cg_direct, [:north]) ≈ 1.0
        @test coalition_value(cg_direct, [:north, :central]) ≈ 5.0
        @test coalition_value(cg_direct, [:north, :central, :south]) ≈ 12.0
        @test is_superadditive(cg_direct)
        @test is_convex_game(cg_direct)
        phi = shapley_value(cg_direct)
        @test isapprox(phi, [4.0, 4.0, 4.0]; atol = 1.0e-12)
        @test in_core(cg_direct, phi)

        # Direct scalar coalition simulator (no value_fn)
        cg_scalar = cooperative_game_from_simulator(S -> Float64(length(S)^2), 2)
        @test coalition_value(cg_scalar, [1]) ≈ 1.0
        @test coalition_value(cg_scalar, [1, 2]) ≈ 4.0

        # Coupled action simulator -> TU CooperativeGame via :nash_min threat
        sim2 = (a1, a2) -> begin
            if a1 == :habitat && a2 == :habitat
                return (0.3036, 0.3036)
            elseif a1 == :focal && a2 == :habitat
                return (0.4120, 0.0500)
            elseif a1 == :habitat && a2 == :focal
                return (0.0500, 0.4120)
            else
                return (0.1764, 0.1764)
            end
        end
        cg_nash = cooperative_game_from_simulator(
            sim2, [[:habitat, :focal], [:habitat, :focal]];
            players = [:patch_A, :patch_B], threat = :nash_min
        )
        @test coalition_value(cg_nash, [:patch_A]) ≈ 0.1764
        @test coalition_value(cg_nash, [:patch_B]) ≈ 0.1764
        @test coalition_value(cg_nash, [:patch_A, :patch_B]) ≈ 0.6072
        @test is_convex_game(cg_nash)
        @test isapprox(shapley_value(cg_nash), [0.3036, 0.3036]; atol = 1.0e-12)
        @test in_core(cg_nash, [0.3036, 0.3036])

        # From BimatrixGame and NormalFormGame with :minimax, :nash_max, :maximin_individual
        pd = BimatrixGame([3.0 0.0; 5.0 1.0]; actions = [:C, :D])
        cg_mm = cooperative_game_from_simulator(pd; threat = :minimax)
        @test coalition_value(cg_mm, [1]) ≈ 1.0
        @test coalition_value(cg_mm, [2]) ≈ 1.0
        @test coalition_value(cg_mm, [1, 2]) ≈ 6.0
        cg_nmax = cooperative_game_from_simulator(pd; threat = :nash_max)
        @test coalition_value(cg_nmax, [1]) ≈ 1.0
        cg_ind = cooperative_game_from_simulator(pd; threat = :maximin_individual)
        @test coalition_value(cg_ind, [1]) ≈ 1.0

        # 3-player game -> CooperativeGame under :minimax
        U1 = zeros(2, 2, 2)
        U2 = zeros(2, 2, 2)
        U3 = zeros(2, 2, 2)
        for a1 in 1:2, a2 in 1:2, a3 in 1:2
            nc = (a1 == 1) + (a2 == 1) + (a3 == 1)
            U1[a1, a2, a3] = 1.0 + 1.5 * nc - (a1 == 1 ? 2.0 : 0.0)
            U2[a1, a2, a3] = 1.0 + 1.5 * nc - (a2 == 1 ? 2.0 : 0.0)
            U3[a1, a2, a3] = 1.0 + 1.5 * nc - (a3 == 1 ? 2.0 : 0.0)
        end
        nfg3 = NormalFormGame([U1, U2, U3]; players = [:p1, :p2, :p3])
        cg3 = cooperative_game_from_simulator(nfg3; threat = :minimax)
        # Grand coalition all cooperate: 3 * (1 + 4.5 - 2) = 10.5
        @test coalition_value(cg3, [1, 2, 3]) ≈ 10.5
        # Any pair {1,2} against defector 3: best is both cooperate -> 2*(1+3-2)=4.0 vs both defect -> 2*1=2.0
        @test coalition_value(cg3, [1, 2]) ≈ 4.0
        # Any singleton against 2 defectors: defect gives 1.0 > cooperate 0.5
        @test coalition_value(cg3, [1]) ≈ 1.0
        @test is_superadditive(cg3)
        @test is_convex_game(cg3)

        @test_throws ArgumentError cooperative_game_from_simulator(S -> 1.0, 0)
        @test_throws ArgumentError cooperative_game_from_simulator(pd; threat = :unknown)
    end

    # --------------------------------------------------------------------------
    # 3. N-player price_of_anarchy / price_of_stability + guardrail_pred audit
    # --------------------------------------------------------------------------
    @testset "N >= 3 price_of_anarchy, price_of_stability, and guardrail_pred" begin
        # 3-player public-good tragedy (positive baseline = 1.0 so finite PoA)
        U1 = zeros(2, 2, 2)
        U2 = zeros(2, 2, 2)
        U3 = zeros(2, 2, 2)
        for a1 in 1:2, a2 in 1:2, a3 in 1:2
            nc = (a1 == 1) + (a2 == 1) + (a3 == 1)
            U1[a1, a2, a3] = 1.0 + 1.5 * nc - (a1 == 1 ? 2.0 : 0.0)
            U2[a1, a2, a3] = 1.0 + 1.5 * nc - (a2 == 1 ? 2.0 : 0.0)
            U3[a1, a2, a3] = 1.0 + 1.5 * nc - (a3 == 1 ? 2.0 : 0.0)
        end
        nfg3 = NormalFormGame(
            [U1, U2, U3];
            actions = [[:conserve, :exploit], [:conserve, :exploit], [:conserve, :exploit]],
            players = [:north, :central, :south]
        )
        # Unique pure NE is (:exploit, :exploit, :exploit) with W_NE = 3.0; W* = 10.5
        @test price_of_anarchy(nfg3) ≈ 10.5 / 3.0
        @test price_of_stability(nfg3) ≈ 10.5 / 3.0

        # Guardrail: at least 2 jurisdictions must conserve for ecological persistence
        guard3 = prof -> count(==(:conserve), prof) >= 2
        audit3 = price_of_anarchy(nfg3; guardrail_pred = guard3)
        @test audit3 isa AnarchyAuditResult
        @test audit3.poa ≈ 3.5
        @test audit3.pos ≈ 3.5
        @test audit3.optimal_profile == [:conserve, :conserve, :conserve]
        @test audit3.optimal_satisfies_guardrail
        @test audit3.any_ne_violates_guardrail
        @test audit3.all_ne_violate_guardrail
        @test audit3.equilibria_satisfy_guardrail == [false]
        @test audit3.equilibria_guardrail_prob == [0.0]
        @test audit3.guardrail_optimal_welfare ≈ 10.5
        @test audit3.guardrail_optimal_profile == [:conserve, :conserve, :conserve]

        # 3-player Stag-Hunt coordination game: 2 pure NEs with 1 == PoS < PoA
        S1 = zeros(2, 2, 2)
        S2 = zeros(2, 2, 2)
        S3 = zeros(2, 2, 2)
        for a1 in 1:2, a2 in 1:2, a3 in 1:2
            if a1 == 1 && a2 == 1 && a3 == 1
                S1[a1, a2, a3] = S2[a1, a2, a3] = S3[a1, a2, a3] = 4.0
            elseif a1 == 2 && a2 == 2 && a3 == 2
                S1[a1, a2, a3] = S2[a1, a2, a3] = S3[a1, a2, a3] = 2.0
            else
                S1[a1, a2, a3] = a1 == 2 ? 1.5 : 0.0
                S2[a1, a2, a3] = a2 == 2 ? 1.5 : 0.0
                S3[a1, a2, a3] = a3 == 2 ? 1.5 : 0.0
            end
        end
        stag3 = NormalFormGame(
            [S1, S2, S3];
            actions = [[:stag, :hare], [:stag, :hare], [:stag, :hare]]
        )
        @test price_of_stability(stag3) ≈ 1.0
        @test price_of_anarchy(stag3) ≈ 2.0
        audit_stag = price_of_stability(stag3; guardrail_pred = p -> all(==(:stag), p))
        @test audit_stag.pos ≈ 1.0
        @test audit_stag.poa ≈ 2.0
        @test audit_stag.any_ne_violates_guardrail
        @test !audit_stag.all_ne_violate_guardrail

        # 3-player cost-minimisation game (cost_game = true)
        # Action 1 = clean (cost 1 each), Action 2 = pollute (cost 3 each at NE vs 1 at opt)
        C1 = fill(5.0, 2, 2, 2)
        C2 = fill(5.0, 2, 2, 2)
        C3 = fill(5.0, 2, 2, 2)
        C1[1, 1, 1] = C2[1, 1, 1] = C3[1, 1, 1] = 1.0
        C1[2, 2, 2] = C2[2, 2, 2] = C3[2, 2, 2] = 2.0
        # Supply NE manually for cost game where NE has cost 6 vs opt cost 3
        cost_nfg = NormalFormGame([C1, C2, C3])
        eq_cost = [NashEquilibrium([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], [2.0, 2.0, 2.0])]
        @test price_of_anarchy(cost_nfg; equilibria = eq_cost, cost_game = true) ≈ 2.0
        @test price_of_stability(cost_nfg; equilibria = eq_cost, cost_game = true) ≈ 2.0

        # 4-player game PoA
        P4 = [zeros(2, 2, 2, 2) for _ in 1:4]
        for idx in CartesianIndices((2, 2, 2, 2))
            nc = count(p -> idx[p] == 1, 1:4)
            for p in 1:4
                P4[p][idx] = 1.0 + 1.0 * nc - (idx[p] == 1 ? 1.5 : 0.0)
            end
        end
        nfg4 = NormalFormGame(P4)
        # All cooperate: 4*(1 + 4 - 1.5) = 14.0; All defect NE: 4*1.0 = 4.0
        @test price_of_anarchy(nfg4) ≈ 14.0 / 4.0

        # Mixed equilibrium guardrail audit on Battle of the Sexes
        bos = BimatrixGame(
            [3.0 0.0; 0.0 2.0], [2.0 0.0; 0.0 3.0];
            row_actions = [:opera, :football], col_actions = [:opera, :football]
        )
        audit_bos = price_of_anarchy(bos; guardrail_pred = p -> p[1] == p[2])
        @test audit_bos.optimal_satisfies_guardrail
        @test audit_bos.any_ne_violates_guardrail
        @test !audit_bos.all_ne_violate_guardrail
        # Mixed NE (0.6, 0.4) x (0.4, 0.6) coordinates with prob 0.6*0.4 + 0.4*0.6 = 0.48
        mixed_idx = findfirst(e -> !e.is_pure, audit_bos.equilibria)
        @test audit_bos.equilibria_guardrail_prob[mixed_idx] ≈ 0.48 atol = 1.0e-10
        @test !audit_bos.equilibria_satisfy_guardrail[mixed_idx]
    end

    # --------------------------------------------------------------------------
    # 4. minimum_pigouvian_transfer
    # --------------------------------------------------------------------------
    @testset "minimum_pigouvian_transfer" begin
        # Paper-24-inspired transboundary conservation game
        # Unilateral deviation from (:habitat, :habitat) to :focal yields 0.4120 - 0.3036 = 0.1084
        A = [0.3036 0.0500; 0.4120 0.1764]
        B = [0.3036 0.4120; 0.0500 0.1764]
        bg = BimatrixGame(
            A, B; row_actions = [:habitat, :focal], col_actions = [:habitat, :focal],
            players = (:patch_A, :patch_B)
        )

        # Default target = social optimum (:habitat, :habitat), subsidy mechanism
        res_sub = minimum_pigouvian_transfer(bg; mechanism = :subsidy)
        @test res_sub isa PigouvianTransferResult
        @test res_sub.target_profile == [:habitat, :habitat]
        @test isapprox(res_sub.per_player_transfer, [0.1084, 0.1084]; atol = 1.0e-12)
        @test res_sub.max_transfer ≈ 0.1084 atol = 1.0e-12
        @test res_sub.total_transfer ≈ 0.2168 atol = 1.0e-12
        @test res_sub.best_deviations == [:focal, :focal]
        @test !res_sub.is_already_ne
        @test res_sub.individually_rational_unassisted
        @test res_sub.individually_rational
        @test res_sub.budget_balanced_ir_feasible
        @test abs(sum(res_sub.budget_balanced_transfers)) < 1.0e-12
        @test res_sub.cooperative_surplus ≈ 0.6072 - 0.3528 atol = 1.0e-12
        @test res_sub.surplus_exceeds_transfer
        @test !res_sub.is_ex_post_budget_balanced
        @test is_nash_equilibrium(res_sub.implemented_game, [[1.0, 0.0], [1.0, 0.0]])

        # Defection tax mechanism: ex-post budget-balanced on-path!
        res_tax = minimum_pigouvian_transfer(bg, (:habitat, :habitat); mechanism = :tax)
        @test res_tax.is_ex_post_budget_balanced
        @test isapprox(res_tax.per_player_transfer, [0.1084, 0.1084]; atol = 1.0e-12)
        @test is_nash_equilibrium(res_tax.implemented_game, [[1.0, 0.0], [1.0, 0.0]])
        # On-path payoffs are unchanged under defection tax
        @test expected_payoffs(res_tax.implemented_game, [[1.0, 0.0], [1.0, 0.0]]) ≈ [0.3036, 0.3036]

        # Already a Nash equilibrium -> zero transfer needed
        res_ne = minimum_pigouvian_transfer(bg, (:focal, :focal))
        @test res_ne.is_already_ne
        @test res_ne.per_player_transfer == [0.0, 0.0]
        @test res_ne.max_transfer == 0.0
        @test res_ne.is_ex_post_budget_balanced

        # Guardrail-constrained target selection (unconstrained opt violates guardrail!)
        A_g = [10.0 0.0; 12.0 3.0] # (2,1) has max welfare 12+2=14, (1,1) has welfare 16? Let's make (2,2) highest welfare but violating guardrail
        A_g = [4.0 0.0; 5.0 6.0]
        B_g = [4.0 5.0; 0.0 6.0]
        bg_g = BimatrixGame(A_g, B_g; row_actions = [:safe, :risky], col_actions = [:safe, :risky])
        res_g = minimum_pigouvian_transfer(bg_g; guardrail_pred = p -> all(==(:safe), p))
        @test res_g.target_profile == [:safe, :safe]
        @test isapprox(res_g.per_player_transfer, [1.0, 1.0]; atol = 1.0e-12)
        @test is_nash_equilibrium(res_g.implemented_game, [[1.0, 0.0], [1.0, 0.0]])

        # 3-player asymmetric game: distinct per-player transfers & budget-balanced IR transfers
        U1 = zeros(2, 2, 2)
        U2 = zeros(2, 2, 2)
        U3 = zeros(2, 2, 2)
        costs = (1.5, 2.0, 2.5)
        for a1 in 1:2, a2 in 1:2, a3 in 1:2
            nc = (a1 == 1) + (a2 == 1) + (a3 == 1)
            pub = 1.4 * nc
            U1[a1, a2, a3] = 1.0 + pub - (a1 == 1 ? costs[1] : 0.0)
            U2[a1, a2, a3] = 1.0 + pub - (a2 == 1 ? costs[2] : 0.0)
            U3[a1, a2, a3] = 1.0 + pub - (a3 == 1 ? costs[3] : 0.0)
        end
        nfg3_asym = NormalFormGame(
            [U1, U2, U3];
            actions = [[:coop, :defect], [:coop, :defect], [:coop, :defect]],
            players = [:p1, :p2, :p3]
        )
        res3 = minimum_pigouvian_transfer(nfg3_asym; mechanism = :tax)
        # Unilateral deviation gain for player p from (:coop, :coop, :coop) is costs[p] - 1.4
        @test isapprox(res3.per_player_transfer, [0.1, 0.6, 1.1]; atol = 1.0e-12)
        @test res3.max_transfer ≈ 1.1 atol = 1.0e-12
        @test res3.total_transfer ≈ 1.8 atol = 1.0e-12
        @test res3.budget_balanced_ir_feasible
        @test abs(sum(res3.budget_balanced_transfers)) < 1.0e-12
        @test all(
            p -> res3.target_payoffs[p] + res3.budget_balanced_transfers[p] >= res3.threat_payoffs[p] - 1.0e-12,
            1:3
        )
        @test is_nash_equilibrium(
            res3.implemented_game, [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
        )

        # Error checks
        @test_throws ArgumentError minimum_pigouvian_transfer(bg; mechanism = :invalid)
        @test_throws ArgumentError minimum_pigouvian_transfer(bg, (:unknown, :habitat))
        @test_throws ArgumentError minimum_pigouvian_transfer(bg; guardrail_pred = _ -> false)
    end
end
