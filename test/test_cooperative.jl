@testset "Cooperative games and conservation cost-sharing" begin
    # 1. Classic Maschler-Peleg-Shapley 3-player game: [0,0,0, 60,48,30, 72]
    mps = CooperativeGame(
        3, [0, 0, 0, 60, 48, 30, 72];
        player_names = [:upstream, :midstream, :estuary]
    )
    @test coalition_value(mps, [:upstream, :midstream]) == 60.0
    @test coalition_value(mps, [1, 3]) == 48.0
    @test coalition_value(mps, Int[]) == 0.0
    @test characteristic_vector(mps; ordering = :cardinality) == [0, 0, 0, 60, 48, 30, 72]
    @test length(coalition_ordering(3)) == 7

    sh_mps = shapley_value(mps)
    @test isapprox(sh_mps, [32.0, 23.0, 17.0]; atol = 1.0e-12)
    @test isapprox(banzhaf_index(mps), [37.5, 28.5, 22.5]; atol = 1.0e-12)
    @test sum(banzhaf_index(mps; normalized = true)) ≈ 1.0
    @test sum(banzhaf_index(mps; normalized = true, scale_to_grand = true)) ≈ 72.0
    @test is_superadditive(mps)
    @test !is_convex_game(mps)
    @test !in_core(mps, sh_mps)
    cm_sh = core_membership(mps, sh_mps)
    @test !cm_sh.in_core
    @test [1, 2] in cm_sh.blocking_coalitions

    cr_mps = solve_core_allocation(mps; optimizer = HiGHS.Optimizer)
    @test cr_mps.nonempty
    @test cr_mps.least_core_epsilon ≈ -2.0
    @test in_core(mps, cr_mps.allocation)

    nuc_mps = nucleolus(mps; optimizer = HiGHS.Optimizer)
    @test isapprox(nuc_mps, [40.0, 22.0, 10.0]; atol = 1.0e-7)
    @test in_core(mps, nuc_mps)

    # 2. Convex watershed cost-savings game via cost_savings_game + callable constructor
    costs = CooperativeGame(
        3, [40, 50, 60, 78, 85, 90, 105];
        player_names = [:headwaters, :valley, :delta]
    )
    ws = cost_savings_game(costs)
    @test characteristic_vector(ws) == [0, 0, 0, 12, 15, 20, 45]
    @test is_superadditive(ws)
    @test is_convex_game(ws)
    sh_ws = shapley_value(ws)
    @test in_core(ws, sh_ws)
    @test sum(sh_ws) ≈ 45.0

    # Callable & Dict constructors match vector constructor identically
    ws_fn = CooperativeGame(3, S -> coalition_value(ws, S); player_names = ws.player_names)
    ws_dict = CooperativeGame(
        3,
        Dict(
            [1, 2] => 12, [1, 3] => 15, [2, 3] => 20,
            [1, 2, 3] => 45
        ); player_names = ws.player_names
    )
    @test shapley_value(ws_fn) ≈ sh_ws
    @test shapley_value(ws_dict) ≈ sh_ws

    # 3. Empty-core 3-player majority game: least-core epsilon = 1/3, require_core throws
    maj = CooperativeGame(3, [0, 0, 0, 1, 1, 1, 1])
    cr_maj = solve_core_allocation(maj; optimizer = HiGHS.Optimizer)
    @test !cr_maj.nonempty
    @test isapprox(cr_maj.least_core_epsilon, 1.0 / 3.0; atol = 1.0e-8)
    @test_throws InfeasibleCoreError solve_core_allocation(
        maj; optimizer = HiGHS.Optimizer,
        require_core = true
    )
    @test isapprox(
        nucleolus(maj; optimizer = HiGHS.Optimizer), [1 / 3, 1 / 3, 1 / 3];
        atol = 1.0e-7
    )

    # Empty imputation set throws InfeasibleCoreError
    bad_imp = CooperativeGame(2, [5.0, 5.0, 6.0])
    @test_throws InfeasibleCoreError nucleolus(
        bad_imp; optimizer = HiGHS.Optimizer,
        imputation_set = true
    )
    # Prenucleolus still succeeds on empty imputation set
    @test isapprox(
        nucleolus(bad_imp; optimizer = HiGHS.Optimizer, imputation_set = false),
        [3.0, 3.0]; atol = 1.0e-8
    )

    # 4. Nash Bargaining Solution: surplus, convex hull, discrete, concave frontier
    nb1 = nash_bargaining([10.0, 20.0], 50.0; weights = [0.25, 0.75])
    @test isapprox(nb1.payoffs, [15.0, 35.0]; atol = 1.0e-12)

    # Convex hull of simplex vertices [(0,0), (10,0), (0,6)] with d=(0,0) => (5, 3)
    verts = [0.0 0.0; 10.0 0.0; 0.0 6.0]
    nb2 = nash_bargaining([0.0, 0.0], verts; convex_hull = true)
    @test isapprox(nb2.payoffs, [5.0, 3.0]; atol = 1.0e-6)
    nb2_disc = nash_bargaining([0.0, 0.0], [2.0 3.0; 4.0 2.0; 3.0 3.0]; convex_hull = false)
    @test nb2_disc.payoffs == [3.0, 3.0]

    # Concave frontier x2 = sqrt(1 - x1^2) with d = (0, 0) => symmetric optimum (1/sqrt(2), 1/sqrt(2))
    nb3 = nash_bargaining([0.0, 0.0], x1 -> sqrt(max(0.0, 1.0 - x1^2)); bounds = (0.0, 1.0))
    @test isapprox(nb3.payoffs, [1 / sqrt(2), 1 / sqrt(2)]; atol = 1.0e-7)

    # Display checks
    @test occursin("CooperativeGame", sprint(show, mps))
    @test occursin("CoreResult", sprint(show, cr_mps))
end
