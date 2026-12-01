@testset "Stackelberg and conservation enforcement games" begin
    # 1. Conitzer & Sandholm (2006) classic game where mixed SSE beats pure Stackelberg & NE
    # U_L = [2 4; 1 3], U_F = [1 0; 0 1]
    # Pure leader action 1 => follower plays 1 => u_L = 2
    # Pure leader action 2 => follower plays 2 => u_L = 3
    # Mixed leader x = [0.5, 0.5] makes follower indifferent (0.5 vs 0.5); under SSE
    # follower breaks tie in favour of leader (action 2) => u_L = 0.5*4 + 0.5*3 = 3.5!
    sg = StackelbergGame([2.0 4.0; 1.0 3.0], [1.0 0.0; 0.0 1.0];
                         leader_actions=[:l1, :l2], follower_actions=[:f1, :f2])
    sse_pure = solve_stackelberg_pure(sg)
    @test sse_pure.is_pure
    @test sse_pure.leader_payoff ≈ 3.0
    @test sse_pure.follower_action == 2
    @test sse_pure.leader_action == 2
    @test sse_pure.leader_action_name === :l2
    @test occursin("leader=:l2", sprint(show, sse_pure))

    sse = solve_stackelberg(sg; optimizer=HiGHS.Optimizer)
    @test !sse.is_pure
    @test isapprox(sse.leader_strategy, [0.5, 0.5]; atol=1e-9)
    @test sse.follower_action == 2
    @test sse.leader_action === nothing
    @test sse.leader_action_name === nothing
    @test occursin("leader=mixed", sprint(show, sse))
    @test sse.leader_payoff ≈ 3.5
    @test sse.leader_payoff > sse_pure.leader_payoff

    # Game whose exact LP Stackelberg equilibrium is pure populates leader_action & name
    sg_pure_opt = StackelbergGame([10.0 1.0; 2.0 3.0], [5.0 0.0; 0.0 5.0];
                                  leader_actions=[:conserve, :exploit],
                                  follower_actions=[:cooperate, :defect])
    sse_lp_pure = solve_stackelberg(sg_pure_opt; optimizer=HiGHS.Optimizer)
    @test sse_lp_pure.is_pure
    @test sse_lp_pure.leader_action == 1
    @test sse_lp_pure.leader_action_name === :conserve
    @test sse_lp_pure.follower_action_name === :cooperate
    @test occursin("leader=:conserve", sprint(show, sse_lp_pure))

    # 7-argument backward-compatible outer constructor
    legacy_pure = StackelbergSolution([0.0, 1.0], 2, :f2, 3.0, 1.0, true, [2.0, 3.0])
    @test legacy_pure.leader_action == 2
    @test legacy_pure.leader_action_name === nothing
    @test occursin("leader=#2", sprint(show, legacy_pure))
    legacy_mixed = StackelbergSolution([0.5, 0.5], 2, :f2, 3.5, 0.5, false, [2.0, 3.5])
    @test legacy_mixed.leader_action === nothing
    @test legacy_mixed.leader_action_name === nothing

    # Check solver-agnostic subproblem builder
    jm = stackelberg_subproblem(sg, 2)
    @test jm isa JuMP.Model

    # 2. ConservationEnforcementGame (single unit M = 1.0)
    ceg = ConservationEnforcementGame(;
                                      site_names=[:core_forest, :river_basin, :savanna,
                                                  :buffer_zone],
                                      ecological_value=[10.0, 8.0, 6.0, 4.0],
                                      poacher_reward=[8.0, 7.0, 5.0, 4.0],
                                      poacher_penalty=[5.0, 4.0, 4.0, 3.0],
                                      ranger_interdiction_bonus=[2.0, 1.5, 1.0, 0.5],
                                      detection_prob=[0.85, 0.90, 0.80, 0.95],
                                      patrol_budget=1.0)
    sg_enf = to_stackelberg_game(ceg)
    sol_sg = solve_stackelberg(sg_enf; optimizer=HiGHS.Optimizer)
    sol_enf = solve_enforcement_game(ceg; optimizer=HiGHS.Optimizer)
    @test isapprox(sol_enf.leader_payoff, sol_sg.leader_payoff; atol=1e-8)
    @test isapprox(sol_enf.poacher_payoff, sol_sg.follower_payoff; atol=1e-8)
    @test sum(sol_enf.coverage) <= ceg.patrol_budget + 1e-8
    @test all(c -> 0.0 <= c <= 1.0, sol_enf.coverage)

    # Compare against simultaneous Nash equilibrium (Stackelberg deterrence gain >= 0)
    nb = enforcement_nash_benchmark(ceg)
    @test sol_enf.leader_payoff >= nb.best_leader_payoff - 1e-8
    @test sol_enf.leader_payoff > nb.worst_leader_payoff

    # 3. Multi-unit patrol budget M = 2.0 across 5 sites
    ceg5 = ConservationEnforcementGame(;
                                       ecological_value=[12.0, 10.0, 8.0, 6.0, 5.0],
                                       poacher_reward=[9.0, 8.0, 7.0, 5.0, 4.0],
                                       poacher_penalty=[5.0, 5.0, 4.0, 4.0, 3.0],
                                       ranger_interdiction_bonus=[2.0, 2.0, 1.5, 1.0, 1.0],
                                       detection_prob=[0.80, 0.85, 0.90, 0.85, 0.95],
                                       patrol_budget=2.0)
    @test_throws ArgumentError to_stackelberg_game(ceg5)
    sol5 = solve_enforcement_game(ceg5; optimizer=HiGHS.Optimizer)
    @test sum(sol5.coverage) <= 2.0 + 1e-8
    # Extra patrol budget strictly improves ranger payoff
    ceg5_low = ConservationEnforcementGame(; ecological_value=ceg5.ecological_value,
                                           poacher_reward=ceg5.poacher_reward,
                                           poacher_penalty=ceg5.poacher_penalty,
                                           ranger_interdiction_bonus=ceg5.ranger_interdiction_bonus,
                                           detection_prob=ceg5.detection_prob,
                                           patrol_budget=1.0)
    sol5_low = solve_enforcement_game(ceg5_low; optimizer=HiGHS.Optimizer)
    @test sol5.leader_payoff > sol5_low.leader_payoff

    # Error handling & show
    @test_throws ArgumentError solve_stackelberg(sg)
    @test_throws ArgumentError solve_enforcement_game(ceg)
    @test occursin("StackelbergGame", sprint(show, sg))
    @test occursin("StackelbergSolution", sprint(show, sse))
    @test occursin("ConservationEnforcementGame", sprint(show, ceg))
    @test occursin("EnforcementSolution", sprint(show, sol_enf))
end
