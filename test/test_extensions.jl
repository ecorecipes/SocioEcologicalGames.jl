@testset "Weak-dependency extensions (DecisionAnalysis, ResilienceCore, AdaptiveManagement)" begin
    # --------------------------------------------------------------------------
    # 1. DecisionAnalysis extension: stackelberg_decision_problem & governance_decision_problem
    # --------------------------------------------------------------------------
    ceg_low = ConservationEnforcementGame(;
        site_names = [:core, :river, :savanna, :buffer],
        ecological_value = [10.0, 8.0, 6.0, 4.0],
        poacher_reward = [6.0, 5.5, 4.5, 3.5],
        poacher_penalty = [5.0, 4.0, 4.0, 3.0],
        detection_prob = [0.85, 0.9, 0.8, 0.95],
        patrol_budget = 1.0
    )
    ceg_high = ConservationEnforcementGame(;
        site_names = [:core, :river, :savanna, :buffer],
        ecological_value = [10.0, 8.0, 6.0, 4.0],
        poacher_reward = [12.0, 7.0, 5.0, 4.0],
        poacher_penalty = [5.0, 4.0, 4.0, 3.0],
        detection_prob = [0.85, 0.9, 0.8, 0.95],
        patrol_budget = 1.0
    )
    sol_low = solve_enforcement_game(ceg_low; optimizer = HiGHS.Optimizer)
    sol_high = solve_enforcement_game(ceg_high; optimizer = HiGHS.Optimizer)
    dp_st = stackelberg_decision_problem(
        [
            :sse_low => sol_low, :sse_high => sol_high,
            :uniform => [0.25, 0.25, 0.25, 0.25],
            :focus_core => :core,
        ],
        [:low_price => ceg_low, :high_price => ceg_high];
        baseline = :uniform
    )
    @test dp_st isa DecisionAnalysis.DecisionProblem
    res_meu = DecisionAnalysis.decide(dp_st, DecisionAnalysis.MaxExpectedUtility())
    res_mm = DecisionAnalysis.decide(dp_st, DecisionAnalysis.Maximin())
    res_mr = DecisionAnalysis.decide(dp_st, DecisionAnalysis.MinimaxRegret())
    @test DecisionAnalysis.first_choice(res_meu) in (
        :sse_low, :sse_high, :uniform,
        :focus_core,
    )
    @test DecisionAnalysis.first_choice(res_mm) isa Symbol
    @test DecisionAnalysis.first_choice(res_mr) isa Symbol
    @test DecisionAnalysis.evpi(dp_st) >= -1.0e-12

    # Also test StackelbergGame scenarios directly
    sg1 = to_stackelberg_game(ceg_low)
    sg2 = to_stackelberg_game(ceg_high)
    dp_sg = stackelberg_decision_problem(
        [
            :s1 => solve_stackelberg(
                sg1;
                optimizer = HiGHS.Optimizer
            ),
            :s2 => solve_stackelberg(
                sg2;
                optimizer = HiGHS.Optimizer
            ),
        ],
        [:sc1 => sg1, :sc2 => sg2]
    )
    @test dp_sg isa DecisionAnalysis.DecisionProblem

    # governance_decision_problem on OstromCPRModel starting trapped in defection basin
    cpr = OstromCPRModel(; initial_state = [22.0, 0.08])
    dp_gov = governance_decision_problem(
        cpr,
        [
            :bau => no_intervention,
            :moderate_sanctions => GovernanceAction(
                :mod,
                (;
                    ostracism_max = 1.5,
                )
            ),
            :strong_sanctions => GovernanceAction(
                :strong,
                (;
                    ostracism_max = 2.8,
                )
            ),
        ],
        [
            :low_growth => (; r = 0.45),
            :high_growth => (; r = 0.55),
        ];
        utility = :final_resource, tspan = (0.0, 200.0),
        dt = 0.1, baseline = :bau
    )
    @test dp_gov isa DecisionAnalysis.DecisionProblem
    @test DecisionAnalysis.first_choice(
        DecisionAnalysis.decide(
            dp_gov,
            DecisionAnalysis.MaxExpectedUtility()
        )
    ) ===
        :strong_sanctions
    # Custom callable utility
    dp_gov_fn = governance_decision_problem(
        cpr,
        [
            :bau => no_intervention,
            :strong => (; ostracism_max = 2.8),
        ],
        [:base => (;)];
        utility = s -> s.resource[end] *
            (1.0 + s.cooperators[end]),
        tspan = (0.0, 120.0), dt = 0.1
    )
    @test dp_gov_fn isa DecisionAnalysis.DecisionProblem

    # goodhart_blackwell_audit: Blackwell deficiency -> audit variance inflation -> Goodhart shift
    pa_game = MultitaskAgencyGame(;
        v_obs = 2.0, v_res = 1.4,
        c_11 = 1.0, c_12 = 0.6, c_22 = 1.0,
        g_11 = 1.0, g_12 = 0.0,
        h_1 = 0.0, h_2 = 1.0,
        sigma_obs = 0.5, sigma_audit = 0.35,
        risk_aversion = 1.0
    )
    ref_exp = DecisionAnalysis.Experiment(
        [0.95 0.05; 0.05 0.95];
        signals = [:pass, :fail], states = [:resilient, :degraded]
    )
    mild_garb = DecisionAnalysis.garble(
        ref_exp, [0.85 0.15; 0.15 0.85]; signals = [:pass, :fail]
    )
    heavy_garb = DecisionAnalysis.garble(
        ref_exp, [0.55 0.45; 0.45 0.55]; signals = [:pass, :fail]
    )

    aud_exact = goodhart_blackwell_audit(pa_game, ref_exp, ref_exp)
    @test aud_exact isa GoodhartAuditResult
    @test aud_exact.deficiency ≈ 0.0 atol = 1.0e-12
    @test aud_exact.is_garbling
    @test aud_exact.effective_sigma_audit ≈ pa_game.sigma_audit atol = 1.0e-12
    @test aud_exact.welfare_loss_from_proxy ≈ 0.0 atol = 1.0e-12
    @test aud_exact.resilience_effort_loss ≈ 0.0 atol = 1.0e-12
    @test !aud_exact.coerced_resilience_induced
    @test !isempty(sprint(show, aud_exact))

    aud_mild = goodhart_blackwell_audit(pa_game, mild_garb, ref_exp; deficiency_scale = 8.0)
    aud_heavy = goodhart_blackwell_audit(pa_game, heavy_garb, ref_exp; deficiency_scale = 8.0)
    @test 0.0 < aud_mild.deficiency < aud_heavy.deficiency
    @test aud_mild.is_garbling
    @test aud_heavy.is_garbling
    @test pa_game.sigma_audit < aud_mild.effective_sigma_audit < aud_heavy.effective_sigma_audit
    @test aud_heavy.proxy_solution.beta_audit < aud_mild.proxy_solution.beta_audit <
        aud_exact.reference_solution.beta_audit
    @test aud_heavy.proxy_solution.e_res < aud_mild.proxy_solution.e_res <
        aud_exact.reference_solution.e_res
    @test 0.0 < aud_mild.welfare_loss_from_proxy < aud_heavy.welfare_loss_from_proxy
    @test aud_mild.resilience_effort_loss > 0.0
    @test aud_heavy.resilience_effort_loss > aud_mild.resilience_effort_loss
    @test aud_heavy.beta_audit_shift < 0.0
    @test aud_heavy.proxy_solution.total_surplus >= aud_heavy.no_audit_solution.total_surplus - 1.0e-12

    # Strongly degraded proxy with high deficiency_scale triggers coerced resilience
    aud_severe = goodhart_blackwell_audit(
        pa_game, heavy_garb, ref_exp; deficiency_scale = 500.0
    )
    @test aud_severe.coerced_resilience_induced
    @test_throws ArgumentError goodhart_blackwell_audit(
        pa_game, mild_garb, ref_exp; deficiency_scale = -1.0
    )

    # --------------------------------------------------------------------------
    # 2. ResilienceCore extension: linearise(::OstromCPRModel) + derivation ledgers
    # --------------------------------------------------------------------------
    cpr_int = OstromCPRModel(;
        ostracism_max = 0.6, ostracism_steepness = 8.0,
        ostracism_threshold = 0.2
    )
    J_int = ResilienceCore.linearise(cpr_int)
    @test J_int isa ResilienceCore.ContinuousJacobian
    @test ResilienceCore.isstable(J_int)
    @test ResilienceCore.resilience(J_int) > 0.0
    @test isfinite(ResilienceCore.reactivity(J_int))
    max_amp, t_amp = ResilienceCore.max_amplification(J_int)
    @test max_amp >= 1.0 - 1.0e-12
    @test t_amp >= 0.0
    @test isfinite(ResilienceCore.median_reactivity(J_int))
    @test isfinite(ResilienceCore.median_resilience(J_int))
    @test isfinite(ResilienceCore.stochastic_invariability(J_int))
    @test isfinite(ResilienceCore.press_sensitivity(J_int))
    @test size(ResilienceCore.sensitivity_matrix(J_int)) == (2, 2)
    @test length(ResilienceCore.applicable_metrics(J_int)) >= 11

    # Default model linearises automatically at stable full-cooperation equilibrium
    cpr_def = OstromCPRModel()
    J_coop = ResilienceCore.linearise(cpr_def)
    @test ResilienceCore.isstable(J_coop)
    # Non-equilibrium throws ArgumentError when check = true
    @test_throws ArgumentError ResilienceCore.linearise(cpr_def, [35.0, 0.5]; check = true)
    @test ResilienceCore.linearise(cpr_def, [35.0, 0.5]; check = false) isa
        ResilienceCore.ContinuousJacobian

    # Provenance derivation_events & derivation_ledger
    led_cpr = ResilienceCore.derivation_ledger(cpr_def)
    @test led_cpr isa ResilienceCore.ModelLedger
    @test length(ResilienceCore.derivation_events(cpr_def)) == 1
    fw_eq = solve_fish_war(GreatFishWarModel(2, 0.6, 0.9))
    @test ResilienceCore.derivation_ledger(fw_eq) isa ResilienceCore.ModelLedger
    sse_sol = solve_stackelberg(sg1; optimizer = HiGHS.Optimizer)
    @test ResilienceCore.derivation_ledger(sse_sol) isa ResilienceCore.ModelLedger
    cr = solve_core_allocation(
        CooperativeGame(3, [0, 0, 0, 12, 15, 20, 45]);
        optimizer = HiGHS.Optimizer
    )
    @test ResilienceCore.derivation_ledger(cr) isa ResilienceCore.ModelLedger

    # --------------------------------------------------------------------------
    # 3. AdaptiveManagement extension: fishery_game_to_mdp
    # --------------------------------------------------------------------------
    fw2 = GreatFishWarModel(2, 0.6, 0.9)
    eq2 = solve_fish_war(fw2)
    bgrid = collect(0.05:0.05:1.0)
    hgrid_coop = collect(0.1:0.02:0.8)
    mdp_coop = fishery_game_to_mdp(
        fw2; biomass_grid = bgrid, harvest_fractions = hgrid_coop,
        mode = :cooperative
    )
    @test mdp_coop isa AdaptiveManagement.EcologicalMDP
    pol_coop = AdaptiveManagement.value_iteration(mdp_coop; tol = 1.0e-9)
    # Analytical cooperative aggregate harvest fraction = 1 - alpha*beta = 1 - 0.54 = 0.46
    mid_idx = findfirst(x -> isapprox(x, 0.5; atol = 1.0e-9), bgrid)
    opt_h_coop = hgrid_coop[pol_coop.policy[mid_idx]]
    @test abs(opt_h_coop - (1.0 - eq2.coop_escapement_rate)) <= 0.04
    # MDP value matches analytical cooperative value closely
    v_ana_coop = fish_war_value(eq2, 0.5; regime = :cooperative)[1]
    @test abs(pol_coop.values[mid_idx] - v_ana_coop) < 0.25

    # Best-response MDP against MPNE rival rate recovers per-country MPNE rate (0.315)
    hgrid_br = collect(0.1:0.02:0.55)
    mdp_br = fishery_game_to_mdp(
        fw2; biomass_grid = bgrid, harvest_fractions = hgrid_br,
        mode = :best_response
    )
    pol_br = AdaptiveManagement.policy_iteration(mdp_br)
    opt_h_br = hgrid_br[pol_br.policy[mid_idx]]
    @test abs(opt_h_br - eq2.nash_harvest_rates[1]) <= 0.04
    @test pol_coop.values[mid_idx] > pol_br.values[mid_idx]

    # Stochastic recruitment MDP (process_noise > 0)
    mdp_stoch = fishery_game_to_mdp(
        fw2; biomass_grid = bgrid, harvest_fractions = hgrid_coop,
        mode = :cooperative, process_noise = 0.1
    )
    @test mdp_stoch isa AdaptiveManagement.EcologicalMDP

    # DiscreteMarkovGame -> EcologicalMDP (:best_response & :cooperative)
    dmg = discretize_fish_war_game(
        fw2; biomass_grid = collect(0.1:0.1:0.8),
        harvest_fractions = [0.15, 0.25, 0.35]
    )
    msol = solve_markov_game(
        dmg; tol = 1.0e-7, max_iter = 600,
        equilibrium_selector = :symmetric
    )
    @test msol.converged
    mdp_dmg_br = fishery_game_to_mdp(
        dmg; mode = :best_response, player = 1,
        opponent_policy = msol
    )
    pol_dmg_br = AdaptiveManagement.value_iteration(mdp_dmg_br; tol = 1.0e-9)
    # Best-response value against equilibrium opponent policy MUST equal Markov game equilibrium value!
    @test isapprox(pol_dmg_br.values, msol.values_1; atol = 1.0e-5)

    mdp_dmg_co = fishery_game_to_mdp(dmg; mode = :cooperative)
    pol_dmg_co = AdaptiveManagement.value_iteration(mdp_dmg_co; tol = 1.0e-9)
    # Cooperative planner total value dominates sum of non-cooperative values in every state
    @test all(
        s -> pol_dmg_co.values[s] >= msol.values_1[s] + msol.values_2[s] - 1.0e-6,
        eachindex(msol.values_1)
    )
end
