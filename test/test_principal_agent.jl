@testset "Holmström-Milgrom Multitask Principal-Agent & Goodhart Proxy-Gaming" begin
    # 1. Analytical first-best & risk-neutral limit (r = 0 with full-rank M achieves exact first-best)
    g_rn = MultitaskAgencyGame(;
        v_obs = 2.0, v_res = 1.5,
        c_11 = 1.2, c_12 = 0.4, c_22 = 1.0,
        g_11 = 1.0, g_12 = 0.2,
        h_1 = 0.1, h_2 = 1.0,
        sigma_obs = 0.8, sigma_audit = 0.9,
        risk_aversion = 0.0
    )
    sol_rn = solve_multitask_agency(g_rn; allow_audit = true)
    @test sol_rn isa MultitaskAgencySolution
    @test sol_rn.allow_audit
    @test sol_rn.e_obs ≈ sol_rn.e_obs_fb atol = 1.0e-12
    @test sol_rn.e_res ≈ sol_rn.e_res_fb atol = 1.0e-12
    @test sol_rn.total_surplus ≈ sol_rn.first_best_surplus atol = 1.0e-12
    @test sol_rn.agency_welfare_loss ≈ 0.0 atol = 1.0e-12
    @test sol_rn.risk_premium == 0.0
    @test sol_rn.goodhart_diversion_index ≈ 1.0 atol = 1.0e-12
    @test sol_rn.resilience_shortfall ≈ 0.0 atol = 1.0e-12
    @test !sol_rn.coerced_resilience_induced

    # Verify M' * beta* == v when r = 0 and M is invertible
    M_rn = [g_rn.g_11 g_rn.g_12; g_rn.h_1 g_rn.h_2]
    @test M_rn' * [sol_rn.beta_obs, sol_rn.beta_audit] ≈ [g_rn.v_obs, g_rn.v_res] atol = 1.0e-12

    # 2. Classic Holmström-Milgrom (1991) single-signal closed form (allow_audit = false, g_11=1, g_12=0)
    # beta_obs* = (c_22 * v_obs - c_12 * v_res) / (c_22 + r * sigma_1^2 * det(C))
    # With v_obs = 2.0, v_res = 1.5, c_12 = 0.6: both first-best efforts are strictly positive!
    g_gh = MultitaskAgencyGame(;
        v_obs = 2.0, v_res = 1.5,
        c_11 = 1.0, c_12 = 0.6, c_22 = 1.0,
        g_11 = 1.0, g_12 = 0.0,
        h_1 = 0.0, h_2 = 1.0,
        sigma_obs = 0.5, sigma_audit = 0.4,
        risk_aversion = 1.0
    )
    sol_no_audit = solve_multitask_agency(g_gh; allow_audit = false)
    det_c = g_gh.c_11 * g_gh.c_22 - g_gh.c_12^2
    beta_obs_exact = (g_gh.c_22 * g_gh.v_obs - g_gh.c_12 * g_gh.v_res) /
        (g_gh.c_22 + g_gh.risk_aversion * g_gh.sigma_obs^2 * det_c)
    @test sol_no_audit.beta_obs ≈ beta_obs_exact atol = 1.0e-12
    @test sol_no_audit.beta_audit == 0.0
    @test sol_no_audit.e_obs > 0.0
    @test sol_no_audit.e_res < sol_no_audit.e_res_flat  # strict Goodhart diversion!
    @test sol_no_audit.coerced_resilience_induced
    @test isinf(sol_no_audit.goodhart_diversion_index)
    @test sol_no_audit.resilience_shortfall > sol_no_audit.e_res_fb
    @test sol_no_audit.agency_welfare_loss > 0.0

    # Adding resilience audit restores positive latent resilience effort and improves surplus!
    sol_audit = solve_multitask_agency(g_gh; allow_audit = true)
    @test sol_audit.beta_audit > 0.0
    @test sol_audit.e_res > sol_no_audit.e_res
    @test sol_audit.e_res > sol_audit.e_res_flat
    @test !sol_audit.coerced_resilience_induced
    @test sol_audit.total_surplus > sol_no_audit.total_surplus
    @test sol_audit.agency_welfare_loss < sol_no_audit.agency_welfare_loss
    @test sol_audit.resilience_shortfall < sol_no_audit.resilience_shortfall
    @test sol_audit.goodhart_diversion_index > 0.0 && isfinite(sol_audit.goodhart_diversion_index)

    # 3. Holmström-Milgrom low-powered / flat-wage theorem: when c_12 * v_res > c_22 * v_obs
    # and nonnegative_slopes = true, optimal no-audit contract is flat wage (beta_obs* == 0)!
    g_flat = MultitaskAgencyGame(;
        v_obs = 0.5, v_res = 2.0,
        c_11 = 1.0, c_12 = 0.7, c_22 = 1.0,
        g_11 = 1.0, g_12 = 0.0,
        h_1 = 0.0, h_2 = 1.0,
        sigma_obs = 0.5, sigma_audit = 0.5,
        risk_aversion = 1.0,
        intrinsic_obs = 0.2, intrinsic_res = 0.5
    )
    sol_flat_nn = solve_multitask_agency(g_flat; allow_audit = false, nonnegative_slopes = true)
    @test sol_flat_nn.beta_obs == 0.0
    @test sol_flat_nn.beta_audit == 0.0
    @test sol_flat_nn.e_res ≈ sol_flat_nn.e_res_flat atol = 1.0e-12
    @test !sol_flat_nn.coerced_resilience_induced

    # Unconstrained optimum has negative beta_obs* and strictly higher surplus than flat wage
    sol_flat_unc = solve_multitask_agency(g_flat; allow_audit = false, nonnegative_slopes = false)
    @test sol_flat_unc.beta_obs < 0.0
    @test sol_flat_unc.total_surplus > sol_flat_nn.total_surplus

    # 4. Global optimality check against local perturbations in (beta_obs, beta_audit)
    # including nonzero cross-loadings, nonzero noise covariance, and intrinsic motivation
    g_full = MultitaskAgencyGame(;
        v_obs = 2.4, v_res = 1.9,
        c_11 = 1.5, c_12 = 0.55, c_22 = 1.3,
        g_11 = 1.1, g_12 = 0.15,
        h_1 = -0.1, h_2 = 0.95,
        sigma_obs = 0.7, sigma_audit = 0.9, noise_cov = 0.2,
        risk_aversion = 1.4,
        intrinsic_obs = 0.15, intrinsic_res = 0.25,
        reservation_utility = 1.0
    )
    sol_full = solve_multitask_agency(g_full; allow_audit = true)
    @test multitask_surplus(g_full, sol_full.beta_obs, sol_full.beta_audit) ≈
        sol_full.total_surplus atol = 1.0e-12
    @test agent_best_response(g_full, sol_full.beta_obs, sol_full.beta_audit) ≈
        [sol_full.e_obs, sol_full.e_res] atol = 1.0e-12

    # First-order optimality (zero gradient) and strict concavity around (beta_obs*, beta_audit*)
    for (db1, db2) in (
            (1.0e-3, 0.0), (-1.0e-3, 0.0), (0.0, 1.0e-3), (0.0, -1.0e-3),
            (1.0e-2, -1.0e-2), (-1.0e-2, 1.0e-2),
        )
        @test multitask_surplus(g_full, sol_full.beta_obs + db1, sol_full.beta_audit + db2) <
            sol_full.total_surplus
    end

    # Participation constraint binds exactly at reservation_utility
    e_star = [sol_full.e_obs, sol_full.e_res]
    exp_y1 = g_full.g_11 * e_star[1] + g_full.g_12 * e_star[2]
    exp_y2 = g_full.h_1 * e_star[1] + g_full.h_2 * e_star[2]
    cost_star = 0.5 * (
        g_full.c_11 * e_star[1]^2 + 2.0 * g_full.c_12 * e_star[1] * e_star[2] +
            g_full.c_22 * e_star[2]^2
    )
    ce_agent = sol_full.alpha + sol_full.beta_obs * exp_y1 + sol_full.beta_audit * exp_y2 +
        g_full.intrinsic_obs * e_star[1] + g_full.intrinsic_res * e_star[2] -
        cost_star - sol_full.risk_premium
    @test ce_agent ≈ g_full.reservation_utility atol = 1.0e-12

    # 4b. Cross-language parity with Python scipy.optimize.minimize (BFGS / L-BFGS-B, tol < 1e-10)
    @test sol_full.beta_obs ≈ 0.9881702139377492 atol = 1.0e-10
    @test sol_full.beta_audit ≈ 0.3833019057767824 atol = 1.0e-10
    @test sol_full.e_obs ≈ 0.691323137943409 atol = 1.0e-10
    @test sol_full.e_res ≈ 0.2939497051613313 atol = 1.0e-10
    @test sol_full.total_surplus ≈ 1.344196586345826 atol = 1.0e-10

    @test sol_no_audit.beta_obs ≈ 0.9482758620689655 atol = 1.0e-10
    @test sol_no_audit.e_obs ≈ 1.4816810344827587 atol = 1.0e-10
    @test sol_no_audit.e_res ≈ -0.8890086206896551 atol = 1.0e-10
    @test sol_no_audit.total_surplus ≈ 0.8149245689655173 atol = 1.0e-10

    @test sol_audit.beta_obs ≈ 1.515742546670368 atol = 1.0e-10
    @test sol_audit.beta_audit ≈ 1.097102256896071 atol = 1.0e-10
    @test sol_audit.e_obs ≈ 1.3398143633323834 atol = 1.0e-10
    @test sol_audit.e_res ≈ 0.2932136388966411 atol = 1.0e-10
    @test sol_audit.total_surplus ≈ 1.559724592504876 atol = 1.0e-10

    @test sol_rn.beta_obs ≈ 1.8877551020408165 atol = 1.0e-10
    @test sol_rn.beta_audit ≈ 1.1224489795918366 atol = 1.0e-10
    @test sol_rn.total_surplus ≈ 2.0673076923076925 atol = 1.0e-10

    @test sol_flat_nn.total_surplus ≈ 1.411764705882353 atol = 1.0e-10

    # 5. Monotonicity in audit noise: increasing sigma_audit reduces beta_audit*, reduces surplus,
    # and decreases latent resilience effort toward the no-audit limit
    sigmas = [0.2, 0.5, 1.0, 2.5, 10.0]
    sols = [
        solve_multitask_agency(
            MultitaskAgencyGame(;
                v_obs = 2.0, v_res = 1.4, c_11 = 1.0, c_12 = 0.55, c_22 = 1.0,
                g_11 = 1.0, g_12 = 0.0, h_1 = 0.0, h_2 = 1.0,
                sigma_obs = 0.5, sigma_audit = s, risk_aversion = 1.0
            );
            allow_audit = true
        ) for s in sigmas
    ]
    for k in 1:(length(sols) - 1)
        @test sols[k].beta_audit > sols[k + 1].beta_audit
        @test sols[k].total_surplus > sols[k + 1].total_surplus
        @test sols[k].e_res > sols[k + 1].e_res
    end
    # At very noisy audit (sigma_audit = 10.0), coerced resilience is induced!
    @test !sols[1].coerced_resilience_induced
    @test sols[end].coerced_resilience_induced

    # 6. Validation & display tests
    @test_throws ArgumentError MultitaskAgencyGame(; c_11 = 1.0, c_12 = 1.0, c_22 = 1.0)
    @test_throws ArgumentError MultitaskAgencyGame(; c_11 = -1.0, c_12 = 0.0, c_22 = 1.0)
    @test_throws ArgumentError MultitaskAgencyGame(; sigma_obs = -0.1)
    @test_throws ArgumentError MultitaskAgencyGame(; sigma_obs = 0.5, sigma_audit = 0.5, noise_cov = 0.5)
    @test_throws ArgumentError MultitaskAgencyGame(; risk_aversion = -0.2)
    @test_throws ArgumentError agent_best_response(g_full, NaN, 0.0)
    @test !isempty(sprint(show, g_full))
    @test !isempty(sprint(show, sol_full))
end
