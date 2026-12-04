# Holmström–Milgrom (1991) Multitask Principal–Agent & Goodhart Proxy-Gaming Model.
#
# Models a principal (funder / conservation regulator) offering a linear incentive contract
#     w = α + β_obs * y_obs + β_audit * y_audit
# to a CARA risk-averse agent (absolute risk aversion r >= 0) choosing two efforts
# e = [e_obs, e_res] — observable KPI effort versus latent resilience effort — with
# quadratic cost
#     C(e) = 0.5 * (c_11 * e_obs^2 + 2 * c_12 * e_obs * e_res + c_22 * e_res^2),
# optional intrinsic stewardship m = [intrinsic_obs, intrinsic_res], noisy observable KPI
#     y_obs = g_11 * e_obs + g_12 * e_res + ε_1,   Var(ε_1) = sigma_obs^2,
# optional resilience audit signal
#     y_audit = h_1 * e_obs + h_2 * e_res + ε_2,   Var(ε_2) = sigma_audit^2,
#     Cov(ε_1, ε_2) = noise_cov,
# and social benefit
#     B(e) = v_obs * e_obs + v_res * e_res.
#
# When c_12 > 0, observable and latent resilience efforts are substitutes in the agent's
# cost function: high-powered incentives on the observable KPI alone divert effort away from
# latent resilience (Goodhart proxy-gaming / coerced resilience).

"""
    MultitaskAgencyGame(; v_obs = 1.0, v_res = 1.0,
                        c_11 = 1.0, c_12 = 0.5, c_22 = 1.0,
                        g_11 = 1.0, g_12 = 0.0,
                        h_1 = 0.0, h_2 = 1.0,
                        sigma_obs = 1.0, sigma_audit = 1.0, noise_cov = 0.0,
                        risk_aversion = 1.0,
                        intrinsic_obs = 0.0, intrinsic_res = 0.0,
                        reservation_utility = 0.0)

Holmström–Milgrom (1991) linear–exponential–normal multitask principal–agent game
capturing Goodhart proxy-gaming and coerced resilience.

A principal designs a linear contract ``w = \\alpha + \\beta_{\\mathrm{obs}} y_{\\mathrm{obs}}
+ \\beta_{\\mathrm{audit}} y_{\\mathrm{audit}}`` for a CARA risk-averse agent
(absolute risk aversion ``r = \\text{risk\\_aversion} \\ge 0``) selecting observable KPI
effort ``e_{\\mathrm{obs}}`` and latent resilience effort ``e_{\\mathrm{res}}``:

- Quadratic effort cost ``C(e) = \\tfrac{1}{2}(c_{11} e_{\\mathrm{obs}}^2 + 2 c_{12}
  e_{\\mathrm{obs}} e_{\\mathrm{res}} + c_{22} e_{\\mathrm{res}}^2)`` with positive-definite
  Hessian (``c_{11} > 0``, ``c_{22} > 0``, ``c_{11} c_{22} - c_{12}^2 > 0``). Cross-cost
  ``c_{12} > 0`` represents effort substitution (Goodhart diversion).
- Observable KPI signal ``y_{\\mathrm{obs}} = g_{11} e_{\\mathrm{obs}} + g_{12}
  e_{\\mathrm{res}} + \\varepsilon_1`` with ``\\operatorname{Var}(\\varepsilon_1) =
  \\sigma_{\\mathrm{obs}}^2``.
- Optional resilience audit signal ``y_{\\mathrm{audit}} = h_1 e_{\\mathrm{obs}} + h_2
  e_{\\mathrm{res}} + \\varepsilon_2`` with ``\\operatorname{Var}(\\varepsilon_2) =
  \\sigma_{\\mathrm{audit}}^2`` and ``\\operatorname{Cov}(\\varepsilon_1, \\varepsilon_2) =
  \\text{noise\\_cov}``.
- Principal social benefit ``B(e) = v_{\\mathrm{obs}} e_{\\mathrm{obs}} + v_{\\mathrm{res}}
  e_{\\mathrm{res}}`` and optional agent intrinsic marginal motivation
  ``(m_{\\mathrm{obs}}, m_{\\mathrm{res}})`` and reservation certainty equivalent
  ``\\bar{u} = \\text{reservation\\_utility}``.
"""
struct MultitaskAgencyGame
    v_obs::Float64
    v_res::Float64
    c_11::Float64
    c_12::Float64
    c_22::Float64
    g_11::Float64
    g_12::Float64
    h_1::Float64
    h_2::Float64
    sigma_obs::Float64
    sigma_audit::Float64
    noise_cov::Float64
    risk_aversion::Float64
    intrinsic_obs::Float64
    intrinsic_res::Float64
    reservation_utility::Float64

    function MultitaskAgencyGame(;
            v_obs::Real = 1.0,
            v_res::Real = 1.0,
            c_11::Real = 1.0,
            c_12::Real = 0.5,
            c_22::Real = 1.0,
            g_11::Real = 1.0,
            g_12::Real = 0.0,
            h_1::Real = 0.0,
            h_2::Real = 1.0,
            sigma_obs::Real = 1.0,
            sigma_audit::Real = 1.0,
            noise_cov::Real = 0.0,
            risk_aversion::Real = 1.0,
            intrinsic_obs::Real = 0.0,
            intrinsic_res::Real = 0.0,
            reservation_utility::Real = 0.0
        )
        vals = (
            Float64(v_obs), Float64(v_res), Float64(c_11), Float64(c_12), Float64(c_22),
            Float64(g_11), Float64(g_12), Float64(h_1), Float64(h_2),
            Float64(sigma_obs), Float64(sigma_audit), Float64(noise_cov),
            Float64(risk_aversion), Float64(intrinsic_obs), Float64(intrinsic_res),
            Float64(reservation_utility),
        )
        all(isfinite, vals) ||
            throw(ArgumentError("all MultitaskAgencyGame parameters must be finite"))
        vo, vr, c11, c12, c22, g11, g12, h1, h2, s1, s2, cov12, r, mo, mr, ubar = vals
        (c11 > 0.0 && c22 > 0.0 && c11 * c22 - c12 * c12 > 0.0) ||
            throw(
            ArgumentError(
                "cost matrix [c_11 c_12; c_12 c_22] must be strictly positive definite " *
                    "(got c_11=$c11, c_12=$c12, c_22=$c22)"
            )
        )
        (s1 >= 0.0 && s2 >= 0.0) ||
            throw(
            ArgumentError(
                "sigma_obs and sigma_audit must be nonnegative (got $s1, $s2)"
            )
        )
        det_sig = s1 * s1 * s2 * s2 - cov12 * cov12
        det_sig >= -1.0e-12 * max(1.0, s1 * s1 * s2 * s2) ||
            throw(
            ArgumentError(
                "noise covariance matrix must be positive semidefinite " *
                    "(got |noise_cov|=$(abs(cov12)) > sigma_obs * sigma_audit = $(s1 * s2))"
            )
        )
        r >= 0.0 ||
            throw(ArgumentError("risk_aversion must be nonnegative, got $r"))
        return new(vo, vr, c11, c12, c22, g11, g12, h1, h2, s1, s2, cov12, r, mo, mr, ubar)
    end
end

"""
    MultitaskAgencySolution

Exact closed-form equilibrium of a [`MultitaskAgencyGame`](@ref) returned by
[`solve_multitask_agency`](@ref).

# Fields
- `game::MultitaskAgencyGame`: underlying agency problem.
- `allow_audit::Bool`: whether the resilience audit signal ``y_{\\mathrm{audit}}`` was
  contractible.
- `beta_obs::Float64`, `beta_audit::Float64`: optimal linear incentive slopes
  ``(\\beta_{\\mathrm{obs}}^*, \\beta_{\\mathrm{audit}}^*)``.
- `alpha::Float64`: fixed base transfer binding the agent's participation constraint
  ``\\mathrm{CE}_A = \\bar{u}``.
- `e_obs::Float64`, `e_res::Float64`: agent equilibrium efforts ``e^*(\\beta^*)``.
- `e_obs_fb::Float64`, `e_res_fb::Float64`: first-best efforts ``e_{\\mathrm{FB}}``.
- `e_obs_flat::Float64`, `e_res_flat::Float64`: flat-wage baseline efforts ``e^*(0)``.
- `total_surplus::Float64`: optimal total certainty-equivalent surplus
  ``W(\\beta^*) = B(e^*) + m^\\top e^* - C(e^*) - \\tfrac{1}{2} r \\beta^{*\\top} \\Sigma \\beta^*``.
- `first_best_surplus::Float64`: full-information first-best surplus ``W_{\\mathrm{FB}}``.
- `agency_welfare_loss::Float64`: second-best agency loss
  ``W_{\\mathrm{FB}} - W(\\beta^*) \\ge 0``.
- `risk_premium::Float64`: CARA risk-bearing cost
  ``\\tfrac{1}{2} r \\beta^{*\\top} \\Sigma \\beta^*``.
- `goodhart_diversion_index::Float64`: effort-tilt ratio
  ``(e_{\\mathrm{obs}}^* / e_{\\mathrm{res}}^*) / (e_{\\mathrm{obs,FB}} / e_{\\mathrm{res,FB}})``
  (equals `1.0` at first-best, `> 1.0` under KPI tilt, and `Inf` when positive observable
  effort drives latent resilience effort to or below zero while first-best efforts are
  positive).
- `resilience_shortfall::Float64`: latent resilience effort gap
  ``e_{\\mathrm{res,FB}} - e_{\\mathrm{res}}^*``.
- `coerced_resilience_induced::Bool`: `true` when equilibrium observable incentives
  strictly reduce latent resilience effort relative to the flat-wage baseline
  (``e_{\\mathrm{res}}^* < e_{\\mathrm{res,flat}}``).
"""
struct MultitaskAgencySolution
    game::MultitaskAgencyGame
    allow_audit::Bool
    beta_obs::Float64
    beta_audit::Float64
    alpha::Float64
    e_obs::Float64
    e_res::Float64
    e_obs_fb::Float64
    e_res_fb::Float64
    e_obs_flat::Float64
    e_res_flat::Float64
    total_surplus::Float64
    first_best_surplus::Float64
    agency_welfare_loss::Float64
    risk_premium::Float64
    goodhart_diversion_index::Float64
    resilience_shortfall::Float64
    coerced_resilience_induced::Bool
end

"""
    GoodhartAuditResult

Result of [`goodhart_blackwell_audit`](@ref) quantifying how degrading a resilience audit
channel (measured by Blackwell deficiency ``\\delta(\\text{proxy}, \\text{ref})``) inflates
effective audit variance, shifts optimal linear incentives, erodes latent resilience effort,
and increases agency welfare loss.

# Fields
- `deficiency::Float64`: Blackwell / Le Cam deficiency
  ``\\delta(\\text{proxy\\_exp}, \\text{ref\\_exp}) \\in [0, 1]``.
- `is_garbling::Bool`: whether `proxy_exp` is a Blackwell garbling of `ref_exp`.
- `effective_sigma_audit::Float64`: inflated audit noise standard deviation under
  `proxy_exp` (`Inf` when ``\\delta \\to 1``).
- `reference_solution::MultitaskAgencySolution`: optimal contract under the reference audit.
- `proxy_solution::MultitaskAgencySolution`: optimal contract under the degraded proxy audit.
- `no_audit_solution::MultitaskAgencySolution`: benchmark contract without any audit signal.
- `beta_obs_shift::Float64`: change in observable KPI slope
  ``\\beta_{\\mathrm{obs}}^{\\mathrm{proxy}} - \\beta_{\\mathrm{obs}}^{\\mathrm{ref}}``.
- `beta_audit_shift::Float64`: change in audit slope
  ``\\beta_{\\mathrm{audit}}^{\\mathrm{proxy}} - \\beta_{\\mathrm{audit}}^{\\mathrm{ref}}``.
- `resilience_effort_loss::Float64`: drop in latent resilience effort
  ``e_{\\mathrm{res}}^{\\mathrm{ref}} - e_{\\mathrm{res}}^{\\mathrm{proxy}}``.
- `welfare_loss_from_proxy::Float64`: surplus loss
  ``W^{\\mathrm{ref}} - W^{\\mathrm{proxy}} \\ge 0``.
- `coerced_resilience_induced::Bool`: whether coerced resilience is induced under the
  degraded proxy contract.
"""
struct GoodhartAuditResult
    deficiency::Float64
    is_garbling::Bool
    effective_sigma_audit::Float64
    reference_solution::MultitaskAgencySolution
    proxy_solution::MultitaskAgencySolution
    no_audit_solution::MultitaskAgencySolution
    beta_obs_shift::Float64
    beta_audit_shift::Float64
    resilience_effort_loss::Float64
    welfare_loss_from_proxy::Float64
    coerced_resilience_induced::Bool
end

function _agency_cost_inv(game::MultitaskAgencyGame)
    det_c = game.c_11 * game.c_22 - game.c_12 * game.c_12
    inv_det = 1.0 / det_c
    return (game.c_22 * inv_det, -game.c_12 * inv_det, game.c_11 * inv_det)
end

function _agency_effort_cost(game::MultitaskAgencyGame, e_obs::Float64, e_res::Float64)
    return 0.5 * (
        game.c_11 * e_obs * e_obs +
            2.0 * game.c_12 * e_obs * e_res +
            game.c_22 * e_res * e_res
    )
end

"""
    agent_best_response(game::MultitaskAgencyGame, beta_obs::Real,
                        beta_audit::Real = 0.0) -> Vector{Float64}

Exact closed-form incentive-compatible effort response ``e^*(\\beta) = [e_{\\mathrm{obs}}^*,
e_{\\mathrm{res}}^*]`` of the CARA agent in `game` to linear incentive slopes
``(\\beta_{\\mathrm{obs}}, \\beta_{\\mathrm{audit}})``:

```math
e^*(\\beta) = C^{-1} (M^\\top \\beta + m),
```

where ``C`` is the effort-cost Hessian, ``M`` is the signal loading matrix, and ``m`` is the
agent's intrinsic marginal motivation vector.
"""
function agent_best_response(
        game::MultitaskAgencyGame, beta_obs::Real, beta_audit::Real = 0.0
    )
    bo = Float64(beta_obs)
    ba = Float64(beta_audit)
    (isfinite(bo) && isfinite(ba)) ||
        throw(ArgumentError("contract slopes beta_obs and beta_audit must be finite"))
    ci11, ci12, ci22 = _agency_cost_inv(game)
    rhs1 = game.g_11 * bo + game.h_1 * ba + game.intrinsic_obs
    rhs2 = game.g_12 * bo + game.h_2 * ba + game.intrinsic_res
    return Float64[ci11 * rhs1 + ci12 * rhs2, ci12 * rhs1 + ci22 * rhs2]
end

"""
    multitask_surplus(game::MultitaskAgencyGame, beta_obs::Real,
                      beta_audit::Real = 0.0) -> Float64

Exact total certainty-equivalent surplus generated by a linear contract
``(\\beta_{\\mathrm{obs}}, \\beta_{\\mathrm{audit}})`` under the agent's optimal effort
response ``e^*(\\beta) =`` [`agent_best_response`](@ref)`(game, beta_obs, beta_audit)`:

```math
W(\\beta) = B(e^*(\\beta)) + m^\\top e^*(\\beta) - C(e^*(\\beta))
            - \\tfrac{1}{2} r \\beta^\\top \\Sigma \\beta.
```
"""
function multitask_surplus(
        game::MultitaskAgencyGame, beta_obs::Real, beta_audit::Real = 0.0
    )
    bo = Float64(beta_obs)
    ba = Float64(beta_audit)
    e = agent_best_response(game, bo, ba)
    benefit = game.v_obs * e[1] + game.v_res * e[2]
    intrinsic = game.intrinsic_obs * e[1] + game.intrinsic_res * e[2]
    cost = _agency_effort_cost(game, e[1], e[2])
    var_pay = bo * bo * game.sigma_obs * game.sigma_obs +
        2.0 * bo * ba * game.noise_cov +
        ba * ba * game.sigma_audit * game.sigma_audit
    risk_prem = 0.5 * game.risk_aversion * max(0.0, var_pay)
    return benefit + intrinsic - cost - risk_prem
end

function _solve_2d_psd_qp(
        H11::Float64, H12::Float64, H22::Float64,
        b1::Float64, b2::Float64, nonnegative::Bool
    )
    tol = 1.0e-12
    # Maximise b' β - 0.5 β' H β over β ∈ ℝ² (or β >= 0 when nonnegative == true).
    if !nonnegative
        det_h = H11 * H22 - H12 * H12
        scale = max(1.0, abs(H11) * abs(H22) + abs(H12) * abs(H12))
        if det_h > tol * scale
            return (H22 * b1 - H12 * b2) / det_h, (-H12 * b1 + H11 * b2) / det_h
        elseif H11 > tol
            return b1 / H11, 0.0
        elseif H22 > tol
            return 0.0, b2 / H22
        else
            return 0.0, 0.0
        end
    end

    best_obj = 0.0
    best_x1 = 0.0
    best_x2 = 0.0

    # Candidate 1: interior unconstrained optimum (if feasible)
    det_h = H11 * H22 - H12 * H12
    scale = max(1.0, abs(H11) * abs(H22) + abs(H12) * abs(H12))
    if det_h > tol * scale
        x1 = (H22 * b1 - H12 * b2) / det_h
        x2 = (-H12 * b1 + H11 * b2) / det_h
        if x1 >= -tol && x2 >= -tol
            x1c = max(0.0, x1)
            x2c = max(0.0, x2)
            obj = b1 * x1c + b2 * x2c -
                0.5 * (H11 * x1c * x1c + 2.0 * H12 * x1c * x2c + H22 * x2c * x2c)
            if obj > best_obj
                best_obj = obj
                best_x1 = x1c
                best_x2 = x2c
            end
        end
    end

    # Candidate 2: x2 = 0, x1 >= 0
    if H11 > tol && b1 > 0.0
        x1 = b1 / H11
        obj = b1 * x1 - 0.5 * H11 * x1 * x1
        if obj > best_obj
            best_obj = obj
            best_x1 = x1
            best_x2 = 0.0
        end
    end

    # Candidate 3: x1 = 0, x2 >= 0
    if H22 > tol && b2 > 0.0
        x2 = b2 / H22
        obj = b2 * x2 - 0.5 * H22 * x2 * x2
        if obj > best_obj
            best_obj = obj
            best_x1 = 0.0
            best_x2 = x2
        end
    end

    return best_x1, best_x2
end

function _goodhart_diversion_index(
        e_obs::Float64, e_res::Float64, e_obs_fb::Float64, e_res_fb::Float64
    )
    tol = 1.0e-12
    if abs(e_obs_fb) <= tol || abs(e_res_fb) <= tol
        return (abs(e_obs - e_obs_fb) <= tol && abs(e_res - e_res_fb) <= tol) ? 1.0 : NaN
    end
    fb_ratio = e_obs_fb / e_res_fb
    if e_res_fb > tol && e_obs_fb > tol && e_obs > tol && e_res <= tol
        return Inf
    end
    abs(e_res) <= tol && return NaN
    return (e_obs / e_res) / fb_ratio
end

"""
    solve_multitask_agency(game::MultitaskAgencyGame;
                           allow_audit::Bool = true,
                           nonnegative_slopes::Bool = false) -> MultitaskAgencySolution

Solve the Holmström–Milgrom multitask principal–agent game `game` in exact closed form.

Maximises total certainty-equivalent surplus
``W(\\beta) = B(e^*(\\beta)) + m^\\top e^*(\\beta) - C(e^*(\\beta)) - \\tfrac{1}{2} r
\\beta^\\top \\Sigma \\beta`` subject to the agent's incentive-compatibility condition
``e^*(\\beta) = C^{-1}(M^\\top \\beta + m)``, solving the exact linear system

```math
(M C^{-1} M^\\top + r \\Sigma)\\,\\beta^* = M C^{-1} v
```

(with ``\\beta_{\\mathrm{audit}} = 0`` when `allow_audit = false`, and optional
nonnegativity constraints ``\\beta \\ge 0`` when `nonnegative_slopes = true`).

Returns a [`MultitaskAgencySolution`](@ref) containing optimal contract slopes
``(\\beta_{\\mathrm{obs}}^*, \\beta_{\\mathrm{audit}}^*, \\alpha^*)``, equilibrium and
first-best efforts, Goodhart effort-diversion index, latent resilience shortfall, and the
`coerced_resilience_induced` diagnostic flag.
"""
function solve_multitask_agency(
        game::MultitaskAgencyGame;
        allow_audit::Bool = true,
        nonnegative_slopes::Bool = false
    )
    ci11, ci12, ci22 = _agency_cost_inv(game)

    # First-best effort e_FB = C^-1 (v + m)
    v_tot_1 = game.v_obs + game.intrinsic_obs
    v_tot_2 = game.v_res + game.intrinsic_res
    e_obs_fb = ci11 * v_tot_1 + ci12 * v_tot_2
    e_res_fb = ci12 * v_tot_1 + ci22 * v_tot_2
    fb_surplus = v_tot_1 * e_obs_fb + v_tot_2 * e_res_fb -
        _agency_effort_cost(game, e_obs_fb, e_res_fb)

    # Flat-wage baseline e*(0) = C^-1 m
    e_obs_flat = ci11 * game.intrinsic_obs + ci12 * game.intrinsic_res
    e_res_flat = ci12 * game.intrinsic_obs + ci22 * game.intrinsic_res

    # C^-1 v
    cinv_v1 = ci11 * game.v_obs + ci12 * game.v_res
    cinv_v2 = ci12 * game.v_obs + ci22 * game.v_res

    # b = M C^-1 v
    b1 = game.g_11 * cinv_v1 + game.g_12 * cinv_v2
    b2 = game.h_1 * cinv_v1 + game.h_2 * cinv_v2

    # H = M C^-1 M' + r Σ
    # Row 1 of M is g = [g_11, g_12], Row 2 is h = [h_1, h_2]
    cinv_g1 = ci11 * game.g_11 + ci12 * game.g_12
    cinv_g2 = ci12 * game.g_11 + ci22 * game.g_12
    cinv_h1 = ci11 * game.h_1 + ci12 * game.h_2
    cinv_h2 = ci12 * game.h_1 + ci22 * game.h_2

    H11 = game.g_11 * cinv_g1 + game.g_12 * cinv_g2 +
        game.risk_aversion * game.sigma_obs * game.sigma_obs
    H12 = game.g_11 * cinv_h1 + game.g_12 * cinv_h2 +
        game.risk_aversion * game.noise_cov
    H22 = game.h_1 * cinv_h1 + game.h_2 * cinv_h2 +
        game.risk_aversion * game.sigma_audit * game.sigma_audit

    beta_obs, beta_audit = if !allow_audit
        if H11 > 1.0e-12
            bo = b1 / H11
            (nonnegative_slopes ? max(0.0, bo) : bo, 0.0)
        else
            (0.0, 0.0)
        end
    else
        _solve_2d_psd_qp(H11, H12, H22, b1, b2, nonnegative_slopes)
    end

    e_opt = agent_best_response(game, beta_obs, beta_audit)
    e_obs = e_opt[1]
    e_res = e_opt[2]
    cost_opt = _agency_effort_cost(game, e_obs, e_res)
    var_pay = beta_obs * beta_obs * game.sigma_obs * game.sigma_obs +
        2.0 * beta_obs * beta_audit * game.noise_cov +
        beta_audit * beta_audit * game.sigma_audit * game.sigma_audit
    risk_prem = 0.5 * game.risk_aversion * max(0.0, var_pay)

    exp_y_obs = game.g_11 * e_obs + game.g_12 * e_res
    exp_y_audit = game.h_1 * e_obs + game.h_2 * e_res
    # Binding participation constraint: α + β' E[y] + m' e - C(e) - risk_prem = reservation_utility
    alpha = game.reservation_utility + cost_opt + risk_prem -
        beta_obs * exp_y_obs - beta_audit * exp_y_audit -
        (game.intrinsic_obs * e_obs + game.intrinsic_res * e_res)

    surplus = game.v_obs * e_obs + game.v_res * e_res +
        game.intrinsic_obs * e_obs + game.intrinsic_res * e_res -
        cost_opt - risk_prem
    welfare_loss = max(0.0, fb_surplus - surplus)

    diversion = _goodhart_diversion_index(e_obs, e_res, e_obs_fb, e_res_fb)
    shortfall = e_res_fb - e_res
    coerced = e_res < e_res_flat - 1.0e-12

    return MultitaskAgencySolution(
        game, allow_audit, beta_obs, beta_audit, alpha,
        e_obs, e_res, e_obs_fb, e_res_fb, e_obs_flat, e_res_flat,
        surplus, fb_surplus, welfare_loss, risk_prem,
        diversion, shortfall, coerced
    )
end
