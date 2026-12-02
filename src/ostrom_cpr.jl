# Ostrom Common-Pool Resource (CPR) and social-norm dynamics:
# Sethi & Somanathan (1996, American Economic Review 86:766-788) and
# Tavoni, Schlüter & Levin (2012, J. Theor. Biol. 299:152-161).

"""
    OstromCPRModel(; r = 0.5, K = 100.0, n_users = 50.0, e_c = 0.30, e_d = 0.85,
                   alpha = 0.6, q = 0.042, price = 2.0, wage = 0.15,
                   ostracism_max = 1.4, ostracism_steepness = 6.0,
                   ostracism_threshold = 0.45, adaptation_rate = 0.5,
                   initial_state = [50.0, 0.7])

Coupled common-pool resource and social-norm replicator model following **Sethi &
Somanathan (1996)** and **Tavoni, Schlüter & Levin (2012)**.

State `u = [R, f_c]` tracks renewable resource biomass `R ≥ 0` and the fraction of
norm-abiding cooperators `f_c ∈ [0, 1]`:

```math
E(f_c) = N\\bigl(f_c e_c + (1 - f_c) e_d\\bigr), \\qquad
H(R, f_c) = q\\, E(f_c)^\\alpha\\, R,
```
```math
\\frac{dR}{dt} = r R\\Bigl(1 - \\frac{R}{K}\\Bigr) - H(R, f_c), \\qquad
\\frac{df_c}{dt} = \\mu\\, f_c (1 - f_c)\\,\\bigl(\\pi_c(R, f_c) - \\pi_d(R, f_c)\\bigr),
```

where cooperators and defectors share harvest proportionally to effort
`π_i = e_i (p q E^{α - 1} R - w)` and defectors incur a smooth logistic social ostracism
penalty `ω(f_c) = ω_max / (1 + exp(-s (f_c - f_0)))`.

Default parameters exhibit bistability between sustainable high-cooperation stewardship
and low-resource tragedy-of-the-commons defection, producing tipping points and hysteresis
as `ostracism_max` is varied.
"""
struct OstromCPRModel
    r::Float64
    K::Float64
    n_users::Float64
    e_c::Float64
    e_d::Float64
    alpha::Float64
    q::Float64
    price::Float64
    wage::Float64
    ostracism_max::Float64
    ostracism_steepness::Float64
    ostracism_threshold::Float64
    adaptation_rate::Float64
    initial_state::Vector{Float64}
    function OstromCPRModel(;
            r::Real = 0.5, K::Real = 100.0, n_users::Real = 50.0,
            e_c::Real = 0.3, e_d::Real = 0.85, alpha::Real = 0.6,
            q::Real = 0.042, price::Real = 2.0, wage::Real = 0.15,
            ostracism_max::Real = 1.4, ostracism_steepness::Real = 6.0,
            ostracism_threshold::Real = 0.45, adaptation_rate::Real = 0.5,
            initial_state::AbstractVector{<:Real} = [50.0, 0.7]
        )
        rf = Float64(r)
        Kf = Float64(K)
        Nf = Float64(n_users)
        ecf = Float64(e_c)
        edf = Float64(e_d)
        af = Float64(alpha)
        qf = Float64(q)
        pf = Float64(price)
        wf = Float64(wage)
        omax = Float64(ostracism_max)
        ost = Float64(ostracism_steepness)
        oth = Float64(ostracism_threshold)
        mu = Float64(adaptation_rate)
        u0 = Float64.(initial_state)

        (isfinite(rf) && rf > 0.0) || throw(ArgumentError("r must be positive, got $r"))
        (isfinite(Kf) && Kf > 0.0) || throw(ArgumentError("K must be positive, got $K"))
        (isfinite(Nf) && Nf > 0.0) ||
            throw(ArgumentError("n_users must be positive, got $n_users"))
        (isfinite(ecf) && ecf > 0.0) ||
            throw(ArgumentError("e_c must be positive, got $e_c"))
        (isfinite(edf) && edf > ecf) ||
            throw(ArgumentError("e_d ($e_d) must strictly exceed e_c ($e_c)"))
        (isfinite(af) && 0.0 < af <= 1.0) ||
            throw(ArgumentError("alpha must lie in (0, 1], got $alpha"))
        (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be positive, got $q"))
        (isfinite(pf) && pf > 0.0) ||
            throw(ArgumentError("price must be positive, got $price"))
        (isfinite(wf) && wf >= 0.0) ||
            throw(ArgumentError("wage must be nonnegative, got $wage"))
        (isfinite(omax) && omax >= 0.0) ||
            throw(ArgumentError("ostracism_max must be nonnegative, got $ostracism_max"))
        (isfinite(ost) && ost > 0.0) ||
            throw(ArgumentError("ostracism_steepness must be positive, got $ostracism_steepness"))
        (isfinite(oth) && 0.0 <= oth <= 1.0) ||
            throw(ArgumentError("ostracism_threshold must lie in [0, 1], got $ostracism_threshold"))
        (isfinite(mu) && mu > 0.0) ||
            throw(ArgumentError("adaptation_rate must be positive, got $adaptation_rate"))
        length(u0) == 2 ||
            throw(ArgumentError("initial_state must have length 2 ([R0, fc0]), got $(length(u0))"))
        (isfinite(u0[1]) && u0[1] >= 0.0) ||
            throw(ArgumentError("initial resource R0 must be nonnegative, got $(u0[1])"))
        (isfinite(u0[2]) && 0.0 <= u0[2] <= 1.0) ||
            throw(ArgumentError("initial cooperator fraction fc0 must lie in [0, 1], got $(u0[2])"))

        return new(rf, Kf, Nf, ecf, edf, af, qf, pf, wf, omax, ost, oth, mu, u0)
    end
end

"""
    cpr_ostracism(model::OstromCPRModel, fc::Real) -> Float64

Evaluate the smooth logistic social ostracism penalty `ω(f_c)` imposed on defectors when
the fraction of norm-abiding cooperators is `fc ∈ [0, 1]`.
"""
function cpr_ostracism(model::OstromCPRModel, fc::Real)
    model.ostracism_max == 0.0 && return 0.0
    z = model.ostracism_steepness * (Float64(fc) - model.ostracism_threshold)
    # Numerically stable logistic evaluation
    if z >= 0.0
        return model.ostracism_max / (1.0 + exp(-z))
    else
        ez = exp(z)
        return model.ostracism_max * ez / (1.0 + ez)
    end
end

"""
    cpr_payoffs(model::OstromCPRModel, R::Real, fc::Real) -> NamedTuple

Evaluate instantaneous effort, aggregate harvest, ostracism penalty, and individual
cooperator and defector payoffs `(; cooperator, defector, ostracism, harvest, effort,
payoff_diff)` at resource level `R` and cooperator fraction `fc`.
"""
function cpr_payoffs(model::OstromCPRModel, R::Real, fc::Real)
    Rf = Float64(R)
    fcf = Float64(fc)
    E = model.n_users * (fcf * model.e_c + (1.0 - fcf) * model.e_d)
    H = model.q * (E^model.alpha) * Rf
    # Marginal revenue per unit individual effort = p * q * E^(alpha - 1) * R
    unit_rev = model.price * model.q * (E^(model.alpha - 1.0)) * Rf
    rent = unit_rev - model.wage
    pi_c = model.e_c * rent
    omega = cpr_ostracism(model, fcf)
    pi_d = model.e_d * rent - omega
    return (;
        cooperator = pi_c, defector = pi_d, ostracism = omega, harvest = H, effort = E,
        payoff_diff = pi_c - pi_d,
    )
end

"""
    cpr_rhs(model::OstromCPRModel, u::AbstractVector{<:Real}, t::Real = 0.0) -> Vector{Float64}

Evaluate the coupled right-hand side `[dR/dt, df_c/dt]` of an [`OstromCPRModel`](@ref) at
state `u = [R, f_c]`.
"""
function cpr_rhs(model::OstromCPRModel, u::AbstractVector{<:Real}, t::Real = 0.0)
    _ = t
    length(u) == 2 ||
        throw(ArgumentError("OstromCPRModel state u must have length 2, got $(length(u))"))
    R = Float64(u[1])
    fc = Float64(u[2])
    p = cpr_payoffs(model, R, fc)
    dR = model.r * R * (1.0 - R / model.K) - p.harvest
    dfc = model.adaptation_rate * fc * (1.0 - fc) * p.payoff_diff
    return Float64[dR, dfc]
end

"""
    cpr_jacobian(model::OstromCPRModel, u::AbstractVector{<:Real}) -> Matrix{Float64}

Compute the exact analytical `2 × 2` Jacobian matrix `∂(dR/dt, df_c/dt) / ∂(R, f_c)` of
an [`OstromCPRModel`](@ref) at state `u = [R, f_c]`. Used directly by
[`cpr_equilibria`](@ref) and `ResilienceCore.linearise(::OstromCPRModel)`.
"""
function cpr_jacobian(model::OstromCPRModel, u::AbstractVector{<:Real})
    length(u) == 2 ||
        throw(ArgumentError("OstromCPRModel state u must have length 2, got $(length(u))"))
    R = Float64(u[1])
    fc = Float64(u[2])
    E = model.n_users * (fc * model.e_c + (1.0 - fc) * model.e_d)
    dE_dfc = model.n_users * (model.e_c - model.e_d)
    α = model.alpha
    E_a = E^α
    E_am1 = E^(α - 1.0)
    E_am2 = E^(α - 2.0)

    # dF1/dR and dF1/dfc
    j11 = model.r * (1.0 - 2.0 * R / model.K) - model.q * E_a
    j12 = -model.q * α * E_am1 * dE_dfc * R

    # Delta_pi = omega(fc) - (e_d - e_c) * (p * q * E^(alpha - 1) * R - w)
    omega = cpr_ostracism(model, fc)
    domega_dfc = model.ostracism_max == 0.0 ? 0.0 :
        model.ostracism_steepness * omega * (1.0 - omega / model.ostracism_max)
    ed_minus_ec = model.e_d - model.e_c
    rent = model.price * model.q * E_am1 * R - model.wage
    dpi = omega - ed_minus_ec * rent

    ddpi_dR = -ed_minus_ec * model.price * model.q * E_am1
    ddpi_dfc = domega_dfc -
        ed_minus_ec * model.price * model.q * (α - 1.0) * E_am2 *
        dE_dfc * R

    μ = model.adaptation_rate
    j21 = μ * fc * (1.0 - fc) * ddpi_dR
    j22 = μ * (1.0 - 2.0 * fc) * dpi + μ * fc * (1.0 - fc) * ddpi_dfc
    return Float64[j11 j12; j21 j22]
end

"""
    CPRSimulation

Immutable trajectory returned by [`simulate_cpr`](@ref). Fields:

- `times`: integration grid `Vector{Float64}`.
- `resource`: resource biomass trajectory `R(t)`.
- `cooperators`: cooperator fraction trajectory `f_c(t)`.
- `harvest`: aggregate harvest rate `H(t)`.
- `payoff_cooperator`: cooperator individual payoff `π_c(t)`.
- `payoff_defector`: defector net payoff `π_d(t)`.
- `ostracism`: social ostracism penalty `ω(f_c(t))`.
- `model`: underlying [`OstromCPRModel`](@ref).
"""
struct CPRSimulation
    times::Vector{Float64}
    resource::Vector{Float64}
    cooperators::Vector{Float64}
    harvest::Vector{Float64}
    payoff_cooperator::Vector{Float64}
    payoff_defector::Vector{Float64}
    ostracism::Vector{Float64}
    model::OstromCPRModel
end

"""
    simulate_cpr(model::OstromCPRModel; tspan = (0.0, 200.0), dt = 0.05,
                 u0 = model.initial_state) -> CPRSimulation

Integrate an [`OstromCPRModel`](@ref) over `tspan` using built-in fixed-step 4th-order
Runge–Kutta (RK4) with no external ODE-solver dependency.
"""
function simulate_cpr(
        model::OstromCPRModel; tspan::Tuple{Real, Real} = (0.0, 200.0),
        dt::Real = 0.05, u0::AbstractVector{<:Real} = model.initial_state
    )
    t0, tf = Float64(tspan[1]), Float64(tspan[2])
    tf > t0 || throw(ArgumentError("tspan must satisfy t1 > t0, got $tspan"))
    dt > 0 || throw(ArgumentError("dt must be positive, got $dt"))
    length(u0) == 2 || throw(ArgumentError("u0 must have length 2, got $(length(u0))"))
    u = Float64[max(0.0, Float64(u0[1])), clamp(Float64(u0[2]), 0.0, 1.0)]

    n_steps = max(1, ceil(Int, (tf - t0) / Float64(dt)))
    h = (tf - t0) / n_steps

    times = Vector{Float64}(undef, n_steps + 1)
    res = Vector{Float64}(undef, n_steps + 1)
    coop = Vector{Float64}(undef, n_steps + 1)
    harv = Vector{Float64}(undef, n_steps + 1)
    pc = Vector{Float64}(undef, n_steps + 1)
    pd = Vector{Float64}(undef, n_steps + 1)
    ost = Vector{Float64}(undef, n_steps + 1)

    for k in 0:n_steps
        t = k == n_steps ? tf : t0 + k * h
        p = cpr_payoffs(model, u[1], u[2])
        times[k + 1] = t
        res[k + 1] = u[1]
        coop[k + 1] = u[2]
        harv[k + 1] = p.harvest
        pc[k + 1] = p.cooperator
        pd[k + 1] = p.defector
        ost[k + 1] = p.ostracism
        k == n_steps && break

        k1 = cpr_rhs(model, u, t)
        u2 = Float64[
            max(0.0, u[1] + 0.5 * h * k1[1]),
            clamp(u[2] + 0.5 * h * k1[2], 0.0, 1.0),
        ]
        k2 = cpr_rhs(model, u2, t + 0.5 * h)
        u3 = Float64[
            max(0.0, u[1] + 0.5 * h * k2[1]),
            clamp(u[2] + 0.5 * h * k2[2], 0.0, 1.0),
        ]
        k3 = cpr_rhs(model, u3, t + 0.5 * h)
        u4 = Float64[
            max(0.0, u[1] + h * k3[1]),
            clamp(u[2] + h * k3[2], 0.0, 1.0),
        ]
        k4 = cpr_rhs(model, u4, t + h)
        u = Float64[
            max(
                0.0,
                u[1] + (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            ),
            clamp(
                u[2] + (h / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
                0.0, 1.0
            ),
        ]
    end

    return CPRSimulation(times, res, coop, harv, pc, pd, ost, model)
end

"""
    CPREquilibrium

Immutable equilibrium branch of an [`OstromCPRModel`](@ref) returned by
[`cpr_equilibria`](@ref). Fields:

- `state`: equilibrium vector `[R*, f_c*]`.
- `regime`: `:full_cooperation`, `:full_defection`, `:interior`, or `:collapsed`.
- `eigenvalues`: `Vector{ComplexF64}` eigenvalues of [`cpr_jacobian`](@ref) at `state`.
- `is_stable`: `true` iff `spectral_abscissa < -1e-9`.
- `spectral_abscissa`: `maximum(real, eigenvalues)`.
"""
struct CPREquilibrium
    state::Vector{Float64}
    regime::Symbol
    eigenvalues::Vector{ComplexF64}
    is_stable::Bool
    spectral_abscissa::Float64
end

function _resource_nullcline(model::OstromCPRModel, fc::Float64)
    E = model.n_users * (fc * model.e_c + (1.0 - fc) * model.e_d)
    R = model.K * (1.0 - model.q * (E^model.alpha) / model.r)
    return max(0.0, R)
end

function _make_cpr_eq(model::OstromCPRModel, R::Float64, fc::Float64, regime::Symbol)
    u = Float64[R, fc]
    J = cpr_jacobian(model, u)
    ev = ComplexF64.(eigvals(J))
    sa = maximum(real, ev)
    return CPREquilibrium(u, regime, ev, sa < -1.0e-9, sa)
end

function _bisect_cpr_root(
        model::OstromCPRModel, a::Float64, b::Float64, fa::Float64,
        tol::Float64
    )
    lo, hi = a, b
    flo = fa
    for _ in 1:100
        mid = 0.5 * (lo + hi)
        (hi - lo) <= tol && return mid
        Rm = _resource_nullcline(model, mid)
        fm = cpr_payoffs(model, Rm, mid).payoff_diff
        if abs(fm) <= tol
            return mid
        end
        if (flo > 0.0 && fm > 0.0) || (flo < 0.0 && fm < 0.0)
            lo = mid
            flo = fm
        else
            hi = mid
        end
    end
    return 0.5 * (lo + hi)
end

function _has_nearby_eq(eqs::Vector{CPREquilibrium}, Rs::Float64, fc_star::Float64)
    for e in eqs
        if max(abs(e.state[1] - Rs), abs(e.state[2] - fc_star)) <= 1.0e-6
            return true
        end
    end
    return false
end

"""
    cpr_equilibria(model::OstromCPRModel; n_grid = 250, tol = 1e-11) -> Vector{CPREquilibrium}

Enumerate every boundary (`f_c = 0`, `f_c = 1`, `R = 0`) and interior (`0 < f_c < 1`,
`R > 0`) equilibrium of `model`, together with exact analytical Jacobian eigenvalues and
local asymptotic stability flags.
"""
function cpr_equilibria(model::OstromCPRModel; n_grid::Integer = 250, tol::Real = 1.0e-11)
    n_grid >= 10 || throw(ArgumentError("n_grid must be >= 10, got $n_grid"))
    tol > 0 || throw(ArgumentError("tol must be positive, got $tol"))
    tf = Float64(tol)
    eqs = CPREquilibrium[]

    # 1. Collapsed boundary equilibria (R = 0)
    push!(eqs, _make_cpr_eq(model, 0.0, 0.0, :collapsed))
    push!(eqs, _make_cpr_eq(model, 0.0, 1.0, :collapsed))

    # 2. Positive-resource boundary equilibria (fc = 0 and fc = 1)
    R0 = _resource_nullcline(model, 0.0)
    if R0 > 1.0e-12
        push!(eqs, _make_cpr_eq(model, R0, 0.0, :full_defection))
    end
    R1 = _resource_nullcline(model, 1.0)
    if R1 > 1.0e-12
        push!(eqs, _make_cpr_eq(model, R1, 1.0, :full_cooperation))
    end

    # 3. Interior equilibria (0 < fc < 1) along positive resource nullcline R*(fc)
    grid = range(1.0e-6, 1.0 - 1.0e-6; length = Int(n_grid))
    f_prev = cpr_payoffs(model, _resource_nullcline(model, grid[1]), grid[1]).payoff_diff
    for k in 2:length(grid)
        fc_k = grid[k]
        R_k = _resource_nullcline(model, fc_k)
        f_curr = cpr_payoffs(model, R_k, fc_k).payoff_diff
        if f_prev == 0.0
            fc_star = grid[k - 1]
            Rs = _resource_nullcline(model, fc_star)
            if Rs > 1.0e-12 && !_has_nearby_eq(eqs, Rs, fc_star)
                push!(eqs, _make_cpr_eq(model, Rs, fc_star, :interior))
            end
        elseif (f_prev < 0.0 && f_curr > 0.0) || (f_prev > 0.0 && f_curr < 0.0)
            fc_star = _bisect_cpr_root(model, grid[k - 1], fc_k, f_prev, tf)
            Rs = _resource_nullcline(model, fc_star)
            if Rs > 1.0e-12 && !_has_nearby_eq(eqs, Rs, fc_star)
                push!(eqs, _make_cpr_eq(model, Rs, fc_star, :interior))
            end
        end
        f_prev = f_curr
    end
    return eqs
end

"""
    CPRHysteresisCurve

Forward and backward continuation branches over social ostracism strength returned by
[`cpr_hysteresis`](@ref). Fields:

- `parameter`: swept parameter name (`:ostracism_max`).
- `values`: sorted parameter grid `ω_max`.
- `forward_resource`, `forward_cooperators`: steady-state branch when ramping `ω_max`
  upward from a low-cooperation initial regime.
- `backward_resource`, `backward_cooperators`: steady-state branch when ramping `ω_max`
  downward from a high-cooperation initial regime.
- `bistable_mask`: `BitVector` flagging parameter values where forward and backward
  branches converge to distinct attractors (`|fc_back - fc_fwd| > 0.05`).
"""
struct CPRHysteresisCurve
    parameter::Symbol
    values::Vector{Float64}
    forward_resource::Vector{Float64}
    forward_cooperators::Vector{Float64}
    backward_resource::Vector{Float64}
    backward_cooperators::Vector{Float64}
    bistable_mask::BitVector
end

function _with_ostracism(model::OstromCPRModel, omax::Float64, u0::Vector{Float64})
    return OstromCPRModel(;
        r = model.r, K = model.K, n_users = model.n_users, e_c = model.e_c,
        e_d = model.e_d, alpha = model.alpha, q = model.q, price = model.price,
        wage = model.wage, ostracism_max = omax,
        ostracism_steepness = model.ostracism_steepness,
        ostracism_threshold = model.ostracism_threshold,
        adaptation_rate = model.adaptation_rate, initial_state = u0
    )
end

"""
    cpr_hysteresis(model::OstromCPRModel, ostracism_grid;
                   tspan = (0.0, 250.0), dt = 0.05,
                   low_fc = 0.05, high_fc = 0.95) -> CPRHysteresisCurve

Compute the tipping and hysteresis diagram of `model` as `ostracism_max` sweeps upward
(`forward_*`, starting from low cooperation `low_fc`) and downward (`backward_*`, starting
from high cooperation `high_fc`), flagging the bistable parameter window in
`bistable_mask`.
"""
function cpr_hysteresis(
        model::OstromCPRModel, ostracism_grid::AbstractVector{<:Real};
        tspan::Tuple{Real, Real} = (0.0, 250.0), dt::Real = 0.05,
        low_fc::Real = 0.05, high_fc::Real = 0.95
    )
    vals = sort(Float64.(ostracism_grid))
    m = length(vals)
    m >= 2 || throw(ArgumentError("ostracism_grid must have at least 2 points"))
    all(v -> isfinite(v) && v >= 0.0, vals) ||
        throw(ArgumentError("ostracism_grid entries must be finite and nonnegative"))
    (0.0 < low_fc < 1.0 && 0.0 < high_fc < 1.0) ||
        throw(ArgumentError("low_fc and high_fc must lie strictly in (0, 1)"))

    fwd_R = Vector{Float64}(undef, m)
    fwd_fc = Vector{Float64}(undef, m)
    bwd_R = Vector{Float64}(undef, m)
    bwd_fc = Vector{Float64}(undef, m)

    # Forward continuation (low-cooperation start -> increasing ostracism)
    u_fwd = Float64[max(1.0, _resource_nullcline(model, Float64(low_fc))), Float64(low_fc)]
    for k in 1:m
        # Keep a tiny interior perturbation so an unstable boundary can be escaped
        u_start = Float64[max(1.0e-3, u_fwd[1]), clamp(u_fwd[2], 0.01, 0.99)]
        mk = _with_ostracism(model, vals[k], u_start)
        sim = simulate_cpr(mk; tspan, dt, u0 = u_start)
        u_fwd = Float64[sim.resource[end], sim.cooperators[end]]
        fwd_R[k] = u_fwd[1]
        fwd_fc[k] = u_fwd[2]
    end

    # Backward continuation (high-cooperation start -> decreasing ostracism)
    u_bwd = Float64[
        max(1.0, _resource_nullcline(model, Float64(high_fc))),
        Float64(high_fc),
    ]
    for k in m:-1:1
        u_start = Float64[max(1.0e-3, u_bwd[1]), clamp(u_bwd[2], 0.01, 0.99)]
        mk = _with_ostracism(model, vals[k], u_start)
        sim = simulate_cpr(mk; tspan, dt, u0 = u_start)
        u_bwd = Float64[sim.resource[end], sim.cooperators[end]]
        bwd_R[k] = u_bwd[1]
        bwd_fc[k] = u_bwd[2]
    end

    bistable = BitVector(abs(bwd_fc[k] - fwd_fc[k]) > 0.05 for k in 1:m)
    return CPRHysteresisCurve(:ostracism_max, vals, fwd_R, fwd_fc, bwd_R, bwd_fc, bistable)
end
