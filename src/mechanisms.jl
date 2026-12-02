# Conservation mechanism design:
# 1. Exact Vickrey–Clarke–Groves (VCG) dominant-strategy truthful reverse conservation auction.
# 2. Discriminatory (pay-as-bid) reverse conservation auctions (BCR greedy & exact MILP).
# 3. Principal–agent adverse-selection PES screening menu (Ferraro 2008; Laffont–Tirole).
# 4. No-Net-Loss biodiversity offset ratio multiplier (Moilanen et al. 2009; Bull et al. 2013).

"""
    ConservationBid(landowner, true_cost, bid, benefit; area = 1.0)
    ConservationBid(; landowner, true_cost, bid = true_cost, benefit, area = 1.0)

Immutable landowner bid in a conservation reverse auction or Payment for Ecosystem Services
(PES) procurement programme:

- `landowner`: unique identifier (`Symbol`).
- `true_cost`: landowner's private opportunity cost `c_i ≥ 0`.
- `bid`: reported bid `b_i ≥ 0` submitted to the conservation agency.
- `benefit`: ecological / biodiversity benefit score `e_i > 0` (for example Habitat Hectares
  or BushTender Biodiversity Benefits Index).
- `area`: enrolled parcel area `> 0` (default `1.0`).
"""
struct ConservationBid
    landowner::Symbol
    true_cost::Float64
    bid::Float64
    benefit::Float64
    area::Float64
    function ConservationBid(
            landowner::Union{Symbol, AbstractString}, true_cost::Real,
            bid::Real, benefit::Real; area::Real = 1.0
        )
        cf = Float64(true_cost)
        bf = Float64(bid)
        ef = Float64(benefit)
        af = Float64(area)
        (isfinite(cf) && cf >= 0.0) ||
            throw(ArgumentError("true_cost must be finite and nonnegative, got $true_cost"))
        (isfinite(bf) && bf >= 0.0) ||
            throw(ArgumentError("bid must be finite and nonnegative, got $bid"))
        (isfinite(ef) && ef > 0.0) ||
            throw(ArgumentError("benefit must be finite and positive, got $benefit"))
        (isfinite(af) && af > 0.0) ||
            throw(ArgumentError("area must be finite and positive, got $area"))
        return new(Symbol(landowner), cf, bf, ef, af)
    end
end

function ConservationBid(;
        landowner::Union{Symbol, AbstractString}, true_cost::Real,
        bid::Real = true_cost, benefit::Real, area::Real = 1.0
    )
    return ConservationBid(landowner, true_cost, bid, benefit; area)
end

"""
    AuctionResult

Immutable outcome of [`reverse_auction_vcg`](@ref) or
[`reverse_auction_discriminatory`](@ref). Fields:

- `mechanism`: `:vcg_target`, `:vcg_welfare`, `:discriminatory_bcr`, or `:discriminatory_milp`.
- `selected`: `BitVector` indicating winning bids.
- `winners`: `Vector{Symbol}` of winning landowner names.
- `payments`: `Vector{Float64}` of conservation transfers paid to each bidder (`0.0` for
  non-winners).
- `total_payment`: agency expenditure `sum(payments)`.
- `total_benefit`: procured ecological benefit `∑_i e_i x_i`.
- `total_true_cost`: true social opportunity cost `∑_i c_i x_i`.
- `landowner_surplus`: quasi-linear landowner payoff `p_i - c_i x_i` for each bidder.
- `information_rent`: total rent paid above true opportunity cost `total_payment - total_true_cost`.
- `bids`: defensive copy of the input `Vector{ConservationBid}`.
"""
struct AuctionResult
    mechanism::Symbol
    selected::BitVector
    winners::Vector{Symbol}
    payments::Vector{Float64}
    total_payment::Float64
    total_benefit::Float64
    total_true_cost::Float64
    landowner_surplus::Vector{Float64}
    information_rent::Float64
    bids::Vector{ConservationBid}
end

function _validate_bids(bids::AbstractVector{ConservationBid})
    isempty(bids) && throw(ArgumentError("bids must not be empty"))
    nms = Symbol[b.landowner for b in bids]
    allunique(nms) || throw(ArgumentError("landowner identifiers in bids must be unique"))
    return collect(ConservationBid, bids)
end

function _build_auction_result(
        mechanism::Symbol, bids::Vector{ConservationBid},
        selected::BitVector, payments::Vector{Float64}
    )
    n = length(bids)
    winners = Symbol[bids[i].landowner for i in 1:n if selected[i]]
    tot_pay = sum(payments)
    tot_ben = sum(selected[i] ? bids[i].benefit : 0.0 for i in 1:n)
    tot_cost = sum(selected[i] ? bids[i].true_cost : 0.0 for i in 1:n)
    surplus = Float64[payments[i] - (selected[i] ? bids[i].true_cost : 0.0) for i in 1:n]
    return AuctionResult(
        mechanism, selected, winners, payments, tot_pay, tot_ben, tot_cost,
        surplus, sum(surplus), copy(bids)
    )
end

function _scalar_objective_value(jm::JuMP.Model)
    val = JuMP.objective_value(jm)
    val isa Real ||
        throw(MechanismError("expected scalar MILP objective value"; reason = :solver_error))
    return Float64(val)
end

function _solve_vcg_target_milp(
        bids::Vector{ConservationBid}, target::Float64,
        exclude::Int, reserve_cost::Union{Nothing, Float64},
        optimizer, silent::Bool
    )
    n = length(bids)
    jm = JuMP.Model(optimizer)
    silent && JuMP.set_silent(jm)
    xv = JuMP.@variable(jm, [1:n], Bin)
    if exclude > 0
        JuMP.fix(xv[exclude], 0.0; force = true)
    end
    obj = JuMP.AffExpr(0.0)
    ben = JuMP.AffExpr(0.0)
    for i in 1:n
        JuMP.add_to_expression!(obj, bids[i].bid, xv[i])
        JuMP.add_to_expression!(ben, bids[i].benefit, xv[i])
    end
    if reserve_cost !== nothing
        zv = JuMP.@variable(jm, binary = true)
        JuMP.add_to_expression!(obj, reserve_cost, zv)
        JuMP.add_to_expression!(ben, target, zv)
    end
    JuMP.@constraint(jm, ben >= target)
    JuMP.@objective(jm, Min, obj)
    JuMP.optimize!(jm)
    ts = JuMP.termination_status(jm)
    if ts != JuMP.OPTIMAL && ts != JuMP.LOCALLY_SOLVED
        return nothing
    end
    sel = BitVector(undef, n)
    for i in 1:n
        sel[i] = JuMP.value(xv[i]) >= 0.5
    end
    return (; obj_val = _scalar_objective_value(jm), selected = sel)
end

function _solve_vcg_welfare_milp(
        bids::Vector{ConservationBid}, lambda::Float64,
        exclude::Int, max_winners::Union{Nothing, Int},
        optimizer, silent::Bool
    )
    n = length(bids)
    jm = JuMP.Model(optimizer)
    silent && JuMP.set_silent(jm)
    xv = JuMP.@variable(jm, [1:n], Bin)
    if exclude > 0
        JuMP.fix(xv[exclude], 0.0; force = true)
    end
    if max_winners !== nothing
        cnt = JuMP.AffExpr(0.0)
        for i in 1:n
            JuMP.add_to_expression!(cnt, 1.0, xv[i])
        end
        JuMP.@constraint(jm, cnt <= max_winners)
    end
    obj = JuMP.AffExpr(0.0)
    for i in 1:n
        JuMP.add_to_expression!(obj, lambda * bids[i].benefit - bids[i].bid, xv[i])
    end
    JuMP.@objective(jm, Max, obj)
    JuMP.optimize!(jm)
    ts = JuMP.termination_status(jm)
    if ts != JuMP.OPTIMAL && ts != JuMP.LOCALLY_SOLVED
        return nothing
    end
    sel = BitVector(undef, n)
    for i in 1:n
        sel[i] = JuMP.value(xv[i]) >= 0.5
    end
    return (; obj_val = _scalar_objective_value(jm), selected = sel)
end

"""
    reverse_auction_vcg(bids, target_or_value; optimizer, mode = :target,
                        reserve_cost = nothing, max_winners = nothing,
                        silent = true) -> AuctionResult

Solve a dominant-strategy incentive-compatible **Vickrey–Clarke–Groves (VCG)** reverse
conservation auction using solver-agnostic `JuMP` MILP winner determination and exact
Clarke pivot payments.

- `mode = :target` (default): procure ecological benefit `∑ e_i x_i ≥ target_or_value` at
  minimum reported bid cost `W*(b) = min ∑ b_i x_i`. Each winner receives the exact Clarke
  pivot payment `p_i = W*_{-i} - ∑_{j ≠ i} b_j x*_j = b_i + (W*_{-i} - W*) ≥ b_i`. If
  excluding a winner makes the target infeasible and `reserve_cost === nothing`, throws
  [`MechanismError`](@ref) (`reason = :pivotal_monopolist`); supplying a finite outside-
  option `reserve_cost` caps payments while preserving exact dominant-strategy truthfulness.
- `mode = :welfare`: maximise social welfare `∑ (λ e_i - b_i) x_i` with marginal benefit
  valuation `λ = target_or_value > 0` (and optional cardinality cap `max_winners`). Each
  winner receives `p_i = b_i + (W* - W*_{-i}) ≥ b_i`.

Under both modes, truthful bidding `b_i = c_i` is a weakly dominant strategy for every
landowner regardless of rival bids.
"""
function reverse_auction_vcg(
        bids::AbstractVector{ConservationBid}, target_or_value::Real;
        optimizer = nothing, mode::Symbol = :target,
        reserve_cost::Union{Nothing, Real} = nothing,
        max_winners::Union{Nothing, Integer} = nothing,
        silent::Bool = true
    )
    optimizer === nothing &&
        throw(ArgumentError("reverse_auction_vcg requires a JuMP MILP `optimizer` (for example `optimizer = HiGHS.Optimizer`)"))
    bv = _validate_bids(bids)
    n = length(bv)
    val = Float64(target_or_value)
    (isfinite(val) && val > 0.0) ||
        throw(ArgumentError("target_or_value must be finite and positive, got $target_or_value"))

    if mode === :target
        rc = reserve_cost === nothing ? nothing : Float64(reserve_cost)
        if rc !== nothing && (!isfinite(rc) || rc <= 0.0)
            throw(ArgumentError("reserve_cost must be finite and positive, got $reserve_cost"))
        end
        master = _solve_vcg_target_milp(bv, val, 0, rc, optimizer, silent)
        master === nothing &&
            throw(
            MechanismError(
                "conservation target $val is infeasible across all bids (total available benefit = $(sum(b.benefit for b in bv)))";
                reason = :infeasible_target
            )
        )
        sel = master.selected
        w_star = master.obj_val
        payments = zeros(Float64, n)
        for i in 1:n
            sel[i] || continue
            sub = _solve_vcg_target_milp(bv, val, i, rc, optimizer, silent)
            if sub === nothing
                throw(
                    MechanismError(
                        "landowner :$(bv[i].landowner) is a pivotal monopolist: target $val cannot be satisfied without them; specify `reserve_cost` to cap Clarke pivot payments";
                        reason = :pivotal_monopolist
                    )
                )
            end
            # p_i = W*_{-i} - (W* - b_i) = b_i + (W*_{-i} - W*)
            payments[i] = max(bv[i].bid, bv[i].bid + (sub.obj_val - w_star))
        end
        return _build_auction_result(:vcg_target, bv, sel, payments)
    elseif mode === :welfare
        mw = max_winners === nothing ? nothing : Int(max_winners)
        if mw !== nothing && mw < 1
            throw(ArgumentError("max_winners must be >= 1, got $max_winners"))
        end
        master = _solve_vcg_welfare_milp(bv, val, 0, mw, optimizer, silent)
        master === nothing &&
            throw(
            MechanismError(
                "VCG welfare winner-determination MILP failed to solve";
                reason = :infeasible_welfare
            )
        )
        sel = master.selected
        w_star = master.obj_val
        payments = zeros(Float64, n)
        for i in 1:n
            sel[i] || continue
            sub = _solve_vcg_welfare_milp(bv, val, i, mw, optimizer, silent)
            sub === nothing &&
                throw(
                MechanismError(
                    "VCG welfare exclusion MILP failed for :$(bv[i].landowner)";
                    reason = :infeasible_welfare
                )
            )
            # p_i = b_i + (W* - W*_{-i})
            payments[i] = max(bv[i].bid, bv[i].bid + (w_star - sub.obj_val))
        end
        return _build_auction_result(:vcg_welfare, bv, sel, payments)
    end
    return throw(ArgumentError("mode must be :target or :welfare, got :$mode"))
end

"""
    reverse_auction_discriminatory(bids, budget; mode = :benefit_cost_ratio,
                                   optimizer = nothing, silent = true) -> AuctionResult

Solve a pay-as-bid (discriminatory) reverse conservation auction under fixed agency
`budget > 0` (following the Australian BushTender design of Stoneham et al. 2003):

- `mode = :benefit_cost_ratio` (default, no external solver required): greedily enrols
  parcels in descending order of benefit-per-dollar `e_i / b_i` while remaining budget
  permits, paying each winner their submitted bid `p_i = b_i`.
- `mode = :milp` (requires `optimizer`): solves the exact 0–1 knapsack MILP
  `max ∑ e_i x_i` s.t. `∑ b_i x_i ≤ budget`, paying each winner `p_i = b_i`.
"""
function reverse_auction_discriminatory(
        bids::AbstractVector{ConservationBid}, budget::Real;
        mode::Symbol = :benefit_cost_ratio, optimizer = nothing,
        silent::Bool = true
    )
    bv = _validate_bids(bids)
    n = length(bv)
    B = Float64(budget)
    (isfinite(B) && B >= 0.0) ||
        throw(ArgumentError("budget must be finite and nonnegative, got $budget"))

    if mode === :benefit_cost_ratio
        order = sort(
            collect(1:n);
            by = i -> (
                bv[i].bid == 0.0 ? -Inf : -(bv[i].benefit / bv[i].bid),
                bv[i].bid, i,
            )
        )
        sel = falses(n)
        payments = zeros(Float64, n)
        spent = 0.0
        for i in order
            if spent + bv[i].bid <= B + 1.0e-12
                sel[i] = true
                payments[i] = bv[i].bid
                spent += bv[i].bid
            end
        end
        return _build_auction_result(:discriminatory_bcr, bv, sel, payments)
    elseif mode === :milp
        optimizer === nothing &&
            throw(ArgumentError("reverse_auction_discriminatory with mode = :milp requires a JuMP MILP `optimizer`"))
        jm = JuMP.Model(optimizer)
        silent && JuMP.set_silent(jm)
        xv = JuMP.@variable(jm, [1:n], Bin)
        spend_expr = JuMP.AffExpr(0.0)
        obj_expr = JuMP.AffExpr(0.0)
        for i in 1:n
            JuMP.add_to_expression!(spend_expr, bv[i].bid, xv[i])
            JuMP.add_to_expression!(obj_expr, bv[i].benefit, xv[i])
        end
        JuMP.@constraint(jm, spend_expr <= B)
        JuMP.@objective(jm, Max, obj_expr)
        JuMP.optimize!(jm)
        ts = JuMP.termination_status(jm)
        (ts == JuMP.OPTIMAL || ts == JuMP.LOCALLY_SOLVED) ||
            throw(
            MechanismError(
                "discriminatory MILP failed to solve (status: $ts)";
                reason = :milp_failed
            )
        )
        sel = BitVector(undef, n)
        payments = Vector{Float64}(undef, n)
        for i in 1:n
            sel[i] = JuMP.value(xv[i]) >= 0.5
            payments[i] = sel[i] ? bv[i].bid : 0.0
        end
        return _build_auction_result(:discriminatory_milp, bv, sel, payments)
    end
    return throw(ArgumentError("mode must be :benefit_cost_ratio or :milp, got :$mode"))
end

# ------------------------------------------------------------------------------
# Principal–Agent Adverse-Selection PES Contract Design (Ferraro 2008)
# ------------------------------------------------------------------------------

"""
    PESContractMenu

Optimal second-best screening menu returned by [`pes_contract_design`](@ref) for a
two-type adverse-selection Payment for Ecosystem Services (PES) programme. Fields:

- `low_cost_effort`, `high_cost_effort`: contracted conservation efforts `(q_L*, q_H*)`
  (`q_L* = q_L^FB`, `q_H* < q_H^FB`).
- `low_cost_transfer`, `high_cost_transfer`: optimal PES payments `(t_L*, t_H*)`.
- `low_cost_rent`, `high_cost_rent`: equilibrium landowner information rents
  `(U_L* > 0, U_H* = 0)`.
- `regulator_welfare`: expected regulator net welfare under asymmetric information.
- `first_best_efforts`: full-information benchmark efforts `(q_L^FB, q_H^FB)`.
- `first_best_welfare`: expected regulator welfare under symmetric information.
- `efficiency_distortion`: welfare loss `first_best_welfare - regulator_welfare ≥ 0`
  (agency cost of hidden opportunity costs).
- `ic_low_slack`, `ic_high_slack`, `ir_low_slack`, `ir_high_slack`: verification slacks of
  all four incentive-compatibility and individual-rationality constraints (`≥ 0`).
"""
struct PESContractMenu
    low_cost_effort::Float64
    high_cost_effort::Float64
    low_cost_transfer::Float64
    high_cost_transfer::Float64
    low_cost_rent::Float64
    high_cost_rent::Float64
    regulator_welfare::Float64
    first_best_efforts::Tuple{Float64, Float64}
    first_best_welfare::Float64
    efficiency_distortion::Float64
    ic_low_slack::Float64
    ic_high_slack::Float64
    ir_low_slack::Float64
    ir_high_slack::Float64
end

"""
    pes_contract_design(; benefit_value, low_cost, high_cost, prob_low,
                        cost_convexity = 2.0) -> PESContractMenu

Solve the two-type Laffont–Tirole / **Ferraro (2008)** principal–agent screening problem
for Payment for Ecosystem Services (PES) contracts under asymmetric information about
landowner opportunity costs `θ ∈ {θ_L, θ_H}` (`0 < θ_L < θ_H`).

Conservation effort `q ≥ 0` generates regulator value `v * q` (`v = benefit_value`) at
private landowner cost `C(q, θ) = (θ / γ) * q^γ` (`γ = cost_convexity > 1`), with prior
probability `ν = prob_low ∈ (0, 1)` of a low-cost landowner.

The optimal separating menu exhibits **no distortion at the top** (`q_L* = q_L^FB`),
**downward distortion of high-cost effort** to limit low-cost information rent
(`q_H* = (v / (θ_H + (ν / (1 - ν))(θ_H - θ_L)))^(1 / (γ - 1)) < q_H^FB`), zero rent for
high-cost landowners (`U_H* = 0`), and strictly positive information rent `U_L* > 0` for
low-cost landowners.
"""
function pes_contract_design(;
        benefit_value::Real, low_cost::Real, high_cost::Real,
        prob_low::Real, cost_convexity::Real = 2.0
    )
    v = Float64(benefit_value)
    θL = Float64(low_cost)
    θH = Float64(high_cost)
    ν = Float64(prob_low)
    γ = Float64(cost_convexity)

    (isfinite(v) && v > 0.0) ||
        throw(ArgumentError("benefit_value must be finite and positive, got $benefit_value"))
    (isfinite(θL) && θL > 0.0) ||
        throw(ArgumentError("low_cost must be finite and positive, got $low_cost"))
    (isfinite(θH) && θH > θL) ||
        throw(ArgumentError("high_cost ($high_cost) must strictly exceed low_cost ($low_cost)"))
    (isfinite(ν) && 0.0 < ν < 1.0) ||
        throw(ArgumentError("prob_low must lie strictly in (0, 1), got $prob_low"))
    (isfinite(γ) && γ > 1.0) ||
        throw(ArgumentError("cost_convexity must be > 1 for strictly convex costs, got $cost_convexity"))

    inv_gm1 = 1.0 / (γ - 1.0)
    # First-best efforts and welfare
    qL_fb = (v / θL)^inv_gm1
    qH_fb = (v / θH)^inv_gm1
    c_fn(q, θ) = (θ / γ) * (q^γ)
    w_fb = ν * (v * qL_fb - c_fn(qL_fb, θL)) + (1.0 - ν) * (v * qH_fb - c_fn(qH_fb, θH))

    # Second-best separating menu (virtual cost for high-cost type)
    θH_virt = θH + (ν / (1.0 - ν)) * (θH - θL)
    qL = qL_fb
    qH = (v / θH_virt)^inv_gm1

    tH = c_fn(qH, θH)
    rent_L = ((θH - θL) / γ) * (qH^γ)
    tL = c_fn(qL, θL) + rent_L
    rent_H = tH - c_fn(qH, θH)

    w_sb = ν * (v * qL - tL) + (1.0 - ν) * (v * qH - tH)

    # Verify IC and IR slacks (all must be >= 0)
    ic_L = (tL - c_fn(qL, θL)) - (tH - c_fn(qH, θL))
    ic_H = (tH - c_fn(qH, θH)) - (tL - c_fn(qL, θH))
    ir_L = tL - c_fn(qL, θL)
    ir_H = tH - c_fn(qH, θH)

    return PESContractMenu(
        qL, qH, tL, tH, rent_L, rent_H, w_sb, (qL_fb, qH_fb), w_fb,
        w_fb - w_sb, ic_L, ic_H, ir_L, ir_H
    )
end

# ------------------------------------------------------------------------------
# Biodiversity Offset Ratio Multiplier (Moilanen et al. 2009; Bull et al. 2013)
# ------------------------------------------------------------------------------

"""
    BiodiversityOffsetResult

Immutable result returned by [`biodiversity_offset_ratio`](@ref). Fields:

- `impact_units`: biodiversity / habitat units lost to development.
- `like_for_like_ratio`: habitat equivalence multiplier `r_eq > 0`.
- `time_lag_multiplier`: temporal discounting factor for restoration maturation delay.
- `uncertainty_multiplier`: leakage / estimation uncertainty buffer `≥ 1`.
- `failure_risk_multiplier`: restoration failure compensation `1 / (1 - p_f)`.
- `composite_ratio`: total offset multiplier `r_eq * m_lag * m_unc * m_fail`.
- `required_offset_units`: `impact_units * composite_ratio`.
"""
struct BiodiversityOffsetResult
    impact_units::Float64
    like_for_like_ratio::Float64
    time_lag_multiplier::Float64
    uncertainty_multiplier::Float64
    failure_risk_multiplier::Float64
    composite_ratio::Float64
    required_offset_units::Float64
end

"""
    biodiversity_offset_ratio(impact_units; equivalence_ratio = 1.0, time_lag = 0.0,
                              discount_rate = 0.03, failure_prob = 0.0,
                              uncertainty_factor = 1.0,
                              compounding = :discrete) -> BiodiversityOffsetResult

Compute the composite No-Net-Loss biodiversity offset ratio and required offset area/units
following **Moilanen et al. (2009)** and **Bull et al. (2013)**:

```math
R_{\\text{offset}} = r_{\\text{eq}} \\cdot m_{\\text{lag}}(T, \\delta) \\cdot
\\frac{1}{1 - p_f} \\cdot m_{\\text{unc}},
```

where `m_lag = (1 + δ)^T` (`compounding = :discrete`, default) or `exp(δ T)`
(`compounding = :continuous`) accounts for restoration maturation delay `T = time_lag` at
ecological discount rate `δ = discount_rate`.
"""
function biodiversity_offset_ratio(
        impact_units::Real; equivalence_ratio::Real = 1.0,
        time_lag::Real = 0.0, discount_rate::Real = 0.03,
        failure_prob::Real = 0.0, uncertainty_factor::Real = 1.0,
        compounding::Symbol = :discrete
    )
    imp = Float64(impact_units)
    req = Float64(equivalence_ratio)
    tl = Float64(time_lag)
    dr = Float64(discount_rate)
    pf = Float64(failure_prob)
    uf = Float64(uncertainty_factor)

    (isfinite(imp) && imp > 0.0) ||
        throw(ArgumentError("impact_units must be finite and positive, got $impact_units"))
    (isfinite(req) && req > 0.0) ||
        throw(ArgumentError("equivalence_ratio must be finite and positive, got $equivalence_ratio"))
    (isfinite(tl) && tl >= 0.0) ||
        throw(ArgumentError("time_lag must be finite and nonnegative, got $time_lag"))
    (isfinite(dr) && dr >= 0.0) ||
        throw(ArgumentError("discount_rate must be finite and nonnegative, got $discount_rate"))
    (isfinite(pf) && 0.0 <= pf < 1.0) ||
        throw(ArgumentError("failure_prob must lie in [0, 1), got $failure_prob"))
    (isfinite(uf) && uf >= 1.0) ||
        throw(ArgumentError("uncertainty_factor must be >= 1.0, got $uncertainty_factor"))

    m_lag = if compounding === :discrete
        (1.0 + dr)^tl
    elseif compounding === :continuous
        exp(dr * tl)
    else
        throw(ArgumentError("compounding must be :discrete or :continuous, got :$compounding"))
    end
    m_fail = 1.0 / (1.0 - pf)
    ratio = req * m_lag * m_fail * uf
    return BiodiversityOffsetResult(imp, req, m_lag, uf, m_fail, ratio, imp * ratio)
end
