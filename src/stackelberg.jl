# Stackelberg leader–follower games (Conitzer & Sandholm 2006 multiple-LP Strong
# Stackelberg Equilibrium + pure-strategy enumeration) and Conservation Enforcement
# (green-security / ranger-patrol) games.

"""
    StackelbergGame(leader_payoff, follower_payoff;
                    leader_actions = nothing, follower_actions = nothing)
    StackelbergGame(game::BimatrixGame)

Immutable two-player leader–follower game in which the leader commits to a mixed strategy
`x ∈ Δ^{m-1}` over `m` leader actions and the follower observes `x` before choosing a best
response `j ∈ 1:n` maximising `(x' * follower_payoff)[j]`.
"""
struct StackelbergGame
    leader_payoff::Matrix{Float64}
    follower_payoff::Matrix{Float64}
    leader_actions::Vector{Symbol}
    follower_actions::Vector{Symbol}
    function StackelbergGame(leader_payoff::AbstractMatrix{<:Real},
                             follower_payoff::AbstractMatrix{<:Real};
                             leader_actions=nothing, follower_actions=nothing)
        size(leader_payoff) == size(follower_payoff) ||
            throw(ArgumentError("leader_payoff $(size(leader_payoff)) and follower_payoff $(size(follower_payoff)) must have identical dimensions"))
        m, n = size(leader_payoff)
        (m >= 1 && n >= 1) ||
            throw(ArgumentError("payoff matrices must be non-empty, got $(size(leader_payoff))"))
        UL = Matrix{Float64}(leader_payoff)
        UF = Matrix{Float64}(follower_payoff)
        all(isfinite, UL) || throw(ArgumentError("leader_payoff must be finite"))
        all(isfinite, UF) || throw(ArgumentError("follower_payoff must be finite"))
        la = _check_unique_symbols(leader_actions, "L", m, "leader_actions")
        fa = _check_unique_symbols(follower_actions, "F", n, "follower_actions")
        return new(UL, UF, la, fa)
    end
end

function StackelbergGame(g::BimatrixGame)
    return StackelbergGame(g.A, g.B; leader_actions=g.row_actions,
                           follower_actions=g.col_actions)
end

"""
    StackelbergSolution

Immutable Strong Stackelberg Equilibrium (SSE) solution returned by
[`solve_stackelberg`](@ref) or [`solve_stackelberg_pure`](@ref). Fields:

- `leader_strategy`: optimal leader mixed strategy `x ∈ Δ^{m-1}`.
- `follower_action`: index `j*` of the induced follower best response.
- `follower_action_name`: label of follower action `j*`.
- `leader_payoff`: leader expected utility `x' * U_L[:, j*]`.
- `follower_payoff`: follower expected utility `x' * U_F[:, j*]`.
- `is_pure`: `true` if the leader strategy places unit mass on a single action.
- `all_target_values`: optimal leader payoff achievable when inducing each follower action
  `j ∈ 1:n` (`-Inf` if follower action `j` cannot be made a best response).
- `leader_action`: index `i*` of the pure leader action when `is_pure == true`, or `nothing`
  for a genuinely mixed leader strategy.
- `leader_action_name`: label of leader action `i*` when `is_pure == true`, or `nothing`
  for a mixed leader strategy.
"""
struct StackelbergSolution
    leader_strategy::Vector{Float64}
    follower_action::Int
    follower_action_name::Symbol
    leader_payoff::Float64
    follower_payoff::Float64
    is_pure::Bool
    all_target_values::Vector{Float64}
    leader_action::Union{Nothing,Int}
    leader_action_name::Union{Nothing,Symbol}
end

function StackelbergSolution(leader_strategy::AbstractVector{<:Real},
                             follower_action::Integer,
                             follower_action_name::Symbol,
                             leader_payoff::Real,
                             follower_payoff::Real,
                             is_pure::Bool,
                             all_target_values::AbstractVector{<:Real})
    x = Float64.(leader_strategy)
    la = (is_pure && !isempty(x)) ? argmax(x) : nothing
    return StackelbergSolution(x, Int(follower_action), follower_action_name,
                               Float64(leader_payoff), Float64(follower_payoff), is_pure,
                               Float64.(all_target_values), la, nothing)
end

"""
    stackelberg_subproblem(game::StackelbergGame, target_j::Integer) -> JuMP.Model

Build the solver-agnostic Conitzer & Sandholm (2006) linear programme for inducing follower
action `target_j` as a best response while maximising leader expected utility:

```math
\\max_{x \\in \\Delta^{m-1}} \\; \\sum_{i=1}^m x_i U_L(i, j)
\\quad \\text{s.t.} \\quad
\\sum_{i=1}^m x_i \\bigl(U_F(i, j) - U_F(i, k)\\bigr) \\ge 0 \\quad \\forall k \\ne j.
```

The decision vector is registered as `model[:x]`. Attach any LP solver via
`JuMP.set_optimizer` or call [`solve_stackelberg`](@ref) directly.
"""
function stackelberg_subproblem(game::StackelbergGame, target_j::Integer)
    m, n = size(game.leader_payoff)
    (1 <= target_j <= n) ||
        throw(ArgumentError("target_j must lie in 1:$n, got $target_j"))
    j = Int(target_j)
    jm = JuMP.Model()
    x = JuMP.@variable(jm, x[1:m] >= 0.0)
    JuMP.@constraint(jm, sum(x[i] for i in 1:m) == 1.0)
    for k in 1:n
        k == j && continue
        expr = JuMP.AffExpr(0.0)
        for i in 1:m
            coeff = game.follower_payoff[i, j] - game.follower_payoff[i, k]
            coeff != 0.0 && JuMP.add_to_expression!(expr, coeff, x[i])
        end
        JuMP.@constraint(jm, expr >= 0.0)
    end
    obj = JuMP.AffExpr(0.0)
    for i in 1:m
        JuMP.add_to_expression!(obj, game.leader_payoff[i, j], x[i])
    end
    JuMP.@objective(jm, Max, obj)
    return jm
end

"""
    solve_stackelberg(game::StackelbergGame; optimizer, silent = true,
                      tol = 1e-9) -> StackelbergSolution

Compute the exact **Strong Stackelberg Equilibrium (SSE)** of `game` using the Conitzer &
Sandholm (2006) multiple-LP decomposition over follower pure best responses.

Because Strong Stackelberg tie-breaking assumes an indifferent follower breaks ties in
favour of the leader, the feasible region of each sub-LP is closed and the global optimum
is always attained. By optimality over all mixed strategies, the SSE leader payoff
satisfies `u_L^SSE ≥ u_L^NE` for every Nash equilibrium of `BimatrixGame(U_L, U_F)`.
"""
function solve_stackelberg(game::StackelbergGame; optimizer=nothing, silent::Bool=true,
                           tol::Real=1e-9)
    optimizer === nothing &&
        throw(ArgumentError("solve_stackelberg requires a JuMP LP `optimizer` (for example `optimizer = HiGHS.Optimizer`)"))
    tol >= 0 || throw(ArgumentError("tol must be nonnegative, got $tol"))
    m, n = size(game.leader_payoff)
    tf = Float64(tol)

    all_vals = fill(-Inf, n)
    best_j = 0
    best_x = Float64[]
    best_uL = -Inf
    best_uF = -Inf

    for j in 1:n
        jm = stackelberg_subproblem(game, j)
        JuMP.set_optimizer(jm, optimizer)
        silent && JuMP.set_silent(jm)
        JuMP.optimize!(jm)
        ts = JuMP.termination_status(jm)
        if ts == JuMP.OPTIMAL || ts == JuMP.LOCALLY_SOLVED
            x_raw = Float64[JuMP.value(jm[:x][i]) for i in 1:m]
            x_val = max.(0.0, x_raw)
            s = sum(x_val)
            s > 0.0 || continue
            x_val ./= s
            uL = dot(x_val, view(game.leader_payoff, :, j))
            uF = dot(x_val, view(game.follower_payoff, :, j))
            all_vals[j] = uL
            if (uL > best_uL + tf) || (abs(uL - best_uL) <= tf && uF > best_uF + tf)
                best_j = j
                best_x = x_val
                best_uL = uL
                best_uF = uF
            end
        end
    end

    best_j == 0 &&
        throw(EquilibriumError("no follower best-response sub-LP was feasible in solve_stackelberg";
                               solver=:solve_stackelberg))

    is_pure = maximum(best_x) >= 1.0 - max(tf, 1e-8)
    best_i = is_pure ? argmax(best_x) : nothing
    leader_name = best_i === nothing ? nothing : game.leader_actions[best_i]
    return StackelbergSolution(best_x, best_j, game.follower_actions[best_j], best_uL,
                               best_uF, is_pure, all_vals, best_i, leader_name)
end

"""
    solve_stackelberg_pure(game::StackelbergGame; tol = 1e-9) -> StackelbergSolution

Compute the exact **pure-strategy** Strong Stackelberg Equilibrium of `game` by enumerating
every pure leader commitment `i ∈ 1:m`, finding the follower's best responses `BR_F(i)`,
applying Strong Stackelberg tie-breaking in favour of the leader, and choosing the leader
action maximising `U_L(i, j*(i))`. Requires no external LP solver.
"""
function solve_stackelberg_pure(game::StackelbergGame; tol::Real=1e-9)
    tol >= 0 || throw(ArgumentError("tol must be nonnegative, got $tol"))
    m, n = size(game.leader_payoff)
    tf = Float64(tol)
    all_vals = fill(-Inf, n)
    best_i = 0
    best_j = 0
    best_uL = -Inf
    best_uF = -Inf

    for i in 1:m
        row_F = view(game.follower_payoff, i, :)
        f_max = maximum(row_F)
        # Follower best responses to pure leader action i
        brs = findall(v -> v >= f_max - tf, row_F)
        # Strong Stackelberg tie-breaking: follower picks best response maximising leader payoff
        j_star = brs[1]
        uL_star = game.leader_payoff[i, j_star]
        for j in brs
            val = game.leader_payoff[i, j]
            if val > uL_star + tf
                uL_star = val
                j_star = j
            end
        end
        uF_star = game.follower_payoff[i, j_star]
        if uL_star > all_vals[j_star]
            all_vals[j_star] = uL_star
        end
        if (uL_star > best_uL + tf) ||
           (abs(uL_star - best_uL) <= tf && uF_star > best_uF + tf)
            best_i = i
            best_j = j_star
            best_uL = uL_star
            best_uF = uF_star
        end
    end

    x = zeros(Float64, m)
    x[best_i] = 1.0
    return StackelbergSolution(x, best_j, game.follower_actions[best_j], best_uL, best_uF,
                               true, all_vals, best_i, game.leader_actions[best_i])
end

# ------------------------------------------------------------------------------
# Conservation Enforcement (Green-Security / Ranger-Patrol) Games
# ------------------------------------------------------------------------------

"""
    ConservationEnforcementGame(; site_names = nothing, ecological_value,
                                poacher_reward, poacher_penalty,
                                ranger_interdiction_bonus = nothing,
                                detection_prob = nothing, patrol_budget = 1.0)

Green-security Stackelberg patrol game (Fang, Stone & Tambe 2015) between a conservation
ranger agency (leader) allocating marginal patrol coverage `c ∈ [0, 1]^K` subject to
`sum(c) ≤ patrol_budget` across `K` protected sites, and an illegal harvester/poacher
(follower) selecting a target site `i ∈ 1:K` after observing the patrol distribution.

When site `i` has marginal coverage `c_i` and detection probability `d_i`:
- Detection probability is `p_i(c_i) = c_i * d_i`.
- Ranger expected utility is `U_L(c, i) = c_i * d_i * (B_i + V_i) - V_i`.
- Poacher expected utility is `U_F(c, i) = R_i - c_i * d_i * (R_i + P_i)`.
"""
struct ConservationEnforcementGame
    site_names::Vector{Symbol}
    ecological_value::Vector{Float64}
    poacher_reward::Vector{Float64}
    poacher_penalty::Vector{Float64}
    ranger_interdiction_bonus::Vector{Float64}
    detection_prob::Vector{Float64}
    patrol_budget::Float64
    function ConservationEnforcementGame(; site_names=nothing,
                                         ecological_value::AbstractVector{<:Real},
                                         poacher_reward::AbstractVector{<:Real},
                                         poacher_penalty::AbstractVector{<:Real},
                                         ranger_interdiction_bonus::Union{Nothing,
                                                                          AbstractVector{<:Real}}=nothing,
                                         detection_prob::Union{Nothing,
                                                               AbstractVector{<:Real}}=nothing,
                                         patrol_budget::Real=1.0)
        K = length(ecological_value)
        K >= 1 ||
            throw(ArgumentError("ConservationEnforcementGame requires at least 1 site"))
        length(poacher_reward) == K ||
            throw(ArgumentError("poacher_reward length $(length(poacher_reward)) must match ecological_value length $K"))
        length(poacher_penalty) == K ||
            throw(ArgumentError("poacher_penalty length $(length(poacher_penalty)) must match ecological_value length $K"))

        V = Float64.(ecological_value)
        R = Float64.(poacher_reward)
        P = Float64.(poacher_penalty)
        B = ranger_interdiction_bonus === nothing ? zeros(Float64, K) :
            Float64.(ranger_interdiction_bonus)
        D = detection_prob === nothing ? ones(Float64, K) : Float64.(detection_prob)
        length(B) == K ||
            throw(ArgumentError("ranger_interdiction_bonus must have length $K"))
        length(D) == K || throw(ArgumentError("detection_prob must have length $K"))

        all(x -> isfinite(x) && x > 0.0, V) ||
            throw(ArgumentError("ecological_value entries must be finite and positive"))
        all(x -> isfinite(x) && x > 0.0, R) ||
            throw(ArgumentError("poacher_reward entries must be finite and positive"))
        all(x -> isfinite(x) && x >= 0.0, P) ||
            throw(ArgumentError("poacher_penalty entries must be finite and nonnegative"))
        all(x -> isfinite(x) && x >= 0.0, B) ||
            throw(ArgumentError("ranger_interdiction_bonus entries must be finite and nonnegative"))
        all(x -> isfinite(x) && 0.0 < x <= 1.0, D) ||
            throw(ArgumentError("detection_prob entries must lie in (0, 1]"))
        M = Float64(patrol_budget)
        (isfinite(M) && 0.0 < M <= K) ||
            throw(ArgumentError("patrol_budget must lie in (0, $K], got $M"))

        snames = _check_unique_symbols(site_names, "site", K, "site_names")
        return new(snames, V, R, P, B, D, M)
    end
end

"""
    EnforcementSolution

Immutable Strong Stackelberg Equilibrium patrol schedule returned by
[`solve_enforcement_game`](@ref). Fields:

- `coverage`: marginal patrol probability `c_i ∈ [0, 1]` at each site (`sum(c) ≤ patrol_budget`).
- `target_site`: index of the poacher's induced best-response site `j*`.
- `target_site_name`: symbol label of the induced target site.
- `leader_payoff`: expected conservation payoff for the ranger agency.
- `poacher_payoff`: expected illegal payoff for the poacher.
- `detection_probs`: effective detection probability `c_i * d_i` at each site.
- `site_names`: site labels.
- `all_target_values`: optimal ranger payoff when inducing each site `j ∈ 1:K`.
"""
struct EnforcementSolution
    coverage::Vector{Float64}
    target_site::Int
    target_site_name::Symbol
    leader_payoff::Float64
    poacher_payoff::Float64
    detection_probs::Vector{Float64}
    site_names::Vector{Symbol}
    all_target_values::Vector{Float64}
end

"""
    to_stackelberg_game(ceg::ConservationEnforcementGame) -> StackelbergGame

Convert a single-unit (`patrol_budget ≤ 1.0`) [`ConservationEnforcementGame`](@ref) into
an exact `K × K` [`StackelbergGame`](@ref) where leader pure action `i` deploys the full
patrol unit (intensity `patrol_budget`) to site `i` and follower action `j` poaches site `j`.
"""
function to_stackelberg_game(ceg::ConservationEnforcementGame)
    ceg.patrol_budget <= 1.0 + 1e-12 ||
        throw(ArgumentError("to_stackelberg_game requires patrol_budget <= 1.0 (got $(ceg.patrol_budget)); use solve_enforcement_game directly for multi-unit patrols"))
    K = length(ceg.site_names)
    M = min(1.0, ceg.patrol_budget)
    UL = Matrix{Float64}(undef, K, K)
    UF = Matrix{Float64}(undef, K, K)
    for i in 1:K, j in 1:K
        p_det = i == j ? M * ceg.detection_prob[j] : 0.0
        UL[i, j] = p_det * ceg.ranger_interdiction_bonus[j] -
                   (1.0 - p_det) * ceg.ecological_value[j]
        UF[i, j] = (1.0 - p_det) * ceg.poacher_reward[j] -
                   p_det * ceg.poacher_penalty[j]
    end
    return StackelbergGame(UL, UF; leader_actions=ceg.site_names,
                           follower_actions=ceg.site_names)
end

"""
    solve_enforcement_game(ceg::ConservationEnforcementGame; optimizer, silent = true,
                           tol = 1e-9) -> EnforcementSolution

Solve a [`ConservationEnforcementGame`](@ref) with arbitrary patrol budget
`M ∈ (0, K]` for its exact Strong Stackelberg Equilibrium marginal coverage vector
`c ∈ [0, 1]^K` (`sum(c) ≤ M`) via the Conitzer–Sandholm / Korzhyk multiple-LP formulation.
"""
function solve_enforcement_game(ceg::ConservationEnforcementGame; optimizer=nothing,
                                silent::Bool=true, tol::Real=1e-9)
    optimizer === nothing &&
        throw(ArgumentError("solve_enforcement_game requires a JuMP LP `optimizer` (for example `optimizer = HiGHS.Optimizer`)"))
    tol >= 0 || throw(ArgumentError("tol must be nonnegative, got $tol"))
    K = length(ceg.site_names)
    tf = Float64(tol)
    V = ceg.ecological_value
    R = ceg.poacher_reward
    P = ceg.poacher_penalty
    B = ceg.ranger_interdiction_bonus
    D = ceg.detection_prob
    M = ceg.patrol_budget

    all_vals = fill(-Inf, K)
    best_j = 0
    best_c = Float64[]
    best_uL = -Inf
    best_uF = -Inf

    for j in 1:K
        jm = JuMP.Model(optimizer)
        silent && JuMP.set_silent(jm)
        c = JuMP.@variable(jm, 0.0 <= c[1:K] <= 1.0)
        JuMP.@constraint(jm, sum(c[i] for i in 1:K) <= M)
        # Follower IC: R[j] - c[j]*D[j]*(R[j]+P[j]) >= R[k] - c[k]*D[k]*(R[k]+P[k])
        for k in 1:K
            k == j && continue
            JuMP.@constraint(jm,
                             R[j] - c[j] * D[j] * (R[j] + P[j]) >=
                             R[k] - c[k] * D[k] * (R[k] + P[k]))
        end
        JuMP.@objective(jm, Max, c[j] * D[j] * (B[j] + V[j]) - V[j])
        JuMP.optimize!(jm)
        ts = JuMP.termination_status(jm)
        if ts == JuMP.OPTIMAL || ts == JuMP.LOCALLY_SOLVED
            c_val = clamp.(Float64[JuMP.value(c[i]) for i in 1:K], 0.0, 1.0)
            uL = c_val[j] * D[j] * (B[j] + V[j]) - V[j]
            uF = R[j] - c_val[j] * D[j] * (R[j] + P[j])
            all_vals[j] = uL
            if (uL > best_uL + tf) || (abs(uL - best_uL) <= tf && uF > best_uF + tf)
                best_j = j
                best_c = c_val
                best_uL = uL
                best_uF = uF
            end
        end
    end

    best_j == 0 &&
        throw(EquilibriumError("no feasible patrol coverage found in solve_enforcement_game";
                               solver=:solve_enforcement_game))

    det_probs = best_c .* D
    return EnforcementSolution(best_c, best_j, ceg.site_names[best_j], best_uL, best_uF,
                               det_probs, copy(ceg.site_names), all_vals)
end

"""
    enforcement_nash_benchmark(ceg::ConservationEnforcementGame; tol = 1e-9) -> NamedTuple

Compute the simultaneous-move Nash equilibrium benchmark of a single-patrol
(`patrol_budget ≤ 1.0`) [`ConservationEnforcementGame`](@ref) via
[`mixed_nash_support_enumeration`](@ref), returning `(; equilibria, best_leader_payoff,
worst_leader_payoff, best_follower_payoff)` for direct comparison against the Stackelberg
deterrence optimum.
"""
function enforcement_nash_benchmark(ceg::ConservationEnforcementGame; tol::Real=1e-9)
    sg = to_stackelberg_game(ceg)
    bg = BimatrixGame(sg.leader_payoff, sg.follower_payoff; row_actions=sg.leader_actions,
                      col_actions=sg.follower_actions, players=(:ranger, :poacher))
    eqs = mixed_nash_support_enumeration(bg; tol)
    if isempty(eqs)
        eqs = [lemke_howson(bg)]
    end
    uL_vals = Float64[e.payoffs[1] for e in eqs]
    uF_vals = Float64[e.payoffs[2] for e in eqs]
    return (; equilibria=eqs, best_leader_payoff=maximum(uL_vals),
            worst_leader_payoff=minimum(uL_vals), best_follower_payoff=maximum(uF_vals))
end
