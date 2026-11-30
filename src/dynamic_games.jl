# Transboundary dynamic & stochastic resource games:
# 1. Levhari & Mirman (1980) "The Great Fish War" exact analytical N-country Markov-perfect
#    Nash equilibrium vs. cooperative social planner.
# 2. General discrete-state stochastic Markov game solver (coupled Bellman value iteration).

"""
    GreatFishWarModel(n_players, alpha, beta; player_names = nothing)
    GreatFishWarModel(alpha, beta_vec; player_names = nothing)

Transboundary dynamic fishery model of **Levhari & Mirman (1980)** (*Bell Journal of
Economics* 11:322–334) with `N` harvesting nations, Cobb–Douglas stock renewal

```math
x_{t+1} = \\Bigl(x_t - \\sum_{i=1}^N c_{i, t}\\Bigr)^\\alpha, \\qquad 0 < \\alpha < 1,
```

logarithmic period utility `u_i(c_i) = log(c_i)`, and country discount factors `β_i ∈ (0, 1)`.
"""
struct GreatFishWarModel
    n_players::Int
    alpha::Float64
    beta::Vector{Float64}
    player_names::Vector{Symbol}
    function GreatFishWarModel(alpha::Real, beta::AbstractVector{<:Real};
                               player_names=nothing)
        N = length(beta)
        N >= 1 || throw(ArgumentError("GreatFishWarModel requires at least 1 player"))
        af = Float64(alpha)
        (isfinite(af) && 0.0 < af < 1.0) ||
            throw(ArgumentError("productivity exponent alpha must lie in (0, 1), got $alpha"))
        bf = Float64.(beta)
        all(b -> isfinite(b) && 0.0 < b < 1.0, bf) ||
            throw(ArgumentError("all discount factors beta must lie in (0, 1), got $beta"))
        pnames = _check_unique_symbols(player_names, "country", N, "player_names")
        return new(N, af, bf, pnames)
    end
end

function GreatFishWarModel(n_players::Integer, alpha::Real, beta::Real;
                           player_names=nothing)
    n_players >= 1 || throw(ArgumentError("n_players must be >= 1, got $n_players"))
    return GreatFishWarModel(alpha, fill(Float64(beta), Int(n_players)); player_names)
end

"""
    FishWarEquilibrium

Exact closed-form Markov-Perfect Nash Equilibrium (MPNE) and cooperative planner benchmark
for a [`GreatFishWarModel`](@ref), returned by [`solve_fish_war`](@ref). Fields:

- `model`: underlying [`GreatFishWarModel`](@ref).
- `nash_harvest_rates`: per-country MPNE linear harvest fractions `θ_i^NE = c_i / x`.
- `nash_escapement_rate`: MPNE escapement fraction `γ_NE = 1 - sum(θ^NE)`.
- `nash_steady_state`: MPNE steady-state biomass `x*_NE = γ_NE^(α / (1 - α))`.
- `nash_steady_yield`: total steady-state MPNE harvest `(1 - γ_NE) * x*_NE`.
- `nash_value_slope`: analytical value-function slopes `A_i = 1 / (1 - α * β_i)`.
- `nash_value_intercept`: analytical MPNE value-function intercepts `B_i^NE`.
- `coop_harvest_rates`: cooperative planner equal-share harvest fractions `θ_i^coop`.
- `coop_escapement_rate`: cooperative escapement fraction `γ_coop = α * β_coop`.
- `coop_steady_state`: cooperative steady-state biomass `x*_coop = γ_coop^(α / (1 - α))`.
- `coop_steady_yield`: total steady-state cooperative harvest `(1 - γ_coop) * x*_coop`.
- `coop_value_slope`: cooperative value-function slopes `A_i`.
- `coop_value_intercept`: cooperative value-function intercepts `B_i^coop`.
- `biomass_ratio`: steady-state biomass retention ratio `x*_NE / x*_coop ∈ (0, 1]`.
- `yield_ratio`: steady-state harvest ratio `C*_NE / C*_coop`.
- `welfare_gap`: per-country infinite-horizon utility loss `V_i^coop(x_0) - V_i^NE(x_0)`
  (independent of `x_0` when discount factors are symmetric).
- `welfare_dissipation`: consumption-equivalent retention ratio
  `exp(-(1 - β̄) * mean(welfare_gap)) ∈ (0, 1]` (equals `1.0` when `N = 1`, strictly `< 1`
  under non-cooperative over-harvesting for `N ≥ 2`).
"""
struct FishWarEquilibrium
    model::GreatFishWarModel
    nash_harvest_rates::Vector{Float64}
    nash_escapement_rate::Float64
    nash_steady_state::Float64
    nash_steady_yield::Float64
    nash_value_slope::Vector{Float64}
    nash_value_intercept::Vector{Float64}
    coop_harvest_rates::Vector{Float64}
    coop_escapement_rate::Float64
    coop_steady_state::Float64
    coop_steady_yield::Float64
    coop_value_slope::Vector{Float64}
    coop_value_intercept::Vector{Float64}
    biomass_ratio::Float64
    yield_ratio::Float64
    welfare_gap::Vector{Float64}
    welfare_dissipation::Float64
end

"""
    solve_fish_war(model::GreatFishWarModel; coop_beta = nothing) -> FishWarEquilibrium

Solve the Levhari & Mirman (1980) transboundary fishery game in exact closed form for both
the `N`-country Markov-Perfect Nash Equilibrium (MPNE) and the cooperative sole-owner
planner benchmark.

For symmetric discount factor `β`:
- Escapement fractions: `γ_NE = αβ / (N - (N - 1)αβ)` vs. `γ_coop = αβ`.
- Per-country harvest rates: `θ_i^NE = (1 - αβ) / (N - (N - 1)αβ)` vs.
  `θ_i^coop = (1 - αβ) / N`.
- Steady-state biomasses: `x* = γ^(α / (1 - α))`.
- Value function: `V_i(x) = (1 / (1 - αβ_i)) * log(x) + B_i`.

When countries have heterogeneous discount factors `β_i`, `coop_beta` sets the common
planner discount factor (defaulting to `mean(model.beta)`).
"""
function solve_fish_war(model::GreatFishWarModel;
                        coop_beta::Union{Nothing,Real}=nothing)
    N = model.n_players
    α = model.alpha
    β = model.beta

    # Value-function slopes A_i = 1 / (1 - α β_i)
    A = Float64[1.0 / (1.0 - α * β[i]) for i in 1:N]
    # Exact MPNE: c_i / s = (1 - α β_i) / (α β_i)
    ratios = Float64[(1.0 - α * β[i]) / (α * β[i]) for i in 1:N]
    γ_ne = 1.0 / (1.0 + sum(ratios))
    θ_ne = Float64[ratios[i] * γ_ne for i in 1:N]

    exp_ss = α / (1.0 - α)
    x_ne = γ_ne^exp_ss
    y_ne = (1.0 - γ_ne) * x_ne

    B_ne = Float64[(log(θ_ne[i]) + (α * β[i] * A[i]) * log(γ_ne)) / (1.0 - β[i])
                   for i in 1:N]

    # Cooperative planner benchmark (symmetric sharing of optimal aggregate harvest)
    β_c = coop_beta === nothing ? mean(β) : Float64(coop_beta)
    (isfinite(β_c) && 0.0 < β_c < 1.0) ||
        throw(ArgumentError("coop_beta must lie in (0, 1), got $β_c"))
    γ_coop = α * β_c
    θ_coop = fill((1.0 - γ_coop) / N, N)
    x_coop = γ_coop^exp_ss
    y_coop = (1.0 - γ_coop) * x_coop

    # Evaluate cooperative path value using each country's own discount factor β_i
    B_coop = Float64[(log(θ_coop[i]) + (α * β[i] * A[i]) * log(γ_coop)) / (1.0 - β[i])
                     for i in 1:N]

    w_gap = B_coop .- B_ne
    β_bar = mean(β)
    w_diss = exp(-(1.0 - β_bar) * mean(w_gap))

    return FishWarEquilibrium(model, θ_ne, γ_ne, x_ne, y_ne, A, B_ne, θ_coop, γ_coop,
                              x_coop, y_coop, copy(A), B_coop, x_ne / x_coop, y_ne / y_coop,
                              w_gap, w_diss)
end

"""
    fish_war_value(eq::FishWarEquilibrium, x0::Real; regime = :nash) -> Vector{Float64}

Evaluate the exact analytical infinite-horizon discounted utility vector `V(x0)` of a
[`FishWarEquilibrium`](@ref) at initial biomass `x0 > 0` under `regime = :nash` or
`regime = :cooperative`.
"""
function fish_war_value(eq::FishWarEquilibrium, x0::Real; regime::Symbol=:nash)
    xf = Float64(x0)
    (isfinite(xf) && xf > 0.0) ||
        throw(ArgumentError("initial biomass x0 must be finite and positive, got $x0"))
    lx = log(xf)
    if regime === :nash
        return Float64[eq.nash_value_slope[i] * lx + eq.nash_value_intercept[i]
                       for i in 1:(eq.model.n_players)]
    elseif regime === :cooperative
        return Float64[eq.coop_value_slope[i] * lx + eq.coop_value_intercept[i]
                       for i in 1:(eq.model.n_players)]
    end
    return throw(ArgumentError("regime must be :nash or :cooperative, got :$regime"))
end

"""
    FishWarSimulation

Immutable discrete-time trajectory returned by [`simulate_fish_war`](@ref). Fields:

- `times`: period indices `0:horizon`.
- `biomass`: stock trajectory `x_t` of length `horizon + 1`.
- `harvests`: `horizon × N` matrix of country harvests `c_{t, i}` for `t = 0:(horizon - 1)`.
- `discounted_utility`: cumulative discounted utility `∑_{t=0}^{horizon-1} β_i^t log(c_{t, i})`.
- `regime`: `:nash`, `:cooperative`, or `:custom`.
- `model`: underlying [`GreatFishWarModel`](@ref).
"""
struct FishWarSimulation
    times::Vector{Int}
    biomass::Vector{Float64}
    harvests::Matrix{Float64}
    discounted_utility::Vector{Float64}
    regime::Symbol
    model::GreatFishWarModel
end

"""
    simulate_fish_war(model::GreatFishWarModel; x0 = 0.5, horizon = 50,
                      regime = :nash, harvest_rates = nothing) -> FishWarSimulation

Simulate the discrete-time Levhari–Mirman stock dynamics `x_{t+1} = (x_t - ∑ c_i)^α` for
`horizon` periods under `:nash` MPNE harvest fractions, `:cooperative` planner harvest
fractions, or custom `harvest_rates` (a length-`N` vector with `sum(harvest_rates) < 1`).
"""
function simulate_fish_war(model::GreatFishWarModel; x0::Real=0.5, horizon::Integer=50,
                           regime::Symbol=:nash,
                           harvest_rates::Union{Nothing,AbstractVector{<:Real}}=nothing)
    xf = Float64(x0)
    (isfinite(xf) && xf > 0.0) ||
        throw(ArgumentError("initial biomass x0 must be finite and positive, got $x0"))
    T = Int(horizon)
    T >= 1 || throw(ArgumentError("horizon must be >= 1, got $horizon"))
    N = model.n_players

    θ, reg_out = if harvest_rates !== nothing
        rv = Float64.(harvest_rates)
        length(rv) == N ||
            throw(ArgumentError("harvest_rates must have length $N, got $(length(rv))"))
        all(v -> isfinite(v) && v > 0.0, rv) ||
            throw(ArgumentError("all harvest_rates must be finite and strictly positive"))
        sum(rv) < 1.0 ||
            throw(ArgumentError("sum(harvest_rates) must be < 1 to leave positive escapement, got $(sum(rv))"))
        (rv, :custom)
    else
        eq = solve_fish_war(model)
        if regime === :nash
            (eq.nash_harvest_rates, :nash)
        elseif regime === :cooperative
            (eq.coop_harvest_rates, :cooperative)
        else
            throw(ArgumentError("regime must be :nash or :cooperative, got :$regime"))
        end
    end

    times = collect(0:T)
    biomass = Vector{Float64}(undef, T + 1)
    harvests = Matrix{Float64}(undef, T, N)
    disc_u = zeros(Float64, N)
    β_pow = ones(Float64, N)
    x = xf
    biomass[1] = x
    escapement_frac = 1.0 - sum(θ)

    for t in 1:T
        for i in 1:N
            c_i = θ[i] * x
            harvests[t, i] = c_i
            disc_u[i] += β_pow[i] * log(c_i)
            β_pow[i] *= model.beta[i]
        end
        x = (escapement_frac * x)^model.alpha
        biomass[t + 1] = x
    end
    return FishWarSimulation(times, biomass, harvests, disc_u, reg_out, model)
end

# ------------------------------------------------------------------------------
# General Two-Player Discrete-State Discounted Stochastic (Markov) Game
# ------------------------------------------------------------------------------

"""
    DiscreteMarkovGame(states, actions_1, actions_2, transitions, rewards_1, rewards_2;
                       discount = 0.95, players = (:player_1, :player_2))

Immutable two-player finite-state, finite-action discounted stochastic (Markov) game.

- `states`: unique state labels (`S` states).
- `actions_1`, `actions_2`: unique action labels (`m` and `n` actions).
- `transitions`: 4D column-stochastic array `T[s_next, s, a1, a2] = P(s_next | s, a1, a2)`
  of size `(S, S, m, n)`, matching `AdaptiveManagement.jl` column-stochastic kernels.
- `rewards_1`, `rewards_2`: 3D arrays `R[s, a1, a2]` of size `(S, m, n)` giving immediate
  stage payoffs in state `s` under joint action `(a1, a2)`.
- `discount`: discount factor `γ ∈ [0, 1)`.
"""
struct DiscreteMarkovGame
    states::Vector{Symbol}
    actions_1::Vector{Symbol}
    actions_2::Vector{Symbol}
    transitions::Array{Float64,4}
    rewards_1::Array{Float64,3}
    rewards_2::Array{Float64,3}
    discount::Float64
    players::Tuple{Symbol,Symbol}
    function DiscreteMarkovGame(states::AbstractVector, actions_1::AbstractVector,
                                actions_2::AbstractVector,
                                transitions::AbstractArray{<:Real,4},
                                rewards_1::AbstractArray{<:Real,3},
                                rewards_2::AbstractArray{<:Real,3};
                                discount::Real=0.95,
                                players::Tuple{Union{Symbol,AbstractString},
                                               Union{Symbol,AbstractString}}=(:player_1,
                                                                              :player_2))
        st = _check_unique_symbols(states, "s", length(states), "states")
        a1 = _check_unique_symbols(actions_1, "a1", length(actions_1), "actions_1")
        a2 = _check_unique_symbols(actions_2, "a2", length(actions_2), "actions_2")
        S, m, n = length(st), length(a1), length(a2)
        (S >= 1 && m >= 1 && n >= 1) ||
            throw(ArgumentError("states and action sets must be non-empty"))
        size(transitions) == (S, S, m, n) ||
            throw(ArgumentError("transitions must have size ($S, $S, $m, $n), got $(size(transitions))"))
        size(rewards_1) == (S, m, n) ||
            throw(ArgumentError("rewards_1 must have size ($S, $m, $n), got $(size(rewards_1))"))
        size(rewards_2) == (S, m, n) ||
            throw(ArgumentError("rewards_2 must have size ($S, $m, $n), got $(size(rewards_2))"))
        Tf = Array{Float64,4}(transitions)
        R1 = Array{Float64,3}(rewards_1)
        R2 = Array{Float64,3}(rewards_2)
        all(isfinite, Tf) || throw(ArgumentError("transitions must be finite"))
        all(isfinite, R1) || throw(ArgumentError("rewards_1 must be finite"))
        all(isfinite, R2) || throw(ArgumentError("rewards_2 must be finite"))
        for s in 1:S, i in 1:m, j in 1:n
            col = view(Tf, :, s, i, j)
            all(v -> v >= -1e-12, col) ||
                throw(ArgumentError("transitions contains negative probabilities at (s=$s, a1=$i, a2=$j)"))
            abs(sum(col) - 1.0) <= 1e-8 ||
                throw(ArgumentError("transition column at (s=$s, a1=$i, a2=$j) sums to $(sum(col)), expected 1.0"))
        end
        γ = Float64(discount)
        (isfinite(γ) && 0.0 <= γ < 1.0) ||
            throw(ArgumentError("discount must lie in [0, 1), got $discount"))
        p1, p2 = Symbol(players[1]), Symbol(players[2])
        p1 !== p2 || throw(ArgumentError("player names must be distinct"))
        return new(st, a1, a2, Tf, R1, R2, γ, (p1, p2))
    end
end

"""
    MarkovGameSolution

Stationary Markov-Perfect Nash Equilibrium solution returned by [`solve_markov_game`](@ref).
Fields:

- `values_1`, `values_2`: equilibrium value vectors over all states `1:S`.
- `policy_1`: `S × m` matrix where row `s` is player 1's stationary mixed strategy in state `s`.
- `policy_2`: `S × n` matrix where row `s` is player 2's stationary mixed strategy in state `s`.
- `converged`: `true` if the coupled Bellman residual fell below `tol`.
- `iterations`: number of value-iteration sweeps performed.
- `bellman_residual`: maximum absolute Bellman fixed-point error across both players and all states.
"""
struct MarkovGameSolution
    values_1::Vector{Float64}
    values_2::Vector{Float64}
    policy_1::Matrix{Float64}
    policy_2::Matrix{Float64}
    converged::Bool
    iterations::Int
    bellman_residual::Float64
end

function _select_stage_equilibrium(bg::BimatrixGame, selector::Symbol,
                                   prev_p1::AbstractVector{Float64},
                                   prev_p2::AbstractVector{Float64})
    if selector === :lemke_howson
        return lemke_howson(bg)
    end
    eqs = mixed_nash_support_enumeration(bg; tol=1e-9)
    if isempty(eqs)
        return lemke_howson(bg)
    end
    if selector === :symmetric
        sym_eqs = NashEquilibrium[]
        for e in eqs
            if length(e.strategies[1]) == length(e.strategies[2]) &&
               norm(e.strategies[1] - e.strategies[2], Inf) <= 1e-6
                push!(sym_eqs, e)
            end
        end
        pool = isempty(sym_eqs) ? eqs : sym_eqs
        best = pool[1]
        best_dist = norm(best.strategies[1] - prev_p1, Inf) +
                    norm(best.strategies[2] - prev_p2, Inf)
        for e in pool
            dist = norm(e.strategies[1] - prev_p1, Inf) +
                   norm(e.strategies[2] - prev_p2, Inf)
            if (e.welfare > best.welfare + 1e-7) ||
               (abs(e.welfare - best.welfare) <= 1e-7 && dist < best_dist - 1e-9)
                best = e
                best_dist = dist
            end
        end
        return best
    end

    best = eqs[1]
    best_dist = norm(best.strategies[1] - prev_p1, Inf) +
                norm(best.strategies[2] - prev_p2, Inf)
    if selector === :welfare
        for e in eqs
            dist = norm(e.strategies[1] - prev_p1, Inf) +
                   norm(e.strategies[2] - prev_p2, Inf)
            if (e.welfare > best.welfare + 1e-7) ||
               (abs(e.welfare - best.welfare) <= 1e-7 && dist < best_dist - 1e-9)
                best = e
                best_dist = dist
            end
        end
    elseif selector === :proximal
        for e in eqs
            dist = norm(e.strategies[1] - prev_p1, Inf) +
                   norm(e.strategies[2] - prev_p2, Inf)
            if dist < best_dist - 1e-9
                best = e
                best_dist = dist
            end
        end
    elseif selector === :player1
        for e in eqs
            if e.payoffs[1] > best.payoffs[1] + 1e-9
                best = e
            end
        end
    elseif selector === :player2
        for e in eqs
            if e.payoffs[2] > best.payoffs[2] + 1e-9
                best = e
            end
        end
    else
        throw(ArgumentError("equilibrium_selector must be :welfare, :symmetric, :proximal, :player1, :player2, or :lemke_howson, got :$selector"))
    end
    return best
end

"""
    solve_markov_game(game::DiscreteMarkovGame; tol = 1e-8, max_iter = 500,
                      damping = 0.5, equilibrium_selector = :welfare) -> MarkovGameSolution

Solve a two-player [`DiscreteMarkovGame`](@ref) for a stationary Markov-Perfect Nash
Equilibrium via coupled Bellman value iteration (Shapley 1953; Filar & Vrieze 1997).

At each state `s`, the stage bimatrix game `Q_p(s, a1, a2) = R_p(s, a1, a2) + γ ∑_{s'} T(s'|s,a1,a2) V_p(s')`
is solved by [`mixed_nash_support_enumeration`](@ref) (with fallback to [`lemke_howson`](@ref)),
selecting an equilibrium according to `equilibrium_selector` (`:welfare`, `:symmetric`,
`:proximal`, `:player1`, `:player2`, or `:lemke_howson`) and updating `V` with relaxation
factor `damping ∈ (0, 1]`.
"""
function solve_markov_game(game::DiscreteMarkovGame; tol::Real=1e-8,
                           max_iter::Integer=500, damping::Real=0.5,
                           equilibrium_selector::Symbol=:welfare)
    tol > 0 || throw(ArgumentError("tol must be positive, got $tol"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    η = Float64(damping)
    (isfinite(η) && 0.0 < η <= 1.0) ||
        throw(ArgumentError("damping must lie in (0, 1], got $damping"))

    S = length(game.states)
    m = length(game.actions_1)
    n = length(game.actions_2)
    γ = game.discount

    V1 = zeros(Float64, S)
    V2 = zeros(Float64, S)
    V1_target = zeros(Float64, S)
    V2_target = zeros(Float64, S)
    P1 = fill(1.0 / m, S, m)
    P2 = fill(1.0 / n, S, n)
    Q1 = Matrix{Float64}(undef, m, n)
    Q2 = Matrix{Float64}(undef, m, n)

    res = Inf
    iters = 0
    converged = false

    for it in 1:Int(max_iter)
        iters = it
        max_diff = 0.0
        for s in 1:S
            for i in 1:m, j in 1:n
                ev1 = 0.0
                ev2 = 0.0
                for sp in 1:S
                    p = game.transitions[sp, s, i, j]
                    p == 0.0 && continue
                    ev1 += p * V1[sp]
                    ev2 += p * V2[sp]
                end
                Q1[i, j] = game.rewards_1[s, i, j] + γ * ev1
                Q2[i, j] = game.rewards_2[s, i, j] + γ * ev2
            end
            bg = BimatrixGame(Q1, Q2; row_actions=game.actions_1,
                              col_actions=game.actions_2, players=game.players)
            eq = _select_stage_equilibrium(bg, equilibrium_selector, view(P1, s, :),
                                           view(P2, s, :))
            V1_target[s] = eq.payoffs[1]
            V2_target[s] = eq.payoffs[2]
            P1[s, :] .= eq.strategies[1]
            P2[s, :] .= eq.strategies[2]
            d = max(abs(V1_target[s] - V1[s]), abs(V2_target[s] - V2[s]))
            if d > max_diff
                max_diff = d
            end
        end
        res = max_diff
        V1 .= (1.0 - η) .* V1 .+ η .* V1_target
        V2 .= (1.0 - η) .* V2 .+ η .* V2_target
        if res <= tol
            converged = true
            break
        end
    end

    return MarkovGameSolution(V1, V2, P1, P2, converged, iters, res)
end

# Linearly distribute probability mass of continuous x_next onto sorted grid `grid`.
function _grid_interpolation_weights!(col::AbstractVector{Float64}, x_next::Float64,
                                      grid::Vector{Float64}, weight::Float64)
    S = length(grid)
    if x_next <= grid[1]
        col[1] += weight
    elseif x_next >= grid[S]
        col[S] += weight
    else
        hi = searchsortedfirst(grid, x_next)
        lo = hi - 1
        frac = (x_next - grid[lo]) / (grid[hi] - grid[lo])
        col[lo] += weight * (1.0 - frac)
        col[hi] += weight * frac
    end
    return nothing
end

"""
    discretize_fish_war_game(model::GreatFishWarModel;
                             biomass_grid = collect(0.05:0.05:1.0),
                             harvest_fractions = collect(0.10:0.10:0.45),
                             process_noise = 0.0) -> DiscreteMarkovGame

Discretise a symmetric two-country [`GreatFishWarModel`](@ref) onto a finite biomass grid
and discrete per-country harvest-fraction menu, producing a [`DiscreteMarkovGame`](@ref)
compatible with both [`solve_markov_game`](@ref) and `fishery_game_to_mdp` (when
`AdaptiveManagement` is loaded).

When `process_noise > 0`, recruitment transitions are averaged across three symmetric
Gauss–Hermite shocks `exp(±√3 σ)` (weights `1/6, 2/3, 1/6`), matching exact mean and
variance of log-normal recruitment variability while remaining deterministic and
reproducible.
"""
function discretize_fish_war_game(model::GreatFishWarModel;
                                  biomass_grid::AbstractVector{<:Real}=collect(0.05:0.05:1.0),
                                  harvest_fractions::AbstractVector{<:Real}=collect(0.10:0.10:0.45),
                                  process_noise::Real=0.0)
    model.n_players == 2 ||
        throw(ArgumentError("discretize_fish_war_game requires a 2-player GreatFishWarModel, got $(model.n_players)"))
    abs(model.beta[1] - model.beta[2]) <= 1e-12 ||
        throw(ArgumentError("discretize_fish_war_game requires equal discount factors for both players"))
    grid = sort(Float64.(biomass_grid))
    S = length(grid)
    S >= 2 || throw(ArgumentError("biomass_grid must have at least 2 points"))
    all(>(0.0), grid) || throw(ArgumentError("biomass_grid entries must be positive"))
    allunique(grid) || throw(ArgumentError("biomass_grid entries must be distinct"))

    hgrid = Float64.(harvest_fractions)
    m = length(hgrid)
    m >= 1 || throw(ArgumentError("harvest_fractions must be non-empty"))
    all(h -> isfinite(h) && 0.0 < h < 0.5, hgrid) ||
        throw(ArgumentError("each harvest fraction must lie in (0, 0.5) so joint harvest < 1"))
    σ = Float64(process_noise)
    (isfinite(σ) && σ >= 0.0) ||
        throw(ArgumentError("process_noise must be finite and nonnegative, got $process_noise"))

    states = Symbol[Symbol("x_", i) for i in 1:S]
    acts = Symbol[Symbol("h_", round(Int, 1000 * hgrid[i])) for i in 1:m]
    T = zeros(Float64, S, S, m, m)
    R1 = Array{Float64,3}(undef, S, m, m)
    R2 = Array{Float64,3}(undef, S, m, m)

    # 3-point Gauss-Hermite nodes for zero-mean, variance-σ² log-normal shock (exact mean 1)
    shocks, weights = if σ == 0.0
        ([1.0], [1.0])
    else
        c_norm = -0.5 * σ^2
        z = sqrt(3.0) * σ
        ([exp(c_norm - z), exp(c_norm), exp(c_norm + z)], [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0])
    end

    for s in 1:S, i in 1:m, j in 1:m
        x = grid[s]
        c1 = hgrid[i] * x
        c2 = hgrid[j] * x
        R1[s, i, j] = log(c1)
        R2[s, i, j] = log(c2)
        esc = max(1e-12, x - c1 - c2)
        x_det = esc^model.alpha
        col = view(T, :, s, i, j)
        for q in eachindex(shocks)
            _grid_interpolation_weights!(col, x_det * shocks[q], grid, weights[q])
        end
    end

    return DiscreteMarkovGame(states, acts, copy(acts), T, R1, R2;
                              discount=model.beta[1],
                              players=(model.player_names[1], model.player_names[2]))
end
