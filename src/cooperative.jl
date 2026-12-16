# Cooperative transferable-utility (TU) games, Shapley value, Banzhaf index,
# superadditivity & convexity checks, Bondareva–Shapley core & least-core LP,
# exact lexicographic-LP nucleolus, and asymmetric Nash bargaining.

function _cardinality_masks(n::Int)
    masks = collect(1:((1 << n) - 1))
    sort!(masks; by = m -> (count_ones(m), Int[i for i in 1:n if (m & (1 << (i - 1))) != 0]))
    return masks
end

function _mask_to_members(mask::Int, n::Int)
    return Int[i for i in 1:n if (mask & (1 << (i - 1))) != 0]
end

function _members_to_mask(S, n::Int, player_names::Union{Nothing, Vector{Symbol}} = nothing)
    mask = 0
    for item in S
        idx = if item isa Integer
            Int(item)
        elseif item isa Union{Symbol, AbstractString} && player_names !== nothing
            sym = Symbol(item)
            pos = findfirst(==(sym), player_names)
            pos === nothing &&
                throw(ArgumentError("unknown player name :$sym; available $player_names"))
            pos
        else
            throw(ArgumentError("unsupported coalition member $(typeof(item))"))
        end
        (1 <= idx <= n) ||
            throw(ArgumentError("player index $idx out of range 1:$n"))
        mask |= (1 << (idx - 1))
    end
    return mask
end

"""
    coalition_ordering(n::Integer; ordering = :cardinality) -> Vector{Vector{Int}}

Return the list of all `2^n - 1` non-empty coalitions of `1:n` in either `:cardinality`
order (singletons `{1}, ..., {n}`, then pairs `{1, 2}, ...`, ..., grand coalition — the
standard textbook and R `CoopGame` convention) or `:bitmask` order (`1:(2^n - 1)` where
bit `i - 1` indicates player `i`).
"""
function coalition_ordering(n::Integer; ordering::Symbol = :cardinality)
    (1 <= n <= 16) || throw(ArgumentError("n must lie in 1:16, got $n"))
    ni = Int(n)
    masks = if ordering === :cardinality
        _cardinality_masks(ni)
    elseif ordering === :bitmask
        collect(1:((1 << ni) - 1))
    else
        throw(ArgumentError("ordering must be :cardinality or :bitmask, got :$ordering"))
    end
    return Vector{Int}[_mask_to_members(m, ni) for m in masks]
end

"""
    CooperativeGame(n, v; player_names = nothing, ordering = :cardinality)

Immutable transferable-utility (TU) cooperative game `(N, v)` with `n ∈ 1:16` players and
characteristic function `v : 2^N → ℝ` (`v(∅) = 0`).

`v` may be supplied as:
- A length-`2^n - 1` vector ordered by `ordering = :cardinality` (default, matching
  standard textbooks and R `CoopGame`: `{1}, {2}, ..., {n}, {1,2}, ..., N`) or
  `ordering = :bitmask` (binary masks `1:(2^n - 1)`).
- A callable `v(S::Vector{Int}) -> Real` taking a sorted vector of 1-based player indices.
- A dictionary mapping player subsets (`Vector{Int}`, `Set{Int}`, `Tuple`, or
  `Vector{Symbol}`) to coalition worths (missing coalitions default to `0.0`).
"""
struct CooperativeGame
    n_players::Int
    values::Vector{Float64} # bitmask-indexed 1:(2^n - 1)
    player_names::Vector{Symbol}
    function CooperativeGame(
            n::Integer, v::AbstractVector{<:Real};
            player_names = nothing, ordering::Symbol = :cardinality
        )
        (1 <= n <= 16) ||
            throw(ArgumentError("CooperativeGame supports 1 <= n <= 16 players, got $n"))
        ni = Int(n)
        expected = (1 << ni) - 1
        length(v) == expected ||
            throw(ArgumentError("characteristic vector for n=$ni players must have length $expected, got $(length(v))"))
        vf = Float64.(v)
        all(isfinite, vf) ||
            throw(ArgumentError("characteristic function values must be finite"))
        pnames = _check_unique_symbols(player_names, "p", ni, "player_names")
        vals = Vector{Float64}(undef, expected)
        if ordering === :cardinality
            masks = _cardinality_masks(ni)
            for (idx, m) in enumerate(masks)
                vals[m] = vf[idx]
            end
        elseif ordering === :bitmask
            copyto!(vals, vf)
        else
            throw(ArgumentError("ordering must be :cardinality or :bitmask, got :$ordering"))
        end
        return new(ni, vals, pnames)
    end
end

function CooperativeGame(n::Integer, v::Function; player_names = nothing)
    (1 <= n <= 16) ||
        throw(ArgumentError("CooperativeGame supports 1 <= n <= 16 players, got $n"))
    ni = Int(n)
    expected = (1 << ni) - 1
    vals = Vector{Float64}(undef, expected)
    for mask in 1:expected
        members = _mask_to_members(mask, ni)
        val = Float64(v(members))
        isfinite(val) ||
            throw(ArgumentError("characteristic function returned non-finite value $val for coalition $members"))
        vals[mask] = val
    end
    return CooperativeGame(ni, vals; player_names, ordering = :bitmask)
end

function CooperativeGame(n::Integer, v::AbstractDict; player_names = nothing)
    (1 <= n <= 16) ||
        throw(ArgumentError("CooperativeGame supports 1 <= n <= 16 players, got $n"))
    ni = Int(n)
    pnames = _check_unique_symbols(player_names, "p", ni, "player_names")
    expected = (1 << ni) - 1
    vals = zeros(Float64, expected)
    for (k, val) in pairs(v)
        mask = k isa Integer ? Int(k) : _members_to_mask(k, ni, pnames)
        mask == 0 && continue
        (1 <= mask <= expected) ||
            throw(ArgumentError("coalition mask $mask out of range 1:$expected"))
        vf = Float64(val)
        isfinite(vf) || throw(ArgumentError("coalition value must be finite, got $val"))
        vals[mask] = vf
    end
    return CooperativeGame(ni, vals; player_names = pnames, ordering = :bitmask)
end

"""
    coalition_value(game::CooperativeGame, S) -> Float64

Evaluate `v(S)` for coalition `S` specified as a bitmask integer, collection of 1-based
player indices, or collection of player name `Symbol`s. Returns `0.0` for the empty
coalition.
"""
function coalition_value(game::CooperativeGame, S::Integer)
    S == 0 && return 0.0
    (1 <= S <= length(game.values)) ||
        throw(ArgumentError("coalition bitmask $S out of range 0:$(length(game.values))"))
    return game.values[Int(S)]
end

function coalition_value(game::CooperativeGame, S)
    mask = _members_to_mask(S, game.n_players, game.player_names)
    return mask == 0 ? 0.0 : game.values[mask]
end

"""
    characteristic_vector(game::CooperativeGame; ordering = :cardinality) -> Vector{Float64}

Extract the length-`2^n - 1` characteristic vector in `:cardinality` (default) or `:bitmask`
order.
"""
function characteristic_vector(game::CooperativeGame; ordering::Symbol = :cardinality)
    if ordering === :bitmask
        return copy(game.values)
    elseif ordering === :cardinality
        masks = _cardinality_masks(game.n_players)
        return Float64[game.values[m] for m in masks]
    end
    return throw(ArgumentError("ordering must be :cardinality or :bitmask, got :$ordering"))
end

"""
    cost_savings_game(costs::CooperativeGame) -> CooperativeGame

Convert a coalition cost function `c(S)` into its corresponding transferable-utility cost-
savings game `v(S) = ∑_{i ∈ S} c({i}) - c(S)`. When `c` is subadditive (economies of
scale), `v` is superadditive; when `c` is submodular (concave costs), `v` is convex.
"""
function cost_savings_game(costs::CooperativeGame)
    n = costs.n_players
    singles = Float64[costs.values[1 << (i - 1)] for i in 1:n]
    vals = Vector{Float64}(undef, length(costs.values))
    for mask in eachindex(vals)
        standalone = 0.0
        for i in 1:n
            if (mask & (1 << (i - 1))) != 0
                standalone += singles[i]
            end
        end
        vals[mask] = standalone - costs.values[mask]
    end
    return CooperativeGame(n, vals; player_names = costs.player_names, ordering = :bitmask)
end

"""
    shapley_value(game::CooperativeGame) -> Vector{Float64}

Compute the exact **Shapley (1953) value** of `game`:

```math
\\phi_i(v) = \\sum_{S \\subseteq N \\setminus \\{i\\}}
\\frac{|S|!\\,(n - |S| - 1)!}{n!} \\bigl(v(S \\cup \\{i\\}) - v(S)\\bigr).
```

Uniquely satisfies Efficiency (`sum(φ) == v(N)`), Symmetry, Null-Player (`φ_i == 0`), and
Additivity (`φ(v + w) == φ(v) + φ(w)`).
"""
function shapley_value(game::CooperativeGame)
    n = game.n_players
    v = game.values
    # Precompute factorial weights w[k + 1] = k! * (n - k - 1)! / n! for k = 0:(n-1).
    n_fact = Float64(factorial(n))
    weights = Float64[
        Float64(factorial(k)) * Float64(factorial(n - k - 1)) / n_fact
            for k in 0:(n - 1)
    ]
    phi = zeros(Float64, n)
    n_masks = 1 << n
    for i in 1:n
        bit = 1 << (i - 1)
        acc = 0.0
        for mask in 0:(n_masks - 1)
            (mask & bit) != 0 && continue
            k = count_ones(mask)
            v_without = mask == 0 ? 0.0 : v[mask]
            v_with = v[mask | bit]
            acc += weights[k + 1] * (v_with - v_without)
        end
        phi[i] = acc
    end
    return phi
end

"""
    banzhaf_index(game::CooperativeGame; normalized = false,
                  scale_to_grand = false) -> Vector{Float64}

Compute the **Penrose–Banzhaf** value / power index of `game`:

- `normalized = false` (default): raw Penrose–Banzhaf value
  `β_i(v) = 2^{-(n - 1)} ∑_{S ⊆ N \\ {i}} (v(S ∪ {i}) - v(S))` (matching R
  `CoopGame::banzhafValue`).
- `normalized = true, scale_to_grand = false`: normalised power index `β_i / ∑_j β_j`
  summing to `1.0`.
- `normalized = true, scale_to_grand = true`: efficiency-scaled Banzhaf allocation
  `β_i * v(N) / ∑_j β_j` summing to `v(N)` (matching R `CoopGame::normalizedBanzhafValue`).
"""
function banzhaf_index(
        game::CooperativeGame; normalized::Bool = false,
        scale_to_grand::Bool = false
    )
    n = game.n_players
    v = game.values
    beta = zeros(Float64, n)
    denom = Float64(1 << (n - 1))
    n_masks = 1 << n
    for i in 1:n
        bit = 1 << (i - 1)
        acc = 0.0
        for mask in 0:(n_masks - 1)
            (mask & bit) != 0 && continue
            v_without = mask == 0 ? 0.0 : v[mask]
            acc += v[mask | bit] - v_without
        end
        beta[i] = acc / denom
    end
    if normalized
        s = sum(beta)
        abs(s) > 1.0e-14 ||
            throw(ArgumentError("cannot normalise Banzhaf index when sum of raw values is zero"))
        scale = scale_to_grand ? v[end] : 1.0
        beta .*= (scale / s)
    end
    return beta
end

"""
    is_superadditive(game::CooperativeGame; tol = 1e-9) -> Bool

Return `true` iff `v(S ∪ T) ≥ v(S) + v(T) - tol` for all disjoint non-empty coalitions
`S, T ⊆ N`.
"""
function is_superadditive(game::CooperativeGame; tol::Real = 1.0e-9)
    tol >= 0 || throw(ArgumentError("tol must be nonnegative, got $tol"))
    v = game.values
    grand = length(v)
    tf = Float64(tol)
    for S in 1:grand
        # Iterate over non-empty submasks T of complement(S) with T > S to avoid duplicates
        comp = grand ⊻ S
        T = comp
        while T > 0
            if T > S
                v[S | T] + tf < v[S] + v[T] && return false
            end
            T = (T - 1) & comp
        end
    end
    return true
end

"""
    is_convex_game(game::CooperativeGame; tol = 1e-9) -> Bool

Return `true` iff `game` is convex (supermodular):
`v(S ∪ T) + v(S ∩ T) ≥ v(S) + v(T) - tol` for all `S, T ⊆ N`, checked via the exact
equivalent increasing-marginal-contributions characterisation
`v(S ∪ {i}) - v(S) ≤ v(S ∪ {i, j}) - v(S ∪ {j}) + tol` for all `i ≠ j` and
`S ⊆ N \\ {i, j}`.

By Shapley (1971), every convex game has a non-empty Core that contains its Shapley value.
"""
function is_convex_game(game::CooperativeGame; tol::Real = 1.0e-9)
    tol >= 0 || throw(ArgumentError("tol must be nonnegative, got $tol"))
    n = game.n_players
    n <= 1 && return true
    v = game.values
    tf = Float64(tol)
    n_masks = 1 << n
    for i in 1:n
        bi = 1 << (i - 1)
        for j in (i + 1):n
            bj = 1 << (j - 1)
            bij = bi | bj
            for S in 0:(n_masks - 1)
                (S & bij) != 0 && continue
                vS = S == 0 ? 0.0 : v[S]
                lhs = v[S | bi] - vS
                rhs = v[S | bij] - v[S | bj]
                lhs > rhs + tf && return false
            end
        end
    end
    return true
end

"""
    core_membership(game::CooperativeGame, x; tol = 1e-8) -> NamedTuple

Test whether payoff vector `x ∈ ℝ^n` belongs to the Core of `game`, returning:
- `in_core::Bool`: `true` iff efficiency and all coalitional rationality inequalities hold
  within `tol`.
- `efficiency_error::Float64`: `sum(x) - v(N)`.
- `max_excess::Float64`: maximum excess `max_{∅ ≠ S ⊂ N} (v(S) - ∑_{i ∈ S} x_i)`
  (`-Inf` when `n == 1`).
- `blocking_coalitions::Vector{Vector{Int}}`: all proper non-empty coalitions with
  `v(S) - ∑_{i ∈ S} x_i > tol`.
"""
function core_membership(game::CooperativeGame, x::AbstractVector{<:Real}; tol::Real = 1.0e-8)
    n = game.n_players
    length(x) == n ||
        throw(ArgumentError("allocation x must have length $n, got $(length(x))"))
    tol >= 0 || throw(ArgumentError("tol must be nonnegative, got $tol"))
    xf = Float64.(x)
    all(isfinite, xf) || throw(ArgumentError("allocation x must be finite"))
    tf = Float64(tol)
    v = game.values
    grand = length(v)
    eff_err = sum(xf) - v[grand]

    max_exc = -Inf
    blocking = Vector{Vector{Int}}()
    for mask in 1:(grand - 1)
        sx = 0.0
        for i in 1:n
            if (mask & (1 << (i - 1))) != 0
                sx += xf[i]
            end
        end
        exc = v[mask] - sx
        if exc > max_exc
            max_exc = exc
        end
        if exc > tf
            push!(blocking, _mask_to_members(mask, n))
        end
    end
    in_c = abs(eff_err) <= tf && isempty(blocking)
    return (;
        in_core = in_c, efficiency_error = eff_err, max_excess = max_exc,
        blocking_coalitions = blocking,
    )
end

"""
    in_core(game::CooperativeGame, x; tol = 1e-8) -> Bool

Boolean shorthand for [`core_membership`](@ref)`(game, x; tol).in_core`.
"""
function in_core(game::CooperativeGame, x::AbstractVector{<:Real}; tol::Real = 1.0e-8)
    return core_membership(game, x; tol).in_core
end

"""
    CoreResult

Immutable solution returned by [`solve_core_allocation`](@ref). Fields:

- `nonempty`: `true` iff the Bondareva–Shapley core is non-empty (`least_core_epsilon ≤ tol`).
- `allocation`: least-core payoff allocation `x* ∈ ℝ^n` minimising maximum coalition excess.
- `least_core_epsilon`: optimal minimax excess `ε* = min_x max_{∅ ≠ S ⊂ N} (v(S) - x(S))`.
- `max_excess`: realized maximum excess of `allocation`.
- `excesses`: coalition excesses `v(S) - x*(S)` ordered by cardinality for proper coalitions.
- `player_names`: player labels.
"""
struct CoreResult
    nonempty::Bool
    allocation::Vector{Float64}
    least_core_epsilon::Float64
    max_excess::Float64
    excesses::Vector{Float64}
    player_names::Vector{Symbol}
end

"""
    solve_core_allocation(game::CooperativeGame; optimizer, require_core = false,
                          silent = true, tol = 1e-8) -> CoreResult

Test Core non-emptiness (Bondareva–Shapley theorem) and compute a **Least-Core** minimax-
excess allocation via solver-agnostic `JuMP` linear programming:

```math
\\min_{x \\in \\mathbb{R}^n,\\, \\varepsilon \\in \\mathbb{R}} \\; \\varepsilon
\\quad\\text{s.t.}\\quad
\\sum_{i=1}^n x_i = v(N), \\qquad
v(S) - \\sum_{i \\in S} x_i \\le \\varepsilon \\quad \\forall \\emptyset \\ne S \\subset N.
```

The Core is non-empty iff `ε* ≤ tol`. When `require_core = true` and the Core is empty,
throws [`InfeasibleCoreError`](@ref).
"""
function solve_core_allocation(
        game::CooperativeGame; optimizer = nothing,
        require_core::Bool = false, silent::Bool = true, tol::Real = 1.0e-8
    )
    tol >= 0 || throw(ArgumentError("tol must be nonnegative, got $tol"))
    n = game.n_players
    v = game.values
    grand = length(v)
    tf = Float64(tol)

    if n == 1
        return CoreResult(true, [v[1]], -Inf, -Inf, Float64[], copy(game.player_names))
    end

    optimizer === nothing &&
        throw(ArgumentError("solve_core_allocation requires a JuMP LP `optimizer` (for example `optimizer = HiGHS.Optimizer`)"))

    jm = JuMP.Model(optimizer)
    silent && JuMP.set_silent(jm)
    x = JuMP.@variable(jm, x[1:n])
    eps = JuMP.@variable(jm)
    JuMP.@constraint(jm, sum(x[i] for i in 1:n) == v[grand])
    for mask in 1:(grand - 1)
        expr = JuMP.AffExpr(0.0)
        for i in 1:n
            if (mask & (1 << (i - 1))) != 0
                JuMP.add_to_expression!(expr, 1.0, x[i])
            end
        end
        JuMP.@constraint(jm, v[mask] - expr <= eps)
    end
    JuMP.@objective(jm, Min, eps)
    JuMP.optimize!(jm)
    ts = JuMP.termination_status(jm)
    (ts == JuMP.OPTIMAL || ts == JuMP.LOCALLY_SOLVED) ||
        throw(InfeasibleCoreError("least-core LP did not solve to optimality (status: $ts)"))

    x_sol = Float64[JuMP.value(x[i]) for i in 1:n]
    eps_star = Float64(JuMP.value(eps))
    nonempty = eps_star <= tf
    if require_core && !nonempty
        throw(
            InfeasibleCoreError(
                "cooperative game has an empty core";
                least_core_epsilon = eps_star
            )
        )
    end

    card_masks = filter(!=(grand), _cardinality_masks(n))
    excesses = Vector{Float64}(undef, length(card_masks))
    for (idx, mask) in enumerate(card_masks)
        sx = 0.0
        for i in 1:n
            if (mask & (1 << (i - 1))) != 0
                sx += x_sol[i]
            end
        end
        excesses[idx] = v[mask] - sx
    end
    max_exc = isempty(excesses) ? -Inf : maximum(excesses)
    return CoreResult(
        nonempty, x_sol, eps_star, max_exc, excesses,
        copy(game.player_names)
    )
end

function _coalition_sum(x::Vector{Float64}, mask::Int, n::Int)
    s = 0.0
    for i in 1:n
        if (mask & (1 << (i - 1))) != 0
            s += x[i]
        end
    end
    return s
end

function _fixed_rank(fixed_masks::Vector{Int}, n::Int)
    M = zeros(Float64, length(fixed_masks) + 1, n)
    M[1, :] .= 1.0
    for (r, mask) in enumerate(fixed_masks)
        for i in 1:n
            if (mask & (1 << (i - 1))) != 0
                M[r + 1, i] = 1.0
            end
        end
    end
    sv = svdvals(M)
    return count(s -> s > 1.0e-9, sv)
end

"""
    nucleolus(game::CooperativeGame; optimizer, imputation_set = true,
              silent = true, tol = 1e-8) -> Vector{Float64}

Compute the exact **Nucleolus** (Schmeidler 1969; Kohlberg 1971; Maschler, Peleg & Shapley
1979) of `game` by solving the exact iterative lexicographic linear programme sequence
with dual-degeneracy-proof slack identification (Fromen 1997).

- When `imputation_set = true` (default), optimises over the imputation set
  `{x : ∑ x_i = v(N), x_i ≥ v({i})}` (matching R `CoopGame::nucleolus`); throws
  [`InfeasibleCoreError`](@ref) if the imputation set is empty (`∑ v({i}) > v(N)`).
- When `imputation_set = false`, computes the **Prenucleolus** over `{x : ∑ x_i = v(N)}`
  (matching R `CoopGame::prenucleolus`).
- Whenever the Core is non-empty, the Nucleolus is guaranteed to lie inside the Core.
"""
function nucleolus(
        game::CooperativeGame; optimizer = nothing, imputation_set::Bool = true,
        silent::Bool = true, tol::Real = 1.0e-8
    )
    tol > 0 || throw(ArgumentError("tol must be positive, got $tol"))
    n = game.n_players
    v = game.values
    grand = length(v)
    n == 1 && return Float64[v[1]]

    optimizer === nothing &&
        throw(ArgumentError("nucleolus requires a JuMP LP `optimizer` (for example `optimizer = HiGHS.Optimizer`)"))

    tf = Float64(tol)
    singles = Float64[v[1 << (i - 1)] for i in 1:n]
    if imputation_set && sum(singles) > v[grand] + tf
        throw(InfeasibleCoreError("imputation set is empty: sum of singleton worths ($(sum(singles))) exceeds grand coalition worth ($(v[grand]))"))
    end

    fixed_masks = Int[]
    fixed_vals = Float64[]
    unfixed = collect(1:(grand - 1))
    x_sol = zeros(Float64, n)

    max_rounds = length(unfixed) + 2
    for _ in 1:max_rounds
        isempty(unfixed) && break

        # Stage 1: minimize maximum excess over unfixed coalitions
        jm = JuMP.Model(optimizer)
        silent && JuMP.set_silent(jm)
        x = JuMP.@variable(jm, x[1:n])
        eps = JuMP.@variable(jm)
        JuMP.@constraint(jm, sum(x[i] for i in 1:n) == v[grand])
        if imputation_set
            for i in 1:n
                JuMP.@constraint(jm, x[i] >= singles[i])
            end
        end
        for idx in eachindex(fixed_masks)
            mask = fixed_masks[idx]
            expr = JuMP.AffExpr(0.0)
            for i in 1:n
                (mask & (1 << (i - 1))) != 0 && JuMP.add_to_expression!(expr, 1.0, x[i])
            end
            JuMP.@constraint(jm, v[mask] - expr == fixed_vals[idx])
        end
        for mask in unfixed
            expr = JuMP.AffExpr(0.0)
            for i in 1:n
                (mask & (1 << (i - 1))) != 0 && JuMP.add_to_expression!(expr, 1.0, x[i])
            end
            JuMP.@constraint(jm, v[mask] - expr <= eps)
        end
        JuMP.@objective(jm, Min, eps)
        JuMP.optimize!(jm)
        ts = JuMP.termination_status(jm)
        (ts == JuMP.OPTIMAL || ts == JuMP.LOCALLY_SOLVED) ||
            throw(InfeasibleCoreError("nucleolus stage LP failed to solve (status: $ts)"))

        x_sol = Float64[JuMP.value(x[i]) for i in 1:n]
        eps_star = Float64(JuMP.value(eps))

        # Stage 2: exact identification of permanently tight coalitions on the optimal face
        # (eliminates any coalition that can attain strictly positive slack at eps == eps_star).
        tight_tol = max(1.0e-6, 100.0 * tf)
        cand = Int[]
        for m in unfixed
            if abs((v[m] - _coalition_sum(x_sol, m, n)) - eps_star) <= tight_tol
                push!(cand, m)
            end
        end
        isempty(cand) && break

        slack_eps = max(1.0e-10, 0.01 * tf)
        for _ in 1:(length(cand) + 1)
            isempty(cand) && break
            jm2 = JuMP.Model(optimizer)
            silent && JuMP.set_silent(jm2)
            x2 = JuMP.@variable(jm2, x2[1:n])
            nc = length(cand)
            sl = JuMP.@variable(jm2, 0.0 <= sl[1:nc] <= 1.0)
            sum_x2 = JuMP.AffExpr(0.0)
            for i in 1:n
                JuMP.add_to_expression!(sum_x2, 1.0, x2[i])
            end
            JuMP.@constraint(jm2, sum_x2 == v[grand])
            if imputation_set
                for i in 1:n
                    JuMP.@constraint(jm2, x2[i] >= singles[i])
                end
            end
            for idx in eachindex(fixed_masks)
                mask = fixed_masks[idx]
                expr = JuMP.AffExpr(0.0)
                for i in 1:n
                    (mask & (1 << (i - 1))) != 0 &&
                        JuMP.add_to_expression!(expr, 1.0, x2[i])
                end
                JuMP.@constraint(jm2, v[mask] - expr == fixed_vals[idx])
            end
            cand_set = Set{Int}(cand)
            for mask in unfixed
                mask in cand_set && continue
                expr = JuMP.AffExpr(0.0)
                for i in 1:n
                    (mask & (1 << (i - 1))) != 0 &&
                        JuMP.add_to_expression!(expr, 1.0, x2[i])
                end
                JuMP.@constraint(jm2, v[mask] - expr <= eps_star + slack_eps)
            end
            for ci in 1:nc
                mask = cand[ci]
                expr = JuMP.AffExpr(0.0)
                for i in 1:n
                    (mask & (1 << (i - 1))) != 0 &&
                        JuMP.add_to_expression!(expr, 1.0, x2[i])
                end
                JuMP.@constraint(jm2, v[mask] - expr + sl[ci] <= eps_star + slack_eps)
            end
            obj2 = JuMP.AffExpr(0.0)
            for ci in 1:nc
                JuMP.add_to_expression!(obj2, 1.0, sl[ci])
            end
            JuMP.@objective(jm2, Max, obj2)
            JuMP.optimize!(jm2)
            ts2 = JuMP.termination_status(jm2)
            (ts2 == JuMP.OPTIMAL || ts2 == JuMP.LOCALLY_SOLVED) || break
            svals = Vector{Float64}(undef, nc)
            for ci in 1:nc
                svals[ci] = Float64(JuMP.value(sl[ci]))
            end
            new_cand = Int[]
            s_tol = max(1.0e-7, 10.0 * tf)
            for ci in 1:nc
                svals[ci] <= s_tol && push!(new_cand, cand[ci])
            end
            if length(new_cand) == length(cand)
                break
            end
            cand = new_cand
        end

        isempty(cand) && break
        for m in cand
            push!(fixed_masks, m)
            push!(fixed_vals, eps_star)
        end
        cand_done = Set{Int}(cand)
        unfixed = Int[m for m in unfixed if !(m in cand_done)]

        if _fixed_rank(fixed_masks, n) == n
            break
        end
    end

    return x_sol
end

# ------------------------------------------------------------------------------
# Asymmetric Nash Bargaining Solution (Nash 1950; Kalai 1977)
# ------------------------------------------------------------------------------

"""
    NashBargainingSolution

Immutable solution returned by [`nash_bargaining`](@ref). Fields:

- `payoffs`: bargained payoff vector `x*`.
- `disagreement`: threat / disagreement point `d`.
- `weights`: normalised bargaining powers `w` (`sum(w) == 1`, `w > 0`).
- `nash_product`: generalised Nash product `∏_i (x*_i - d_i)^{w_i}`.
- `gains`: individual bargaining surpluses `x* - d`.
- `player_names`: player labels.
"""
struct NashBargainingSolution
    payoffs::Vector{Float64}
    disagreement::Vector{Float64}
    weights::Vector{Float64}
    nash_product::Float64
    gains::Vector{Float64}
    player_names::Vector{Symbol}
end

function _normalize_bargaining_weights(weights, n::Int)
    if weights === nothing
        return fill(1.0 / n, n)
    end
    wf = Float64.(weights)
    length(wf) == n ||
        throw(ArgumentError("weights must have length $n, got $(length(wf))"))
    all(w -> isfinite(w) && w > 0.0, wf) ||
        throw(ArgumentError("all bargaining weights must be finite and strictly positive"))
    return wf ./ sum(wf)
end

function _strictly_above(
        v::AbstractVector{Float64}, d::AbstractVector{Float64},
        eps::Float64
    )
    for i in eachindex(v)
        v[i] > d[i] + eps || return false
    end
    return true
end

function _nash_log_obj(
        v::AbstractVector{Float64}, d::AbstractVector{Float64},
        w::AbstractVector{Float64}
    )
    acc = 0.0
    for i in eachindex(v)
        acc += w[i] * log(v[i] - d[i])
    end
    return acc
end

# Euclidean projection onto the unit simplex Δ^{K-1} (Duchi et al. 2008).
function _project_simplex(v::Vector{Float64})
    u = sort(v; rev = true)
    cssv = cumsum(u) .- 1.0
    rho = 0
    for j in eachindex(u)
        if u[j] - cssv[j] / j > 0.0
            rho = j
        end
    end
    theta = cssv[rho] / rho
    return max.(v .- theta, 0.0)
end

"""
    nash_bargaining(disagreement, total_surplus::Real;
                    weights = nothing, player_names = nothing) -> NashBargainingSolution
    nash_bargaining(disagreement, payoffs::AbstractMatrix{<:Real};
                    weights = nothing, convex_hull = true,
                    player_names = nothing, tol = 1e-10) -> NashBargainingSolution
    nash_bargaining(disagreement, frontier::Function;
                    bounds, weights = nothing, player_names = nothing,
                    tol = 1e-11) -> NashBargainingSolution

Compute the exact (symmetric or weighted) **Nash Bargaining Solution** (Nash 1950; Kalai
1977) maximising `∏_i (x_i - d_i)^{w_i}` over `x ≥ d` in the feasible bargaining set:

1. **Transferable surplus (`total_surplus::Real`)**: exact closed-form split
   `x*_i = d_i + w_i * (total_surplus - sum(d))`.
2. **Vertex matrix (`payoffs::AbstractMatrix`, rows = feasible payoff outcomes)**:
   - `convex_hull = true` (default): solves the strictly concave programme over
     `conv(rows)` via projected-gradient / Frank–Wolfe ascent with backtracking line search.
   - `convex_hull = false`: selects the discrete row maximising the Nash product.
3. **Two-player concave Pareto frontier (`frontier::Function`, `bounds = (x1_lo, x1_hi)`)**:
   maximises `w_1 * log(x_1 - d_1) + w_2 * log(frontier(x_1) - d_2)` by golden-section
   search to `tol`.
"""
function nash_bargaining(
        disagreement::AbstractVector{<:Real}, total_surplus::Real;
        weights = nothing, player_names = nothing
    )
    d = Float64.(disagreement)
    n = length(d)
    n >= 1 || throw(ArgumentError("disagreement vector must be non-empty"))
    all(isfinite, d) || throw(ArgumentError("disagreement entries must be finite"))
    V = Float64(total_surplus)
    isfinite(V) || throw(ArgumentError("total_surplus must be finite"))
    surplus = V - sum(d)
    surplus > 0.0 ||
        throw(ArgumentError("total_surplus ($V) must strictly exceed sum(disagreement) ($(sum(d)))"))
    w = _normalize_bargaining_weights(weights, n)
    pnames = _check_unique_symbols(player_names, "p", n, "player_names")
    gains = w .* surplus
    payoffs = d .+ gains
    prod_val = exp(sum(w[i] * log(gains[i]) for i in 1:n))
    return NashBargainingSolution(payoffs, d, w, prod_val, gains, pnames)
end

function nash_bargaining(
        disagreement::AbstractVector{<:Real},
        payoffs::AbstractMatrix{<:Real};
        weights = nothing, convex_hull::Bool = true,
        player_names = nothing, tol::Real = 1.0e-10
    )
    d = Float64.(disagreement)
    n = length(d)
    K, m = size(payoffs)
    m == n ||
        throw(ArgumentError("payoffs matrix must have $n columns (matching disagreement), got $m"))
    K >= 1 || throw(ArgumentError("payoffs matrix must have at least 1 row"))
    P = Matrix{Float64}(payoffs)
    all(isfinite, P) || throw(ArgumentError("payoffs matrix must be finite"))
    all(isfinite, d) || throw(ArgumentError("disagreement entries must be finite"))
    w = _normalize_bargaining_weights(weights, n)
    pnames = _check_unique_symbols(player_names, "p", n, "player_names")

    if !convex_hull
        best_k = 0
        best_log = -Inf
        for k in 1:K
            g = Float64[P[k, i] - d[i] for i in 1:n]
            all(>(0.0), g) || continue
            val = sum(w[i] * log(g[i]) for i in 1:n)
            if val > best_log
                best_log = val
                best_k = k
            end
        end
        best_k == 0 &&
            throw(ArgumentError("no feasible row in payoffs strictly dominates disagreement $d"))
        sol = vec(P[best_k, :])
        gains = sol .- d
        return NashBargainingSolution(sol, d, w, exp(best_log), gains, pnames)
    end

    # Find an initial strictly feasible convex combination λ ∈ Δ^{K-1} with P' λ > d
    feasible_rows = Int[k for k in 1:K if all(i -> P[k, i] > d[i] + 1.0e-12, 1:n)]
    lam = if !isempty(feasible_rows)
        l0 = zeros(Float64, K)
        for k in feasible_rows
            l0[k] = 1.0 / length(feasible_rows)
        end
        l0
    else
        # Try uniform centroid of all rows (strictly feasible if d lies inside convex hull)
        fill(1.0 / K, K)
    end
    x = vec(transpose(P) * lam)
    if !_strictly_above(x, d, 1.0e-12)
        # Attempt pairwise midpoints to locate an interior feasible point
        found = false
        for a in 1:K, b in (a + 1):K
            xm = 0.5 .* (vec(P[a, :]) .+ vec(P[b, :]))
            if _strictly_above(xm, d, 1.0e-12)
                lam = zeros(Float64, K)
                lam[a] = 0.5
                lam[b] = 0.5
                x = xm
                found = true
                break
            end
            found && break
        end
        found ||
            throw(ArgumentError("convex hull of payoffs does not strictly dominate disagreement $d"))
    end

    # Maximise concave f(λ) = ∑ w_i log((P' λ)_i - d_i) over Δ^{K-1} via Frank–Wolfe + PGD
    f_val = _nash_log_obj(x, d, w)
    tf = Float64(tol)
    g_x = Vector{Float64}(undef, n)
    for _ in 1:4000
        for i in 1:n
            g_x[i] = w[i] / (x[i] - d[i])
        end
        g_lam = P * g_x
        k_star = argmax(g_lam)
        gap = g_lam[k_star] - dot(g_lam, lam)
        gap <= tf && break

        dir_fw = -copy(lam)
        dir_fw[k_star] += 1.0
        step = 1.0
        best_lam = lam
        best_f = f_val
        while step > 1.0e-12
            cand = lam .+ step .* dir_fw
            xc = vec(transpose(P) * cand)
            if _strictly_above(xc, d, 1.0e-14)
                fc = _nash_log_obj(xc, d, w)
                if fc > best_f
                    best_f = fc
                    best_lam = cand
                    break
                end
            end
            step *= 0.5
        end
        g_norm = norm(g_lam, Inf)
        if g_norm > 0.0
            pg_step = 0.5 / g_norm
            for _ in 1:25
                cand = _project_simplex(lam .+ pg_step .* g_lam)
                xc = vec(transpose(P) * cand)
                if _strictly_above(xc, d, 1.0e-14)
                    fc = _nash_log_obj(xc, d, w)
                    if fc > best_f
                        best_f = fc
                        best_lam = cand
                        break
                    end
                end
                pg_step *= 0.5
            end
        end
        best_f <= f_val + 1.0e-15 && break
        lam = best_lam
        x = vec(transpose(P) * lam)
        f_val = best_f
    end

    gains = x .- d
    return NashBargainingSolution(x, d, w, exp(f_val), gains, pnames)
end

function nash_bargaining(
        disagreement::AbstractVector{<:Real}, frontier::Function;
        bounds::Tuple{Real, Real}, weights = nothing,
        player_names = nothing, tol::Real = 1.0e-11
    )
    d = Float64.(disagreement)
    length(d) == 2 ||
        throw(ArgumentError("frontier::Function method is for 2-player games (disagreement length 2), got $(length(d))"))
    all(isfinite, d) || throw(ArgumentError("disagreement entries must be finite"))
    lo = max(Float64(bounds[1]), d[1] + 1.0e-12)
    hi = Float64(bounds[2])
    hi > lo || throw(ArgumentError("feasible bounds ($lo, $hi) are empty"))
    w = _normalize_bargaining_weights(weights, 2)
    pnames = _check_unique_symbols(player_names, "p", 2, "player_names")

    # Narrow hi so frontier(x1) > d[2]
    # Sample grid first to locate feasible sub-interval and warm-start
    n_grid = 200
    xs = range(lo, hi; length = n_grid)
    best_x = NaN
    best_val = -Inf
    best_idx = 0
    for (idx, x1) in enumerate(xs)
        x2 = Float64(frontier(x1))
        if isfinite(x2) && x1 > d[1] && x2 > d[2]
            val = w[1] * log(x1 - d[1]) + w[2] * log(x2 - d[2])
            if val > best_val
                best_val = val
                best_x = x1
                best_idx = idx
            end
        end
    end
    best_idx == 0 &&
        throw(ArgumentError("frontier does not strictly dominate disagreement $d on bounds $bounds"))

    a = best_idx == 1 ? xs[1] : xs[best_idx - 1]
    b = best_idx == n_grid ? xs[n_grid] : xs[best_idx + 1]
    φ = (sqrt(5.0) - 1.0) / 2.0
    c = b - φ * (b - a)
    e = a + φ * (b - a)

    function _eval_obj(x1::Float64)
        x2 = Float64(frontier(x1))
        (isfinite(x2) && x1 > d[1] && x2 > d[2]) || return -Inf
        return w[1] * log(x1 - d[1]) + w[2] * log(x2 - d[2])
    end

    fc = _eval_obj(c)
    fe = _eval_obj(e)
    tf = Float64(tol)
    for _ in 1:200
        (b - a) <= tf * max(1.0, abs(a) + abs(b)) && break
        if fc < fe
            a = c
            c = e
            fc = fe
            e = a + φ * (b - a)
            fe = _eval_obj(e)
        else
            b = e
            e = c
            fe = fc
            c = b - φ * (b - a)
            fc = _eval_obj(c)
        end
    end
    x1_star = 0.5 * (a + b)
    x2_star = Float64(frontier(x1_star))
    sol = Float64[x1_star, x2_star]
    gains = sol .- d
    prod_val = exp(w[1] * log(gains[1]) + w[2] * log(gains[2]))
    return NashBargainingSolution(sol, d, w, prod_val, gains, pnames)
end

# ------------------------------------------------------------------------------
# Simulator → TU CooperativeGame Adapters
# ------------------------------------------------------------------------------

function _coalition_minimax_worth(g::NormalFormGame, members::Vector{Int})
    N = length(g.payoffs)
    dims = size(g.payoffs[1])
    length(members) == N && return optimal_social_welfare(g)
    W_S = copy(g.payoffs[members[1]])
    for k in 2:length(members)
        W_S .+= g.payoffs[members[k]]
    end
    comp = Int[p for p in 1:N if !(p in members)]
    dims_S = Tuple(Int[dims[p] for p in members])
    dims_C = Tuple(Int[dims[p] for p in comp])
    coords = ones(Int, N)
    best_S = -Inf
    for idx_S in CartesianIndices(dims_S)
        for (k, p) in enumerate(members)
            coords[p] = idx_S[k]
        end
        worst_C = Inf
        for idx_C in CartesianIndices(dims_C)
            for (k, p) in enumerate(comp)
                coords[p] = idx_C[k]
            end
            v = W_S[coords...]
            if v < worst_C
                worst_C = v
            end
        end
        if worst_C > best_S
            best_S = worst_C
        end
    end
    return best_S
end

"""
    cooperative_game_from_simulator(coalition_fn, n_players::Integer;
                                    player_names = nothing,
                                    value_fn = nothing) -> CooperativeGame
    cooperative_game_from_simulator(sim_fn, action_sets::Union{AbstractVector, Tuple};
                                    players = nothing, action_labels = nothing,
                                    payoff_fn = nothing, threat = :minimax,
                                    equilibria = nothing, tol = 1e-9) -> CooperativeGame
    cooperative_game_from_simulator(g::NormalFormGame; threat = :minimax,
                                    equilibria = nothing, tol = 1e-9) -> CooperativeGame
    cooperative_game_from_simulator(g::BimatrixGame; threat = :minimax,
                                    equilibria = nothing, tol = 1e-9) -> CooperativeGame

Construct a transferable-utility [`CooperativeGame`](@ref) directly from an ecological or
spatial-ODE simulator:

1. **Direct coalition evaluator** `(coalition_fn, n_players)`: evaluates `coalition_fn(S)`
   for every non-empty coalition `S::Vector{Int} ⊆ 1:n_players` (1-based sorted indices).
   When `value_fn !== nothing`, applies `value_fn(coalition_fn(S))` to extract the scalar
   total coalition worth `v(S)`.
2. **Action-profile simulator** `(sim_fn, action_sets)`: builds the underlying `N`-player
   [`NormalFormGame`](@ref) via [`normal_form_from_simulator`](@ref) and induces the
   coalition characteristic function `v(S)` with grand-coalition worth
   `v(N) = optimal_social_welfare(g)` and proper-coalition worth selected by `threat`:
   - `:minimax` (default, von Neumann–Morgenstern pure α-characteristic function):
     `v(S) = max_{a_S} min_{a_{-S}} ∑_{p ∈ S} u_p(a_S, a_{-S})`.
   - `:nash_min`: `min_{e ∈ NE} ∑_{p ∈ S} e.payoffs[p]` (conservative Nash threat point).
   - `:nash_max`: `max_{e ∈ NE} ∑_{p ∈ S} e.payoffs[p]` (optimistic Nash threat point).
   - `:maximin_individual`: `∑_{p ∈ S} max_{a_p} min_{a_{-p}} u_p(a_p, a_{-p})`.
3. **Normal-form / bimatrix game** `(g)`: converts an existing [`NormalFormGame`](@ref) or
   [`BimatrixGame`](@ref) directly using the same `threat` convention.
"""
function cooperative_game_from_simulator(
        coalition_fn, n_players::Integer;
        player_names = nothing, value_fn = nothing
    )
    (1 <= n_players <= 16) ||
        throw(ArgumentError("CooperativeGame supports 1 <= n_players <= 16, got $n_players"))
    ni = Int(n_players)
    expected = (1 << ni) - 1
    vals = Vector{Float64}(undef, expected)
    for mask in 1:expected
        members = _mask_to_members(mask, ni)
        raw = coalition_fn(members)
        v_raw = value_fn === nothing ? raw : value_fn(raw)
        v = Float64(v_raw)
        isfinite(v) ||
            throw(ArgumentError("simulator returned non-finite coalition worth $v for coalition $members"))
        vals[mask] = v
    end
    return CooperativeGame(ni, vals; player_names, ordering = :bitmask)
end

function cooperative_game_from_simulator(
        g::NormalFormGame;
        threat::Symbol = :minimax,
        equilibria::Union{Nothing, AbstractVector{NashEquilibrium}} = nothing,
        tol::Real = 1.0e-9
    )
    N = length(g.payoffs)
    (1 <= N <= 16) ||
        throw(ArgumentError("CooperativeGame supports 1 <= N <= 16 players, got $N"))
    threat in (:minimax, :nash_min, :nash_max, :maximin_individual) ||
        throw(ArgumentError("threat must be :minimax, :nash_min, :nash_max, or :maximin_individual, got :$threat"))
    expected = (1 << N) - 1
    vals = Vector{Float64}(undef, expected)
    w_grand = optimal_social_welfare(g)

    eqs = if threat === :nash_min || threat === :nash_max
        es = equilibria === nothing ? _default_equilibria(g; tol) :
            NashEquilibrium[e for e in equilibria]
        isempty(es) &&
            throw(
            EquilibriumError(
                "no Nash equilibria supplied or found for threat = :$threat";
                solver = :cooperative_game_from_simulator
            )
        )
        es
    else
        NashEquilibrium[]
    end
    indiv_sec = threat === :maximin_individual ? _individual_maximin_payoffs(g) : Float64[]

    for mask in 1:expected
        if mask == expected
            vals[mask] = w_grand
            continue
        end
        members = _mask_to_members(mask, N)
        if threat === :minimax
            vals[mask] = _coalition_minimax_worth(g, members)
        elseif threat === :nash_min
            vals[mask] = minimum(sum(e.payoffs[p] for p in members) for e in eqs)
        elseif threat === :nash_max
            vals[mask] = maximum(sum(e.payoffs[p] for p in members) for e in eqs)
        else
            vals[mask] = sum(indiv_sec[p] for p in members)
        end
    end
    return CooperativeGame(N, vals; player_names = copy(g.players), ordering = :bitmask)
end

function cooperative_game_from_simulator(
        g::BimatrixGame;
        threat::Symbol = :minimax,
        equilibria::Union{Nothing, AbstractVector{NashEquilibrium}} = nothing,
        tol::Real = 1.0e-9
    )
    return cooperative_game_from_simulator(NormalFormGame(g); threat, equilibria, tol)
end

function cooperative_game_from_simulator(
        sim_fn, action_sets::Union{AbstractVector, Tuple};
        players = nothing, action_labels = nothing, payoff_fn = nothing,
        threat::Symbol = :minimax,
        equilibria::Union{Nothing, AbstractVector{NashEquilibrium}} = nothing,
        tol::Real = 1.0e-9
    )
    g = normal_form_from_simulator(
        sim_fn, action_sets; players, action_labels, payoff_fn
    )
    return cooperative_game_from_simulator(g; threat, equilibria, tol)
end
