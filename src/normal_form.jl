# Non-cooperative normal-form games, Nash equilibria (pure, support enumeration,
# Lemke–Howson), welfare / Price of Anarchy / Price of Stability, replicator dynamics,
# and Maynard Smith & Price (1973) Evolutionarily Stable Strategies (ESS).

function _check_unique_symbols(
        labels, default_prefix::AbstractString, n::Int,
        kind::AbstractString
    )
    if labels === nothing
        return Symbol[Symbol(default_prefix, "_", i) for i in 1:n]
    end
    syms = Symbol[Symbol(l) for l in labels]
    length(syms) == n ||
        throw(ArgumentError("$kind must have length $n, got $(length(syms))"))
    allunique(syms) || throw(ArgumentError("$kind labels must be unique: $syms"))
    return syms
end

function _check_simplex(
        x::AbstractVector{<:Real}, expected_len::Int, name::AbstractString;
        tol::Float64 = 1.0e-7
    )
    length(x) == expected_len ||
        throw(ArgumentError("$name must have length $expected_len, got $(length(x))"))
    xf = Float64.(x)
    all(isfinite, xf) || throw(ArgumentError("$name must contain finite entries"))
    all(v -> v >= -tol, xf) ||
        throw(ArgumentError("$name must be nonnegative (min entry = $(minimum(xf)))"))
    s = sum(xf)
    abs(s - 1.0) <= tol ||
        throw(ArgumentError("$name must sum to 1 (got $s)"))
    return xf
end

"""
    BimatrixGame(A, B; row_actions = nothing, col_actions = nothing,
                 players = (:row, :col))
    BimatrixGame(A; actions = nothing, players = (:player_1, :player_2))

Immutable two-player finite normal-form game defined by row-player payoff matrix `A`
(`m × n`) and column-player payoff matrix `B` (`m × n`). The single-matrix constructor
creates a symmetric game with `B = transpose(A)`.
"""
struct BimatrixGame
    A::Matrix{Float64}
    B::Matrix{Float64}
    row_actions::Vector{Symbol}
    col_actions::Vector{Symbol}
    players::Tuple{Symbol, Symbol}
    function BimatrixGame(
            A::AbstractMatrix{<:Real}, B::AbstractMatrix{<:Real};
            row_actions = nothing, col_actions = nothing,
            players::Tuple{
                Union{Symbol, AbstractString},
                Union{Symbol, AbstractString},
            } = (:row, :col)
        )
        size(A) == size(B) ||
            throw(ArgumentError("payoff matrices A $(size(A)) and B $(size(B)) must have identical dimensions"))
        m, n = size(A)
        (m >= 1 && n >= 1) ||
            throw(ArgumentError("payoff matrices must be non-empty, got $(size(A))"))
        Af = Matrix{Float64}(A)
        Bf = Matrix{Float64}(B)
        all(isfinite, Af) || throw(ArgumentError("payoff matrix A must be finite"))
        all(isfinite, Bf) || throw(ArgumentError("payoff matrix B must be finite"))
        ra = _check_unique_symbols(row_actions, "r", m, "row_actions")
        ca = _check_unique_symbols(col_actions, "c", n, "col_actions")
        p1, p2 = Symbol(players[1]), Symbol(players[2])
        p1 !== p2 || throw(ArgumentError("player names must be distinct, got :$p1"))
        return new(Af, Bf, ra, ca, (p1, p2))
    end
end

function BimatrixGame(
        A::AbstractMatrix{<:Real}; actions = nothing,
        players::Tuple{
            Union{Symbol, AbstractString},
            Union{Symbol, AbstractString},
        } = (:player_1, :player_2)
    )
    m, n = size(A)
    m == n || throw(ArgumentError("symmetric game matrix A must be square, got $(size(A))"))
    act = _check_unique_symbols(actions, "a", m, "actions")
    return BimatrixGame(A, permutedims(A); row_actions = act, col_actions = copy(act), players)
end

"""
    NormalFormGame(payoffs; actions = nothing, players = nothing)
    NormalFormGame(game::BimatrixGame)

Immutable `N`-player finite normal-form game specified by a vector of `N` payoff arrays of
identical shape `(n_1, ..., n_N)`, where `payoffs[p][a_1, ..., a_N]` is player `p`'s payoff
under joint pure-action profile `(a_1, ..., a_N)`.
"""
struct NormalFormGame
    payoffs::Vector{Array{Float64}}
    actions::Vector{Vector{Symbol}}
    players::Vector{Symbol}
    function NormalFormGame(
            payoffs::AbstractVector{<:AbstractArray{<:Real}};
            actions = nothing, players = nothing
        )
        N = length(payoffs)
        N >= 1 || throw(ArgumentError("NormalFormGame requires at least one player"))
        dims = size(payoffs[1])
        length(dims) == N ||
            throw(ArgumentError("each payoff array must have $N dimensions (one per player), got $(length(dims))"))
        all(>=(1), dims) ||
            throw(ArgumentError("every player must have at least one action, got $dims"))
        pf = Vector{Array{Float64}}(undef, N)
        for p in 1:N
            size(payoffs[p]) == dims ||
                throw(ArgumentError("payoff array for player $p has size $(size(payoffs[p])), expected $dims"))
            arr = Array{Float64}(payoffs[p])
            all(isfinite, arr) ||
                throw(ArgumentError("payoff array for player $p contains non-finite values"))
            pf[p] = arr
        end
        pnames = _check_unique_symbols(players, "player", N, "players")
        anames = Vector{Vector{Symbol}}(undef, N)
        if actions === nothing
            for p in 1:N
                anames[p] = _check_unique_symbols(nothing, "a$(p)", dims[p], "actions[$p]")
            end
        else
            length(actions) == N ||
                throw(ArgumentError("actions must have length $N, got $(length(actions))"))
            for p in 1:N
                anames[p] = _check_unique_symbols(
                    actions[p], "a$(p)", dims[p],
                    "actions[$p]"
                )
            end
        end
        return new(pf, anames, pnames)
    end
end

function NormalFormGame(g::BimatrixGame)
    return NormalFormGame(
        Array{Float64}[copy(g.A), copy(g.B)];
        actions = [copy(g.row_actions), copy(g.col_actions)],
        players = Symbol[g.players[1], g.players[2]]
    )
end

"""
    NashEquilibrium

Immutable solution record for a pure or mixed Nash equilibrium of a [`BimatrixGame`](@ref)
or [`NormalFormGame`](@ref). Fields:

- `strategies`: vector of mixed-strategy probability vectors (one per player).
- `payoffs`: vector of equilibrium expected payoffs (one per player).
- `is_pure`: `true` if every player places unit mass on a single action.
- `welfare`: utilitarian social welfare `sum(payoffs)`.
"""
struct NashEquilibrium
    strategies::Vector{Vector{Float64}}
    payoffs::Vector{Float64}
    is_pure::Bool
    welfare::Float64
    function NashEquilibrium(
            strategies::AbstractVector{<:AbstractVector{<:Real}},
            payoffs::AbstractVector{<:Real};
            tol::Real = 1.0e-9
        )
        length(strategies) == length(payoffs) ||
            throw(ArgumentError("strategies and payoffs must have matching player count"))
        st = Vector{Float64}[Float64.(s) for s in strategies]
        pf = Float64.(payoffs)
        pure = all(s -> maximum(s) >= 1.0 - tol, st)
        return new(st, pf, pure, sum(pf))
    end
end

"""
    expected_payoffs(g::BimatrixGame, x, y) -> Tuple{Float64,Float64}
    expected_payoffs(g::NormalFormGame, strategies) -> Vector{Float64}

Compute the multilinear expected payoff for each player under mixed-strategy profile
`(x, y)` (for a [`BimatrixGame`](@ref)) or `strategies` (for a [`NormalFormGame`](@ref)).
"""
function expected_payoffs(
        g::BimatrixGame, x::AbstractVector{<:Real},
        y::AbstractVector{<:Real}
    )
    m, n = size(g.A)
    xf = _check_simplex(x, m, "row strategy x")
    yf = _check_simplex(y, n, "column strategy y")
    u1 = dot(xf, g.A * yf)
    u2 = dot(xf, g.B * yf)
    return (u1, u2)
end

function expected_payoffs(
        g::NormalFormGame,
        strategies::AbstractVector{<:AbstractVector{<:Real}}
    )
    N = length(g.payoffs)
    length(strategies) == N ||
        throw(ArgumentError("expected $N strategies, got $(length(strategies))"))
    dims = size(g.payoffs[1])
    sig = Vector{Vector{Float64}}(undef, N)
    for p in 1:N
        sig[p] = _check_simplex(strategies[p], dims[p], "strategy for player $p")
    end
    out = zeros(Float64, N)
    for idx in CartesianIndices(dims)
        prob = 1.0
        for p in 1:N
            prob *= sig[p][idx[p]]
            prob == 0.0 && break
        end
        prob == 0.0 && continue
        for p in 1:N
            out[p] += prob * g.payoffs[p][idx]
        end
    end
    return out
end

"""
    best_responses(g::BimatrixGame, opponent_strategy; player = 1, tol = 1e-9) -> Vector{Int}
    best_responses(g::NormalFormGame, strategies, player; tol = 1e-9) -> Vector{Int}

Return the sorted indices of all pure actions that maximise `player`'s expected payoff
within `tol` against the opponent's (or opponents') mixed strategy.
"""
function best_responses(
        g::BimatrixGame, opponent_strategy::AbstractVector{<:Real};
        player::Integer = 1, tol::Real = 1.0e-9
    )
    tol >= 0 || throw(ArgumentError("tol must be nonnegative, got $tol"))
    m, n = size(g.A)
    if player == 1
        y = _check_simplex(opponent_strategy, n, "column strategy")
        u = g.A * y
        u_max = maximum(u)
        return findall(v -> v >= u_max - tol, u)
    elseif player == 2
        x = _check_simplex(opponent_strategy, m, "row strategy")
        v = vec(transpose(g.B) * x)
        v_max = maximum(v)
        return findall(val -> val >= v_max - tol, v)
    end
    return throw(ArgumentError("player must be 1 or 2 for BimatrixGame, got $player"))
end

function best_responses(
        g::NormalFormGame,
        strategies::AbstractVector{<:AbstractVector{<:Real}},
        player::Integer; tol::Real = 1.0e-9
    )
    N = length(g.payoffs)
    (1 <= player <= N) || throw(ArgumentError("player $player out of range 1:$N"))
    tol >= 0 || throw(ArgumentError("tol must be nonnegative, got $tol"))
    length(strategies) == N ||
        throw(ArgumentError("expected $N strategies, got $(length(strategies))"))
    dims = size(g.payoffs[1])
    sig = Vector{Vector{Float64}}(undef, N)
    for p in 1:N
        sig[p] = _check_simplex(strategies[p], dims[p], "strategy for player $p")
    end
    k_p = dims[player]
    u = zeros(Float64, k_p)
    U = g.payoffs[player]
    for idx in CartesianIndices(dims)
        prob = 1.0
        for p in 1:N
            p == player && continue
            prob *= sig[p][idx[p]]
            prob == 0.0 && break
        end
        prob == 0.0 && continue
        u[idx[player]] += prob * U[idx]
    end
    u_max = maximum(u)
    return findall(val -> val >= u_max - tol, u)
end

"""
    is_nash_equilibrium(g::BimatrixGame, x, y; tol = 1e-7) -> Bool
    is_nash_equilibrium(g::NormalFormGame, strategies; tol = 1e-7) -> Bool

Verify whether a mixed-strategy profile lies on the probability simplex and admits no
unilateral profitable deviation exceeding `tol`.
"""
function is_nash_equilibrium(
        g::BimatrixGame, x::AbstractVector{<:Real},
        y::AbstractVector{<:Real}; tol::Real = 1.0e-7
    )
    tol >= 0 || throw(ArgumentError("tol must be nonnegative, got $tol"))
    m, n = size(g.A)
    (length(x) == m && length(y) == n) || return false
    xf = Float64.(x)
    yf = Float64.(y)
    (all(isfinite, xf) && all(isfinite, yf)) || return false
    (all(v -> v >= -tol, xf) && all(v -> v >= -tol, yf)) || return false
    (abs(sum(xf) - 1.0) <= tol && abs(sum(yf) - 1.0) <= tol) || return false
    u1_vec = g.A * yf
    u2_vec = transpose(g.B) * xf
    u1 = dot(xf, u1_vec)
    u2 = dot(yf, u2_vec)
    return maximum(u1_vec) <= u1 + tol && maximum(u2_vec) <= u2 + tol
end

function is_nash_equilibrium(
        g::NormalFormGame,
        strategies::AbstractVector{<:AbstractVector{<:Real}};
        tol::Real = 1.0e-7
    )
    tol >= 0 || throw(ArgumentError("tol must be nonnegative, got $tol"))
    N = length(g.payoffs)
    length(strategies) == N || return false
    dims = size(g.payoffs[1])
    sig = Vector{Vector{Float64}}(undef, N)
    for p in 1:N
        length(strategies[p]) == dims[p] || return false
        sf = Float64.(strategies[p])
        (all(isfinite, sf) && all(v -> v >= -tol, sf) && abs(sum(sf) - 1.0) <= tol) ||
            return false
        sig[p] = sf
    end
    cur = expected_payoffs(g, sig)
    for p in 1:N
        k_p = dims[p]
        dev = zeros(Float64, k_p)
        U = g.payoffs[p]
        for idx in CartesianIndices(dims)
            prob = 1.0
            for q in 1:N
                q == p && continue
                prob *= sig[q][idx[q]]
                prob == 0.0 && break
            end
            prob == 0.0 && continue
            dev[idx[p]] += prob * U[idx]
        end
        maximum(dev) <= cur[p] + tol || return false
    end
    return true
end

"""
    pure_nash_equilibria(g::BimatrixGame; tol = 1e-9) -> Vector{NashEquilibrium}
    pure_nash_equilibria(g::NormalFormGame; tol = 1e-9) -> Vector{NashEquilibrium}

Enumerate every pure-strategy Nash equilibrium of `g`.
"""
function pure_nash_equilibria(g::BimatrixGame; tol::Real = 1.0e-9)
    tol >= 0 || throw(ArgumentError("tol must be nonnegative, got $tol"))
    m, n = size(g.A)
    col_max_A = vec(maximum(g.A; dims = 1))
    row_max_B = vec(maximum(g.B; dims = 2))
    eqs = NashEquilibrium[]
    for i in 1:m, j in 1:n
        if g.A[i, j] >= col_max_A[j] - tol && g.B[i, j] >= row_max_B[i] - tol
            x = zeros(Float64, m)
            y = zeros(Float64, n)
            x[i] = 1.0
            y[j] = 1.0
            push!(eqs, NashEquilibrium([x, y], [g.A[i, j], g.B[i, j]]; tol))
        end
    end
    return eqs
end

function pure_nash_equilibria(g::NormalFormGame; tol::Real = 1.0e-9)
    tol >= 0 || throw(ArgumentError("tol must be nonnegative, got $tol"))
    N = length(g.payoffs)
    dims = size(g.payoffs[1])
    eqs = NashEquilibrium[]
    for idx in CartesianIndices(dims)
        is_eq = true
        for p in 1:N
            cur_val = g.payoffs[p][idx]
            coords = collect(Tuple(idx))
            for a_alt in 1:dims[p]
                a_alt == idx[p] && continue
                coords[p] = a_alt
                if g.payoffs[p][coords...] > cur_val + tol
                    is_eq = false
                    break
                end
            end
            is_eq || break
        end
        if is_eq
            st = Vector{Vector{Float64}}(undef, N)
            pf = Vector{Float64}(undef, N)
            for p in 1:N
                v = zeros(Float64, dims[p])
                v[idx[p]] = 1.0
                st[p] = v
                pf[p] = g.payoffs[p][idx]
            end
            push!(eqs, NashEquilibrium(st, pf; tol))
        end
    end
    return eqs
end

# Generate all k-element sorted combinations from 1:n (no recursion / no Box closures).
function _combinations(n::Int, k::Int)
    out = Vector{Vector{Int}}()
    (k < 0 || k > n) && return out
    k == 0 && return [Int[]]
    comb = collect(1:k)
    while true
        push!(out, copy(comb))
        i = k
        while i >= 1 && comb[i] == n - k + i
            i -= 1
        end
        i < 1 && break
        comb[i] += 1
        for j in (i + 1):k
            comb[j] = comb[j - 1] + 1
        end
    end
    return out
end

function _solve_indifference(M::AbstractMatrix{Float64}, tol::Float64)
    k = size(M, 1)
    # Solve M * p = v * 1, 1' * p = 1 via (k+1)x(k+1) linear system.
    L = zeros(Float64, k + 1, k + 1)
    L[1:k, 1:k] .= M
    L[1:k, k + 1] .= -1.0
    L[k + 1, 1:k] .= 1.0
    rhs = zeros(Float64, k + 1)
    rhs[k + 1] = 1.0
    F = lu(L; check = false)
    issuccess(F) || return nothing
    # Guard against near-singular systems
    abs(_min_abs_diag(F.U)) > 1.0e-13 || return nothing
    sol = F \ rhs
    all(isfinite, sol) || return nothing
    p = sol[1:k]
    all(v -> v >= -tol, p) || return nothing
    p = max.(0.0, p)
    s = sum(p)
    s > tol || return nothing
    p ./= s
    return p
end

function _min_abs_diag(U::AbstractMatrix{Float64})
    n = min(size(U, 1), size(U, 2))
    mn = Inf
    for i in 1:n
        v = abs(U[i, i])
        if v < mn
            mn = v
        end
    end
    return mn
end

function _dedup_push!(eqs::Vector{NashEquilibrium}, cand::NashEquilibrium, tol::Float64)
    for existing in eqs
        d = 0.0
        for p in eachindex(existing.strategies)
            d += norm(existing.strategies[p] - cand.strategies[p], Inf)
        end
        d <= tol && return false
    end
    push!(eqs, cand)
    return true
end

"""
    mixed_nash_support_enumeration(g::BimatrixGame; tol = 1e-9,
                                   max_support = nothing) -> Vector{NashEquilibrium}

Find all non-degenerate pure and mixed Nash equilibria of a two-player [`BimatrixGame`](@ref)
by exact support enumeration (Mangasarian 1964; Porter, Nudelman & Shoham 2008).

For each equal support cardinality `k ∈ 1:min(m, n)` (capped by `max_support` if supplied),
every candidate pair of supports `(I, J)` of size `k` is solved via its exact `(k+1) × (k+1)`
linear indifference system, filtered for simplex feasibility and global best-response
optimality, and deduplicated.
"""
function mixed_nash_support_enumeration(
        g::BimatrixGame; tol::Real = 1.0e-9,
        max_support::Union{Nothing, Integer} = nothing
    )
    tol >= 0 || throw(ArgumentError("tol must be nonnegative, got $tol"))
    m, n = size(g.A)
    k_max = max_support === nothing ? min(m, n) : min(min(m, n), Int(max_support))
    k_max >= 1 || throw(ArgumentError("max_support must be >= 1, got $k_max"))
    tf = Float64(tol)
    eqs = NashEquilibrium[]
    # First include all pure equilibria (k = 1)
    for eq in pure_nash_equilibria(g; tol = tf)
        _dedup_push!(eqs, eq, max(1.0e-6, 100.0 * tf))
    end
    for k in 2:k_max
        row_supps = _combinations(m, k)
        col_supps = _combinations(n, k)
        for I_set in row_supps, J_set in col_supps
            y_sub = _solve_indifference(view(g.A, I_set, J_set), tf)
            y_sub === nothing && continue
            x_sub = _solve_indifference(transpose(view(g.B, I_set, J_set)), tf)
            x_sub === nothing && continue
            x = zeros(Float64, m)
            y = zeros(Float64, n)
            for (idx, r) in enumerate(I_set)
                x[r] = x_sub[idx]
            end
            for (idx, c) in enumerate(J_set)
                y[c] = y_sub[idx]
            end
            if is_nash_equilibrium(g, x, y; tol = max(tf, 1.0e-8))
                u1, u2 = expected_payoffs(g, x, y)
                cand = NashEquilibrium([x, y], [u1, u2]; tol = max(tf, 1.0e-8))
                _dedup_push!(eqs, cand, max(1.0e-6, 100.0 * tf))
            end
        end
    end
    return eqs
end

function _lex_pivot_row(
        T::Matrix{Float64}, enter_col::Int, lex_cols::Vector{Int},
        tol::Float64
    )
    nrows = size(T, 1)
    best_row = 0
    for r in 1:nrows
        a = T[r, enter_col]
        a > tol || continue
        if best_row == 0
            best_row = r
        else
            a_best = T[best_row, enter_col]
            for c in lex_cols
                diff = T[r, c] / a - T[best_row, c] / a_best
                if diff < -tol
                    best_row = r
                    break
                elseif diff > tol
                    break
                end
            end
        end
    end
    return best_row
end

function _gauss_jordan_pivot!(T::Matrix{Float64}, piv_row::Int, piv_col::Int)
    nrows, ncols = size(T)
    piv = T[piv_row, piv_col]
    for c in 1:ncols
        T[piv_row, c] /= piv
    end
    for r in 1:nrows
        r == piv_row && continue
        factor = T[r, piv_col]
        factor == 0.0 && continue
        for c in 1:ncols
            T[r, c] -= factor * T[piv_row, c]
        end
    end
    return nothing
end

"""
    lemke_howson(g::BimatrixGame; initial_label = 1, max_pivots = 10_000,
                 tol = 1e-11) -> NashEquilibrium

Compute a Nash equilibrium of a two-player [`BimatrixGame`](@ref) using the classic
**Lemke–Howson (1964)** complementary pivoting algorithm with lexicographic tie-breaking
(immune to degeneracy cycling).

`initial_label ∈ 1:(m + n)` selects the starting label dropped from the pair of artificial
best-response polytope origins; varying `initial_label` can locate distinct Nash equilibria
in multi-equilibrium games.
"""
function lemke_howson(
        g::BimatrixGame; initial_label::Integer = 1,
        max_pivots::Integer = 10_000, tol::Real = 1.0e-11
    )
    m, n = size(g.A)
    (1 <= initial_label <= m + n) ||
        throw(ArgumentError("initial_label must lie in 1:$(m + n), got $initial_label"))
    max_pivots >= 1 || throw(ArgumentError("max_pivots must be >= 1, got $max_pivots"))
    tol > 0 || throw(ArgumentError("tol must be positive, got $tol"))

    tf = Float64(tol)
    # Shift payoffs strictly positive (preserves all best responses and Nash equilibria).
    A_pos = g.A .- minimum(g.A) .+ 1.0
    B_pos = g.B .- minimum(g.B) .+ 1.0

    # Tableau 1 (Q: I_m * r + A_pos * y = 1), cols 1:m = r, cols (m+1):(m+n) = y, end = RHS
    T1 = zeros(Float64, m, m + n + 1)
    for i in 1:m
        T1[i, i] = 1.0
        T1[i, m + n + 1] = 1.0
    end
    T1[:, (m + 1):(m + n)] .= A_pos
    basis1 = collect(1:m)
    lex1 = vcat(m + n + 1, collect(1:m))

    # Tableau 2 (P: B_pos' * x + I_n * s = 1), cols 1:m = x, cols (m+1):(m+n) = s, end = RHS
    T2 = zeros(Float64, n, m + n + 1)
    T2[:, 1:m] .= transpose(B_pos)
    for j in 1:n
        T2[j, m + j] = 1.0
        T2[j, m + n + 1] = 1.0
    end
    basis2 = collect((m + 1):(m + n))
    lex2 = vcat(m + n + 1, collect((m + 1):(m + n)))

    init_lbl = Int(initial_label)
    # Labels 1:m are initially non-basic in T2; labels (m+1):(m+n) are non-basic in T1.
    active = init_lbl <= m ? 2 : 1
    enter = init_lbl

    converged = false
    for _ in 1:max_pivots
        if active == 1
            piv_row = _lex_pivot_row(T1, enter, lex1, tf)
            piv_row == 0 &&
                throw(
                EquilibriumError(
                    "Lemke–Howson unbounded pivot in Tableau 1 (entering label $enter)";
                    solver = :lemke_howson
                )
            )
            _gauss_jordan_pivot!(T1, piv_row, enter)
            leaving = basis1[piv_row]
            basis1[piv_row] = enter
        else
            piv_row = _lex_pivot_row(T2, enter, lex2, tf)
            piv_row == 0 &&
                throw(
                EquilibriumError(
                    "Lemke–Howson unbounded pivot in Tableau 2 (entering label $enter)";
                    solver = :lemke_howson
                )
            )
            _gauss_jordan_pivot!(T2, piv_row, enter)
            leaving = basis2[piv_row]
            basis2[piv_row] = enter
        end
        if leaving == init_lbl
            converged = true
            break
        end
        active = active == 1 ? 2 : 1
        enter = leaving
    end

    converged ||
        throw(
        EquilibriumError(
            "Lemke–Howson did not terminate within $max_pivots pivots";
            solver = :lemke_howson
        )
    )

    x_raw = zeros(Float64, m)
    for r in 1:n
        lbl = basis2[r]
        if 1 <= lbl <= m
            x_raw[lbl] = max(0.0, T2[r, end])
        end
    end
    y_raw = zeros(Float64, n)
    for r in 1:m
        lbl = basis1[r]
        if m + 1 <= lbl <= m + n
            y_raw[lbl - m] = max(0.0, T1[r, end])
        end
    end
    sx = sum(x_raw)
    sy = sum(y_raw)
    (sx > tf && sy > tf) ||
        throw(
        EquilibriumError(
            "Lemke–Howson terminated at a degenerate zero vector";
            solver = :lemke_howson
        )
    )
    x = x_raw ./ sx
    y = y_raw ./ sy
    u1, u2 = expected_payoffs(g, x, y)
    return NashEquilibrium([x, y], [u1, u2])
end

"""
    social_welfare(g::BimatrixGame, x, y) -> Float64
    social_welfare(g::NormalFormGame, strategies) -> Float64
    social_welfare(eq::NashEquilibrium) -> Float64

Return the utilitarian social welfare (sum of all players' expected payoffs).
"""
function social_welfare(
        g::BimatrixGame, x::AbstractVector{<:Real},
        y::AbstractVector{<:Real}
    )
    u1, u2 = expected_payoffs(g, x, y)
    return u1 + u2
end

function social_welfare(
        g::NormalFormGame,
        strategies::AbstractVector{<:AbstractVector{<:Real}}
    )
    return sum(expected_payoffs(g, strategies))
end

social_welfare(eq::NashEquilibrium) = eq.welfare

"""
    optimal_social_welfare(g::BimatrixGame) -> Float64
    optimal_social_welfare(g::NormalFormGame) -> Float64

Return the maximum utilitarian social welfare achievable over all joint outcomes (attained
at a pure-strategy profile because multilinear welfare is linear in each player's simplex).
"""
optimal_social_welfare(g::BimatrixGame) = maximum(g.A .+ g.B)

function optimal_social_welfare(g::NormalFormGame)
    tot = copy(g.payoffs[1])
    for p in 2:length(g.payoffs)
        tot .+= g.payoffs[p]
    end
    return maximum(tot)
end

"""
    price_of_anarchy(g::BimatrixGame; equilibria = nothing, tol = 1e-9,
                     cost_game = false) -> Float64

Compute the **Price of Anarchy** (Koutsoupias & Papadimitriou 1999; Roughgarden 2005):

- For welfare-maximisation games (`cost_game = false`, default):
  `W* / min_{σ ∈ NE} W(σ) ≥ 1`, where `W*` is [`optimal_social_welfare`](@ref) and the
  denominator is the worst-case Nash equilibrium social welfare (requires strictly positive
  `W*` and equilibrium welfare; returns `Inf` if `W* > 0` and worst equilibrium welfare
  is `≤ 0`).
- For cost-minimisation games (`cost_game = true`): `max_{σ ∈ NE} C(σ) / C* ≥ 1`.
"""
function price_of_anarchy(
        g::BimatrixGame;
        equilibria::Union{Nothing, AbstractVector{NashEquilibrium}} = nothing,
        tol::Real = 1.0e-9, cost_game::Bool = false
    )
    eqs = equilibria === nothing ? mixed_nash_support_enumeration(g; tol) : equilibria
    isempty(eqs) &&
        throw(
        EquilibriumError(
            "no Nash equilibria supplied or found for price_of_anarchy";
            solver = :price_of_anarchy
        )
    )
    ws = Float64[e.welfare for e in eqs]
    if cost_game
        c_opt = minimum(g.A .+ g.B)
        c_opt > 0.0 ||
            throw(ArgumentError("cost_game = true requires strictly positive optimal cost, got $c_opt"))
        return maximum(ws) / c_opt
    end
    w_opt = optimal_social_welfare(g)
    w_opt > 0.0 ||
        throw(ArgumentError("price_of_anarchy requires strictly positive optimal social welfare, got $w_opt"))
    w_min = minimum(ws)
    w_min <= 0.0 && return Inf
    return w_opt / w_min
end

"""
    price_of_stability(g::BimatrixGame; equilibria = nothing, tol = 1e-9,
                       cost_game = false) -> Float64

Compute the **Price of Stability**: `W* / max_{σ ∈ NE} W(σ) ≥ 1` (for welfare games) or
`min_{σ ∈ NE} C(σ) / C* ≥ 1` (for `cost_game = true`), comparing the socially optimal
outcome to the best Nash equilibrium. Always satisfies `1 ≤ PoS ≤ PoA`.
"""
function price_of_stability(
        g::BimatrixGame;
        equilibria::Union{Nothing, AbstractVector{NashEquilibrium}} = nothing,
        tol::Real = 1.0e-9, cost_game::Bool = false
    )
    eqs = equilibria === nothing ? mixed_nash_support_enumeration(g; tol) : equilibria
    isempty(eqs) &&
        throw(
        EquilibriumError(
            "no Nash equilibria supplied or found for price_of_stability";
            solver = :price_of_stability
        )
    )
    ws = Float64[e.welfare for e in eqs]
    if cost_game
        c_opt = minimum(g.A .+ g.B)
        c_opt > 0.0 ||
            throw(ArgumentError("cost_game = true requires strictly positive optimal cost, got $c_opt"))
        return minimum(ws) / c_opt
    end
    w_opt = optimal_social_welfare(g)
    w_opt > 0.0 ||
        throw(ArgumentError("price_of_stability requires strictly positive optimal social welfare, got $w_opt"))
    w_max = maximum(ws)
    w_max <= 0.0 && return Inf
    return w_opt / w_max
end

# ------------------------------------------------------------------------------
# Evolutionary Games: Replicator Dynamics & Exact ESS Check
# ------------------------------------------------------------------------------

"""
    ReplicatorSimulation

Immutable trajectory returned by [`simulate_replicator`](@ref). Fields:

- `times`: integration grid `Vector{Float64}`.
- `states`: `n_steps × n_strategies` matrix of simplex frequencies `x(t)`.
- `payoffs`: `n_steps × n_strategies` matrix of instantaneous strategy fitnesses `(A * x(t))`.
- `mean_fitness`: population mean fitness `x(t)' * A * x(t)` at each step.
- `strategy_names`: strategy labels `Vector{Symbol}`.
- `max_simplex_drift`: maximum `|sum(x(t)) - 1|` across the entire trajectory.
"""
struct ReplicatorSimulation
    times::Vector{Float64}
    states::Matrix{Float64}
    payoffs::Matrix{Float64}
    mean_fitness::Vector{Float64}
    strategy_names::Vector{Symbol}
    max_simplex_drift::Float64
end

"""
    replicator_rhs(A::AbstractMatrix{<:Real}, x::AbstractVector{<:Real}) -> Vector{Float64}

Continuous-time replicator vector field (Taylor & Jonker 1978; Hofbauer & Sigmund 1998):

```math
\\dot{x}_i = x_i \\bigl((A x)_i - x^\\top A x\\bigr).
```

Satisfies exact tangent-simplex invariance `sum(replicator_rhs(A, x)) == 0` whenever
`sum(x) == 1`.
"""
function replicator_rhs(A::AbstractMatrix{<:Real}, x::AbstractVector{<:Real})
    n, m = size(A)
    n == m ||
        throw(ArgumentError("evolutionary payoff matrix A must be square, got $(size(A))"))
    length(x) == n ||
        throw(ArgumentError("state vector x must have length $n, got $(length(x))"))
    fit = A * x
    sx = sum(x)
    f_bar = sx > 0.0 ? dot(x, fit) / sx : 0.0
    return Float64[x[i] * (fit[i] - f_bar) for i in 1:n]
end

"""
    simulate_replicator(A, x0; tspan = (0.0, 50.0), dt = 0.02,
                        strategy_names = nothing) -> ReplicatorSimulation

Integrate the continuous-time replicator equation [`replicator_rhs`](@ref) over `tspan`
using built-in fixed-step 4th-order Runge–Kutta (RK4). Because the replicator vector field
is identically tangent to the simplex (`sum(dx) == 0`), unprojected RK4 preserves
`sum(x(t)) == 1` to machine precision (`< 1e-14`) on every interior trajectory.
"""
function simulate_replicator(
        A::AbstractMatrix{<:Real}, x0::AbstractVector{<:Real};
        tspan::Tuple{Real, Real} = (0.0, 50.0), dt::Real = 0.02,
        strategy_names = nothing
    )
    n, m = size(A)
    n == m ||
        throw(ArgumentError("evolutionary payoff matrix A must be square, got $(size(A))"))
    Af = Matrix{Float64}(A)
    all(isfinite, Af) || throw(ArgumentError("payoff matrix A must be finite"))
    x = _check_simplex(x0, n, "initial state x0")
    x = max.(0.0, x)
    x ./= sum(x)
    t0, tf = Float64(tspan[1]), Float64(tspan[2])
    tf > t0 || throw(ArgumentError("tspan must satisfy t1 > t0, got $tspan"))
    dt > 0 || throw(ArgumentError("dt must be positive, got $dt"))
    snames = _check_unique_symbols(strategy_names, "s", n, "strategy_names")

    n_steps = max(1, ceil(Int, (tf - t0) / Float64(dt)))
    h = (tf - t0) / n_steps
    times = Vector{Float64}(undef, n_steps + 1)
    states = Matrix{Float64}(undef, n_steps + 1, n)
    payoffs = Matrix{Float64}(undef, n_steps + 1, n)
    mean_fit = Vector{Float64}(undef, n_steps + 1)

    max_drift = 0.0
    for k in 0:n_steps
        t = k == n_steps ? tf : t0 + k * h
        times[k + 1] = t
        fit = Af * x
        fbar = dot(x, fit)
        for i in 1:n
            states[k + 1, i] = x[i]
            payoffs[k + 1, i] = fit[i]
        end
        mean_fit[k + 1] = fbar
        drift = abs(sum(x) - 1.0)
        if drift > max_drift
            max_drift = drift
        end
        k == n_steps && break
        k1 = replicator_rhs(Af, x)
        k2 = replicator_rhs(Af, x .+ (0.5 * h) .* k1)
        k3 = replicator_rhs(Af, x .+ (0.5 * h) .* k2)
        k4 = replicator_rhs(Af, x .+ h .* k3)
        x = x .+ (h / 6.0) .* (k1 .+ 2.0 .* k2 .+ 2.0 .* k3 .+ k4)
        # Only intervene if an extreme step size causes negative roundoff below zero.
        if any(<(0.0), x)
            x = max.(0.0, x)
            s = sum(x)
            s > 0.0 && (x ./= s)
        end
    end
    return ReplicatorSimulation(times, states, payoffs, mean_fit, snames, max_drift)
end

# Orthonormal basis Q (k x (k-1)) for the hyperplane {z in R^k : sum(z) == 0}.
function _zero_sum_basis(k::Int)
    Q = zeros(Float64, k, k - 1)
    for j in 1:(k - 1)
        inv_norm = 1.0 / sqrt(Float64(j * (j + 1)))
        for i in 1:j
            Q[i, j] = inv_norm
        end
        Q[j + 1, j] = -Float64(j) * inv_norm
    end
    return Q
end

"""
    is_ess(A::AbstractMatrix{<:Real}, x::AbstractVector{<:Real}; tol = 1e-9) -> Bool

Exact **Maynard Smith & Price (1973)** check for whether mixed strategy `x ∈ Δ^{n-1}` is an
**Evolutionarily Stable Strategy (ESS)** of the symmetric two-player game with payoff
matrix `A` (where `A[i, j]` is the payoff to strategy `i` against strategy `j`).

Verifies both conditions:
1. **Symmetric Nash equilibrium**: `(A * x)[i] ≤ x' * A * x` for all `i`.
2. **Stability against alternative best responses**: `(y - x)' * A * (y - x) < 0` for every
   `y ∈ Δ_B \\ {x}` on the best-response carrier face `B = argmax_i (A * x)[i]`, checked
   algebraically via the spectral negative-definiteness and face-cone optimality conditions
   of the symmetric part `M = (A + A') / 2` on `{z : sum(z) == 0}`.
"""
function is_ess(A::AbstractMatrix{<:Real}, x::AbstractVector{<:Real}; tol::Real = 1.0e-9)
    n, m = size(A)
    n == m ||
        throw(ArgumentError("evolutionary payoff matrix A must be square, got $(size(A))"))
    tol >= 0 || throw(ArgumentError("tol must be nonnegative, got $tol"))
    tf = Float64(tol)
    Af = Matrix{Float64}(A)
    all(isfinite, Af) || throw(ArgumentError("payoff matrix A must be finite"))
    length(x) == n || return false
    xf = Float64.(x)
    (all(isfinite, xf) && all(v -> v >= -tf, xf) && abs(sum(xf) - 1.0) <= max(tf, 1.0e-7)) ||
        return false

    # 1. Symmetric Nash condition
    Ax = Af * xf
    u_star = dot(xf, Ax)
    maximum(Ax) <= u_star + max(tf, 1.0e-8) || return false

    supp = findall(v -> v > max(tf, 1.0e-8), xf)
    br = findall(v -> v >= u_star - max(tf, 1.0e-7), Ax)
    # Every strategy in supp must be a best response
    all(i -> i in br, supp) || return false

    # Strict pure Nash equilibrium (unique pure best response) is always an ESS.
    length(br) == 1 && return true

    # Symmetric quadratic form M = (A + A') / 2 restricted to best-response face B.
    M_full = 0.5 .* (Af .+ transpose(Af))
    extra = setdiff(br, supp)

    # Case A: x is in the relative interior of the best-response face (br == supp).
    if isempty(extra)
        Q = _zero_sum_basis(length(br))
        H = Symmetric(transpose(Q) * M_full[br, br] * Q)
        return maximum(eigvals(H)) < -tf
    end

    # Case B: boundary best-response face (extra = br \ supp is non-empty).
    # First check every pure vertex deviation y = e_j (j in extra):
    for j in extra
        z = -copy(xf)
        z[j] += 1.0
        dot(z, Af * z) < -tf || return false
    end
    # Check tangent space of support if |supp| >= 2:
    if length(supp) >= 2
        Qs = _zero_sum_basis(length(supp))
        Hs = Symmetric(transpose(Qs) * M_full[supp, supp] * Qs)
        maximum(eigvals(Hs)) < -tf || return false
    end

    # Global sufficiency check: if M is strictly negative definite on ALL of {z_B : 1'z = 0},
    # then it is certainly negative on the sub-cone C.
    Qb = _zero_sum_basis(length(br))
    Hb = Symmetric(transpose(Qb) * M_full[br, br] * Qb)
    maximum(eigvals(Hb)) < -tf && return true

    # Exact KKT face enumeration over non-empty subsets K of extra:
    # A global max of z' M z over C = {z_B : 1' z_B = 0, z_k >= 0 for k in extra, ||z||=1}
    # attains its maximum on some active face F = supp U K where it is an eigenvector of
    # Q_F' M_{F,F} Q_F with z_k >= 0 for all k in K.
    n_ext = length(extra)
    for mask in 1:((1 << n_ext) - 1)
        K = Int[extra[b] for b in 1:n_ext if (mask & (1 << (b - 1))) != 0]
        F = sort(vcat(supp, K))
        length(F) < 2 && continue
        Qf = _zero_sum_basis(length(F))
        Hf = Symmetric(transpose(Qf) * M_full[F, F] * Qf)
        eg = eigen(Hf)
        k_positions = Int[findfirst(==(k_idx), F) for k_idx in K]
        for (val_i, lam) in enumerate(eg.values)
            lam >= -tf || continue
            z_f = Qf * eg.vectors[:, val_i]
            # Check both orientations (+z_f and -z_f) for membership in cone C
            if all(pos -> z_f[pos] >= -tf, k_positions) ||
                    all(pos -> -z_f[pos] >= -tf, k_positions)
                return false
            end
        end
    end
    return true
end

"""
    find_ess(A::AbstractMatrix{<:Real}; tol = 1e-9) -> Vector{Vector{Float64}}

Find all Evolutionarily Stable Strategies of the symmetric game with payoff matrix `A` by
enumerating all symmetric Nash equilibria of `(A, A')` and filtering with [`is_ess`](@ref).
"""
function find_ess(A::AbstractMatrix{<:Real}; tol::Real = 1.0e-9)
    g = BimatrixGame(A)
    eqs = mixed_nash_support_enumeration(g; tol)
    out = Vector{Float64}[]
    tf = Float64(tol)
    for eq in eqs
        x, y = eq.strategies[1], eq.strategies[2]
        norm(x - y, Inf) <= max(1.0e-6, 100.0 * tf) || continue
        if is_ess(A, x; tol = tf)
            if all(prev -> norm(prev - x, Inf) > max(1.0e-6, 100.0 * tf), out)
                push!(out, copy(x))
            end
        end
    end
    return out
end
