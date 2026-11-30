# Multi-Criteria Decision Analysis (Outranking) & Social Choice:
# 1. Brans & Vincke (1985) PROMETHEE I & II (six generalized preference functions).
# 2. Roy (1968) ELECTRE I (concordance, discordance, outranking graph & kernel).
# 3. Condorcet winner, Borda count, and Schulze (2011) Floyd–Warshall widest-path ranking.

function _normalize_weights(weights::AbstractVector{<:Real}, c::Int)
    length(weights) == c ||
        throw(ArgumentError("weights must have length $c (number of criteria), got $(length(weights))"))
    wf = Float64.(weights)
    all(w -> isfinite(w) && w >= 0.0, wf) ||
        throw(ArgumentError("weights must be finite and nonnegative"))
    s = sum(wf)
    s > 0.0 || throw(ArgumentError("weights must have strictly positive sum"))
    return wf ./ s
end

function _expand_per_criterion(val, c::Int, name::AbstractString)
    if val isa AbstractVector
        length(val) == c ||
            throw(ArgumentError("$name must be a scalar or vector of length $c, got $(length(val))"))
        return collect(val)
    end
    return fill(val, c)
end

function _promethee_pref(d::Float64, fn::Symbol, q::Float64, p::Float64)
    if fn === :usual
        return d > 0.0 ? 1.0 : 0.0
    elseif fn === :ushape || fn === :quasi
        return d > q ? 1.0 : 0.0
    elseif fn === :vshape
        d <= 0.0 && return 0.0
        p > 0.0 || throw(ArgumentError("PROMETHEE :vshape requires p > 0, got $p"))
        return d >= p ? 1.0 : d / p
    elseif fn === :level
        d <= q && return 0.0
        p > q || throw(ArgumentError("PROMETHEE :level requires p > q, got q=$q, p=$p"))
        return d <= p ? 0.5 : 1.0
    elseif fn === :linear
        d <= q && return 0.0
        p > q || throw(ArgumentError("PROMETHEE :linear requires p > q, got q=$q, p=$p"))
        return d >= p ? 1.0 : (d - q) / (p - q)
    elseif fn === :gaussian
        d <= 0.0 && return 0.0
        p > 0.0 ||
            throw(ArgumentError("PROMETHEE :gaussian requires sigma (p) > 0, got $p"))
        return 1.0 - exp(-(d * d) / (2.0 * p * p))
    end
    return throw(ArgumentError("unsupported PROMETHEE preference_fn :$fn; use :usual, :ushape, :vshape, :level, :linear, or :gaussian"))
end

"""
    PROMETHEEResult

Immutable PROMETHEE I & II outranking analysis returned by [`promethee`](@ref). Fields:

- `alternatives`, `criteria`: alternative and criterion labels.
- `weights`: normalised criterion weights (`sum(weights) == 1`).
- `preference_matrix`: `m × m` aggregated preference indices `π(a, b) ∈ [0, 1]`.
- `phi_plus`: leaving (positive) outranking flows `φ⁺(a)`.
- `phi_minus`: entering (negative) outranking flows `φ⁻(a)`.
- `phi_net`: PROMETHEE II net outranking flows `φ(a) = φ⁺(a) - φ⁻(a)` (exact zero-sum:
  `sum(phi_net) == 0`).
- `ranking`: indices sorted descending by `phi_net`.
- `ranked_alternatives`: alternative labels in PROMETHEE II rank order.
- `partial_order`: `m × m` PROMETHEE I relation matrix with entries `:P` (preferred),
  `:I` (indifferent), `:R` (incomparable), or `:none` (when `b` is preferred to `a` or
  on the diagonal).
"""
struct PROMETHEEResult
    alternatives::Vector{Symbol}
    criteria::Vector{Symbol}
    weights::Vector{Float64}
    preference_matrix::Matrix{Float64}
    phi_plus::Vector{Float64}
    phi_minus::Vector{Float64}
    phi_net::Vector{Float64}
    ranking::Vector{Int}
    ranked_alternatives::Vector{Symbol}
    partial_order::Matrix{Symbol}
end

"""
    promethee(decision_matrix, weights; preference_fn = :usual, q = 0.0, p = 1.0,
              maximize = true, alternatives = nothing, criteria = nothing,
              tol = 1e-12) -> PROMETHEEResult

Compute exact **Brans & Vincke (1985)** PROMETHEE I partial outranking and PROMETHEE II
complete net-flow ranking for `m` alternatives (rows) evaluated on `c` criteria (columns).

`preference_fn` may be a scalar `Symbol` or length-`c` vector selecting from `:usual`
(Type I), `:ushape`/`:quasi` (Type II, indifference threshold `q`), `:vshape` (Type III,
preference threshold `p`), `:level` (Type IV, thresholds `q < p`), `:linear` (Type V,
thresholds `q < p`), or `:gaussian` (Type VI, inflection parameter `p = σ`). Passing
`p = :range` sets each criterion's preference threshold `p_j` to its column range
`max(M[:, j]) - min(M[:, j])`.

Net flows identically satisfy `sum(result.phi_net) == 0`.
"""
function promethee(decision_matrix::AbstractMatrix{<:Real}, weights::AbstractVector{<:Real};
                   preference_fn::Union{Symbol,AbstractVector{Symbol}}=:usual,
                   q::Union{Real,AbstractVector{<:Real}}=0.0,
                   p::Union{Real,Symbol,AbstractVector{<:Real}}=1.0,
                   maximize::Union{Bool,AbstractVector{Bool}}=true,
                   alternatives=nothing, criteria=nothing, tol::Real=1e-12)
    m, c = size(decision_matrix)
    (m >= 2 && c >= 1) ||
        throw(ArgumentError("decision_matrix must have at least 2 alternatives and 1 criterion, got $(size(decision_matrix))"))
    M = Matrix{Float64}(decision_matrix)
    all(isfinite, M) || throw(ArgumentError("decision_matrix must be finite"))
    w = _normalize_weights(weights, c)
    fns = Symbol[_expand_per_criterion(preference_fn, c, "preference_fn")...]
    qs = Float64[_expand_per_criterion(q, c, "q")...]
    ps = if p === :range
        Float64[max(1e-15, maximum(view(M, :, j)) - minimum(view(M, :, j))) for j in 1:c]
    elseif p isa Symbol
        throw(ArgumentError("symbolic p must be :range, got :$p"))
    else
        Float64[_expand_per_criterion(p, c, "p")...]
    end
    maxv = Bool[_expand_per_criterion(maximize, c, "maximize")...]
    all(x -> isfinite(x) && x >= 0.0, qs) ||
        throw(ArgumentError("indifference thresholds q must be finite and nonnegative"))
    all(x -> isfinite(x) && x > 0.0, ps) ||
        throw(ArgumentError("preference thresholds p must be finite and positive"))

    anames = _check_unique_symbols(alternatives, "alt", m, "alternatives")
    cnames = _check_unique_symbols(criteria, "crit", c, "criteria")

    Pi = zeros(Float64, m, m)
    for a in 1:m, b in 1:m
        a == b && continue
        acc = 0.0
        for j in 1:c
            diff = maxv[j] ? (M[a, j] - M[b, j]) : (M[b, j] - M[a, j])
            acc += w[j] * _promethee_pref(diff, fns[j], qs[j], ps[j])
        end
        Pi[a, b] = acc
    end

    denom = Float64(m - 1)
    phi_plus = Float64[sum(view(Pi, a, :)) / denom for a in 1:m]
    phi_minus = Float64[sum(view(Pi, :, a)) / denom for a in 1:m]
    phi_net = phi_plus .- phi_minus

    ranking = sort(collect(1:m); by=a -> (-phi_net[a], -phi_plus[a], a))
    ranked_alts = Symbol[anames[i] for i in ranking]

    tf = Float64(tol)
    po = fill(:none, m, m)
    for a in 1:m, b in 1:m
        a == b && continue
        dp = phi_plus[a] - phi_plus[b]
        dm = phi_minus[a] - phi_minus[b]
        if abs(dp) <= tf && abs(dm) <= tf
            po[a, b] = :I
        elseif (dp > tf && dm < -tf) || (dp > tf && abs(dm) <= tf) ||
               (abs(dp) <= tf && dm < -tf)
            po[a, b] = :P
        elseif (dp > tf && dm > tf) || (dp < -tf && dm < -tf)
            po[a, b] = :R
        end
    end

    return PROMETHEEResult(anames, cnames, w, Pi, phi_plus, phi_minus, phi_net, ranking,
                           ranked_alts, po)
end

# ------------------------------------------------------------------------------
# Roy (1968) ELECTRE I Outranking & Graph Kernel
# ------------------------------------------------------------------------------

"""
    ELECTREResult

Immutable ELECTRE I outranking analysis returned by [`electre_i`](@ref). Fields:

- `alternatives`, `criteria`: alternative and criterion labels.
- `weights`: normalised criterion weights.
- `concordance`: `m × m` concordance matrix `C(a, b) ∈ [0, 1]`.
- `discordance`: `m × m` discordance matrix `D(a, b) ∈ [0, 1]`.
- `outranking`: `m × m` `BitMatrix` (`S[a, b] == true` iff `a ≠ b`, `C(a, b) ≥ c_threshold`,
  and `D(a, b) ≤ d_threshold`).
- `kernel`: indices of the outranking graph kernel (internally and externally stable
  shortlist of non-outranked alternatives; falls back to condensation-DAG sources when
  cycles exist).
- `kernel_alternatives`: symbol names of alternatives in `kernel`.
- `c_threshold`, `d_threshold`: concordance and discordance thresholds used.
"""
struct ELECTREResult
    alternatives::Vector{Symbol}
    criteria::Vector{Symbol}
    weights::Vector{Float64}
    concordance::Matrix{Float64}
    discordance::Matrix{Float64}
    outranking::BitMatrix
    kernel::Vector{Int}
    kernel_alternatives::Vector{Symbol}
    c_threshold::Float64
    d_threshold::Float64
end

# Compute strongly connected components (Kosaraju) and von Neumann–Morgenstern kernel of
# the condensation DAG (exact kernel for acyclic graphs; collapses cycles to indifference
# classes).
function _outranking_kernel(S::BitMatrix)
    m = size(S, 1)
    # 1. Kosaraju SCCs
    visited = falses(m)
    finish_order = Int[]
    for start in 1:m
        visited[start] && continue
        # Iterative DFS to avoid recursion limits and closures
        stack = Tuple{Int,Int}[(start, 0)]
        visited[start] = true
        while !isempty(stack)
            node, next_nb = pop!(stack)
            found_child = false
            for nb in (next_nb + 1):m
                if S[node, nb] && !visited[nb]
                    push!(stack, (node, nb))
                    visited[nb] = true
                    push!(stack, (nb, 0))
                    found_child = true
                    break
                end
            end
            found_child || push!(finish_order, node)
        end
    end

    comp = zeros(Int, m)
    n_comp = 0
    for node in reverse(finish_order)
        comp[node] != 0 && continue
        n_comp += 1
        stack = Int[node]
        comp[node] = n_comp
        while !isempty(stack)
            u = pop!(stack)
            for v in 1:m
                if S[v, u] && comp[v] == 0
                    comp[v] = n_comp
                    push!(stack, v)
                end
            end
        end
    end

    # 2. Condensation DAG adjacency
    dag = falses(n_comp, n_comp)
    for a in 1:m, b in 1:m
        if S[a, b] && comp[a] != comp[b]
            dag[comp[a], comp[b]] = true
        end
    end

    # 3. Exact kernel of DAG: iteratively add sources (in-degree 0) to kernel and remove
    # them plus all their out-neighbours.
    alive = trues(n_comp)
    in_kernel_comp = falses(n_comp)
    while any(alive)
        sources = Int[]
        for c_id in 1:n_comp
            alive[c_id] || continue
            has_in = false
            for p_id in 1:n_comp
                if alive[p_id] && dag[p_id, c_id]
                    has_in = true
                    break
                end
            end
            has_in || push!(sources, c_id)
        end
        isempty(sources) && break
        for s_id in sources
            in_kernel_comp[s_id] = true
            alive[s_id] = false
        end
        for s_id in sources, t_id in 1:n_comp
            if dag[s_id, t_id]
                alive[t_id] = false
            end
        end
    end

    return Int[i for i in 1:m if in_kernel_comp[comp[i]]]
end

"""
    electre_i(decision_matrix, weights; c_threshold = 0.7, d_threshold = 0.3,
              maximize = true, normalize = :range, alternatives = nothing,
              criteria = nothing, tol = 1e-12) -> ELECTREResult

Compute **Roy (1968)** ELECTRE I concordance and discordance matrices, outranking digraph
`S(a, b) ⟺ (C(a, b) ≥ c_threshold) ∧ (D(a, b) ≤ d_threshold)`, and outranking kernel.

- `normalize = :range` (default, Roy 1968): criterion differences are scaled by column
  range `R_j = max_k X_{k, j} - min_k X_{k, j}`, giving
  `D(a, b) = max_j max(0, (X_{b, j} - X_{a, j}) / R_j)`.
- `normalize = :vector`: column L2-normalised weighted matrix `V_{a, j} = w_j X_{a, j} / ‖X_j‖₂`
  with relative discordance `max_{j: V_{b,j} > V_{a,j}} (V_{b,j} - V_{a,j}) / max_j |V_{b,j} - V_{a,j}|`
  (matching R `RMCDA::apply.ELECTRE1`).
"""
function electre_i(decision_matrix::AbstractMatrix{<:Real}, weights::AbstractVector{<:Real};
                   c_threshold::Real=0.7, d_threshold::Real=0.3,
                   maximize::Union{Bool,AbstractVector{Bool}}=true,
                   normalize::Symbol=:range, alternatives=nothing, criteria=nothing,
                   tol::Real=1e-12)
    m, c = size(decision_matrix)
    (m >= 2 && c >= 1) ||
        throw(ArgumentError("decision_matrix must have at least 2 alternatives and 1 criterion"))
    M = Matrix{Float64}(decision_matrix)
    all(isfinite, M) || throw(ArgumentError("decision_matrix must be finite"))
    w = _normalize_weights(weights, c)
    ct = Float64(c_threshold)
    dt = Float64(d_threshold)
    (isfinite(ct) && 0.0 <= ct <= 1.0) ||
        throw(ArgumentError("c_threshold must lie in [0, 1], got $c_threshold"))
    (isfinite(dt) && 0.0 <= dt <= 1.0) ||
        throw(ArgumentError("d_threshold must lie in [0, 1], got $d_threshold"))
    maxv = Bool[_expand_per_criterion(maximize, c, "maximize")...]
    anames = _check_unique_symbols(alternatives, "alt", m, "alternatives")
    cnames = _check_unique_symbols(criteria, "crit", c, "criteria")
    tf = Float64(tol)

    # Orient criteria so higher is always better
    X = Matrix{Float64}(undef, m, c)
    for j in 1:c
        sgn = maxv[j] ? 1.0 : -1.0
        for a in 1:m
            X[a, j] = sgn * M[a, j]
        end
    end

    C = zeros(Float64, m, m)
    D = zeros(Float64, m, m)

    if normalize === :range
        ranges = Float64[maximum(view(X, :, j)) - minimum(view(X, :, j)) for j in 1:c]
        for a in 1:m, b in 1:m
            a == b && continue
            c_acc = 0.0
            d_max = 0.0
            for j in 1:c
                if X[a, j] >= X[b, j] - tf
                    c_acc += w[j]
                elseif ranges[j] > 0.0
                    d_val = (X[b, j] - X[a, j]) / ranges[j]
                    if d_val > d_max
                        d_max = d_val
                    end
                end
            end
            C[a, b] = c_acc
            D[a, b] = d_max
        end
    elseif normalize === :vector
        V = Matrix{Float64}(undef, m, c)
        for j in 1:c
            nrm = norm(view(X, :, j))
            scale = nrm > 0.0 ? w[j] / nrm : 0.0
            for a in 1:m
                V[a, j] = X[a, j] * scale
            end
        end
        for a in 1:m, b in 1:m
            a == b && continue
            c_acc = 0.0
            max_abs = 0.0
            max_dis = 0.0
            for j in 1:c
                if X[a, j] >= X[b, j] - tf
                    c_acc += w[j]
                end
                diff = V[b, j] - V[a, j]
                ad = abs(diff)
                if ad > max_abs
                    max_abs = ad
                end
                if diff > max_dis
                    max_dis = diff
                end
            end
            C[a, b] = c_acc
            D[a, b] = max_abs > 0.0 ? max_dis / max_abs : 0.0
        end
    else
        throw(ArgumentError("normalize must be :range or :vector, got :$normalize"))
    end

    S = falses(m, m)
    for a in 1:m, b in 1:m
        a == b && continue
        if C[a, b] >= ct - tf && D[a, b] <= dt + tf
            S[a, b] = true
        end
    end

    kern = _outranking_kernel(S)
    kern_names = Symbol[anames[i] for i in kern]
    return ELECTREResult(anames, cnames, w, C, D, S, kern, kern_names, ct, dt)
end

# ------------------------------------------------------------------------------
# Multi-Stakeholder Social Choice: Condorcet, Borda Count & Schulze Beatpath
# ------------------------------------------------------------------------------

"""
    SocialChoiceResult

Immutable multi-stakeholder social-choice aggregation returned by [`borda_count`](@ref) or
[`schulze_ranking`](@ref). Fields:

- `method`: `:borda` or `:schulze`.
- `alternatives`: alternative labels.
- `scores`: method-specific scores (Borda points or Schulze pairwise beatpath win counts).
- `ranking`: alternative indices sorted descending from best to worst.
- `ranked_alternatives`: alternative labels in ranked order.
- `winner`: unique top-ranked alternative label (or `nothing` if tied at the top).
- `pairwise_margins`: `m × m` net pairwise preference matrix `d[i, j] - d[j, i]`.
- `strongest_paths`: `m × m` Schulze widest-path matrix `p[i, j]` (`nothing` for `:borda`).
"""
struct SocialChoiceResult
    method::Symbol
    alternatives::Vector{Symbol}
    scores::Vector{Float64}
    ranking::Vector{Int}
    ranked_alternatives::Vector{Symbol}
    winner::Union{Nothing,Symbol}
    pairwise_margins::Matrix{Float64}
    strongest_paths::Union{Nothing,Matrix{Float64}}
end

"""
    pairwise_preferences(rankings, m; weights = nothing) -> Matrix{Float64}

Convert a collection of voter preference orderings `rankings` (each a permutation of `1:m`
ordered from most preferred `ballot[1]` to least preferred `ballot[m]`) into the `m × m`
pairwise preference matrix `d[i, j]` counting total voter weight strictly preferring `i` to
`j`.
"""
function pairwise_preferences(rankings::AbstractVector{<:AbstractVector{<:Integer}},
                              m::Integer;
                              weights::Union{Nothing,AbstractVector{<:Real}}=nothing)
    mi = Int(m)
    mi >= 2 || throw(ArgumentError("m must be >= 2, got $m"))
    nv = length(rankings)
    nv >= 1 || throw(ArgumentError("rankings must not be empty"))
    wv = weights === nothing ? ones(Float64, nv) : Float64.(weights)
    length(wv) == nv ||
        throw(ArgumentError("weights length $(length(wv)) must match number of rankings $nv"))
    all(w -> isfinite(w) && w >= 0.0, wv) ||
        throw(ArgumentError("voter weights must be finite and nonnegative"))

    d = zeros(Float64, mi, mi)
    for (v, ballot) in enumerate(rankings)
        length(ballot) == mi ||
            throw(ArgumentError("ballot $v must have length $mi, got $(length(ballot))"))
        seen = falses(mi)
        for a in ballot
            (1 <= a <= mi && !seen[a]) ||
                throw(ArgumentError("ballot $v must be a valid permutation of 1:$mi, got $ballot"))
            seen[a] = true
        end
        w_v = wv[v]
        for r1 in 1:(mi - 1)
            a = Int(ballot[r1])
            for r2 in (r1 + 1):mi
                b = Int(ballot[r2])
                d[a, b] += w_v
            end
        end
    end
    return d
end

"""
    pairwise_preferences_from_scores(score_matrix; weights = nothing) -> Matrix{Float64}

Convert an `n_voters × m` matrix of stakeholder utilities/scores (higher = more preferred)
into the `m × m` pairwise strict-preference matrix `d[i, j]`.
"""
function pairwise_preferences_from_scores(score_matrix::AbstractMatrix{<:Real};
                                          weights::Union{Nothing,AbstractVector{<:Real}}=nothing)
    nv, m = size(score_matrix)
    (nv >= 1 && m >= 2) ||
        throw(ArgumentError("score_matrix must have at least 1 voter and 2 alternatives"))
    all(isfinite, score_matrix) || throw(ArgumentError("score_matrix must be finite"))
    wv = weights === nothing ? ones(Float64, nv) : Float64.(weights)
    length(wv) == nv ||
        throw(ArgumentError("weights length $(length(wv)) must match number of voters $nv"))
    all(w -> isfinite(w) && w >= 0.0, wv) ||
        throw(ArgumentError("voter weights must be finite and nonnegative"))

    d = zeros(Float64, m, m)
    for v in 1:nv
        w_v = wv[v]
        for a in 1:m, b in 1:m
            a == b && continue
            if score_matrix[v, a] > score_matrix[v, b]
                d[a, b] += w_v
            end
        end
    end
    return d
end

function _validate_pairwise_matrix(d::AbstractMatrix{<:Real})
    m, n = size(d)
    (m == n && m >= 2) ||
        throw(ArgumentError("pairwise preference matrix d must be square with m >= 2, got $(size(d))"))
    df = Matrix{Float64}(d)
    all(x -> isfinite(x) && x >= 0.0, df) ||
        throw(ArgumentError("pairwise preference counts must be finite and nonnegative"))
    return df
end

"""
    condorcet_winner(d::AbstractMatrix{<:Real}; alternatives = nothing) -> Union{Nothing,Symbol}
    condorcet_winner(rankings, m; weights = nothing, alternatives = nothing) -> Union{Nothing,Symbol}

Return the **Condorcet winner** — the unique alternative beating every rival in head-to-head
pairwise majority (`d[i, j] > d[j, i]` for all `j ≠ i`) — or `nothing` if a Condorcet cycle
or pairwise tie prevents a strict majority winner.
"""
function condorcet_winner(d::AbstractMatrix{<:Real}; alternatives=nothing)
    df = _validate_pairwise_matrix(d)
    m = size(df, 1)
    anames = _check_unique_symbols(alternatives, "alt", m, "alternatives")
    for i in 1:m
        beats_all = true
        for j in 1:m
            i == j && continue
            if !(df[i, j] > df[j, i])
                beats_all = false
                break
            end
        end
        beats_all && return anames[i]
    end
    return nothing
end

function condorcet_winner(rankings::AbstractVector{<:AbstractVector{<:Integer}}, m::Integer;
                          weights::Union{Nothing,AbstractVector{<:Real}}=nothing,
                          alternatives=nothing)
    d = pairwise_preferences(rankings, m; weights)
    return condorcet_winner(d; alternatives)
end

"""
    borda_count(rankings, m; weights = nothing, alternatives = nothing) -> SocialChoiceResult
    borda_count(d::AbstractMatrix{<:Real}; alternatives = nothing) -> SocialChoiceResult

Compute the **Borda count** aggregation across voter rankings (awarding `m - r` points to
rank `r ∈ 1:m`, weighted by `weights`) or equivalently from a pairwise preference matrix
`d` via row sums `score[i] = ∑_{j ≠ i} d[i, j]`.
"""
function borda_count(d::AbstractMatrix{<:Real}; alternatives=nothing)
    df = _validate_pairwise_matrix(d)
    m = size(df, 1)
    anames = _check_unique_symbols(alternatives, "alt", m, "alternatives")
    scores = Float64[sum(df[i, j] for j in 1:m if j != i) for i in 1:m]
    ranking = sort(collect(1:m); by=i -> (-scores[i], i))
    ranked_alts = Symbol[anames[i] for i in ranking]
    top_tied = count(i -> abs(scores[i] - scores[ranking[1]]) <= 1e-12, 1:m) > 1
    winner = top_tied ? nothing : anames[ranking[1]]
    margins = df .- transpose(df)
    return SocialChoiceResult(:borda, anames, scores, ranking, ranked_alts, winner, margins,
                              nothing)
end

function borda_count(rankings::AbstractVector{<:AbstractVector{<:Integer}}, m::Integer;
                     weights::Union{Nothing,AbstractVector{<:Real}}=nothing,
                     alternatives=nothing)
    d = pairwise_preferences(rankings, m; weights)
    return borda_count(d; alternatives)
end

"""
    schulze_ranking(d::AbstractMatrix{<:Real}; strength = :winning_votes,
                    alternatives = nothing) -> SocialChoiceResult
    schulze_ranking(rankings, m; weights = nothing, strength = :winning_votes,
                    alternatives = nothing) -> SocialChoiceResult

Compute the exact **Schulze (2011)** beatpath ranking via the Floyd–Warshall widest-path
algorithm.

- `strength = :winning_votes` (default, Schulze 2011): initial directed edge strength is
  `p[i, j] = d[i, j]` if `d[i, j] > d[j, i]` else `0`.
- `strength = :margin`: initial directed edge strength is `max(0, d[i, j] - d[j, i])`.

The resulting strict binary relation `i ≻ j ⟺ p[i, j] > p[j, i]` is provably transitive,
satisfies Condorcet consistency (whenever a Condorcet winner exists, it is uniquely ranked
first), monotonicity, and independence of clones.
"""
function schulze_ranking(d::AbstractMatrix{<:Real}; strength::Symbol=:winning_votes,
                         alternatives=nothing)
    df = _validate_pairwise_matrix(d)
    m = size(df, 1)
    anames = _check_unique_symbols(alternatives, "alt", m, "alternatives")

    p = zeros(Float64, m, m)
    if strength === :winning_votes
        for i in 1:m, j in 1:m
            i == j && continue
            if df[i, j] > df[j, i]
                p[i, j] = df[i, j]
            end
        end
    elseif strength === :margin
        for i in 1:m, j in 1:m
            i == j && continue
            if df[i, j] > df[j, i]
                p[i, j] = df[i, j] - df[j, i]
            end
        end
    else
        throw(ArgumentError("strength must be :winning_votes or :margin, got :$strength"))
    end

    # Floyd–Warshall widest-path transitive closure
    for k in 1:m
        for i in 1:m
            i == k && continue
            pik = p[i, k]
            pik == 0.0 && continue
            for j in 1:m
                (j == i || j == k) && continue
                cand = min(pik, p[k, j])
                if cand > p[i, j]
                    p[i, j] = cand
                end
            end
        end
    end

    wins = Float64[Float64(count(j -> j != i && p[i, j] > p[j, i], 1:m)) for i in 1:m]
    net_strength = Float64[sum(view(p, i, :)) - sum(view(p, :, i)) for i in 1:m]
    ranking = sort(collect(1:m); by=i -> (-wins[i], -net_strength[i], i))
    ranked_alts = Symbol[anames[i] for i in ranking]
    # Unique Schulze winner beats all other alternatives or uniquely leads win counts
    top_wins = wins[ranking[1]]
    n_top = count(i -> wins[i] == top_wins, 1:m)
    winner = n_top == 1 ? anames[ranking[1]] : nothing
    margins = df .- transpose(df)
    return SocialChoiceResult(:schulze, anames, wins, ranking, ranked_alts, winner, margins,
                              p)
end

function schulze_ranking(rankings::AbstractVector{<:AbstractVector{<:Integer}}, m::Integer;
                         weights::Union{Nothing,AbstractVector{<:Real}}=nothing,
                         strength::Symbol=:winning_votes, alternatives=nothing)
    d = pairwise_preferences(rankings, m; weights)
    return schulze_ranking(d; strength, alternatives)
end
