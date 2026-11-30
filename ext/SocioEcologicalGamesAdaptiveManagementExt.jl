module SocioEcologicalGamesAdaptiveManagementExt

using AdaptiveManagement: AdaptiveManagement, EcologicalMDP
using SocioEcologicalGames: SocioEcologicalGames, DiscreteMarkovGame, GreatFishWarModel,
                            MarkovGameSolution, solve_fish_war
using Statistics: mean

function _interp_col!(col::AbstractVector{Float64}, x_next::Float64,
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

function _fishery_game_to_mdp(model::GreatFishWarModel;
                              biomass_grid::AbstractVector{<:Real}=collect(0.05:0.05:1.0),
                              harvest_fractions::AbstractVector{<:Real}=collect(0.05:0.05:0.85),
                              mode::Symbol=:cooperative,
                              opponent_harvest_rate::Union{Nothing,Real}=nothing,
                              per_player::Bool=true, process_noise::Real=0.0,
                              horizon::Union{Nothing,Integer}=nothing,
                              baseline::Union{Nothing,Symbol}=nothing)
    grid = sort(Float64.(biomass_grid))
    S = length(grid)
    S >= 2 || throw(ArgumentError("biomass_grid must have at least 2 points"))
    all(>(0.0), grid) || throw(ArgumentError("biomass_grid entries must be positive"))
    allunique(grid) || throw(ArgumentError("biomass_grid entries must be distinct"))

    hgrid = Float64.(harvest_fractions)
    nA = length(hgrid)
    nA >= 1 || throw(ArgumentError("harvest_fractions must be non-empty"))
    all(h -> isfinite(h) && 0.0 < h < 1.0, hgrid) ||
        throw(ArgumentError("harvest_fractions must lie strictly in (0, 1)"))

    σ = Float64(process_noise)
    (isfinite(σ) && σ >= 0.0) ||
        throw(ArgumentError("process_noise must be finite and nonnegative, got $process_noise"))

    N = model.n_players
    eq = solve_fish_war(model)
    opp_total = if mode === :cooperative
        0.0
    elseif mode === :best_response
        if N == 1
            0.0
        else
            r_opp = opponent_harvest_rate === nothing ?
                    mean(view(eq.nash_harvest_rates, 2:N)) : Float64(opponent_harvest_rate)
            (isfinite(r_opp) && 0.0 <= r_opp < 1.0) ||
                throw(ArgumentError("opponent_harvest_rate must lie in [0, 1), got $r_opp"))
            (N - 1) * r_opp
        end
    else
        throw(ArgumentError("mode must be :cooperative or :best_response, got :$mode"))
    end

    maximum(hgrid) + opp_total < 1.0 ||
        throw(ArgumentError("max(harvest_fractions) ($(maximum(hgrid))) + rival harvest ($opp_total) must be < 1.0"))

    shocks, weights = if σ == 0.0
        ([1.0], [1.0])
    else
        c_norm = -0.5 * σ^2
        z = sqrt(3.0) * σ
        ([exp(c_norm - z), exp(c_norm), exp(c_norm + z)], [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0])
    end

    states = Symbol[Symbol("x_", i) for i in 1:S]
    actions = Symbol[Symbol("h_", round(Int, 1000 * hgrid[a])) for a in 1:nA]
    Ts = [zeros(Float64, S, S) for _ in 1:nA]
    R = Matrix{Float64}(undef, nA, S)

    for a in 1:nA
        h = hgrid[a]
        esc_frac = 1.0 - h - opp_total
        T_a = Ts[a]
        for s in 1:S
            x = grid[s]
            if mode === :cooperative
                c_each = (h * x) / N
                R[a, s] = per_player ? log(c_each) : N * log(c_each)
            else
                c_self = h * x
                R[a, s] = log(c_self)
            end
            x_det = (esc_frac * x)^model.alpha
            col = view(T_a, :, s)
            for q in eachindex(shocks)
                _interp_col!(col, x_det * shocks[q], grid, weights[q])
            end
        end
    end

    disc = mode === :cooperative ? mean(model.beta) : model.beta[1]
    return EcologicalMDP(states, actions, Ts, R; discount=disc, horizon, baseline)
end

function _markov_game_to_mdp(game::DiscreteMarkovGame; mode::Symbol=:best_response,
                             player::Integer=1, opponent_policy=nothing,
                             horizon::Union{Nothing,Integer}=nothing,
                             baseline::Union{Nothing,Symbol}=nothing)
    S = length(game.states)
    m = length(game.actions_1)
    n = length(game.actions_2)

    if mode === :cooperative
        # Joint cooperative social planner over all (a1, a2) pairs maximising R1 + R2
        nA = m * n
        actions = Vector{Symbol}(undef, nA)
        Ts = [zeros(Float64, S, S) for _ in 1:nA]
        R = Matrix{Float64}(undef, nA, S)
        idx = 0
        for i in 1:m, j in 1:n
            idx += 1
            actions[idx] = Symbol(game.actions_1[i], :__, game.actions_2[j])
            for s in 1:S
                R[idx, s] = game.rewards_1[s, i, j] + game.rewards_2[s, i, j]
                Ts[idx][:, s] .= view(game.transitions, :, s, i, j)
            end
        end
        return EcologicalMDP(game.states, actions, Ts, R; discount=game.discount, horizon,
                             baseline)
    elseif mode === :best_response
        (player == 1 || player == 2) ||
            throw(ArgumentError("player must be 1 or 2, got $player"))
        n_self = player == 1 ? m : n
        n_opp = player == 1 ? n : m
        opp_pi = if opponent_policy === nothing
            fill(1.0 / n_opp, S, n_opp)
        elseif opponent_policy isa MarkovGameSolution
            player == 1 ? opponent_policy.policy_2 : opponent_policy.policy_1
        elseif opponent_policy isa AbstractMatrix{<:Real}
            Matrix{Float64}(opponent_policy)
        else
            throw(ArgumentError("opponent_policy must be nothing, a MarkovGameSolution, or an S × n_opp policy matrix"))
        end
        size(opp_pi) == (S, n_opp) ||
            throw(ArgumentError("opponent_policy must have size ($S, $n_opp), got $(size(opp_pi))"))

        actions = player == 1 ? copy(game.actions_1) : copy(game.actions_2)
        Ts = [zeros(Float64, S, S) for _ in 1:n_self]
        R = zeros(Float64, n_self, S)
        for a in 1:n_self, s in 1:S
            for b in 1:n_opp
                pb = opp_pi[s, b]
                pb == 0.0 && continue
                if player == 1
                    R[a, s] += pb * game.rewards_1[s, a, b]
                    Ts[a][:, s] .+= pb .* view(game.transitions, :, s, a, b)
                else
                    R[a, s] += pb * game.rewards_2[s, b, a]
                    Ts[a][:, s] .+= pb .* view(game.transitions, :, s, b, a)
                end
            end
        end
        return EcologicalMDP(game.states, actions, Ts, R; discount=game.discount, horizon,
                             baseline)
    end
    return throw(ArgumentError("mode must be :best_response or :cooperative, got :$mode"))
end

end # module SocioEcologicalGamesAdaptiveManagementExt
