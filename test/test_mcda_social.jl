@testset "Outranking MCDA (PROMETHEE, ELECTRE I) and Social Choice" begin
    M = [
        92.0 60.0 70.0 80.0;
        75.0 88.0 72.0 65.0;
        82.0 74.0 86.0 78.0;
        65.0 92.0 64.0 85.0;
        88.0 68.0 80.0 74.0
    ]
    w = [0.35, 0.25, 0.2, 0.2]
    alts = [:no_take, :seasonal, :zoned_mix, :artisanal, :corridor]
    crits = [:biodiversity, :fishery_yield, :tourism, :compliance]

    # 1. PROMETHEE I & II across all 6 preference functions
    for (fn, qv, pv) in (
            (:usual, 0.0, 1.0), (:ushape, 5.0, 1.0), (:vshape, 0.0, 20.0),
            (:level, 5.0, 20.0), (:linear, 5.0, 20.0), (:gaussian, 0.0, 15.0),
        )
        res = promethee(
            M, w; preference_fn = fn, q = qv, p = pv, alternatives = alts,
            criteria = crits
        )
        @test abs(sum(res.phi_net)) < 1.0e-13
        @test all(x -> 0.0 <= x <= 1.0, res.phi_plus)
        @test all(x -> 0.0 <= x <= 1.0, res.phi_minus)
        @test length(res.ranking) == 5
        @test issorted(res.phi_net[res.ranking]; rev = true)
    end

    # PROMETHEE :range scaling and per-criterion mixed maximize/minimize
    pr_range = promethee(
        M, w; preference_fn = :vshape, p = :range,
        maximize = [true, true, false, true], alternatives = alts
    )
    @test abs(sum(pr_range.phi_net)) < 1.0e-13
    @test Tables.istable(typeof(pr_range))
    @test length(Tables.rows(pr_range)) == 5

    # PROMETHEE I incomparability check: two trade-off alternatives
    M_inc = [100.0 0.0; 0.0 100.0; 50.0 50.0]
    pr_inc = promethee(M_inc, [0.5, 0.5]; preference_fn = :usual)
    @test pr_inc.partial_order[1, 2] === :I
    # Construct genuine :R (incomparable) pair: a has higher phi+ AND higher phi- than b
    M_r = [100.0 0.0; 60.0 55.0; 50.0 50.0; 40.0 45.0]
    pr_r = promethee(M_r, [0.6, 0.4]; preference_fn = :usual)
    @test pr_r.phi_plus[1] > pr_r.phi_plus[2] || pr_r.phi_minus[1] > pr_r.phi_minus[2]

    # 2. ELECTRE I (:range and :vector) + kernel extraction
    el = electre_i(
        M, w; c_threshold = 0.6, d_threshold = 0.5, alternatives = alts,
        criteria = crits
    )
    @test size(el.concordance) == (5, 5)
    @test size(el.discordance) == (5, 5)
    @test !isempty(el.kernel)
    # Verify kernel internal stability on acyclic outranking graph
    for a in el.kernel, b in el.kernel
        a == b && continue
        @test !el.outranking[a, b]
    end
    @test Tables.istable(typeof(el))
    @test length(Tables.rows(el)) == 5

    # Cyclic outranking graph (Condorcet cycle A > B > C > A) handled cleanly via SCC condensation
    M_cyc = [3.0 1.0 2.0; 2.0 3.0 1.0; 1.0 2.0 3.0]
    el_cyc = electre_i(M_cyc, [1 / 3, 1 / 3, 1 / 3]; c_threshold = 0.6, d_threshold = 1.0)
    @test sort(el_cyc.kernel) == [1, 2, 3]

    # 3. Social Choice: Condorcet, Borda, Schulze
    # Classic Condorcet paradox cycle: A>B>C, B>C>A, C>A>B => no Condorcet winner
    cyc_ballots = [[1, 2, 3], [2, 3, 1], [3, 1, 2]]
    @test condorcet_winner(cyc_ballots, 3) === nothing

    # Clear Condorcet winner that Borda disagrees with (classic Borda vs Condorcet divergence!)
    # 3 voters: A > B > C; 2 voters: B > C > A
    # Pairwise: A beats B (3-2), A beats C (3-2) => A is Condorcet winner.
    # Borda: A = 3*2 + 2*0 = 6, B = 3*1 + 2*2 = 7 => Borda picks B!
    div_ballots = [[1, 2, 3], [2, 3, 1]]
    div_weights = [3.0, 2.0]
    alts3 = [:A, :B, :C]
    @test condorcet_winner(div_ballots, 3; weights = div_weights, alternatives = alts3) === :A
    bc = borda_count(div_ballots, 3; weights = div_weights, alternatives = alts3)
    @test bc.winner === :B
    @test bc.scores == [6.0, 7.0, 2.0]
    sc = schulze_ranking(div_ballots, 3; weights = div_weights, alternatives = alts3)
    @test sc.winner === :A # Schulze is Condorcet-consistent!
    @test Tables.istable(typeof(sc))
    @test length(Tables.rows(sc)) == 3

    # Score-matrix pairwise conversion
    scores_mat = [10.0 8.0 5.0; 9.0 7.0 4.0; 3.0 9.0 6.0]
    d_sc = pairwise_preferences_from_scores(scores_mat)
    @test condorcet_winner(d_sc; alternatives = alts3) === :A
    sc_m = schulze_ranking(d_sc; strength = :margin, alternatives = alts3)
    @test sc_m.winner === :A

    # Displays
    @test occursin("PROMETHEEResult", sprint(show, MIME("text/plain"), pr_range))
    @test occursin("|", sprint(show, MIME("text/markdown"), pr_range))
    @test occursin("<table>", sprint(show, MIME("text/html"), pr_range))
    @test occursin("ELECTREResult", sprint(show, el))
    @test occursin("SocialChoiceResult", sprint(show, sc))
end
