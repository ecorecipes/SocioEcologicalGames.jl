@testset "Conservation mechanism design (VCG, discriminatory, PES, offsets)" begin
    bids = ConservationBid[ConservationBid(:p1, 18.0, 18.0, 24.0),
                           ConservationBid(:p2, 25.0, 25.0, 35.0),
                           ConservationBid(:p3, 14.0, 14.0, 16.0),
                           ConservationBid(:p4, 32.0, 32.0, 40.0),
                           ConservationBid(:p5, 22.0, 22.0, 25.0),
                           ConservationBid(:p6, 29.0, 29.0, 31.0),
                           ConservationBid(:p7, 19.0, 19.0, 18.0),
                           ConservationBid(:p8, 36.0, 36.0, 38.0)]

    # 1. VCG reverse auction (target mode)
    vcg_t = reverse_auction_vcg(bids, 95.0; optimizer=HiGHS.Optimizer, mode=:target)
    @test vcg_t.mechanism === :vcg_target
    @test vcg_t.total_benefit >= 95.0
    @test vcg_t.total_payment >= vcg_t.total_true_cost - 1e-9
    @test all(i -> vcg_t.selected[i] ? vcg_t.payments[i] >= bids[i].bid - 1e-9 :
                   vcg_t.payments[i] == 0.0, eachindex(bids))
    @test all(s -> s >= -1e-9, vcg_t.landowner_surplus)
    @test Tables.istable(typeof(vcg_t))
    @test length(Tables.rows(vcg_t)) == length(bids)

    # Pivotal monopolist throws MechanismError unless reserve_cost supplied
    tiny_bids = [ConservationBid(:a, 10.0, 10.0, 60.0),
                 ConservationBid(:b, 12.0, 12.0, 50.0)]
    err_piv = try
        reverse_auction_vcg(tiny_bids, 80.0; optimizer=HiGHS.Optimizer, mode=:target)
        nothing
    catch e
        e
    end
    @test err_piv isa MechanismError
    @test err_piv.reason === :pivotal_monopolist
    vcg_res = reverse_auction_vcg(tiny_bids, 80.0; optimizer=HiGHS.Optimizer, mode=:target,
                                  reserve_cost=50.0)
    @test vcg_res.total_benefit == 110.0
    @test vcg_res.payments[1] ≈ 38.0 # 50 - 12
    @test vcg_res.payments[2] ≈ 40.0 # 50 - 10

    # Infeasible target throws MechanismError
    @test_throws MechanismError reverse_auction_vcg(tiny_bids, 500.0;
                                                    optimizer=HiGHS.Optimizer)

    # 2. VCG welfare mode with cardinality cap
    vcg_w = reverse_auction_vcg(bids, 0.9; optimizer=HiGHS.Optimizer, mode=:welfare,
                                max_winners=4)
    @test vcg_w.mechanism === :vcg_welfare
    @test count(vcg_w.selected) <= 4
    @test all(s -> s >= -1e-9, vcg_w.landowner_surplus)

    # 3. Discriminatory pay-as-bid reverse auctions (BCR greedy & exact MILP)
    disc_bcr = reverse_auction_discriminatory(bids, 80.0; mode=:benefit_cost_ratio)
    disc_milp = reverse_auction_discriminatory(bids, 80.0; mode=:milp,
                                               optimizer=HiGHS.Optimizer)
    @test disc_bcr.total_payment <= 80.0 + 1e-9
    @test disc_milp.total_payment <= 80.0 + 1e-9
    @test disc_milp.total_benefit >= disc_bcr.total_benefit - 1e-9
    # Under truthful bidding, discriminatory pays exact bid (zero surplus)
    @test disc_milp.information_rent ≈ 0.0

    # 4. Adverse-selection PES screening menu (Ferraro 2008 / Laffont-Tirole)
    pes = pes_contract_design(; benefit_value=10.0, low_cost=2.0, high_cost=5.0,
                              prob_low=0.4, cost_convexity=2.0)
    # Exact analytical checks: q_L = 10/2 = 5.0; virtual cost = 5 + (0.4/0.6)*3 = 7.0 => q_H = 10/7
    @test pes.low_cost_effort ≈ 5.0
    @test pes.low_cost_effort ≈ pes.first_best_efforts[1]
    @test pes.high_cost_effort ≈ 10.0 / 7.0
    @test pes.high_cost_effort < pes.first_best_efforts[2]
    @test pes.high_cost_rent ≈ 0.0
    @test pes.low_cost_rent > 0.0
    @test pes.efficiency_distortion > 0.0
    @test pes.ic_low_slack >= -1e-12
    @test pes.ic_high_slack >= -1e-12
    @test pes.ir_low_slack >= -1e-12
    @test pes.ir_high_slack >= -1e-12

    # 5. Biodiversity offset ratio multiplier
    off = biodiversity_offset_ratio(10.0; equivalence_ratio=1.5, time_lag=20.0,
                                    discount_rate=0.03, failure_prob=0.2,
                                    uncertainty_factor=1.25)
    @test off.time_lag_multiplier ≈ 1.03^20
    @test off.failure_risk_multiplier ≈ 1.25
    @test off.composite_ratio ≈ 1.5 * (1.03^20) * 1.25 * 1.25
    @test off.required_offset_units ≈ 10.0 * off.composite_ratio
    off_c = biodiversity_offset_ratio(10.0; time_lag=20.0, discount_rate=0.03,
                                      compounding=:continuous)
    @test off_c.time_lag_multiplier ≈ exp(0.6)

    # Display checks
    @test occursin("AuctionResult", sprint(show, vcg_t))
    @test occursin("AuctionResult", sprint(show, MIME("text/plain"), vcg_t))
    @test occursin("|", sprint(show, MIME("text/markdown"), vcg_t))
    @test occursin("<table>", sprint(show, MIME("text/html"), vcg_t))
end
