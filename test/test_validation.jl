@testset "Cross-language validation against R and Python JSON fixtures" begin
    r_path = joinpath(@__DIR__, "fixtures", "validation", "r_games_reference.json")
    py_path = joinpath(@__DIR__, "fixtures", "validation", "python_games_reference.json")
    @test isfile(r_path)
    @test isfile(py_path)

    r_ref = JSON.parsefile(r_path)
    py_ref = JSON.parsefile(py_path)

    # Helper to reconstruct Julia matrix from JSON list-of-rows
    to_mat(rows) = Matrix{Float64}(reduce(vcat, (permutedims(Float64.(r)) for r in rows)))

    # ==========================================================================
    # Part 1: R CoopGame 0.2.2
    # ==========================================================================
    @testset "R CoopGame 0.2.2 parity" begin
        for key in ("mps_3p", "watershed_3p", "corridor_4p", "majority_3p")
            entry = r_ref["cooperative"][key]
            v = Float64.(entry["v"])
            n = Int(round(log2(length(v) + 1)))
            g = CooperativeGame(n, v; ordering = :cardinality)

            @test isapprox(shapley_value(g), Float64.(entry["shapley"]); atol = 1.0e-12)
            @test isapprox(
                banzhaf_index(g; normalized = false), Float64.(entry["banzhaf"]);
                atol = 1.0e-12
            )
            @test isapprox(
                banzhaf_index(g; normalized = true, scale_to_grand = true),
                Float64.(entry["normalized_banzhaf_value"]); atol = 1.0e-11
            )
            @test is_superadditive(g) == Bool(entry["is_superadditive"])
            @test is_convex_game(g) == Bool(entry["is_convex"])
            @test in_core(g, shapley_value(g)) == Bool(entry["shapley_in_core"])

            nuc = nucleolus(g; optimizer = HiGHS.Optimizer, imputation_set = true)
            pnuc = nucleolus(g; optimizer = HiGHS.Optimizer, imputation_set = false)
            @test isapprox(nuc, Float64.(entry["nucleolus"]); atol = 1.0e-6)
            @test isapprox(pnuc, Float64.(entry["prenucleolus"]); atol = 1.0e-6)
            @test in_core(g, nuc) == Bool(entry["nucleolus_in_core"])
        end
    end

    # ==========================================================================
    # Part 2: R EvolutionaryGames 0.1.2 + deSolve 1.42 replicator
    # ==========================================================================
    @testset "R EvolutionaryGames 0.1.2 ESS and replicator parity" begin
        for key in (
                "hawk_dove", "prisoners_dilemma", "stag_hunt", "rps_stable",
                "rps_zerosum",
            )
            entry = r_ref["evolutionary"][key]
            A = to_mat(entry["A"])
            ref_ess = [Float64.(v) for v in entry["ess"]]
            got_ess = find_ess(A)
            @test length(got_ess) == length(ref_ess)
            for r in ref_ess
                @test is_ess(A, r)
                @test any(g -> norm(g - r, Inf) < 1.0e-7, got_ess)
            end
        end

        # Replicator trajectories vs R deSolve LSODA
        hd = r_ref["evolutionary"]["hawk_dove"]
        sim_hd = simulate_replicator(
            to_mat(hd["A"]), [0.15, 0.85]; tspan = (0.0, 20.0),
            dt = 0.01
        )
        for (idx, t) in enumerate(Float64.(hd["times"]))
            k = round(Int, t / 0.01) + 1
            @test isapprox(sim_hd.states[k, 1], Float64(hd["x1"][idx]); atol = 1.0e-7)
            @test isapprox(sim_hd.states[k, 2], Float64(hd["x2"][idx]); atol = 1.0e-7)
        end

        rps = r_ref["evolutionary"]["rps_stable"]
        sim_rps = simulate_replicator(
            to_mat(rps["A"]), [0.5, 0.3, 0.2]; tspan = (0.0, 20.0),
            dt = 0.01
        )
        for (idx, t) in enumerate(Float64.(rps["times"]))
            k = round(Int, t / 0.01) + 1
            @test isapprox(sim_rps.states[k, 1], Float64(rps["x1"][idx]); atol = 1.0e-7)
            @test isapprox(sim_rps.states[k, 2], Float64(rps["x2"][idx]); atol = 1.0e-7)
            @test isapprox(sim_rps.states[k, 3], Float64(rps["x3"][idx]); atol = 1.0e-7)
        end
    end

    # ==========================================================================
    # Part 3: R RMCDA 0.3.1 PROMETHEE II parity (4x4 square benchmark)
    # Note: RMCDA 0.3.1 has documented upstream bugs on non-square PROMETHEE
    # and on ELECTRE I weight broadcasting (documented in validation/README.md);
    # non-square PROMETHEE and both ELECTRE I normalisations are validated to
    # < 1e-13 against independent Python numpy below.
    # ==========================================================================
    @testset "R RMCDA 0.3.1 PROMETHEE II parity" begin
        p4 = r_ref["mcda"]["promethee_4x4"]
        M4 = to_mat(p4["matrix"])
        w4 = Float64.(p4["weights"])
        pr4 = promethee(M4, w4; preference_fn = :vshape, p = :range)
        @test isapprox(pr4.phi_plus, Float64.(p4["phi_plus"]); atol = 1.0e-12)
        @test isapprox(pr4.phi_minus, Float64.(p4["phi_minus"]); atol = 1.0e-12)
        @test isapprox(pr4.phi_net, Float64.(p4["phi_net"]); atol = 1.0e-12)
    end

    # ==========================================================================
    # Part 4: R deSolve 1.42 Ostrom / Tavoni CPR Coupled ODEs
    # ==========================================================================
    @testset "R deSolve 1.42 Ostrom CPR ODE parity" begin
        cpr_r = r_ref["ostrom_cpr"]
        ts = Float64.(cpr_r["times"])
        m_base = OstromCPRModel()

        for (label, model) in (
                ("cooperation_basin", m_base),
                ("defection_basin", m_base),
                (
                    "interior_coexistence",
                    OstromCPRModel(;
                        ostracism_max = 0.6,
                        ostracism_steepness = 8.0,
                        ostracism_threshold = 0.2
                    ),
                ),
            )
            entry = cpr_r[label]
            u0 = Float64.(entry["u0"])
            sim = simulate_cpr(model; tspan = (0.0, 120.0), dt = 0.02, u0 = u0)
            ref_R = Float64.(entry["resource"])
            ref_fc = Float64.(entry["cooperators"])
            for (idx, t) in enumerate(ts)
                k = round(Int, t / 0.02) + 1
                @test isapprox(sim.resource[k], ref_R[idx]; atol = 1.0e-6)
                @test isapprox(sim.cooperators[k], ref_fc[idx]; atol = 1.0e-6)
            end
        end
    end

    # ==========================================================================
    # Part 5: Python numpy/scipy Reference Fixtures
    # ==========================================================================
    @testset "Python numpy/scipy bimatrix Nash, Stackelberg, Fish War, VCG, MCDA & Schulze" begin
        # 5a. Bimatrix support-enumeration Nash equilibria
        for key in (
                "battle_of_sexes", "matching_pennies", "asymmetric_3x3",
                "enforcement_4site_nash",
            )
            entry = py_ref["bimatrix_nash"][key]
            bg = BimatrixGame(to_mat(entry["A"]), to_mat(entry["B"]))
            got = mixed_nash_support_enumeration(bg)
            ref = entry["equilibria"]
            @test length(got) == length(ref)
            for r in ref
                rx, ry = Float64.(r["x"]), Float64.(r["y"])
                @test any(
                    g -> norm(g.strategies[1] - rx, Inf) < 1.0e-8 &&
                        norm(g.strategies[2] - ry, Inf) < 1.0e-8, got
                )
            end
        end

        # 5b. Stackelberg SSE via scipy.optimize.linprog
        cs = py_ref["stackelberg"]["conitzer_sandholm_2x2"]
        sg_cs = StackelbergGame(to_mat(cs["UL"]), to_mat(cs["UF"]))
        sol_cs = solve_stackelberg(sg_cs; optimizer = HiGHS.Optimizer)
        @test isapprox(
            sol_cs.leader_payoff, Float64(cs["sse"]["leader_payoff"]);
            atol = 1.0e-10
        )
        @test isapprox(
            sol_cs.leader_strategy, Float64.(cs["sse"]["leader_strategy"]);
            atol = 1.0e-9
        )
        @test sol_cs.follower_action == Int(cs["sse"]["follower_action"])

        e4_py = py_ref["stackelberg"]["enforcement_4site_M1"]
        ceg4 = ConservationEnforcementGame(;
            ecological_value = Float64.(e4_py["V"]),
            poacher_reward = Float64.(e4_py["R"]),
            poacher_penalty = Float64.(e4_py["P"]),
            ranger_interdiction_bonus = Float64.(e4_py["B"]),
            detection_prob = Float64.(e4_py["D"]),
            patrol_budget = 1.0
        )
        sol_e4 = solve_enforcement_game(ceg4; optimizer = HiGHS.Optimizer)
        @test isapprox(
            sol_e4.leader_payoff, Float64(e4_py["sse"]["leader_payoff"]);
            atol = 1.0e-9
        )
        @test isapprox(
            sol_e4.poacher_payoff, Float64(e4_py["sse"]["follower_payoff"]);
            atol = 1.0e-9
        )

        e5_py = py_ref["stackelberg"]["enforcement_5site_M2"]
        ceg5 = ConservationEnforcementGame(;
            ecological_value = Float64.(e5_py["V"]),
            poacher_reward = Float64.(e5_py["R"]),
            poacher_penalty = Float64.(e5_py["P"]),
            ranger_interdiction_bonus = Float64.(e5_py["B"]),
            detection_prob = Float64.(e5_py["D"]),
            patrol_budget = Float64(e5_py["budget"])
        )
        sol_e5 = solve_enforcement_game(ceg5; optimizer = HiGHS.Optimizer)
        @test isapprox(
            sol_e5.leader_payoff, Float64(e5_py["sse"]["leader_payoff"]);
            atol = 1.0e-9
        )
        @test isapprox(
            sol_e5.poacher_payoff, Float64(e5_py["sse"]["poacher_payoff"]);
            atol = 1.0e-9
        )

        # 5c. Levhari-Mirman Great Fish War
        for key in ("N1", "N2", "N3", "N5", "asymmetric_N2")
            entry = py_ref["great_fish_war"][key]
            m = GreatFishWarModel(Float64(entry["alpha"]), Float64.(entry["betas"]))
            eq = solve_fish_war(m)
            @test isapprox(
                eq.nash_harvest_rates, Float64.(entry["nash_harvest_rates"]);
                atol = 1.0e-13
            )
            @test isapprox(
                eq.nash_escapement_rate, Float64(entry["nash_escapement_rate"]);
                atol = 1.0e-13
            )
            @test isapprox(
                eq.nash_steady_state, Float64(entry["nash_steady_state"]);
                atol = 1.0e-13
            )
            @test isapprox(
                eq.coop_steady_state, Float64(entry["coop_steady_state"]);
                atol = 1.0e-13
            )
            @test isapprox(eq.biomass_ratio, Float64(entry["biomass_ratio"]); atol = 1.0e-13)
            x0 = Float64(entry["x0"])
            @test isapprox(
                fish_war_value(eq, x0; regime = :nash),
                Float64.(entry["V_nash_x0"]); atol = 1.0e-12
            )
            @test isapprox(
                fish_war_value(eq, x0; regime = :cooperative),
                Float64.(entry["V_coop_x0"]); atol = 1.0e-12
            )
        end

        # 5d. VCG reverse auction vs brute-force subset enumeration
        vcg_py = py_ref["vcg_auction"]
        bids = ConservationBid[
            ConservationBid(
                Symbol(b["id"]), Float64(b["cost"]),
                Float64(b["cost"]), Float64(b["benefit"])
            )
                for b in vcg_py["bids"]
        ]
        vt_ref = vcg_py["target_95"]
        vt_got = reverse_auction_vcg(
            bids, Float64(vt_ref["target"]);
            optimizer = HiGHS.Optimizer, mode = :target
        )
        @test collect(vt_got.selected) == Bool.(vt_ref["selected"])
        @test isapprox(vt_got.payments, Float64.(vt_ref["payments"]); atol = 1.0e-9)

        vw_ref = vcg_py["welfare_lam09_k4"]
        vw_got = reverse_auction_vcg(
            bids, Float64(vw_ref["lambda"]);
            optimizer = HiGHS.Optimizer, mode = :welfare,
            max_winners = Int(vw_ref["max_winners"])
        )
        @test collect(vw_got.selected) == Bool.(vw_ref["selected"])
        @test isapprox(vw_got.payments, Float64.(vw_ref["payments"]); atol = 1.0e-9)

        # 5e. Non-square PROMETHEE, ELECTRE range, & Schulze 45-voter benchmark
        ms = py_ref["mcda_social"]
        M54 = to_mat(ms["matrix_5x4"])
        w54 = Float64.(ms["weights_5x4"])
        for (k, fn, qv, pv) in (
                ("promethee_usual", :usual, 0.0, 1.0),
                ("promethee_vshape", :vshape, 0.0, 20.0),
                ("promethee_level", :level, 5.0, 20.0),
                ("promethee_linear", :linear, 5.0, 20.0),
            )
            pr = promethee(M54, w54; preference_fn = fn, q = qv, p = pv)
            @test isapprox(pr.phi_plus, Float64.(ms[k]["phi_plus"]); atol = 1.0e-13)
            @test isapprox(pr.phi_minus, Float64.(ms[k]["phi_minus"]); atol = 1.0e-13)
            @test isapprox(pr.phi_net, Float64.(ms[k]["phi_net"]); atol = 1.0e-13)
        end
        el_r = electre_i(M54, w54; normalize = :range)
        @test isapprox(
            el_r.concordance, to_mat(ms["electre_range"]["concordance"]);
            atol = 1.0e-13
        )
        @test isapprox(
            el_r.discordance, to_mat(ms["electre_range"]["discordance"]);
            atol = 1.0e-13
        )
        el_v = electre_i(M54, w54; normalize = :vector)
        @test isapprox(
            el_v.concordance, to_mat(ms["electre_vector"]["concordance"]);
            atol = 1.0e-13
        )
        @test isapprox(
            el_v.discordance, to_mat(ms["electre_vector"]["discordance"]);
            atol = 1.0e-13
        )

        sch = ms["schulze_45voters"]
        sc_got = schulze_ranking(
            to_mat(sch["pairwise"]);
            alternatives = [:A, :B, :C, :D, :E]
        )
        @test isapprox(sc_got.strongest_paths, to_mat(sch["strongest_paths"]); atol = 1.0e-12)
        @test sc_got.ranking == Int.(sch["ranking"])
        @test sc_got.ranked_alternatives == [:E, :A, :C, :B, :D]
        @test sc_got.winner === :E

        # 5f. Ostrom CPR analytical Jacobian vs Python central FD Jacobian
        jf = py_ref["cpr_jacobian_fd"]
        m_int = OstromCPRModel(;
            ostracism_max = 0.6, ostracism_steepness = 8.0,
            ostracism_threshold = 0.2
        )
        @test isapprox(
            cpr_jacobian(m_int, Float64.(jf["u"])), to_mat(jf["jacobian"]);
            atol = 1.0e-7
        )
    end
end
