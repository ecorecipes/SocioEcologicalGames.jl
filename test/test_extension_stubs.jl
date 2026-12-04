@testset "Weak-dependency extension stubs before loading" begin
    sg = StackelbergGame([2.0 4.0; 1.0 3.0], [1.0 0.0; 0.0 1.0])
    err_st = try
        stackelberg_decision_problem([:s1 => [0.5, 0.5]], [:base => sg])
        nothing
    catch e
        e
    end
    @test err_st isa MissingGameExtensionError
    @test err_st.operation === :stackelberg_decision_problem
    @test err_st.package === :DecisionAnalysis
    @test occursin("DecisionAnalysis", sprint(showerror, err_st))

    cpr = OstromCPRModel()
    err_gov = try
        governance_decision_problem(
            cpr, [:bau => no_intervention], [:base => (;)];
            tspan = (0.0, 20.0)
        )
        nothing
    catch e
        e
    end
    @test err_gov isa MissingGameExtensionError
    @test err_gov.operation === :governance_decision_problem
    @test err_gov.package === :DecisionAnalysis

    pa_game = MultitaskAgencyGame()
    err_pa = try
        goodhart_blackwell_audit(pa_game, nothing, nothing)
        nothing
    catch e
        e
    end
    @test err_pa isa MissingGameExtensionError
    @test err_pa.operation === :goodhart_blackwell_audit
    @test err_pa.package === :DecisionAnalysis

    fw = GreatFishWarModel(2, 0.6, 0.9)
    err_am1 = try
        fishery_game_to_mdp(fw)
        nothing
    catch e
        e
    end
    @test err_am1 isa MissingGameExtensionError
    @test err_am1.operation === :fishery_game_to_mdp
    @test err_am1.package === :AdaptiveManagement
    @test occursin("AdaptiveManagement", sprint(showerror, err_am1))

    dmg = discretize_fish_war_game(
        fw; biomass_grid = [0.2, 0.5, 0.8],
        harvest_fractions = [0.15, 0.3]
    )
    err_am2 = try
        fishery_game_to_mdp(dmg)
        nothing
    catch e
        e
    end
    @test err_am2 isa MissingGameExtensionError
    @test err_am2.operation === :fishery_game_to_mdp
    @test err_am2.package === :AdaptiveManagement
end
