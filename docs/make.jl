using Documenter
using EcologicalInterfaces
using SocioEcologicalGames

DocMeta.setdocmeta!(SocioEcologicalGames, :DocTestSetup, :(using SocioEcologicalGames);
                    recursive=true)

function tutorial_pages()
    dir = joinpath(@__DIR__, "src", "tutorials")
    isdir(dir) || return Pair{String,String}[]
    files = sort(filter(f -> endswith(f, ".md"), readdir(dir)))
    return map(files) do f
        title = f
        for line in eachline(joinpath(dir, f))
            m = match(r"^#\s+(.*)", line)
            if m !== nothing
                title = String(strip(m.captures[1]))
                break
            end
        end
        return title => "tutorials/" * f
    end
end

reference = Any["Categorical Blueprint" => "categorical.md",
                "API Reference" => ["Normal-Form, Evolutionary and Stackelberg Games" => "api/normal_form_stackelberg.md",
                                    "Dynamic Resource Games and Ostrom CPR" => "api/dynamic_cpr.md",
                                    "Cooperative Games, Mechanisms and MCDA" => "api/cooperative_mechanisms_mcda.md",
                                    "Interfaces, Extensions and Exceptions" => "api/interfaces_errors.md"]]

pages = Any["Home" => "index.md"]
tutorials = tutorial_pages()
isempty(tutorials) || push!(pages, "Case Studies" => tutorials)
append!(pages, reference)

has_commit = success(pipeline(`git -C $(@__DIR__) rev-parse HEAD`; stderr=devnull,
                              stdout=devnull))
ei_dir = pkgdir(EcologicalInterfaces)
remote_kw = if has_commit
    ei_remotes = ei_dir === nothing ? Dict{String,Any}() :
                 Dict{String,Any}(ei_dir => (Remotes.GitHub("ecorecipes",
                                                            "EcologicalInterfaces.jl"),
                                             "main"))
    (; repo=Remotes.GitHub("ecorecipes", "SocioEcologicalGames.jl"), remotes=ei_remotes)
else
    (; remotes=nothing)
end

# Strict build: no `warnonly`, so any missing docstring, broken `@ref`, or failing doctest
# fails the documentation build.
makedocs(;
         remote_kw...,
         modules=[SocioEcologicalGames, EcologicalInterfaces],
         checkdocs_ignored_modules=[EcologicalInterfaces],
         sitename="SocioEcologicalGames.jl",
         authors="Simon Frost",
         format=Documenter.HTML(;
                                prettyurls=get(ENV, "CI", "false") == "true",
                                canonical="https://ecorecipes.github.io/SocioEcologicalGames.jl",
                                repolink="https://github.com/ecorecipes/SocioEcologicalGames.jl",
                                edit_link="main"),
         pages=pages)

"--no-deploy" in ARGS || deploydocs(;
                                    repo="github.com/ecorecipes/SocioEcologicalGames.jl.git",
                                    devbranch="main")
