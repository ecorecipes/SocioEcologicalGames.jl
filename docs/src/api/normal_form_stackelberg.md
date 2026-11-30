# Normal-Form, Evolutionary and Stackelberg Games

## Normal-Form Games and Nash Equilibria

```@docs
BimatrixGame
NormalFormGame
NashEquilibrium
expected_payoffs
best_responses
is_nash_equilibrium
pure_nash_equilibria
mixed_nash_support_enumeration
lemke_howson
social_welfare
optimal_social_welfare
price_of_anarchy
price_of_stability
```

## Evolutionary Games and Replicator Dynamics

```@docs
ReplicatorSimulation
replicator_rhs
simulate_replicator
is_ess
find_ess
```

## Stackelberg Leader–Follower and Conservation Enforcement Games

```@docs
StackelbergGame
StackelbergSolution
stackelberg_subproblem
solve_stackelberg
solve_stackelberg_pure
ConservationEnforcementGame
EnforcementSolution
to_stackelberg_game
solve_enforcement_game
enforcement_nash_benchmark
```
