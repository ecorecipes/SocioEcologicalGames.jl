# Cross-language validation reference script (R) for SocioEcologicalGames.jl.
#
# Uses public CRAN APIs of CoopGame, EvolutionaryGames, RMCDA, deSolve, and jsonlite to
# write provenance-stamped numerical fixtures to test/fixtures/validation/r_games_reference.json.
# Zero GPL R source code is copied into SocioEcologicalGames.jl; Pkg.test() reads only the
# resulting JSON fixture.

suppressPackageStartupMessages({
  library(CoopGame)
  library(EvolutionaryGames)
  library(RMCDA)
  library(deSolve)
  library(jsonlite)
})

out_dir <- file.path("test", "fixtures", "validation")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
out_path <- file.path(out_dir, "r_games_reference.json")

# ------------------------------------------------------------------------------
# 1. Cooperative Games (CoopGame 0.2.2)
# ------------------------------------------------------------------------------
eval_coop <- function(v, x_test = NULL) {
  sh <- as.numeric(shapleyValue(v))
  bz <- as.numeric(banzhafValue(v))
  nbz <- as.numeric(normalizedBanzhafValue(v))
  nuc <- as.numeric(nucleolus(v))
  pnuc <- as.numeric(prenucleolus(v))
  res <- list(
    v = as.numeric(v),
    shapley = sh,
    banzhaf = bz,
    normalized_banzhaf_value = nbz,
    nucleolus = nuc,
    prenucleolus = pnuc,
    is_superadditive = isTRUE(isSuperadditiveGame(v)),
    is_convex = isTRUE(isConvexGame(v)),
    shapley_in_core = isTRUE(belongsToCore(sh, v)),
    nucleolus_in_core = isTRUE(belongsToCore(nuc, v))
  )
  if (!is.null(x_test)) {
    res$x_test <- as.numeric(x_test)
    res$x_test_in_core <- isTRUE(belongsToCore(x_test, v))
  }
  res
}

# Classic Maschler-Peleg-Shapley 3-player game (non-convex; Shapley not in core, Nucleolus in core)
v_mps <- c(0, 0, 0, 60, 48, 30, 72)

# Convex 3-player transboundary watershed cost-savings game
# Standalone costs: [40, 50, 60]; coalition costs: c(12)=78, c(13)=85, c(23)=90, c(123)=105
v_watershed <- c(0, 0, 0, 12, 15, 20, 45)

# 4-player ecological corridor cooperative game (cardinality order)
# Singletons: 0,0,0,0
# Pairs (12,13,14,23,24,34): 10, 15, 20, 12, 18, 25
# Triples (123,124,134,234): 45, 55, 60, 65
# Grand (1234): 100
v_corridor4 <- c(0, 0, 0, 0, 10, 15, 20, 12, 18, 25, 45, 55, 60, 65, 100)

# 3-player majority game (empty core)
v_majority3 <- c(0, 0, 0, 1, 1, 1, 1)

coop_ref <- list(
  mps_3p = eval_coop(v_mps, c(40, 22, 10)),
  watershed_3p = eval_coop(v_watershed, c(13, 15, 17)),
  corridor_4p = eval_coop(v_corridor4),
  majority_3p = eval_coop(v_majority3)
)

# ------------------------------------------------------------------------------
# 2. Evolutionary Games (EvolutionaryGames 0.1.2 + deSolve 1.42)
# ------------------------------------------------------------------------------
ess_to_list <- function(mat) {
  if (is.null(mat) || length(mat) == 0) return(list())
  m <- as.matrix(mat)
  lapply(seq_len(nrow(m)), function(i) as.numeric(m[i, ]))
}

A_hd <- matrix(c(-1, 4, 0, 2), nrow = 2, byrow = TRUE)
A_pd <- matrix(c(3, 0, 5, 1), nrow = 2, byrow = TRUE)
A_sh <- matrix(c(4, 1, 3, 2), nrow = 2, byrow = TRUE)
A_rps_stable <- matrix(c(0, -1, 2, 2, 0, -1, -1, 2, 0), nrow = 3, byrow = TRUE)
A_rps_zero <- matrix(c(0, -1, 1, 1, 0, -1, -1, 1, 0), nrow = 3, byrow = TRUE)

times_rep <- seq(0, 20, by = 1.0)
sol_hd <- ode(
  y = c(0.15, 0.85), times = times_rep,
  func = EvolutionaryGames::Replicator, parms = A_hd,
  method = "lsoda", rtol = 1e-11, atol = 1e-13
)
sol_rps <- ode(
  y = c(0.5, 0.3, 0.2), times = times_rep,
  func = EvolutionaryGames::Replicator, parms = A_rps_stable,
  method = "lsoda", rtol = 1e-11, atol = 1e-13
)

evo_ref <- list(
  hawk_dove = list(
    A = unname(lapply(seq_len(nrow(A_hd)), function(i) as.numeric(A_hd[i, ]))),
    ess = ess_to_list(ESS(A_hd)),
    times = as.numeric(sol_hd[, 1]),
    x1 = as.numeric(sol_hd[, 2]),
    x2 = as.numeric(sol_hd[, 3])
  ),
  prisoners_dilemma = list(
    A = unname(lapply(seq_len(nrow(A_pd)), function(i) as.numeric(A_pd[i, ]))),
    ess = ess_to_list(ESS(A_pd))
  ),
  stag_hunt = list(
    A = unname(lapply(seq_len(nrow(A_sh)), function(i) as.numeric(A_sh[i, ]))),
    ess = ess_to_list(ESS(A_sh))
  ),
  rps_stable = list(
    A = unname(lapply(seq_len(nrow(A_rps_stable)), function(i) as.numeric(A_rps_stable[i, ]))),
    ess = ess_to_list(ESS(A_rps_stable)),
    times = as.numeric(sol_rps[, 1]),
    x1 = as.numeric(sol_rps[, 2]),
    x2 = as.numeric(sol_rps[, 3]),
    x3 = as.numeric(sol_rps[, 4])
  ),
  rps_zerosum = list(
    A = unname(lapply(seq_len(nrow(A_rps_zero)), function(i) as.numeric(A_rps_zero[i, ]))),
    ess = ess_to_list(ESS(A_rps_zero))
  )
)

# ------------------------------------------------------------------------------
# 3. Outranking MCDA (RMCDA 0.3.1)
# ------------------------------------------------------------------------------
# Square 4x4 MPA zoning matrix (RMCDA 0.3.1 apply.PROMETHEE has an upstream bug on non-square
# matrices where entering flow uses ncol instead of nrow; we validate exact parity on 4x4
# and document the non-square finding in validation/README.md).
M4 <- matrix(c(
  80, 90, 60, 70,
  70, 65, 85, 80,
  85, 75, 50, 60,
  60, 95, 80, 75
), nrow = 4, byrow = TRUE)
w4 <- c(0.30, 0.25, 0.25, 0.20)

pr4 <- apply.PROMETHEE(M4, w4, type = "II")
el4 <- apply.ELECTRE1(M4, w4)

# Also 5x4 non-square matrix for ELECTRE I concordance & vector-normalised discordance
M54 <- matrix(c(
  92, 60, 70, 80,
  75, 88, 72, 65,
  82, 74, 86, 78,
  65, 92, 64, 85,
  88, 68, 80, 74
), nrow = 5, byrow = TRUE)
w54 <- c(0.35, 0.25, 0.20, 0.20)
el54 <- apply.ELECTRE1(M54, w54)

mat_rows <- function(M) unname(lapply(seq_len(nrow(M)), function(i) as.numeric(M[i, ])))

mcda_ref <- list(
  promethee_4x4 = list(
    matrix = mat_rows(M4),
    weights = as.numeric(w4),
    phi_plus = as.numeric(pr4[[1]]),
    phi_minus = as.numeric(pr4[[2]]),
    phi_net = as.numeric(pr4[[3]])
  ),
  electre_4x4 = list(
    matrix = mat_rows(M4),
    weights = as.numeric(w4),
    concordance = mat_rows(el4[[2]]),
    discordance = mat_rows(el4[[3]])
  ),
  electre_5x4 = list(
    matrix = mat_rows(M54),
    weights = as.numeric(w54),
    concordance = mat_rows(el54[[2]]),
    discordance = mat_rows(el54[[3]])
  )
)

# ------------------------------------------------------------------------------
# 4. Ostrom / Tavoni CPR Coupled ODEs (deSolve 1.42)
# ------------------------------------------------------------------------------
cpr_ode <- function(t, state, parms) {
  R <- state[1]
  fc <- state[2]
  E <- parms$n_users * (fc * parms$e_c + (1 - fc) * parms$e_d)
  H <- parms$q * (E^parms$alpha) * R
  unit_rev <- parms$price * parms$q * (E^(parms$alpha - 1)) * R
  rent <- unit_rev - parms$wage
  omega <- parms$ostracism_max / (1 + exp(-parms$ostracism_steepness * (fc - parms$ostracism_threshold)))
  dpi <- omega - (parms$e_d - parms$e_c) * rent
  dR <- parms$r * R * (1 - R / parms$K) - H
  dfc <- parms$adaptation_rate * fc * (1 - fc) * dpi
  list(c(dR, dfc))
}

base_parms <- list(
  r = 0.5, K = 100.0, n_users = 50.0, e_c = 0.30, e_d = 0.85,
  alpha = 0.6, q = 0.042, price = 2.0, wage = 0.15,
  ostracism_max = 1.4, ostracism_steepness = 6.0,
  ostracism_threshold = 0.45, adaptation_rate = 0.5
)

interior_parms <- base_parms
interior_parms$ostracism_max <- 0.60
interior_parms$ostracism_steepness <- 8.0
interior_parms$ostracism_threshold <- 0.20

times_cpr <- seq(0, 120, by = 5.0)
sim_coop <- ode(y = c(50.0, 0.7), times = times_cpr, func = cpr_ode, parms = base_parms,
                method = "lsoda", rtol = 1e-11, atol = 1e-13)
sim_def <- ode(y = c(25.0, 0.08), times = times_cpr, func = cpr_ode, parms = base_parms,
               method = "lsoda", rtol = 1e-11, atol = 1e-13)
sim_int <- ode(y = c(40.0, 0.5), times = times_cpr, func = cpr_ode, parms = interior_parms,
               method = "lsoda", rtol = 1e-11, atol = 1e-13)

cpr_ref <- list(
  times = as.numeric(times_cpr),
  cooperation_basin = list(
    u0 = c(50.0, 0.7),
    resource = as.numeric(sim_coop[, 2]),
    cooperators = as.numeric(sim_coop[, 3])
  ),
  defection_basin = list(
    u0 = c(25.0, 0.08),
    resource = as.numeric(sim_def[, 2]),
    cooperators = as.numeric(sim_def[, 3])
  ),
  interior_coexistence = list(
    u0 = c(40.0, 0.5),
    ostracism_max = 0.60,
    ostracism_steepness = 8.0,
    ostracism_threshold = 0.20,
    resource = as.numeric(sim_int[, 2]),
    cooperators = as.numeric(sim_int[, 3])
  )
)

payload <- list(
  provenance = list(
    r_version = R.version.string,
    packages = list(
      CoopGame = as.character(packageVersion("CoopGame")),
      EvolutionaryGames = as.character(packageVersion("EvolutionaryGames")),
      RMCDA = as.character(packageVersion("RMCDA")),
      deSolve = as.character(packageVersion("deSolve")),
      jsonlite = as.character(packageVersion("jsonlite"))
    ),
    generated_utc = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")
  ),
  cooperative = coop_ref,
  evolutionary = evo_ref,
  mcda = mcda_ref,
  ostrom_cpr = cpr_ref
)

write_json(payload, out_path, auto_unbox = TRUE, digits = 15, pretty = TRUE)
cat("Wrote R validation fixture:", out_path, "\n")
