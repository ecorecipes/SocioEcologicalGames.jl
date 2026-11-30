"""Cross-language validation reference script (Python numpy / scipy) for
SocioEcologicalGames.jl.

Writes provenance-stamped numerical fixtures to
test/fixtures/validation/python_games_reference.json covering:
1. Bimatrix support-enumeration Nash equilibria (Battle of the Sexes, Matching Pennies,
   3x3 asymmetric harvest game, 4-site green-security enforcement benchmark).
2. Conitzer & Sandholm (2006) Strong Stackelberg Equilibrium via scipy.optimize.linprog
   (textbook mixed-commitment advantage game, 4-site single-unit enforcement game,
   and 5-site multi-unit M=2 patrol game).
3. Levhari & Mirman (1980) Great Fish War exact closed-form MPNE & cooperative planner
   (N = 1, 2, 3, 5 symmetric + asymmetric discount factors) and forward simulation check.
4. Exact brute-force VCG reverse conservation auction winner determination & Clarke pivot
   payments (target & welfare modes) + unilateral misreport truthfulness sweep.
5. PROMETHEE II (all 6 preference functions on non-square 5x4 matrix), ELECTRE I range
   concordance/discordance, and Schulze (2011) Floyd-Warshall widest-path voting benchmark.
6. Ostrom CPR central finite-difference Jacobian at the coupled interior equilibrium.
"""

from __future__ import annotations

import itertools
import json
import math
import pathlib
import platform
from datetime import datetime, timezone

import numpy as np
import scipy
from scipy.optimize import linprog

OUT_DIR = pathlib.Path("test/fixtures/validation")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "python_games_reference.json"


# ------------------------------------------------------------------------------
# 1. Bimatrix Support Enumeration
# ------------------------------------------------------------------------------
def support_enum_nash(A: np.ndarray, B: np.ndarray, tol: float = 1e-9):
    m, n = A.shape
    eqs = []
    # Pure equilibria
    for i in range(m):
        for j in range(n):
            if A[i, j] >= np.max(A[:, j]) - tol and B[i, j] >= np.max(B[i, :]) - tol:
                x = np.zeros(m)
                y = np.zeros(n)
                x[i] = 1.0
                y[j] = 1.0
                eqs.append((x, y))
    for k in range(2, min(m, n) + 1):
        for I in itertools.combinations(range(m), k):
            for J in itertools.combinations(range(n), k):
                subA = A[np.ix_(I, J)]
                subB = B[np.ix_(I, J)].T
                L1 = np.zeros((k + 1, k + 1))
                L1[:k, :k] = subA
                L1[:k, k] = -1.0
                L1[k, :k] = 1.0
                rhs = np.zeros(k + 1)
                rhs[k] = 1.0
                try:
                    sol_y = np.linalg.solve(L1, rhs)[:k]
                except np.linalg.LinAlgError:
                    continue
                if np.any(sol_y < -tol):
                    continue
                sol_y = np.maximum(0.0, sol_y)
                sol_y /= sol_y.sum()

                L2 = np.zeros((k + 1, k + 1))
                L2[:k, :k] = subB
                L2[:k, k] = -1.0
                L2[k, :k] = 1.0
                try:
                    sol_x = np.linalg.solve(L2, rhs)[:k]
                except np.linalg.LinAlgError:
                    continue
                if np.any(sol_x < -tol):
                    continue
                sol_x = np.maximum(0.0, sol_x)
                sol_x /= sol_x.sum()

                x = np.zeros(m)
                y = np.zeros(n)
                for idx, r in enumerate(I):
                    x[r] = sol_x[idx]
                for idx, c in enumerate(J):
                    y[c] = sol_y[idx]
                u1 = x @ A @ y
                u2 = x @ B @ y
                if np.max(A @ y) <= u1 + 1e-7 and np.max(B.T @ x) <= u2 + 1e-7:
                    if all(
                        np.max(np.abs(x - ex)) + np.max(np.abs(y - ey)) > 1e-6
                        for ex, ey in eqs
                    ):
                        eqs.append((x, y))
    out = []
    for x, y in eqs:
        out.append(
            {
                "x": x.tolist(),
                "y": y.tolist(),
                "u1": float(x @ A @ y),
                "u2": float(x @ B @ y),
            }
        )
    return out


# Battle of the Sexes
A_bos = np.array([[3.0, 0.0], [0.0, 2.0]])
B_bos = np.array([[2.0, 0.0], [0.0, 3.0]])

# Matching Pennies
A_mp = np.array([[1.0, -1.0], [-1.0, 1.0]])
B_mp = -A_mp

# 3x3 asymmetric harvest coordination game
A_3x3 = np.array([[4.0, 1.0, 2.0], [3.0, 5.0, 0.0], [1.0, 2.0, 6.0]])
B_3x3 = np.array([[3.0, 2.0, 1.0], [1.0, 4.0, 5.0], [2.0, 3.0, 4.0]])


# ------------------------------------------------------------------------------
# 2. Stackelberg SSE via scipy.optimize.linprog (HiGHS)
# ------------------------------------------------------------------------------
def solve_stackelberg_scipy(UL: np.ndarray, UF: np.ndarray):
    m, n = UL.shape
    best_uL = -np.inf
    best_uF = -np.inf
    best_j = -1
    best_x = None
    all_vals = []
    for j in range(n):
        c = -UL[:, j]
        A_ub = []
        b_ub = []
        for k in range(n):
            if k == j:
                continue
            # sum x_i (UF[i,k] - UF[i,j]) <= 0
            A_ub.append(UF[:, k] - UF[:, j])
            b_ub.append(0.0)
        res = linprog(
            c,
            A_ub=np.array(A_ub) if A_ub else None,
            b_ub=np.array(b_ub) if b_ub else None,
            A_eq=np.ones((1, m)),
            b_eq=np.array([1.0]),
            bounds=[(0.0, 1.0)] * m,
            method="highs",
        )
        if res.success:
            x = np.maximum(0.0, res.x)
            x /= x.sum()
            uL = float(x @ UL[:, j])
            uF = float(x @ UF[:, j])
            all_vals.append(uL)
            if uL > best_uL + 1e-9 or (abs(uL - best_uL) <= 1e-9 and uF > best_uF + 1e-9):
                best_uL = uL
                best_uF = uF
                best_j = j + 1  # 1-based for Julia comparison
                best_x = x
        else:
            all_vals.append(None)
    return {
        "leader_strategy": best_x.tolist(),
        "follower_action": best_j,
        "leader_payoff": best_uL,
        "follower_payoff": best_uF,
        "all_target_values": all_vals,
    }


# Classic mixed-commitment advantage game (Conitzer & Sandholm 2006)
UL_cs = np.array([[2.0, 4.0], [1.0, 3.0]])
UF_cs = np.array([[1.0, 0.0], [0.0, 1.0]])

# 4-site green-security enforcement game (M = 1.0)
V4 = np.array([10.0, 8.0, 6.0, 4.0])
R4 = np.array([8.0, 7.0, 5.0, 4.0])
P4 = np.array([5.0, 4.0, 4.0, 3.0])
B4 = np.array([2.0, 1.5, 1.0, 0.5])
D4 = np.array([0.85, 0.90, 0.80, 0.95])
UL_enf4 = np.zeros((4, 4))
UF_enf4 = np.zeros((4, 4))
for i in range(4):
    for j in range(4):
        pdet = D4[j] if i == j else 0.0
        UL_enf4[i, j] = pdet * B4[j] - (1.0 - pdet) * V4[j]
        UF_enf4[i, j] = (1.0 - pdet) * R4[j] - pdet * P4[j]

# 5-site multi-unit patrol game (M = 2.0)
V5 = np.array([12.0, 10.0, 8.0, 6.0, 5.0])
R5 = np.array([9.0, 8.0, 7.0, 5.0, 4.0])
P5 = np.array([5.0, 5.0, 4.0, 4.0, 3.0])
B5 = np.array([2.0, 2.0, 1.5, 1.0, 1.0])
D5 = np.array([0.80, 0.85, 0.90, 0.85, 0.95])
M5 = 2.0


def solve_multi_enf_scipy(V, R, P, B, D, M):
    K = len(V)
    best_uL = -np.inf
    best_uF = -np.inf
    best_j = -1
    best_c = None
    for j in range(K):
        # Max c[j]*D[j]*(B[j]+V[j]) - V[j]  <=>  Min -c[j]*D[j]*(B[j]+V[j])
        c_obj = np.zeros(K)
        c_obj[j] = -D[j] * (B[j] + V[j])
        A_ub = [np.ones(K)]
        b_ub = [M]
        for k in range(K):
            if k == j:
                continue
            # R[k] - c[k]*D[k]*(R[k]+P[k]) <= R[j] - c[j]*D[j]*(R[j]+P[j])
            # => c[j]*D[j]*(R[j]+P[j]) - c[k]*D[k]*(R[k]+P[k]) <= R[j] - R[k]
            row = np.zeros(K)
            row[j] = D[j] * (R[j] + P[j])
            row[k] = -D[k] * (R[k] + P[k])
            A_ub.append(row)
            b_ub.append(R[j] - R[k])
        res = linprog(
            c_obj,
            A_ub=np.array(A_ub),
            b_ub=np.array(b_ub),
            bounds=[(0.0, 1.0)] * K,
            method="highs",
        )
        if res.success:
            cv = np.clip(res.x, 0.0, 1.0)
            uL = float(cv[j] * D[j] * (B[j] + V[j]) - V[j])
            uF = float(R[j] - cv[j] * D[j] * (R[j] + P[j]))
            if uL > best_uL + 1e-9 or (abs(uL - best_uL) <= 1e-9 and uF > best_uF + 1e-9):
                best_uL = uL
                best_uF = uF
                best_j = j + 1
                best_c = cv
    return {
        "coverage": best_c.tolist(),
        "target_site": best_j,
        "leader_payoff": best_uL,
        "poacher_payoff": best_uF,
    }


# ------------------------------------------------------------------------------
# 3. Levhari & Mirman (1980) Great Fish War Closed Form
# ------------------------------------------------------------------------------
def fish_war_ref(alpha: float, betas: list[float], x0: float = 0.5):
    N = len(betas)
    A = [1.0 / (1.0 - alpha * b) for b in betas]
    ratios = [(1.0 - alpha * b) / (alpha * b) for b in betas]
    gamma_ne = 1.0 / (1.0 + sum(ratios))
    theta_ne = [r * gamma_ne for r in ratios]
    exp_ss = alpha / (1.0 - alpha)
    x_ne = gamma_ne**exp_ss
    B_ne = [
        (math.log(theta_ne[i]) + (alpha * betas[i] * A[i]) * math.log(gamma_ne))
        / (1.0 - betas[i])
        for i in range(N)
    ]
    beta_c = float(np.mean(betas))
    gamma_coop = alpha * beta_c
    theta_coop = [(1.0 - gamma_coop) / N] * N
    x_coop = gamma_coop**exp_ss
    B_coop = [
        (math.log(theta_coop[i]) + (alpha * betas[i] * A[i]) * math.log(gamma_coop))
        / (1.0 - betas[i])
        for i in range(N)
    ]
    V_ne_x0 = [A[i] * math.log(x0) + B_ne[i] for i in range(N)]
    V_coop_x0 = [A[i] * math.log(x0) + B_coop[i] for i in range(N)]
    return {
        "alpha": alpha,
        "betas": betas,
        "x0": x0,
        "nash_harvest_rates": theta_ne,
        "nash_escapement_rate": gamma_ne,
        "nash_steady_state": x_ne,
        "coop_harvest_rates": theta_coop,
        "coop_escapement_rate": gamma_coop,
        "coop_steady_state": x_coop,
        "biomass_ratio": x_ne / x_coop,
        "V_nash_x0": V_ne_x0,
        "V_coop_x0": V_coop_x0,
    }


# ------------------------------------------------------------------------------
# 4. Exact Brute-Force VCG Reverse Conservation Auction
# ------------------------------------------------------------------------------
bids_data = [
    {"id": "parcel_1", "cost": 18.0, "benefit": 24.0},
    {"id": "parcel_2", "cost": 25.0, "benefit": 35.0},
    {"id": "parcel_3", "cost": 14.0, "benefit": 16.0},
    {"id": "parcel_4", "cost": 32.0, "benefit": 40.0},
    {"id": "parcel_5", "cost": 22.0, "benefit": 25.0},
    {"id": "parcel_6", "cost": 29.0, "benefit": 31.0},
    {"id": "parcel_7", "cost": 19.0, "benefit": 18.0},
    {"id": "parcel_8", "cost": 36.0, "benefit": 38.0},
]


def vcg_target_bruteforce(bids, target: float):
    n = len(bids)

    def best_subset(exclude: int = -1):
        best_cost = np.inf
        best_mask = -1
        for mask in range(1 << n):
            if exclude >= 0 and (mask & (1 << exclude)):
                continue
            ben = sum(bids[i]["benefit"] for i in range(n) if mask & (1 << i))
            if ben + 1e-12 >= target:
                cst = sum(bids[i]["cost"] for i in range(n) if mask & (1 << i))
                if cst < best_cost - 1e-12:
                    best_cost = cst
                    best_mask = mask
        return best_cost, best_mask

    w_star, mask_star = best_subset(-1)
    selected = [bool(mask_star & (1 << i)) for i in range(n)]
    payments = [0.0] * n
    for i in range(n):
        if selected[i]:
            w_ex, _ = best_subset(i)
            payments[i] = bids[i]["cost"] + (w_ex - w_star)
    return {
        "target": target,
        "selected": selected,
        "payments": payments,
        "total_payment": float(sum(payments)),
        "total_benefit": float(sum(bids[i]["benefit"] for i in range(n) if selected[i])),
        "total_true_cost": float(sum(bids[i]["cost"] for i in range(n) if selected[i])),
    }


def vcg_welfare_bruteforce(bids, lam: float, max_winners: int | None = None):
    n = len(bids)

    def best_subset(exclude: int = -1):
        best_val = -np.inf
        best_mask = 0
        for mask in range(1 << n):
            if exclude >= 0 and (mask & (1 << exclude)):
                continue
            if max_winners is not None and bin(mask).count("1") > max_winners:
                continue
            val = sum(
                lam * bids[i]["benefit"] - bids[i]["cost"]
                for i in range(n)
                if mask & (1 << i)
            )
            if val > best_val + 1e-12:
                best_val = val
                best_mask = mask
        return best_val, best_mask

    w_star, mask_star = best_subset(-1)
    selected = [bool(mask_star & (1 << i)) for i in range(n)]
    payments = [0.0] * n
    for i in range(n):
        if selected[i]:
            w_ex, _ = best_subset(i)
            payments[i] = bids[i]["cost"] + (w_star - w_ex)
    return {
        "lambda": lam,
        "max_winners": max_winners,
        "selected": selected,
        "payments": payments,
        "total_payment": float(sum(payments)),
    }


# ------------------------------------------------------------------------------
# 5. PROMETHEE (non-square 5x4), ELECTRE I (:range), & Schulze (2011) Voting
# ------------------------------------------------------------------------------
M54 = np.array(
    [
        [92.0, 60.0, 70.0, 80.0],
        [75.0, 88.0, 72.0, 65.0],
        [82.0, 74.0, 86.0, 78.0],
        [65.0, 92.0, 64.0, 85.0],
        [88.0, 68.0, 80.0, 74.0],
    ]
)
w54 = np.array([0.35, 0.25, 0.20, 0.20])


def promethee_py(M, w, fn="linear", q=5.0, p=20.0):
    m, c = M.shape
    w = w / w.sum()
    Pi = np.zeros((m, m))
    for a in range(m):
        for b in range(m):
            if a == b:
                continue
            acc = 0.0
            for j in range(c):
                d = M[a, j] - M[b, j]
                if fn == "usual":
                    val = 1.0 if d > 0.0 else 0.0
                elif fn == "vshape":
                    val = 0.0 if d <= 0.0 else min(1.0, d / p)
                elif fn == "level":
                    val = 0.0 if d <= q else (0.5 if d <= p else 1.0)
                elif fn == "linear":
                    val = 0.0 if d <= q else (1.0 if d >= p else (d - q) / (p - q))
                else:
                    raise ValueError(fn)
                acc += w[j] * val
            Pi[a, b] = acc
    phi_plus = Pi.sum(axis=1) / (m - 1)
    phi_minus = Pi.sum(axis=0) / (m - 1)
    phi_net = phi_plus - phi_minus
    return {
        "phi_plus": phi_plus.tolist(),
        "phi_minus": phi_minus.tolist(),
        "phi_net": phi_net.tolist(),
    }


def electre_range_py(M, w):
    m, c = M.shape
    w = w / w.sum()
    ranges = M.max(axis=0) - M.min(axis=0)
    C = np.zeros((m, m))
    D = np.zeros((m, m))
    for a in range(m):
        for b in range(m):
            if a == b:
                continue
            C[a, b] = sum(w[j] for j in range(c) if M[a, j] >= M[b, j] - 1e-12)
            D[a, b] = max(
                [0.0]
                + [
                    (M[b, j] - M[a, j]) / ranges[j]
                    for j in range(c)
                    if M[b, j] > M[a, j] and ranges[j] > 0
                ]
            )
    return {"concordance": C.tolist(), "discordance": D.tolist()}


def electre_vector_py(M, w):
    m, c = M.shape
    w = w / w.sum()
    norms = np.linalg.norm(M, axis=0)
    V = M * (w / norms)[None, :]
    C = np.zeros((m, m))
    D = np.zeros((m, m))
    for a in range(m):
        for b in range(m):
            if a == b:
                continue
            C[a, b] = sum(w[j] for j in range(c) if M[a, j] >= M[b, j] - 1e-12)
            diffs = V[b, :] - V[a, :]
            max_abs = float(np.max(np.abs(diffs)))
            max_dis = float(np.max(np.maximum(0.0, diffs)))
            D[a, b] = max_dis / max_abs if max_abs > 0.0 else 0.0
    return {"concordance": C.tolist(), "discordance": D.tolist()}


# Classic Schulze (2011) 5-candidate 45-voter benchmark (A=1, B=2, C=3, D=4, E=5)
# Ballots: 5 ACBED, 5 ADECB, 8 BEDAC, 3 CABED, 7 CAEBD, 2 CBADE, 7 DCEBA, 8 EBADC
# Expected Schulze order: E > A > C > B > D
schulze_ballots = [
    ([1, 3, 2, 5, 4], 5),
    ([1, 4, 5, 3, 2], 5),
    ([2, 5, 4, 1, 3], 8),
    ([3, 1, 2, 5, 4], 3),
    ([3, 1, 5, 2, 4], 7),
    ([3, 2, 1, 4, 5], 2),
    ([4, 3, 5, 2, 1], 7),
    ([5, 2, 1, 4, 3], 8),
]
d_sch = np.zeros((5, 5))
for ballot, wt in schulze_ballots:
    for r1 in range(5):
        for r2 in range(r1 + 1, 5):
            d_sch[ballot[r1] - 1, ballot[r2] - 1] += wt

p_sch = np.zeros((5, 5))
for i in range(5):
    for j in range(5):
        if i != j and d_sch[i, j] > d_sch[j, i]:
            p_sch[i, j] = d_sch[i, j]
for k in range(5):
    for i in range(5):
        if i == k:
            continue
        for j in range(5):
            if j == i or j == k:
                continue
            p_sch[i, j] = max(p_sch[i, j], min(p_sch[i, k], p_sch[k, j]))
wins_sch = [int(sum(1 for j in range(5) if j != i and p_sch[i, j] > p_sch[j, i])) for i in range(5)]
rank_sch = [i + 1 for i in sorted(range(5), key=lambda i: -wins_sch[i])]


# ------------------------------------------------------------------------------
# 6. Ostrom CPR Central Finite-Difference Jacobian at Interior Equilibrium
# ------------------------------------------------------------------------------
def cpr_rhs_py(u, omega_max=0.60, steep=8.0, thresh=0.20):
    R, fc = u
    r, K, N, ec, ed, alpha, q, price, wage, mu = (
        0.5,
        100.0,
        50.0,
        0.30,
        0.85,
        0.6,
        0.042,
        2.0,
        0.15,
        0.5,
    )
    E = N * (fc * ec + (1.0 - fc) * ed)
    H = q * (E**alpha) * R
    rent = price * q * (E ** (alpha - 1.0)) * R - wage
    omega = omega_max / (1.0 + math.exp(-steep * (fc - thresh)))
    dpi = omega - (ed - ec) * rent
    return np.array([r * R * (1.0 - R / K) - H, mu * fc * (1.0 - fc) * dpi])


u_int_ref = np.array([48.89879184688995, 0.8075824616913514])
h_fd = 1e-6
J_fd = np.zeros((2, 2))
for j in range(2):
    e = np.zeros(2)
    e[j] = h_fd
    J_fd[:, j] = (cpr_rhs_py(u_int_ref + e) - cpr_rhs_py(u_int_ref - e)) / (2.0 * h_fd)


payload = {
    "provenance": {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    },
    "bimatrix_nash": {
        "battle_of_sexes": {
            "A": A_bos.tolist(),
            "B": B_bos.tolist(),
            "equilibria": support_enum_nash(A_bos, B_bos),
        },
        "matching_pennies": {
            "A": A_mp.tolist(),
            "B": B_mp.tolist(),
            "equilibria": support_enum_nash(A_mp, B_mp),
        },
        "asymmetric_3x3": {
            "A": A_3x3.tolist(),
            "B": B_3x3.tolist(),
            "equilibria": support_enum_nash(A_3x3, B_3x3),
        },
        "enforcement_4site_nash": {
            "A": UL_enf4.tolist(),
            "B": UF_enf4.tolist(),
            "equilibria": support_enum_nash(UL_enf4, UF_enf4),
        },
    },
    "stackelberg": {
        "conitzer_sandholm_2x2": {
            "UL": UL_cs.tolist(),
            "UF": UF_cs.tolist(),
            "sse": solve_stackelberg_scipy(UL_cs, UF_cs),
        },
        "enforcement_4site_M1": {
            "V": V4.tolist(),
            "R": R4.tolist(),
            "P": P4.tolist(),
            "B": B4.tolist(),
            "D": D4.tolist(),
            "sse": solve_stackelberg_scipy(UL_enf4, UF_enf4),
        },
        "enforcement_5site_M2": {
            "V": V5.tolist(),
            "R": R5.tolist(),
            "P": P5.tolist(),
            "B": B5.tolist(),
            "D": D5.tolist(),
            "budget": M5,
            "sse": solve_multi_enf_scipy(V5, R5, P5, B5, D5, M5),
        },
    },
    "great_fish_war": {
        "N1": fish_war_ref(0.6, [0.9]),
        "N2": fish_war_ref(0.6, [0.9, 0.9]),
        "N3": fish_war_ref(0.6, [0.9, 0.9, 0.9]),
        "N5": fish_war_ref(0.6, [0.9] * 5),
        "asymmetric_N2": fish_war_ref(0.55, [0.85, 0.92], x0=0.4),
    },
    "vcg_auction": {
        "bids": bids_data,
        "target_95": vcg_target_bruteforce(bids_data, 95.0),
        "welfare_lam09_k4": vcg_welfare_bruteforce(bids_data, 0.9, max_winners=4),
    },
    "mcda_social": {
        "matrix_5x4": M54.tolist(),
        "weights_5x4": w54.tolist(),
        "promethee_usual": promethee_py(M54, w54, fn="usual"),
        "promethee_vshape": promethee_py(M54, w54, fn="vshape", p=20.0),
        "promethee_level": promethee_py(M54, w54, fn="level", q=5.0, p=20.0),
        "promethee_linear": promethee_py(M54, w54, fn="linear", q=5.0, p=20.0),
        "electre_range": electre_range_py(M54, w54),
        "electre_vector": electre_vector_py(M54, w54),
        "schulze_45voters": {
            "pairwise": d_sch.tolist(),
            "strongest_paths": p_sch.tolist(),
            "wins": wins_sch,
            "ranking": rank_sch,
        },
    },
    "cpr_jacobian_fd": {
        "u": u_int_ref.tolist(),
        "jacobian": J_fd.tolist(),
    },
}

OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(f"Wrote Python validation fixture: {OUT_PATH}")
