"""
Extension of the paper "Optimal BIM staffing in construction projects using a queueing model"
(Ham, Moon, Kim, Kim - Automation in Construction 113, 2020)

PART B - HETEROGENEOUS SERVERS (applied to Project 3 only)
  In the paper only Project 3 had a mixed team: 1 BIM coordinator (μ = 3 RFIs/day)
  and 2 GC modelers (μ = 1 RFI/day). The paper approximates it with a homogeneous
  M/M/3 using the average μ = 1.67 and the average Cs = 18,939 KRW/h. Projects 1 and
  2 only had BIM coordinators (truly homogeneous), so there is no mixed-team data to
  model for them and they are not part of this extension.

  5. Exact analytical model for M/M/s with K staff types (different μ_k, Cs_k),
     solved as a continuous-time Markov chain (CTMC) with a geometric queue tail
  6. Discrete-event simulation with heterogeneous servers
  7. Project 3 with its REAL team vs the paper's homogeneous approximation, and
     economic analysis TC = Σ_k Cs_k·s_k + Cw·L optimised over the staff mix
     (BIM coordinators vs GC modelers)
  8. Sensitivity sweep over the GC modeler COST (its speed is fixed by the paper,
     its cost is derived by us): below which cost do GC modelers pay off?
  9. Queue discipline FCFS (paper) vs SPT (shortest processing time first) for
     Project 3: paper's approximation vs real team, fairness for long RFIs, the
     optimal staff mix and the GC modeler break-even cost under each discipline

Uses the homogeneous model, paper cases and helpers from paper_homogeneous.py.

Units: time in DAYS, costs in KRW per HOUR (as in the paper, 8-h workday).
Dependencies: numpy, scipy, matplotlib
"""
import itertools
import math

import numpy as np
import matplotlib
from scipy import sparse
from scipy.sparse.linalg import spsolve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper_homogeneous import (CASES, COMPARE_ROWS, CW, HOURS_PER_DAY, OUT, MMs,
                               cost_table, cost_table_spt, fmt, simulate_mms,
                               simulate_mms_spt, simulate_spt_core, summarize,
                               wait_by_size)

HET = OUT / "Heterogeneous"
HET.mkdir(parents=True, exist_ok=True)


# ===========================================================================
# PART B - HETEROGENEOUS SERVERS: PROJECT 3
# ===========================================================================

# Project 3 (Sections 5.1 and 5.3 of the paper). Staff types use the paper's data:
#   BIM coordinator: μ = 3 RFIs/day, Cs = 28,409 KRW/h (same as Projects 1 and 2)
#   GC modeler     : μ = 1 RFI/day,  Cs derived so that the team average equals the
#                    paper's Cs = 18,939 KRW/h:  (28,409 + 2·Cs_M)/3 = 18,939
P3_NAME = "Project 3 (Daejeon H)"
P3 = CASES[P3_NAME]
CS_COORD = 28_409
CS_MODELER = (3 * P3["Cs"] - CS_COORD) / 2          # ≈ 14,204 KRW/h
STAFF = {  # name: (μ in RFIs/day, Cs in KRW/h)
    "BIM coordinator": (3.0, CS_COORD),
    "GC modeler": (1.0, CS_MODELER),
}
NAMES = list(STAFF)
ABBR = ("C", "M")                                   # short labels: 1C+2M
MUS = [STAFF[t][0] for t in NAMES]
COSTS = [STAFF[t][1] for t in NAMES]
ACTUAL_TEAM = (1, 2)                                # 1 coordinator + 2 GC modelers
N_MAX = 8                                           # max staff of each type in the grid
POLICIES = ("fastest", "random")  # how an arriving RFI picks among idle servers

# Alternatives to the actual team discussed in the paper (end of Section 5.3)
SCENARIOS = {
    "Actual team": (1, 2),
    "+1 GC modeler": (1, 3),
    "+1 BIM coordinator": (2, 2),
    "Modelers -> coordinators": (3, 0),
}

# Sensitivity sweep of the GC modeler profile (BIM coordinator kept fixed)
# Only the GC modeler's COST is swept: its speed (1 RFI/day) and the coordinator's
# speed and cost are given by the paper, while Cs_M is our own derivation.
SWEEP_MOD_COST = np.round(np.linspace(0, 1, 201), 3)   # Cs_M / Cs_coordinator
SWEEP_PRINT = (0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
SWEEP_N_MAX = 12                                       # staff of each type


def team_str(team, long=False):
    if long:
        return " + ".join(f"{n} {t}" for t, n in zip(NAMES, team))
    return "+".join(f"{n}{a}" for a, n in zip(ABBR, team))




def _hypoexp_sf(a, b, t):
    """P(X + Y > t) with X ~ Exp(a), Y ~ Exp(b) independent."""
    if abs(a - b) < 1e-12:
        return math.exp(-a * t) * (1 + a * t)
    return (b * math.exp(-a * t) - a * math.exp(-b * t)) / (b - a)


# ---------------------------------------------------------------------------
# 5. ANALYTICAL HETEROGENEOUS M/M/s  (exact CTMC)
# ---------------------------------------------------------------------------
class HeteroMMs:
    """
    M/M/s queue with K server types: counts[k] servers with rate mus[k] each.
    FCFS, infinite queue. Routing of an arriving RFI when several servers are idle:
      - "fastest": goes to an idle server of the fastest type
      - "random" : goes to an idle server chosen uniformly at random
    When all servers are busy, the next queued RFI goes to whichever server frees first.

    State: b = (b_1..b_K) busy servers per type. When all are busy (b = counts) the
    total departure rate is the constant M = Σ s_k μ_k, so the queue length is
    geometric: π(full, q) = π(full, 0)·r^q with r = λ/M. The chain is therefore
    solved on the finite set {b} (censored on q = 0) and the tail is added exactly.
    With K = 1 it reduces to the paper's M/M/s model.
    """

    def __init__(self, lam, mus, counts, policy="fastest"):
        self.lam = lam
        self.mus = tuple(float(m) for m in mus)
        self.counts = tuple(int(n) for n in counts)
        self.policy = policy
        self.s = sum(self.counts)
        self.M = sum(n * m for n, m in zip(self.counts, self.mus))
        self.rho = lam / self.M if self.M > 0 else float("inf")
        self.stable = self.rho < 1
        self._order = sorted(range(len(self.mus)), key=lambda k: -self.mus[k])
        if self.stable:
            self._solve()

    def route(self, b):
        """Probability that an arrival finding state b (not full) goes to each type."""
        idle = [n - x for n, x in zip(self.counts, b)]
        if self.policy == "fastest":
            k = next(k for k in self._order if idle[k] > 0)
            return {k: 1.0}
        tot = sum(idle)
        return {k: i / tot for k, i in enumerate(idle) if i > 0}

    def _solve(self):
        K, full = len(self.counts), self.counts
        states = list(itertools.product(*[range(n + 1) for n in self.counts]))
        idx = {st: i for i, st in enumerate(states)}
        n_st = len(states)
        # Q is very sparse (each state only reaches its neighbours), so it is built as
        # a list of (row, col, rate) transitions and solved with a sparse solver.
        rows, cols, rates = [], [], []
        out_rate = np.zeros(n_st)
        for st in states:
            i = idx[st]
            if st != full:                       # arrival -> starts service at once
                for k, p in self.route(st).items():
                    nxt = list(st); nxt[k] += 1
                    rows.append(i); cols.append(idx[tuple(nxt)]); rates.append(self.lam * p)
                    out_rate[i] += self.lam * p
            for k in range(K):                   # departure of a type-k server
                if st[k] > 0:                    # (from full: queue empty in censored chain)
                    nxt = list(st); nxt[k] -= 1
                    rows.append(i); cols.append(idx[tuple(nxt)]); rates.append(st[k] * self.mus[k])
                    out_rate[i] += st[k] * self.mus[k]
        rows += range(n_st); cols += range(n_st); rates += list(-out_rate)  # diagonal
        # Balance equations πQ = 0  <=>  Qᵀπᵀ = 0. The last equation is replaced by the
        # normalisation Σπ = 1: drop the entries of Qᵀ's last row (= Q's last column)
        # and put a row of ones there instead.
        rows, cols, rates = np.array(rows), np.array(cols), np.array(rates)
        keep = cols != n_st - 1
        A = sparse.csc_matrix(
            (np.r_[rates[keep], np.ones(n_st)],
             (np.r_[cols[keep], np.full(n_st, n_st - 1)], np.r_[rows[keep], np.arange(n_st)])),
            shape=(n_st, n_st))
        rhs = np.zeros(n_st); rhs[-1] = 1.0
        pc = spsolve(A, rhs)                     # censored stationary distribution
        r = self.rho
        i_full = idx[full]
        norm = pc.sum() - pc[i_full] + pc[i_full] / (1 - r)
        self.pi = {st: pc[idx[st]] / norm for st in states if st != full}
        self.pF0 = pc[i_full] / norm             # P(all busy, empty queue)
        self.r = r

    # --- performance measures --------------------------------------------
    def P_wait(self):  # P(an arrival has to queue) = P(all servers busy)
        return self.pF0 / (1 - self.r) if self.stable else float("nan")

    def Lq(self):
        return self.pF0 * self.r / (1 - self.r) ** 2 if self.stable else float("nan")

    def L(self):
        if not self.stable:
            return float("nan")
        busy = sum(sum(b) * p for b, p in self.pi.items())
        return busy + self.pF0 * (self.s / (1 - self.r) + self.r / (1 - self.r) ** 2)

    def Wq(self):
        return self.Lq() / self.lam

    def W(self):
        return self.L() / self.lam

    def Pn(self, n):
        if n < self.s:
            return sum(p for b, p in self.pi.items() if sum(b) == n)
        return self.pF0 * self.r ** (n - self.s)

    def prob_Wq_greater_t(self, t):
        return self.P_wait() * math.exp(-(self.M - self.lam) * t)

    def prob_W_greater_t(self, t):
        # arrivals finding an idle server: W = service time of the server they get
        p = sum(pb * q * math.exp(-self.mus[k] * t)
                for b, pb in self.pi.items() for k, q in self.route(b).items())
        # arrivals that queue: W = Exp(M-λ) waiting + service of the server that frees,
        # which is type k with probability s_k μ_k / M (independent of the wait)
        p += self.P_wait() * sum(
            n * m / self.M * _hypoexp_sf(self.M - self.lam, m, t)
            for n, m in zip(self.counts, self.mus) if n > 0)
        return p

    def utilization(self):
        """Fraction of time a server of each type is busy."""
        out = []
        for k, n in enumerate(self.counts):
            if n == 0:
                out.append(float("nan")); continue
            eb = sum(b[k] * p for b, p in self.pi.items()) + self.P_wait() * n
            out.append(eb / n)
        return out


# ---------------------------------------------------------------------------
# 6. DISCRETE-EVENT SIMULATION, HETEROGENEOUS SERVERS
# ---------------------------------------------------------------------------
def simulate_hetero(lam, mus, counts, policy="fastest", discipline="fcfs",
                    n_customers=200_000, warmup=5_000, seed=0, pn=True):
    """discipline: "fcfs" (paper) or "spt" (shortest processing time first, non-
    preemptive: a server that frees up takes the queued RFI with the least work).
    The same seed gives the same RFIs (arrivals and work) for both disciplines, and
    the same RFIs as simulate_mms / simulate_mms_spt (common random numbers)."""
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1 / lam, n_customers))
    work = rng.exponential(1.0, n_customers)      # service = work / μ_server
    pick = rng.random(n_customers)                # for random routing
    srv_mu = [m for m, n in zip(mus, counts) for _ in range(n)]
    srv_type = np.array([k for k, n in enumerate(counts) for _ in range(n)])
    s = len(srv_mu)
    order = sorted(range(s), key=lambda j: -srv_mu[j])  # fastest first

    if discipline == "spt":
        if policy == "fastest":
            choose = lambda idle, i: max(idle, key=srv_mu.__getitem__)
        else:
            choose = lambda idle, i: idle[int(pick[i] * len(idle))]
        start, end, server = simulate_spt_core(arrivals, work, srv_mu, choose)
        served_type = srv_type[server]
    else:
        free_at = [0.0] * s
        start = np.empty(n_customers)
        end = np.empty(n_customers)
        served_type = np.empty(n_customers, dtype=int)
        for i in range(n_customers):
            a = arrivals[i]
            idle = [j for j in order if free_at[j] <= a]
            if idle:   # FCFS => queue is empty, choose among idle servers
                j = idle[0] if policy == "fastest" else idle[int(pick[i] * len(idle))]
                st = a
            else:      # everybody busy: wait for the first server that frees up
                j = min(range(s), key=free_at.__getitem__)
                st = free_at[j]
            start[i] = st
            end[i] = st + work[i] / srv_mu[j]
            free_at[j] = end[i]
            served_type[i] = srv_type[j]

    sl = slice(warmup, None)
    span = arrivals[-1] - arrivals[warmup]
    busy = (end - start)[sl]
    util = [busy[served_type[sl] == k].sum() / (n * span) if n else float("nan")
            for k, n in enumerate(counts)]
    out = summarize(lam, arrivals, start, end, work, warmup, pn)
    out["util"] = util
    return out


# ---------------------------------------------------------------------------
# 7. PROJECT 3: REAL TEAM vs PAPER APPROXIMATION, AND OPTIMAL STAFF MIX
# ---------------------------------------------------------------------------
def hetero_cost_grid(lam, mus, costs, Cw, n_max, policy="fastest"):
    """TC(n_1, n_2) = Cs_1 n_1 + Cs_2 n_2 + Cw·L over a 2-type grid. NaN = unstable."""
    TC = np.full((n_max + 1, n_max + 1), np.nan)
    L = np.full_like(TC, np.nan)
    for n1, n2 in itertools.product(range(n_max + 1), repeat=2):
        if n1 + n2 == 0:
            continue
        m = HeteroMMs(lam, mus, (n1, n2), policy)
        if m.stable:
            L[n1, n2] = m.L()
            TC[n1, n2] = costs[0] * n1 + costs[1] * n2 + Cw * L[n1, n2]
    best = np.unravel_index(np.nanargmin(TC), TC.shape)
    return TC, L, (int(best[0]), int(best[1]))


def paper_approx(s=None):
    """The paper's homogeneous model of Project 3 (μ = 1.67 for every staff member)."""
    return MMs(P3["lam"], P3["mu"], P3["s_analysis"] if s is None else s)


def homog_optimum(homog_results=None):
    """(rows, s_opt) of the paper's homogeneous cost table for Project 3."""
    if homog_results is not None:
        return homog_results[P3_NAME]
    return cost_table(P3["lam"], P3["mu"], P3["Cs"], CW, P3["range"])


# ---------------------------------------------------------------------------
# 8. SENSITIVITY SWEEP OVER THE GC MODELER COST
# ---------------------------------------------------------------------------
def modeler_cost_sweep(ratios=SWEEP_MOD_COST, n_max=SWEEP_N_MAX, policy="fastest"):
    """Optimal (n_coordinator, n_modeler) for every GC modeler cost Cs_M =
    ratio·Cs_coordinator. Speeds (3 and 1 RFIs/day) and Cs_coordinator stay fixed.

    L does not depend on the costs, so the queue grid is solved once and TC is linear
    in Cs_M for every team. Hence the break-even cost below which GC modelers enter the
    optimal team is exact:  max over teams with n_M > 0 of
        (TC of the best coordinators-only team - Cs_C·n_C - Cw·L) / n_M
    Returns {ratio: (n_C, n_M, TC)}, the L grid, the break-even ratio and whether any
    optimum hit the edge of the explored grid."""
    CsC = STAFF["BIM coordinator"][1]
    _, L, _ = hetero_cost_grid(P3["lam"], MUS, [0.0, 0.0], CW, n_max, policy)
    n1 = np.arange(n_max + 1)[:, None]
    n2 = np.arange(n_max + 1)[None, :]
    best, at_edge = {}, False
    for r in ratios:
        TC = CsC * n1 + CsC * r * n2 + CW * L
        b1, b2 = (int(x) for x in np.unravel_index(np.nanargmin(TC), TC.shape))
        best[float(r)] = (b1, b2, float(TC[b1, b2]))
        at_edge |= n_max in (b1, b2)
    tc_coord_only = np.nanmin(CsC * n1[:, 0] + CW * L[:, 0])
    with np.errstate(invalid="ignore", divide="ignore"):
        cs_star = (tc_coord_only - CsC * n1 - CW * L) / n2
    breakeven = float(np.nanmax(cs_star[:, 1:])) / CsC
    return best, L, breakeven, at_edge


def run_heterogeneous(homog_results=None):
    lam = P3["lam"]
    rows_h, s_opt_h = homog_optimum(homog_results)
    tc_hom_opt = next(r["TC"] for r in rows_h if r["s"] == s_opt_h)

    print("=" * 78)
    print(f"PART B - HETEROGENEOUS SERVERS: {P3_NAME} with its real mixed team")
    print("=" * 78)
    print("Staff types (paper, Section 5.1 and 5.3):")
    for t, (mu, cs) in STAFF.items():
        print(f"  {t:16s} μ = {mu:.2f} RFIs/day   Cs = {cs:,.0f} KRW/h")
    print(f"Paper's approximation: homogeneous M/M/{P3['s_analysis']} with μ = {P3['mu']}"
          f" and Cs = {P3['Cs']:,} KRW/h (team averages)")

    # --- sanity check: one single type must reproduce the homogeneous model
    h = HeteroMMs(lam, [P3["mu"]], [P3["s_analysis"]])
    m = paper_approx()
    err = max(abs(h.L() - m.L()), abs(h.W() - m.W()),
              abs(h.prob_W_greater_t(1) - m.prob_W_greater_t(1)),
              abs(h.prob_Wq_greater_t(1) - m.prob_Wq_greater_t(1)))
    print(f"\nValidation: HeteroMMs with a single type vs. homogeneous M/M/s: "
          f"max |difference| = {err:.2e}")

    # --- performance: real team vs the paper's homogeneous approximation
    print("\n" + "=" * 78)
    print(f"Performance measures – real team ({team_str(ACTUAL_TEAM, True)}) vs the "
          f"paper (Tables 7/8)")
    print("=" * 78)
    hom = paper_approx()
    het = {p: HeteroMMs(lam, MUS, ACTUAL_TEAM, p) for p in POLICIES}
    sim = simulate_hetero(lam, MUS, ACTUAL_TEAM, "fastest", seed=42)
    hf, hr = het["fastest"], het["random"]
    print(f"λ = {lam}   capacity: paper = {P3['s_analysis'] * P3['mu']:.2f}, "
          f"real = {hf.M:.2f} RFIs/day   ρ paper = {hom.rho:.3f}, ρ real = {hf.rho:.3f}")
    print(f"  {'':10s}{'Paper':>11s}{'Real-fast':>11s}{'Real-fast':>11s}{'Real-rand':>11s}")
    print(f"  {'':10s}{'M/M/3':>11s}{'analyt.':>11s}{'simul.':>11s}{'analyt.':>11s}")
    measures = [("L", "L", lambda x: x.L()), ("Lq", "Lq", lambda x: x.Lq()),
                ("W (days)", "W", lambda x: x.W()), ("Wq (days)", "Wq", lambda x: x.Wq()),
                ("P(W>1)", "PW1", lambda x: x.prob_W_greater_t(1)),
                ("P(Wq>1)", "PWq1", lambda x: x.prob_Wq_greater_t(1))]
    for label, simkey, f in measures:
        print(f"  {label:10s}{fmt(f(hom), 5):>11s}{fmt(f(hf), 5):>11s}"
              f"{fmt(sim[simkey], 5):>11s}{fmt(f(hr), 5):>11s}")
    for j, t in enumerate(NAMES):
        print(f"  Utilization {t:16s} analyt.(fast) = {fmt(hf.utilization()[j], 3)}"
              f"   simul.(fast) = {fmt(sim['util'][j], 3)}"
              f"   analyt.(rand) = {fmt(hr.utilization()[j], 3)}")
    print(f"  -> the homogeneous approximation {'under' if hf.L() > hom.L() else 'over'}"
          f"estimates L by {abs(hf.L() - hom.L()) / hf.L() * 100:.1f}% "
          f"(routing = fastest)")

    # --- economic analysis: optimal coordinator / GC modeler mix
    print("\n" + "=" * 78)
    print("Economic analysis – TC = Cs_C·n_C + Cs_M·n_M + Cw·L  (KRW/hour), routing = fastest")
    print("=" * 78)
    TC, L, (b1, b2) = hetero_cost_grid(lam, MUS, COSTS, CW, N_MAX)
    print(f"  {'s total':>7s}{'best mix':>10s}{'L':>9s}{'Total':>12s}")
    for s_tot in P3["range"]:
        cand = [(TC[n1, s_tot - n1], n1) for n1 in range(s_tot + 1)
                if s_tot - n1 <= N_MAX and not np.isnan(TC[n1, s_tot - n1])]
        if not cand:
            print(f"  {s_tot:>7d}{'unstable':>10s}")
            continue
        tc, n1 = min(cand)
        mark = "  <-- optimal" if (n1, s_tot - n1) == (b1, b2) else ""
        print(f"  {s_tot:>7d}{team_str((n1, s_tot - n1)):>10s}"
              f"{fmt(L[n1, s_tot - n1]):>9s}{fmt(tc, 0):>12s}{mark}")
    if b1 + b2 not in P3["range"]:
        print(f"  (optimum outside the paper's range) {team_str((b1, b2))}  "
              f"TC = {fmt(TC[b1, b2], 0)}")

    print("\n  Scenarios (paper, end of Section 5.3) and the optimum:")
    print(f"  {'':26s}{'team':>7s}{'ρ':>7s}{'L':>8s}{'W (h)':>8s}{'Service':>10s}"
          f"{'Waiting':>11s}{'Total':>11s}")
    scen = dict(SCENARIOS)
    scen["Optimal mix"] = (b1, b2)
    tc_actual = TC[ACTUAL_TEAM]
    for label, team in scen.items():
        mm = HeteroMMs(lam, MUS, team, "fastest")
        serv = COSTS[0] * team[0] + COSTS[1] * team[1]
        print(f"  {label:26s}{team_str(team):>7s}{mm.rho:>7.2f}{fmt(mm.L()):>8s}"
              f"{fmt(mm.W() * HOURS_PER_DAY):>8s}{fmt(serv, 0):>10s}"
              f"{fmt(CW * mm.L(), 0):>11s}{fmt(TC[team], 0):>11s}")
    tc_paper3 = next(r["TC"] for r in rows_h if r["s"] == P3["s_analysis"])
    print(f"\n  Actual team: real model TC = {fmt(tc_actual, 0)}   vs paper's homogeneous "
          f"s = {P3['s_analysis']}: TC = {fmt(tc_paper3, 0)}")
    print(f"  Optimal mix {team_str((b1, b2))}: TC = {fmt(TC[b1, b2], 0)}   vs paper's "
          f"homogeneous optimum s = {s_opt_h}: TC = {fmt(tc_hom_opt, 0)}  "
          f"({(TC[b1, b2] - tc_hom_opt) / tc_hom_opt * 100:+.1f}%)")
    print(f"  Saving of the optimal mix vs the actual team: "
          f"{fmt(tc_actual - TC[b1, b2], 0)} KRW/h "
          f"({(tc_actual - TC[b1, b2]) / tc_actual * 100:.1f}%)")

    # --- sensitivity sweep: up to which GC modeler cost do they pay off?
    CsC = STAFF["BIM coordinator"][1]
    print("\n" + "=" * 78)
    print("Sensitivity sweep – optimal team vs GC modeler cost (routing = fastest)")
    print(f"Fixed (paper): μ_C = {MUS[0]:g}, μ_M = {MUS[1]:g} RFIs/day, Cs_C = {CsC:,} KRW/h."
          f"  Swept: Cs_M = ratio·Cs_C")
    print("=" * 78)
    best, Lg, breakeven, at_edge = modeler_cost_sweep()
    print(f"  {'ratio':>6s}{'Cs_M (KRW/h)':>14s}{'optimal team':>14s}{'L':>7s}{'Total':>11s}")
    base_ratio = CS_MODELER / CsC
    for r in SWEEP_PRINT:
        n1, n2, tc = best[r]
        mark = "  <-- paper (derived)" if abs(r - base_ratio) < 1e-3 else ""
        print(f"  {r:>6.2f}{fmt(r * CsC, 0):>14s}{team_str((n1, n2)):>14s}"
              f"{fmt(Lg[n1, n2]):>7s}{fmt(tc, 0):>11s}{mark}")
    print(f"  Break-even: GC modelers enter the optimal team only if Cs_M < "
          f"{breakeven:.3f}·Cs_C = {breakeven * CsC:,.0f} KRW/h "
          f"(derived paper value: {CS_MODELER:,.0f} KRW/h = {base_ratio:.2f}·Cs_C)")
    print(f"  Note: adding GC modelers to {team_str((3, 0))} raises L "
          f"({fmt(Lg[3, 0])} -> {fmt(Lg[3, 1])} with one modeler): when the coordinators"
          f" are busy, RFIs go to a slow server instead of waiting a little longer.")
    if at_edge:
        print("  warning: some optima lie on the edge of the explored grid "
              "(increase SWEEP_N_MAX)")

    # --- Fig: Pn, real team vs the paper's approximation
    fig, ax = plt.subplots(figsize=(7, 4.2))
    sim7 = simulate_hetero(lam, MUS, ACTUAL_TEAM, "fastest", seed=7)
    ns = np.arange(30)
    ax.bar(ns, [hf.Pn(n) for n in ns], 0.7, color="C0",
           label=f"Real team {team_str(ACTUAL_TEAM)} – analytical")
    ax.plot(ns, [sim7["Pn"].get(n, 0) for n in ns], "o", ms=5, color="C1",
            label="Real team – simulation")
    ax.step(ns, [hom.Pn(n) for n in ns], where="mid", color="0.35", lw=1.5,
            label=f"Paper: homogeneous s={P3['s_analysis']}, μ={P3['mu']}")
    ax.set_title(P3_NAME)
    ax.set_xlabel("No. of RFIs in the system (n)")
    ax.set_ylabel("Pn")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(HET / "fig_hetero_Pn.png", dpi=130)
    plt.close()

    # --- Fig: total-cost heatmap over the staff mix
    fig, ax = plt.subplots(figsize=(7, 5.5))
    tc_min = np.nanmin(TC)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("0.92")  # unstable mixes (ρ ≥ 1)
    im = ax.imshow(np.ma.masked_invalid(TC), origin="lower", cmap=cmap,
                   vmin=tc_min, vmax=2 * tc_min)
    ax.plot(b2, b1, marker="*", ms=18, color="white", mec="black", ls="none",
            label=f"Optimal mix {team_str((b1, b2))}")
    ax.plot(ACTUAL_TEAM[1], ACTUAL_TEAM[0], marker="s", ms=14, mfc="none", mec="red",
            mew=2, ls="none", label=f"Actual team {team_str(ACTUAL_TEAM)}")
    ax.set_title(f"{P3_NAME}: total cost over the staff mix")
    ax.set_xlabel(f"No. of {NAMES[1]}s")
    ax.set_ylabel(f"No. of {NAMES[0]}s")
    ax.legend(loc="upper right", fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.046)
    cb.set_label("Total cost (KRW/hour, capped at 2× min)")
    plt.tight_layout()
    plt.savefig(HET / "fig_hetero_costs.png", dpi=130)
    plt.close()

    # --- Fig: total cost vs GC modeler cost, for every team that is optimal somewhere
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ratios = np.array(list(best))
    cs_m = ratios * CsC
    teams = list(dict.fromkeys(b[:2] for b in best.values()))   # in order of appearance
    for k, (n1, n2) in enumerate(teams):
        ax.plot(cs_m, CsC * n1 + cs_m * n2 + CW * Lg[n1, n2], lw=1.2, color=f"C{k}",
                label=f"{team_str((n1, n2))}  (L = {Lg[n1, n2]:.2f})")
    ax.plot(cs_m, [b[2] for b in best.values()], color="black", lw=2.5, alpha=0.35,
            label="optimal total cost")
    ax.axvline(breakeven * CsC, color="0.3", ls=":",
               label=f"break-even Cs_M = {breakeven * CsC:,.0f}")
    ax.axvline(CS_MODELER, color="purple", ls="--",
               label=f"paper (derived) Cs_M = {CS_MODELER:,.0f}")
    ax.set_xlim(0, CsC)
    ax.set_ylim(0.95 * min(b[2] for b in best.values()),
                1.15 * max(b[2] for b in best.values()))
    ax.set_title(f"{P3_NAME}: optimal team vs GC modeler cost "
                 f"(μ_C = {MUS[0]:g}, μ_M = {MUS[1]:g})")
    ax.set_xlabel("GC modeler cost  Cs_M (KRW/hour)")
    ax.set_ylabel("Total cost (KRW/hour)")
    sec = ax.secondary_xaxis("top", functions=(lambda x: x / CsC, lambda r: r * CsC))
    sec.set_xlabel("Cs_M / Cs_coordinator")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(HET / "fig_hetero_sweep.png", dpi=130)
    plt.close()
    print(f"\nPlots saved to {HET}: fig_hetero_Pn.png, fig_hetero_costs.png, "
          f"fig_hetero_sweep.png")




# ---------------------------------------------------------------------------
# 9. QUEUE DISCIPLINE: FCFS vs SPT, PROJECT 3
# ---------------------------------------------------------------------------
SPT_GRID = (5, 7)            # teams explored under SPT: 0..5 coordinators, 0..7 modelers
SPT_N_CUSTOMERS = 100_000    # RFIs per simulated team in the SPT cost grid


def spt_L_grid(n_max=SPT_GRID, n_customers=SPT_N_CUSTOMERS, seed=1):
    """L of every (n_C, n_M) team under SPT (simulated, routing = fastest). All teams
    see the same RFIs (common random numbers), so differences between teams are not
    blurred by sampling noise. NaN = unstable."""
    L = np.full((n_max[0] + 1, n_max[1] + 1), np.nan)
    for n1, n2 in itertools.product(range(n_max[0] + 1), range(n_max[1] + 1)):
        if n1 * MUS[0] + n2 * MUS[1] > P3["lam"]:
            L[n1, n2] = simulate_hetero(P3["lam"], MUS, (n1, n2), "fastest", "spt",
                                        n_customers, warmup=3_000, seed=seed, pn=False)["L"]
    return L


def cost_from_L(L, cs_m=CS_MODELER):
    n1 = np.arange(L.shape[0])[:, None]
    n2 = np.arange(L.shape[1])[None, :]
    return STAFF["BIM coordinator"][1] * n1 + cs_m * n2 + CW * L


def breakeven_ratio(L):
    """Cs_M / Cs_C below which GC modelers enter the optimal team (TC linear in Cs_M)."""
    CsC = STAFF["BIM coordinator"][1]
    n1 = np.arange(L.shape[0])[:, None]
    n2 = np.arange(L.shape[1])[None, :]
    tc_coord_only = np.nanmin(CsC * n1[:, 0] + CW * L[:, 0])
    with np.errstate(invalid="ignore", divide="ignore"):
        cs_star = (tc_coord_only - CsC * n1 - CW * L) / n2
    return float(np.nanmax(cs_star[:, 1:])) / CsC


def best_per_headcount(TC, s_tot):
    cand = [(TC[n1, s_tot - n1], n1) for n1 in range(s_tot + 1)
            if n1 < TC.shape[0] and s_tot - n1 < TC.shape[1]
            and not np.isnan(TC[n1, s_tot - n1])]
    return min(cand) if cand else None


def run_spt_heterogeneous(homog_results=None, homog_spt=None):
    lam, mu, s = P3["lam"], P3["mu"], P3["s_analysis"]
    CsC = STAFF["BIM coordinator"][1]
    rows_hf, s_hf = homog_optimum(homog_results)
    if homog_spt is not None:
        rows_hs, s_hs = homog_spt[P3_NAME]
    else:
        rows_hs, s_hs = cost_table_spt(lam, mu, P3["Cs"], CW, P3["range"])
    tc_hf = next(r["TC"] for r in rows_hf if r["s"] == s_hf)
    tc_hs = next(r["TC"] for r in rows_hs if r["s"] == s_hs)

    print("\n" + "=" * 78)
    print(f"FCFS vs SPT – {P3_NAME}: paper's approximation vs real team")
    print("=" * 78)

    # --- performance: the same simulated RFIs in all four columns
    print("All columns simulated with the same RFIs (common random numbers).")
    print(f"'Paper' = homogeneous M/M/{s} with μ = {mu}; 'Real' = "
          f"{team_str(ACTUAL_TEAM, True)}, routing = fastest.")
    print("'long10%' / 'l10' = the 10% longest RFIs.")
    runs = {
        "Paper FCFS": simulate_mms(lam, mu, s, seed=42),
        "Paper SPT": simulate_mms_spt(lam, mu, s, seed=42),
        "Real FCFS": simulate_hetero(lam, MUS, ACTUAL_TEAM, "fastest", "fcfs", seed=42),
        "Real SPT": simulate_hetero(lam, MUS, ACTUAL_TEAM, "fastest", "spt", seed=42),
    }
    print(f"\n  {'':12s}" + "".join(f"{k:>12s}" for k in runs))
    for label, k in COMPARE_ROWS:
        print(f"  {label:12s}" + "".join(f"{fmt(r[k], 5):>12s}" for r in runs.values()))
    rf, rs = runs["Real FCFS"], runs["Real SPT"]
    print(f"  -> real team: SPT changes L by {(rs['L'] - rf['L']) / rf['L'] * 100:+.1f}% "
          f"and Wq by {(rs['Wq'] - rf['Wq']) / rf['Wq'] * 100:+.1f}%, but the 10% "
          f"longest RFIs wait {(rs['Wq_long'] - rf['Wq_long']) / rf['Wq_long'] * 100:+.1f}%"
          f" longer")

    # --- economic analysis: FCFS (analytical) vs SPT (simulated), same team grid
    print("\n" + "=" * 78)
    print(f"Economic analysis – coordinator/GC modeler mix, FCFS (analytical) vs SPT "
          f"(simulated, {SPT_N_CUSTOMERS:,} RFIs/team)")
    print(f"Cs_C = {CsC:,}, Cs_M = {CS_MODELER:,.0f} KRW/h. Teams explored: up to "
          f"{SPT_GRID[0]} coordinators and {SPT_GRID[1]} GC modelers.")
    print("=" * 78)
    _, Lf_full, _ = hetero_cost_grid(lam, MUS, [0.0, 0.0], CW, max(SPT_GRID))
    Lf = Lf_full[:SPT_GRID[0] + 1, :SPT_GRID[1] + 1]
    Ls = spt_L_grid()
    TCf, TCs = cost_from_L(Lf), cost_from_L(Ls)

    print(f"  {'s total':>7s}{'FCFS mix':>10s}{'L':>7s}{'TC FCFS':>11s}"
          f"{'SPT mix':>10s}{'L':>7s}{'TC SPT':>11s}")
    for s_tot in P3["range"]:
        f, p = best_per_headcount(TCf, s_tot), best_per_headcount(TCs, s_tot)
        cells = []
        for b, Lg in ((f, Lf), (p, Ls)):
            if b is None:
                cells.append(f"{'unstable':>10s}{'':>7s}{'':>11s}")
            else:
                t = (b[1], s_tot - b[1])
                cells.append(f"{team_str(t):>10s}{fmt(Lg[t]):>7s}{fmt(b[0], 0):>11s}")
        print(f"  {s_tot:>7d}" + "".join(cells))

    print("\n  Scenarios (paper, end of Section 5.3) and optimum under each discipline:")
    print(f"  {'':26s}{'team':>7s}{'L FCFS':>9s}{'TC FCFS':>11s}{'L SPT':>9s}"
          f"{'TC SPT':>11s}{'SPT vs FCFS':>13s}")
    bf = tuple(int(x) for x in np.unravel_index(np.nanargmin(TCf), TCf.shape))
    bs = tuple(int(x) for x in np.unravel_index(np.nanargmin(TCs), TCs.shape))
    scen = dict(SCENARIOS)
    scen["Optimal mix FCFS"] = bf
    scen["Optimal mix SPT"] = bs
    for label, t in scen.items():
        print(f"  {label:26s}{team_str(t):>7s}{fmt(Lf[t]):>9s}{fmt(TCf[t], 0):>11s}"
              f"{fmt(Ls[t]):>9s}{fmt(TCs[t], 0):>11s}"
              f"{(TCs[t] - TCf[t]) / TCf[t] * 100:>+12.1f}%")

    print(f"\n  optimum  paper homogeneous FCFS: s = {s_hf:<2d}  TC = {fmt(tc_hf, 0)}")
    print(f"           paper homogeneous SPT : s = {s_hs:<2d}  TC = {fmt(tc_hs, 0)}"
          f"  ({(tc_hs - tc_hf) / tc_hf * 100:+.1f}%)")
    print(f"           real team mix FCFS: {team_str(bf):>6s}  TC = {fmt(TCf[bf], 0)}"
          f"  ({(TCf[bf] - tc_hf) / tc_hf * 100:+.1f}%)")
    print(f"           real team mix SPT : {team_str(bs):>6s}  TC = {fmt(TCs[bs], 0)}"
          f"  ({(TCs[bs] - tc_hf) / tc_hf * 100:+.1f}%)")
    second = np.sort(TCs[~np.isnan(TCs)])[1]
    print(f"  (SPT: gap between the best and second-best team = "
          f"{(second - TCs[bs]) / TCs[bs] * 100:.1f}%. SPT costs are simulated; with "
          f"seeds 1-6 and 200,000 RFIs, 2C+0M beat 3C+0M by 900-1,800 KRW/h every time)")

    be_f, be_s = breakeven_ratio(Lf), breakeven_ratio(Ls)
    print(f"\n  GC modeler break-even cost (μ_M = {MUS[1]:g} fixed):")
    print(f"    FCFS: Cs_M < {be_f:.3f}·Cs_C = {be_f * CsC:,.0f} KRW/h")
    print(f"    SPT : Cs_M < {be_s:.3f}·Cs_C = {be_s * CsC:,.0f} KRW/h   "
          f"(derived paper value: {CS_MODELER:,.0f} KRW/h)")

    # --- Fig: mean wait vs wait of the longest RFIs, the four configurations
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(runs))
    ax.bar(x - 0.2, [r["Wq"] * HOURS_PER_DAY for r in runs.values()], 0.4,
           label="All RFIs")
    ax.bar(x + 0.2, [r["Wq_long"] * HOURS_PER_DAY for r in runs.values()], 0.4,
           label="10% longest RFIs")
    ax.set_xticks(x, list(runs))
    ax.set_title(f"{P3_NAME}: paper M/M/{s} vs real team {team_str(ACTUAL_TEAM)}")
    ax.set_ylabel("Mean waiting time in queue (hours)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(HET / "fig_spt_hetero_wait.png", dpi=130)
    plt.close()

    # --- Fig: waiting time per RFI-size decile
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    deciles = np.arange(1, 11)
    for k, st in [("Paper FCFS", "o--"), ("Paper SPT", "s--"),
                  ("Real FCFS", "o-"), ("Real SPT", "s-")]:
        ax.plot(deciles, wait_by_size(runs[k]) * HOURS_PER_DAY, st, label=k)
    ax.set_title(f"{P3_NAME}: who pays for SPT?")
    ax.set_xlabel("RFI size decile (1 = shortest, 10 = longest)")
    ax.set_ylabel("Mean waiting time in queue (hours)")
    ax.set_xticks(deciles)
    ax.legend()
    plt.tight_layout()
    plt.savefig(HET / "fig_spt_hetero_wait_by_size.png", dpi=130)
    plt.close()

    # --- Fig: total cost of the scenarios, FCFS vs SPT
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = list(scen)
    x = np.arange(len(labels))
    ax.bar(x - 0.2, [TCf[t] for t in scen.values()], 0.4, label="FCFS (analytical)")
    ax.bar(x + 0.2, [TCs[t] for t in scen.values()], 0.4, label="SPT (simulated)")
    ax.axhline(tc_hf, color="0.3", ls="--", lw=1,
               label=f"paper homogeneous optimum FCFS (s = {s_hf})")
    ax.set_xticks(x, [f"{l}\n{team_str(t)}" for l, t in scen.items()], fontsize=8)
    ax.set_ylabel("Total cost (KRW/hour)")
    ax.set_title(f"{P3_NAME}: total cost per team, FCFS vs SPT")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(HET / "fig_spt_hetero_costs.png", dpi=130)
    plt.close()
    print(f"\nPlots saved to {HET}: fig_spt_hetero_wait.png, "
          f"fig_spt_hetero_wait_by_size.png, fig_spt_hetero_costs.png")
    return dict(hf=tc_hf, hs=tc_hs, ef=float(TCf[bf]), es=float(TCs[bs]))


def main():
    run_heterogeneous()
    run_spt_heterogeneous()


if __name__ == "__main__":
    main()
