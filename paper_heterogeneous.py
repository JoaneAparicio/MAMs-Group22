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

Uses the homogeneous model, paper cases and helpers from paper_homogeneous.py,
and the SPT engine and shared simulation measures from priority.py.

The compute_* functions only COMPUTE and return pandas DataFrames; the tables and
figures are made in results.ipynb.

Units: time in DAYS, costs in KRW per HOUR (as in the paper, 8-h workday).
Dependencies: numpy, scipy, pandas
"""
import itertools
import math

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

from paper_homogeneous import (CASES, CW, HOURS_PER_DAY, OUT, MMs, analytical_measures,
                               cost_frame, cost_table, cost_table_spt, measures_frame,
                               simulate_mms, simulate_mms_spt)
from priority import COMPARE_ROWS, simulate_spt_core, summarize, wait_by_size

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


def best_per_headcount(TC, s_tot):
    """(TC, n_C) of the cheapest split of s_tot staff in the TC grid (None if unstable)."""
    cand = [(TC[n1, s_tot - n1], n1) for n1 in range(s_tot + 1)
            if n1 < TC.shape[0] and s_tot - n1 < TC.shape[1]
            and not np.isnan(TC[n1, s_tot - n1])]
    return min(cand) if cand else None


def paper_approx(s=None):
    """The paper's homogeneous model of Project 3 (μ = 1.67 for every staff member)."""
    return MMs(P3["lam"], P3["mu"], P3["s_analysis"] if s is None else s)


def homog_p3(hom=None):
    """(cost DataFrame, optimal s) of the paper's homogeneous model for Project 3.
    hom: output of paper_homogeneous.compute_homogeneous (recomputed if None)."""
    if hom is not None:
        return hom["costs"][P3_NAME], hom["s_opt"][P3_NAME]
    rows, s_opt = cost_table(P3["lam"], P3["mu"], P3["Cs"], CW, P3["range"])
    return cost_frame(rows), s_opt


def staff_table():
    return pd.DataFrame({t: {"μ (RFIs/day)": mu, "Cs (KRW/h)": cs, "in actual team": n}
                         for (t, (mu, cs)), n in zip(STAFF.items(), ACTUAL_TEAM)}).T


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
    return best, L, breakeven_ratio(L), at_edge


def breakeven_ratio(L):
    """Cs_M / Cs_C below which GC modelers enter the optimal team (TC linear in Cs_M)."""
    CsC = STAFF["BIM coordinator"][1]
    n1 = np.arange(L.shape[0])[:, None]
    n2 = np.arange(L.shape[1])[None, :]
    tc_coord_only = np.nanmin(CsC * n1[:, 0] + CW * L[:, 0])
    with np.errstate(invalid="ignore", divide="ignore"):
        cs_star = (tc_coord_only - CsC * n1 - CW * L) / n2
    return float(np.nanmax(cs_star[:, 1:])) / CsC


def compute_heterogeneous(hom=None, seed=42, seed_pn=7):
    """Part B – Project 3 with its real team. hom: output of compute_homogeneous.
    Returns a dict with:
      staff, summary          : staff types and key numbers (Series)
      validation_err          : HeteroMMs with one type vs the homogeneous M/M/s
      perf, util              : real team vs the paper's M/M/3 (Tables 7/8)
      pn                      : Pn of the real team (analytical, simulated) and paper
      TC, L, best             : cost and L grids over (n_C, n_M), optimal team
      by_headcount, scenarios : best mix per headcount; paper's alternatives (5.3)
      sweep, sweep_L          : optimal team per GC modeler cost; L grid of the sweep
      breakeven               : Cs_M / Cs_C below which GC modelers pay off
    """
    lam = P3["lam"]
    costs_h, s_opt_h = homog_p3(hom)
    CsC = STAFF["BIM coordinator"][1]

    # validation: one single type must reproduce the homogeneous model
    a = analytical_measures(HeteroMMs(lam, [P3["mu"]], [P3["s_analysis"]]))
    b = analytical_measures(paper_approx())
    validation_err = max(abs(a[k] - b[k]) for k in ("L", "W", "PW1", "PWq1"))

    # performance: real team vs the paper's homogeneous approximation
    hom_m = paper_approx()
    hf = HeteroMMs(lam, MUS, ACTUAL_TEAM, "fastest")
    hr = HeteroMMs(lam, MUS, ACTUAL_TEAM, "random")
    sim = simulate_hetero(lam, MUS, ACTUAL_TEAM, "fastest", seed=seed)
    perf = measures_frame({f"Paper M/M/{P3['s_analysis']}": analytical_measures(hom_m),
                           "Real fastest (analytical)": analytical_measures(hf),
                           "Real fastest (simulated)": sim,
                           "Real random (analytical)": analytical_measures(hr)})
    util = pd.DataFrame({"fastest (analytical)": hf.utilization(),
                         "fastest (simulated)": sim["util"],
                         "random (analytical)": hr.utilization()}, index=NAMES)
    sim_pn = simulate_hetero(lam, MUS, ACTUAL_TEAM, "fastest", seed=seed_pn)
    ns = np.arange(30)
    pn = pd.DataFrame({"Real team (analytical)": [hf.Pn(n) for n in ns],
                       "Real team (simulated)": [sim_pn["Pn"].get(n, 0) for n in ns],
                       "Paper M/M/3": [hom_m.Pn(n) for n in ns]},
                      index=pd.Index(ns, name="n"))

    # economic analysis: optimal coordinator / GC modeler mix
    TC, L, best = hetero_cost_grid(lam, MUS, COSTS, CW, N_MAX)
    rows = []
    for s_tot in P3["range"]:
        bh = best_per_headcount(TC, s_tot)
        t = (bh[1], s_tot - bh[1]) if bh else None
        rows.append({"s total": s_tot, "best team": team_str(t) if t else "unstable",
                     "L": L[t] if t else np.nan, "Total": bh[0] if bh else np.nan,
                     "optimal": t == best})
    by_headcount = pd.DataFrame(rows).set_index("s total")

    scen = dict(SCENARIOS, **{"Optimal mix": best})
    rows = []
    for label, t in scen.items():
        mm = HeteroMMs(lam, MUS, t, "fastest")
        rows.append({"scenario": label, "team": team_str(t), "ρ": mm.rho, "L": mm.L(),
                     "W (hours)": mm.W() * HOURS_PER_DAY,
                     "Service": COSTS[0] * t[0] + COSTS[1] * t[1],
                     "Waiting": CW * mm.L(), "Total": TC[t]})
    scenarios = pd.DataFrame(rows).set_index("scenario")

    # sensitivity sweep over the GC modeler cost
    sw, sweep_L, breakeven, at_edge = modeler_cost_sweep()
    sweep = pd.DataFrame([{"ratio": r, "Cs_M (KRW/h)": r * CsC, "n_C": n1, "n_M": n2,
                           "team": team_str((n1, n2)), "L": sweep_L[n1, n2], "Total": tc}
                          for r, (n1, n2, tc) in sw.items()]).set_index("ratio")

    tc_hom_opt = costs_h.loc[s_opt_h, "Total"]
    summary = pd.Series({
        "capacity paper (RFIs/day)": P3["s_analysis"] * P3["mu"],
        "capacity real (RFIs/day)": hf.M,
        "ρ paper": hom_m.rho, "ρ real": hf.rho,
        "L gap paper vs real (%)": (hom_m.L() - hf.L()) / hf.L() * 100,
        "TC actual team, real model": TC[ACTUAL_TEAM],
        "TC actual team, paper model (s=3)": costs_h.loc[P3["s_analysis"], "Total"],
        "optimal team": team_str(best), "TC optimal team": TC[best],
        "paper optimal s": s_opt_h, "TC paper optimum": tc_hom_opt,
        "optimal team vs paper optimum (%)": (TC[best] - tc_hom_opt) / tc_hom_opt * 100,
        "saving vs actual team (%)": (TC[ACTUAL_TEAM] - TC[best]) / TC[ACTUAL_TEAM] * 100,
        "Cs_M derived (KRW/h)": CS_MODELER,
        "break-even Cs_M (KRW/h)": breakeven * CsC,
        "sweep optimum on grid edge": at_edge,
    })
    return dict(staff=staff_table(), summary=summary, validation_err=validation_err,
                perf=perf, util=util, pn=pn, TC=TC, L=L, best=best,
                by_headcount=by_headcount, scenarios=scenarios,
                sweep=sweep, sweep_L=sweep_L, breakeven=breakeven)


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


def compute_spt_heterogeneous(hom=None, spt=None, seed=42):
    """FCFS vs SPT for Project 3: the paper's M/M/3 vs the real team.
    hom, spt: outputs of compute_homogeneous / compute_spt_homogeneous. Returns:
      perf        : the 4 configurations with the same simulated RFIs
      wait        : mean Wq (days) per RFI-size decile, the 4 configurations
      by_headcount: best mix per headcount, FCFS (analytical) vs SPT (simulated)
      scenarios   : paper's alternatives (5.3) and the optimum of each discipline
      optima      : optimal staffing of the 4 model variants
      breakeven   : GC modeler break-even cost under each discipline
      Lf, Ls, TCf, TCs, best_f, best_s, spt_gap_pct : grids and optima
    """
    lam, mu, s = P3["lam"], P3["mu"], P3["s_analysis"]
    CsC = STAFF["BIM coordinator"][1]
    costs_h, s_hf = homog_p3(hom)
    tc_hf, L_hf = costs_h.loc[s_hf, "Total"], costs_h.loc[s_hf, "L"]
    if spt is not None:
        s_hs = spt["s_opt"][P3_NAME]
        tc_hs = spt["costs"][P3_NAME].loc[s_hs, "Total SPT"]
        L_hs = spt["costs"][P3_NAME].loc[s_hs, "L SPT"]
    else:
        rows, s_hs = cost_table_spt(lam, mu, P3["Cs"], CW, P3["range"])
        df = cost_frame(rows)
        tc_hs, L_hs = df.loc[s_hs, "Total"], df.loc[s_hs, "L"]

    # performance: the same simulated RFIs in all four columns
    runs = {
        "Paper FCFS": simulate_mms(lam, mu, s, seed=seed),
        "Paper SPT": simulate_mms_spt(lam, mu, s, seed=seed),
        "Real FCFS": simulate_hetero(lam, MUS, ACTUAL_TEAM, "fastest", "fcfs", seed=seed),
        "Real SPT": simulate_hetero(lam, MUS, ACTUAL_TEAM, "fastest", "spt", seed=seed),
    }
    perf = measures_frame(runs, COMPARE_ROWS)
    wait = pd.DataFrame({k: wait_by_size(r) for k, r in runs.items()},
                        index=pd.Index(range(1, 11), name="RFI size decile"))

    # economic analysis: FCFS (analytical) vs SPT (simulated), same team grid
    _, Lf_full, _ = hetero_cost_grid(lam, MUS, [0.0, 0.0], CW, max(SPT_GRID))
    Lf = Lf_full[:SPT_GRID[0] + 1, :SPT_GRID[1] + 1]
    Ls = spt_L_grid()
    TCf, TCs = cost_from_L(Lf), cost_from_L(Ls)
    bf = tuple(int(x) for x in np.unravel_index(np.nanargmin(TCf), TCf.shape))
    bs = tuple(int(x) for x in np.unravel_index(np.nanargmin(TCs), TCs.shape))

    rows = []
    for s_tot in P3["range"]:
        row = {"s total": s_tot}
        for tag, TCg, Lg in (("FCFS", TCf, Lf), ("SPT", TCs, Ls)):
            b = best_per_headcount(TCg, s_tot)
            t = (b[1], s_tot - b[1]) if b else None
            row.update({f"team {tag}": team_str(t) if t else "unstable",
                        f"L {tag}": Lg[t] if t else np.nan,
                        f"Total {tag}": b[0] if b else np.nan})
        rows.append(row)
    by_headcount = pd.DataFrame(rows).set_index("s total")

    scen = dict(SCENARIOS, **{"Optimal mix FCFS": bf, "Optimal mix SPT": bs})
    scenarios = pd.DataFrame([{"scenario": label, "team": team_str(t),
                               "L FCFS": Lf[t], "Total FCFS": TCf[t],
                               "L SPT": Ls[t], "Total SPT": TCs[t],
                               "SPT vs FCFS (%)": (TCs[t] - TCf[t]) / TCf[t] * 100}
                              for label, t in scen.items()]).set_index("scenario")

    optima = pd.DataFrame([
        {"model": "Paper (homogeneous μ=1.67)", "discipline": "FCFS",
         "method": "analytical – paper", "optimal team": f"s = {s_hf}",
         "L": L_hf, "Total": tc_hf},
        {"model": "Paper (homogeneous μ=1.67)", "discipline": "SPT",
         "method": "simulated", "optimal team": f"s = {s_hs}", "L": L_hs, "Total": tc_hs},
        {"model": "Real team (coordinators + GC modelers)", "discipline": "FCFS",
         "method": "analytical – CTMC", "optimal team": team_str(bf),
         "L": Lf[bf], "Total": TCf[bf]},
        {"model": "Real team (coordinators + GC modelers)", "discipline": "SPT",
         "method": "simulated", "optimal team": team_str(bs), "L": Ls[bs], "Total": TCs[bs]},
    ])
    optima["vs paper FCFS (%)"] = (optima["Total"] - tc_hf) / tc_hf * 100

    breakeven = pd.Series({"FCFS": breakeven_ratio(Lf) * CsC,
                           "SPT": breakeven_ratio(Ls) * CsC,
                           "derived paper value": CS_MODELER}, name="Cs_M (KRW/h)")
    second = np.sort(TCs[~np.isnan(TCs)])[1]
    return dict(perf=perf, wait=wait, by_headcount=by_headcount, scenarios=scenarios,
                optima=optima, breakeven=breakeven, Lf=Lf, Ls=Ls, TCf=TCf, TCs=TCs,
                best_f=bf, best_s=bs, tc_paper_fcfs=tc_hf, s_paper_fcfs=s_hf,
                spt_gap_pct=(second - TCs[bs]) / TCs[bs] * 100)
