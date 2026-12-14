"""
Extension of Part B (Project 3, heterogeneous servers): ROUTING BY RFI DIFFICULTY.

In paper_heterogeneous.py an RFI goes to whichever server is free, whatever its size.
Here the RFI size (work, known on arrival as in the SPT extension) decides WHO may
handle it:

  difficult RFI (work > θ) -> only BIM coordinators (fast, μ = 3)
  easy RFI      (work ≤ θ) -> GC modelers (slow, μ = 1)

Two variants of the rule:
  - "strict"  : two separate pools. Coordinators only do difficult RFIs, modelers only
                easy ones (a coordinator stays idle even if easy RFIs are waiting).
  - "flexible": difficult RFIs only to coordinators; easy RFIs preferably to a modeler,
                but an idle coordinator also takes an easy RFI when no difficult one is
                waiting (coordinators help, modelers never take difficult RFIs).
  - "reserved": difficult RFIs only to coordinators; an easy RFI goes to the FASTEST
                idle server (a coordinator if one is idle, as the 'fastest' routing of
                paper_heterogeneous). A coordinator that frees up takes a waiting
                difficult RFI first. Only difference with plain FCFS: modelers never
                take difficult RFIs and difficult RFIs jump ahead for coordinators.
Inside each class the queue is FCFS.

The threshold is given as the SHARE of difficult RFIs p_D: work ~ Exp(1), so
θ = -ln(p_D). Teams without coordinators or without modelers cannot split the work;
they fall back to a single FCFS queue (same as paper_heterogeneous).

Everything here is SIMULATED (no exact formula for size-based routing). All runs use
the same RFIs as simulate_hetero for the same seed (common random numbers), so they
are directly comparable with the FCFS / SPT results of the real team.

Units: time in DAYS, costs in KRW per HOUR.
"""
import heapq
import itertools
import math

import numpy as np
import pandas as pd

from paper_heterogeneous import (ACTUAL_TEAM, COSTS, CW, MUS, NAMES, P3, SPT_GRID,
                                 simulate_hetero, team_str)
from paper_homogeneous import measures_frame
from priority import COMPARE_ROWS, summarize, wait_by_size

RULES = ("strict", "flexible", "reserved")
SHARES = np.round(np.arange(0.05, 1.0, 0.05), 2)     # share of difficult RFIs swept
SWEEP_SEEDS = (42, 43, 44, 45, 46)                   # actual-team sweep: mean of 5 runs
GRID_SHARES = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)  # coarser, team grid
GRID_RULE = "reserved"                               # rule used in the team grid
GRID_N_CUSTOMERS = 100_000


def theta(p_difficult):
    """Work threshold so that a share p_difficult of the RFIs is 'difficult'."""
    return -math.log(p_difficult)


def work_loads(lam, p_difficult):
    """Work arriving per day from difficult and from easy RFIs (work ~ Exp(1))."""
    th = theta(p_difficult)
    wd = lam * math.exp(-th) * (1 + th)          # λ·E[work; work > θ]
    return wd, lam - wd


def is_stable(lam, counts, p_difficult, rule):
    """Stability of the size-routed system (capacity of each pool)."""
    nC, nM = counts
    muC, muM = MUS
    if nC == 0 or nM == 0:                        # no split: single FCFS queue
        return lam < nC * muC + nM * muM
    wd, we = work_loads(lam, p_difficult)
    if rule == "strict":
        return wd < nC * muC and we < nM * muM
    # flexible / reserved: modelers only do easy work, the rest of the easy work goes to coordinators
    overflow = max(0.0, we - nM * muM)            # easy work/day modelers can't absorb
    return (wd + overflow) / muC < nC


def simulate_size_routing(lam, counts, p_difficult, rule="flexible",
                          n_customers=200_000, warmup=5_000, seed=0, pn=True):
    """Event-driven simulation of the real team (type 0 = coordinator, 1 = modeler)
    with routing by RFI difficulty. Same RFIs as simulate_hetero(seed=seed)."""
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1 / lam, n_customers))
    work = rng.exponential(1.0, n_customers)
    rng.random(n_customers)                        # keep the RNG stream as simulate_hetero

    nC, nM = counts
    split = nC > 0 and nM > 0
    th = theta(p_difficult) if split else math.inf
    srv_mu = [MUS[0]] * nC + [MUS[1]] * nM
    srv_type = [0] * nC + [1] * nM
    coord_helps = rule != "strict" or not split    # coordinators may take easy RFIs
    easy_to = (0, 1) if rule == "reserved" or not split else (1, 0)  # idle-type order

    arr, wk = arrivals.tolist(), work.tolist()
    n = n_customers
    start, end, server = [0.0] * n, [0.0] * n, [0] * n
    idle = [[j for j in range(nC + nM) if srv_type[j] == k] for k in (0, 1)]
    busy = []                    # heap (end time, server)
    qD, qE = [], []              # FCFS queues (RFI index) of difficult / easy RFIs
    hD = hE = 0                  # heads of the queues (lists used as FIFO)

    def serve(i, j, t):
        start[i], server[i] = t, j
        end[i] = t + wk[i] / srv_mu[j]
        heapq.heappush(busy, (end[i], j))

    i = 0
    while i < n or hD < len(qD) or hE < len(qE):
        t_arr = arr[i] if i < n else math.inf
        if busy and busy[0][0] <= t_arr:                       # departure
            t, j = heapq.heappop(busy)
            if srv_type[j] == 0:
                if hD < len(qD):
                    serve(qD[hD], j, t); hD += 1
                elif coord_helps and hE < len(qE):
                    serve(qE[hE], j, t); hE += 1
                else:
                    idle[0].append(j)
            else:
                if hE < len(qE):
                    serve(qE[hE], j, t); hE += 1
                elif not split and hD < len(qD):
                    serve(qD[hD], j, t); hD += 1
                else:
                    idle[1].append(j)
        else:                                                  # arrival
            if wk[i] > th:                                     # difficult
                if idle[0]:
                    serve(i, idle[0].pop(), t_arr)
                else:
                    qD.append(i)
            else:                                              # easy
                k = next((k for k in easy_to if idle[k] and (k == 1 or coord_helps)),
                         None)
                if k is None:
                    qE.append(i)
                else:
                    serve(i, idle[k].pop(), t_arr)
            i += 1

    start, end = np.array(start), np.array(end)
    stype = np.array(srv_type)[np.array(server)]
    sl = slice(warmup, None)
    span = arrivals[-1] - arrivals[warmup]
    busy_t = (end - start)[sl]
    out = summarize(lam, arrivals, start, end, work, warmup, pn)
    out["util"] = [busy_t[stype[sl] == k].sum() / (c * span) if c else float("nan")
                   for k, c in enumerate(counts)]
    diff = work[sl] > th
    out["Wq_difficult"] = out["Wq_all"][diff].mean() if diff.any() else float("nan")
    out["Wq_easy"] = out["Wq_all"][~diff].mean()
    return out


# ---------------------------------------------------------------------------
# RESULTS
# ---------------------------------------------------------------------------
def share_sweep(counts=ACTUAL_TEAM, shares=SHARES, n_customers=200_000,
                seeds=SWEEP_SEEDS):
    """Mean L of a team for every share of difficult RFIs and every rule, averaged over
    several seeds. FCFS and SPT with the same RFIs as reference. NaN = unstable."""
    lam = P3["lam"]
    ref = {d.upper(): np.mean([simulate_hetero(lam, MUS, counts, "fastest", d,
                                               n_customers, seed=sd, pn=False)["L"]
                               for sd in seeds]) for d in ("fcfs", "spt")}
    rows = []
    for p in shares:
        row = {"share difficult": p, "θ (work)": theta(p)}
        for rule in RULES:
            row[f"L {rule}"] = np.mean([
                simulate_size_routing(lam, counts, p, rule, n_customers, seed=sd,
                                      pn=False)["L"] for sd in seeds]) \
                if is_stable(lam, counts, p, rule) else np.nan
        rows.append(row)
    df = pd.DataFrame(rows).set_index("share difficult")
    for k, v in ref.items():
        df[f"L {k} (same RFIs)"] = v
    return df


def team_grid(n_max=SPT_GRID, shares=GRID_SHARES, rule=GRID_RULE,
              n_customers=GRID_N_CUSTOMERS, seed=1):
    """For every (n_C, n_M) team: L with the best share of difficult RFIs, and L under
    FCFS with the same RFIs (all simulated, same RFIs for every team and share).
    Returns the L grid of size routing, the best-share grid and the FCFS L grid."""
    lam = P3["lam"]
    L = np.full((n_max[0] + 1, n_max[1] + 1), np.nan)
    P = np.full_like(L, np.nan)
    Lf = np.full_like(L, np.nan)
    for n1, n2 in itertools.product(range(n_max[0] + 1), range(n_max[1] + 1)):
        if n1 * MUS[0] + n2 * MUS[1] <= lam:
            continue
        Lf[n1, n2] = simulate_hetero(lam, MUS, (n1, n2), "fastest", "fcfs", n_customers,
                                     warmup=3_000, seed=seed, pn=False)["L"]
        if not (n1 and n2):                     # no split possible: same as FCFS
            L[n1, n2] = Lf[n1, n2]
            continue
        for p in shares:
            if not is_stable(lam, (n1, n2), p, rule):
                continue
            Lp = simulate_size_routing(lam, (n1, n2), p, rule, n_customers,
                                       warmup=3_000, seed=seed, pn=False)["L"]
            if np.isnan(L[n1, n2]) or Lp < L[n1, n2]:
                L[n1, n2], P[n1, n2] = Lp, p
    return L, P, Lf


def tc_grid(L):
    n1 = np.arange(L.shape[0])[:, None]
    n2 = np.arange(L.shape[1])[None, :]
    return COSTS[0] * n1 + COSTS[1] * n2 + CW * L


def argmin2(TC):
    return tuple(int(x) for x in np.unravel_index(np.nanargmin(TC), TC.shape))


def compute_size_routing(Y=None, seed=42):
    """Routing by RFI difficulty for Project 3.
    Y: output of paper_heterogeneous.compute_spt_heterogeneous (optional), to add the
    SPT optimum to the comparison. Returns a dict with:
      sweep            : mean L of the actual team vs share of difficult RFIs, per rule
      best_share       : best share per rule for the actual team (None if never stable)
      perf, util, wait : actual team, FCFS vs SPT vs size routing (same RFIs)
      L, P, TC, best   : team grid (GRID_RULE, best share per team) and its optimum
      Lf, TCf, best_f  : same grid under FCFS with the same simulated RFIs
      compare          : optimal team under FCFS, SPT and size routing
    """
    lam = P3["lam"]
    sweep = share_sweep()
    best_share = {r: (float(sweep[f"L {r}"].idxmin())
                      if sweep[f"L {r}"].notna().any() else None) for r in RULES}

    runs = {
        "FCFS": simulate_hetero(lam, MUS, ACTUAL_TEAM, "fastest", "fcfs", seed=seed),
        "SPT": simulate_hetero(lam, MUS, ACTUAL_TEAM, "fastest", "spt", seed=seed),
    }
    for r, p in best_share.items():
        if p is not None:
            runs[f"{r} (p_D={p:.2f})"] = simulate_size_routing(lam, ACTUAL_TEAM, p, r,
                                                                seed=seed)
    extra = [("Wq difficult", "Wq_difficult"), ("Wq easy", "Wq_easy")]
    perf = measures_frame(runs, COMPARE_ROWS + extra)
    util = pd.DataFrame({k: v["util"] for k, v in runs.items()}, index=NAMES)
    wait = pd.DataFrame({k: wait_by_size(v) for k, v in runs.items()},
                        index=pd.Index(range(1, 11), name="RFI size decile"))

    L, P, Lf = team_grid()
    TC, TCf = tc_grid(L), tc_grid(Lf)
    best, best_f = argmin2(TC), argmin2(TCf)

    rows = [{"discipline / routing": "FCFS (simulated, same RFIs)",
             "optimal team": team_str(best_f), "share difficult": np.nan,
             "L": Lf[best_f], "Total": TCf[best_f], "Total actual team": TCf[ACTUAL_TEAM]},
            {"discipline / routing": f"Size routing {GRID_RULE} (simulated)",
             "optimal team": team_str(best), "share difficult": P[best],
             "L": L[best], "Total": TC[best], "Total actual team": TC[ACTUAL_TEAM]}]
    if Y is not None:
        b = Y["best_s"]
        rows.append({"discipline / routing": "SPT (simulated, Part B extension)",
                     "optimal team": team_str(b), "share difficult": np.nan,
                     "L": Y["Ls"][b], "Total": Y["TCs"][b],
                     "Total actual team": Y["TCs"][ACTUAL_TEAM]})
    compare = pd.DataFrame(rows).set_index("discipline / routing")
    compare["vs FCFS (%)"] = (compare["Total"] / TCf[best_f] - 1) * 100

    return dict(sweep=sweep, best_share=best_share, perf=perf, util=util, wait=wait,
                L=L, P=P, TC=TC, best=best, Lf=Lf, TCf=TCf, best_f=best_f,
                compare=compare)
