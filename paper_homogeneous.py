"""
Simulation of the paper: "Optimal BIM staffing in construction projects using a queueing model"
(Ham, Moon, Kim, Kim - Automation in Construction 113, 2020)

PART A - HOMOGENEOUS SERVERS (as in the paper)
  1. Analytical M/M/s model  (Eqs. 1-9 of the paper)
  2. Economic analysis       (Eqs. 10-13): TC = Cs*s + Cw*L
  3. Discrete-event simulation (Monte Carlo) to validate the analytical model
  4. Paper cases (Table 6)

EXTENSION - QUEUE DISCIPLINE: SHORTEST PROCESSING TIME FIRST (SPT)
  5. Non-preemptive SPT: when a BIM staff member becomes free, they take the queued
     RFI with the shortest service time (assumed known on arrival) instead of the
     oldest one. No closed form exists for M/M/s-SPT, so it is evaluated by
     simulation; the simulator is validated against the exact M/M/1-SPT result.
  6. Results: compute_homogeneous (Tables 7-11, Figs. 3-8) and compute_spt_homogeneous
     (FCFS vs SPT: performance, fairness for long RFIs and optimal staffing).
     They only COMPUTE and return pandas DataFrames; the tables and figures are made
     in results.ipynb.

The heterogeneous-server extension is in paper_heterogeneous.py (it imports this module).
The model-independent SPT engine and shared simulation measures are in priority.py.

Units: time in DAYS, costs in KRW per HOUR (as in the paper, 8-h workday).
Dependencies: numpy, scipy, pandas
"""
import heapq
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from priority import (COMPARE_ROWS, mm1_spt_Wq, mms_spt_approx, simulate_spt_core, summarize,
                      wait_by_size)

HOURS_PER_DAY = 8

# ── Directory structure ──────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
OUT  = HERE / "Paper Results"
HOMO = OUT / "Homogeneous"
OUT.mkdir(parents=True, exist_ok=True)
HOMO.mkdir(parents=True, exist_ok=True)

# ===========================================================================
# PART A - HOMOGENEOUS SERVERS
# ===========================================================================

# ---------------------------------------------------------------------------
# 1. ANALYTICAL M/M/s MODEL
# ---------------------------------------------------------------------------
@dataclass
class MMs:
    lam: float  # λ: mean arrival rate (RFIs/day)
    mu: float   # μ: mean service rate per server (RFIs/day)
    s: int      # number of servers (BIM staff)

    @property
    def rho(self):
        return self.lam / (self.s * self.mu)

    @property
    def stable(self):
        return self.rho < 1

    @property
    def a(self):  # offered load λ/μ
        return self.lam / self.mu

    def P0(self):  # Eq. (1)
        if not self.stable:
            return float("nan")
        total = sum(self.a**n / math.factorial(n) for n in range(self.s))
        tail = self.a**self.s / (math.factorial(self.s) * (1 - self.rho))
        return 1.0 / (total + tail)

    def Lq(self):  # Eq. (2)
        if not self.stable:
            return float("nan")
        return (self.P0() * self.a**self.s * self.rho
                / (math.factorial(self.s) * (1 - self.rho) ** 2))

    def Wq(self):  # Eq. (3)
        return self.Lq() / self.lam

    def W(self):  # Eq. (4)
        return self.Wq() + 1 / self.mu

    def L(self):  # Eq. (5) Little: L = λW
        return self.lam * self.W()

    def Pn(self, n):  # Eqs. (6)-(7)
        if n <= self.s:
            c = self.a**n / math.factorial(n)
        else:
            c = self.a**n / (math.factorial(self.s) * self.s ** (n - self.s))
        return c * self.P0()

    def prob_W_greater_t(self, t):  # Eq. (8): P(W > t)
        return self._pw_formula(t)

    def _pw_formula(self, t):
        """Eq. (8): P(W>t) = e^{-μt} [1 + P0 (λ/μ)^s / (s!(1-ρ)) * (1 - e^{-μt(s-1-λ/μ)}) / (s-1-λ/μ)] """
        s, mu, rho, a = self.s, self.mu, self.rho, self.a
        den = s - 1 - a
        if abs(den) < 1e-12:
            frac = mu * t
        else:
            frac = (1 - math.exp(-mu * t * den)) / den
        return math.exp(-mu * t) * (
            1 + self.P0() * a**s / (math.factorial(s) * (1 - rho)) * frac
        )

    def prob_Wq_greater_t(self, t):  # Eq. (9): P(Wq > t)
        s, mu, rho = self.s, self.mu, self.rho
        # prob. of waiting = 1 - sum_{n<s} Pn ; then decays exponentially
        p_wait = 1 - sum(self.Pn(n) for n in range(s))
        return p_wait * math.exp(-s * mu * (1 - rho) * t)


# ---------------------------------------------------------------------------
# 2. ECONOMIC ANALYSIS  (Eqs. 10-13)
# ---------------------------------------------------------------------------
def cost_table(lam, mu, Cs, Cw, s_range):
    """
    Service cost = Cs*s , cost per hour of s BIM staff
    Waiting cost = Cw*L , cost of waiting per hour of L RFIs in the system
    Total cost = TC = Cs*s + Cw*L  (per hour). Returns list of rows and the optimal s.
    """
    rows, best = [], None
    for s in s_range:
        m = MMs(lam, mu, s)
        if m.stable:
            L = m.L()
            SC, WC = Cs * s, Cw * L
            TC = SC + WC
            if best is None or TC < best[1]:
                best = (s, TC)
        else:
            L = SC = WC = TC = None
            SC = Cs * s
        rows.append(dict(s=s, rho=m.rho, L=L, SC=SC, WC=WC, TC=TC))
    return rows, best[0]


# ---------------------------------------------------------------------------
# 3. DISCRETE-EVENT SIMULATION  (M/M/s, FCFS, infinite queue)
# ---------------------------------------------------------------------------
def simulate_mms(lam, mu, s, n_customers=200_000, warmup=5_000, seed=0):
    """Simulates n_customers RFIs. Returns empirical W, Wq, L, Lq, P(W>1), P(Wq>1), Pn."""
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1 / lam, n_customers))
    services = rng.exponential(1 / mu, n_customers)

    free_at = [0.0] * s          # time at which each server becomes free
    heapq.heapify(free_at)
    start = np.empty(n_customers)
    end = np.empty(n_customers)
    for i in range(n_customers):  # FCFS: the next customer takes the first free server
        t_free = heapq.heappop(free_at)
        start[i] = max(arrivals[i], t_free)
        end[i] = start[i] + services[i]
        heapq.heappush(free_at, end[i])

    return summarize(lam, arrivals, start, end, services, warmup)


# ---------------------------------------------------------------------------
# 5. SHORTEST PROCESSING TIME FIRST (non-preemptive) – M/M/s wrappers.
#    The model-independent SPT engine and the fairness measures are in priority.py.
# ---------------------------------------------------------------------------
def simulate_mms_spt(lam, mu, s, n_customers=200_000, warmup=5_000, seed=0, pn=True):
    """M/M/s with SPT. Uses exactly the same random draws as simulate_mms with the
    same seed (common random numbers), so FCFS and SPT see the same RFIs."""
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1 / lam, n_customers))
    services = rng.exponential(1 / mu, n_customers)
    start, end, _ = simulate_spt_core(arrivals, services, [1.0] * s,
                                      lambda idle, i: idle[-1])
    return summarize(lam, arrivals, start, end, services, warmup, pn)


def cost_table_spt(lam, mu, Cs, Cw, s_range, n_customers=100_000, seed=1):
    """Same as cost_table, but with L estimated by simulating the SPT discipline."""
    rows, best = [], None
    for s in s_range:
        if lam >= s * mu:
            rows.append(dict(s=s, L=None, TC=None))
            continue
        L = simulate_mms_spt(lam, mu, s, n_customers, seed=seed, pn=False)["L"]
        TC = Cs * s + Cw * L
        if best is None or TC < best[1]:
            best = (s, TC)
        rows.append(dict(s=s, L=L, TC=TC))
    return rows, best[0]


# ---------------------------------------------------------------------------
# 4. PAPER CASES
# ---------------------------------------------------------------------------
# λ as the paper actually computed it: total RFIs / (input period in days, 22 d/month).
# Project 2 is NOT the rounded 1.81 of Table 6: Table 10 is only reproduced with the
# unrounded 1077 / (27·22) = 1.81313. Project 1 (22.74) and Project 3 (4.40 = 1936/440)
# match Tables 9 and 11 as written.
CASES = {
    "Project 1 (Busan H)": dict(rfis=1228, period="54 days", lam=22.74, mu=3.00, s_actual=6, s_analysis=11,
                                Cs=28_409, range=range(6, 15), s_opt_paper=10),
    "Project 2 (Incheon G)": dict(rfis=1077, period="27 months", lam=1077 / (27 * 22), mu=3.00, s_actual=3, s_analysis=3,
                                  Cs=28_409, range=range(1, 6), s_opt_paper=2),
    "Project 3 (Daejeon H)": dict(rfis=1936, period="20 months", lam=4.40, mu=1.67, s_actual=3, s_analysis=3,
                                  Cs=18_939, range=range(1, 8), s_opt_paper=4),
}
CW = 33_792  # KRW/hour, waiting cost of one participant


# ---------------------------------------------------------------------------
# 6. RESULTS – computation only (tables and figures are made in results.ipynb)
# ---------------------------------------------------------------------------
# Rows of the performance tables (Tables 7/8): (label, key of the measures dict)
PERF_ROWS = [("L", "L"), ("Lq", "Lq"), ("W (days)", "W"), ("Wq (days)", "Wq"),
             ("P(W>1)", "PW1"), ("P(Wq>1)", "PWq1")]


def analytical_measures(m):
    """Analytical measures of a queue model (MMs or HeteroMMs), keyed like the
    dictionaries returned by the simulators."""
    return {"L": m.L(), "Lq": m.Lq(), "W": m.W(), "Wq": m.Wq(),
            "PW1": m.prob_W_greater_t(1), "PWq1": m.prob_Wq_greater_t(1)}


def measures_frame(columns, rows=PERF_ROWS):
    """DataFrame with one row per measure and one column per {name: measures dict}."""
    return pd.DataFrame({col: [d.get(k, np.nan) for _, k in rows]
                         for col, d in columns.items()},
                        index=[label for label, _ in rows])


def cost_frame(rows):
    """Rows of cost_table / cost_table_spt as a DataFrame indexed by s (NaN = unstable)."""
    df = pd.DataFrame(rows).set_index("s")
    df = df.rename(columns={"rho": "ρ", "SC": "Service", "WC": "Waiting", "TC": "Total"})
    return df.astype(float)


def cases_table():
    """Table 6 of the paper (descriptions of BIM staffing in the real projects),
    same rows and rounding as the paper. Indicators as rows, projects as columns."""
    def col(c):
        rho = c["lam"] / (c["s_actual"] * c["mu"])
        return {"Total BIM RFIs": f"{c['rfis']:,}",
                "BIM staff input period": c["period"],
                "Number of BIM staff members (s)": str(c["s_actual"]),
                "Mean arrival rate (λ)": f"{c['lam']:.2f}",
                "Mean service rate (μ)": f"{c['mu']:.2f}",
                "Server utilization rate (ρ = λ/sμ)": f"{rho:.2f}",
                "Server idle rate (1 − ρ)": f"{1 - rho:.2f}" if rho < 1 else "N/A"}
    return pd.DataFrame({name: col(c) for name, c in CASES.items()})


def model_parameters_table():
    """Parameters of the economic analysis that are NOT in Table 6; they are given in
    the text of Section 5 of the paper:
      s analysed : staff used for Tables 7/8 (Project 1 is unstable with its actual
                   s = 6, so the paper analyses s = 11)
      Cs, Cw     : service and waiting cost per hour (Section 5.2)
      s range    : rows of Tables 9-11
      s optimal  : optimum reported by the paper (Figs. 6-8)"""
    return pd.DataFrame({
        name: {"s analysed": c["s_analysis"],
               "ρ analysed": c["lam"] / (c["s_analysis"] * c["mu"]),
               "Cs (KRW/h)": c["Cs"], "Cw (KRW/h)": CW,
               "s range (Tables 9-11)": f"{c['range'].start}-{c['range'].stop - 1}",
               "s optimal (paper)": c["s_opt_paper"]}
        for name, c in CASES.items()}).T.infer_objects()


def compute_homogeneous(seed=42, seed_pn=7):
    """Part A – the paper. Returns a dict of {project: DataFrame}:
      perf   : Tables 7/8, analytical vs simulated measures at the analysed s
      costs  : Tables 9-11, ρ, L, service, waiting and total cost per s
      s_opt  : optimal number of BIM staff
      pn     : Figs. 3-5, Pn analytical vs simulated
    """
    perf, costs, s_opt, pn = {}, {}, {}, {}
    for name, c in CASES.items():
        lam, mu, s = c["lam"], c["mu"], c["s_analysis"]
        m = MMs(lam, mu, s)
        sim = simulate_mms(lam, mu, s, seed=seed)
        perf[name] = measures_frame({"Analytical": analytical_measures(m),
                                     "Simulation": sim})
        rows, s_opt[name] = cost_table(lam, mu, c["Cs"], CW, c["range"])
        costs[name] = cost_frame(rows)
        sim_pn = simulate_mms(lam, mu, s, seed=seed_pn)
        ns = np.arange(30 if "3" in name else 22)
        pn[name] = pd.DataFrame({"Analytical": [m.Pn(n) for n in ns],
                                 "Simulation": [sim_pn["Pn"].get(n, 0) for n in ns]},
                                index=pd.Index(ns, name="n"))
    return dict(perf=perf, costs=costs, s_opt=s_opt, pn=pn)


def compute_spt_homogeneous(hom, seed=42, validation=(2.4, 3.0, 3)):
    """Extension – FCFS vs SPT with the paper's homogeneous model.
    hom: output of compute_homogeneous (its FCFS cost tables are reused). Returns:
      validation : SPT simulator vs the exact M/M/1-SPT result (Series)
      perf       : {project: FCFS vs SPT measures at the analysed s} (same RFIs)
      wait       : {project: mean Wq (days) per RFI-size decile, FCFS and SPT}
      costs      : {project: L and total cost per s: FCFS (analytical), SPT (sim.)
                    and SPT (analytical approximation, with its error vs simulation)}
      s_opt      : {project: optimal s under SPT (simulated)}
      s_opt_approx : {project: optimal s under SPT with the analytical approximation}
    """
    lam1, mu1, seed1 = validation
    sim1 = simulate_mms_spt(lam1, mu1, 1, seed=seed1, pn=False)
    val = pd.Series({"λ": lam1, "μ": mu1, "ρ": lam1 / mu1,
                     "Wq FCFS exact": MMs(lam1, mu1, 1).Wq(),
                     "Wq SPT exact (Phipps)": mm1_spt_Wq(lam1, mu1),
                     "Wq SPT approximation (s=1, must equal Phipps)":
                         mms_spt_approx(lam1, mu1, 1)["Wq"],
                     "Wq SPT simulated": sim1["Wq"]})
    perf, wait, costs, s_opt, s_opt_approx = {}, {}, {}, {}, {}
    for name, c in CASES.items():
        lam, mu, s = c["lam"], c["mu"], c["s_analysis"]
        fc = simulate_mms(lam, mu, s, seed=seed)
        sp = simulate_mms_spt(lam, mu, s, seed=seed)
        df = measures_frame({"FCFS analytical": analytical_measures(MMs(lam, mu, s)),
                             "FCFS simulated": fc, "SPT simulated": sp,
                             "SPT approximation": mms_spt_approx(lam, mu, s)},
                            COMPARE_ROWS)
        df["SPT vs FCFS (%)"] = ((df["SPT simulated"] - df["FCFS simulated"])
                                 / df["FCFS simulated"] * 100
                                 ).where(df["FCFS simulated"] > 1e-9)
        df["approx. vs sim. (%)"] = ((df["SPT approximation"] - df["SPT simulated"])
                                     / df["SPT simulated"] * 100)
        perf[name] = df
        wait[name] = pd.DataFrame({"FCFS": wait_by_size(fc), "SPT": wait_by_size(sp)},
                                  index=pd.Index(range(1, 11), name="RFI size decile"))
        rows_s, s_opt[name] = cost_table_spt(lam, mu, c["Cs"], CW, c["range"])
        f, p = hom["costs"][name], cost_frame(rows_s)
        L_ap = pd.Series({s_: mms_spt_approx(lam, mu, s_)["L"] for s_ in c["range"]})
        tc_ap = c["Cs"] * L_ap.index.to_series() + CW * L_ap
        s_opt_approx[name] = int(tc_ap.idxmin())
        costs[name] = pd.DataFrame({"L FCFS": f["L"], "Total FCFS": f["Total"],
                                    "L SPT": p["L"], "Total SPT": p["Total"],
                                    "L SPT approx.": L_ap, "Total SPT approx.": tc_ap})
        # error on L (robust). The error on Wq is only reported in `perf`, where Wq is
        # measured directly: here it would have to be backed out as L/λ - 1/μ, which
        # is pure sampling noise when the wait is small.
        costs[name]["L approx. vs sim. (%)"] = (L_ap - p["L"]) / p["L"] * 100
    return dict(validation=val, perf=perf, wait=wait, costs=costs, s_opt=s_opt,
                s_opt_approx=s_opt_approx)
