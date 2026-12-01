"""
Simulation of the paper: "Optimal BIM staffing in construction projects using a queueing model"
(Ham, Moon, Kim, Kim - Automation in Construction 113, 2020)

PART A - HOMOGENEOUS SERVERS (as in the paper)
  1. Analytical M/M/s model  (Eqs. 1-9 of the paper)
  2. Economic analysis       (Eqs. 10-13): TC = Cs*s + Cw*L
  3. Discrete-event simulation (Monte Carlo) to validate the analytical model
  4. Reproduction of Tables 7-11 and plots of Figs. 3-8

EXTENSION - QUEUE DISCIPLINE: SHORTEST PROCESSING TIME FIRST (SPT)
  5. Non-preemptive SPT: when a BIM staff member becomes free, they take the queued
     RFI with the shortest service time (assumed known on arrival) instead of the
     oldest one. No closed form exists for M/M/s-SPT, so it is evaluated by
     simulation; the simulator is validated against the exact M/M/1-SPT result.
  6. Comparison FCFS vs SPT: performance, fairness (long RFIs) and optimal staffing.

The heterogeneous-server extension is in paper_heterogeneous.py (it imports this module).

Units: time in DAYS, costs in KRW per HOUR (as in the paper, 8-h workday).
Dependencies: numpy, scipy, matplotlib
"""
import heapq
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib
from scipy.integrate import quad

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
def _time_avg_Pn(arrivals, end, warmup):
    """Time-weighted empirical distribution of the number of customers in the system."""
    sl = slice(warmup, None)
    n = len(arrivals) - warmup
    t0, t1 = arrivals[warmup], arrivals[-1]
    events = np.concatenate([np.c_[arrivals[sl], np.ones(n)],
                             np.c_[end[sl], -np.ones(n)]])
    events = events[np.argsort(events[:, 0], kind="stable")]
    events = events[events[:, 0] <= t1]
    n_curr, t_prev = 0, t0
    time_in_n = {}
    for t, d in events:
        time_in_n[n_curr] = time_in_n.get(n_curr, 0.0) + (t - t_prev)
        n_curr += int(d)
        t_prev = t
    total = sum(time_in_n.values())
    return {k: v / total for k, v in sorted(time_in_n.items())}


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


def summarize(lam, arrivals, start, end, work, warmup, pn=True):
    """Empirical performance measures of a simulated run (after the warm-up).
    `work` is the size of each RFI; it is used to look at the 10% longest RFIs."""
    sl = slice(warmup, None)
    Wq = start[sl] - arrivals[sl]
    W = end[sl] - arrivals[sl]
    wk = work[sl]
    long = wk >= np.quantile(wk, 0.9)  # the 10% longest RFIs
    return dict(
        W=W.mean(), Wq=Wq.mean(),
        L=lam * W.mean(), Lq=lam * Wq.mean(),
        PW1=(W > 1).mean(), PWq1=(Wq > 1).mean(),
        W95=np.quantile(W, 0.95),                       # 95th percentile of W
        Wq_long=Wq[long].mean(), PWq1_long=(Wq[long] > 1).mean(),
        Pn=_time_avg_Pn(arrivals, end, warmup) if pn else None,
        work=wk, Wq_all=Wq,
    )


# ---------------------------------------------------------------------------
# 5. SHORTEST PROCESSING TIME FIRST (non-preemptive)
# ---------------------------------------------------------------------------
def simulate_spt_core(arrivals, work, srv_mu, choose_idle):
    """Event-driven simulation of a multi-server queue with non-preemptive SPT.
    RFI i has size work[i]; on a server of rate srv_mu[j] it takes work[i]/srv_mu[j].
    choose_idle(idle, i) returns the idle server an arriving RFI i is assigned to.
    When a server frees up it takes the queued RFI with the smallest work."""
    n = len(arrivals)
    arr, wk = arrivals.tolist(), work.tolist()
    start, end, server = [0.0] * n, [0.0] * n, [0] * n
    idle = list(range(len(srv_mu)))   # idle servers
    busy = []                         # heap (end time, server)
    queue = []                        # heap (work, RFI index): shortest first
    i = 0
    while i < n or queue:
        t_arr = arr[i] if i < n else math.inf
        if busy and busy[0][0] <= t_arr:          # departure (before a tied arrival)
            t, j = heapq.heappop(busy)
            if queue:
                _, k = heapq.heappop(queue)
                start[k], server[k] = t, j
                end[k] = t + wk[k] / srv_mu[j]
                heapq.heappush(busy, (end[k], j))
            else:
                idle.append(j)
        else:                                     # arrival
            if idle:
                j = choose_idle(idle, i)
                idle.remove(j)
                start[i], server[i] = t_arr, j
                end[i] = t_arr + wk[i] / srv_mu[j]
                heapq.heappush(busy, (end[i], j))
            else:
                heapq.heappush(queue, (wk[i], i))
            i += 1
    return np.array(start), np.array(end), np.array(server)


def simulate_mms_spt(lam, mu, s, n_customers=200_000, warmup=5_000, seed=0, pn=True):
    """M/M/s with SPT. Uses exactly the same random draws as simulate_mms with the
    same seed (common random numbers), so FCFS and SPT see the same RFIs."""
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1 / lam, n_customers))
    services = rng.exponential(1 / mu, n_customers)
    start, end, _ = simulate_spt_core(arrivals, services, [1.0] * s,
                                      lambda idle, i: idle[-1])
    return summarize(lam, arrivals, start, end, services, warmup, pn)


def mm1_spt_Wq(lam, mu):
    """Exact mean waiting time of M/M/1 with non-preemptive SPT (Phipps, 1956):
    Wq(x) = W0 / (1 - σ(x))²,  W0 = λE[S²]/2,  σ(x) = λ∫_0^x t dF(t)."""
    W0 = lam / mu**2
    a = lam / mu

    def wq_of_size(x):
        sigma = a * (1 - math.exp(-mu * x) * (1 + mu * x))
        return W0 / (1 - sigma) ** 2 * mu * math.exp(-mu * x)

    return quad(wq_of_size, 0, math.inf)[0]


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
    "Project 1 (Busan H)": dict(lam=22.74, mu=3.00, s_actual=6, s_analysis=11,
                                Cs=28_409, range=range(6, 15), s_opt_paper=10),
    "Project 2 (Incheon G)": dict(lam=1077 / (27 * 22), mu=3.00, s_actual=3, s_analysis=3,
                                  Cs=28_409, range=range(1, 6), s_opt_paper=2),
    "Project 3 (Daejeon H)": dict(lam=4.40, mu=1.67, s_actual=3, s_analysis=3,
                                  Cs=18_939, range=range(1, 8), s_opt_paper=4),
}
CW = 33_792  # KRW/hour, waiting cost of one participant


def fmt(x, nd=2):
    return "N/A" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:,.{nd}f}"


def run_homogeneous():
    print("=" * 78)
    print("PART A - HOMOGENEOUS SERVERS (paper)")
    print("=" * 78)
    print("TABLE 7 / 8 – Performance measures (analytical vs. simulation)")
    print("=" * 78)
    for name, c in CASES.items():
        m = MMs(c["lam"], c["mu"], c["s_analysis"])
        sim = simulate_mms(c["lam"], c["mu"], c["s_analysis"], seed=42)
        print(f"\n{name}: λ={c['lam']:.2f}, μ={c['mu']}, s={c['s_analysis']}  "
              f"(actual s = {c['s_actual']}, actual ρ = "
              f"{c['lam']/(c['s_actual']*c['mu']):.2f})")
        print(f"  ρ = {m.rho:.2f}")
        print(f"  {'':10s}{'Analytical':>12s}{'Simulation':>12s}")
        for k, an, si in [("L", m.L(), sim["L"]), ("Lq", m.Lq(), sim["Lq"]),
                          ("W (days)", m.W(), sim["W"]), ("Wq (days)", m.Wq(), sim["Wq"]),
                          ("P(W>1)", m.prob_W_greater_t(1), sim["PW1"]),
                          ("P(Wq>1)", m.prob_Wq_greater_t(1), sim["PWq1"])]:
            print(f"  {k:10s}{fmt(an, 5):>12s}{fmt(si, 5):>12s}")
        print(f"  Mean time in system ≈ {m.W()*HOURS_PER_DAY:.1f} h (8-h workday)")

    print("\n" + "=" * 78)
    print("TABLES 9-11 – Economic analysis: TC = Cs·s + Cw·L  (KRW/hour)")
    print("=" * 78)
    results = {}
    for name, c in CASES.items():
        rows, s_opt = cost_table(c["lam"], c["mu"], c["Cs"], CW, c["range"])
        results[name] = (rows, s_opt)
        print(f"\n{name}")
        print(f"  {'s':>3s}{'ρ':>8s}{'L':>9s}{'Service':>12s}{'Waiting':>12s}{'Total':>12s}")
        for r in rows:
            mark = "  <-- optimal" if r["s"] == s_opt else ""
            print(f"  {r['s']:>3d}{r['rho']:>8.2f}{fmt(r['L']):>9s}"
                  f"{fmt(r['SC'], 0):>12s}{fmt(r['WC'], 0):>12s}{fmt(r['TC'], 0):>12s}{mark}")
        ok = "✔ matches the paper" if s_opt == c["s_opt_paper"] else "✘ differs"
        print(f"  optimal s = {s_opt}  (paper: {c['s_opt_paper']})  {ok}")

    # --- Fig. 3-5: Pn distribution
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, c) in zip(axs, CASES.items()):
        m = MMs(c["lam"], c["mu"], c["s_analysis"])
        sim = simulate_mms(c["lam"], c["mu"], c["s_analysis"], seed=7)
        n_max = 30 if "3" in name else 22
        ns = np.arange(n_max)
        ax.bar(ns - 0.2, [m.Pn(n) for n in ns], 0.4, label="Analytical")
        ax.bar(ns + 0.2, [sim["Pn"].get(n, 0) for n in ns], 0.4, label="Simulation")
        ax.set_title(name)
        ax.set_xlabel("No. of RFIs in the system (n)")
        ax.set_ylabel("Pn")
        ax.legend()
    plt.tight_layout()
    plt.savefig(HOMO / "fig_Pn.png", dpi=130)
    plt.close()

    # --- Fig. 6-8: cost curves
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, (rows, s_opt)) in zip(axs, results.items()):
        v = [r for r in rows if r["TC"] is not None]
        ss = [r["s"] for r in v]
        ax.plot(ss, [r["SC"] for r in v], "o-", label="Service cost")
        ax.plot(ss, [r["WC"] for r in v], "s-", label="Waiting cost")
        ax.plot(ss, [r["TC"] for r in v], "^-", lw=2, label="Total cost")
        ax.axvline(s_opt, ls="--", c="gray")
        ax.set_title(f"{name}\noptimal s = {s_opt}")
        ax.set_xlabel("No. of BIM staff (s)")
        ax.set_ylabel("KRW / hour")
        ax.legend()
    plt.tight_layout()
    plt.savefig(HOMO / "fig_costs.png", dpi=130)
    plt.close()
    print(f"\nPlots saved to {HOMO}: fig_Pn.png, fig_costs.png")
    return results


# Rows of the FCFS vs SPT comparison tables: (label, key of the simulation dict)
COMPARE_ROWS = [("L", "L"), ("Lq", "Lq"), ("W (days)", "W"), ("Wq (days)", "Wq"),
                ("P(W>1)", "PW1"), ("P(Wq>1)", "PWq1"), ("W 95th pct", "W95"),
                ("Wq long10%", "Wq_long"), ("P(Wq>1) l10", "PWq1_long")]


def wait_by_size(sim, n_bins=10):
    """Mean waiting time per decile of RFI size."""
    edges = np.quantile(sim["work"], np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(edges, sim["work"], side="right") - 1, 0, n_bins - 1)
    return np.array([sim["Wq_all"][b == k].mean() for k in range(n_bins)])


def run_spt_homogeneous(results=None):
    if results is None:
        results = {name: cost_table(c["lam"], c["mu"], c["Cs"], CW, c["range"])
                   for name, c in CASES.items()}
    print("\n" + "=" * 78)
    print("EXTENSION – QUEUE DISCIPLINE: FCFS vs SHORTEST PROCESSING TIME FIRST (SPT)")
    print("=" * 78)
    print("SPT (non-preemptive): a free BIM staff member takes the queued RFI with the")
    print("shortest service time. Service times are assumed known when the RFI arrives.")

    # --- validation of the SPT simulator against the exact M/M/1-SPT formula
    lam1, mu1 = 2.4, 3.0
    sim1 = simulate_mms_spt(lam1, mu1, 1, seed=3, pn=False)
    print(f"\nValidation – M/M/1 with λ={lam1}, μ={mu1} (ρ={lam1 / mu1:.2f}):")
    print(f"  Wq FCFS exact = {MMs(lam1, mu1, 1).Wq():.4f}   "
          f"Wq SPT exact (Phipps) = {mm1_spt_Wq(lam1, mu1):.4f}   "
          f"Wq SPT simulated = {sim1['Wq']:.4f}")

    # --- performance at the paper's staffing level
    print("\n" + "=" * 78)
    print("Performance at the paper's s (same simulated RFIs for FCFS and SPT)")
    print("  'long10%' = the 10% RFIs with the longest service time")
    print("=" * 78)
    sims = {}
    for name, c in CASES.items():
        m = MMs(c["lam"], c["mu"], c["s_analysis"])
        fc = simulate_mms(c["lam"], c["mu"], c["s_analysis"], seed=42)
        sp = simulate_mms_spt(c["lam"], c["mu"], c["s_analysis"], seed=42)
        sims[name] = (fc, sp)
        print(f"\n{name}: λ={c['lam']:.2f}, μ={c['mu']}, s={c['s_analysis']}, ρ={m.rho:.2f}")
        print(f"  {'':12s}{'FCFS':>11s}{'FCFS':>11s}{'SPT':>11s}{'SPT vs':>9s}")
        print(f"  {'':12s}{'analyt.':>11s}{'simul.':>11s}{'simul.':>11s}{'FCFS':>9s}")
        analyt = {"L": m.L(), "Lq": m.Lq(), "W": m.W(), "Wq": m.Wq(),
                  "PW1": m.prob_W_greater_t(1), "PWq1": m.prob_Wq_greater_t(1)}
        for label, k in COMPARE_ROWS:
            ch = (sp[k] - fc[k]) / fc[k] * 100 if fc[k] > 1e-9 else float("nan")
            ch = "" if math.isnan(ch) else f"{ch:+.0f}%"
            print(f"  {label:12s}{fmt(analyt.get(k), 5):>11s}{fmt(fc[k], 5):>11s}"
                  f"{fmt(sp[k], 5):>11s}{ch:>9s}")

    # --- economic analysis with SPT
    print("\n" + "=" * 78)
    print("Economic analysis – TC = Cs·s + Cw·L  (KRW/hour), FCFS (analytical) vs SPT (sim.)")
    print("=" * 78)
    spt_results = {}
    for name, c in CASES.items():
        rows_f, s_f = results[name]
        rows_s, s_s = cost_table_spt(c["lam"], c["mu"], c["Cs"], CW, c["range"])
        spt_results[name] = (rows_s, s_s)
        print(f"\n{name}")
        print(f"  {'s':>3s}{'L FCFS':>10s}{'TC FCFS':>12s}{'L SPT':>10s}{'TC SPT':>12s}")
        for rf, rs in zip(rows_f, rows_s):
            mark = ("  <-- optimal FCFS" if rf["s"] == s_f else "") + \
                   ("  <-- optimal SPT" if rs["s"] == s_s else "")
            print(f"  {rf['s']:>3d}{fmt(rf['L']):>10s}{fmt(rf['TC'], 0):>12s}"
                  f"{fmt(rs['L']):>10s}{fmt(rs['TC'], 0):>12s}{mark}")
        tc_f = next(r["TC"] for r in rows_f if r["s"] == s_f)
        tc_s = next(r["TC"] for r in rows_s if r["s"] == s_s)
        print(f"  optimal s: FCFS = {s_f} (TC = {fmt(tc_f, 0)})   SPT = {s_s} "
              f"(TC = {fmt(tc_s, 0)}, {(tc_s - tc_f) / tc_f * 100:+.1f}%)")

    # --- Fig: total cost FCFS vs SPT
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, c) in zip(axs, CASES.items()):
        rows_f, s_f = results[name]
        rows_s, s_s = spt_results[name]
        vf = [r for r in rows_f if r["TC"] is not None]
        vs = [r for r in rows_s if r["TC"] is not None]
        ax.plot([r["s"] for r in vf], [r["TC"] for r in vf], "o-", label="FCFS (analytical)")
        ax.plot([r["s"] for r in vs], [r["TC"] for r in vs], "s--", label="SPT (simulation)")
        ax.axvline(s_f, ls=":", c="C0")
        ax.axvline(s_s, ls=":", c="C1")
        ax.set_title(f"{name}\noptimal s: FCFS = {s_f}, SPT = {s_s}")
        ax.set_xlabel("No. of BIM staff (s)")
        ax.set_ylabel("Total cost (KRW / hour)")
        ax.legend()
    plt.tight_layout()
    plt.savefig(HOMO / "fig_spt_costs.png", dpi=130)
    plt.close()

    # --- Fig: who pays for SPT? mean waiting time per RFI-size decile
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    deciles = np.arange(1, 11)
    for ax, (name, c) in zip(axs, CASES.items()):
        fc, sp = sims[name]
        ax.plot(deciles, wait_by_size(fc) * HOURS_PER_DAY, "o-", label="FCFS")
        ax.plot(deciles, wait_by_size(sp) * HOURS_PER_DAY, "s-", label="SPT")
        ax.set_title(f"{name}, s = {c['s_analysis']}")
        ax.set_xlabel("RFI size decile (1 = shortest, 10 = longest)")
        ax.set_ylabel("Mean waiting time in queue (hours)")
        ax.set_xticks(deciles)
        ax.legend()
    plt.tight_layout()
    plt.savefig(HOMO / "fig_spt_wait_by_size.png", dpi=130)
    plt.close()
    print(f"\nPlots saved to {HOMO}: fig_spt_costs.png, fig_spt_wait_by_size.png")
    return spt_results


def main():
    results = run_homogeneous()
    run_spt_homogeneous(results)


if __name__ == "__main__":
    main()
