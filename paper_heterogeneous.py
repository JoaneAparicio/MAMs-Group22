"""
Extension of the paper "Optimal BIM staffing in construction projects using a queueing model"
(Ham, Moon, Kim, Kim - Automation in Construction 113, 2020)

PART B - HETEROGENEOUS SERVERS
  5. Exact analytical model for M/M/s with K staff types (different μ_k, Cs_k),
     solved as a continuous-time Markov chain (CTMC) with a geometric queue tail
  6. Discrete-event simulation with heterogeneous servers
  7. Economic analysis: TC = Σ_k Cs_k·s_k + Cw·L, optimised over the staff mix
  8. Sensitivity sweep over the Junior profile (speed, cost): when does hiring
     Juniors pay off?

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

from paper_homogeneous import CASES, CW, OUT, MMs, _time_avg_Pn, cost_table, fmt

HET = OUT / "Heterogeneous"
HET.mkdir(parents=True, exist_ok=True)

# ===========================================================================
# PART B - HETEROGENEOUS SERVERS 
# ===========================================================================

# Staff types, defined RELATIVE to each project's (μ, Cs) from the paper.
#   speed: service-rate multiplier  (μ_k = speed · μ)
#   cost : hourly-cost multiplier   (Cs_k = cost · Cs)
# Senior and Junior speeds are symmetric around 1 (1.5 + 0.5 = 2), so one Senior plus
# one Junior has the same capacity as two homogeneous staff.

STAFF_TYPES = {
    "Senior": dict(speed=1.5, cost=1.3),
    "Junior": dict(speed=0.5, cost=0.7),
}
# "Medior": works exactly like the paper's homogeneous staff. Only used to build
# teams with the same headcount AND capacity as the homogeneous one when s is odd.
MEDIOR = dict(speed=1.0, cost=1.0)
POLICIES = ("fastest", "random")  # how an arriving RFI picks among idle servers

# Sensitivity sweep of the Junior profile (Senior kept fixed at STAFF_TYPES["Senior"])
SWEEP_JUNIOR_SPEED = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
SWEEP_JUNIOR_COST = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
SWEEP_PAD = 6  # staff of each type explored beyond the paper's range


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
def simulate_hetero(lam, mus, counts, policy="fastest",
                    n_customers=200_000, warmup=5_000, seed=0):
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1 / lam, n_customers))
    work = rng.exponential(1.0, n_customers)      # service = work / μ_server
    pick = rng.random(n_customers)                # for random routing
    srv_mu = [m for m, n in zip(mus, counts) for _ in range(n)]
    srv_type = [k for k, n in enumerate(counts) for _ in range(n)]
    s = len(srv_mu)
    order = sorted(range(s), key=lambda j: -srv_mu[j])  # fastest first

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
    Wq = start[sl] - arrivals[sl]
    W = end[sl] - arrivals[sl]
    span = arrivals[-1] - arrivals[warmup]
    busy = (end - start)[sl]
    util = [busy[served_type[sl] == k].sum() / (n * span) if n else float("nan")
            for k, n in enumerate(counts)]
    return dict(
        W=W.mean(), Wq=Wq.mean(),
        L=lam * W.mean(), Lq=lam * Wq.mean(),
        PW1=(W > 1).mean(), PWq1=(Wq > 1).mean(),
        Pn=_time_avg_Pn(arrivals, end, warmup), util=util,
    )


# ---------------------------------------------------------------------------
# 7. ECONOMIC ANALYSIS, HETEROGENEOUS STAFF MIX
# ---------------------------------------------------------------------------
def staff_params(c):
    """(names, μ_k, Cs_k) of the staff types for a paper case."""
    names = list(STAFF_TYPES)
    mus = [c["mu"] * STAFF_TYPES[t]["speed"] for t in names]
    costs = [c["Cs"] * STAFF_TYPES[t]["cost"] for t in names]
    return names, mus, costs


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


def equal_capacity_mix(c):
    """Senior/Medior/Junior team with the same headcount AND total capacity as the
    homogeneous team of s_analysis staff: (s//2) Seniors + (s//2) Juniors, plus one
    Medior when s is odd. Only the spread of speeds differs from the homogeneous case."""
    s = c["s_analysis"]
    pairs, medior = divmod(s, 2)
    team = [("Senior", STAFF_TYPES["Senior"]["speed"], pairs),
            ("Medior", MEDIOR["speed"], medior),
            ("Junior", STAFF_TYPES["Junior"]["speed"], pairs)]
    team = [t for t in team if t[2] > 0]
    names = [t[0] for t in team]
    mus = [c["mu"] * t[1] for t in team]
    counts = tuple(t[2] for t in team)
    capacity = sum(n * m for n, m in zip(counts, mus))
    assert abs(capacity - s * c["mu"]) < 1e-9, "Senior/Junior speeds must sum to 2"
    return names, mus, counts


# ---------------------------------------------------------------------------
# 8. SENSITIVITY SWEEP OVER THE JUNIOR PROFILE
# ---------------------------------------------------------------------------
def junior_sweep(c, vJs=SWEEP_JUNIOR_SPEED, cJs=SWEEP_JUNIOR_COST, pad=SWEEP_PAD,
                 policy="fastest"):
    """Optimal (n_Senior, n_Junior) for every Junior profile (speed vJ·μ, cost cJ·Cs),
    with the Senior fixed. Returns the Junior share of the optimal team, the optimal
    mixes and whether any optimum hit the edge of the explored grid."""
    n_max = max(c["range"]) + pad
    muS = c["mu"] * STAFF_TYPES["Senior"]["speed"]
    CsS = c["Cs"] * STAFF_TYPES["Senior"]["cost"]
    n1 = np.arange(n_max + 1)[:, None]
    n2 = np.arange(n_max + 1)[None, :]
    share = np.full((len(vJs), len(cJs)), np.nan)
    best, at_edge = {}, False
    for i, vJ in enumerate(vJs):
        # L does not depend on the costs: solve the queue grid once per Junior speed
        _, L, _ = hetero_cost_grid(c["lam"], [muS, c["mu"] * vJ], [0.0, 0.0], CW,
                                   n_max, policy)
        for j, cJ in enumerate(cJs):
            TC = CsS * n1 + c["Cs"] * cJ * n2 + CW * L
            b1, b2 = (int(x) for x in np.unravel_index(np.nanargmin(TC), TC.shape))
            best[vJ, cJ] = (b1, b2, float(TC[b1, b2]))
            share[i, j] = b2 / (b1 + b2)
            at_edge |= n_max in (b1, b2)
    return share, best, at_edge


def run_heterogeneous(homog_results=None):
    if homog_results is None:  # optimal homogeneous solution, for comparison
        homog_results = {name: cost_table(c["lam"], c["mu"], c["Cs"], CW, c["range"])
                         for name, c in CASES.items()}
    print("=" * 78)
    print("PART B - HETEROGENEOUS SERVERS (extension)")
    print("=" * 78)
    print("Staff types (relative to each project's μ and Cs):")
    for t, p in STAFF_TYPES.items():
        print(f"  {t:7s} μ_k = {p['speed']:.2f}·μ   Cs_k = {p['cost']:.2f}·Cs")

    # --- sanity check: one single type must reproduce the homogeneous model
    print("\nValidation: HeteroMMs with a single type vs. homogeneous M/M/s")
    for name, c in CASES.items():
        h = HeteroMMs(c["lam"], [c["mu"]], [c["s_analysis"]])
        m = MMs(c["lam"], c["mu"], c["s_analysis"])
        err = max(abs(h.L() - m.L()), abs(h.W() - m.W()),
                  abs(h.prob_W_greater_t(1) - m.prob_W_greater_t(1)),
                  abs(h.prob_Wq_greater_t(1) - m.prob_Wq_greater_t(1)))
        print(f"  {name:24s} max |difference| = {err:.2e}")

    # --- performance measures for a mixed team with the same headcount AND capacity
    print("\n" + "=" * 78)
    print("Performance measures – mixed team with the same headcount AND capacity as noTables 7/8")
    print("=" * 78)
    mixes = {}
    for name, c in CASES.items():
        names, mus, mix = equal_capacity_mix(c)
        s = c["s_analysis"]
        mixes[name] = (names, mus, mix)
        hom = MMs(c["lam"], c["mu"], s)
        het = {p: HeteroMMs(c["lam"], mus, mix, p) for p in POLICIES}
        sim = simulate_hetero(c["lam"], mus, mix, "fastest", seed=42)
        team = " + ".join(f"{n} {t} (μ={m:.2f})" for t, m, n in zip(names, mus, mix))
        print(f"\n{name}: λ={c['lam']}, s={s} → {team}")
        print(f"  capacity: homogeneous = {s * c['mu']:.2f}, heterogeneous = "
              f"{het['fastest'].M:.2f} RFIs/day")
        print(f"  ρ homogeneous = {hom.rho:.3f}   ρ heterogeneous = {het['fastest'].rho:.3f}")
        print(f"  {'':10s}{'Homog.':>11s}{'Het-fast':>11s}{'Het-fast':>11s}{'Het-rand':>11s}")
        print(f"  {'':10s}{'analyt.':>11s}{'analyt.':>11s}{'simul.':>11s}{'analyt.':>11s}")
        hf, hr = het["fastest"], het["random"]
        for k, f in [("L", lambda x: x.L()), ("Lq", lambda x: x.Lq()),
                     ("W (days)", lambda x: x.W()), ("Wq (days)", lambda x: x.Wq()),
                     ("P(W>1)", lambda x: x.prob_W_greater_t(1)),
                     ("P(Wq>1)", lambda x: x.prob_Wq_greater_t(1))]:
            simkey = {"L": "L", "Lq": "Lq", "W (days)": "W", "Wq (days)": "Wq",
                      "P(W>1)": "PW1", "P(Wq>1)": "PWq1"}[k]
            print(f"  {k:10s}{fmt(f(hom), 5):>11s}{fmt(f(hf), 5):>11s}"
                  f"{fmt(sim[simkey], 5):>11s}{fmt(f(hr), 5):>11s}")
        for j, t in enumerate(names):
            print(f"  Utilization {t:7s}  analyt.(fast) = {fmt(hf.utilization()[j], 3)}"
                  f"   simul.(fast) = {fmt(sim['util'][j], 3)}"
                  f"   analyt.(rand) = {fmt(hr.utilization()[j], 3)}")

    # --- economic analysis: optimal staff mix
    print("\n" + "=" * 78)
    print("Economic analysis – TC = Σ Cs_k·s_k + Cw·L  (KRW/hour), routing = fastest")
    print("Baseline staff profiles (STAFF_TYPES); see the sensitivity sweep below.")
    print("=" * 78)
    grids = {}
    for name, c in CASES.items():
        names, mus, costs = staff_params(c)
        n_max = max(c["range"])
        TC, L, (b1, b2) = hetero_cost_grid(c["lam"], mus, costs, CW, n_max)
        grids[name] = (TC, (b1, b2), names)
        print(f"\n{name}   (Cs: {names[0]} = {costs[0]:,.0f}, {names[1]} = {costs[1]:,.0f})")
        print(f"  {'s total':>7s}{'best mix':>12s}{'L':>9s}{'Total':>12s}")
        for s_tot in c["range"]:
            cand = [(TC[n1, s_tot - n1], n1) for n1 in range(s_tot + 1)
                    if s_tot - n1 <= n_max and not np.isnan(TC[n1, s_tot - n1])]
            if not cand:
                print(f"  {s_tot:>7d}{'unstable':>12s}")
                continue
            tc, n1 = min(cand)
            mark = "  <-- optimal" if (n1, s_tot - n1) == (b1, b2) else ""
            print(f"  {s_tot:>7d}{f'{n1}S + {s_tot - n1}J':>12s}"
                  f"{fmt(L[n1, s_tot - n1]):>9s}{fmt(tc, 0):>12s}{mark}")
        if b1 + b2 not in c["range"]:
            print(f"  (optimum outside the paper's range) {b1}S + {b2}J  "
                  f"TC = {fmt(TC[b1, b2], 0)}")
        rows, s_opt = homog_results[name]
        tc_hom = next(r["TC"] for r in rows if r["s"] == s_opt)
        diff = (TC[b1, b2] - tc_hom) / tc_hom * 100
        print(f"  optimal mix = {b1} {names[0]} + {b2} {names[1]}  "
              f"TC = {fmt(TC[b1, b2], 0)}   vs. homogeneous s = {s_opt}: "
              f"TC = {fmt(tc_hom, 0)}  ({diff:+.1f}%)")
        if b2 == 0:
            print(f"  note: the optimum uses no {names[1]}s, i.e. it is a homogeneous team "
                  f"of faster staff (μ = {mus[0]:.2f})")

    # --- sensitivity sweep: when do Juniors pay off?
    sen = STAFF_TYPES["Senior"]
    print("\n" + "=" * 78)
    print("Sensitivity sweep – optimal team for each Junior profile (routing = fastest)")
    print(f"Senior fixed: μ = {sen['speed']}·μ, Cs = {sen['cost']}·Cs.  "
          f"Junior: μ = vJ·μ (rows), Cs = cJ·Cs (columns)")
    print("=" * 78)
    sweeps = {}
    for name, c in CASES.items():
        share, best, at_edge = junior_sweep(c)
        sweeps[name] = (share, best)
        print(f"\n{name}")
        print("  " + "vJ \\ cJ".rjust(8) + "".join(f"{cJ:>9.1f}" for cJ in SWEEP_JUNIOR_COST))
        for vJ in SWEEP_JUNIOR_SPEED:
            cells = "".join(f"{f'{best[vJ, cJ][0]}S+{best[vJ, cJ][1]}J':>9s}"
                            for cJ in SWEEP_JUNIOR_COST)
            print(f"  {vJ:>8.1f}{cells}")
        if at_edge:
            print(f"  warning: some optima lie on the edge of the explored grid "
                  f"(increase SWEEP_PAD)")

    # --- Fig: Pn, homogeneous vs heterogeneous (same headcount and capacity)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, c) in zip(axs, CASES.items()):
        names, mus, mix = mixes[name]
        hom = MMs(c["lam"], c["mu"], c["s_analysis"])
        het = HeteroMMs(c["lam"], mus, mix, "fastest")
        sim = simulate_hetero(c["lam"], mus, mix, "fastest", seed=7)
        n_max = 30 if "3" in name else 22
        ns = np.arange(n_max)
        team = "+".join(f"{n}{t[0]}" for t, n in zip(names, mix))
        ax.bar(ns, [het.Pn(n) for n in ns], 0.7, color="C0",
               label=f"Heterogeneous {team} – analytical")
        ax.plot(ns, [sim["Pn"].get(n, 0) for n in ns], "o", ms=5, color="C1",
                label="Heterogeneous – simulation")
        ax.step(ns, [hom.Pn(n) for n in ns], where="mid", color="0.35", lw=1.5,
                label=f"Homogeneous s={c['s_analysis']} – analytical")
        ax.set_title(name)
        ax.set_xlabel("No. of RFIs in the system (n)")
        ax.set_ylabel("Pn")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(HET / "fig_hetero_Pn.png", dpi=130)
    plt.close()

    # --- Fig: total-cost heatmap over the staff mix
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (name, (TC, (b1, b2), names)) in zip(axs, grids.items()):
        tc_min = np.nanmin(TC)
        cmap = plt.get_cmap("Blues").copy()
        cmap.set_bad("0.92")  # unstable mixes (ρ ≥ 1)
        im = ax.imshow(np.ma.masked_invalid(TC), origin="lower", cmap=cmap,
                       vmin=tc_min, vmax=2 * tc_min)
        ax.plot(b2, b1, marker="*", ms=16, color="white", mec="black")
        ax.set_title(f"{name}\noptimal mix = {b1} {names[0]} + {b2} {names[1]}")
        ax.set_xlabel(f"No. of {names[1]} staff")
        ax.set_ylabel(f"No. of {names[0]} staff")
        cb = fig.colorbar(im, ax=ax, fraction=0.046)
        cb.set_label("Total cost (KRW/hour, capped at 2× min)")
    plt.tight_layout()
    plt.savefig(HET / "fig_hetero_costs.png", dpi=130)
    plt.close()

    # --- Fig: Junior share of the optimal team over the Junior profile
    vJs, cJs = np.array(SWEEP_JUNIOR_SPEED), np.array(SWEEP_JUNIOR_COST)
    dv, dc = vJs[1] - vJs[0], cJs[1] - cJs[0]
    extent = [cJs[0] - dc / 2, cJs[-1] + dc / 2, vJs[0] - dv / 2, vJs[-1] + dv / 2]
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    for ax, (name, (share, best)) in zip(axs, sweeps.items()):
        im = ax.imshow(share, origin="lower", cmap="Greens", vmin=0, vmax=1,
                       extent=extent, aspect="auto")
        for vJ in vJs:
            for cJ in cJs:
                b1, b2, _ = best[vJ, cJ]
                ax.text(cJ, vJ, f"{b1}S\n{b2}J", ha="center", va="center", fontsize=7,
                        color="white" if b2 / (b1 + b2) > 0.6 else "black")
        # Junior as cost-efficient per unit of capacity as the Senior
        cc = np.linspace(extent[0], extent[1], 50)
        ax.plot(cc, cc * sen["speed"] / sen["cost"], "--", c="0.3", lw=1,
                label="equal cost per unit capacity")
        jun = STAFF_TYPES["Junior"]
        ax.plot(jun["cost"], jun["speed"], marker="s", ms=22, mfc="none", mec="red",
                mew=2, ls="none", label="baseline Junior")
        ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
        ax.set_title(name)
        ax.set_xlabel("Junior cost  cJ (× Cs)")
        ax.set_ylabel("Junior speed  vJ (× μ)")
        cb = fig.colorbar(im, ax=ax, fraction=0.046)
        cb.set_label("Share of Juniors in the optimal team")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=2,
               markerscale=0.5, fontsize=9, frameon=False)
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    plt.savefig(HET / "fig_hetero_sweep.png", dpi=130)
    plt.close()
    print(f"\nPlots saved to {HET}: fig_hetero_Pn.png, fig_hetero_costs.png, "
          f"fig_hetero_sweep.png")


def main():
    run_heterogeneous()


if __name__ == "__main__":
    main()
