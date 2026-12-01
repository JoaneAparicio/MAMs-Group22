"""
Queue disciplines (priority rules) and shared simulation measures.

Model-independent building blocks used by both paper_homogeneous.py (M/M/s) and
paper_heterogeneous.py (servers with different rates):

  - simulate_spt_core : event-driven multi-server queue with non-preemptive SPT
                        (shortest processing time first), any set of server rates
  - mm1_spt_Wq        : exact mean wait of M/M/1-SPT (Phipps, 1956), used to
                        validate the simulator
  - mms_spt_approx    : analytical APPROXIMATION of M/M/s-SPT (Cobham's priority
                        formula with one class per RFI size); exact only for s = 1
  - summarize         : performance measures of a simulated run (L, W, Wq, P(W>1),
                        95th percentile, waiting time of the 10% longest RFIs, Pn)
  - wait_by_size      : mean waiting time per RFI-size decile (fairness of SPT)
  - COMPARE_ROWS      : rows of the FCFS vs SPT comparison tables

A new priority rule (e.g. by RFI type) only needs a new *_core simulator here; the
model-specific wrappers in the two paper modules call it.

Units: time in DAYS.
"""
import heapq
import math

import numpy as np
from scipy.integrate import quad


# ---------------------------------------------------------------------------
# SHARED SIMULATION MEASURES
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
# SHORTEST PROCESSING TIME FIRST (non-preemptive)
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


def mm1_spt_Wq(lam, mu):
    """Exact mean waiting time of M/M/1 with non-preemptive SPT (Phipps, 1956):
    Wq(x) = W0 / (1 - σ(x))²,  W0 = λE[S²]/2,  σ(x) = λ∫_0^x t dF(t)."""
    W0 = lam / mu**2
    a = lam / mu

    def wq_of_size(x):
        sigma = a * (1 - math.exp(-mu * x) * (1 + mu * x))
        return W0 / (1 - sigma) ** 2 * mu * math.exp(-mu * x)

    return quad(wq_of_size, 0, math.inf)[0]


def erlang_c(s, a):
    """Probability that an arrival has to wait in M/M/s (Erlang C), a = λ/μ < s."""
    tail = a**s / math.factorial(s) / (1 - a / s)
    return tail / (sum(a**n / math.factorial(n) for n in range(s)) + tail)


def mms_spt_Wq_approx(lam, mu, s):
    """Analytical APPROXIMATION of the mean waiting time of M/M/s with non-preemptive
    SPT. No exact formula exists for s > 1.

    Cobham's formula for non-preemptive priority classes in M/M/s, extended to a
    continuum of classes (one class per RFI size x, shorter = higher priority):
        Wq(x) = W0 / (1 - σ(x))²
        W0    = C(s, a) / (sμ)        Erlang C · mean time until the next departure
        σ(x)  = load per server of the RFIs of size ≤ x
              = λ/(sμ) · (1 - e^{-μx}(1 + μx))
        Wq    = ∫ Wq(x) μ e^{-μx} dx
    It is exact for s = 1 (it reduces to mm1_spt_Wq). For s > 1 it assumes that the
    time until a server frees up behaves as under FCFS (memoryless, rate sμ); under
    SPT which RFIs are in service depends on their size, so this no longer holds and
    the formula underestimates Wq (about 5-20% for the paper's cases)."""
    a = lam / mu
    rho = a / s
    W0 = erlang_c(s, a) / (s * mu)

    def wq_of_size(x):
        sigma = rho * (1 - math.exp(-mu * x) * (1 + mu * x))
        return W0 / (1 - sigma) ** 2 * mu * math.exp(-mu * x)

    return quad(wq_of_size, 0, math.inf)[0]


def mms_spt_approx(lam, mu, s):
    """L, Lq, W, Wq of M/M/s-SPT from mms_spt_Wq_approx (NaN if unstable)."""
    if lam >= s * mu:
        return {k: float("nan") for k in ("L", "Lq", "W", "Wq")}
    Wq = mms_spt_Wq_approx(lam, mu, s)
    W = Wq + 1 / mu
    return {"L": lam * W, "Lq": lam * Wq, "W": W, "Wq": Wq}

# ---------------------------------------------------------------------------
# FCFS vs SPT COMPARISON: TABLE ROWS AND FAIRNESS
# ---------------------------------------------------------------------------
# Rows of the FCFS vs SPT comparison tables: (label, key of the simulation dict)
COMPARE_ROWS = [("L", "L"), ("Lq", "Lq"), ("W (days)", "W"), ("Wq (days)", "Wq"),
                ("P(W>1)", "PW1"), ("P(Wq>1)", "PWq1"), ("W 95th pct", "W95"),
                ("Wq long10%", "Wq_long"), ("P(Wq>1) l10", "PWq1_long")]


def wait_by_size(sim, n_bins=10):
    """Mean waiting time per decile of RFI size."""
    edges = np.quantile(sim["work"], np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(edges, sim["work"], side="right") - 1, 0, n_bins - 1)
    return np.array([sim["Wq_all"][b == k].mean() for k in range(n_bins)])
