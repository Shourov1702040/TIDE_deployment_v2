"""Random link states: recorded or simulated fades, and plans whose reserve is calibrated on states that were not used for planning."""
import numpy as np
from .planner import tide


def fade(F, rng, sigma, rho=0.0):
    """Log-normal shadowing per link (dB, standard deviation sigma). A share rho of the variance is common to all links of a cluster.
    A loss of X dB acts like a link that is longer by the factor 10^(X/30) (path-loss exponent 3)."""
    x = np.triu(rng.normal(0, sigma, (F.n_nodes, F.n_nodes)), 1); x = x + x.T
    if rho > 0: x = np.sqrt(1 - rho) * x + np.sqrt(rho) * rng.normal(0, sigma, F.node_cluster.max() + 1)[F.node_cluster][:, None]
    return 10 ** (x / 30)


def late(F, assign, route):
    """Demand of the instances whose witness misses the deadline under a link state."""
    t = F.witness_time(assign, route); return float(F.w[t > F.D].sum())


def quantile(values, alpha):
    """Smallest value that covers a new exchangeable one with probability 1-alpha; inf if there are too few values."""
    v = np.sort(values); k = int(np.ceil((len(v) + 1) * (1 - alpha))); return float(v[k - 1]) if k <= len(v) else np.inf


def calibrated_plan(F, tau, delta, alpha, select, calib, margins=(0, 3, 6, 9, 12, 15, 20), alpha_free_delta=None, split=True):
    """select, calib: independent lists of routes (F.routes(...)) recorded under different link states.

    Step 1 uses `select` only: for every fade margin, plan and estimate the reserve; keep the cheapest candidate.
    Step 2 freezes its witnesses and computes the reserve from `calib`, which played no part in the choice. Coverage 1-alpha then
           holds for the chosen witnesses although several margins were compared.
    Step 3 replans rates and hold with this reserve. If that costs more than a plan on the nodes' own copies, the latter is used. It needs no
           link and cannot be late, so this last comparison does not harm the coverage. It keeps the limit `delta`.
    split=False reuses `select` in step 2 (the invalid shortcut, for comparison). alpha_free_delta: limit for the
    own-copy candidate in step 1, which needs no reserve and hence no alpha."""
    F.set_links(scale=1e3); own = tide(F, tau, delta if alpha_free_delta is None else alpha_free_delta); best = (own.cost, np.inf, own)
    for m in margins:
        F.set_links(scale=10 ** (m / 30)); eps = 0.0
        for _ in range(6):
            try: P = tide(F, tau, delta, eps=eps)
            except ValueError: P = None; break
            need = quantile([late(F, P.assign, r) for r in select], alpha)
            if need <= eps + 1e-12: break
            eps = need * 1.02
        else: P = None
        if P is not None and P.cost < best[0]: best = (P.cost, m, P)
    F.set_links()
    if np.isinf(best[1]): return own, np.inf, 0.0
    eps = quantile([late(F, best[2].assign, r) for r in (calib if split else select)], alpha)
    if delta != alpha_free_delta and alpha_free_delta is not None: F.set_links(scale=1e3); own = tide(F, tau, delta); F.set_links()       # the limit must not depend on `calib`
    try: P = tide(F, tau, delta, eps=eps, assign=best[2].assign)
    except ValueError: return own, np.inf, 0.0
    return (P, best[1], eps) if P.cost < own.cost else (own, np.inf, 0.0)
