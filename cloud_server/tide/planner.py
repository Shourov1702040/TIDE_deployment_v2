"""TIDE and the baselines. Every plan states which replicas are checked with which probability.

tau impact threshold; delta miss probability; L = ln(1/delta); u unreachable demand; eps reserve (drift, links);
h demand on hold; T = tau - u - eps; f protection level; beta miss probability of a single check.

A plan checks one *witness* per app: f+1 copies of every layer whose slowest transfers together meet the image
deadline. If damage makes the app fail, its witness contains a damaged copy (Theorem 2).
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Plan:
    name: str
    p: np.ndarray                 # verification probability per replica
    cost: float                   # expected device seconds per round
    assign: np.ndarray            # requirements x (f+1): the witness of each app, -1 = none
    y: np.ndarray = None          # rate per replica (independent form)
    q: np.ndarray = None          # probability of each app per draw (draw form)
    k: int = 0
    info: dict = field(default_factory=dict)

    def caught(self, F, corrupted):
        """Apps whose witness contains a damaged copy."""
        a = self.assign; hit = ((a >= 0) & corrupted[np.where(a >= 0, a, 0)]).any(1)
        return np.bincount(F.req_app, hit, len(F.w)) > 0

    def miss(self, F, corrupted):
        if self.q is None:
            return float(np.exp(-self.y[corrupted].sum()))
        return float((1 - min(self.q[self.caught(F, corrupted)].sum(), 1.0)) ** self.k)


def witness(F, g, level, old=None, iters=34):
    """For every app, a witness with small total value g. Per layer the choice is a time limit t_o and the k = level+1
    cheapest options within it; the limits of all layers must sum to at most D (a multiple-choice knapsack). Solved by a
    Lagrange multiplier per app plus a repair step. Never returns a witness that is worse than `old`."""
    na = len(F.w); ap, nd = F.req_app, F.req_need; O, Tm = F.O[nd], F.T[nd]; W = O.shape[1]; E = np.arange(len(ap))
    G = np.where(O >= 0, g[np.where(O >= 0, O, 0)], np.inf); k = level[ap] + 1; kmax = int(k.max())
    C = np.full(G.shape, np.inf); rank = np.zeros((len(ap), W, kmax), int)
    for o in range(W):                                        # cost of the k cheapest options among 0..o
        s = np.argsort(G[:, :o + 1], axis=1, kind="stable"); v = np.take_along_axis(G[:, :o + 1], s, 1); c = np.cumsum(v, 1)
        ok = (o + 1 >= k) & np.isfinite(Tm[:, o]); C[ok, o] = c[E[ok], k[ok] - 1]
        m = min(o + 1, kmax); rank[:, o, :m] = s[:, :m]
    Tm = np.where(np.isfinite(C), Tm, 0.0); D = F.D
    if np.isinf(D):
        best = C.argmin(1)
    else:
        tot = lambda pick: np.bincount(ap, Tm[E, pick], na)
        best = (C + 1e-13 * Tm).argmin(1)
        need = tot(best) > D
        if need.any():
            sub = need[ap]; e = np.flatnonzero(sub); Cs, Ts = C[e], Tm[e]; aps = ap[e]; r = np.arange(len(e))
            low = np.where(np.isfinite(Cs), Ts, np.inf).argmin(1)     # fastest valid choice always fits
            scale = np.maximum(np.where(np.isfinite(Cs), Cs, 0).max(1), 1e-300)
            lo = np.full(na, -30.0); hi = np.full(na, np.log(max(scale.max(), 1e-290) / 1e-6) + 5)
            pick = low.copy()
            for _ in range(iters):
                mid = (lo + hi) / 2; p = (Cs + np.exp(mid)[aps][:, None] * Ts).argmin(1)
                fits = np.bincount(aps, Ts[r, p], na) <= D
                pick = np.where(fits[aps], p, pick); hi = np.where(fits, mid, hi); lo = np.where(fits, lo, mid)
            for _ in range(4):                                         # use the remaining slack
                slack = D - np.bincount(aps, Ts[r, pick], na)
                room = Ts <= (Ts[r, pick] + slack[aps] * (1 - 1e-12))[:, None]
                q = np.where(room, Cs, np.inf).argmin(1); gain = Cs[r, pick] - Cs[r, q]
                top = np.full(na, 0.0); np.maximum.at(top, aps, gain)
                win = (gain > 0) & (gain >= top[aps]); first = np.unique(aps[win], return_index=True)[1]
                if len(first) == 0: break
                x = np.flatnonzero(win)[first]; pick[x] = q[x]
            best[e] = pick
    a = np.take_along_axis(O, rank[E, best], 1); a = np.where(np.arange(kmax)[None] < k[:, None], a, -1)
    if old is not None:
        val = lambda z: np.bincount(ap, np.where(z >= 0, g[np.where(z >= 0, z, 0)], 0).sum(1), na)
        worse = val(a) > val(old); a = np.where(worse[ap][:, None], old, a)
    return a


def _load(F, assign, x):
    """Rate per replica. A replica holds one layer, so an app reaches it through one requirement only."""
    y = np.zeros(len(F.rep_cost)); r = x[F.req_app]
    for c in range(assign.shape[1]):
        ok = assign[:, c] >= 0; y += np.bincount(assign[ok, c], r[ok], len(y))
    return y


def _on(F, offline):
    return np.ones(len(F.w), bool) if offline is None else ~offline[F.app_cluster]


def _draws(F, assign, keep, T, h, L):
    mass = F.w[keep].sum(); rho = (T - h) / mass
    k = 1 if rho >= 1 else int(np.ceil(L / -np.log1p(-rho) - 1e-12)); q = np.where(keep, F.w, 0) / mass
    p = 1 - (1 - np.minimum(_load(F, assign, q), 1)) ** k
    return p, q, k, float(F.rep_cost @ p)


def effective_delta(delta, beta):
    if beta >= delta:
        raise ValueError("a single check misses more often than delta allows")
    return (delta - beta) / (1 - beta)


def own_copies(F):
    return F.need_local[F.req_need][:, None]


def application_sampling(F, tau, delta, replicas="cheapest", f=0, offline=None, aware=True, eps=0.0, beta=0.0):
    """Draw (node, image) pairs in proportion to demand and check their layers once.

    replicas="local":    the node's own copies (AS).
    replicas="cheapest": the witness with the smallest device time (AS-R). It shares witnesses, outage handling, reserves
                         and protection levels with TIDE, and is the strongest baseline."""
    L = np.log(1 / effective_delta(delta, beta)); on = _on(F, offline); u = F.w[~on].sum()
    T = tau - eps - u if aware else tau * F.w[on].sum()      # unaware: the usual ln(1/delta)/ln(1/(1-tau)) draws
    if T <= 0:
        raise ValueError("no certificate: unreachable demand and reserve reach the threshold")
    a = own_copies(F) if replicas == "local" else witness(F, F.rep_cost, F.level(f))
    p, q, k, cost = _draws(F, a, on, T, 0.0, L)
    return Plan("AS" if replicas == "local" else "AS-R", p, cost, a, None, q, k, {"u": float(u)})


def threshold(g, w, T, L, allowed):
    """Theorem 3: hold the apps with the largest marginal cost, sample the rest at rate L w/(T-h)."""
    o = np.flatnonzero(allowed); o = o[np.argsort(-g[o], kind="stable")]
    cw = np.r_[0.0, np.cumsum(w[o])]; cg = np.r_[0.0, np.cumsum(g[o] * w[o])]
    K = max(int(np.searchsorted(cw, T * (1 - 1e-9), side="left")), 1)
    return o, cw, int(np.argmin((cg[-1] - cg[:K]) / (T - cw[:K]))), K


def tide(F, tau, delta, eps=0.0, offline=None, f=0, beta=0.0, hold=True, reassign=True, max_iter=60, scan=40, tol=1e-9, assign=None):
    """Algorithm 1. hold=False and reassign=False switch off one mechanism each (ablation).
    assign: use these witnesses and optimise only rates and hold (needed after calibration, see links.py)."""
    if assign is not None: reassign = False
    L = np.log(1 / effective_delta(delta, beta)); w, c = F.w, F.rep_cost
    on = _on(F, offline); u = w[~on].sum(); T = tau - eps - u
    if T <= 0:
        raise ValueError("no certificate: unreachable demand and reserve reach the threshold")
    lv = F.level(f); cheapest = witness(F, c, lv) if assign is None else assign; order0 = np.flatnonzero(on); zero = np.zeros(len(order0) + 1)
    p, q, k, v = _draws(F, cheapest, on, T, 0.0, L)
    best = (v, "draws", cheapest, p, q, k, 0.0, 0)                    # incumbent: AS-R (Proposition 5)

    def consider(a, order, cw, b):
        nonlocal best
        keep = on.copy(); keep[order[:b]] = False
        y = np.minimum(_load(F, a, np.where(keep, L * w / (T - cw[b]), 0.0)), L); v = float(c @ -np.expm1(-y))
        if v < best[0] * (1 - 1e-12): best = (v, "independent", a, y, None, 0, cw[b], b)
        p, q, k, vd = _draws(F, a, keep, T, cw[b], L)
        if vd < best[0] * (1 - 1e-12): best = (vd, "draws", a, p, q, k, cw[b], b)
        return v, y

    # second start: few copies per layer. Value of a copy = its cost shared by the nodes that can use it.
    starts = [cheapest]
    if reassign:
        users = np.bincount(F.O[F.O >= 0], minlength=len(c)); starts.append(witness(F, c / np.maximum(users, 1), lv))
    iters, traces, stop = 0, [], []
    for a in starts:
        v, y = consider(a, order0, zero, 0); seq = [v]; order, cw, b, K = order0, zero, 0, 1
        for _ in range(max_iter):
            m = c * np.exp(-y) * (y < L)                              # supergradient of the concave cost
            if reassign: a = witness(F, m + 1e-12 * c, lv, a)         # saturated copies: prefer the cheaper device
            g = np.bincount(F.req_app, np.where(a >= 0, m[np.where(a >= 0, a, 0)], 0).sum(1), len(w))
            if hold: order, cw, b, K = threshold(g, w, T, L, on)
            v, y = consider(a, order, cw, b); iters += 1; seq.append(v)
            if seq[-1] >= seq[-2] * (1 - tol): break
        traces.append(seq); stop.append(seq[-1] >= seq[-2] * (1 - tol))
        if hold:
            for bb in np.unique(np.linspace(0, K - 1, min(K, scan)).astype(int)): consider(a, order, cw, int(bb))
    v, mode, a, y, q, k, h, b = best
    return Plan("TIDE", y if mode == "draws" else -np.expm1(-y), v, a, None if mode == "draws" else y, q, k,
                {"mode": mode, "hold": float(h), "held": int(b), "u": float(u), "iters": iters, "traces": traces, "converged": all(stop), "lam": float(L / (T - h))})


def layerwise(F, tau, delta):
    """The formulation of an earlier draft: every layer may use the full deadline on its own. Not safe; for comparison."""
    D = F.D; F.D = np.inf
    try: a = witness(F, F.rep_cost, F.level(0))
    finally: F.D = D
    p, q, k, cost = _draws(F, a, np.ones(len(F.w), bool), tau, 0.0, np.log(1 / delta))
    return Plan("Layer-wise", p, cost, a, None, q, k)


def rate_policy(F, kind, scale):
    """Independent sampling of replicas at rates that ignore the guarantee."""
    r = np.ones(len(F.rep_cost)) if kind == "Uniform" else np.bincount(F.need_local, np.asarray(F.N.sum(1)).ravel(), len(F.rep_cost))
    y = r * scale
    return Plan(kind, -np.expm1(-y), float(F.rep_cost @ -np.expm1(-y)), None, y)
