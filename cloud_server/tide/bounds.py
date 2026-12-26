"""Lower bounds on the cost of every policy that meets the guarantee (Theorem 1)."""
import numpy as np
import scipy.sparse as sp


def atoms(F, mode):
    """Disjoint sets of replicas. Corrupting an atom removes every copy of a layer that some nodes can obtain within the
    deadline, so all their images with this layer fail.
    mode "packing": option sets of selected needs that do not overlap.
    mode "component": all replicas of a layer that are linked by option sets."""
    n_rep = len(F.rep_cost); R, ok = F.O, F.O >= 0
    label = np.full(n_rep, -1)
    if mode == "component":
        rows = np.repeat(np.arange(len(R)), ok.sum(1)); G = sp.csr_matrix((np.ones(len(rows)), (rows, R[ok])), (len(R), n_rep))
        label = sp.csgraph.connected_components(G.T @ G, directed=False)[1]
    else:
        c = np.where(ok, F.rep_cost[np.where(ok, R, 0)], np.inf).min(1)
        k = 0
        for i in np.lexsort((ok.sum(1), -c)):
            r = R[i][ok[i]]
            if (label[r] < 0).all():
                label[r] = k; k += 1
        free = label < 0                                  # leftovers join no atom
        label[free] = -1
    na = label.max() + 1
    cost = np.full(na, np.inf); np.minimum.at(cost, label[label >= 0], F.rep_cost[label >= 0])
    inside = np.where(ok, label[np.where(ok, R, 0)], -2)
    first = inside[:, 0]
    whole = (first >= 0) & ((inside == first[:, None]) | ~ok).all(1)
    M = sp.csr_matrix((np.ones(whole.sum()), (first[whole], np.flatnonzero(whole))), (na, len(R)))
    B = (M @ F.N).tocsr(); B.data[:] = 1                  # atoms x apps
    return cost, B


def lower_bound(F, tau, delta, rng, samples=2000, final=20000, conf=1e-3, w=None):
    """max over theta of theta ln(1/(delta + eta (1-delta))) + (1-delta) * cost of critical atoms, where every
    non-critical atom is attacked independently with probability 1-exp(-cost/theta) and eta is the chance
    that the attack stays below tau. eta is estimated by simulation; the final value uses fresh samples
    and an upper confidence limit, so the bound holds with probability 1-conf over the simulation."""
    from scipy.stats import beta as Beta
    w = F.w if w is None else w; best = (0.0,)
    for mode in ("packing", "component"):
        c, B = atoms(F, mode); d = np.asarray(B @ w).ravel(); crit = d >= tau
        use = ~crit & (d > 0)
        base = (1 - delta) * c[crit].sum()
        cu, Bu = c[use], B[use]
        if len(cu) == 0:
            if base > best[0]:
                best = (base, mode, 0.0, 0.0, base)
            continue
        BT = Bu.T.tocsr()

        def eta(theta, n, r):
            a = -np.expm1(-cu / theta); low = 0
            for s in range(0, n, 500):
                m = min(500, n - s)
                Z = sp.csr_matrix((r.random((len(cu), m)) < a[:, None]).astype(np.float32))
                T = (BT @ Z).tocsr(); T.data[:] = 1
                low += int((w @ T < tau).sum())
            return low
        hi = cu.sum() / 1e-3; lo = cu.min()
        # impact falls as theta grows: scan a geometric grid around the useful range
        lo_t, hi_t = lo, hi
        for _ in range(30):
            t = np.sqrt(lo_t * hi_t)
            if eta(t, 200, rng) > 100: hi_t = t
            else: lo_t = t
        grid = hi_t * np.linspace(.35, 1.1, 16)
        val = [t * np.log(1 / (delta + (1 - delta) * min(eta(t, samples, rng) / samples, 1))) for t in grid]
        t = grid[int(np.argmax(val))]
        k = eta(t, final, rng); up = Beta.ppf(1 - conf, k + 1, final - k) if k < final else 1.0
        v = base + t * np.log(1 / (delta + (1 - delta) * up))
        if v > best[0]:
            best = (float(v), mode, float(t), float(up), float(base))
    return best
