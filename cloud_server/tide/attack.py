"""Harmful patterns: heuristic attacks, and certified worst cases by integer programming (Appendix C of the paper)."""
import time
import numpy as np
import scipy.sparse as sp


def _rate(F, plan):
    """Verification rate per replica (independent form) or probability of being hit by one draw (draw form)."""
    if plan.q is None:
        return plan.y.copy()
    r = np.zeros(len(F.rep_cost)); q = plan.q[F.req_app]
    for c in range(plan.assign.shape[1]):
        ok = plan.assign[:, c] >= 0; r += np.bincount(plan.assign[ok, c], q[ok], len(r))
    return r


def attack(F, plan, tau, w=None, free=None):
    """Corrupt every copy that is never checked, then add apps by increasing verification rate per demand (destroying all
    copies of the layer that costs least) until the impact reaches tau."""
    w = F.w if w is None else w; rate = _rate(F, plan)
    if free is not None: rate[free] = 0
    z0 = rate <= 1e-15; left = tau - F.impact(z0, w)
    if left <= 0:
        return z0
    ok = F.O >= 0; cost = (rate[np.where(ok, F.O, 0)] * ok).sum(1)[F.req_need]
    o = np.lexsort((cost, F.req_app)); first = o[np.r_[True, np.diff(F.req_app[o]) > 0]]     # cheapest layer of each app
    need = F.req_need[first]; c = cost[first]; out = None

    def build(apps):
        z = z0.copy(); r = F.O[need[apps]]; z[r[r >= 0]] = True
        return z
    for tie in (w, -w):
        order = np.lexsort((-tie, c / np.maximum(w, 1e-15))); order = order[w[order] > 0]; lo, hi = 1, len(order)
        while lo < hi:
            m = (lo + hi) // 2
            if F.impact(build(order[:m]), w) >= tau: hi = m
            else: lo = m + 1
        z = build(order[:lo])
        if F.impact(z, w) >= tau - 1e-12 and (out is None or plan.miss(F, z) > plan.miss(F, out)): out = z
    return out


def random_damage(F, rng, tau):
    """Damage random replicas until the impact reaches tau."""
    o = rng.permutation(len(F.rep_cost)); lo, hi = 1, len(o)
    def z(m):
        x = np.zeros(len(o), bool); x[o[:m]] = True; return x
    while lo < hi:
        m = (lo + hi) // 2
        if F.impact(z(m)) >= tau: hi = m
        else: lo = m + 1
    return z(lo)


def certify(F, plan, tau, time_limit=60.0, gap=0.0, clusters=None):
    """Certified worst case of a plan (Appendix C). The demand constraint is moved into the objective with a multiplier
    lam, which splits the programme into one integer programme per cluster:

        min { hit(C) : impact(C) >= tau }  >=  lam tau + sum over clusters of min { hit_c(C) - lam min(impact_c(C), tau) }.

    hit is the per-draw hit probability (draw form) or the total rate (independent form). Every lam >= 0 gives a valid limit;
    solver bounds are used, never incumbents, so the result holds even if the time limit is reached. `attained` counts the
    programmes whose optimum is reached by a pattern that is evaluated with the original condition t > D."""
    lam = 1 / F.w[plan.q > 0].sum() if plan.q is not None else None
    if lam is None: lam = plan.info["lam"]                  # rate per unit of demand of the sampled apps
    total, info = lam * tau, []
    for q in np.unique(F.node_cluster) if clusters is None else clusters:
        r = _cluster_programme(F, plan, tau, lam, q, time_limit, gap); total += r["bound"]; info.append(r)
    det = 1 - (1 - min(max(total, 0), 1)) ** plan.k if plan.q is not None else 1 - np.exp(-max(total, 0))
    return dict(certified=float(det), seconds=sum(r["seconds"] for r in info), longest=max(r["seconds"] for r in info),
                solved=sum(r["optimal"] for r in info), attained=sum(r["same"] for r in info), programmes=len(info), gap=max(r["gap"] for r in info),
                binaries=max(r["binaries"] for r in info), constraints=max(r["constraints"] for r in info))


def _programme(F, plan, needs, apps, reps):
    """Constraint rows shared by both programmes. Variables: z (replicas), p (needs x options), a (apps), b (apps, draw form)."""
    draw = plan.q is not None; nr, nn, na = len(reps), len(needs), len(apps)
    rp = np.full(len(F.rep_cost), -1); rp[reps] = np.arange(nr); ap = np.full(len(F.w), -1); ap[apps] = np.arange(na)
    np_ = np.full(len(F.O), -1); np_[needs] = np.arange(nn)
    O, T = F.O[needs], F.T[needs]; ok = O >= 0; D = F.D if np.isfinite(F.D) else 1.0; Dp = D * (1 - 1e-6) if D > 0 else 1.0      # D-: slightly below the deadline, so that no failing retrieval is excluded
    I, K = np.nonzero(ok); m = len(I); pid = np.full(O.shape, -1); pid[I, K] = np.arange(m)
    e = np.flatnonzero(ap[F.req_app] >= 0); ra, rn = ap[F.req_app[e]], np_[F.req_need[e]]
    rows, cols, val, r = [], [], [], 0

    def add(n, *terms):
        nonlocal r
        for c, v in terms:
            rows.append(np.arange(r, r + n)); cols.append(c); val.append(np.full(n, float(v)))
        r += n
    add(m, (nr + np.arange(m), 1), (rp[O[I, K]], -1))                                          # (C.1) p_io <= z_v
    j = K > 0; add(int(j.sum()), (nr + np.flatnonzero(j), 1), (nr + pid[I[j], K[j] - 1], -1))     # (C.2) p_io <= p_i,o-1
    nxt = np.full(O.shape, np.inf); nxt[:, :-1] = T[:, 1:]
    step = np.where(ok, np.minimum(np.where(np.isfinite(nxt), nxt - np.where(ok, T, 0), Dp), Dp), 0) / Dp
    for o in range(O.shape[1]):                                                                 # (C.3) a_j <= sum of delays / D
        u = pid[rn, o] >= 0; rows.append(r + ra[u]); cols.append(nr + pid[rn[u], o]); val.append(-step[rn[u], o])
    rows.append(r + np.arange(na)); cols.append(nr + m + np.arange(na)); val.append(np.ones(na)); r += na
    if draw:
        for c in range(plan.assign.shape[1]):                                                   # (C.4) z_v <= b_j
            v = plan.assign[e, c]; u = (v >= 0) & (plan.q[F.req_app[e]] > 0)
            add(int(u.sum()), (rp[v[u]], 1), (nr + m + na + ra[u], -1))
    nv = nr + m + na * (1 + draw); A = sp.csr_matrix((np.concatenate(val), (np.concatenate(rows), np.concatenate(cols))), (r, nv))
    integ = np.zeros(nv); integ[:nr] = 1; integ[nr + m:nr + m + na] = 1
    hit = np.zeros(nv)
    if draw: hit[nr + m + na:] = plan.q[apps]
    else: hit[:nr] = plan.y[reps]
    dem = np.zeros(nv); dem[nr + m:nr + m + na] = F.w[apps]
    return A, integ, hit, dem, nr


def _cluster_programme(F, plan, tau, lam, q, time_limit, gap):
    from scipy.optimize import milp, LinearConstraint, Bounds
    needs = np.flatnonzero(F.node_cluster[F.need_node] == q); apps = np.flatnonzero(F.app_cluster == q); reps = np.flatnonzero(F.node_cluster[F.rep_node] == q)
    A, integ, hit, dem, nr = _programme(F, plan, needs, apps, reps); t = time.perf_counter(); W = dem.sum(); sc = 1 / W / lam
    A = sp.vstack([sp.hstack([A, sp.csr_matrix((A.shape[0], 1))]), sp.csr_matrix(np.r_[-dem / W, 1.0])]).tocsr()          # counted impact s W <= impact
    s = milp(np.r_[hit * sc, -1.0], constraints=LinearConstraint(A, -np.inf, 0), bounds=Bounds(0, np.r_[np.ones(len(hit)), min(tau / W, 1.0)]), integrality=np.r_[integ, 0],
             options={"time_limit": time_limit, "mip_rel_gap": gap})
    t = time.perf_counter() - t; low = s.mip_dual_bound if s.mip_dual_bound is not None else -1.0
    same = False
    if s.x is not None:                                                         # value of the pattern under the original failure condition t > D
        z = np.zeros(len(F.rep_cost), bool); z[reps] = s.x[:nr] > 0.5; h = plan.q[plan.caught(F, z)].sum() if plan.q is not None else plan.y[z].sum()
        same = abs((h - lam * min(F.impact(z), tau)) * sc - low) < 1e-6
    return dict(same=same, bound=min(float(low) / sc, 0.0), seconds=t, optimal=s.status == 0, gap=0.0 if s.status == 0 and abs(s.fun - low) < 1e-6 else float(s.mip_gap) if s.mip_gap is not None else np.inf,
                binaries=int(integ.sum()), constraints=A.shape[0])


def worst_pattern(F, plan, tau, time_limit=60.0, gap=0.0):
    """The undecomposed programme: min hit(C) subject to impact(C) >= tau. Gives the pattern itself."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    A, integ, hit, dem, nr = _programme(F, plan, np.arange(len(F.O)), np.arange(len(F.w)), np.arange(len(F.rep_cost)))
    t = time.perf_counter()
    s = milp(hit, constraints=[LinearConstraint(A, -np.inf, 0), LinearConstraint(sp.csr_matrix(dem), tau, np.inf)], bounds=Bounds(0, 1),
             integrality=integ, options={"time_limit": time_limit, "mip_rel_gap": gap})
    t = time.perf_counter() - t; low = max(s.mip_dual_bound or 0.0, 0.0)
    det = (lambda x: 1 - (1 - min(x, 1)) ** plan.k) if plan.q is not None else (lambda x: 1 - np.exp(-x))
    z = s.x[:nr] > 0.5 if s.x is not None else None
    if z is not None and F.impact(z) < tau - 1e-9: z = None                                     # numerical safety
    return dict(attained=z is not None and abs((plan.q[plan.caught(F, z)].sum() if plan.q is not None else plan.y[z].sum()) - low) < 1e-6 * max(low, 1), pattern=z, certified=float(det(low)), low=float(low), best=float(s.fun) if s.x is not None else np.inf, seconds=t,
                gap=float(s.mip_gap) if s.mip_gap is not None else np.inf, optimal=s.status == 0, binaries=int(integ.sum()), constraints=A.shape[0] + 1)


def sample_round(F, plan, rng):
    """One round: boolean mask of the replicas that are checked."""
    if plan.q is None:
        return rng.random(len(plan.y)) < -np.expm1(-plan.y)
    z = np.zeros(len(plan.q), bool); z[rng.choice(len(plan.q), plan.k, p=plan.q / plan.q.sum())] = True
    a = plan.assign[z[F.req_app]]; out = np.zeros(len(F.rep_cost), bool); out[a[a >= 0]] = True
    return out
