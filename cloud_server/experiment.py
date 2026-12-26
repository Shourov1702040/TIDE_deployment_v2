"""The experiment. Every measurement is written to a CSV file at once, so nothing is lost if a run stops early.

  1  prepare   place real images on the edge servers and send the layers
  2  measure   hashing time of every layer on every edge server; speed of the links between edge servers: the median of the
               first recordings ("link states")
  3  loads     delete or alter copies, let an edge server load an image, compare the time with the prediction
               (steady bandwidth, varying bandwidth, all edge servers at the same time). The other link states are recorded
               in between, in random order, so that they cover a longer time: Wi-Fi changes over minutes and hours
     plan      AS checks own copies. AS-R and TIDE choose a margin for slow links on one part of the recordings and calibrate
               the reserve on the other part (Section 5.3 of the paper). "TIDE, no margin" trusts the median speed; it is
               only compared with the recordings and not used in rounds
  4  rounds    verification rounds: intact and with worst-case damage, with and without connection losses. The damage is the worst
               one for links that are slower than usual (slower than in 90% of the recordings)
  5  after     load every image while the worst-case damage is present; measure the links again
"""
import csv, hashlib, hmac, json, os, platform, shutil, sys, threading, time
import numpy as np, scipy
import layers, report
from edges import EdgeError
from tide.attack import attack, sample_round, worst_pattern
from tide.planner import application_sampling, tide

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = "2.1"
POLICIES = (("AS", lambda F, t, d, **k: application_sampling(F, t, d, "local", **k)), ("AS-R", application_sampling), ("TIDE", tide))


FACTORS = (1, 1.25, 1.5, 2, 2.5, 3, 4)                    # margins: links are planned this many times slower than measured


def quantile(values, alpha):
    """Smallest value that covers a new exchangeable one with probability 1-alpha; inf if there are too few values."""
    v = sorted(values); k = int(np.ceil((len(v) + 1) * (1 - alpha))); return float(v[k - 1]) if k <= len(v) else float("inf")


def parallel(tasks):
    """Run functions in threads; returns their results. The main thread stays able to react to Ctrl+C."""
    out, errors = [None] * len(tasks), []

    def work(i, f):
        try: out[i] = f()
        except Exception as e: errors.append(e)
    T = [threading.Thread(target=work, args=x, daemon=True) for x in enumerate(tasks)]
    for t in T: t.start()
    for t in T:
        while t.is_alive(): t.join(0.2)
    if errors: raise errors[0]
    return out


class Table:
    """CSV file that is written row by row."""

    def __init__(self, path): self.path, self.file = path, None

    def add(self, **row):
        if self.file is None: self.file = open(self.path, "w", newline="", encoding="utf-8"); self.w = csv.DictWriter(self.file, list(row)); self.w.writeheader()
        self.w.writerow({k: json.dumps(v, default=float) if isinstance(v, (list, dict, tuple)) else f"{v:.6g}" if isinstance(v, (float, np.floating)) else v for k, v in row.items()}); self.file.flush()

    def close(self):
        if self.file: self.file.close()


class Experiment:
    def __init__(self, edges, config, folder, say, quick):
        self.E, self.c, self.folder, self.say, self.quick = edges, config, folder, say, quick
        for e in edges: e.say = say
        self.table = {k: Table(os.path.join(folder, k + ".csv")) for k in ("hashing", "links", "states", "loads", "rounds")}; self.slow = None; self.queue = []; self.recorded = dict(select=[], calibrate=[]); self.seed = int.from_bytes(os.urandom(8), "big"); self.rng = np.random.default_rng(self.seed); self.number = 0; self.plans = {}
        code = {}
        for d, _, files in os.walk(HERE):
            if any(x in d for x in ("results", "cache", "venv")): continue
            for f in files:
                if f.endswith(".py"): p = os.path.join(d, f); code[os.path.relpath(p, HERE).replace("\\", "/")] = hashlib.sha256(open(p, "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:16]
        self.info = dict(release=RELEASE, started=time.strftime("%Y-%m-%d %H:%M:%S %z"), status="running", quick=quick, config={k: v for k, v in config.items() if k != "secret"}, random_seed=self.seed, code=code,
                         cloud=dict(system=platform.platform(), processor=platform.processor(), cores=os.cpu_count(), python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
                         edges=[dict(node=i, name=e.name, ip=e.ip, id=e.id, **e.info) for i, e in enumerate(edges)]); self.save()

    def save(self):
        with open(os.path.join(self.folder, "run_info.json"), "w", encoding="utf-8") as fh: json.dump(self.info, fh, indent=1, default=float)

    def every(self, kind, timeout=120, **fields): return parallel([lambda e=e: e.do(kind, timeout, **fields) for e in self.E])

    # ---- 1 prepare -------------------------------------------------------------------------------------------
    def prepare(self):
        say, E = self.say, self.E; F, cat = layers.choose(self.c, len(E)); self.F = F; self.ref, kind = layers.prepare(F, cat, self.c, say); F.rep_mb = np.asarray(F.rep_mb); self.layer = [self.ref[int(l)][0] for l in F.rep_layer]
        need = np.bincount(F.rep_node, F.rep_mb, len(E)); self.info.update(content=kind, replicas=len(F.rep_mb), instances=len(F.w), stored_mb=need.tolist())
        self.every("restore")                                                                    # in case an earlier run was interrupted
        wanted = [{self.layer[v]: self.ref[int(F.rep_layer[v])][2] for v in np.flatnonzero(F.rep_node == s)} for s in range(len(E))]
        todo = parallel([lambda s=s: E[s].do("missing", 1800, layers=wanted[s])["missing"] for s in range(len(E))]); size = {n: os.path.getsize(p) for n, p, _ in self.ref.values()}; path = {n: p for n, p, _ in self.ref.values()}
        for s, e in enumerate(E):
            free = e.do("describe")["info"]["free_mb"]; send = sum(size[n] for n in todo[s]) / 1e6; say(f"{e.name}: {need[s]:.0f} MB in {len(wanted[s])} layers, {send:.0f} MB still to send")
            if free < send + 1000: raise RuntimeError(f"{e.name} has only {free / 1000:.1f} GB of free space, but {send / 1000 + 1:.1f} GB are needed. Lower images_per_run or max_image_mb in config.json")

        def deliver(s):
            t = time.time(); done = 0
            for n in todo[s]:
                E[s].do("store", 120 + size[n] / 2e5, path=path[n], size=size[n], name=n, sha256=wanted[s][n]); done += size[n]
                if time.time() - t > 20: t = time.time(); say(f"  {E[s].name}: {done / 1e6:.0f} MB received")
        parallel([lambda s=s: deliver(s) for s in range(len(E))])
        with open(os.path.join(self.folder, "fleet.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(images=cat.names, replicas=[dict(node=int(s), layer=n, mb=float(m), digest=cat.digests[int(l)][0]) for s, n, m, l in zip(F.rep_node, self.layer, F.rep_mb, F.rep_layer)], instances=[dict(node=int(s), image=int(i), demand=float(w)) for s, i, w in zip(F.app_node, F.app_image, F.w)],
                           needs=[dict(node=int(s), layer=self.ref[int(l)][0], own_copy=int(o)) for s, l, o in zip(F.need_node, F.need_layer, F.need_local)], instance_needs=[[int(i) for i in F.req_need[F.req_app == j]] for j in range(len(F.w))]), fh)

    # ---- 2 measure -------------------------------------------------------------------------------------------
    def measure_links(self, phase):
        """Seconds per MB and fixed delay for every direction, seen by the receiver, including the check at the sender."""
        E = self.E; n = len(E); W, H, net = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n)); sizes = [65536, 2 ** 20, 2 ** 23] if self.quick else [65536, 2 ** 20, 2 ** 22, 2 ** 24]
        for i in range(n):
            for j in range(n):
                if i == j: continue
                rows = E[j].do("link", 1800, address=[E[i].ip, E[i].peer_port], sizes=sizes, repeats=2 if self.quick else 5)["rows"]
                for r in rows: self.table["links"].add(phase=phase, sender=i, receiver=j, bytes=r["size"], seconds=r["seconds"], body_s=r["body_s"], outcome=r["outcome"])
                good = [r for r in rows if r["outcome"] == "ok"]                                 # single failures are recorded but do not end the run
                if {r["size"] for r in good} != set(sizes):
                    raise RuntimeError(f"{E[j].name} cannot load files from {E[i].name} ({E[i].ip}:{E[i].peer_port}): {next(r.get('reason', r['outcome']) for r in rows if r['outcome'] != 'ok')}. The two edge servers must be able to reach each other: check a firewall on {E[i].name}, and that the Wi-Fi does not isolate its clients (guest networks do)")
                t = np.array([np.median([r["seconds"] for r in good if r["size"] == s]) for s in sizes]); mb = np.array(sizes) / 1e6; H[i, j] = t[0]; W[i, j] = max((t[-1] - t[0]) / (mb[-1] - mb[0]), 1e-6)      # smallest file: delay; largest file: time per MB
                net[i, j] = 8 * mb[-1] / np.median([r["body_s"] for r in good if r["size"] == sizes[-1]]); self.say(f"  {E[i].name} -> {E[j].name}: {8 / W[i, j]:.1f} Mbit/s including the check, {1000 * H[i, j]:.0f} ms fixed")
        return W, H, net

    def links(self, W):
        """Let the planner work with these link speeds (seconds per MB)."""
        self.F.measured = (np.asarray(W)[None], self.H[None]); self.F.set_links(self.D)

    def state(self, phase):
        """Record the present speed of all links with one transfer in every direction. Returns seconds per MB."""
        E = self.E; n = len(E); X = np.zeros((n, n)); self.body = np.zeros((n, n)); size = int(self.c["state_mb"] * 1e6); t0 = time.time(); sig = [None] * n
        for i in range(n):
            for k in range(n):
                if i == k: continue
                a = E[k].do("link", 900, address=[E[i].ip, E[i].peer_port], sizes=[size], repeats=1); r = a["rows"][0]; sig[k] = a.get("signal_dbm"); self.body[i, k] = 8 * size / 1e6 / max(r["body_s"], 1e-6) if r["outcome"] == "ok" else 0.0; X[i, k] = max(r["seconds"] - self.H[i, k], 1e-6) / (size / 1e6) if r["outcome"] == "ok" else 1e6
        self.state_s = time.time() - t0; self.table["states"].add(time=t0, phase=phase, s_per_mb=X.tolist(), signal_dbm=sig); return X

    def next_states(self, share):
        """Record the waiting link states up to this share of them, with the normal bandwidth."""
        if len(self.queue) and self.taken < share * len(self.queue): self.every("rates", rates=self.base)
        while self.taken < min(share, 1) * len(self.queue): p = self.queue[self.taken]; self.recorded[p].append(self.state(p)); self.taken += 1

    def late(self, P, X):
        """Demand of the instances whose witness would arrive too late over the links X."""
        self.links(X); t = self.F.witness_time(P.assign, self.F.routes()); return float(self.F.w[t > self.D].sum())

    def make_plans(self, select, calibrate):
        """AS on own copies; AS-R and TIDE with a margin chosen on `select` and a reserve calibrated on `calibrate`; TIDE without both."""
        F, c = self.F, self.c; tau, delta, alpha = c["tau"], c["delta"], c["alpha"]; self.margin = {}; far = np.full_like(self.W, 1e9); np.fill_diagonal(far, 0)
        self.links(far); own = {n: f(F, tau, delta) for n, f in POLICIES}; self.plans["AS"], self.margin["AS"] = own["AS"], (float("inf"), 0.0)
        for name, f in POLICIES[1:]:
            best = (own[name].cost, None, None)
            for k in FACTORS:
                eps = 0.0
                for _ in range(6):
                    self.links(k * self.W)
                    try: P = f(F, tau, delta, eps=eps)
                    except ValueError: P = None; break
                    q = quantile([self.late(P, x) for x in select], alpha)
                    if q <= eps + 1e-12: break
                    eps = q * 1.02
                else: P = None
                if P is not None and P.cost < best[0]: best = (P.cost, k, P)
            P, m = own[name], (float("inf"), 0.0)
            if best[1] is not None:                                                       # second part of the recordings: used once, for the chosen witnesses
                eps = quantile([self.late(best[2], x) for x in calibrate], alpha); self.links(best[1] * self.W)
                try:
                    Q = tide(F, tau, delta, eps=eps, assign=best[2].assign) if name == "TIDE" else f(F, tau, delta, eps=eps)
                    if Q.cost < P.cost: P, m = Q, (best[1], eps)
                except ValueError: pass
            self.plans[name], self.margin[name] = P, m
        self.links(self.W); self.plans["TIDE, no margin"], self.margin["TIDE, no margin"] = tide(F, tau, delta), (1, 0.0)

    def measure(self):
        F, E, say = self.F, self.E, self.say; self.base = {e.id: self.c["limit_mbit"] for e in E} if self.c["limit_mbit"] else {}; self.every("rates", rates=self.base)
        say("measuring the hashing time of every layer"); names = [[self.layer[v] for v in np.flatnonzero(F.rep_node == s)] for s in range(len(E))]
        T = parallel([lambda s=s: E[s].do("hash_times", 600 + 0.5 * sum(F.rep_mb[F.rep_node == s]), layers=names[s], repeats=2 if self.quick else 3)["times"] for s in range(len(E))]); cost = np.zeros(len(F.rep_mb))
        for v, (s, n) in enumerate(zip(F.rep_node, self.layer)):
            cost[v] = np.median(T[s][n])
            for r, t in enumerate(T[s][n]): self.table["hashing"].add(node=int(s), layer=n, mb=float(F.rep_mb[v]), repeat=r, seconds=t)
        for s, e in enumerate(E): m = F.rep_node == s; say(f"  {e.name}: {F.rep_mb[m].sum() / cost[m].sum():.0f} MB/s, full scan {cost[m].sum():.1f} s")
        rtt = []
        for e in E:
            t = []
            for _ in range(20): a = time.perf_counter(); e.do("ping", 30); t.append(1000 * (time.perf_counter() - a))
            rtt.append(float(np.median(t)))
        say("measuring the links between the edge servers"); _, self.H, _ = self.measure_links("before"); F.rep_cost = cost
        a, b = self.c["states_select"], self.c["states_calibrate"]; first = (a + 1) // 2; say(f"recording the links {first} times (each: {self.c['state_mb']} MB in every direction)"); B = []
        for i in range(len(E)):                                                                 # creates the files for the recordings; not recorded
            for k in range(len(E)):
                if i != k: E[k].do("link", 900, address=[E[i].ip, E[i].peer_port], sizes=[int(self.c["state_mb"] * 1e6)], repeats=1)
        for _ in range(first): self.recorded["select"].append(self.state("select")); B.append(self.body)
        self.W, self.net = np.median(self.recorded["select"], axis=0), np.median(B, axis=0); self.queue = list(self.rng.permutation(["select"] * (a - first) + ["calibrate"] * b)); self.taken = 0
        if (self.W > 1e5).any(): raise RuntimeError("the edge servers often cannot reach each other. Check the Wi-Fi")
        F.measured = (self.W[None], self.H[None]); F.set_links(1e9)
        self.every_copy = F._candidates(); self.time = F.transfer(F.measured, self.every_copy); foreign = np.where((self.every_copy >= 0) & (F.rep_node[np.maximum(self.every_copy, 0)] != F.need_node[:, None]), self.time, np.inf).min(1)
        total = np.array([np.where(np.isfinite(foreign), foreign, 0)[F.req_need[F.req_app == j]].sum() for j in range(len(F.w))]); d = self.c["deadline_s"]
        self.D = float(d) if d != "auto" else round(max(float(np.percentile(total[total > 0], 60)) if (total > 0).any() else 1.0, 0.3), 2); F.set_links(self.D)
        self.info.update(deadline_s=self.D, round_trip_ms=rtt, planned_links=dict(s_per_mb=self.W.tolist(), delay_s=self.H.tolist(), network_mbit=self.net.tolist()), planned_hash_s=cost.tolist()); say(f"deadline for loading an image: {self.D:g} s" + (" (chosen so that some images are close to it)" if d == "auto" else ""))
        self.save(); N = self.c["loads"]; say(f"the loads and the other recordings take about {(len(self.queue) * self.state_s + 2.5 * N * (.6 * self.D + 2)) / 60:.0f} minutes, the rounds after them longer")

    def plan(self):
        F, E, say, n = self.F, self.E, self.say, len(self.E); self.next_states(1); X = self.recorded["select"] + self.recorded["calibrate"]; cost = F.rep_cost; say(f"speed of the links in {len(X)} recordings")
        for i in range(n):
            for k in range(n):
                if i != k: r = [8 / x[i, k] for x in X]; say(f"  {E[i].name} -> {E[k].name}: {np.percentile(r, 5):.1f} to {np.percentile(r, 95):.1f} Mbit/s, median {np.median(r):.1f}; planned with {8 / self.W[i, k]:.1f}")
        say("making the plans")
        self.make_plans(self.recorded["select"], self.recorded["calibrate"]); self.slow = np.percentile(np.array(X), 90, axis=0); self.worst = {}; self.info.update(attack_links_s_per_mb=self.slow.tolist())
        for name, P in self.plans.items():
            self.links(self.slow); w = worst_pattern(F, P, self.c["tau"], 120); C = w["pattern"] if w["pattern"] is not None else attack(F, P, self.c["tau"]); self.worst[name] = C; factor, eps = self.margin[name]
            self.info.setdefault("plans", {})[name] = dict(margin_factor=factor, reserve=eps, cost_s=P.cost, probability=P.p.tolist(), witness=P.assign.tolist(), draws=int(P.k), draw_probability=None if P.q is None else P.q.tolist(), rate=None if P.y is None else P.y.tolist(), worst_pattern=np.flatnonzero(C).tolist(), worst_impact=F.impact(C),
                                                             worst_solved=bool(w["optimal"] and w["attained"]), proved_detection=w["certified"], expected_detection=1 - P.miss(F, C))
            say(f"  plan {name}: {P.cost:.2f} s of device time per round, {100 * P.cost / cost.sum():.0f}% of a full scan; " + ("own copies only" if factor == float("inf") else f"links {factor:g} times slower, reserve {100 * eps:.1f}% of demand") + f"; expected detection of the worst damage {100 * (1 - P.miss(F, C)):.0f}%")
        self.links(self.W)
        self.save(); R = self.c["rounds"]; est = sum(2 * (R + self.c["loss_rounds"]) * (max(np.bincount(F.rep_node, P.p * cost)) * 1.2 + .3) for n, P in self.plans.items() if n != "TIDE, no margin") + 6 * self.c["loss_rounds"] * (1 - (1 - self.c["outage_probability"]) ** len(E)) * self.c["outage_mean_s"] + 3 * len(F.w) * (.5 * self.D + 2) + 6 * (R + self.c["loss_rounds"]) / 8 * self.state_s
        say(f"estimated time for the rest: about {est / 60:.0f} minutes. The devices must stay on; do not use them for other work.")

    # ---- 3 loads ---------------------------------------------------------------------------------------------
    def damage(self, C):
        """Damage the replicas in C: a changed bit, a missing last byte, or a missing file, in turn."""
        by = {}
        for i, v in enumerate(np.flatnonzero(C)): by.setdefault(int(self.F.rep_node[v]), []).append((self.layer[v], ("flip", "truncate", "delete")[i % 3]))
        parallel([lambda s=s, f=f: self.E[s].do("damage", 900, files=f) for s, f in by.items()]); return list(by)

    def restore(self, nodes=None): parallel([lambda s=s: self.E[s].do("restore", 300) for s in (range(len(self.E)) if nodes is None else nodes)])

    def predict(self, j, C, slower=1.0, W=None):
        """Predicted transfer time of image instance j; inf if a layer has no intact copy. slower: factor on the time per MB."""
        F, total = self.F, 0.0; W = self.W if W is None else W
        for i in F.req_need[F.req_app == j]:
            t = [0.0 if F.rep_node[v] == F.need_node[i] else W[F.rep_node[v], F.need_node[i]] * F.rep_mb[v] * slower + self.H[F.rep_node[v], F.need_node[i]] * slower for v in self.every_copy[i] if v >= 0 and not C[v]]
            if not t: return float("inf")
            total += min(t)
        return float(total)

    def load(self, j):
        """Edge server of instance j obtains the image. The list of neighbours is in the order of the predicted time."""
        F = self.F; s = int(F.app_node[j]); L = []
        for i in F.req_need[F.req_app == j]:
            o = [int(v) for _, v in sorted(zip(self.time[i], self.every_copy[i])) if v >= 0 and F.rep_node[v] != s]; n, _, sha = self.ref[int(F.need_layer[i])]
            L.append(dict(name=n, sha256=sha, peers=[dict(node=int(F.rep_node[v]), address=[self.E[F.rep_node[v]].ip, self.E[F.rep_node[v]].peer_port]) for v in o]))
        return self.E[s].do("load", 6 * self.D + 300, layers=L, deadline=self.D, give_up=2 * self.D)

    def record(self, condition, group, j, C, factor, safe, r):
        self.table["loads"].add(time=time.time(), condition=condition, group=group, instance=int(j), node=int(self.F.app_node[j]), damaged=np.flatnonzero(C).tolist(), bandwidth=factor, deadline_s=self.D, predicted_s=self.predict(j, C), safe_factor=safe, predicted_safe_s=self.predict(j, C, safe), predicted_slow_s=float("nan") if self.slow is None else self.predict(j, C, 1.0, self.slow),
                                transfer_s=r["transfer_s"], total_s=r["total_s"], complete=int(r["complete"]), in_time=int(r["in_time"]), steps=r["steps"])

    def loads(self):
        F, E, n = self.F, self.E, len(self.E); N = self.c["loads"]; total = 2 * N + N // 2; done = 0
        for condition in ("steady", "varying"):
            self.say(f"loading {N} images with missing or altered copies, {condition} bandwidth")
            for g in range(N):
                self.next_states(done / total); done += 1
                j = int(self.rng.integers(len(F.w))); C = np.zeros(len(F.rep_mb), bool); v = np.unique(self.every_copy[F.req_need[F.req_app == j]]); v = v[v >= 0]; own = F.rep_node[v] == F.app_node[j]
                C[v] = np.where(own, self.rng.random(len(v)) < self.rng.choice([.3, .6, .9]), self.rng.random(len(v)) < self.rng.choice([.05, .2])); factor = 1.0
                if condition == "varying":
                    factor = float(self.rng.uniform(.5, 1)); parallel([lambda i=i: E[i].do("rates", rates={E[k].id: factor * self.net[i, k] for k in range(n) if k != i}) for i in range(n)])
                nodes = self.damage(C)
                try: r = self.load(j)
                finally: self.restore(nodes)
                self.record(condition, g, j, C, factor, 2.0, r)
        self.every("rates", rates=self.base); self.say(f"loading images on all edge servers at the same time ({N // 2} times)")
        for g in range(N // 2):
            self.next_states(done / total); done += 1
            J = [int(self.rng.choice(np.flatnonzero(F.app_node == s))) for s in range(n)]; C = np.zeros(len(F.rep_mb), bool)
            for s in self.rng.permutation(n):                                                # damage own copies, but never the last intact copy of a layer
                for i in F.req_need[F.req_app == J[s]]:
                    c = self.every_copy[i]; c = c[c >= 0]
                    if (~C[c]).sum() > 1 and self.rng.random() < .8: C[F.need_local[i]] = True
            nodes = self.damage(C)
            try: R = parallel([lambda j=j: self.load(j) for j in J])
            finally: self.restore(nodes)
            for j, r in zip(J, R): self.record("simultaneous", g, j, C, 1.0, float(n), r)

    # ---- 4 verification rounds -------------------------------------------------------------------------------
    def round(self, policy, condition, S, outages, C):
        """One round. The nonces are created now; the cloud computes its own hashes while the edge servers work."""
        F, E = self.F, self.E; W = self.c["answer_limit_s"]
        for e in E:
            if not e.connected.is_set(): e.do("ping")                                         # raises an error if the device is gone
        by = {int(s): np.flatnonzero(S & (F.rep_node == s)) for s in np.unique(F.rep_node[S])}; before = sum(e.traffic for e in E); start = time.time(); t0 = time.perf_counter(); nonce = {s: os.urandom(16) for s in by}; mine, cloud = {}, [0.0]; hit = {s: float(self.rng.exponential(self.c["outage_mean_s"])) for s in by if outages and self.rng.random() < self.c["outage_probability"]}

        def reference():
            for s, reps in by.items():
                for v in reps:
                    h = hashlib.sha256(nonce[s] + self.layer[v].encode())
                    with open(self.ref[int(F.rep_layer[v])][1], "rb") as fh:
                        for b in iter(lambda: fh.read(1 << 20), b""): h.update(b)
                    mine[int(v)] = h.hexdigest()
            cloud[0] = time.perf_counter() - t0

        def challenge(s):
            """Repeat the same challenge until an answer arrives or the time limit W after the planned hashing time is over."""
            end = t0 + float(F.rep_cost[by[s]].sum()) + W; tries = 0; names = [self.layer[v] for v in by[s]]
            while time.perf_counter() < end:
                if not E[s].connected.wait(max(end - time.perf_counter(), 0)): break
                tries += 1; r = E[s].ask("prove", end - time.perf_counter(), nonce=nonce[s].hex(), layers=names, outage_s=hit.get(s, 0) if tries == 1 else 0)
                if r and "tags" in r: return r, tries, time.perf_counter() - t0
                time.sleep(0.05)
            return None, tries, time.perf_counter() - t0
        R = parallel([reference] + [lambda s=s: challenge(s) for s in by])[1:]; out = dict(match=0, mismatch=0, missing=0, unresolved=0); bad = []
        for (s, reps), (r, _, _) in zip(by.items(), R):
            for v in reps:
                if r is None: out["unresolved"] += 1; continue
                tag = r["tags"].get(self.layer[v]); kind = "missing" if tag is None else "match" if hmac.compare_digest(tag, mine[int(v)]) else "mismatch"; out[kind] += 1
                if kind != "match": bad.append(int(v))
        end_to_end = time.perf_counter() - t0; silent = [s for s, (r, _, _) in zip(by, R) if r is None]; self.number += 1; sec = {s: r["seconds"] for s, (r, _, _) in zip(by, R) if r}
        verdict = "damage" if bad else "unresolved" if silent else "certified"
        self.table["rounds"].add(time=start, round=self.number, policy=policy, condition=condition, selected=np.flatnonzero(S).tolist(), verdict=verdict, **out, bad=bad, silent=silent, outages=hit, tries={s: x[1] for s, x in zip(by, R)}, hash_s=sec, planned_s={s: float(F.rep_cost[v].sum()) for s, v in by.items()},
                                 device_s=sum(sec.values()), busiest_s=max(sec.values(), default=0.0), challenge_s=max((x[2] for x in R), default=0.0), cloud_hash_s=cloud[0], end_to_end_s=end_to_end, traffic_bytes=sum(e.traffic for e in E) - before, temperature={s: r.get("temperature") for s, (r, _, _) in zip(by, R) if r})
        if any(not C[v] for v in bad): self.say(f"  WARNING: round {self.number} reports an intact file as damaged")
        return verdict

    def rounds(self):
        F, R = self.F, self.c["rounds"]; none = np.zeros(len(F.rep_mb), bool)
        for _ in range(self.c["full_scans"]): self.round("Full scan", "intact", ~none, False, none)
        def pause():                                                                       # the links go on changing: record them during the whole run
            if self.number % 8 == 0: self.state("test")
        for outages, text, m in ((False, "intact", R), (True, "intact, connection losses", self.c["loss_rounds"])):
            names = [n for n, _ in POLICIES]; self.say(f"verification rounds, {text}: {m} per policy"); count = {n: dict(damage=0, unresolved=0, certified=0) for n in names}
            for _ in range(m):
                for n in self.rng.permutation(names): count[n][self.round(n, text, sample_round(F, self.plans[n], self.rng), outages, none)] += 1; pause()     # policies take turns, so that heat or load affects all of them
            for n, x in count.items(): self.say(f"  {n}: {x['certified']} certified, {x['unresolved']} unresolved, {x['damage']} reported as damaged")
        for n, _ in POLICIES:
            P, C = self.plans[n], self.worst[n]; self.links(self.slow); self.say(f"worst-case damage for {n}: {int(C.sum())} of {len(C)} files; over slow links, {100 * F.impact(C):.0f}% of the image loads fail"); self.links(self.W)
            todo = ["damaged"] * R + ["damaged, connection losses"] * self.c["loss_rounds"]; count = {k: dict(damage=0, unresolved=0, certified=0) for k in dict.fromkeys(todo)}; self.damage(C)
            try:
                for k in self.rng.permutation(todo): count[k][self.round(n, k, sample_round(F, P, self.rng), k != "damaged", C)] += 1; pause()
                for j in range(len(F.w)): self.record(f"worst case {n}", 0, j, C, 1.0, 2.0, self.load(j))
            finally: self.restore()
            for k, x in count.items(): self.say(f"  {k}: damage found in {x['damage']}, unresolved {x['unresolved']}, wrongly certified {x['certified']} of {sum(x.values())} rounds")

    # ---- all -------------------------------------------------------------------------------------------------
    def run(self):
        self.say(f"experiment with {len(self.E)} edge servers" + (" (short test)" if self.quick else "")); self.prepare(); self.measure(); self.loads(); self.plan(); self.rounds()
        self.say("measuring the links again")
        try: self.measure_links("after")
        except (RuntimeError, EdgeError) as e: self.say(f"  not possible: {e}")                    # everything that matters is already recorded
        self.finish("complete")

    def finish(self, status):
        for e in self.E:
            if status != "complete" and e.connected.is_set(): e.ask("restore", 60)
        for e, x in zip(self.E, self.info["edges"]):
            r = e.ask("describe", 20) if e.connected.is_set() else None
            if r: x.update(temperature_end=r["info"]["temperature"], connections=e.connections)
        self.info.update(status=status, ended=time.strftime("%Y-%m-%d %H:%M:%S %z")); self.save()
        for t in self.table.values(): t.close()
        try:
            for line in report.write(self.folder).splitlines(): self.say("  " + line)
        except Exception as e: self.say(f"no summary: {type(e).__name__}: {e}")                    # for example after a very early stop
        self.say(("FINISHED. " if status == "complete" else "") + f"Results: {self.folder}")
        try: shutil.make_archive(self.folder, "zip", os.path.dirname(self.folder), os.path.basename(self.folder)); self.say(f"The same as one file to send: {self.folder}.zip")
        except OSError as e: self.say(f"no zip file: {e}")
