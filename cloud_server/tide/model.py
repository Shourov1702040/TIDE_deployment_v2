"""Catalogues, network topology and fleets.

Terms (same as in the paper)
  replica    one stored copy of one layer on one node
  app        one image on one node, with a share w of all image retrievals
  need       one layer that one node must be able to obtain (a node-layer pair)
  option     a replica from which a node can obtain a layer, with its transfer time (own copy: 0)
  deadline   applies to the whole image: the transfers of all damaged layers share it
"""
import json
from dataclasses import dataclass, field
import numpy as np
import scipy.sparse as sp

# NOMINAL verification throughput (MB/s, the slower of storage read and SHA-256). Assumed values:
# measure your own devices with bench_device.py and pass --devices devices.json.
DEVICES = {
    "pi4-sd":   {"mbps": 40.0,  "overhead_s": 0.004, "share": 0.35},
    "pi4-ssd":  {"mbps": 180.0, "overhead_s": 0.002, "share": 0.25},
    "pi5-sd":   {"mbps": 85.0,  "overhead_s": 0.003, "share": 0.20},
    "pi5-nvme": {"mbps": 750.0, "overhead_s": 0.001, "share": 0.20},
}
# Assumed goodput of a local wireless link by distance: (max distance in m, Mbit/s), before losses.
LINK_TIERS = ((20, 120.0), (40, 60.0), (60, 24.0), (90, 6.0))
RANGE_M = 90.0


@dataclass
class Catalog:
    images: list
    size_mb: np.ndarray
    names: list = field(default_factory=list)
    digests: list = field(default_factory=list)      # per layer: digest and an image that contains it


def load_catalog(path):
    d = json.load(open(path, encoding="utf-8"))
    ids, sizes, images, names, digests = {}, [], [], [], []
    for im in d["images"]:
        cur = []
        for layer in im["layers"]:
            if layer["digest"] not in ids:
                ids[layer["digest"]] = len(sizes)
                sizes.append(max(layer["size"], 1) / 1e6); digests.append((layer["digest"], im["name"]))
            cur.append(ids[layer["digest"]])
        images.append(sorted(set(cur))); names.append(im["name"])
    return Catalog(images, np.array(sizes), names, digests)


def synthetic_catalog(rng, n_images=160, n_base=8, n_runtime=20, sigma=2.15, median=4.0, cap_mb=4000.0):
    """Base, runtime and private layers; lognormal sizes that match the published Docker Hub median (4 MB)
    and 90th percentile (63 MB) of compressed layers."""
    sizes = []

    def new(k):
        s = np.minimum(rng.lognormal(np.log(median), sigma, k), cap_mb)
        sizes.extend(s.tolist())
        return list(range(len(sizes) - k, len(sizes)))
    bases = [new(int(rng.integers(1, 4))) for _ in range(n_base)]
    runs = [bases[int(rng.integers(n_base))] + new(int(rng.integers(1, 4))) for _ in range(n_runtime)]
    pr = 1.0 / np.arange(1, n_runtime + 1); pr /= pr.sum()
    images = [runs[int(rng.choice(n_runtime, p=pr))] + new(int(rng.integers(2, 6))) for _ in range(n_images)]
    return Catalog(images, np.array(sizes))


def link_goodput(dist):
    """Mbit/s after retransmissions; 0 when out of range. Loss grows with distance up to 30%."""
    g = np.zeros_like(dist)
    for d, r in reversed(LINK_TIERS):
        g = np.where(dist <= d, r, g)
    loss = 0.3 * np.minimum(dist / RANGE_M, 1) ** 3
    return g * (1 - loss)


def path_costs(pos, margin=0.0, hop_s=0.02, scale=1.0):
    """Per number of hops h = 1, 2, ...: seconds per MB of the best route with at most h hops between all nodes of a
    cluster, and its fixed delay. Hops share one channel, so their times add up. The best route depends on the size of the
    layer, because a longer route can be faster per byte but has more fixed delay. `margin` (m) lengthens every link."""
    n = len(pos)
    g = link_goodput(np.sqrt(((pos[:, None] - pos[None]) ** 2).sum(-1)) * scale + margin)
    with np.errstate(divide="ignore"): one = np.where(g > 0, 8.0 / g, np.inf)
    np.fill_diagonal(one, 0.0); W = [one]
    for _ in range(n - 2): W.append((W[-1][:, :, None] + one[None]).min(1))
    return np.array(W), hop_s * np.arange(1, len(W) + 1)


@dataclass
class Fleet:
    """Requirements are (app, layer) pairs; needs are (node, layer) pairs shared by the apps of a node."""
    n_nodes: int
    node_cluster: np.ndarray
    pos: np.ndarray
    rep_layer: np.ndarray
    rep_node: np.ndarray
    rep_mb: np.ndarray
    rep_cost: np.ndarray
    app_node: np.ndarray
    app_image: np.ndarray
    w: np.ndarray
    need_node: np.ndarray
    need_layer: np.ndarray
    need_local: np.ndarray     # the node's own replica
    holders: list              # per need: replicas of the same layer in the same cluster
    req_app: np.ndarray        # sorted by app
    req_need: np.ndarray
    N: sp.csr_matrix           # needs x apps
    D: float = 30.0            # image retrieval deadline (s)
    O: np.ndarray = None       # needs x width: replicas sorted by transfer time, -1 = none; column 0 = own copy
    T: np.ndarray = None       # transfer time of each option (inf = none or longer than the deadline)

    @property
    def app_cluster(self):
        return self.node_cluster[self.app_node]

    def set_links(self, deadline_s=None, margin=0.0, pos=None, scale=None):
        """Transfer times on the best multi-hop routes. `margin` lengthens every link (m), `scale` multiplies
        link lengths (nodes x nodes of the fleet, or a number): a fade of X dB acts like a longer link."""
        if deadline_s is not None:
            self.D = float(deadline_s)
        O = self._candidates(); t = self.transfer(self.routes(margin, pos, scale), O); own = O == self.need_local[:, None]
        t = np.where(own, -1.0, np.where((O >= 0) & (t <= self.D) & (self.D > 0), t, np.inf))
        o = np.argsort(t, axis=1, kind="stable"); t = np.take_along_axis(t, o, 1); O = np.take_along_axis(O, o, 1)
        self.O = np.where(np.isfinite(t), O, -1); self.T = np.maximum(t, 0.0)
        return self

    def _candidates(self):
        """needs x width: all replicas of the layer in the cluster."""
        if not hasattr(self, "_cand"):
            c = np.full((len(self.holders), max(len(h) for h in self.holders)), -1)
            for i, h in enumerate(self.holders): c[i, :len(h)] = h
            self._cand = c
        return self._cand

    def routes(self, margin=0.0, pos=None, scale=None):
        """Seconds per MB and fixed delay between all nodes of the same cluster for up to 1, 2, ... hops."""
        if getattr(self, "measured", None) is not None: return self.measured          # testbed.py: measured links
        pos = self.pos if pos is None else pos; n = self.n_nodes; k = max(int(np.bincount(self.node_cluster).max()) - 1, 1); W = np.full((k, n, n), np.inf)
        for q in range(self.node_cluster.max() + 1):
            ix = np.ix_(*[np.flatnonzero(self.node_cluster == q)] * 2); sc = 1.0 if scale is None else scale if np.isscalar(scale) else scale[ix]
            w, H = path_costs(pos[ix[1][0]], margin, scale=sc); W[(slice(None), *ix)] = w
        return W, H[:, None, None]

    def transfer(self, route, O, node=None):
        """Transfer times of the replicas O to the nodes of the needs (or to `node`)."""
        W, H = route; v = np.where(O >= 0, O, 0); to = (self.need_node if node is None else node)[:, None]; fr = self.rep_node[v]
        with np.errstate(invalid="ignore"): t = (W[:, fr, to] * self.rep_mb[v] + (H if H.shape[1] == 1 else H[:, fr, to])).min(0)      # best route for this layer
        if np.isinf(self.D): t = np.where(np.isfinite(t), 0.0, np.inf)               # no deadline: only reachability counts
        return np.where(O >= 0, np.where(fr == to, 0.0, t), np.inf)

    def witness_time(self, assign, route):
        """Total transfer time of the witness of every app under the given link state."""
        t = self.transfer(route, assign, self.app_node[self.req_app]); t = np.where(assign >= 0, t, 0).max(1)
        bad = np.bincount(self.req_app, ~np.isfinite(t), len(self.w)) > 0
        return np.where(bad, np.inf, np.bincount(self.req_app, np.where(np.isfinite(t), t, 0), len(self.w)))

    def _kth(self, intact, k):
        """Per need: transfer time of the k-th fastest intact option (k = 1, 2, ...)."""
        t = np.where((self.O >= 0) & intact[np.where(self.O >= 0, self.O, 0)], self.T, np.inf)
        return np.sort(t, axis=1)[:, k - 1] if k <= t.shape[1] else np.full(len(t), np.inf)

    def recoverable(self, corrupted, k):
        """Apps that have k intact options for every layer (condition 1, needed for every deadline, also an infinite one)
        and whose slowest transfers of all layers together meet the image deadline (condition 2; transfers are sequential)."""
        t = self._kth(~corrupted, k)[self.req_need]
        total = np.bincount(self.req_app, np.where(np.isfinite(t), t, 0), len(self.w))
        bad = np.bincount(self.req_app, ~np.isfinite(t), len(self.w)) > 0
        return ~bad & (total <= self.D * (1 + 1e-12) if np.isfinite(self.D) else True)

    def level(self, f):
        """Highest protection level (0..f) that the topology offers to each app without any damage."""
        none = np.zeros(len(self.rep_cost), bool); lv = np.zeros(len(self.w), int)
        for k in range(1, f + 1):
            lv[self.recoverable(none, k + 1) & (lv == k - 1)] = k
        return lv

    def failing(self, corrupted, f=0):
        """f = 0: apps whose retrieval now fails: a layer has no intact option, or the layers arrive too late. f > 0: apps that lose their protection level."""
        if f == 0:
            return ~self.recoverable(corrupted, 1)
        lv = self.level(f); out = np.zeros(len(self.w), bool)
        for k in range(f + 1):
            m = lv == k
            if m.any():
                out |= m & ~self.recoverable(corrupted, k + 1)
        return out

    def impact(self, corrupted, w=None, f=0):
        return float((self.w if w is None else w)[self.failing(corrupted, f)].sum())


def make_fleet(rng, cat, n_clusters=20, nodes=5, images=40, copies=(1, 2, 3), zipf=0.9, devices=None,
               hetero=None, side=100.0, skew=0.5, deadline_s=30.0):
    """`hetero`: replace the device table by log-uniform speeds with this max/min ratio (mean 100 MB/s)."""
    devices = devices or DEVICES
    names = list(devices); share = np.array([devices[k]["share"] for k in names], float); share /= share.sum()
    m = len(cat.images); pop = rng.permutation(1.0 / np.arange(1, m + 1) ** zipf); pop /= pop.sum()
    rl, rn, rm, rc, an, ai, w, Nr, Nc, nn, nl, nloc, hold = ([] for _ in range(13))   # noqa
    pos = np.zeros((n_clusters * nodes, 2))
    for q in range(n_clusters):
        base = q * nodes
        pos[base:base + nodes] = rng.uniform(0, side, (nodes, 2))
        if hetero is None:
            dv = [devices[names[i]] for i in rng.choice(len(names), nodes, p=share)]
            speed = np.array([v["mbps"] for v in dv]); ovh = np.array([v["overhead_s"] for v in dv])
        else:
            speed = 100.0 * np.exp(np.log(hetero) * (rng.random(nodes) - 0.5)); ovh = np.full(nodes, 0.002)
        chosen = rng.choice(m, min(images, m), replace=False)
        cw = rng.lognormal(0, skew); local = rng.lognormal(0, 0.5, len(chosen))
        rid, need, byl = {}, {}, {}
        for a, j in enumerate(chosen):
            r = min(int(rng.choice(copies)), nodes)
            for s in rng.choice(nodes, r, replace=False):
                app = len(an); an.append(base + s); ai.append(j); w.append(cw * pop[j] * local[a] / r)
                for l in cat.images[j]:
                    if (s, l) not in rid:
                        rid[s, l] = len(rl); byl.setdefault(l, []).append(len(rl))
                        rl.append(l); rn.append(base + s); rm.append(cat.size_mb[l])
                        rc.append(ovh[s] + cat.size_mb[l] / speed[s])
                        need[s, l] = len(nn); nn.append(base + s); nl.append(l); nloc.append(rid[s, l])
                    Nr.append(need[s, l]); Nc.append(app)
        hold.append(byl)
    hold = [np.array(hold[nn[i] // nodes][nl[i]]) for i in range(len(nn))]
    w = np.array(w)
    N = sp.csr_matrix((np.ones(len(Nr)), (Nr, Nc)), (len(nn), len(w)))
    o = np.argsort(Nc, kind="stable")
    F = Fleet(n_clusters * nodes, np.repeat(np.arange(n_clusters), nodes), pos, np.array(rl), np.array(rn),
              np.array(rm), np.array(rc), np.array(an), np.array(ai), w / w.sum(), np.array(nn), np.array(nl),
              np.array(nloc), hold, np.array(Nc)[o], np.array(Nr)[o], N)
    return F.set_links(deadline_s)
