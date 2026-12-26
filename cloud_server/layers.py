"""Which images are stored where, and the content of their layers."""
import hashlib, json, os, time, urllib.error, urllib.request
import numpy as np
from tide.model import load_catalog, make_fleet

HERE = os.path.dirname(os.path.abspath(__file__))


class DownloadError(Exception):
    pass


def choose(config, nodes):
    """Placement of the images on the edge servers, drawn with the seed of config.json. All edge servers form one cluster."""
    cat = load_catalog(os.path.join(HERE, "data", "real_catalog_arm64.json"))
    keep = [i for i, im in enumerate(cat.images) if cat.size_mb[im].sum() <= config["max_image_mb"]]; cat.images, cat.names = [cat.images[i] for i in keep], [cat.names[i] for i in keep]
    F = make_fleet(np.random.default_rng([config["seed"], nodes]), cat, n_clusters=1, nodes=nodes, images=config["images_per_run"], copies=[min(c, nodes) for c in config["copies"]], skew=0.2)
    return F, cat


def download(registry, image, digest, path):
    """One layer of an official Docker image (anonymous access), checked against its digest."""
    repo = "library/" + image.split(":")[0]; url = f"{registry}/v2/{repo}/blobs/{digest}"; token = None; last = ""
    for attempt in range(5):
        q = urllib.request.Request(url)
        if token: q.add_unredirected_header("Authorization", "Bearer " + token)       # must not be sent on to the storage server
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(q, timeout=60) as r, open(path, "wb") as fh:
                for b in iter(lambda: r.read(1 << 20), b""): h.update(b); fh.write(b)
            if "sha256:" + h.hexdigest() == digest: return
            last = "the content does not match the digest"
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code == 401 and "WWW-Authenticate" in e.headers:
                f = dict(x.split("=", 1) for x in e.headers["WWW-Authenticate"].split(" ", 1)[1].replace('"', "").split(",") if "=" in x)
                try:
                    with urllib.request.urlopen(f"{f['realm']}?service={f.get('service', '')}&scope=repository:{repo}:pull", timeout=60) as r: token = json.load(r)["token"]; continue
                except (OSError, KeyError, ValueError) as x: last = f"no access token ({x})"
            if e.code in (403, 404, 410): break
        except OSError as e: last = str(e)
        time.sleep(2 * (attempt + 1))
    raise DownloadError(f"layer {digest[7:19]} of {image}: {last}")


def prepare(F, cat, config, say):
    """Reference copies on the cloud server. Returns {layer: (name, path, sha256)}, the kind of content, and corrects the sizes."""
    kind = config["images"]; layers = [int(l) for l in np.unique(F.rep_layer)]; total = cat.size_mb[layers].sum(); out = {}
    if kind == "real":
        folder = os.path.join(HERE, "layer_cache"); os.makedirs(folder, exist_ok=True); done = 0.0; shown = time.time()
        say(f"getting {len(layers)} real image layers ({total:.0f} MB) from Docker Hub; layers of an earlier run are reused")
        try:
            for i, l in enumerate(layers):
                digest, image = cat.digests[l]; sha = digest.split(":")[1]; p = os.path.join(folder, sha[:24])
                if not os.path.exists(p) : download(config["registry"], image, digest, p + ".part"); os.replace(p + ".part", p)
                done += cat.size_mb[l]; out[l] = (sha[:24], p, sha)
                if time.time() - shown > 15: shown = time.time(); say(f"  {done:.0f} of {total:.0f} MB")
        except DownloadError as e:
            say(f"Docker Hub cannot be used: {e}"); say("CONTINUING WITH RANDOM FILES OF THE SAME SIZES. The results record this."); kind, out = "random", {}
    if kind != "real":
        kind = "random"; folder = os.path.join(HERE, "random_cache"); os.makedirs(folder, exist_ok=True); say(f"creating {len(layers)} random files with the sizes of real layers ({total:.0f} MB)")
        for l in layers:
            digest, _ = cat.digests[l]; name = "r" + digest.split(":")[1][:23]; p = os.path.join(folder, name); size = max(int(round(cat.size_mb[l] * 1e6)), 1)
            if not os.path.exists(p) or os.path.getsize(p) != size:
                with open(p, "wb") as fh:
                    left = size
                    while left: b = os.urandom(min(left, 1 << 20)); fh.write(b); left -= len(b)
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 20), b""): h.update(b)
            out[l] = (name, p, h.hexdigest())
    F.rep_mb = np.array([os.path.getsize(out[int(l)][1]) / 1e6 for l in F.rep_layer]); return out, kind
