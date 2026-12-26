"""Exchange of layers between edge servers, directly and without the cloud."""
import os, socket, threading, time
from protocol import Connection, ERRORS


class PeerServer:
    """Serves layers to other edge servers. A layer is checked first; a damaged copy is refused and not sent."""

    def __init__(self, storage, secret, port):
        self.storage, self.secret, self.rates = storage, secret, {}              # rates: Mbit/s per receiver, for the bandwidth experiment
        self.sock = socket.socket(); self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); self.sock.bind(("0.0.0.0", port)); self.sock.listen(16)
        self.port = self.sock.getsockname()[1]; threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            s, _ = self.sock.accept(); threading.Thread(target=self.serve, args=(s,), daemon=True).start()

    def serve(self, s):
        try:
            c = Connection(s, self.secret, listener=True, timeout=60); m = c.receive(); rate = self.rates.get(m.get("receiver")); st = self.storage
            if m["type"] == "layer":
                p = st.path(m["name"]); found = st.digest(m["name"])
                if found != m["sha256"]: c.send(dict(type="refused", reason="missing" if found is None else "damaged"))
                else: c.send(dict(type="layer"), path=p, size=os.path.getsize(p), mbit=rate)
            elif m["type"] == "probe":
                size = min(int(m["size"]), 64 << 20); p = st.random_file(f"probe{size}", size)
                with open(p, "rb", buffering=0) as fh:                            # same work as for a layer: read and hash, then send
                    import hashlib
                    if hasattr(os, "posix_fadvise"): os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    h = hashlib.sha256()
                    for b in iter(lambda: fh.read(1 << 20), b""): h.update(b)
                c.send(dict(type="probe"), path=p, size=size, mbit=rate)
        except ERRORS: pass
        finally: s.close()


def fetch(storage, secret, me, address, request, limit):
    """Ask a neighbour for a layer or a probe. Returns the outcome and the seconds it took, measured at the receiver."""
    t0 = time.perf_counter(); temp = os.path.join(storage.temp, "incoming"); out = dict(outcome="unreachable", seconds=0.0, body_s=0.0)
    try:
        with socket.create_connection(tuple(address), timeout=min(10, max(limit, 0.1))) as s:
            c = Connection(s, secret, listener=False, timeout=max(limit, 1.0) + 30); c.send(dict(request, receiver=me)); m = c.receive(); t1 = time.perf_counter()
            if m["type"] == "refused": out["outcome"] = m["reason"]
            else:
                sha = c.receive_body(m["body"], temp, t0 + limit); out["body_s"] = time.perf_counter() - t1
                out["outcome"] = "ok" if request.get("sha256") in (None, sha) else "damaged"
    except TimeoutError: out["outcome"] = "too late"
    except ERRORS as e: out["reason"] = str(e)
    finally:
        out["seconds"] = time.perf_counter() - t0
        if os.path.exists(temp): os.remove(temp)
    return out


def measure_link(storage, secret, me, address, sizes, repeats):
    """Time for receiving files of several sizes from a neighbour."""
    rows = []
    for r in range(repeats):
        for size in sizes: x = fetch(storage, secret, me, address, dict(type="probe", size=size), 300); rows.append(dict(size=size, **x))
    return rows


def load_image(storage, secret, me, layers, deadline, give_up):
    """Obtain all layers of an image one after the other: own copy if intact, else the neighbours in the given order.
    `transfer_s` counts the time spent on neighbours, including refusals. This is the time that the deadline limits."""
    start = time.perf_counter(); moved = 0.0; steps = []; complete = True
    for l in layers:
        if storage.digest(l["name"]) == l["sha256"]: steps.append(dict(layer=l["name"], source="own", seconds=0.0)); continue
        got = False
        for p in l["peers"]:
            x = fetch(storage, secret, me, p["address"], dict(type="layer", name=l["name"], sha256=l["sha256"]), give_up - moved); moved += x["seconds"]
            steps.append(dict(layer=l["name"], source=p["node"], seconds=x["seconds"], outcome=x["outcome"]))
            if x["outcome"] == "ok": got = True
            if got or moved > give_up: break
        if not got: complete = False; break
    return dict(complete=complete, in_time=complete and moved <= deadline, transfer_s=moved, total_s=time.perf_counter() - start, steps=steps)
