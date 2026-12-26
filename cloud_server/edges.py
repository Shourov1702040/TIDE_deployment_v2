"""Connections to the edge servers: discovery, registration, requests, and reconnection."""
import itertools, queue, socket, threading, time
from protocol import Connection, ERRORS, VERSION


PATIENCE = 900                                                # seconds to wait for a device that is gone


class EdgeError(Exception):
    """An edge server could not carry out a request that the experiment needs."""


class Edge:
    """One edge server. The object stays the same when the device reconnects."""

    def __init__(self, hello):
        self.id, self.connection, self.waiting, self.connected, self.connections = hello["id"], None, {}, threading.Event(), 0
        self.numbers, self.guard, self.traffic, self.say = itertools.count(1), threading.Lock(), 0, print
        self.update(hello)

    def update(self, hello): self.name, self.info, self.peer_port = hello["name"], hello["info"], hello["peer_port"]

    def attach(self, connection, ip):
        with self.guard: old, self.connection, self.ip = self.connection, connection, ip; self.connections += 1
        if old: old.close()
        self.connected.set()

    def detach(self, connection):
        with self.guard:
            if self.connection is not connection: return False
            self.connection = None; self.connected.clear(); waiting = list(self.waiting.values())
        for q in waiting: q.put(None)
        return True

    def ask(self, kind, timeout, path=None, size=0, **fields):
        """Send one request and wait for the answer. None = no answer (the connection broke, or the time is over)."""
        with self.guard: c = self.connection
        if c is None: return None
        n = next(self.numbers); q = self.waiting[n] = queue.Queue(); before = c.bytes_out + c.bytes_in
        try:
            c.send(dict(fields, type=kind, id=n), path=path, size=size); end = time.monotonic() + timeout
            while time.monotonic() < end:
                try: return q.get(timeout=min(0.5, max(end - time.monotonic(), 0.001)))
                except queue.Empty: pass
            return None
        except ERRORS: c.close(); return None
        finally: self.waiting.pop(n, None); self.traffic += c.bytes_out + c.bytes_in - before

    def back(self, seconds):
        """Wait for the connection in short steps, so that Ctrl+C works on Windows too."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.connected.wait(0.5): return True
        return self.connected.is_set()

    def do(self, kind, timeout=120, **fields):
        """Like ask, but wait for a reconnection and repeat. Raises EdgeError if it does not work."""
        for _ in range(4):
            if not self.back(20):
                self.say(f"{self.name} is not connected. Waiting for it, up to {PATIENCE // 60} minutes (start edge_server.py there if it is not running)")
                if not self.back(PATIENCE): break
                self.say(f"{self.name} is connected again; going on")
            r = self.ask(kind, timeout, **fields)
            if r is not None:
                if "error" in r: raise EdgeError(f"{self.name}: {r['error']}")
                return r
            time.sleep(1)
        raise EdgeError(f"{self.name} does not answer ({kind})")


class Registry:
    """Accepts edge servers in the background."""

    def __init__(self, config, say):
        self.config, self.say, self.edges, self.lock, self.quiet = config, say, {}, threading.Lock(), False
        self.tcp = socket.socket(); self.tcp.setsockopt(socket.SOL_SOCKET, getattr(socket, "SO_EXCLUSIVEADDRUSE", socket.SO_REUSEADDR), 1); self.tcp.bind(("0.0.0.0", config["port"])); self.tcp.listen(16)
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); self.udp.bind(("0.0.0.0", config["discovery_port"]))
        for f in (self.accept, self.answer_discovery): threading.Thread(target=f, daemon=True).start()

    def answer_discovery(self):
        while True:
            try:
                data, sender = self.udp.recvfrom(200)
                if data.startswith(b"TIDE where"): self.udp.sendto(b"TIDE cloud %d" % self.config["port"], sender)
            except OSError: time.sleep(0.2)                       # Windows reports earlier unreachable receivers here

    def accept(self):
        while True:
            try: s, address = self.tcp.accept()
            except OSError: time.sleep(0.2); continue
            threading.Thread(target=self.serve, args=(s, address[0]), daemon=True).start()

    def serve(self, s, ip):
        c = edge = None
        try:
            c = Connection(s, self.config["secret"], listener=True); hello = c.receive()
            if hello["version"] != VERSION: c.send(dict(type="refused", reason="different versions; copy the edge_server folder again")); return
            c.send(dict(type="welcome")); s.settimeout(None)
            with self.lock:
                new = hello["id"] not in self.edges
                if new: self.edges[hello["id"]] = Edge(hello)
                edge = self.edges[hello["id"]]; edge.update(hello)
            edge.attach(c, ip)
            if not self.quiet: self.say(f"edge server {edge.name} ({ip}) {'connected' if new else 'connected again'}: {edge.info['model'] or edge.info['machine']}, {edge.info['os']}")
            while True:
                m = c.receive(); q = edge.waiting.get(m.get("id"))
                if q: q.put(m)                                     # late answers to requests that are over are dropped
        except ERRORS as e:
            if edge is None: self.say(f"a connection from {ip} was rejected: {e}")
        finally:
            if edge and edge.detach(c) and not self.quiet: self.say(f"edge server {edge.name} disconnected")
            s.close()

    def online(self): return sorted((e for e in self.edges.values() if e.connected.is_set()), key=lambda e: (e.name, e.id))


def own_addresses():
    """IP addresses of this computer, for the message at the start."""
    found = set()
    try: found.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError: pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s: s.connect(("10.255.255.255", 1)); found.add(s.getsockname()[0])
    except OSError: pass
    return sorted(a for a in found if not a.startswith("127."))
