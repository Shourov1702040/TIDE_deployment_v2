#!/usr/bin/env python3
"""TIDE edge server. Start it on every Raspberry Pi:      python3 edge_server.py

It finds the cloud server in the local network, connects to it, and carries out what the cloud server asks for. If the
connection breaks, it connects again. Only the Python standard library is needed (Python 3.7 or newer).

  python3 edge_server.py --cloud 192.168.1.10     if the cloud server is not found automatically
"""
import argparse, json, os, socket, sys, time, uuid
from protocol import Connection, ERRORS, ProtocolError, VERSION
from peer import PeerServer, load_image, measure_link
from storage import Storage, describe, signal, temperature

HERE = os.path.dirname(os.path.abspath(__file__))


def say(text): print(time.strftime("%H:%M:%S  ") + text, flush=True)


class Outage(Exception):
    """The cloud server asked for a simulated loss of the connection."""


class EdgeServer:
    def __init__(self, a, config):
        self.a, self.config, self.secret = a, config, config["secret"]; os.makedirs(a.store, exist_ok=True); self.storage = Storage(a.store); f = os.path.join(a.store, "edge_id.txt")
        if not os.path.exists(f):
            with open(f, "w") as fh: fh.write(uuid.uuid4().hex[:12])
        with open(f) as fh: self.id = fh.read().strip()
        try: self.peer = PeerServer(self.storage, self.secret, a.peer_port)
        except OSError: sys.exit(f"Port {a.peer_port} is in use. Is another edge server running on this device? (stop it, or use --peer-port)")
        self.address = (a.cloud, config["port"]) if a.cloud else None

    # ---- connection ----
    def discover(self):
        """Ask the local network where the cloud server is."""
        tries = 0
        while True:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1); s.settimeout(1.5)
                for target in ("255.255.255.255", "127.0.0.1"):
                    try: s.sendto(b"TIDE where is the cloud server?", (target, self.config["discovery_port"]))
                    except OSError: pass
                try:
                    data, sender = s.recvfrom(200)
                    if data.startswith(b"TIDE cloud "): return sender[0], int(data.split()[2])
                except (OSError, ValueError): pass
            tries += 1
            if tries % 10 == 3: say("still searching for the cloud server. Is it running, and in the same network? Otherwise: python3 edge_server.py --cloud <IP address>")
            time.sleep(1)

    def run(self):
        wait = 1
        while True:
            found = self.address or self.discover()
            try:
                with socket.create_connection(found, timeout=10) as s:
                    c = Connection(s, self.secret, listener=False)
                    c.send(dict(type="hello", version=VERSION, id=self.id, name=self.a.name, peer_port=self.peer.port, info=describe(self.a.store)))
                    try: m = c.receive()
                    except ConnectionError: raise ConnectionError("the cloud server closed the connection. Is \"secret\" the same in both config.json files?")
                    if m["type"] != "welcome": say("the cloud server refused the connection: " + m.get("reason", "")); time.sleep(5); continue
                    say(f"connected to the cloud server {found[0]}:{found[1]} as {self.a.name}"); self.address = found; wait = 1; s.settimeout(None); self.serve(c)
            except Outage as e: say(f"connection lost on purpose for {e.args[0]:.1f} s (part of the experiment)"); time.sleep(e.args[0])
            except ERRORS as e:
                say(f"no connection to {found[0]}: {e}. Trying again ..."); time.sleep(wait); wait = min(wait * 2, 5)
                if not self.a.cloud and wait >= 4: self.address = None                                   # the address may have changed: search again

    def serve(self, c):
        while True:
            m = c.receive(); kind = m["type"]
            if kind == "prove" and m.get("outage_s"): c.close(); raise Outage(m["outage_s"])
            try: reply = getattr(self, "do_" + kind)(m, c)
            except (ConnectionError, ProtocolError): raise
            except Exception as e: reply = dict(error=f"{type(e).__name__}: {e}")
            c.send(dict(reply or {}, type="reply", id=m["id"]))

    # ---- requests of the cloud server ----
    def do_ping(self, m, c): return dict(temperature=temperature())

    def do_describe(self, m, c): return dict(info=describe(self.a.store))

    def do_prove(self, m, c): return dict(self.storage.prove(bytes.fromhex(m["nonce"]), m["layers"]), temperature=temperature())

    def do_missing(self, m, c): return dict(missing=self.storage.missing(m["layers"]))

    def do_store(self, m, c):
        temp = os.path.join(self.storage.temp, "store"); sha = c.receive_body(m["body"], temp)
        if sha != m["sha256"]: return dict(error="layer arrived damaged")
        self.storage.commit(temp, m["name"])

    def do_hash_times(self, m, c): return dict(times=self.storage.hash_times(m["layers"], m["repeats"]))

    def do_link(self, m, c): return dict(rows=measure_link(self.storage, self.secret, self.id, m["address"], m["sizes"], m["repeats"]), signal_dbm=signal())

    def do_rates(self, m, c): self.peer.rates = m["rates"]

    def do_damage(self, m, c):
        for name, how in m["files"]: self.storage.damage(name, how)

    def do_restore(self, m, c): self.storage.restore()

    def do_load(self, m, c): return load_image(self.storage, self.secret, self.id, m["layers"], m["deadline"], m["give_up"])

    def do_clean(self, m, c): self.storage.clean(); say("all layers of the experiment were deleted")

    def do_say(self, m, c): say(m["text"])


if __name__ == "__main__":
    with open(os.path.join(HERE, "config.json")) as fh: config = json.load(fh)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cloud", default=config.get("cloud_ip", ""), help="IP address of the cloud server (default: search)")
    ap.add_argument("--name", default=socket.gethostname(), help="name shown on the cloud server"); ap.add_argument("--store", default=os.path.join(HERE, "store"), help="folder for the layers")
    ap.add_argument("--peer-port", type=int, default=config["peer_port"], help="port on which other edge servers fetch layers")
    e = EdgeServer(ap.parse_args(), config); say(f"edge server {e.a.name} is ready (layer exchange on port {e.peer.port}). Stop with Ctrl+C")
    try: e.run()
    except KeyboardInterrupt: print("\nstopped")
