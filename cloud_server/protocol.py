"""Messages between the cloud server and the edge servers, and between edge servers, over plain TCP sockets.

This file is identical in cloud_server/ and edge_server/. It needs only the Python standard library.

One message = 4 bytes (length of the header) + 32 bytes (HMAC-SHA256) + header (JSON) + optional body (a file).
The HMAC uses the shared secret of config.json, a random session number and a counter. A message that was altered, repeated or
sent by somebody without the secret is rejected, and the connection is closed. The receiver of a body checks its SHA-256.
"""
import hashlib, hmac, json, os, socket, struct, threading, time

VERSION = 2
BLOCK = 1 << 16


class ProtocolError(Exception):
    pass


def keepalive(sock):
    """Notice a dead link within about 25 seconds, also while no message is sent."""
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1); sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for name, value in (("TCP_KEEPIDLE", 10), ("TCP_KEEPINTVL", 5), ("TCP_KEEPCNT", 3)):
        if hasattr(socket, name):
            try: sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, name), value)
            except OSError: pass


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


class Connection:
    """An authenticated connection. `listener` is True on the side that accepted it."""

    def __init__(self, sock, secret, listener, timeout=15):
        self.sock, self.lock, self.sent, self.received, self.bytes_out, self.bytes_in = sock, threading.Lock(), 0, 0, 0, 0
        keepalive(sock); sock.settimeout(timeout)
        if listener: session = os.urandom(16); sock.sendall(session)
        else: session = self._exact(16)
        key = lambda who: hmac.new(secret.encode(), session + who, hashlib.sha256).digest()
        self.key_out, self.key_in = (key(b"listener"), key(b"caller")) if listener else (key(b"caller"), key(b"listener"))

    def _exact(self, n):
        parts = []
        while n:
            b = self.sock.recv(min(n, BLOCK))
            if not b: raise ConnectionError("connection closed")
            parts.append(b); n -= len(b)
        return b"".join(parts)

    def send(self, message, path=None, size=0, mbit=None):
        """Send a message, and the file `path` as body. `mbit` limits the rate of the body (Mbit/s)."""
        with self.lock:
            if path is not None: message = dict(message, body=size)
            header = json.dumps(message).encode(); mac = hmac.new(self.key_out, struct.pack(">Q", self.sent) + header, hashlib.sha256).digest(); self.sent += 1
            self.sock.sendall(struct.pack(">I", len(header)) + mac + header); self.bytes_out += 36 + len(header) + size
            if path is None: return
            left, start, done = size, time.perf_counter(), 0; step = BLOCK if not mbit else max(2048, min(BLOCK, int(mbit * 125e3 * 0.02)))
            with open(path, "rb") as fh:
                while left:
                    b = fh.read(min(step, left))
                    if not b: raise ProtocolError("file is shorter than announced")
                    self.sock.sendall(b); left -= len(b); done += len(b)
                    if mbit:                                                      # 1 Mbit/s = 125000 bytes/s
                        wait = start + done / (mbit * 125e3) - time.perf_counter()
                        if wait > 0: time.sleep(wait)

    def receive(self):
        """Next message. If it has a body (`message["body"]` bytes), call receive_body right afterwards."""
        n = struct.unpack(">I", self._exact(4))[0]
        if n > 64 << 20: raise ProtocolError("header too long")
        mac, header = self._exact(32), self._exact(n)
        if not hmac.compare_digest(mac, hmac.new(self.key_in, struct.pack(">Q", self.received) + header, hashlib.sha256).digest()):
            raise ProtocolError("message is not authentic (is the secret the same in all config.json files?)")
        self.received += 1; self.bytes_in += 36 + n; return json.loads(header)

    def receive_body(self, size, path, stop_at=None):
        """Write the body to `path` and return its SHA-256. Raises TimeoutError at the time stop_at (time.perf_counter())."""
        h, left = hashlib.sha256(), size
        with open(path, "wb") as fh:
            while left:
                b = self.sock.recv(min(left, BLOCK))
                if not b: raise ConnectionError("connection closed")
                h.update(b); fh.write(b); left -= len(b)
                if stop_at is not None and time.perf_counter() > stop_at: raise TimeoutError("time limit reached")
        self.bytes_in += size; return h.hexdigest()

    def close(self):
        try: self.sock.shutdown(socket.SHUT_RDWR)
        except OSError: pass
        self.sock.close()


ERRORS = (OSError, ProtocolError, ValueError, KeyError)      # OSError includes ConnectionError and time-outs
