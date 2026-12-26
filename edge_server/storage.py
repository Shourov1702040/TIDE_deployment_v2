"""Local storage of an edge server: layers, hashes, damage for the experiment, and measurements."""
import hashlib, os, platform, re, shutil, socket, time

CHUNK = 1 << 20
NAME = re.compile(r"^[0-9a-z]{1,64}$")          # layer names; nothing else may reach the file system


def sync(fh):
    fh.flush(); os.fsync(fh.fileno())


class Storage:
    def __init__(self, folder):
        self.folder = os.path.join(folder, "layers"); self.temp = os.path.join(folder, "temp")
        for d in (self.folder, self.temp): os.makedirs(d, exist_ok=True)

    def path(self, name):
        if not NAME.match(name): raise ValueError("invalid layer name")
        return os.path.join(self.folder, name)

    def digest(self, name, prefix=b""):
        """SHA-256(prefix + content), read from the storage device and not from memory. None if the file does not exist."""
        h = hashlib.sha256(prefix)
        try:
            with open(self.path(name), "rb", buffering=0) as fh:
                if hasattr(os, "posix_fadvise"): os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                for block in iter(lambda: fh.read(CHUNK), b""): h.update(block)
        except FileNotFoundError: return None
        return h.hexdigest()

    def prove(self, nonce, names):
        """Answer to a challenge: SHA-256(nonce + name + content) for every layer. None = the file is missing."""
        t = time.perf_counter(); tags = {n: self.digest(n, nonce + n.encode()) for n in names}
        return dict(tags=tags, seconds=time.perf_counter() - t)

    def hash_times(self, names, repeats):
        """Time for reading and hashing every layer (seconds, one list per layer)."""
        out = {n: [] for n in names}
        for _ in range(repeats):
            for n in names: t = time.perf_counter(); self.digest(n); out[n].append(time.perf_counter() - t)
        return out

    def missing(self, wanted):
        """Remove everything that does not belong to the experiment and return the layers that still have to be sent."""
        self.restore()
        for n in os.listdir(self.folder):
            if n not in wanted: os.remove(os.path.join(self.folder, n))
        return [n for n, sha in wanted.items() if not os.path.exists(self.path(n)) or self.digest(n) != sha]

    def commit(self, temp, name):
        with open(temp, "rb+") as fh: sync(fh)
        os.replace(temp, self.path(name))

    def damage(self, name, how):
        """delete: remove the file. truncate: drop the last byte. flip: change one bit. The intact file is kept as <name>~."""
        p = self.path(name)
        if not os.path.exists(p + "~"): os.replace(p, p + "~")
        if how == "delete": return
        shutil.copyfile(p + "~", p)
        with open(p, "rb+") as fh:
            size = os.path.getsize(p)
            if how == "truncate": fh.truncate(max(size - 1, 0))
            else: fh.seek(size // 2); b = fh.read(1); fh.seek(size // 2); fh.write(bytes([b[0] ^ 1]))
            sync(fh)

    def restore(self):
        for n in os.listdir(self.folder):
            if n.endswith("~"): os.replace(os.path.join(self.folder, n), os.path.join(self.folder, n[:-1]))

    def random_file(self, name, size):
        """File for the link measurement."""
        p = os.path.join(self.temp, name)
        if not os.path.exists(p) or os.path.getsize(p) != size:
            with open(p, "wb") as fh:
                left = size
                while left: b = os.urandom(min(left, CHUNK)); fh.write(b); left -= len(b)
                sync(fh)
        return p

    def clean(self):
        for d in (self.folder, self.temp):
            for n in os.listdir(d): os.remove(os.path.join(d, n))


def read(path):
    try:
        with open(path) as fh: return fh.read().strip("\0\n ")
    except OSError: return ""


def temperature():
    t = read("/sys/class/thermal/thermal_zone0/temp"); return int(t) / 1000 if t.lstrip("-").isdigit() else None


def signal():
    """Wi-Fi signal strength in dBm, if the system reports it."""
    for l in read("/proc/net/wireless").splitlines()[2:]:
        x = l.split()
        try: return float(x[3].rstrip("."))
        except (IndexError, ValueError): pass
    return None


def describe(folder):
    """What the paper has to report about the device. Nothing personal is collected."""
    osr = dict(l.split("=", 1) for l in read("/etc/os-release").splitlines() if "=" in l); mem = re.search(r"MemTotal:\s+(\d+)", read("/proc/meminfo")); best = ("", "", "")
    for l in read("/proc/mounts").splitlines():
        dev, mount, fs = l.split()[:3]
        if os.path.abspath(folder).startswith(mount) and len(mount) > len(best[1]): best = (dev, mount, fs)
    wireless = [n for n in (os.listdir("/sys/class/net") if os.path.isdir("/sys/class/net") else []) if os.path.isdir(f"/sys/class/net/{n}/wireless") and read(f"/sys/class/net/{n}/operstate") == "up"]
    wired = [n for n in (os.listdir("/sys/class/net") if os.path.isdir("/sys/class/net") else []) if n.startswith(("eth", "en")) and read(f"/sys/class/net/{n}/operstate") == "up"]
    return dict(host=socket.gethostname(), model=read("/proc/device-tree/model"), machine=platform.machine(), cores=os.cpu_count(), memory_mb=int(mem[1]) // 1024 if mem else None, os=osr.get("PRETTY_NAME", platform.platform()).strip('"'), kernel=platform.release(),
                python=platform.python_version(), storage_device=best[0], file_system=best[2], free_mb=shutil.disk_usage(folder).free // 10 ** 6, wireless_up=wireless, wired_up=wired, temperature=temperature(), signal_dbm=signal(),
                governor=read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"), can_drop_cache=hasattr(os, "posix_fadvise"))
