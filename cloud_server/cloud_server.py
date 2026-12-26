#!/usr/bin/env python3
"""TIDE cloud server. Start it first:   START_CLOUD.bat   (or: python cloud_server.py)

Then start edge_server.py on every edge device. They connect by themselves. Type a command:

  start    run the full experiment; results go to the folder results/
  quick    short test of the whole procedure (a few minutes)
  status   show the connected edge servers
  clean    delete the layers of the experiment on the edge servers
  exit     stop
"""
import copy, json, os, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
try: import numpy, scipy                                                                      # noqa
except ImportError: sys.exit("numpy and scipy are missing. Start with START_CLOUD.bat, or run: python -m pip install -r requirements.txt")
from edges import EdgeError, Registry, own_addresses
from experiment import Experiment, RELEASE

QUICK = dict(images_per_run=8, max_image_mb=40, rounds=10, full_scans=2, loads=8, loss_rounds=5, states_select=20, states_calibrate=19, state_mb=2, answer_limit_s=6, outage_mean_s=4)


class Log:
    """Prints messages and keeps them for the result folder."""
    file = None

    def __call__(self, text):
        line = time.strftime("%H:%M:%S  ") + text; print(line, flush=True)
        if self.file: self.file.write(line + "\n"); self.file.flush()


def status(registry, say):
    online = registry.online(); say(f"{len(online)} edge server(s) connected" + ("" if online else ". Start edge_server.py on the edge devices."))
    for e in online: say(f"  {e.name}  {e.ip}  {e.info['model'] or e.info['machine']}  {e.info['os']}  free space {e.info['free_mb'] / 1000:.1f} GB  " + ("Wi-Fi" if e.info["wireless_up"] and not e.info["wired_up"] else "cable" if e.info["wired_up"] and not e.info["wireless_up"] else "Wi-Fi and cable" if e.info["wired_up"] else ""))
    return online


def run(registry, config, say, quick):
    online = status(registry, say)
    if len(online) < 2: say("The experiment needs at least two edge servers, because they load layers from each other."); return
    config = copy.deepcopy(config)
    if quick: config.update(QUICK)
    folder = os.path.join(HERE, "results", time.strftime("run_%Y-%m-%d_%H-%M-%S") + ("_quick" if quick else "")); os.makedirs(folder); registry.quiet = True
    with open(os.path.join(folder, "log.txt"), "w", encoding="utf-8") as fh:
        say.file = fh; x = Experiment(online, config, folder, say, quick)
        try: x.run()
        except KeyboardInterrupt: say("Stopped by Ctrl+C. The results so far are kept."); x.finish("stopped")
        except EdgeError as e: say(f"THE RUN STOPPED: {e}"); say("The results so far are kept. Check the device and its network, then type start again."); x.finish(f"edge error: {e}")
        except Exception as e: say(f"THE RUN STOPPED because of an error: {type(e).__name__}: {e}"); fh.write(traceback.format_exc()); x.finish(f"error: {e}")
        finally: say.file = None; registry.quiet = False


def main():
    with open(os.path.join(HERE, "config.json"), encoding="utf-8") as fh: config = json.load(fh)
    say = Log(); print(__doc__)
    try: registry = Registry(config, say)
    except OSError as e: sys.exit(f"Port {config['port']} or {config['discovery_port']} cannot be used ({e}). Is the cloud server already running?")
    say(f"cloud server, version {RELEASE}, is ready. IP address of this computer: " + (", ".join(own_addresses()) or "unknown")); say("waiting for edge servers ...")
    while True:
        try: command = input().strip().lower()
        except EOFError: return
        except KeyboardInterrupt: return
        if command in ("exit", "quit", "stop"): return
        elif command in ("start", "quick"): run(registry, config, say, command == "quick"); say("ready for the next command")
        elif command == "status": status(registry, say)
        elif command == "clean":
            for e in registry.online():
                try: e.do("clean"); say(f"{e.name}: deleted")
                except EdgeError as x: say(str(x))
        elif command: print("commands: start, quick, status, clean, exit")


if __name__ == "__main__": main()
