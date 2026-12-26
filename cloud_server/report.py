"""Summary of a result folder, computed only from its files.   python report.py results/run_...   repeats it."""
import csv, json, math, os, sys


def rows(folder, name):
    p = os.path.join(folder, name + ".csv")
    if not os.path.exists(p): return []
    with open(p, encoding="utf-8", newline="") as fh: return list(csv.DictReader(fh))


def median(x): x = sorted(x); n = len(x); return (x[n // 2] + x[(n - 1) // 2]) / 2 if n else float("nan")


def wilson(k, n, z=1.96):
    """95% confidence interval of a share."""
    if not n: return [0.0, 1.0]
    p = k / n; m = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n); return [max(m - h, 0.0), min(m + h, 1.0)]


def summarise(folder):
    with open(os.path.join(folder, "run_info.json"), encoding="utf-8") as fh: info = json.load(fh)
    S = dict(status=info["status"], content=info.get("content"), deadline_s=info.get("deadline_s"), loads={}, rounds={}); L, R = rows(folder, "loads"), rows(folder, "rounds"); f = float
    for c in dict.fromkeys(r["condition"] for r in L):
        x = [r for r in L if r["condition"] == c]; D = f(x[0]["deadline_s"]); yes = [f(r["predicted_s"]) <= D for r in x]; safe = [f(r["predicted_safe_s"]) <= D for r in x]; ok = [r["in_time"] == "1" for r in x]
        q = sorted(f(r["transfer_s"]) / f(r["predicted_s"]) for r in x if r["complete"] == "1" and 0.02 * D < f(r["predicted_s"]) < math.inf)
        S["loads"][c] = dict(n=len(x), correct=sum(a == b for a, b in zip(yes, ok)), predicted_in_time=sum(yes), late_or_failed=sum(a and not b for a, b in zip(yes, ok)), safe_in_time=sum(safe), safe_late_or_failed=sum(a and not b for a, b in zip(safe, ok)), no_intact_copy=sum(math.isinf(f(r["predicted_s"])) for r in x),
                             measured_over_predicted=dict(n=len(q), median=median(q), low=q[int(.05 * len(q))], high=q[min(int(.95 * len(q)), len(q) - 1)]) if q else None, median_transfer_s=median([f(r["transfer_s"]) for r in x if r["complete"] == "1" and f(r["transfer_s"]) > 0]))
    for p, c in dict.fromkeys((r["policy"], r["condition"]) for r in R):
        x = [r for r in R if (r["policy"], r["condition"]) == (p, c)]; n = len(x); S["rounds"].setdefault(p, {})[c] = dict(n=n, **{v: dict(count=sum(r["verdict"] == v for r in x), share=sum(r["verdict"] == v for r in x) / n, ci95=wilson(sum(r["verdict"] == v for r in x), n)) for v in ("damage", "unresolved", "certified")},
            mean_device_s=sum(f(r["device_s"]) for r in x) / n, **{"median_" + k: median([f(r[k]) for r in x]) for k in ("device_s", "busiest_s", "challenge_s", "cloud_hash_s", "end_to_end_s", "traffic_bytes")})
    T = [json.loads(r["s_per_mb"]) for r in rows(folder, "states") if r["phase"] == "test"]; P = info.get("plans", {}); S["states"] = {}
    if T and P:
        with open(os.path.join(folder, "fleet.json"), encoding="utf-8") as fh: F = json.load(fh)
        H, D, pairs = info["planned_links"]["delay_s"], info["deadline_s"], [(j, i) for j, L in enumerate(F["instance_needs"]) for i in L]
        for name, p in P.items():                                                            # demand whose witness would be late, for every state recorded during the rounds
            late = []
            for W in T:
                t = [0.0] * len(F["instances"])
                for (j, i), a in zip(pairs, p["witness"]):
                    v, n = F["replicas"][a[0]], F["needs"][i]["node"]
                    if v["node"] != n: t[j] += W[v["node"]][n] * v["mb"] + H[v["node"]][n]
                late.append(sum(x["demand"] for x, y in zip(F["instances"], t) if y > D))
            S["states"][name] = dict(n=len(T), margin_factor=p["margin_factor"], reserve=p["reserve"], covered=sum(x <= p["reserve"] + 1e-9 for x in late) / len(T), mean_late=sum(late) / len(T), max_late=max(late))
    return S


def write(folder):
    S = summarise(folder); T = []; add = T.append
    with open(os.path.join(folder, "summary.json"), "w", encoding="utf-8") as fh: json.dump(S, fh, indent=1)
    if S["loads"]: add("Loading images: predicted and measured")
    for c, x in S["loads"].items():
        q = x["measured_over_predicted"]; add(f"  {c}: {x['correct']} of {x['n']} predictions correct, {x['late_or_failed']} of {x['predicted_in_time']} predicted in time were not; with safety factor {x['safe_late_or_failed']} of {x['safe_in_time']}" + (f"; measured / predicted time {q['median']:.2f} ({q['low']:.2f} to {q['high']:.2f})" if q else ""))
    if S["rounds"]: add("Verification rounds (shares in %, medians in s)"); add(f"  {'policy':<17}{'condition':<28}{'n':>5}{'damage':>8}{'unres.':>8}{'cert.':>8}{'device':>9}{'busiest':>9}{'latency':>9}{'cloud':>8}")
    order = ["intact", "intact, connection losses", "damaged", "damaged, connection losses"]
    for p, C in sorted(S["rounds"].items()):
        for c, x in sorted(C.items(), key=lambda t: order.index(t[0])): add(f"  {p:<17}{c:<28}{x['n']:>5}" + "".join(f"{100 * x[v]['share']:>8.1f}" for v in ("damage", "unresolved", "certified")) + f"{x['median_device_s']:>9.2f}{x['median_busiest_s']:>9.2f}{x['median_end_to_end_s']:>9.2f}{x['median_cloud_hash_s']:>8.2f}")
    if S["states"]: add("Links recorded during the rounds: is the reserve large enough?")
    for n, x in S["states"].items(): add(f"  {n}: covered in {100 * x['covered']:.0f}% of {x['n']} states; demand with a late witness on average {100 * x['mean_late']:.1f}%, reserve {100 * x['reserve']:.1f}%")
    text = "\n".join(T)
    with open(os.path.join(folder, "summary.txt"), "w", encoding="utf-8") as fh: fh.write(text + "\n")
    return text


if __name__ == "__main__": print(write(sys.argv[1]))
