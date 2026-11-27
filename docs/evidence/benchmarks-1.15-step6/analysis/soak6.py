"""Step 6 soak analysis (written before the soak data existed; the stability rule below is predeclared).

  python3 soak6.py SUITE.xml OUTDIR [--minutes=60]

Throughput of a phase = its tokens / the sum of that phase's measured wall seconds (wall includes the GPU work).
Windows: every minute, the full run, minutes 1-20, 3-20, six ten-minute windows, the last two minutes.
Stability (predeclared, descriptive, this run only): the final 20 minutes are called stable if the last two ten-minute
windows differ by <= 3% for BOTH phases AND neither phase's per-minute series over minutes 41-60 shows a continuing
trend, defined as a Theil-Sen slope whose projection over 20 minutes exceeds 3% of that window's mean.
"""
import sys, os, csv, json, statistics as st, math, re, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import lines, raw, pct

def theil_sen(xs, ys):
    sl = [(ys[j] - ys[i]) / (xs[j] - xs[i]) for i in range(len(xs)) for j in range(i + 1, len(xs)) if xs[j] != xs[i]]
    return st.median(sl) if sl else float("nan")

def main():
    xml, out = sys.argv[1], sys.argv[2]
    minutes = int(([a.split("=")[1] for a in sys.argv[3:] if a.startswith("--minutes=")] or ["60"])[0])
    os.makedirs(out, exist_ok=True)
    ls = lines(xml)
    soak = raw(ls, "soak"); mem = raw(ls, "memory")
    total = [l for l in ls if l.startswith("block-sustained-total|")][0]
    by_min = collections.defaultdict(lambda: {"prefill512": [], "decode4096": []})
    cycles = collections.OrderedDict()
    for r in soak:
        m = int(r["minute"]); kind = r["kind"]
        g, e, w, el = float(r["gpu_us"]), float(r["encode_us"]), float(r["wall_us"]), float(r["elapsed_s"])
        by_min[m][kind].append((g, e, w))
        cycles.setdefault(int(r["cycle"]), el)
    tok = {"prefill512": 512, "decode4096": 1}
    def summarize(mins, label):
        res = {"window": label, "minutes": "%d-%d" % (min(mins), max(mins)) if mins else ""}
        for kind, name in (("prefill512", "prefill"), ("decode4096", "decode")):
            obs = [o for m in mins for o in by_min[m][kind]]
            if not obs:
                continue
            wall = sum(o[2] for o in obs) / 1e6
            res[name + "_n"] = len(obs)
            res[name + "_tok_s"] = tok[kind] * len(obs) / wall
            res[name + "_wall_p50_ms"] = pct([o[2] for o in obs], .5) / 1e3
            res[name + "_wall_p90_ms"] = pct([o[2] for o in obs], .9) / 1e3
            res[name + "_gpu_p50_ms"] = pct([o[0] for o in obs], .5) / 1e3
            res[name + "_gpu_p90_ms"] = pct([o[0] for o in obs], .9) / 1e3
            res[name + "_encode_p50_ms"] = pct([o[1] for o in obs], .5) / 1e3
            if kind == "decode4096":
                gap = [(o[2] - o[0]) / 1e3 for o in obs]
                res["decode_host_gap_p10_ms"], res["decode_host_gap_p50_ms"], res["decode_host_gap_p90_ms"] = pct(gap, .1), pct(gap, .5), pct(gap, .9)
        return res
    allm = sorted(by_min)
    rows = [summarize([m], "minute %d" % m) for m in allm]
    with open(os.path.join(out, "soak-minutes.csv"), "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("window", "minutes"), k))
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    full = [m for m in allm if m <= minutes]
    wins = [summarize(full, "full hour"), summarize([m for m in full if m <= 20], "minutes 1-20"), summarize([m for m in full if 3 <= m <= 20], "minutes 3-20")]
    for i in range(6):
        wins.append(summarize([m for m in full if 10 * i < m <= 10 * i + 10], "minutes %d-%d" % (10 * i + 1, 10 * i + 10)))
    wins.append(summarize([m for m in full if m > minutes - 2], "last two minutes"))
    with open(os.path.join(out, "soak-windows.csv"), "w", newline="") as f:
        keys = list(wins[0].keys())
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(wins)
    # stability
    w5, w6 = wins[-3], wins[-2]
    stab = {}
    for ph in ("prefill", "decode"):
        diff = (w6[ph + "_tok_s"] - w5[ph + "_tok_s"]) / w5[ph + "_tok_s"]
        last = [m for m in full if m > minutes - 20]
        ys = [summarize([m], "")[ph + "_tok_s"] for m in last]
        slope = theil_sen(last, ys)
        proj = slope * 20 / st.mean(ys)
        stab[ph] = dict(last_two_windows_change=diff, theil_sen_slope_tok_s_per_min=slope, projected_20min_change=proj,
                        windows_ok=abs(diff) <= 0.03, trend_ok=abs(proj) <= 0.03)
    stab["stable"] = all(stab[p]["windows_ok"] and stab[p]["trend_ok"] for p in ("prefill", "decode"))
    # integrity
    els = list(cycles.values())
    gaps = [b - a for a, b in zip(els, els[1:])]
    integ = dict(cycles=len(cycles), total_line=total, max_cycle_gap_s=max(gaps) if gaps else None, median_cycle_s=st.median(gaps) if gaps else None,
                 gaps_over_5s=sum(g > 5 for g in gaps), minutes_present=len(allm),
                 memory_used_bytes=sorted({r["used_bytes"] for r in mem}), memory_reserved_bytes=sorted({r["reserved_bytes"] for r in mem}),
                 memory_high_water=max(int(r["sampled_max_used_bytes"]) for r in mem), memory_samples=len(mem))
    tot = re.search(r"cycles=(\d+)\|prefill tokens=(\d+) wall=([\d.]+)s tok/s=([\d.]+)\|decode tokens=(\d+) wall=([\d.]+)s tok/s=([\d.]+)", total)
    integ["reconciled"] = tot is not None and int(tot.group(1)) == len(cycles) and int(tot.group(2)) == 512 * len(cycles) and int(tot.group(5)) == 32 * len(cycles)
    json.dump(dict(stability=stab, integrity=integ), open(os.path.join(out, "soak-checks.json"), "w"), indent=1)
    with open(os.path.join(out, "soak-memory.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mem[0].keys())); w.writeheader(); w.writerows(mem)
    for x in wins: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items() if k in ("window", "prefill_tok_s", "decode_tok_s", "decode_host_gap_p50_ms")})
    print(json.dumps(stab, indent=1)); print({k: v for k, v in integ.items() if k != "total_line"})

if __name__ == "__main__":
    main()
