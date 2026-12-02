"""Step 6 routing scorer (corrects the Step 5 analyzer, plan section 1).

Reads raw-product records from the exported CSV (optionally gzipped) or from surefire XML/Maven logs. For every unique
(run, backend, section/role, seed, m, n, k, output, epilogue, format, block) it requires a complete set of paired rounds,
picks ONE existing comparator (the legal non-direct arm with the lowest median wall time; ties broken by the fixed
order AUTO, TILED, SKINNY, then name, and recorded), and uses that same arm for both the median paired direct/comparator
wall ratio and the paired direct win count. Rule (12 rounds): direct at ratio <= 0.95 with >= 10 wins; keep at ratio
>= 1.05 with <= 2 wins; otherwise inconclusive. Direct/AUTO columns are kept separately.

  python3 route6.py [--rounds=12] [--direct-arm=direct] [--out=matrix.csv] FILE...   (FILE: .csv, .csv.gz, .xml, .log)
  python3 route6.py --selftest
"""
import collections, csv, gzip, io, math, statistics as st, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TIE_ORDER = ["AUTO", "TILED", "SKINNY"]
FIELDS = ["run", "backend", "section", "format", "block", "n", "k", "output", "epilogue", "m", "seed", "rounds",
          "comparator", "comparator_tie", "ratio_vs_comparator", "p10_vs_comparator", "p90_vs_comparator", "wins_vs_comparator",
          "gpu_ratio_vs_comparator", "ratio_vs_auto", "wins_vs_auto", "auto", "direct", "comparator_algorithm",
          "auto_wall_us", "comparator_wall_us", "direct_wall_us", "verdict"]


def pct(x, q):
    x = sorted(x); at = q * (len(x) - 1); lo, hi = math.floor(at), math.ceil(at)
    return x[lo] + (x[hi] - x[lo]) * (at - lo)


def read(path):
    """raw-product rows as dicts, from CSV(.gz) or from XML/log raw-product lines."""
    if path.endswith((".csv", ".csv.gz")):
        f = gzip.open(path, "rt") if path.endswith(".gz") else open(path, newline="")
        with f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r.setdefault("run", r.get("stage", path))
        return rows
    from common import lines, raw
    rows = raw(lines(path), "product")
    for r in rows:
        r["run"] = os.path.basename(os.path.dirname(os.path.abspath(path))) or path
    return rows


def score(rows, rounds_required=12, direct_arm="direct", sections=("route",)):
    cases = collections.OrderedDict()
    for r in rows:
        if not r["section"].startswith(sections):
            continue
        key = (r["run"], r["backend"], r["section"], r["format"], r["block"], int(r["n"]), int(r["k"]), r["output"], r["epilogue"],
               int(r["m"]), r["seed"])
        rd = cases.setdefault(key, collections.defaultdict(dict))[int(r["round"])]
        if r["arm"] in rd:
            raise ValueError("duplicate arm in round: %s %s" % (key, r["arm"]))
        rd[r["arm"]] = (float(r["wall_us"]), float(r["gpu_us"]), r["algorithm"])
    out = []
    for key, rounds in cases.items():
        arms = set().union(*[set(rd) for rd in rounds.values()])
        if direct_arm not in arms or "AUTO" not in arms:
            raise ValueError("case without direct or AUTO: %s" % (key,))
        complete = sorted(rounds) == list(range(rounds_required)) and all(set(rd) == arms for rd in rounds.values())
        if not complete:
            raise ValueError("incomplete paired rounds: %s rounds=%s arms=%s" % (key, sorted(rounds), sorted(arms)))
        rr = [rounds[i] for i in range(rounds_required)]
        meds = {a: st.median([rd[a][0] for rd in rr]) for a in arms if a != direct_arm}
        lo = min(meds.values())
        tied = sorted([a for a, v in meds.items() if v == lo], key=lambda a: (TIE_ORDER.index(a) if a in TIE_ORDER else 99, a))
        comp = tied[0]
        ratios = [rd[direct_arm][0] / rd[comp][0] for rd in rr]
        wins = sum(rd[direct_arm][0] < rd[comp][0] for rd in rr)
        aratios = [rd[direct_arm][0] / rd["AUTO"][0] for rd in rr]
        awins = sum(rd[direct_arm][0] < rd["AUTO"][0] for rd in rr)
        ratio = st.median(ratios)
        n = rounds_required
        need = round(10 * n / 12)
        verdict = "direct" if ratio <= 0.95 and wins >= need else ("keep" if ratio >= 1.05 and wins <= n - need else "inconclusive")
        out.append(dict(run=key[0], backend=key[1], section=key[2], format=key[3], block=int(key[4]), n=key[5], k=key[6], output=key[7],
                        epilogue=key[8], m=key[9], seed=key[10], rounds=n, comparator=comp, comparator_tie="|".join(tied) if len(tied) > 1 else "",
                        ratio_vs_comparator=ratio, p10_vs_comparator=pct(ratios, .1), p90_vs_comparator=pct(ratios, .9), wins_vs_comparator=wins,
                        gpu_ratio_vs_comparator=st.median([rd[direct_arm][1] / rd[comp][1] for rd in rr]),
                        ratio_vs_auto=st.median(aratios), wins_vs_auto=awins, auto=rr[0]["AUTO"][2], direct=rr[0][direct_arm][2],
                        comparator_algorithm=rr[0][comp][2], auto_wall_us=st.median([rd["AUTO"][0] for rd in rr]), comparator_wall_us=meds[comp],
                        direct_wall_us=st.median([rd[direct_arm][0] for rd in rr]), verdict=verdict))
    return out


def write(res, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(res)


def selftest():
    # direct beats AUTO in every round but loses to forced SKINNY in every round: the verdict must be keep, not direct
    rows = []
    for rnd in range(12):
        for arm, wall in (("AUTO", 300.0 + rnd), ("SKINNY", 100.0 + rnd), ("TILED", 320.0), ("direct", 200.0 + rnd)):
            rows.append(dict(run="t", backend="METAL", section="route:kv", format="Q6K", block="256", n="1024", k="4096", output="FP16",
                             epilogue="NONE", m="15", seed="1", round=str(rnd), arm=arm, wall_us=str(wall), gpu_us=str(wall), algorithm=arm))
    res = score(rows)
    assert len(res) == 1 and res[0]["comparator"] == "SKINNY" and res[0]["wins_vs_comparator"] == 0 and res[0]["wins_vs_auto"] == 12, res
    assert res[0]["verdict"] == "keep", res[0]["verdict"]
    # a tie resolves to AUTO and is recorded
    rows2 = [dict(r, arm=("TILED" if r["arm"] == "SKINNY" else r["arm"]), wall_us=(r["wall_us"] if r["arm"] != "SKINNY" else str(300.0 + int(r["round"]))))
             for r in rows if r["arm"] != "TILED"]
    res2 = score(rows2)
    assert res2[0]["comparator"] == "AUTO" and res2[0]["comparator_tie"] == "AUTO|TILED", res2
    assert res2[0]["verdict"] == "direct"
    # an incomplete case is rejected
    try:
        score(rows[:-1]); raise AssertionError("incomplete accepted")
    except ValueError:
        pass
    print("route6 selftest OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest(); sys.exit(0)
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    rows = [r for f in files for r in read(f)]
    res = score(rows, int(opts.get("rounds", 12)), opts.get("direct-arm", "direct"))
    write(res, opts.get("out", "/dev/stdout"))
    print("cases", len(res), collections.Counter(r["verdict"] for r in res), file=sys.stderr)
