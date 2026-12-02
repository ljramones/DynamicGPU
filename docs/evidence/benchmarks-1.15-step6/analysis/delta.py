"""Step 5 published verdicts vs the corrected scorer: python3 delta.py OLD.csv NEW.csv OUT.csv"""
import csv, sys, collections
old = list(csv.DictReader(open(sys.argv[1]))); new = list(csv.DictReader(open(sys.argv[2])))
def k(r): return (r["backend"], r["section"], r["format"], str(r["block"]), str(r["n"]), str(r["k"]), r["output"], r["epilogue"], str(r["m"]), str(r["seed"]))
o = {}
for r in old:
    assert k(r) not in o, k(r); o[k(r)] = r
n = {}
for r in new:
    assert k(r) not in n, k(r); n[k(r)] = r
assert set(o) == set(n), (len(set(o) - set(n)), len(set(n) - set(o)))
moves = collections.Counter(); out = []
for key in o:
    a, b = o[key]["verdict"], n[key]["verdict"]
    moves[(a, b)] += 1
    if a != b:
        out.append(dict(zip(["backend","section","format","block","n","k","output","epilogue","m","seed"], key), old_verdict=a, new_verdict=b,
            comparator=n[key]["comparator"], ratio_vs_comparator=round(float(n[key]["ratio_vs_comparator"]),4), wins_vs_comparator=n[key]["wins_vs_comparator"],
            ratio_vs_auto=round(float(n[key]["ratio_vs_auto"]),4), wins_vs_auto=n[key]["wins_vs_auto"]))
with open(sys.argv[3], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys()) if out else ["none"]); w.writeheader(); w.writerows(out)
print(len(o), "cases;", dict(moves))
for r in out: print(r)
