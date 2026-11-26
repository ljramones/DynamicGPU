import sys, collections
sys.path.insert(0, sys.argv[0].rsplit("/",1)[0]); from common import *
ls = lines(sys.argv[1])
rows = raw(ls, "soak")
def agg(rs, kind, tokens_each):
    x = [r for r in rs if r["kind"] == kind]
    if not x: return None
    w = [float(r["wall_us"]) / 1e3 for r in x]; g = [float(r["gpu_us"]) / 1e3 for r in x]
    return dict(n=len(x), tok_s=tokens_each * len(x) / (sum(w) / 1e3), p50=pct(w, .5), p90=pct(w, .9), gpu50=pct(g, .5))
print("| Window | Cycles | Prefill tok/s (total tokens / total wall) | Prefill wall p50 / p90 ms | Decode tok/s | Decode wall p50 / p90 ms | Decode GPU p50 ms |")
for name, lo, hi in (("minutes 1–2", 1, 2), ("minutes 3–20", 3, 20), ("all 20", 1, 20)):
    rs = [r for r in rows if lo <= int(r["minute"]) <= hi]
    p = agg(rs, "prefill512", 512); d = agg(rs, "decode4096", 1)
    if p and d:
        cycles = len({r["cycle"] for r in rs})
        print(f"| {name} | {cycles} | {p['tok_s']:.1f} | {p['p50']:.1f} / {p['p90']:.1f} | {d['tok_s']:.2f} | {d['p50']:.3f} / {d['p90']:.3f} | {d['gpu50']:.3f} |")
print("\n| Minute | Cycles | Prefill tok/s | Decode tok/s | Prefill p50 ms | Decode p50 ms |")
per = []
for mnt in sorted({int(r["minute"]) for r in rows}):
    rs = [r for r in rows if int(r["minute"]) == mnt]
    p = agg(rs, "prefill512", 512); d = agg(rs, "decode4096", 1)
    per.append((mnt, p, d))
    print(f"| {mnt} | {p['n']} | {p['tok_s']:.1f} | {d['tok_s']:.2f} | {p['p50']:.1f} | {d['p50']:.3f} |")
ps = [p["tok_s"] for _, p, _ in per]; ds = [d["tok_s"] for _, _, d in per]
print(f"\nper-minute range: prefill {min(ps):.1f}–{max(ps):.1f} tok/s, decode {min(ds):.2f}–{max(ds):.2f} tok/s")
mem = raw(ls, "memory")
print("\n| Sample | Elapsed s | Used MiB | Reserved MiB | Blocks | Allocations | Driver block allocations | Device usage MiB | Sampled max used MiB | Sampled max reserved MiB |")
for r in mem:
    mb = lambda k: f"{int(r[k]) / 2**20:.1f}" if int(r[k]) >= 0 else "unavailable"
    print(f"| {r['label']} | {float(r['elapsed_s']):.0f} | {mb('used_bytes')} | {mb('reserved_bytes')} | {r['blocks']} | {r['allocations']} | {r['block_allocations']} | {mb('device_usage_bytes')} | {mb('sampled_max_used_bytes')} | {mb('sampled_max_reserved_bytes')} |")
for l in ls:
    if l.startswith("block-sustained-total|") or l.startswith("block-selected|"): print(l)
