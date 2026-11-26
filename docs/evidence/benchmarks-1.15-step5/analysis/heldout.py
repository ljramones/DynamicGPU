import sys,collections,json
sys.path.insert(0,sys.argv[0].rsplit("/",1)[0]); from common import *
out=[]
for f in sys.argv[1:]:
    rows=[r for r in raw(lines(f),"product") if r["section"]=="heldout"]
    cases=collections.OrderedDict()
    for r in rows:
        cases.setdefault((r["backend"],int(r["m"]),int(r["n"]),int(r["k"]),r["layout"]),collections.defaultdict(list))[r["arm"]].append(r)
    for key,arms in cases.items():
        g={a:med([float(x["gpu_us"]) for x in v]) for a,v in arms.items()}
        w={a:med([float(x["wall_us"]) for x in v]) for a,v in arms.items()}
        sel=arms["AUTO"][0]["algorithm"]; forced={a:v for a,v in g.items() if a!="AUTO"}
        best=min(forced,key=forced.get); wbest=min((v for a,v in w.items() if a!="AUTO"))
        out.append(dict(backend=key[0],m=key[1],n=key[2],k=key[3],layout=key[4],groups=None,auto=sel,best=best,
            auto_gpu=g["AUTO"],best_gpu=forced[best],regret=g["AUTO"]/forced[best],wall_regret=w["AUTO"]/wbest,
            same=g["AUTO"]/forced[sel] if sel in forced else None, forced=forced))
json.dump(out,open("heldout.json","w"),indent=1)   # written to the current directory
for be in sorted({o["backend"] for o in out}):
    xs=[o for o in out if o["backend"]==be]
    print(f"== {be}: {len(xs)} cases, worst GPU regret {max(o['regret'] for o in xs):.3f}, over 1.15: {sum(o['regret']>1.15 for o in xs)}, over 1.10: {sum(o['regret']>1.10 for o in xs)}, max same-kernel spread {max(abs(o['same']-1) for o in xs if o['same']):.3f}")
    for o in sorted(xs,key=lambda o:-o['regret'])[:8]:
        print(f"  m={o['m']} n={o['n']} k={o['k']} {o['layout']}: AUTO={o['auto']} {o['auto_gpu']:.1f}us best={o['best']} {o['best_gpu']:.1f}us regret={o['regret']:.3f} wall={o['wall_regret']:.3f} same={o['same']:.3f}")
