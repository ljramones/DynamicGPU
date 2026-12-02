import csv,sys,collections
rows=list(csv.DictReader(open(sys.argv[1])))
cases=collections.OrderedDict()
for r in rows: cases.setdefault((r['section'],r['m'],r['n'],r['k'],r['batch'],r['layout'],r['input']),[]).append(r)
out=[]
for key,rs in cases.items():
    auto=[r for r in rs if r['variant']=='AUTO']
    if not auto: continue
    a=auto[0]; forced=[r for r in rs if r['variant']!='AUTO']
    best=min(forced,key=lambda r: float(r['gpu_median_us']))
    same=[r for r in forced if r['variant']==a['selected']]
    reg=float(a['gpu_median_us'])/float(best['gpu_median_us'])
    wreg=float(a['wall_median_us'])/min(float(r['wall_median_us']) for r in forced)
    sp=float(a['gpu_median_us'])/float(same[0]['gpu_median_us']) if same else float('nan')
    out.append((reg,key,a['selected'],best['variant'],float(a['gpu_median_us']),float(best['gpu_median_us']),sp,wreg, float(same[0]['gpu_median_us']) if same else float('nan')))
out.sort(reverse=True)
print("cases",len(out),"over1.15",sum(o[0]>1.15 for o in out),"over1.10",sum(o[0]>1.10 for o in out))
print("| Section | m×n×k b layout | AUTO picked | Fastest forced | AUTO GPU µs | Fastest µs | Regret | Same-kernel forced µs | AUTO/same | Wall regret |")
for o in out[:12]:
    reg,key,sel,bv,ag,bg,sp,wr,sg=o
    print(f"| {key[0]} | {key[1]}×{key[2]}×{key[3]} b{key[4]} {key[5]} | {sel} | {bv} | {ag:.1f} | {bg:.1f} | {reg:.3f} | {sg:.1f} | {sp:.3f} | {wr:.3f} |")
