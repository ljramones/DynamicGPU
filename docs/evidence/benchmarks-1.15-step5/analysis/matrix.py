import json,collections,sys
res=json.load(open(sys.argv[1])); sec=sys.argv[2] if len(sys.argv)>2 else "route"
role={(4096,4096):"Q/O",(1024,4096):"K/V",(14336,4096):"up/gate",(4096,14336):"down"}
for be in sorted({r['backend'] for r in res}):
  main=[r for r in res if r['backend']==be and r['section'].split(':')[0]==sec]
  if not main: continue
  print("\n=====",be,sec)
  Ms=sorted({r['m'] for r in main})
  for f,b in sorted({(r['format'],r['block']) for r in main}):
    print(f"\n{f}/{b}: case | "+" | ".join(str(m) for m in Ms))
    for n,k,e in sorted({(r['n'],r['k'],r['epilogue']) for r in main if (r['format'],r['block'])==(f,b)}):
      cells=[]
      for m in Ms:
        x=[r for r in main if (r['format'],r['block'],r['n'],r['k'],r['epilogue'],r['m'])==(f,b,n,k,e,m)]
        if not x: cells.append("-"); continue
        x=x[0]; tag={"direct":"D","keep":"K","inconclusive":"?"}[x['verdict']]
        cells.append(f"{x['ratio_vs_best']:.2f}{tag}{x['wins_vs_best']}")
      print(f"  {role.get((n,k),(n,k))} {e}: "+" | ".join(cells))
