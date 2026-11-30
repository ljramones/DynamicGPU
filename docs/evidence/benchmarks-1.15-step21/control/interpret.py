"""Write release interpretation using only completed paired measurements."""
from results_report import R,L,S,K,read,lower_sets,primary,label,scope,signed,ms
def main():
    d=read(R/'results/selection.json');short=d['short4']
    out=['## What to carry forward']
    first=read(S/'results/exact4/summary.json')['timings']['4096']
    out.append(f"The initial exact 4K route saved {first['mean_saved_ms']:.3f} ms/token, or {128*first['mean_saved_ms']:.1f} ms per 128-token answer. The matched stock-to-90% gap was {first['ms']['stock']-first['ms']['native']/.9:.3f} ms/token. One of the seven positive pairs differed by just 36 ns/token. Isolated kernel medians are useful for locating work; fresh complete-response timings determine promotion.")
    if short:
        z=read(S/'results'/('mixed-'+d['package'])/'summary.json')['timings']['4096']
        out.append(f"On the selected clean package, the 4K confirmation saved {z['mean_saved_ms']:.3f} ms/token ({128*z['mean_saved_ms']:.1f} ms per response). Its same-block throughput was {z['native_share']:.1%} of native. The reference throughput moved between the 4K-only and mixed schedules, so the stock/candidate wall-time difference is the more directly transferable comparison.")
    else:
        out.append('The tested 4K changes did not clear the full primary-plus-confirmation criteria. The ordinary 4K path remains the public baseline.')
    for f in ('legacy32','independent32'):
        s=read(L/'results'/f/'summary.json')
        g=s['windows']['129-512'];c=s['sham']['129-512']
        out.append(f"On the {scope(f).lower()} 32K prompt the real late-call saving was {g['mean_saved_ms']:+.3f} ms/token, with {g['wins']}/8 wins. The blinded stock/stock control differed by a median absolute {c['median_abs_ms']:.3f} ms/token. The primary timing result uses the unadjusted caller measurements.")
    if not d['long32']:
        out.append('The late-32K extension remains experimental. For this device and package, close this range-widening trial and use the retained Step 20 cutoff.')
    if short=='exact4':
        out.append('A future 4K kernel trial can compare two workgroups per KV head directly against the newly qualified four-head route. Judge it on the incremental saving over this package, with the same 128-token public call sequence and frozen outputs.')
    (R/'interpretation.md').write_text('\n\n'.join(out)+'\n')
if __name__=='__main__':main()
