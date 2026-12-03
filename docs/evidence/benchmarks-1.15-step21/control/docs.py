"""Update the two project guides with the selected numerical route and its measured bounds."""
from results_report import H,R,NAME,read
def main():
    d=read(R/'results/selection.json')
    index=H/'AGENTS.md'
    current=index.read_text()
    prior='- For 512-call decode, the qualified exact-attention intervals, and the separate 4K schedule comparison, see [Step 20](docs/benchmarks-1.15-step20.md).'
    line='- For the M4 Max 4K attention decision and the same-model 32K controls, see [Step 21](docs/benchmarks-1.15-step21.md).'
    assert current.count(prior)==1
    if line not in current:index.write_text(current.replace(prior,prior+'\n'+line))
    p=H/'docs/primitives.md'
    s=p.read_text()
    if '(benchmarks-1.15-step21.md)' in s:return
    old='24,575–24,702 and 32,769–32,896 visible keys'
    both=('4,097–4,224, ' if d['short4']=='exact4' else '')+('24,575–24,702 and 32,769–33,280' if d['long32'] else '24,575–24,702 and 32,769–32,896')+' visible keys'
    assert s.count(old)==1
    s=s.replace(old,both)
    old='confirmations. After a 32,768-token prefix, ordinary decode resumes on call 129 (32,897 visible keys).'
    assert s.count(old)==1
    if d['long32']:s=s.replace(old,'confirmations. After a 32,768-token prefix, ordinary decode resumes on call 513 (33,281 visible keys).')
    marker='    [Step 19 hardware results](benchmarks-1.15-step19.md) and [Step 20 range qualification](benchmarks-1.15-step20.md)'
    assert s.count(marker)==1
    note=''
    if d['short4']=='group4':
        note='    With 4,097–4,224 visible keys, two workgroups cover the four query heads of each KV head.\n    The qualified path retains the 256-key splits and existing per-head accumulation order.\n'
    s=s.replace(marker,note+'    [Step 19 hardware results](benchmarks-1.15-step19.md), [Step 20 range qualification](benchmarks-1.15-step20.md),\n    and [Step 21 application measurements](benchmarks-1.15-step21.md)')
    p.write_text(s)
if __name__=='__main__':main()
