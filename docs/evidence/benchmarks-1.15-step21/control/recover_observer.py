"""Verify the independently stored retries after correcting the audit's Java receipt-column index."""
from campaign import ROOT,OUT,read,write
import time
for original,new in [('021-audit4-edge','041-audit4-edge-retry'),('022-audit4-normal','042-audit4-normal-retry'),('035-audit32-original','043-audit32-original-retry')]:
    q=OUT/(new+'.json')
    while not q.is_file() or 'exit' not in read(q): time.sleep(3)
    x=read(q);assert x['exit']==0
    assert read(OUT/(original+'.json'))['exit']==1
    write(ROOT/'results/recovered'/(original+'.json'),dict(accepted_stage=new,cause='The Java diagnostic read the combine count as the visible length after the new two-head counter shifted the receipt layout. The Metal receipt itself was valid. The Java index was corrected and the entire untimed audit restarted. Model timings use the ordinary Metal bridge and are unaffected.'))
