"""Record independent model-blind decisions, validate labels and seal the complete ledger."""
import datetime,hashlib,json,sys
from common import ROOT,lines,read,write,sha
P=ROOT/'blind-fragments.jsonl'
record=ROOT/'adjudication.tsv'
def show(first,last):
    for i,r in enumerate(lines(P),1):
        if first<=i<=last:
            extra=('/mentions '+','.join(r['mentioned'])+' requested '+','.join(r['requested_among_mentioned'])+' linked '+','.join(r['bridge_among_mentioned'])) if r['mentioned'] else ''
            print(i,r['choices'],json.dumps(r['fragment'],ensure_ascii=False),extra,sep=' | ')
def save():
    rr=lines(P); vs={}
    for line in record.read_text().splitlines():
        if not line.strip() or line.startswith('#'):continue
        n,ans,reason=line.split('\t'); n=int(n)
        assert n not in vs and 1<=n<=len(rr)
        r=rr[n-1];label='' if ans=='-' else ans
        assert not label or label in r['choices'].split()
        vs[n]=dict(ref=r['ref'],label=label,explanation=reason)
    assert len(vs)==len(rr),(len(vs),len(rr))
    write(ROOT/'blind-decisions.json',dict(input=sha(P),rubric_sha256=sha(ROOT/'protocol.md'),adjudication_sha256=sha(record),
         utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),labels=[vs[n] for n in sorted(vs)]))
if __name__=='__main__':
    if sys.argv[1]=='show':show(int(sys.argv[2]),int(sys.argv[3]))
    elif sys.argv[1]=='seal':save()
