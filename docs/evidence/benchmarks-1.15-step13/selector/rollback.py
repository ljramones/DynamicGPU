"""Discard complete predefined families without choosing new width or K thresholds."""
import argparse
import csv
from pathlib import Path
import re
import subprocess
p=argparse.ArgumentParser(description=__doc__); p.add_argument('repo',type=Path);p.add_argument('decisions',type=Path);args=p.parse_args()
repo=args.repo
def rel(name):return next(repo.rglob(name)).relative_to(repo)
def stock(path):
    return subprocess.check_output(['git','show','7904b91:'+str(path)],cwd=repo,text=True)
def revert(name):
    path=rel(name);(repo/path).write_text(stock(path))
rows=list(csv.DictReader(args.decisions.open()))
failed={r['family'] for r in rows if int(r['failing'])}
if not failed:raise SystemExit('No rollback necessary')
denses={api:{k:(api+'-'+k) not in failed for k in ['five','four']} for api in ['metal','vulkan']}
def filter_api(yes,check='fp16ToFp32Backend'):
    if yes=={'metal','vulkan'}:return check+' != null'
    if not yes:return 'false'
    return check+' == Backend.'+next(iter(yes)).upper()
def ids(k):return {api for api,v in denses.items() if v[k]}
docs=repo/'docs/primitives.md'; doc=docs.read_text();marker='### Decode bandwidth (1.8.0)'
if not (ids('four')|ids('five')):
    revert('GemmF16.java');revert('GemmF16Test.java')
    doc=stock(Path('docs/primitives.md')).split(marker,1)[0]+marker+doc.split(marker,1)[1]
elif failed & {api+'-'+f for api in denses for f in ['four','five']}:
    path=repo/rel('GemmF16.java');s=path.read_text()
    if not ids('four'):
        i=s.index('                // Four packed batches');j=s.index(' && !s.transposeA()',i)
        s=s[:i]+'                boolean shortBatch = two'+s[j:]
    elif len(ids('four'))==1:
        s=s.replace('boolean four = fp16ToFp32Backend != null','boolean four = '+filter_api(ids('four')))
    if not ids('five'):
        i=s.index('            // The ordinary-B slope');j=s.index('\n        }',i)
        s=s[:i]+'            return s.bBytes() / (3e5 * fill(groups, 64)) * (1 + 0.40 * (s.m() - 1));'+s[j:]
    elif len(ids('five'))==1:
        s=s.replace('boolean fiveRows = fp16ToFp32Backend != null','boolean fiveRows = '+filter_api(ids('five')))
    path.write_text(s)
    path=repo/rel('GemmF16Test.java');s=path.read_text()
    for var in ['narrow','longFour','ordinary']:
        kind='five' if var=='ordinary' else 'four'
        old='assertTrue(GemmF16.Costs.skinny('+var+', true, api) < GemmF16.Costs.small('+var+'));'
        s=s.replace(old,'assertEquals('+filter_api(ids(kind),'api')+', GemmF16.Costs.skinny('+var+', true, api) < GemmF16.Costs.small('+var+'));')
    if 'metal' not in ids('four'): s=s.replace('assertEquals(api == Backend.METAL, GemmF16.Costs.skinny(wider','assertEquals(false, GemmF16.Costs.skinny(wider')
    path.write_text(s)
    i=doc.index(' For FP16 inputs and FP32 output the model also covers');j=doc.index(' A changed implementation',i)
    api_name={'metal':'native Metal','vulkan':'MoltenVK'}
    parts=[]
    for api,v in denses.items():
        if v['four']:
            wide='N=449–576 and K=3,072–4,608' if api=='metal' else 'N=449–544 and K=3,840–4,608'
            parts.append('On '+api_name[api]+', four packed FP16→FP32 transposed-B products at M=13–16 use the measured cost for N=432–448 and K=2,368–4,608, or '+wide+' (K divisible by eight).')
        if v['five']:
            top='4,480' if api=='metal' else '4,736'
            parts.append('On '+api_name[api]+', five-row ordinary-B packed FP16→FP32 products use the measured cost for N=4,208–'+top+' and K=3,072–4,608, both multiples of eight.')
    doc=doc[:i]+'\n'+'\n'.join(parts)+doc[j:]
caps={(api,dtype):min([16]+[m-1 for m in (14,15,16) if f'{api}-q6k-{dtype}-{m}' in failed]) for api in denses for dtype in ['FP16','BF16']}
if min(caps.values())<16:
    path=repo/rel('QuantizedGemm.java');s=path.read_text();i=s.index('            // A Q6K SKINNY lane');j=s.index('\n        }',i)
    old=s[i:j]
    checks=[]
    for (api,dtype),cap in caps.items():
        if cap<16: checks.append(f'            if (backend == Backend.{api.upper()} && input == Input.{dtype}) maxRows = {cap};')
    old='            int maxRows = SKINNY_MAX_M;\n'+'\n'.join(checks)+'\n'+old.replace('return SKINNY_MAX_M;','return maxRows;').replace('return s.k() >= 5120 ? SKINNY_MAX_M : 15;', 'return Math.min(maxRows, s.k() >= 5120 ? SKINNY_MAX_M : 15);').replace('return s.k() >= 5632 ? 15 : 14;', 'return Math.min(maxRows, s.k() >= 5632 ? 15 : 14);').replace('return 14;', 'return Math.min(maxRows, 14);')
    s=s[:i]+old+s[j:];path.write_text(s)
    # The conformance grid explicitly checks the M=16 boundary. A lower cap takes it back to 3200.
    path=repo/rel('QuantizedConformance.java');s=path.read_text();i=s.index('                        int[][] boundaries =')
    lines=[]
    for (api,dtype),cap in caps.items():
        if cap<16:lines.append(f'                        if (device.adapter().backend() == Backend.{api.upper()} && input == GemmF16.Input.{dtype}) batchOneWidth = 3200;')
    s=s[:i]+'\n'.join(lines)+'\n'+s[i:];path.write_text(s)
    path=repo/rel('QuantizedMatrixTest.java');s=path.read_text();i=s.index('    @Test void m4MaxQ6kBatchOneSeparatesPartialKAndBfloatInputs()');j=s.index('    @Test void layout()',i)
    lines=['    @Test void m4MaxQ6kBatchOneSeparatesPartialKAndBfloatInputs() {']
    for (api,dtype),cap in caps.items():
        out='FP16' if dtype=='FP16' else 'FP32'
        for m,n,k,old in [(14,3239,6144,16),(16,3393,6400,15 if dtype=='FP16' else 16),(16,3985,8192,13 if dtype=='FP16' else (16 if api=='metal' else 14)),(16,3245,4352,14 if dtype=='FP16' else 16)]:
            lines.extend([f'        assertEquals({min(old,cap)}, QuantizedGemm.m4MaxQ6kRows(Input.{dtype}, Precision.{out}, Backend.{api.upper()},',f'                GemmF16.Shape.ofTransposedB({m}, {n}, {k}, 1, 0)));'])
    s=s[:i]+'\n'.join(lines)+'\n    }\n\n'+s[j:];path.write_text(s)
    i=doc.index('    These changes use the existing fixed SKINNY reduction')
    for (api,dtype),cap in caps.items():
        if cap<16:
            api_name='native Metal' if api=='metal' else 'MoltenVK'
            doc=doc[:i]+f'    Above 3,200 columns, the qualified {dtype}-input path on {api_name} is capped at {cap} SKINNY rows.\n'+doc[i:]
docs.write_text(doc)
print('Rolled back',sorted(failed),'row caps',caps)
