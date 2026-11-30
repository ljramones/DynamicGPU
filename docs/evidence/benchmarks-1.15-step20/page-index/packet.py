"""Hash and package the conditional page-address experiment for the independent reviewer."""
from pathlib import Path
import hashlib
import json
import tempfile
import zipfile
from common import ROOT,sha,read,write
from evaluate import evaluate
r=ROOT;result=read(r/'result.json')
data=result.get('measurements')
if data is not None:
    assert evaluate(r)==data and result['screen_pass']==data['screen_pass']
status=result['status'];admit=result['model_admission']
sentences=['# Step 20 · Conditional page-address screen','',f'The two original 32K routing gates had these outcomes: {admit}.','']
if status=='skipped-admission':
    sentences+=['At least one of the two 32K model admissions missed. The optional shader was skipped.']
elif status=='skipped-confirmation':
    confirmations=result['confirmation']
    sentences+=['Both initial campaigns admitted the 32K selector extension. Its fresh full-model confirmation on the original prompt then failed the declared performance gate. The final selection retained the Step 19 upper range. The conditional page-index trial required promotion of the extended 32K range.','']
    for name,c in confirmations.items():
        sentences.append(f"- {name}: accuracy {'pass' if c['accuracy_pass'] else 'fail'}, timing {'pass' if c['timing_pass'] else 'fail'}, {c['response_wins']}/4 faster 512-token responses and {c['saved_ms_per_token']:+.3f} ms/token mean saving.")
    sentences+=['','Only the diagnostic source change and controller were prepared. Slang compilation, runtime pipeline comparison, isolated timing and page-literal model runs were skipped. The page-address candidate has no performance result. The enclosed source patch is experimental.']
elif status=='compiler-equivalent':
    sentences+=['A compiler equivalence check found identical normalized Metal source or identical complete specialized Metal archives including a reproducible control. The compiler-equivalence rule closed this candidate.']
else:
    assert status=='complete'
    cmp=result['comparison']
    sentences+=['The two packages used the extended Step 20 exact 256-key selector and identical Java and native runtime classes. The candidate used literal 64-token page addressing only in completely visible partitions. Its tail and mutable-recording fallback use the original runtime page size.',
        '',f"The stock full-partition Metal source includes {cmp['control_full']['runtime_page_div']} runtime divisions and {cmp['control_full']['runtime_page_mod']} remainders by the page size. The candidate contains {cmp['candidate_full']['runtime_page_div']} and {cmp['candidate_full']['runtime_page_mod']} respectively in that function. The generated tail matched after removing enumeration differences in Slang identifiers. These counts describe generated source; they do not establish the number of instructions issued by the M4 Max.",
        '', '| Physical map | Paired rounds won | Median candidate / extended exact GPU time | Cleared combined gate |','|---|---:|---:|---|']
    for v in data['domains']:
        sentences.append(f"| {v['layout']} | {v['wins']}/{v['pairs']} | {v['median_ratio']:.4f} | {'Yes' if v['admit'] else 'No'} |")
    sentences+=['','Each pair sums the three newly eligible 128-call windows for one seed and round before comparing the two kernels. All 12 pairs on each map are retained. The threshold requires at least 10 wins and a median ratio at most 0.97 independently on each map.',
        '',f"Bitwise checks covered {data['isolated_halves_per_arm']:,} output halves per package plus 56 public replay vectors. Eight raw geometry mutations checked FP32 split partials, including a second valid page size. A deliberate incorrect 64-token mapping on that fixture produced different partials.",
        '',('The isolated screen passed. Model-level confirmation remains separate.' if result['screen_pass'] else 'The isolated screen missed its predeclared performance threshold. Retain the existing extended exact shader wherever its ordinary model gate passed.')]
(r/'findings.md').write_text('\n'.join(sentences)+'\n')
files=[]
for f in r.rglob('*'):
    if not f.is_file() or f.is_symlink() or 'source' in f.relative_to(r).parts or '__pycache__' in f.parts or 'classes' in f.parts:continue
    if f.suffix in ('.py','.java','.m','.csv','.log','.json','.md','.patch','.diff','.list','.properties','.metal') and f.name!='packet-manifest.json':files.append(f)
dest=r/'Step20-page-screen.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
    for f in sorted(files):z.write(f,f.relative_to(r))
    z.writestr('SHA256SUMS',''.join(f'{sha(f)}  {f.relative_to(r)}\n' for f in sorted(files)))
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None
    for line in z.read('SHA256SUMS').decode().splitlines():
        h,n=line.split('  ',1);assert hashlib.sha256(z.read(n)).hexdigest()==h
write(r/'packet-manifest.json',dict(path=str(dest),sha256=sha(dest),members=len(files)+1,bytes=dest.stat().st_size,status=status,screen_pass=result['screen_pass']))
print((r/'packet-manifest.json').read_text())
