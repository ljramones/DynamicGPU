"""Build compact independent fixture/oracle evidence after a successful native capture."""
import csv,hashlib,json,shutil,subprocess,tempfile,zipfile
from pathlib import Path
r=Path(__file__).resolve().parent
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
frozen=json.loads((r/'frozen.json').read_text())
run=json.loads((r/'native-run.json').read_text())
scores=json.loads((r/'native-summary.json').read_text())
assert run['exit_code']==0
assert scores['token_sha256']==frozen['token_sha256']==sha(r/'tokens-32768.csv')
assert sha(r/'native-vectors.csv')==scores['vector_ledger_sha256']
with (r/'native-vectors.csv').open() as f: rows=list(csv.DictReader(f))
assert len(rows)==129
assert all(sha(r/'native'/f"logits-{a['position']}.f32")==a['sha256'] for a in rows)
with tempfile.TemporaryDirectory(dir=r) as tmp:
    out=Path(tmp)
    for name in ['native-summary.json','native-vectors.csv','native-run.json','prepare.py','native_oracle.py','package.py','frozen.json','tokens-32768.csv','excerpt-LICENSE.txt','input-excerpt.txt','overlap.json','protocol.md','findings.md','tokenizer.log']:
        shutil.copy2(r/name,out/name)
    src=Path(frozen['source_file'])
    assert sha(src)==frozen['source_sha256']
    shutil.copy2(src,out/'pg1661.txt')
    shutil.copy2(r/'native'/'logits.csv',out/'native-output-ledger.csv')
    shutil.copy2('/private/tmp/nnjava-step14-4k/session/build/native.cpp',out/'native.cpp')
    shutil.copy2('/private/tmp/nnjava-step14-4k/session/build/build.json',out/'native-build.json')
    ref=Path('/private/tmp/nnjava-step14-4k/repo/benchmarks/step13-context')
    for file in ['run.py','score.py']:shutil.copy2(ref/file,out/file)
    manifest=out/'SHA256SUMS'
    manifest.write_text(''.join(f'{sha(file)}  {file.name}\n' for file in sorted(out.iterdir()) if file.is_file() and file!=manifest))
    zpath=r/'Step19-independent-fixture-review.zip'
    with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for file in sorted(out.iterdir()):z.write(file,file.name)
    with zipfile.ZipFile(zpath) as z:
        assert z.testzip() is None
        for line in z.read('SHA256SUMS').decode().splitlines():
            digest,name=line.split('  ',1)
            assert hashlib.sha256(z.read(name)).hexdigest()==digest,name
    print(zpath,zpath.stat().st_size,sha(zpath))
