from pathlib import Path
import datetime,hashlib,json,subprocess
R=Path(__file__).resolve().parent
def h(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
fixture=Path('/private/tmp/step23-fixture/fixture')
cp=json.loads((R/'cp.json').read_text())
files=[R/n for n in ('protocol.md','run.py','build.py','build_native.py','nnjava-serving.jar','serving.bundle','serving.patch','native/libdynamis_metal.dylib','native/dynamis_metal.m','native/dynamis_metal.h')]
files+=[*map(Path,cp),*sorted((R/'harness').glob('*.java')),*sorted((R/'legacy').glob('*.java')),*sorted((R/'harnessclasses').rglob('*.class')),*sorted((R/'diag').rglob('*.class')),*sorted(fixture.glob('*.csv')),fixture/'fixture.json']
result={'frozen_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'revision':subprocess.check_output(['git','-C',R/'repo','rev-parse','HEAD'],text=True).strip(),'stock_revision':'2438b75a49ac6c545187199f0326e038a8f01665','primitives_revision':'102dea77','files':{str(f):h(f) for f in files},'model':json.loads(Path('/private/tmp/step23-private/environment.json').read_text()),'scope':'Compiled, pinned before first serving hardware stage.'}
(R/'frozen.json').write_text(json.dumps(result,indent=2)+'\n')
