"""Independently verify the promoted package against the exact source and successful conformance logs."""
from pathlib import Path
import hashlib
import json
import subprocess
import time
import zipfile

root = Path('/private/tmp/step20-kernels')
out = root/'results/verified-selection.json'
campaign = Path('/private/tmp/step20/results/selection.json')
def read(path): return json.loads(path.read_text())
def checksum(data): return hashlib.sha256(data).hexdigest()
def sha(p): return checksum(p.read_bytes())
def rev(p): return subprocess.check_output(['git','-C',p,'rev-parse','HEAD'],text=True).strip()
while not campaign.is_file():
    time.sleep(5)
s = read(campaign)
expected = set(n for n in ('portable','metal','moltenvk','lavapipe','cross'))
if not (s['adopt32'] or s['adopt24']):
    result = {'source_selection':'step19','selection_sha256':sha(campaign),'changed_production_code':False}
else:
    p = Path(s['selected_package'])
    key = read(p/'provenance.json')
    source = key['sources']['exact']
    assert rev(Path(source['repo'])) == source['revision']
    assert sha(p/'exact.patch') == source['patch_sha256']
    q = Path(s['qualified_profiles']).parent
    assert rev(q/'qualified-source') == source['revision']
    exits = read(q/'profile-exits.json')
    assert set(exits) == expected and not any(exits.values())
    artifacts = read(p/'artifacts.json')
    for local, h in artifacts.items(): assert sha(Path(local)) == h
    arms = read(p/'arms.json')
    selected = Path(arms['exact'][3])
    assert sha(selected) == key['step20_primitive_sha256']
    changed = key['step19_entry_changes']
    bytecode = {}
    with zipfile.ZipFile(selected) as jar,zipfile.ZipFile(arms['stock'][3]) as stock:
        assert jar.namelist() == stock.namelist()
        assert [n for n in jar.namelist() if jar.read(n) != stock.read(n)] == changed
        for name in changed:
            full = q/'qualified-source/dynamis-gpu-primitives/target/classes'/name
            assert jar.read(name) == full.read_bytes()
            bytecode[name] = sha(full)
    profiles = {}
    for profile in sorted(expected):
        results = sorted((q/'conformance'/profile).glob('*/result.json'),key=lambda x:int(x.parent.name))
        f = results[-1];v = read(f)
        assert v['passed'] and not v['exit_code'] and v['revision'] == source['revision']
        assert sha(f.parent/'stdout.log') == v['log_sha256']
        assert all(v['specific'].values()) and v['reported']['errors']==v['reported']['failures']==0
        profiles[profile] = {'reported':v['reported'],'log_sha256':v['log_sha256'],'receipt_sha256':sha(f)}
    result=dict(source_revision=source['revision'],selected_package=str(p),jar_sha256=sha(selected),
                selection_sha256=sha(campaign),include_24k=s['adopt24'],include_extended_32k=s['adopt32'],
                qualified_bytecode_sha256=bytecode,profiles=profiles)
out.write_text(json.dumps(result,indent=2)+'\n');print(out,flush=True)
