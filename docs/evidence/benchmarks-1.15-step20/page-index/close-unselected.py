"""Record why the option closed without running it. This command does no GPU work."""
from datetime import datetime, timezone
from pathlib import Path
import json
import subprocess
import sys
import time
from common import ROOT, read, sha, write

campaign = Path('/private/tmp/step20/results')
model = Path('/private/tmp/step20-model')
selection = campaign / 'selection.json'
while not selection.is_file():
    time.sleep(5)
decision = read(selection)
assert decision['adopt32'] is False
assert all(decision['initial'][s] for s in ('legacy32', 'independent32'))
assert not (ROOT/'results/screen').is_dir()
assert not (ROOT/'package').is_dir()
comparison = {}
for name in ('legacy32','independent32'):
    raw = model/'confirmations'/name/'attempt-1'/'summary.json'
    s = read(raw)
    cp = s['inputs']['cp']['exact'][3]
    assert Path(cp).parent == Path('/private/tmp/step20-kernels/package')
    comparison[name] = dict(signed_summary_sha256=sha(raw), accuracy_pass=s['accuracy_pass'],
                            timing_pass=s['timing_pass'], vector_matches=s['identical'], vector_count=s['vectors'],
                            response_wins=s['windows']['response']['wins'],
                            saved_ms_per_token=s['windows']['response']['saved_ms'], accepted=s['accepted'])
assert any(not s['accepted'] for s in comparison.values())
write(ROOT/'confirmation-evidence.json', comparison)
result = dict(status='skipped-confirmation',screen_pass=False,
              compiler_ran=False, isolated_gpu_ran=False, model_page_confirmation_ran=False,
              model_admission={s:decision['initial'][s] for s in ('legacy32','independent32')},
              confirmation=comparison, final_selection_sha256=sha(selection), accepted_upper_extension=False,
              accepted_24k=decision['adopt24'], prepared_patch_sha256=sha(ROOT/'source.patch'),
              completed=datetime.now(timezone.utc).isoformat())
target = ROOT/'result.json'
tmp = ROOT/'result.new'
write(tmp, result);tmp.replace(target)
print(target)
