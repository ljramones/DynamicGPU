"""Bring the agent index and published primitive description up to date with the measured release decision."""
from pathlib import Path
import json
repo=Path('/private/tmp/step20-handoff')
r=Path(__file__).resolve().parents[1]
s=json.loads((r/'results/selection.json').read_text())
p=repo/'AGENTS.md';text=p.read_text()
marker='- For long-context paged decode, the qualified key range, and full-checkpoint results on two 32K prompts, see [Step 19](docs/benchmarks-1.15-step19.md).'
line='- For 512-call decode, the qualified exact-attention intervals, and the separate 4K schedule comparison, see [Step 20](docs/benchmarks-1.15-step20.md).'
assert text.count(marker)==1
if line not in text:p.write_text(text.replace(marker,marker+'\n'+line))
p=repo/'docs/primitives.md';text=p.read_text()
if s['adopt24'] or s['adopt32']:
    before='This applies to 32,769–32,896 visible keys with a single causal query, 32 query heads,'
    after=('This applies to '+('24,575–24,702 and ' if s['adopt24'] else '')+('32,769–33,280' if s['adopt32'] else '32,769–32,896')+' visible keys with a single causal query, 32 query heads,')
    assert text.count(before)==1
    text=text.replace(before,after)
    previous='    mode at primitive creation and explicit key-length masks select the ordinary path. On two occupied 32K'
    if s['adopt32']:
        assert text.count(previous)==1
        text=text.replace(previous,'    mode at primitive creation and explicit key-length masks select the ordinary path. A 32,768-token prefix\n    stays on the exact route for its next 512 calls. Call 513, at 33,281 visible keys, returns to ordinary decode.\n    On two occupied 32K')
    original='    [Step 19 hardware results](benchmarks-1.15-step19.md)'
    assert text.count(original)==1
    notes=''
    if s['adopt24'] and not s['adopt32']:
        notes=('    Starting from 24,574 occupied tokens, the 24K-only package saved 1.24 ms/token in four paired 128-call\n'
               '    confirmations. After a 32,768-token prefix, ordinary decode resumes on call 129 (32,897 visible keys).\n')
    p.write_text(text.replace(original,notes+'    [Step 19 hardware results](benchmarks-1.15-step19.md) and [Step 20 range qualification](benchmarks-1.15-step20.md)'))
