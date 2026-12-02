from build import ROOT,sha,write
from pathlib import Path
s=Path('/private/tmp/step21-short')
paths=[ROOT/f for f in ['build.py','build_group.py','head2.py','probe.py','probe-ready.json','screen.py']]+[s/'conditional_group.py',s/'conditional-ready.json']
write(ROOT/'group-ready.json',dict(files={str(f):sha(f) for f in paths},entry='attn_decode_wave_128_head2',shader_group_dimensions=[2,8,17],threads=128,confirmation_classes=['only4','both']))
