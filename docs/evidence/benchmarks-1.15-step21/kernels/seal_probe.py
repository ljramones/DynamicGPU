from probe import *
files=[ROOT/'probe.py',ROOT/'Step21Probe.java',*list((ROOT/'classes').rglob('*.class')),Path('/private/tmp/step20-kernels/classes/org/dynamisengine/gpu/primitives/Step19ReplayMain.class')]
write(ROOT/'probe-ready.json',dict(files={str(f):sha(f) for f in files}))
