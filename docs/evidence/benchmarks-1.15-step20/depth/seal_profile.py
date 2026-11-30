from profile import *
files=read(ROOT/'schedule-pins.json')
for p in [BRIDGE,NATIVE_DIAG,LAYOUT,FORMATS,BASE/'counters.inc',BASE/'Timeline.java',BASE/'build.json',BASE/'bridge/dynamis_metal.m',*(BASE/'classes').glob('Timeline*.class'),NATIVE_DIAG.parent/'Timeline.mm',NATIVE_DIAG.parent/'native.cpp',ROOT/'profile.py']:
    files[str(p)]=sha(p)
javapins=read(BASE/'build.json'); assert javapins[str(BRIDGE)]==files[str(BRIDGE)] and javapins[str(BASE/'counters.inc')]==files[str(BASE/'counters.inc')]
dump(ROOT/'profile-pins.json',files);pin(files)
dump(ROOT/'profile-ready.json',dict(sha256=sha(ROOT/'profile-pins.json'),commands=[['python3','-B',str(ROOT/'profile.py'),k] for k in ['nnjava','llama']]))
