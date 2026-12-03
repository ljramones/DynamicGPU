"""Freeze the two existing GPU workers for an exact-vs-exact comparison with three timed windows."""
from pathlib import Path
import shutil
r=Path(__file__).resolve().parent
previous=Path('/private/tmp/step20-kernels')
src=(previous/'Step20Probe.java').read_text()
original='return candidate ? (keys>=24_575 && keys<=24_702 || keys>=32_769 && keys<=33_280) : keys>=32_769 && keys<=32_896;'
assert src.count(original)==1
(r/'Step20Probe.java').write_text(src.replace(original,'return keys>=24_575 && keys<=24_702 || keys>=32_769 && keys<=33_280;'))
probe=(previous/'probe.py').read_text()
assert probe.count('(24574,32768,32896,33024,33152)')==1
(r/'probe.py').write_text(probe.replace('(24574,32768,32896,33024,33152)','(32896,33024,33152)'))
for file in ['common.py','replay.py','testcp.json']:
    shutil.copyfile(previous/file,r/file)
shutil.copyfile('/private/tmp/step19-kernels/Step19ReplayMain.java',r/'Step19ReplayMain.java')
shutil.copyfile('/private/tmp/step19-kernels/Step19AbiSmoke.java',r/'Step19AbiSmoke.java')
# The replay negative control changes only the page size at the otherwise identical eligible geometry.
tester=previous/'candidate/dynamis-gpu-primitives/src/test/java/org/dynamisengine/gpu/primitives/MetalAttentionTest.java'
s=tester.read_text().replace('class MetalAttentionTest extends', 'class PageAddressReplayTest extends')
s=s.replace('var table = buffer(4L * (memoryKeys / pageSize))','var table = buffer(4L * (memoryKeys / 32))')
# Page reversal valid at 64 over the first nine entries and separately valid for every entry when size=32.
s=s.replace('init.upload(q,', 'for (int i = memoryKeys/pageSize; i < memoryKeys/32; i++) pages.putInt(i);\n            init.upload(q,')
s=s.replace('{257,128,32,1,64,0}}','{257,128,32,1,64,0},{513,256,32,1,32,1},{513,256,32,1,0,1}}')
assert '513,256,32,1,32,1' in s and 'var table = buffer(4L * (memoryKeys / 32))' in s
(r/'PageAddressReplayTest.java').write_text(s)
main=(r/'Step19ReplayMain.java').read_text().replace('new MetalAttentionTest()', 'new PageAddressReplayTest()').replace('six parameter/grid','eight parameter/grid')
(r/'Step19ReplayMain.java').write_text(main)
s=(r/'replay.py').read_text().replace('raw_replay_mutations=6','raw_replay_mutations=8')
(r/'replay.py').write_text(s)
