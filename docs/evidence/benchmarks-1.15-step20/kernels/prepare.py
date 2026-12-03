from pathlib import Path
import subprocess,json,hashlib
root=Path(__file__).parent
cp=json.loads((root/'package/arms.json').read_text())['exact']
test=Path('/private/tmp/step19-kernels/qualification/exact-rc/qualified-source/dynamis-gpu-primitives/target/test-classes')
refs=Path('/private/tmp/step18-joint/m2')
extra=[str(test)]+[str(j) for n in ('org/junit/jupiter/junit-jupiter-api','org/junit/platform/junit-platform-commons','org/opentest4j','org/apiguardian') for j in (refs/n).rglob('*.jar') if '-sources' not in j.name and '-javadoc' not in j.name]
(root/'testcp.json').write_text(json.dumps(extra,indent=2)+'\n')
subprocess.run(['javac','-g','--release','25','-cp',':'.join(cp+extra),'-d',str(root/'classes'),str(root/'Step20Probe.java'),'/private/tmp/step19-kernels/Step19ReplayMain.java'],check=True)
