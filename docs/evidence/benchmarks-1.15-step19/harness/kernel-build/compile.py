from pathlib import Path
import json,subprocess,hashlib,sys
r=Path(__file__).resolve().parent; a=json.loads(Path('/private/tmp/step18-joint/arms.json').read_text())['both']
for trial in ['exact','wide','crossover']:
    folder=r/trial/'classes';folder.mkdir(exist_ok=True)
    file=r/trial/'dynamis-gpu-primitives/src/main/java/org/dynamisengine/gpu/primitives/AttentionF16.java'
    args=['javac','-g','--release','25','-cp',':'.join(a),'-d',str(folder),str(file)]
    run=subprocess.run(args,text=True,capture_output=True)
    (r/trial/'javac.log').write_text(run.stdout+run.stderr)
    if run.returncode:print(run.stderr);sys.exit(run.returncode)
    print(trial,len(list(folder.rglob('*.class'))))
