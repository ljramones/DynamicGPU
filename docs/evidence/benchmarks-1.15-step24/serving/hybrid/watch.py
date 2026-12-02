from pathlib import Path
import json,subprocess,sys,time
here=Path(__file__).resolve().parent;root=here.parent;campaign=Path('/private/tmp/step24');sys.path.insert(0,str(here))
from trigger import main
def poll(check):
 while not check():time.sleep(2)
def done():
 return (root/'results/confirm/latest.json').is_file()
poll(done)
x=main()
if not x['execute']:sys.exit(0)
name=campaign/'stages/023-serving-legacy.json'
poll(lambda:name.exists() and 'exit' in json.loads(name.read_text()))
if json.loads(name.read_text())['exit']!=0:raise RuntimeError('Legacy control needs recovery before appending hybrid launcher')
subprocess.run(['python3','-B',str(here/'enable.py')],check=True)
subprocess.run(['python3','-B',str(campaign/'control/campaign.py'),'031-serving-first-arrival','serving','solo'],check=True)
print('Registered 031-serving-first-arrival',flush=True)
