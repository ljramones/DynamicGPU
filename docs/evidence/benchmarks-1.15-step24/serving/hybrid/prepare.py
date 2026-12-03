from pathlib import Path
import hashlib,json,subprocess,os
r=Path(__file__).resolve().parent.parent
s=(r/'harness/Serving.java').read_text()
s=s.replace('public class Serving {','public class HybridServing {')
a=s.index('    static final List<Scenario> TRACES=');b=s.index('    static int[] ledger',a)
s=s[:a]+'''    static final List<Scenario> TRACES=List.of(
        new Scenario("burst4",new int[]{0,0,0,0},List.of("independent","packed0","early0")),
        new Scenario("stagger4",new int[]{0,50,100,150},List.of("independent","packed150","early150"))
    );
'''+s[b:]
s=s.replace('boolean pack=arm.startsWith("packed"),group=arm.equals("group");','boolean hybrid=arm.startsWith("early"),pack=arm.startsWith("packed") || hybrid,group=arm.equals("group");')
s=s.replace('Integer.parseInt(arm.substring(6))','Integer.parseInt(arm.substring(hybrid?5:6))')
s=s.replace('now>=due || cohort.size()==n','now>=due || cohort.size()==n || hybrid && (state[0]==0 || cohort.size()==n-1)')
s=s.replace('if(!pack || cohort.size()==1){','if(!pack || cohort.size()==1 || hybrid && state[0]==0){')
s=s.replace('for(var arm:List.of("independent","group","packed0")){var s=TRACES.get(2);','for(var arm:List.of("independent","packed0","early0")){var s=TRACES.get(0);')
s=s.replace('block<4;block++','block<6;block++')
p=r/'hybrid/HybridServing.java';p.write_text(s)
cp=[r/'nnjava-serving.jar',r/'harnessclasses',*json.loads((r/'cp.json').read_text())]
(r/'hybrid/classes').mkdir(exist_ok=True)
subprocess.run(['javac','--release','25','-cp',os.pathsep.join(map(str,cp)),'-d',str(r/'hybrid/classes'),str(p)],check=True)
