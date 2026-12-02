from pathlib import Path
import hashlib,json,os,subprocess
R=Path(__file__).resolve().parent; parent=R.parent
driver=(parent/'src/BatchQuestions.java').read_text()
driver=driver.replace('class BatchQuestions','class StaggerQuestions')
driver=driver.replace('    static Object field','''    static void until(long deadline) {
        long remaining;
        while ((remaining = deadline - System.nanoTime()) > 0L) java.util.concurrent.locks.LockSupport.parkNanos(remaining);
    }
    static Object field''')
a=driver.index('                        for(int u=0;u<USERS;u++) requests.add(graph.forkForTest(root));')
b=driver.index('                        ingestSubmissions=',a)
driver=driver[:a]+'''                        long before = graph.graphSubmissions(), beforeGpu = graph.graphGpuNs();
                        long privateStart = start;
                        fork = 0L;
                        for (int u = 0; u < USERS; u++) {
                            until(start + 50_000_000L * u);
                            long beforeFork = System.nanoTime();
                            requests.add(graph.forkForTest(root));
                            fork += System.nanoTime() - beforeFork;
                            if (!candidate) graph.append(requests.get(u), input[u], 0, input[u].length-1, new int[0]);
                        }
                        if (candidate) graph.ingestPacked(requests,input);
'''+driver[b:]
(R/'src/StaggerQuestions.java').write_text(driver)
frozen=json.loads((parent/'ready.json').read_text())
cp=[str(parent/'classes'),*frozen['cp']]
subprocess.run(['javac','-g','--release','25','-cp',os.pathsep.join(cp),'-d',str(R/'classes'),str(R/'src/StaggerQuestions.java')],check=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=[R/'prepare.py',R/'run.py',R/'protocol.md',R/'src/StaggerQuestions.java',*sorted((R/'classes').rglob('*.class'))]
(R/'ready.json').write_text(json.dumps({'inputs':{str(p):sha(p) for p in files},'cp':cp},indent=2)+'\n')
