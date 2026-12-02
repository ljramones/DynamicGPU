import json, hashlib, subprocess, os, shutil
from pathlib import Path
R=Path(__file__).parent.resolve()
OLD=Path('/private/tmp/step22-four')
def sha(f):
    with Path(f).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
previous=json.loads((OLD/'ready.json').read_text())
for f,h in previous['inputs'].items(): assert sha(f)==h,f
fact=json.loads((OLD/'fact-test/ready.json').read_text())
for f,h in fact['inputs'].items():assert sha(f)==h,f
stock=(OLD/'src/MetalGraph.java').read_text()
start=stock.index('    private void layer(');end=stock.index('    private void layerFour(')
layer=stock[start:end]
a=layer.index('    private void layer('); b=layer.index('        Layer b=')
layer='''    private void packedLayer(GpuCommandEncoder e, List<PagedKvCache.Sequence> requests, int i, int[] counts,
            int[] offsets, int[] starts, int m, GpuBuffer in, GpuBuffer out) {
'''+layer[b:]
layer=layer.replace('),ropeErrors);','),null);')
a=layer.index('        cache.write(');b=layer.index('        project(e,tokenOutput',a)
layer=layer[:a]+'''        for (int r = 0; r < requests.size(); r++)
            attendPrivate(e, requests.get(r), i, counts[r], offsets[r], starts[r]);
'''+layer[b:]
body=stock.replace('    private static void await(GpuSubmission s) {','    private void await(GpuSubmission s) {\n        graphSyncs++;').replace('throw new IllegalStateException("Metal submission timed out");','throw new IllegalStateException("Metal submission timed out");\n        graphGpuNs += s.gpuTime().map(Duration::toNanos).orElse(0L);')
mark='    @Override public void close() {'
assert body.count(mark)==1
body=body.replace(mark,(R/'ingest.inc').read_text()+layer+mark)
(R/'src/MetalGraph.java').write_text(body)
driver=(OLD/'fact-test/src/FourFacts.java').read_text().replace('class FourFacts','class BatchQuestions')
driver=driver.replace('boolean candidate=((pair+slot)&1)==0;', 'boolean candidate=((pair+slot+(args[4].equals("confirm")?1:0))&1)==0;')
needle='                log.println("pair,slot,route,fork_ns,private_ingest_ns,hot_ttft_ns,batch_total_ns,calls,outputs");'
driver=driver.replace(needle, '''                Isolate23.run(out,graph,device,root,input,inputs[0],inputs[1][0],helper);
                log.println("pair,slot,route,fork_ns,private_ingest_ns,hot_ttft_ns,batch_total_ns,calls,outputs,ingest_submissions,response_submissions,ingest_gpu_ns");''')
driver=driver.replace('                    long fork,privateIngest,','                    long ingestSubmissions, responseSubmissions, ingestGpu, fork,privateIngest,')
driver=driver.replace('''                        for(int u=0;u<USERS;u++)
                            graph.append(requests.get(u),input[u],0,input[u].length-1,new int[0]);''','''                        long before=graph.graphSubmissions(), beforeGpu=graph.graphGpuNs();
                        if (candidate) {
                            graph.ingestPacked(requests,input);
                        } else {
                            for(int u=0;u<USERS;u++) graph.append(requests.get(u),input[u],0,input[u].length-1,new int[0]);
                        }
                        ingestSubmissions=graph.graphSubmissions()-before;
                        ingestGpu=graph.graphGpuNs()-beforeGpu;
                        if(ingestSubmissions!=(candidate?1:4)) throw new IllegalStateException("submission count");''')
driver=driver.replace('graph.decodeFour(root,requests,inputs[r],helper,candidate)','graph.decodeFour(root,requests,inputs[r],helper,true)')
driver=driver.replace('                        var used=new','''                        responseSubmissions=graph.graphSubmissions()-before;
                        if(responseSubmissions!=STEPS+ingestSubmissions) throw new IllegalStateException("response submission count");
                        var used=new''')
driver=driver.replace('log.printf("%d,%d,%s,%d,%d,%d,%d,%d,%d%n",pair,slot,route,fork,privateIngest,first,end,STEPS,STEPS*USERS);','log.printf("%d,%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d%n",pair,slot,route,fork,privateIngest,first,end,STEPS,STEPS*USERS,ingestSubmissions,responseSubmissions,ingestGpu);')
driver=driver.replace('DEPTH+USERS*128','DEPTH+USERS*256')
assert 'Isolate23.run' in driver and 'helper,candidate' not in driver and 'graph.ingestPacked' in driver and 'responseSubmissions=graph' in driver
(R/'src/BatchQuestions.java').write_text(driver)
cp=[str(OLD/'classes'),*previous['cp']]
subprocess.run(['javac','-g','--release','25','-cp',os.pathsep.join(cp),'-d',str(R/'classes'),*map(str,(R/'src').glob('*.java'))],check=True)
pins=[R/'ingest.inc',R/'protocol.md',R/'prepare.py',R/'run.py',OLD/'ready.json',OLD/'fact-test/ready.json',Path('/private/tmp/step22-pinned/score'),*sorted((R/'src').glob('*.java')),*sorted((R/'classes').rglob('*.class'))]
(R/'ready.json').write_text(json.dumps({'sources':{str(f):sha(f) for f in pins},'fixtures':{'primary':sha(OLD/'fact-test/fixture/fixture.json'),'confirm':sha(Path('/private/tmp/step23-fixture/fixture/fixture.json'))},'cp':cp},indent=2)+'\n')
