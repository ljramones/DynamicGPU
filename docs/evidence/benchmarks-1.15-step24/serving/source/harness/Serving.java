package org.dynamisengine.nn.inference.llama31metal;

import java.io.*;
import java.lang.foreign.*;
import java.nio.file.*;
import java.security.MessageDigest;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.locks.LockSupport;

public class Serving {
    static final int DEPTH=32768,STEPS=24;
    static final LlamaModel.PrefillPrecision ALLOW=LlamaModel.PrefillPrecision.ALLOW_FP16_AT_512;
    record Scenario(String name,int[] arrivals,List<String> arms) {}
    static final List<Scenario> TRACES=List.of(
        new Scenario("single",new int[]{0},List.of("independent","packed0")),
        new Scenario("burst2",new int[]{0,0},List.of("independent","group","packed0")),
        new Scenario("burst4",new int[]{0,0,0,0},List.of("independent","group","packed0")),
        new Scenario("stagger4",new int[]{0,50,100,150},List.of("independent","group","packed0","packed50","packed150")),
        new Scenario("sparse4",new int[]{0,1000,2000,3000},List.of("independent","group","packed0","packed150"))
    );
    static int[] ledger(Path p) throws IOException {
        List<String> lines=Files.readAllLines(p);int[] out=new int[lines.size()-1];
        for(int i=0;i<out.length;i++){String[] pair=lines.get(i+1).split(",");if(Integer.parseInt(pair[0])!=i)throw new AssertionError();out[i]=Integer.parseInt(pair[1]);}
        return out;
    }
    static class Reply {
        final int user,step; final float[] logits; final int token; final long begin,ready;
        long shipped,received;
        Reply(int user,int step,float[] logits,int token,long begin,long ready) {
            this.user=user;this.step=step;this.logits=logits;this.token=token;this.begin=begin;this.ready=ready;
        }
    }
    static final class Consumer implements AutoCloseable {
        private final BlockingQueue<Reply> inbox=new LinkedBlockingQueue<>();
        private final Thread client;
        private final Reply stop=new Reply(-1,-1,null,-1,0,0);
        Consumer(int id){
            client=Thread.ofPlatform().name("step24-client-"+id).start(()->{
                try { for (;;) { var next=inbox.take(); if(next==stop)return; next.received=System.nanoTime(); } }
                catch(InterruptedException e){throw new AssertionError(e);}
            });
        }
        void send(Reply r){r.shipped=System.nanoTime();inbox.add(r);}
        @Override public void close() throws InterruptedException {inbox.add(stop);client.join();}
    }
    record Run(long start,long end,long[] arrival,long[] admission,List<Reply> replies,List<long[]> ingests) {}
    static void sleepUntil(long t){while(t>System.nanoTime())LockSupport.parkNanos(Math.max(1,t-System.nanoTime()));}
    static List<Integer> arrived(int[] state,long[] arrival,long now){
        var ready=new ArrayList<Integer>();for(int j=0;j<state.length;j++)if(state[j]==0 && arrival[j]<=now)ready.add(j);return ready;
    }
    static Reply output(int user,int step,float[] scores,long begin,LlamaModel.Sampler sampler){
        long ready=System.nanoTime();int token=sampler.next(scores);
        return new Reply(user,step,scores,token,begin,ready);
    }
    static void publish(Reply q,boolean group,Consumer[] clients,List<Reply> records,int[][] emitted,int n){
        records.add(q);
        if(!group){clients[q.user].send(q);return;}
        emitted[q.step][0]++;
        if(emitted[q.step][0]==n)for(Reply r:records)if(r.step==q.step)clients[r.user].send(r);
    }
    static Run trial(LlamaModel model,LlamaModel.Session root,Scenario s,String arm,int[][] questions,int[][] steps) throws Exception{
        int n=s.arrivals.length;var branches=new LlamaModel.Session[n];var clients=new Consumer[n];
        var samplers=new LlamaModel.Sampler[n];long[] arrival=new long[n],admission=new long[n];
        int[] state=new int[n];int[][] emitted=new int[STEPS][1];var replies=new ArrayList<Reply>();var ingests=new ArrayList<long[]>();
        for(int u=0;u<n;u++){clients[u]=new Consumer(u);samplers[u]=new LlamaModel.Sampler(0,u);}
        long start=System.nanoTime();for(int u=0;u<n;u++)arrival[u]=start+s.arrivals[u]*1_000_000L;
        boolean pack=arm.startsWith("packed"),group=arm.equals("group");
        long deadline=(pack?Integer.parseInt(arm.substring(6)):0)*1_000_000L;
        int roundRobin=0;
        try{
            while(replies.size()<n*STEPS){
                long now=System.nanoTime();var cohort=arrived(state,arrival,now);
                long due=Long.MAX_VALUE;
                if(!cohort.isEmpty())due=arrival[cohort.getFirst()]+deadline;
                if(!cohort.isEmpty() && (!pack || now>=due || cohort.size()==n)){
                    if(!pack || cohort.size()==1){
                        int u=cohort.getFirst();admission[u]=System.nanoTime();branches[u]=root.fork(ALLOW);
                        long begin=System.nanoTime();var scores=branches[u].prefill(questions[u]);
                        var reply=output(u,0,scores,begin,samplers[u]);state[u]=1;
                        ingests.add(new long[]{1L<<u,begin,reply.ready});
                        publish(reply,group,clients,replies,emitted,n);
                    }else{
                        var handles=new ArrayList<LlamaModel.PendingQuestion>();long mask=0;
                        try{
                            for(int u:cohort){admission[u]=System.nanoTime();branches[u]=root.fork(ALLOW);handles.add(branches[u].question(questions[u]));mask|=1L<<u;}
                            long begin=System.nanoTime();model.ingestQuestions(handles);ingests.add(new long[]{mask,begin,System.nanoTime()});
                            for(int i=0;i<handles.size();i++){int u=cohort.get(i);long finish=System.nanoTime();var scores=handles.get(i).finish();
                                var reply=output(u,0,scores,finish,samplers[u]);state[u]=1;publish(reply,false,clients,replies,emitted,n);}
                        }finally{handles.forEach(LlamaModel.PendingQuestion::close);}
                    }
                    continue;
                }
                int u=-1;
                for(int j=0;j<n;j++){
                    int index=(roundRobin+j)%n;
                    if(state[index]>0 && state[index]<STEPS && (!group || emitted[state[index]-1][0]==n)){
                        u=index;break;
                    }
                }
                if(u>=0){
                    int step=state[u]++;roundRobin=(u+1)%n;long begin=System.nanoTime();
                    var scores=branches[u].decode(steps[step][u]);var reply=output(u,step,scores,begin,samplers[u]);
                    publish(reply,group,clients,replies,emitted,n);continue;
                }
                for(int j=0;j<n;j++)if(state[j]==0 && arrival[j]>now)due=Math.min(due,arrival[j]);
                if(due==Long.MAX_VALUE)throw new AssertionError("Scheduler stalled");
                sleepUntil(due);
            }
        }finally{
            for(var c:clients)if(c!=null)c.close();
            for(var b:branches)if(b!=null)b.close();
        }
        long end=replies.stream().mapToLong(x->x.received).max().orElseThrow();
        return new Run(start,end,arrival,admission,replies,ingests);
    }
    static class Sink implements AutoCloseable {
        final PrintWriter events,groups,ingests;
        final Path vectors;final Set<String> written=new HashSet<>();final Map<String,String> seen=new HashMap<>();
        Sink(Path out)throws Exception{
            events=new PrintWriter(Files.newBufferedWriter(out.resolve("events.csv")));groups=new PrintWriter(Files.newBufferedWriter(out.resolve("groups.csv")));
            ingests=new PrintWriter(Files.newBufferedWriter(out.resolve("ingest.csv")));vectors=out.resolve("vectors");Files.createDirectory(vectors);
            events.println("trace,block,slot,arm,user,step,arrival,admission,work_begin,logits_ready,server_released,client_received,token,sha256");
            groups.println("trace,block,slot,arm,start,end");
            ingests.println("trace,block,slot,arm,user_mask,start,end");
        }
        void save(Scenario s,int block,int slot,String arm,Run run) throws Exception {
            groups.printf("%s,%d,%d,%s,%d,%d%n",s.name,block,slot,arm,run.start,run.end);
            for(long[] g:run.ingests)ingests.printf("%s,%d,%d,%s,%d,%d,%d%n",s.name,block,slot,arm,g[0],g[1],g[2]);
            for(Reply r:run.replies){
                if (r.received<r.shipped || r.shipped<r.ready || r.begin<run.admission[r.user] || run.admission[r.user]<run.arrival[r.user])throw new AssertionError();
                byte[] a=Boundary.bytes(r.logits);String sha=HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(a));
                if(written.add(sha))Files.write(vectors.resolve(sha+".f32"),a);
                String key=s.name+"|"+arm+"|"+r.user+"|"+r.step;
                // Deadline grouping can change with load; retain all distinct complete vectors for scoring.
                seen.putIfAbsent(key,sha);
                events.printf("%s,%d,%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%s%n",s.name,block,slot,arm,r.user,r.step,
                        run.arrival[r.user],run.admission[r.user],r.begin,r.ready,r.shipped,r.received,r.token,sha);
            }
            events.flush();ingests.flush();groups.flush();
        }
        public void close(){events.close();groups.close();ingests.close();}
    }
    static void calibrate(PrintWriter out) throws Throwable {
        String lib=System.getProperty("dynamisgpu.metal.library");if(lib==null)return;
        var sym=SymbolLookup.libraryLookup(Path.of(lib),Arena.global()).find("step24_host_time").orElseThrow();
        var time=Linker.nativeLinker().downcallHandle(sym,FunctionDescriptor.of(ValueLayout.JAVA_DOUBLE));
        for(int i=0;i<12;i++){long beg=System.nanoTime();long nativeNs=Math.round((double)time.invokeExact()*1e9);long end=System.nanoTime();out.printf("%d,%d,%d%n",beg,nativeNs,end);}out.flush();
    }
    public static void main(String[] args) throws Throwable {
        Path out=Path.of(args[1]);
        if(args[2].equals("closure")){
            var dir=Path.of("/private/tmp/step24-serving/repo/nnjava-gguf-metal");
            var command=List.of("mvn","-q","-o","-Dmaven.repo.local=/private/tmp/step18-rope/m2","-Dnnjava.test.gguf="+args[0],
                    "-DargLine=--enable-native-access=ALL-UNNAMED","-Dtest=PackedQuestionsHardwareTest","test");
            var proc=new ProcessBuilder(command).directory(dir.toFile()).inheritIO().start();if(proc.waitFor()!=0)throw new AssertionError("JUnit hardware test failed");
            var xml=dir.resolve("target/surefire-reports/TEST-org.dynamisengine.nn.inference.llama31metal.PackedQuestionsHardwareTest.xml");
            Files.copy(xml,out.resolve("hardware.xml"));return;
        }
        boolean reverse=args[2].equals("confirm");
        Path fixture=Path.of("/private/tmp/step23-fixture/fixture");int[] prefix=ledger(fixture.resolve("prefix.csv"));
        if(prefix.length!=DEPTH)throw new AssertionError();
        int[][] q=new int[4][];for(int u=0;u<4;u++)q[u]=ledger(fixture.resolve("question-"+u+".csv"));
        List<String> stepLines=Files.readAllLines(fixture.resolve("steps.csv"));int[][] steps=new int[STEPS][4];
        for(int i=0;i<STEPS;i++){var row=stepLines.get(i+1).split(",");for(int u=0;u<4;u++)steps[i][u]=Integer.parseInt(row[u+1]);}
        try(var model=LlamaModel.open(Path.of(args[0]),DEPTH+2048,ALLOW);var root=model.session();var sink=new Sink(out);var clock=new PrintWriter(Files.newBufferedWriter(out.resolve("clock.csv")))){
            clock.println("java_before,native_ns,java_after");calibrate(clock);
            long before=System.nanoTime();float[] logits=root.prefill(prefix);long after=System.nanoTime();
            Files.writeString(out.resolve("prefix.txt"),(after-before)+" "+HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(Boundary.bytes(logits)))+"\n");
            for(var arm:List.of("independent","group","packed0")){var s=TRACES.get(2);sink.save(s,-1,0,arm,trial(model,root,s,arm,q,steps));}
            // Rotate the beginning of each block and reverse arm order in a fresh native-library control process.
            for(int block=0;block<4;block++)for(int j=0;j<TRACES.size();j++){
                var s=TRACES.get((block+(reverse?TRACES.size()-1-j:j))%TRACES.size());
                for(int slot=0;slot<s.arms.size();slot++){
                    String arm=s.arms.get(Math.floorMod(block+(reverse?s.arms.size()-1-slot:slot),s.arms.size()));
                    System.out.printf("%s block %d slot %d %s%n",s.name,block,slot,arm);System.out.flush();
                    sink.save(s,block,slot,arm,trial(model,root,s,arm,q,steps));
                }
            }
            calibrate(clock);if(root.position()!=DEPTH)throw new AssertionError();
        }
    }
}
