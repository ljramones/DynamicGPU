#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include "Timeline.h"
#include "gguf.h"
#include <libproc.h>
#include <mach/mach_time.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <vector>
using std::string;
namespace {
std::filesystem::path output;
std::mutex mx;
std::map<uintptr_t,string> tensorNames;
struct Weight { uint64_t end; string name; };
std::map<uint64_t,Weight> offsets;
std::map<uintptr_t,std::pair<uint64_t,uint64_t>> region;
std::map<uintptr_t,string> pipelines;
std::map<std::pair<NSUInteger,NSUInteger>,string> layouts;
std::map<std::pair<NSUInteger,NSUInteger>,string> imported;
std::set<string> graphRows;
string fileName;
std::atomic<int> mode{0}; // 0 plain, 1 map, 2 sparse
int trial, token, shift;
std::atomic<bool> graphSurvey{false};
bool stageOK=false,dispatchOK=false;
thread_local bool handling=false;
struct Guard {bool prev;Guard():prev(handling){handling=true;}~Guard(){handling=prev;}};
__strong id<MTLDevice> device;
__strong id<MTLCounterSampleBuffer> counters;
MTLTimestamp cpu0,gpu0;
constexpr NSUInteger cap=4096;
std::atomic<unsigned> nextSample;
std::atomic<unsigned> encoders;
std::atomic<unsigned> commits;
struct Record {
    int trial,token;unsigned encoder,ordinal,slot;bool selected;
    string pipeline,role,weights;unsigned gx,gy,gz,tx,ty,tz;
    double ns=-1;
};
struct Counts { int trial,token; unsigned encoders,dispatches,samples,commits; double span; };
std::vector<Record> recs,ledger;
std::vector<Counts> totals;
std::vector<id<MTLCommandBuffer>> commands;
string csv(string x) {
    for(char &c:x)if(c==',' || c=='\n' || c=='\r')c='|';
    return x;
}
string roleForWeight(const string& n) {
    if(n=="output.weight")return "vocab";
    for(auto q:{"attn_q","attn_k","attn_v","attn_output","ffn_up","ffn_gate","ffn_down"})
        if(n.ends_with(string(".")+q+".weight"))return q;
    return {};
}
string tensor(id<MTLBuffer> b,NSUInteger off) {
    if(!b || b.storageMode==MTLStorageModePrivate || b.storageMode==MTLStorageModeMemoryless)return {};
    const auto ptr=(uintptr_t)b.contents, at=ptr+off;
    if(!ptr || off>=b.length)return {};
    std::lock_guard l(mx);
    auto named=tensorNames.find(at);
    if(named!=tensorNames.end()){
        if(!roleForWeight(named->second).empty()){auto k=std::make_pair(b.length,off);auto f=layouts.find(k);if(f==layouts.end())layouts[k]=named->second;else if(f->second!=named->second)f->second="ambiguous";}
        return named->second;
    }
    auto saved=imported.find({b.length,off});
    if(saved!=imported.end() && saved->second!="ambiguous")return saved->second;
    auto reg=region.find(ptr);
    if(reg==region.end()){
        proc_regionwithpathinfo info{};uint64_t base=0,len=0;
        int size=proc_pidinfo(getpid(),PROC_PIDREGIONPATHINFO,ptr,&info,sizeof(info));
        if(size==sizeof(info) && fileName==info.prp_vip.vip_path && ptr>=info.prp_prinfo.pri_address){
            base=info.prp_prinfo.pri_offset+ptr-info.prp_prinfo.pri_address;
            len=info.prp_prinfo.pri_size-(ptr-info.prp_prinfo.pri_address);
        }
        reg=region.emplace(ptr,std::make_pair(base,len)).first;
    }
    if(off>=reg->second.second)return {};
    auto it=offsets.upper_bound(reg->second.first+off);
    if(it==offsets.begin())return {};
    --it;
    if(reg->second.first+off==it->first) return it->second.name;
    return {};
}
string role(const string& p,const std::set<string>& names){
    std::set<string> matched;
    for(auto &n:names){auto r=roleForWeight(n);if(!r.empty())matched.insert(r);}
    string out;
    for(auto &r:matched){if(!out.empty())out+="+";out+=r;}
    if(!out.empty())return out;
    if(p.find("flash_attn")!=p.npos || p.find("flash_attention")!=p.npos) return "attention";
    if(p.find("swiglu")!=p.npos || p.find("silu")!=p.npos || p.find("_glu")!=p.npos) return "ffn_activation";
    if(p.find("mul_mv")!=p.npos || p.find("mul_mm")!=p.npos || p.find("mul_mat")!=p.npos) return "unmapped_matmul";
    return "other";
}
void noteTensor(ggml_tensor *t){
    if(!t || !t->data)return;
    string name=t->name;
    if(name.ends_with(".weight") || name.starts_with("cache_k_l") || name.starts_with("cache_v_l")){
        auto f=tensorNames.find((uintptr_t)t->data);
        if(f==tensorNames.end() || name.size()<f->second.size())tensorNames[(uintptr_t)t->data]=name;
    }
}
string functionName(id<MTLComputePipelineState> p) {
    if(!p)return {};
    std::lock_guard l(mx);auto it=pipelines.find((uintptr_t)(__bridge void*)p);
    if(it!=pipelines.end())return it->second;
    return p.label.UTF8String ?: "(unlabeled)";
}
}
bool timeline_graph(ggml_tensor* t,bool ask,void*) {
    if(!ask)return true;
    if(graphSurvey && t) {
        std::lock_guard l(mx);noteTensor(t);
        std::ostringstream line;line<<csv(t->name)<<','<<csv(ggml_op_desc(t));
        for(int i=0;i<GGML_MAX_SRC;i++)if(t->src[i]){noteTensor(t->src[i]);noteTensor(t->src[i]->view_src);line<<','<<csv(t->src[i]->name);}
        graphRows.insert(line.str());
    }
    return false; // GGML does not stop/synchronize for any node.
}
struct Arg {
    enum Kind { none,buf,bytes } kind=none;
    __strong id<MTLBuffer> buffer=nil;
    NSUInteger off=0;
    __strong NSData *data=nil;
};
@interface RoleEncoder:NSObject {
@public __strong id<MTLCommandBuffer> cb;
    __strong id<MTLComputeCommandEncoder> real;
    __strong id<MTLComputePipelineState> pipe;
    MTLDispatchType dispatchType;
    unsigned number,idx;std::array<Arg,32> args;
    std::array<NSUInteger,32> shared;std::array<bool,32> usedShared;
    std::set<string> weights;
    std::vector<NSString*> groups;
}
-(instancetype)initWithBuffer:(id<MTLCommandBuffer>)b encoder:(id<MTLComputeCommandEncoder>)e type:(MTLDispatchType)t;
@end
@implementation RoleEncoder
-(instancetype)initWithBuffer:(id<MTLCommandBuffer>)b encoder:(id<MTLComputeCommandEncoder>)e type:(MTLDispatchType)t {
    self=[super init];if(self){cb=b;real=e;dispatchType=t;number=encoders++;idx=0;shared.fill(0);usedShared.fill(false);}return self;
}
-(id)forwardingTargetForSelector:(SEL)s { return real; }
-(BOOL)respondsToSelector:(SEL)s { return [super respondsToSelector:s] || [real respondsToSelector:s]; }
-(void)setComputePipelineState:(id<MTLComputePipelineState>)p {pipe=p;[real setComputePipelineState:p];}
-(void)setBytes:(const void*)b length:(NSUInteger)n atIndex:(NSUInteger)i {
    if(i>=args.size())abort();
    args[i].kind=Arg::bytes;args[i].data=[NSData dataWithBytes:b length:n];args[i].buffer=nil;[real setBytes:b length:n atIndex:i];
}
-(void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    if(i>=args.size())abort();
    auto &a=args[i];a.kind=Arg::buf;a.buffer=b;a.off=o;a.data=nil;
    auto name=tensor(b,o);if(!name.empty())weights.insert(name);[real setBuffer:b offset:o atIndex:i];
}
-(void)setThreadgroupMemoryLength:(NSUInteger)n atIndex:(NSUInteger)i {
    if(i>=shared.size())abort();usedShared[i]=true;shared[i]=n;[real setThreadgroupMemoryLength:n atIndex:i];
}
-(void)memoryBarrierWithScope:(MTLBarrierScope)s { [real memoryBarrierWithScope:s]; }
-(void)pushDebugGroup:(NSString*)g {groups.push_back(g);[real pushDebugGroup:g];}
-(void)popDebugGroup {if(!groups.empty())groups.pop_back();[real popDebugGroup];}
-(void)change:(NSInteger)slot {
    for(NSUInteger i=0;i<groups.size();i++)[real popDebugGroup];[real endEncoding];
    MTLComputePassDescriptor *p=[MTLComputePassDescriptor computePassDescriptor];p.dispatchType=dispatchType;
    if(slot>=0){auto a=p.sampleBufferAttachments[0];a.sampleBuffer=counters;a.startOfEncoderSampleIndex=2*slot;a.endOfEncoderSampleIndex=2*slot+1;}
    { Guard g; real=[cb computeCommandEncoderWithDescriptor:p]; }
    for(NSString*g:groups)[real pushDebugGroup:g];
    if(pipe)[real setComputePipelineState:pipe];
    for(NSUInteger i=0;i<args.size();i++){const auto&a=args[i];if(a.kind==Arg::buf)[real setBuffer:a.buffer offset:a.off atIndex:i];else if(a.kind==Arg::bytes)[real setBytes:a.data.bytes length:a.data.length atIndex:i];}
    for(NSUInteger i=0;i<shared.size();i++)if(usedShared[i])[real setThreadgroupMemoryLength:shared[i] atIndex:i];
}
-(void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    auto pipeline=functionName(pipe);string named;for(auto&n:weights){if(!named.empty())named+='|';named+=n;}
    bool sel=mode==2 && (idx%64)==(unsigned)(token+shift)%64 && (dispatchOK||stageOK) && counters;
    unsigned slot=sel?nextSample++:0;if(sel && 2*slot+1>=cap)abort();
    if(sel){if(dispatchOK)[real sampleCountersInBuffer:counters atSampleIndex:2*slot withBarrier:YES];else [self change:slot];}
    [real dispatchThreadgroups:g threadsPerThreadgroup:t];
    if(sel){if(dispatchOK)[real sampleCountersInBuffer:counters atSampleIndex:2*slot+1 withBarrier:YES];else [self change:-1];}
    Record row{trial,token,number,idx++,slot,sel,pipeline,role(pipeline,weights),named,(unsigned)g.width,(unsigned)g.height,(unsigned)g.depth,(unsigned)t.width,(unsigned)t.height,(unsigned)t.depth};
    weights.clear();std::lock_guard l(mx);recs.emplace_back(std::move(row));
}
-(void)endEncoding {[real endEncoding];}
@end
namespace {
std::set<std::pair<Class,SEL>> hooked;
template<typename F>void hook(Class cls,SEL sel,F make){
    Method m=class_getInstanceMethod(cls,sel);if(!m)throw std::runtime_error("Missing Metal API "+string(sel_getName(sel)));
    while(class_getSuperclass(cls) && class_getInstanceMethod(class_getSuperclass(cls),sel)==m)cls=class_getSuperclass(cls);
    if(!hooked.emplace(cls,sel).second)return;
    IMP old=method_getImplementation(m);method_setImplementation(m,imp_implementationWithBlock(make(old)));
}
struct Calibration {int trial,token;uint64_t c0,g0,c1,g1;};
struct Stamp {int trial,token;unsigned slot;uint64_t start,end;};
std::vector<Calibration> calibrations;std::vector<Stamp> stamps;
std::map<std::pair<int,string>,unsigned> freq;
std::map<string,unsigned> inventory;
}
void timeline_setup(const string &model,const string &out){
    @autoreleasepool {
        fileName=std::filesystem::canonical(model).string();output=out;
        gguf_context *gg=gguf_init_from_file(model.c_str(),{true,nullptr});
        if(!gg)throw std::runtime_error("GGUF metadata could not be read");
        for(int64_t i=0;i<gguf_get_n_tensors(gg);i++){
            auto start=gguf_get_data_offset(gg)+gguf_get_tensor_offset(gg,i);
            offsets[start]={start+gguf_get_tensor_size(gg,i),gguf_get_tensor_name(gg,i)};
        }
        gguf_free(gg);
        if(const char*source=std::getenv("DG15_LAYOUT")){
            std::ifstream db(source); string line;
            while(std::getline(db,line)){std::istringstream in(line);string n,o,name;if(std::getline(in,n,',') && n!="buffer_bytes" && std::getline(in,o,',') && std::getline(in,name))imported[{std::stoull(n),std::stoull(o)}]=name;}
        }
        device=MTLCreateSystemDefaultDevice();if(!device)throw std::runtime_error("No Metal device");
        stageOK=[device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary];
        dispatchOK=[device supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary];
        id<MTLCounterSet> times=nil;
        for(id<MTLCounterSet> s in device.counterSets)if([s.name isEqualToString:MTLCommonCounterSetTimestamp])times=s;
        if(times && (dispatchOK||stageOK)){
            MTLCounterSampleBufferDescriptor *d=[MTLCounterSampleBufferDescriptor new];d.counterSet=times;d.storageMode=MTLStorageModeShared;d.sampleCount=cap;
            NSError* err=nil;counters=[device newCounterSampleBufferWithDescriptor:d error:&err];
        }
        std::ofstream capfile(output/"metal-capabilities.csv");capfile<<"device,stage_sampling,dispatch_sampling,counter_buffer,ggml_ask_only_graph\n"<<device.name.UTF8String<<','<<stageOK<<','<<dispatchOK<<','<<(bool)counters<<','<<(std::getenv("DG15_NO_CALLBACK")==nullptr)<<'\n';
        hook(object_getClass(device),@selector(newComputePipelineStateWithFunction:error:),[](IMP orig){
            return ^id<MTLComputePipelineState>(id dev,id<MTLFunction>fn,NSError**err){
                auto p=((id<MTLComputePipelineState>(*)(id,SEL,id<MTLFunction>,NSError**))orig)(dev,@selector(newComputePipelineStateWithFunction:error:),fn,err);
                if(p){std::lock_guard l(mx);pipelines[(uintptr_t)(__bridge void*)p]=fn.name.UTF8String ?: "(no function name)";}return p;
            };
        });
        auto q=[device newCommandQueue];
        for(id<MTLCommandBuffer>b in @[[q commandBuffer],[q commandBufferWithUnretainedReferences]]){
            Class cls=object_getClass(b);
            hook(cls,@selector(computeCommandEncoder),[](IMP orig){return ^id(id cmd){
                bool watch=mode.load()!=0&&!handling;Guard guard;
                id child=((id(*)(id,SEL))orig)(cmd,@selector(computeCommandEncoder));
                return watch?(id)[[RoleEncoder alloc]initWithBuffer:cmd encoder:child type:MTLDispatchTypeSerial]:child;
            };});
            hook(cls,@selector(computeCommandEncoderWithDispatchType:),[](IMP orig){return ^id(id cmd,MTLDispatchType type){
                bool watch=mode.load()!=0&&!handling;Guard guard;
                id child=((id(*)(id,SEL,MTLDispatchType))orig)(cmd,@selector(computeCommandEncoderWithDispatchType:),type);
                return watch?(id)[[RoleEncoder alloc]initWithBuffer:cmd encoder:child type:type]:child;
            };});
            hook(cls,@selector(commit),[](IMP orig){return ^(id<MTLCommandBuffer>cmd){
                if(mode.load()){std::lock_guard l(mx);commands.push_back(cmd);commits++;}
                ((void(*)(id,SEL))orig)(cmd,@selector(commit));
            };});
        }
    }
}
void timeline_begin(const string &request,int n,int i){
    graphSurvey=request=="capture" && i==0;
    int m=request=="map"?1:request=="trace"?2:0;
    if(!m){mode=0;return;}
    trial=n;token=i;shift=((n-1)*17)%64;nextSample=0;encoders=0;commits=0;
    recs.clear();commands.clear();[device sampleTimestamps:&cpu0 gpuTimestamp:&gpu0];
    mode=m;
}
void timeline_end(){
    graphSurvey=false;
    const int m=mode.exchange(0);if(!m)return;
    MTLTimestamp c1,g1;[device sampleTimestamps:&c1 gpuTimestamp:&g1];
    calibrations.push_back({trial,token,cpu0,gpu0,c1,g1});
    const double scale=(g1>gpu0 && c1>cpu0)?double(c1-cpu0)/double(g1-gpu0):-1;
    unsigned n=nextSample;NSData*raw=n?[counters resolveCounterRange:NSMakeRange(0,2*n)]:nil;
    auto t=raw?(MTLCounterResultTimestamp const*)raw.bytes:nullptr;
    double lo=1e99,hi=0;for(id<MTLCommandBuffer>cb:commands){
        if(cb.status!=MTLCommandBufferStatusCompleted)continue;
        if(cb.GPUStartTime>0 && cb.GPUEndTime>=cb.GPUStartTime){lo=std::min(lo,cb.GPUStartTime);hi=std::max(hi,cb.GPUEndTime);}
    }
    totals.push_back({trial,token,encoders,(unsigned)recs.size(),n,commits,(hi>=lo?(hi-lo)*1e9:-1)});
    for(auto &r:recs){
        if(r.selected && t && raw.length>=2*(r.slot+1)*sizeof(*t)){
            uint64_t a=t[2*r.slot].timestamp,b=t[2*r.slot+1].timestamp;
            stamps.push_back({trial,token,r.slot,a,b});
            if(a!=MTLCounterErrorValue && b!=MTLCounterErrorValue && b>=a && a && b && scale>0)r.ns=(b-a)*scale;
        }
        std::ostringstream stratum;stratum<<r.role<<','<<csv(r.pipeline)<<','<<csv(r.weights)<<','<<r.gx<<','<<r.gy<<','<<r.gz<<','<<r.tx<<','<<r.ty<<','<<r.tz;
        inventory[stratum.str()]++;
        auto key=std::make_pair(token,r.role);
        freq[key]++;
        if(r.selected || (m==1 && (token==0||token==63||token==64||token==127)))ledger.push_back(std::move(r));
    }
}
void timeline_flush(){
    std::ofstream graph(output/"graph.csv");graph<<"name,op,operands...\n";for(auto&line:graphRows)graph<<line<<'\n';
    std::ofstream db(output/"weight-layout.csv");db<<"buffer_bytes,offset,tensor\n";for(auto&[k,n]:layouts)db<<k.first<<','<<k.second<<','<<n<<'\n';
    if(totals.empty())return;
    auto file=[&](const char *name,const char *head){
        auto path=output/name;bool existing=std::filesystem::exists(path);
        std::ofstream f(path,std::ios::app);if(!existing)f<<head<<'\n';return f;
    };
    auto f=file("dispatches.csv","trial,offset,encoder,ordinal,sample_slot,sampled,metal_function,role,bound_weights,gx,gy,gz,tx,ty,tz,gpu_ns");
    f<<std::setprecision(15);for(auto&r:ledger)f<<r.trial<<','<<r.token<<','<<r.encoder<<','<<r.ordinal<<','<<r.slot<<','<<r.selected<<','<<csv(r.pipeline)<<','<<r.role<<','<<csv(r.weights)<<','<<r.gx<<','<<r.gy<<','<<r.gz<<','<<r.tx<<','<<r.ty<<','<<r.tz<<','<<r.ns<<'\n';
    auto c=file("coverage.csv","trial,offset,native_encoders,dispatches,selected_dispatches,native_commits,command_buffer_span_ns");
    for(auto&r:totals)c<<r.trial<<','<<r.token<<','<<r.encoders<<','<<r.dispatches<<','<<r.samples<<','<<r.commits<<','<<std::setprecision(15)<<r.span<<'\n';
    auto h=file("counts.csv","trial,offset,role,dispatches");for(auto&[k,v]:freq)h<<trial<<','<<k.first<<','<<k.second<<','<<v<<'\n';
    auto v=file("inventory.csv","trial,role,metal_function,bound_weights,gx,gy,gz,tx,ty,tz,dispatches");
    for(auto&[k,n]:inventory)v<<trial<<','<<k<<','<<n<<'\n';inventory.clear();
    auto a=file("calibration.csv","trial,offset,cpu_start_ns,gpu_start_ticks,cpu_end_ns,gpu_end_ticks");
    for(auto&r:calibrations)a<<r.trial<<','<<r.token<<','<<r.c0<<','<<r.g0<<','<<r.c1<<','<<r.g1<<'\n';
    auto s=file("samples.csv","trial,offset,slot,gpu_start_tick,gpu_end_tick");for(auto&r:stamps)s<<r.trial<<','<<r.token<<','<<r.slot<<','<<r.start<<','<<r.end<<'\n';
    ledger.clear();totals.clear();freq.clear();calibrations.clear();stamps.clear();commands.clear();recs.clear();
}
