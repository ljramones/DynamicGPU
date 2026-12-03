#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#include "dynamis_metal.h"
#include <stdio.h>
#include <string.h>

struct DGDevice { id<MTLDevice> device; id<MTLCommandQueue> queue; id<MTLCommandQueue> transfer; };
struct DGBuffer { id<MTLBuffer> buffer; };
struct DGPipeline { id<MTLComputePipelineState> pipeline; };
// ABI 5: timeline fences as MTLSharedEvents. Host waits use a shared event listener and a semaphore, not polling.
typedef struct DGEvent { id<MTLSharedEvent> event; } DGEvent;
static MTLSharedEventListener *listener(void) {
    static MTLSharedEventListener *shared = nil; static dispatch_once_t once;
    dispatch_once(&once, ^{ shared = [[MTLSharedEventListener alloc] init]; });
    return shared;
}

#include <math.h>
static void s15_open(DGBatch *,int);
struct DGBatch {
    int s15;
    DGDevice *device; id<MTLCommandBuffer> command; id<MTLComputeCommandEncoder> encoder; dispatch_semaphore_t done; int completed;
    // per-dispatch timing (dg_batch_profile): a counter sample pair per dispatch, and CPU/GPU clock samples at commit
    id<MTLCounterSampleBuffer> samples; uint32_t sampleDispatches, nextDispatch; MTLTimestamp cpu0, gpu0;
    int labelled;   // a debug group is open for the current dispatch
};
static _Thread_local char errorText[4096];
static _Thread_local char deviceName[1024];
static void error(NSString *message) { snprintf(errorText, sizeof(errorText), "%s", message.UTF8String ?: "Unknown Metal failure"); }
#define START @autoreleasepool { @try { errorText[0] = 0;
#define END(value) } @catch (NSException *e) { error(e.reason); return value; } }
uint32_t dg_abi(void) { return 6; }
const char *dg_error(void) { return errorText; }
int dg_device_count(void) { START NSArray *a = MTLCopyAllDevices(); int n = (int)a.count; [a release]; return n; END(-1) }
DGDevice *dg_device_open(int index) { START
    NSArray *a = MTLCopyAllDevices();
    if (index < 0 || (NSUInteger)index >= a.count) { error(@"Metal device index unavailable"); [a release]; return NULL; }
    DGDevice *d = calloc(1, sizeof(*d)); if (!d) { [a release]; error(@"Device wrapper allocation failed"); return NULL; }
    d->device = [a[index] retain]; [a release]; d->queue = [d->device newCommandQueue];
    if (!d->queue) { error(@"newCommandQueue failed"); [d->device release]; free(d); return NULL; } return d;
END(NULL) }
const char *dg_device_name(DGDevice *d) { START snprintf(deviceName, sizeof(deviceName), "%s", d->device.name.UTF8String); return deviceName; END(NULL) }
int dg_device_core_count(DGDevice *d) { START
    CFMutableDictionaryRef match = IORegistryEntryIDMatching(d->device.registryID);
    if (!match) return 0;
    io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault, match);
    if (!service) return 0;
    CFTypeRef value = IORegistryEntryCreateCFProperty(service, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
    IOObjectRelease(service);
    if (!value) return 0;
    int cores = 0;
    if (CFGetTypeID(value) == CFNumberGetTypeID()) {
        if (!CFNumberGetValue((CFNumberRef)value, kCFNumberIntType, &cores)) cores = 0;
    }
    CFRelease(value);
    return cores > 0 ? cores : 0;
END(0) }
int dg_device_caps(DGDevice *d, uint64_t *out) { START
    MTLSize t = d->device.maxThreadsPerThreadgroup; out[0] = d->device.maxBufferLength; out[1] = t.width; out[2] = t.height; out[3] = t.depth; return 0;
END(-1) }
// ABI 6: the most threadgroup memory a kernel may use.
uint64_t dg_device_group_memory(DGDevice *d) { START return d->device.maxThreadgroupMemoryLength; END(0) }
int dg_device_features(DGDevice *d, uint64_t *out) { START
    uint64_t f = 0; id<MTLDevice> m = d->device;
    if ([m supportsFamily:MTLGPUFamilyApple7]) f |= 1;
    if ([m supportsFamily:MTLGPUFamilyApple8]) f |= 2;
    if ([m supportsFamily:MTLGPUFamilyApple9]) f |= 4;
    if ([m supportsFamily:MTLGPUFamilyMac2]) f |= 8;
    if ([m supportsFamily:MTLGPUFamilyMetal3]) f |= 16;
    out[0] = f; return 0;
END(-1) }
int dg_device_memory(DGDevice *d, uint64_t *out) { START
    out[0] = d->device.recommendedMaxWorkingSetSize; out[1] = d->device.currentAllocatedSize; return 0;
END(-1) }
DGEvent *dg_event_create(DGDevice *d) { START
    DGEvent *e = calloc(1, sizeof(*e)); if (!e) { error(@"event allocation failed"); return NULL; }
    e->event = [d->device newSharedEvent]; if (!e->event) { free(e); error(@"newSharedEvent failed"); return NULL; }
    e->event.signaledValue = 0; return e;
END(NULL) }
uint64_t dg_event_value(DGEvent *e) { START return e->event.signaledValue; END(0) }
int dg_event_signal(DGEvent *e, uint64_t value) { START e->event.signaledValue = value; return 0; END(-1) }
int dg_event_wait(DGEvent *e, uint64_t value, int64_t nanos) { START
    if (e->event.signaledValue >= value) return 1;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0); dispatch_retain(sem);   // one reference for the handler
    [e->event notifyListener:listener() atValue:value block:^(id<MTLSharedEvent> ev, uint64_t v) { (void) ev; (void) v; dispatch_semaphore_signal(sem); dispatch_release(sem); }];
    long r = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, nanos)); dispatch_release(sem);
    return r == 0 || e->event.signaledValue >= value ? 1 : 0;
END(-1) }
void dg_event_release(DGEvent *e) { START if (e) { [e->event release]; free(e); } END() }
// ABI 5, interop: the native objects behind the bridge's wrappers (unretained; valid while the wrapper lives).
void *dg_device_native(DGDevice *d) { START return (void *) d->device; END(NULL) }
void *dg_queue_native(DGDevice *d) { START return (void *) d->queue; END(NULL) }
void *dg_buffer_native(DGBuffer *b) { START return (void *) b->buffer; END(NULL) }
void *dg_event_native(DGEvent *e) { START return (void *) e->event; END(NULL) }
void dg_device_release(DGDevice *d) { START if (d) { [d->queue release]; [d->transfer release]; [d->device release]; free(d); } END() }
DGBuffer *dg_buffer_create(DGDevice *d, uint64_t bytes, int privateStorage) { START
    id<MTLBuffer> b = [d->device newBufferWithLength:bytes options:privateStorage ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared];
    if (!b) { error(@"Metal buffer allocation failed (size/storage unsupported or memory exhausted)"); return NULL; }
    DGBuffer *v = calloc(1, sizeof(*v)); if (!v) { [b release]; error(@"Buffer wrapper allocation failed"); return NULL; } v->buffer = b; return v;
END(NULL) }
void *dg_buffer_contents(DGBuffer *b) { START return b->buffer.contents; END(NULL) }
void dg_buffer_release(DGBuffer *b) { START if (b) { [b->buffer release]; free(b); } END() }
// ABI 6: a pipeline with function constants: ids[i] (the function-constant index) set to the 32 bits values[i],
// interpreted as the constant's declared type (uint, int, float or bool). A function declaring constants is always
// specialized, so constants without values take the defaults the source gives them.
DGPipeline *dg_pipeline_create_specialized(DGDevice *d, const void *bytes, uint64_t size, int source, const char *entry,
        const uint32_t *ids, const uint32_t *values, uint32_t count) { START
    NSError *e = nil; id<MTLLibrary> library;
    if (source) {
        NSString *text = [[NSString alloc] initWithBytes:bytes length:size encoding:NSUTF8StringEncoding];
        if (!text) { error(@"Invalid UTF-8 MSL source"); return NULL; }
        // IEEE 754 by default. MTLMathModeSafe alone still fuses a*b + c into one rounding (measured on macOS 27),
        // so the source is compiled with fp contraction off; a kernel may opt back in with its own
        // `#pragma METAL fp contract(fast)`. #line 1 keeps compiler diagnostics on the caller's line numbers.
        MTLCompileOptions *options = [MTLCompileOptions new]; NSString *compiled = text;
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            compiled = [@"#pragma METAL fp contract(off)\n#line 1\n" stringByAppendingString:text];
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        library = [d->device newLibraryWithSource:compiled options:options error:&e]; [options release]; [text release];
    } else {
        dispatch_data_t data = dispatch_data_create(bytes, size, dispatch_get_global_queue(0, 0), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        library = [d->device newLibraryWithData:data error:&e]; dispatch_release(data);
    }
    if (!library) { error(e.localizedDescription); return NULL; }
    NSString *name = [NSString stringWithUTF8String:entry];
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (!function) { [library release]; error([NSString stringWithFormat:@"Metal entry point not found: %s", entry]); return NULL; }
    NSDictionary<NSString *, MTLFunctionConstant *> *declared = function.functionConstantsDictionary;
    if (count > 0 || declared.count > 0) {
        MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
        for (uint32_t i = 0; i < count; i++) {
            MTLFunctionConstant *c = nil;
            for (MTLFunctionConstant *k in declared.allValues) if (k.index == ids[i]) { c = k; break; }
            if (!c) { [cv release]; [function release]; [library release]; error([NSString stringWithFormat:@"%s has no function constant %u", entry, ids[i]]); return NULL; }
            uint32_t v = values[i]; bool b = v != 0;
            switch (c.type) {
                case MTLDataTypeUInt: case MTLDataTypeInt: case MTLDataTypeFloat: [cv setConstantValue:&v type:c.type atIndex:ids[i]]; break;
                case MTLDataTypeBool: [cv setConstantValue:&b type:MTLDataTypeBool atIndex:ids[i]]; break;
                default: [cv release]; [function release]; [library release]; error([NSString stringWithFormat:@"function constant %u has an unsupported type", ids[i]]); return NULL;
            }
        }
        [function release];
        function = [library newFunctionWithName:name constantValues:cv error:&e]; [cv release];
        if (!function) { [library release]; error(e.localizedDescription); return NULL; }
    }
    [library release];
    id<MTLComputePipelineState> p = [d->device newComputePipelineStateWithFunction:function error:&e]; [function release];
    if (!p) { error(e.localizedDescription); return NULL; }
    DGPipeline *v = calloc(1, sizeof(*v)); if (!v) { [p release]; error(@"Pipeline wrapper allocation failed"); return NULL; } v->pipeline = p; return v;
END(NULL) }
DGPipeline *dg_pipeline_create(DGDevice *d, const void *bytes, uint64_t size, int source, const char *entry) {
    return dg_pipeline_create_specialized(d, bytes, size, source, entry, NULL, NULL, 0);
}
uint64_t dg_pipeline_threads(DGPipeline *p) { START return p->pipeline.maxTotalThreadsPerThreadgroup; END(0) }
// ABI 6: max threads per group (register-limited), the SIMD-group width, and the static threadgroup memory.
int dg_pipeline_limits(DGPipeline *p, uint64_t *out) { START
    out[0] = p->pipeline.maxTotalThreadsPerThreadgroup; out[1] = p->pipeline.threadExecutionWidth;
    out[2] = p->pipeline.staticThreadgroupMemoryLength; return 0;
END(-1) }
void dg_pipeline_release(DGPipeline *p) { START if (p) { [p->pipeline release]; free(p); } END() }
// ABI 5: a batch on queue q (0 compute, 1 transfer). The transfer queue is a second command queue, made on first use;
// Metal runs command queues concurrently, and blit work can use the copy engine.
DGBatch *dg_batch_create_on(DGDevice *d, int q) { START
    id<MTLCommandQueue> target = d->queue;
    if (q == 1) {
        if (!d->transfer) { d->transfer = [d->device newCommandQueue]; if (!d->transfer) { error(@"newCommandQueue failed"); return NULL; } }
        target = d->transfer;
    }
    DGBatch *b = calloc(1, sizeof(*b)); if (!b) { error(@"Batch allocation failed"); return NULL; }
    b->device = d; b->command = [[target commandBuffer] retain]; if(b->command)s15_open(b,q);
    if (!b->command) { error(@"Metal command buffer allocation failed"); free(b); return NULL; } return b;
END(NULL) }
DGBatch *dg_batch_create(DGDevice *d) { START
    DGBatch *b = calloc(1, sizeof(*b)); if (!b) { error(@"Batch allocation failed"); return NULL; }
    b->device = d; b->command = [[d->queue commandBuffer] retain];
    if (!b->command) { error(@"Metal command buffer allocation failed"); free(b); return NULL; } return b;
END(NULL) }
// Consecutive dispatches share one compute encoder (serial dispatch: each completes, and its writes are visible,
// before the next begins); it is ended before a blit and at commit. One encoder per dispatch cost the GPU ~4 us each.
static void end_compute(DGBatch *b) { if (b->encoder) { [b->encoder endEncoding]; [b->encoder release]; b->encoder = nil; } }
// Diagnostic-only extension for the original Metal bridge. Zero mode uses its original command path.
#define S15_TOTAL 418
static const char *s15_labels[]={"norm.rms","qgemm.skinny","qgemm.skinny","qgemm.skinny","rope","rope","kv.write","attention.decode","attention.combine","qgemm.skinny","norm.rms","qgemm.skinny.q4k.fused-up-gate","qgemm.skinny"};
typedef struct {
    int mode, stratum, batches, dispatches, labels, shapes, weights, count, err, sealed, active, d4, d6, nkv, natt, params, grids; uint32_t keys, split, splits;
    uint64_t t0, t1, g0, g1;
    int64_t command_ns;
    uint32_t ord[S15_TOTAL];
    id<MTLCounterSampleBuffer> samples;
} S15Capture;
static _Thread_local S15Capture s15;
static _Thread_local DGBuffer *s15_weights[225];
static _Thread_local uint64_t s15_offsets[225];
static int s15_kind(int i){return i<416?i%13:(i==416?0:1);}
static const char *s15_expected(int i){return i<416?s15_labels[i%13]:(i==416?"norm.rms":"qgemm.skinny");}
static void s15_error(int code){if(!s15.err)s15.err=code;}
int s15_arm(int mode,int stratum){
    if(s15.mode || mode<1 || mode>4 || stratum<0 || stratum>31)return -1;
    memset(&s15,0,sizeof(s15));s15.mode=mode;s15.stratum=stratum;return 0;
}
static int s15_selected(int i){
    if(s15.mode==1)return 0;
    if(s15.mode==2) return i<416 && (s15_kind(i)==7 || s15_kind(i)==8) && (i/13)%8==s15.stratum;
    if(i>=416)return 1;
    if(s15.mode==3)return 1;
    return s15.mode==2 ? (i/13)%8==s15.stratum : i/13==s15.stratum;
}
static void s15_open(DGBatch *b,int q){
    if(!s15.mode)return;
    if(q!=0||++s15.batches!=1){s15_error(1);return;}
    b->s15=1;
}
static int s15_alloc(DGBatch *b){
    id<MTLDevice> m=b->device->device;
    if(![m supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])return -1;
    id<MTLCounterSet> counter=nil;
    for(id<MTLCounterSet> c in m.counterSets)if([c.name isEqualToString:MTLCommonCounterSetTimestamp])counter=c;
    if(!counter)return -1;
    MTLCounterSampleBufferDescriptor *d=[MTLCounterSampleBufferDescriptor new];d.counterSet=counter;d.storageMode=MTLStorageModeShared;
    // Two tail counters and 4, 32, or 1 complete layers.
    d.sampleCount=2*(s15.mode==3?418:(s15.mode==2?8:15));
    NSError *err=nil;s15.samples=[m newCounterSampleBufferWithDescriptor:d error:&err];[d release];
    return s15.samples?0:-1;
}
static int s15_begin(DGBatch *b){
    if(!b->s15)return 0;
    int i=s15.dispatches;
    if(i>=S15_TOTAL){s15_error(2);return 0;}
    if(!s15_selected(i))return 0;
    if(!s15.samples && s15_alloc(b)){s15_error(3);return 0;}
    end_compute(b);
    MTLComputePassDescriptor *d=[MTLComputePassDescriptor computePassDescriptor];
    d.sampleBufferAttachments[0].sampleBuffer=s15.samples;
    d.sampleBufferAttachments[0].startOfEncoderSampleIndex=2*s15.count;
    d.sampleBufferAttachments[0].endOfEncoderSampleIndex=2*s15.count+1;
    b->encoder=[[b->command computeCommandEncoderWithDescriptor:d] retain];
    if(!b->encoder){s15_error(4);return -1;}
    s15.ord[s15.count++]=i;s15.active=1;return 0;
}
static void s15_label(DGBatch *b,const char *label){
    if(!b->s15)return;
    if(s15.labels!=s15.dispatches || s15.dispatches>=S15_TOTAL) s15_error(5);
    else if (s15.dispatches<416 && s15_kind(s15.dispatches)==12) {
        if (!strcmp(label,"qgemm.skinny.q4k.down")) ++s15.d4;
        else if (!strcmp(label,"qgemm.skinny.q6k.down")) ++s15.d6;
        else s15_error(5);
    } else if (s15.dispatches<416 && (s15_kind(s15.dispatches)==2 || s15_kind(s15.dispatches)==3)) {
        if (!strcmp(label,"qgemm.skinny.q4k.kv") || !strcmp(label,"qgemm.skinny.q6k.kv")) ++s15.nkv; else s15_error(14);
    } else if (s15.dispatches<416 && s15_kind(s15.dispatches)==7) {
        const char *env=getenv("STEP19_ATTENTION_LABEL");
        if (strcmp(label,env?env:"attention.decode")) s15_error(15); else ++s15.natt;
    } else if (strcmp(label,s15_expected(s15.dispatches))) s15_error(5);
    s15.labels++;
}
static void s15_binding(DGBatch *b,DGBuffer *buffer,uint64_t offset,uint32_t slot){
    if(!b->s15||s15.dispatches>=S15_TOTAL)return;
    int i=s15.dispatches,k=s15_kind(i),n=-1;
    switch(k) {case 1:n=0;break;case 2:n=1;break;case 3:n=2;break;case 9:n=3;break;case 11:n=slot==2?5:4;break;case 12:n=6;break;}
    if(n<0 || (slot!=1 && !(slot==2 && k==11)))return;
    int key=i==417?224:(i/13)*7+n;
    if(!s15_weights[key]){
        for(int j=0;j<225;j++)if(s15_weights[j]==buffer && s15_offsets[j]==offset)s15_error(6);
        s15_weights[key]=buffer;s15_offsets[key]=offset;
    }else if(s15_weights[key]!=buffer || s15_offsets[key]!=offset)s15_error(7);
    s15.weights++;
}
static void s15_params(DGBatch *b,const void *p,uint64_t len){
    if(!b->s15||s15.dispatches>=S15_TOTAL)return;
    int i=s15.dispatches,k=s15_kind(i);
    if(k==7) {
        if(len<60){s15_error(16);return;}
        uint32_t v[15];memcpy(v,p,sizeof(v));
        unsigned split=atoi(getenv("STEP19_SPLIT"));
        if(v[0]!=32||v[1]!=8||v[2]!=1||v[4]!=128||v[7]!=1||v[9]!=split||v[11]!=64||v[12]!=0||v[14]!=0||v[8]!=(v[3]+split-1)/split)s15_error(17);
        if(s15.params && (s15.keys!=v[3]||s15.split!=v[9]))s15_error(18);
        s15.params++;s15.keys=v[3];s15.split=v[9];s15.splits=v[8];return;
    }
    if(!(k==1||k==9))return;
    if(len<68){s15_error(8);return;}
    uint32_t v[17];memcpy(v,p,sizeof(v));uint32_t n=i==417?128256:(k==2||k==3?1024:4096);
    if(v[0]!=1||v[1]!=n||v[2]!=(k==12?14336:4096)||v[16]!=(k==9||k==12))s15_error(9);
    s15.shapes++;
}
static void s15_end(DGBatch *b){
    if(!b->s15)return;
    if(s15.active){end_compute(b);s15.active=0;}
    s15.dispatches++;
}
static void s15_commit(DGBatch *b){
    if(b->s15 && s15.samples)[b->device->device sampleTimestamps:&s15.t0 gpuTimestamp:&s15.g0];
}
static void s15_close(DGBatch *b){
    if(!b->s15)return;
    if(s15.samples)[b->device->device sampleTimestamps:&s15.t1 gpuTimestamp:&s15.g1];
    CFTimeInterval lo=b->command.GPUStartTime,hi=b->command.GPUEndTime;
    s15.command_ns=llround((hi-lo)*1e9);s15.sealed=1;
}
int s15_take(int64_t *out,int capacity){
    @autoreleasepool {
        if(capacity<12+3*S15_TOTAL || !s15.mode)return -1;
        int expected=s15.mode==1?0:(s15.mode==3?418:(s15.mode==2?8:15));
        if(!s15.sealed||s15.batches!=1||s15.dispatches!=418||s15.labels!=418||s15.shapes!=65||s15.nkv!=64||s15.natt!=32||s15.params!=32||s15.grids!=32||s15.d4!=16||s15.d6!=16||s15.weights!=225||s15.count!=expected||s15.command_ns<=0)s15_error(10);
        out[0]=s15.mode;out[1]=s15.stratum;out[2]=s15.batches;out[3]=s15.dispatches;out[4]=s15.labels;
        out[5]=s15.shapes;out[6]=s15.weights;out[7]=s15.count;out[8]=s15.command_ns;out[9]=s15.t1-s15.t0;out[10]=s15.g1-s15.g0;
        if(s15.samples) {
            NSData *d=[s15.samples resolveCounterRange:NSMakeRange(0,2*s15.count)];
            if(!d||d.length<sizeof(MTLCounterResultTimestamp)*2*s15.count||s15.t1<=s15.t0||s15.g1<=s15.g0)s15_error(11);
            else {
                const MTLCounterResultTimestamp *v=(const MTLCounterResultTimestamp *)d.bytes;
                double ns=(double)(s15.t1-s15.t0)/(double)(s15.g1-s15.g0);
                for(int j=0;j<s15.count;j++){
                    uint64_t lo=v[j*2].timestamp, hi=v[j*2+1].timestamp;
                    if(lo==MTLCounterErrorValue||hi==MTLCounterErrorValue||hi<=lo||lo<s15.g0||hi>s15.g1){s15_error(12);break;}
                    out[12+j*3]=s15.ord[j];out[13+j*3]=llround((lo-s15.g0)*ns);out[14+j*3]=llround((hi-s15.g0)*ns);
                }
            }
            [s15.samples release];
        }
        out[11]=s15.err;int status=s15.err;s15.mode=0;s15.samples=nil;return status;
    }
}

static void s19_grid(DGBatch *b,unsigned x,unsigned y,unsigned z){ if(b->s15 && s15_kind(s15.dispatches)==7){s15.grids++;if(x!=1||y!=8||z!=s15.splits)s15_error(19);} }

// Waits are encoded before the batch's first command; signals just before commit.
int dg_batch_wait_event(DGBatch *b, DGEvent *e, uint64_t value) { START end_compute(b); [b->command encodeWaitForEvent:e->event value:value]; return 0; END(-1) }
int dg_batch_signal_event(DGBatch *b, DGEvent *e, uint64_t value) { START end_compute(b); [b->command encodeSignalEvent:e->event value:value]; return 0; END(-1) }
int dg_copy(DGBatch *b, DGBuffer *src, uint64_t so, DGBuffer *dst, uint64_t off, uint64_t bytes) { START
    end_compute(b);
    id<MTLBlitCommandEncoder> e = [b->command blitCommandEncoder]; if (!e) { error(@"Blit encoder unavailable"); return -1; }
    [e copyFromBuffer:src->buffer sourceOffset:so toBuffer:dst->buffer destinationOffset:off size:bytes]; [e endEncoding]; return 0;
END(-1) }
int dg_upload(DGBatch *b, DGBuffer *dst, uint64_t offset, const void *data, uint64_t bytes) { START
    id<MTLBuffer> stage = [b->device->device newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
    if (!stage) { error(@"Upload staging allocation failed"); return -1; }
    DGBuffer source = {stage}; int result = dg_copy(b, &source, 0, dst, offset, bytes); [stage release]; return result;
END(-1) }
int dg_fill(DGBatch *b, DGBuffer *dst, uint64_t offset, uint64_t bytes, uint32_t pattern) { START
    id<MTLBuffer> stage = [b->device->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!stage) { error(@"Fill staging allocation failed"); return -1; }
    uint32_t *words = stage.contents; for (uint64_t i = 0; i < bytes / 4; ++i) words[i] = pattern;
    DGBuffer source = {stage}; int result = dg_copy(b, &source, 0, dst, offset, bytes); [stage release]; return result;
END(-1) }
// Profiling: Apple GPUs sample counters at stage (encoder) boundaries only, so each dispatch gets its own encoder
// with a start and end timestamp sample.
int dg_batch_profile(DGBatch *b, uint32_t dispatches) { START
    if (dispatches == 0) return 0;
    id<MTLDevice> m = b->device->device;
    if (![m supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) { error(@"no stage-boundary counter sampling"); return -1; }
    id<MTLCounterSet> timestamps = nil;
    for (id<MTLCounterSet> set in m.counterSets) if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) timestamps = set;
    if (!timestamps) { error(@"no timestamp counter set"); return -1; }
    MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
    d.counterSet = timestamps; d.storageMode = MTLStorageModeShared; d.sampleCount = 2 * dispatches;
    NSError *e = nil; b->samples = [m newCounterSampleBufferWithDescriptor:d error:&e]; [d release];
    if (!b->samples) { error(e ? e.localizedDescription : @"counter sample buffer allocation failed"); return -1; }
    b->sampleDispatches = dispatches; b->nextDispatch = 0; return 0;
END(-1) }
int dg_compute_begin(DGBatch *b, DGPipeline *p) { START if(s15_begin(b)<0)return -1;
    if (b->samples && b->nextDispatch < b->sampleDispatches) {
        end_compute(b);
        MTLComputePassDescriptor *pd = [MTLComputePassDescriptor computePassDescriptor];
        pd.sampleBufferAttachments[0].sampleBuffer = b->samples;
        pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * b->nextDispatch;
        pd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * b->nextDispatch + 1;
        b->encoder = [[b->command computeCommandEncoderWithDescriptor:pd] retain];
        if (!b->encoder) { error(@"Compute encoder unavailable"); return -1; }
    } else if (!b->encoder) {
        b->encoder = [[b->command computeCommandEncoder] retain]; if (!b->encoder) { error(@"Compute encoder unavailable"); return -1; }
    }
    [b->encoder setComputePipelineState:p->pipeline]; return 0;
END(-1) }
// ABI 5: a debug group around the next dispatch (Xcode GPU captures show it); dg_compute_dispatch pops it.
int dg_compute_label(DGBatch *b, const char *label) { START s15_label(b,label);
    if (!b->encoder) { error(@"no compute encoder"); return -1; }
    [b->encoder pushDebugGroup:[NSString stringWithUTF8String:label]]; b->labelled = 1; return 0;
END(-1) }
int dg_compute_buffer(DGBatch *b, DGBuffer *buffer, uint64_t offset, uint32_t slot) { START s15_binding(b,buffer,offset,slot); [b->encoder setBuffer:buffer->buffer offset:offset atIndex:slot]; return 0; END(-1) }
int dg_compute_parameters(DGBatch *b, const void *data, uint64_t bytes, uint32_t slot) { START s15_params(b,data,bytes); [b->encoder setBytes:data length:bytes atIndex:slot]; return 0; END(-1) }
int dg_compute_dispatch(DGBatch *b, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t lx, uint32_t ly, uint32_t lz) { START s19_grid(b,gx,gy,gz);
    [b->encoder dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(lx, ly, lz)];
    if (b->labelled) { [b->encoder popDebugGroup]; b->labelled = 0; }
    if (b->samples && b->nextDispatch < b->sampleDispatches) { end_compute(b); b->nextDispatch++; } s15_end(b);
    return 0;
END(-1) }
// ABI 5: a dispatch whose threadgroup counts the GPU reads from a buffer (three uint32 at offset).
int dg_compute_dispatch_indirect(DGBatch *b, DGBuffer *args, uint64_t offset, uint32_t lx, uint32_t ly, uint32_t lz) { START
    [b->encoder dispatchThreadgroupsWithIndirectBuffer:args->buffer indirectBufferOffset:offset threadsPerThreadgroup:MTLSizeMake(lx, ly, lz)];
    if (b->labelled) { [b->encoder popDebugGroup]; b->labelled = 0; }
    if (b->samples && b->nextDispatch < b->sampleDispatches) { end_compute(b); b->nextDispatch++; } s15_end(b);
    return 0;
END(-1) }
int dg_commit(DGBatch *b) { START
    end_compute(b);
    if (b->samples) [b->device->device sampleTimestamps:&b->cpu0 gpuTimestamp:&b->gpu0];
    // A completion handler signals a semaphore so dg_wait can block instead of polling. The handler holds its own
    // reference to the semaphore: it may run after dg_batch_release.
    b->done = dispatch_semaphore_create(0);
    dispatch_semaphore_t sem = b->done; dispatch_retain(sem);
    [b->command addCompletedHandler:^(id<MTLCommandBuffer> cb) { (void) cb; dispatch_semaphore_signal(sem); dispatch_release(sem); }];
    s15_commit(b); [b->command commit]; return 0;
END(-1) }
int dg_wait(DGBatch *b, int64_t nanos) { START
    if (b->completed) return 1;
    if (!b->done) { error(@"batch not committed"); return -1; }
    if (dispatch_semaphore_wait(b->done, dispatch_time(DISPATCH_TIME_NOW, nanos)) != 0) return 0;
    b->completed = 1; return 1;
END(-1) }
int dg_status(DGBatch *b) { START
    if (b->command.status == MTLCommandBufferStatusError) { error(b->command.error.localizedDescription); return -1; }
    return b->command.status == MTLCommandBufferStatusCompleted ? 1 : 0;
END(-1) }
// The profiled dispatches' GPU nanoseconds (ABI 4). GPU ticks become nanoseconds through the CPU clock: the CPU and
// GPU timestamps sampled at commit and now give the ratio. sampleTimestamps reports the CPU timestamp in
// nanoseconds (measured on an M4 Max: converting it again as mach ticks made every time 125/3 too large).
int dg_dispatch_times(DGBatch *b, int64_t *out, uint32_t count) { START
    if (!b->samples || count > b->sampleDispatches) { error(@"batch was not profiled for that many dispatches"); return -1; }
    NSData *data = [b->samples resolveCounterRange:NSMakeRange(0, 2 * count)];
    if (!data) { error(@"counter samples unavailable"); return -1; }
    const MTLCounterResultTimestamp *t = (const MTLCounterResultTimestamp *) data.bytes;
    MTLTimestamp cpu1, gpu1; [b->device->device sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
    double cpuNanos = (double) (cpu1 - b->cpu0), gpuTicks = (double) (gpu1 - b->gpu0);
    double nanosPerTick = gpuTicks > 0 && cpuNanos > 0 ? cpuNanos / gpuTicks : 1.0;
    for (uint32_t k = 0; k < count; k++) {
        uint64_t s = t[2 * k].timestamp, e = t[2 * k + 1].timestamp;
        out[k] = s == MTLCounterErrorValue || e == MTLCounterErrorValue || e < s ? -1 : (int64_t) ((e - s) * nanosPerTick + 0.5);
    }
    return 0;
END(-1) }
double dg_gpu_seconds(DGBatch *b) { START
    CFTimeInterval start = b->command.GPUStartTime, end = b->command.GPUEndTime;
    return end > start ? end - start : -1.0;
END(-1.0) }
void dg_batch_release(DGBatch *b) { START if (b) { s15_close(b); if (b->encoder) { [b->encoder endEncoding]; [b->encoder release]; } [b->command release]; if (b->done) dispatch_release(b->done); [b->samples release]; free(b); } END() }
