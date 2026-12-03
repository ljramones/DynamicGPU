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
