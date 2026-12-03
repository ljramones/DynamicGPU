// Untimed diagnostic. Tag the actual native pipeline at creation and capture its dispatched grid.
typedef struct {
    int armed, selected, labelled, groups, ordinary, exact, head2, combine;
    int bad, keys, width, parts, threads, blocks, calls;
} Route20;
static _Thread_local Route20 r20;
int s20_arm(void) {
    if (r20.armed) return -1;
    memset(&r20,0,sizeof(r20)); r20.armed=1; return 0;
}
static void s20_pipeline(int type) {
    if (r20.armed) { r20.selected=type; r20.labelled=0; }
}
static void s20_label(const char *label) {
    if (!r20.armed) return;
    int type = !strcmp(label,"attention.decode.head2") ? 4 : !strcmp(label,"attention.decode.exact256") ? 2 :
               !strcmp(label,"attention.decode") ? 1 : !strcmp(label,"attention.combine") ? 3 : 0;
    if (r20.selected!=type) r20.bad=1;
    r20.labelled=type;
}
static void s20_params(const void *p, uint64_t n) {
    if (!r20.armed || (r20.selected!=1 && r20.selected!=2 && r20.selected!=4)) return;
    if (n!=60) { r20.bad=2; return; }
    uint32_t v[15]; memcpy(v,p,sizeof(v));
    if (v[0]!=32 || v[1]!=8 || v[2]!=1 || v[4]!=128 || v[7]!=1 || v[9]!=(v[3]<=4096 ? 128 : 256) || v[11]!=64 || v[12] || v[14]) r20.bad=3;
    if (r20.keys && (r20.keys!=(int)v[3] || r20.parts!=(int)v[8])) r20.bad=4;
    r20.keys=v[3]; r20.width=v[9]; r20.parts=v[8];
    if (r20.parts!=(r20.keys+r20.width-1)/r20.width) r20.bad=5;
}
static void s20_grid(uint32_t x,uint32_t y,uint32_t z,uint32_t lx,uint32_t ly,uint32_t lz) {
    if (!r20.armed) return;
    r20.calls++;
    if (!r20.selected) return;
    if (r20.labelled!=r20.selected) r20.bad=6;
    if (r20.selected==3) { r20.combine++; return; }
    if (x!=(r20.selected==4 ? 2 : 1) || y!=8 || z!=r20.parts || lx!=128 || ly!=1 || lz!=1) r20.bad=7;
    r20.groups+=1; r20.blocks=x*y*z; r20.threads=lx*ly*lz;
    if(r20.selected==1) r20.ordinary++; else if(r20.selected==2) r20.exact++; else r20.head2++;
}
int s20_receipt(int *out) {
    if (!r20.armed) return -1;
    int v[]={r20.ordinary,r20.exact,r20.head2,r20.combine,r20.keys,r20.width,r20.parts,r20.blocks,r20.threads,r20.calls};
    memcpy(out,v,sizeof(v));
    int rc=r20.bad;
    if(!rc && (r20.groups!=32 || r20.combine!=32 || r20.calls!=418 || r20.keys<=0)) rc=8;
    r20.armed=0;
    return rc;
}
