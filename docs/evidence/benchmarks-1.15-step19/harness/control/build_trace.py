"""Compile the attention-only Metal counter probe for the frozen Step 18 combined graph."""
from pathlib import Path
import hashlib,json,subprocess
here=Path(__file__).resolve().parents[1]/'trace'
old=Path('/private/tmp/step18-depth')
native=Path('/private/tmp/step18-joint/gpu/dynamis-gpu-metal/src/main/native')
def edit(src,a,b):
    if src.count(a)!=1:raise ValueError(a)
    return src.replace(a,b)
c=(old/'counters.inc').read_text()
c=edit(c,'active, d4, d6;', 'active, d4, d6, nkv, natt, params, grids; uint32_t keys, split, splits;')
c=edit(c,'if(i>=416)return 1;', '''if(s15.mode==2) return i<416 && (s15_kind(i)==7 || s15_kind(i)==8) && (i/13)%8==s15.stratum;
    if(i>=416)return 1;''')
c=c.replace('s15.mode==2?54:15','s15.mode==2?8:15')
c=edit(c,'} else if (strcmp(label,s15_expected(s15.dispatches)))', '''} else if (s15.dispatches<416 && (s15_kind(s15.dispatches)==2 || s15_kind(s15.dispatches)==3)) {
        if (!strcmp(label,"qgemm.skinny.q4k.kv") || !strcmp(label,"qgemm.skinny.q6k.kv")) ++s15.nkv; else s15_error(14);
    } else if (s15.dispatches<416 && s15_kind(s15.dispatches)==7) {
        const char *env=getenv("STEP19_ATTENTION_LABEL");
        if (strcmp(label,env?env:"attention.decode")) s15_error(15); else ++s15.natt;
    } else if (strcmp(label,s15_expected(s15.dispatches)))''')
c=edit(c,'if(!(k==1||k==2||k==3||k==9))return;', '''if(k==7) {
        if(len<60){s15_error(16);return;}
        uint32_t v[15];memcpy(v,p,sizeof(v));
        unsigned split=atoi(getenv("STEP19_SPLIT"));
        if(v[0]!=32||v[1]!=8||v[2]!=1||v[4]!=128||v[7]!=1||v[9]!=split||v[11]!=64||v[12]!=0||v[14]!=0||v[8]!=(v[3]+split-1)/split)s15_error(17);
        if(s15.params && (s15.keys!=v[3]||s15.split!=v[9]))s15_error(18);
        s15.params++;s15.keys=v[3];s15.split=v[9];s15.splits=v[8];return;
    }
    if(!(k==1||k==9))return;''')
c=edit(c,'s15.shapes!=129','s15.shapes!=65||s15.nkv!=64||s15.natt!=32||s15.params!=32||s15.grids!=32')
c+='\nstatic void s19_grid(DGBatch *b,unsigned x,unsigned y,unsigned z){ if(b->s15 && s15_kind(s15.dispatches)==7){s15.grids++;if(x!=1||y!=8||z!=s15.splits)s15_error(19);} }\n'
(here/'counters.inc').write_text(c)
prepare=Path('/private/tmp/nnjava-step15-4k/java/prepare.py').read_text()
part=prepare[prepare.index('stock='):prepare.index('orig=json')]
part=edit(part,"'-framework','Metal'", "'-framework','Metal','-framework','IOKit'")
part=edit(part,"src=build/'dynamis_metal.m'",'''hook('int dg_compute_dispatch(DGBatch *b, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t lx, uint32_t ly, uint32_t lz)','s19_grid(b,gx,gy,gz);')
src=build/'dynamis_metal.m' ''')
build=here/'bridge';build.mkdir(exist_ok=True)
exec(part,dict(native=native,here=here,build=build,subprocess=subprocess))
t=(old/'Timeline.java').read_text()
(here/'Timeline.java').write_text(t)
cp=json.loads(Path('/private/tmp/step18-joint/arms.json').read_text())['both']
subprocess.run(['javac','-d',str(here/'classes'),'-cp',':'.join(cp),here/'Timeline.java'],check=True)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
(here/'build.json').write_text(json.dumps({str(f):sha(f) for f in [here/'counters.inc',here/'Timeline.java',here/'bridge/libstep15metal.dylib',native/'dynamis_metal.m',here/'bridge/dynamis_metal.m',*map(Path,cp)]},indent=2))
