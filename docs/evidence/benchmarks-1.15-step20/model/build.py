"""Build the dynamic-length public Java and pinned llama.cpp clients; preserve model code paths."""
import hashlib,json,subprocess
from pathlib import Path
R=Path(__file__).resolve().parent; B=R/'build'
base=Path('/private/tmp/nnjava-step14-4k/session/build/native.cpp')
java=Path('/private/tmp/step19-model/rc-controller/RCResident.java').read_text().replace('RCResident','Resident20')
java=java.replace('static final int STEPS = 128, VOCAB = 128256;','static final int VOCAB = 128256;')
java=java.replace('int depth = Integer.parseInt(args[3]);','int depth = Integer.parseInt(args[3]);\n        int steps = Integer.parseInt(args[4]);')
java=java.replace('STEPS','steps')
java=java[:java.index('            var gf =')]+java[java.index('            System.out.println("ready");'):]
java='\n'.join(l for l in java.split('\n') if all(x not in l for x in ['StringBuilder routes =','if (routes != null)','routes.append(']))
(R/'Resident20.java').write_text(java)
c=base.read_text().replace('constexpr int decode_steps = 128, width = 128256, chunk_size = 512;', 'int decode_steps = 128;\nconstexpr int width = 128256, chunk_size = 512;')
c=c.replace('std::array<int64_t, decode_steps> step_ns{};', 'std::vector<int64_t> step_ns(decode_steps);')
c=c.replace('eval(pos, chunk_size, false);\n                host_logits(chunk_size - 1);','int count = std::min(chunk_size, prompt_size - pos);\n                eval(pos, count, false);\n                host_logits(count - 1);')
c=c.replace('bool context = argc==6', 'bool context = argc==7')
c=c.replace('if (depth!="4096" && depth!="32768") return 2;', 'if (depth!="4096" && depth!="24574" && depth!="32768") return 2;\n        decode_steps=std::stoi(argv[6]);\n        if (decode_steps!=512 && decode_steps!=128) return 2;')
(B/'native.cpp').write_text(c)
cp=json.loads(Path('/private/tmp/step19-kernels/rc/arms.json').read_text())['exact']
cmds=[['clang++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-I/opt/homebrew/include','-L/opt/homebrew/lib','-Wl,-rpath,/opt/homebrew/lib',str(B/'native.cpp'),'-lllama','-lggml','-lggml-base','-o',str(B/'native')],['javac','-cp',':'.join(cp),'-d',str(R/'classes'),str(R/'Resident20.java')]]
for cmd in cmds:subprocess.run(cmd,check=True)
def sha(p):
 with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
(B/'build.json').write_text(json.dumps(dict(commands=cmds,files={str(p):sha(p) for p in [base,B/'native.cpp',B/'native',R/'Resident20.java',R/'classes/Resident20.class']}),indent=2)+'\n')
