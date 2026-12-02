"""Build a resident native client. The vendor libraries remain the installed Step 14 binaries."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess

b=Path(__file__).resolve().parent
original=Path('/private/tmp/nnjava-step14-4k/session/build/native.cpp')
src=original.read_text()
def put(a,z):
    global src
    if src.count(a)!=1:raise ValueError('Unexpected Step 14 source: '+a)
    src=src.replace(a,z)
put('#include "ggml-backend.h"','#include "Timeline.h"\n#include "ggml-backend.h"')
put('    ggml_backend_load_all_from_path','    timeline_setup(model_path,out);\n    ggml_backend_load_all_from_path')
put('    cp.offload_kqv = true;', '    cp.offload_kqv = true;\n    if (!std::getenv("DG15_NO_CALLBACK")) cp.cb_eval = timeline_graph;')
put('            std::string request;', '            std::string request; int timeline_trial=0; std::vector<std::vector<float>> oracle;')
put('request=="warm" || request=="bench"','request=="warm" || request=="bench" || request=="map" || request=="trace"')
put('                std::array<int64_t, decode_steps> step_ns{};', '''                ++timeline_trial; std::array<int64_t, decode_steps> step_ns{};
                if ((request=="trace" || request=="map") && oracle.empty()) {
                    oracle.resize(decode_steps,std::vector<float>(width)); for(int i=0;i<decode_steps;i++) {
                        std::ifstream check(out/("logits-"+std::to_string(prompt_size+i)+".f32"),std::ios::binary);
                        check.read((char*)oracle[i].data(),width*4); require(check.good(),"Missing full captured oracle");
                    }
                }''')
put('                    const auto start=Clock::now();','                    timeline_begin(request,timeline_trial,i);\n                    const auto start=Clock::now();')
put('                    step_ns[i]=ns(start,Clock::now());','                    step_ns[i]=ns(start,Clock::now());\n                    timeline_end();')
put('                    if (request=="capture") {','                    if (request=="trace" || request=="map") require(!std::memcmp(output.data(),oracle[i].data(),width*4),"Diagnostic logits differ from captured bytes");\n                    if (request=="capture") {')
put('                auto elapsed=ns(all,Clock::now());','                auto elapsed=ns(all,Clock::now());\n                timeline_flush();')
(b/'native.cpp').write_text(src)
subprocess.run(['clang++','-std=c++20','-O2','-Wall','-Wextra','-fobjc-arc','-fblocks','-framework','Foundation','-framework','Metal','-I/opt/homebrew/include','-L/opt/homebrew/lib','-Wl,-rpath,/opt/homebrew/lib',b/'native.cpp',b/'Timeline.mm','-lllama','-lggml','-lggml-base','-o',b/'native'],check=True)
for p in [b/'native',b/'native.cpp',b/'Timeline.mm',original]:print(sha256(p.read_bytes()).hexdigest(),p)
