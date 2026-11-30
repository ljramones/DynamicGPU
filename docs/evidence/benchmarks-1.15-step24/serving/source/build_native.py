from pathlib import Path
import subprocess
R=Path(__file__).resolve().parent
gpu=Path('/Users/larrymitchell/Dynamis/Layer2-Geometry-Animation/DynamisGPU')
n=R/'native';n.mkdir(exist_ok=True)
for ext in ('m','h'):
 name='dynamis_metal.'+ext
 src=subprocess.check_output(['git','-C',gpu,'show','102dea77:dynamis-gpu-metal/src/main/native/'+name],text=True)
 if ext=='m':
  src=src.replace('void dg_batch_release(DGBatch *b) { START if (b) {','''void dg_batch_release(DGBatch *b) { START if (b) {
    static FILE *trace;
    if (!trace && getenv("STEP24_GPU_TRACE")) trace = fopen(getenv("STEP24_GPU_TRACE"), "w");
    if (trace && b->command.GPUEndTime > 0) fprintf(trace, "%.9f,%.9f\\n", b->command.GPUStartTime, b->command.GPUEndTime);''')
  assert 'STEP24_GPU_TRACE' in src
  src='#include <stdio.h>\n#include <stdlib.h>\n#import <QuartzCore/QuartzCore.h>\n'+src+'\ndouble step24_host_time(void) { return CACurrentMediaTime(); }\n'
 (n/name).write_text(src)
subprocess.run(['xcrun','clang','-std=c11','-fno-objc-arc','-fblocks','-dynamiclib','-mmacosx-version-min=13.0','-framework','Foundation','-framework','Metal','-framework','IOKit','-framework','QuartzCore','-Wl,-install_name,@rpath/libdynamis_metal.dylib',str(n/'dynamis_metal.m'),'-o',str(n/'libdynamis_metal.dylib')],check=True)
