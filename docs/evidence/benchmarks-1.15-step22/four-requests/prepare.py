from pathlib import Path
import difflib
import hashlib
import json
import os
import subprocess

root = Path(__file__).resolve().parent
shared = Path('/private/tmp/step22-shared')
artifacts = Path('/private/tmp/step21-kernels/packages/both')
nn = Path('/private/tmp/step18-rope/nn')
runtime = '2438b75a49ac6c545187199f0326e038a8f01665'
path = 'nnjava-gguf-metal/src/main/java/org/dynamisengine/nn/inference/llama31metal/MetalGraph.java'
base = subprocess.check_output(['git', '-C', nn, 'show', f'{runtime}:{path}'], text=True)
start = base.index('    private void layer(')
end = base.index('    /** Validated input', start)
layer = base[start:end]
layer = layer.replace('private void layer(GpuCommandEncoder e, PagedKvCache.Sequence seq, int i, int start,int m,',
                      'private void layerFour(GpuCommandEncoder e, PagedKvCache.Sequence prefix, List<PagedKvCache.Sequence> requests, int i, int m,')
layer = layer.replace('GpuCommandEncoder.ErrorBatch ropeErrors)', 'GpuCommandEncoder.ErrorBatch ropeErrors, SharedModelAttention kernel, boolean candidate)')
begin = layer.index('        cache.write(')
finish = layer.index('        project(e,tokenOutput', begin)
layer = layer[:begin] + '''        for (int r = 0; r < requests.size(); ++r) {
            var seq = requests.get(r);
            try (var rowK = kr.slice(2L * KD * r, 2L * KD); var rowV = v.slice(2L * KD * r, 2L * KD)) {
                cache.write(e, i, seq, seq.tokens() - 1, rowK, rowV, 1, HD, KD);
            }
        }
        kernel.encode(e, attention, qr, tokenOutput, cache, prefix, requests, i, candidate);
''' + layer[finish:]
assert 'void layerFour' in layer
src = base[:end] + layer + (root/'append.java.inc').read_text() + '\n' + base[end:]
(root/'src/MetalGraph.java').write_text(src)
(root/'graph.patch').write_text(''.join(difflib.unified_diff(base.splitlines(True),src.splitlines(True),fromfile='stock/MetalGraph.java',tofile='research/MetalGraph.java')))
cp = json.loads((artifacts/'arms.json').read_text())['exact']
subprocess.run(['javac','--release','25','-g','-cp',os.pathsep.join(cp),'-d',str(root/'classes'),
                str(shared/'SharedPrefixProbe.java'),*map(str,sorted((root/'src').glob('*.java')))],check=True)
inputs = [root/'graph.patch',root/'append.java.inc',root/'protocol.md',root/'prepare.py',root/'run.py',
          shared/'SharedPrefixProbe.java',shared/'cascade.metal',*sorted((root/'src').glob('*.java')),
          *sorted((root/'classes').rglob('*.class')),*map(Path,cp)]
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
(root/'ready.json').write_text(json.dumps({'runtime':runtime,'step21_primitives':'102dea77',
    'inputs':{str(p):sha(p) for p in inputs},'cp':cp},indent=2)+'\n')
