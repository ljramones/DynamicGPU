#!/usr/bin/env python3
"""Keep neural-network implementations in NNJava and general kernels in DynamisGPU."""
from pathlib import Path
import re
import sys

root = Path(__file__).resolve().parents[1]
ml_name = re.compile(r'gguf|softmax|cross_?entropy|kv_?(?:cache|write|q8)|gemm|attention|'
                     r'gradient_?clip|quantized_?(?:gemm|matrix)|rms_?norm|layer_?norm|'
                     r'rotary_?embedding|(?<![a-z])(?:swiglu|gelu|silu|relu)(?![a-z])|optimizer|'
                     r'(?:^|_)rope(?:_|$)|sample_(?:chunks|shuffle|filter|bounds|merge|final)', re.I)
comments = re.compile(r'/\*.*?\*/|//[^\n]*', re.S)
kernel_sources = {'.slang', '.comp', '.metal', '.spv'}
failures = []
for module in root.glob('dynamis-gpu-*'):
    for path in (module / 'src/main').rglob('*'):
        if not path.is_file():
            continue
        if path.suffix in kernel_sources or path.suffix == '.java':
            # Graphics sampler APIs, pipeline option names and documentation are unrelated to ML.
            if ml_name.search(path.stem) or path.name in {'Sampler.java', 'Norms.java', 'Embedding.java'}:
                failures.append(path.relative_to(root))
                continue
        if path.suffix in {'.slang', '.comp', '.metal', '.java'}:
            if ml_name.search(comments.sub('', path.read_text())):
                failures.append(path.relative_to(root))
        if path.name == 'kernels.list':
            if any(ml_name.search(line.partition('#')[0]) for line in path.read_text().splitlines()):
                failures.append(path.relative_to(root))
if failures:
    sys.exit('ML kernel ownership belongs to NNJava:\n' + '\n'.join(map(str, failures)))
print('PASS: DynamisGPU kernel ownership')
