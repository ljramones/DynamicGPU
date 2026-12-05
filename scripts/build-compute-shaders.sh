#!/bin/sh
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo"
mvn -q -o -pl dynamis-gpu-shaders compile 2>/dev/null || mvn -q -pl dynamis-gpu-shaders compile
finalize() {
  java -cp dynamis-gpu-shaders/target/classes org.dynamisengine.gpu.shaders.ShaderBuild --finalize-spirv "$2"
  spirv-val --target-env "$1" "$2"
}
for kernel in vector_add fp_strict error_report; do
  glslangValidator -V --target-env vulkan1.1 --source-entrypoint main -e "$kernel" \
    -I"$repo/dynamis-gpu-api/src/main/resources/org/dynamisengine/gpu/api/compute/shader" \
    "$repo/dynamis-gpu-test/src/main/resources/compute/$kernel.comp" \
    -o "$repo/dynamis-gpu-test/src/main/resources/compute/$kernel.spv"
  finalize vulkan1.1 "$repo/dynamis-gpu-test/src/main/resources/compute/$kernel.spv"
done
# DynamisGPU's own production kernels are Slang: scripts/build-slang-kernels.sh.

demo="$repo/dynamis-gpu-bench/src/main/resources/org/dynamisengine/meshforge/demo"
for shader in meshlet_triangle.mesh meshlet_triangle.frag; do
  glslangValidator -V --target-env vulkan1.2 "$demo/$shader" -o "$demo/$shader.spv"
  finalize vulkan1.2 "$demo/$shader.spv"
done
