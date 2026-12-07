#!/bin/sh
# Compile DynamisGPU's own Slang kernels with the dynamis-gpu-shaders tool (needs slangc; see ShaderBuild).
# The build uses the committed outputs; rerun this after editing a .slang file.
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo"
mvn -q -o -pl dynamis-gpu-shaders compile 2>/dev/null || mvn -q -pl dynamis-gpu-shaders compile
src="$repo/dynamis-gpu-api/src/main/slang"
java -cp dynamis-gpu-shaders/target/classes org.dynamisengine.gpu.shaders.ShaderBuild \
  --src "$src" --kernels "$src/kernels.list" \
  --out "$repo/dynamis-gpu-api/src/main/resources/org/dynamisengine/gpu/api/compute/spi/kernels"
tiers="$repo/dynamis-gpu-test/src/main/slang"
java -cp dynamis-gpu-shaders/target/classes org.dynamisengine.gpu.shaders.ShaderBuild \
  --src "$tiers" --kernels "$tiers/kernels.list" \
  --out "$repo/dynamis-gpu-test/src/main/resources/compute/tiers"
primitives="$repo/dynamis-gpu-kernels/src/main/slang"
java -cp dynamis-gpu-shaders/target/classes org.dynamisengine.gpu.shaders.ShaderBuild \
  --src "$primitives" --kernels "$primitives/kernels.list" \
  --out "$repo/dynamis-gpu-kernels/src/main/resources/org/dynamisengine/gpu/kernels/kernels"
geometry="$repo/dynamis-gpu-vectrix/src/main/slang"
java -cp dynamis-gpu-shaders/target/classes org.dynamisengine.gpu.shaders.ShaderBuild \
  --src "$geometry" --kernels "$geometry/kernels.list" \
  --out "$repo/dynamis-gpu-vectrix/src/main/resources/org/dynamisengine/gpu/vectrix/kernels"
python3 "$repo/scripts/gen-noise-lattice.py"
noise="$repo/dynamis-gpu-noise/src/main/slang"
java -cp dynamis-gpu-shaders/target/classes org.dynamisengine.gpu.shaders.ShaderBuild \
  --src "$noise" --kernels "$noise/kernels.list" \
  --out "$repo/dynamis-gpu-noise/src/main/resources/org/dynamisengine/gpu/noise/kernels"
texture="$repo/dynamis-gpu-texture/src/main/slang"
java -cp dynamis-gpu-shaders/target/classes org.dynamisengine.gpu.shaders.ShaderBuild \
  --src "$texture" --kernels "$texture/kernels.list" \
  --out "$repo/dynamis-gpu-texture/src/main/resources/org/dynamisengine/gpu/texture/kernels"
