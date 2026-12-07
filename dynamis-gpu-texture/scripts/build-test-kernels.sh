#!/bin/sh
# Run after changing a test shader or its production math include.
set -eu
cd "$(dirname "$0")/../.."
mvn -q -pl dynamis-gpu-shaders compile
src=dynamis-gpu-texture/src/test/slang
main=dynamis-gpu-texture/src/main/slang
java -cp dynamis-gpu-shaders/target/classes org.dynamisengine.gpu.shaders.ShaderBuild \
  --src "$src" --kernels "$src/kernels.list" --include "$main" --hash "$src" --hash "$main" \
  --out dynamis-gpu-texture/src/test/resources/org/dynamisengine/gpu/texture/probes
