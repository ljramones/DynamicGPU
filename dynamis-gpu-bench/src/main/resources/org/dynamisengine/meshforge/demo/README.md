The experimental meshlet render demo loads the adjacent Vulkan 1.2 shader modules.
Rebuild the modules here after editing the GLSL sources.

```sh
for shader in meshlet_triangle.mesh meshlet_triangle.frag; do
    glslangValidator --target-env vulkan1.2 -V "$shader" -o "$shader.spv"
    spirv-val --target-env vulkan1.2 "$shader.spv"
done
```
