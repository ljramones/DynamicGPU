#!/usr/bin/env python3
"""Validate feature-owned GLSL as Vulkan SPIR-V and optionally compile it on a native Metal device."""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

STAGES = {".vert", ".frag", ".comp"}


def compile_spirv(source, output, defines=()):
    subprocess.run(["glslangValidator", "-V", "--target-env", "vulkan1.1",
                    *(f"-D{value}" for value in defines), str(source), "-o", str(output)], check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.1", str(output)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing .vert, .frag and .comp files")
    parser.add_argument("--metal", action="store_true", help="also compile MSL on an Apple GPU")
    parser.add_argument("--metal-define", nargs=2, action="append", default=[], metavar=("SHADER", "NAME=VALUE"),
                        help="specialize a shader by its path relative to the root for Metal compilation")
    args = parser.parse_args()
    shaders = sorted(path.relative_to(args.root) for path in args.root.rglob("*") if path.suffix in STAGES and path.is_file())
    if not shaders:
        parser.error(f"no graphics or compute shaders under {args.root}")
    defines = {}
    for path, value in args.metal_define:
        if not args.metal or Path(path) not in shaders or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*=[0-9]+", value):
            parser.error(f"invalid Metal specialization: {path} {value}")
        defines.setdefault(Path(path), []).append(value)

    with tempfile.TemporaryDirectory() as temp:
        native_inputs = []
        for index, shader in enumerate(shaders):
            source = args.root / shader
            spirv = Path(temp) / f"{index}.spv"
            compile_spirv(source, spirv)
            if args.metal:
                if shader in defines:
                    compile_spirv(source, spirv, defines[shader])
                msl = Path(temp) / f"{index}.metal"
                subprocess.run(["spirv-cross", str(spirv), "--msl", "--msl-version", "23000",
                                "--msl-argument-buffers", "--msl-argument-buffer-tier", "2",
                                "--output", str(msl)], check=True)
                native_inputs.extend([str(shader), str(msl)])
        if args.metal:
            verifier = Path(__file__).resolve().parent / "shaders" / "check-metal.swift"
            subprocess.run(["swift", str(verifier), *native_inputs], check=True)
    print(f"Validated {len(shaders)} shaders for Vulkan" + (" and native Metal" if args.metal else ""))


if __name__ == "__main__":
    main()
