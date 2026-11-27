"""Run one reference after CPU-only build and under the existing DynamisGPU benchmark lock."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
PARSER = argparse.ArgumentParser()
PARSER.add_argument("output", type=Path)
PARSER.add_argument("--frozen", type=Path, default=Path("/private/tmp/nnjava-step10-20261127/step10/reference/frozen"))
PARSER.add_argument("--oracle", type=Path, default=Path("/private/tmp/nnjava-step10-runs-20261127/attempt-2/llama"))
PARSER.add_argument("--checkpoint", type=Path)
args = PARSER.parse_args()
fd = int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"])
os.fstat(fd)
args.output.mkdir(parents=True, exist_ok=True)
if any(args.output.iterdir()):
    raise RuntimeError("native output directory must be empty")
source = json.loads((args.frozen / "source.json").read_text())
checkpoint = args.checkpoint or Path(source["checkpoint_local"])
inputs = {
    str(checkpoint): source["checkpoint_sha256"],
    str(args.frozen / "tokens.csv"): source["tokens.csv_sha256"],
    "/opt/homebrew/opt/llama.cpp/lib/libllama.dylib": source["libllama.dylib_sha256"],
    "/opt/homebrew/opt/ggml/libexec/libggml-metal.so": source["libggml-metal.so_sha256"],
}
receipt = json.loads((args.oracle/"reference-receipt.json").read_text())
for pos in (4096, 4159, 4160, 4223):
    name = f"logits-{pos}.f32"
    inputs[str(args.oracle / name)] = receipt["logits_sha256"][name]
for path, expected in inputs.items():
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise RuntimeError("digest mismatch: "+path)
(args.output/"input-sha256.json").write_text(json.dumps(inputs,indent=2)+"\n")
command = [str(ROOT/"role"), str(checkpoint), str(args.frozen/"tokens.csv"), str(args.oracle), str(args.output)]
with (args.output/"native.log").open("wb") as log:
    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, pass_fds=(fd,))
if "step11-llama-complete" not in (args.output/"native.log").read_text():
    raise RuntimeError("native reference did not finish")
