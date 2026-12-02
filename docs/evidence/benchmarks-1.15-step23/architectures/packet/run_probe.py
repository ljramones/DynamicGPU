"""Score a local causal LM checkpoint on the four possible seal colors."""

import argparse
import json
import math
import time
from pathlib import Path

from probe import COLORS, ROOT, read_jsonl, score


def evaluate(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model, trust_remote_code=True,
                                              local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True,
                                                torch_dtype=getattr(torch, args.dtype),
                                                local_files_only=True).to(args.device).eval()
    kwargs = {}
    if args.loops is not None:
        if model.config.model_type != "loopformer":
            raise ValueError("--loops requires the released LoopFormer architecture")
        kwargs["steps"] = [1.0 / args.loops] * args.loops
    cases = read_jsonl(ROOT / "probe.jsonl")
    predictions = []
    with torch.inference_mode():
        for case in cases:
            prompt = case["prompt"]
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            candidates = []
            for color in COLORS:
                full = tokenizer.encode(prompt + " " + color, add_special_tokens=False)
                if full[:-1] != ids:
                    raise ValueError(f"{case['id']}: {color!r} is not a single token after this prompt")
                candidates.append(full[-1])
            if len(set(candidates)) != len(COLORS):
                raise ValueError("Tokenizer conflates candidate colors")
            inputs = torch.tensor([ids], device=args.device)
            logits = model(input_ids=inputs, **kwargs).logits[0, -1].float()
            scores = logits[candidates].cpu().tolist()
            if not all(math.isfinite(x) for x in scores):
                raise ValueError(f"Non-finite score for {case['id']}")
            best = max(range(len(scores)), key=scores.__getitem__)
            predictions.append({"id": case["id"], "choice": COLORS[best],
                                "candidate_logits": dict(zip(COLORS, scores))})
    return cases, predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Pre-downloaded checkpoint directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="Optional local tokenizer directory")
    parser.add_argument("--loops", type=int, choices=[2, 4, 8])
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    args = parser.parse_args()
    start = time.perf_counter()
    cases, rows = evaluate(args)
    with args.output.open("x") as output:
        for row in rows:
            output.write(json.dumps(row, allow_nan=False) + "\n")
    print(json.dumps(score(cases, rows), indent=2))
    print(f"Evaluation wall time including load: {time.perf_counter() - start:.1f} seconds")
