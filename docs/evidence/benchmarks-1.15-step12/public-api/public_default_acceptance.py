"""Verify completed default-packed and distributed text-entrypoint receipts without executing either workload."""
import argparse
import hashlib
import json
from pathlib import Path

from public_session_report import collect, require


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(runs, native, packed, api_source):
    folder=runs/"public-packed4k"
    result=collect(folder)
    require(result["precision"]=="packed" and result["eligible_reconstruction_weights"]==0, "Packed fixture used FP16 reconstruction")
    rows=json.loads((folder/"agreement.json").read_text())
    expected=json.loads((native/"reference-receipt.json").read_text())
    require(result["model_sha256"]==expected["checkpoint_sha256"] and result["token_sha256"]==expected["tokens_sha256"], "Legacy fixture differs")
    require(sorted(map(int,rows))==sorted(expected["positions"]) and len(rows)==9, "Missing full vectors")
    for p, v in rows.items():
        name=f"logits-{p}.f32"
        require(sha(folder/name)==sha(packed/name)==v["result_sha256"], "Packed reference bytes differ")
        require(sha(native/name)==expected["logits_sha256"][name], "Native reference bytes differ")
    records=[json.loads(row) for row in (runs/"queue.jsonl").read_text().splitlines()]
    calls={row["job"]:row for row in records if row["job"] in ("text-smoke","public-packed4k")}
    require(set(calls)=={"text-smoke","public-packed4k"} and all(row["exit_code"]==0 for row in calls.values()), "Missing successful process receipts")
    args=calls["text-smoke"]["args"]
    app=Path(next(x for x in args if x.endswith("Generate.java")))
    require(sha(app)==sha(api_source), "Text app source differs from public Generate example")
    public_jars=list((app.parent/"lib").glob("nnjava-gguf-metal*.jar"))
    require(len(public_jars)==1 and sha(public_jars[0])==result["jar_sha256"], "Text smoke used different public code")
    smoke=(runs/"text-smoke-controller.log").read_text().strip()
    require(smoke and "Exception in thread" not in smoke, "Text smoke has no successful output")
    return dict(source_revision=result["revision"],artifact_sha256=result["jar_sha256"],verified_full_native_and_packed_vectors=len(rows),
                exact_packed_logit_positions=sorted(map(int,rows)),max_native_kl=result["validation"]["worst_kl"],
                direct_weights=result["eligible_reconstruction_weights"],greedy_and_seeded_api=result["smoke"],
                sampled_tokens=result["sampled"]["tokens"],sampled_eog_stops=result["sampled"]["eog_stops"],
                text_smoke_prompt=args[-1],text_example_sha256=sha(app),text_process_exit=calls["text-smoke"]["exit_code"],
                text_stdout=smoke,scope="Demonstrates model loading, default packed inference, text tokenization, seeded sampling and decoded output. This short smoke does not score the prose.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs",type=Path)
    ap.add_argument("step10_baseline",type=Path)
    ap.add_argument("example",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    doc=verify(a.runs,a.step10_baseline/"llama",a.step10_baseline/"nnjava",a.example)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(doc,indent=2,ensure_ascii=False)+"\n")
