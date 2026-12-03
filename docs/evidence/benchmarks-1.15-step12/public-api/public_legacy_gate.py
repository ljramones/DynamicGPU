"""Link the new public 4K captures to the nine previously accepted numerical comparisons by both raw-vector hashes."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import csv
import json


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(public, evidence):
    env=json.loads((public/"environment.json").read_text())
    native=evidence/"baseline/llama"
    receipt=json.loads((native/"reference-receipt.json").read_text())
    if env["model_sha256"]!=receipt["checkpoint_sha256"] or env["token_sha256"]!=receipt["tokens_sha256"]:
        raise ValueError("Checkpoint or token inventory differs")
    scores=evidence/"prefill-candidate/parity-llama/positions.csv"
    rows=[]
    with scores.open() as handle:
        for row in csv.DictReader(handle):
            pos=int(row["position"])
            name=f"logits-{pos}.f32"
            actual=digest(public/name)
            old_direct=digest(evidence/"prefill-candidate/nnjava"/name)
            ref=digest(native/name)
            if not (old_direct==row["candidate_logit_sha256"]==actual
                    and ref==receipt["logits_sha256"][name]==row["ref_logit_sha256"] and row["verdict"]=="PASS"):
                raise ValueError(f"Vector changed at position {pos}")
            rows.append(dict(position=pos,public_sha256=actual,llama_sha256=ref,
                             rms=float(row["rms_logits"]),max_abs=float(row["max_abs_logits"]),
                             kl_nats=float(row["kl_ref_candidate_nats"]),
                             top1_agrees=int(row["top1_agrees"]),top10_overlap=int(row["top10_overlap"])))
    if len(rows)!=9 or [row["position"] for row in rows]!=receipt["positions"]:
        raise ValueError("Incomplete nine-position legacy gate")
    return dict(evidence="Both reference and candidate bytes match the previously scored Step 10 native comparisons",
                token_sha256=env["token_sha256"],model_sha256=env["model_sha256"],native_build=receipt["build"],
                positions_csv_sha256=digest(scores),worst_kl=max(x["kl_nats"] for x in rows),positions=rows)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("public",type=Path)
    parser.add_argument("step10_evidence",type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    data=verify(args.public,args.step10_evidence)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(data,indent=2)+"\n")
