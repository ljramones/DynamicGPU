"""Archive checked hardware output, failed attempts, stage revisions and test totals."""
import argparse
import json
from pathlib import Path
import runpy
import shutil

HERE = Path(__file__).resolve().parent

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    out=ap.parse_args().run
    export=runpy.run_path(str(HERE.parent/"benchmarks-1.15-step7/archive.py"))["bundle"]
    export.__globals__["EVIDENCE"]=HERE
    export(out)
    shutil.copyfile(out/"environment.json", HERE/"environment.json")
    for line in (out/"manifest.jsonl").read_text().splitlines():
        row=json.loads(line)
        if row["status"]=="PASS": continue
        name,attempt=row["stage"],row["attempt"]
        folder=out/name/f"attempt-{attempt}"
        path=next(p for p in (folder/"maven.log",folder/"output.log") if p.is_file())
        lines=[s.rstrip() for s in path.read_text(errors="replace").splitlines() if s.startswith(("[ERROR]","org.","java.","Caused by:"))]
        (HERE/"raw"/f"{name}.{attempt}.failure.txt").write_text("\n".join(lines)+"\n")
