"""Archive full logged Maven output and independently check the integrated KV fix in each profile."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil


PROFILES = ("portable", "metal", "moltenvk", "cross", "lavapipe")
DETAIL = re.compile(r"Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+).*? -- in ([\w.$]+)")
LIFETIME = re.compile(r"^cow-lifetime\|([^|]+)\|([^|]+)\|layers=(\d+)\|pools=(\d+)\|copied-bytes=(\d+)\|released=(\d+)\s*$", re.M)


def inspect(folder, row, out):
    profile = row["stage"].removeprefix("conf-")
    raw = (folder / "output.log").read_bytes()
    log = raw.decode(errors="replace")
    seen = {}
    for match in DETAIL.finditer(log):
        seen[match[5]] = tuple(map(int, match.groups()[:4]))
    def ran(suffix):
        return any(k.endswith("." + suffix) and n > skip for k,(n,_,_,skip) in seen.items())
    counts = [sum(vals[i] for vals in seen.values()) for i in range(4)]
    n, fails, errors, skips = counts
    assert row["status"] == "PASS" and (folder/"passed").is_file()
    assert (folder/"passed").read_text().strip()==row["end"]
    assert json.loads((folder/"result.json").read_text())["exit_code"] == 0
    assert seen and n > skips and not (fails or errors), (profile, counts)
    if profile != "lavapipe":
        assert "BUILD SUCCESS" in log
    if profile in ("portable","metal","moltenvk"):
        assert ran("PagedKvCacheTest"), "mock lifetime test missing on " + profile
    marker = LIFETIME.findall(log)
    if profile in ("metal", "moltenvk","lavapipe"):
        assert len(marker)==1 and marker[0][0] == ("METAL" if profile=="metal" else "VULKAN"), (profile,marker)
        assert list(map(int,marker[0][2:])) == [2,4,512,4]
        assert marker[0][1].startswith("llvmpipe" if profile=="lavapipe" else "Apple M4 Max")
        assert ran(("Metal" if profile=="metal" else "Vulkan")+"AttentionTest")
    if profile=="cross":
        assert ran("CrossBackendPrimitivesTest") and ran("CrossBackendTest")
    dest=out/f"{profile}.{row['attempt']}.log.gz"
    with dest.open("wb") as f:
        with gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0) as g:
            g.write(raw)
    return dict(profile=profile,attempt=row["attempt"],revision=row["head"],start=row["start"],end=row["end"],
                exit_code=0,classes=len(seen),tests_reported=n,executed=n-skips,profile_skips=skips,failures=fails,errors=errors,
                native_lifetime_markers=len(marker),device=marker[0][1] if marker else "",command=(folder/"command.txt").read_text().strip(),
                log=dest.name,log_sha256=sha256(raw).hexdigest())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--partial",action="store_true")
    p.add_argument("--revision", required=True, help="Full frozen candidate commit")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    manifest = a.root/"manifest.jsonl"
    rows=[json.loads(l) for l in manifest.read_text().splitlines()]
    last_end=""
    verified={}
    for r in rows:
        assert r["head"]==a.revision and r["start"]>=last_end and r["start"] < r["end"]
        last_end=r["end"]
        profile=r["stage"].removeprefix("conf-")
        assert profile in PROFILES
        folder=a.root/r["stage"]/f"attempt-{r['attempt']}"
        if r["status"]=="PASS":
            verified[profile]=inspect(folder,r,a.out)
        else:
            dest=a.out/f"{profile}.{r['attempt']}.failed.log.gz"
            with dest.open("wb") as f:
                with gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0) as g:
                    g.write((folder/"output.log").read_bytes())
    if not a.partial:
        assert set(verified)==set(PROFILES), "pending "+str(set(PROFILES)-set(verified))
    shutil.copyfile(manifest,a.out/"manifest.jsonl")
    if verified:
        with (a.out/"conformance.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=next(iter(verified.values())).keys(),lineterminator="\n")
            w.writeheader()
            for key in PROFILES:
                if key in verified:
                    r=verified[key]
                    w.writerow(r)
                    print(key, r["executed"],"executed",r["profile_skips"],"skipped",r["native_lifetime_markers"],"native COW markers")


if __name__=="__main__":
    main()
