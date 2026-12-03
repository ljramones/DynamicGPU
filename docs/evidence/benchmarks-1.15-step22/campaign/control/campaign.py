"""Run the three named Step 22 experiments serially under the host's benchmark lock."""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path("/private/tmp/step22")
ALLOWED = {
    "pinned": Path("/private/tmp/step22-pinned/run.py"),
    "capture": Path("/private/tmp/step22-capture/capture.py"),
    "shared": Path("/private/tmp/step22-shared/run.py"),
}

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def write_json(path, value):
    temporary = path.with_suffix(".writing")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def checked_args(args):
    if not isinstance(args, list) or any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}|--[a-zA-Z][a-zA-Z0-9-]{0,63}", a) for a in args):
        raise ValueError("Only experiment names, flags and numeric arguments are accepted")
    return args

def submit(label, kind, args):
    if not re.fullmatch(r"[0-9]{3}-[a-z0-9-]{1,50}", label):
        raise ValueError(label)
    path = ALLOWED[kind]
    dest = ROOT / "jobs" / (label + ".json")
    if dest.exists() or (ROOT / "finish").exists():
        raise ValueError("Duplicate stage or campaign closed")
    write_json(dest, {"kind": kind, "args": checked_args(args), "sha256": digest(path), "submitted": now()})

def run(ticket, lock):
    job = json.loads(ticket.read_text())
    path = ALLOWED[job["kind"]]
    outfile = ROOT / "stages" / ticket.name
    logfile = outfile.with_suffix(".log")
    args = checked_args(job["args"])
    rec = {"ticket": ticket.name, "start_utc": now(), "script": str(path), "args": args, "ticket_sha256": digest(ticket)}
    write_json(outfile, rec)
    try:
        rec["script_sha256"] = digest(path)
        if job["sha256"] != rec["script_sha256"]:
            raise ValueError("Runner changed after stage registration")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", DYNAMISGPU_BENCHMARK_LOCK_FD=str(lock.fileno()), STEP22_ATTEMPT=ticket.stem)
        with logfile.open("xb") as log:
            child = subprocess.run([sys.executable, "-B", str(path), *args], cwd=path.parent, env=env,
                                   pass_fds=(lock.fileno(),), stdout=log, stderr=subprocess.STDOUT)
        rec["exit"] = child.returncode
        rec["log_sha256"] = digest(logfile)
    except (OSError, ValueError) as exc:
        rec.update(exit=70, error=str(exc))
    rec["end_utc"] = now()
    write_json(outfile, rec)
    print(ticket.stem, rec["exit"], rec["end_utc"], flush=True)

def main():
    lockname = Path(tempfile.gettempdir()) / f"dynamisgpu-step5-{os.getuid()}.lock"
    with lockname.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = {"pid": os.getpid(), "lock": str(lockname), "inode": lockname.stat().st_ino, "acquired": now()}
        write_json(ROOT / "lock.json", state)
        try:
            while True:
                remaining = [p for p in sorted((ROOT/"jobs").glob("*.json")) if not (ROOT/"stages"/p.name).exists()]
                if remaining:
                    run(remaining[0], lock)
                elif (ROOT/"finish").exists():
                    break
                else:
                    time.sleep(2)
        finally:
            state["released"] = now()
            write_json(ROOT/"lock.json", state)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        submit(sys.argv[1], sys.argv[2], sys.argv[3:])
    else:
        main()
