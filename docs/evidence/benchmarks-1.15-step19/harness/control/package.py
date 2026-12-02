"""Assemble the completed Step 19 review and a verified local raw archive (CPU only).

Run after finalize.py has built the model ZIP and the report has been written.
The directory containing this script's original working copies is not needed to
verify a finished ZIP: python3 package.py --verify-zip PATH.
"""
import argparse
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path('/private/tmp/step19')
FIXTURE = Path('/private/tmp/step19-fixture')
MODEL = Path('/private/tmp/step19-model')
KERNEL = Path('/private/tmp/step19-kernels')
PRIOR = Path('/private/tmp/step18-finaldepth/results')
LEGACY_FIX = Path('/private/tmp/nnjava-step14-4k/repo/benchmarks/step13-context/fixtures')
DOCS = Path('/private/tmp/step19-handoff/docs')
DURABLE = Path('/Users/larrymitchell/Dynamis/Layer1-Foundation/vectrix/target/DynamisGPU-Step19')
REPORT = 'benchmarks-1.15-step19.md'
EVIDENCE = 'benchmarks-1.15-step19'
ARCHIVE = 'DynamisGPU-Step19-review.zip'
MANIFEST = 'SHA256SUMS'
FORBIDDEN = {'.f32', '.bin', '.jar', '.zip', '.dylib', '.metallib', '.class',
             '.so', '.gguf', '.pyc', '.spv'}
TEXT = {'.log', '.txt', '.md', '.csv', '.json', '.xml', '.sha256', '.tsv'}
HEX = re.compile('[0-9a-f]{64}')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def files(directory):
    for base, dirs, names in os.walk(directory, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not (Path(base)/d).is_symlink()
                         and d not in {'.git', '__pycache__'})
        for name in sorted(names):
            path = Path(base)/name
            if name != '.DS_Store' and path.is_file() and not path.is_symlink():
                yield path


def put(source, dest):
    require(source.is_file() and not source.is_symlink(), f'Missing file: {source}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)


def make_manifest(directory):
    entries = [(f.relative_to(directory).as_posix(), digest(f)) for f in files(directory)
               if f != directory/MANIFEST]
    return ''.join(f'{h}  {name}\n' for name, h in sorted(entries))


def parse_manifest(data):
    entries = {}
    for line in data.decode('utf-8').splitlines():
        h, name = line.split('  ', 1)
        relative = PurePosixPath(name)
        require(HEX.fullmatch(h) and name not in entries and not relative.is_absolute()
                and name and name == relative.as_posix() and '..' not in relative.parts
                and '\\' not in name and name != MANIFEST, f'Invalid manifest entry: {line}')
        entries[name] = h
    require(entries, 'Empty manifest')
    return entries


def verified_zip(path, destination=None):
    with zipfile.ZipFile(path) as archive:
        entries = parse_manifest(archive.read(MANIFEST))
        names = [item.filename for item in archive.infolist() if not item.is_dir()]
        require(len(names) == len(set(names)) and set(names) == set(entries) | {MANIFEST},
                f'Incomplete manifest: {path}')
        for name, h in entries.items():
            require(PurePosixPath(name).suffix.lower() not in FORBIDDEN,
                    f'Unexpected binary inside compact ZIP: {name}')
            with archive.open(name) as stream:
                if destination is None:
                    actual = hashlib.file_digest(stream, 'sha256').hexdigest()
                else:
                    target = destination/name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open('xb') as out:
                        shutil.copyfileobj(stream, out)
                    actual = digest(target)
            require(actual == h, f'Wrong ZIP digest: {name}')
        if destination is not None:
            (destination/MANIFEST).write_bytes(archive.read(MANIFEST))
    return len(entries)


def clone(source, dest):
    """A raw capture can be gigabytes. Clone individual immutable files on APFS."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == 'darwin':
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.clonefile(os.fsencode(source), os.fsencode(dest), 0) == 0:
            return
        failure = ctypes.get_errno()
        if failure not in {errno.EXDEV, errno.ENOTSUP, errno.EACCES, errno.EPERM}:
            raise OSError(failure, os.strerror(failure), str(dest))
    shutil.copy2(source, dest)


def copy_raw(source, dest):
    require(source.is_dir(), f'Missing raw result directory: {source}')
    for f in files(source):
        target = dest/f.relative_to(source)
        if target.exists():
            require(target.stat().st_size == f.stat().st_size and digest(target) == digest(f),
                    f'Existing archive differs from source: {target}. Preserve both attempts.')
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            partial = Path(temp)/'staged'
            clone(f, partial)
            require(digest(partial) == digest(f), f'Raw copy mismatch: {target}')
            os.replace(partial, target)


def json_file(path):
    return json.loads(path.read_bytes())


def validate_seal():
    v2 = KERNEL/'v2'
    ready = json_file(v2/'ready.json')
    provenance = json_file(v2/'provenance.json')
    require(ready['candidate_revision'] == provenance['sources']['exact']['revision'],
            'Wrong exact source revision')
    checks = [(v2/'arms.json', ready['arms_sha256']), (v2/'abi.log', ready['abi_sha256']),
              (v2/'artifacts.json', ready['artifacts_sha256']),
              (v2/'exact.patch', provenance['sources']['exact']['patch_sha256']),
              (KERNEL/'wide.patch', provenance['sources']['wide']['patch_sha256']),
              (KERNEL/'final-build.log', provenance['full_rebuild_log_sha256'])]
    cross = KERNEL/'crossover/dynamis-gpu-primitives/src/main/java/org/dynamisengine/gpu/primitives/AttentionF16.java'
    checks.append((cross, provenance['crossover_java_sha256']))
    for source, expected in checks:
        require(digest(source) == expected, f'Sealed v2 file changed: {source}')
    return cross


def store_release_candidate(edir, raw):
    rc = KERNEL/'rc'
    ready = json_file(rc/'ready.json')
    provenance = json_file(rc/'provenance.json')
    for name, key in (('arms', 'arms'), ('artifacts', 'artifacts'), ('provenance', 'provenance')):
        require(digest(rc/f'{name}.json') == ready[f'{key}_sha256'], f'Changed RC seal: {name}')
    checks = {'exact.patch': provenance['sources']['exact']['patch_sha256'],
              'abi.log': provenance['abi_test'], 'selector.log': provenance['selector_test'],
              'v2-negative-control.log': provenance['v2_negative_control'],
              'dynamis-gpu-primitives-step19-exact-rc.jar': provenance['rc_primitive_sha256']}
    for name, expected in checks.items():
        require(digest(rc/name) == expected, f'Changed RC file: {name}')
    for f in files(rc):
        if f.suffix in TEXT | {'.java', '.py', '.sh', '.patch'} or f.name == MANIFEST:
            put(f, edir/'kernels/rc'/f.relative_to(rc))
    pinned = provenance['sources']['exact']
    for name in ('DecodePipelineFallbackTest.java', 'MetalAttentionTest.java'):
        path = 'dynamis-gpu-primitives/src/test/java/org/dynamisengine/gpu/primitives/'+name
        source = subprocess.check_output(['git', '-C', pinned['repo'], 'show', pinned['revision']+':'+path])
        dest = edir/'kernels/rc/tests'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(source)
    controller = MODEL/'rc-controller'
    if controller.is_dir():
        for f in files(controller):
            if f.suffix in TEXT | {'.py', '.sh', '.java'} or f.name == MANIFEST:
                put(f, edir/'model-release/controller'/f.relative_to(controller))
    # A release-package rerun can produce nested attempts, validation tables,
    # score receipts and raw logits independently of the four-arm component ZIP.
    results = MODEL/'rc-results'
    if results.is_dir():
        copy_raw(results, raw/'model/rc-results')
        for f in files(results):
            if f.suffix in TEXT or f.name in {MANIFEST, '.gitattributes'}:
                put(f, edir/'model-release/results'/f.relative_to(results))
    for f in MODEL.iterdir():
        if f.is_file() and f.suffix in TEXT | {'.py', '.java'} and (
                'release' in f.name or re.search(r'(^|[-_])rc([-_.]|$)', f.name)):
            put(f, edir/'model-release'/f.name)


def store_qualification(edir, raw):
    for arm in ('exact', 'wide', 'exact-rc'):
        location = KERNEL/'qualification'/arm
        if not location.is_dir():
            continue
        src = location/'conformance'
        if src.is_dir():
            copy_raw(src, raw/'qualification'/arm/'conformance')
            for f in files(src):
                if f.suffix in {'.json', '.csv', '.xml', '.md'}:
                    put(f, edir/'qualification'/arm/'conformance'/f.relative_to(src))
        for f in location.iterdir():
            if f.is_file() and not f.is_symlink() and f.suffix in TEXT | {'.py', '.sh'}:
                put(f, edir/'qualification'/arm/f.name)
                put(f, raw/'qualification'/arm/f.name)


def materialize(edir, raw):
    archives = {'fixture': FIXTURE/'Step19-independent-fixture-review.zip',
                'model': MODEL/'step19-model-review.zip'}
    components = {}
    for group, path in archives.items():
        count = verified_zip(path, edir/group)
        components[group] = {'file': path.name, 'bytes': path.stat().st_size,
                             'sha256': digest(path), 'entries_verified': count}
    (edir/'components.json').write_text(json.dumps(components, indent=2)+'\n')
    for f in files(ROOT/'results'):
        if f.suffix in TEXT:
            put(f, edir/'runs'/f.relative_to(ROOT/'results'))
    put(ROOT/'stages.json', edir/'stages.json')
    for f in (ROOT/'control').glob('*.py'):
        put(f, edir/'harness/control'/f.name)
    for name in ('trace', 'probe'):
        for f in files(ROOT/name):
            if f.suffix in {'.java', '.m', '.inc', '.py', '.json'}:
                put(f, edir/'harness'/name/f.relative_to(ROOT/name))
    for name in ('findings.py',):
        put(FIXTURE/name, edir/'harness/fixture'/name)
    for name in ('finalize.py', 'watch.py'):
        put(MODEL/name, edir/'harness/model'/name)
    cross = validate_seal()
    for f in (KERNEL/'v2').iterdir():
        if f.suffix in {'.json', '.patch', '.log'}:
            put(f, edir/'kernels/v2'/f.name)
    put(KERNEL/'wide.patch', edir/'kernels/v2/wide.patch')
    put(cross, edir/'kernels/v2/crossover/AttentionF16.java')
    for name in ('final-build.json', 'final-build.log'):
        put(KERNEL/name, edir/'kernels/v2'/name)
    for f in sorted(KERNEL.iterdir()):
        if f.is_file() and f.suffix in {'.py', '.java'}:
            put(f, edir/'harness/kernel-build'/f.name)
    # Keep the original inputs and reference pins used to accept the Step 19 stock
    # control. The raw historical source vectors are local; hashes travel in the ZIP.
    legacy_hashes = json_file(PRIOR/'provenance.json')['files']
    for depth in (4096, 32768):
        f = LEGACY_FIX/f'tokens-{depth}.csv'
        require(legacy_hashes[str(f)] == digest(f), f'Legacy prompt changed: {f}')
        put(f, edir/'reference/step18'/f.name)
    for name in ('hashes.csv', 'summary.json', 'provenance.json'):
        f = PRIOR/name
        require(json_file(MODEL/'frozen.json')[str(f)] == digest(f), f'Previous ledger changed: {f}')
        put(f, edir/'reference/step18'/name)
    for arm in 'ABCD':
        copy_raw(PRIOR/'pair-1'/arm, raw/'reference/step18/pair-1'/arm)
    copy_raw(ROOT/'results', raw/'runs')
    copy_raw(MODEL/'results', raw/'model')
    copy_raw(FIXTURE/'native', raw/'fixture/native')
    store_release_candidate(edir, raw)
    store_qualification(edir, raw)
    (raw/MANIFEST).write_text(make_manifest(raw))
    put(raw/MANIFEST, edir/'local-raw.sha256')
    (edir/'.gitattributes').write_text('* -text\n')
    (edir/MANIFEST).write_text(make_manifest(edir))


def install_evidence(staged, target, history):
    # Stage lives on target filesystem. Keep an earlier issued packet if rerun.
    if target.exists():
        if (target/MANIFEST).is_file() and (target/MANIFEST).read_bytes() == (staged/MANIFEST).read_bytes():
            require(make_manifest(target) == (staged/MANIFEST).read_text(), f'Damaged evidence: {target}')
            return
        history.mkdir(parents=True, exist_ok=True)
        dest = Path(tempfile.mkdtemp(prefix='evidence-', dir=history))/'evidence'
        shutil.copytree(target, dest)
        require(make_manifest(dest) == make_manifest(target), 'Cannot preserve an earlier packet')
        # Swap on the target filesystem; restore immediately on any exception.
        backup = staged.parent/'prior'
        os.rename(target, backup)
        try:
            os.rename(staged, target)
        except BaseException:
            os.rename(backup, target)
            raise
    else:
        os.rename(staged, target)


def assemble(docs, durable):
    for f in (ROOT/'results/execution').glob('*.json'):
        require(json_file(f).get('status') != 'running', f'Stage still running: {f.name}')
    for required in ('master-exits.json', 'followup-exits.json'):
        require((ROOT/'results'/required).is_file(), f'Await stage receipt: {required}')
    report = docs/REPORT
    require(report.is_file() and report.stat().st_size > 0, f'Missing main report: {report}')
    evidence = docs/'evidence'/EVIDENCE
    evidence.parent.mkdir(parents=True, exist_ok=True)
    durable.mkdir(parents=True, exist_ok=True)
    raw = durable/'raw'
    raw.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='step19-evidence-', dir=evidence.parent) as temp:
        edir = Path(temp)/'evidence'
        edir.mkdir()
        materialize(edir, raw)
        install_evidence(edir, evidence, durable/'history')
    with tempfile.TemporaryDirectory(dir=durable) as temp:
        zpath = Path(temp)/ARCHIVE
        receipt = []
        with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED, compresslevel=7) as archive:
            for item, name in [(report, REPORT), *((f, 'evidence/'+EVIDENCE+'/'+f.relative_to(evidence).as_posix())
                                                  for f in files(evidence))]:
                require(item.suffix.lower() not in FORBIDDEN, f'Unexpected binary: {item}')
                archive.write(item, name)
                receipt.append((name, digest(item)))
            text = ''.join(f'{h}  {name}\n' for name, h in sorted(receipt))
            archive.writestr(MANIFEST, text)
        count = verified_zip(zpath)
        dest = durable/ARCHIVE
        if dest.exists() and digest(dest) != digest(zpath):
            history = durable/'history'
            history.mkdir(exist_ok=True)
            prior = history/f'{dest.stem}-{digest(dest)[:12]}.zip'
            if not prior.exists():
                clone(dest, prior)
        os.replace(zpath, dest)
    put(report, durable/REPORT)
    sha = digest(dest)
    (durable/f'{ARCHIVE}.sha256').write_text(f'{sha}  {ARCHIVE}\n')
    print(json.dumps({'review_zip': str(dest), 'zip_bytes': dest.stat().st_size,
                      'zip_sha256': sha, 'verified_members_excluding_manifest': count,
                      'evidence': str(evidence), 'raw': str(raw),
                      'raw_manifest_sha256': digest(raw/MANIFEST), 'report': str(report)}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--docs', type=Path, default=DOCS)
    parser.add_argument('--durable', type=Path, default=DURABLE)
    parser.add_argument('--verify-zip', type=Path, help='Check every member against the complete manifest.')
    args = parser.parse_args()
    if args.verify_zip:
        print(args.verify_zip, verified_zip(args.verify_zip), 'members verified', digest(args.verify_zip))
    else:
        assemble(args.docs, args.durable)
