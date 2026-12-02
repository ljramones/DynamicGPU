"""Checksum, copy and ZIP verification helpers for the Step 20 evidence packet."""
import ctypes
import errno
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile


FORBIDDEN={'.jar','.f32','.zip','.gguf','.bin','.dylib','.class','.pyc','.spv','.metallib','.so'}
MANIFEST='SHA256SUMS'
HEX=re.compile('[0-9a-f]{64}')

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


