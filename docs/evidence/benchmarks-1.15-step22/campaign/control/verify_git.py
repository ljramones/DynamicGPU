"""Compare all compact packet members with their committed Git blobs."""
import hashlib
from pathlib import Path
import re
import subprocess
import sys
from check_delivery import D,links
def main(repo):
    repo=Path(repo)
    prefix='docs/evidence/benchmarks-1.15-step22/'
    revision=subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()
    tree=subprocess.check_output(['git','-C',repo,'ls-tree','-r','-z',revision,'--',prefix]).split(b'\0')
    objects={}
    for entry in filter(None,tree):
        head,name=entry.split(b'\t',1)
        objects[name.decode()[len(prefix):]]=head.split()[2].decode()
    for f in (D/'review').rglob('*'):
        if f.is_file():
            name=f.relative_to(D/'review').as_posix()
            data=f.read_bytes();h=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            assert objects[name]==h,name
    links(repo/'docs/benchmarks-1.15-step22.md')
    print('Verified',len(objects)-1,'committed evidence files and canonical report links at',revision)
if __name__=='__main__':main(sys.argv[1])
