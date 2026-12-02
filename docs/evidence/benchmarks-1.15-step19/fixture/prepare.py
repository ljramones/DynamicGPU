from pathlib import Path
from collections import defaultdict
import csv, hashlib, json, re, subprocess
from datetime import datetime, timezone
root=Path(__file__).resolve().parent
source=Path.home()/'go/pkg/mod/github.com/pierrec/lz4/v4@v4.1.22/testdata/pg1661.txt'
tokenizer=Path('/opt/homebrew/bin/llama-tokenize')
model=Path.home()/'.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'
depth=32768;continuation=128
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
text=source.read_text('utf-8-sig')
start=text.index('To Sherlock Holmes she is always THE woman.')
body='\n\n'.join(' '.join(l.strip() for l in paragraph.splitlines()) for paragraph in re.split(r'\n[ \t]*\n+',text[start:].strip()))
excerpt=root/'input-excerpt.txt';excerpt.write_text(body[:180000],encoding='utf-8')
cmd=[str(tokenizer),'-m',str(model),'--stdin','--ids','--no-parse-special','--no-escape','--offline','-ngl','0']
proc=subprocess.run(cmd,input=excerpt.read_bytes(),capture_output=True,check=True)
(root/'tokenizer.log').write_bytes(proc.stderr)
toks=json.loads(proc.stdout)[:depth+continuation]
assert len(toks)==depth+continuation and toks[0]==128000 and all(0<=x<128000 for x in toks[1:])
csvpath=root/'tokens-32768.csv'
with csvpath.open('w',newline='') as f:
    out=csv.writer(f,lineterminator='\n');out.writerow(('position','input_token'));out.writerows(enumerate(toks))
prefix=toks[:depth];suffix=toks[depth:]
positions=defaultdict(list)
for i,x in enumerate(prefix):positions[x].append(i)
matches=[]
for j,x in enumerate(suffix):
    for i in positions[x]:
        k=1
        while k+j<len(suffix) and k+i<len(prefix) and prefix[i+k]==suffix[j+k]:k+=1
        matches.append((k,i,j))
longest=max(k for k,_,_ in matches)
locations=[{'prefix_start':i,'continuation_offset':j} for k,i,j in matches if k==longest]
leading=max([l for l,_,j in matches if j==0],default=0)
seam=max([0]+[n for n in range(1,129) if prefix[-n:]==suffix[:n]])
assert longest<len(suffix)
overlap=dict(full_suffix_occurrences=sum(k==128 for k,_,_ in matches),max_common_contiguous=longest,all_longest_locations=locations,longest_continuation_leading_span_in_prefix=leading,longest_prefix_ending_span_equal_continuation_leading=seam)
(root/'overlap.json').write_text(json.dumps(overlap,indent=2)+'\n')
lock=dict(created_utc=datetime.now(timezone.utc).isoformat(),work='Arthur Conan Doyle, The Adventures of Sherlock Holmes, first collected 1892, public domain in the US and Canada',source_url='https://www.gutenberg.org/ebooks/1661',offline_source_url='https://github.com/pierrec/lz4/blob/v4.1.22/testdata/pg1661.txt',source_file=str(source),source_sha256=sha(source),source_story_start_character=start,algorithm='normalize UTF-8 BOM/CRLF; story body from first specified quote; join hard lines with single spaces and paragraphs with two newlines; tokenize first 180,000 characters; first 32,896 IDs',tokenizer_command=cmd,tokenizer_sha256=sha(tokenizer),checkpoint_sha256=model.name.removeprefix('sha256-'),prefix_tokens=depth,advancing_tokens=continuation,token_sha256=sha(csvpath),excerpt_sha256=sha(excerpt),script_sha256=sha(root/'prepare.py'),protocol_sha256=sha(root/'protocol.md'),overlap_sha256=sha(root/'overlap.json'))
(root/'frozen.json').write_text(json.dumps(lock,indent=2)+'\n')
print(json.dumps(overlap));print('Sealed',lock['token_sha256'])
