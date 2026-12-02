import csv,hashlib,json,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
MODEL=Path.home()/'.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def make():
    d=ROOT/'fixture';d.mkdir(exist_ok=True)
    sources=Path('/private/tmp/step19-fixture/frozen.json')
    original=json.loads(sources.read_text())
    raw=Path(original['source_file']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==original['source_sha256']
    first=raw.index(b'\n',320000)+1;last=raw.index(b'\n',550000)+1
    body=raw[first:last].decode('utf-8')
    # Source-level byte range begins >130K bytes beyond the previous 180K-character introductory excerpt.
    p=d/'heldout.txt';p.write_text(body)
    recs=[('Orchid-417','copper',512),('Falcon-238','velvet',8192),('Willow-692','maple',17920),('Harbor-853','silver',28672)]
    texts={'header':'Read the book and four short archive records. When asked about a record, respond with its one-word codeword.\n\n','footer':'\n\nEnd of the book and archive ledger.\n'}
    for i,(key,word,pos) in enumerate(recs):
        texts['record'+str(i)]='\n\nArchive record '+key+'. The official codeword for '+key+' is '+word+'.\n\n'
        texts['question'+str(i)]='\nQuestion: What is the official codeword for archive record '+key+'?\nAnswer: The codeword for '+key+' is'
        texts['answer'+str(i)]=' '+word
        texts['response'+str(i)]=' '+word+'. I found the entry in the ledger and checked that the codeword was copied from the correct archive record. This concludes the requested verification of the record.'
    for n,s in texts.items():(d/(n+'.txt')).write_text(s)
    pinned=json.loads((ROOT.parent/'ready.json').read_text())
    cp=os.pathsep.join([str(ROOT/'classes'),*pinned['cp']])
    inputs=[p,*[d/(n+'.txt') for n in texts]]
    subprocess.run(['java','-cp',cp,'org.dynamisengine.nn.inference.llama31metal.EncodeText',str(MODEL),*inputs],check=True)
    def tok(name):
        v=[int(s) for s in (d/(name+'.txt.ids')).read_text().splitlines()];assert all(0<=i<128000 for i in v);return v
    def write_csv(name,header,data):
        with (d/name).open('w',newline='') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(data)
    filler=tok('heldout')
    prefix=[128000,*tok('header')];fill=0;users=[];steps=[]
    for i,(key,word,pos) in enumerate(recs):
        n=pos-len(prefix);assert n>0;prefix.extend(filler[fill:fill+n]);fill+=n
        record=tok('record'+str(i))
        assert len(prefix)==pos
        prefix.extend(record)
        q=tok('question'+str(i));answer=tok('answer'+str(i));response=tok('response'+str(i))
        assert len(answer)==1 and response[0]==answer[0] and len(response)>=23 and len(q)>1
        users.append(dict(user=i,key=key,codeword=word,codeword_id=answer[0],record_first_token=pos,record_tokens=len(record),private_question_tokens=len(q)))
        write_csv(f'question-{i}.csv',['position','input_token'],enumerate(q))
        steps.append([q[-1],*response[:23]])
    n=32768-len(prefix)-len(tok('footer'));prefix+=filler[fill:fill+n]+tok('footer')
    assert len(prefix)==32768
    for i in range(4):
        rec=tok('record'+str(i));assert sum(prefix[j:j+len(rec)]==rec for j in range(len(prefix)))==1
    write_csv('prefix.csv',['position','input_token'],enumerate(prefix))
    write_csv('steps.csv',['position','u0','u1','u2','u3'],([r,*[steps[u][r] for u in range(4)]] for r in range(24)))
    (d/'fixture.json').write_text(json.dumps(dict(source_sha256=original['source_sha256'],source_file=original['source_file'],raw_start=first,raw_end=last,body_sha256=sha(p),filler_tokens=fill+n,users=users,model=MODEL.name,source_license='The Adventures of Sherlock Holmes (1892), US/CA public domain',source_url=original['source_url'],tokenizer='Step 21 NNJava pure Java LlamaTokenizer, addBos=false/parseSpecial=false; explicit BOS at position 0',ledger_hashes={x.name:sha(x) for x in sorted(d.glob('*.csv'))}),indent=2)+'\n')
if __name__=='__main__':make()
