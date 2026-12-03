import subprocess
from config import *

def make():
    out=ROOT/'retrieval-fixture'
    out.mkdir(exist_ok=True)
    tokenizer=Path('/opt/homebrew/bin/llama-tokenize')
    cmd=[str(tokenizer),'-m',str(MODEL),'--stdin','--ids','--no-parse-special','--no-escape','--offline','-ngl','0']
    def tokens(text):
        run=subprocess.run(cmd,input=text.encode(),capture_output=True,check=True)
        ids=json.loads(run.stdout)
        assert ids[0]==128000 and all(0<=i<128000 for i in ids[1:])
        return ids[1:]
    start='Read the archive. Remember the following record for the question at the end.\n\n'
    fact='Archive record Yarrow-137: the one-word codeword is copper.\n\n'
    end='\n\nEnd of archive. Question: What is the one-word codeword in archive record Yarrow-137?\nAnswer: The codeword'
    first=tokens(start);needle=tokens(fact);suffix=tokens(end);cue=tokens(' is');answer=tokens(' copper')
    assert len(cue)==len(answer)==1
    filler=[int(x['input_token']) for x in rows(OLD/'fixtures/independent32.csv')][1:]
    cut=127-len(first)
    prefix=[128000,*first,*filler[:cut],*needle]
    needle_position=len(prefix)-len(needle)
    n=DEPTH-len(prefix)-len(suffix)
    prefix += filler[cut:cut+n]+suffix
    assert len(prefix)==DEPTH and needle_position==128
    assert sum(prefix[i:i+len(needle)]==needle for i in range(len(prefix)-len(needle)+1))==1
    ids=prefix+cue+answer
    write_rows(out/'tokens.csv',({'position':i,'input_token':v} for i,v in enumerate(ids)))
    save(out/'fixture.json',dict(name='Yarrow-137 one-word codeword',start=start,fact=fact,end=end,
        fact_position=needle_position,fact_length=len(needle),answer=' copper',answer_id=answer[0],
        cue=' is',cue_id=cue[0],depth=DEPTH,expected_answer_logit_after_call=1,
        filler='Step 20 independent32 Sherlock Holmes public-domain IDs with BOS removed',
        filler_sha=sha(OLD/'fixtures/independent32.csv'),tokenizer=str(tokenizer),tokenizer_sha=sha(tokenizer),
        command=cmd,tokens_sha=sha(out/'tokens.csv')))
    return out/'tokens.csv'
