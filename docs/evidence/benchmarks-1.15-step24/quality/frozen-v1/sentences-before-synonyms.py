"""Send possible contradictions across sentence boundaries to blinded review."""
import re
from answers import NEGATIVE,HEDGE,parse as base

def parse(text,choices):
    label,cl,via=base(text,choices)
    if via!='auto' or not label:return label,cl,via
    pattern=r'\b(?:'+'|'.join(re.escape(c) for c in choices)+r')\b'
    distinct=set(re.findall(pattern,text.lower()))
    if len(distinct)>1 or NEGATIVE.search(text) or HEDGE.search(text):return '','review','blind'
    return label,cl,via
if __name__=='__main__':
    choices=['red','blue','black','green']
    for fragment in ['red. Blue.','red\nblue','red. No.','red. Maybe.']:
        assert parse(fragment,choices)[2]=='blind',fragment
    assert parse('Red. Next question.',choices)[0]=='red'
