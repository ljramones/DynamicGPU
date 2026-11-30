"""Predeclared model-blind parser for an eight-token answer fragment."""
import re

NEGATIVE = re.compile(r"\b(?:no|not|never|neither|nor|except|incorrect|incorrectly|wrong|isn't|isnt|isn’t|isn\s*'\s*t|without)\b",re.I)
HEDGE = re.compile(r"\b(?:maybe|perhaps|might|could|possibly|probably|if|or|either|think|guess|would|seems?|unlikely|unclear)\b",re.I)

def tidy(s):
    return re.sub(r'\s+', ' ', s.strip().lower().replace('’',"'"))

def parse(text, choices):
    """Return asserted answer, class, and route. Gold, prompt ID, and engine are never arguments."""
    text=text.replace('<|endoftext|>','').strip()
    if not text: return '', 'empty','auto'
    tokens=re.compile(r'\b(?:'+'|'.join(re.escape(c) for c in choices)+r')\b',re.I)
    if not tokens.search(text):return '', 'no_label','auto'
    # End the answer line at a sentence terminator or paragraph boundary. A first line
    # consisting only of an assertion of a label is sufficient, e.g. "red. Next ...".
    clauses=[tidy(p) for p in re.split(r'(?<=[.!?])\s+|\n+',text) if p.strip()]
    first=clauses[0]
    found=[w.lower() for w in tokens.findall(first)]
    if len(set(found))!=1 or NEGATIVE.search(first) or HEDGE.search(first) or '?' in first:
        return '', 'review','blind'
    label=found[0]
    left=first[:tokens.search(first).start()].strip(' "`“(\t:*')
    right=first[tokens.search(first).end():].strip(' "`”\t*')
    if any(NEGATIVE.search(cl) and tokens.search(cl) for cl in clauses[1:]):
        return '', 'review','blind'
    introductory=re.fullmatch(r"(?:(?:the|a|an)\s+)?(?:answer|animal|seal|color|colour)(?:\s+(?:of\s+the\s+seal|in\s+question))?\s*(?:(?:is|was)|:|=)\s*(?:the|a|an)?",left)
    simple=left in ('','a','an','the','it is','it was','it is a','it is the',"it's","it's a","it's the",'is','is a','is the','answer','answer:','in fact,')
    if (introductory or simple) and (not right or re.fullmatch(r'[.!:;,)\]”_-]*',right) or re.match(r'^(?:[.!]|seal\b|one\b)',right)):
        return label,'asserted','auto'
    return '', 'review','blind'

if __name__=='__main__':
    c=['red','green','black','blue']
    for s,want in [(' red','red'),(' red. The next locker is','red'),('The answer is blue.','blue'),(' not red',''),('red or blue',''),('Maybe red',''),('If it were blue',''),('Red?',''),('Red. No, it is blue.',''),('incorrect',''),('The parcel with a red seal goes',''),('It is the black one.','black'),('Not blue. The answer is red.','')]:
        assert parse(s,c)[0]==want,(s,want,parse(s,c))
