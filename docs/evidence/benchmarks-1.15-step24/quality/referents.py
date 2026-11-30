"""Disambiguate which entities a fragment describes using only the first hop of each question."""
import re

def entities(row,case):
    patterns={'locker':(r'Parcel (\w+) goes to locker (\w+)',r'for parcel (\w+)'),
              'museum':(r'(\w+) is visiting the (\w+) pavilion',r"(\w+)'s ticket"),
              'workshop':(r'(\w+) would spend the shift in (\w+)\.',r'available to (\w+) during'),
              'kitchen':(r'(\w+) took a place at the (\w+) table',r'food did (\w+) receive')}
    relation,query=patterns[case['family']]
    routes=dict(re.findall(relation,case['prompt']))
    assert len(routes)==4
    subject=re.search(query,case['prompt'].split('\n\n')[-1])[1];bridge=routes[subject]
    mentioned=sorted(n for n in set(routes)|set(routes.values()) if re.search(r'\b'+re.escape(n)+r'\b',row['answer'],re.I))
    return mentioned, [subject] if subject in mentioned else [], [bridge] if bridge in mentioned else []
