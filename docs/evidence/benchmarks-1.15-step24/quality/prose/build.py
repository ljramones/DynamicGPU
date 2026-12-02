"""Author and independently check two short narratives before any Step 24 model output."""
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
rng = random.Random(240188)
themes = {
    "workshop": (["iron", "gold", "silver", "steel"], ["Alder", "Bay", "Dune", "Elm"]),
    "kitchen": (["bread", "rice", "fish", "corn"], ["Ash", "Bell", "Cedar", "Drum"]),
}
people = ["Helen", "Peter", "Jane", "Mark", "Emma", "Alan", "Lucy", "John"]


def passages(theme, routes, materials, target):
    if theme == "workshop":
        first = ("The night foreman left his successor a note about the repair crew. "
                 + " ".join(f"{person} would spend the shift in {room}." for person,room in routes)
                 + " They were to keep to those assignments until morning.")
        second = ("The buyer kept a separate account of the sheet metal delivered that week. "
                  + " ".join(f"The shipment for {room} consisted entirely of {metal}." for room,metal in materials)
                  + " Each workshop was already using its new stock.")
        return first, second, f"Which metal was available to {target} during that shift?"
    first = ("When the festival started, the duty clerk wrote down where each visitor had gone for lunch. "
             + " ".join(f"{person} took a place at the {room} table." for person,room in routes)
             + " Nobody changed tables after the doors opened.")
    second = ("The kitchen team had agreed to serve a different food at each table, so the runners checked the final menu. "
              + " ".join(f"People at {room} were served {food}." for room,food in materials)
              + " Every guest had the food assigned to that table.")
    return first, second, f"Which food did {target} receive for lunch?"


def answer(theme, prompt):
    if theme == "workshop":
        people_to_keys = dict(re.findall(r"(\w+) would spend the shift in (\w+)\.", prompt))
        keys_to_answers = dict(re.findall(r"The shipment for (\w+) consisted entirely of (\w+)\.", prompt))
        person = re.search(r"available to (\w+) during", prompt)[1]
    else:
        people_to_keys = dict(re.findall(r"(\w+) took a place at the (\w+) table", prompt))
        keys_to_answers = dict(re.findall(r"People at (\w+) were served (\w+)\.", prompt))
        person = re.search(r"food did (\w+) receive", prompt)[1]
    assert len(people_to_keys)==len(keys_to_answers)==4
    return keys_to_answers[people_to_keys[person]]


rows=[]
for theme,(choices,places) in themes.items():
    for i in range(16):
        visitors=rng.sample(people,4)
        rooms=rng.sample(places,4)
        labels=[choices[(i+j)%4] for j in range(4)]
        order1=rng.sample(range(4),4); order2=rng.sample(range(4),4)
        pair=f"prose-{theme}-{i:02}"
        for side in (0,1):
            dest=rooms.copy(); values=labels.copy()
            if side:
                change=dest if (i//4)%2==0 else values
                change[0],change[1]=change[1],change[0]
            l1,l2,q=passages(theme,[(visitors[n],dest[n]) for n in order1],[(rooms[n],values[n]) for n in order2],visitors[0])
            blocks=[l1,l2] if i%2==0 else [l2,l1]
            prompt="\n\n".join([*blocks,q+"\nAnswer:"])
            gold=answer(theme,prompt); assert gold==labels[side]
            r=dict(id=f"{pair}-{'ab'[side]}",pair=pair,source_id=f"{pair}-{'ab'[side]}",source_pair=pair,family=theme,task="two_hop",
                   order="assignment-first" if i%2==0 else "inventory-first",cue="prose-question",step23_control=False,
                   prompt=prompt,gold=gold,choices=choices)
            rows.append(r)
    assert Counter(r["gold"] for r in rows if r["family"]==theme)=={c:8 for c in choices}
for a,b in zip(rows[::2],rows[1::2]):
    assert a["gold"]!=b["gold"] and a["prompt"].split("\n\n")[-1]==b["prompt"].split("\n\n")[-1]
    assert Counter(a["prompt"].split())==Counter(b["prompt"].split())
    assert sum(x!=y for x,y in zip(a["prompt"].split("\n\n"),b["prompt"].split("\n\n")))==1
text="".join(json.dumps(r)+"\n" for r in rows)
(ROOT/"probe.jsonl").write_text(text)
(ROOT/"freeze.json").write_text(json.dumps(dict(cases=len(rows),pairs=32,seed=240188,oracle=64,sha256=hashlib.sha256(text.encode()).hexdigest(),
    design="Two paragraphs per prompt. Counterfactual swaps change assignment or supply in one paragraph only. All words, final question and other paragraph remain fixed. Each family uses four uniformly represented answers."),indent=2)+"\n")
