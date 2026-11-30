"""Build the frozen lookup probe and score per-item model predictions. Standard library only."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


COLORS = ("red", "blue", "green", "black")
LOCKERS = ("North", "South", "East", "West", "Hill", "Lake", "Mill", "Park")
PARCELS = ("Alder", "Birch", "Cedar", "Maple", "Pine", "Oak", "Ash", "Elm")
ROOT = Path(__file__).resolve().parent


def make_cases():
    rng = random.Random(2230634)
    cases = []
    for task in ("direct", "two_hop"):
        for n in range(32):
            places = rng.sample(LOCKERS, 4)
            names = rng.sample(PARCELS, 4)
            colors = list(COLORS)
            rng.shuffle(colors)
            gold_a = COLORS[n % 4]
            gold_b = COLORS[(n + 1 + (n // 4) % 3) % 4]
            target, other = colors.index(gold_a), colors.index(gold_b)
            order = rng.sample(range(4), 4)
            route_order = rng.sample(range(4), 4)
            pair = f"{task}-{n:02d}"
            for variant, gold in (("a", gold_a), ("b", gold_b)):
                seals, routes = colors.copy(), places.copy()
                if variant == "b":
                    changed = seals if task == "direct" else routes
                    changed[target], changed[other] = changed[other], changed[target]
                facts = [f"Locker {places[i]} has a {seals[i]} seal." for i in order]
                if task == "direct":
                    cue = f"The color of the seal on locker {places[target]} is"
                else:
                    facts += [f"Parcel {names[i]} goes to locker {routes[i]}." for i in route_order]
                    cue = f"The color of the seal on the locker for parcel {names[target]} is"
                cases.append(dict(id=f"{pair}-{variant}", pair=pair, task=task,
                                  prompt="\n".join(facts) + "\n\n" + cue, gold=gold))
    return cases


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def score(cases, predictions):
    expected = {c["id"] for c in cases}
    by_id = {p["id"]: p["choice"] for p in predictions}
    if len(by_id) != len(predictions) or set(by_id) != expected:
        raise ValueError("Prediction IDs must cover each case exactly once.")
    if any(choice not in COLORS for choice in by_id.values()):
        raise ValueError(f"Expected predictions drawn from {COLORS}.")
    summary = {}
    for task in sorted({c["task"] for c in cases}):
        subset = [c for c in cases if c["task"] == task]
        pairs = defaultdict(list)
        for c in subset:
            pairs[c["pair"]].append(c)
        summary[task] = {
            "correct": sum(by_id[c["id"]] == c["gold"] for c in subset),
            "items": len(subset),
            "both_correct": sum(all(by_id[c["id"]] == c["gold"] for c in pair)
                                for pair in pairs.values()),
            "pairs": len(pairs),
        }
    return summary


def contrasts(cases, p, q):
    # The pair is the unit of comparison. Both variants must be correct.
    score(cases, p)
    score(cases, q)
    arms = [{r["id"]: r["choice"] for r in arm} for arm in (p, q)]
    pairs = defaultdict(list)
    for c in cases:
        pairs[(c["task"], c["pair"])].append(c)
    by_task = defaultdict(Counter)
    for (task, _), pair in pairs.items():
        a, b = [all(arm[c["id"]] == c["gold"] for c in pair) for arm in arms]
        label = ("both_pass" if a else "both_fail") if a == b else ("first_only" if a else "second_only")
        by_task[task][label] += 1
    return by_task


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["build", "score", "compare"])
    cli.add_argument("predictions", nargs="*")
    args = cli.parse_args()
    expected_count = {"build": 0, "score": 1, "compare": 2}[args.action]
    if len(args.predictions) != expected_count:
        cli.error(f"{args.action} takes {expected_count} prediction files")
    fixture = ROOT / "probe.jsonl"
    if args.action == "build":
        fixture.write_text("".join(json.dumps(c) + "\n" for c in make_cases()))
    elif args.action == "score":
        print(json.dumps(score(read_jsonl(fixture), read_jsonl(args.predictions[0])), indent=2))
    else:
        print(json.dumps(contrasts(read_jsonl(fixture), *map(read_jsonl, args.predictions)), indent=2))
