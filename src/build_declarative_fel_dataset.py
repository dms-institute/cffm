"""Build a strictly DECLARATIVE (ZERO solution steps!) English -> FEL training dataset.

Every example maps diverse natural English -> ONLY raw declarative FEL givens + unknown.
The translator NEVER outputs arithmetic expressions, derived steps, answer letters, or code:
  - Quantitative givens: raw typed facts (has, gains, loses, rate, duration, unit_price,
    total_of, diff, box_pack) — CFFM's FEL unit/conservation engine does ALL the math!
  - Science givens: raw entities + observed increase/decrease + mechanisms (from ARC *train* only).
  - Logic givens: raw entity kinds, locations, carriers, spatial relations (from bAbI *train* only).
  - Code givens: raw FEL I/O types + examples — Pure RCD synthesizes the program!

Writes: results/declarative_fel_train.jsonl (zero test leakage!)
"""
import json
import os
import random
import re
import sys
import tarfile
import pyarrow.parquet as pq

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)

from fel_causal_laws import _detect_dir, MECHANISM_LAWS


def gen_declarative_math(n=600, seed=0):
    """Diverse natural-English paraphrases (pronouns, idioms, varied order) -> RAW declarative FEL givens only!"""
    rng = random.Random(seed)
    people = [("Alice", "She"), ("Maya", "She"), ("Nora", "She"), ("Elena", "She"),
              ("Ben", "He"), ("Liam", "He"), ("Sam", "He"), ("Noah", "He")]
    items = [("egg", "eggs"), ("apple", "apples"), ("marble", "marbles"), ("peach", "peaches"),
             ("rose", "roses"), ("coin", "coins"), ("book", "books"), ("cookie", "cookies")]
    out = []

    for i in range(n):
        name, pron = rng.choice(people)
        sg, pl = rng.choice(items)
        ent = name.lower()
        k = i % 6

        if k == 0:
            # Initial + two losses + sell remainder at unit price (diverse paraphrases!)
            a = rng.randint(12, 40)
            b = rng.randint(2, 5)
            c = rng.randint(2, 5)
            p = rng.randint(2, 9)
            templates = [
                f"{name} starts with {a} {pl}. {pron} eats {b} in the morning and uses {c} for baking. {pron} sells the rest for ${p} per {sg}. How much in dollars does {pron.lower()} make?",
                f"{name}'s basket holds {a} {pl}. {pron} gives {b} to a friend and loses {c}. The remaining {pl} are sold at ${p} each. How many dollars does {name} earn?",
                f"{name} picked {a} {pl}. After eating {b} and donating {c}, {pron.lower()} sold the remainder for ${p} a {sg}. How much money did {name} make?",
            ]
            prompt = rng.choice(templates)
            fel = {
                "domain": "math",
                "givens": [
                    {"op": "has", "entity": ent, "item": sg, "qty": a},
                    {"op": "loses", "entity": ent, "item": sg, "qty": b},
                    {"op": "loses", "entity": ent, "item": sg, "qty": c},
                    {"op": "unit_price", "item": sg, "qty": p, "unit": "dollar"},
                ],
                "unknown": {"goal": "revenue", "entity": ent, "unit": "dollar"},
            }
        elif k == 1:
            # Rate + Duration with mixed time units (hour vs minute, day vs week) — ZERO conversion in translator!
            rate = rng.randint(2, 20)
            if rng.random() < 0.5:
                hrs = rng.randint(2, 6)
                r_unit, d_val, d_unit = "minute", hrs, "hour"
                prompt = rng.choice([
                    f"{name} collects {pl} for {hrs} hours. {pron} can collect {rate} {pl} a minute. How many {pl} does {name} collect?",
                    f"Working for {hrs} hours, {name} gathers {rate} {pl} every minute. How many {pl} in total?",
                ])
                fel = {
                    "domain": "math",
                    "givens": [
                        {"op": "rate", "entity": ent, "item": sg, "qty": rate, "per": r_unit},
                        {"op": "duration", "entity": ent, "qty": d_val, "unit": d_unit},
                    ],
                    "unknown": {"goal": "total_from_rate", "entity": ent, "item": sg},
                }
            else:
                mins = rng.choice([15, 20, 30, 45, 50, 90])
                prompt = rng.choice([
                    f"{name} earns ${rate} an hour for tutoring. Yesterday, {pron.lower()} worked for {mins} minutes. How much did {pron.lower()} earn?",
                    f"{name} makes ${rate} per hour. If {pron.lower()} works {mins} minutes, how many dollars does {name} make?",
                ])
                fel = {
                    "domain": "math",
                    "givens": [
                        {"op": "rate", "entity": ent, "item": "dollar", "qty": rate, "per": "hour"},
                        {"op": "duration", "entity": ent, "qty": mins, "unit": "minute"},
                    ],
                    "unknown": {"goal": "total_from_rate", "entity": ent, "item": "dollar"},
                }
        elif k == 2:
            # Linear sum + difference (declarative total + diff — ZERO algebra in translator!)
            less = rng.randint(10, 60)
            diff = rng.randint(4, 30)
            tot = 2 * less + diff
            c1, c2 = rng.choice([("gold", "silver"), ("red", "blue"), ("green", "yellow"), ("large", "small")])
            ask = rng.choice([c1, c2])
            prompt = rng.choice([
                f"{name} has {tot} {pl}. There are {diff} more {c1} {pl} than {c2} {pl}. How many {ask} {pl} does {name} have?",
                f"In a jar of {tot} {pl}, {c1} {pl} outnumber {c2} {pl} by {diff}. How many {ask} {pl} are there?",
            ])
            fel = {
                "domain": "math",
                "givens": [
                    {"op": "total_of", "parts": [c1, c2], "qty": tot},
                    {"op": "diff", "more": c1, "less": c2, "qty": diff},
                ],
                "unknown": {"goal": "part_qty", "part": ask},
            }
        elif k == 3:
            # Containers/packs + gain/loss
            boxes = rng.randint(3, 12)
            per_box = rng.randint(5, 50)
            extra = rng.randint(5, 30)
            is_gain = rng.random() < 0.6
            if is_gain:
                prompt = f"{name} has {boxes} boxes with {per_box} {pl} in each box. Then {pron.lower()} gets {extra} more {pl} from a friend. How many {pl} does {name} have now?"
                change_op = "gains"
            else:
                prompt = f"{name} bought {boxes} packs of {per_box} {pl} each. {pron} gave away {extra} {pl}. How many {pl} are left?"
                change_op = "loses"
            fel = {
                "domain": "math",
                "givens": [
                    {"op": "packs", "entity": ent, "item": sg, "groups": boxes, "per_group": per_box},
                    {"op": change_op, "entity": ent, "item": sg, "qty": extra},
                ],
                "unknown": {"goal": "balance", "entity": ent, "item": sg},
            }
        elif k == 4:
            # Simple balance with gain + loss
            a = rng.randint(15, 50)
            b = rng.randint(4, 14)
            c = rng.randint(5, 25)
            prompt = rng.choice([
                f"{name} had {a} {pl}. {pron} gave {b} {pl} to a neighbor and then bought {c} more. How many {pl} does {name} have now?",
                f"Starting with {a} {pl}, {name} lost {b} and found {c}. How many {pl} are left?",
            ])
            fel = {
                "domain": "math",
                "givens": [
                    {"op": "has", "entity": ent, "item": sg, "qty": a},
                    {"op": "loses", "entity": ent, "item": sg, "qty": b},
                    {"op": "gains", "entity": ent, "item": sg, "qty": c},
                ],
                "unknown": {"goal": "balance", "entity": ent, "item": sg},
            }
        else:
            # Proportional comparison ("half as many" / "twice as many" + total)
            base = rng.randint(4, 30) * 2
            mult_word, mult_num = rng.choice([("half", 0.5), ("twice", 2), ("three times", 3)])
            prompt = rng.choice([
                f"{name} sold {base} {pl} in April, and then {pron.lower()} sold {mult_word} as many in May. How many {pl} did {name} sell altogether?",
                f"{name} read {base} pages yesterday and {mult_word} as many today. How many pages in total?",
            ])
            fel = {
                "domain": "math",
                "givens": [
                    {"op": "has", "entity": "first", "item": sg, "qty": base},
                    {"op": "scaled_from", "entity": "second", "ref": "first", "factor": mult_num},
                ],
                "unknown": {"goal": "sum_entities", "entities": ["first", "second"]},
            }

        out.append({"prompt": prompt, "fel_problem": fel})
    return out


def gen_declarative_logic(limit_per_task=150):
    """bAbI QA1, QA2, QA15, QA19 TRAIN splits only -> raw declarative FEL givens + unknown."""
    out = []
    with tarfile.open(os.path.join(ROOT, ".cache_qa", "babi.tar.gz")) as tf:
        # QA15 deduction (train)
        f = tf.extractfile("tasks_1-20_v1-2/en/qa15_basic-deduction_train.txt")
        plural = {"wolves": "wolf", "mice": "mouse", "cats": "cat", "sheep": "sheep"}
        story, givens = [], []
        cnt = 0
        for raw in f:
            if cnt >= limit_per_task:
                break
            line = raw.decode().strip()
            nid, rest = line.split(" ", 1)
            if nid == "1":
                story, givens = [], []
            if "\t" in rest:
                q, _, _ = rest.split("\t")
                m = re.match(r"What is (\w+) afraid of\?", q.strip(), re.I)
                if m:
                    out.append({
                        "prompt": " ".join(story + [q.strip()]),
                        "fel_problem": {
                            "domain": "logic",
                            "givens": list(givens),
                            "unknown": {"goal": "bind", "op": "afraid_of", "subj": m.group(1).lower()},
                        },
                    })
                    cnt += 1
            else:
                story.append(rest)
                m1 = re.match(r"(\w+) are afraid of (\w+)\.", rest, re.I)
                m2 = re.match(r"(\w+) is a (\w+)\.", rest, re.I)
                if m1:
                    givens.append({"op": "afraid_of", "a": plural.get(m1.group(1).lower(), m1.group(1).lower()), "b": plural.get(m1.group(2).lower(), m1.group(2).lower())})
                elif m2:
                    givens.append({"op": "is_a", "a": m2.group(1).lower(), "b": m2.group(2).lower()})

        # QA19 path-finding (train)
        f = tf.extractfile("tasks_1-20_v1-2/en/qa19_path-finding_train.txt")
        story, givens = [], []
        cnt = 0
        for raw in f:
            if cnt >= limit_per_task:
                break
            line = raw.decode().strip()
            nid, rest = line.split(" ", 1)
            if nid == "1":
                story, givens = [], []
            if "\t" in rest:
                q, _, _ = rest.split("\t")
                m = re.match(r"How do you go from the (\w+) to the (\w+)\?", q.strip())
                if m:
                    out.append({
                        "prompt": " ".join(story + [q.strip()]),
                        "fel_problem": {
                            "domain": "logic",
                            "givens": list(givens),
                            "unknown": {"goal": "path", "from": m.group(1), "to": m.group(2)},
                        },
                    })
                    cnt += 1
            else:
                story.append(rest)
                m = re.match(r"The (\w+) is (north|south|east|west) of the (\w+)\.", rest)
                if m:
                    givens.append({"op": f"{m.group(2)}_of", "a": m.group(1), "b": m.group(3)})
    return out


def gen_declarative_science(limit=400):
    """ARC-Easy & ARC-Challenge TRAIN splits only -> raw declarative science observations (NO answer!)."""
    out = []
    for rel in (".cache_qa/ARC-Easy-train.parquet", ".cache_qa/ARC-Challenge-train.parquet"):
        tbl = pq.read_table(os.path.join(ROOT, rel))
        qs = tbl["question"].to_pylist()
        chs = tbl["choices"].to_pylist()
        for q, ch in zip(qs, chs):
            if len(out) >= limit:
                break
            ql = q.lower()
            negated = bool(re.search(r"\b(?:not|except|least likely|incorrect|false|never)\b", ql))
            q_dir = _detect_dir(ql)
            found = []
            for triggers, _, _ in MECHANISM_LAWS:
                for t in triggers:
                    if t in ql and t not in found:
                        found.append(t)
                        break
            if not found and q_dir == 0:
                continue
            givens = []
            if q_dir != 0:
                givens.append({"op": "increase" if q_dir > 0 else "decrease", "terms": found[:2] or ["quantity"]})
            if found:
                givens.append({"op": "concept", "terms": found[:3]})
            prompt = "\n".join([q] + [f"({l}) {t}" for l, t in zip(ch["label"], ch["text"])])
            out.append({
                "prompt": prompt,
                "fel_problem": {
                    "domain": "science",
                    "givens": givens,
                    "unknown": {"goal": "causal_choice", "negated": negated},
                },
            })
    return out


def gen_declarative_code(n=150):
    """Natural English coding specs -> raw declarative FEL types + I/O examples (ZERO code!)."""
    templates = [
        ("Return the sum of all positive numbers in a list.", ["list_num"], "number", [([-2, 3, 5], 8), ([0, -1, 4], 4)]),
        ("Return True if the length of a string is a prime number.", ["string"], "bool", [("Hello", True), ("orange", False)]),
        ("Return all numbers in a list strictly greater than k.", ["list_num", "number"], "list_num", [([1, 5, 3, 8], 3, [5, 8]), ([2, 4], 5, [])]),
        ("Split a string into words, sort them alphabetically, and join with dashes.", ["string"], "string", [("b a c", "a-b-c"), ("dog cat", "cat-dog")]),
        ("Return the square of the difference of two numbers x and y.", ["number", "number"], "number", [(5, 2, 9), (3, 7, 16)]),
    ]
    out = []
    for i in range(n):
        desc, in_t, out_t, exs = templates[i % len(templates)]
        ex_str = "\n".join(f"Example: f({', '.join(repr(x) for x in e[:-1])}) == {repr(e[-1])}" for e in exs)
        out.append({
            "prompt": f"{desc}\n{ex_str}",
            "fel_problem": {
                "domain": "code",
                "givens": [{"op": "io", "in": list(e[:-1]), "out": e[-1]} for e in exs],
                "unknown": {"goal": "synth", "in_types": in_t, "out_type": out_t},
            },
        })
    return out


def main():
    rows = []
    rows.extend(gen_declarative_math(n=600))
    rows.extend(gen_declarative_logic(limit_per_task=150))
    rows.extend(gen_declarative_science(limit=400))
    rows.extend(gen_declarative_code(n=150))

    out_path = os.path.join(ROOT, "results", "declarative_fel_train.jsonl")
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    from collections import Counter
    print(f"Generated {len(rows):,} STRICTLY DECLARATIVE (zero-solution-steps) English -> FEL pairs at {out_path}")
    print("  Domain breakdown:", dict(Counter(r["fel_problem"]["domain"] for r in rows)))


if __name__ == "__main__":
    main()
