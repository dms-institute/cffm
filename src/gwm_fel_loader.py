"""Reusable loader for the 99,053 formally FEL-defined words in .cache_qa/library.sqlite (GWM).

Loads ONLY genuine `form == 'fel'` records with real typed slots/arguments:
- ~69,298 FEL kind definitions ("A/An <kind> is a kind of <parent>.")
- ~29,754 FEL argument-bearing predicates across arity 1, 2, and 3 (every word with its
  exact typed slot list, e.g. [('X', 'organism'), ('Y', 'object'), ('Z', 'organism')]).
"""
import json
import re
import sqlite3
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent.parent / ".cache_qa" / "library.sqlite"
KIND_RE = re.compile(r"^(?:A|An)\s+(.+?)\s+is a kind of\s+(.+?)\.$")


def load_gwm_fel(db_path=DEFAULT_DB, max_kinds=None):
    """Load the GWM FEL kind hierarchy and all multi-arity typed FEL predicates.

    Returns:
        kinds: dict[str, str]   kind_name -> parent_kind_name (cycle-free, rooted at 'object')
        predicates: list[dict]  each has {'term', 'arity', 'slot_types': tuple[str, ...], 'text'}
    """
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    kinds = {}
    predicates = []

    for (rec_str,) in db.execute("SELECT record FROM words WHERE space='GWM'"):
        d = json.loads(rec_str)
        if d.get("form") != "fel":
            continue
        slots = d.get("slots") or []
        txt = d.get("text", "").strip()
        if not slots:
            m = KIND_RE.match(txt)
            if m:
                child = m.group(1).strip().lower().replace(" ", "_")
                parent = m.group(2).strip().lower().replace(" ", "_")
                if child != parent:
                    kinds[child] = parent
        else:
            stypes = tuple(s["type"].strip().lower().replace(" ", "_") for s in slots)
            predicates.append(dict(
                term=d["term"],
                arity=len(stypes),
                slot_types=stypes,
                text=txt,
            ))
    db.close()

    # Optional cap for quick sub-scale experiments while keeping ancestor chains intact
    if max_kinds is not None and len(kinds) > max_kinds:
        keep = set()
        for k in sorted(kinds):
            if len(keep) >= max_kinds:
                break
            cur = k
            seen = set()
            chain = []
            while cur in kinds and cur not in seen:
                seen.add(cur)
                chain.append(cur)
                cur = kinds[cur]
            if len(keep) + sum(1 for x in chain if x not in keep) <= max_kinds:
                keep.update(chain)
        kinds = {k: (kinds[k] if kinds[k] in keep else "object") for k in keep}

    # Guarantee cycle-free hierarchy rooted at 'object'
    for k in list(kinds):
        seen = set()
        cur = k
        while cur in kinds:
            if cur in seen:
                kinds[cur] = "object"
                break
            seen.add(cur)
            cur = kinds[cur]

    return kinds, predicates


if __name__ == "__main__":
    kinds, preds = load_gwm_fel()
    by_a = {a: sum(1 for p in preds if p["arity"] == a) for a in (1, 2, 3)}
    stypes = sorted({t for p in preds for t in p["slot_types"]})
    print(f"GWM FEL Library: {len(kinds):,} kinds, {len(preds):,} typed predicates (arity {by_a}), slot types: {stypes}")
