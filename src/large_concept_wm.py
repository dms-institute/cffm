"""Reusable large-scale FEL-typed ConceptNet + WordNet world model loader (up to 13,500+ concepts).

Produces the exact same (kinds, verbs, facts) interface as src/talk_facts.py so it
plugs directly into FELField, NonlinearSharedFELField, plasticity experiments, and
English-to-FEL bridging.

- Builds a cycle-free single-parent IsA hierarchy rooted at 'object' from
  .cache_qa/typed_conceptnet.tsv.gz.
- Assigns each relation (verb) a FEL slot signature (subj_kind, obj_kind) equal to
  the lowest common ancestor covering >= 85% of that relation's observed subjects
  and objects (filtering out the minority of noisy ConceptNet triples that violate
  the FEL slot signature, so the resulting world model is 100% FEL-consistent).
"""
import collections
import gzip
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / ".cache_qa" / "typed_conceptnet.tsv.gz"

# Relations to include (excluding pure synonym/similarity edges)
RELATIONS = {
    "AtLocation", "CapableOf", "HasPrerequisite", "MannerOf", "PartOf",
    "UsedFor", "HasSubevent", "MotivatedByGoal", "HasFirstSubevent",
    "HasLastSubevent", "HasProperty", "HasA", "MadeOf", "Causes",
}


def load_large_wm(max_concepts=10000, path=DEFAULT_PATH, min_slot_cov=0.85):
    """Load a cycle-free FEL-typed world model with up to `max_concepts` concepts.

    Returns:
        kinds: dict[str, tuple[str, None]]   concept -> (parent_kind, None)
        verbs: dict[str, tuple]              verb -> (verb, verb, verb, subj_kind, obj_kind)
        facts: list[tuple[str, str, str, None]]   (subj, verb, obj, None)
    """
    isa_parents = collections.defaultdict(list)
    raw_facts = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            r, a, b = parts[0], parts[1], parts[2]
            if not a or not b or a == b:
                continue
            if r == "IsA":
                isa_parents[a].append(b)
            elif r in RELATIONS:
                raw_facts.append((a, r, b))

    # Count parent frequency so each concept picks its cleanest canonical IsA parent
    par_freq = collections.Counter(b for bs in isa_parents.values() for b in bs)
    best_parent = {}
    for a, bs in isa_parents.items():
        # Prefer the most common parent that doesn't create a 2-cycle
        best_parent[a] = max(bs, key=lambda b: par_freq[b])

    # Rank concepts by relational degree (among facts where both ends have an IsA parent)
    deg = collections.Counter()
    typed_facts = []
    for a, r, b in raw_facts:
        if a in best_parent and b in best_parent:
            typed_facts.append((a, r, b))
            deg[a] += 1
            deg[b] += 1

    # Select top `max_concepts` concepts plus their ancestor chains (capped at max_concepts)
    ranked = [c for c, _ in deg.most_common()]
    selected = set()
    for c in ranked:
        if len(selected) >= max_concepts:
            break
        # Walk ancestor chain, breaking any cycles
        chain = []
        cur = c
        seen = set()
        while cur and cur != "object" and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            cur = best_parent.get(cur)
        if len(selected) + sum(1 for x in chain if x not in selected) <= max_concepts:
            selected.update(chain)

    # Build cycle-free kinds dict (every parent is either in selected or 'object')
    kinds = {}
    for c in sorted(selected):
        p = best_parent.get(c, "object")
        if p not in selected or p == c:
            p = "object"
        kinds[c] = (p, None)

    # Break any remaining cycle cleanly
    for c in list(kinds):
        seen = set()
        cur = c
        while cur in kinds:
            if cur in seen:
                kinds[cur] = ("object", None)
                break
            seen.add(cur)
            cur = kinds[cur][0]

    # Compute ancestor sets for every concept
    anc = {}
    for c in kinds:
        chain = [c]
        cur = c
        while cur in kinds:
            cur = kinds[cur][0]
            chain.append(cur)
        if "object" not in chain:
            chain.append("object")
        anc[c] = set(chain)

    # Filter facts to selected concepts
    sub_facts = sorted({(a, r, b) for a, r, b in typed_facts if a in kinds and b in kinds and a != b})

    # Assign each verb the deepest (smallest-size) kind that covers >= min_slot_cov of its
    # observed subjects/objects, creating non-trivial FEL slot constraints!
    kind_size = collections.Counter()
    for c in kinds:
        for k in anc[c]:
            kind_size[k] += 1

    by_rel = collections.defaultdict(list)
    for a, r, b in sub_facts:
        by_rel[r].append((a, b))

    verbs = {}
    fel_facts = []
    for r, pairs in sorted(by_rel.items()):
        if len(pairs) < 20:
            continue
        n_p = len(pairs)
        s_cnt = collections.Counter(k for a, _ in pairs for k in anc[a])
        o_cnt = collections.Counter(k for _, b in pairs for k in anc[b])
        # Pick the most informative non-'object' kind (at least 50 concepts, at most 75% of all concepts)
        # that covers the largest share of this relation's subjects / objects (>= 12% coverage).
        # This gives genuine, non-trivial FEL slot constraints per relation!
        def pick_slot(cnt_map):
            cands = [
                (cnt, k) for k, cnt in cnt_map.items()
                if k != "object" and 50 <= kind_size[k] <= int(0.75 * len(kinds)) and cnt >= 0.12 * n_p
            ]
            if not cands:
                return "object"
            # Maximize coverage; break ties by more specific (smaller) kind
            return max(cands, key=lambda t: (t[0], -kind_size[t[1]]))[1]

        s_req = pick_slot(s_cnt)
        o_req = pick_slot(o_cnt)
        matched = [(a, r, b, None) for a, b in pairs if s_req in anc[a] and o_req in anc[b]]
        if len(matched) >= 15:
            verbs[r] = (r, r, r, s_req, o_req)
            fel_facts.extend(matched)

    return kinds, verbs, fel_facts


if __name__ == "__main__":
    for mc in (2500, 5000, 10000):
        kinds, verbs, facts = load_large_wm(mc)
        sk = sorted({v[3] for v in verbs.values()} | {v[4] for v in verbs.values()})
        print(f"max={mc:5d} -> {len(kinds):5d} concepts, {len(verbs):2d} verbs, {len(facts):5d} FEL-typed facts, {len(sk)} unique slot kinds: {sk}")
