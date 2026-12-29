"""Large FEL-typed factual & causal graph grounded in the 69,279 GWM FEL concepts.

Streams all 3.42M ConceptNet triples (.cache_qa/conceptnet.parquet), normalizes
English concepts to GWM FEL kinds (exact match or head-noun FEL inheritance),
and admits ONLY edges whose endpoints satisfy the relation's FEL argument
signature inside the 256-unit RichGWMFELField.

Supports FEL-gated multi-hop bidirectional wave propagation with explicit
relation-type weighting, causal directionality, and antonym/negation polarity.
"""
import os
import re
import sys
import time
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)

from gwm_fel_loader import load_gwm_fel
from test_gwm_rich_multihop import RichGWMFELField, RICH_SLOT_KINDS

# Strict FEL relation catalog:
# rel -> (required_src_type, required_dst_type, base_weight, symmetric, polarity)
# None means any GWM FEL 'object' (top-level FEL kind).
FEL_RELATIONS = {
    "Causes":          (None,              None,              2.6, False, +1.0),
    "CausesDesire":    (None,              None,              1.8, False, +1.0),
    "UsedFor":         ("physical_entity", None,              2.4, False, +1.0),
    "AtLocation":      ("physical_entity", "physical_entity", 2.5, False, +1.0),
    "PartOf":          ("physical_entity", "physical_entity", 2.2, False, +1.0),
    "HasA":            ("physical_entity", "physical_entity", 2.0, False, +1.0),
    "MadeOf":          ("physical_entity", "matter_entity",   2.6, False, +1.0),
    "CapableOf":       ("organism",        None,              2.2, False, +1.0),
    "HasProperty":     (None,              None,              2.0, False, +1.0),
    "HasPrerequisite": (None,              None,              2.1, False, +1.0),
    "HasSubevent":     (None,              None,              2.0, False, +1.0),
    "MotivatedByGoal": (None,              None,              2.0, False, +1.0),
    "ReceivesAction":  ("physical_entity", None,              1.9, False, +1.0),
    "CreatedBy":       ("physical_entity", None,              2.0, False, +1.0),
    "Desires":         ("organism",        None,              1.8, False, +1.0),
    "IsA":             (None,              None,              1.7, False, +1.0),
    "MannerOf":        (None,              None,              1.5, False, +1.0),
    "HasContext":      (None,              None,              1.4, False, +1.0),
    "Synonym":         (None,              None,              1.6, True,  +1.0),
    "SimilarTo":       (None,              None,              1.4, True,  +1.0),
    "RelatedTo":       (None,              None,              1.0, True,  +1.0),
    "Antonym":         (None,              None,              2.2, True,  -1.0),
}

# Pre-strip leading articles in ConceptNet English phrases
_ART_RE = re.compile(r"^(?:a|an|the|to)\s+")


def _clean_cn_uri(uri):
    """Extract clean English concept string from ConceptNet URI like /c/en/revolving_door/n."""
    if not uri.startswith("/c/en/"):
        return ""
    parts = uri.split("/")
    if len(parts) < 4:
        return ""
    text = parts[3].replace("_", " ").strip().lower()
    text = _ART_RE.sub("", text)
    return text


class FELFactualGraph:
    """Large FEL-typed factual/causal graph backed by the 256-unit RichGWMFELField."""

    def __init__(self, field, kinds):
        self.field = field
        self.kinds = kinds
        # Precompute hard FEL resonance masks from the 256-unit oscillator field
        self.res_masks = {sk: field.resonant_mask(field.sk_ix[sk]) for sk in field.slot_kinds}

        # Map concept string -> GWM concept id (exact or head-noun FEL inheritance)
        self.term_to_id = {}
        self.term_to_gwm = {}
        self.id_to_term = []
        # Seed with all 69,279 exact GWM FEL kinds
        for i, k in enumerate(field.K):
            self.term_to_id[k] = i
            self.term_to_gwm[k] = i
            self.id_to_term.append(k)

        # Adjacency: node_id -> list of (dst_id, rel_name, signed_weight)
        self.fwd = defaultdict(list)
        self.rev = defaultdict(list)
        self.n_edges = 0
        self.n_rejected_type = 0
        self.rel_counts = defaultdict(int)

        # Precompute GWM ancestor chains + IDF weights for taxonomic fallback
        self.anc_cache = {}
        anc_freq = defaultdict(int)
        for k in kinds:
            chain = self.get_ancestors(k)
            for a in chain:
                anc_freq[a] += 1
        logN = np.log(len(kinds) + 1.0)
        self.anc_weight = {a: float(logN - np.log(c + 1.0)) for a, c in anc_freq.items()}

    def get_ancestors(self, k):
        if k in self.anc_cache:
            return self.anc_cache[k]
        chain = []
        cur = k
        seen = set()
        while cur in self.kinds and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            cur = self.kinds[cur]
        self.anc_cache[k] = chain
        return chain

    def _resolve_gwm_type_id(self, text):
        """Resolve a ConceptNet phrase to its exact GWM FEL kind index (or head-noun FEL kind)."""
        if text in self.field.ix:
            return self.field.ix[text]
        # Simple singularization
        if text.endswith("s") and text[:-1] in self.field.ix:
            return self.field.ix[text[:-1]]
        if text.endswith("es") and text[:-2] in self.field.ix:
            return self.field.ix[text[:-2]]
        if text.endswith("ies") and (text[:-3] + "y") in self.field.ix:
            return self.field.ix[text[:-3] + "y"]
        # Multi-word phrase: check last 2 words or head noun (last word) in GWM FEL kinds
        words = text.split()
        if len(words) >= 2:
            if len(words) >= 3:
                tail2 = words[-2] + " " + words[-1]
                if tail2 in self.field.ix:
                    return self.field.ix[tail2]
            head = words[-1]
            if head in self.field.ix:
                return self.field.ix[head]
            if head.endswith("s") and head[:-1] in self.field.ix:
                return self.field.ix[head[:-1]]
        return -1

    def _intern_node(self, text, gwm_idx):
        nid = self.term_to_id.get(text)
        if nid is not None:
            return nid
        nid = len(self.id_to_term)
        self.term_to_id[text] = nid
        self.term_to_gwm[text] = gwm_idx
        self.id_to_term.append(text)
        return nid

    def _check_fel_slot(self, gwm_idx, req_type):
        if req_type is None:
            return True
        return bool(self.res_masks[req_type][gwm_idx])

    def load_conceptnet_parquet(self, path=None, min_weight=1.0, max_related_per_node=25):
        """Stream all 3.42M ConceptNet triples and admit strictly FEL-typed factual/causal edges."""
        path = path or os.path.join(ROOT, ".cache_qa", "conceptnet.parquet")
        tbl = pq.read_table(path, columns=["rel", "arg1", "arg2", "weight"])
        rels = tbl["rel"].to_pylist()
        a1s = tbl["arg1"].to_pylist()
        a2s = tbl["arg2"].to_pylist()
        wts = tbl["weight"].to_pylist()

        rel_cap_used = defaultdict(int)
        seen_edges = set()

        for r_uri, u1, u2, w in zip(rels, a1s, a2s, wts):
            if w < min_weight:
                continue
            r = r_uri.rsplit("/", 1)[-1]
            spec = FEL_RELATIONS.get(r)
            if spec is None:
                continue
            t1 = _clean_cn_uri(u1)
            t2 = _clean_cn_uri(u2)
            if not t1 or not t2 or t1 == t2 or len(t1) > 45 or len(t2) > 45:
                continue

            g1 = self._resolve_gwm_type_id(t1)
            g2 = self._resolve_gwm_type_id(t2)
            if g1 < 0 or g2 < 0:
                continue

            req1, req2, base_w, sym, pol = spec
            if not (self._check_fel_slot(g1, req1) and self._check_fel_slot(g2, req2)):
                self.n_rejected_type += 1
                continue

            n1 = self._intern_node(t1, g1)
            n2 = self._intern_node(t2, g2)

            # Cap noisy high-degree RelatedTo hub edges so causal/typed edges dominate
            if r == "RelatedTo":
                if rel_cap_used[n1] >= max_related_per_node and rel_cap_used[n2] >= max_related_per_node:
                    continue
                rel_cap_used[n1] += 1
                rel_cap_used[n2] += 1

            ekey = (n1, n2, r)
            if ekey in seen_edges:
                continue
            seen_edges.add(ekey)

            sw = float(pol * base_w * np.log1p(min(w, 10.0)))
            self.fwd[n1].append((n2, r, sw))
            self.rev[n2].append((n1, r, sw))
            if sym:
                self.fwd[n2].append((n1, r, sw))
                self.rev[n1].append((n2, r, sw))
            self.n_edges += 1
            self.rel_counts[r] += 1

        # Degree-normalize node outgoing weights (hub damping)
        self.deg = {u: float(np.sqrt(len(es) + 2.0)) for u, es in self.fwd.items()}
        self.rdeg = {u: float(np.sqrt(len(es) + 2.0)) for u, es in self.rev.items()}
        return self.n_edges

    def propagate_wave(self, seed_nodes, preferred_rels=None, steps=2, decay=0.45, direction="both", max_frontier=80):
        """FEL-gated multi-hop wave propagation from seed_nodes over the factual/causal graph."""
        import heapq
        pref = set(preferred_rels) if preferred_rels else set()
        act = defaultdict(float)
        for u, w0 in seed_nodes.items():
            act[u] += w0

        frontier = dict(seed_nodes)
        fwd_map = self.fwd
        rev_map = self.rev
        deg_map = self.deg
        rdeg_map = self.rdeg
        for step in range(steps):
            nxt = defaultdict(float)
            step_decay = decay ** (step + 1)
            for u, val in frontier.items():
                if -1e-3 < val < 1e-3:
                    continue
                if direction != "rev":
                    es = fwd_map.get(u)
                    if es:
                        scale = val * step_decay / deg_map[u]
                        for v, r, sw in es:
                            nxt[v] += scale * sw * (2.2 if r in pref else 1.0)
                if direction != "fwd":
                    es = rev_map.get(u)
                    if es:
                        rev_scale = 1.0 if direction == "rev" else 0.75
                        scale = val * step_decay * rev_scale / rdeg_map[u]
                        for v, r, sw in es:
                            nxt[v] += scale * sw * (2.2 if r in pref else 1.0)
            if len(nxt) > max_frontier:
                top_items = heapq.nlargest(max_frontier, nxt.items(), key=lambda kv: abs(kv[1]))
                nxt = dict(top_items)
            for v, vv in nxt.items():
                act[v] += vv
            frontier = nxt
        return act


if __name__ == "__main__":
    t0 = time.perf_counter()
    kinds, _ = load_gwm_fel()
    field = RichGWMFELField(kinds, side=16, seed=0)
    field.learn_local_plasticity(epochs=20)
    fg = FELFactualGraph(field, kinds)
    n_edges = fg.load_conceptnet_parquet()
    print(
        f"Built FEL-typed factual/causal graph in {time.perf_counter()-t0:.1f}s:\n"
        f"  Nodes: {len(fg.id_to_term):,} (all grounded in 69,279 GWM FEL kinds)\n"
        f"  FEL-legal factual/causal edges: {n_edges:,} (rejected {fg.n_rejected_type:,} FEL type violations!)\n"
        f"  Top relations: {sorted(fg.rel_counts.items(), key=lambda x: -x[1])[:12]}"
    )
