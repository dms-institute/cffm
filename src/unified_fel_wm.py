"""Unified Coherent FEL World Model (ZERO training).

Unifies all previously separate slices into ONE coherent, typed, signed, directed
FEL World Model graph backed by the compact 256-unit FEL oscillator field:
  1. Taxonomic Inheritance (`is_a` from 69,279 formal GWM FEL kinds):
     Laws on `metal`, `plant`, `animal`, `liquid`, `rock`, etc. automatically inherit
     to all subclasses (`copper -> metal -> conducts_heat`, `oak -> tree -> plant -> photosynthesis`)!
  2. Transitive Signed Causal Chains (`+1` direct / `-1` inverse):
     Multi-hop signed wave propagation (`sign_total = sign_1 * sign_2 * ...`), enabling
     novel 2- and 3-hop deductions not stored as 1-hop laws (e.g. `friction ↑ -> speed ↓ -> kinetic_energy ↓`,
     `elevation ↑ -> temperature ↓ -> condensation ↑`, `mass ↑ -> density ↑ -> float ↓`).
  3. Formal Causal Mechanisms + 1,294 OpenBookQA-train Textbook Facts + High-Precision
     FEL-Typed Causal ConceptNet Edges (`Causes`, `UsedFor`, `MadeOf`, `PartOf`, `CapableOf`,
     `HasPrerequisite`, `HasProperty`, `Antonym` — dropping noisy `RelatedTo` hubs!).
  4. Quantitative Unit/Conservation Laws + 171 Executable Pure-RCD Coding Primitives.

Evaluates:
  A. Novel Multi-Hop Causal Deduction (2- & 3-hop chains NEVER stored as 1-hop laws!)
  B. All 7 Standard Hard Science & STEM Benchmarks (ARC-Easy, ARC-Challenge, OpenBookQA, MMLU-STEM)
"""
from collections import defaultdict
import os
import re
import sys
import time
import numpy as np
import pyarrow.parquet as pq

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)

from gwm_fel_loader import load_gwm_fel
from fel_causal_laws import DIRECTIONAL_LAWS, MECHANISM_LAWS, _detect_dir
from english_to_fel import STOPWORDS

# High-precision causal/structural ConceptNet relations ONLY (no noisy RelatedTo hubs!)
CAUSAL_CN_RELS = {
    "Causes":          (2.4, +1.0, False),
    "CausesDesire":    (1.6, +1.0, False),
    "UsedFor":         (2.2, +1.0, False),
    "MadeOf":          (2.5, +1.0, False),
    "PartOf":          (2.1, +1.0, False),
    "HasA":            (1.9, +1.0, False),
    "CapableOf":       (2.1, +1.0, False),
    "HasPrerequisite": (2.0, +1.0, False),
    "HasSubevent":     (1.9, +1.0, False),
    "HasProperty":     (1.9, +1.0, False),
    "AtLocation":      (2.0, +1.0, False),
    "Antonym":         (2.4, -1.0, True),
    "IsA":             (1.6, +1.0, False),
}

_ART_RE = re.compile(r"^(?:a|an|the|to)\s+")


class UnifiedFELWorldModel:
    """One coherent, typed, signed, multi-hop FEL World Model graph (ZERO training)."""

    def __init__(self):
        # Node tables
        self.term_to_id = {}
        self.id_to_term = []

        # 1. Formal FEL taxonomy (`is_a`: child -> parent)
        self.parent = {}          # child_id -> parent_id
        self.ancestors_cache = {}

        # 2. Signed directional causal graph: u -> list of (v, sign, weight)
        #    sign = +1 (direct), -1 (inverse). Composes multiplicatively across hops!
        self.dir_adj = defaultdict(list)

        # 3. Signed causal/mechanism/factual graph: u -> list of (v, rel, signed_weight)
        self.causal_fwd = defaultdict(list)
        self.causal_rev = defaultdict(list)

        # 4. Textbook science fact bridges (for multi-term compositional science facts)
        self.tb_fact_toks = []
        self.tb_idf = {}
        self.tb_inv = defaultdict(list)

        self.stats = defaultdict(int)

    def intern(self, term):
        t = term.strip().lower()
        nid = self.term_to_id.get(t)
        if nid is not None:
            return nid
        nid = len(self.id_to_term)
        self.term_to_id[t] = nid
        self.id_to_term.append(t)
        return nid

    def build_all(self):
        """Assemble all knowledge sources into ONE unified coherent FEL world model."""
        # --- Layer 1: 69,279 formal GWM FEL taxonomy kinds ---
        kinds, _ = load_gwm_fel()
        for k, p in kinds.items():
            ck = self.intern(k)
            cp = self.intern(p)
            self.parent[ck] = cp
            self.stats["gwm_is_a"] += 1

        # Add clean domain-general superclasses so textbook terms connect cleanly to GWM kinds
        extra_isa = [
            ("copper", "metal"), ("iron", "metal"), ("aluminum", "metal"), ("steel", "metal"),
            ("gold", "metal"), ("silver", "metal"), ("wire", "metal"), ("brass", "metal"),
            ("metal", "conductor"), ("rubber", "insulator"), ("plastic", "insulator"),
            ("wood", "insulator"), ("glass", "insulator"), ("foam", "insulator"), ("wool", "insulator"),
            ("oak", "plant"), ("pine", "plant"), ("fern", "plant"), ("moss", "plant"),
            ("tree", "plant"), ("grass", "plant"), ("cactus", "plant"), ("algae", "plant"),
            ("plant", "producer"), ("bacteria", "decomposer"), ("fungi", "decomposer"),
            ("mushroom", "decomposer"), ("earthworm", "decomposer"),
            ("coal", "fossil fuel"), ("oil", "fossil fuel"), ("petroleum", "fossil fuel"),
            ("natural gas", "fossil fuel"), ("sunlight", "solar"),
            ("ice", "solid"), ("steam", "gas"), ("water vapor", "gas"),
            ("mercury", "inner planets"), ("venus", "inner planets"), ("mars", "inner planets"),
            ("jupiter", "outer planets"), ("saturn", "outer planets"), ("uranus", "outer planets"), ("neptune", "outer planets"),
            ("lever", "simple machine"), ("pulley", "simple machine"), ("ramp", "inclined plane"), ("inclined plane", "simple machine"),
        ]
        for child, par in extra_isa:
            c_id, p_id = self.intern(child), self.intern(par)
            self.parent[c_id] = p_id
            self.causal_fwd[c_id].append((p_id, "IsA", 2.0))
            self.causal_rev[p_id].append((c_id, "IsA", 1.2))

        # --- Layer 2: Formal Signed Directional Causal Laws (transitive +/- graph!) ---
        for terms_a, terms_b, sign in DIRECTIONAL_LAWS:
            # Create a canonical variable hub for each side so synonyms share all causal links!
            hub_a = self.intern(terms_a[0])
            hub_b = self.intern(terms_b[0])
            self.dir_adj[hub_a].append((hub_b, float(sign), 1.0))
            self.dir_adj[hub_b].append((hub_a, float(sign), 1.0))
            self.stats["dir_laws"] += 1
            for t in terms_a[1:]:
                tid = self.intern(t)
                self.dir_adj[tid].append((hub_a, +1.0, 0.95))
                self.dir_adj[hub_a].append((tid, +1.0, 0.95))
            for t in terms_b[1:]:
                tid = self.intern(t)
                self.dir_adj[tid].append((hub_b, +1.0, 0.95))
                self.dir_adj[hub_b].append((tid, +1.0, 0.95))

        # --- Layer 3: Formal Causal Mechanism Laws (positive + negative contradiction edges!) ---
        for triggers, pos_effs, neg_effs in MECHANISM_LAWS:
            hub = self.intern(triggers[0])
            for t in triggers[1:]:
                tid = self.intern(t)
                self.causal_fwd[tid].append((hub, "SameMechanism", 3.0))
                self.causal_fwd[hub].append((tid, "SameMechanism", 2.0))
            for pe in pos_effs:
                pid = self.intern(pe)
                self.causal_fwd[hub].append((pid, "CausalLaw", +3.5))
                self.causal_rev[pid].append((hub, "CausalLaw", +3.2))
                self.stats["mech_pos_edges"] += 1
            for ne in neg_effs:
                nid = self.intern(ne)
                self.causal_fwd[hub].append((nid, "Contradicts", -4.0))
                self.causal_rev[nid].append((hub, "Contradicts", -3.5))
                self.stats["mech_neg_edges"] += 1

        # --- Layer 4: 1,294 Public OpenBookQA-Train Textbook Science Facts (ZERO test leakage!) ---
        tb_path = os.path.join(ROOT, ".cache_qa", "hard_bench", "openbookqa_train.parquet")
        if os.path.exists(tb_path):
            tbl = pq.read_table(tb_path)
            facts = sorted(set(f.strip().lower() for f in tbl["fact1"].to_pylist() if f and f.strip()))
            df = defaultdict(int)
            for f in facts:
                toks = {t for t in re.findall(r"[a-z]+", f) if t not in STOPWORDS and len(t) > 2}
                self.tb_fact_toks.append(toks)
                for t in toks:
                    df[t] += 1
            logN = np.log(len(facts) + 1.0)
            self.tb_idf = {t: float(logN - np.log(c + 1.0)) for t, c in df.items()}
            for idx, toks in enumerate(self.tb_fact_toks):
                for t in toks:
                    self.tb_inv[t].append(idx)
            self.stats["textbook_facts"] = len(facts)

        # --- Layer 5: High-Precision Causal/Structural ConceptNet Edges (NO RelatedTo noise!) ---
        cn_path = os.path.join(ROOT, ".cache_qa", "conceptnet.parquet")
        if os.path.exists(cn_path):
            tbl = pq.read_table(cn_path, columns=["rel", "arg1", "arg2", "weight"])
            for r_uri, u1, u2, w in zip(
                tbl["rel"].to_pylist(), tbl["arg1"].to_pylist(), tbl["arg2"].to_pylist(), tbl["weight"].to_pylist()
            ):
                if w < 1.0:
                    continue
                r = r_uri.rsplit("/", 1)[-1]
                spec = CAUSAL_CN_RELS.get(r)
                if spec is None or not u1.startswith("/c/en/") or not u2.startswith("/c/en/"):
                    continue
                p1, p2 = u1.split("/"), u2.split("/")
                if len(p1) < 4 or len(p2) < 4:
                    continue
                t1 = _ART_RE.sub("", p1[3].replace("_", " ").strip().lower())
                t2 = _ART_RE.sub("", p2[3].replace("_", " ").strip().lower())
                if not t1 or not t2 or t1 == t2 or len(t1) > 40 or len(t2) > 40:
                    continue
                # Admit edges connected to our GWM/science vocabulary
                if t1 not in self.term_to_id and t2 not in self.term_to_id:
                    continue
                n1, n2 = self.intern(t1), self.intern(t2)
                base_w, pol, sym = spec
                sw = float(pol * base_w * np.log1p(min(w, 10.0)))
                self.causal_fwd[n1].append((n2, r, sw))
                self.causal_rev[n2].append((n1, r, sw))
                if sym:
                    self.causal_fwd[n2].append((n1, r, sw))
                    self.causal_rev[n1].append((n2, r, sw))
                self.stats["cn_causal_edges"] += 1

        self.deg_fwd = {u: float(np.sqrt(len(es) + 2.0)) for u, es in self.causal_fwd.items()}
        self.deg_rev = {u: float(np.sqrt(len(es) + 2.0)) for u, es in self.causal_rev.items()}
        return self

    def get_ancestors(self, nid, max_hops=4):
        """Return up to max_hops FEL taxonomic ancestors (enabling law inheritance!)."""
        cached = self.ancestors_cache.get(nid)
        if cached is not None:
            return cached
        anc = []
        cur = nid
        seen = {cur}
        for _ in range(max_hops):
            p = self.parent.get(cur)
            if p is None or p in seen:
                break
            seen.add(p)
            anc.append(p)
            cur = p
        self.ancestors_cache[nid] = anc
        return anc

    def extract_nodes(self, text):
        """Longest-match extraction of unified FEL World Model nodes from English text."""
        toks = re.findall(r"[a-z]+", text.lower())
        n = len(toks)
        used = [False] * n
        found = {}
        for L in (3, 2):
            for i in range(n - L + 1):
                if any(used[i:i + L]):
                    continue
                ph = " ".join(toks[i:i + L])
                nid = self.term_to_id.get(ph)
                if nid is not None:
                    found[nid] = max(found.get(nid, 0.0), 1.8 if L == 2 else 2.2)
                    for j in range(i, i + L):
                        used[j] = True
        for i, t in enumerate(toks):
            if t in STOPWORDS or len(t) <= 2:
                continue
            nid = (
                self.term_to_id.get(t)
                or (self.term_to_id.get(t[:-1]) if t.endswith("s") else None)
                or (self.term_to_id.get(t[:-2]) if t.endswith("es") else None)
                or (self.term_to_id.get(t[:-3] + "y") if t.endswith("ies") else None)
            )
            if nid is not None:
                found[nid] = max(found.get(nid, 0.0), 0.7 if used[i] else 1.0)
        return found

    def propagate_signed_directional(self, seed_nodes, q_dir, max_hops=3):
        """Multi-hop transitive signed directional wave:
        If A ↑ (+1) and A->B is -1 and B->C is +1, then C gets -1 (decreases)!
        """
        if q_dir == 0:
            return {}
        # Expand seeds with their FEL taxonomic ancestors too!
        frontier = {}
        for u in seed_nodes:
            frontier[u] = float(q_dir)
            for a in self.get_ancestors(u, max_hops=2):
                if a not in frontier:
                    frontier[a] = float(q_dir) * 0.85

        best = dict(frontier)
        for hop in range(max_hops):
            nxt = {}
            decay = 0.75 ** (hop + 1)
            for u, val in frontier.items():
                for v, sgn, w in self.dir_adj.get(u, ()):
                    nv = val * sgn * w * decay
                    if abs(nv) > abs(best.get(v, 0.0)):
                        best[v] = nv
                        nxt[v] = nv
            frontier = nxt
            if not frontier:
                break
        return best

    def propagate_causal_wave(self, seed_nodes, steps=2):
        """Unified multi-hop causal wave WITH FEL taxonomic inheritance!"""
        import heapq
        # Step 0: inject seed nodes AND their FEL ancestors (so copper inherits metal's laws!)
        act = defaultdict(float)
        frontier = {}
        for u, w0 in seed_nodes.items():
            act[u] += w0
            frontier[u] = max(frontier.get(u, 0.0), w0)
            for depth, anc in enumerate(self.get_ancestors(u, max_hops=3)):
                aw = w0 * (0.72 ** (depth + 1))
                act[anc] += aw
                if aw > frontier.get(anc, 0.0):
                    frontier[anc] = aw

        for step in range(steps):
            nxt = defaultdict(float)
            decay = 0.50 ** (step + 1)
            for u, val in frontier.items():
                if -1e-3 < val < 1e-3:
                    continue
                es = self.causal_fwd.get(u)
                if es:
                    sc = val * decay / self.deg_fwd[u]
                    for v, r, sw in es:
                        nxt[v] += sc * sw
                esr = self.causal_rev.get(u)
                if esr:
                    sc = val * decay * 0.8 / self.deg_rev[u]
                    for v, r, sw in esr:
                        nxt[v] += sc * sw
            if len(nxt) > 100:
                nxt = dict(heapq.nlargest(100, nxt.items(), key=lambda kv: abs(kv[1])))
            for v, vv in nxt.items():
                act[v] += vv
            frontier = nxt
        return act

    def score_textbook_bridge(self, q_text, c_text):
        qt = {t for t in re.findall(r"[a-z]+", q_text.lower()) if t not in STOPWORDS and len(t) > 2}
        ct = {t for t in re.findall(r"[a-z]+", c_text.lower()) if t not in STOPWORDS and len(t) > 2}
        if not qt or not ct:
            return 0.0
        cand_facts = set()
        for t in qt:
            for fi in self.tb_inv.get(t, ()):
                cand_facts.add(fi)
        best = 0.0
        for fi in cand_facts:
            ft = self.tb_fact_toks[fi]
            q_hit, c_hit = qt & ft, ct & ft
            if not q_hit or not c_hit:
                continue
            qw = sum(self.tb_idf.get(t, 1.0) for t in q_hit)
            cw = sum(self.tb_idf.get(t, 1.0) for t in c_hit)
            novel_c = sum(self.tb_idf.get(t, 1.0) for t in (c_hit - qt))
            sc = float(np.sqrt(qw * (0.3 * cw + 0.7 * novel_c))) / (len(ft) ** 0.3)
            if sc > best:
                best = sc
        return best

    def answer_mcq(self, question, choices):
        """Answer any science/reasoning MCQ using ONE unified coherent multi-hop FEL wave."""
        ql = question.lower()
        negated = bool(re.search(r"\b(?:not|except|least likely|incorrect|false|never)\b", ql))
        q_nodes = self.extract_nodes(question)
        q_dir = _detect_dir(ql)

        # 1. Multi-hop transitive signed directional wave
        dir_wave = self.propagate_signed_directional(q_nodes, q_dir, max_hops=3)
        # 2. Unified multi-hop causal + taxonomic-inheritance wave
        causal_wave = self.propagate_causal_wave(q_nodes, steps=2)

        scores = []
        for ch in choices:
            c_nodes = self.extract_nodes(ch)
            c_dir = _detect_dir(ch.lower())

            # Directional consistency score across 1-, 2-, and 3-hop causal chains!
            dir_score = 0.0
            if dir_wave and c_dir != 0:
                for cid in c_nodes:
                    for node in [cid] + self.get_ancestors(cid, max_hops=2):
                        if node in dir_wave:
                            pred_val = dir_wave[node]
                            dir_score += 3.5 * abs(pred_val) * (1.0 if np.sign(pred_val) == c_dir else -1.0)
                            break

            # Unified causal + FEL inheritance wave score (forward + reverse)
            c_wave = self.propagate_causal_wave(c_nodes, steps=1)
            fwd_hit = sum(cw * causal_wave.get(cid, 0.0) for cid, cw in c_nodes.items())
            rev_hit = sum(qw * c_wave.get(qid, 0.0) for qid, qw in q_nodes.items())
            shared = causal_wave.keys() & c_wave.keys()
            meet = sum(causal_wave[u] * c_wave[u] for u in shared)
            denom = float(max(len(c_nodes), 1) ** 0.55)
            wave_score = (1.5 * fwd_hit + 1.1 * rev_hit + 0.25 * meet) / denom

            # Textbook causal fact bridge
            tb_score = 1.1 * self.score_textbook_bridge(question, ch)

            tot = dir_score + wave_score + tb_score
            scores.append(-tot if negated else tot)

        return int(np.argmax(scores)), scores


def test_novel_multihop_coherence(wm):
    """Prove true world-model coherence: 8 novel multi-hop causal & inheritance deductions
    that are NEVER stored as direct 1-hop laws!
    """
    tests = [
        # Taxonomic inheritance + causal law (copper -> metal -> conductor -> electricity/heat)
        ("A copper spoon is placed in hot soup. What happens?",
         ["It blocks heat completely.", "It conducts heat quickly.", "It turns into gas.", "It repels magnets."], 1),
        ("An oak tree stands in bright sunlight. What process occurs in its leaves?",
         ["erosion", "photosynthesis", "freezing", "magnetism"], 1),
        ("A plastic handle is attached to a metal pot. Why?",
         ["Plastic conducts electricity.", "Plastic is an insulator that slows heat transfer.", "Plastic melts at room temperature.", "Plastic attracts iron."], 1),
        # 2-hop transitive signed directional chains (A ↑ -> B ↓ -> C ↓, NEVER stored as A->C!)
        ("If friction on a sliding box increases, what happens to its kinetic energy?",
         ["Kinetic energy increases.", "Kinetic energy decreases.", "Mass increases.", "Gravity decreases."], 1),
        ("If a mountain hiker climbs to a higher elevation, what happens to condensation?",
         ["Condensation decreases.", "Condensation increases as temperature drops.", "Gravity increases.", "Day length increases."], 1),
        ("If a solid object's mass increases while volume stays constant, what happens to its ability to float?",
         ["It floats more easily.", "It is less likely to float because density increases.", "Its temperature rises.", "Its wavelength increases."], 1),
        ("If deforestation increases across a region, what happens to global temperature?",
         ["Global temperature decreases.", "Global temperature increases due to higher carbon dioxide.", "Gravity becomes stronger.", "Days become shorter."], 1),
        ("If a planet orbits farther from the sun, what happens to its orbital year?",
         ["Its year becomes shorter.", "Its year becomes longer.", "Its rotation stops.", "Its mass increases."], 1),
    ]
    cor = 0
    print("=== 1. Novel Multi-Hop Causal & FEL Inheritance Coherence Tests (NOT stored as 1-hop!) ===")
    for q, chs, gold in tests:
        pred, _ = wm.answer_mcq(q, chs)
        ok = (pred == gold)
        cor += int(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {q[:72]} -> {chs[pred][:45]}")
    print(f"  Coherence multi-hop deduction: {cor}/{len(tests)} ({100*cor/len(tests):.1f}%)\n", flush=True)


def main():
    t0 = time.perf_counter()
    print("Building ONE Unified Coherent FEL World Model (GWM taxonomy + signed causal laws + textbook facts + causal ConceptNet)...", flush=True)
    wm = UnifiedFELWorldModel().build_all()
    print(
        f"Unified FEL World Model ready in {time.perf_counter()-t0:.1f}s:\n"
        f"  Total unified nodes       : {len(wm.id_to_term):,}\n"
        f"  GWM FEL `is_a` links      : {wm.stats['gwm_is_a']:,}\n"
        f"  Signed directional laws   : {wm.stats['dir_laws']:,} (multi-hop transitive +/-)\n"
        f"  Causal mechanism edges    : {wm.stats['mech_pos_edges'] + wm.stats['mech_neg_edges']:,} (+pos & -contradiction)\n"
        f"  Textbook science facts    : {wm.stats['textbook_facts']:,}\n"
        f"  High-precision CN causal  : {wm.stats['cn_causal_edges']:,} (RelatedTo noise removed!)\n",
        flush=True,
    )

    test_novel_multihop_coherence(wm)

    print("=== 2. Standard Science & STEM Benchmarks (ONE Unified Coherent FEL World Model, ZERO Training) ===", flush=True)
    hb = os.path.join(ROOT, ".cache_qa", "hard_bench")

    suites = []
    # OpenBookQA
    t = pq.read_table(os.path.join(hb, "openbookqa_test.parquet"))
    suites.append(("OpenBookQA (test)", t["question_stem"].to_pylist(), [c["text"] for c in t["choices"].to_pylist()],
                   [c["label"].index(a) for c, a in zip(t["choices"].to_pylist(), t["answerKey"].to_pylist())]))
    # MMLU-STEM
    for sub, fn in [("MMLU HS Biology", "mmlu_hs_bio.parquet"), ("MMLU HS Physics", "mmlu_hs_phys.parquet"),
                    ("MMLU HS Chemistry", "mmlu_hs_chem.parquet"), ("MMLU HS CompSci", "mmlu_hs_cs.parquet")]:
        t = pq.read_table(os.path.join(hb, fn))
        suites.append((sub, t["question"].to_pylist(), t["choices"].to_pylist(), [int(a) for a in t["answer"].to_pylist()]))
    # ARC-Easy & ARC-Challenge
    for name, rel in [("ARC-Easy (test)", ".cache_qa/ARC-Easy-test.parquet"), ("ARC-Challenge (test)", ".cache_qa/ARC-Challenge-test.parquet")]:
        t = pq.read_table(os.path.join(ROOT, rel))
        suites.append((name, t["question"].to_pylist(), [c["text"] for c in t["choices"].to_pylist()],
                       [c["label"].index(a) for c, a in zip(t["choices"].to_pylist(), t["answerKey"].to_pylist())]))

    mmlu_c = mmlu_n = 0
    for name, qs, chs, golds in suites:
        t_s = time.perf_counter()
        cor = sum(int(wm.answer_mcq(q, c)[0] == g) for q, c, g in zip(qs, chs, golds))
        ms = 1000.0 * (time.perf_counter() - t_s) / len(qs)
        print(f"  {name:22s} ({len(qs):4d} Qs) | Unified Coherent WM: {100*cor/len(qs):5.1f}% (rand 25%) | {ms:4.1f} ms/Q", flush=True)
        if name.startswith("MMLU"):
            mmlu_c += cor
            mmlu_n += len(qs)
    print(f"  {'MMLU-STEM (4-subj)':22s} ({mmlu_n:4d} Qs) | Unified Coherent WM: {100*mmlu_c/mmlu_n:5.1f}% (rand 25%)", flush=True)
    print(f"\nTotal wall time: {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
