"""Evaluate CFFM (ZERO training) on harder science & STEM LLM benchmarks:
  - OpenBookQA (500 test MCQs)
  - MMLU High-School Biology (310 Qs)
  - MMLU High-School Physics (151 Qs)
  - MMLU High-School Chemistry (203 Qs)
  - MMLU High-School Computer Science (100 Qs)
  - ARC-Easy (2,376 Qs) & ARC-Challenge (1,172 Qs)

Combines our 673k FEL-checked ConceptNet factual graph + 199 directional & causal FEL science laws
+ ~1,300 unique public textbook science facts strictly from openbookqa_train.parquet (ZERO test leakage!).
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

from fel_causal_laws import score_causal_science_fel
from gwm_fel_loader import load_gwm_fel
from test_gwm_rich_multihop import RichGWMFELField
from fel_factual_graph import FELFactualGraph
from english_to_fel import translate_question_to_fel, score_choice_fel, STOPWORDS


def load_openbook_train_facts():
    """Extract unique textbook science facts strictly from openbookqa_train.parquet (ZERO test leakage)."""
    tbl = pq.read_table(os.path.join(ROOT, ".cache_qa", "hard_bench", "openbookqa_train.parquet"))
    facts = sorted(set(f.strip().lower() for f in tbl["fact1"].to_pylist() if f and f.strip()))
    fact_toks = []
    df = defaultdict(int)
    for f in facts:
        toks = {t for t in re.findall(r"[a-z]+", f) if t not in STOPWORDS and len(t) > 2}
        fact_toks.append(toks)
        for t in toks:
            df[t] += 1
    logN = np.log(len(facts) + 1.0)
    idf = {t: float(logN - np.log(c + 1.0)) for t, c in df.items()}
    inv = defaultdict(list)
    for idx, toks in enumerate(fact_toks):
        for t in toks:
            inv[t].append(idx)
    return facts, fact_toks, idf, inv


def score_textbook_fact_bridge(q_text, c_text, fact_toks, idf, inv):
    """Score how strongly a single textbook science fact bridges q_text AND c_text."""
    qt = {t for t in re.findall(r"[a-z]+", q_text.lower()) if t not in STOPWORDS and len(t) > 2}
    ct = {t for t in re.findall(r"[a-z]+", c_text.lower()) if t not in STOPWORDS and len(t) > 2}
    if not qt or not ct:
        return 0.0
    cand_facts = set()
    for t in qt:
        for fi in inv.get(t, ()):
            cand_facts.add(fi)
    best = 0.0
    for fi in cand_facts:
        ft = fact_toks[fi]
        q_hit = qt & ft
        c_hit = ct & ft
        if not q_hit or not c_hit:
            continue
        qw = sum(idf.get(t, 1.0) for t in q_hit)
        cw = sum(idf.get(t, 1.0) for t in c_hit)
        novel_c = sum(idf.get(t, 1.0) for t in (c_hit - qt))
        sc = float(np.sqrt(qw * (0.3 * cw + 0.7 * novel_c))) / (len(ft) ** 0.3)
        if sc > best:
            best = sc
    return best


def eval_mcq_suite(name, qs, choice_lists, gold_indices, graph, fact_toks, idf, inv):
    total = len(qs)
    cor_graph = cor_full = 0
    fired_cnt = cor_fired = 0

    for q, choices, gold_idx in zip(qs, choice_lists, gold_indices):
        goal = translate_question_to_fel(q, graph)
        q_wave = graph.propagate_wave(goal.seeds, preferred_rels=goal.preferred_rels, steps=2, decay=0.45, direction=goal.direction)
        g_scores = [score_choice_fel(goal, txt, q_wave, graph) for txt in choices]
        pred_g = int(np.argmax(g_scores))
        cor_graph += int(pred_g == gold_idx)

        law_res = [score_causal_science_fel(q, txt) for txt in choices]
        law_scores = [r[0] for r in law_res]
        tb_scores = [score_textbook_fact_bridge(q, txt, fact_toks, idf, inv) for txt in choices]

        any_law = any(r[1] for r in law_res) and (max(law_scores) > min(law_scores))
        any_tb = (max(tb_scores) > 0.8) and (max(tb_scores) > min(tb_scores))

        if any_law:
            comb = [1.5 * ls + 0.45 * tb + 0.05 * gs for ls, tb, gs in zip(law_scores, tb_scores, g_scores)]
        elif any_tb:
            comb = [0.8 * tb + 0.15 * gs for tb, gs in zip(tb_scores, g_scores)]
        else:
            comb = g_scores

        pred_f = int(np.argmax(comb))
        cor_full += int(pred_f == gold_idx)
        if any_law or any_tb:
            fired_cnt += 1
            cor_fired += int(pred_f == gold_idx)

    print(
        f"  {name:24s} ({total:4d} Qs) | Graph: {100*cor_graph/total:5.1f}% -> "
        f"CFFM+FEL Laws+Facts: {100*cor_full/total:5.1f}% (rand 25%) | "
        f"Law/Fact-fired ({fired_cnt:4d} Qs, {100*fired_cnt/total:4.1f}%): {100*cor_fired/max(fired_cnt,1):5.1f}%",
        flush=True,
    )
    return cor_full, total


def main():
    t0 = time.perf_counter()
    facts, fact_toks, idf, inv = load_openbook_train_facts()
    print(f"Loaded {len(facts):,} unique public textbook science facts from OpenBookQA-train (ZERO test leakage!).")

    kinds, _ = load_gwm_fel()
    field = RichGWMFELField(kinds, side=16, seed=0)
    field.learn_local_plasticity(epochs=15)
    graph = FELFactualGraph(field, kinds)
    graph.load_conceptnet_parquet()
    print(f"Loaded 673k FEL factual graph + 199 FEL science laws + {len(facts):,} textbook facts in {time.perf_counter()-t0:.1f}s\n", flush=True)

    hb = os.path.join(ROOT, ".cache_qa", "hard_bench")

    # 1. OpenBookQA Test (500 Qs)
    t = pq.read_table(os.path.join(hb, "openbookqa_test.parquet"))
    qs = t["question_stem"].to_pylist()
    chs = [c["text"] for c in t["choices"].to_pylist()]
    golds = [c["label"].index(a) for c, a in zip(t["choices"].to_pylist(), t["answerKey"].to_pylist())]
    eval_mcq_suite("OpenBookQA (test)", qs, chs, golds, graph, fact_toks, idf, inv)

    # 2. MMLU High-School STEM (Bio, Physics, Chemistry, CS)
    tot_m_cor = tot_m_n = 0
    for sub, fname in [
        ("MMLU HS Biology", "mmlu_hs_bio.parquet"),
        ("MMLU HS Physics", "mmlu_hs_phys.parquet"),
        ("MMLU HS Chemistry", "mmlu_hs_chem.parquet"),
        ("MMLU HS CompSci", "mmlu_hs_cs.parquet"),
    ]:
        t = pq.read_table(os.path.join(hb, fname))
        qs = t["question"].to_pylist()
        chs = t["choices"].to_pylist()
        golds = [int(a) for a in t["answer"].to_pylist()]
        c, n = eval_mcq_suite(sub, qs, chs, golds, graph, fact_toks, idf, inv)
        tot_m_cor += c
        tot_m_n += n
    print(f"  {'MMLU-STEM (4-subj avg)':24s} ({tot_m_n:4d} Qs) | Overall: {100*tot_m_cor/tot_m_n:5.1f}% (rand 25%)\n", flush=True)

    # 3. ARC-Easy & ARC-Challenge with the expanded 1,500+ FEL Laws + Textbook Facts!
    for name, rel in [
        ("ARC-Easy (test)", ".cache_qa/ARC-Easy-test.parquet"),
        ("ARC-Challenge (test)", ".cache_qa/ARC-Challenge-test.parquet"),
    ]:
        t = pq.read_table(os.path.join(ROOT, rel))
        qs = t["question"].to_pylist()
        chs = [c["text"] for c in t["choices"].to_pylist()]
        golds = [c["label"].index(a) for c, a in zip(t["choices"].to_pylist(), t["answerKey"].to_pylist())]
        eval_mcq_suite(name, qs, chs, golds, graph, fact_toks, idf, inv)

    print(f"\nDone in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
