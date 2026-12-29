"""Benchmark the upgraded CFFM (Large FEL-Typed Factual/Causal Graph + English-to-FEL Translator)
on 4 hard open-domain LLM benchmarks:
  1. ARC-Easy (2,376 science MCQs)
  2. ARC-Challenge (1,172 hard science MCQs)
  3. CommonsenseQA (1,221 commonsense MCQs)
  4. GSM8K (1,319 grade-school math word problems)
"""
import json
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
from test_gwm_rich_multihop import RichGWMFELField
from fel_factual_graph import FELFactualGraph
from english_to_fel import translate_question_to_fel, score_choice_fel, solve_math_fel


def eval_mcqs(graph):
    suites = [
        ("ARC-Easy", ".cache_qa/ARC-Easy-test.parquet", 25.0, False),
        ("ARC-Challenge", ".cache_qa/ARC-Challenge-test.parquet", 25.0, False),
        ("CommonsenseQA", ".cache_qa/data-validation.parquet", 20.0, True),
    ]
    out = {}
    for name, rel_path, chance, has_qc in suites:
        t_s = time.perf_counter()
        tbl = pq.read_table(os.path.join(ROOT, rel_path))
        qs = tbl["question"].to_pylist()
        chs = tbl["choices"].to_pylist()
        ans = tbl["answerKey"].to_pylist()
        qcs = tbl["question_concept"].to_pylist() if has_qc else [None] * len(qs)

        total = len(qs)
        correct = 0
        confident = 0
        correct_conf = 0
        neg_total = neg_correct = 0

        for q, ch, gold, qc in zip(qs, chs, ans, qcs):
            goal = translate_question_to_fel(q, graph, question_concept=qc)
            q_wave = graph.propagate_wave(
                goal.seeds,
                preferred_rels=goal.preferred_rels,
                steps=2,
                decay=0.45,
                direction=goal.direction,
            )
            labels = ch["label"]
            texts = ch["text"]
            scores = [score_choice_fel(goal, txt, q_wave, graph) for txt in texts]
            order = np.argsort(scores)[::-1]
            pred = labels[int(order[0])]
            margin = float(scores[order[0]] - scores[order[1]]) if len(scores) > 1 else 0.0

            is_right = (pred == gold)
            correct += int(is_right)
            if goal.negated:
                neg_total += 1
                neg_correct += int(is_right)
            if margin > 0.35:
                confident += 1
                correct_conf += int(is_right)

        dt = time.perf_counter() - t_s
        d = dict(
            total=total,
            correct=correct,
            acc=100.0 * correct / total,
            chance=chance,
            confident=confident,
            acc_conf=100.0 * correct_conf / max(confident, 1),
            neg_total=neg_total,
            neg_acc=100.0 * neg_correct / max(neg_total, 1),
            ms_per_q=1000.0 * dt / total,
        )
        out[name] = d
        print(
            f"  {name:15s}: {d['correct']:4d}/{d['total']} ({d['acc']:5.1f}% vs {d['chance']:.0f}% random) | "
            f"high-margin ({d['confident']:4d} Qs): {d['acc_conf']:5.1f}% | "
            f"negated ({d['neg_total']:3d} Qs): {d['neg_acc']:5.1f}% | {d['ms_per_q']:.2f} ms/Q",
            flush=True,
        )
    return out


def eval_gsm8k():
    path = os.path.join(ROOT, "results", "field_goal", "data", "gsm.test")
    total = attempted = correct = 0
    solved_examples = []
    wrong_examples = []
    t_s = time.perf_counter()
    with open(path) as f:
        for idx, line in enumerate(f):
            row = json.loads(line)
            q = row["question"]
            gold_m = re.search(r"####\s*(-?[\d,]+)", row["answer"])
            if not gold_m:
                continue
            gold = int(gold_m.group(1).replace(",", ""))
            total += 1
            pred = solve_math_fel(q)
            if pred is not None:
                attempted += 1
                if pred == gold:
                    correct += 1
                    if len(solved_examples) < 5:
                        solved_examples.append((idx, pred, q[:95]))
                else:
                    if len(wrong_examples) < 5:
                        wrong_examples.append((idx, pred, gold, q[:95]))
    dt = time.perf_counter() - t_s
    return dict(
        total=total,
        attempted=attempted,
        correct=correct,
        precision=100.0 * correct / max(attempted, 1),
        recall=100.0 * correct / max(total, 1),
        ms_per_q=1000.0 * dt / max(total, 1),
        solved_examples=solved_examples,
        wrong_examples=wrong_examples,
    )


def main():
    t0 = time.perf_counter()
    print("1. Initializing 12-type 256-unit GWM FEL oscillator field (69,279 formal FEL kinds)...")
    kinds, _ = load_gwm_fel()
    field = RichGWMFELField(kinds, side=16, seed=0)
    field.learn_local_plasticity(epochs=20)
    print(f"   Field ready in {time.perf_counter() - t0:.1f}s ({field.memory_mb():.1f} MB RAM)")

    t1 = time.perf_counter()
    print("2. Building FEL-typed factual/causal graph from 3.42M ConceptNet triples...")
    graph = FELFactualGraph(field, kinds)
    n_edges = graph.load_conceptnet_parquet()
    print(
        f"   Graph ready in {time.perf_counter() - t1:.1f}s: "
        f"{len(graph.id_to_term):,} FEL-grounded nodes | {n_edges:,} FEL-legal factual/causal edges "
        f"(rejected {graph.n_rejected_type:,} FEL type violations)\n"
    )

    print("=== Hard Open-Domain Science & Commonsense Benchmarks (Zero-Shot, FEL Factual Wave) ===", flush=True)
    eval_mcqs(graph)

    print("\n=== GSM8K Grade-School Math Word Problems (1,319 Test Problems, Strict English->FEL) ===")
    gsm = eval_gsm8k()
    print(
        f"  GSM8K          : {gsm['correct']:4d}/{gsm['total']} solved ({gsm['recall']:5.2f}%) | "
        f"attempted {gsm['attempted']} | precision {gsm['precision']:5.1f}% | {gsm['ms_per_q']:.2f} ms/Q"
    )
    if gsm["solved_examples"]:
        print("  Sample solved:")
        for idx, pred, snip in gsm["solved_examples"][:3]:
            print(f"    #{idx}: {pred} | {snip}...")
    if gsm["wrong_examples"]:
        print("  Sample wrong:")
        for idx, pred, gold, snip in gsm["wrong_examples"][:3]:
            print(f"    #{idx}: pred={pred} gold={gold} | {snip}...")

    print(f"\nTotal wall time: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
