"""Empirical test suite for the FEL-constrained spatiotemporal field (src/fel_field.py).

Tests 4 concrete claims on the 780-concept, 1,359-fact DMST world model:
1. Zero-shot FEL validity by pure continuous field resonance (no fel.py in dynamics).
2. Novel legal composition recall under heavy noise (the exact failure mode of s1/s2),
   comparing nearest-concept lookup vs unconstrained field vs FEL-constrained field.
3. Fixed-field capacity & memory scaling (M = 128, 256, 512 spatial units for 780 concepts).
4. Continuous M x M Hebbian analogical propagation on hidden DMST facts:
   unconstrained semantic field vs FEL-constrained spatiotemporal field.
"""
import os
import sys
import time
import numpy as np

os.environ["FC_FACTS"] = "big"
SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)

import talk_facts as T
from fel_field import FELField


def ground_truth_legal(field):
    """Exact FEL slot-type validity matrix (V, n, n), used ONLY as test oracle."""
    ok = np.zeros((len(field.V), field.n, field.n), dtype=bool)
    for vi, v in enumerate(field.V):
        s_req, o_req = T.VERBS[v][3], T.VERBS[v][4]
        s_ok = np.array([s_req in field.ancestors[k] for k in field.K])
        o_ok = np.array([o_req in field.ancestors[k] for k in field.K])
        ok[vi] = np.outer(s_ok, o_ok)
        np.fill_diagonal(ok[vi], False)
    return ok


def auc_score(pos_scores, neg_scores):
    """Exact Mann-Whitney AUC."""
    # Sampled or exact vectorized comparison
    diff = pos_scores[:, None] - neg_scores[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def test_1_fel_validity(field, ok, rng, n_samples=1000):
    """Test 1: Zero-shot FEL validity by pure field resonance."""
    pos_triples = np.argwhere(ok)
    # Hard negatives: exactly one slot valid, one slot invalid
    hard_neg = []
    for vi in range(len(field.V)):
        s_ok = ok[vi].any(axis=1)
        o_ok = ok[vi].any(axis=0)
        s_bad = ~s_ok
        o_bad = ~o_ok
        # legal subj, illegal obj
        if s_ok.any() and o_bad.any():
            si = rng.choice(np.flatnonzero(s_ok), size=20)
            oi = rng.choice(np.flatnonzero(o_bad), size=20)
            for a, b in zip(si, oi):
                if a != b:
                    hard_neg.append((vi, a, b))
        # illegal subj, legal obj
        if s_bad.any() and o_ok.any():
            si = rng.choice(np.flatnonzero(s_bad), size=20)
            oi = rng.choice(np.flatnonzero(o_ok), size=20)
            for a, b in zip(si, oi):
                if a != b:
                    hard_neg.append((vi, a, b))
    hard_neg = np.array(hard_neg)

    p_idx = rng.choice(len(pos_triples), size=min(n_samples, len(pos_triples)), replace=False)
    n_idx = rng.choice(len(hard_neg), size=min(n_samples, len(hard_neg)), replace=False)
    P = pos_triples[p_idx]
    N = hard_neg[n_idx]

    e_pos = field.evolve_validity(P[:, 1], P[:, 0], P[:, 2])
    e_neg = field.evolve_validity(N[:, 1], N[:, 0], N[:, 2])
    auc = auc_score(e_pos, e_neg)
    acc = 0.5 * ((e_pos > 0.3).mean() + (e_neg <= 0.3).mean())
    return auc, acc, float(e_pos.mean()), float(e_neg.mean())


def test_2_novel_noise_recall(field, ok, seen_facts, rng, n_test=400):
    """Test 2: Recovering NEVER-SEEN legal pairings under heavy noise."""
    # Exclude all known facts so 100% of test triples are brand-new legal compositions
    seen_set = set(seen_facts)
    # Pick verbs with non-trivial slot constraints (not 'object' for both)
    constrained_vs = [vi for vi, v in enumerate(field.V) if T.VERBS[v][3] != "object"]
    novel = []
    while len(novel) < n_test:
        vi = int(rng.choice(constrained_vs))
        valid_s = np.flatnonzero(ok[vi].any(axis=1))
        valid_o = np.flatnonzero(ok[vi].any(axis=0))
        a = int(rng.choice(valid_s))
        b = int(rng.choice(valid_o))
        if a != b and (a, vi, b) not in seen_set:
            novel.append((a, vi, b))
    novel = np.array(novel)
    a_true, v_true = novel[:, 0], novel[:, 1]

    results = {}
    for sigma in (1.0, 2.0, 4.0, 6.0, 8.0, 10.0):
        # Complex isotropic Gaussian noise with total std = sigma
        noise = (
            rng.standard_normal((n_test, field.M)) + 1j * rng.standard_normal((n_test, field.M))
        ) * (sigma / np.sqrt(2.0 * field.M))
        z_noisy = field.phi[a_true] + noise

        # 1. Plain nearest-concept lookup
        pred_look = field.decode(z_noisy)
        acc_look = float((pred_look == a_true).mean())
        leg_look = float(np.mean([ok[v, p].any() for v, p in zip(v_true, pred_look)]))

        # 2. Unconstrained field settling (no FEL resonance gate)
        z_un = field.settle_slot(z_noisy, v_true, slot=0, use_fel=False)
        pred_un = field.decode(z_un)
        acc_un = float((pred_un == a_true).mean())
        leg_un = float(np.mean([ok[v, p].any() for v, p in zip(v_true, pred_un)]))

        # 3. FEL-constrained spatiotemporal field settling
        z_fel = field.settle_slot(z_noisy, v_true, slot=0, use_fel=True)
        pred_fel = field.decode(z_fel)
        acc_fel = float((pred_fel == a_true).mean())
        leg_fel = float(np.mean([ok[v, p].any() for v, p in zip(v_true, pred_fel)]))

        results[sigma] = (acc_look, leg_look, acc_un, leg_un, acc_fel, leg_fel)
    return results


def test_4_hidden_fact_propagation(field, ok, facts, n_folds=10, seed=0):
    """Test 4: 10-fold hidden-fact prediction via fixed-size M x M Hebbian field."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(facts))
    folds = np.array_split(perm, n_folds)

    stats = {
        "unconstrained": {"rr": [], "top10": [], "legal10": []},
        "fel_field": {"rr": [], "top10": [], "legal10": []},
    }

    for fold in folds:
        hide_set = set(fold.tolist())
        train = [facts[i] for i in range(len(facts)) if i not in hide_set]
        test = [facts[i] for i in fold]
        field.store_facts(train)

        for a, v, b in test:
            for direction, src, tgt in ((0, a, b), (1, b, a)):
                for name, use_fel in (("unconstrained", False), ("fel_field", True)):
                    sc = field.predict_from_field(src, v, direction=direction, use_fel=use_fel)
                    sc[src] = -1e9  # exclude self
                    # Rank of true target
                    rank = 1 + int((sc > sc[tgt]).sum())
                    stats[name]["rr"].append(1.0 / rank)
                    stats[name]["top10"].append(1.0 if rank <= 10 else 0.0)
                    top10_ids = np.argsort(-sc)[:10]
                    if direction == 0:
                        leg = np.mean([ok[v, src, j] for j in top10_ids])
                    else:
                        leg = np.mean([ok[v, j, src] for j in top10_ids])
                    stats[name]["legal10"].append(float(leg))

    out = {}
    for name in stats:
        out[name] = (
            float(np.mean(stats[name]["rr"])),
            float(np.mean(stats[name]["top10"])),
            float(np.mean(stats[name]["legal10"])),
        )
    return out


def main():
    t0 = time.time()
    facts = sorted({
        (T.KINDS and list(T.KINDS).index(a), list(T.VERBS).index(v), list(T.KINDS).index(b))
        for a, v, b, _ in T.FACTS
        if v != "isa" and a != b
    })
    print(f"DMST World Model: {len(T.KINDS)} concepts, {len(T.VERBS)} verbs, {len(facts)} facts\n")

    print("=== Test 1 & 3: Zero-shot FEL Validity & Fixed-Field Capacity Scaling ===")
    for side in (12, 16, 24):  # M = 144, 256, 512 units (< 780 concepts!)
        field = FELField(T.KINDS, T.VERBS, side=side, seed=0)
        ok = ground_truth_legal(field)
        rng = np.random.default_rng(42)
        auc, acc, e_pos, e_neg = test_1_fel_validity(field, ok, rng)
        mem_mb = field.memory_bytes() / (1024 * 1024)
        print(
            f"  grid {side:2d}x{side:2d} (M={field.M:3d} units < 780 concepts) | "
            f"RAM {mem_mb:5.2f} MB | FEL AUC {auc:.4f} | acc {acc:.4f} | "
            f"energy legal={e_pos:.3f} vs illegal={e_neg:.3f}"
        )

    print("\n=== Test 2: Novel Legal Composition Recall Under Noise (16x16 = 256 units) ===")
    field = FELField(T.KINDS, T.VERBS, side=16, seed=0)
    ok = ground_truth_legal(field)
    rng = np.random.default_rng(7)
    res2 = test_2_novel_noise_recall(field, ok, facts, rng, n_test=500)
    print(f"  {'noise':>6s} | {'lookup acc (legal)':>20s} | {'no-FEL acc (legal)':>20s} | {'FEL-field acc (legal)':>22s}")
    for sigma, (al, ll, au, lu, af, lf) in res2.items():
        print(f"  {sigma:6.1f} | {al:7.3f} ({ll:6.3f})     | {au:7.3f} ({lu:6.3f})     | {af:7.3f} ({lf:6.3f})")

    print("\n=== Test 4: 10-Fold Hidden-Fact Propagation in Fixed M x M Field (24x24 = 576 units) ===")
    field24 = FELField(T.KINDS, T.VERBS, side=24, seed=0)
    ok24 = ground_truth_legal(field24)
    res4 = test_4_hidden_fact_propagation(field24, ok24, facts, n_folds=10, seed=0)
    for name, (mrr, top10, leg10) in res4.items():
        print(f"  {name:16s} | MRR {mrr:.4f} | top-10 {top10:.4f} | top-10 FEL-legal {leg10:.4f}")

    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
