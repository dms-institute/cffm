"""Scale-up benchmark: 2,500 -> 5,000 -> 10,000 concepts in a fixed-size FELField.

Tests whether CFFM's FEL-constrained spatiotemporal oscillator field scales cleanly
to 10,000+ concepts (where dense N x N methods require 25-100 GB RAM) while using
< 100 MB RAM on CPU:
  1. Zero-shot FEL validity (unseen legal vs hard one-slot-wrong negatives) in a
     fixed 16x16 (256-unit) and 24x24 (576-unit) spatiotemporal field (up to 39x superposition!).
  2. Novel legal composition recall under heavy noise (sigma = 6.0):
     nearest-concept lookup vs unconstrained field vs FEL-constrained field.
  3. Sparse fixed-RAM hidden-fact ranking (single shared nonlinear field, ZERO N x N
     matrices and ZERO per-verb matrices!): MRR, top-10, FEL-legal rate, RAM, and ms/query.
"""
import os
import sys
import time
import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)

from large_concept_wm import load_large_wm
from fel_field import FELField
from test_shared_field import NonlinearSharedFELField


def auc_score(pos_scores, neg_scores):
    diff = pos_scores[:, None] - neg_scores[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def eval_scale(max_concepts, side=16, seed=0):
    t0 = time.perf_counter()
    kinds, verbs, facts_raw = load_large_wm(max_concepts)
    # Build single shared nonlinear FEL field (no dense N x N, no V x M x M!)
    field = NonlinearSharedFELField(kinds, verbs, side=side, seed=seed, beta=14.0)
    facts = [(field.ix[a], field.vi[v], field.ix[b]) for a, v, b, _ in facts_raw]
    n = field.n
    nV = len(field.V)
    rng = np.random.default_rng(seed + 42)

    # 1. Zero-shot FEL validity (1,000 legal vs 1,000 hard one-slot-wrong negatives)
    # Pick verbs with non-trivial slot constraints so hard negatives actually exist
    nontriv_vs = [vi for vi, v in enumerate(field.V) if verbs[v][3] != "object" or verbs[v][4] != "object"]
    if not nontriv_vs:
        nontriv_vs = list(range(nV))
    pos_triples, neg_triples = [], []
    while len(pos_triples) < 500:
        vi = int(rng.choice(nontriv_vs))
        s_ok = np.flatnonzero(field.s_ok[vi])
        o_ok = np.flatnonzero(field.o_ok[vi])
        if len(s_ok) and len(o_ok):
            a, b = int(rng.choice(s_ok)), int(rng.choice(o_ok))
            if a != b:
                pos_triples.append((vi, a, b))
    while len(neg_triples) < 500:
        vi = int(rng.choice(nontriv_vs))
        s_ok = np.flatnonzero(field.s_ok[vi])
        o_ok = np.flatnonzero(field.o_ok[vi])
        s_bad = np.flatnonzero(~field.s_ok[vi])
        o_bad = np.flatnonzero(~field.o_ok[vi])
        if len(s_ok) and len(o_bad) and (rng.random() < 0.5 or not len(s_bad)):
            a, b = int(rng.choice(s_ok)), int(rng.choice(o_bad))
        elif len(s_bad) and len(o_ok):
            a, b = int(rng.choice(s_bad)), int(rng.choice(o_ok))
        else:
            continue
        if a != b:
            neg_triples.append((vi, a, b))
    P = np.array(pos_triples)
    N = np.array(neg_triples)
    e_pos = field.evolve_validity(P[:, 1], P[:, 0], P[:, 2])
    e_neg = field.evolve_validity(N[:, 1], N[:, 0], N[:, 2])
    fel_auc = auc_score(e_pos, e_neg)
    fel_acc = 0.5 * ((e_pos > 0.3).mean() + (e_neg <= 0.3).mean())

    # 2. Novel legal composition recall under heavy noise (sigma = 6.0, 300 unseen pairs)
    # Pick verbs with non-trivial subject constraint
    subj_vs = [vi for vi, v in enumerate(field.V) if verbs[v][3] != "object"]
    if subj_vs:
        v_test = rng.choice(subj_vs, size=300)
        a_test = np.array([int(rng.choice(np.flatnonzero(field.s_ok[vi]))) for vi in v_test])
        sigma = 6.0
        noise = (rng.standard_normal((300, field.M)) + 1j * rng.standard_normal((300, field.M))) * (sigma / np.sqrt(2.0 * field.M))
        z_noisy = field.phi[a_test] + noise

        # Nearest-concept lookup
        p_look = field.decode(z_noisy)
        acc_look = float((p_look == a_test).mean())
        leg_look = float(np.mean([field.s_ok[v, p] for v, p in zip(v_test, p_look)]))

        # Hard zero-coupling FEL settling (30 steps)
        z = z_noisy.copy()
        res_mask = field.s_ok[v_test]  # (300, n) — derived purely from |<kappa, phi>| > theta
        PhiH = field.phi.conj().T
        for _ in range(25):
            sim = np.real(z @ PhiH)
            logits = np.where(res_mask, 32.0 * sim, -1e9)
            logits -= logits.max(axis=-1, keepdims=True)
            p = np.where(res_mask, np.exp(logits), 0.0)
            p /= np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)
            z = z + 0.35 * (-z + p @ field.phi)
        p_fel = field.decode(z)
        acc_fel = float((p_fel == a_test).mean())
        leg_fel = float(np.mean([field.s_ok[v, p] for v, p in zip(v_test, p_fel)]))
    else:
        acc_look = leg_look = acc_fel = leg_fel = float("nan")

    # 3. Held-out hidden-fact ranking (10% hidden, 300 test queries) in single shared nonlinear field
    perm = rng.permutation(len(facts))
    n_test = min(300, max(50, len(facts) // 10))
    test_f = [facts[i] for i in perm[:n_test]]
    train_f = [facts[i] for i in perm[n_test:]]
    field.store_facts(train_f)

    tq0 = time.perf_counter()
    aa = np.array([f[0] for f in test_f], dtype=np.int32)
    vv = np.array([f[1] for f in test_f], dtype=np.int32)
    bb = np.array([f[2] for f in test_f], dtype=np.int32)
    SC = field.predict_batch(aa, vv, direction=0)
    ms_per_q = 1000.0 * (time.perf_counter() - tq0) / len(test_f)

    rr, top10, ill10 = [], [], []
    for i in range(len(test_f)):
        sc = SC[i]
        sc[aa[i]] = -1e9
        rank = 1 + int((sc > sc[bb[i]]).sum())
        rr.append(1.0 / rank)
        top10.append(1.0 if rank <= 10 else 0.0)
        t10 = np.argsort(-sc)[:10]
        ill10.append(float(np.mean([not field.o_ok[vv[i], j] for j in t10])))

    ram_mb = field.memory_mb()
    dense_gb = (nV * n * n * 16) / (1024 ** 3)  # what dense BigLoop would need!
    dt = time.perf_counter() - t0
    print(
        f"N={n:5d} concepts ({len(facts):5d} facts, {nV:2d} verbs, M={field.M:3d} units = {n/field.M:4.1f}x superpos)\n"
        f"  RAM: {ram_mb:6.2f} MB (vs dense BigLoop: {dense_gb:5.1f} GB!)\n"
        f"  Zero-shot FEL validity : AUC {fel_auc:.4f} | acc {100*fel_acc:5.1f}% (legal E={e_pos.mean():.3f} vs illegal E={e_neg.mean():.3f})\n"
        f"  Noisy novel recall σ=6 : lookup {100*acc_look:5.1f}% ({100*leg_look:5.1f}% legal) -> FEL-field {100*acc_fel:5.1f}% ({100*leg_fel:5.1f}% legal)\n"
        f"  Hidden-fact propagation: MRR {np.mean(rr):.4f} | top-10 {100*np.mean(top10):5.1f}% | FEL-illegal {100*np.mean(ill10):.2f}% | {ms_per_q:.2f} ms/query ({dt:.1f}s)\n"
    )


def main():
    print("=== Scaling FELField + Single Shared Nonlinear Field from 2,500 to 10,000 Concepts ===\n")
    for mc in (2500, 5000, 10000):
        eval_scale(mc, side=16, seed=0)
    print("--- Same 10,000 concepts on 24x24 (576 units) ---")
    eval_scale(10000, side=24, seed=0)


if __name__ == "__main__":
    main()
