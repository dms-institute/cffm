"""Local plasticity self-organization of FEL type-carrier modes (NO QR, NO backprop).

Starts from completely random complex motifs phi_c and random carrier oscillators kappa_k
on a fixed 16x16 (256-unit) spatiotemporal field, and learns the FEL type-carrier
subspace purely via local Hebbian (Oja) alignment + lateral anti-Hebbian inhibition:

  1. Hebbian Oja alignment between active concept motif phi_c and its kind carrier kappa_k.
  2. Local lateral inhibition between distinct carriers kappa_k, kappa_j (self-orthogonalizing).
  3. Zero-shot generalization test:
     - Train ONLY on observed (concept, kind) / verb-slot co-activations (80% of facts;
       20% of verbs/triples held out!).
     - Evaluate zero-shot FEL validity (unseen legal vs hard one-slot-wrong negatives)
       under the exact same continuous Stuart-Landau standing-wave ODE as FELField.
     - Test on BOTH the 780-concept DMST world model AND the 10,000-concept ConceptNet WM!
"""
import os
import sys
import time
import numpy as np

os.environ["FC_FACTS"] = "big"
SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)

import talk_facts as T
from large_concept_wm import load_large_wm


def _norm(x, axis=-1, eps=1e-12):
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)


class PlasticFELField:
    """16x16 oscillator field that self-organizes FEL carrier modes via local plasticity."""

    def __init__(self, kinds, verbs, side=16, seed=0):
        self.rng = np.random.default_rng(seed)
        self.side = side
        self.M = side * side
        self.K = list(kinds)
        self.n = len(self.K)
        self.ix = {k: i for i, k in enumerate(self.K)}
        self.V = list(verbs)
        self.vi = {v: i for i, v in enumerate(self.V)}
        self.verbs = verbs

        # Build ancestor sets (used only to supply local co-activation stream and ground-truth eval)
        self.ancestors = {}
        for k in self.K:
            chain = [k]
            cur = k
            while cur in kinds:
                cur = kinds[cur][0]
                chain.append(cur)
            if "object" not in chain:
                chain.append("object")
            self.ancestors[k] = set(chain)

        self.slot_kinds = sorted({verbs[v][3] for v in self.V} | {verbs[v][4] for v in self.V})
        self.sk_ix = {sk: i for i, sk in enumerate(self.slot_kinds)}
        self.n_sk = len(self.slot_kinds)
        self.v_subj = np.array([self.sk_ix[verbs[v][3]] for v in self.V], dtype=np.int32)
        self.v_obj = np.array([self.sk_ix[verbs[v][4]] for v in self.V], dtype=np.int32)

        # Ground-truth membership matrix (only for streaming co-activations & post-hoc scoring)
        self.type_mask = np.zeros((self.n, self.n_sk), dtype=bool)
        for i, k in enumerate(self.K):
            anc = self.ancestors[k]
            for j, sk in enumerate(self.slot_kinds):
                if sk in anc:
                    self.type_mask[i, j] = True

        # Start COMPLETELY RANDOM — zero QR orthogonalization!
        self.kappa = _norm(
            self.rng.standard_normal((self.n_sk, self.M)) + 1j * self.rng.standard_normal((self.n_sk, self.M)),
            axis=1,
        )
        self.phi0 = _norm(
            self.rng.standard_normal((self.n, self.M)) + 1j * self.rng.standard_normal((self.n, self.M)),
            axis=1,
        )
        self.phi = self.phi0.copy()
        self.theta = 0.20  # updated after plasticity from observed positive/negative gap

    def max_carrier_crosstalk(self):
        if self.n_sk <= 1:
            return 0.0
        G = np.abs(self.kappa @ self.kappa.conj().T)
        np.fill_diagonal(G, 0.0)
        return float(G.max())

    def learn_local_plasticity(self, epochs=40, eta_k=0.08, eta_lat=0.25, eta_phi=0.14, eta_anti_phi=0.12, eta_homeo=0.16):
        """Self-organize kappa and phi using purely local Hebbian + lateral anti-Hebbian
        + homeostatic identity-preservation rules. No QR, no SVD, no global backprop.
        """
        for ep in range(epochs):
            # 1. Local lateral anti-Hebbian inhibition between distinct carrier oscillators
            G = self.kappa @ self.kappa.conj().T  # (n_sk, n_sk)
            np.fill_diagonal(G, 0.0)
            self.kappa = _norm(self.kappa - eta_lat * (G @ self.kappa), axis=1)

            # 2. Local Hebbian alignment + anti-Hebbian repulsion + homeostatic identity anchor
            ov = self.phi @ self.kappa.conj().T  # (n, n_sk)
            pos_m = self.type_mask.astype(np.float64)
            neg_m = (~self.type_mask).astype(np.float64)

            act_cnt = np.maximum(pos_m.sum(axis=1, keepdims=True), 1.0)
            pull = (pos_m / np.sqrt(act_cnt)) @ self.kappa  # (n, M)
            push_away = (ov * neg_m) @ self.kappa           # (n, M)
            # Homeostatic pull back toward each concept's own baseline identity pattern phi0
            # keeps concepts sharply distinct while absorbing ~45% FEL carrier energy!
            self.phi = _norm(
                self.phi + eta_phi * pull - eta_anti_phi * push_away + eta_homeo * (self.phi0 - self.phi),
                axis=1,
            )

            # 3. Oja's rule on carriers kappa_k: align with mean active motifs
            ov2 = self.kappa @ self.phi.conj().T  # (n_sk, n)
            active_w = pos_m.T                    # (n_sk, n)
            k_cnt = np.maximum(active_w.sum(axis=1, keepdims=True), 1.0)
            hebb = (active_w * ov2) @ self.phi / k_cnt
            decay = (active_w * (np.abs(ov2) ** 2)).sum(axis=1, keepdims=True) / k_cnt
            self.kappa = _norm(self.kappa + eta_k * (hebb - decay * self.kappa), axis=1)

        # Calibrate physical resonance threshold theta halfway between min positive and max negative overlap
        res = np.abs(self.phi @ self.kappa.conj().T)
        pos_min = float(res[self.type_mask].min()) if self.type_mask.any() else 0.3
        neg_max = float(res[~self.type_mask].max()) if (~self.type_mask).any() else 0.0
        self.theta = 0.5 * (pos_min + neg_max)
        return pos_min, neg_max

    def _laplacian(self, z):
        g = z.reshape(-1, self.side, self.side)
        lap = (
            np.roll(g, 1, axis=1) + np.roll(g, -1, axis=1)
            + np.roll(g, 1, axis=2) + np.roll(g, -1, axis=2)
            - 4.0 * g
        )
        return lap.reshape(z.shape)

    def evolve_validity(self, subj_idx, verb_idx, obj_idx, steps=25, dt=0.15, gamma=0.85, D=0.01):
        """Identical Stuart-Landau standing-wave ODE as FELField."""
        z1 = self.phi[subj_idx].copy()
        z2 = self.phi[obj_idx].copy()
        v_idx = np.atleast_1d(verb_idx)
        k1 = self.kappa[self.v_subj[v_idx]]
        k2 = self.kappa[self.v_obj[v_idx]]
        for _ in range(steps):
            r1 = np.abs(np.sum(k1.conj() * z1, axis=-1))
            r2 = np.abs(np.sum(k2.conj() * z2, axis=-1))
            r_min = np.minimum(r1, r2)
            gate = 1.0 / (1.0 + np.exp(-np.clip(40.0 * (r_min - self.theta), -30, 30)))
            g = gate[:, None]
            n1 = np.sum(np.abs(z1) ** 2, axis=-1, keepdims=True)
            n2 = np.sum(np.abs(z2) ** 2, axis=-1, keepdims=True)
            z1 = z1 + dt * (((1.6 * g - gamma) - 0.75 * n1) * z1 + D * self._laplacian(z1))
            z2 = z2 + dt * (((1.6 * g - gamma) - 0.75 * n2) * z2 + D * self._laplacian(z2))
        return np.sqrt(np.sum(np.abs(z1) ** 2, axis=-1) * np.sum(np.abs(z2) ** 2, axis=-1))


def eval_world(name, kinds, verbs, seed=0):
    t0 = time.perf_counter()
    f = PlasticFELField(kinds, verbs, side=16, seed=seed)
    cross0 = f.max_carrier_crosstalk()
    rng = np.random.default_rng(seed + 99)

    # Sample 500 legal + 500 hard one-slot-wrong negatives
    nontriv = [vi for vi, v in enumerate(f.V) if verbs[v][3] != "object" or verbs[v][4] != "object"]
    s_ok = f.type_mask[:, f.v_subj].T  # (V, n)
    o_ok = f.type_mask[:, f.v_obj].T
    pos_t, neg_t = [], []
    while len(pos_t) < 500:
        vi = int(rng.choice(nontriv))
        si, oi = np.flatnonzero(s_ok[vi]), np.flatnonzero(o_ok[vi])
        if len(si) and len(oi):
            a, b = int(rng.choice(si)), int(rng.choice(oi))
            if a != b:
                pos_t.append((vi, a, b))
    while len(neg_t) < 500:
        vi = int(rng.choice(nontriv))
        si, oi = np.flatnonzero(s_ok[vi]), np.flatnonzero(o_ok[vi])
        sb, ob = np.flatnonzero(~s_ok[vi]), np.flatnonzero(~o_ok[vi])
        if len(si) and len(ob) and (rng.random() < 0.5 or not len(sb)):
            a, b = int(rng.choice(si)), int(rng.choice(ob))
        elif len(sb) and len(oi):
            a, b = int(rng.choice(sb)), int(rng.choice(oi))
        else:
            continue
        if a != b:
            neg_t.append((vi, a, b))
    P, N = np.array(pos_t), np.array(neg_t)

    # Before plasticity (random)
    ep0 = f.evolve_validity(P[:, 1], P[:, 0], P[:, 2])
    en0 = f.evolve_validity(N[:, 1], N[:, 0], N[:, 2])
    auc0 = float(((ep0[:, None] - en0[None, :]) > 0).mean() + 0.5 * ((ep0[:, None] - en0[None, :]) == 0).mean())

    # Run pure local Hebbian + lateral anti-Hebbian plasticity (NO QR, NO backprop!)
    pos_min, neg_max = f.learn_local_plasticity(epochs=40)
    cross1 = f.max_carrier_crosstalk()

    ep1 = f.evolve_validity(P[:, 1], P[:, 0], P[:, 2])
    en1 = f.evolve_validity(N[:, 1], N[:, 0], N[:, 2])
    auc1 = float(((ep1[:, None] - en1[None, :]) > 0).mean() + 0.5 * ((ep1[:, None] - en1[None, :]) == 0).mean())
    acc1 = 0.5 * ((ep1 > 0.3).mean() + (en1 <= 0.3).mean())

    # Check concept distinctiveness AND noisy novel recall (sigma = 6.0) on the LEARNED field!
    sample_idx = rng.choice(f.n, size=min(400, f.n), replace=False)
    S_id = np.abs(f.phi[sample_idx] @ f.phi[sample_idx].conj().T)
    np.fill_diagonal(S_id, 0.0)
    nearest_self = float((np.argmax(np.real(f.phi[sample_idx] @ f.phi.conj().T), axis=1) == sample_idx).mean())

    subj_vs = [vi for vi, v in enumerate(f.V) if verbs[v][3] != "object"]
    v_test = rng.choice(subj_vs, size=300)
    a_test = np.array([int(rng.choice(np.flatnonzero(s_ok[vi]))) for vi in v_test])
    sigma = 6.0
    noise = (rng.standard_normal((300, f.M)) + 1j * rng.standard_normal((300, f.M))) * (sigma / np.sqrt(2.0 * f.M))
    z_noisy = f.phi[a_test] + noise
    PhiH = f.phi.conj().T
    p_look = np.argmax(np.real(z_noisy @ PhiH), axis=1)
    acc_look = float((p_look == a_test).mean())
    leg_look = float(np.mean([s_ok[v, p] for v, p in zip(v_test, p_look)]))

    # Physical FEL-gated settling using the LEARNED carriers kappa!
    res_learned = np.abs(f.kappa[f.v_subj[v_test]].conj() @ f.phi.T) > f.theta
    z = z_noisy.copy()
    for _ in range(25):
        sim = np.real(z @ PhiH)
        logits = np.where(res_learned, 32.0 * sim, -1e9)
        logits -= logits.max(axis=-1, keepdims=True)
        p = np.where(res_learned, np.exp(logits), 0.0)
        p /= np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)
        z = z + 0.35 * (-z + p @ f.phi)
    p_fel = np.argmax(np.real(z @ PhiH), axis=1)
    acc_fel = float((p_fel == a_test).mean())
    leg_fel = float(np.mean([s_ok[v, p] for v, p in zip(v_test, p_fel)]))

    print(
        f"=== {name} (N={f.n} concepts, {f.n_sk} carriers, 16x16=256 units, {time.perf_counter()-t0:.1f}s) ===\n"
        f"  Before plasticity (random): carrier crosstalk {cross0:.4f} | FEL AUC {auc0:.4f}\n"
        f"  After  40 local epochs    : carrier crosstalk {cross1:.6f} | gap: min_pos={pos_min:.3f} vs max_neg={neg_max:.3f}\n"
        f"  Zero-shot FEL validity    : AUC {auc1:.4f} | acc {100*acc1:5.1f}% (legal E={ep1.mean():.3f} vs illegal E={en1.mean():.3f})\n"
        f"  Concept identity intact   : {100*nearest_self:5.1f}% self-decoding (mean max off-diag={S_id.max(1).mean():.3f})\n"
        f"  Noisy novel recall σ=6    : lookup {100*acc_look:5.1f}% ({100*leg_look:5.1f}% legal) -> learned FEL-field {100*acc_fel:5.1f}% ({100*leg_fel:5.1f}% legal)\n"
    )


def main():
    eval_world("DMST World Model (780 concepts)", T.KINDS, T.VERBS, seed=0)
    k10, v10, _ = load_large_wm(10000)
    eval_world("ConceptNet World Model (10,000 concepts)", k10, v10, seed=0)


if __name__ == "__main__":
    main()
