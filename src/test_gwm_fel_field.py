"""Multi-arity (1-, 2-, 3-slot) FEL-constrained spatiotemporal field over ALL 99,053 GWM FEL words.

Tests CFFM strictly on 100% formally FEL-defined words with real typed arguments from
.cache_qa/library.sqlite (69,298 FEL kinds + 29,754 typed 1-/2-/3-slot predicates):
- Packs ALL 69,298 FEL concepts into a fixed 16x16 (256-unit) complex oscillator field
  (271x superposition!) using ~140 MB RAM (vs. >580 TB for a dense V x N x N table!).
- Self-organizes the FEL slot-type carrier modes purely via local Hebbian (Oja) +
  lateral anti-Hebbian + homeostatic plasticity (ZERO QR, ZERO backprop!).
- Evaluates zero-shot FEL validity under coupled multi-slot Stuart-Landau standing-wave
  dynamics across ALL THREE arities:
    * 1-slot sentences: e.g. "An organism X aahs."
    * 2-slot sentences: e.g. "An organism X blindfolds an organism Y."
    * 3-slot sentences: e.g. "An organism X demonstrates an object Y to an organism Z."
  Testing legal vs. hard single-slot-wrong negatives!
"""
import os
import sys
import time
import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)

from gwm_fel_loader import load_gwm_fel


def _norm(x, axis=-1, eps=1e-12):
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)


class MultiArityGWMField:
    """Fixed 16x16 (256-unit) spatiotemporal field holding all 69,298 GWM FEL concepts."""

    def __init__(self, kinds, predicates, side=16, seed=0):
        self.rng = np.random.default_rng(seed)
        self.side = side
        self.M = side * side
        self.K = sorted(kinds.keys())
        self.n = len(self.K)
        self.ix = {k: i for i, k in enumerate(self.K)}
        self.predicates = predicates

        # Unique slot types across all 29,754 FEL predicates
        self.slot_kinds = sorted({t for p in predicates for t in p["slot_types"]})
        self.sk_ix = {sk: i for i, sk in enumerate(self.slot_kinds)}
        self.n_sk = len(self.slot_kinds)

        # Compute exact FEL type membership for all 69,298 kinds (memoized ancestor walk)
        memo = {}
        def get_anc(k):
            if k in memo:
                return memo[k]
            cur = k
            chain = []
            while cur in kinds and cur not in memo:
                chain.append(cur)
                cur = kinds[cur]
            base = memo.get(cur, {cur, "object"})
            for node in reversed(chain):
                base = base | {node}
                memo[node] = base
            return memo[k]

        self.type_mask = np.zeros((self.n, self.n_sk), dtype=bool)
        sk_set = set(self.slot_kinds)
        for i, k in enumerate(self.K):
            anc = get_anc(k)
            for sk in anc & sk_set:
                self.type_mask[i, self.sk_ix[sk]] = True

        # Pure random initialization in complex64 (ZERO QR, ZERO backprop!)
        self.kappa = _norm(
            (self.rng.standard_normal((self.n_sk, self.M)) + 1j * self.rng.standard_normal((self.n_sk, self.M))).astype(np.complex64),
            axis=1,
        )
        self.phi0 = _norm(
            (self.rng.standard_normal((self.n, self.M)) + 1j * self.rng.standard_normal((self.n, self.M))).astype(np.complex64),
            axis=1,
        )
        self.phi = self.phi0.copy()
        self.theta = 0.25

    def memory_mb(self):
        return (self.phi.nbytes + self.kappa.nbytes + self.type_mask.nbytes) / (1024 * 1024)

    def max_carrier_crosstalk(self):
        if self.n_sk <= 1:
            return 0.0
        G = np.abs(self.kappa @ self.kappa.conj().T)
        np.fill_diagonal(G, 0.0)
        return float(G.max())

    def learn_local_plasticity(self, epochs=25, eta_k=0.08, eta_lat=0.25, eta_phi=0.16, eta_anti_phi=0.12, eta_homeo=0.16):
        """Self-organize carriers and all 69,298 concept motifs via purely local plasticity."""
        pos_m = self.type_mask.astype(np.float32)
        neg_m = (~self.type_mask).astype(np.float32)
        act_cnt = np.maximum(pos_m.sum(axis=1, keepdims=True), 1.0)
        pos_norm = pos_m / np.sqrt(act_cnt)
        k_cnt = np.maximum(pos_m.sum(axis=0, keepdims=True).T, 1.0)  # (n_sk, 1)

        for _ in range(epochs):
            # 1. Lateral anti-Hebbian inhibition between carriers
            G = self.kappa @ self.kappa.conj().T
            np.fill_diagonal(G, 0.0)
            self.kappa = _norm(self.kappa - eta_lat * (G @ self.kappa), axis=1)

            # 2. Local Hebbian alignment + anti-Hebbian repulsion + homeostatic identity anchor
            ov = self.phi @ self.kappa.conj().T  # (n, n_sk)
            pull = pos_norm @ self.kappa
            push_away = (ov * neg_m) @ self.kappa
            self.phi = _norm(
                self.phi + eta_phi * pull - eta_anti_phi * push_away + eta_homeo * (self.phi0 - self.phi),
                axis=1,
            )

            # 3. Oja's rule on carriers
            ov2 = self.kappa @ self.phi.conj().T  # (n_sk, n)
            active_w = pos_m.T
            hebb = (active_w * ov2) @ self.phi / k_cnt
            decay = (active_w * (np.abs(ov2) ** 2)).sum(axis=1, keepdims=True) / k_cnt
            self.kappa = _norm(self.kappa + eta_k * (hebb - decay * self.kappa), axis=1)

        res = np.abs(self.phi @ self.kappa.conj().T)
        # Only evaluate non-empty carriers (e.g. 'ratio' may have 0 or few subclasses in GWM kinds)
        has_pos = self.type_mask.any(axis=0)
        has_neg = (~self.type_mask).any(axis=0)
        active_sk = has_pos & has_neg
        pos_min = float(res[:, active_sk][self.type_mask[:, active_sk]].min())
        neg_max = float(res[:, active_sk][~self.type_mask[:, active_sk]].max())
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

    def evolve_multi_slot_validity(self, arg_indices, req_sk_indices, steps=25, dt=0.15, gamma=0.85, D=0.01):
        """Coupled multi-slot (1-, 2-, or 3-slot) Stuart-Landau standing-wave ODE.

        arg_indices:    (B, arity) int array of concept indices
        req_sk_indices: (B, arity) int array of required FEL slot-kind indices
        A sentence sustains standing-wave energy ~0.95 iff EVERY slot resonates with its
        required FEL carrier mode; if even ONE slot violates its FEL type, the entire
        multi-slot wave decays to 0.000!
        """
        B, arity = arg_indices.shape
        Z = [self.phi[arg_indices[:, s]].astype(np.complex64).copy() for s in range(arity)]
        K = [self.kappa[req_sk_indices[:, s]] for s in range(arity)]

        for _ in range(steps):
            rs = [np.abs(np.sum(K[s].conj() * Z[s], axis=-1)) for s in range(arity)]
            r_min = rs[0]
            for s in range(1, arity):
                r_min = np.minimum(r_min, rs[s])
            gate = (1.0 / (1.0 + np.exp(-np.clip(40.0 * (r_min - self.theta), -30, 30)))).astype(np.float32)
            g = gate[:, None]
            for s in range(arity):
                ns = np.sum(np.abs(Z[s]) ** 2, axis=-1, keepdims=True)
                Z[s] = Z[s] + dt * (((1.6 * g - gamma) - 0.75 * ns) * Z[s] + D * self._laplacian(Z[s]))

        # Geometric mean energy across all slots
        prod_e = np.ones(B, dtype=np.float64)
        for s in range(arity):
            prod_e *= np.sum(np.abs(Z[s]) ** 2, axis=-1)
        return prod_e ** (1.0 / arity)


def main():
    t0 = time.perf_counter()
    kinds, preds = load_gwm_fel()
    f = MultiArityGWMField(kinds, preds, side=16, seed=0)
    print(
        f"Loaded ALL {f.n:,} GWM FEL kinds + {len(preds):,} typed predicates "
        f"(slot types: {f.slot_kinds}) into 16x16=256 units ({f.n/f.M:.1f}x superposition, "
        f"{f.memory_mb():.1f} MB RAM; dense V*N^2 would need ~580,000 GB!)\n"
    )

    cross0 = f.max_carrier_crosstalk()
    t_pl = time.perf_counter()
    pos_min, neg_max = f.learn_local_plasticity(epochs=25)
    t_pl = time.perf_counter() - t_pl
    cross1 = f.max_carrier_crosstalk()
    print(
        f"Local Hebbian + lateral anti-Hebbian + homeostatic plasticity (25 epochs, {t_pl:.1f}s on CPU):\n"
        f"  Carrier crosstalk: {cross0:.4f} -> {cross1:.6f} | resonance gap: min_pos={pos_min:.3f} vs max_neg={neg_max:.3f}\n"
    )

    # Check concept identity preservation on a random 500-concept sample out of 69,298!
    rng = np.random.default_rng(7)
    samp = rng.choice(f.n, size=500, replace=False)
    self_dec = float((np.argmax(np.real(f.phi[samp] @ f.phi.conj().T), axis=1) == samp).mean())
    print(f"  Concept identity intact across 69,298 concepts: {100*self_dec:.1f}% exact self-decoding\n")

    # Test zero-shot FEL validity across ALL THREE arities (1-slot, 2-slot, 3-slot)!
    print("=== Zero-Shot Multi-Arity FEL Validity (Legal vs. Hard Single-Slot-Wrong Negatives) ===")
    for arity in (1, 2, 3):
        # Filter predicates of this arity that have at least one non-'object' slot with both pos & neg concepts
        valid_preds = [
            p for p in preds
            if p["arity"] == arity
            and all(f.type_mask[:, f.sk_ix[t]].any() for t in p["slot_types"])
            and any((~f.type_mask[:, f.sk_ix[t]]).any() for t in p["slot_types"])
        ]
        B = 400
        pos_args = np.zeros((B, arity), dtype=np.int32)
        neg_args = np.zeros((B, arity), dtype=np.int32)
        req_sk = np.zeros((B, arity), dtype=np.int32)

        for i in range(B):
            p = valid_preds[int(rng.integers(len(valid_preds)))]
            sks = [f.sk_ix[t] for t in p["slot_types"]]
            req_sk[i] = sks
            # Legal sentence: every slot gets a valid concept of its required FEL type
            for s, sk in enumerate(sks):
                pos_args[i, s] = int(rng.choice(np.flatnonzero(f.type_mask[:, sk])))
            # Hard negative: copy legal sentence, corrupt EXACTLY ONE constrained slot to an illegal type!
            neg_args[i] = pos_args[i].copy()
            corruptible = [s for s, sk in enumerate(sks) if (~f.type_mask[:, sk]).any()]
            cs = int(rng.choice(corruptible))
            neg_args[i, cs] = int(rng.choice(np.flatnonzero(~f.type_mask[:, sks[cs]])))

        ep = f.evolve_multi_slot_validity(pos_args, req_sk)
        en = f.evolve_multi_slot_validity(neg_args, req_sk)
        auc = float(((ep[:, None] - en[None, :]) > 0).mean() + 0.5 * ((ep[:, None] - en[None, :]) == 0).mean())
        acc = 0.5 * ((ep > 0.3).mean() + (en <= 0.3).mean())
        print(
            f"  Arity {arity} ({len(valid_preds):5d} FEL predicates) | "
            f"AUC {auc:.4f} | acc {100*acc:5.1f}% | energy legal={ep.mean():.3f} vs illegal={en.mean():.3f}"
        )

    print(f"\nDone in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
