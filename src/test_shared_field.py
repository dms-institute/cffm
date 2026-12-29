"""Nonlinear single-shared-field CFFM (exponential modern-Hopfield resonance, zero per-verb matrices).

Replaces 56 separate M x M per-verb matrices with ONE shared M-unit spatiotemporal field:
- Every verb v is a unitary spatiotemporal phase-modulation motif phi_v in C^M.
- Every stored fact (a, v, b) is a bound motif pair (k_f = phi_a * phi_v, u_f = phi_b)
  in the shared field (memory O(F * M), independent of V * M^2 and N^2).
- Querying (a, v) computes nonlinear exponential resonance:
      w_f = softmax(beta * Re(<k_f, phi_a * phi_v>))
      z_out = sum_f w_f * u_f
  followed by the physical FEL slot resonance gate.
  Exponential resonance suppresses cross-verb interference (breaking the 0.14M linear
  Hopfield limit) while amplifying same-verb, same-kind analogical merges.

Benchmarks on the 780-concept, 1,359-fact DMST world model:
  Test A: 10-fold hidden-fact prediction (MRR, top-10, FEL-legal rate).
  Test B: Exact same 80 multi-hop path-finding puzzles (splits 0..4) against
          per-verb fel_wave (65.0%, 47.0 checks) and Plain Dijkstra (62.5%, 54.4 checks).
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
from test_fel_multihop import build_dmst_graph, ground_truth_legal, shortest_dists, make_graph


class NonlinearSharedFELField(FELField):
    """Single shared spatiotemporal field with nonlinear exponential resonance and FEL gating."""

    def __init__(self, kinds, verbs, side=16, seed=0, beta=12.0, verb_analogy=0.0):
        super().__init__(kinds, verbs, side=side, seed=seed)
        self.W_fwd = None
        self.W_bwd = None
        self.beta = beta

        # Unitary phase-modulation motif per verb + normalized verb carrier for superposition
        vrng = np.random.default_rng(seed + 1009)
        sig_phase = {}
        phi_v = np.zeros((len(self.V), self.M), dtype=np.complex64)
        for vi, v in enumerate(self.V):
            sig = (verbs[v][3], verbs[v][4])
            if sig not in sig_phase:
                sig_phase[sig] = np.exp(1j * vrng.uniform(-np.pi, np.pi, size=self.M))
            own = np.exp(1j * vrng.uniform(-np.pi, np.pi, size=self.M))
            if verb_analogy > 0.0:
                mixed = (1.0 - verb_analogy) * own + verb_analogy * sig_phase[sig]
                phi_v[vi] = (mixed / np.maximum(np.abs(mixed), 1e-12)).astype(np.complex64)
            else:
                phi_v[vi] = own.astype(np.complex64)
        self.phi_v = phi_v
        self.v_carrier = (phi_v / np.sqrt(self.M)).astype(np.complex64)
        self.phi_id32 = self.phi_id.astype(np.complex64)

        # Precompute hard zero-coupling FEL resonance masks from kappa
        res_all = np.abs(self.kappa.conj() @ self.phi.T)
        sk_ok = res_all > self.theta
        self.s_ok = sk_ok[self.v_subj]  # (V, n)
        self.o_ok = sk_ok[self.v_obj]   # (V, n)

        # Stored bound fact motifs in the single shared field
        self.K_fwd = np.zeros((0, self.M), dtype=np.complex64)
        self.U_fwd = np.zeros((0, self.M), dtype=np.complex64)
        self.K_bwd = np.zeros((0, self.M), dtype=np.complex64)
        self.U_bwd = np.zeros((0, self.M), dtype=np.complex64)

    def store_facts(self, facts):
        if not facts:
            self.K_fwd = np.zeros((0, self.M), dtype=np.complex64)
            self.U_fwd = np.zeros((0, self.M), dtype=np.complex64)
            self.K_bwd = np.zeros((0, self.M), dtype=np.complex64)
            self.U_bwd = np.zeros((0, self.M), dtype=np.complex64)
            return
        aa = np.array([f[0] for f in facts], dtype=np.int32)
        vv = np.array([f[1] for f in facts], dtype=np.int32)
        bb = np.array([f[2] for f in facts], dtype=np.int32)
        if not (self.s_ok[vv, aa] & self.o_ok[vv, bb] & (aa != bb)).all():
            raise ValueError("Invalid FEL fact or self-link in DMST graph")
        Pa = self.phi_id32[aa]
        Pb = self.phi_id32[bb]
        Pv = self.phi_v[vv]
        Vc = self.v_carrier[vv]
        c = np.float32(np.sqrt(0.5))
        self.K_fwd = c * Vc + c * (Pa * Pv)
        self.U_fwd = Pb
        self.K_bwd = c * Vc.conj() + c * (Pb * Pv.conj())
        self.U_bwd = Pa

    def memory_mb(self):
        return (
            self.K_fwd.nbytes + self.U_fwd.nbytes
            + self.K_bwd.nbytes + self.U_bwd.nbytes
            + self.phi_v.nbytes + self.phi_id32.nbytes + self.kappa.nbytes
        ) / (1024 * 1024)

    def predict_batch(self, src_idx, v_idx, direction=0, next_v=None):
        """Vectorized nonlinear exponential resonance query in the shared field."""
        c = np.float32(np.sqrt(0.5))
        if direction == 0:
            Q = c * self.v_carrier[v_idx] + c * (self.phi_id32[src_idx] * self.phi_v[v_idx])
            K, U = self.K_fwd, self.U_fwd
            valid_mask = self.o_ok[v_idx]
        else:
            Q = c * self.v_carrier[v_idx].conj() + c * (self.phi_id32[src_idx] * self.phi_v[v_idx].conj())
            K, U = self.K_bwd, self.U_bwd
            valid_mask = self.s_ok[v_idx]

        # Nonlinear exponential resonance with all stored fact motifs in the shared field
        sim = np.real(Q @ K.conj().T)  # (B, F)
        logits = self.beta * sim
        logits -= logits.max(axis=-1, keepdims=True)
        w = np.exp(logits)
        w /= np.maximum(w.sum(axis=-1, keepdims=True), 1e-12)
        Z_out = w @ U                  # (B, M)
        scores = np.real(Z_out @ self.phi_id32.conj().T)  # (B, n)
        src_mask = self.s_ok if direction == 0 else self.o_ok
        valid_mask = valid_mask & src_mask[v_idx, src_idx][:, None]
        if next_v is not None:
            # The bridge must fit both adjacent predicates in traversal order.
            dst_mask = self.o_ok if direction == 0 else self.s_ok
            # A singleton destination equal to the bridge cannot complete a hop.
            remaining = dst_mask.sum(axis=1)[:, None] - dst_mask
            valid_mask &= (src_mask & (remaining > 0))[next_v]
        valid_mask[np.arange(len(src_idx)), src_idx] = False
        return np.where(valid_mask, scores, -np.inf)


def test_a_hidden_facts(field, ok, facts, n_folds=10, seed=0):
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(facts)), n_folds)
    rr, top10, leg10 = [], [], []
    for fold in folds:
        hide = set(fold.tolist())
        train = [facts[i] for i in range(len(facts)) if i not in hide]
        test = [facts[i] for i in fold]
        field.store_facts(train)

        aa = np.array([f[0] for f in test], dtype=np.int32)
        vv = np.array([f[1] for f in test], dtype=np.int32)
        bb = np.array([f[2] for f in test], dtype=np.int32)

        for direction, src, tgt in ((0, aa, bb), (1, bb, aa)):
            SC = field.predict_batch(src, vv, direction=direction)
            for i in range(len(test)):
                sc = SC[i]
                if not np.isfinite(sc[tgt[i]]):
                    raise AssertionError("Held-out fact failed FEL gating")
                rank = 1 + int((sc > sc[tgt[i]]).sum())
                rr.append(1.0 / rank)
                top10.append(1.0 if rank <= 10 else 0.0)
                candidates = np.flatnonzero(np.isfinite(sc))
                t10 = candidates[np.argsort(-sc[candidates])[:10]]
                if direction == 0:
                    leg10.append(float(np.mean([ok[vv[i], src[i], j] for j in t10])))
                else:
                    leg10.append(float(np.mean([ok[vv[i], j, src[i]] for j in t10])))
    return float(np.mean(rr)), float(np.mean(top10)), float(np.mean(leg10))


class NonlinearSharedWaveSolver:
    """Bidirectional wave interference solver using the nonlinear single shared field."""

    def __init__(self, field, vis_adj, vis_facts):
        self.field = field
        self.n = field.n
        self.nV = len(field.V)
        self.vis_adj = vis_adj.copy()
        self.facts = list(vis_facts)
        self.neg = np.zeros((self.n, self.n), dtype=bool)
        self.s_ok = field.s_ok
        self.o_ok = field.o_ok
        self._dirty_vs = set(range(self.nV))
        self._S_by_v = np.full((self.nV, self.n, self.n), -1e9, dtype=np.float32)
        self._best_score = np.full((self.n, self.n), -1e9, dtype=np.float32)

    def _refresh(self):
        if not self._dirty_vs:
            return
        self.field.store_facts(self.facts)
        Phi = self.field.phi_id32      # (n, M)
        K = self.field.K_fwd           # (F, M)
        U = self.field.U_fwd           # (F, M)
        K_H = K.conj().T               # (M, F)
        Phi_H = Phi.conj().T           # (M, n)
        beta = self.field.beta
        c = np.float32(np.sqrt(0.5))

        for v in self._dirty_vs:
            s_idx = np.flatnonzero(self.s_ok[v])
            if not len(s_idx):
                continue
            Q = c * self.field.v_carrier[v][None, :] + c * (Phi[s_idx] * self.field.phi_v[v][None, :])
            sim = np.real(Q @ K_H)
            logits = beta * sim
            logits -= logits.max(axis=-1, keepdims=True)
            w = np.exp(logits)
            w /= np.maximum(w.sum(axis=-1, keepdims=True), 1e-12)
            Z_out = w @ U
            S = np.real(Z_out @ Phi_H).astype(np.float32)
            S[:, ~self.o_ok[v]] = -1e9
            slab = np.full((self.n, self.n), -1e9, dtype=np.float32)
            slab[s_idx] = S
            np.fill_diagonal(slab, -1e9)
            self._S_by_v[v] = slab
        self._best_score = self._S_by_v.max(axis=0)
        self._dirty_vs.clear()

    def _reach_wave(self, src, adj, decay=0.65, max_hops=8):
        w = np.zeros(self.n, dtype=np.float32)
        w[src] = 1.0
        frontier = np.array([src], dtype=np.int32)
        for h in range(1, max_hops + 1):
            nxt_mask = adj[frontier].any(axis=0) & (w == 0)
            if not nxt_mask.any():
                break
            w[nxt_mask] = decay ** h
            frontier = np.flatnonzero(nxt_mask)
        return w

    def solve(self, a, b, check_pair, budget=100):
        used = 0
        while used < budget:
            w_fwd = self._reach_wave(a, self.vis_adj)
            if w_fwd[b] > 0:
                return used, True
            w_bwd = self._reach_wave(b, self.vis_adj.T)
            self._refresh()

            fwd_idx = np.flatnonzero(w_fwd > 0)
            bwd_idx = np.flatnonzero(w_bwd > 0)
            sub = self._best_score[np.ix_(fwd_idx, bwd_idx)].copy()
            bad = (fwd_idx[:, None] == bwd_idx) | self.vis_adj[np.ix_(fwd_idx, bwd_idx)] | self.neg[np.ix_(fwd_idx, bwd_idx)]
            sub[bad] = -1e9
            valid_mask = sub > -1e8
            if valid_mask.any():
                amp = np.outer(w_fwd[fwd_idx], w_bwd[bwd_idx])
                salience = np.where(valid_mask, np.maximum(sub, 0.0) + 0.02, -1e9)
                score_mat = salience * amp
                flat_i = int(np.argmax(score_mat))
                if score_mat.ravel()[flat_i] <= -1e8:
                    return budget, False
                fi, bi = divmod(flat_i, len(bwd_idx))
                x, y = int(fwd_idx[fi]), int(bwd_idx[bi])
            else:
                any_ok = (self.s_ok[:, fwd_idx].astype(np.float32).T @ self.o_ok[:, bwd_idx].astype(np.float32)) > 0
                any_ok &= ~bad
                if not any_ok.any():
                    return budget, False
                amp = np.where(any_ok, np.outer(w_fwd[fwd_idx], w_bwd[bwd_idx]), -1.0)
                flat_i = int(np.argmax(amp))
                fi, bi = divmod(flat_i, len(bwd_idx))
                x, y = int(fwd_idx[fi]), int(bwd_idx[bi])

            used += 1
            true_vs = check_pair(x, y)
            if true_vs:
                self.vis_adj[x, y] = True
                for v in true_vs:
                    if v < self.nV:
                        self.facts.append((x, v, y))
                        self._dirty_vs.add(v)
            else:
                self.neg[x, y] = True

        if self._reach_wave(a, self.vis_adj)[b] > 0:
            return used, True
        return budget, False


def test_b_paths(field, K, n, V, vi, links, fixed, splits=(0, 1, 2, 3, 4), budget=100, num=16):
    full = make_graph(n, len(V), vi, links, fixed)
    D_full = shortest_dists(full.any(0))
    rows = []
    for sp in splits:
        r = np.random.default_rng(sp)
        hide = {links[i] for i in r.permutation(len(links))[:int(0.3 * len(links))]}
        vis_links = [l for l in links if l not in hide]
        vis = make_graph(n, len(V), vi, vis_links, fixed)
        D_vis = shortest_dists(vis.any(0))
        c = np.argwhere((D_full >= 2) & (D_full <= 5) & (D_vis == 99))
        cnt = {L: (D_full[c[:, 0], c[:, 1]] == L).sum() for L in range(2, 6)}
        w = np.array([1.0 / cnt[D_full[a, b]] for a, b in c])
        Q = c[r.choice(len(c), num, replace=False, p=w / w.sum())]

        vis_facts = [(a, vi[v], b) for a, b, v in vis_links]
        solver = NonlinearSharedWaveSolver(field, vis.any(0), vis_facts)
        for a, b in Q:
            u, solved = solver.solve(
                int(a), int(b),
                lambda x, y: [int(v) for v in np.flatnonzero(full[:, x, y])],
                budget=budget,
            )
            rows.append((u, solved, int(D_full[a, b])))
    return rows


def main():
    t0 = time.time()
    K, n, ix, V, vi, links, fixed = build_dmst_graph()
    facts = sorted({(a, vi[v], b) for a, b, v in links})

    print("=== Test A: 10-Fold Hidden-Fact Prediction (Nonlinear Single Shared Field, Zero Per-Verb Matrices) ===")
    for side in (16, 24):
        for beta in (10.0, 16.0):
            f = NonlinearSharedFELField(T.KINDS, T.VERBS, side=side, seed=0, beta=beta, verb_analogy=0.0)
            ok = ground_truth_legal(f)
            mrr, t10, leg = test_a_hidden_facts(f, ok, facts)
            print(
                f"  Grid {side}x{side} (M={side*side:3d}, beta={beta:4.1f}, RAM {f.memory_mb():5.2f} MB) | "
                f"MRR {mrr:.4f} | top-10 {t10:.4f} | FEL-legal {leg:.4f}"
            )

    print("\n=== Test B: 80-Puzzle Multi-Hop Path Finding (Nonlinear Single Shared 16x16 Field) ===")
    f16 = NonlinearSharedFELField(T.KINDS, T.VERBS, side=16, seed=0, beta=16.0, verb_analogy=0.0)
    rows = test_b_paths(f16, K, n, V, vi, links, fixed, splits=(0, 1, 2, 3, 4))
    chk = np.mean([r[0] for r in rows])
    sol = np.mean([r[1] for r in rows])
    by_len = " ".join(f"{L}:{np.mean([r[1] for r in rows if r[2] == L]):.2f}" for L in range(2, 6))
    print(f"  nonlinear_shared ({f16.memory_mb():.2f} MB) | {chk:5.1f} checks | solved {sol:.3f} ({sum(r[1] for r in rows)}/{len(rows)}) | by_len {by_len}")
    print(f"  Ref per-verb fel_wave (118 MB) : 47.0 checks | solved 0.650 (52/80)")
    print(f"  Ref Plain Dijkstra (BigLoop)   : 54.4 checks | solved 0.625 (50/80)")
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
