"""True continuous geometric radius sweep (r = 0, 1, 2, 4, 8, 12, 16, 20, 40) in FELField.

At creativity radius r:
- Each concept motif phi_x in the fixed 16x16 (256-unit) spatiotemporal field may
  temporarily merge with at most its r nearest geometric neighbors u in concept space
  (ranked by continuous motif overlap Re(<phi_id[x], phi_id[u]>)).
- Every candidate bridge (x, v, y) MUST pass the physical FEL resonance gate
  (|<kappa_{S_v}, phi_x>| > theta and |<kappa_{O_v}, phi_y>| > theta), enforcing
  strict 0.0% FEL-illegal proposals even at r = 20 and r = 40.
- Evaluates on the exact same 80 multi-hop DMST path-finding puzzles (splits 0..4,
  30% facts hidden, budget 100 checks/puzzle), measuring:
    1. Solved rate (out of 80)
    2. Average checks per puzzle
    3. FEL-illegal proposal rate (must be 0.0% at every r!)
    4. Exact wall-clock compute (ms per puzzle) as radius r grows.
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


class RadiusFELWaveSolver:
    """Bidirectional wave interference solver with continuous geometric merge radius r."""

    def __init__(self, field, vis_adj, vis_facts, ok_oracle, radius=4):
        self.field = field
        self.n = field.n
        self.nV = len(field.V)
        self.radius = radius
        self.ok_oracle = ok_oracle
        self.vis_adj = vis_adj.copy()
        self.neg = np.zeros((self.n, self.n), dtype=bool)
        self.illegal_proposals = 0
        self.total_proposals = 0

        # Physical FEL resonance masks from kappa (0% illegal barrier)
        res_all = np.abs(field.kappa.conj() @ field.phi.T)
        sk_ok = res_all > field.theta
        self.s_ok = sk_ok[field.v_subj]  # (V, n)
        self.o_ok = sk_ok[field.v_obj]   # (V, n)

        # Continuous geometric neighbor kernel truncated to top-r nearest motifs in the field
        Phi = field.phi_id
        sim = np.real(Phi @ Phi.conj().T).astype(np.float32)
        np.fill_diagonal(sim, -1e9)
        self.M_rad = np.zeros((self.n, self.n), dtype=np.float32)
        if radius > 0:
            k = min(radius, self.n - 1)
            # Top-r nearest neighbors per concept in continuous motif space
            idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
            rows = np.arange(self.n)[:, None]
            vals = np.maximum(sim[rows, idx], 0.0)
            # Weight by positive geometric similarity (closer neighbors carry stronger analogy)
            self.M_rad[rows, idx] = vals

        # Visible fact adjacency per verb (float32)
        self.pos = np.zeros((self.nV, self.n, self.n), dtype=np.float32)
        for a, v, b in vis_facts:
            self.pos[v, a, b] = 1.0

        self._dirty_vs = set(range(self.nV))
        self._S_by_v = np.full((self.nV, self.n, self.n), -1e9, dtype=np.float32)
        self._best_score = np.full((self.n, self.n), -1e9, dtype=np.float32)
        self._best_verb = np.zeros((self.n, self.n), dtype=np.int16)

    def _refresh(self):
        if not self._dirty_vs:
            return
        M = self.M_rad
        MT = M.T
        for v in self._dirty_vs:
            P = self.pos[v]
            if self.radius == 0 or not np.any(P):
                S = np.full((self.n, self.n), -1e9, dtype=np.float32)
            else:
                # Temporary merge within geometric radius r:
                # x behaves like neighbor u (M @ P), or y behaves like neighbor u (P @ M.T)
                S = (M @ P + P @ MT).astype(np.float32)
                # Strict physical FEL resonance gate: non-resonant pairs are -1e9 (0% illegal)
                valid = np.outer(self.s_ok[v], self.o_ok[v])
                S = np.where(valid & (S > 0), S, -1e9)
            np.fill_diagonal(S, -1e9)
            self._S_by_v[v] = S
        self._best_verb = np.argmax(self._S_by_v, axis=0).astype(np.int16)
        self._best_score = np.max(self._S_by_v, axis=0)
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
            bad = self.vis_adj[np.ix_(fwd_idx, bwd_idx)] | self.neg[np.ix_(fwd_idx, bwd_idx)]
            sub[bad] = -1e9
            valid_mask = sub > -1e8
            if not valid_mask.any():
                # Strictly abstain when nothing within geometric radius r + FEL gate bridges A and B!
                return used, False

            amp = np.outer(w_fwd[fwd_idx], w_bwd[bwd_idx])
            score_mat = np.where(valid_mask, sub * amp, -1e9)
            flat_i = int(np.argmax(score_mat))
            if score_mat.ravel()[flat_i] <= -1e8:
                return used, False
            fi, bi = divmod(flat_i, len(bwd_idx))
            x, y = int(fwd_idx[fi]), int(bwd_idx[bi])
            v_prop = int(self._best_verb[x, y])

            self.total_proposals += 1
            if not self.ok_oracle[v_prop, x, y]:
                self.illegal_proposals += 1

            used += 1
            true_vs = check_pair(x, y)
            if true_vs:
                self.vis_adj[x, y] = True
                for v in true_vs:
                    if v < self.nV:
                        self.pos[v, x, y] = 1.0
                        self._dirty_vs.add(v)
            else:
                self.neg[x, y] = True

        if self._reach_wave(a, self.vis_adj)[b] > 0:
            return used, True
        return budget, False


def main():
    K, n, ix, V, vi, links, fixed = build_dmst_graph()
    field = FELField(T.KINDS, T.VERBS, side=16, seed=0)
    ok_oracle = ground_truth_legal(field)
    full = make_graph(n, len(V), vi, links, fixed)
    D_full = shortest_dists(full.any(0))

    # Pre-generate the exact 5 splits (80 puzzles) once so timing measures ONLY the solver
    splits_data = []
    for sp in (0, 1, 2, 3, 4):
        r = np.random.default_rng(sp)
        hide = {links[i] for i in r.permutation(len(links))[:int(0.3 * len(links))]}
        vis_links = [l for l in links if l not in hide]
        vis = make_graph(n, len(V), vi, vis_links, fixed)
        D_vis = shortest_dists(vis.any(0))
        c = np.argwhere((D_full >= 2) & (D_full <= 5) & (D_vis == 99))
        cnt = {L: (D_full[c[:, 0], c[:, 1]] == L).sum() for L in range(2, 6)}
        w = np.array([1.0 / cnt[D_full[a, b]] for a, b in c])
        Q_puz = c[r.choice(len(c), 16, replace=False, p=w / w.sum())]
        vis_facts = [(a, vi[v], b) for a, b, v in vis_links]
        splits_data.append((vis.any(0), vis_facts, Q_puz))

    print("=== Continuous Geometric Radius Sweep in 16x16 FELField (80 DMST Multi-Hop Puzzles) ===")
    print(f"  {'radius r':>8s} | {'solved':>14s} | {'avg checks':>10s} | {'FEL-illegal':>11s} | {'ms / puzzle':>11s} | {'by length (2/3/4/5)':>22s}")
    for rad in (0, 1, 2, 4, 8, 12, 16, 20, 40):
        t0 = time.perf_counter()
        rows = []
        tot_prop = 0
        tot_ill = 0
        for vis_adj, vis_facts, Q_puz in splits_data:
            solver = RadiusFELWaveSolver(field, vis_adj, vis_facts, ok_oracle, radius=rad)
            for a, b in Q_puz:
                u, solved = solver.solve(
                    int(a), int(b),
                    lambda x, y: [int(v) for v in np.flatnonzero(full[:, x, y])],
                    budget=100,
                )
                rows.append((u if solved else 100, solved, int(D_full[a, b])))
            tot_prop += solver.total_proposals
            tot_ill += solver.illegal_proposals
        elapsed_ms = 1000.0 * (time.perf_counter() - t0) / len(rows)
        n_sol = sum(r[1] for r in rows)
        avg_chk = np.mean([r[0] for r in rows])
        ill_pct = 100.0 * tot_ill / tot_prop if tot_prop else 0.0
        by_len = " ".join(f"{L}:{np.mean([r[1] for r in rows if r[2] == L]):.2f}" for L in range(2, 6))
        print(
            f"  {rad:8d} | {100*n_sol/len(rows):5.1f}% ({n_sol:2d}/80) | {avg_chk:10.1f} | "
            f"{ill_pct:10.2f}% | {elapsed_ms:9.1f}ms | {by_len}"
        )


if __name__ == "__main__":
    main()
