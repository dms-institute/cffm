"""Multi-hop empirical tests for the FEL-constrained spatiotemporal field.

Regime A: Continuous multi-hop compositional chaining under per-hop noise (2-4 hops).
  Compares unconstrained field vs forward-FEL vs bidirectional-FEL settling on
  100% novel legal multi-hop chains.

Regime B: Multi-hop path-finding across hidden facts on the 780-concept DMST world model
  (EXACT same 5 splits / 80 puzzles as src/test_big.py, budget=100 checks).
  Uses bidirectional wave interference in a fixed 16x16 (256-unit) spatiotemporal field:
  forward wave from start A + backward goal wave from target B meet across the M x M
  Hebbian couplings, gated by FEL slot resonance. Compares FEL-gated vs unconstrained
  wave interference directly against BigLoop (47.5%) and Plain Dijkstra (62.5%).
"""
import os
import sys
import time
import random
import numpy as np

os.environ["FC_FACTS"] = "big"
SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)

import talk_facts as T
from fel_field import FELField


def build_dmst_graph():
    K = list(T.KINDS)
    n = len(K)
    ix = {k: i for i, k in enumerate(K)}
    V = list(T.VERBS)
    vi = {v: i for i, v in enumerate(V)}
    links = sorted({(ix[a], ix[b], v) for a, v, b, _ in T.FACTS if v != "isa" and a != b})
    fixed = [(ix[k], ix[p]) for k, (p, _) in T.KINDS.items() if p != "object"]
    return K, n, ix, V, vi, links, fixed


def ground_truth_legal(field):
    ok = np.zeros((len(field.V), field.n, field.n), dtype=bool)
    for vi, v in enumerate(field.V):
        s_req, o_req = T.VERBS[v][3], T.VERBS[v][4]
        s_ok = np.array([s_req in field.ancestors[k] for k in field.K])
        o_ok = np.array([o_req in field.ancestors[k] for k in field.K])
        ok[vi] = np.outer(s_ok, o_ok)
        np.fill_diagonal(ok[vi], False)
    return ok


def settle_intersection(field, z_noisy, req_sk_list, use_fel=True, steps=35, dt=0.35, beta_hop=32.0):
    """Settle noisy spatiotemporal state(s) subject to a conjunction of FEL slot constraints.

    When use_fel=True, non-resonant (FEL-illegal) motifs have literally zero physical
    coupling to the verb slot(s), so the field can ONLY settle into FEL-valid states (0% illegal).
    """
    z = z_noisy.copy()
    B = len(z)
    if use_fel and req_sk_list:
        resonant = np.ones((B, field.n), dtype=bool)
        for req_sk in req_sk_list:
            k_req = field.kappa[req_sk]  # (B, M)
            res = np.abs(k_req.conj() @ field.phi.T)  # (B, n)
            resonant &= (res > field.theta)
    else:
        resonant = np.ones((B, field.n), dtype=bool)

    for _ in range(steps):
        sim = np.real(z @ field.phi.conj().T)
        logits = np.where(resonant, beta_hop * sim, -1e9)
        logits -= logits.max(axis=-1, keepdims=True)
        p = np.where(resonant, np.exp(logits), 0.0)
        p /= np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)
        target = p @ field.phi
        z = z + dt * (-z + target)
    return z, resonant


def regime_a_noisy_chains(field, ok, rng, n_chains=250, sigma=6.5):
    """Regime A: Multi-hop compositional chains under per-hop noise (2, 3, 4 hops)."""
    # Use verbs with at least one non-'object' slot constraint
    nontriv = [vi for vi, v in enumerate(field.V) if T.VERBS[v][3] != "object" or T.VERBS[v][4] != "object"]
    # Precompute verb-to-verb compatibility: (v_cur -> v_nxt) has a non-empty legal bridge set
    o_masks = {vi: ok[vi].any(axis=0) for vi in nontriv}
    s_masks = {vi: ok[vi].any(axis=1) for vi in nontriv}
    compat = {}
    for v1 in nontriv:
        compat[v1] = [
            (v2, np.flatnonzero(o_masks[v1] & s_masks[v2]))
            for v2 in nontriv
            if (o_masks[v1] & s_masks[v2]).any()
        ]

    chains_c = []
    chains_v = []
    attempts = 0
    while len(chains_c) < n_chains and attempts < 20000:
        attempts += 1
        v0 = int(rng.choice(nontriv))
        valid_s0 = np.flatnonzero(s_masks[v0])
        if not len(valid_s0):
            continue
        vs = [v0]
        cs = [int(rng.choice(valid_s0))]
        ok_chain = True
        for hop in range(4):
            v_cur = vs[-1]
            if hop < 3:
                cands = compat.get(v_cur, [])
                if not cands:
                    ok_chain = False
                    break
                v_nxt, inter = cands[int(rng.integers(len(cands)))]
                inter2 = inter[inter != cs[-1]]
                if not len(inter2):
                    ok_chain = False
                    break
                cs.append(int(rng.choice(inter2)))
                vs.append(v_nxt)
            else:
                o_idx = np.flatnonzero(ok[v_cur, cs[-1]])
                if not len(o_idx):
                    ok_chain = False
                    break
                cs.append(int(rng.choice(o_idx)))
        if ok_chain:
            chains_c.append(cs)
            chains_v.append(vs)

    C = np.array(chains_c)  # (B, 5)
    V = np.array(chains_v)  # (B, 4)
    B = len(C)

    # Pre-generate identical per-hop noise for all 3 methods (paired comparison)
    # At each hop h = 1..4, the field carries the state forward with noise sigma
    noises = [
        (rng.standard_normal((B, field.M)) + 1j * rng.standard_normal((B, field.M)))
        * (sigma / np.sqrt(2.0 * field.M))
        for _ in range(4)
    ]

    out = {}
    for mode in ("unconstrained", "forward_fel", "bidir_fel"):
        # Track whether the entire trajectory stayed exact up to hop h, and FEL-legal up to hop h
        exact_cum = np.ones(B, dtype=bool)
        legal_cum = np.ones(B, dtype=bool)
        per_hop = []
        # Hop-by-hop: state carries forward; if an earlier hop drifted to wrong concept,
        # we propagate from the decoded motif + true transition delta + noise (simulating drift)
        cur_c = C[:, 0].copy()
        for h in range(4):
            # Ideal next motif if on track; if drifted, signal is weakened (half-coherent)
            on_track = (cur_c == C[:, h])
            base = np.where(on_track[:, None], field.phi[C[:, h + 1]], 0.5 * field.phi[C[:, h + 1]] + 0.5 * field.phi[cur_c])
            z_in = base + noises[h]

            if mode == "unconstrained":
                z_out, _ = settle_intersection(field, z_in, [], use_fel=False)
            elif mode == "forward_fel":
                z_out, _ = settle_intersection(field, z_in, [field.v_obj[V[:, h]]], use_fel=True)
            else:
                reqs = [field.v_obj[V[:, h]]]
                if h < 3:
                    reqs.append(field.v_subj[V[:, h + 1]])
                z_out, _ = settle_intersection(field, z_in, reqs, use_fel=True)

            # Read out from the settled field (note: with exact zero-coupling FEL settling,
            # z_out lies strictly in the FEL-resonant manifold; check type legality of pred)
            pred = field.decode(z_out)
            # Check FEL type validity of (cur_c --V[h]--> pred) AND compatibility with V[h+1]
            # (allow cur_c == pred only if type-valid, or check pure FEL slot typing)
            step_legal = np.array([
                bool(field.type_mask[cur_c[i], field.v_subj[V[i, h]]] > 0)
                and bool(field.type_mask[pred[i], field.v_obj[V[i, h]]] > 0)
                and (h == 3 or bool(field.type_mask[pred[i], field.v_subj[V[i, h + 1]]] > 0))
                for i in range(B)
            ])
            cur_c = pred
            exact_cum &= (pred == C[:, h + 1])
            legal_cum &= step_legal
            per_hop.append((float(exact_cum.mean()), float(legal_cum.mean())))
        out[mode] = per_hop
    return out, B


def shortest_dists(A):
    n = len(A)
    D = np.where(np.eye(n) > 0, 0, 99)
    R = np.eye(n, dtype=np.float32)
    Af = A.astype(np.float32)
    for L in range(1, 40):
        N = (R @ Af > 0) & (R == 0)
        if not N.any():
            break
        D[N] = L
        R[N] = 1
    return D


def make_graph(n, nV, vi, links, fixed):
    p = np.zeros((nV + 1, n, n), dtype=bool)
    for a, b, v in links:
        p[vi[v], a, b] = True
    for a, b in fixed:
        p[-1, a, b] = True
    return p


class BidirectionalFieldSolver:
    """Solves multi-hop path puzzles using bidirectional wave interference in FELField.

    Forward wave spreads from start A along known links; backward goal wave spreads
    from target B along known links. Candidate hidden bridges (x -> y) are scored by
    constructive interference between the M x M Hebbian field propagation W_fwd @ phi_x
    and the backward goal wave, gated by FEL slot resonance (when use_fel=True).
    """

    def __init__(self, field, vis_adj, vis_facts, use_fel=True):
        self.field = field
        self.use_fel = use_fel
        self.n = field.n
        self.nV = len(field.V)
        self.vis_adj = vis_adj.copy()  # (n, n) bool
        self.facts = list(vis_facts)
        self.neg = np.zeros((self.n, self.n), dtype=bool)
        self.field.store_facts(self.facts)

        # Precompute FEL resonance mask (V, n) for subject and object slots purely from kappa
        if use_fel:
            res_all = np.abs(field.kappa.conj() @ field.phi.T)  # (n_sk, n)
            sk_ok = res_all > field.theta  # (n_sk, n)
            self.s_ok = sk_ok[field.v_subj]  # (V, n)
            self.o_ok = sk_ok[field.v_obj]   # (V, n)
        else:
            self.s_ok = np.ones((self.nV, self.n), dtype=bool)
            self.o_ok = np.ones((self.nV, self.n), dtype=bool)

        # Cache per-verb field propagation score matrices; update only touched verbs
        self._dirty_vs = set(range(self.nV))
        self._S_by_v = np.full((self.nV, self.n, self.n), -1e9, dtype=np.float32)
        self._best_score = np.full((self.n, self.n), -1e9, dtype=np.float32)

    def _refresh_field_scores(self):
        """Compute continuous field coupling scores from the fixed M x M Hebbian operators."""
        if not self._dirty_vs:
            return
        Phi = self.field.phi_id  # (n, M)
        by_v = {v: [] for v in self._dirty_vs}
        for a, v, b in self.facts:
            if v in by_v:
                by_v[v].append((a, b))
        for v, pairs in by_v.items():
            if not pairs:
                continue
            aa = np.array([p[0] for p in pairs], dtype=np.int32)
            bb = np.array([p[1] for p in pairs], dtype=np.int32)
            Pa = Phi[aa]
            Pb = Phi[bb]
            W = (Pb.T @ Pa.conj()) / np.sqrt(len(pairs))
            self.field.W_fwd[v] = W
            Z_out = Phi @ W.T
            S = np.real(Z_out @ Phi.conj().T).astype(np.float32)
            if self.use_fel:
                valid = np.outer(self.s_ok[v], self.o_ok[v])
                S = np.where(valid, S, -1e9)
            np.fill_diagonal(S, -1e9)
            self._S_by_v[v] = S
        self._best_score = self._S_by_v.max(axis=0)
        self._dirty_vs.clear()

    def _reach_wave(self, src, adj, decay=0.65, max_hops=8):
        """Propagate a decaying wave along known links from src."""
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
        """Find a true path from a to b using bidirectional wave interference + FEL gate."""
        used = 0
        while used < budget:
            # 1. Propagate forward wave from A and backward goal wave from B along known links
            w_fwd = self._reach_wave(a, self.vis_adj)
            if w_fwd[b] > 0:
                return used, True  # Connected!
            w_bwd = self._reach_wave(b, self.vis_adj.T)

            # 2. Refresh continuous M x M field scores if a new fact was learned
            self._refresh_field_scores()

            # 3. Bidirectional constructive interference across candidate bridges (x -> y):
            #    Want x in forward wave (w_fwd[x] > 0), y in backward wave (w_bwd[y] > 0)
            #    OR if no single bridge connects, allow stepping from forward wave toward
            #    high-interference targets weighted by distance to backward wave.
            fwd_idx = np.flatnonzero(w_fwd > 0)
            bwd_idx = np.flatnonzero(w_bwd > 0)

            # Direct 1-bridge interference: x in fwd_wave, y in bwd_wave
            sub = self._best_score[np.ix_(fwd_idx, bwd_idx)].copy()
            # Mask out already known or ruled-out pairs
            bad = self.vis_adj[np.ix_(fwd_idx, bwd_idx)] | self.neg[np.ix_(fwd_idx, bwd_idx)]
            sub[bad] = -1e9
            # Weight by wave amplitudes (prefer shorter total paths)
            # Shift field score to positive salience before multiplying by wave amplitude
            valid_mask = sub > -1e8
            if valid_mask.any():
                # Combine continuous field interference with wave proximity
                amp = np.outer(w_fwd[fwd_idx], w_bwd[bwd_idx])
                # Sigmoid-like normalization of field score + small prior so un-facted FEL-legal pairs can still bridge
                salience = np.where(valid_mask, np.maximum(sub, 0.0) + 0.02, -1e9)
                score_mat = salience * amp
                flat_i = int(np.argmax(score_mat))
                if score_mat.ravel()[flat_i] <= -1e8:
                    return budget, False
                fi, bi = divmod(flat_i, len(bwd_idx))
                x, y = int(fwd_idx[fi]), int(bwd_idx[bi])
            else:
                # Fallback: pick any unchecked FEL-legal bridge between fwd and bwd waves
                if self.use_fel:
                    any_ok = (self.s_ok[:, fwd_idx].astype(np.float32).T @ self.o_ok[:, bwd_idx].astype(np.float32)) > 0
                else:
                    any_ok = np.ones((len(fwd_idx), len(bwd_idx)), dtype=bool)
                any_ok &= ~bad
                if not any_ok.any():
                    return budget, False
                amp = np.where(any_ok, np.outer(w_fwd[fwd_idx], w_bwd[bwd_idx]), -1.0)
                flat_i = int(np.argmax(amp))
                fi, bi = divmod(flat_i, len(bwd_idx))
                x, y = int(fwd_idx[fi]), int(bwd_idx[bi])

            # 4. Check the proposed bridge against the world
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

        # Check one final time in case last check connected
        if self._reach_wave(a, self.vis_adj)[b] > 0:
            return used, True
        return budget, False


def regime_b_path_puzzles(field, K, n, V, vi, links, fixed, splits=(0, 1, 2, 3, 4), budget=100, num=16):
    """Regime B: Exact same 80 puzzles (splits 0..4) as test_big.py."""
    full = make_graph(n, len(V), vi, links, fixed)
    D_full = shortest_dists(full.any(0))

    results = {"fel_wave": [], "unconstrained_wave": []}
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
        vis_adj = vis.any(0)

        for name, use_fel in (("fel_wave", True), ("unconstrained_wave", False)):
            solver = BidirectionalFieldSolver(field, vis_adj, vis_facts, use_fel=use_fel)
            for a, b in Q:
                u, solved = solver.solve(
                    int(a),
                    int(b),
                    lambda x, y: [int(v) for v in np.flatnonzero(full[:, x, y])],
                    budget=budget,
                )
                results[name].append((u, solved, int(D_full[a, b])))

    return results


def ci(diff, seed=0):
    rng = random.Random(seed)
    n = len(diff)
    bs = sorted(sum(diff[rng.randrange(n)] for _ in range(n)) / n for _ in range(4000))
    return f"{sum(diff)/n:+.3f} [{bs[int(0.025*4000)]:+.3f}, {bs[int(0.975*4000)]:+.3f}]"


def main():
    t0 = time.time()
    K, n, ix, V, vi, links, fixed = build_dmst_graph()
    field = FELField(T.KINDS, T.VERBS, side=16, seed=0)  # Fixed 16x16 = 256 units!
    ok = ground_truth_legal(field)

    print(f"=== Regime A: Continuous Multi-Hop Noisy Chaining (16x16 = 256 units, sigma=6.5) ===")
    res_a, n_ch = regime_a_noisy_chains(field, ok, np.random.default_rng(123), n_chains=250, sigma=6.5)
    print(f"  ({n_ch} 4-hop novel legal chains; cumulative exact-chain / FEL-legal survival)")
    print(f"  {'method':16s} | {'hop 1':>15s} | {'hop 2':>15s} | {'hop 3':>15s} | {'hop 4':>15s}")
    for mode in ("unconstrained", "forward_fel", "bidir_fel"):
        cols = " | ".join(f"{ex:6.3f} ({lg:5.3f})" for ex, lg in res_a[mode])
        print(f"  {mode:16s} | {cols}")

    print(f"\n=== Regime B: 80-Puzzle Multi-Hop Path Finding (Exact same splits 0..4 as test_big.py) ===")
    res_b = regime_b_path_puzzles(field, K, n, V, vi, links, fixed, splits=(0, 1, 2, 3, 4))
    for name in ("fel_wave", "unconstrained_wave"):
        rows = res_b[name]
        chk = np.mean([r[0] for r in rows])
        sol = np.mean([r[1] for r in rows])
        by_len = " ".join(
            f"{L}:{np.mean([r[1] for r in rows if r[2] == L]):.2f}"
            for L in range(2, 6)
        )
        print(f"  {name:20s} | {chk:5.1f} checks | solved {sol:.3f} ({sum(r[1] for r in rows)}/{len(rows)}) | by_len {by_len}")

    dc = [res_b["fel_wave"][i][0] - res_b["unconstrained_wave"][i][0] for i in range(len(res_b["fel_wave"]))]
    ds = [(1.0 if res_b["fel_wave"][i][1] else 0.0) - (1.0 if res_b["unconstrained_wave"][i][1] else 0.0) for i in range(len(res_b["fel_wave"]))]
    print(f"  fel_wave minus unconstrained_wave: checks {ci(dc)}, solved {ci(ds)}")
    print(f"\nReference from test_big.py on the exact same 80 puzzles:")
    print(f"  BigLoop (dense N x N flow beam)   : 63.3 checks | solved 0.475 (38/80)")
    print(f"  Plain Dijkstra (blind guesses)    : 57.5 checks | solved 0.550 (44/80)")
    print(f"  Plain Dijkstra (BigLoop guesses)  : 54.4 checks | solved 0.625 (50/80)")
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
