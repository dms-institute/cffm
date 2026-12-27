"""loop.py for large graphs: the same guesses, evidence and planning, but evidence is kept summed and only the verb a check touched is recomputed. test_big.py checks it gives the same numbers as loop.py.
Differences: RCD guidance is worked out once per graph, not again after every question; "relations" is the only RCD kind (see test_big.py for why) with "shuffled" as its control; guess="popular" is a simple baseline."""
import numpy as np
from loop import Loop, BASE
class BigLoop(Loop):
    def __init__(s, kind, grand, allowed, pos, par=None, rcd_kind=None, distant=True, points=True, memory=True, learn=True, search="flow", blind=False, guess="merge", seed=0):
        s.kind, s.grand, s.ok = np.asarray(kind), np.asarray(grand), allowed; s.n = len(kind); s.V = len(allowed); s.par = dict(BASE, **(par or {})); s.rk, s.distant, s.points, s.learn, s.search, s.blind, s.how = rcd_kind, distant, points, learn, search, blind, guess
        s.rng = np.random.default_rng(seed); s.N = max(1, int(s.par["N"])) if memory else 1; s.traces = []; s.goal = None
        S = s.kind[:, None] == s.kind[None]; Gd = s.grand[:, None] == s.grand[None]; I = np.eye(s.n) > 0; f = np.float32; s.S, s.near, s.far, s.Gd = S.astype(f), (S & ~I).astype(f), (Gd & ~S).astype(f), Gd.astype(f)
        A = pos.any(0); A = (A | A.T) & ~I; s.nf = s.guide_once(A); p = s.par; s.a = [p["near"], p["far"] * distant, p["point"] * points, p["top"] * points * distant]; s.kn = np.argwhere(pos); s.reset()
    def guide_once(s, A):
        if s.rk is None: return s.near, s.far
        d = A.sum(1); X = A.astype(np.float32); both = d[:, None] + d[None] - X @ X.T - 2 * X; D = np.log(1 / np.maximum(both, 1) + .1) - np.log(1 / np.maximum(d, 1) + .1)[:, None]
        if s.rk == "shuffled": m = (s.near + s.far) > 0; x = D[m]; D[m] = np.random.default_rng(1).permutation(x)
        W = np.exp(np.clip(s.par["k"] * D, -4, 4)); out = []
        for M in (s.near, s.far): w = W * M; out.append((w * M.sum(1, keepdims=True) / np.maximum(w.sum(1, keepdims=True), 1e-9)).astype(np.float32))
        return out
    def reset(s):
        z = lambda t=np.float32: np.zeros((s.V, s.n, s.n), t); s.pos, s.neg, s.Un, s.Uf, s.No, s.P = z(bool), z(bool), z(), z(), z(), z(); s.E = None; s.traces = []; s.known = []
        for v, x, y in s.kn: s.evidence(x, v, y, True)
    def evidence(s, x, v, y, true):
        (s.pos if true else s.neg)[v, x, y] = True; s.known.append((x, v, y, true)); near, far = s.nf; a = s.a
        for U, M, w, B, wb in ((s.Un if true else s.No, near, a[0], s.S, a[2]), (s.Uf if true else s.No, far, a[1], s.Gd, a[3])):
            if w: U[v][:, y] += w * M[:, x]; U[v][x] += w * M[:, y]
            if wb: r, c = np.flatnonzero(B[:, x]), np.flatnonzero(B[y]); U[v][np.ix_(r, c)] += wb
    def slab(s, v):
        p = s.par; pos = s.pos[v]
        if s.blind: P = np.full((s.n, s.n), p["b0"], np.float32)
        elif s.how == "popular": P = np.minimum(np.outer(pos.sum(1) + .1, pos.sum(0) + .1) / max(pos.sum(), 1), .5).astype(np.float32)
        else:
            up = s.Un[v] + s.Uf[v]; P = (p["prior"] * p["b0"] + up) / (p["prior"] + up + s.No[v])
            if s.points and s.goal is not None:
                for tr in s.traces:
                    if s.grand[s.goal] == tr[1]:
                        for (P_, w, Q_) in tr[0]:
                            if w == v: P[np.ix_(s.kind == P_, s.kind == Q_)] += p["trace"]
        P = np.clip(P, 1e-4, .97) * s.ok[v]; P[s.neg[v]] = 0; P[pos] = 1; return P.astype(np.float32)
    def refresh(s, vs):
        """Recompute these verbs, then the best verb per pair."""
        if s.E is None:
            s.E = np.zeros((s.n, s.n), np.float32); s.bv = np.zeros((s.n, s.n), np.int16)
            for v in range(s.V): s.P[v] = P = s.slab(v); m = P > s.E; s.E[m] = P[m]; s.bv[m] = v
            return
        for v in vs:
            P = s.P[v] = s.slab(v); m = P > s.E; s.E[m] = P[m]; s.bv[m] = v; x, y = np.nonzero((s.bv == v) & (P < s.E))
            if len(x): c = s.P[:, x, y]; s.bv[x, y] = c.argmax(0); s.E[x, y] = c.max(0)
    def guesses(s, goal=None): s.goal = goal; s.E = None; s.refresh(()); return s.P
    def plan(s, a, b):
        p = s.par; E = s.E.copy(); np.fill_diagonal(E, 0); lE = np.log(np.maximum(E, 1e-12)) - p["cost"] * (E < 1); lE[E == 0] = -1e9
        out = lambda path: [(int(x), int(s.bv[x, y]), int(y)) for x, y in zip(path, path[1:])]
        if s.search == "plain":
            D = np.full(s.n, np.inf); D[a] = 0; pr = -np.ones(s.n, int); done = np.zeros(s.n, bool); todo = D.copy()
            for _ in range(s.n):
                x = int(np.argmin(todo))
                if not np.isfinite(todo[x]) or x == b: break
                done[x] = True; todo[x] = np.inf; nd = D[x] - lE[x]; m = (nd < D) & ~done; D[m] = nd[m]; todo[m] = nd[m]; pr[m] = x
            if D[b] > 1e8: return None
            path = [b]
            while path[-1] != a: path.append(int(pr[path[-1]]))
            return out(path[::-1])
        jj = np.arange(s.n); rows = {}; no = s.blind or s.how == "popular"
        def dist(x):                                                            # links out of x that only a distant merge suggested
            if x not in rows: rows[x] = np.zeros(s.n, bool) if no else (s.Un[s.bv[x], x, jj] == 0) & (s.Uf[s.bv[x], x, jj] > 0) & (E[x] < 1)
            return rows[x]
        g = np.zeros(s.n, np.float32); g[b] = 1.; phi = g.copy(); W = E * np.sqrt(E) if p["eta"] == 1.5 else E ** p["eta"]
        for _ in range(3 * s.H): phi = np.minimum(phi + .5 * (-phi + g + .7 * W @ phi), 1.)
        val = p["lam"] * np.log(phi + 1e-12); states = [(0., 0., (a,))]; best = (-1e8, None)
        for _ in range(s.H):
            cand = []
            for l, _, path in states:
                sc = l + lE[path[-1]]; tot = sc + val + p["noise"] * s.rng.gumbel(size=s.n); tot[list(path)] = -1e9; tot[sc < -1e8] = -1e9
                if tot[b] > -1e8 and sc[b] > best[0]: best = (sc[b], path + (b,))
                tot[b] = -1e9
                for y in np.argsort(-tot)[:s.N + 1]:
                    if tot[y] > -1e8: cand.append((sc[y], tot[y], path + (int(y),)))
                if s.distant and s.N > 1:
                    t2 = np.where(dist(path[-1]), tot, -1e9); y = int(t2.argmax())
                    if t2[y] > -1e8: cand.append((sc[y], tot[y], path + (y,)))
            cand.sort(key=lambda c: -c[1]); keep = []; seen = set(); far = next((c for c in cand if dist(c[2][-2])[c[2][-1]]), None) if s.distant and s.N > 1 else None
            for c in ([far] if far else []) + cand:
                if c[2][-1] not in seen and len(keep) < s.N: seen.add(c[2][-1]); keep.append(c)
            states = [c for c in keep if c[0] > best[0]]
            if not states: break
        path = best[1]
        if path is None: path = max(states, key=lambda c: c[1])[2] if states else None
        return None if path is None or len(path) < 2 else out(path)
    def solve(s, a, b, check, budget):
        if not s.learn and len(s.known) > len(s.kn): s.reset()
        s.guesses(b); used = 0
        while True:
            path = s.plan(a, b)
            if path is None: return budget, None
            todo = sorted([l for l in path if s.E[l[0], l[2]] < 1], key=lambda l: s.P[l[1], l[0], l[2]])
            if not todo and path[-1][2] == b: s.save(path); return used, path
            if not todo: return budget, None
            for l in todo:
                if used >= budget: return budget, None
                used += 1; t = check(l)
                if isinstance(t, list):                                         # the check answered "how is x linked to y": the true verbs, or none
                    if t: [s.evidence(l[0], v, l[2], True) for v in t]; s.refresh(t); t = True; continue
                    s.evidence(l[0], l[1], l[2], False); s.neg[:, l[0], l[2]] = True; s.P[:, l[0], l[2]] = 0; s.E[l[0], l[2]] = 0; s.refresh([l[1]]); break
                s.evidence(l[0], l[1], l[2], t); s.refresh([l[1]])
                if not t: break
