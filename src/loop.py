"""Thinking that changes the graph (David's reasoning and creativity). State = graph + temporary links + goal.
Propose (creativity): a temporary MERGE, "x behaves like u", gives x the relations of u as guesses. Near: same kind. Distant: across kinds. Up a level and down again: a kind-level point (kind P --v--> kind Q) stands for every link below it.
   RCD guides which merges are tried: weight e^(k * change in log RCD of x if x and u became one). RCD = open futures by FEL-allowed merges (futures_typed.cpp), 2 merges ahead.
Test (reasoning): activity flows back from the goal through real and guessed links (a linear flow on the state of all concepts); states move up it, several steps ahead, before anything is checked.
Keep: the N best states (working memory); one place is reserved for a state reached by a distant link; states at entities with more open futures (RCD) can be preferred.
Check: only guessed links on the chosen path are checked, least likely first; the checker is outside this file. True ones stay, false ones are remembered.
Learn: a solved path is saved as one reusable trace over kinds (intuition)."""
import numpy as np, ctypes, os
LIB = None
def rcd(A, kind, v, p, D=2):
    global LIB
    if LIB is None:
        LIB = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "futures_typed.so"))
    n = len(A); w = np.zeros((n, 128), np.uint8); w[:, :n] = A > 0; b = np.packbits(w, axis=1, bitorder="little").view(np.uint64); lo, hi = b[:, 0].copy(), b[:, 1].copy()
    k = np.asarray(kind, np.int32).copy(); v = np.asarray(v, np.int32).copy(); p = np.asarray(p, np.int32).copy(); o = np.zeros(len(v)); P = ctypes.c_void_p; LIB.rcd_all(n, lo.ctypes.data_as(P), hi.ctypes.data_as(P), k.ctypes.data_as(P), len(v), v.ctypes.data_as(P), p.ctypes.data_as(P), D, o.ctypes.data_as(P)); return o
BASE = dict(near=1., far=.2, point=.5, top=.05, prior=1., b0=.03, trace=.1, eta=1.5, lam=.5, cost=.3, noise=.1, N=5, k=0., open=0.)
class Loop:
    H = 7
    def __init__(s, kind, grand, allowed, pos, par=None, rcd_kind="futures", ahead=2, distant=True, points=True, memory=True, learn=True, search="flow", blind=False, seed=0):
        s.kind, s.grand, s.ok = np.asarray(kind), np.asarray(grand), allowed; s.n = len(kind); s.pos = pos.astype(float).copy(); s.neg = np.zeros_like(s.pos); s.pos0 = s.pos.copy(); s.par = dict(BASE, **(par or {}))
        s.ahead = ahead; s.rk, s.distant, s.points, s.learn, s.search, s.blind = rcd_kind, distant, points, learn, search, blind; s.traces = []; s.fresh = True; s.E = None; s.rng = np.random.default_rng(seed); s.N = max(1, int(s.par["N"])) if memory else 1; s.cache = None
        S = s.kind[:, None] == s.kind[None]; Gd = s.grand[:, None] == s.grand[None]; I = np.eye(s.n) > 0; s.S, s.near, s.far, s.Gd = S * 1., (S & ~I) * 1., (Gd & ~S) * 1., Gd * 1.; s.pairs = np.argwhere(Gd & ~I)
    def guide(s):
        """How willing each x is to be merged with each u, and how open each entity's futures are."""
        p = s.par; A = (s.pos.sum(0) > 0); A = A | A.T; A &= ~np.eye(s.n, dtype=bool); sig = hash(A.tobytes())
        if s.rk is None or (p["k"] == 0 and p["open"] == 0): return s.near, s.far, np.zeros(s.n)
        if s.cache is None or (s.fresh and s.cache[0] != sig):
            f = (lambda v, u: rcd(A, s.kind, v, u, s.ahead))
            if s.rk == "relations": d = A.sum(1); f = lambda v, u: np.array([(1. / max((A[a] | A[b]).sum() - A[a, b] * 2, 1) if b >= 0 else 1. / max(d[a], 1)) for a, b in zip(v, u)])
            one = np.log(f(np.arange(s.n), -np.ones(s.n, int)) + .1); two = np.log(f(s.pairs[:, 0], s.pairs[:, 1]) + .1); D = np.zeros((s.n, s.n)); D[s.pairs[:, 0], s.pairs[:, 1]] = two - one[s.pairs[:, 0]]
            if s.rk == "shuffled": r = np.random.default_rng(sig % 2**32); q = r.permutation(len(s.pairs)); D[s.pairs[:, 0], s.pairs[:, 1]] = D[s.pairs[q, 0], s.pairs[q, 1]]; one = r.permutation(one)
            s.cache = (sig, D, (one - one.mean()) / (one.std() + 1e-9))
        s.fresh = False; _, D, o = s.cache; W = np.exp(np.clip(p["k"] * D, -4, 4)); out = []
        for M in (s.near, s.far): w = W * M; out.append(w * M.sum(1, keepdims=True) / np.maximum(w.sum(1, keepdims=True), 1e-9))
        return out[0], out[1], o
    def guesses(s, goal=None):
        """Chance of every possible link: from merges and kind-level points. Also which guesses only a distant merge could have made."""
        p = s.par
        if s.E is None or s.fresh:                                              # RCD guidance is refreshed once per question; single checks update the evidence in place
            s.nf = s.guide(); s.fresh = False; near, far, _ = s.nf; ev = lambda X: [near @ X + X @ near.T, far @ X + X @ far.T, s.S @ X @ s.S, s.Gd @ X @ s.Gd]; s.E = [ev(s.pos), ev(s.neg)]
        s.o = s.nf[2]; a = [p["near"], p["far"] * s.distant, p["point"] * s.points, p["top"] * s.points * s.distant]
        if s.blind: P = np.full(s.pos.shape, p["b0"]); s.dist = P < 0
        else:
            Ep, En = s.E; up = sum(w * e for w, e in zip(a, Ep)); un = sum(w * e for w, e in zip(a, En)); P = (p["prior"] * p["b0"] + up) / (p["prior"] + up + un); s.dist = (a[0] * Ep[0] + a[2] * Ep[2] == 0) & (a[1] * Ep[1] + a[3] * Ep[3] > 0)
            if s.points and goal is not None:
                for tr in s.traces:
                    if s.grand[goal] == tr[1]:
                        for (P_, v, Q_) in tr[0]: P[v] += p["trace"] * np.outer(s.kind == P_, s.kind == Q_)
        P = np.clip(P, 1e-4, .97) * s.ok; P[s.neg > 0] = 0; P[s.pos > 0] = 1; return P
    def plan(s, a, b):
        p = s.par; P = s.P = s.guesses(b); v = P.argmax(0); E = P.max(0); np.fill_diagonal(E, 0); lE = np.log(np.maximum(E, 1e-12)) - p["cost"] * (E < 1); lE[E == 0] = -1e9; dist = np.take_along_axis(s.dist, v[None], 0)[0] & (E < 1)
        if s.search == "plain":                                                 # Dijkstra on the same guesses
            D = np.full(s.n, np.inf); D[a] = 0; pr = -np.ones(s.n, int); done = np.zeros(s.n, bool)
            for _ in range(s.n):
                x = int(np.argmin(np.where(done, np.inf, D)))
                if done[x] or not np.isfinite(D[x]) or x == b: break
                done[x] = True; nd = D[x] - lE[x]; m = nd < D; D[m] = nd[m]; pr[m] = x
            if D[b] > 1e8: return None
            path = [b]
            while path[-1] != a: path.append(int(pr[path[-1]]))
            path = path[::-1]; return [(x, int(v[x, y]), y) for x, y in zip(path, path[1:])]
        g = np.zeros(s.n); g[b] = 1.; phi = g.copy(); W = E ** p["eta"]
        for _ in range(3 * s.H): phi = np.minimum(phi + .5 * (-phi + g + .7 * W @ phi), 1.)   # the flow back from the goal
        s.phi = phi; val = p["lam"] * np.log(phi + 1e-12) + p["open"] * s.o; states = [(0., 0., (a,))]; best = (-1e8, None)
        for _ in range(s.H):
            cand = []
            for l, _, path in states:
                sc = l + lE[path[-1]]; tot = sc + val + p["noise"] * s.rng.gumbel(size=s.n); tot[list(path)] = -1e9; tot[sc < -1e8] = -1e9
                if tot[b] > -1e8 and sc[b] > best[0]: best = (sc[b], path + (b,))
                tot[b] = -1e9
                for y in np.argsort(-tot)[:s.N + 1]:
                    if tot[y] > -1e8: cand.append((sc[y], tot[y], path + (int(y),)))
                if s.distant and s.N > 1:
                    t2 = np.where(dist[path[-1]], tot, -1e9); y = int(t2.argmax())
                    if t2[y] > -1e8: cand.append((sc[y], tot[y], path + (y,)))
            cand.sort(key=lambda c: -c[1]); keep = []; seen = set()
            far = next((c for c in cand if dist[c[2][-2], c[2][-1]]), None) if s.distant and s.N > 1 else None
            for c in ([far] if far else []) + cand:
                if c[2][-1] not in seen and len(keep) < s.N: seen.add(c[2][-1]); keep.append(c)
            states = [c for c in keep if c[0] > best[0]]
            if not states: break
        path = best[1]
        if path is None: path = max(states, key=lambda c: c[1])[2] if states else None
        return None if path is None or len(path) < 2 else [(x, int(v[x, y]), y) for x, y in zip(path, path[1:])]
    def heard(s, l, true):
        x, v, y = l; X = s.pos if true else s.neg
        if X[v, x, y]: return
        X[v, x, y] = 1
        if s.E is not None:
            E = s.E[0 if true else 1]; near, far, _ = s.nf
            for i, M in ((0, near), (1, far)): E[i][v][:, y] += M[:, x]; E[i][v][x] += M[:, y]
            E[2][v] += np.outer(s.S[:, x], s.S[y]); E[3][v] += np.outer(s.Gd[:, x], s.Gd[y])
    def save(s, path): s.traces.append(([(s.kind[x], v, s.kind[y]) for x, v, y in path], s.grand[path[-1][2]])); s.traces = s.traces[-20:]
    def solve(s, a, b, check, budget):
        """Returns checks used and the path (None if the budget ran out)."""
        if not s.learn: s.pos = s.pos0.copy(); s.neg[:] = 0; s.traces = []; s.E = None
        s.fresh = True; used = 0; s.steps = []
        while True:
            path = s.plan(a, b); P = s.P
            if path is None: return budget, None
            todo = sorted([l for l in path if s.pos[l[1], l[0], l[2]] == 0], key=lambda l: P[l[1], l[0], l[2]])
            if not todo and path[-1][2] == b: s.save(path); return used, path
            if not todo: s.neg_dead = path; return budget, None
            for l in todo:
                if used >= budget: return budget, None
                used += 1; t = check(l); s.heard(l, t); s.steps.append((l, t))
                if not t: break
