"""The talker answering with a 3D field and RCD instead of a lookup.
Space: a G^3 block of voltage u. Every concept and every known relation is a small ball of tissue in it; a relation's ball sits between its two concepts, positions minimise wire length.
Flow:  du/dt = -u + D lap(u) + P'(question + synapses + lam * dRCD/dw - inhibition - fatigue).   State space = all voltages; a thought is a trajectory in it.
RCD of the active state: a_i = concept activity, A = relation activity (either direction). RCD = sum_{i!=j} a_i a_j [A^2/2! + ... + A^5/5!]_ij / sum_{i!=j} a_i a_j A_ij. The flow climbs its gradient.
The answer is read off whichever relation balls are lit at the end. Each question starts from rest: leftover activity, amplified by RCD, hijacked the next thought. A copy of the last settled concept activity is kept as the memory that "it" and "more" refer to."""
import numpy as np, talk, talk_facts as T
from talk import Mind, plural, sp, cap
PAR = {'D': 0.0533, 'lam': 1.6505, 'syn': 0.4882, 'back': 0.1506, 'verb': 3.6705, 'inh': 1.222, 'down': 0.6518, 'tau': 0.2, 'eps': 0.1168}  # tuned by test_field.py, run 'field + rcd | 2' (best on the tuning questions)
class FieldMind(Mind):
    G, SIG, STEPS, DT = 22, 1.0, 40, .3
    def __init__(s, seed=0, space=True, use_rcd=True, scramble=False, par=None):
        s.space, s.scramble, s.par, s.key, s.res = space, scramble, dict(PAR, **(par or {})), None, {}; super().__init__(seed, use_rcd=use_rcd)
    # --- the tissue
    def tissue(s):
        key = (len(s.kinds), len(s.facts))
        if key == s.key: return
        s.key = key; s.C = [k for k in s.kinds]; ix = {k: i for i, k in enumerate(s.C)}; s.R = list(s.facts) + [(k, "isa", p) for k, (p, _) in s.kinds.items() if p != "object"]
        s.R = [r for r in s.R if r[0] in ix and r[2] in ix or r[0] == "object"]; s.R = [r for r in s.R if r[0] in ix and r[2] in ix]; n, m = len(s.C), len(s.R); s.ix = ix
        s.a = np.array([ix[r[0]] for r in s.R]); s.b = np.array([ix[r[2]] for r in s.R]); s.isa = np.array([r[1] == "isa" for r in s.R]); s.vb = np.array([r[1] for r in s.R])
        rng = np.random.default_rng(1); x = rng.uniform(-1, 1, (n + m, 3)); e = np.concatenate([np.stack([s.a, n + np.arange(m)], 1), np.stack([s.b, n + np.arange(m)], 1)])
        for t in range(300):                                                    # wires pull, balls keep apart
            d = x[:, None] - x[None]; r2 = (d ** 2).sum(-1) + 1e-3; f = (d / r2[..., None] ** 1.5 * .004).sum(1); w = x[e[:, 0]] - x[e[:, 1]]; np.add.at(f, e[:, 0], -w); np.add.at(f, e[:, 1], w); x += np.clip(.1 * f, -.1, .1)
        x = (np.argsort(np.argsort(x, 0), 0) + .5) / len(x) * (s.G - 3) + 1      # even out the density
        if s.scramble: x = x[rng.permutation(len(x))]
        s.x = x; g = np.stack(np.meshgrid(*[np.arange(s.G)] * 3, indexing="ij"), -1).reshape(-1, 3); s.P = np.exp(-((g[None] - x[:, None]) ** 2).sum(-1) / (2 * s.SIG ** 2)).astype(np.float32); s.P[s.P < .02] = 0
        s.P /= s.P.max(1, keepdims=True); s.nrm = (s.P ** 2).sum(1); K = int((s.P > 0).sum(1).max()); s.vx = np.argsort(-s.P, 1)[:, :K]; s.pv = np.take_along_axis(s.P, s.vx, 1); s.n = n; s.u = np.zeros(s.G ** 3, np.float32) if s.space else np.zeros(n + m, np.float32)
        z = np.array([s.res.get(k, 0.) for k in s.C + s.R], np.float32); s.u = s.P.T @ z if s.space else z
    def lap(s, u):
        v = np.pad(u.reshape([s.G] * 3), 1, mode="edge"); return (v[2:, 1:-1, 1:-1] + v[:-2, 1:-1, 1:-1] + v[1:-1, 2:, 1:-1] + v[1:-1, :-2, 1:-1] + v[1:-1, 1:-1, 2:] + v[1:-1, 1:-1, :-2] - 6 * v[1:-1, 1:-1, 1:-1]).ravel()
    def read_out(s): r = np.clip(s.u, 0, 1); return ((s.pv * r[s.vx]).sum(1) / s.nrm if s.space else r).astype(float)
    def grad_rcd(s, c, w):
        A = np.zeros((s.n, s.n)); np.add.at(A, (s.a, s.b), w); A = A + A.T; on = np.where(c > .03)[0]; c2 = c[on] ** 2; v = [c]; B = [np.eye(s.n)[on]]
        for _ in range(5): v.append(A @ v[-1]); B.append(B[-1] @ A)
        ind = 0.; g = np.zeros(len(s.R)); f = 1.; q = c[s.a] * c[s.b]                      # B[k] = rows of A^k for the active concepts; subtracts walks that end where they began
        for L in range(2, 6):
            f *= L; ind += (c @ v[L] - c2 @ B[L][np.arange(len(on)), on]) / f
            for k in range(L): j = L - 1 - k; g += (v[k][s.a] * v[j][s.b] + v[k][s.b] * v[j][s.a] - c2 @ (B[k][:, s.a] * B[j][:, s.b] + B[k][:, s.b] * B[j][:, s.a])) / f
        dr = 2 * (q * w).sum() + .05; return g / dr - 2 * ind / dr ** 2 * q, ind / dr
    def grad_pair(s, i, j, w):
        """RCD of the relation between two concepts: weighted indirect routes from i to j (each 1/L!) over the direct one."""
        A = np.zeros((s.n, s.n)); np.add.at(A, (s.a, s.b), w); A = A + A.T; x, y = [np.eye(s.n)[i]], [np.eye(s.n)[j]]
        for _ in range(7): x.append(A @ x[-1]); y.append(A @ y[-1])
        g = np.zeros(len(s.R)); ind = 0.; f = 1.; q = ((s.a == i) & (s.b == j)) | ((s.a == j) & (s.b == i))
        for L in range(2, 8):
            f *= L; ind += x[L][j] / f
            for k in range(L): g += (x[k][s.a] * y[L - 1 - k][s.b] + x[k][s.b] * y[L - 1 - k][s.a]) / f
        dr = (q * w).sum() + .05; return g / dr - ind / dr ** 2 * q, ind / dr
    # --- one thought
    def think(s, sub=None, verb=None, obj=None, about=()):
        """Question current goes to concept balls and, for a verb, to all relations of that verb. sub/obj say which end of a relation the concept should sit on. Returns relation activities."""
        s.tissue(); p = s.par; I = np.zeros(s.n)
        for k in (sub, obj, *about):
            if k: I[s.ix[k]] = 1.
        tired = np.array([s.tire.get(r, 0.) for r in s.R]); hit = (s.vb == verb) if verb else np.zeros(len(s.R), bool); s.u = s.u * 0; s.path = []
        fa = .3 if (obj and not sub and not about) else 1.; fb = .3 if (sub and not obj and not about) else 1.
        for _ in range(s.STEPS):
            z = s.read_out(); c, w = np.minimum(z[:s.n], 1.), np.minimum(z[s.n:], 1.); hc = np.zeros(s.n); np.add.at(hc, s.b, w * np.where(s.isa, 1., .6)); np.add.at(hc, s.a, w * np.where(s.isa, p["down"], .6)); hc = 1.6 * I + p["back"] * np.tanh(hc)
            ca, cb = c[s.a], c[s.b]; hr = p["syn"] * np.where(s.isa, ca + p["down"] * cb, fa * ca + fb * cb) * (1 + p["verb"] * hit) / 1.5
            g, val = s.grad_pair(*np.where(I > 0)[0], w + p["eps"]) if I.sum() == 2 else s.grad_rcd(c, w + p["eps"]); s.path.append(val)
            if s.use_rcd: hr = hr + p["lam"] * g / (np.abs(g).max() + 1e-9)
            hr = hr - p["inh"] * (w.sum() / 4) ** .5 - .6 * tired; h = np.concatenate([hc - .15, hr - .15]).astype(np.float32)
            s.u = s.u + s.DT * (-s.u + (p["D"] * s.lap(s.u) if s.space else 0) + (np.bincount(s.vx.ravel(), (s.pv * h[:, None]).ravel(), minlength=s.G ** 3).astype(np.float32) if s.space else h)); s.u = np.clip(s.u, -1, 1.5)
        z = s.read_out(); s.res = dict(zip(s.C + s.R, z)); s.res.update({k: 0. for k in s.R}); w = z[s.n:]; s.w = w; return w
    def lit(s, w): m = w.max(); return [s.R[i] for i in np.argsort(-w) if m > .05 and w[i] > s.par["tau"] * m]
    @property
    def tire(s): return s.__dict__.setdefault("_tire", {})
    @staticmethod
    def climb(a, L):
        """Chains from a through kind-relations that are lit."""
        out = {a: []}; go = [a]
        for k in go:
            for r in L:
                if r[1] == "isa" and r[0] == k and r[2] not in out: out[r[2]] = out[k] + [r]; go.append(r[2])
        return out
    # --- the talker's questions, answered by the field
    def it(s):
        c = [k for k in s.C if k in s.kinds] if s.key else []; v = [s.res.get(k, 0.) for k in c]; return c[int(np.argmax(v))] if c and max(v) > .1 else None
    def hear(s, *ks): pass
    def nearest(s, text): return None
    def tell(s, rs):
        rs = list(dict.fromkeys(rs))
        for r in rs: s.tire[r] = s.tire.get(r, 0.) + 1.
        return s.say(rs)
    def reply(s, text):
        for k in s.tire: s.tire[k] *= .7
        return super().reply(text)
    def chains(s, a, v, b, L):
        up = s.climb(a, L) if a else None; out = []
        for r in L:
            if r[1] != v or (a and r[0] not in up): continue
            if b and r[2] != b and T.SAME.get(b, b) != T.SAME.get(r[2], r[2]) and b not in s.climb(r[2], L): continue
            out.append((up[r[0]] if a else []) + [r])
        return out
    def find(s, a=None, v=None, b=None):
        L = s.lit(s.think(a, v, b)); return [s.facts.index(r) for c in (s.chains(a, v, b, L) if v else [[r] for r in L if r[1] != "isa" and (not a or r[0] in s.climb(a, L))]) for r in c[-1:] if r in s.facts]
    def answer(s, a, v, b):
        L = s.lit(s.think(a, v, b)); ch = s.chains(a, v, b, L)
        if ch: return s.tell([r for c in ch[:4] for r in c])
        k = a or b; q = f"{plural(a)} {T.VERBS[v][1]}" if a else f"{T.VERBS[v][0]} {plural(b)}"; near = [r for r in L if k in (r[0], r[2])][:2]; return f"I don't know what {q}." + (" What lit up: " + s.tell(near) if near else "")
    def yes(s, f):
        a, v, b = f
        if a in T.NEVER: return "No. " + s.quote(T.NEVER[a][1])
        if a == b and v == "isa": return "Yes, that's the same word."
        e = v != "isa" and s.check(s.fel(a, v, b))
        if e: return f"That doesn't make sense in FEL: {e}"
        L = s.lit(s.think(a, None if v == "isa" else v, b)); 
        if v == "isa":
            up = s.climb(a, L)
            if b in up: return "Yes. " + s.tell(up[b])
        else:
            ch = s.chains(a, v, b, L)
            if ch: return "Yes. " + s.tell(ch[0])
        r = s.join(a, b, L); return "Nothing I know adds up to that." + (" The link that lit up: " + s.tell(r) if r and len(r) <= 3 else "")
    @staticmethod
    def join(a, b, L):
        """Put the lit relations in speaking order from a to b; None if what is lit does not connect them."""
        seen = {a: []}; go = [a]
        for k in go:
            for r in L:
                for x, y in ((r[0], r[2]), (r[2], r[0])):
                    if x == k and y not in seen: seen[y] = seen[k] + [r]; go.append(y)
        return seen.get(b)
    def route(s, a, b, avoid=None): return s.join(a, b, s.lit(s.think(about=(a, b))))
    def say(s, fs): return super().say(fs) if fs else ""
    def define(s, k):
        if k in T.NEVER: return s.quote(T.NEVER[k][1])
        r = s.open(k, 3); return r or f"Nothing lights up for {plural(k)}."
    def open(s, k, n=1, skip=None):
        w = s.think(about=(k,)); L = [r for r in s.lit(w) if s.tire.get(r, 0) < .3]; near = {k} | set(s.climb(k, L)); fs = [r for r in L if r[0] in near or r[2] == k][:n]; out = s.tell(fs) if fs else ""; s.last = fs[0] if fs else s.last; return out
    def why(s, f):
        a, v, b = f; c = s.src.get(f) or T.KINDS.get(a, (0, 0))[1]; keep = s.res; s.tire[f] = 3.; r = s.join(a, b, [x for x in s.lit(s.think(about=(a, b))) if x != f]); s.tire[f] = 1.; s.res = keep
        out = "Because " + s.tell(r) if r and len(r) <= 4 else ""; rec = s.quote(c, "The record behind it: ") if c in s.rec else "You told me that." if f in s.taught else ""; s.last = f; return (out + " " + rec).strip() or "I have nothing under that."
