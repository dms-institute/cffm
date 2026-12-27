"""Every fact asked in English, through reply(). Odd-numbered questions tune the constants, even-numbered ones are only scored at the end."""
import sys, os, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, re, talk, talk_facts as T
from talk_field import FieldMind, PAR; from talk import Mind, plural, sp
ref = Mind(0); K = [k for k in ref.kinds if k not in T.NEVER]; V = T.VERBS; rng = np.random.default_rng(3); pl = lambda k: plural(k)
true = lambda a, v, b: any(f[0] in ref.up(a) and f[1] == v and T.SAME.get(b, b) in [T.SAME.get(x, x) for x in ref.up(f[2])] for f in ref.facts)
Q = []
for a, v, b in ref.facts: Q += [("what does", f"what do {pl(a)} {V[v][1]}?", (a, v, None)), ("what Vs", f"what {V[v][0]} {pl(b)}?", (None, v, b)), ("yes", f"do {pl(a)} {V[v][1]} {pl(b)}?", (a, v, b))]
kids = [(k, f) for k in K for f in ref.facts if f[0] in ref.up(k)[1:]]
for i in rng.permutation(len(kids))[:80]: k, (a, v, b) = kids[i]; Q += [("inherited yes", f"do {pl(k)} {V[v][1]} {pl(b)}?", (k, v, b))]
while sum(q[0] == "false" for q in Q) < 120:
    a, v, b = K[rng.integers(len(K))], list(V)[rng.integers(len(V))], K[rng.integers(len(K))]
    if a != b and ref.check(ref.fel(a, v, b)) is None and not true(a, v, b): Q.append(("false", f"do {pl(a)} {V[v][1]} {pl(b)}?", False))
while sum(q[0] == "route" for q in Q) < 80:
    a, b = K[rng.integers(len(K))], K[rng.integers(len(K))]
    if a != b and (r := ref.route(a, b)) and len(r) > 1: Q.append(("route", f"how are {pl(a)} related to {pl(b)}?", (a, b)))
Q = [Q[i] for i in rng.permutation(len(Q))]; DEV, TEST = Q[1::2], Q[::2]
def ok(M, kind, want, r):
    if kind in ("yes", "inherited yes"): return r.startswith("Yes")
    if kind == "false": return not r.startswith("Yes")
    if kind == "route": return "can't find" not in r
    a, v, b = want; said = r.split(".")[0] if "don't know" not in r else ""; return any(M.english(f) in said for f in ref.facts if f[1] == v and (a is None or f[0] in ref.up(a)) and (b is None or T.SAME.get(b, b) in [T.SAME.get(x, x) for x in ref.up(f[2])]))
def fresh(M):
    if isinstance(M, FieldMind): M.res = {}; M._tire = {}; M.key and M.u.fill(0)
    else: M.fatigue[:] = 0; M.trace[:] = 0
    M.said, M.last = [], None
def score(M, QS):
    out = {}
    for kind, q, want in QS: fresh(M); out.setdefault(kind, []).append(ok(M, kind, want, M.reply(q)))
    d = {k: round(float(np.mean(v)), 3) for k, v in sorted(out.items())}; d["mean"] = round(float(np.mean(list(d.values()))), 3); return d
def clean(M, QS):
    """How clean the settled field itself is: take relations from brightest down until the answer can be read. (relations the answer needs) / (relations taken). 1 = the answer is exactly the brightest thing."""
    out, lits = {}, []
    for kind, _, want in QS:
        if kind == "false": continue
        fresh(M); rt = kind == "route"; w = M.think(about=want) if rt else M.think(*want); o = np.argsort(-w); o = [i for i in o if w[i] > .05 * w.max()]; lits.append(int((w > M.par["tau"] * w.max()).sum()))
        def got(L):
            if rt: r = M.join(*want, L); return len(r) if r else 0
            c = M.chains(*want, L); return min(map(len, c)) if c else 0
        need = got(M.R); lo, hi = 0, len(o)
        if not got([M.R[i] for i in o]): out.setdefault(kind, []).append(0.); continue
        while hi - lo > 1: mid = (lo + hi) // 2; lo, hi = (lo, mid) if got([M.R[i] for i in o[:mid]]) else (mid, hi)
        out.setdefault(kind, []).append(need / hi)
    d = {k: round(float(np.mean(v)), 3) for k, v in sorted(out.items())}; d["mean"] = round(float(np.mean(list(d.values()))), 3); d["lit"] = float(np.mean(lits)); return d
def tune(kw, n, seed=0):
    rng = np.random.default_rng(seed); M = FieldMind(0, **kw); best = (-1, {})
    for i in range(n):
        base = dict(PAR, **best[1]); par = {} if i == 0 else {k: float(np.clip(v * np.exp(rng.normal(0, .5)), 0, 9 if k != "D" else .4)) for k, v in base.items()}
        M.par = dict(PAR, **par); s = clean(M, DEV[:150])["mean"]
        if s > best[0]: best = (s, par)
    par = dict(PAR, **best[1]); ts = []
    for tau in (.8, .7, .6, .5, .4, .3, .2): M.par = dict(par, tau=tau); ts.append((score(M, DEV)["mean"], tau))
    return dict(par, tau=max(ts)[1])
CONDS = {"field + rcd": {}, "field, no rcd": dict(use_rcd=False), "rcd, no 3d field": dict(space=False), "neither": dict(space=False, use_rcd=False), "field + rcd, scrambled places": dict(scramble=True)}
def job(a):
    name, sd, n = a; kw = CONDS[name]; par = tune(kw, n, sd); M = FieldMind(0, par=par, **kw); return name, sd, dict(par=par, dev=clean(M, DEV), test=clean(M, TEST), replies=score(M, TEST))
if __name__ == "__main__":
    from multiprocessing import Pool
    n = int(sys.argv[1]); t = time.time(); res = {}
    old = json.load(open("results_field_loose.json"))
    for c in CONDS: print("earlier loose tuning", c, clean(FieldMind(0, par=old[c]["par"], **CONDS[c]), TEST), flush=True)
    with Pool(4) as p:
        for name, sd, r in p.imap_unordered(job, [(c, sd, n) for sd in range(3) for c in CONDS]): res[f"{name} | {sd}"] = r; print(name, sd, "\n   clean  ", r["test"], "\n   replies", r["replies"], "tau", r["par"]["tau"], round(time.time() - t), "s", flush=True)
    json.dump(res, open("results_field.json", "w"), indent=1)
