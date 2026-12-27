"""Can the merge guesses find real FEL facts that were hidden? Same folds, partners and scoring as test_new.py; the hidden link's subject (or object) and verb are given, as there. Fixed before the first run, default settings (no tuning). RCD looks 1 merge ahead here: 2 ahead takes about 5 minutes per graph and 100 graphs are needed; that run was stopped unfinished.
Main: merges + points, by MRR, against word overlap and against PageRank. Also with open-futures RCD (k = 1), shuffled RCD, near merges only."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, talk, talk_facts as T, test_new as tn; from loop import Loop
M = talk.Mind(0); K = list(M.kinds); n = len(K); ix = {k: i for i, k in enumerate(K)}; up = {k: set(M.up(k)) | {"object"} for k in K}; facts = list(M.facts); links = [(ix[a], ix[b], v) for a, v, b in facts]; fixed = [(ix[k], ix[p]) for k, (p, _) in M.kinds.items() if p != "object"]; V = list(T.VERBS)
typ = {v: [np.array([T.VERBS[v][s] in up[k] for k in K]) for s in (3, 4)] for v in V}; typed = lambda l, end: typ[l[2]][1 - end]; ok = np.stack([np.outer(*typ[v]) for v in V] + [np.zeros((n, n), bool)])
par = {k: M.kinds[k][0] for k in K}; code = {k: i for i, k in enumerate(["object"] + K)}; kind = [code[par[k]] for k in K]; grand = [code[par.get(par[k], "object")] for k in K]
txt = [k.replace("_", " ") + " " + (M.rec[r]["text"] if r in M.rec else "") for k, (p, r) in M.kinds.items()]
VS = {"merges + points": dict(rcd_kind=None), "near merges only": dict(rcd_kind=None, distant=False, points=False), "merges + points + futures": dict(rcd_kind="futures", ahead=1, par=dict(k=1.)), "merges + points + shuffled": dict(rcd_kind="shuffled", ahead=1, par=dict(k=1.)), "merges + points + 1/relations": dict(rcd_kind="relations", par=dict(k=1.))}   # last one added after the first run
if "norcd" in sys.argv: VS = {k: v for k, v in VS.items() if v["rcd_kind"] is None}
def extra(H):
    out = {}; pos = np.zeros((len(V) + 1, n, n))
    for l in links:
        if l not in H: pos[V.index(l[2]), l[0], l[1]] = 1
    for a, b in fixed: pos[-1, a, b] = 1
    for nm, kw in VS.items():
        m = Loop(kind, grand, ok, pos, **kw); P = m.guesses(); out[nm] = {}
        for l in H: v = V.index(l[2]); out[nm][l, 0] = P[v, l[0]].copy(); out[nm][l, 1] = P[v, :, l[1]].copy()
    return out
r, al, ke = tn.evaluate(n, links, fixed, tn.words(txt), 5, typed, extra); print(len(set(ke)), "hidden facts")
for k in sorted(r, key=lambda k: -(1 / r[k]).mean()): print(f"  {k:28s} MRR {(1/r[k]).mean():.3f}  top 1 {(r[k] < 1.75).mean():.3f}  top 10 {(r[k] <= 10.5).mean():.3f}")
rng = np.random.default_rng(0); ks = np.unique(ke)
for a, b in [("merges + points", "word overlap"), ("merges + points", "random walk (PageRank)"), ("merges + points", "random"), ("merges + points + futures", "merges + points"), ("merges + points + futures", "merges + points + shuffled"), ("merges + points", "near merges only"), ("merges + points + 1/relations", "merges + points"), ("merges + points + futures", "merges + points + 1/relations")]:
    if a not in r or b not in r: continue
    d = 1 / r[a] - 1 / r[b]; per = np.array([d[ke == k].mean() for k in ks]); bs = [per[rng.integers(len(per), size=len(per))].mean() for _ in range(4000)]; print(f"  {a} minus {b}: {per.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
