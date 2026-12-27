"""The loop on a much larger part of the DMST world model (FC_FACTS=big). Plan fixed before the first full run; default settings, no tuning.
Only facts written in the graph count as true. A guess that is true but not written counts as wrong, so scores are a lower limit and are for comparing methods.
RCD: 1 merge ahead, open futures on this graph are nearly the same as 1/relations (t_fut.py: r = .99), so 1/relations stands in for it; k = 1. 2 ahead is too slow here for every pair.
python test_big.py hidden: hide 10% of the facts, 10 folds, every fact hidden once; one end and the verb are given; rank of the true other end (MRR, top 10). Main: merges + points against PageRank.
    Word overlap uses the records' own text; the text often is the very record the hidden fact came from, so it is also scored on facts whose record is not the text of either end.
python test_big.py paths SPLIT: hide 30% of the facts. 16 puzzles per split: get from a to b along true links (facts forward, kind links upward); shortest true path 2-5 links; no path without a hidden fact. A check asks "is x directly linked to y, and how?". Budget BUDGET checks per puzzle; learning runs through the split.
    (Changed after a pilot on split 1000, before any scored run: a check first asked about one exact verb; 0 of 1,800 guesses were right in every version, so nothing could be compared.)
    Main: loop against plain search with the same guesses, in checks (unsolved = budget) and share solved; loop against no memory, no learning, no distant merges; 1/relations against shuffled. Bootstrap over puzzles.
python test_big.py merge: puts the path results together."""
import os, sys, json, time; os.environ["FC_FACTS"] = "big"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, talk_facts as T; from loop_big import BigLoop
BUDGET = 100; NP = 16; K = list(T.KINDS); n = len(K); ix = {k: i for i, k in enumerate(K)}; V = list(T.VERBS); vi = {v: i for i, v in enumerate(V)}
def up(k):
    o = [k]
    while k in T.KINDS: k = T.KINDS[k][0]; o.append(k)
    return o
U = {k: set(up(k)) | {"object"} for k in K}; links = sorted({(ix[a], ix[b], v) for a, v, b, _ in T.FACTS if v != "isa" and a != b}); fixed = [(ix[k], ix[p]) for k, (p, _) in T.KINDS.items() if p != "object"]
typ = {v: [np.array([T.VERBS[v][s] in U[k] for k in K]) for s in (3, 4)] for v in V}; ok = np.stack([np.outer(*typ[v]) & ~np.eye(n, dtype=bool) for v in V] + [np.zeros((n, n), bool)])
par = {k: T.KINDS[k][0] for k in K}; code = {k: i for i, k in enumerate(["object"] + K)}; kind = [code[par[k]] for k in K]; grand = [code[par.get(par[k], "object")] for k in K]
def graph(ls):
    p = np.zeros((len(V) + 1, n, n), bool)
    for a, b, v in ls: p[vi[v], a, b] = True
    for a, b in fixed: p[-1, a, b] = True
    return p
R1 = dict(rcd_kind="relations", par=dict(k=1.)); RS = dict(rcd_kind="shuffled", par=dict(k=1.))
def ci(d, seed=0): r = np.random.default_rng(seed); b = d[r.integers(len(d), size=(4000, len(d)))].mean(1); return f"{d.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
def hidden():
    import talk, test_new as tn; M = talk.Mind(0); txt = [k.replace("_", " ") + " " + (M.rec[r]["text"] if r in M.rec else "") for k, (p, r) in T.KINDS.items()]; t0 = time.time()
    VS = {"merges + points": {}, "near merges only": dict(distant=False, points=False), "merges + points + 1/relations": R1, "merges + points + shuffled": RS}
    def extra(H):
        out = {}; pos = graph([l for l in links if l not in H])
        for nm, kw in list(VS.items()) + [("same verb often (popularity)", dict(guess="popular"))]:
            m = BigLoop(kind, grand, ok, pos, **kw); out[nm] = {}
            for v in {l[2] for l in H}:
                P = m.slab(vi[v])
                for l in H:
                    if l[2] == v: out[nm][l, 0] = P[l[0]].copy(); out[nm][l, 1] = P[:, l[1]].copy()
            del m
        print(f"  fold done {time.time()-t0:.0f}s", flush=True); return out
    r, al, ke = tn.evaluate(n, links, fixed, tn.words(txt), 1, lambda l, e: typ[l[2]][1 - e], extra); src = {(ix[a], ix[b], v): c for a, v, b, c in T.FACTS}; clean = np.array([all(T.KINDS[K[x]][1] != src[tn.HID[k]] for x in tn.HID[k][:2]) for k in ke]); print(n, "concepts,", len(links), "facts,", len(set(ke)), "hidden once,", len(set(ke[clean])), "whose record is not the text of either end")
    np.savez("results_big_hidden.npz", key=ke, clean=clean, **{k.replace("/", "_"): v for k, v in r.items()})
    for lab, m in (("all", ke >= 0), ("record not in the text", clean)):
        print(lab)
        for k in sorted(r, key=lambda k: -(1 / r[k][m]).mean()): print(f"  {k:32s} MRR {(1/r[k][m]).mean():.3f}  top 1 {(r[k][m] < 1.75).mean():.3f}  top 10 {(r[k][m] <= 10.5).mean():.3f}  median rank {np.median(r[k][m]):.0f}")
        for a, b in [("merges + points", x) for x in ("random walk (PageRank)", "word overlap", "same verb often (popularity)", "near merges only", "random")] + [("merges + points + 1/relations", "merges + points"), ("merges + points + 1/relations", "merges + points + shuffled")]:
            d = 1 / r[a] - 1 / r[b]; print(f"  {a} minus {b}:", ci(np.array([d[(ke == k)].mean() for k in np.unique(ke[m])])))
VER = {"loop": {}, "loop + 1/relations": R1, "loop + shuffled": RS, "no distant merges": dict(distant=False), "no kind points or traces": dict(points=False), "one state in memory": dict(memory=False), "no learning": dict(learn=False), "plain search, same guesses": dict(search="plain"), "plain search, popular links": dict(search="plain", guess="popular"), "plain search, blind guesses": dict(search="plain", blind=True)}
def dist(A):
    D = np.where(np.eye(n) > 0, 0, 99); R = np.eye(n, dtype=np.float32); A = A.astype(np.float32)
    for L in range(1, 40):
        N = (R @ A > 0) & (R == 0)
        if not N.any(): break
        D[N] = L; R[N] = 1
    return D
def paths(sp, vers=VER, budget=BUDGET, num=NP):
    r = np.random.default_rng(sp); hide = {links[i] for i in r.permutation(len(links))[:int(.3 * len(links))]}; full = graph(links); vis = graph([l for l in links if l not in hide]); D, Dv = dist(full.any(0)), dist(vis.any(0)); c = np.argwhere((D >= 2) & (D <= 5) & (Dv == 99)); w = np.array([1 / (D[a, b] == D[c[:, 0], c[:, 1]]).sum() for a, b in c]) if len(c) < 20000 else None
    if w is None: cnt = {L: (D[c[:, 0], c[:, 1]] == L).sum() for L in range(2, 6)}; w = np.array([1 / cnt[D[a, b]] for a, b in c])
    Q = c[r.choice(len(c), num, replace=False, p=w / w.sum())]; out = {}; t0 = time.time()                                  # equal chance for every path length
    for nm, kw in vers.items():
        m = BigLoop(kind, grand, ok, vis, seed=sp, **kw); o = []
        for a, b in Q:
            u, path = m.solve(int(a), int(b), lambda l: [int(v) for v in np.flatnonzero(full[:, l[0], l[2]])], budget)
            if path: assert all(full[v, x, y] for x, v, y in path) and path[0][0] == a and path[-1][2] == b and all(p[2] == q[0] for p, q in zip(path, path[1:]))
            o.append((int(u), path is not None, int(D[a, b]), sum((x, y, V[v]) in hide for x, v, y in path if v < len(V)) if path else 0, [(K[x], V[v] if v < len(V) else "isa", K[y]) for x, v, y in path] if path else [K[a], K[b]]))
        out[nm] = o; print(f"[{time.time()-t0:.0f}s] split {sp} {nm}: {np.mean([p[0] for p in o]):.1f} checks, solved {np.mean([p[1] for p in o]):.2f}, right guesses {sum(k[3] for k in m.known) - len(m.kn)} of {len(m.known) - len(m.kn)} checks", flush=True)
        del m; json.dump(out, open(f"results_big_paths_{sp}.json", "w"))
    return out
def merge():
    import glob; R = [json.load(open(f)) for f in sorted(glob.glob("results_big_paths_*.json"))]; R = [x for x in R if len(x) == len(VER)]; print(len(R), "splits"); C = {k: np.array([p[0] for x in R for p in x[k]], float) for k in VER}; S = {k: np.array([p[1] for x in R for p in x[k]], float) for k in VER}; D = np.array([p[2] for x in R for p in x["loop"]])
    for k in sorted(VER, key=lambda k: C[k].mean()): print(f"  {k:30s} {C[k].mean():6.1f} checks  solved {S[k].mean():.3f}   by length", " ".join(f"{L}: {S[k][D == L].mean():.2f}" for L in range(2, 6)))
    for a, b in [("loop", k) for k in VER if k not in ("loop", "loop + 1/relations", "loop + shuffled")] + [("loop + 1/relations", "loop"), ("loop + 1/relations", "loop + shuffled"), ("plain search, same guesses", "plain search, popular links"), ("plain search, same guesses", "plain search, blind guesses")]: print(f"  {a} minus {b}: checks {ci(C[a] - C[b])}, solved {ci(S[a] - S[b])}")
if __name__ == "__main__": {"hidden": hidden, "merge": merge, "paths": lambda: paths(int(sys.argv[2])), "pilot": lambda: paths(1000, {k: VER[k] for k in ("loop", "plain search, same guesses", "plain search, blind guesses")}, 100, 6)}[sys.argv[1]]()
