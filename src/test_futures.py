"""The hidden-link test (test_new.py, graph A, same folds) with the working definition of RCD: futures reachable by an entity's own merges, 1/L!, over direct relations.
Fixed before running: score of y for x = change in x's OWN RCD when x-y is linked ("each entity follows only its own RCD"). Secondary: sum of both ends' changes, absolute and relative (log).
Controls: futures alone (no division), 1/relations alone. Main comparison: own change against PageRank. Depth and repeats from the command line."""
import sys, os, subprocess, json; import numpy as np, talk, talk_facts as T, test_new as N
D, reps = int(sys.argv[1]), int(sys.argv[2]); here = os.path.dirname(os.path.abspath(__file__))
M = talk.Mind(0); K = list(M.kinds); ix = {k: i for i, k in enumerate(K)}; n = len(K); up = {k: set(M.up(k)) | {"object"} for k in K}; facts = list(M.facts)
links = [(ix[a], ix[b], v) for a, v, b in facts]; fixed = [(ix[k], ix[p]) for k, (p, _) in M.kinds.items() if p != "object"]
typ = {v: [np.array([T.VERBS[v][s] in up[k] for k in K]) for s in (3, 4)] for v in T.VERBS}; typed = lambda l, end: typ[l[2]][1 - end]
txt = [k.replace("_", " ") + " " + (M.rec[r]["text"] if r in M.rec else "") for k, (p, r) in M.kinds.items()]
full = np.zeros((n, n))
for a, b in [l[:2] for l in links] + fixed: full[a, b] = full[b, a] = 1
def ask(A, qs):
    e = np.argwhere(np.triu(A)); s = f"{n} {len(e)}\n" + "\n".join("%d %d" % tuple(x) for x in e) + f"\n{D} {len(qs)}\n" + "\n".join("%d %d %d" % q for q in qs)
    o = [l.split() for l in subprocess.run([os.path.join(here, "futures")], input=s, capture_output=True, text=True, check=True).stdout.splitlines()]; return np.array([float(l[0]) for l in o]), np.array([int(l[1]) for l in o])
def extra(H):
    A = full.copy()
    for a, b, v in H: A[a, b] = A[b, a] = 0
    base, d0 = ask(A, [(i, -1, 0) for i in range(n)]); Q = []; out = {k: {} for k in ("RCD futures, own", "RCD futures, both", "RCD futures, both, relative", "futures without dividing", "1/relations of both")}
    for l in H:
        for end, (x, y) in enumerate(((l[0], l[1]), (l[1], l[0]))): c = (full[x] == 0) & typed(l, end); c[x] = False; c[y] = True; Q += [(l, end, x, z) for z in np.where(c)[0]]
    r, d = ask(A, [(x, x, z) for l, e, x, z in Q] + [(z, x, z) for l, e, x, z in Q]); m = len(Q); lg = lambda v: np.log(max(v, 1e-3))
    for i, (l, e, x, z) in enumerate(Q):
        for k, v in zip(out, (r[i] - base[x], r[i] - base[x] + r[m + i] - base[z], lg(r[i]) - lg(base[x]) + lg(r[m + i]) - lg(base[z]), r[i] * d[i], 1 / max(d[i], 1) + 1 / max(d[m + i], 1) - 1 / max(d0[z], 1))): out[k].setdefault((l, e), np.full(n, -1e18))[z] = v
    return out
if __name__ == "__main__":
    b, d = ask(full, [(i, -1, 0) for i in range(n)]); deg = np.maximum(d, 1); f = b * d; print(f"depth {D}. futures (weighted) per concept: min {f.min():.0f} median {np.median(f):.0f} max {f.max():.0f}; correlation of log RCD with log 1/relations {np.corrcoef(np.log(b[d>0]), -np.log(deg[d>0]))[0,1]:.4f}; spread of futures (sd/mean, linked concepts) {f[d>0].std()/f[d>0].mean():.3f}")
    o = np.argsort(-b); print("highest RCD:", [(K[i], int(d[i]), round(b[i], 1)) for i in o[:8]], "\nlowest RCD:", [(K[i], int(d[i]), round(b[i], 1)) for i in o[-8:]], flush=True)
    if reps == 0: sys.exit()
    N.report("A. FEL facts", *N.evaluate(n, links, fixed, N.words(txt), reps, typed, extra))
