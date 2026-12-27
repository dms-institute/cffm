"""Does the loop work, and which parts matter? Fixed before the first run.
World: 60 things, 12 kinds, 4 grand kinds; 7 verbs, each typed grand kind -> grand kind. Hidden laws: kind P --v--> kind Q (more likely if its grand kinds tend to), each holds for 40% of its pairs; plus rare exceptions. 10% of true links are known.
Puzzle: get from a to b by true links; the shortest true path has 3-6 links; known links alone don't connect them. Every guess is checked against the hidden truth; budget 40 checks. 12 puzzles in a row per world.
Main score: mean checks per puzzle (unsolved = 40), paired by world, 95% bootstrap over 40 new worlds. Secondary: share solved.
Tuning on 8 other worlds: 40 random settings per version, same list for all. RCD versions: the best no-RCD setting plus 16 settings of the two RCD strengths. All done twice (two tuning seeds), test scores averaged.
Note: worlds have kinds and laws by construction, so points and near merges are expected to help. RCD and distant merges are not built in to help."""
import sys, json, time, numpy as np; from multiprocessing import Pool; from loop import Loop
def world(seed, kinds=12, per=5, G=4, V=7, frac=.1):
    r = np.random.default_rng(seed); kind = np.repeat(np.arange(kinds), per); grand = kind // (kinds // G); n = len(kind); sig = r.permutation(G * G)[:V]; ok = np.stack([np.outer(grand == q // G, grand == q % G) & ~np.eye(n, dtype=bool) for q in sig]); T = r.random(ok.shape) < .01
    for v, q in enumerate(sig):
        t = .6 if r.random() < .5 else .15
        for P in range(kinds):
            for Q in range(kinds):
                if r.random() < t: T[v] |= np.outer(kind == P, kind == Q) & (r.random((n, n)) < .4)
    T &= ok; K = T & (r.random(T.shape) < frac); return kind, grand, ok, T, K, r
def dist(A):
    n = len(A); D = np.where(np.eye(n) > 0, 0, 99); R = np.eye(n) > 0
    for L in range(1, 20): N = ((R.astype(int) @ A.astype(int)) > 0) & ~R; D[N] = L; R |= N
    return D
def run(seed, puzzles=12, **kw):
    s0 = seed
    while True:
        kind, grand, ok, T, K, r = world(s0); D, Dk = dist(T.any(0)), dist(K.any(0)); c = np.argwhere((D >= 3) & (D <= 6) & (Dk == 99))
        if len(c) >= 200: break
        s0 += 100000
    m = Loop(kind, grand, ok, K, seed=seed, **kw); out = []
    for a, b in c[r.permutation(len(c))[:puzzles]]:
        u, path = m.solve(a, b, lambda l: bool(T[l[1], l[0], l[2]]), 40)
        if path: assert all(T[v, x, y] for x, v, y in path) and path[0][0] == a and path[-1][2] == b and all(p[2] == q[0] for p, q in zip(path, path[1:]))
        out.append((u, path is not None, int(D[a, b]), len(path) if path else 0))
    return out
VER = {"loop without RCD": dict(rcd_kind=None), "no distant merges": dict(rcd_kind=None, distant=False), "no kind points or traces": dict(rcd_kind=None, points=False), "one state in memory": dict(rcd_kind=None, memory=False), "no learning between puzzles": dict(rcd_kind=None, learn=False),
    "plain search, same guesses": dict(rcd_kind=None, search="plain"), "plain search, blind guesses": dict(rcd_kind=None, search="plain", blind=True)}
RV = {"loop + open-futures RCD": dict(rcd_kind="futures"), "loop + shuffled RCD": dict(rcd_kind="shuffled"), "loop + 1/relations": dict(rcd_kind="relations"),
    "plain search + open-futures RCD": dict(rcd_kind="futures", search="plain"), "plain search + shuffled RCD": dict(rcd_kind="shuffled", search="plain")}
def draw(r): e = lambda a, b: float(np.exp(r.uniform(np.log(a), np.log(b)))); return dict(near=e(.1, 3), far=e(.02, 1), point=e(.05, 3), top=e(.002, .3), prior=e(.3, 5), b0=e(.003, .15), trace=e(.01, .3), eta=e(.7, 3), lam=e(.1, 2), cost=e(.05, 1.5), noise=e(.01, .5), N=int(r.integers(3, 9)))
def job(a): seed, kw = a; return run(seed, **kw)
if __name__ == "__main__":
    nt, nw, nd, nr = (int(x) for x in sys.argv[1:5]) if len(sys.argv) > 4 else (8, 40, 40, 16); t0 = time.time(); res = {}; pool = Pool(4); mean = lambda R: float(np.mean([p[0] for w in R for p in w]))
    def tune(kw, L, sd):
        J = [(5000 + 100 * sd + w, dict(kw, par=q)) for q in L for w in range(nt)]; o = pool.map(job, J, 2); sc = [mean(o[i * nt:(i + 1) * nt]) for i in range(len(L))]; i = int(np.argmin(sc)); return L[i], sc[i]
    part = [int(a[5:]) for a in sys.argv if a.startswith("part=")]; merge = "merge" in sys.argv
    for sd in [] if merge else part or (0, 1):
        r = np.random.default_rng(sd); L = [draw(r) for _ in range(nd)]; Lr = [dict(k=float(r.uniform(-3, 3)), open=float(r.uniform(-1, 1))) for _ in range(nr)]; base = {}
        for nm, kw in list(VER.items()) + list(RV.items()):
            q, tr = tune(kw, L if nm in VER else [dict(base['plain' if 'search' in kw else 'loop'], **x) for x in Lr], sd); base.update({"loop without RCD": {"loop": q}, "plain search, same guesses": {"plain": q}}.get(nm, {}))
            R = pool.map(job, [(9000 + w, dict(kw, par=q)) for w in range(nw)], 1); res.setdefault(nm, []).append(dict(par=q, tune=tr, test=R)); print(f"[{time.time()-t0:.0f}s] tuning {sd} {nm}: tuning {tr:.1f}, test {mean(R):.1f} checks", (q["k"], q["open"]) if "k" in q else "", flush=True)
    if part: json.dump(res, open(f"results_loop_{part[0]}.json", "w")); sys.exit()
    if merge: A, B_ = (json.load(open(f"results_loop_{i}.json")) for i in (0, 1)); res = {k: A[k] + B_[k] for k in A}
    json.dump(res, open("results_loop.json", "w")); M = {k: np.mean([[[p[0] for p in w] for w in x["test"]] for x in v], 0) for k, v in res.items()}; S = {k: np.mean([[[p[1] for p in w] for w in x["test"]] for x in v], 0) for k, v in res.items()}
    b = np.random.default_rng(0).integers(nw, size=(4000, nw)); print("\nversion: mean checks, share solved, first 4 puzzles -> last 4")
    for k in sorted(M, key=lambda k: M[k].mean()): print(f"  {k:30s} {M[k].mean():5.1f}  {S[k].mean():.2f}  {M[k][:, :4].mean():.1f} -> {M[k][:, -4:].mean():.1f}")
    print("\ndifference in checks (negative = first is better)")
    ci = lambda x, y: (lambda d: f"{d.mean():+.2f} [{np.percentile(d[b].mean(1), 2.5):+.2f}, {np.percentile(d[b].mean(1), 97.5):+.2f}]")((M[x] - M[y]).mean(1))
    B = "loop without RCD"; F = "loop + open-futures RCD"
    for x, y in [(F, B), (F, "loop + shuffled RCD"), (F, "loop + 1/relations")] + [(B, k) for k in VER if k != B] + [(F, "plain search, same guesses"), ("plain search + open-futures RCD", "plain search, same guesses"), ("plain search + open-futures RCD", "plain search + shuffled RCD")]: print(f"  {x} minus {y}: {ci(x, y)}")
    dd = np.array([[p[2] for p in w] for w in res[B][0]["test"]]); print("\nshare solved by length of the shortest true path"); [print(f"  {k:30s}", " ".join(f"{L}: {S[k][dd == L].mean():.2f} (n={int((dd == L).sum())})" for L in range(3, 7) if (dd == L).any())) for k in M]
