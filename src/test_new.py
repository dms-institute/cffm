"""Can RCD find something it was not told? Fixed before the first run:
Hide 10% of the links, score every unlinked pair from what is left, see how high the hidden one ranks among all unlinked partners (asked from both ends; ties get the average rank).
Graph A: the talker's FEL facts + kinds (written by Claude); hidden: facts only, and only if no other link joins the same two concepts. FEL's slot types remove impossible partners for every method. 5 repeats of 10 folds.
Graph B: DMST_WM's own "from" links between live and old records. 2 repeats of 10 folds.
RCD: "pair" = indirect relations between the two, each walk 1/L!, L=2..7 (what the talker climbs); "gain" = how much adding the link raises RCD of the whole graph (gradient of the walk version);
     "gain, exact" (A only) = the same with each reachable pair counted once at its shortest distance; "settled" (A only) = concept activity after the talker's RCD dynamics without the 3D field, given subject/object and verb.
Main comparison: RCD pair against the best simple method, by mean reciprocal rank (MRR), bootstrap over hidden links. Secondary: hits in top 10."""
import sys, os, json, glob, math, re; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, talk, talk_facts as T; from talk_field import FieldMind, PAR
F = [math.factorial(k) for k in range(9)]
def dist(A):
    n = len(A); D = np.where(np.eye(n) > 0, 0., np.inf); R = np.eye(n) > 0; 
    for L in range(1, 12):
        N = (R.astype(np.float32) @ A.astype(np.float32) > 0) & ~R
        if not N.any(): break
        D[N] = L; R |= N
    return D
def structural(A, rng):
    n = len(A); d = A.sum(1); dd = np.maximum(d, 1); lam = np.abs(np.linalg.eigvalsh(A)).max(); I = np.eye(n); D = dist(A); S = {}
    S["random"] = rng.random((n, n)); S["popularity (degree)"] = np.tile(d, (n, 1)); S["shared neighbours"] = A @ A; S["Adamic-Adar"] = A @ np.diag(1 / np.log(np.maximum(d, 2))) @ A * 1.; S["shortest path"] = -np.where(np.isinf(D), 99, D)
    S["Katz"] = np.linalg.inv(I - .5 / lam * A) - I; S["random walk (PageRank)"] = .15 * np.linalg.inv(I - .85 * (A / dd[:, None]))
    P = [I]; 
    for _ in range(7): P.append(P[-1] @ A)
    S["RCD pair"] = sum(P[L] / F[L] for L in range(2, 8)); o = [p.sum(1) for p in P]
    ind = sum((P[L].sum() - np.trace(P[L])) / F[L] for L in range(2, 6)); G = sum(2 * (sum(np.outer(o[k], o[L - 1 - k]) for k in range(L)) - L * P[L - 1]) / F[L] for L in range(2, 6)); S["RCD gain"] = G / A.sum() - 2 * ind / A.sum() ** 2
    return S, D
def exact_gain(A, D):
    n = len(A); E = A.sum(); W = np.array([0, 0] + [1 / F[L] for L in range(2, 9)] + [0] * 95); ix = lambda M: W[np.minimum(M, 99).astype(int)].sum(); base = ix(D) / E; S = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            if not A[i, j]: N = np.minimum(D, np.minimum(D[:, [i]] + 1 + D[[j], :], D[:, [j]] + 1 + D[[i], :])); S[i, j] = S[j, i] = ix(N) / (E + 2) - base
    return S
def words(txt):
    tk = [[talk.stem(w) for w in re.findall(r"[a-z]+", t.lower()) if w not in talk.STOP] for t in txt]; V = {w: i for i, w in enumerate(sorted({w for t in tk for w in t}))}; X = np.zeros((len(txt), len(V)))
    for i, t in enumerate(tk):
        for w in t: X[i, V[w]] += 1
    X = np.log1p(X) * np.log(len(txt) / np.maximum((X > 0).sum(0), 1)); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9; return X @ X.T
FUSE = ("RCD pair", "random walk (PageRank)", "Katz", "popularity (degree)", "random")
def rank(s, true, cand): c = s[cand]; t = s[true]; e = 1e-9 * (abs(t) + 1e-12); return 1 + (c > t + e).sum() + ((np.abs(c - t) <= e).sum()) / 2.
def evaluate(n, links, fixed, text, reps, typed=None, extra=None, exact=False, seed=0, fuse=False):
    rng = np.random.default_rng(seed); out = {}; alive = []; key = []; full = np.zeros((n, n))
    for a, b in [l[:2] for l in links] + fixed: full[a, b] = full[b, a] = 1
    pairs = {}
    for l in links: pairs.setdefault(frozenset(l[:2]), []).append(l)
    fx = {frozenset(x) for x in fixed}; hid = [l[0] for p, l in pairs.items() if len(l) == 1 and p not in fx and len(p) == 2]
    globals()['HID'] = hid
    for r in range(reps):
        for fold in np.array_split(rng.permutation(len(hid)), 10):
            A = full.copy(); H = [hid[i] for i in fold]
            for l in H: A[l[0], l[1]] = A[l[1], l[0]] = 0
            S, D = structural(A, rng); S["word overlap"] = text
            if exact: S["RCD gain, exact"] = exact_gain(A, np.where(np.isinf(D), 99, D))
            dyn = extra(H) if extra else {}
            for i, l in zip(fold, H):
                for end, (x, y) in enumerate(((l[0], l[1]), (l[1], l[0]))):
                    c = (full[x] == 0); c[x] = False
                    if typed is not None: c &= typed(l, end)
                    c = np.where(c)[0]; key.append(i); alive.append(A[x].sum() > 0 and A[y].sum() > 0)
                    for k, s in S.items(): out.setdefault(k, []).append(rank(s[x], y, c))
                    for o in FUSE if fuse else ():                              # added after the first run
                        cy = np.append(c, y); q = lambda s: 1 / (11. + len(cy) - 1 - (np.searchsorted(np.sort(s[cy]), s[cy], "left") + np.searchsorted(np.sort(s[cy]), s[cy], "right") - 1) / 2)
                        f = np.zeros(n); f[cy] = q(S["word overlap"][x]) + q(S[o][x]); out.setdefault("words + " + o, []).append(rank(f, y, c))
                    for k, s in dyn.items(): out.setdefault(k, []).append(rank(s[l, end], y, c))
    return {k: np.array(v, float) for k, v in out.items()}, np.array(alive), np.array(key)
def report(name, res, alive, key):
    simple = [k for k in res if "RCD" not in k and k != "random" and "settled" not in k]; J = {}
    for lab, m in (("all hidden links", np.ones(len(key), bool)), ("both ends still linked to something", alive)):
        print(f"\n{name}: {lab}, {len(set(key[m]))} different links, {m.sum()} questions"); mrr = {k: (1 / v[m]).mean() for k, v in res.items()}
        for k in sorted(mrr, key=lambda k: -mrr[k]): print(f"  {k:34s} MRR {mrr[k]:.3f}  top 10 {(res[k][m] <= 10.5).mean():.3f}  top 1 {(res[k][m] < 1.75).mean():.3f}")
        rng = np.random.default_rng(0); ks = np.unique(key[m])
        for r in [k for k in res if "RCD" in k]:
            for against in [max(simple, key=mrr.get)] + (["Katz"] if r == "RCD pair" else []):
                d = (1 / res[r] - 1 / res[against])[m]; per = np.array([d[key[m] == k].mean() for k in ks]); bs = [per[rng.integers(len(per), size=len(per))].mean() for _ in range(4000)]; print(f"  {r} minus {against}: {per.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
        J[lab] = mrr
    return J
if __name__ == "__main__":
    M = talk.Mind(0); K = list(M.kinds); ix = {k: i for i, k in enumerate(K)}; up = {k: set(M.up(k)) | {"object"} for k in K}; tr = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_field.json") if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_field.json")) else "results_field.json"))
    facts = [f for f in M.facts]; links = [(ix[a], ix[b], v) for a, v, b in facts]; fixed = [(ix[k], ix[p]) for k, (p, _) in M.kinds.items() if p != "object"]
    typ = {v: [np.array([T.VERBS[v][s] in up[k] for k in K]) for s in (3, 4)] for v in T.VERBS}; typed = lambda l, end: typ[l[2]][1 - end]
    txt = [k.replace("_", " ") + " " + (M.rec[r]["text"] if r in M.rec else "") for k, (p, r) in M.kinds.items()]
    runs = {c: max((v for k, v in tr.items() if k.startswith(c + " |")), key=lambda v: v["dev"]["mean"])["par"] for c in ("rcd, no 3d field", "neither")}
    minds = {"RCD settled": FieldMind(0, space=False, par=runs["rcd, no 3d field"]), "settled without the gradient": FieldMind(0, space=False, use_rcd=False, par=runs["neither"])}
    def extra(H):
        gone = {(K[a], v, K[b]) for a, b, v in H}; out = {}
        for nm, m in minds.items():
            m.facts = [f for f in facts if f not in gone]; m.key = None; m.res = {}; m._tire = {}; out[nm] = {}
            for l in H:
                a, b, v = l
                for end, q in enumerate(((K[a], v, None), (None, v, K[b]))): m.think(*q); z = m.read_out()[:m.n] if m.space else np.asarray(m.u)[:m.n]; out[nm][l, end] = np.array([z[m.ix[k]] for k in K], float)
        return out
    def versus(name, res, key, prs):
        print("\n" + name); ks = np.unique(key); rng = np.random.default_rng(0)
        for a, b in prs: d = 1 / res[a] - 1 / res[b]; per = np.array([d[key == k].mean() for k in ks]); bs = [per[rng.integers(len(per), size=len(per))].mean() for _ in range(4000)]; print(f"  {a} ({(1/res[a]).mean():.3f}) minus {b} ({(1/res[b]).mean():.3f}): {per.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
    PRS = [("RCD pair", "random walk (PageRank)"), ("words + RCD pair", "word overlap"), ("words + random", "word overlap"), ("words + RCD pair", "words + random walk (PageRank)"), ("words + RCD pair", "words + Katz"), ("words + RCD pair", "words + popularity (degree)")]
    if "--followup" in sys.argv:
        src = {}; [src.setdefault(f[:2], M.src[f]) for f in facts]; same = [any(r == M.src[f] and r not in (None, "-") for r in (T.KINDS[f[0]][1], T.KINDS[f[2]][1])) for f in facts]; print("facts read from the same record that types one of their concepts:", sum(same), "of", len(facts))
        r, al, ke = evaluate(len(K), links, fixed, words(txt), 5, typed, fuse=True); versus("A", r, ke, PRS[:1]); clean_ = np.isin(ke, [i for i, l in enumerate(HID) if not same[links.index(l)]]); print(len(set(ke[clean_])), "hidden facts whose record is not in the word profile"); versus("A, no shared record", {k: v[clean_] for k, v in r.items()}, ke[clean_], [("RCD pair", "word overlap"), ("RCD pair", "random walk (PageRank)")])
    J = {} if "--followup" in sys.argv else {"A": report("A. FEL facts", *evaluate(len(K), links, fixed, words(txt), 5, typed, extra, True))}
    R = {}
    for f in glob.glob(talk.WM + "/**/*.jsonl", recursive=True):
        for l in open(f):
            r = json.loads(l) if l.strip() else {}
            if isinstance(r, dict) and "id" in r: R[r["id"]] = r
    E = {(r["id"], y) for r in R.values() for y in (r.get("from") if isinstance(r.get("from"), list) else [r.get("from")]) if isinstance(y, str) and y in R and y != r["id"]}; N = sorted({x for e in E for x in e}); jx = {k: i for i, k in enumerate(N)}
    if "--followup" in sys.argv: r, al, ke = evaluate(len(N), sorted((jx[a], jx[b]) for a, b in E), [], words([str(R[k].get("term") or "") + " " + str(R[k].get("text", "")) for k in N]), 2, fuse=True); versus("B", r, ke, PRS); sys.exit()
    J["B"] = report("B. the WM's own links", *evaluate(len(N), sorted((jx[a], jx[b]) for a, b in E), [], words([str(R[k].get("term") or "") + " " + str(R[k].get("text", "")) for k in N]), 2))
    A = np.zeros((len(K),) * 2)
    for a, b in [l[:2] for l in links] + fixed: A[a, b] = A[b, a] = 1
    S, _ = structural(A, np.random.default_rng(0)); print("\nGuesses from everything known, no link stored between them")
    for nm in ("RCD pair", "RCD gain"): s = np.triu(np.where(A > 0, -9, S[nm]), 1); s[np.tril_indices(len(K))] = -9; print(nm, "::", "; ".join(f"{K[i]} ~ {K[j]}" for i, j in zip(*np.unravel_index(np.argsort(-s, None)[:15], s.shape))))
    json.dump(J, open("results_new.json", "w"), indent=1)
