"""S2: the S1 field trained by RCD (futures kept open). usage: s2.py MODEL SEED OBJ [STEPS] ; OBJ = rcd | rcd_nocost | rcd_nodist | bce | bce_nce | task | load
RCD(v) = sum_L (new patterns reachable after L merges v takes part in)/L! / direct relations   (David, working definition 25 Dec 2026)
Field version (Claude): entity = activity pattern; merge = composing with a word (v+f: 1 merge; v+verb+other: 2; v+f+verb+other: 3).
A future counts by p(field makes the merge) x allowed (FEL types, training pairings only) x c(its pattern is told apart from the other futures under noise).
Relations = d0 + merges the field makes, right or wrong. Futures are sampled and weighted by how many there are at each L."""
import sys, os
MODEL, SEED, OBJ = sys.argv[1], sys.argv[2], sys.argv[3]; ST = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
sys.argv = ["s1.py", MODEL, SEED, str(ST)]; os.environ.setdefault("WN", "1"); sys.path.insert(0, "src"); exec(open("src/s1.py").read().split("opt = torch.optim")[0])
OUT = os.environ.get("OUT", f"results/s2_{OBJ}_{model}_{seed}"); NE, NP = 4, 24
if OBJ != "load": M.temp = nn.Parameter(torch.tensor(2.))
FN, VB = np.arange(NF), np.arange(NF, NHd); isname = np.arange(NFl) < NN
def opts(x, ok): return [(h, i) for h in range(NHd) for i in range(len(heads[h][1])) if LEGAL[h, i, x] == ok and not HELD[h, i, x]]
OPT = {(x, ok): opts(x, ok) for x in range(NFl) for ok in (True, False)}
OTH = {(h, i, ok): np.flatnonzero((LEGAL[h, i] == ok) & ~HELD[h, i] & isname) for h in VB for i in (0, 1) for ok in (True, False)}
NOPT = {x: len([o for o in OPT[x, True] if o[0] < NF]) for x in range(NFl)}
def nver(x): return sum(len(OTH[h, 1 - i, True]) for h, i in OPT[x, True] if h >= NF)
CNT = {x: (NOPT[x], nver(x), sum(nver(NN + h) for h, i in OPT[x, True] if h < NF)) for x in range(NN)}      # true number of allowed futures at L=1,2,3
def chain(v, L, bad, r):
    """returns ([f or None], verb, slot, other) or None; bad = exactly one disallowed merge"""
    nm = {1: 1, 2: 2, 3: 3}[L]; w = int(r.integers(nm)) if bad else -1; x = v; f = None; k = 0
    if L in (1, 3):
        c = [h for h, i in OPT[x, w != 0] if h < NF]
        if not c: return None
        f = int(r.choice(c)); x = NN + f; k = 1
        if L == 1: return f, None, 0, None
    c = [o for o in OPT[x, w != k] if o[0] >= NF]
    if not c: return None
    h, i = c[r.integers(len(c))]; o = OTH[h, 1 - i, w != k + 1]
    return (f, h, i, int(r.choice(o))) if len(o) else None
def batch(r):
    vs = []; C = []; ent = []; ok = []; Ls = []
    while len(vs) < NE:
        v = int(r.integers(NN))
        if v in vs or not CNT[v][1]: continue
        e = len(vs); vs.append(v)
        for j in range(NP):
            L = int(r.integers(1, 4)); b = bool(j % 2); c = chain(v, L, b, r)
            if c is None: L = 2; c = chain(v, 2, b, r)
            if c is None: continue
            C.append((v,) + c); ent.append(e); ok.append(not b); Ls.append(L)
    ent, ok, Ls = map(np.array, (ent, ok, Ls)); w = np.zeros(len(C))
    for e, v in enumerate(vs):
        for L in (1, 2, 3):
            m = (ent == e) & (Ls == L); g = (m & ok).sum()
            if g: w[m] = CNT[v][L - 1] / g / math.factorial(L)
            elif m.any(): w[m] = 1 / math.factorial(L)
        w[ent == e] /= w[ent == e].sum()
    return C, torch.tensor(ent), torch.tensor(ok).float(), torch.tensor(w).float()
import math
def run(C, noise):
    nm, hd = M.words(), M.unit(M.head); j = lambda x: x + noise * torch.randn_like(x); n = len(C); x = j(nm[[c[0] for c in C]]); E = torch.zeros(n); P = torch.zeros(n, 3 * Z); norm = lambda zh, za: torch.cat([F.normalize(zh, dim=-1), F.normalize(za, dim=-1).flatten(1)], -1)
    fi = [i for i, c in enumerate(C) if c[1] is not None]
    if fi:
        ea = torch.stack([x[fi], torch.zeros(len(fi), Z)], 1); two = torch.tensor([[1., 0.]]).repeat(len(fi), 1); hh = hd[[C[i][1] for i in fi]]; e, r, za = M.apply(hh, ea, two)
        E = E.index_add(0, torch.tensor(fi), e); r = M.unit(M.unit(r) * .7 + KIND[[NN + C[i][1] for i in fi]] @ M.kind); x = x.index_put((torch.tensor(fi),), r); P = P.index_put((torch.tensor(fi),), norm(r, za * two[..., None]))
    vi = [i for i, c in enumerate(C) if c[2] is not None]; o = j(nm[[C[i][4] for i in vi]]); s0 = torch.tensor([C[i][3] == 0 for i in vi])[:, None]
    ea = torch.stack([torch.where(s0, x[vi], o), torch.where(s0, o, x[vi])], 1); two = torch.ones(len(vi), 2); hh = hd[[C[i][2] for i in vi]]; e, _, za = M.apply(hh, ea, two)
    return F.softplus(M.margin) - E.index_add(0, torch.tensor(vi), e), P.index_put((torch.tensor(vi),), norm(hh, za))
def parts(b):
    C, ent, ok, w = b; s, P = run(C, WN); _, Q = run(C, 0.); lg = M.temp.exp() * P @ Q.T; same = torch.tensor([[a == c and i != k for k, c in enumerate(C)] for i, a in enumerate(C)]); lp = lg.masked_fill(same, -1e9).log_softmax(-1).diagonal(); return s, lp, ent, ok, w
def rcd(s, lp, ent, ok, w, cost=True, dist=True):
    p = torch.sigmoid(s); g = w * ok * p * (lp.exp() if dist else 1.); N = torch.zeros(NE).index_add(0, ent, g); K = .5 + (torch.zeros(NE).index_add(0, ent, w * p) if cost else 0.); return N / K
if OBJ == "load": M.load_state_dict(torch.load(f"results/s1_{model}_{seed}.pt"))
else:
    opt = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=WD); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=STEPS); t0 = time.time()
    for k in range(STEPS):
        b = batch(rng); s, lp, ent, ok, w = parts(b); R_ = rcd(s, lp, ent, ok, w); bce = F.binary_cross_entropy_with_logits(s, ok); nce = -(lp * ok).sum() / ok.sum()
        if OBJ.startswith("rcd"): l = -(rcd(s, lp, ent, ok, w, OBJ != "rcd_nocost", OBJ != "rcd_nodist") + 1e-6).log().mean()
        elif OBJ == "bce": l = bce
        elif OBJ == "bce_nce": l = bce + .3 * nce
        elif OBJ == "task": h, a = verbbatch(32, rng, "train"); lg, _ = M.settle(h, a, torch.rand(32, 1, 1) * 4); l = bce + .3 * F.cross_entropy(lg.reshape(-1, NN), a.reshape(-1))
        opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step()
        if k % 200 == 0 or k == STEPS - 1: print(k, "loss %.3f RCD %.3f acc %.3f apart %.3f" % (l.item(), R_.mean().item(), ((s > 0).float() == ok).float().mean().item(), (lp.exp() * ok).sum().item() / ok.sum().item()), f"{time.time()-t0:.0f}s", flush=True)
    torch.save(M.state_dict(), OUT + ".pt")
M.eval(); env = D.environment(); R = dict(model=model, seed=seed, obj=OBJ, steps=STEPS, accept={}, settle={}); er = np.random.default_rng(9000 + seed)
def auc(s, g): o = s.argsort(); rk = np.empty(len(s)); rk[o] = np.arange(1, len(s) + 1); n = g.sum(); return float((rk[g].sum() - n * (n + 1) / 2) / (n * (~g).sum()))
with torch.no_grad():
    for d in range(4):
        T = [make(d, "test", i % 2 == 1, er) for i in range(400)]; gold = np.array([D.accepts(env, text(t) + ".") for t in T]); assert (gold == (np.arange(400) % 2 == 0)).all()
        s = np.concatenate([M.score(T[i:i + 50]).numpy() for i in range(0, 400, 50)]); p = s > 0; R["accept"][f"nesting_{d}"] = dict(auc=round(auc(s, gold), 3), acc=round(float((p == gold).mean()), 3), valid=round(float(p[gold].mean()), 3), invalid=round(float((~p[~gold]).mean()), 3))
    n = 120; h, a = verbbatch(n, er, "test"); nm, hd = M.words(), M.unit(M.head); two = lambda k: torch.ones(k, 2); ref = torch.zeros(n, 2, NN, Z); g = torch.Generator().manual_seed(9000 + seed)
    for c in range(n):                                                                                             # what each word settles to in this place, without noise
        ea = nm[a[c]][None, None].repeat(2, NN, 1, 1); ea[0, :, 0] = nm; ea[1, :, 1] = nm; _, _, za = M.apply(hd[h[c]][None].repeat(2 * NN, 1), ea.view(2 * NN, 2, Z), two(2 * NN)); za = za.view(2, NN, 2, Z); ref[c, 0], ref[c, 1] = za[0, :, 0], za[1, :, 1]
    held = torch.tensor(HELD)[h[:, None], torch.arange(2)[None], a]; leg = torch.tensor(LEGAL[:, :, :NN])[h]; ref = F.normalize(ref, dim=-1)
    for sig in (0., 1., 2., 4.):
        acc = {k: [] for k in ("seen", "new", "legal", "near_seen", "near_new", "near_legal")}
        for _ in range(5):
            ea = nm[a] + sig * torch.randn(n, 2, Z, generator=g); _, _, za = M.apply(hd[h], ea, two(n)); q = (F.normalize(za, dim=-1)[:, :, None] * ref).sum(-1).argmax(-1); u = (F.normalize(ea, dim=-1) @ F.normalize(nm, dim=-1).T).argmax(-1)
            for z, pre in ((q, ""), (u, "near_")): acc[pre + "seen"].append((z == a)[~held].float().mean().item()); acc[pre + "new"].append((z == a)[held].float().mean().item()); acc[pre + "legal"].append(leg.gather(-1, z[..., None]).float().mean().item())
        R["settle"][f"noise_{sig}"] = {k: round(float(np.mean(v)), 3) for k, v in acc.items()}
if OBJ != "load": R["minutes"] = round((time.time() - t0) / 60, 1)
json.dump(R, open(OUT + ".json", "w"), indent=1); print(json.dumps(R))
