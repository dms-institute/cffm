"""S1: a sheaf over a 3D field, on typed DMST words. usage: s1.py MODEL SEED [STEPS] ; MODEL = field_sheaf | sheaf | field_mlp | mlp
Every word is a time-varying current -> a spatiotemporal activity pattern. A verb's restriction maps are read out of ITS OWN pattern.
Energy = sum over slots |F_verb,slot z_arg + b_verb,slot|^2 (0 = argument allowed); settling = descent on that energy, fed back into the field as current."""
import os, sys, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import dmst_fel as D
model, seed = sys.argv[1], int(sys.argv[2]); STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
torch.set_num_threads(3); WD, WN, TAG = float(os.environ.get('WD', 0)), float(os.environ.get('WN', 0)), os.environ.get('TAG', ''); rng = np.random.default_rng(seed)
names = [(n, t) for t, ns in D.NAMES.items() for n in ns]; heads = [(f, (a,), r) for f, a, r in D.FUNS] + [(v, (a, b), None) for v, a, b in D.VERBS]
NN, NF, NHd = len(names), len(D.FUNS), len(heads)
def sub(c, p):
    while c != 'object':
        if c == p: return True
        c = D.KINDS[c]
    return False
fill_t = [t for _, t in names] + [r for _, _, r in D.FUNS]; NFl = len(fill_t)                            # fillers: names, then functions
LEGAL = np.array([[[sub(t, a[min(i, len(a) - 1)]) for t in fill_t] for i in range(2)] for _, a, _ in heads])   # head, slot, filler
HELD = np.random.default_rng(500 + seed).random(LEGAL.shape) < .3                                            # pairings never shown in training
# a node = (head, [arg...]); arg = int name or node
def pick(h, i, ok, depth, mode, r):
    c = LEGAL[h, i] == ok; c = c & ~HELD[h, i] if mode == 'train' else c
    if depth == 0: c = c & (np.arange(NFl) < NN)
    elif depth > 0 and (c & (np.arange(NFl) >= NN)).any() and r.random() < .8: c = c & (np.arange(NFl) >= NN)
    c = np.flatnonzero(c); return int(r.choice(c)) if len(c) else None
def build(h, depth, mode, r, bad):
    """bad: put exactly one illegal pairing somewhere in this subtree"""
    n = len(heads[h][1]); here = bad and (depth == 0 or r.random() < .5); wi = r.integers(n) if bad else -1; args = []; used = []
    for i in range(n):
        f = pick(h, i, not (here and i == wi), depth, mode, r)
        if f is None: return None
        down = bad and not here and i == wi
        if f < NN:
            if down: return None
            args.append(f); used.append((h, i, f))
        else:
            s = build(NN and f - NN, depth - 1, mode, r, down)
            if s is None: return None
            args.append(s[0]); used += [(h, i, f)] + s[1]
    return (h, args), used
def make(depth, mode, bad, r):
    while True:
        s = build(int(r.integers(NF, NHd)), depth, mode, r, bad)
        if s is None: continue
        t, used = s
        if mode == 'test' and not any(HELD[u] for u in used): continue
        if mode == 'test' and bad and not all(HELD[u] for u in used if not LEGAL[u]): continue                 # the mistake itself must be a new pairing
        return t
def text(t):
    h, a = t; w = [names[x][0] if isinstance(x, int) else text(x) for x in a]
    return f'the {heads[h][0]} of {w[0]}' if h < NF else f'{w[0]} {heads[h][0]} {w[1]}'
height = lambda t: 1 + max([0] + [height(a) for a in t[1] if not isinstance(a, int)])
# ---------- model
Z, K, TT, CUE = 32, 8, 12, 5; use_field, use_sheaf = model.startswith('field'), model.endswith('sheaf')
L = 15; N = L**3; SL = N // 3
KL = list(D.KINDS); KIND = torch.zeros(NFl, len(KL))                                                        # declared kinds of each filler, with ancestors
for i, t in enumerate(fill_t):
    while t != 'object': KIND[i, KL.index(t)] = 1.; t = D.KINDS[t]
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.name = nn.Parameter(torch.randn(NN, Z)); s.head = nn.Parameter(torch.randn(NHd, Z)); s.kind = nn.Parameter(torch.randn(len(KL), Z)); s.margin = nn.Parameter(torch.tensor(2.)); s.tau = nn.Parameter(torch.tensor(2.))
        if use_field:
            g = torch.arange(L); p = torch.cartesian_prod(g, g, g); r = torch.arange(-3, 4); o = torch.cartesian_prod(r, r, r); o = o[(o**2).sum(-1).argsort(stable=True)][:32]
            q = p[:, None] + o[None]; ok = ((q >= 0) & (q < L)).all(-1); q = q.clamp(0, L - 1); s.register_buffer('idx', (q[..., 0] * L + q[..., 1]) * L + q[..., 2]); s.register_buffer('mask', ok.float())
            s.W = nn.Parameter(torch.randn(N, 32) / 32**.5 * .5); s.bias = nn.Parameter(torch.zeros(N))
            gen = torch.Generator().manual_seed(seed); s.register_buffer('cue', torch.randn(CUE, Z, SL, generator=gen) / Z**.5 * 2)           # same word -> same current in any slab
            s.register_buffer('pool', torch.randn(SL, 96, generator=gen) / SL**.5); s.read = nn.Linear(4 * 96, Z); s.back = nn.Linear(Z, 96, bias=False); s.alpha = nn.Parameter(torch.tensor(.3))
        if use_sheaf: s.maps = nn.Linear(Z, 2 * K * (Z + 1)); s.res = nn.Linear(2 * Z, Z); s.eta = nn.Parameter(torch.tensor(.3))
        else: H = 256; s.mlp = nn.Sequential(nn.Linear(3 * Z + 1, H), nn.GELU(), nn.Linear(H, H), nn.GELU(), nn.Linear(H, 1 + 3 * Z))
    def words(s): return s.unit(s.unit(s.name) * .7 + KIND[:NN] @ s.kind)                                        # word = own code + codes of its declared kinds
    def unit(s, x): return F.normalize(x, dim=-1) * Z**.5
    def sheafmaps(s, zh): m = s.maps(zh).view(-1, 2, K, Z + 1) / Z**.5; return m[..., :Z], m[..., Z]
    def resid(s, Fm, b, za, two): r = torch.einsum('bskz,bsz->bsk', Fm, za) + b; return r * two[..., None]
    def apply(s, eh, ea, two):
        """one word applied to its arguments. two[b,slot]=1 if the slot exists. returns energy, result vector, settled argument vectors"""
        B = len(eh); ea = ea * two[..., None]
        if use_field:
            V = torch.zeros(N, B); slabs = torch.stack([ea[:, 0], eh, ea[:, 1]], 0); fr = []                                                 # slot | word | slot along x
            fb = 0.
            for t in range(TT):
                I = torch.einsum('sbz,zn->snb', slabs, s.cue[t]).reshape(N, B) if t < CUE else fb
                rec = torch.bmm((s.W * s.mask)[:, None], torch.tanh(V)[s.idx])[:, 0]; V = V + .5 * (-V + rec + s.bias[:, None] + I)
                fr.append(torch.einsum('snb,np->sbp', torch.tanh(V).view(3, SL, B), s.pool))
                if use_sheaf and t >= CUE + 2:                                                                                                    # sheaf diffusion, as current
                    z = s.read(torch.cat(fr[-4:], -1)); Fm, b = s.sheafmaps(z[1]); za = torch.stack([z[0], z[2]], 1); r = s.resid(Fm, b, za, two)
                    gr = torch.einsum('bskz,bsk->sbz', Fm, r); c = torch.einsum('sbp,np->snb', s.back(gr), s.pool) * -s.alpha * SL / 96
                    fb = torch.cat([c[0], torch.zeros(SL, B), c[1]], 0)
            z = s.read(torch.cat(fr[-4:], -1)); zh, za = z[1], torch.stack([z[0], z[2]], 1)
        else: zh, za = eh, ea
        if use_sheaf:
            Fm, b = s.sheafmaps(zh); r0 = s.resid(Fm, b, za, two); E = (r0**2).sum((1, 2))
            if not use_field:
                for _ in range(5): za = za - s.eta * torch.einsum('bskz,bsk->bsz', Fm, s.resid(Fm, b, za, two))
            return E, s.res(torch.cat([zh, za[:, 0]], -1)), za
        o = s.mlp(torch.cat([za[:, 0], zh, za[:, 1], two[:, 1:]], -1)); return F.softplus(o[:, 0]), o[:, 1:1 + Z], o[:, 1 + Z:].view(B, 2, Z)
    def score(s, trees):
        nodes = []; 
        def walk(t, root):
            kids = [a if isinstance(a, int) else walk(a, root) for a in t[1]]; nodes.append((height(t), t[0], [('n', k) if isinstance(k, int) else k for k in kids], root)); return ('t', len(nodes) - 1)
        for i, t in enumerate(trees): walk(t, i)
        nm, hd = s.words(), s.unit(s.head); jit = (lambda x: x + WN * torch.randn(Z)) if s.training else (lambda x: x); vec = [None] * len(nodes); En = []; ro = []
        for lv in range(1, max(n[0] for n in nodes) + 1):
            ix = [i for i, n in enumerate(nodes) if n[0] == lv]
            ea = torch.stack([torch.stack([(jit(nm[k[1]]) if k[0] == 'n' else vec[k[1]]) for k in nodes[i][2]] + [torch.zeros(Z)] * (2 - len(nodes[i][2]))) for i in ix])
            two = torch.tensor([[1., float(len(nodes[i][2]) == 2)] for i in ix]); E, r, _ = s.apply(hd[[nodes[i][1] for i in ix]], ea, two); r = s.unit(s.unit(r) * .7 + KIND[[NN + nodes[i][1] if nodes[i][1] < NF else 0 for i in ix]] @ s.kind)
            for j, i in enumerate(ix): vec[i] = r[j]
            En.append(E); ro += [nodes[i][3] for i in ix]
        return F.softplus(s.margin) - torch.zeros(len(trees)).index_add(0, torch.tensor(ro), torch.cat(En))
    def settle(s, h, a, sig, gen=None):
        nm = s.words(); ea = nm[a]; ea = ea + sig * torch.randn(ea.shape, generator=gen); two = torch.ones(len(h), 2)
        _, _, za = s.apply(s.unit(s.head)[h], ea, two); return s.tau.exp() * F.normalize(za, dim=-1) @ F.normalize(nm, dim=-1).T, ea
M = Net(); npar = sum(p.numel() for p in M.parameters()); print(model, seed, 'params', npar, flush=True)
def verbbatch(n, r, mode):                                                                                  # legal verb statements on names, for settling
    h, a = [], []
    while len(h) < n:
        t = make(0, mode, False, r); h.append(t[0]); a.append(t[1])
    return torch.tensor(h), torch.tensor(a)
opt = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=WD); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=STEPS); t0 = time.time()
for k in range(STEPS):
    ba = rng.random(48) < .5; tr = [make(int(rng.integers(0, 2)), 'train', bool(b), rng) for b in ba]; l1 = F.binary_cross_entropy_with_logits(M.score(tr), torch.tensor(~ba).float())
    h, a = verbbatch(32, rng, 'train'); lg, _ = M.settle(h, a, torch.rand(32, 1, 1) * 4); l2 = F.cross_entropy(lg.reshape(-1, NN), a.reshape(-1)); l = l1 + .3 * l2
    opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step()
    if k % 250 == 0 or k == STEPS - 1: print(k, round(l1.item(), 3), round(l2.item(), 3), f'{time.time()-t0:.0f}s', flush=True)
torch.save(M.state_dict(), f'results/s1{TAG}_{model}_{seed}.pt')
# ---------- tests: labels come from the real FEL verifier
M.eval(); env = D.environment(); R = dict(model=model, seed=seed, params=npar, steps=STEPS, accept={}, settle={}); er = np.random.default_rng(9000 + seed)
with torch.no_grad():
    for d in range(4):
        T = [make(d, 'test', i % 2 == 1, er) for i in range(400)]; gold = np.array([D.accepts(env, text(t) + '.') for t in T]); assert (gold == (np.arange(400) % 2 == 0)).all(), 'generator disagrees with FEL'
        p = np.concatenate([M.score(T[i:i + 50]).numpy() for i in range(0, 400, 50)]) > 0; R['accept'][f'nesting_{d}'] = [round(float((p == gold).mean()), 3), round(float(p[gold].mean()), 3), round(float((~p[~gold]).mean()), 3)]
    LEG = torch.tensor(LEGAL[:, :, :NN]); gen = torch.Generator().manual_seed(9000 + seed)
    for sig in (1., 2., 3., 4.):
        h, a = verbbatch(500, er, 'test'); lg, ea = M.settle(h, a, sig, gen); nm = M.words(); near = F.normalize(ea, dim=-1) @ F.normalize(nm, dim=-1).T; ok = LEG[h]
        q = lambda s: [round((s.argmax(-1) == a).float().mean().item(), 3), round(ok.gather(-1, s.argmax(-1)[..., None]).float().mean().item(), 3)]
        R['settle'][f'noise_{sig}'] = dict(model=q(lg), nearest_word=q(near), nearest_legal_word=q(near.masked_fill(~ok, -9)))
R['minutes'] = round((time.time() - t0) / 60, 1); json.dump(R, open(f'results/s1{TAG}_{model}_{seed}.json', 'w'), indent=1); print(json.dumps(R))
