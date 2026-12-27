"""F1: flow on the state space of a 3D field. usage: f1.py SEED local|random [STEPS]"""
import os, sys, json, heapq, itertools, time, numpy as np, torch, torch.nn as nn
seed, wiring = int(sys.argv[1]), sys.argv[2]; STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
rng = np.random.default_rng(seed); torch.manual_seed(seed); torch.set_num_threads(1)
L, S, K, NOP, T, DT = 7, 4, 4, 8, 12, .5; N = L**3
# ---------- true world
states = np.array(list(itertools.product(range(K), repeat=S))); code = lambda s: s @ (K ** np.arange(S)[::-1])
def make_world():
    ops = []
    for o in range(NOP):
        i = o // 2; j = rng.choice([x for x in range(S) if x != i]); ops.append((i, 1 if o % 2 == 0 else -1, j, set(rng.choice(K, 2, replace=False).tolist())))
    nx = np.zeros((len(states), NOP), int)
    for a, s in enumerate(states):
        for o, (i, d, j, ok) in enumerate(ops):
            t = s.copy()
            if s[j] in ok: t[i] = (t[i] + d) % K
            nx[a, o] = code(t)
    return nx
def bfs_all(nx):
    D = np.full((len(nx), len(nx)), 99)
    for s in range(len(nx)):
        D[s, s] = 0; fr = [s]
        while fr:
            f2 = []
            for u in fr:
                for v in nx[u]:
                    if D[s, v] == 99: D[s, v] = D[s, u] + 1; f2.append(v)
            fr = f2
    return D
while True:
    TRUE = make_world(); DTRUE = bfs_all(TRUE)
    if ((DTRUE >= 4) & (DTRUE < 99)).sum() > 5000: break
perm = rng.permutation(256); train_s, test_s = perm[:102], perm[102:]
# ---------- tissue
P = np.array(list(itertools.product(range(L), repeat=3))); d2 = ((P[:, None] - P[None]) ** 2).sum(-1)
nb = np.stack([np.argsort(r, kind='stable')[:33] for r in d2])          # 33 nearest units (radius ~2)
if wiring == 'random': nb = np.stack([np.r_[i, rng.choice(np.delete(np.arange(N), i), 32, replace=False)] for i in range(N)])
MASK = torch.zeros(N, N); MASK[torch.tensor(nb), torch.arange(N)[:, None]] = 1.      # MASK[source, unit]
cent = np.random.default_rng(100 + seed).permutation(np.array(list(itertools.product([1, 3, 5], repeat=3))))[:S * K + NOP]
B = torch.tensor(np.exp(-((P[None] - cent[:, None]) ** 2).sum(-1) / (2 * .6 ** 2)), dtype=torch.float32)   # blobs
VAL, OP = B[:S * K].reshape(S, K, N), B[S * K:]
PAT = sum(VAL[i][torch.tensor(states[:, i])] for i in range(S))         # voltage pattern of each concept
def decode(V): return torch.stack([(V @ VAL[i].T).argmax(-1) for i in range(S)], -1) @ torch.tensor(K ** np.arange(S)[::-1].copy())
INIT = 1 / (2 * 33 ** .5)                                                # signals neither fade nor blow up across the tissue
class Tissue(nn.Module):
    def __init__(s):
        super().__init__(); s.W = nn.Parameter(INIT * torch.randn(N, N) * MASK); s.b = nn.Parameter(torch.zeros(N)); s.g = nn.Parameter(torch.ones(N) * 2)
        s.a = nn.Parameter(torch.ones(2, N))
    def step(s, V, I): return V + DT * (-V + torch.tanh(2 * V) @ s.W + s.b + I)
    def roll(s, V, o, keep=3):
        out = []
        for t in range(T):
            V = s.step(V, s.g * OP[o] if t < 8 else 0.)
            if t >= T - keep: out.append(V)
        return torch.stack(out, 1)                                       # last `keep` time steps: a piece of trajectory
    def choose(s, Vs, Vg):                                               # used as second flow: voltage at the move sites
        V = torch.zeros_like(Vs); I = s.a[0] * Vs + s.a[1] * Vg
        for t in range(T): V = s.step(V, I)
        return 4 * V @ OP.T
def nparam(m): return N * 33 + 4 * N                                      # real connections + bias + gains
def fit(m, lossf, steps, tag):
    ck = f'results/ck_{wiring}_{seed}_{STEPS}_{tag}.pt'
    if os.path.exists(ck): m.load_state_dict(torch.load(ck)); return
    opt = torch.optim.Adam(m.parameters(), 3e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=steps); t0 = time.time()
    for k in range(steps):
        l = lossf(); opt.zero_grad(); l.backward()
        if hasattr(m, 'W'): m.W.grad *= MASK
        nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step()
        if k % 500 == 0 or k == steps - 1: print(tag, k, round(l.item(), 4), f'{time.time()-t0:.0f}s', flush=True)
    torch.save(m.state_dict(), ck)
T_, in_train = torch.tensor(TRUE), torch.zeros(256, dtype=torch.bool); in_train[train_s] = True; ts = torch.tensor(train_s)
chg = [(s, o) for s in train_s for o in range(NOP) if TRUE[s, o] != s]; chg = torch.tensor(np.array(chg))
R = dict(seed=seed, wiring=wiring, units=N, steps=STEPS)
# ---------- flow 1: the world model
F1 = Tissue(); R['params_field'] = nparam(F1)
STT = torch.tensor(states); NORM = (VAL ** 2).sum(-1).mean()
def fitloss(tr, s2):                                                     # right voltage pattern + right value readable in every slot
    lg = torch.stack([tr @ VAL[i].T for i in range(S)], 2) / NORM        # batch, time, slot, value
    return 10 * ((tr - PAT[s2][:, None]) ** 2).mean() + nn.functional.cross_entropy(5 * lg.reshape(-1, K), STT[s2][:, None].expand(-1, tr.shape[1], -1).reshape(-1))
def loss1():
    n = 64; s = ts[torch.randint(len(ts), (n,))]; o = torch.randint(NOP, (n,)); h = torch.rand(n) < .4
    c = chg[torch.randint(len(chg), (n,))]; s = torch.where(h, c[:, 0], s); o = torch.where(h, c[:, 1], o)
    tr = F1.roll(PAT[s] + .15 * torch.randn(n, N), o); s2 = T_[s, o]; l = fitloss(tr, s2)
    loss1.n = getattr(loss1, 'n', 0) + 1
    if loss1.n < .6 * STEPS: return l                                    # single moves first, then chains of two
    k = in_train[s2]; o2 = torch.randint(NOP, (int(k.sum()),))           # second move, only from states whose moves may be seen
    return l + (fitloss(F1.roll(tr[k, -1], o2), T_[s2[k], o2]) if k.any() else 0)
fit(F1, loss1, STEPS, 'F1')
with torch.no_grad():
    IMG = torch.stack([decode(F1.roll(PAT, torch.full((256,), o))[:, -1]) for o in range(NOP)], 1).numpy()
real = TRUE != np.arange(256)[:, None]
print('MOVES right: seen', (IMG == TRUE)[train_s][real[train_s]].mean(), 'unseen', (IMG == TRUE)[test_s][real[test_s]].mean(), 'blocked unseen', (IMG == TRUE)[test_s][~real[test_s]].mean(), flush=True)
if 'pre' in sys.argv: sys.exit()
for nm, ss in [('seen', train_s), ('unseen', test_s)]:
    ok = IMG[ss] == TRUE[ss]; R[f'onestep_{nm}'] = ok.mean(); R[f'onestep_{nm}_moves'] = ok[real[ss]].mean(); R[f'onestep_{nm}_blocked'] = ok[~real[ss]].mean()
# symbolic MLP world model, matched parameter count
H = nparam(F1) // (S * K * 2 + NOP + 2); onehot = nn.functional.one_hot(torch.tensor(states), K).reshape(256, -1).float(); eye = torch.eye(NOP)
M = nn.Sequential(nn.Linear(S * K + NOP, H), nn.GELU(), nn.Linear(H, S * K))
def lossM():
    s = ts[torch.randint(len(ts), (96,))]; o = torch.randint(NOP, (96,))
    return nn.functional.cross_entropy(M(torch.cat([onehot[s], eye[o]], -1)).reshape(-1, K), torch.tensor(states)[T_[s, o]].reshape(-1))
fit(M, lossM, 3000, 'M')
with torch.no_grad(): mi = np.stack([code(M(torch.cat([onehot, eye[o].expand(256, -1)], -1)).reshape(256, S, K).argmax(-1).numpy()) for o in range(NOP)], 1)
for nm, ss in [('seen', train_s), ('unseen', test_s)]: R[f'mlp_onestep_{nm}'] = (mi[ss] == TRUE[ss]).mean()
# drift: 8 moves without any clean-up
with torch.no_grad():
    s = torch.randint(256, (400,)); V = PAT[s]; t = s.clone()
    for k in range(8):
        o = torch.randint(NOP, (400,)); V = F1.roll(V, o)[:, -1]; t = T_[t, o]
        if k in (0, 3, 7): R[f'free_run_{k+1}'] = (decode(V) == t).float().mean().item()
# ---------- flow 2: goal-driven, trained by hindsight on imagined walks of 1-3 moves (no true answers, no search)
def walks(n):
    s0 = torch.randint(256, (n,)); Lw = torch.randint(1, 4, (n,)); s = s0.clone(); first = torch.full((n,), -1); I = torch.tensor(IMG)
    for k in range(3):
        o = torch.randint(NOP, (n,)); s2 = I[s, o]; mv = (s2 != s) & (k < Lw); first = torch.where((first < 0) & mv, o, first); s = torch.where(mv, s2, s)
    k = (s != s0) & (first >= 0); return s0[k], s[k], first[k]
F2 = Tissue(); H2 = nparam(F2) // (S * K * 2 + NOP); M2 = nn.Sequential(nn.Linear(2 * S * K, H2), nn.GELU(), nn.Linear(H2, NOP))
def lossG():
    a, g, o = walks(96); return nn.functional.cross_entropy(F2.choose(PAT[a], PAT[g]), o)
def lossH():
    a, g, o = walks(128); return nn.functional.cross_entropy(M2(torch.cat([onehot[a], onehot[g]], -1)), o)
fit(F2, lossG, 2500, 'F2'); fit(M2, lossH, 2500, 'M2')
rng = np.random.default_rng(1000 + seed); torch.manual_seed(1000 + seed)
if 'train' in sys.argv: sys.exit()
# ---------- planning problems
prob = np.argwhere((DTRUE >= 4) & (DTRUE < 99)); prob = prob[rng.choice(len(prob), 200, replace=False)]; R['mean_depth'] = DTRUE[prob[:, 0], prob[:, 1]].mean()
def true_ok(a, g, plan):
    for o in plan: a = TRUE[a, o]
    return a == g
SNAP = bool(os.environ.get('SNAP')); BUD = [32, 64, 128, 256]; HOR = 16
@torch.no_grad()
def think(kind, beta):
    """state is carried in the field itself; budget = field rolls (choosing with flow 2 also costs one)."""
    n = len(prob); a, g = torch.tensor(prob[:, 0]), torch.tensor(prob[:, 1]); V = PAT[a].clone(); Vg = PAT[g]; plan = [[] for _ in range(n)]
    used, cost = 0, {'random': 1, 'distance': NOP, 'field2': 2, 'mlp2': 1}[kind]; done = np.full(n, 10**9); good = np.zeros(n, bool); mem = [V]; it = torch.arange(n)
    while used + cost <= BUD[-1]:
        if len(mem) > HOR: V = PAT[a].clone(); mem = [V]; plan = [p if done[i] < 10**9 else [] for i, p in enumerate(plan)]
        if kind == 'distance':                                            # try every connection, feel how close the trajectory gets
            tr = torch.stack([F1.roll(V, torch.full((n,), o)) for o in range(NOP)], 1); e = ((tr - Vg[:, None, None]) ** 2).sum(-1).mean(-1)
            tired = torch.stack([torch.exp(-((tr[:, :, -1] - m[:, None]) ** 2).sum(-1)) for m in mem]).sum(0)      # fatigue: recently visited patterns
            o = torch.multinomial(torch.softmax(-beta * e - 3 * tired, -1), 1)[:, 0]; V = tr[it, o, -1]
        else:
            q = torch.zeros(n, NOP) if kind == 'random' else F2.choose(V, Vg) if kind == 'field2' else M2(torch.cat([onehot[decode(V)], onehot[g]], -1))
            o = torch.multinomial(torch.softmax(beta * q, -1), 1)[:, 0]; V = F1.roll(V, o)[:, -1]
        if SNAP: V = PAT[decode(V)]                                       # clean-up: settle into the nearest whole concept
        used += cost; mem.append(V); hit = (decode(V) == g).numpy()
        for i in range(n):
            if done[i] == 10**9:
                plan[i].append(int(o[i]))
                if hit[i]: done[i] = used; good[i] = true_ok(*prob[i], plan[i])
    return [round(float((good & (done <= b)).mean()), 3) for b in BUD]
def search(kind):
    out = np.zeros((len(prob), len(BUD)))
    for i, (a, g) in enumerate(prob):
        h = lambda s: 0 if kind == 'bfs' else ((PAT[s] - PAT[g]) ** 2).sum().item()
        q = [(h(a), 0, a, [])]; seen = {a}; used = c = 0; ok = False
        while q and used < BUD[-1] and not ok:
            _, _, s, pl = heapq.heappop(q)
            for o in range(NOP):
                used += 1; t = IMG[s, o]
                if t == g: ok = true_ok(a, g, pl + [o]); break
                if t not in seen: seen.add(t); c += 1; heapq.heappush(q, (h(t), c, t, pl + [o]))
            else: continue
            break
        out[i] = [ok and used <= b for b in BUD]
    return out.mean(0).round(3).tolist()
if 'tune' in sys.argv:
    for k in ('distance', 'field2', 'mlp2'):
        for b in ([.03, .1, .3, 1., 3., 10.] if k == 'distance' else [.5, 1., 2., 4.]): print(k, b, think(k, b), flush=True)
    sys.exit()
BD, BF, BM = [float(x) for x in os.environ['BETAS'].split(',')]          # chosen on seed 0 only
R['budgets'] = BUD; R['plan'] = {'random drive': think('random', 1), 'goal flow (voltage distance)': think('distance', BD), 'goal flow (learned field)': think('field2', BF),
    'goal flow (learned MLP)': think('mlp2', BM), 'BFS': search('bfs'), 'best-first': search('best')}
R = {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in R.items()}
json.dump(R, open(f'results/f1_{wiring}_{seed}_{STEPS}{"_snap" if SNAP else ""}.json', 'w'), indent=1); print(json.dumps(R, indent=1))
