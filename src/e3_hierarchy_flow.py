"""E3: a flow field learned from ONE-step 'kind of' moves over a frozen geometric WM; do trajectories
answer multi-step is-a questions about UNSEEN words?  usage: e3_hierarchy_flow.py GEOM [--shuffled]"""
import sys, json, numpy as np, torch, torch.nn as nn
from common import *
torch.manual_seed(0); rng = np.random.default_rng(0); torch.set_num_threads(6)
GEOM = sys.argv[1]; SHUF = '--shuffled' in sys.argv
words, idx, E = load_geometry(GEOM, hierarchy_vocab(), shuffle=SHUF); D = E.shape[1]
A = gwm_hierarchy(idx)
src = np.array(sorted(A)); rng.shuffle(src); ntest = len(src) // 5; test, train = src[:ntest], src[ntest:]
concepts = np.array(sorted({a for s in A for a in A[s]})); C = torch.tensor(E[concepts]); Et = torch.tensor(E)
cpos = {c: j for j, c in enumerate(concepts)}
def nearest_parents(s):
    m = min(A[s].values()); return [a for a, d in A[s].items() if d == m]
X = torch.tensor(E[[s for s in train for _ in nearest_parents(s)]]); Y = torch.tensor(E[[p for s in train for p in nearest_parents(s)]])
class Field(nn.Module):
    def __init__(s, d=D, h=512):
        super().__init__(); s.f = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, d))
    def forward(s, x): return nn.functional.normalize(x + s.f(x), dim=-1)
F = Field(); opt = torch.optim.AdamW(F.parameters(), 2e-3, weight_decay=1e-4)
for ep in range(60):
    perm = torch.randperm(len(X))
    for i in range(0, len(X), 512):
        b = perm[i:i+512]; loss = (1 - (F(X[b]) * Y[b]).sum(-1)).mean(); opt.zero_grad(); loss.backward(); opt.step()
def hopfield(x, beta=30.): return nn.functional.normalize(torch.softmax(beta * x @ C.T, -1) @ C, dim=-1)
@torch.no_grad()
def trajectory(x0, T=10, clean=False):
    xs, x = [], x0
    for _ in range(T):
        x = F(x); x = hopfield(x) if clean else x; xs.append(x)
    return torch.stack(xs, 1)
R = {'geometry': GEOM, 'dim': D, 'shuffled_geometry': SHUF, 'n_train_words': len(train), 'n_test_words': len(test), 'n_concepts': len(concepts)}
with torch.no_grad():
    for name, x in [('static_nearest_concept', Et[test]), ('flow_1step', F(Et[test]))]:
        s = x @ C.T
        for i, w in enumerate(test):
            if w in cpos: s[i, cpos[w]] = -9
        tk = concepts[s.topk(10, -1).indices.numpy()]
        R[f'T1_{name}@1'] = round(float(np.mean([tk[i, 0] in A[w] for i, w in enumerate(test)])), 3)
        R[f'T1_{name}@10'] = round(float(np.mean([len(set(tk[i]) & set(A[w])) > 0 for i, w in enumerate(test)])), 3)
def make_pairs(words_, per=4):
    P = []
    for s in words_:
        pos = list(A[s].items()); order = concepts[np.argsort(-(E[concepts] @ E[s]))]
        hard = [c for c in order[:200] if c not in A[s] and c != s][:per]; rnd = rng.choice(concepts, per)
        for a, dd in pos:      # generality-matched negative: an ancestor at the same depth of some OTHER word
            for _ in range(20):
                o = src[rng.integers(len(src))]; cand = [c for c, e in A[o].items() if e == dd and c not in A[s] and c != s]
                if cand: P.append((s, cand[0], -2 - dd, 0)); break
        P += [(s, a, d, 1) for a, d in pos] + [(s, h, 0, 0) for h in hard] + [(s, r, -1, 0) for r in rnd if r not in A[s]]
    return np.array(P)
Ptest = make_pairs(test)
pos_of = {s: i for i, s in enumerate(test)}; ti = np.array([pos_of[s] for s in Ptest[:, 0]]); yv = Et[Ptest[:, 1]]
with torch.no_grad():
    score_static = (Et[Ptest[:, 0]] * yv).sum(-1).numpy()
    score_flow = {cl: (trajectory(Et[test], clean=cl)[ti] * yv[:, None]).sum(-1).max(1).values.numpy() for cl in (True, False)}
def train_clf(pairs):
    m = nn.Sequential(nn.Linear(3 * D, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 1))
    o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
    feat = lambda P: torch.cat([Et[P[:, 0]], Et[P[:, 1]], Et[P[:, 0]] * Et[P[:, 1]]], -1)
    f, y = feat(pairs), torch.tensor(pairs[:, 3]).float()
    for ep in range(60):
        perm = torch.randperm(len(y))
        for i in range(0, len(y), 512):
            bb = perm[i:i+512]; l = nn.functional.binary_cross_entropy_with_logits(m(f[bb]).squeeze(-1), y[bb]); o.zero_grad(); l.backward(); o.step()
    return lambda P: m(feat(P)).squeeze(-1).detach().numpy()
Ptrain = make_pairs(train); mind = {s: min(A[s].values()) for s in A}
one_hop = Ptrain[(Ptrain[:, 3] == 0) | (Ptrain[:, 2] == np.array([mind[s] for s in Ptrain[:, 0]]))]
scores = {'static_cosine': score_static, 'flow_traj': score_flow[False], 'flow_traj_attractor': score_flow[True],
          'direct_clf_1hop': train_clf(one_hop)(Ptest), 'direct_clf_alldepths(ref)': train_clf(Ptrain)(Ptest)}
d = Ptest[:, 2].astype(int); y = Ptest[:, 3].astype(int)
for neg in ['hard', 'random', 'matched']:
    for lo, hi in [(1, 2), (3, 4), (5, 7), (8, 12)]:
        nm = {'hard': d == 0, 'random': d == -1, 'matched': (d <= -3) & (-d - 2 >= lo) & (-d - 2 <= hi)}[neg]
        m = nm | ((y == 1) & (d >= lo) & (d <= hi))
        for k, s in scores.items(): R[f'T2_AUC_{neg}neg_depth{lo}-{hi}_{k}'] = round(float(roc_auc_score(y[m], s[m])), 3)
ex = {}
for wd in ['poodle', 'violin', 'oak', 'surgeon', 'salmon', 'sonata', 'hammer', 'tulip']:
    if wd in idx and idx[wd] in A:
        with torch.no_grad(): ex[wd] = [words[concepts[int((t @ C.T).argmax())]] for t in trajectory(Et[[idx[wd]]])[0]]
R['example_trajectories'] = ex
json.dump(R, open(f'{ROOT}/results/e3_{GEOM}{"_shuffled" if SHUF else ""}.json', 'w'), indent=1); print('done', GEOM, SHUF)
