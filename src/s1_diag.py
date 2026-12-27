"""S1 diagnostic: settling on pairings seen in training vs held-out ones. usage: s1_diag.py MODEL SEED"""
import sys
src = open("src/s1.py").read().split("opt = torch.optim")[0]
sys.path.insert(0, "src"); exec(src)
M.load_state_dict(torch.load(f"results/s1_{model}_{seed}.pt")); M.eval()
out = {}
with torch.no_grad():
    for mode in ("train", "test"):
        for sig in (0., 1., 2., 4.):
            r = np.random.default_rng(77 + seed); g = torch.Generator().manual_seed(77 + seed)
            h, a = verbbatch(600, r, mode); lg, ea = M.settle(h, a, sig, g); hit = lg.argmax(-1) == a
            held = torch.tensor(HELD)[h[:, None], torch.arange(2)[None], a]
            near = (F.normalize(ea, dim=-1) @ F.normalize(M.words(), dim=-1).T).argmax(-1) == a
            f = lambda x, m: round(x[m].float().mean().item(), 3) if m.any() else None
            pick_held = torch.tensor(HELD)[h[:, None], torch.arange(2)[None], lg.argmax(-1)].float().mean().item()
            out[f"{mode}_{sig}"] = dict(seen=f(hit, ~held), heldout=f(hit, held), near_seen=f(near, ~held), near_held=f(near, held), answer_is_heldout=round(pick_held, 3))
print(json.dumps(out))
