"""loop_big.py against loop.py on made-up worlds: same guesses, same puzzles solved with the same number of checks."""
import numpy as np, test_loop as tl; from loop import Loop; from loop_big import BigLoop
for seed in range(6):
    kind, grand, ok, T, K, r = tl.world(seed); D, Dk = tl.dist(T.any(0)), tl.dist(K.any(0)); c = np.argwhere((D >= 3) & (D <= 6) & (Dk == 99)); c = c[r.permutation(len(c))[:8]]
    for kw in (dict(), dict(distant=False), dict(points=False), dict(memory=False), dict(learn=False), dict(search="plain"), dict(search="plain", blind=True), dict(rcd_kind="relations", par=dict(k=1.))):
        a, b = Loop(kind, grand, ok, K, seed=1, **dict(dict(rcd_kind=None), **kw)), BigLoop(kind, grand, ok, K, seed=1, **kw); g = np.abs(a.guesses(3) - b.guesses(3)).max(); a.fresh = True
        ra, rb = ([m.solve(x, y, lambda l: bool(T[l[1], l[0], l[2]]), 40)[0] for x, y in c] for m in (a, b)); print(seed, kw, f"largest guess difference {g:.1e}", "same" if ra == rb else (ra, rb))
