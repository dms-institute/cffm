"""speed/memory of a local 3D field: per-unit weights for 32 neighbours, batch 16. usage: bench_size.py L"""
import sys, time, resource, torch
torch.set_num_threads(2); L = int(sys.argv[1]); N = L**3; Bt = 16
r = torch.arange(-3, 4); o = torch.cartesian_prod(r, r, r); o = o[(o**2).sum(-1).argsort(stable=True)][1:33]
p = torch.cartesian_prod(*[torch.arange(L)]*3); q = (p[:, None] + o[None]) % L; idx = (q[..., 0]*L + q[..., 1])*L + q[..., 2]
W = (torch.randn(N, 32) * .1).requires_grad_(); V0 = torch.randn(Bt, N) * .1
def step(V): return V + .5 * (-V + (torch.tanh(2*V)[:, idx] * W).sum(-1))
mb = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
with torch.no_grad():
    step(V0); t = time.time(); V = V0
    for _ in range(4): V = step(V)
    ti = (time.time() - t) / 4
print(f'L={L} N={N} weights={N*32/1e6:.2f}M infer {ti*1e3:.0f} ms/step', f'{mb():.0f}MB', flush=True)
if N <= 70000:
    t = time.time(); V = V0
    for _ in range(4): V = step(V)
    V.square().mean().backward(); print(f'   train {(time.time()-t)/4*1e3:.0f} ms/step  peak {mb():.0f}MB', flush=True)
