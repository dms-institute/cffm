"""Rich 12-type FEL carriers + real multi-hop reasoning over all 69,279 GWM FEL concepts.

Tests two upgrades over the 3-type (object/organism/ratio) GWM field:
1. Richer argument types: 12 formally defined mid-level GWM FEL kinds
   (physical_entity, abstract_entity, organism, person, animal, plant_life,
    artifact, matter_entity, event, attribute_entity, group, cognition)
   self-organized into the same 16x16 (256-unit) oscillator field via purely local
   Hebbian + lateral anti-Hebbian + homeostatic plasticity (zero QR, zero backprop).
   Evaluates zero-shot 1-, 2-, and 3-slot FEL validity against HARD sibling-type
   negatives (e.g., animal vs person, plant vs animal, artifact vs matter_entity).
2. Multi-hop reasoning over real-world factual chains (2-hop, 3-hop, 4-hop) drawn from
   ConceptNet triples whose endpoints are exact GWM FEL concepts, under heavy motif noise
   (sigma=6.5), comparing unconstrained lookup vs. hard FEL-gated bidirectional wave
   propagation.
"""
import gzip
import os
import sys
import time
import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)

from gwm_fel_loader import load_gwm_fel

RICH_SLOT_KINDS = [
    "physical_entity",
    "abstract_entity",
    "organism",
    "person",
    "animal",
    "plant_life",
    "artifact",
    "matter_entity",
    "event",
    "attribute_entity",
    "group",
    "cognition",
]

# Strict FEL argument signatures for factual relations (all types are in RICH_SLOT_KINDS)
FACT_SIGNATURES = {
    "AtLocation": ("physical_entity", "physical_entity"),
    "PartOf": ("physical_entity", "physical_entity"),
    "MadeOf": ("physical_entity", "matter_entity"),
    "UsedFor": ("artifact", "event"),
    "CapableOf": ("organism", "event"),
    "HasProperty": ("physical_entity", "attribute_entity"),
    "HasA": ("physical_entity", "physical_entity"),
    "HasSubevent": ("event", "event"),
    "HasPrerequisite": ("event", "event"),
    "MannerOf": ("event", "event"),
}


def _norm(x, axis=-1, eps=1e-12):
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)


class RichGWMFELField:
    """256-unit oscillator field holding all 69,279 GWM FEL concepts + 12 rich FEL carriers."""

    def __init__(self, kinds, slot_kinds=RICH_SLOT_KINDS, side=16, seed=0):
        self.rng = np.random.default_rng(seed)
        self.side = side
        self.M = side * side
        self.K = sorted(kinds.keys())
        self.n = len(self.K)
        self.ix = {k: i for i, k in enumerate(self.K)}
        self.slot_kinds = list(slot_kinds)
        self.sk_ix = {sk: i for i, sk in enumerate(self.slot_kinds)}
        self.n_sk = len(self.slot_kinds)

        # Exact FEL ancestor membership for all 69,279 kinds
        memo = {}
        def get_anc(k):
            if k in memo:
                return memo[k]
            cur = k
            chain = []
            while cur in kinds and cur not in memo:
                chain.append(cur)
                cur = kinds[cur]
            base = memo.get(cur, {cur, "object"})
            for node in reversed(chain):
                base = base | {node}
                memo[node] = base
            return memo[k]

        self.type_mask = np.zeros((self.n, self.n_sk), dtype=bool)
        sk_set = set(self.slot_kinds)
        for i, k in enumerate(self.K):
            for sk in get_anc(k) & sk_set:
                self.type_mask[i, self.sk_ix[sk]] = True

        # Pure random initialization (complex64, zero QR, zero backprop)
        self.kappa = _norm(
            (self.rng.standard_normal((self.n_sk, self.M)) + 1j * self.rng.standard_normal((self.n_sk, self.M))).astype(np.complex64),
            axis=1,
        )
        self.phi0 = _norm(
            (self.rng.standard_normal((self.n, self.M)) + 1j * self.rng.standard_normal((self.n, self.M))).astype(np.complex64),
            axis=1,
        )
        self.phi = self.phi0.copy()
        self.theta = np.full(self.n_sk, 0.25, dtype=np.float32)

    def memory_mb(self):
        return (self.phi.nbytes + self.kappa.nbytes + self.type_mask.nbytes) / (1024 * 1024)

    def max_carrier_crosstalk(self):
        G = np.abs(self.kappa @ self.kappa.conj().T)
        np.fill_diagonal(G, 0.0)
        return float(G.max())

    def learn_local_plasticity(self, epochs=35, eta_k=0.08, eta_lat=0.28, eta_phi=0.18, eta_anti_phi=0.15, eta_homeo=0.14):
        """Purely local Oja Hebbian + lateral anti-Hebbian + homeostatic plasticity."""
        pos_m = self.type_mask.astype(np.float32)
        neg_m = (~self.type_mask).astype(np.float32)
        act_cnt = np.maximum(pos_m.sum(axis=1, keepdims=True), 1.0)
        pos_norm = pos_m / np.sqrt(act_cnt)
        k_cnt = np.maximum(pos_m.sum(axis=0, keepdims=True).T, 1.0)

        for _ in range(epochs):
            # 1. Lateral anti-Hebbian inhibition between all 12 carriers
            G = self.kappa @ self.kappa.conj().T
            np.fill_diagonal(G, 0.0)
            self.kappa = _norm(self.kappa - np.float32(eta_lat) * (G @ self.kappa), axis=1).astype(np.complex64)

            # 2. Local Hebbian alignment + anti-Hebbian repulsion + homeostatic identity anchor
            ov = self.phi @ self.kappa.conj().T
            pull = pos_norm @ self.kappa
            push = (ov * neg_m) @ self.kappa
            self.phi = _norm(
                self.phi
                + np.float32(eta_phi) * pull
                - np.float32(eta_anti_phi) * push
                + np.float32(eta_homeo) * (self.phi0 - self.phi),
                axis=1,
            ).astype(np.complex64)

            # 3. Oja's rule on carriers
            ov2 = self.kappa @ self.phi.conj().T
            active_w = pos_m.T
            hebb = (active_w * ov2) @ self.phi / k_cnt
            decay = (active_w * (np.abs(ov2) ** 2)).sum(axis=1, keepdims=True) / k_cnt
            self.kappa = _norm(self.kappa + np.float32(eta_k) * (hebb - decay * self.kappa), axis=1).astype(np.complex64)

        res = np.abs(self.phi @ self.kappa.conj().T)
        pos_mins, neg_maxs = [], []
        for j in range(self.n_sk):
            pm = float(res[self.type_mask[:, j], j].min())
            nm = float(res[~self.type_mask[:, j], j].max())
            self.theta[j] = 0.5 * (pm + nm)
            pos_mins.append(pm)
            neg_maxs.append(nm)
        return min(pos_mins), max(neg_maxs)

    def _laplacian(self, z):
        g = z.reshape(-1, self.side, self.side)
        lap = (
            np.roll(g, 1, axis=1) + np.roll(g, -1, axis=1)
            + np.roll(g, 1, axis=2) + np.roll(g, -1, axis=2)
            - 4.0 * g
        )
        return lap.reshape(z.shape)

    def evolve_multi_slot_validity(self, arg_indices, req_sk_indices, steps=25, dt=0.15, gamma=0.85, D=0.01):
        """Coupled multi-slot Stuart-Landau standing-wave ODE with per-carrier thresholds."""
        B, arity = arg_indices.shape
        Z = [self.phi[arg_indices[:, s]].astype(np.complex64).copy() for s in range(arity)]
        K = [self.kappa[req_sk_indices[:, s]] for s in range(arity)]
        TH = [self.theta[req_sk_indices[:, s]] for s in range(arity)]

        for _ in range(steps):
            margins = [np.abs(np.sum(K[s].conj() * Z[s], axis=-1)) - TH[s] for s in range(arity)]
            m_min = margins[0]
            for s in range(1, arity):
                m_min = np.minimum(m_min, margins[s])
            gate = (1.0 / (1.0 + np.exp(-np.clip(50.0 * m_min, -30, 30)))).astype(np.float32)
            g = gate[:, None]
            for s in range(arity):
                ns = np.sum(np.abs(Z[s]) ** 2, axis=-1, keepdims=True)
                Z[s] = Z[s] + np.float32(dt) * (
                    ((np.float32(1.6) * g - np.float32(gamma)) - np.float32(0.75) * ns) * Z[s]
                    + np.float32(D) * self._laplacian(Z[s])
                )

        prod_e = np.ones(B, dtype=np.float64)
        for s in range(arity):
            prod_e *= np.sum(np.abs(Z[s]) ** 2, axis=-1)
        return prod_e ** (1.0 / arity)

    def resonant_mask(self, sk_idx):
        """Hard FEL resonance mask for carrier sk_idx directly from the 256-unit field."""
        ov = np.abs(self.phi @ self.kappa[sk_idx].conj())
        return ov >= self.theta[sk_idx]


def test_rich_multi_arity(field, rng):
    """Test 1-, 2-, and 3-slot FEL validity against HARD sibling-type negatives."""
    # Sibling-type pairs that share a parent (e.g., person/animal/plant_life are ALL organisms!)
    sibling_neg = {
        "person": ["animal", "plant_life"],
        "animal": ["person", "plant_life"],
        "plant_life": ["animal", "person"],
        "artifact": ["matter_entity", "organism"],
        "matter_entity": ["artifact", "organism"],
        "event": ["attribute_entity", "cognition", "group"],
        "attribute_entity": ["event", "cognition"],
        "cognition": ["event", "attribute_entity"],
        "group": ["event", "cognition"],
    }

    # Realistic multi-arity FEL templates over the 12 rich argument types
    templates = {
        1: [
            ("person",), ("animal",), ("plant_life",), ("artifact",), ("matter_entity",), ("event",), ("cognition",),
        ],
        2: [
            ("person", "artifact"),      # e.g. person builds/uses artifact
            ("animal", "plant_life"),    # e.g. animal grazes plant_life
            ("artifact", "matter_entity"), # e.g. artifact made_of matter_entity
            ("person", "cognition"),     # e.g. person understands cognition
            ("event", "attribute_entity"), # e.g. event has_property attribute
            ("group", "event"),          # e.g. group organizes event
        ],
        3: [
            ("person", "artifact", "person"),       # person gives artifact to person
            ("person", "matter_entity", "artifact"), # person crafts matter into artifact
            ("animal", "plant_life", "group"),      # animal brings plant to group
            ("person", "cognition", "event"),       # person applies cognition in event
        ],
    }

    print("=== 1. Zero-Shot Rich 12-Type Multi-Arity FEL Validity (Hard Sibling-Type Negatives) ===")
    for arity in (1, 2, 3):
        B = 400
        pos_args = np.zeros((B, arity), dtype=np.int32)
        neg_args = np.zeros((B, arity), dtype=np.int32)
        req_sk = np.zeros((B, arity), dtype=np.int32)
        tlist = templates[arity]

        for i in range(B):
            sig = tlist[i % len(tlist)]
            sks = [field.sk_ix[t] for t in sig]
            req_sk[i] = sks
            for s, sk in enumerate(sks):
                pos_args[i, s] = int(rng.choice(np.flatnonzero(field.type_mask[:, sk])))
            neg_args[i] = pos_args[i].copy()
            # Corrupt EXACTLY ONE slot with a hard sibling type (not in required type!)
            cs = int(rng.integers(arity))
            req_name = sig[cs]
            sibs = sibling_neg[req_name]
            sib_sk = field.sk_ix[sibs[int(rng.integers(len(sibs)))]]
            cand = np.flatnonzero(field.type_mask[:, sib_sk] & (~field.type_mask[:, sks[cs]]))
            neg_args[i, cs] = int(rng.choice(cand))

        ep = field.evolve_multi_slot_validity(pos_args, req_sk)
        en = field.evolve_multi_slot_validity(neg_args, req_sk)
        auc = float(((ep[:, None] - en[None, :]) > 0).mean() + 0.5 * ((ep[:, None] - en[None, :]) == 0).mean())
        acc = 0.5 * ((ep > 0.3).mean() + (en <= 0.3).mean())
        print(
            f"  Arity {arity} (sibling negatives) | AUC {auc:.4f} | acc {100*acc:5.1f}% | "
            f"energy legal={ep.mean():.3f} vs illegal={en.mean():.3f}"
        )


def test_real_multihop(field, rng):
    """Test 2-, 3-, and 4-hop noisy compositional reasoning over real GWM+ConceptNet FEL facts."""
    adj = {}
    rev = {}
    n_raw = n_fel = 0
    with gzip.open(os.path.join(ROOT, ".cache_qa", "typed_conceptnet.tsv.gz"), "rt") as f:
        for line in f:
            r, a, b = line.rstrip("\n").split("\t")
            if r not in FACT_SIGNATURES:
                continue
            a2, b2 = a.replace("_", " "), b.replace("_", " ")
            if a2 not in field.ix or b2 not in field.ix or a2 == b2:
                continue
            n_raw += 1
            ia, ib = field.ix[a2], field.ix[b2]
            ta, tb = FACT_SIGNATURES[r]
            if field.type_mask[ia, field.sk_ix[ta]] and field.type_mask[ib, field.sk_ix[tb]]:
                n_fel += 1
                adj.setdefault(ia, []).append((r, ib))
                rev.setdefault(ib, []).append((r, ia))

    # Build a focused evaluation subgraph of concepts that participate in real multi-hop chains
    # so we can also test noisy decoding against a realistic 2,000-concept active candidate pool
    # (1,000 chain-active + 1,000 random distractors from all 69,279 GWM concepts)
    active_nodes = sorted(set(adj.keys()) | set(rev.keys()))
    print(f"\n=== 2. Real-World Multi-Hop Reasoning over GWM FEL Facts ({n_fel:,} FEL-legal triples / {n_raw:,} raw, {len(active_nodes):,} concepts) ===")

    # Precompute hard FEL resonance masks from the 256-unit field
    res_masks = {sk: field.resonant_mask(field.sk_ix[sk]) for sk in field.slot_kinds}

    # Build candidate pool of 2,000 concepts (active + distractors across all 12 types)
    active_set = set(active_nodes)
    extra = [i for i in rng.choice(field.n, size=3000, replace=False) if i not in active_set][:1000]
    pool = np.array(active_nodes[:1000] + extra, dtype=np.int32)
    pool_pos = {int(idx): pos for pos, idx in enumerate(pool)}
    pool_phi = field.phi[pool]  # (P, 256)
    pool_res = {sk: res_masks[sk][pool] for sk in field.slot_kinds}

    # Restrict chains to nodes inside pool[:1000] so every ground-truth node is in the 2,000-concept pool
    pool_adj = {u: [(r, v) for (r, v) in vs if v in pool_pos] for u, vs in adj.items() if u in pool_pos}

    # Sample 2-, 3-, and 4-hop simple factual chains
    sigma = 6.5  # Heavy motif noise in 256-unit space
    for hops in (2, 3, 4):
        chains = []
        starts = [u for u, vs in pool_adj.items() if vs]
        attempts = 0
        while len(chains) < 200 and attempts < 20000:
            attempts += 1
            u = starts[int(rng.integers(len(starts)))]
            nodes = [u]
            rels = []
            ok = True
            for _ in range(hops):
                nxt = [(r, v) for (r, v) in pool_adj.get(nodes[-1], []) if v not in nodes]
                if not nxt:
                    ok = False
                    break
                r, v = nxt[int(rng.integers(len(nxt)))]
                rels.append(r)
                nodes.append(v)
            if ok:
                chains.append((nodes, rels))

        if not chains:
            print(f"  {hops}-hop: no chains found")
            continue

        t_h = time.perf_counter()
        exact_lookup = exact_fel = 0
        hop_acc_lookup = hop_acc_fel = 0
        illegal_lookup = illegal_fel = 0
        total_steps = len(chains) * (hops + 1)

        for nodes, rels in chains:
            # Generate noisy observations of every node in the chain (256-unit complex field)
            noisy = []
            for u in nodes:
                noise = (rng.standard_normal(field.M) + 1j * rng.standard_normal(field.M)).astype(np.complex64)
                noise = noise / np.linalg.norm(noise)
                z = field.phi[u] + np.float32(sigma) * noise
                noisy.append(z / np.linalg.norm(z))

            # Required FEL type at each position along the chain (from adjacent relation signatures)
            req_types = []
            for pos in range(hops + 1):
                reqs = set()
                if pos < hops:
                    reqs.add(FACT_SIGNATURES[rels[pos]][0])
                if pos > 0:
                    reqs.add(FACT_SIGNATURES[rels[pos - 1]][1])
                req_types.append(reqs)

            # A. Unconstrained lookup (nearest motif in 2,000-concept pool)
            pred_lk = []
            for pos, z in enumerate(noisy):
                scores = np.real(pool_phi @ z.conj())
                p = int(pool[int(np.argmax(scores))])
                pred_lk.append(p)
                if p == nodes[pos]:
                    hop_acc_lookup += 1
                if not all(field.type_mask[p, field.sk_ix[t]] for t in req_types[pos]):
                    illegal_lookup += 1
            if pred_lk == nodes:
                exact_lookup += 1

            # B. Hard FEL-gated bidirectional wave propagation across the chain!
            # Unary log-scores masked by hard FEL resonance barrier (-1e9 for illegal types)
            unary = []
            for pos, z in enumerate(noisy):
                s = np.real(pool_phi @ z.conj()).astype(np.float64) * 6.0
                legal = np.ones(len(pool), dtype=bool)
                for t in req_types[pos]:
                    legal &= pool_res[t]
                s = np.where(legal, s, -1e9)
                unary.append(s)

            # Exact max-sum bidirectional wave over FEL-legal factual transitions
            dp = [unary[0].copy()]
            back = []
            for h in range(hops):
                prev = dp[-1]
                cur = np.full(len(pool), -1e9, dtype=np.float64)
                bp = np.full(len(pool), -1, dtype=np.int32)
                r_req = rels[h]
                for u_idx, edges in pool_adj.items():
                    pu = pool_pos[u_idx]
                    if prev[pu] <= -1e8:
                        continue
                    for r_e, v_idx in edges:
                        if r_e != r_req:
                            continue
                        pv = pool_pos[v_idx]
                        if unary[h + 1][pv] <= -1e8:
                            continue
                        cand_score = prev[pu] + unary[h + 1][pv]
                        if cand_score > cur[pv]:
                            cur[pv] = cand_score
                            bp[pv] = pu
                dp.append(cur)
                back.append(bp)

            # Backtrack highest-resonance legal trajectory
            end_p = int(np.argmax(dp[-1]))
            traj_pos = [end_p]
            for h in range(hops - 1, -1, -1):
                traj_pos.append(int(back[h][traj_pos[-1]]))
            traj_pos.reverse()
            pred_fel = [int(pool[p]) for p in traj_pos]

            for pos, p in enumerate(pred_fel):
                if p == nodes[pos]:
                    hop_acc_fel += 1
                if not all(field.type_mask[p, field.sk_ix[t]] for t in req_types[pos]):
                    illegal_fel += 1
            if pred_fel == nodes:
                exact_fel += 1

        ms = 1000.0 * (time.perf_counter() - t_h) / len(chains)
        print(
            f"  {hops}-hop ({len(chains)} chains, sigma={sigma}) | "
            f"Exact chain: Lookup {100*exact_lookup/len(chains):5.1f}% vs FEL Wave {100*exact_fel/len(chains):5.1f}% | "
            f"Illegal: Lookup {100*illegal_lookup/total_steps:5.2f}% vs FEL Wave {100*illegal_fel/total_steps:5.2f}% | "
            f"{ms:.2f} ms/chain"
        )


def main():
    t0 = time.perf_counter()
    kinds, _ = load_gwm_fel()
    field = RichGWMFELField(kinds, side=16, seed=0)
    print(
        f"Loaded ALL {field.n:,} GWM FEL kinds with {field.n_sk} rich FEL argument types "
        f"into 16x16=256 units ({field.n/field.M:.1f}x superposition, {field.memory_mb():.1f} MB RAM)"
    )

    cross0 = field.max_carrier_crosstalk()
    t_pl = time.perf_counter()
    pos_min, neg_max = field.learn_local_plasticity(epochs=35)
    t_pl = time.perf_counter() - t_pl
    cross1 = field.max_carrier_crosstalk()
    print(
        f"Local plasticity (35 epochs, {t_pl:.1f}s CPU): "
        f"crosstalk {cross0:.4f} -> {cross1:.5f} | worst-case gap across all 12 carriers: "
        f"min_pos={pos_min:.3f} vs max_neg={neg_max:.3f}"
    )

    rng = np.random.default_rng(42)
    samp = rng.choice(field.n, size=500, replace=False)
    self_dec = float((np.argmax(np.real(field.phi[samp] @ field.phi.conj().T), axis=1) == samp).mean())
    print(f"Concept identity across 69,279 concepts: {100*self_dec:.1f}% exact self-decoding\n")

    test_rich_multi_arity(field, rng)
    test_real_multihop(field, rng)
    print(f"\nDone in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
