"""FEL-constrained spatiotemporal activity field (CFFM prototype).

Concepts are distributed spatiotemporal motifs on a fixed-size 2D grid of coupled
complex oscillators (Stuart-Landau / wave dynamics, M units total).
- Each concept motif superposes a unique identity pattern with the carrier modes
  of its entire FEL type hierarchy (ancestor kinds).
- Verbs act as physical resonance gates coupling the Subject and Object fields:
  a triple (subject, verb, object) only sustains a standing wave when both
  arguments resonate with the verb's required kind-carrier modes.
- Settling projects noisy states onto the FEL-valid manifold and local single-concept
  attractors (never memorized sentence pairs), preserving novel legal compositions.
- Known facts are stored as fixed-size M x M Hebbian couplings between motifs,
  so memory scales with field size M rather than O(N^2) in the number of concepts.
"""
import numpy as np


def _normalize(x, axis=-1, eps=1e-12):
    nrm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(nrm, eps)


class FELField:
    """Fixed-size 2D spatiotemporal oscillator field with intrinsic FEL resonance."""

    def __init__(self, kinds, verbs, side=16, seed=0, alpha_type=0.45, alpha_hier=0.25):
        """
        kinds: dict[str, tuple[str, ...]]  concept -> (parent_kind, ...)
        verbs: dict[str, tuple]            verb -> (..., subj_kind, obj_kind)
        side:  spatial grid side length (M = side * side complex oscillator units)
        """
        self.rng = np.random.default_rng(seed)
        self.side = side
        self.M = side * side
        self.K = list(kinds)
        self.n = len(self.K)
        self.ix = {k: i for i, k in enumerate(self.K)}
        self.V = list(verbs)
        self.vi = {v: i for i, v in enumerate(self.V)}
        self.verbs = verbs

        # Build ancestor chains for every concept
        self.ancestors = {}
        for k in self.K:
            chain = [k]
            cur = k
            while cur in kinds:
                cur = kinds[cur][0]
                chain.append(cur)
            if "object" not in chain:
                chain.append("object")
            self.ancestors[k] = chain

        # Unique slot kinds required by FEL verbs
        self.slot_kinds = sorted({verbs[v][3] for v in self.V} | {verbs[v][4] for v in self.V})
        self.sk_ix = {sk: i for i, sk in enumerate(self.slot_kinds)}
        self.n_sk = len(self.slot_kinds)

        # Build orthogonal spatiotemporal carrier modes for the FEL slot kinds
        # (occupying a dedicated orthogonal subspace of the M-unit field so type
        # resonance has zero crosstalk with concept-identity modes).
        raw = self.rng.standard_normal((self.M, self.M)) + 1j * self.rng.standard_normal((self.M, self.M))
        Q, _ = np.linalg.qr(raw)
        # First n_sk orthonormal spatial modes = FEL type-carrier modes kappa_k
        self.kappa = Q[:, :self.n_sk].T.copy()  # (n_sk, M)
        # Distinct temporal oscillation frequencies for each type carrier
        self.omega_type = np.linspace(0.3, 1.5, self.n_sk)
        # Remaining (M - n_sk) orthonormal basis = identity + hierarchy subspace
        self.id_basis = Q[:, self.n_sk:]  # (M, M - n_sk)
        d_id = self.M - self.n_sk

        # Parent and grandparent hierarchy modes (for continuous analogical merging)
        all_parents = sorted({kinds[k][0] for k in self.K})
        par_codes = {
            p: _normalize(self.rng.standard_normal(d_id) + 1j * self.rng.standard_normal(d_id))
            for p in all_parents
        }
        # Unique identity code per concept in the orthogonal complement
        id_raw = self.rng.standard_normal((self.n, d_id)) + 1j * self.rng.standard_normal((self.n, d_id))
        id_codes = _normalize(id_raw, axis=1)

        # Construct each concept's distributed spatiotemporal motif phi_c in C^M
        # Superposes: (1) FEL slot-kind carrier modes, (2) parent/grandparent modes, (3) unique identity
        self.phi = np.zeros((self.n, self.M), dtype=np.complex128)
        self.phi_id = np.zeros((self.n, self.M), dtype=np.complex128)
        self.type_mask = np.zeros((self.n, self.n_sk), dtype=np.float64)

        for i, k in enumerate(self.K):
            anc = set(self.ancestors[k])
            # Type-carrier superposition (equal amplitude per satisfied slot kind)
            t_vec = np.zeros(self.M, dtype=np.complex128)
            for j, sk in enumerate(self.slot_kinds):
                if sk in anc:
                    self.type_mask[i, j] = 1.0
                    t_vec += self.kappa[j]
            # Normalize type-carrier part so every concept has consistent carrier energy
            t_vec_norm = _normalize(t_vec)

            # Identity + hierarchical parent/grandparent superposition
            p1 = kinds[k][0]
            p2 = kinds[p1][0] if p1 in kinds else "object"
            h_vec = par_codes[p1] + 0.35 * par_codes.get(p2, 0.0)
            h_vec = _normalize(h_vec)
            id_part = _normalize((1.0 - alpha_hier) * id_codes[i] + alpha_hier * h_vec)
            id_full = self.id_basis @ id_part  # orthogonal to all kappa_k

            self.phi_id[i] = id_full
            self.phi[i] = np.sqrt(alpha_type) * t_vec_norm + np.sqrt(1.0 - alpha_type) * id_full
            self.phi[i] = _normalize(self.phi[i])

        # Precompute each concept's minimum resonance strength on its own valid slot kinds
        # (used only to set the physical threshold theta of the nonlinear resonance gate)
        # Note: a concept with d active slot kinds has |<kappa_k, phi_c>| = sqrt(alpha_type / d).
        max_d = max(int(self.type_mask.sum(1).max()), 1)
        self.theta = 0.5 * np.sqrt(alpha_type / max_d)

        # Verb slot-kind indices
        self.v_subj = np.array([self.sk_ix[verbs[v][3]] for v in self.V], dtype=np.int32)
        self.v_obj = np.array([self.sk_ix[verbs[v][4]] for v in self.V], dtype=np.int32)

        # Hebbian M x M associative couplings per verb (populated via store_facts)
        self.W_fwd = np.zeros((len(self.V), self.M, self.M), dtype=np.complex128)
        self.W_bwd = np.zeros((len(self.V), self.M, self.M), dtype=np.complex128)
        self.has_facts = False

    def _laplacian(self, z):
        """2D spatial diffusion on the side x side grid (periodic boundaries)."""
        g = z.reshape(-1, self.side, self.side)
        lap = (
            np.roll(g, 1, axis=1) + np.roll(g, -1, axis=1)
            + np.roll(g, 1, axis=2) + np.roll(g, -1, axis=2)
            - 4.0 * g
        )
        return lap.reshape(z.shape)

    def motif(self, idx, t=0.0):
        """Evaluate spatiotemporal motif(s) at time t."""
        # Type-carrier components oscillate at their carrier frequencies; identity at base freq
        z = self.phi[idx].copy()
        if t != 0.0:
            # Project onto type carriers and rotate phases in time
            coeffs = z @ self.kappa.conj().T  # (..., n_sk)
            z_type = coeffs @ self.kappa
            z_id = z - z_type
            z_type_t = (coeffs * np.exp(1j * self.omega_type * t)) @ self.kappa
            z = z_id * np.exp(1j * 0.2 * t) + z_type_t
        return z

    def resonance_gate(self, z1, z2, v_idx, beta_gate=40.0):
        """Physical FEL coincidence resonance between Subject z1, Verb v, and Object z2.

        Returns gate G in (0, 1) and individual slot resonances (r1, r2).
        """
        k1 = self.kappa[self.v_subj[v_idx]]  # (..., M)
        k2 = self.kappa[self.v_obj[v_idx]]   # (..., M)
        r1 = np.abs(np.sum(k1.conj() * z1, axis=-1))
        r2 = np.abs(np.sum(k2.conj() * z2, axis=-1))
        r_min = np.minimum(r1, r2)
        gate = 1.0 / (1.0 + np.exp(-np.clip(beta_gate * (r_min - self.theta), -30, 30)))
        return gate, r1, r2

    def evolve_validity(self, subj_idx, verb_idx, obj_idx, steps=25, dt=0.15, gamma=0.85, D=0.01):
        """Test FEL validity purely by continuous spatiotemporal field dynamics.

        Evolves coupled Stuart-Landau oscillators (z1, z2) under damping -gamma*z,
        weak spatial diffusion D*lap(z), and nonlinear FEL resonance gain.
        Illegal triples cannot sustain amplitude and decay toward 0;
        legal triples lock into a sustained standing wave with energy ~1.
        """
        z1 = self.phi[subj_idx].copy()
        z2 = self.phi[obj_idx].copy()
        if z1.ndim == 1:
            z1, z2 = z1[None, :], z2[None, :]
        v_idx = np.atleast_1d(verb_idx)

        for _ in range(steps):
            gate, _, _ = self.resonance_gate(z1, z2, v_idx)
            g = gate[:, None]
            # Stuart-Landau standing-wave dynamics:
            # Linear growth (1.6 * g - gamma) is positive iff FEL gate resonates (g ~ 1),
            # negative (-gamma) when illegal (g ~ 0). Cubic saturation caps amplitude at ~1.
            n1 = np.sum(np.abs(z1) ** 2, axis=-1, keepdims=True)
            n2 = np.sum(np.abs(z2) ** 2, axis=-1, keepdims=True)
            dz1 = ((1.6 * g - gamma) - 0.75 * n1) * z1 + D * self._laplacian(z1)
            dz2 = ((1.6 * g - gamma) - 0.75 * n2) * z2 + D * self._laplacian(z2)
            z1 = z1 + dt * dz1
            z2 = z2 + dt * dz2

        # Final standing-wave energy (geometric mean of both slots)
        e1 = np.sum(np.abs(z1) ** 2, axis=-1)
        e2 = np.sum(np.abs(z2) ** 2, axis=-1)
        return np.sqrt(e1 * e2)

    def settle_slot(self, z_noisy, verb_idx, slot=0, use_fel=True, steps=20, dt=0.25, beta_hop=32.0):
        """Settle a noisy spatiotemporal field state z_noisy in a verb slot.

        Uses continuous modern-Hopfield dynamics over *individual* concept motifs
        (not memorized sentences), gated by the verb's FEL resonance filter when
        use_fel=True. Illegal-type attractors are dynamically silenced by the
        verb's carrier resonance, letting novel legal pairings clean up accurately.
        """
        z = z_noisy.copy()
        single = z.ndim == 1
        if single:
            z = z[None, :]
        v_idx = np.atleast_1d(verb_idx)
        req_sk = self.v_subj[v_idx] if slot == 0 else self.v_obj[v_idx]  # (B,)

        # Resonance of every concept motif with each batch item's required verb slot
        # Computed purely via inner product with the verb's carrier mode kappa_sk
        if use_fel:
            k_req = self.kappa[req_sk]  # (B, M)
            # |<kappa_sk, phi_c>| for all concepts c: (B, n)
            res = np.abs(k_req.conj() @ self.phi.T)
            gate = 1.0 / (1.0 + np.exp(-np.clip(40.0 * (res - self.theta), -30, 30)))  # (B, n)
        else:
            gate = np.ones((len(z), self.n), dtype=np.float64)

        for _ in range(steps):
            # Overlap with individual concept motifs (identity + type)
            sim = np.real(z @ self.phi.conj().T)  # (B, n)
            # Suppress non-resonant (FEL-illegal) attractors via log(gate)
            logits = beta_hop * sim + np.log(np.maximum(gate, 1e-12))
            logits -= logits.max(axis=-1, keepdims=True)
            p = np.exp(logits)
            p /= p.sum(axis=-1, keepdims=True)
            target = p @ self.phi  # (B, M)
            z = z + dt * (-z + target)

        return z[0] if single else z

    def decode(self, z):
        """Read out nearest concept index from a field state z."""
        sim = np.real(z @ self.phi.conj().T)
        return np.argmax(sim, axis=-1)

    def store_facts(self, facts):
        """Store visible facts (a_idx, v_idx, b_idx) as fixed-size M x M Hebbian couplings."""
        self.W_fwd.fill(0)
        self.W_bwd.fill(0)
        by_v = [[] for _ in range(len(self.V))]
        for a, v, b in facts:
            by_v[v].append((a, b))
        for v, pairs in enumerate(by_v):
            if not pairs:
                continue
            aa = np.array([p[0] for p in pairs], dtype=np.int32)
            bb = np.array([p[1] for p in pairs], dtype=np.int32)
            Pa = self.phi_id[aa]  # (k, M)
            Pb = self.phi_id[bb]  # (k, M)
            scale = 1.0 / np.sqrt(len(pairs))
            self.W_fwd[v] = (Pb.T @ Pa.conj()) * scale
            self.W_bwd[v] = (Pa.T @ Pb.conj()) * scale
        self.has_facts = True

    def predict_from_field(self, a_idx, v_idx, direction=0, use_fel=True):
        """Predict missing end of a fact via continuous M x M field propagation.

        direction=0: given subject a_idx and verb v_idx, propagate forward to Object field.
        direction=1: given object a_idx and verb v_idx, propagate backward to Subject field.
        Returns scores over all concepts.
        """
        if direction == 0:
            z_out = self.W_fwd[v_idx] @ self.phi_id[a_idx]
            req_sk = self.v_obj[v_idx]
        else:
            z_out = self.W_bwd[v_idx] @ self.phi_id[a_idx]
            req_sk = self.v_subj[v_idx]

        scores = np.real(self.phi_id.conj() @ z_out)
        if use_fel:
            # Apply physical FEL resonance gate of the target slot
            res = np.abs(self.phi @ self.kappa[req_sk].conj())
            gate = 1.0 / (1.0 + np.exp(-np.clip(40.0 * (res - self.theta), -30, 30)))
            scores = np.where(gate > 0.5, scores, -1e9)
        return scores

    def memory_bytes(self):
        """Total memory of the field representation and Hebbian couplings."""
        return (
            self.kappa.nbytes
            + self.phi.nbytes
            + self.phi_id.nbytes
            + self.W_fwd.nbytes
            + self.W_bwd.nbytes
        )
