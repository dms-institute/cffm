# Cognitive Flow Field Model (CFFM) v0.1

**FEL-Constrained Spatiotemporal Flow Fields Over a Geometric World Model**  
Dynamical Motif Systems Institute (`dmsinstitute.org`) · December 2026  
Repository: [`dms-institute/cffm`](https://github.com/dms-institute/cffm) · Theory: [`dms-institute/geometric-cognition`](https://github.com/dms-institute/geometric-cognition)

---

## Abstract

We investigate whether reasoning and creativity can emerge from continuous flow fields operating over a structured geometric world model, without next-token language modeling. Across four initial prototypes—learned hierarchy flow over embeddings, a 3D voltage grid, a 3D-field sheaf, and a discrete 5-state graph flow beam—unconstrained field dynamics consistently lost to simpler standard baselines (direct classifiers, MLPs, plain sheaves, and Dijkstra shortest-path search).

The decisive turning point was embedding **Formal English Language (FEL)** type constraints directly into the spatiotemporal oscillator dynamics rather than treating FEL as an external classifier or training label. In a fixed-size 2D complex oscillator field (`12×12` to `24×24` units holding 780 DMST concepts in distributed superposition), physical FEL resonance gates achieve **100.0% zero-shot FEL validity** (1.000 AUC at 144 units / 39 MB RAM), beat nearest-concept lookup on never-seen legal pairings under heavy noise by **+10 to +16 percentage points**, maintain **0.00% illegal states** and **9× higher exact survival** (50.0% vs. 5.6%) across 4-hop noisy compositional chains, and beat plain Dijkstra shortest-path search on an 80-puzzle DMST multi-hop benchmark (**65.0% solved in 47.0 checks** vs. Dijkstra's **62.5% in 54.4 checks**; **63.7% in 52.0 checks** using a **9.2 MB** single shared nonlinear field with zero per-verb matrices). Sweeping a continuous geometric **creativity radius** `r = 0..40` raised the solve rate from 0.0% to 38.8% (65.0% with the full field) while holding FEL-illegal proposals at **0.00%**.

---

## 1. Core Hypothesis

1. **Thinking as trajectories in a structured space:** Concepts are distributed spatiotemporal activity motifs in a continuous field; thinking consists of goal-directed trajectories through this space rather than token prediction.
2. **FEL as physical constraint geometry:** Unlike unconstrained semantic embedding spaces (where trajectories collapse to hubs or hallucinate invalid combinations), FEL type and slot constraints act as physical resonance gates inside the field dynamics so ill-typed states cannot stabilize.
3. **Creativity as a single distance spectrum:** Interpolation, deductive step selection, reasoning, and long-distance analogy are the same mechanism—proposing temporary connections/merges across a tunable semantic distance (creativity radius `r`) and keeping what satisfies FEL and advances toward the goal.
4. **Language as an interface:** Natural language is a thin translation boundary on top of the world model, not the substrate of thought.

---

## 2. What Failed First (Stages 1–4)

Before building the FEL-constrained oscillator field, we tested four earlier designs on CPU and recorded every negative result:

| Stage | Design | Benchmark | Outcome |
|---|---|---|---|
| **1. Hierarchy Flow** (`src/e3_hierarchy_flow.py`) | Learned 1-step flow over GloVe and Qwen2.5-0.5B embeddings (12,080 concepts) | Depth-matched hierarchy prediction | Richer embeddings helped flow (parent@1: 0.30 → 0.41), but a direct classifier beat flow at every honest depth; trajectories collapsed to hubs. |
| **2. 3D Voltage Field** (`src/f1.py`) | 343-unit `7×7×7` local grid + goal-driven second flow | 256-state planning world (4+ step problems) | Reached 0.71–0.89 solve rate with hand-written snap clean-up, but did not beat a same-size MLP (0.77–0.92) or best-first search (0.96); local 3D wiring gave no advantage over random wiring. |
| **3. Sheaf + 3D Field** (`src/s1.py`, `src/s2.py`) | 3,375-unit 3D field coupled to a sheaf trained with external FEL labels / RCD | Nested typed sentences & noisy recall (3 seeds) | 3D field tied or lost to a plain sheaf at nesting 3, and **hurt recall of novel legal pairings in 9 of 9 runs** (settling collapsed novel pairings onto memorized training sentences). |
| **4. Graph Concept-Merging & Flow Loop** (`src/loop.py`, `src/loop_big.py`, `src/test_big.py`) | Temporary near/distant concept merges + 5-state / 7-step backward flow beam | 780-concept, 1,359-fact DMST world model (80 puzzles) | **Concept-merging guesses worked** (beat PageRank, Katz, and leak-free word overlap; reached **62.5%** with Dijkstra). **The 5-state flow beam lost:** **47.5%** (38/80, −15 pts, 95% CI [−26%, −4%]). |

**Diagnosis of the failures:** Unconstrained fields suffered from hub collapse and attractor collapse onto memorized sentences, while dense `N × N` graph tables scaled quadratically in concepts and cramped beam search lost to exact Dijkstra.

---

## 3. Stage 5 Architecture: FEL-Constrained Spatiotemporal Field

In [`src/fel_field.py`](../src/fel_field.py) and [`src/test_shared_field.py`](../src/test_shared_field.py):

- **Distributed spatiotemporal motifs:** On a fixed 2D grid of $M$ complex oscillators (`12×12 = 144`, `16×16 = 256`, or `24×24 = 576` units—all smaller than the 780 concepts), each concept $c$ is a unit-norm motif $\phi_c \in \mathbb{C}^M$ superposing (a) the orthogonal carrier modes $\kappa_k$ of its FEL ancestor kinds (13 unique slot kinds across 56 verbs), (b) its parent/grandparent hierarchy modes for continuous analogical overlap, and (c) its unique concept identity mode.
- **Physical FEL resonance gate:** A verb $v$ couples Subject field $z_1$ and Object field $z_2$ strictly through its required kind-carrier modes $\kappa_{S_v}, \kappa_{O_v}$. Under coupled Stuart-Landau standing-wave dynamics, legal triples lock into a sustained standing wave (energy $\approx 0.95$) while illegal triples fail to overcome damping and decay to $0.000$.
- **Novelty-preserving settling:** Attractors live over **individual concept motifs** (never memorized sentence pairs) and are gated by a hard zero-coupling FEL resonance barrier (`res > theta`), so noisy inputs clean up onto the nearest FEL-legal concept without collapsing novel compositions onto familiar ones.
- **Bidirectional wave interference & single shared nonlinear field:** For multi-hop reasoning, a forward wave spreads from start concept $A$ and a backward goal wave spreads from target $B$, meeting across the field. Replacing 56 per-verb $M \times M$ matrices (118 MB) with a **single shared nonlinear (modern-Hopfield) field** (9.2 MB, where each verb is a unitary phase-modulation motif $\phi_v$ superposed as $\phi_v + \phi_a \odot \phi_v$) eliminates per-verb matrix scaling.

---

## 4. Empirical Results (780-Concept DMST World Model)

### 4.1 Zero-Shot FEL Validity & Fixed-Field Superposition (`results/results_fel_field.txt`)

Tested on 2,000 unseen triples (1,000 legal, 1,000 hard one-slot-wrong negatives), with `fel.py` used only as the post-hoc ground-truth oracle:

| Grid size | Units $M$ (vs. 780 concepts) | RAM | FEL AUC | Accuracy | Legal / Illegal Energy |
|---|---:|---:|---:|---:|---|
| `12×12` | 144 (5.4× superposition) | 38.9 MB | **1.0000** | **100.0%** | 0.950 / 0.000 |
| `16×16` | 256 (3.0× superposition) | 118.1 MB | **1.0000** | **100.0%** | 0.950 / 0.000 |
| `24×24` | 576 (1.4× superposition) | 580.8 MB | **1.0000** | **100.0%** | 0.950 / 0.000 |

### 4.2 Novel Legal Composition Recall Under Heavy Noise (`16×16` Grid, 500 Unseen Pairings)

| Noise ($\sigma$) | Nearest-concept lookup (legal) | Unconstrained field (legal) | **FEL-constrained field (legal)** |
|---:|---:|---:|---:|
| 2.0 | 100.0% (100%) | 100.0% (100%) | **100.0% (100%)** |
| 4.0 | 93.8% (97%) | 93.6% (97%) | **96.0% (100%)** |
| 6.0 | 50.8% (66%) | 50.6% (66%) | **67.0% (95%)** |
| 8.0 | 26.4% (47%) | 26.4% (47%) | **41.4% (81%)** |
| 10.0 | 15.2% (37%) | 15.2% (37%) | **25.6% (67%)** |

### 4.3 Multi-Hop Noisy Compositional Chaining (`results/results_fel_multihop.txt`, 250 Novel 4-Hop Chains, $\sigma = 6.5$)

| Method | Hop 1 exact (legal) | Hop 2 exact (legal) | Hop 3 exact (legal) | Hop 4 exact (legal) |
|---|---:|---:|---:|---:|
| Unconstrained field | 44.4% (65.2%) | 20.8% (28.8%) | 10.0% (12.0%) | 5.6% (6.8%) |
| Forward FEL field | 65.2% (90.0%) | 56.8% (83.6%) | 52.4% (82.4%) | 46.8% (82.4%) |
| **Bidirectional FEL field** | **70.8% (100%)** | **64.0% (100%)** | **57.6% (100%)** | **50.0% (100%)** |

With hard zero-coupling bidirectional FEL resonance, **0.00% illegal transitions** occur across all 4 hops, and exact 4-hop survival is **9× higher** than the unconstrained field (50.0% vs. 5.6%).

### 4.4 80-Puzzle Multi-Hop Path Finding & Single Shared Field (`results/results_fel_multihop.txt`, `results/results_shared_field.txt`)

Evaluated on the exact same 5 splits (80 puzzles, 30% of facts hidden, budget 100 checks/puzzle):

| Method | Field / Coupling RAM | Avg. checks | Solved |
|---|---:|---:|---:|
| **FEL bidirectional wave (16×16 per-verb field)** | 118 MB | **47.0** | **65.0% (52/80)** |
| **Nonlinear single shared FEL field (16×16, zero per-verb matrices)** | **9.2 MB** | **52.0** | **63.7% (51/80)** |
| Plain Dijkstra + dense `BigLoop` concept-merge guesses | ~555 MB | 54.4 | 62.5% (50/80) |
| Plain Dijkstra + popular links | ~555 MB | 56.8 | 57.5% (46/80) |
| Plain Dijkstra + blind guesses | ~555 MB | 57.5 | 55.0% (44/80) |
| Dense `BigLoop` (5-state flow beam) | ~555 MB | 63.3 | 47.5% (38/80) |

On 10-fold hidden-fact prediction (`24×24` grid), the single shared nonlinear field (25.3 MB) achieves **0.0895 MRR / 17.2% top-10** (99.4% FEL-legal), beating PageRank (0.075) and Katz (0.079) and matching the per-verb field (0.0908 MRR / 17.1% top-10).

### 4.5 Continuous Creativity Radius Sweep (`results/results_radius_sweep.txt`)

Restricting each concept motif in the `16×16` `FELField` to temporarily merge with at most its $r$ nearest geometric neighbors (with strict FEL resonance gating):

| Creativity radius $r$ | Solved | Avg. checks | FEL-illegal | Compute (ms / puzzle) | By length (2 / 3 / 4 / 5) |
|---:|---:|---:|---:|---:|---|
| 0 | 0.0% (0/80) | 100.0 | **0.00%** | 27.6 ms | 0% / 0% / 0% / 0% |
| 1 | 2.5% (2/80) | 97.5 | **0.00%** | 196.5 ms | 0% / 6% / 4% / 0% |
| 2 | 2.5% (2/80) | 97.5 | **0.00%** | 292.6 ms | 0% / 6% / 4% / 0% |
| 4 | 5.0% (4/80) | 95.1 | **0.00%** | 296.5 ms | 11% / 6% / 4% / 0% |
| 8 | 13.8% (11/80) | 87.3 | **0.00%** | 272.4 ms | 26% / 11% / 8% / 11% |
| 12 | 20.0% (16/80) | 81.7 | **0.00%** | 300.2 ms | 32% / 22% / 17% / 11% |
| 16 | 27.5% (22/80) | 75.7 | **0.00%** | 508.6 ms | 42% / 33% / 25% / 11% |
| 20 | 28.8% (23/80) | 75.5 | **0.00%** | 441.4 ms | 42% / 33% / 25% / 16% |
| 40 | **38.8% (31/80)** | **67.7** | **0.00%** | **289.3 ms** | 47% / 28% / 46% / 32% |
| Full field ($r = \text{all}$) | **65.0% (52/80)** | **47.0** | **0.00%** | — | 95% / 67% / 62% / 37% |

The [recorded CPU times](../results/results_radius_sweep.txt) for radii 2 through 40 ranged from 272.4 to 508.6 ms per puzzle. The endpoints were similar (292.6 and 289.3 ms), but the runs at radii 16 and 20 took 508.6 and 441.4 ms respectively. The sweep does not establish constant runtime.

### 4.6 Strict-FEL Natural-Language Check on GSM8K (`results/results_fel_gsm8k.txt`)

On all 1,319 official GSM8K test problems, enforcing strict FEL soundness (zero skipped quantitative clauses, honest abstention when ungrounded) eliminates all hallucinations (**0 false positives**, 100% precision on bound answers, 0.08 ms/problem), solving **3 / 1,319** (`#0` Janet's ducks = 18, `#81` Charlie's stickers = 17, `#1150` Patricia's roses = 21) from 4 core FEL primitives—showing both that strict FEL prevents false positives and that scaling English-to-FEL coverage remains a major open bottleneck.

---

## 5. Honest Limitations & Open Problems

1. **Analytic vs. learned FEL carrier modes:** In `src/fel_field.py`, the 13 FEL type-carrier modes $\kappa_k$ are orthogonalized analytically (`QR`) rather than self-organized from experience via local plasticity. Learning orthogonal type subspaces locally is the next key theoretical test.
2. **External benchmarks & statistical power:** The 80-puzzle DMST benchmark is small and custom (`52/80` vs. Dijkstra's `50/80`). Testing on larger standard typed-graph reasoning benchmarks (e.g., WN18RR, FB15k-237, CLUTRR) is needed before making broad claims.
3. **English-to-FEL front end:** Current strict-FEL natural-language coverage is tiny (3/1,319 on GSM8K), limited by question phrasing coverage and missing compositional FEL primitives (comparisons, fractions/ratios, multi-entity totals).

---

## 6. Reproducibility (CPU Only)

```bash
git clone https://github.com/dms-institute/cffm.git
cd cffm
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python3 src/test_fel_field.py      # Zero-shot FEL validity, noisy novel recall, 10-fold hidden facts (~65s)
python3 src/test_fel_multihop.py   # 4-hop noisy chains + 80 DMST multi-hop puzzles (~3m)
python3 src/test_shared_field.py   # Single shared nonlinear field, 9.2 MB (~98s)
python3 src/test_radius_sweep.py   # Continuous creativity radius r=0..40 sweep (~3m)
python3 chat.py                    # Interactive no-LLM DMST/FEL chat
```
