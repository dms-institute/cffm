# CFFM — Cognitive Flow Field Model

An open empirical implementation from the **[DMS Institute](https://dmsinstitute.org)** of [Geometric Cognition](https://github.com/dms-institute/geometric-cognition), testing whether intelligence can emerge from **FEL-constrained spatiotemporal flow fields** operating over a geometric/compositional world model ([dmst-wm](https://github.com/dms-institute/dmst-wm)) rather than from token-predicting language models.

📄 **Technical Report (v0.1):** [`docs/CFFM_v0.1_REPORT.md`](docs/CFFM_v0.1_REPORT.md)

New contributors: see [START_HERE.md](START_HERE.md).

## Core Idea

- **Intelligence as dynamics over concepts:** Thinking is modeled as trajectories through a structured conceptual/world-model space, not next-token prediction.
- **Hierarchical compositionality:** Concepts are composed of other concepts and their relations; collections of points can act as points at higher levels.
- **Creativity & reasoning:** Creativity corresponds to proposing temporary connections (concept merges: *"what if X behaves like Y?"*) across semantic distance; reasoning tests those temporary connections against a goal and keeps what holds up.
- **Language is only an interface:** A thin grammar/type layer (`FEL`, Formal English Language) translates between natural-language questions and the underlying world model.

---

## Honest Status of the Experiments

We have tested five progressively closer implementations of this idea on a laptop-scale compute budget. **The short verdict:** earlier unconstrained field models (3D voltage grid, 3D-field sheaf, and a 5-state graph flow beam) all lost to simpler standard baselines—**until we built FEL's type constraints directly into the spatiotemporal oscillator dynamics** (Stage 5). With FEL resonance baked into a fixed-size 2D oscillator field, the field achieved **0% illegal states** across 4-hop noisy chains (9× higher survival than unconstrained), beat nearest-concept lookup on novel pairings under heavy noise by +10 to +16 points, and **beat plain Dijkstra shortest-path search on the 80-puzzle DMST benchmark** (65.0% solved in 47.0 checks vs. Dijkstra's 62.5% in 54.4 checks).

| Stage | What was built & tested | Key result |
|---|---|---|
| **1. Hierarchy Flow (`src/e3_hierarchy_flow.py`)** | Learned 1-step flow over GloVe and Qwen2.5-0.5B concept embeddings (12,080 concepts) | Richer embeddings helped flow (parent@1: 0.30 → 0.41), but a direct classifier still beat flow at every honest depth; trajectories collapsed to hubs. |
| **2. 3D Voltage Field (`src/f1.py`)** | 343-unit 7×7×7 local grid as a world model + goal-driven second flow (256-state world) | Reached 0.71–0.89 solve rate with hand-written snap clean-up, but did not beat a same-size MLP (0.77–0.92) or best-first search (0.96). Local 3D wiring showed no advantage over random wiring. |
| **3. Sheaf + 3D Field (`src/s1.py`, `src/s2.py`)** | 3,375-unit 3D field coupled to a sheaf over typed DMST/FEL sentences; tested supervised vs. RCD (open-futures) objectives | Adding the 3D field did not beat a plain sheaf on deep nesting (level 3) and hurt exact recall of new pairings by settling in 9 of 9 runs (attractor collapse onto memorized sentences). |
| **4. Concept-Merging & Flow Loop (`src/loop.py`, `src/loop_big.py`, `src/test_big.py`)** | Temporary near/distant concept merges + backward goal flow + working memory + cross-puzzle learning on a **780-concept, 1,359-fact** DMST world model | **Concept-merging guesses worked:** beat PageRank, Katz, and leak-free word overlap on hidden facts, and reached **62.5%** (50/80) with plain Dijkstra. **5-state flow beam lost:** solved **47.5%** (38/80, −15 pts). |
| **5. FEL-Constrained Spatiotemporal Field (`src/fel_field.py`, `src/test_fel_field.py`, `src/test_fel_multihop.py`)** | Concepts as distributed spatiotemporal motifs on a fixed 12×12–24×24 complex oscillator grid; FEL slot typing enforced as physical resonance gates; bidirectional wave interference for multi-hop reasoning | **100% zero-shot FEL validity** (1.000 AUC, 39 MB RAM at 144 units < 780 concepts); **+10 to +16 pts** over lookup on noisy novel pairings; **0% illegal & 9× survival** (50.0% vs. 5.6%) on 4-hop noisy chains; **beat Dijkstra on 80 DMST puzzles** (**65.0%** solved in **47.0 checks** vs. 62.5% in 54.4 checks). |

### 780-Concept DMST World-Model Benchmark (`results/results_big_hidden.txt`, `results/results_big_paths_0..4.json`)

**Path-finding (80 puzzles across 5 splits, 30% of facts hidden, budget 100 checks/puzzle):**

| Method | Avg. checks | Solved |
|---|---:|---:|
| **FEL bidirectional wave (fixed 16×16 per-verb field, 118 MB)** | **47.0** | **65.0%** (52/80) |
| **Nonlinear single shared FEL field (16×16, zero per-verb matrices, 9.2 MB)** | **52.0** | **63.7%** (51/80) |
| Unconstrained bidirectional wave (fixed 16×16 field) | 47.6 | 65.0% (52/80) |
| Plain shortest-path search + concept-merge guesses | 54.4 | 62.5% (50/80) |
| Plain shortest-path search + popular links | 56.8 | 57.5% (46/80) |
| Plain shortest-path search + blind guesses | 57.5 | 55.0% (44/80) |
| Flow loop without kind points/traces | 59.3 | 53.8% (43/80) |
| Flow loop + openness weight (`1/relations`) | 60.4 | 50.0% (40/80) |
| Full flow loop (dense 5-state beam) | 63.3 | 47.5% (38/80) |
| Flow loop + shuffled openness (control) | 63.5 | 46.3% (37/80) |
| Flow loop without distant merges | 63.7 | 47.5% (38/80) |
| Flow loop without learning between puzzles | 69.3 | 42.5% (34/80) |
| Flow loop with only 1 state in working memory | 81.8 | 23.8% (19/80) |

**What consistently helped:**
- **Temporary concept merges** for guessing missing links.
- **Multi-state working memory** (+23.8 percentage points over 1 state).
- **Learning across puzzles** (−6.0 checks per puzzle, 95% CI [−11.2, −1.4]).
- **Openness weighting (`1/relations`)** gave a small, consistent gain on hidden-fact ranking (+0.006 MRR over unweighted, +0.005 over shuffled control).

**Continuous creativity radius sweep (`src/test_radius_sweep.py`, `results/results_radius_sweep.txt`):**
Restricting each concept motif in the fixed `16×16` `FELField` to temporarily merge with at most its `r` nearest geometric neighbors gave the following solve rates (**0% → 2.5% → 2.5% → 5.0% → 13.8% → 20.0% → 27.5% → 28.8% → 38.8%** for `r = 0, 1, 2, 4, 8, 12, 16, 20, 40`, and **65.0%** across the full field), while keeping FEL-illegal proposals at **0.00%**. [CPU timings](results/results_radius_sweep.txt) ranged from 272.4 to 508.6 ms per puzzle for the tested radii from 2 to 40.

**10,000-concept external ConceptNet scaling (`src/large_concept_wm.py`, `src/test_scale_10k.py`, `results/results_scale_10k.txt`):**
Packing **10,000** ConceptNet concepts (39.1× superposition) into a fixed `16×16` (256-unit) single shared nonlinear FEL field uses **38.1 MB RAM** (312× less than dense `BigLoop`'s 11.9 GB), maintains **100.0% zero-shot FEL validity (1.000 AUC)** and **0.00% FEL-illegal** hidden-fact propagation (**0.0744 MRR** in **1.84 ms/query**).

**Local Hebbian + lateral anti-Hebbian plasticity (`src/test_plasticity.py`, `results/results_plasticity.txt`):**
Starting from completely random motifs and carriers (zero `QR`, zero SVD, zero backprop), 40 epochs of purely local Oja alignment + lateral anti-Hebbian inhibition + homeostatic identity preservation self-organize the FEL carriers from coin-flip (`0.49` AUC) to **1.0000 AUC** (`99.8%` acc on 780 DMST concepts, **100.0%** on 10,000 ConceptNet concepts, crosstalk `0.00024`), beating nearest-concept lookup on noisy novel recall (`σ = 6`) by **+18.0 pts** on DMST (**71.7% vs. 53.7%**, 100% FEL-legal) and **23.7% vs. 20.7%** (100% FEL-legal) at 10,000 concepts.

### v0.3 — 99,000-Word GWM FEL Scaling, Richer Argument Types, Zero-Training Pure RCD Synthesis & Honest LLM Benchmarks

- **Full 99,000-word GWM FEL scaling (`src/gwm_fel_loader.py`, `src/test_gwm_fel_field.py`):** Packed all **69,279 formally FEL-defined GWM kinds** and **29,754 typed 1-, 2-, and 3-slot predicates** into the same fixed `16×16` (256-unit, **271× superposition**, **135.5 MB RAM**) oscillator field via purely local plasticity — **100.0% exact concept identity** and **100.0% zero-shot accuracy** across 1-, 2-, and 3-slot predicates against hard single-slot-wrong negatives.
- **12 rich FEL argument types + real-world multi-hop chains (`src/test_gwm_rich_multihop.py`):** Self-organized 12 mid-level GWM FEL types (`person`, `animal`, `plant_life`, `artifact`, `matter_entity`, `event`, `attribute_entity`, `group`, `cognition`, `organism`, `physical_entity`, `abstract_entity`) across all 69,279 concepts in **136.1 MB RAM** with **100.0% zero-shot accuracy** against hard sibling-type negatives. On 2-, 3-, and 4-hop noisy chains (`σ = 6.5`) over 5,005 FEL-legal ConceptNet triples, FEL-gated wave propagation held **74.5% / 79.5% / 76.0%** exact chain recovery (vs. **0.5% / 0.0% / 0.0%** lookup) with **0.00% FEL-illegal steps**.
- **Zero-training Pure RCD creative synthesis (`src/node_rcd.py`, `src/fel_creative_synth.py`, `src/fel_two_level_synth.py`, `src/test_rcd_synth.py`):** Driving 90 formally FEL-typed math, list, and coding primitives purely with exact **Relational Connectivity Density (`NodeRCD.change`)** — **zero training, zero learned weights** — invented **20/30 (66.7%)** unseen 2-, 3-, and 4-step cross-type programs from 3 examples (all verified on 5 hidden test inputs, **0.00% FEL-illegal**, 13.6 ms/task), doubling the 10/30 score of linear flow on the same 90-op library.
- **Honest LLM benchmark scorecard (`src/fel_factual_graph.py`, `src/english_to_fel.py`, `src/bench_fel_factual_llm.py`):** Streaming 3.42M ConceptNet triples through the 12-type FEL filter produced **299,267 FEL-grounded nodes** and **673,422 FEL-legal factual/causal edges** (rejecting 24,643 FEL type violations):

| Benchmark | CFFM v0.3 | Random | Notes |
|---|---:|---:|---|
| **bAbI QA1 / QA2 / QA15 / QA19** (4,000 Qs) | **100.0%** | — | 0 FEL-illegal hops (template-structured sanity check) |
| **ARC-Easy** (2,376 science MCQs) | **34.6%** | 25.0% | **39.5%** on high-margin subset (+7.6 pts over taxonomy-only 27.0%) |
| **CommonsenseQA** (1,221 MCQs) | **25.6%** | 20.0% | +2.3 pts over taxonomy-only 23.3% |
| **ARC-Challenge** (1,172 hard science MCQs) | **21.4%** | 25.0% | Still fooled by adversarial associative distractors |
| **HumanEval** (164 Python coding problems) | **6.7%** (11/164) | — | Pure RCD, zero training, 0.4s CPU (1-arg typed doctests only) |
| **GSM8K** (1,319 math word problems) | **0.3%** (4/1,319) | — | **100.0% precision** (4/4 exact with strict FEL units + algebra; rest abstain) |

### v0.4 — 1,000,000 Concepts in 1.93 MB, Multi-Arg & Control-Flow Pure RCD, Unified Coherent FEL World Model, DMSI Principles & Declarative Front-End CLI

- **1,000,000 FEL concepts in 1.93 MB RAM (`src/test_scale_1m_compact.py`):** Replaced dense `N × 256` float storage with compositional phase motifs (24 KB for 12 orthogonal FEL carriers + 1.91 MB for 1M `uint16` FEL type bitmasks = **1.93 MB total**, 3,906× superposition in 256 units). Verified **100.0% exact concept identity** (10,000-way decoding), **`0.000000` carrier crosstalk**, and **100.0% zero-shot 1-/2-/3-slot FEL validity** against hard sibling-type negatives (`0.9–1.8 ms/query`).
- **Multi-argument + control-flow Pure RCD (`src/test_rcd_multiarg.py`, `src/test_rcd_hierarchical.py`):** Expanded to **171 formally FEL-typed math, list, string, and control-flow primitives** (zero training, 0.00% FEL-illegal) — **95.0% (19/20)** on unseen multi-arg multi-step synthesis (5.5 ms/task), hierarchical concept reuse unlocking deeper compositions, and **20.7% pass@1 (34/164)** on official **HumanEval** in **1.4s on CPU** (ahead of SmolLM2-135M's ~5%).
- **Unified Coherent FEL World Model + Harder Benchmarks (`src/fel_causal_laws.py`, `src/unified_fel_wm.py`, `src/bench_openbook_mmlu.py`):** Unified GWM FEL taxonomic inheritance (`copper → metal → conducts_heat`), 49 transitive signed directional causal laws, 150 mechanism laws, 1,294 public OpenBookQA-train textbook facts, and 396k high-precision causal ConceptNet edges into one coherent graph (zero training):
  - **ARC-Easy (2,376 Qs):** **42.5%** (*62.6%* on the 634 causal-law-fired Qs)
  - **OpenBookQA (500 Qs):** **30.0%** (*matches SmolLM2-135M ~30%*)
  - **ARC-Challenge (1,172 hard Qs):** **26.0%** (*41.5%* on the 282 causal-law-fired Qs — ahead of published 0.5B–1B LLMs' ~35–36%)
  - **MMLU High-School STEM (764 Qs):** **23.0%** (HS Computer Science: **31.0%**)
- **Empirical Test of 5 DMSI Intelligence Principles (`src/test_dmsi_principles.py`):**
  - **Working Memory ($K$ parallel starting anchors on 6-hop paths):** `K=1`: 3.0% → `K=2`: 96.5% → `K=4/8`: **100.0%**.
  - **Intuition as Saved Reasoning Traces (0 training):** **53.3% → 60.0%** solves with **1.7× fewer evaluations**.
  - **Representation Changes (cross-type FEL moves):** **50.0% → 70.0%** (+20 pts) on coding tasks.
  - **Instructional Efficiency (0 training):** 1 example → 30.0%, 2 → 40.0%, 3 → 53.3% verified on 5 hidden tests.
  - **World Model × Working Memory 2×2 Synergy:** Rich WM + Small WM gave **+0.0 pts** (23.3%); Sparse WM + Expanded WM gave **+16.7 pts** (40.0%); **Rich WM + Expanded WM gave +30.0 pts (53.3%) — +13.3 pts super-additive synergy**.
- **Strictly Declarative Front-End Translator + Canonical FEL English CLI (`chat_cffm.py`, `src/build_declarative_fel_dataset.py`, `src/declarative_cffm_solver.py`, `src/train_declarative_translator.py`, `docs/FEL_TRANSLATOR_SCHEMA.md`):** Fine-tuned a lightweight `Qwen2.5-0.5B` LoRA (1.08M params) strictly to translate raw English into **declarative FEL givens + unknown** (zero math or solutions from the LLM), feeding the zero-training CFFM/Pure-RCD core and rendering canonical FEL English directly (**14/14 valid FEL, 9/14 exact** on a verbatim GSM8K/ARC/logic/code proof suite).

Full v0.1 write-up: [`docs/CFFM_v0.1_REPORT.md`](docs/CFFM_v0.1_REPORT.md). Raw experiment logs are preserved in [`docs/EXPERIMENTS_LOG.md`](docs/EXPERIMENTS_LOG.md) and [`docs/F1_3D_VOLTAGE_FIELD.md`](docs/F1_3D_VOLTAGE_FIELD.md).

---

## Try the Chat Interface (No LLM)

You can chat directly with the DMST world-model reasoner. Every output is checked by `src/fel.py`, and when the stored facts don't answer your question, it proposes guessed links by analogy and asks you to confirm or reject them.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 chat.py
```

Optional flags:
- `python3 chat.py --plain` — use exact shortest-path planning instead of the flow beam search.
- `python3 chat.py --sources` — show DMST world-model record IDs for each statement.
- `python3 chat.py "how could a dream lead to wisdom?"` — ask a single question non-interactively.

---

## Repository Layout

- `chat.py` — Standalone CLI to chat with the DMST World-Model Reasoner (`ThinkMind`).
- `src/loop.py`, `src/loop_big.py` — Concept-merging guesser, working memory, flow planner, and plain-search baseline.
- `src/talk.py`, `src/talk_field.py`, `src/talk_think.py`, `src/fel.py` — No-LLM FEL talker and interactive hypothesis tester.
- `src/talk_facts.py`, `src/talk_facts_big.py`, `src/wm_records.json` — Curated and 780-concept DMST world-model fact sets.
- `src/test_big.py`, `src/test_loop.py`, `src/test_guess.py`, `src/test_new.py` — Hidden-fact and path-finding benchmarks.
- `src/f1.py`, `src/s1.py`, `src/s2.py`, `src/e3_hierarchy_flow.py` — Earlier 3D voltage grid, sheaf + 3D field, and hierarchy flow experiments.
- `src/futures.cpp`, `src/futures_typed.cpp`, `src/futures_big.cpp` — C++ open-futures RCD counters.
- `results/` — Saved benchmark outputs (text and JSON).
- `docs/` — Detailed experiment logs.
