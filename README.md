# CFFM — Cognitive Flow Field Model

An open empirical investigation from the **DMS Institute** (`dmsinstitute.org`) into whether intelligence can emerge from **flow fields operating over a geometric or compositional world model**, rather than from token-predicting language models.

## Core Idea

- **Intelligence as dynamics over concepts:** Thinking is modeled as trajectories through a structured conceptual/world-model space, not next-token prediction.
- **Hierarchical compositionality:** Concepts are composed of other concepts and their relations; collections of points can act as points at higher levels.
- **Creativity & reasoning:** Creativity corresponds to proposing temporary connections (concept merges: *"what if X behaves like Y?"*) across semantic distance; reasoning tests those temporary connections against a goal and keeps what holds up.
- **Language is only an interface:** A thin grammar/type layer (`FEL`, Formalized English Logic) translates between natural-language questions and the underlying world model.

---

## Honest Status of the Experiments

We have tested four progressively richer implementations of this idea on a laptop-scale compute budget. **The short verdict:** temporary concept merging genuinely works for predicting missing links and guiding search, while **none of the flow-field dynamics tested so far have beaten simpler standard baselines** (MLPs, plain sheaves, or Dijkstra shortest-path search).

| Stage | What was built & tested | Key result |
|---|---|---|
| **1. Hierarchy Flow (`src/e3_hierarchy_flow.py`)** | Learned 1-step flow over GloVe and Qwen2.5-0.5B concept embeddings (12,080 concepts) | Richer embeddings helped flow (parent@1: 0.30 → 0.41), but a direct classifier still beat flow at every honest depth; trajectories collapsed to hubs. |
| **2. 3D Voltage Field (`src/f1.py`)** | 343-unit 7×7×7 local grid as a world model + goal-driven second flow (256-state world) | Reached 0.71–0.89 solve rate with hand-written snap clean-up, but did not beat a same-size MLP (0.77–0.92) or best-first search (0.96). Local 3D wiring showed no advantage over random wiring. |
| **3. Sheaf + 3D Field (`src/s1.py`, `src/s2.py`)** | 3,375-unit 3D field coupled to a sheaf over typed DMST/FEL sentences; tested supervised vs. RCD (open-futures) objectives | Adding the 3D field did not beat a plain sheaf on deep nesting (level 3) and hurt exact recall of new pairings by settling in 9 of 9 runs. |
| **4. Concept-Merging & Flow Loop on DMST World Model (`src/loop.py`, `src/loop_big.py`, `src/test_big.py`)** | Temporary near/distant concept merges + backward goal flow + working memory + cross-puzzle learning on both synthetic worlds and a **780-concept, 1,359-fact** DMST world model | **Concept-merging guesses worked:** beat PageRank, Katz, and leak-free word overlap on hidden facts, and achieved the highest path-finding solve rate (**62.5%**, 50/80 puzzles) when paired with plain shortest-path search. **Flow planner lost:** with the exact same guesses, the 5-state / 7-step flow loop solved **47.5%** (38/80, −15 pts, 95% CI [−26%, −4%]). |

### 780-Concept DMST World-Model Benchmark (`results/results_big_hidden.txt`, `results/results_big_paths_0..4.json`)

**Path-finding (80 puzzles across 5 splits, 30% of facts hidden, budget 100 checks/puzzle):**

| Method | Avg. checks | Solved |
|---|---:|---:|
| Plain shortest-path search + our concept-merge guesses | **54.4** | **62.5%** (50/80) |
| Plain shortest-path search + popular links | 56.8 | 57.5% (46/80) |
| Plain shortest-path search + blind guesses | 57.5 | 55.0% (44/80) |
| Flow loop without kind points/traces | 59.3 | 53.8% (43/80) |
| Flow loop + openness weight (`1/relations`) | 60.4 | 50.0% (40/80) |
| Full flow loop | 63.3 | 47.5% (38/80) |
| Flow loop + shuffled openness (control) | 63.5 | 46.3% (37/80) |
| Flow loop without distant merges | 63.7 | 47.5% (38/80) |
| Flow loop without learning between puzzles | 69.3 | 42.5% (34/80) |
| Flow loop with only 1 state in working memory | 81.8 | 23.8% (19/80) |

**What consistently helped:**
- **Temporary concept merges** for guessing missing links.
- **Multi-state working memory** (+23.8 percentage points over 1 state).
- **Learning across puzzles** (−6.0 checks per puzzle, 95% CI [−11.2, −1.4]).
- **Openness weighting (`1/relations`)** gave a small, consistent gain on hidden-fact ranking (+0.006 MRR over unweighted, +0.005 over shuffled control).

Full raw experiment logs are preserved in [`docs/EXPERIMENTS_LOG.md`](docs/EXPERIMENTS_LOG.md) and [`docs/F1_3D_VOLTAGE_FIELD.md`](docs/F1_3D_VOLTAGE_FIELD.md).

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
