# Universal English → FEL Problem Translator Schema

Every user prompt — science, math, coding, or multi-hop reasoning — is treated as a **Problem** with three parts:

1. **`declarations`** — What entities exist and what formal FEL kind each belongs to (checked against the 69,279-concept GWM FEL ontology).
2. **`givens`** — Ordered FEL statements, directional changes, equations, or I/O demonstrations that hold in the problem.
3. **`unknown`** — The exact FEL target to solve for (`?Q`), plus optional candidate hypotheses (`A/B/C/D`) for multiple-choice verification.

> **Strict Separation of Responsibilities:**
> - **Translator (small fine-tuned LLM, e.g., Qwen2.5-0.5B/1.5B or SmolLM2):** Converts raw messy English into this exact JSON/FEL Problem structure **only**. It never outputs the final answer.
> - **Gatekeeper (`src/fel.py` + `RichGWMFELField`):** Parses and type-checks every declaration, given, and unknown. Any malformed or FEL-illegal output is rejected.
> - **Solver (CFFM + Pure RCD):** Solves the verified FEL problem with **0.00% FEL-illegal steps** and **zero gradient training** in the reasoning core.

---

## Canonical JSON Schema

```json
{
  "domain": "science | math | code | logic",
  "declarations": [
    {"name": "P", "kind": "planet"},
    {"name": "E", "kind": "meteorite impact"}
  ],
  "givens": [
    {"op": "causes", "args": ["E", "increase(rotation_speed(P))"]}
  ],
  "candidates": {
    "A": {"op": "decrease", "args": ["density(P)"]},
    "B": {"op": "increase", "args": ["year_length(P)"]},
    "C": {"op": "decrease", "args": ["day_length(P)"]},
    "D": {"op": "increase", "args": ["gravity(P)"]}
  },
  "unknown": {
    "var": "Q",
    "goal": "best_causal_choice | solve_quantity | synthesize_program | bind_entity",
    "negated": false
  }
}
```

---

## Domain Examples

### 1. Science / Causal (`domain: "science"`)
- **Input:** *"An astronomer observes that a planet rotates faster after a meteorite impact. Which is the most likely effect of this increase in rotation? (A) Planetary density will decrease. (B) Planetary years will become longer. (C) Planetary days will become shorter. (D) Planetary gravity will become stronger."*
- **Target FEL Problem:** `givens: [{"op": "increase", "args": ["rotation_speed(P)"]}]`, `unknown: {"var": "Q", "goal": "best_causal_choice", "negated": false}`
- **CFFM Solver:** Applies directional FEL law `rotation_speed ↑ => day_length ↓` → selects `C`.

### 2. Quantitative Math (`domain: "math"`)
- **Input:** *"Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day?"*
- **Target FEL Problem:**
  ```json
  {
    "domain": "math",
    "declarations": [{"name": "janet", "kind": "person"}, {"name": "eggs", "kind": "measure"}],
    "givens": [
      {"op": "set", "var": "produced", "expr": "16", "unit": "egg"},
      {"op": "sub", "var": "rem1", "args": ["produced", "3"], "unit": "egg"},
      {"op": "sub", "var": "rem2", "args": ["rem1", "4"], "unit": "egg"},
      {"op": "mul", "var": "Q", "args": ["rem2", "2"], "unit": "dollar"}
    ],
    "unknown": {"var": "Q", "goal": "solve_quantity", "unit": "dollar"}
  }
  ```

### 3. Coding / Program Synthesis (`domain: "code"`)
- **Input:** Function docstring + examples (e.g., `prime_length('Hello') == True`, `prime_length('orange') == False`).
- **Target FEL Problem:**
  ```json
  {
    "domain": "code",
    "declarations": [{"name": "x", "kind": "string"}, {"name": "Q", "kind": "bool"}],
    "givens": [
      {"op": "io_example", "in": ["Hello"], "out": true},
      {"op": "io_example", "in": ["orange"], "out": false}
    ],
    "unknown": {"var": "Q", "goal": "synthesize_program", "in_types": ["string"], "out_type": "bool"}
  }
  ```
- **CFFM Solver:** Pure RCD synthesizes `len_s -> is_prime` (0.00% FEL-illegal, zero training).

### 4. Multi-Hop Logic (`domain: "logic"`)
- **Input:** *"Wolves are afraid of mice. Gertrude is a wolf. What is Gertrude afraid of?"*
- **Target FEL Problem:**
  ```json
  {
    "domain": "logic",
    "declarations": [{"name": "gertrude", "kind": "wolf"}],
    "givens": [{"op": "afraid_of", "args": ["wolf", "mouse"]}],
    "unknown": {"var": "Q", "goal": "bind_entity", "query": {"op": "afraid_of", "args": ["gertrude", "?Q"]}}
  }
  ```

---

## Generating the Starter Fine-Tuning Dataset

Run:
```bash
python3 src/build_fel_translator_dataset.py
```
This writes `results/fel_translator_train.jsonl` using **training splits only** (zero test leakage: bAbI train, ARC-Easy/Challenge train, and synthetic FEL math + coding tasks), formatted as `{"prompt": ..., "fel_problem": ...}` ready for SFT/LoRA fine-tuning of a small open LLM (e.g., Qwen2.5-0.5B / 1.5B).
