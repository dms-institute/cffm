# Field Cognition (rebuild on the main drive, 2026-12-03)

The original project, with E1–E6 and the full write-up, is on the One Touch drive at `Projects/Field_Cognition`. This folder rebuilds the core test (E3) and swaps the geometric world model.

- Environment: `.venv` (uv, Python 3.12, torch for CPU, transformers).
- `src/embed_lm.py`: Qwen2.5-0.5B, layer 12 of 24, mean of the word's own token states in the template "This is about the {w}.", mean-centred. That gives 12,080 GWM hierarchy words × 896 dimensions.
- `src/e3_hierarchy_flow.py GEOM [--shuffled]`: learned 1-step "kind of" flow vs static geometry vs a direct classifier, on unseen words. The GloVe rerun reproduces the drive numbers exactly.

## Step 1 result: LM geometry vs GloVe (AUC, depth-matched negatives = the honest control)

| | parent@1 | matched 1–2 | matched 3–4 | matched 5–7 |
|---|---|---|---|---|
| GloVe static cosine | 0.08 | 0.83 | 0.68 | 0.62 |
| GloVe flow | 0.30 | 0.70 | 0.69 | 0.81 |
| GloVe classifier | – | 0.84 | 0.81 | 0.86 |
| **LM static cosine** | 0.08 | 0.86 | 0.70 | 0.59 |
| **LM flow** | **0.41** | 0.79 | 0.77 | 0.84 |
| **LM classifier** | – | **0.88** | **0.85** | **0.88** |
| LM shuffled: flow / classifier | 0.19 / – | 0.51 / 0.47 | 0.52 / 0.50 | 0.71 / 0.68 |

Reading:
- The richer world model helps the flow more than the classifier. Parent prediction rises from 0.30 to 0.41. The gap to the classifier on depth-matched negatives shrinks by about a third (1–2: 0.15 → 0.09; 3–4: 0.12 → 0.08).
- The classifier still wins at every honest depth. Deep-depth and hard-negative scores remain dominated by the hub prior: the shuffled flow reaches 0.82–0.96 there.
- Trajectories still collapse to hubs ("object", "mammal", "cognition").
- Verdict for step 1: the geometry was part of the bottleneck but not all of it. The flow is still not better than a non-dynamical learner with the same information.

Next (step 2): a task where a single forward pass fails (multi-hop composition), with a goal-tested stochastic flow against the LM answering directly. Kill criterion: if the flow can't beat the LM's direct answer there, drop "flow over an existing WM" as a route to new intelligence.

# S1: a sheaf over a 3D field, on typed DMST words (25 Dec 2026)

Code: `src/dmst_fel.py`, `src/s1.py MODEL SEED [STEPS]` (final runs: `WN=1 WD=0`, 2000 steps, tuned on seed 99), `src/s1_diag.py MODEL SEED`. Results: `results/s1_*_{1,2,3}`. F1, the earlier field experiment, is only in mac1's copy of this folder.

- **Vocabulary:** 106 FEL definitions (17 kinds, 57 names, 16 functions, 16 verbs). It is a proposal by Claude, NOT part of the DMST WM, whose records are all informal text.
- **Model:** 15x15x15 field, 3,375 units, 32 neighbours each, three slabs (argument 1, word, argument 2). Each word is a time-varying current that evokes a spatiotemporal pattern. A verb's restriction maps are read from its own pattern. Energy = sum of |F z_arg + b|^2. The energy gradient returns to the field as current (settling).
- **Test:** is a sentence allowed? Labels come from the real `fel.py`. Every test sentence has a word pairing never seen in training. Training used nesting 0-1 only. All models are given each word's declared kinds.

Accuracy, mean of 3 seeds:

| | nesting 0 | 1 | 2 | 3 | params | min/seed |
|---|---|---|---|---|---|---|
| field + sheaf | .994 | .927 | .906 | .832 | 149,667 | 27-68 |
| field + MLP | .984 | .927 | .894 | .822 | 245,971 | 23-49 |
| sheaf, no field | .945 | .913 | .894 | .817 | 22,899 | 0.6-1.8 |
| MLP | .990 | .923 | .903 | .836 | 119,203 | 0.8-1.7 |

Seeds vary far more than models (field + sheaf at nesting 3: .723, .772, 1.0). Most errors are valid sentences rejected.

Settling: noisy argument in, which word comes out? Right word, by whether the verb-argument pairing was in training (`s1_diag.py`, mean of 3 seeds):

| | noise 1 seen | noise 1 new | noise 4 seen | noise 4 new | noise 0 new |
|---|---|---|---|---|---|
| field + sheaf | .98 | .11 | .59 | .03 | .24 |
| field + MLP | .88 | .00 | .50 | .00 | .01 |
| sheaf, no field | .99 | .15 | .51 | .09 | .18 |
| MLP | .95 | .00 | .53 | .01 | .01 |
| nearest word (field + sheaf codes) | .99 | .97 | .20 | .19 | 1.0 |

The answer is an allowed word .999 of the time at noise 4 for both field models (sheaf alone .839, MLP .986).

Reading:
- On grammar the field ties with an ordinary network and costs about 25-60x more training time. No advantage shown.
- Settling is a good memory: on familiar pairings it beats nearest-word lookup about 3 to 1 at high noise.
- It does not generalise: a new but legal pairing is replaced by a familiar one even with no noise. The recall loss only ever rewarded familiar pairings, so this objective teaches it.
- The sheaf models recover some new pairings at noise 0 (.18-.24) and the MLP ones almost none (.01).
- This tests what is allowed, not what is true. `fel.py` already decides that perfectly.

# S2: training on RCD as futures kept open (25 Dec 2026)
`src/s2.py MODEL SEED OBJ`, checks in `src/s2_check.py`, results `results/s2_*`.
David's working definition: RCD(entity) = new patterns reachable through its own merges, each weighted 1/L!, / direct relations.
Field mapping (Claude's, not David's): entity = activity pattern; merge = composing with a word; a future counts if FEL allows it (label supplied) and its pattern can be told apart from the other sampled futures under noise; relations = 0.5 + weighted merges the field makes, right or wrong; L = 1..3. Loss = -log RCD. This is gradient ascent on RCD, not the stochastic e^(dRCD)/Z graph dynamics.
Checks: future counts match brute force for all 57 entities; 0 of 5760 sampled labels wrong; no held-out pairing leaked.

No 3D field, 3 seeds, mean (test sentences all contain an unseen pairing; AUC .5 = guessing):

| model, objective | AUC nesting 0 | AUC nesting 3 | recall of new pairings, noise 1 |
|---|---|---|---|
| sheaf, RCD | .99 | .91 | .97 |
| sheaf, RCD without / relations | .75 | .55 | .99 |
| sheaf, RCD without told-apart | 1.00 | .89 | .88 |
| sheaf, labels only | 1.00 | .96 | .84 |
| sheaf, labels + told-apart (contrastive) | 1.00 | .87 | .95 |
| MLP, RCD | .91 | .83 | .63 |
| MLP, RCD without / relations | .50 | .50 | .70 |
| MLP, labels only | 1.00 | .88 | .31 |
| MLP, labels + told-apart | 1.00 | .87 | .70 |

Nesting-3 seed spread is .08-.18 for most, larger than the differences between working objectives.

## 3D-field runs, final (26 Dec 2026): 9 of 9 done, 3 seeds, 2000 steps on both sides
Each cell is field / no field, same objective and seed. Lookup = nearest word to the noisy input, with no settling.

| run | AUC nest 0 | nest 1 | nest 2 | nest 3 | recall new, noise 1 | lookup, noise 1 | recall new, noise 2 | lookup, noise 2 |
|---|---|---|---|---|---|---|---|---|
| rcd seed 1 | 0.976 / 0.989 | 0.965 / 0.982 | 0.981 / 0.950 | 0.937 / 0.940 | 0.838 / 0.974 | 0.970 / 0.974 | 0.367 / 0.561 | 0.580 / 0.559 |
| rcd seed 2 | 0.968 / 0.999 | 0.926 / 0.997 | 0.827 / 0.998 | 0.690 / 0.993 | 0.886 / 0.977 | 0.987 / 0.977 | 0.413 / 0.597 | 0.614 / 0.594 |
| rcd seed 3 | 0.948 / 0.992 | 0.664 / 0.893 | 0.562 / 0.852 | 0.536 / 0.801 | 0.861 / 0.966 | 0.976 / 0.966 | 0.397 / 0.557 | 0.577 / 0.560 |
| **rcd mean** | 0.964 / 0.993 | 0.852 / 0.957 | 0.790 / 0.933 | 0.721 / 0.911 | 0.862 / 0.972 | 0.978 / 0.972 | 0.392 / 0.572 | 0.590 / 0.571 |
| bce_nce seed 1 | 0.994 / 0.999 | 1.000 / 1.000 | 1.000 / 0.997 | 0.999 / 0.984 | 0.863 / 0.934 | 0.968 / 0.934 | 0.388 / 0.550 | 0.554 / 0.551 |
| bce_nce seed 2 | 0.998 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.906 / 0.970 | 0.961 / 0.968 | 0.419 / 0.529 | 0.555 / 0.520 |
| bce_nce seed 3 | 1.000 / 0.999 | 0.822 / 0.801 | 0.761 / 0.732 | 0.668 / 0.631 | 0.834 / 0.939 | 0.966 / 0.938 | 0.403 / 0.535 | 0.566 / 0.538 |
| **bce_nce mean** | 0.997 / 0.999 | 0.941 / 0.934 | 0.920 / 0.910 | 0.889 / 0.872 | 0.868 / 0.948 | 0.965 / 0.947 | 0.403 / 0.538 | 0.558 / 0.536 |
| rcd_nocost seed 1 | 0.683 / 0.824 | 0.566 / 0.708 | 0.592 / 0.639 | 0.572 / 0.618 | 0.874 / 0.992 | 0.988 / 0.992 | 0.428 / 0.578 | 0.620 / 0.578 |
| rcd_nocost seed 2 | 0.643 / 0.658 | 0.551 / 0.652 | 0.512 / 0.559 | 0.558 / 0.574 | 0.941 / 0.996 | 0.987 / 0.993 | 0.468 / 0.620 | 0.626 / 0.620 |
| rcd_nocost seed 3 | 0.664 / 0.782 | 0.583 / 0.568 | 0.531 / 0.500 | 0.503 / 0.464 | 0.902 / 0.987 | 0.991 / 0.989 | 0.421 / 0.655 | 0.654 / 0.652 |
| **rcd_nocost mean** | 0.663 / 0.755 | 0.567 / 0.643 | 0.545 / 0.566 | 0.544 / 0.552 | 0.906 / 0.992 | 0.989 / 0.991 | 0.439 / 0.618 | 0.633 / 0.617 |

Conclusion:
- The 3D field does not help. With RCD, the rules score is lower at nesting 3 in 3 of 3 seeds (nearly tied in seed 1). With labels + told-apart it ties (+.015, 0, +.037 at nesting 3).
- Exact recall of new pairings by settling is lower with the field in 9 of 9 pairs. In the field model settling also scores below plain nearest-word lookup, so settling loses information here. Without the field, settling is about level with lookup.
- RCD does not beat labels + told-apart. With the field it is lower at nesting 3 in 3 of 3 seeds; without the field it is mixed (lower, lower, higher).
- Dividing by relations is necessary: without it nesting-3 AUC is about chance.
- Caveats: 3 seeds, large seed spread (seed 3 is weak nearly everywhere); one field design and size, 2000 steps; small typed grammar; allowed/not-allowed labels are supplied, also inside RCD; the field mapping of RCD is Claude's; gradient ascent, not the stochastic e^(dRCD)/Z dynamics.

## Talking (26 Dec 2026)

    .venv/bin/python src/talk.py            # chat  (--sources shows record ids)
    .venv/bin/python src/talk.py "what is consciousness?" "why?"

FEL is the grammar and DMST_WM is the knowledge. There is no language model and nothing is trained.

- `src/talk_facts.py`: core DMST_WM records rewritten by hand as typed FEL facts, each citing its record. **A proposal by Claude, not part of the WM.** The WM's records are plain English, so FEL could not read them directly. FEL's "every" can be stronger than the record. Facts read from hedged records are shown as "tentative".
- `src/talk.py`: a sentence is an activity pattern (subject, verb, object) and each fact is a point in that state space. A question holds part of the pattern and the state flows to fill in the rest. A slow activity trace resolves "it", fatigue stops repeats, and open-ended talk picks facts by e^(change in RCD)/Z. Each FEL fact it states is checked by `fel.py`; quotes, stock phrases and "I don't know" are ordinary text. English questions are read with hand-written patterns.
- Things you teach it last for that chat only. It never writes to the WM.

Test (`src/test_talk.py`, first-run output in `results_talk_heldout_first_run.txt`), answers judged by pattern match:

| | first set (48, used for fixing) | held out (38, first run) |
|---|---|---|
| full | 43/48 at first, then 48/48 | 35/38 |
| plain best-match lookup instead of the flow | 48/48 | 35/38 |
| no working memory | 44/48 | 33/38 |
| no RCD term | 48/48 | 35/38 |

So **the flow adds nothing over a lookup here**, and neither does RCD on these questions (they barely test open-ended talk). Which facts may fill a gap is filtered by FEL's kinds before the flow runs, and links between two concepts come from a separate spreading search over the facts. The answers come from the facts and FEL's kinds; working memory is what makes follow-ups work. A few more phrasings were fixed after the held-out run, so the held-out figure is the first-run one.

Limits: it only knows the concepts in the facts file, plus a word-match quote from the other records. Unusual phrasing falls back to that quote or "I don't know", and the quote can be off-topic.

### Answering with the 3D field and RCD (26 Dec 2026, now the default chat)

`src/talk_field.py`; the older lookup is still there as `talk.py --lookup`. Concepts and known relations are balls of tissue in a 22x22x22 block. The question puts current into some of them, voltage spreads through tissue and along links, and the state climbs the gradient of RCD (indirect relations, each 1/L!, over direct ones). For two concepts, RCD is that of the relation between them. The answer is read from the relations lit at the end; hand-written code puts those in speaking order and FEL checks the sentences. For one or no question concept RCD is that of the whole active state.

**First tuning was misleading**: every version scored 96-100% (`results_field_loose.json`), but about 81 of 136 relations were lit, so the ordering code was doing the search. Retuned on *cleanness*: relations the answer needs / brightest relations taken before the answer can be read. Same tuning effort for each (60 trials), 3 tuning runs, held-out questions, mean (`src/test_field.py`, `results_field.json`):

| | direct facts | inherited (one or more steps) | X related to Y | mean |
|---|---|---|---|---|
| neither | .99 | .60 | .04 | .72 |
| 3D field, no RCD | .92 | .46 | .04 | .65 |
| RCD, no 3D field | .96 | .84 | .93 | .93 |
| RCD + 3D field | .80 | .67 | .83 | .78 |
| RCD + 3D field, scrambled places | .94 | .56 | .83 | .84 |

- RCD does real work: without it the "how is X related to Y" chains are not found.
- The 3D field hurts: neighbouring balls bleed into each other, and scrambling the places does no harm overall.
- Mathematically the RCD gradient between two concepts is a weighted count of routes, so an ordinary shortest-path search does the same job perfectly. Nothing here shows it beating ordinary methods. All answers are combinations of stored facts.
- "false" questions are always rejected, but partly because the readout only accepts a complete chain.

### Can RCD find something it was not told? (26 Dec 2026)

`src/test_new.py`; `results_new_main.json`, `results_new_followup.txt`. Hide 10% of links, rank all unlinked partners, see where the hidden one lands. Mean reciprocal rank (1 = always first):

| | A. FEL facts (73 hidden) | A, 27 facts with no shared record | B. the WM's own "from" links (1,247 hidden) |
|---|---|---|---|
| word overlap | .311 (leaky) | .097 | **.431** |
| random walk (PageRank) | **.228** | **.193** | .134 |
| RCD pair (indirect relations between the two) | .199 | .174 | .114 |
| Katz | .195 | - | .086 |
| shared neighbours | .157 | - | .044 |
| RCD gain (raising the whole graph's RCD) | .146 | - | .044 |
| random | .127 | - | .007 |

- RCD pair is well above chance, so it carries information about unseen links. It beats Katz on B (+.028 [.022, .035]) but loses to PageRank on A (-.029 [-.052, -.008]) and B (-.021 [-.027, -.015]).
- "Add the link that raises RCD most" is weak: near chance on A (the exact version is .115, no better than chance), and no better than counting links on B.
- Fusing RCD with word overlap by rank made B worse than word overlap alone (.381 vs .431); PageRank fused the same way .392.
- The talker's own settled dynamics carry no information about hidden links (all tied): only stored relations can light up.
- Word overlap on A is contaminated: 55 of 83 facts were read from the record that also defines one of their concepts. The shared-record split, the PageRank comparison and the fusion were added after the first run.
- RCD pair is close to a known measure, communicability (walks weighted by 1/L!).

## Hidden links with the working definition of RCD (26 Dec)

Source: DMST_WM `ea1b27`, and "WORKING DEFINITION" in the RCD Physics chat's `definition.md`. RCD(v) = [sum over L of new patterns first reached after L merges v takes part in, / L!] / direct relations of v. Identical entities count as one.
`src/futures.cpp` (build: `g++ -O3 -march=x86-64-v2 -fopenmp futures.cpp -o futures`) reproduces `agency.py` on A-B, triangle, chain of 4 and chain of 5 (3 merges ahead). `src/test_futures.py DEPTH REPEATS`; output of depth 1, 5 repeats: `results_futures_d1.txt`.

Same 73 hidden FEL facts as before, one merge ahead, MRR: PageRank .228, old RCD (pair) .199, new RCD both ends .163, 1/relations .158, random .127, new RCD own change (the main score, fixed beforehand) .123.
Reason: almost every merge gives a new pattern, so futures are nearly equal for all linked concepts (sd/mean .018 at depth 1, .029 at depth 2) and log RCD correlates .9996 / .9990 with log 1/relations.
Not run: hidden links at depth 2 or more; the WM graph (1,100 nodes). The way a link is scored is Claude's choice, not part of the definition.

## Thinking that changes the graph (26 Dec)

`src/loop.py`: propose temporary links by merges ("x may behave like u") and kind-level points, let activity flow back from the goal, keep the N best states, check guessed links, keep what was learned and the solved route. `src/futures_typed.cpp`: open-futures RCD with merges allowed only inside one kind (build line below). `src/talk_think.py`: the same loop in the talker; you are the checker, guesses are always said as guesses, nothing is written to the WM.

    g++ -O3 -march=x86-64-v2 -shared -fPIC src/futures_typed.cpp -o src/futures_typed.so

### Puzzles (`src/test_loop.py`, `results_loop.txt`)

480 puzzles in 40 made-up worlds, two tuning rounds, at most 40 checks each. Main score: checks per puzzle, lower is better.

| | checks | solved |
|---|---|---|
| plain search + shuffled RCD | 10.7 | .92 |
| plain search, same guesses | 10.9 | .92 |
| plain search + open-futures RCD | 11.1 | .91 |
| loop, no distant merges | 12.3 | .89 |
| loop + 1/relations | 13.2 | .87 |
| loop + shuffled RCD | 13.6 | .86 |
| loop + open-futures RCD | 14.1 | .85 |
| loop without RCD | 14.1 | .85 |
| loop, no kind points or traces | 14.1 | .86 |
| plain search, blind guesses | 17.7 | .78 |
| loop, one state in memory | 20.9 | .62 |
| loop, no learning between puzzles | 21.5 | .76 |

- Helps (loop with minus without): several states in memory -6.9 [-8.3, -5.5]; learning between puzzles -7.4 [-9.2, -5.8].
- No effect: open-futures RCD -0.01 [-0.69, +0.68]; kind points and traces -0.04 [-0.91, +0.80].
- Hurts: distant merges +1.8 [+1.1, +2.6]; the flow instead of shortest-path search +3.2 [+2.1, +4.5].
- Limits: the worlds have kinds and laws by construction, which favours near merges. Nothing in them needs a distant connection, so this is not a fair test of creativity. "No learning" also forgets checked links. The two plain search + RCD rows were added after the smoke test, before the full run. Shuffles are not seeded across processes, so shuffled scores vary a little.

### Hidden real facts (`src/test_guess.py`, `results_guess.txt`)

Same 73 hidden FEL facts and scoring as above, untuned. MRR: word overlap .311 (leaky), merges + points .253, PageRank .228, near merges only .192, random .127.
- Merges + points against random +.125 [+.072, +.181]; against PageRank +.025 [-.028, +.078] (not settled); adding points and distant merges to near merges +.061 [+.032, +.095].
- Open-futures RCD guiding the merges: +.016 [+.007, +.027], but 1/relations gives the same (+.017), difference -.001 [-.006, +.004]. The gain is "prefer merges that leave few relations", not open futures. 1/relations was added after the first run.
- RCD is 1 merge ahead here and in the talker. 2 ahead takes about 5 minutes per graph; that run was stopped unfinished.

### Talker

Question sets (one seed): first .875 (before: .854), held out .974 (before: .921). Not evidence of better thinking: part of it is that it now says "I don't know". Loop settings in the talker are untuned. The 3D field only recalls stored facts; the loop's flow runs on the state of all concepts, without the 3D field.
