# Field Cognition on mac1 (2026-12-24)

F1: brain-like version. A 3D grid of coupled units; one whole voltage pattern = one point in state space; the coupling
sets the flow on that space. Distance = squared voltage difference integrated over space and time (stand-in for rewrite distance).

## Written before running
World: 4 slots x 4 values (256 states), 8 moves (slot +1 / -1), each allowed only if another slot has one of 2 values.
Flow 1 (world model) sees one-step moves from 40% of states. Planning problems need 4+ moves.
- Claim A, local 3D wiring helps: local beats random wiring (same units, same connections per unit) on moves from unseen states.
- Claim B, a goal-driven second flow adds problem solving: it beats random drive AND blind search (BFS) at equal numbers of
  imagined moves; to count as more than ordinary methods it must also beat best-first search and an MLP in the same role.

## F1: 3D voltage field as world model, plus goal-driven second flow (25 Dec 2026)
343 units on a 7x7x7 grid, 33 connections each. World: 256 states, 8 operations; 40% of states seen in training.
Test: problems needing 4+ moves (mean about 5.7); the goal flow is trained only on imagined walks of 1-3 moves.
Solve rate, mean of 3 fresh seeds, local wiring, at 32 / 256 imagined moves:

| method | no clean-up | clean-up after each move |
|---|---|---|
| random drive | .01 / .03 | .03 / .19 |
| voltage distance to goal | .04 / .16 | .03 / .53 |
| learned field | .04 / .15 | .71 / .89 |
| learned MLP, same size | .41 / .47 | .77 / .92 |
| breadth-first search (always clean states) | .00 / .14 | same |
| best-first search (always clean states) | .13 / .96 | same |

- World model: 98-100% one-step on unseen states (MLP 99-100%). Without clean-up, 8-move free runs fall to 28-50%.
- Random wiring with clean-up: learned field .78 / .94. No advantage for local wiring.
- Caveats: clean-up was added after seeing the first result, on the same seeds, and is hand-written (snap to nearest concept),
  not learned by the field. Budgets exclude the goal flow's training cost. World is tiny. RCD is not used.
- Files: src/f1.py (SNAP=1 for clean-up; BETAS tuned on seed 0 only), results/f1_*.json.
