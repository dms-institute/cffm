"""100% Zero-Training Declarative CFFM + Pure RCD Reasoning Engine.

Takes ONLY raw declarative FEL givens (ZERO arithmetic steps or solutions from the translator!)
and derives the answer using CFFM's own FEL world model:
  - Quantitative FEL world model: unit conversions (hour<->minute, day<->hour, week<->day),
    conservation of balance (has + gains - losses), container packing (groups * per_group),
    dimensional rate*duration chaining, linear sum/diff conservation, and proportional scaling.
  - Science FEL world model: 199 formal directional ↑/↓ + causal mechanism laws.
  - Logic FEL world model: FEL kind inheritance + bidirectional path wave.
  - Coding FEL world model: 171-primitive multi-arg Pure RCD synthesizer.
"""
from collections import deque
from fractions import Fraction as Q
import os
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)

from fel_causal_laws import score_causal_science_fel
import fel_two_level_synth as fts
import test_rcd_multiarg as mrcd
import test_rcd_hierarchical as hrcd

TIME_TO_MIN = {
    "second": Q(1, 60), "minute": Q(1), "hour": Q(60), "day": Q(1440), "week": Q(10080),
}

_RCD = None


def _get_rcd():
    global _RCD
    if _RCD is None:
        hrcd.register_control_flow_primitives()
        _RCD = mrcd.MultiArgRCDFELField()
    return _RCD


def _as_num(v):
    ans = Q(str(v))
    return int(ans) if ans.denominator == 1 else float(ans)


def solve_declarative_fel(prob, candidates_override=None):
    """Solve a strictly declarative FEL problem. Returns (status, answer)."""
    if not isinstance(prob, dict) or prob.get("domain") not in ("math", "science", "logic", "code"):
        return "rejected", None
    givens = prob.get("givens", [])
    unk = prob.get("unknown", {})
    if not isinstance(givens, list) or not isinstance(unk, dict):
        return "rejected", None

    dom = prob["domain"]
    try:
        if dom == "math":
            goal = unk.get("goal")
            if goal in ("balance", "revenue"):
                bal = Q(0)
                has_init = False
                price = None
                for g in givens:
                    op = g.get("op")
                    if op == "has":
                        bal += Q(str(g["qty"]))
                        has_init = True
                    elif op == "packs":
                        bal += Q(str(g["groups"])) * Q(str(g["per_group"]))
                        has_init = True
                    elif op == "gains":
                        bal += Q(str(g["qty"]))
                    elif op == "loses":
                        bal -= Q(str(g["qty"]))
                    elif op == "unit_price":
                        price = Q(str(g["qty"]))
                if not has_init:
                    return "unsolved", None
                if goal == "balance":
                    return "solved", _as_num(bal)
                if goal == "revenue" and price is not None:
                    return "solved", _as_num(bal * price)
                return "unsolved", None

            if goal == "total_from_rate":
                rate = dur = None
                for g in givens:
                    if g.get("op") == "rate":
                        rate = (Q(str(g["qty"])), str(g["per"]).lower().rstrip("s"))
                    elif g.get("op") == "duration":
                        dur = (Q(str(g["qty"])), str(g["unit"]).lower().rstrip("s"))
                if rate and dur and rate[1] in TIME_TO_MIN and dur[1] in TIME_TO_MIN:
                    # CFFM performs dimensional unit conversion automatically!
                    dur_in_rate_units = dur[0] * (TIME_TO_MIN[dur[1]] / TIME_TO_MIN[rate[1]])
                    return "solved", _as_num(rate[0] * dur_in_rate_units)
                return "unsolved", None

            if goal == "part_qty":
                tot = diff = None
                for g in givens:
                    if g.get("op") == "total_of":
                        tot = (g["parts"], Q(str(g["qty"])))
                    elif g.get("op") == "diff":
                        diff = (g["more"], g["less"], Q(str(g["qty"])))
                if tot and diff:
                    more_k, less_k, d_val = diff
                    t_val = tot[1]
                    want = unk.get("part")
                    if want == more_k:
                        return "solved", _as_num((t_val + d_val) / 2)
                    if want == less_k:
                        return "solved", _as_num((t_val - d_val) / 2)
                return "unsolved", None

            if goal == "sum_entities":
                vals = {}
                for g in givens:
                    if g.get("op") == "has":
                        vals[g["entity"]] = Q(str(g["qty"]))
                    elif g.get("op") == "scaled_from" and g["ref"] in vals:
                        vals[g["entity"]] = vals[g["ref"]] * Q(str(g["factor"]))
                ents = unk.get("entities", [])
                if ents and all(e in vals for e in ents):
                    return "solved", _as_num(sum((vals[e] for e in ents), Q(0)))
                return "unsolved", None

        elif dom == "science":
            cands = candidates_override or prob.get("candidates")
            if not cands:
                return "unsolved", None
            parts = []
            for g in givens:
                op = g.get("op", "")
                terms = " ".join(str(t) for t in g.get("terms", []))
                parts.append(f"{op} {terms}")
            if unk.get("negated"):
                parts.append("not")
            q_fel = " ".join(parts)
            best_l, best_s = None, -1e9
            for lbl, txt in cands.items():
                sc, _ = score_causal_science_fel(q_fel, txt)
                if sc > best_s:
                    best_s, best_l = sc, lbl
            return "solved", best_l

        elif dom == "logic":
            goal = unk.get("goal")
            if goal == "bind":
                kind_of = {g["a"]: g["b"] for g in givens if g.get("op") == "is_a"}
                subj = unk.get("subj", "").lower()
                sk = kind_of.get(subj, subj)
                for g in givens:
                    if g.get("op") == unk.get("op") and g.get("a") in (subj, sk):
                        return "solved", g.get("b")
                return "unsolved", None
            if goal == "path":
                inv = {"north_of": ("n", "s"), "south_of": ("s", "n"), "east_of": ("e", "w"), "west_of": ("w", "e")}
                adj = {}
                for g in givens:
                    if g.get("op") in inv:
                        fd, rd = inv[g["op"]]
                        adj.setdefault(g["b"], []).append((g["a"], fd))
                        adj.setdefault(g["a"], []).append((g["b"], rd))
                s, t = unk.get("from"), unk.get("to")
                if s == t:
                    return "solved", ""
                q = deque([(s, [])])
                seen = {s}
                while q:
                    u, p = q.popleft()
                    for v, d in adj.get(u, []):
                        if v == t:
                            return "solved", ",".join(p + [d])
                        if v not in seen:
                            seen.add(v)
                            q.append((v, p + [d]))
                return "unsolved", None

        elif dom == "code":
            in_t = tuple(unk.get("in_types", []))
            out_t = unk.get("out_type")
            exs = [g for g in givens if g.get("op") == "io"]
            if not in_t or not out_t or not exs:
                return "unsolved", None
            a_list, ys = [], []
            for ex in exs:
                fa = [fts._infer_fel_type(rv)[1] for rv in ex["in"]]
                fy = fts._infer_fel_type(ex["out"])[1]
                a_list.append(tuple(fa))
                ys.append(fy)
            fn, prog, _ = _get_rcd().synthesize(in_t, out_t, a_list, ys, max_depth=3, max_evals=600)
            return ("solved", prog) if fn is not None else ("unsolved", None)
    except Exception:
        return "error", None
    return "unsolved", None
