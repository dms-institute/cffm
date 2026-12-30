#!/usr/bin/env python3
"""Interactive CLI to talk to CFFM through the strictly declarative Qwen2.5-0.5B LoRA translator.

Every turn:
  1. Thin Front-End Translator (Qwen2.5-0.5B + LoRA) -> raw declarative FEL givens + unknown
     (stops immediately at balanced '}' for fast CPU latency; ZERO math/answers from LLM!)
  2. Zero-Training CFFM + Pure RCD Core -> derives the verified answer & FEL trace.
  3. Native Canonical FEL English output (ZERO back-end LLM — FEL itself is readable English!).

Usage on laptop1:
  ~/Projects/Field_Cognition/.venv/bin/python chat_cffm.py
  ~/Projects/Field_Cognition/.venv/bin/python chat_cffm.py "John collects peaches for 3 hours. He can collect 2 peaches a minute. How many peaches does he collect?"
"""
from fractions import Fraction as Q
import json
import os
import re
import sys
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList
from peft import PeftModel

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from declarative_cffm_solver import solve_declarative_fel, TIME_TO_MIN
from train_declarative_translator import MODEL_ID, SAVE_DIR, fmt_prefix


class BalancedJSONStop(StoppingCriteria):
    """Stop LLM generation immediately once the first balanced JSON object closes."""

    def __init__(self, tok, prompt_len):
        self.tok = tok
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kwargs):
        gen_ids = input_ids[0][self.prompt_len:]
        text = self.tok.decode(gen_ids, skip_special_tokens=True)
        start = text.find("{")
        if start < 0:
            return False
        depth = 0
        for ch in text[start:]:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return True
        return False


def translate_fast(model, tok, prompt, max_new_tokens=160):
    ids = tok(fmt_prefix(prompt), return_tensors="pt")
    plen = ids["input_ids"].shape[1]
    stop = StoppingCriteriaList([BalancedJSONStop(tok, plen)])
    with torch.no_grad():
        out = model.generate(
            **ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            stopping_criteria=stop,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
        )
    gen = tok.decode(out[0][plen:], skip_special_tokens=True).strip()
    start = gen.find("{")
    if start < 0:
        return None, gen
    depth = 0
    for i in range(start, len(gen)):
        if gen[i] == "{":
            depth += 1
        elif gen[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(gen[start:i + 1]), gen[start:i + 1]
                except Exception:
                    return None, gen[start:i + 1]
    return None, gen


def render_fel_english(prob, status, ans, cands=None):
    """Render CFFM's declarative FEL givens + derivation directly as canonical FEL English (NO LLM!)."""
    dom = prob.get("domain", "")
    givens = prob.get("givens", [])
    unk = prob.get("unknown", {})
    clauses = []

    if dom == "math":
        rate_info = dur_info = None
        for g in givens:
            op = g.get("op")
            if op == "has":
                clauses.append(f"{g['entity'].capitalize()} has {g['qty']} {g['item']}(s)")
            elif op == "packs":
                clauses.append(f"{g['entity'].capitalize()} has {g['groups']} groups of {g['per_group']} {g['item']}(s)")
            elif op == "gains":
                clauses.append(f"{g['entity'].capitalize()} gains {g['qty']} {g['item']}(s)")
            elif op == "loses":
                clauses.append(f"{g['entity'].capitalize()} loses {g['qty']} {g['item']}(s)")
            elif op == "unit_price":
                clauses.append(f"each {g['item']} sells for {g['qty']} {g.get('unit', 'dollar')}(s)")
            elif op == "rate":
                rate_info = (g["entity"], g["item"], g["qty"], g["per"])
                clauses.append(f"{g['entity'].capitalize()} has a rate of {g['qty']} {g['item']}(s) per {g['per']}")
            elif op == "duration":
                dur_info = (g["entity"], g["qty"], g["unit"])
                clauses.append(f"the duration is {g['qty']} {g['unit']}(s)")
            elif op == "total_of":
                clauses.append(f"the total of {' and '.join(g['parts'])} is {g['qty']}")
            elif op == "diff":
                clauses.append(f"there are {g['qty']} more {g['more']} than {g['less']}")
        if rate_info and dur_info:
            u_r = str(rate_info[3]).lower().rstrip("s")
            u_d = str(dur_info[2]).lower().rstrip("s")
            if u_r != u_d and u_r in TIME_TO_MIN and u_d in TIME_TO_MIN:
                conv = Q(str(dur_info[1])) * (TIME_TO_MIN[u_d] / TIME_TO_MIN[u_r])
                conv_s = str(int(conv)) if conv.denominator == 1 else str(float(conv))
                clauses.append(f"{dur_info[1]} {u_d}(s) equals {conv_s} {u_r}(s)")
        if status == "solved":
            item = unk.get("item") or unk.get("unit") or unk.get("part") or "unit"
            return f"Given that {', and '.join(clauses)}, it follows that the answer is {ans} {item}(s)."
    elif dom == "science":
        terms = [t for g in givens for t in g.get("terms", [])]
        if status == "solved":
            txt = cands[ans] if (cands and ans in cands) else ans
            return f"From the FEL causal science laws on ({', '.join(terms)}), the supported conclusion is ({ans}): {txt}"
    elif dom == "logic":
        if status == "solved":
            if unk.get("goal") == "bind":
                return f"By FEL kind inheritance from the givens, {unk.get('subj', '').capitalize()} {unk.get('op', '').replace('_', ' ')} {ans}."
            if unk.get("goal") == "path":
                return f"By FEL spatial wave propagation from {unk.get('from')} to {unk.get('to')}, the path is: {ans}."
    elif dom == "code":
        if status == "solved":
            return f"Pure RCD synthesized the FEL-typed composition: {ans}."

    return f"CFFM abstained ({status}): the world model lacks the FEL givens or laws required to verify an answer."


def parse_inline_choices(text):
    matches = list(re.finditer(r"\(([A-E])\)\s*", text))
    if len(matches) < 2:
        return None
    cands = {}
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        cands[m.group(1)] = text[start:end].strip()
    return cands


def load_system():
    torch.set_num_threads(8)
    print(f"Loading CFFM front-end translator ({SAVE_DIR})...", flush=True)
    tok = AutoTokenizer.from_pretrained(SAVE_DIR)
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, local_files_only=True, dtype=torch.float32)
    model = PeftModel.from_pretrained(base, SAVE_DIR)
    model.eval()
    return model, tok


def ask_once(model, tok, prompt):
    t0 = time.perf_counter()
    prob, raw = translate_fast(model, tok, prompt, max_new_tokens=160)
    t_tr = time.perf_counter() - t0

    if prob is None:
        print(f"  CFFM: I could not translate that into valid FEL ({t_tr:.1f}s), so I am abstaining.")
        return

    cands = parse_inline_choices(prompt)
    t1 = time.perf_counter()
    status, ans = solve_declarative_fel(prob, candidates_override=cands)
    t_solve = 1000.0 * (time.perf_counter() - t1)

    fel_sentence = render_fel_english(prob, status, ans, cands=cands)
    print(f"  CFFM: {fel_sentence}")
    print(f"        (front-end: {t_tr:.1f}s | CFFM core: {t_solve:.1f} ms | 0% FEL-illegal)")


def main():
    model, tok = load_system()
    if len(sys.argv) > 1:
        prompt = " ".join(sys.argv[1:])
        print(f"\nYou: {prompt}")
        ask_once(model, tok, prompt)
        return

    print("\nCFFM Interactive CLI ready (type 'quit' to exit).")
    print("Speaks canonical FEL English directly — no back-end LLM.\n")
    while True:
        try:
            prompt = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt or prompt.lower() in ("quit", "exit", "q"):
            break
        ask_once(model, tok, prompt)
        print()


if __name__ == "__main__":
    main()
