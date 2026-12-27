#!/usr/bin/env python3
"""Interactive chat with the CFFM / DMST World-Model Reasoner (no LLM)."""
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

import talk_think


def main():
    args = sys.argv[1:]
    show_sources = "--sources" in args
    use_plain = "--plain" in args
    questions = [a for a in args if a not in ("--sources", "--plain")]

    # Use compiled open-futures RCD if built; otherwise fall back to pure-NumPy 1/relations.
    so_path = os.path.join(SRC, "futures_typed.so")
    if not os.path.exists(so_path):
        talk_think.ThinkMind.LOOP = dict(rcd_kind="relations")
    if use_plain:
        talk_think.ThinkMind.LOOP = dict(talk_think.ThinkMind.LOOP, search="plain")

    mind = talk_think.ThinkMind(seed=int.from_bytes(os.urandom(4), "little"))
    raw_reply = mind.reply
    if not show_sources:
        def clean_reply(q):
            r = raw_reply(q)
            r = re.sub(r" \[(?:[0-9a-f]{6}, )?(tentative|you told me)\]", r" (\1)", r)
            return re.sub(r" \[(?:[0-9a-f]{6}|no WM record[^]]*)\]", "", r)
        mind.reply = clean_reply

    if questions:
        for q in questions:
            print("you:", q)
            print("cffm:", mind.reply(q))
            print()
        return

    try:
        import readline  # noqa: F401
    except ImportError:
        pass

    mode = "plain shortest-path" if use_plain else "flow loop"
    print(
        f"CFFM / DMST Talker ({len(mind.facts)} FEL facts, {len(mind.kinds)} concepts, "
        f"{len(mind.wm)} world-model records; planner: {mode})."
    )
    print("Ask a question, or say 'yes'/'no' when it proposes a guessed link. Ctrl-D to exit.")
    while True:
        try:
            q = input("\nyou: ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if q.strip():
            print("cffm:", mind.reply(q))


if __name__ == "__main__":
    main()
