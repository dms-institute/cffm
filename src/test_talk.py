"""Questions and accepted answers, written before any tuning of talk.py (after one 14-line trial chat). HELD was written after the last fix and before it was first run.
Two creativity/intelligence cases were rewritten when the audit showed the fact behind them overstated its record (correlated, not required). Each: (turns, regex the last reply must match, regex it must not match)."""
IDK = r"don't know|doesn't say|can't|don't have"
CASES = [l.split(" ## ") for l in r"""
what is a goal? ## 6d95f7 ## 
what's wisdom ## c83823 ## 
define information ## c2a5a1 ## 
What is RCD? ## 466fa3|ef5523 ## 
what does an agent pursue? ## goals ## 
what do models describe? ## information ## 
who pursues goals ## [Aa]gents ## 
what draws distinctions? ## [Nn]oticing|[Aa]wareness ## 
what optimizes rcd ## [Mm]orality|[Ii]ntelligence|[Mm]otivation ## 
what is free will? ## 6c07b1 ## 
does creativity accompany intelligence? ## ^Yes ## 
does a thermostat pursue goals? ## ^Yes ## 
does consciousness require awareness ## ^Yes ## 
do rocks have qualia? ## ^Yes ## 
is a rock conscious? ## IDK ## ^Yes
is consciousness awareness? ## ^Yes ## 
is a rock an agent? ## ^Yes ## 
do dreams require consciousness? ## IDK|lack|No ## ^Yes
can zombies exist? ## ^No ## 
is randomness real? ## ^No ## 
how is creativity related to intelligence? ## [Cc]reativity accompanies intelligence ## 
what's the connection between memory and qualia? ## [Mm]emory supports processing.*[Pp]rocessing produces qualia ## 
how does morality relate to motivation ## rcd|RCD ## 
what reduces complexity? ## [Dd]estruction ## 
what is love? ## IDK ## 
what is the capital of France? ## IDK ## 
who won the world cup in 2022? ## IDK ## 
how do I bake bread? ## IDK ## 
what does a rock eat? ## IDK ## 
does morality pursue goals? ## IDK|doesn't make sense|doesn't pass ## ^Yes
what is noticing? >> what does it create? ## [Nn]oticing creates distinctions ## 
tell me about awareness >> does it contain qualia? ## ^Yes ## 
does intelligence optimize rcd? >> why? ## 977aa8 ## 
what is wisdom? >> what does it contain? ## values ## 
what is attention? >> more >> more >> more ## everything I have|\[ ## 
a dog is an agent >> does a dog pursue goals? ## ^Yes ## 
music is a kind of process >> what is music? ## process ## 
rocks notice awareness >> do rocks notice awareness? ## IDK|doesn't ## 
morality requires wisdom >> what does morality require? ## [Ww]isdom ## 
is time travel possible? ## IDK|closest ## ^Yes
why do rocks have qualia? ## be9aa2 ## 
why does morality optimize rcd? ## 9d61b8 ## 
what do you think about ethics? ## 9d61b8|[Mm]orality ## 
can a computer be conscious? ## IDK|closest ## ^Yes
what happens when i die? ## IDK|closest ## 
explain causality ## 1e3cf0 ## 
how does thinking work? ## [Tt]hinking|fd8eee ## 
is consciousness a kind of rock? ## IDK|Not ## ^Yes
""".strip().splitlines()]
HELD = [l.split(" ## ") for l in r"""
what is a problem? ## 833243 ## 
what's a choice ## a34f24 ## 
what is identity ## 2f98f4 ## 
could you explain communication? ## 0e815c ## 
what is a quale? ## 7433f2 ## 
what produces qualia? ## [Pp]rocessing ## 
what does wisdom contain? ## values ## 
who sends signals? ## [Aa]gents ## 
what does destruction do? ## reduces RCD ## 
what does learning identify? ## causality ## 
does knowledge follow rcd? ## ^Yes ## 
does a brain have awareness? ## ^Yes ## 
is a memory a model? ## ^Yes ## 
is a lucid dream consciousness? ## ^Yes ## 
is a dream consciousness? ## IDK|Not ## ^Yes
do dreams have qualia? ## ^Yes ## 
does attention allocate bandwidth? ## ^Yes ## 
how is matter related to awareness? ## [Mm]atter requires awareness ## 
how are goals and problems related? ## \[ ## 
why does consciousness require awareness? ## 8cfd6c ## 
what is matter made of? ## 8e77f5|relations ## 
what is the meaning of life? ## IDK ## 
who is the president of the united states? ## IDK ## 
what time is it? ## IDK ## 
what is 2 plus 2? ## IDK ## 
does a rock solve problems? ## IDK ## ^Yes
do zombies have awareness? ## IDK|^No ## ^Yes
what is reasoning? >> what does it reach? ## goals ## 
what is a merge? >> how is it related to time? ## time ## 
what is morality? >> why does it optimize rcd? ## 9d61b8 ## 
does awareness draw distinctions? >> why? ## c123bf ## 
a robot is a kind of agent >> does a robot interpret information? ## ^Yes ## 
creativity requires memory >> what requires memory? ## [Cc]reativity ## 
what are you? ## . ## 
do agents have free will? ## IDK|closest ## ^Yes
how can i become wiser? ## [Ww]isdom|c83823|closest|IDK ## 
is ai conscious? ## IDK|closest ## ^Yes
what does everything reduce to? ## IDK|closest ## 
""".strip().splitlines()]
import re, sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import talk
def run(show=False, seeds=3, CASES=CASES, **kw):
    good, bad = 0, {}
    for sd in range(seeds):
        for turns, yes, *no in CASES:
            M = talk.Mind(sd, **kw)
            for q in turns.split(" >> "): r = M.reply(q)
            ok = re.search(yes.replace("IDK", IDK), r) and not (no and no[0].strip() and re.search(no[0].strip(), r)); good += bool(ok)
            if not ok: bad.setdefault(turns, r)
    if show:
        for t, r in bad.items(): print("MISS", t, "\n     ", r[:300])
    return good / (seeds * len(CASES))
if __name__ == "__main__":
    for name, C in (("first set", CASES), ("held out", HELD)):
        print(name, len(C), "cases"); print("full", round(run(True, CASES=C), 3), flush=True)
        for n, kw in dict(no_flow_lookup=dict(flow=False), no_working_memory=dict(memory=False), no_rcd=dict(use_rcd=False)).items(): print(n, round(run(seeds=1, CASES=C, **kw), 3), flush=True)
