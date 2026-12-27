"""Talk with the DMST world model. usage: talk.py            (chat)     talk.py "a question" ["another" ...]
No language model. FEL (World_Model/tools/fel.py) types and checks every sentence; DMST_WM supplies what is said.
State space: a sentence is one activity pattern over three groups of units (subject, verb, object). Each known fact is a point there.
Hearing a question holds some groups fixed; the state then flows, dx/dt = -x + sum_f p_f x_f, p = softmax(beta*match - fatigue + dRCD), until it completes the pattern.
Similar concepts have similar patterns (a kind shares half its variance with its parent), a slow trace of recent activity is the working memory that "it" refers to,
fatigue stops repeats, and open-ended talk picks facts by e^(dRCD)/Z, RCD = indirect relations (each 1/L!) / direct relations among what has been said so far."""
import sys, os, re, json, glob, math, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import talk_facts as T
WM = os.path.expanduser(os.environ.get("DMST_WM", "~/Projects/World_Model/DMST_WM")); sys.path.insert(0, os.path.join(WM, "..", "tools")); import fel
N, BETA = 1024, 24.
STOP = set("a an the of to is are was be been do does did what which who whom whose how why when where that this these those it its and or not no in on at by for with from as can could would should will you your i me my we our tell say about think know please more any some every all there if then than so just really actually make makes made have has had get thing things something mean means work works between".split())
sp = lambda t: t.replace("_", " "); an = lambda t: "an" if t[0] in "aeiou" else "a"
def plural(t): return "RCD" if t == "rcd" else sp(t) if t in T.MASS else {"quale": "qualia", "hypothesis": "hypotheses", "person": "people", "infinity": "infinities", "waking_life": "waking life"}.get(t, sp(t) + ("es" if t.endswith(("s", "sh", "ch")) else "s"))
cap = lambda s: s[:1].upper() + s[1:]
HEDGE = r"\b(might|may|should|open|proposed by Claude|approximately|roughly)\b"
stem = lambda w: re.sub(r"(ies)$", "y", w) if w.endswith("ies") else re.sub(r"(ing|ed|es|s|ity|ness|ion|al|ly|e)$", "", w) if len(w) > 4 else w

class Mind:
    def __init__(s, seed=0, flow=True, memory=True, use_rcd=True):
        s.rng = np.random.default_rng(seed); s.flow, s.memory, s.use_rcd = flow, memory, use_rcd; s.kinds = dict(T.KINDS); s.pat = {}; s.facts = []; s.src = {}; s.taught = []
        wm_files = [f for f in sorted(glob.glob(WM + "/definitions/*.jsonl")) + [WM + "/hypotheses.jsonl"] if os.path.exists(f)]
        s.wm = [json.loads(l) for f in wm_files for l in open(f) if l.strip()]
        old = {r.get("supersedes") for r in s.wm}; s.wm = [r for r in s.wm if r["id"] not in old and not re.match(r"(Withdrawn|Retracted|Rejected)", r["text"])]; s.rec = {r["id"][7:13]: r for r in s.wm}
        if os.environ.get("FC_FACTS") == "big" or not s.wm:                          # records from the other sources too (or standalone fallback)
            for _, k, i, t, x in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wm_records.json"))):
                if i not in s.rec: s.rec[i] = dict(id="sha256:" + i, kind={"d": "definition", "h": "hypothesis", "o": "observation"}[k], text=x, **({"term": t} if t else {})); s.wm.append(s.rec[i])
        s.build_env(); s.bulk = True
        for a, v, b, r in T.FACTS: s.add(a, v, b, r)
        s.bulk = False; s.rows()
        s.trace = np.zeros(N); s.said = []; s.whyd = s.quoted = None; s.fatigue = np.zeros(len(s.facts)); s.last = None; s.index()
    # --- FEL
    def build_env(s):
        R = []; add = lambda term, text, slots=(): R.append(dict(id=f"local:{len(R)}", kind="definition", subkind="word", form="fel", term=term, text=text, slots=[dict(name=n, type=sp(t)) for n, t in slots]))
        for k, (p, _) in s.kinds.items(): add(k, f"{cap(an(k))} {sp(k)} is a kind of {sp(p)}.")
        for v, (_, _, _, a, b) in T.VERBS.items(): add(v, f"{cap(an(a))} {sp(a)} X {v} {an(b)} {sp(b)} Y.", [("X", a), ("Y", b)])
        s.env = fel.Environment(R); assert not s.env.errors, {k: v.reason for k, v in s.env.errors.items()}
    def fel(s, a, v, b): return f"Every {sp(a)} is {an(b)} {sp(b)}." if v == "isa" else f"Every {sp(a)} {v} {an(b)} {sp(b)}."
    def check(s, text):
        try: s.env.parse(text); return None
        except fel.FLError as e: return str(e)
    # --- patterns and facts
    def up(s, k):
        out = [k]
        while k in s.kinds and s.kinds[k][0] != "object": k = s.kinds[k][0]; out.append(k)
        return out
    def p(s, k):
        if k not in s.pat:
            own = np.random.default_rng(zlib.crc32(k.encode())).standard_normal(N); par = s.kinds.get(k, ("object",))[0]
            x = own if par == "object" else own / np.linalg.norm(own) + s.p(par); s.pat[k] = x / np.linalg.norm(x)
        return s.pat[k]
    def add(s, a, v, b, r):
        bad = s.check(s.fel(a, v, b)); assert bad is None, (a, v, b, bad)
        s.facts.append((a, v, b)); s.src[(a, v, b)] = r; s.bulk or s.rows()
        if hasattr(s, "fatigue"): s.fatigue = np.append(s.fatigue, 0.)
    def rows(s): s.X = np.array([np.concatenate([s.p(a), s.p("verb:" + v), s.p(b)]) for a, v, b in s.facts])
    def edges(s): return [(a, b) for a, v, b in s.said]
    @staticmethod
    def rcd(E):
        E = set(E); out = {}
        for a, b in E: out.setdefault(a, set()).add(b)
        tot = 0.
        for a in out:
            seen, front, L = {a} | out[a], out[a], 1
            while front and L < 6:
                L += 1; front = {c for b in front for c in out.get(b, ())} - seen; seen |= front; tot += len(front) / math.factorial(L)
        return tot / max(len(E), 1)
    def settle(s, a=None, v=None, b=None, open_ended=False, allow=None, steps=12):
        """Hold the given groups, flow until the rest is filled in. Returns (fact index or None, match of the held part, final state)."""
        held = np.concatenate([np.full(N, float(x is not None)) for x in (a, v, b)]); q = np.concatenate([x if x is not None else np.zeros(N) for x in (a, v, b)]); k = held.sum() / N
        bias = -s.fatigue.copy()
        if open_ended and s.use_rcd: r0 = s.rcd(s.edges()); bias += np.array([s.rcd(s.edges() + [(f[0], f[2])]) - r0 for f in s.facts])
        if open_ended: bias += s.rng.gumbel(size=len(s.facts))                       # one draw from e^(...)/Z, held through the flow
        if allow is not None: bias = np.where(allow, bias, -1e9)
        x = q + .05 * s.rng.standard_normal(3 * N) / N**.5 * (1 - held); p = None
        if not s.flow: p = np.zeros(len(s.facts)); p[int(np.argmax(np.where(bias > -1e8, (s.X @ q) / k, -9)))] = 1.
        else:
            for _ in range(steps):
                m = s.X @ x / k; e = BETA * m + bias; p = np.exp(e - e.max()); p /= p.sum(); x = np.where(held > 0, q, x + .5 * (-x + p @ s.X))
        f = int(p.argmax()); return f, float(s.X[f] @ q / k), x
    def hear(s, *ks):
        if s.memory:
            for k in ks: s.trace = .6 * s.trace + s.p(k)
    def it(s):
        ks = [k for k in s.kinds]; return ks[int(np.argmax([s.p(k) @ s.trace for k in ks]))] if s.memory and np.linalg.norm(s.trace) > .1 else None
    # --- knowing
    def find(s, a=None, v=None, b=None):
        """All facts that FEL's kinds let us use: a subject inherits its parents' facts, an object may be any kind of the one asked for."""
        ok = np.array([(a is None or f[0] in s.up(a)) and (v is None or f[1] == v) and (b is None or T.SAME.get(b, b) in [T.SAME.get(k, k) for k in s.up(f[2])]) for f in s.facts]); out = []; g = lambda k: None if k is None else s.p(k)
        while ok.any() and len(out) < 8:
            i, m, _ = s.settle(g(a), None if v is None else s.p("verb:" + v), g(b), allow=ok); out.append(i); ok[i] = False
        return out
    def route(s, a, b, avoid=None):
        """Goal flow: activity spreads back from the goal; from the start, keep moving to the neighbour where it is strongest."""
        nb = {}
        for i, (x, v, y) in enumerate(s.facts):
            if i != avoid: nb.setdefault(x, []).append((y, i)); nb.setdefault(y, []).append((x, i))
        for k in s.kinds:
            par = s.kinds[k][0]
            if par != "object": nb.setdefault(k, []).append((par, (k, "isa", par))); nb.setdefault(par, []).append((k, (k, "isa", par)))
        act = {b: 1.}; front = [b]
        while front:
            nxt = []
            for k in front:
                for y, _ in nb.get(k, ()):
                    if y not in act: act[y] = act[k] * .5; nxt.append(y)
            front = nxt
        if a not in act: return None
        out = []
        while a != b: a, e = max(nb[a], key=lambda t: act[t[0]]); out.append(e if isinstance(e, tuple) else s.facts[e])
        return out
    # --- saying
    def english(s, f):
        a, v, b = f; one = a in T.MASS
        if v == "isa": return f"{cap(plural(a))} {'is' if one else 'are'} {'a kind of ' if one or b in T.MASS else ''}{sp(b) if one or b in T.MASS else plural(b)}"
        return f"{cap(plural(a))} {T.VERBS[v][0 if one else 1]} {plural(b)}"
    def cite(s, f): r = s.src.get(f) or (T.KINDS.get(f[0], (None, None))[1] if f[1] == "isa" else None); return f" [{r}{', tentative' if re.search(HEDGE, s.rec[r]['text']) and s.rec[r]['kind'] == 'hypothesis' else ''}]" if r and r != "-" else " [you told me]" if f[0] not in T.KINDS or f[1] != "isa" else " [no WM record, just my word typing]"
    def say(s, fs):
        for f in fs:
            assert s.check(s.fel(*f)) is None
            if f in s.facts: s.fatigue[s.facts.index(f)] += 6.
            s.said.append(f)
        s.last = fs[-1]; return "; ".join(s.english(f) + s.cite(f) for f in fs) + "."
    def quote(s, r, lead=""):
        R = s.rec[r]; s.quoted = r; own = "" if R["kind"] == "definition" else " (a hypothesis" + (", proposed by Claude" if R.get("origin") == "author" else "") + ")"; return f"{lead}\"{R['text']}\" [{r}]{own}"
    def index(s):
        s.tok = [{stem(w) for w in re.findall(r"[a-z]+", (sp(r.get("term") or "") + " " + r["text"]).lower()) if w not in STOP} for r in s.wm]; df = {}
        for t in s.tok:
            for w in t: df[w] = df.get(w, 0) + 1
        s.idf = {w: math.log(len(s.tok) / c) for w, c in df.items()}
    def nearest(s, text):
        q = {stem(w) for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP}; tot = sum(s.idf.get(w, 6.5) for w in q)
        if not q or re.search(r"\d", text): return None
        sc = [sum(s.idf[w] for w in q & t) / tot - .002 * len(t) for t in s.tok]; i = int(np.argmax(sc)); return s.wm[i]["id"][7:13] if sc[i] > .5 and len(q & s.tok[i]) >= min(2, len(q)) and (len(q) == 1 or len(q & s.tok[i]) > len(q) / 2) else None
    # --- hearing
    def read(s, text):
        t = " " + re.sub(r"[^a-z' -]", " ", text.lower().replace("’", "'")).strip() + " "; t = re.sub(r"\s+", " ", t).replace("'s ", " is ").replace("n't ", " not ")
        t = re.sub(r"^ (so|well|and|but|ok|okay|um|hmm) ", " ", t); t = re.sub(r"^ (whats|wats) ", " what is ", t); t = re.sub(r"^ (can|could|would|will) you (please )?(?=tell|explain|describe|define)", " ", t)
        t = re.sub(r"^ what do you (?:think|say|know)(?: that)? (.+) (is|are) $", r" what \2 \1 ", t); t = re.sub(r"^ do you think(?: that)? (.+?) (is|are|can) (.+) $", r" \2 \1 \3 ", t)
        forms = {}
        for k in s.kinds:
            for w in {sp(k), plural(k), sp(k) + "s"}: forms[w] = k
        forms.update(T.ALIAS); found = []
        for w in sorted(forms, key=len, reverse=True):
            if w == "will" and re.match(r" will ", t): continue
            t2 = re.sub(rf"(?<= ){re.escape(w)}(?= )", lambda m: found.append(forms[w]) or f"<{forms[w]}>", t); t = t2
        for v, (x, base, pp, _, _) in T.VERBS.items(): t = re.sub(rf"(?<= )({x}|{base}|{pp})(?= )", lambda m: f"#{v}{'!' if m.group(1) == pp and pp != base else ''}", t)
        if re.search(r" (it|they|them|that|this) ", t) and s.it(): t = re.sub(r" (it|they|them|that|this) ", f" <{s.it()}> ", t, count=1)
        t = re.sub(r"(?<= )(a|an|the|every|all|some|any|kind of|type of|really|actually|exactly|then|so|well|and|but|ok|okay) ", "", t); t = re.sub(r"(?<= )(a|an|the|every|kind of) ", "", t)
        t = re.sub(r" (have|has|had) (?=<)", " #contains ", t); t = re.sub(r"<(connection|relation)> (?=between|to)", r"\1 ", t); t = re.sub(r"^ ?(can you |could you |please )*#explains (?=<\w+> ?$)", " explain ", t); t = re.sub(r"\s+", " ", t)
        return t.strip(), re.findall(r"<(\w+)>", t)
    def define(s, k):
        s.hear(k); r = T.KINDS.get(k, (None, "-"))[1]; ds = [d for d in s.wm if d["kind"] == "definition" and d.get("term") == k]; more = "" if k in T.NEVER else s.open(k, skip=ds[-1]["id"][7:13] if ds else r)
        if k in T.NEVER: return s.quote(T.NEVER[k][1])
        head = s.quote(ds[-1]["id"][7:13]) if ds else s.quote(r) if r in s.rec else None
        if head is None: head = s.say([(k, "isa", s.kinds[k][0])]) if s.kinds[k][0] != "object" else f"I have no definition of {plural(k)}."
        return head + (" " + more if more else "")
    def open(s, k, n=1, skip=None):
        """Open-ended: draw facts touching k with e^(match + dRCD - fatigue)/Z."""
        out = []
        for _ in range(n):
            ok = np.array([(f[0] in s.up(k) or f[2] == k) and s.fatigue[i] < 3 and s.src[f] != skip for i, f in enumerate(s.facts)])
            if not ok.any(): break
            i, _, _ = s.settle(s.p(k), None, None, open_ended=True, allow=ok); out.append(s.say([s.facts[i]])); nxt = s.facts[i][2] if s.facts[i][0] in s.up(k) else s.facts[i][0]; s.hear(k)
        return " ".join(out)
    def reply(s, text):
        s.fatigue *= .9; t, ks = s.read(text); C, V = r"(?:not )?<(\w+)>", r"#(\w+)(!?)"
        m = re.match(r"(hi|hello|hey|yo|sup)\b", text.lower().strip())
        if m and not ks: return "Hi. Ask me about " + ", ".join(["awareness", "RCD", "free will", "intelligence", "creativity"]) + " or anything else in your DMST world model."
        if re.match(r"(who|what) are you\b|what can you do|help\b", text.lower().strip()): return "I'm a talker over your DMST world model: FEL for grammar, your records for content, no language model. Ask what something is, what it does, how two things are related, or why."
        if re.match(r"(thanks|thank you|bye|cool|nice)\b", text.lower().strip()) and not ks: return "Any time."
        if re.fullmatch(r"(why|why not|how come|how so)( is that| is <\w+>)?", t) or (re.fullmatch(r"why( is)? <\w+>", t) and s.last):
            if not s.last and s.quoted: return "That record gives no further reason."
            if not s.last: return "Why what? I haven't said anything yet."
            return s.why(s.last)
        if re.fullmatch(r"(more|go on|continue|tell me more|what else|say more|else|keep going|what else about <\w+>|tell me more about <\w+>)", t) :
            k = ks[0] if ks else s.it()
            if not k: return "More about what?"
            return s.open(k, 2) or f"That's everything I have on {plural(k)}."
        neg = " not " in f" {t} "; t = t.replace(" not ", " ")
        m = re.fullmatch(rf"(?:how|what) (?:is|are|do|does|has)? ?(?:connection |relation |relationship )?(?:between )?{C} (?:related |connected |relate |connect |have |has )?(?:to |with |do |and )*{C}(?: (?:related|connected|relate|connect))?", t)
        if m and m[1] != m[2]:
            s.hear(m[2], m[1]); r = s.route(m[1], m[2]); return s.say(r) if r else f"I can't find a route from {plural(m[1])} to {plural(m[2])}."
        m = re.fullmatch(rf"why (?:do|does|is|are|can|would)? ?{C} {V}(?: by)? {C}", t)
        if m: f = (m[1], m[2], m[4]) if not m[3] else (m[4], m[2], m[1]); s.hear(f[2], f[0]); return s.why(f)
        m = re.fullmatch(rf"(?:what|who|which \S+)(?: things)? (?:do|does|can|would|is|are) {C} {V}(?: by)?", t)
        if m: return s.answer(None, m[2], m[1]) if m[3] and re.search(r"(by|is|are) ?(#\w+!( by)?)?$|(is|are) <", t) and not re.search(r"(do|does|can|would) <", t) else s.answer(m[1], m[2], None)
        m = re.fullmatch(rf"(?:what|who|which \S+) (?:is |are |can |would )?{V} (by )?{C}", t)
        if m: return s.answer(m[4], m[1], None) if m[3] else s.answer(None, m[1], m[4])
        m = re.fullmatch(rf"(?:what|who|how) (?:do|does|can) {C} (?:do|work|happen)", t)
        if m: s.hear(m[1]); fs = s.find(a=m[1])[:4]; return s.say([s.facts[i] for i in fs]) if fs else s.define(m[1])
        m = re.fullmatch(rf"(do|does|can|is|are|did|would) {C} {V}(?: by)? {C}", t)
        if m: return s.yes((m[2], m[3], m[5]) if not (m[4] and m[1] in ("is", "are")) else (m[5], m[3], m[2]))
        m = re.fullmatch(rf"(?:is|are|do|does|can) {C}(?: be| have)? {C}", t)
        if m: return s.yes((m[1], "isa", m[2])) if not re.search(r"\bhave\b", t) else s.yes((m[1], "contains", m[2]))
        m = re.fullmatch(rf"(?:do|does|can|could) {C} (?:exist|be real)|(?:is|are) {C} (?:real|possible)", t)
        if m:
            k = m[1] or m[2]; s.hear(k)
            return ("No. " + s.quote(T.NEVER[k][1])) if k in T.NEVER else "My world model doesn't say either way outright. " + s.define(k)
        m = re.fullmatch(rf"(?:(?:what|who) (?:is|are|about)|tell me|tell me about|define|explain|describe|do you know|do you know about|how about|what do you think about|what do you know about|talk about|about)? ?{C}(?: mean)?", t)
        if m: return s.define(m[1])
        if not text.strip().endswith("?") and not re.match(r"(what|who|why|how|when|where|do|does|is|are|can|tell)\b", text.lower().strip()): 
            r = s.told(text, t, neg)
            if r: return r
        for k in ks: s.hear(k)
        r = s.nearest(text)
        if r: return s.quote(r, "The closest thing in your world model: ")
        if ks: return "I can't work out that question, but on " + plural(ks[0]) + ": " + (s.open(ks[0], 2) or s.define(ks[0]))
        return "I don't know. Nothing in the DMST world model matches that."
    def answer(s, a, v, b):
        for k in (b, a):
            if k: s.hear(k)
        fs = [s.facts[i] for i in s.find(a, v, b)]
        if fs: return s.say(fs[:4])
        k = a or b; q = f"{plural(a)} {T.VERBS[v][1]}" if a else f"{T.VERBS[v][0]} {plural(b)}"; more = s.open(k); return f"I don't know what {q}." + (f" What I do have: {more}" if more else "")
    def yes(s, f):
        a, v, b = f; s.hear(b, a)
        if a in T.NEVER: return "No. " + s.quote(T.NEVER[a][1])
        if v == "isa":
            if a == b: return "Yes, that's the same word."
            up = s.up(a)
            if b in up: return "Yes. " + s.say([(x, "isa", y) for x, y in zip(up, up[1:up.index(b) + 1])])
            if a in s.up(b): return f"Not always. " + s.say([(b, "isa", s.kinds[b][0])])
        else:
            fs = s.find(a, v, b)
            if fs: g = s.facts[fs[0]]; up = s.up(a); return "Yes. " + s.say([(x, "isa", y) for x, y in zip(up, up[1:up.index(g[0]) + 1])] + [g])
            e = s.check(s.fel(a, v, b))
            if e: return f"That doesn't make sense in FEL: {e}"
        r = s.route(a, b); return "My world model doesn't say that." + (" The closest link I have: " + s.say(r) if r and len(r) <= 3 else "")
    def why(s, f):
        a, v, b = f
        if v != "isa":
            hit = s.find(a, v, b)
            if not hit: return "I don't have it that " + s.english(f)[0].lower() + s.english(f)[1:] + ", so I can't say why."
            i = hit[0]; f = s.facts[i]; r = s.route(f[0], f[2], avoid=i)
        else: r = None
        c = s.src.get(f) or T.KINDS.get(a, (0, 0))[1]; out = "That record is as far down as it goes; it gives no further reason." if c in s.rec and s.whyd == f else s.quote(c, "It's from this record: ") if c in s.rec else "You told me that." if f in s.taught else "That's only how I typed the word; no WM record says why."
        s.whyd = f
        return out + (" It also fits with: " + s.say(r) if r and len(r) <= 3 else ""); 
    def told(s, text, t, neg):
        m = re.fullmatch(r"(?:an? )?([a-z][a-z ]*?) (?:is|are) (?:an? )?(?:kind of |type of )?(?:an? )?([a-z][a-z ]*?)[.!]?", text.lower().strip()); C, V = r"<(\w+)>", r"#(\w+)(!?)"
        n = re.fullmatch(rf"{C} (?:do |does |can )?{V} {C}", t)
        if n:
            f = (n[1], n[2], n[4]); s.hear(f[2], f[0]); have = s.find(*f)
            if neg: return ("I have the opposite: " + s.quote(s.src[s.facts[have[0]]])) if have and s.src[s.facts[have[0]]] in s.rec else "I don't have that either way, and I can only remember positive facts."
            if have: return "Agreed. " + s.say([s.facts[have[0]]])
            e = s.check(s.fel(*f))
            if e: return f"That doesn't pass FEL: {e}"
            r = s.route(f[0], f[2]); s.taught.append(f); s.add(*f, None); s.last = f
            return "New to me. I'll use it for the rest of this chat (it is not saved to your world model). In FEL: " + s.fel(*f) + (" Until now my link was: " + s.say(r) if r and len(r) <= 3 else "")
        if m and not neg:
            x = m[1].strip().replace(" ", "_"); y = s.read(m[2])[1]
            if x not in s.kinds and len(y) == 1 and re.fullmatch(r"[a-z_]+", x) and not s.read(m[1])[1]:
                x = x[:-1] if x.endswith("s") and not x.endswith("ss") else x; old = dict(s.kinds); s.kinds[x] = (y[0], None)
                try: s.build_env()
                except AssertionError as e: s.kinds = old; s.build_env(); return f"FEL won't take \"{sp(x)}\" as a new word: {e}"
                s.hear(x); inh = s.find(a=x)[:2]; return f"Learned for this chat: {an(x)} {sp(x)} is a kind of {sp(y[0])}." + (" So: " + "; ".join(s.english((x, s.facts[i][1], s.facts[i][2])) for i in inh) + "." if inh else "")
        return None
def main():
    src = "--sources" in sys.argv; sys.argv = [a for a in sys.argv if a != "--sources"]; look = "--lookup" in sys.argv; sys.argv = [a for a in sys.argv if a != "--lookup"]; from talk_think import ThinkMind; M = (Mind if look else ThinkMind)(seed=int.from_bytes(os.urandom(4), "little")); raw = M.reply
    if not src: M.reply = lambda q: re.sub(r" \[(?:[0-9a-f]{6}|no WM record[^]]*)\]", "", re.sub(r" \[(?:[0-9a-f]{6}, )?(tentative|you told me)\]", r" (\1)", raw(q)))
    if len(sys.argv) > 1:
        for q in sys.argv[1:]: print("you:", q); print("dmst:", M.reply(q)); print()
        return
    try: import readline
    except ImportError: pass
    print(f"DMST talker: {len(M.facts)} FEL facts, {len(M.kinds)} concepts, {len(M.wm)} world-model records. Start with --sources to see which record each line comes from. Ctrl-D to leave.")
    while True:
        try: q = input("\nyou: ")
        except (EOFError, KeyboardInterrupt): print(); return
        if q.strip(): print("dmst:", M.reply(q))
if __name__ == "__main__": main()
