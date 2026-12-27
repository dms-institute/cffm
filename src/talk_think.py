"""The talker with thinking that changes the graph: loop.py over the FEL facts.
When the stored facts don't answer, or when asked to imagine, it adds temporary links by merges ("x behaves like u"), checks them with FEL, and follows them to the goal.
Nothing can check them against the world here except you: a guess is always said as a guess, "yes" keeps it for this chat, "no" rules it out and it thinks again. Nothing is written to the world model."""
import re, numpy as np, talk, talk_facts as T; from talk import plural, sp, cap; from talk_field import FieldMind; from loop import Loop
PAR = dict(k=1.)                                                                # default settings, plus RCD-guided merges (1 merge ahead); see README
class Grounded(Loop):
    """No wild guesses in talk: every guessed link needs a stored fact it was carried over from."""
    def guesses(s, goal=None):
        P = super().guesses(goal); p = s.par; up = sum(w * e for w, e in zip([p["near"], p["far"], p["point"], p["top"]], s.E[0])); P[(up <= 0) & (s.pos == 0)] = 0; return P
class ThinkMind(FieldMind):
    LOOP = dict(rcd_kind="futures", ahead=1)
    def __init__(s, *a, **k): super().__init__(*a, **k); s.false = set(); s.pend = None; s.traces = []; s.lk = None; s.rc = None
    def loop(s):
        """Graph of the facts. Verbs plus 'isa' (never guessed). Kind = parent word, grand kind = the parent's parent."""
        K = list(s.kinds); V = list(T.VERBS) + ["isa"]; key = (len(K), len(s.facts))
        if s.lk and s.lk[0] == key: return s.lk[1:]
        ix = {k: i for i, k in enumerate(K)}; n = len(K); up = {k: set(s.up(k)) | {"object"} for k in K}; pos = np.zeros((len(V), n, n)); ok = np.zeros((len(V), n, n), bool); par = {k: s.kinds[k][0] for k in K}; gp = {k: par.get(par[k], "object") for k in K}
        for a, v, b in s.facts: pos[V.index(v), ix[a], ix[b]] = 1
        for k in K:
            if par[k] in ix: pos[-1, ix[k], ix[par[k]]] = 1
        for i, v in enumerate(T.VERBS): ok[i] = np.outer([T.VERBS[v][3] in up[k] for k in K], [T.VERBS[v][4] in up[k] for k in K])
        no = [ix[k] for k in K if k in T.NEVER]; ok[:, no] = False; ok[:, :, no] = False; ok &= ~np.eye(n, dtype=bool); ok[-1] = pos[-1] > 0; code = {k: i for i, k in enumerate(["object"] + K)}
        m = Grounded([code[par[k]] for k in K], [code[gp[k]] for k in K], ok, pos, par=PAR, **s.LOOP); m.traces = s.traces; m.cache = s.rc
        for a, v, b in s.false: m.heard((ix[a], V.index(v), ix[b]), False)
        s.lk = (key, m, K, V); return m, K, V
    def because(s, m, K, V, l):
        """The merge that gave this guess: the stored fact it was carried over from."""
        x, v, y = l; near, far, _ = m.nf; best = (0, None)
        for W, w in ((near, m.par["near"]), (far, m.par["far"])):
            for u in np.where(m.pos[v, :, y] > 0)[0]: best = max(best, (w * W[x, u], (K[x], K[u], (K[u], V[v], K[y]))), key=lambda t: t[0])
            for u in np.where(m.pos[v, x] > 0)[0]: best = max(best, (w * W[y, u], (K[y], K[u], (K[x], V[v], K[u]))), key=lambda t: t[0])
        if best[1]: a, b, f = best[1]; return f"because {plural(a)} may behave like {plural(b)}, and {s.low(s.english(f))}"
        c = [(K[i], V[v], K[j]) for i, j in np.argwhere(m.pos[v] > 0) if m.Gd[x, i] and m.Gd[y, j]]; return f"because things of that kind do it: {s.low(s.english(c[0]))}" if c else "because it would fit"
    @staticmethod
    def low(t): return t if t.startswith("RCD") else t[:1].lower() + t[1:]
    def imagine(s, a, b, lead=""):
        m, K, V = s.loop(); ia, ib = K.index(a), K.index(b); m.fresh = True; path = m.plan(ia, ib); s.rc = m.cache; s.pend = None
        if not path or path[-1][2] != ib: return f"{lead.replace('Something that would link them, though: ', '')}Nothing I know suggests a way from {plural(a)} to {plural(b)}, so I'd only be making it up."
        F = [(K[x], V[v], K[y]) for x, v, y in path]; new = [i for i, (x, v, y) in enumerate(path) if m.pos[v, x, y] == 0]
        for f in F: assert s.check(s.fel(*f)) is None
        line = "; ".join(s.english(f) + (" (my guess)" if i in new else s.cite(f)) for i, f in enumerate(F)) + "."; s.last = F[-1]
        if not new: m.save(path); s.traces = m.traces; return lead + line
        i = min(new, key=lambda i: m.P[path[i][1], path[i][0], path[i][2]]); s.pend = (a, b, F[i]); return f"{lead}{'' if lead.startswith('I don') else 'Here is an idea. '}{line} The guess I'm least sure of: {s.low(s.english(F[i]))}, {s.because(m, K, V, path[i])}. Is that right?"
    def reply(s, text):
        q = text.lower().strip().rstrip("?!. ")
        if s.pend and re.fullmatch(r"(yes|yeah|yep|yup|right|correct|true|that's right|it is|sure|no|nope|nah|wrong|false|not really|that's wrong)", q):
            a, b, f = s.pend; s.pend = None; yes = not re.match(r"no|nah|wrong|false|that's wrong", q)
            if yes: s.taught.append(f); s.add(*f, None); return s.imagine(a, b, "Kept for this chat. ")
            s.false.add(f); s.lk = None; return s.imagine(a, b, "Dropped. ")
        t, ks = s.read(text); ks = list(dict.fromkeys(ks)); how = re.search(r"\b(imagine|idea|ideas|invent|come up with|creative|new link|new connection|guess|might|could|get from|lead to|leads to|what if)\b", q)
        if len(ks) == 2 and how and not re.match(r" ?(define|explain) ", t): s.pend = None; return s.imagine(*(ks if not re.search(r"could (?:be )?\w+ed by", q) else ks[::-1]))
        s.pend = None; r = super().reply(text)
        if len(ks) == 2 and re.search(r"Nothing I know adds up|can't find a route|What lit up", r): return s.imagine(*ks, "I don't know that. Something that would link them, though: ")
        return r
