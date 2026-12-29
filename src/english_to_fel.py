"""English-to-FEL translator for messy multi-clause questions and math word problems.

Two strictly FEL-grounded translators:
1. translate_question_to_fel(question, graph):
   Turns freeform English questions (ARC-Easy, ARC-Challenge, CommonsenseQA, etc.)
   into a structured FELGoal:
   - negation flag ("NOT", "except", "least likely", "without", "never")
   - preferred FEL factual/causal relations & direction ("why/cause/effect" -> Causes,
     "where/located" -> AtLocation, "used for/purpose" -> UsedFor, "made of" -> MadeOf,
     "part of" -> PartOf, "opposite" -> Antonym, "before/require" -> HasPrerequisite, etc.)
   - required answer FEL slot type (e.g. "who" -> person, "where" -> physical_entity,
     "made of" -> matter_entity, "why/what happens" -> event)
   - comparative/directional polarity cues (increase/decrease, faster/shorter, etc.)
   - grounded FEL concept seeds (longest-match n-grams + lemmatized heads)

2. solve_math_fel(problem_text):
   Translates multi-clause English math word problems (GSM8K) into verified FEL
   quantity transitions (initial balance, add/sub, multiply/divide, remainder,
   unit pricing, percentages, multi-actor relative quantities, totals/differences).
   Enforces strict FEL soundness: if ANY quantitative clause in the problem cannot
   be bound to a verified FEL operation, it abstains (returns None) rather than
   hallucinating an ungrounded number.
"""
from dataclasses import dataclass, field as dc_field
from fractions import Fraction as Q
import re

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "to", "of",
    "in", "on", "at", "by", "for", "with", "about", "as", "into", "like", "through",
    "after", "over", "between", "out", "against", "during", "without", "before",
    "under", "around", "among", "and", "or", "but", "if", "because", "while", "where",
    "which", "what", "who", "whom", "whose", "when", "why", "how", "that", "this",
    "these", "those", "it", "its", "they", "them", "their", "he", "she", "his", "her",
    "you", "your", "we", "our", "do", "does", "did", "can", "could", "would", "should",
    "will", "may", "might", "must", "most", "more", "less", "very", "much", "many",
    "some", "any", "all", "no", "not", "than", "then", "so", "from", "up", "down",
    "one", "two", "three", "best", "likely", "following", "statement", "explains",
    "example", "used", "make", "made", "has", "have", "had", "there", "here", "only",
    "someone", "something", "person", "people", "thing", "things", "way", "would",
    "could", "get", "go", "going", "want", "wants", "need", "needs", "find", "put",
}

NEGATION_PATTERNS = [
    r"\bnot\b", r"\bexcept\b", r"\bleast likely\b", r"\bincorrect\b",
    r"\bfalse\b", r"\bnever\b", r"\bdoesn't\b", r"\bdon't\b", r"\bcan't\b",
    r"\bcannot\b", r"\bwon't\b", r"\bwithout\b", r"\bunlikely\b",
]

# Intent rules: (regex, preferred_rels, direction, required_answer_fel_type)
INTENT_RULES = [
    (r"\b(?:where|located|location|place|found in|find a|go to)\b",
     ["AtLocation", "PartOf", "HasContext"], "fwd", "physical_entity"),
    (r"\b(?:made of|composed of|consists of|material)\b",
     ["MadeOf", "PartOf", "HasProperty"], "fwd", "matter_entity"),
    (r"\b(?:used for|used to|purpose of|function of|tool for|helps to)\b",
     ["UsedFor", "CapableOf", "MotivatedByGoal"], "fwd", None),
    (r"\b(?:causes?|effect of|result of|leads to|happens when|if .* then)\b",
     ["Causes", "HasSubevent", "CausesDesire", "MotivatedByGoal"], "fwd", None),
    (r"\b(?:why|because|reason|motivated|goal)\b",
     ["Causes", "MotivatedByGoal", "HasPrerequisite", "UsedFor"], "both", None),
    (r"\b(?:part of|belongs to|component of|inside)\b",
     ["PartOf", "HasA", "AtLocation"], "both", "physical_entity"),
    (r"\b(?:before|first step|prerequisite|requires?|in order to)\b",
     ["HasPrerequisite", "HasSubevent", "Causes"], "both", None),
    (r"\b(?:opposite|antonym)\b",
     ["Antonym"], "both", None),
    (r"\b(?:who|which person|occupation|profession)\b",
     ["CapableOf", "AtLocation", "UsedFor", "IsA"], "both", "person"),
    (r"\b(?:which animal|what animal|which organism|predator|prey)\b",
     ["IsA", "CapableOf", "AtLocation", "HasProperty"], "both", "organism"),
    (r"\b(?:example of|kind of|type of|classified as)\b",
     ["IsA", "Synonym", "SimilarTo"], "both", None),
    (r"\b(?:property|characteristic|describe|feels like|looks like)\b",
     ["HasProperty", "MadeOf", "CapableOf"], "fwd", None),
]

# Comparative / directional polarity terms for physics & reasoning questions
INCREASE_WORDS = {"increase", "increases", "increased", "increasing", "higher", "faster", "more", "greater", "longer", "larger", "warmer", "hotter", "heavier", "stronger", "rise", "rises", "expand", "expands"}
DECREASE_WORDS = {"decrease", "decreases", "decreased", "decreasing", "lower", "slower", "less", "fewer", "shorter", "smaller", "cooler", "colder", "lighter", "weaker", "fall", "falls", "drop", "drops", "shrink", "shrinks"}


@dataclass
class FELGoal:
    raw: str
    negated: bool = False
    preferred_rels: list = dc_field(default_factory=list)
    direction: str = "both"
    required_answer_type: str = None
    seeds: dict = dc_field(default_factory=dict)  # node_id -> weight
    polarity: int = 0  # +1 increase, -1 decrease, 0 neutral


def extract_fel_concepts(text, graph, max_ngram=3):
    """Longest-match extraction of grounded FEL graph nodes from arbitrary English text."""
    toks = re.findall(r"[a-z]+", text.lower())
    n = len(toks)
    used = [False] * n
    found = {}  # node_id -> weight

    # Pass 1: multi-word n-grams (3-grams, then 2-grams) — higher specificity weight
    for length in range(min(max_ngram, n), 1, -1):
        for i in range(n - length + 1):
            if any(used[i:i + length]):
                continue
            phrase = " ".join(toks[i:i + length])
            nid = graph.term_to_id.get(phrase)
            if nid is not None:
                found[nid] = max(found.get(nid, 0.0), 1.6 if length == 2 else 2.0)
                for j in range(i, i + length):
                    used[j] = True

    # Pass 2: unigrams (including simple lemmatization)
    for i, t in enumerate(toks):
        if t in STOPWORDS or len(t) <= 2:
            continue
        nid = graph.term_to_id.get(t)
        if nid is None and t.endswith("s"):
            nid = graph.term_to_id.get(t[:-1])
        if nid is None and t.endswith("es"):
            nid = graph.term_to_id.get(t[:-2])
        if nid is None and t.endswith("ies"):
            nid = graph.term_to_id.get(t[:-3] + "y")
        if nid is None and t.endswith("ing") and len(t) > 5:
            nid = graph.term_to_id.get(t[:-3]) or graph.term_to_id.get(t[:-3] + "e")
        if nid is None and t.endswith("ed") and len(t) > 4:
            nid = graph.term_to_id.get(t[:-2]) or graph.term_to_id.get(t[:-1])
        if nid is not None:
            w = 0.7 if used[i] else 1.0
            found[nid] = max(found.get(nid, 0.0), w)

    return found


def translate_question_to_fel(question, graph, question_concept=None):
    """Translate a multi-clause English question into a structured FELGoal."""
    ql = question.lower()
    negated = any(re.search(pat, ql) for pat in NEGATION_PATTERNS)

    pref_rels = []
    direction = "both"
    req_type = None
    for pat, rels, d, rtype in INTENT_RULES:
        if re.search(pat, ql):
            for r in rels:
                if r not in pref_rels:
                    pref_rels.append(r)
            if direction == "both" and d != "both":
                direction = d
            if req_type is None and rtype is not None:
                req_type = rtype

    seeds = extract_fel_concepts(question, graph)
    # If benchmark provides explicit focus concept (e.g. CommonsenseQA question_concept), boost it
    if question_concept:
        qc = question_concept.lower().strip()
        nid = graph.term_to_id.get(qc)
        if nid is not None:
            seeds[nid] = max(seeds.get(nid, 0.0), 2.2)

    toks = set(re.findall(r"[a-z]+", ql))
    pol = 0
    if toks & INCREASE_WORDS and not (toks & DECREASE_WORDS):
        pol = +1
    elif toks & DECREASE_WORDS and not (toks & INCREASE_WORDS):
        pol = -1

    return FELGoal(
        raw=question,
        negated=negated,
        preferred_rels=pref_rels,
        direction=direction,
        required_answer_type=req_type,
        seeds=seeds,
        polarity=pol,
    )


def score_choice_fel(goal, choice_text, q_wave, graph):
    """Score a candidate answer choice against a FELGoal using bidirectional wave interference."""
    c_seeds = extract_fel_concepts(choice_text, graph)
    if not c_seeds:
        return -1e6 if not goal.negated else 1e6

    # 1. Direct + multi-hop FEL factual wave overlap (question wave -> choice seeds)
    wave_hit = 0.0
    for cid, cw in c_seeds.items():
        wave_hit += cw * q_wave.get(cid, 0.0)

    # 2. Reverse 1-hop wave from choice seeds -> question seeds (captures reverse causal/part-of links)
    c_wave = graph.propagate_wave(c_seeds, preferred_rels=goal.preferred_rels, steps=1, decay=0.5, direction="both")
    rev_hit = 0.0
    for qid, qw in goal.seeds.items():
        rev_hit += qw * c_wave.get(qid, 0.0)

    # 3. Bidirectional 2-hop meeting energy (q_wave . c_wave over shared intermediate FEL concepts!)
    shared = q_wave.keys() & c_wave.keys()
    meet = sum(q_wave[u] * c_wave[u] for u in shared)

    # Normalize by choice length (sqrt of concept count) so long wordy distractors don't win by length
    denom = float(len(c_seeds) ** 0.55)
    factual_score = (1.4 * wave_hit + 1.0 * rev_hit + 0.35 * meet) / denom

    # 4. FEL answer slot-type resonance bonus/penalty (strictly from the 256-unit oscillator field!)
    slot_bonus = 0.0
    if goal.required_answer_type is not None:
        mask = graph.res_masks[goal.required_answer_type]
        matched = any(mask[graph.term_to_gwm[graph.id_to_term[cid]]] for cid in c_seeds)
        slot_bonus = 0.45 if matched else -0.35

    total = factual_score + slot_bonus
    return -total if goal.negated else total


# ==============================================================================
# PART 2: Strict Multi-Clause Math Word Problem -> FEL Quantitative Translator
# ==============================================================================

NUM_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "dozen": 12, "pair": 2, "couple": 2, "hundred": 100,
}

MULT_WORDS = {
    "twice": Q(2), "double": Q(2), "triple": Q(3), "quadruple": Q(4),
    "half": Q(1, 2), "quarter": Q(1, 4), "third": Q(1, 3),
}

_NUM_RE = re.compile(r"\$?\d+(?:,\d{3})*(?:\.\d+)?%?")
_WORD_NUM_RE = re.compile(r"\b(" + "|".join(NUM_WORDS.keys()) + r")\b", re.I)


def _to_fraction(tok):
    t = tok.strip().replace(",", "").lstrip("$")
    if t.endswith("%"):
        return Q(t[:-1]) / 100
    return Q(t)


def _extract_clause_numbers(clause):
    """Extract all numeric values (digits or number words) in order from a clause."""
    vals = []
    # Match digits, currency, percentages, or standalone number words
    pat = re.compile(r"\$?\d+(?:,\d{3})*(?:\.\d+)?%?|\b(?:" + "|".join(NUM_WORDS.keys()) + r")\b", re.I)
    for m in pat.finditer(clause):
        raw = m.group(0).lower()
        if raw in NUM_WORDS:
            # Skip "one" when used as pronoun ("each one", "another one", "the one")
            if raw == "one" and re.search(r"\b(?:each|another|the|this|that|every)\s+one\b", clause.lower()):
                continue
            vals.append((m.start(), raw, Q(NUM_WORDS[raw])))
        else:
            vals.append((m.start(), raw, _to_fraction(raw)))
    return vals


def solve_math_fel(text):
    """Strict multi-clause English-to-FEL quantitative solver for math word problems.

    Translates clean multi-clause episodes into verified FEL quantity states:
      1. Single-resource flow (initial balance -> +/- changes -> optional remainder * unit_price)
      2. Multi-entity relative chains (A has N; B has twice/half/K more/K fewer than A; total/diff)
      3. Direct rate/total multiplication (N items at $P each, or R per day for D days)

    Strict FEL soundness: if ANY non-question sentence contains a number that cannot be
    cleanly bound to a verified FEL operation, returns None (abstains with 0% guessing).
    """
    # Split into sentences cleanly (preserve decimals like 2.5)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if len(sents) < 2:
        return None
    question = sents[-1]
    ql = question.lower()
    body_sents = sents[:-1]

    # Split compound sentences on " and " or ", " only when both sides have verbs/numbers
    clauses = []
    for s in body_sents:
        parts = re.split(r"\s+and\s+(?=(?:he|she|they|it|[A-Z][a-z]+|bakes|eats|sells|buys|gives|loses|spends|gets|receives|uses|makes|has|had|earns|adds)\b)", s)
        clauses.extend(p.strip() for p in parts if p.strip())

    # --- Strategy A: Multi-entity relative chain (e.g., "A has 10. B has twice as many as A. ...") ---
    named_vals = {}  # lower_name -> Q
    all_named_ok = True
    for cl in clauses:
        cl_l = cl.lower()
        nums = _extract_clause_numbers(cl)
        if not nums and not any(w in cl_l for w in MULT_WORDS):
            continue
        # Pattern: "<Name> has/had/bought/made/earned/picked/collected <N> ..."
        m_init = re.match(r"^([A-Z][a-z]+)\s+(?:has|had|have|owns|bought|made|earned|collected|picked|found|read|ate|baked|planted|caught|sold)\s+([^,.]+)", cl)
        # Pattern: "<Name> has <mult> as many/much as <Other>"
        m_rel_mult = re.search(r"^([A-Z][a-z]+)\s+(?:has|had|bought|made|earned|ate|picked|read|collected)\s+(twice|double|triple|half|a\s+half|a\s+third|a\s+quarter|\d+\s+times)\s+as\s+(?:many|much)\b.*?\bas\s+([A-Z][a-z]+)", cl)
        # Pattern: "<Name> has <N> more/fewer/less than <Other>"
        m_rel_add = re.search(r"^([A-Z][a-z]+)\s+(?:has|had|bought|made|earned|ate|picked|read|collected)\s+(\d+|" + "|".join(NUM_WORDS.keys()) + r")\s+(more|fewer|less)\b.*?\bthan\s+([A-Z][a-z]+)", cl, re.I)

        if m_rel_mult:
            who, mtok, ref = m_rel_mult.group(1).lower(), m_rel_mult.group(2).lower(), m_rel_mult.group(3).lower()
            if ref not in named_vals:
                all_named_ok = False
                break
            mtok = mtok.replace("a ", "").strip()
            if mtok in MULT_WORDS:
                factor = MULT_WORDS[mtok]
            else:
                factor = Q(re.findall(r"\d+", mtok)[0])
            named_vals[who] = named_vals[ref] * factor
        elif m_rel_add:
            who = m_rel_add.group(1).lower()
            amt_raw = m_rel_add.group(2).lower()
            amt = Q(NUM_WORDS[amt_raw]) if amt_raw in NUM_WORDS else _to_fraction(amt_raw)
            op = m_rel_add.group(3).lower()
            ref = m_rel_add.group(4).lower()
            if ref not in named_vals:
                all_named_ok = False
                break
            named_vals[who] = named_vals[ref] + amt if op == "more" else named_vals[ref] - amt
        elif m_init and len(nums) == 1 and not re.search(r"\b(?:per|each|every|more|fewer|less|twice|half|times|%)\b", cl_l):
            who = m_init.group(1).lower()
            named_vals[who] = nums[0][2]
        else:
            all_named_ok = False
            break

    if all_named_ok and len(named_vals) >= 2:
        if re.search(r"\b(?:altogether|in total|total|combined|all together|in all)\b", ql):
            ans = sum(named_vals.values(), Q(0))
            if ans >= 0 and ans.denominator == 1:
                return int(ans)
        # Check if asking for a specific named entity
        for who, val in named_vals.items():
            if re.search(rf"\bhow many\b.*?\b{re.escape(who)}\b", ql) and not re.search(r"\b(?:more|fewer|less|than|difference)\b", ql):
                if val >= 0 and val.denominator == 1:
                    return int(val)

    # --- Strategy B: Single-resource FEL episode (initial -> add/sub/mult -> optional remainder * price) ---
    balance = None
    unit_price = None
    rate_mult = None
    all_bound = True

    ADD_VERBS = r"\b(?:buys?|bought|gets?|got|receives?|received|adds?|added|earns?|earned|finds?|found|picks?|picked|collects?|collected|wins?|won|gains?|gained|more)\b"
    SUB_VERBS = r"\b(?:eats?|ate|uses?|used|bakes?|baked|gives?|gave|sells?|sold|loses?|lost|spends?|spent|breaks?|broke|drops?|dropped|discards?|discarded|consumes?|consumed|donates?|donated|removes?|removed|takes?\s+away|left\s+over)\b"
    INIT_VERBS = r"\b(?:has|have|had|owns?|lays?|laid|makes?|made|starts?\s+with|contains?|holds?|bakes?|baked|buys?|bought|earns?|earned|picks?|picked|collects?|collected|gets?|got)\b"

    for cl in clauses:
        cl_l = cl.lower()
        nums = _extract_clause_numbers(cl)
        if not nums:
            # Qualitative context clause with no numbers — safe to skip
            continue

        # Check for "sells the remainder ... for $P per ..."
        m_rem_price = re.search(r"\b(?:remainder|rest|remaining|left)\b.*?\$([\d,.]+)\s*(?:per|each|a\b|for each)", cl_l)
        if m_rem_price and len(nums) == 1 and balance is not None:
            unit_price = _to_fraction(m_rem_price.group(1))
            continue

        # Check for single-number initial balance
        if balance is None:
            if len(nums) == 1 and re.search(INIT_VERBS, cl_l) and not re.search(r"\b(?:twice|half|times|%)\b", cl_l):
                balance = nums[0][2]
                continue
            # Two numbers like "N boxes of M items" or "R per day for D days"
            m_mult = re.search(r"\b(?:per|each|every|of)\b", cl_l)
            if len(nums) == 2 and m_mult and re.search(INIT_VERBS, cl_l) and not re.search(r"\b(?:and|then|gives|eats|loses|more|less)\b", cl_l):
                # Only allow unambiguous "N <unit>s with/of M <item>s each" or "$P each"
                if re.search(r"\b(?:each|every|per)\b", cl_l):
                    balance = nums[0][2] * nums[1][2]
                    continue
            all_bound = False
            break

        # Subsequent clauses after initial balance
        if len(nums) == 1:
            val = nums[0][2]
            if re.search(r"\b(?:half|twice|double|triple)\b", cl_l):
                all_bound = False
                break
            if re.search(SUB_VERBS, cl_l) and not re.search(ADD_VERBS, cl_l):
                balance -= val
                continue
            if re.search(ADD_VERBS, cl_l) and not re.search(SUB_VERBS, cl_l):
                balance += val
                continue
            all_bound = False
            break
        else:
            all_bound = False
            break

    if all_bound and balance is not None and balance >= 0:
        # Verify question doesn't introduce extra unparsed numbers (e.g. "in a week", "in 3 days")
        q_nums = _extract_clause_numbers(question)
        if q_nums:
            return None
        if unit_price is not None:
            if re.search(r"\b(?:dollars?|money|make|earn|cost|spend|pay|total)\b", ql):
                ans = balance * unit_price
                if ans.denominator == 1:
                    return int(ans)
            return None
        else:
            if re.search(r"\b(?:how many|how much|left|remain|remaining|total|now)\b", ql) and not re.search(r"\b(?:percent|%|fraction|ratio|average|per)\b", ql):
                if balance.denominator == 1:
                    return int(balance)

    return None
