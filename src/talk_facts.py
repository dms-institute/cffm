"""DMST_WM core records rewritten as FEL. A PROPOSAL by Claude for the talker, NOT part of the DMST WM (whose records are all informal English).
Each fact names the first 6 hex digits of the DMST_WM record it was read from. "Every" can be stronger than the record's own wording."""
# term: (parent, record it is read from or None when Claude added it just to give the word a type)
KINDS = {k: (p, r) for k, p, r in [l.split() for l in """
system object -|agent system bef793|rock agent bef793|thermostat agent ba44ad|person agent -|brain system -|motif_system system b093bd|entity object 0cae21|relation object 6234a1
distinction relation 72d275|state object -|future_state state -|goal future_state 6d95f7|constraint object -|problem constraint 833243|motif object 457f76|information object c2a5a1|signal information -
model information cdb258|world_model model e22951|memory model 0d6e5e|wisdom world_model c83823|definition information -|observation information -|hypothesis information -
awareness object c123bf|fundamental_awareness awareness 1bfbcd|consciousness awareness 8cfd6c|dream awareness 8cfd6c|lucid_dream consciousness 8cfd6c|waking_life consciousness 8cfd6c|quale object 7433f2
process object -|noticing process 2863a4|will noticing 704e73|choice process a34f24|free_will choice 1bfbcd|good_question noticing ca19e1|integration process fe5efc|processing integration 8f49cf|understanding integration ee3cb1
communication process 0e815c|causality communication da4779|problem_solving communication b6a316|learning process 377a88|modeling process -|reasoning process 94ae06|creativity process 78b222|intelligence object 09eb8b|learning_ability object 47a782
infinity process 761423|graph_rewrite process -|merge graph_rewrite 064a45|diverge graph_rewrite 5e2c08|destruction process feec29|attention process 4c27a2|thinking process fd8eee|recall process 3964fc|rcd object 466fa3|complexity rcd ef5523
time object ae3fdf|spacetime object 8e77f5|matter object 8e77f5|space object -|state_space space -|dynamics_space space 7eec65|path object -|geodesic path cb12ae|trajectory path -|flow_field object -|knowledge flow_field eb9ffc|connection relation -
working_memory object 912f2b|bandwidth object -|morality object 9d61b8|motivation object 0aac25|identity object 2f98f4|continuity object -|value object -|zombie object def12f|randomness object 7a9948|born_rule object 2f0c98|least_action object cb12ae|animism object be9aa2""".replace("\n", "|").split("|") if l]}
KINDS["free_will"] = ("choice", "6c07b1")
MASS = set("""information wisdom awareness fundamental_awareness consciousness waking_life noticing will free_will integration processing understanding communication causality problem_solving learning modeling reasoning creativity
intelligence learning_ability destruction attention thinking recall rcd complexity time spacetime matter knowledge working_memory bandwidth morality motivation identity continuity randomness least_action animism merge diverge memory born_rule""".split())
SAME = {"complexity": "rcd"}  # ef5523: "Complexity is RCD"
ALIAS = {"destroyed": "destruction", "destroying": "destruction", "remember": "recall", "pattern": "motif", "patterns": "motif", "qualia": "quale", "experience": "noticing", "will": "will", "human": "person", "people": "person", "humans": "person", "mind": "brain", "minds": "brain", "fa": "fundamental_awareness", "pure awareness": "awareness",
    "aware": "awareness", "conscious": "consciousness", "ethics": "morality", "moral": "morality", "p-zombie": "zombie", "p-zombies": "zombie", "geodesics": "geodesic", "memories": "memory", "remembering": "recall", "smart": "intelligence", "intelligent": "intelligence",
    "creative": "creativity", "merging": "merge", "merges": "merge", "diverging": "diverge", "rewrites": "graph_rewrite", "rewrite": "graph_rewrite", "relational causal density": "rcd", "principle of least action": "least_action", "lucid dreaming": "lucid_dream", "dreaming": "dream",
    "thought": "thinking", "thoughts": "thinking", "infinities": "infinity", "hypotheses": "hypothesis", "awake": "waking_life", "being awake": "waking_life", "problem solving": "problem_solving", "solving problems": "problem_solving", "wm": "world_model", "random": "randomness", "worldview": "world_model", "future": "future_state", "values": "value", "question": "good_question"}
# verb: (3rd person, base, past participle, slot-1 kind, slot-2 kind)
VERBS = {v[0]: v for v in [tuple(l.split()) for l in """creates create created object object|draws draw drawn object distinction|pursues pursue pursued agent goal|interprets interpret interpreted agent information|contains contain contained object object|updates update updated object object
requires require required object object|optimizes optimize optimized object rcd|tracks track tracked object object|produces produce produced object object|reduces reduce reduced process object|compresses compress compressed object information|explains explain explained object object
describes describe described information object|constrains constrain constrained constraint space|sends send sent agent signal|reaches reach reached process object|solves solve solved object problem|allocates allocate allocated process object|fills fill filled object object
follows follow followed object object|identifies identify identified process object|joins join joined object object|splits split split process object|changes change changed object object|activates activate activated process object|exceeds exceed exceeded object object
selects select selected object object|uses use used object object|notices notice noticed awareness object|orders order ordered object object|tests test tested process object|forms form formed object object|lacks lack lacked object object|supports support supported object object|accompanies accompany accompanied object object""".replace("\n", "|").split("|")]}
# subject | verb | object | record. Verb "isa" = second kind beyond the tree; "never" = negative fact
FACTS = [tuple(x.strip() for x in l.split("|")) for l in """
agent|pursues|goal|bef793
agent|requires|processing|d5f7f5
agent|interprets|information|c2a5a1
agent|sends|signal|0e815c
goal|contains|path|6d95f7
problem|constrains|state_space|833243
problem|contains|constraint|833243
information|contains|motif|c2a5a1
model|describes|information|cdb258
world_model|contains|observation|e22951
world_model|contains|hypothesis|e22951
world_model|contains|definition|e22951
world_model|contains|value|92c5ed
wisdom|contains|value|a882db
causality|requires|signal|1e3cf0
causality|updates|state|1e3cf0
understanding|updates|world_model|ee3cb1
creativity|creates|connection|78b222
creativity|forms|path|94ae06
communication|requires|signal|0e815c
communication|updates|world_model|0e815c
communication|reaches|goal|e58e33
signal|updates|world_model|0aff81
noticing|draws|distinction|2863a4
noticing|requires|will|ba44ad
noticing|creates|distinction|72d275
fundamental_awareness|creates|distinction|8dbe14
fundamental_awareness|selects|future_state|70e0a0
awareness|draws|distinction|c123bf
awareness|contains|quale|7433f2
distinction|forms|time|ae3fdf
consciousness|requires|awareness|8cfd6c
consciousness|notices|awareness|8cfd6c
consciousness|tracks|complexity|e45f6d
consciousness|fills|working_memory|912f2b
dream|lacks|consciousness|8cfd6c
processing|produces|quale|7433f2
processing|creates|integration|8f49cf
memory|supports|processing|1a929e
free_will|selects|future_state|e663ff
choice|creates|distinction|a34f24
relation|joins|entity|6234a1
motif_system|contains|entity|b093bd
motif_system|contains|relation|b093bd
merge|joins|entity|064a45
diverge|splits|entity|5e2c08
merge|creates|future_state|77eb13
graph_rewrite|forms|time|a35155
matter|requires|awareness|8e77f5
matter|contains|relation|8e77f5
spacetime|contains|relation|8e77f5
rcd|produces|spacetime|3eeaf9
rcd|explains|born_rule|2f0c98
rcd|produces|motivation|0aac25
rcd|contains|relation|466fa3
morality|optimizes|rcd|9d61b8
intelligence|optimizes|rcd|977aa8
intelligence|solves|problem|09eb8b
creativity|accompanies|intelligence|1f9ee7
learning_ability|compresses|observation|47a782
learning|identifies|causality|377a88
destruction|reduces|rcd|feec29
problem_solving|updates|world_model|b6a316
problem_solving|reaches|goal|b6a316
reasoning|reaches|goal|94ae06
reasoning|creates|connection|d48b6b
reasoning|selects|future_state|754df1
thinking|follows|trajectory|fd8eee
thinking|requires|bandwidth|870138
attention|allocates|bandwidth|4c27a2
recall|activates|motif|3964fc
knowledge|follows|rcd|eb9ffc
geodesic|explains|least_action|cb12ae
dynamics_space|contains|geodesic|7eec65
state_space|contains|trajectory|12e63e
identity|requires|continuity|2f98f4
motivation|optimizes|rcd|0aac25
rock|contains|quale|be9aa2
thermostat|contains|quale|cb3b78
thermostat|draws|distinction|ba44ad
brain|contains|awareness|cb3b78
brain|contains|quale|cb3b78
animism|requires|processing|be9aa2""".strip().splitlines()]
NEVER = {"zombie": ("Zombies cannot exist", "def12f"), "randomness": ("Pure randomness does not exist", "7a9948")}

import os
if os.environ.get("FC_FACTS") == "big": import talk_facts_big; talk_facts_big.extend(globals())   # about 16 times as many facts, 9 times as many concepts
