"""Core DMST vocabulary in FEL with typed slots (a PROPOSAL by Claude, not part of the DMST WM). Checked with World_Model/tools/fel.py."""
import sys, json, os
sys.path.insert(0, os.path.expanduser('~/Projects/World_Model/tools'))
import fel
KINDS = dict(system='object', agent='system', motif_system='system', semantic_information='object', signal='semantic_information', model='semantic_information', world_model='model',
    motif='object', goal='object', problem='object', distinction='object', awareness='object', quale='object', space='object', state_space='space', dynamics_space='space', path='object')
NAMES = dict(system=['rock', 'thermostat', 'brain'], agent=['alice', 'bob', 'franklin', 'levin'], motif_system=['graph_a', 'graph_b', 'lattice', 'cortex_net'],
    semantic_information=['fact_a', 'measurement', 'rumor'], signal=['message', 'spike', 'gesture'], model=['map_model', 'climate_model', 'body_model'], world_model=['dmst_wm', 'general_wm', 'tame_wm'],
    motif=['triangle', 'feedback_loop', 'chain', 'hub'], goal=['survival', 'curiosity', 'proof_goal', 'homeostasis'], problem=['maze', 'puzzle', 'unification', 'navigation'],
    distinction=['self_other', 'figure_ground', 'before_after', 'left_right'], awareness=['waking', 'dreaming', 'lucid_dream', 'pure_awareness'], quale=['redness', 'pain', 'warmth', 'sweetness'],
    state_space=['board_states', 'phase_plane', 'configurations'], dynamics_space=['d_one', 'd_two', 'rewrite_space'], path=['geodesic', 'detour', 'shortcut', 'random_walk'])
FUNS = [('current_goal', 'agent', 'goal'), ('own_model', 'agent', 'world_model'), ('awareness_state', 'agent', 'awareness'), ('sender', 'signal', 'agent'), ('subject', 'model', 'system'),
    ('states', 'system', 'state_space'), ('dynamics', 'motif_system', 'dynamics_space'), ('optimal_path', 'space', 'path'), ('merger', 'motif_system', 'motif_system'), ('centre', 'motif_system', 'motif'),
    ('drawn', 'awareness', 'distinction'), ('content', 'awareness', 'quale'), ('obstacle', 'goal', 'problem'), ('solution', 'problem', 'path'), ('pattern', 'semantic_information', 'motif'), ('report', 'quale', 'signal')]
VERBS = [('pursues', 'agent', 'goal'), ('sends', 'agent', 'signal'), ('updates', 'signal', 'model'), ('interprets', 'agent', 'semantic_information'), ('represents', 'model', 'system'), ('solves', 'agent', 'problem'),
    ('notices', 'awareness', 'distinction'), ('contains', 'motif_system', 'motif'), ('reaches', 'path', 'goal'), ('crosses', 'path', 'space'), ('integrates', 'world_model', 'semantic_information'),
    ('constrains', 'problem', 'space'), ('changes', 'system', 'system'), ('accompanies', 'quale', 'awareness'), ('separates', 'distinction', 'motif'), ('explores', 'agent', 'space')]
sp = lambda t: t.replace('_', ' '); art = lambda t: 'an' if t[0] in 'aeiou' else 'a'; Art = lambda t: art(t).capitalize()
def records():
    R = []
    def add(term, text, slots=()): R.append(dict(id=f'local:{len(R)}', kind='definition', subkind='word', form='fel', term=term, text=text, slots=[dict(name=n, type=sp(t)) for n, t in slots]))
    for k, p in KINDS.items(): add(k, f'{Art(k)} {sp(k)} is a kind of {sp(p)}.')
    for t, ns in NAMES.items():
        for n in ns: add(n, f'{Art(t)} {sp(t)} named {n}.')
    for f, a, r in FUNS: add(f, f'The {f} of {art(a)} {sp(a)} X is {art(r)} {sp(r)}.', [('X', a)])
    for v, a, b in VERBS: add(v, f'{Art(a)} {sp(a)} X {v} {art(b)} {sp(b)} Y.', [('X', a), ('Y', b)])
    return R
def environment():
    env = fel.Environment(records()); assert not env.errors, {k: v.reason for k, v in env.errors.items()}; return env
def accepts(env, text):
    try: env.parse(text); return True
    except fel.FLError: return False
if __name__ == '__main__':
    env = environment(); print(len(records()), 'definitions,', len(env.names), 'names,', len(FUNS), 'functions,', len(VERBS), 'verbs')
    for s in ['alice pursues survival.', 'survival pursues alice.', 'the sender of the report of the content of waking solves maze.', 'the sender of redness solves maze.', 'franklin explores the dynamics of the merger of graph_a.', 'alice explores d_one.', 'rock changes alice.', 'rock pursues survival.']: print(accepts(env, s), s)
