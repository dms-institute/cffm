import gzip, json, re, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GLOVE = os.path.expanduser('~/gensim-data/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz')
GWM = '/home/david/Projects/World_Model/GWM/definitions/gate.jsonl'
KINDOF = re.compile(r'^An? (.+?) is a kind of (.+?)\.$')

def glove_raw(n=60000):
    cache = f'{ROOT}/data/glove{n}.npz'
    if os.path.exists(cache):
        z = np.load(cache); return list(z['w']), z['E']
    words, vecs = [], []
    with gzip.open(GLOVE, 'rt', encoding='utf8') as f:
        for line in f:
            p = line.rstrip().split(' ')
            if len(p) < 50 or not re.fullmatch(r'[a-z]+', p[0]): continue
            words.append(p[0]); vecs.append(np.asarray(p[1:], dtype=np.float32))
            if len(words) >= n: break
    E = np.stack(vecs); np.savez(cache, w=np.array(words), E=E); return words, E

def gwm_parents():
    par = {}
    for l in open(GWM):
        m = KINDOF.match(json.loads(l)['text'])
        if m: par.setdefault(m.group(1).lower(), set()).add(m.group(2).lower())
    return par

def gwm_hierarchy(idx):
    """ancestor sets with depth for in-vocab words, closing over ALL GWM kind-of records."""
    par, anc = gwm_parents(), {}
    for w in idx:
        if w not in par: continue
        d, frontier, seen = 1, set(par[w]), {}
        while frontier and d <= 12:
            for p in frontier: seen.setdefault(p, d)
            frontier = {q for p in frontier for q in par.get(p, ()) if q not in seen}; d += 1
        a = {idx[p]: dd for p, dd in seen.items() if p in idx and p != w}
        if a: anc[idx[w]] = a
    return anc

def hierarchy_vocab():
    """the words E3 needs (hierarchy words + their ancestors), in GloVe frequency order."""
    words, _ = glove_raw(); idx = {w: i for i, w in enumerate(words)}
    A = gwm_hierarchy(idx); need = set(A) | {a for s in A for a in A[s]}
    return [words[i] for i in sorted(need)]

def load_geometry(geom, vocab, shuffle=False, seed=0):
    """unit vectors for `vocab` under geometry 'glove' or 'lm' (cached LM hidden states)."""
    if geom == 'glove':
        words, E = glove_raw(); gi = {w: i for i, w in enumerate(words)}; M = E[[gi[w] for w in vocab]]
    else:
        z = np.load(f'{ROOT}/data/{geom}.npz'); li = {w: i for i, w in enumerate(z['w'])}; M = z['E'][[li[w] for w in vocab]]
    M = M - M.mean(0) if geom != 'glove' else M        # LM states share a large common direction; remove it
    M = M / np.linalg.norm(M, axis=1, keepdims=True)
    if shuffle: M = M[np.random.default_rng(seed).permutation(len(M))]
    return vocab, {w: i for i, w in enumerate(vocab)}, M.astype(np.float32)

def roc_auc_score(y, s):
    from scipy.stats import rankdata
    y = np.asarray(y); r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
