import json, sys, collections
for f in sys.argv[1:]:
    R = json.load(open(f)); print('\n##', f.split('/')[-1], {k: v for k, v in R.items() if k.startswith('T1')})
    t = collections.defaultdict(dict)
    for k, v in R.items():
        if k.startswith('T2'):
            p = k.split('_'); t['_'.join(p[4:])][p[2].replace('neg', '')[:4] + p[3].replace('depth', '')] = v
    cols = list(next(iter(t.values())).keys()); print(' ' * 24 + ''.join(c.rjust(9) for c in cols))
    for m, r in t.items(): print(m[:24].ljust(24) + ''.join(str(r[c]).rjust(9) for c in cols))
