"""Directed simple paths with factorial attenuation on the transient FEL graph."""
from math import factorial, fsum


class NodeRCD:
    def __init__(self,n,edges,limit=6):
        if not 1<=limit<=6: raise ValueError('path limit must be 1 to 6')
        self.limit=limit
        self.weights=[1/factorial(k) for k in range(limit+1)]
        self.out=[set() for _ in range(n)]
        self.inc=[set() for _ in range(n)]
        for a,b in edges:
            if a!=b:
                self.out[a].add(b)
                self.inc[b].add(a)

    def value(self,v,extra=None):
        """RCD(v) counts only indirect endpoints that are not direct neighbors."""
        direct=self.out[v]
        if extra is not None: direct=direct|{extra}
        if not direct: return 0.
        seen={v}
        counts=[0]*(self.limit+1)
        def visit(node,depth):
            if node not in direct: counts[depth]+=1
            if depth==self.limit: return
            seen.add(node)
            for nxt in self.out[node]:
                if nxt not in seen: visit(nxt,depth+1)
            seen.remove(node)
        for child in direct: visit(child,1)
        return fsum(c*w for c,w in zip(counts,self.weights))/len(direct)

    def change(self,a,b):
        """Sparse exact change for adding a -> b, leaving this graph untouched."""
        if a==b or b in self.out[a]: return {}
        # The source alone changes denominator and loses b as an indirect end.
        delta={a:self.value(a,b)-self.value(a)}
        # For every other origin the only new paths use a -> b exactly once.
        # Grow prefixes backwards, then disjoint suffixes forwards.
        used={a,b}
        def suffix(node,depth,direct):
            value=self.weights[depth] if node not in direct else 0.
            if depth==self.limit: return value
            used.add(node)
            for nxt in self.out[node]:
                if nxt not in used:
                    value+=suffix(nxt,depth+1,direct)
            used.remove(node)
            return value
        def prefix(node,length):
            if length>=self.limit: return
            for origin in self.inc[node]:
                if origin in used: continue
                used.add(origin)
                direct=self.out[origin]
                # b is already marked to prevent cyclic prefixes.
                gain=self.weights[length+1] if b not in direct else 0.
                if length+1<self.limit:
                    for nxt in self.out[b]:
                        if nxt not in used:
                            gain+=suffix(nxt,length+2,direct)
                delta[origin]=delta.get(origin,0.)+gain/len(direct)
                prefix(origin,length+1)
                used.remove(origin)
        prefix(a,1)
        return {v:d for v,d in delta.items() if d}
