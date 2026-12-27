"""Checks the sampled RCD of s2.py: true counts of futures by brute force, sampler labels, and sample estimate vs exact RCD with a known legality rule."""
import sys; sys.argv=["s2.py","sheaf","1","load","2000"]; src=open("src/s2.py").read().split("if OBJ == \"load\": M.load")[0]; exec(src)
r=np.random.default_rng(0); lab=lambda x:[NN+h for h,i in OPT[x,True] if h<NF]
def futs(v):
    ok=lambda h,i,x: LEGAL[h,i,x] and not HELD[h,i,x]; V=lambda x:[(h,i,o) for h in VB for i in (0,1) if ok(h,i,x) for o in range(NN) if ok(h,1-i,o)]
    f=[h for h in FN if ok(h,0,v)]; return len(f),len(V(v)),sum(len(V(NN+h)) for h in f)
bad=[v for v in range(NN) if futs(v)!=CNT[v]]; print("entities",NN,"count mismatches",len(bad),[(futs(v),CNT[v]) for v in bad[:3]])
wrong=held=tot=0
for _ in range(60):
    C,ent,ok,w=batch(r)
    for c,o in zip(C,ok.numpy()):
        v,f,h,i,oth=c; m=[]; x=v
        if f is not None: m.append((f,0,x)); x=NN+f
        if h is not None: m+= [(h,i,x),(h,1-i,oth)]
        nb=sum(not LEGAL[a] for a in m); held+=any(HELD[a] for a in m); wrong+=(nb==0)!=bool(o) or nb>1; tot+=1
print("sampled",tot,"wrong labels",wrong,"held-out pairings leaked",held)
