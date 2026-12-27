import re,sys
b={}
for l in open(sys.argv[1]):
    m=re.match(r'(distance|field2|mlp2) (\S+) \[(.*)\]',l)
    if m:
        v=float(m[3].split(',')[-1]); 
        if v>b.get(m[1],(-1,0))[0]: b[m[1]]=(v,m[2])
print(','.join(b[k][1] for k in('distance','field2','mlp2')))
