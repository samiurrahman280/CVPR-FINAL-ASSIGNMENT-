import csv,sys,re,collections
import numpy as np
"""drafts.txt (photo number in the tool's order, '?' = unsure) -> draft CSV"""
src,photos,out=sys.argv[1:4]
r=sorted(csv.DictReader(open(photos)),key=lambda x:(x['Species'],x['Filename']))
D={}
for l in open(src):
    m=re.match(r'(\d+)(\??) (.+)$',l.strip()); n=int(m[1]); assert n not in D,n
    v=m[3]; s=v if v in('full','none') else 'box'
    b=[[0,0,256,256]] if s=='full' else [] if s=='none' else [list(map(int,q.split(','))) for q in v.split(';')]
    for x0,y0,x1,y1 in b: assert 0<=x0<x1-3 and x1<=256 and 0<=y0<y1-3 and y1<=256,(n,b)
    D[n]=(s,b,bool(m[2]))
assert sorted(D)==list(range(1,241))
c=collections.defaultdict(collections.Counter)
with open(out,'w') as f:
    f.write('Filename,Species,status,x0,y0,x1,y1,unsure,checked\n')
    for n in range(1,241):
        s,b,u=D[n];x=r[n-1];g=np.zeros((256,256),bool)
        for q in b or [['']*4]:
            f.write(','.join(map(str,[x['Filename'],x['Species'],s,*q,'yes' if u else 'no','no']))+'\n')
        for x0,y0,x1,y1 in b: g[y0:y1,x0:x1]=1
        c[x['Species']].update({s:1,'unsure':u,'half_or_less':int(0<g.mean()<=.5)})
t=collections.Counter()
for k,v in c.items(): print(k,dict(v)); t+=v
print('TOTAL',dict(t))
