"""How well do brightness, colour and contrast alone name the class? Needs the DeepWeeds photos.
Run: python source/e5_colour_check.py path/to/unzipped/images"""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; RES=ROOT/'results'; PRED=RES/'predictions'; OUT=RES/'recomputed'; OUT.mkdir(exist_ok=True)
LABELS='https://raw.githubusercontent.com/AlexOlsen/DeepWeeds/master/labels/labels.csv'
# ── cell 1 ──
import numpy as np,pandas as pd,os,glob,sys
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
lab=pd.read_csv(LABELS); lab['day']=lab.Filename.str[:8]
for sp,g in lab.groupby('Species'):
    print(sp,g.day.nunique(),g.day.value_counts().head(9).to_dict())
cand={}
for base in(sys.argv[1],):
    for p in glob.glob(base+'/**/*.jpg',recursive=True): cand[os.path.basename(p)]=p
print('found',sum(f in cand for f in lab.Filename),'of',len(lab))
def st(f):
    a=np.asarray(Image.open(cand[f]).convert('RGB').reduce(4),dtype='float32'); 
    return (*a.mean((0,1)),*a.std((0,1)))
with ThreadPoolExecutor(4) as ex: S=np.array(list(ex.map(st,lab.Filename)))
C=pd.DataFrame(S,columns=['r','g','b','rs','gs','bs']); C.insert(0,'Filename',lab.Filename.values)
print(C.describe().round(1).to_string())

# ── cell 2 ──
import re
nb=open(ROOT/'source'/'build_notebook.py').read()
TD={int(k):set(v.split()) for k,v in re.findall(r'(\d): "([\d ]+)"',nb)}; print({k:len(v) for k,v in TD.items()})
used=set().union(*TD.values()); D=lab.merge(C); D['fresh']=~D.day.isin(used)
print('days',D.day.nunique(),'never tested',D[D.fresh].day.nunique())
t=D.groupby(['Species','fresh']).agg(days=('day','nunique'),n=('day','size')).unstack(); print(t.to_string())
for sp in ['Parkinsonia','Parthenium','Prickly acacia','Rubber vine','Siam weed']: print(sp,{d:(int(n),'tested' if d in used else 'fresh') for d,n in D[D.Species==sp].day.value_counts().items()})
# colour variation between days, non-test days only
D['lum']=np.log(D[['r','g','b']].mean(axis=1)); D['rg']=np.log(D.r/D.g); D['bg']=np.log(D.b/D.g); D['con']=np.log(D[['rs','gs','bs']].mean(axis=1))
for nme,X in(('non-test days',D[D.fresh]),('all',D)):
    m=X.groupby('day')[['lum','rg','bg','con']].mean(); print(nme,'between-day 5/95%',m.quantile([.05,.95]).round(3).to_dict('list'),'sd',m.std().round(3).to_dict(),'within-day sd',X.groupby('day')[['lum','rg','bg','con']].std().median().round(3).to_dict())
# how much can colour alone tell? nearest-centroid / kNN on 6 numbers, no sklearn
from scipy.spatial import cKDTree
F=D[['lum','rg','bg','con']].to_numpy(); F=(F-F.mean(0))/F.std(0); y=D.Label.to_numpy()
def ba(tr,te):
    rng=np.random.default_rng(0); tr=np.concatenate([rng.permutation(i)[:1000] for i in [np.where(tr&(y==c))[0] for c in range(9)]])
    te=np.concatenate([rng.permutation(i)[:300] for i in [np.where(te&(y==c))[0] for c in range(9)]])
    ix=cKDTree(F[tr]).query(F[te],k=15)[1]; p=np.array([np.bincount(v,minlength=9).argmax() for v in y[tr][ix]]); return 100*np.mean([(p[y[te]==c]==c).mean() for c in range(9)])
for r in(1,2,3):
    nd=D.day.isin(TD[r]).to_numpy(); rn=np.random.default_rng(r).random(len(D))<nd.mean(); print('repeat',r,'colour-only balanced acc: random',round(ba(~rn,rn),1),'new days',round(ba(~nd,nd),1))

# ── cell 3 ──
X=D[~D.fresh]; m=X.groupby('day')[['lum','rg','bg','con']].mean()
print('39 training days: 5/95%',m.quantile([.05,.95]).round(3).to_dict('list'),'sd',m.std().round(3).to_dict())
rows=[]
for r in(1,2,3):
    nd=D.day.isin(TD[r]).to_numpy(); rn=np.random.default_rng(r).random(len(D))<nd.mean(); rows.append((f'E2 split {r}',ba(~rn,rn),ba(~nd,nd)))
nd=D.fresh.to_numpy(); rn=np.random.default_rng(4).random(len(D))<nd.mean(); rows.append(('21 fresh days',ba(~rn,rn),ba(~nd,nd)))
T=pd.DataFrame(rows,columns=['split','random_split_balanced_accuracy','new_day_balanced_accuracy']).round(1); T.to_csv(OUT/'E5_colour_only_check.csv',index=False); print(T.to_string())
print(' '.join(sorted(D[D.fresh].day.unique())))
