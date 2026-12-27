"""E1/E2: 95% intervals for the random-split and new-day scores, and their figure."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; RES=ROOT/'results'; PRED=RES/'predictions'; OUT=RES/'recomputed'; OUT.mkdir(exist_ok=True)
LABELS='https://raw.githubusercontent.com/AlexOlsen/DeepWeeds/master/labels/labels.csv'
# ── cell 1 ──

import glob,os,numpy as np,pandas as pd
res=pd.read_csv(RES/'all_results.csv')
L=['Chinee apple','Lantana','Parkinsonia','Parthenium','Prickly acacia','Rubber vine','Siam weed','Snake weed','Negative']
def cmf(y,p,w=None): 
    return np.bincount(y*9+p,weights=w,minlength=81).reshape(9,9)
def f1(c):
    tp=np.diag(c); den=c.sum(0)+c.sum(1); return np.where(den>0,2*tp/np.where(den>0,den,1),0)
P={}
for f in sorted(PRED.glob('*_[123]_predictions.csv')):
    t=pd.read_csv(f,dtype={'day':str}); 
    if 'pred' not in t: continue
    m=f1(cmf(t.Label.values,t.pred.values)).mean(); a=(t.Label==t.pred).mean()
    k=res[(abs(res.macro_f1-m)<1e-9)&(abs(res.accuracy-a)<1e-9)]
    assert len(k)==1,(f,m,len(k)); k=k.iloc[0]; P[k.model,k.split,int(k['repeat'])]=t
print(len(P),'files matched to the results table')
M=['DINOv2 ViT-S/14','ConvNeXt-Tiny','ResNet-50','EfficientNet-B0']
# same photos per split across models
for s in('random','newday'):
    for r in(1,2,3): assert len({tuple(P[m,s,r].Filename) for m in M})==1
for r in (1,2,3): print(r,'days: test newday',P[M[0],'newday',r].day.nunique(),'random',P[M[0],'random',r].day.nunique())
days=sorted(set().union(*[set(t.day) for t in P.values()])); di={d:i for i,d in enumerate(days)}
# per-day confusion: [day,true,pred]
C={}
for k,t in P.items():
    c=np.zeros((len(days),81)); np.add.at(c,(t.day.map(di).values,t.Label.values*9+t.pred.values),1); C[k]=c
def boot(kind,B=5000,seed=0):
    rng=np.random.default_rng(seed); out={}
    W=rng.exponential(size=(B,len(days))) if kind=='weights' else rng.multinomial(len(days),np.ones(len(days))/len(days),size=B).astype(float)
    for k,c in C.items():
        x=(W@c).reshape(B,9,9); tp=np.einsum('bii->bi',x); sup=x.sum(2); den=x.sum(1)+sup
        f=np.where(den>0,2*tp/np.where(den>0,den,1),np.nan); f=np.where(sup>0,f,np.nan)
        out[k]=np.nanmean(f,1)
    return out
pt={(m,s):100*np.mean([f1(C[m,s,r].sum(0).reshape(9,9)).mean() for r in(1,2,3)]) for m in M for s in('random','newday')}
q=lambda v:np.percentile(v,[2.5,97.5]).round(1)
for kind in('weights','classic'):
    b=boot(kind); S={(m,s):100*np.mean([b[m,s,r] for r in(1,2,3)],0) for m in M for s in('random','newday')}
    dr={m:S[m,'random']-S[m,'newday'] for m in M}; print('\n==',kind)
    for m in M: print(f"{m:16s} random {pt[m,'random']:.1f} {q(S[m,'random'])} newday {pt[m,'newday']:.1f} {q(S[m,'newday'])} drop {pt[m,'random']-pt[m,'newday']:.1f} {q(dr[m])}")
    for m in M[1:]: 
        d=dr[m]-dr[M[0]]; e=S[M[0],'newday']-S[m,'newday']
        print(f"drop({m})-drop(DINO) {(pt[m,'random']-pt[m,'newday'])-(pt[M[0],'random']-pt[M[0],'newday']):.1f} {q(d)} P>0 {np.mean(d>0):.3f} | newday F1 DINO-minus {pt[M[0],'newday']-pt[m,'newday']:.1f} {q(e)}")
    allsm=np.mean(np.all([dr[m]>dr[M[0]] for m in M[1:]],0)); print('share of resamples where DINO drops least',round(allsm,3), '| min drop>=5 share',np.mean(np.min([dr[m] for m in M],0)>=5))
rec=pd.DataFrame({(m[:8],s):100*np.mean([np.diag(c:=C[m,s,r].sum(0).reshape(9,9))/c.sum(1) for r in(1,2,3)],0) for m in M for s in('random','newday')},index=L).round(0)
print(rec.to_string())
nd=pd.Series({L[c]:[P[M[0],'newday',r].query('Label==@c').day.nunique() for r in(1,2,3)] for c in range(9)});print(nd.to_string())
for m in M[:2]:
    print(m,'newday row % (avg)');print(pd.DataFrame(100*sum((x:=C[m,'newday',r].sum(0).reshape(9,9))/x.sum(1,keepdims=True) for r in(1,2,3))/3,index=L,columns=[l[:7] for l in L]).round(0).astype(int).to_string())
print('drop per repeat');print((100*res.pivot_table(index=['model','repeat'],columns='split',values='macro_f1')).assign(d=lambda x:x.random-x.newday).d.unstack().round(1))

# ── cell 2 ──

lab=pd.read_csv(LABELS); lab['day']=lab.Filename.str[:8]
box=set(pd.read_csv(ROOT/'data'/'box_photos_240.csv').Filename)
print('box photos in every test set:',all(box<=set(t.Filename) for t in P.values()))
def sub(m,s,keep): return 100*np.mean([f1(C[m,s,r].sum(0).reshape(9,9))[keep].mean() for r in(1,2,3)])
for name,drop in {'all nine':[], 'without the 2 species with one test day':[2,3], 'without species with <=2 test days':[2,3,4,5,6]}.items():
    keep=[c for c in range(9) if c not in drop]
    print(name,{m:(round(sub(m,'random',keep),1),round(sub(m,'newday',keep),1),round(sub(m,'random',keep)-sub(m,'newday',keep),1)) for m in M})
def boot_sub(keep,B=5000):
    rng=np.random.default_rng(1);W=rng.multinomial(len(days),np.ones(len(days))/len(days),size=B).astype(float);S={}
    for k,c in C.items():
        x=(W@c).reshape(B,9,9);tp=np.einsum('bii->bi',x);sup=x.sum(2);den=x.sum(1)+sup
        f=np.where(sup>0,2*tp/np.where(den>0,den,1),np.nan)[:,keep];S[k]=np.nanmean(f,1)
    return {m:100*np.mean([S[m,'random',r]-S[m,'newday',r] for r in(1,2,3)],0) for m in M}
b=boot_sub([0,1,4,5,6,7,8]); print('drop CI without one-day species',{m:q(b[m]) for m in M})
for sp in ['Parkinsonia','Parthenium','Rubber vine','Prickly acacia','Siam weed']:
    g=lab[lab.Species==sp].groupby('day').size(); print(sp,dict(g))
for sp in(2,3,5,4):
    t=pd.concat([P[M[0],'newday',r] for r in(1,2,3)]);t=t[t.Label==sp]
    print(L[sp],t.groupby('day').apply(lambda g:pd.Series(dict(n=len(g)/1,acc=round(100*(g.pred==sp).mean()),top=L[g[g.pred!=sp].pred.mode().iloc[0]] if (g.pred!=sp).any() else '')),include_groups=False).to_string())
for d in ['20171121','20171122','20171102','20170130']: print(d,dict(lab[lab.day==d].Species.value_counts()))

# ── cell 3 ──

import os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'savefig.dpi':300,'font.size':8,'axes.titlesize':9,'axes.titlelocation':'left','axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
b=boot('classic'); S={(m,s):100*np.mean([b[m,s,r] for r in(1,2,3)],0) for m in M for s in('random','newday')}
rows=[]
for m in M:
    d=S[m,'random']-S[m,'newday']; r=dict(model=m)
    for nme,p,v in(('random_macro_f1',pt[m,'random'],S[m,'random']),('newday_macro_f1',pt[m,'newday'],S[m,'newday']),('drop',pt[m,'random']-pt[m,'newday'],d),('drop_minus_dinov2_drop',(pt[m,'random']-pt[m,'newday'])-(pt[M[0],'random']-pt[M[0],'newday']),d-(S[M[0],'random']-S[M[0],'newday']))):
        r[nme],(r[nme+'_low'],r[nme+'_high'])=round(p,1),q(v)
    rows.append(r)
T=pd.DataFrame(rows); T.to_csv(OUT/'E1_E2_confidence_intervals.csv',index=False); print(T.T.to_string())
rr=pd.DataFrame({s:[100*np.mean([np.mean((t:=P[M[0],s,r])[t.Label==c].pred==c) for r in(1,2,3)]) for c in range(9)] for s in('random','newday')},index=L)
nn={L[c]:sorted({P[M[0],'newday',r].query('Label==@c').day.nunique() for r in(1,2,3)}) for c in range(9)}
rr=rr.sort_values('newday',ascending=False); print(rr.round(1),nn)
# Shows: Where the new-day drop comes from: a, drop in macro-F1 with 95% intervals for four models; b, DINOv2 recall by species, random against new days. Parthenium falls from 97% to 11%.
# Methods:
# 1. Used the saved predictions of all 24 runs (four models, two splits, three repeats).
# 2. Left: random-split minus new-day macro-F1, averaged over repeats.
# 3. Intervals: whole photo days drawn again with replacement 5,000 times, using the same draw for all models and repeats; a class missing from a draw is left out of that average.
# 4. Right: share of each class's test photos that DINOv2 names correctly, averaged over repeats.
fig,(a,c)=plt.subplots(1,2,figsize=(7.2,3.5),gridspec_kw=dict(width_ratios=[1,1.35]),layout='constrained')
y=np.arange(4)[::-1]
a.errorbar(T['drop'],y,xerr=[T['drop']-T.drop_low,T.drop_high-T['drop']],fmt='o',color='#1F4D36',capsize=3,lw=1.4,ms=5)
a.axvline(5,color='#6B6B6B',ls='--',lw=1); a.text(6,3.55,'H1 limit: 5 points',color='#6B6B6B',fontsize=8,va='center')
a.set_yticks(y,T.model); a.set_ylim(-.5,3.8); a.set_xlim(0,60); a.set_xticks(range(0,61,10)); a.set_xlabel('Drop in macro-F1 on new days (points)\nwith 95% interval'); a.set_title('Every model drops by more than 5 points')
y2=np.arange(9)[::-1]
c.hlines(y2,rr.newday,rr.random,color='#C9D3CB',lw=2,zorder=1)
c.scatter(rr.random,y2,marker='s',color='#5E8A6E',s=26,label='Random split',zorder=3); c.scatter(rr.newday,y2,marker='o',color='#B85512',s=30,label='New days',zorder=3)
f=lambda v:(f"{v[0]}" if len(v)==1 else f"{v[0]}–{v[-1]}")
c.set_yticks(y2,[f"{s} ({f(nn[s])})" for s in rr.index]); c.set_xlim(0,104); c.set_xticks(range(0,101,20)); c.grid(axis='x',color='#E6EAE7',lw=.6); c.set_axisbelow(True)
c.set_ylabel('Class (number of test days)'); c.set_xlabel('DINOv2: test photos named correctly (%)'); c.set_title('The drop is largest where test days are few'); c.legend(loc='lower left',bbox_to_anchor=(0.0,0.62) if False else (0.0,0.70))
fig.savefig(OUT/'E1_E2_where_the_drop_comes_from.png'); plt.close(fig)

# ── cell 4 ──

# Shows: Where the new-day drop comes from: left, drop in macro-F1 with 95% intervals for four models; right, DINOv2 recall by class, random against new days. Parthenium falls from 97% to 11%.
# Changed: title of the right panel.
# Methods:
# 1. Used the saved predictions of all 24 runs (four models, two splits, three repeats).
# 2. Left: random-split minus new-day macro-F1, averaged over repeats.
# 3. Intervals: whole photo days drawn again with replacement 5,000 times, using the same draw for all models and repeats; a class missing from a draw is left out of that average.
# 4. Right: share of each class's test photos that DINOv2 names correctly, averaged over repeats.
c.set_title('Species with one test day fall most: 2 of 3') if False else c.set_title('Parkinsonia and Parthenium fall most')
fig.savefig(OUT/'E1_E2_where_the_drop_comes_from.png'); plt.close(fig)
