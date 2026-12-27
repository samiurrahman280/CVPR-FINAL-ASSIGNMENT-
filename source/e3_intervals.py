"""E3: 95% intervals for the background test, and its figure."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; RES=ROOT/'results'; PRED=RES/'predictions'; OUT=RES/'recomputed'; OUT.mkdir(exist_ok=True)
LABELS='https://raw.githubusercontent.com/AlexOlsen/DeepWeeds/master/labels/labels.csv'
# ── cell 1 ──

import pandas as pd,numpy as np,glob
p=pd.read_csv(PRED/'e3_predictions.csv'); bx=pd.read_csv(RES/'boxes_checked.csv')
dr=pd.read_csv(ROOT/'data'/'boxes_draft.csv')
L=['Chinee apple','Lantana','Parkinsonia','Parthenium','Prickly acacia','Rubber vine','Siam weed','Snake weed','Negative']
M=['DINOv2 ViT-S/14','ConvNeXt-Tiny','ResNet-50','EfficientNet-B0']; V=['original','weed_grey','weed_blur','background_grey','weed_only']
print(p.shape,p.groupby(['model','split','repeat']).size().nunique(),p.groupby(['model','split','repeat']).ngroups,'photos',p.Filename.nunique())
print('boxes cols',list(bx.columns),'photos',bx.Filename.nunique(),bx.checked.value_counts().to_dict() if 'checked' in bx else 'no checked col')
sig=lambda d:{f:(g.status.iloc[0],tuple(map(tuple,g[['x0','y0','x1','y1']].fillna(-1).astype(int).values))) for f,g in d.groupby('Filename')}
a,b=sig(bx),sig(dr); ch=[f for f in b if a.get(f)!=b[f]]; uns=set(dr[dr.unsure=='yes'].Filename); sp=dict(zip(dr.Filename,dr.Species))
print('changed from draft:',len(ch),'of which unsure',len(set(ch)&uns),'of',len(uns)); 
order=sorted(sp,key=lambda f:(sp[f],f))
for f in ch: print(order.index(f)+1,sp[f],b[f],'->',a.get(f))
p['day']=p.Filename.str[:8]; F=p[p.fair]
print('fair photos',F.Filename.nunique(),'days',F.day.nunique()); u=F.drop_duplicates('Filename'); print(u.groupby('Label').agg(n=('day','size'),days=('day','nunique')).rename(index=lambda i:L[i]))
def tab(t): 
    x=t.groupby(['model','split','repeat','version','Label']).correct.mean().groupby(['model','split','repeat','version']).mean()
    return (100*x.groupby(['model','split','version']).mean()).unstack().reindex(columns=V).reindex(M,level=0)
T=tab(F); print(T.round(1))
# day bootstrap, same draw for every model/version
days=sorted(F.day.unique()); di={d:i for i,d in enumerate(days)}
def boot(F,B=5000,seed=0,strat=False):
    rng=np.random.default_rng(seed); W=rng.multinomial(len(days),np.ones(len(days))/len(days),size=B).astype(float); S={}
    for k,g in F.groupby(['model','split','version']):
        h=np.zeros((len(days),9));n=np.zeros((len(days),9)); np.add.at(h,(g.day.map(di),g.Label),g.correct.astype(float)); np.add.at(n,(g.day.map(di),g.Label),1)
        N=W@n; S[k]=100*np.nanmean(np.where(N>0,(W@h)/np.where(N>0,N,1),np.nan),1)
    return S
S=boot(F); q=lambda v:np.nanpercentile(v,[2.5,97.5]).round(1)
c=100/9
for s in('random','newday'):
    for m in M: 
        G=lambda v:S[m,s,v]
        print(s,m,'grey-chance',round(T.loc[(m,s),'weed_grey']-c,1),q(G('weed_grey')-c),'P>=10',np.mean(G('weed_grey')-c>=10).round(3),'P>0',np.mean(G('weed_grey')>c).round(3),'| orig',q(G('original')),'grey',q(G('weed_grey')),'| drop weed',round(T.loc[(m,s),'original']-T.loc[(m,s),'weed_grey'],1),q(G('original')-G('weed_grey')),'| drop control',round(T.loc[(m,s),'original']-T.loc[(m,s),'background_grey'],1),q(G('original')-G('background_grey')))
g=F[F.version=='weed_grey']
print('share answered Negative, weed grey',(100*(g.pred==8).groupby([g.model,g.split]).mean()).round(0).to_dict())
print('original share Negative',(100*(F[F.version=='original'].pred==8).groupby([F[F.version=='original'].model,F[F.version=='original'].split]).mean()).round(0).to_dict())
print('recall per species, weed grey, random'); print((100*g[g.split=='random'].groupby(['Label','model']).correct.mean().unstack()[M]).round(0).rename(index=lambda i:L[i]))
print('recall per species, original newday'); o=F[F.version=='original']; print((100*o[o.split=='newday'].groupby(['Label','model']).correct.mean().unstack()[M]).round(0).rename(index=lambda i:L[i]))
# base rate null: how often species s is named on photos of OTHER species
for m in M:
    x=g[(g.model==m)&(g.split=='random')]; sps=sorted(x.Label.unique()); print(m,'random grey: hit',round(100*np.mean([(x[x.Label==s].pred==s).mean() for s in sps]),1),'same name given to other species',round(100*np.mean([(x[x.Label!=s].pred==s).mean() for s in sps]),1))
for nme,t in {'sure photos only':F[~F.Filename.isin(uns)],'cover<=30%':F[F.covered<=.3],'all boxed photos':p}.items():
    z=tab(t); print(nme,t.Filename.nunique(),t.Label.nunique(),'species'); print((z.weed_grey).unstack().round(1).to_string())

# ── cell 2 ──

import os
rng=np.random.default_rng(1)
def pboot(F,B=5000):
    fs=u.reset_index(drop=True); W=np.zeros((B,len(fs)))
    for s,ix in fs.groupby('Label').groups.items(): W[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),size=B)/len(ix)/fs.Label.nunique()
    pos={f:i for i,f in enumerate(fs.Filename)}; O={}
    for k,g in F.groupby(['model','split','version']):
        O[k]=100*(W@g.groupby('Filename').correct.mean().reindex(fs.Filename).values.astype(float))
    return O
R=pboot(F); rows=[]
for s in('random','newday'):
    for m in M:
        r=dict(model=m,split=s)
        for v in V:
            r[v]=round(T.loc[(m,s),v],1); r[v+'_low'],r[v+'_high']=q(S[m,s,v])
        r['weed_grey_minus_chance']=round(T.loc[(m,s),'weed_grey']-c,1); r['minus_chance_low'],r['minus_chance_high']=q(S[m,s,'weed_grey']-c); r['minus_chance_photo_low'],r['minus_chance_photo_high']=q(R[m,s,'weed_grey']-c); rows.append(r)
E=pd.DataFrame(rows); E.to_csv(OUT/'E3_confidence_intervals.csv',index=False)
print(E[['model','split','weed_grey_minus_chance','minus_chance_low','minus_chance_high','minus_chance_photo_low','minus_chance_photo_high']].to_string())
for m in M: d=S[m,'random','weed_grey']-S[m,'newday','weed_grey']; print(m,'grey random-newday',round(T.loc[(m,'random'),'weed_grey']-T.loc[(m,'newday'),'weed_grey'],1),q(d))
print(u.groupby('day').Label.agg(lambda x:sorted({L[i] for i in x})).to_string())
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'savefig.dpi':300,'font.size':8,'axes.titlesize':9,'axes.titlelocation':'left','axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
# Shows: E3 background test: dots with 95% intervals, balanced accuracy across, four models down, panels for random-split and new-day training; versions original, background covered, weed covered. DINOv2 random split falls from 91.4% to 31.6% with the weed covered.
# Methods:
# 1. Used the saved E3 predictions of all 24 models on the photos whose boxes cover at most half of the picture.
# 2. Scored each weed species separately, then averaged over species and over three repeats. Snake weed has no such photos and is absent.
# 3. Weed covered: grey over the boxes. Background covered: the same area of grey placed on background.
# 4. Intervals: whole photo days drawn again with replacement 5,000 times; a species missing from a draw is left out of that average.
# 5. Dashed line: guessing among nine answers.
fig,ax=plt.subplots(1,2,figsize=(7.08,3.3),sharey=True,layout='constrained')
st={'original':('#1F4D36','o','Original'),'background_grey':('#5B7FA6','s','Background covered (control)'),'weed_grey':('#B85512','D','Weed covered')}
for a,s,t in zip(ax,('random','newday'),('Trained on random split','Trained on new-day split')):
    for i,v in enumerate(st):
        y=3-np.arange(4)+(1-i)*.23; e=E[E.split==s]; co,mk,lb=st[v]
        a.errorbar(e[v],y,xerr=[(e[v]-e[v+'_low']).clip(0),(e[v+'_high']-e[v]).clip(0)],fmt=mk,color=co,ms=4.5,capsize=2,lw=1.2,label=lb)
    a.axvline(c,color='#6B6B6B',ls='--',lw=1,zorder=0,label='Guessing (11%)'); a.set_title(t); a.set_xlim(-4,104); a.set_xticks(range(0,101,20)); a.grid(axis='x',color='#E6EAE7',lw=.6); a.set_axisbelow(True); a.set_xlabel('Balanced accuracy (%), 95% interval')
ax[0].set_yticks(3-np.arange(4),M); ax[0].set_ylim(-.6,3.6)
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='outside lower center',ncols=4)
fig.savefig(OUT/'E3_background_test_intervals.png'); plt.close(fig)
