"""E5: usual recipe against light recipe on the fresh days, per class, and the figure."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; RES=ROOT/'results'; PRED=RES/'predictions'; OUT=RES/'recomputed'; OUT.mkdir(exist_ok=True)
LABELS='https://raw.githubusercontent.com/AlexOlsen/DeepWeeds/master/labels/labels.csv'
# ── cell 1 ──
import glob,os,shutil,numpy as np,pandas as pd
ids=['dinov2-vit-s14','convnext-tiny','resnet-50','efficientnet-b0']
nm=dict(zip(ids,['DINOv2 ViT-S/14','ConvNeXt-Tiny','ResNet-50','EfficientNet-B0'])); M=list(nm.values())
P={}
for s in ids:
    for rec in('usual','light'):
        for rep in(1,2,3): P[nm[s],rec,rep]=pd.read_csv(PRED/'e5'/f'{s}_fresh_{rec}_{rep}_predictions.csv',dtype={'day':str})
saved=pd.read_csv(PRED/'e5'/'e5_main.csv')
L=['Chinee apple','Lantana','Parkinsonia','Parthenium','Prickly acacia','Rubber vine','Siam weed','Snake weed','Negative']
for r in(1,2,3): assert len({tuple(P[m,c,r].Filename) for m in M for c in('usual','light')})==1
q=P[M[0],'usual',1]; days=sorted(set().union(*[set(t.day) for t in P.values()])); print(len(q),'photos',len(days),'days', 'overlap with earlier test days:',len(set(days)&set().union(*[set(pd.read_csv(f,dtype={'day':str}).day) for f in PRED.glob('*_newday_*.csv')])))
di={d:i for i,d in enumerate(days)}
def f1(c): 
    tp=np.einsum('...ii->...i',c); t=c.sum(-1); s=t+c.sum(-2); return 100*np.nanmean(np.where(t>0,2*tp/np.maximum(s,1e-9),np.nan),-1)
W=np.random.default_rng(7).multinomial(len(days),np.ones(len(days))/len(days),size=5000).astype(float)
pt,bt={},{}
for m in M:
    for c in('usual','light'):
        a,b=[],[]
        for r in(1,2,3):
            t=P[m,c,r]; x=np.zeros((len(days),81)); np.add.at(x,(t.day.map(di).values,(t.Label*9+t.pred).values),1); a.append(f1(x.sum(0).reshape(9,9))); b.append(f1((W@x).reshape(-1,9,9)))
        pt[m,c]=np.array(a); bt[m,c]=np.mean(b,0)
qq=lambda v:np.percentile(v,[2.5,97.5]).round(1)
rows=[]
for m in M:
    g=pt[m,'light']-pt[m,'usual']; rows.append((m,*[pt[m,c].mean().round(1) for c in('usual','light')],g.mean().round(1),qq(bt[m,'light']-bt[m,'usual']),g.round(1),'usual CI',qq(bt[m,'usual'])))
av=lambda c:np.mean([bt[m,c] for m in M],0); print(*rows,sep='\n'); print('avg',np.mean([pt[m,'light'].mean()-pt[m,'usual'].mean() for m in M]).round(2),qq(av('light')-av('usual')),'runs positive',sum((pt[m,'light']>pt[m,'usual']).sum() for m in M))
print(saved.round(2).to_string())
for m in M[1:]: print('DINO minus',m,'usual',round(pt[M[0],'usual'].mean()-pt[m,'usual'].mean(),1),qq(bt[M[0],'usual']-bt[m,'usual']))
rec=pd.DataFrame({(m,c):[np.mean([(P[m,c,r].pred[P[m,c,r].Label==k]==k).mean() for r in(1,2,3)])*100 for k in range(9)] for m in M for c in('usual','light')},index=L)
g=pd.DataFrame({m:rec[m].light-rec[m].usual for m in M}); g['mean gain']=g.mean(axis=1); g['usual mean']=np.mean([rec[m].usual for m in M],0); g['days']=[q[q.Label==k].day.nunique() for k in range(9)]; g['n']=[int((q.Label==k).sum()) for k in range(9)]; print(g.round(0).to_string())
print(rec[M[0]].round(0).T.to_string())

# ── cell 2 ──
import os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'savefig.dpi':300,'font.size':8,'axes.titlesize':9,'axes.titlelocation':'left','axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
for m in M: print('Parthenium called, usual',m,pd.concat([P[m,'usual',r] for r in(1,2,3)]).query('Label==3').pred.map(lambda i:L[i]).value_counts(normalize=True).round(2).head(3).to_dict())
print('Parthenium recall % by model',rec.loc['Parthenium'].round(1).to_dict())
cls=pd.DataFrame({c:rec.xs(c,axis=1,level=1).mean(axis=1) for c in('usual','light')}); cls['test_days']=g['days']; cls['test_photos']=g['n']; cls=cls.round(1); cls.to_csv(OUT/'E5_by_class.csv'); 
saved.round(1).to_csv(OUT/'E5_gain_intervals.csv',index=False)
cls=cls.sort_values('usual',ascending=False); print(cls)
# Shows: Effect of stronger light and colour changes on 21 fresh days: left, gain in macro-F1 with 95% intervals for four models and their average (0.7 points); right, photos named correctly by class for the usual and light recipes.
# Methods:
# 1. Trained four models with the usual and the light recipe, three repeats each, on 39 photo days.
# 2. Tested on photos from 21 other days that no earlier test had used.
# 3. Left: light minus usual macro-F1, averaged over repeats; the average counts the four models equally.
# 4. Intervals: whole photo days drawn again with replacement 5,000 times, with the same draw for both recipes and all models.
# 5. Right: share of each class's test photos named correctly, averaged over models and repeats.
fig,(a,c)=plt.subplots(1,2,figsize=(7.2,3.5),gridspec_kw=dict(width_ratios=[1,1.2]),layout='constrained')
y=np.arange(5)[::-1]; s=saved
a.errorbar(s.gain,y,xerr=[s.gain-s.low,s.high-s.gain],fmt='o',color='#1F4D36',capsize=3,lw=1.4,ms=5)
a.axvline(0,color='#6B6B6B',lw=1); a.axvline(3,color='#6B6B6B',ls='--',lw=1); a.text(3.2,4.6,'H4 limit: 3 points',color='#6B6B6B',fontsize=8,va='center')
a.set_yticks(y,s.model); a.set_ylim(-.5,5); a.set_xlim(-5,9); a.set_xticks(range(-4,9,2)); a.set_xlabel('Gain in macro-F1 on fresh days (points)\nwith 95% interval'); a.set_title('Average gain stays below the limit')
y2=np.arange(9)[::-1]; c.hlines(y2,cls.usual,cls.light,color='#C9D3CB',lw=2,zorder=1)
c.scatter(cls.usual,y2,marker='s',color='#5E8A6E',s=26,label='Usual recipe',zorder=3); c.scatter(cls.light,y2,marker='o',color='#B85512',s=22,label='Light recipe',zorder=4)
c.set_yticks(y2,[f'{i} ({d})' for i,d in zip(cls.index,cls.test_days)]); c.set_xlim(-3,104); c.set_xticks(range(0,101,20)); c.grid(axis='x',color='#E6EAE7',lw=.6); c.set_axisbelow(True)
c.set_ylabel('Class (number of test days)'); c.set_xlabel('Photos named correctly (%),\nmean of four models'); c.set_title('Parthenium fails with both recipes'); c.legend(loc='lower right',bbox_to_anchor=(1.0,0.0))
fig.savefig(OUT/'E5_light_recipe.png'); plt.close(fig)
