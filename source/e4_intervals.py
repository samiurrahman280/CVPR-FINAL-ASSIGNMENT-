"""E4: 95% intervals for Grad-CAM focus and the wider-box check, and their figure."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; RES=ROOT/'results'; PRED=RES/'predictions'; OUT=RES/'recomputed'; OUT.mkdir(exist_ok=True)
LABELS='https://raw.githubusercontent.com/AlexOlsen/DeepWeeds/master/labels/labels.csv'
# ── cell 1 ──

import pandas as pd,numpy as np
s=pd.read_csv(PRED/'e4_heatmap_scores.csv'); w=pd.read_csv(PRED/'e4_wider_boxes.csv'); dr=pd.read_csv(ROOT/'data'/'boxes_draft.csv')
M=['DINOv2 ViT-S/14','ConvNeXt-Tiny','ResNet-50','EfficientNet-B0']; SP=['random','newday']; c=100/9
L=['Chinee apple','Lantana','Parkinsonia','Parthenium','Prickly acacia','Rubber vine','Siam weed','Snake weed','Negative']
for t in(s,w): t['day']=t.Filename.str[:8]
m=s[s.fair&(s.target=='correct species')].copy(); m['focus']*=100
days=sorted(m.day.unique()); di={d:i for i,d in enumerate(days)}; print('photos',m.Filename.nunique(),'days',len(days),'runs',m.groupby(['model','split','repeat']).ngroups)
W=np.random.default_rng(0).multinomial(len(days),np.ones(len(days))/len(days),size=5000).astype(float)
def bt(t,col):  # species equal, mean over repeats, day resampled
    out=[]
    for r,g in t.dropna(subset=[col]).groupby('repeat'):
        h=np.zeros((len(days),9));n=h.copy(); np.add.at(h,(g.day.map(di),g.Label),g[col].astype(float)); np.add.at(n,(g.day.map(di),g.Label),1); N=W@n
        out.append(np.nanmean(np.where(N>0,(W@h)/np.where(N>0,N,1),np.nan),1))
    return np.mean(out,0)
pt=lambda t,col:t.groupby(['repeat','Label'])[col].mean().groupby('repeat').mean().mean()
q=lambda v:np.nanpercentile(v,[2.5,97.5]).round(1)
FO={};FB={};rows=[]
for a in M:
    for b in SP:
        t=m[(m.model==a)&(m.split==b)]; FO[a,b]=pt(t,'focus');FB[a,b]=bt(t,'focus'); lo,hi=q(FB[a,b]); u=t[~t.Filename.isin(dr[dr.unsure=='yes'].Filename)]
        rows.append(dict(model=a,split=b,focus=round(FO[a,b],1),focus_low=lo,focus_high=hi,empty_maps_pct=round(100*t.on_weed.isna().mean(),1))); print(a,b,round(FO[a,b],1),(lo,hi),'per repeat',t.groupby(['repeat','Label']).focus.mean().groupby('repeat').mean().round(1).tolist(),'sure photos',round(pt(u,'focus'),1))
    print('   newday-random',round(FO[a,'newday']-FO[a,'random'],1),q(FB[a,'newday']-FB[a,'random']))
    for b in SP:
        t=m[(m.model==a)&(m.split==b)].dropna(subset=['focus']); z=t.groupby(['Label','correct']).focus.agg(['mean','size']).unstack(); ok=z[(z['size']>=5).all(axis=1)]; d=(ok['mean'][True]-ok['mean'][False])
        print('   ',b,'correct-wrong within species',{L[k]:round(v,1) for k,v in d.items()},'mean',round(d.mean(),1) if len(d) else None)
print('focus per species, newday'); print(m[m.split=='newday'].groupby(['Label','model']).focus.mean().unstack()[M].round(0).rename(index=lambda i:L[i]))
o=m[(m.split=='newday')&~m.correct].dropna(subset=['peak_on_weed']); print('newday wrong answers: hottest point on weed %',(100*o.peak_on_weed.astype(float).groupby(o.model).mean()).round(0).to_dict(),'random-box-area avg',round(100*m.drop_duplicates('Filename').covered.mean(),1))
o2=s[s.fair&(s.target=="model's answer")&(s.split=='newday')&~s.correct]; print('newday wrong, heat for the wrong answer: focus',(100*o2.focus.groupby(o2.model).mean()).round(1).to_dict(),'for weed answers only',(100*o2[o2.pred!=8].focus.groupby(o2[o2.pred!=8].model).mean()).round(1).to_dict(),'Negative',(100*o2[o2.pred==8].focus.groupby(o2[o2.pred==8].model).mean()).round(1).to_dict())
w['c']=100.*w.correct; WR=[]
for a in M:
    for b in SP:
        for px in(0,16,32):
            t=w[(w.model==a)&(w.split==b)&(w.wider_px==px)]; v=bt(t,'c'); lo,hi=q(v); WR.append(dict(model=a,split=b,wider_px=px,score=round(pt(t,'c'),1),low=lo,high=hi,above_chance=round(pt(t,'c')-c,1),share_above_chance=round(np.mean(v>c),3)))
WR=pd.DataFrame(WR); print(WR.to_string())
F=pd.DataFrame(rows)

# ── cell 2 ──

import os
F.to_csv(OUT/'E4_focus_intervals.csv',index=False); WR.drop(columns='share_above_chance').to_csv(OUT/'E4_wider_boxes_intervals.csv',index=False)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'savefig.dpi':300,'font.size':8,'axes.titlesize':9,'axes.titlelocation':'left','axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
# Shows: E4: left, Grad-CAM focus on the weed with 95% intervals for four models and two splits; every focus is above zero, from 5.2 to 21.6 points. Right, random-split score with the weed covered as the boxes widen; DINOv2 falls from 31.6% to 23.1%.
# Methods:
# 1. Used the saved E4 files of all 24 models, on the photos whose boxes cover at most half of the picture.
# 2. Focus: share of the heatmap for the correct species inside the weed boxes, minus the share inside the same boxes mirrored. Empty heatmaps are left out.
# 3. Averaged within each species, then over species, then over three repeats.
# 4. Right: balanced accuracy of the random-split models with grey over the boxes, widened by 0, 16 and 32 pixels on each side.
# 5. Intervals: whole photo days drawn again with replacement 5,000 times; a species missing from a draw is left out of that average.
fig,(a,b)=plt.subplots(1,2,figsize=(7.08,3.4),layout='constrained',gridspec_kw=dict(width_ratios=[1.1,1]))
for k,(sp,co,mk,lb) in enumerate((('random','#1F4D36','o','Random split'),('newday','#B85512','s','New-day split'))):
    e=F[F.split==sp]; a.errorbar(e.focus,3-np.arange(4)+(.5-k)*.3,xerr=[e.focus-e.focus_low,e.focus_high-e.focus],fmt=mk,color=co,ms=4.5,capsize=2,lw=1.2,label=lb)
a.axvline(0,color='#6B6B6B',ls='--',lw=1); a.set_yticks(3-np.arange(4),M); a.set_ylim(-.6,3.6); a.set_xlim(-3,33); a.set_xticks(range(0,31,10)); a.grid(axis='x',color='#E6EAE7',lw=.6); a.set_axisbelow(True)
a.set_xlabel('Focus on the weed (points), 95% interval\n0 = no more than luck'); a.set_title('Every model looks at the weed'); a.legend(loc='upper center',bbox_to_anchor=(.5,-.26),ncols=2)
for i,(mm,co,mk) in enumerate(zip(M,('#B85512','#1F4D36','#5B7FA6','#7A6A9B'),'osD^')):
    e=WR[(WR.model==mm)&(WR.split=='random')]; b.errorbar(e.wider_px+(i-1.5)*1.3,e.score,yerr=[e.score-e.low,e.high-e.score],marker=mk,color=co,ms=4.5,capsize=2,lw=1.2,elinewidth=.7,label=mm)
b.axhline(c,color='#6B6B6B',ls='--',lw=1,label='Guessing (11%)'); b.set_xticks([0,16,32],['Same as E3','+16','+32']); b.set_xlim(-5,37); b.set_ylim(0,52); b.set_yticks(range(0,51,10))
b.set_xlabel('Cover widened on each side (pixels)'); b.set_ylabel('Balanced accuracy (%)'); b.set_title('Weed covered, random split'); b.legend(loc='upper center',bbox_to_anchor=(.5,-.26),ncols=2)
fig.savefig(OUT/'E4_focus_and_wider_boxes.png'); plt.close(fig)
