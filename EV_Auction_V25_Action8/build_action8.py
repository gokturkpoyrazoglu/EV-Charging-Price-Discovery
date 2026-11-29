from pathlib import Path
import argparse, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, PercentFormatter

p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=Path(__file__).resolve().parent.parent/'EV_Auction_V25_Action6/results');a=p.parse_args()
R=a.results;O=Path(__file__).resolve().parent;F=O/'figures';T=O/'tables';A=O/'audit'
for f in (F,T,A):f.mkdir(exist_ok=True)
D=pd.read_csv(R/'seed_metrics.csv');S=pd.read_csv(R/'summary.csv');P=pd.read_csv(R/'paired_contrasts.csv');M=pd.read_csv(R/'transition_metrics.csv');K=pd.read_csv(R/'feasible_strata_summary.csv');TC=pd.read_csv(R/'transition_contrasts.csv')
assert len(D)==1320 and D.groupby('case').seed.nunique().eq(30).all()
assert set(D.seed)==set(range(442,472))
assert len(M)==2760
plt.rcParams.update({'font.family':'DejaVu Sans','font.weight':'bold','axes.labelweight':'bold','axes.titleweight':'bold','axes.linewidth':1.1,'font.size':10,'axes.labelsize':11,'axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':8,'grid.alpha':.24,'grid.linewidth':.5,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
colors=['#1565c0','#ef6c00','#2e7d32','#c62828'];blue,orange,green,red=colors;gray='#607d8b'
idx=np.random.default_rng(686).integers(0,30,(10000,30))
def boot(v):
 v=np.asarray(v);assert len(v)==30;lo,hi=np.quantile(v[idx].mean(axis=1),[.025,.975]);return v.mean(),lo,hi

def stat(case,metric):
 d=S[(S.case==case)&(S.metric==metric)];assert len(d)==1;return tuple(d[['mean','lo','hi']].iloc[0])
def style(ax):
 ax.set_axisbelow(True);ax.grid(True,color='#b0b0b0',alpha=.22);ax.spines[['top','right']].set_visible(False);ax.tick_params(length=3,width=.8)
def save(fig,num):
 for e in ['png','pdf','svg']:fig.savefig(F/f'Fig{num:02d}.{e}',dpi=400)
 plt.close(fig)
def err(ax,x,y,lo,hi,c,label,marker='o',ls='-'):
 ax.errorbar(x,y,yerr=[np.asarray(y)-lo,hi-np.asarray(y)],color=c,marker=marker,ms=4.5,lw=1.5,elinewidth=.8,capsize=2,label=label,ls=ls)
# Fig 12: baseline and evaluation are separate frozen measurements, not training episodes.
G=M[(M.floor=='mask')&(M.pretraining==4000)].copy();rows=[]
for branch in ['full','limited']:
 for x in range(6):
  g=G[(G.branch=='common')&(G.stage=='baseline')] if x==0 else G[(G.branch==branch)&(G.stage==('eval' if x==5 else 'adaptation'))&(G.episode==x)]
  assert len(g)==30 and g.seed.nunique()==30
  for metric in ['price','cost','margin','service','S1','S2','S3','S4']:
   mu,lo,hi=boot(g.sort_values('seed')[metric]);rows.append(dict(branch=branch,position=x,stage='baseline' if x==0 else 'evaluation' if x==5 else 'adaptation',metric=metric,mean=mu,lo=lo,hi=hi))
t=pd.DataFrame(rows);t.to_csv(A/'fig12_values.csv',index=False)
fig,axs=plt.subplots(1,2,figsize=(11.4,4.0));fig.subplots_adjust(left=.08,right=.985,bottom=.18,top=.93,wspace=.32)
for ax in axs:
 style(ax);ax.set_xticks(range(6),['Initial','1000','2000','3000','4000','Eval.']);ax.set_xlabel('Adaptation round (end of block)');ax.axvspan(4.5,5.3,color='#d9e8f5',alpha=.45);ax.axvline(.5,color='#999999',ls='--',lw=.8);ax.set_xlim(-.25,5.25);ax.set_ylim(.55,1.0);ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
ax=axs[0];ax.set_title('(a) Station offers');ax.set_ylabel('Mean offered price ($/kWh)')
for i,c in enumerate(colors):
 z=t[(t.branch=='full')&(t.metric==f'S{i+1}')].sort_values('position');ax.plot(z.position,z['mean'],color=c,marker='o',ms=4.5,lw=1.5,label=f'S{i+1}')
ax.legend(loc='lower left',ncol=2,frameon=True)
ax=axs[1];ax.set_title('(b) Market clearing price');ax.set_ylabel('Clearing price ($/kWh)')
for b,c,label,ls in [('limited',red,'Limited comparison','--'),('full',blue,'Reverse auction','-')]:
 z=t[(t.branch==b)&(t.metric=='price')].sort_values('position');err(ax,z.position,z['mean'],z.lo,z.hi,c,label,ls=ls)
ax.legend(loc='lower left',frameon=True);save(fig,12)
# Fig13: conditional pooled margin and seed-level scarcity experiment.
k=K[(K.case=='proposed')&(K.feasible>0)].sort_values('feasible').copy();assert len(k)==4 and k.served.sum()==D[D.case=='proposed'].served.sum();k.to_csv(A/'fig13_feasible_values.csv',index=False)
cs=[('demand_0.65_full','demand_0.65_limited'),('proposed','limited_1'),('demand_1.35_full','demand_1.35_limited'),('demand_1.65_full','demand_1.65_limited')];rows=[]
for i,(f,l) in enumerate(cs):
 x=stat(f,'demand_per_generation')[0];assert abs(x-stat(l,'demand_per_generation')[0])<1e-10
 for case,b in [(f,'full'),(l,'limited')]:
  for metric in ['margin','service_rate','mean_feasible','weighted_price','weighted_cost','fulfillment']:
   mu,lo,hi=stat(case,metric);rows.append(dict(case=case,branch=b,ratio=x,metric=metric,mean=mu,lo=lo,hi=hi))
u=pd.DataFrame(rows);u.to_csv(A/'fig13_scarcity_values.csv',index=False)
fig,axs=plt.subplots(1,3,figsize=(13,4));fig.subplots_adjust(left=.075,right=.99,bottom=.17,top=.91,wspace=.38)
for ax in axs:style(ax)
ax=axs[0];ax.set_title('(a) Feasible sellers');ax.set_xlabel('Number of feasible stations');ax.set_ylabel('Price-cost margin ($/kWh)');ax.set_xticks([1,2,3,4]);err(ax,k.feasible,k.margin,k.margin_lo,k.margin_hi,blue,'Reverse auction');ax.set_ylim(0,.7);ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
for ax,m,title,ylabel in [(axs[1],'margin','(b) Energy scarcity','Price-cost margin ($/kWh)'),(axs[2],'service_rate','(c) Charging availability','Successful requests (%)')]:
 ax.set_title(title);ax.set_xlabel('Demand / PV generation');ax.set_ylabel(ylabel)
 for b,c,label,ls in [('full',blue,'Full comparison','-'),('limited',red,'Limited comparison','--')]:
  z=u[(u.branch==b)&(u.metric==m)].sort_values('ratio');fac=100 if m=='service_rate' else 1;err(ax,z.ratio,z['mean']*fac,z.lo*fac,z.hi*fac,c,label,ls=ls)
 ax.set_xticks([stat(f,'demand_per_generation')[0] for f,l in cs],[f'{stat(f,"demand_per_generation")[0]:.2f}' for f,l in cs]);ax.legend(loc='best',frameon=True)
 if m=='margin':ax.set_ylim(0,.7);ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
 else:ax.set_ylim(0,105);ax.yaxis.set_major_formatter(FormatStrFormatter('%.0f'))
save(fig,13)
# Table 7: cost constraint contrast with paired seed bootstrap CIs and below-cost sales.
rows=[]
for label,f,l in [('No floor','floor_none','floor_none_limited'),('Price clipping','floor_clip','floor_clip_limited'),('Action masking','proposed','limited_1')]:
 fm,fl,fh=stat(f,'margin');lm,ll,lh=stat(l,'margin');delta,lo,hi=boot(D[D.case==l].sort_values('seed').margin.to_numpy()-D[D.case==f].sort_values('seed').margin.to_numpy());r=P[(P.lhs==l)&(P.rhs==f)&(P.metric=='margin')].iloc[0];assert np.allclose([delta,lo,hi],r[['mean','lo','hi']].astype(float));fd=D[D.case==f];ld=D[D.case==l];rows.append(dict(constraint=label,full_case=f,limited_case=l,full_margin=fm,full_lo=fl,full_hi=fh,limited_margin=lm,limited_lo=ll,limited_hi=lh,paired_difference=delta,diff_lo=lo,diff_hi=hi,full_below_cost_sales=int(fd.below_sales.sum()),limited_below_cost_sales=int(ld.below_sales.sum()),full_sales=int(fd.served.sum()),limited_sales=int(ld.served.sum())))
floor=pd.DataFrame(rows);floor.to_csv(T/'Table07_cost_floor.csv',index=False)
# Table 8: price, margin, success, fulfillment; one row per tested case, and seed-level CIs in machine-readable table.
cases=[('Reference','proposed','Base case'),*[( 'Fixed total capacity',f'fragment_{n}',f'{n} stations') for n in [2,4,8,16]],*[('Scaled market',f'expand_{n}',f'{n} stations') for n in [2,4,8,16]],*[('Multiple EVs',f'multi_{n}',f'{n} EVs/h') for n in [2,3,5]],('Heterogeneity','equal_step_0.05','Equal costs'),('Heterogeneity','cost_wide','Wider cost spread'),('Heterogeneity','bess_heterogeneous','Unequal BESS'),('Heterogeneity','solar_shifted','Shifted PV profiles'),('Heterogeneity','solar_cloudy','Cloudy profiles'),('Heterogeneity','mixed_ev','Mixed EV capacity'),('Heterogeneity','mixed_multi_3','Mixed capacity, 3 EVs/h')]
rows=[]
for group,case,label in cases:
 row=dict(group=group,case=case,scenario=label)
 for m in ['weighted_price','weighted_cost','margin','service_rate','fulfillment','mean_feasible','demand_per_generation']:
  row[m],row[m+'_lo'],row[m+'_hi']=stat(case,m)
 rows.append(row)
rob=pd.DataFrame(rows);rob.to_csv(T/'Table08_robustness.csv',index=False)
# Compact TeX tables for manuscript; caption numbers provisional.
with open(T/'Table07_cost_floor.tex','w') as f:
 f.write(r'\begin{table*}[!t]'+'\n'+r'\caption{Effect of price constraints and access to competing offers.}'+'\n'+r'\label{tab:cost_floor}'+'\n'+r'\centering\small'+'\n'+r'\begin{tabular}{lrrrr}'+'\n'+r'\hline Constraint & Full margin & Limited margin & Difference [95\% CI] & Below-cost sales (full/limited) \\ \hline'+'\n')
 for _,r in floor.iterrows():f.write(f"{r.constraint} & {r.full_margin:.3f} & {r.limited_margin:.3f} & {r.paired_difference:.3f} [{r.diff_lo:.3f}, {r.diff_hi:.3f}] & {r.full_below_cost_sales}/{r.limited_below_cost_sales}"+r' \\'+'\n')
 f.write(r'\hline\end{tabular}'+'\n'+r'\par\smallskip\footnotesize Margins and differences are in USD/kWh. Values are means across 30 seeds. Confidence intervals use paired seed resampling. Below-cost sales are counts pooled across seeds.'+'\n'+r'\end{table*}'+'\n')
with open(T/'Table08_robustness.tex','w') as f:
 f.write(r'\begin{table*}[!t]'+'\n'+r'\caption{Performance under alternative physical configurations and demand profiles.}'+'\n'+r'\label{tab:robustness}'+'\n'+r'\centering\small'+'\n'+r'\begin{tabular}{llrrrr}'+'\n'+r'\hline Group & Configuration & Price & Margin & Served (\%) & Energy met (\%) \\ \hline'+'\n')
 last=None
 for _,r in rob.iterrows():
  group=r.group if r.group!=last else '';last=r.group
  f.write(f"{group} & {r.scenario} & {r.weighted_price:.3f} & {r.margin:.3f} & {100*r.service_rate:.1f} & {100*r.fulfillment:.1f}"+r' \\'+'\n')
 f.write(r'\hline\end{tabular}'+'\n'+r'\par\smallskip\footnotesize Prices and margins are in USD/kWh. Results are means over 30 seeds. Fixed total capacity: 140 kW PV, 400 kWh BESS, one EV/h. Scaled market: 35 kW PV and 100 kWh BESS per station, one EV/h per two stations. Both station-count series use equal costs of 0.325 USD/kWh. All remaining scenarios vary the indicated base-case parameter(s). Prices and margins are conditional on successful sales.'+'\n'+r'\end{table*}'+'\n')
# Archive initialization sensitivity numbers without making another chart.
z=M[(M.floor=='mask')&M.stage.isin(['baseline','eval'])].groupby(['pretraining','branch','stage'])[['price','margin','service']].mean().reset_index();z.to_csv(A/'transition_initialization.csv',index=False)
TC[(TC.floor=='mask')&TC.metric.isin(['price','margin'])].to_csv(A/'transition_paired_contrasts.csv',index=False)
# input fingerprints ensure source integrity and reproducibility
files=['seed_metrics.csv','summary.csv','paired_contrasts.csv','transition_metrics.csv','transition_contrasts.csv','feasible_strata_summary.csv']
(A/'source_sha256.txt').write_text('\n'.join(f'{hashlib.sha256((R/x).read_bytes()).hexdigest()}  {x}' for x in files)+'\n')
print('Generated 2 figures (PNG/PDF/SVG), 2 tables (CSV/LaTeX), audit data. No simulations rerun.')
