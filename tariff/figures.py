from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
P=Path(__file__).resolve().parent; R=P/'data'; F=P/'figures'
F.mkdir(exist_ok=True)
D=pd.read_csv(R/'seed_metrics.csv'); S=pd.read_csv(R/'sellers.csv'); keys=['minimum_cost','proposed','posted_4h','posted_24h']; G=D.groupby('case').mean(numeric_only=True).loc[keys]; G.to_csv(R/'all_metric_means.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.weight':'bold','axes.labelweight':'bold','axes.titleweight':'bold','axes.linewidth':1.1,'font.size':10,'axes.labelsize':11,'axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':8,'grid.alpha':.24,'grid.linewidth':.5,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
C=['#1565c0','#ef6c00','#2e7d32','#c62828']; cols=['energy','payment','weighted_price']; lab=['Delivered Energy (kWh)','Total Payment ($)','Average Price ($/kWh)']; fmts=[lambda v:f'{v:,.0f}',lambda v:f'${v:,.0f}',lambda v:f'{v:.3f}']
def save(fig,name):
 for ext in ['png','pdf','svg']:fig.savefig(F/f'{name}.{ext}',dpi=400)
 plt.close(fig)
for interval in [24]:
 cases=keys[:2]+[f'posted_{interval}h'];g=G.loc[cases];g[['energy','payment','weighted_price','weighted_cost','margin','service_rate']].to_csv(R/f'fig06_{interval}h_values.csv')
 fig,axs=plt.subplots(1,3,figsize=(12,12*503/1600));fig.subplots_adjust(left=.07,right=.99,bottom=.16,top=.96,wspace=.40)
 for ax,k,y,fmt in zip(axs,cols,lab,fmts):
  b=ax.bar(range(3),g[k],width=.72,color=[C[2],C[0],C[3]]);ax.set_xticks(range(3),['Zero-Profit','Proposed',f'Learned Posted\n({interval}h)'],fontsize=8);ax.set_ylabel(y);ax.set_ylim(0,G[k].max()*1.18);ax.set_axisbelow(True);ax.grid(True,axis='y',color='#b0b0b0',alpha=.22);ax.tick_params(length=3,width=.7);ax.bar_label(b,labels=[fmt(v) for v in g[k]],padding=3,fontsize=8,fontweight='bold');ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}') if k!='weighted_price' else StrMethodFormatter('{x:.2f}'))
 save(fig,f'Fig06_{interval}h')
 fig,axs=plt.subplots(1,2,figsize=(8,8*796/1600));fig.subplots_adjust(left=.035,right=.965,bottom=.05,top=.88,wspace=.23); rows=[]
 for ax,k,label in zip(axs,['proposed',f'posted_{interval}h'],['Proposed',f'Learned Posted ({interval}h)']):
  v=S[S.case==k].groupby('station').wins.sum().sort_index();total=v.sum();rows.extend(dict(case=k,station=int(i),wins=w,share=w/total,mean_wins=w/30) for i,w in v.items());ax.pie(v,labels=[f'S{i}' for i in v.index],colors=C,startangle=90,counterclock=False,autopct='%1.0f%%',pctdistance=.65,labeldistance=1.09,textprops={'fontsize':9,'fontweight':'bold'},wedgeprops={'edgecolor':'white','linewidth':.7});ax.set_title(f'{label} ({total/30:.1f} mean wins)',fontsize=10,pad=4)
 pd.DataFrame(rows).to_csv(R/f'fig07_{interval}h_values.csv',index=False);save(fig,f'Fig07_{interval}h')
# Paired seed bootstrap, exact archive procedure
idx=np.random.default_rng(686).integers(0,30,(10000,30));rows=[]
for a,b in [('posted_4h','proposed'),('posted_24h','proposed'),('posted_24h','posted_4h')]:
 x=D[D.case==a].set_index('seed').sort_index();y=D[D.case==b].set_index('seed').sort_index();assert x.index.equals(y.index)
 for m in ['weighted_price','weighted_cost','margin','service_rate','energy','payment','profit','mean_feasible','curtailed']:
  v=(x[m]-y[m]).to_numpy();lo,hi=np.quantile(v[idx].mean(axis=1),[.025,.975]);rows.append(dict(lhs=a,rhs=b,metric=m,mean=v.mean(),lo=lo,hi=hi))
pd.DataFrame(rows).to_csv(R/'paired_contrasts.csv',index=False)
S.groupby(['case','station'])[['wins','profit','energy','payment','cost']].mean().to_csv(R/'seller_summary.csv')
