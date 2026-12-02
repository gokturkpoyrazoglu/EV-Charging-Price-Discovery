from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, StrMethodFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

parser=argparse.ArgumentParser(); parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[2]/'results'); args=parser.parse_args()
R=args.results; O=Path(__file__).resolve().parent; F=O/'figures'; A=O/'audit'; F.mkdir(exist_ok=True); A.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.weight':'bold','axes.labelweight':'bold','axes.titleweight':'bold','axes.linewidth':1.1,'font.size':10,'axes.labelsize':11,'axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':8,'grid.alpha':.24,'grid.linewidth':.5,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
C=['#1565c0','#ef6c00','#2e7d32','#c62828']; costs=[.25,.30,.35,.40]
D=pd.read_csv(R/'seed_metrics.csv'); S=pd.read_csv(R/'sellers.csv'); L=pd.read_csv(R/'anchor_learning_by_episode.csv'); H=pd.read_csv(R/'hourly_energy_profiles.csv'); T=pd.read_csv(R/'transaction_margins.csv.gz');
assert len(D)==27*30 and D.groupby('case').seed.nunique().eq(30).all()
M=D[D.case=='proposed'].set_index('seed'); e=L[L.phase=='training'].pivot(index='seed',columns=['station','episode'],values='mean_offer'); change=e.xs(4,level=1,axis=1)-e.xs(1,level=1,axis=1)
cols=['weighted_price','energy','service_rate']; distance=(((M[cols]-M[cols].mean())/M[cols].std())**2).sum(axis=1)**.5
selection=change.rename(columns=lambda x:f'S{x}_last_minus_first').join(M[cols]).assign(all_four_decrease=(change<0).all(axis=1),standardized_distance=distance); seed=int(selection[selection.all_four_decrease].standardized_distance.idxmin()); assert seed==462
selection.to_csv(A/'seed_selection.csv'); print('Selected',seed)

def trace(s):
 z=np.load(R/'traces'/f'proposed_{s}.npz'); tr=pd.DataFrame(z['training_trace'],columns=z['trace_columns']); ev=pd.DataFrame(z['eval_trace'],columns=z['trace_columns']); ev.hour+=4000; t=pd.concat([tr,ev]); assert len(t)==20000; assert (t.price.dropna()<=1+1e-9).all(); assert (t.loc[t.price.notna(),'price']>=t.loc[t.price.notna(),'cost']-1e-9).all()
 # Window in actual auction rounds, including non-offer rounds as NaN (no artificial zero-price bids).
 v=t.pivot(index='hour',columns='station',values='price').reindex(range(1,5001)); return v,v.rolling(50,min_periods=1).mean()
raw,roll=trace(seed); raw.to_csv(A/f'seed{seed}_hourly_offers.csv',index_label='round');roll.to_csv(A/f'seed{seed}_rolling50.csv',index_label='round')

def save(fig,num):
 for ext in ('png','pdf','svg'): fig.savefig(F/f'Fig{num:02d}.{ext}',dpi=400)
 plt.close(fig)
def axstyle(ax,grid='both'):
 ax.set_axisbelow(True);ax.grid(True,axis=grid,color='#b0b0b0',alpha=.22);ax.tick_params(length=3,width=.7)
def learning(ax,small=False):
 ax.set_xlim(1,5000);ax.set_ylim(0,1.1);ax.set_xticks([1000,2000,3000,4000,5000]);ax.yaxis.set_major_locator(MultipleLocator(.2));ax.set_xlabel('Round');ax.set_ylabel('Offer Price ($/kWh)');ax.axvspan(4000,5000,color='#ffb347',alpha=.22,zorder=0);ax.axvline(4000,ls='--',lw=1,color='#444444');ax.text(2000,1.045,'Training',color='#666666',ha='center',va='top',fontsize=7 if small else 9);ax.text(4500,1.045,'Evaluation',color='#995300',ha='center',va='top',fontsize=7 if small else 9);axstyle(ax)
fig,axs=plt.subplots(2,2,figsize=(8,8*1017/1600));fig.subplots_adjust(left=.10,right=.97,bottom=.105,top=.94,wspace=.29,hspace=.42)
for i,ax in enumerate(axs.flat):
 ax.plot(roll.index,roll[i+1],c=C[i],lw=1.15);learning(ax,True);ax.set_title(f'S{i+1}',color=C[i],fontsize=9,pad=2);ax.tick_params(labelsize=7);ax.xaxis.label.set_size(8);ax.yaxis.label.set_size(8)
save(fig,4)
fig,ax=plt.subplots(figsize=(8,8*994/1600));fig.subplots_adjust(left=.12,right=.96,bottom=.12,top=.88)
for i in range(4): ax.plot(roll.index,roll[i+1],color=C[i],lw=1.6,label=f'S{i+1}')
learning(ax);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.13),ncol=4,frameon=False,handlelength=2.0);save(fig,5)
# Aggregate audit: means across all 30 trajectories, not selected for direction.
allroll=np.stack([trace(s)[1].to_numpy() for s in M.index]); mean=np.nanmean(allroll,axis=0);pd.DataFrame(mean,index=range(1,5001),columns=['S1','S2','S3','S4']).to_csv(A/'all_seed_mean_rolling50.csv',index_label='round')
fig,ax=plt.subplots(figsize=(8,5));fig.subplots_adjust(left=.12,right=.98,bottom=.12,top=.85)
for i in range(4): ax.plot(range(1,5001),mean[:,i],color=C[i],lw=1.5,label=f'S{i+1}')
learning(ax);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.13),ncol=4,frameon=False);fig.savefig(A/'All30_seed_mean_rolling50.png',dpi=300);plt.close(fig)
# Fig8: average of each seed's mean energy by station/hour of day.
h=H[H.case=='proposed'].groupby(['station','hour_of_day']).mean(numeric_only=True).reset_index(); h.to_csv(A/'fig08_values.csv',index=False);assert np.allclose(h.pv,h.direct_solar+h.stored_solar+h.curtailed)
fig,axs=plt.subplots(2,2,figsize=(8,8*1133/1600));fig.subplots_adjust(left=.10,right=.99,bottom=.09,top=.94,wspace=.30,hspace=.42)
flowcols=['direct_solar','battery_sales','stored_solar','curtailed'];flowcolors=['#ffd740','#8961be','#4c9e50','#ef5350'];flabels=['Solar sold','Battery sold','To battery','Wasted'];ymax=max(50,h[flowcols].sum(axis=1).max())*1.06
for i,ax in enumerate(axs.flat):
 a=h[h.station==i+1]; x=a.hour_of_day.to_numpy(); bottom=np.zeros(len(a));ax.axvspan(7.5,16.5,color='#f8f6d5',alpha=.30)
 for k,c in zip(flowcols,flowcolors): ax.bar(x,a[k],bottom=bottom,width=.75,color=c,linewidth=0);bottom+=a[k].to_numpy()
 ax.plot(x,a.pv,color='#ff8c00',lw=1.5,marker='o',ms=2);ax.set_ylim(0,ymax);ax.set_xlim(-1.5,24.5);ax.set_xticks(range(0,24,2));ax.set_xlabel('Hour of Day',fontsize=9);ax.set_ylabel('Avg Energy (kWh/round)',fontsize=8.5);ax.set_title(f'S{i+1}',color=C[i],pad=2,fontsize=10);ax.tick_params(labelsize=7);axstyle(ax)
 if i==0: ax.legend([Line2D([0],[0],color='#ff8c00',marker='o',ms=2,lw=1.5)]+[Patch(facecolor=c) for c in flowcolors],['Solar available']+flabels,loc='upper right',fontsize=6,framealpha=.90,labelspacing=.3,borderpad=.4)
save(fig,8)
# Fig9: original three line plots and no-winner percentage, not count.
bs=['bess_50','proposed','bess_150','bess_200'];b=D.groupby('case').mean(numeric_only=True).loc[bs].copy();b['no_winner_pct']=100*(1-b.service_rate);b[['curtailed','energy','no_winner_pct']].to_csv(A/'fig09_values.csv');fig,axs=plt.subplots(1,3,figsize=(12,4));fig.subplots_adjust(left=.075,right=.99,bottom=.16,top=.96,wspace=.40)
for ax,k,label,c in zip(axs,['curtailed','energy','no_winner_pct'],['Curtailed Energy (kWh)','Delivered energy (kWh)','No-winner rounds (%)'],['#e00000','#008000','#607d8b']):
 ax.plot([50,100,150,200],b[k],color=c,lw=1.5,marker='o',ms=5);ax.set_xlabel('Battery capacity (kWh)');ax.set_ylabel(label);ax.set_xticks([50,100,150,200]);axstyle(ax);ax.spines[['top','right']].set_visible(False)
save(fig,9)
# Boxplots use actual cleared transactions pooled over seeds (unweighted per sale), not synthetic or seed means.
def box(num,keys,labels,metric,xlabel,ylabel,color,ratio):
 vals=[T.loc[T.case==k,metric].to_numpy() for k in keys];assert all(len(v)>0 for v in vals);fig,ax=plt.subplots(figsize=(8,8*ratio));fig.subplots_adjust(left=.13,right=.98,bottom=.15,top=.97)
 ax.boxplot(vals,tick_labels=labels,patch_artist=True,widths=.48,showmeans=True,boxprops={'facecolor':color,'edgecolor':color,'alpha':.75,'linewidth':.8},medianprops={'color':'#333333','linewidth':1.2},whiskerprops={'color':'#777777','linewidth':.8},capprops={'color':'#777777','linewidth':.8},meanprops={'marker':'D','markerfacecolor':'white','markeredgecolor':'#666666','markersize':3.5},flierprops={'marker':'|','markeredgecolor':'#555555','markersize':3,'alpha':.55});ax.set_xlabel(xlabel);ax.set_ylabel(ylabel);ax.set_ylim(bottom=0);axstyle(ax);ax.spines[['top','right']].set_visible(False);save(fig,num)
 stats=[]
 for k,v in zip(keys,vals):
  q=np.quantile(v,[0,.25,.5,.75,1]);stats.append(dict(case=k,transactions=len(v),minimum=q[0],q1=q[1],median=q[2],q3=q[3],maximum=q[4],mean=v.mean()))
 pd.DataFrame(stats).to_csv(A/f'fig{num:02d}_boxplot_statistics.csv',index=False)
box(10,['step_0.025','proposed','step_0.1'],['0.025','0.050','0.100'],'margin','Price step Δ ($/kWh)','Margin, price-cost ($/kWh)','#f5a35c',958/1600)
box(11,['limited_1','limited_2','limited_3','proposed'],['1','2','3','4'],'price','Maximum comparable offers','Clearing price ($/kWh)','#a675c0',906/1600)
print('Done 6 figures, 3 formats each')
