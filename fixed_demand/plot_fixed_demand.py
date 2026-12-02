from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from matplotlib.ticker import MultipleLocator,FormatStrFormatter
P=Path(__file__).resolve().parent
s=pd.read_csv(P/'metric_summary.csv');plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'font.weight':'bold','axes.labelweight':'bold','axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':1.05})
fig,axs=plt.subplots(1,3,figsize=(12,3.45));fig.subplots_adjust(left=.075,right=.985,bottom=.20,top=.87,wspace=.40)
for ax,m,t,ylabel,f in zip(axs,['margin','service_rate','fulfillment'],['(a) Price–cost margin','(b) Charging availability','(c) Energy fulfillment'],['Price–cost margin ($/kWh)','Successful requests (%)','Requested energy supplied (%)'],[1,100,100]):
 d=s[s.metric==m].sort_values('stations');x=np.arange(4);y=d['mean'].to_numpy()*f;lo=d.lo.to_numpy()*f;hi=d.hi.to_numpy()*f
 ax.errorbar(x,y,yerr=[np.maximum(y-lo,0),np.maximum(hi-y,0)],color='#1565c0',marker='o',markersize=5,linewidth=1.6,capsize=3,capthick=1.1,elinewidth=1.1,zorder=3)
 ax.set_xticks(x,['2','4','8','16']);ax.set_xlim(-.2,3.2);ax.set_xlabel('Number of stations');ax.set_ylabel(ylabel);ax.set_title(t,pad=9);ax.grid(True,alpha=.23,linewidth=.5);ax.set_axisbelow(True)
 if f==1:
  ax.set_ylim(0,.4);ax.yaxis.set_major_locator(MultipleLocator(.05));ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
 else:
  ax.set_ylim(0,105);ax.set_yticks(range(0,101,20))
for fmt in ('png','pdf','svg'):fig.savefig(P/f'fig14_fixed_demand.{fmt}',dpi=400,facecolor='white')
