from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent/'results';d=pd.read_csv(P/'seed_metrics.csv');s=pd.read_csv(P/'strata.csv');b=pd.read_csv(P/'sellers.csv');
from paper_cases import PAPER_CASES
assert len(d)==len(PAPER_CASES)*30 and not d.duplicated(['case','seed']).any()
assert np.allclose(d.payment-d.cost,d.profit) and np.allclose(d.start_soc+d.generation-d.energy-d.curtailed,d.end_soc)
assert np.allclose(d.margin,d.rounding_margin+d.discretionary_margin)
assert (d.served+d.no_feasible==d.requests).all()
metrics=['weighted_price','weighted_cost','margin','relative_margin','energy','payment','profit','service_rate','fulfillment','mean_feasible','curtailed','no_feasible','coverage','allowed_coverage','unseen_context_rate','below_bid_rate','below_sale_rate','cap_sale_rate','min_cost_win_rate','excess_cost_per_kwh','rounding_margin','discretionary_margin','clip_rate','demand_per_generation','direct_solar','battery_sales','stored_solar']
rng=np.random.default_rng(686);idx=rng.integers(0,30,(10000,30));summary=[]
for case,g in d.groupby('case',sort=False):
    g=g.sort_values('seed');assert len(g)==30
    for m in metrics:
        v=g[m].to_numpy();bs=v[idx].mean(axis=1);summary.append(dict(case=case,metric=m,mean=v.mean(),lo=np.quantile(bs,.025),hi=np.quantile(bs,.975)))
pd.DataFrame(summary).to_csv(P/'summary.csv',index=False)
comparisons=[('proposed','minimum_cost'),('posted_4h','proposed'),('posted_24h','proposed'),('limited_1','proposed'),('limited_2','proposed'),('limited_3','proposed'),('floor_clip','proposed'),('floor_none','proposed'),('floor_clip_limited','floor_clip'),('floor_none_limited','floor_none'),('floor_clip_limited','limited_1'),('floor_none_limited','limited_1'),('bess_200','bess_50'),('bess_150','proposed'),('step_0.025','proposed'),('step_0.1','proposed'),('equal_step_0.1','equal_step_0.025'),('demand_1.65_full','demand_0.65_full'),('long_proposed','proposed'),('long_limited','long_proposed')]
for x in (.65,1.35,1.65):comparisons.append((f'demand_{x:g}_limited',f'demand_{x:g}_full'))
contrasts=[]
for a,c in comparisons:
    x=d[d.case==a].set_index('seed').sort_index();y=d[d.case==c].set_index('seed').sort_index();assert x.index.equals(y.index)
    for m in ('weighted_price','weighted_cost','margin','service_rate','energy','payment','profit','mean_feasible','curtailed','min_cost_win_rate','below_sale_rate'):
        v=(x[m]-y[m]).to_numpy();lo,hi=np.quantile(v[idx].mean(axis=1),[.025,.975]);contrasts.append(dict(lhs=a,rhs=c,metric=m,mean=v.mean(),lo=lo,hi=hi))
pd.DataFrame(contrasts).to_csv(P/'paired_contrasts.csv',index=False)
# Conditional pooled statistics, seed-cluster resampling, including zero-feasible counts.
rows=[]
for (case,k),g in s.groupby(['case','feasible'],sort=False):
    a=g.set_index('seed').reindex(range(442,472),fill_value=0);v=a[['requests','served','energy','profit','payment']].to_numpy();z=v.sum(axis=0);boot=v[idx].sum(axis=1)
    p=z[4]/z[2] if z[2] else np.nan;m=z[3]/z[2] if z[2] else np.nan
    def ci(i):
        if not z[2]:return [np.nan,np.nan]
        arr=np.divide(boot[:,i],boot[:,2],out=np.full(len(boot),np.nan),where=boot[:,2]>0);return np.nanquantile(arr,[.025,.975])
    pl,ph=ci(4);ml,mh=ci(3)
    rows.append(dict(case=case,feasible=k,requests=z[0],served=z[1],energy=z[2],price=p,cost=p-m,margin=m,price_lo=pl,price_hi=ph,margin_lo=ml,margin_hi=mh))
pd.DataFrame(rows).to_csv(P/'feasible_strata_summary.csv',index=False)
b.groupby(['case','station'],sort=False)[['wins','profit','energy','payment','cost']].mean().reset_index().to_csv(P/'seller_summary.csv',index=False)
# Store all base-case trace-derived values for plotting; no cherry-picked seed.
rows=[];freq=[];hourly=[];transactions=[]
for f in sorted((P/'traces').glob('*.npz')):
    case,seed=f.stem.rsplit('_',1);z=np.load(f);seed=int(seed)
    for phase in ('training','eval'):
        key=phase+'_trace'
        if key not in z:continue
        t=pd.DataFrame(z[key],columns=z['trace_columns']);t['case']=case;t['seed']=seed;t['phase']=phase
        if case=='proposed':
            for station,g in t.groupby('station'):
                for ep,h in g.groupby((g.hour.astype(int)-1)//1000+1):
                    rows.append(dict(seed=seed,phase=phase,station=int(station),episode=ep,mean_offer=h.price.mean(),bids=h.price.count(),wins=h.winner.sum()))
                if phase=='eval':
                    for a,h in g[g.price.notna()].groupby('price'):
                        freq.append(dict(seed=seed,station=int(station),price=a,bids=len(h),wins=h.winner.sum(),reward=h.reward.sum()))
        if phase=='eval' and (case.startswith(('step_','equal_step_','limited_')) or case=='proposed'):
            w=t[t.winner==1].copy();w['margin']=w.price-w.cost;transactions.append(w[['case','seed','hour','station','demand','feasible','price','cost','margin']])
    if case in ('proposed','minimum_cost','posted_4h','posted_24h'):
        f2=pd.DataFrame(z['eval_flow'],columns=z['flow_columns']);f2['case']=case;f2['seed']=seed;f2['hour_of_day']=(f2.hour.astype(int)-1)%24
        hourly.append(f2.groupby(['case','seed','station','hour_of_day'])[['pv','direct_solar','battery_sales','stored_solar','curtailed','soc_start','soc_end']].mean().reset_index())
pd.DataFrame(rows).to_csv(P/'anchor_learning_by_episode.csv',index=False)
pd.DataFrame(freq).to_csv(P/'anchor_evaluation_actions.csv',index=False)
pd.concat(hourly).to_csv(P/'hourly_energy_profiles.csv',index=False)
pd.concat(transactions).to_csv(P/'transaction_margins.csv.gz',index=False,compression='gzip')
print(d.groupby('case',sort=False)[['weighted_price','weighted_cost','margin','energy','service_rate','mean_feasible','curtailed','below_sale_rate','min_cost_win_rate']].mean().round(4).to_string())
