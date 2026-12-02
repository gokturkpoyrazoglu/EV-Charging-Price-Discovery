from engine import Case,run
from dataclasses import asdict
import pandas as pd,numpy as np,json
from pathlib import Path
P=Path(__file__).resolve().parent
seeds=list(range(442,472)); cases=[Case(f'fixed_demand_{n}',stations=n,layout='expand',costs='equal',requests=1,floor='mask') for n in (2,4,8,16)]
(P/'fixed_demand_config.json').write_text(json.dumps(dict(seeds=seeds,cases=[asdict(c) for c in cases],evaluation_hours=1000),indent=2))
rows=[]; sellers=[]; strata=[]
for c in cases:
 for seed in seeds:
  x,s,b,*_=run(c,seed);x['stations']=c.stations;rows.append(x)
  for i,z in enumerate(b):sellers.append(dict(case=c.name,seed=seed,station=i+1,wins=z[0],profit=z[1],energy=z[2],payment=z[3],cost=z[4]))
  for k,z in enumerate(s):strata.append(dict(case=c.name,seed=seed,feasible=k,requests=z[0],served=z[1],energy=z[2],profit=z[3],payment=z[4]))
 print(c.name,pd.DataFrame(rows).query('stations == @c.stations')[['weighted_price','margin','service_rate','fulfillment','mean_feasible']].mean().to_dict(),flush=True)
df=pd.DataFrame(rows);df.to_csv(P/'seed_metrics.csv',index=False);pd.DataFrame(sellers).to_csv(P/'seller_metrics.csv',index=False);pd.DataFrame(strata).to_csv(P/'feasibility_strata.csv',index=False)
assert np.max(np.abs(df.start_soc+df.generation-df.energy-df.curtailed-df.end_soc))<1e-5
assert df.groupby('seed').demand.nunique().max()==1
assert (df.served+df.no_feasible==1000).all()
assert (df.below_sales==0).all()
rng=np.random.default_rng(20261130);ix=rng.integers(0,30,(10000,30));out=[]
for n,g in df.groupby('stations'):
 for m in df.select_dtypes('number').columns.drop(['seed','stations']):
  a=g.sort_values('seed')[m].to_numpy();lo,hi=np.quantile(a[ix].mean(axis=1),[.025,.975]);out.append(dict(stations=n,metric=m,mean=a.mean(),lo=lo,hi=hi))
pd.DataFrame(out).to_csv(P/'metric_summary.csv',index=False)
