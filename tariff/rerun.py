from pathlib import Path
import numpy as np,pandas as pd
from engine import cases,run,TRACE,FLOW
O=Path(__file__).resolve().parent/'data'
keys=['minimum_cost','proposed','posted_4h','posted_24h']; xs=[]; ss=[]; hh=[]; audits=[]
for c in cases():
 if c.name not in keys: continue
 for seed in range(442,472):
  x,s,b,q,v,tt,et,tf,ef=run(c,seed,True);xs.append(x)
  for i,z in enumerate(b):ss.append(dict(case=c.name,seed=seed,station=i+1,wins=z[0],profit=z[1],energy=z[2],payment=z[3],cost=z[4]))
  f=pd.DataFrame(ef,columns=FLOW);f['case']=c.name;f['seed']=seed;f['hour_of_day']=(f.hour.astype(int)-1)%24
  hh.append(f.groupby(['case','seed','station','hour_of_day'])[['pv','direct_solar','battery_sales','stored_solar','curtailed','soc_start','soc_end']].mean().reset_index())
  if c.interval>1:
   for trace,phase in [(tt,'training'),(et,'evaluation')]:
    t=pd.DataFrame(trace,columns=TRACE);t['episode']=(t.hour.astype(int)-1)//1000;t['block']=((t.hour.astype(int)-1)%1000)//c.interval
    assert t.groupby(['episode','block','station']).action.nunique().max()==1
    assert (t.loc[t.price.notna(),'price']>=t.loc[t.price.notna(),'cost']-1e-9).all()
   assert (v.sum(axis=(1,2))==4*int(np.ceil(1000/c.interval))).all()
   audits.append(dict(case=c.name,seed=seed,decisions_per_station=int(v[0].sum()),allowed_coverage=x['allowed_coverage'],locked_action_check='PASS'))
 print(c.name,flush=True)
pd.DataFrame(xs).to_csv(O/'seed_metrics.csv',index=False);pd.DataFrame(ss).to_csv(O/'sellers.csv',index=False);pd.concat(hh).to_csv(O/'hourly_energy_profiles.csv',index=False);pd.DataFrame(audits).to_csv(O/'lock_audit.csv',index=False)
