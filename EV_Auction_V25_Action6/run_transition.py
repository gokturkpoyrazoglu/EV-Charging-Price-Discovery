"""Model D: shared learned initial Q/visit tables; matched full vs limited access."""
from pathlib import Path
from dataclasses import replace
import numpy as np,pandas as pd
from engine import Case,parameters,external,episode,metrics,TRACE,FLOW
P=Path(__file__).parent/'results';T=P/'transition_traces';T.mkdir(exist_ok=True)
rows=[];evals=[];sellers=[];strata=[]
for seed in range(442,472):
 for floor,mode in [(2,'mask'),(0,'none')]:
  c=Case('transition',floor=mode);p=parameters(c)
  def call(q,v,phase,ep,train,offset,total,access,eps=(1.,.05)):
   return episode(*p,q,v,*external(c,seed,phase,ep,1000),seed*{1:1009,3:3037,4:4001,5:5003}[phase]+ep,train,offset,total,1,access,False,floor,False,True,*eps)
  def record(pre,branch,stage,ep,st,t):
   z=dict(seed=seed,floor=mode,pretraining=pre,branch=branch,stage=stage,episode=ep,price=st[4]/st[3],cost=st[5]/st[3],margin=st[6]/st[3],service=st[2]/st[0],energy=st[3],payment=st[4],profit=st[6],below_bids=st[12],below_sales=st[13])
   for i in range(4):z[f'S{i+1}']=np.nanmean(t[t[:,2]==i+1,8])
   rows.append(z)
   if floor==2:assert st[12]==0 and st[13]==0
  for pre in (1000,4000,8000):
   q=np.zeros((4,15,21));v=np.zeros(q.shape,np.int64);pretr=[]
   for ep in range(pre//1000):
    st,ss,by,t,f=call(q,v,1,ep,True,ep*1000,pre,1);pretr.append(t);record(pre,'common','pretraining',ep+1,st,t)
   q0=q.copy();v0=v.copy();st,ss,by,t,f=call(q,v,3,0,False,0,4000,1);assert np.array_equal(q,q0) and np.array_equal(v,v0);record(pre,'common','baseline',0,st,t)
   for access,branch in [(0,'full'),(1,'limited')]:
    qq=q.copy();vv=v.copy();tt=[];ff=[]
    for ep in range(4):
     st,ss,by,t,f=call(qq,vv,4,ep,True,ep*1000,4000,access,(.10,.05));record(pre,branch,'adaptation',ep+1,st,t);tt.append(t);ff.append(f)
    q1=qq.copy();v1=vv.copy();st,ss,by,t,f=call(qq,vv,5,0,False,0,4000,access);assert np.array_equal(qq,q1) and np.array_equal(vv,v1);record(pre,branch,'eval',5,st,t)
    name=f'warm_{mode}_{pre}_{branch}';evals.append(metrics(replace(c,name=name,access=access),seed,p,vv,st))
    for i,z in enumerate(by):sellers.append(dict(case=name,seed=seed,station=i+1,wins=z[0],profit=z[1],energy=z[2],payment=z[3],cost=z[4]))
    for i,z in enumerate(ss):strata.append(dict(case=name,seed=seed,feasible=i,requests=z[0],served=z[1],energy=z[2],profit=z[3],payment=z[4]))
    # independently recover final means from the actual observations across both stages
    train=np.concatenate(pretr+tt);ok=train[:,13]>=0;ix=(train[ok,2].astype(int)-1,train[ok,12].astype(int),train[ok,13].astype(int));n=np.zeros_like(vv);r=np.zeros_like(qq);np.add.at(n,ix,1);np.add.at(r,ix,train[ok,11]);np.testing.assert_array_equal(n,vv);np.testing.assert_allclose(qq,np.divide(r,n,out=np.zeros_like(r),where=n>0),atol=1e-10)
    for row in t[t[:,13]>=0]:
     i,j,a=int(row[2])-1,int(row[12]),int(row[13]);seen=vv[i,j]>0
     if seen.any():assert seen[a] and abs(qq[i,j,a]-qq[i,j,seen].max())<1e-10
    if mode=='mask' and pre==4000:np.savez_compressed(T/f'{name}_{seed}.npz',initial_q=q0,initial_vis=v0,q=qq,vis=vv,pretraining_trace=np.concatenate(pretr),training_trace=np.concatenate(tt),training_flow=np.concatenate(ff),eval_trace=t,eval_flow=f,trace_columns=np.array(TRACE),flow_columns=np.array(FLOW))
 print(seed,flush=True)
d=pd.DataFrame(rows);d.to_csv(P/'transition_metrics.csv',index=False);e=pd.DataFrame(evals);e.to_csv(P/'transition_seed_metrics.csv',index=False);pd.DataFrame(sellers).to_csv(P/'transition_sellers.csv',index=False);pd.DataFrame(strata).to_csv(P/'transition_strata.csv',index=False)
d.groupby(['floor','pretraining','branch','stage','episode']).mean(numeric_only=True).drop(columns='seed').reset_index().to_csv(P/'transition_summary.csv',index=False)
rng=np.random.default_rng(686);idx=rng.integers(0,30,(10000,30));out=[]
for (floor,pre),g in d.groupby(['floor','pretraining']):
 x=g[(g.branch=='full')&(g.stage=='eval')].set_index('seed').sort_index();y=g[(g.branch=='limited')&(g.stage=='eval')].set_index('seed').sort_index();assert x.index.equals(y.index)
 for metric in ('price','margin','service','energy'):
  v=(y[metric]-x[metric]).to_numpy();lo,hi=np.quantile(v[idx].mean(axis=1),[.025,.975]);out.append(dict(floor=floor,pretraining=pre,metric=metric,limited_minus_full=v.mean(),lo=lo,hi=hi))
 for branch in ('full','limited'):
  a=g[(g.branch==branch)&(g.stage=='adaptation')].pivot(index='seed',columns='episode',values=['price','S1','S2','S3','S4']);
  for m in ('price','S1','S2','S3','S4'):
   v=(a[m][4]-a[m][1]).to_numpy();lo,hi=np.quantile(v[idx].mean(axis=1),[.025,.975]);out.append(dict(floor=floor,pretraining=pre,metric=f'{branch}_{m}_last_minus_first',limited_minus_full=v.mean(),lo=lo,hi=hi,decrease_count=int((v<0).sum())))
pd.DataFrame(out).to_csv(P/'transition_contrasts.csv',index=False)
print('PASS: 360 transition evaluations, 180 baseline evaluations, all 360 final Q/visit tables reconstructed and greedy actions checked.')
