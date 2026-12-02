"""Action 5C/5D only. USD, fixed unit costs, no buyer price rejection."""
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
P=Path(__file__).resolve().parent
PV=np.array([50.,30.,20.,40.]); B=np.full(4,100.); C=np.array([.25,.30,.35,.40])
SOL=np.array([0.]*8+[.4,.6,.8,1.,1.,1.,.8,.6,.4]+[0.]*7)
A=np.round(np.arange(21)*.05,8); SEEDS=range(342,372)
FIELDS='requests demand served energy payment cost profit generation curtailed no_feasible feasible_sum offers below_bids below_sales unseen_context min_cost_wins cap_sales cap_bids'.split()
def external(seed,phase,ep,H):
    r=np.random.SeedSequence([seed,phase,ep]).spawn(5)
    return ((1-np.random.default_rng(r[0]).uniform(.5,.8,(H,8))[:,0])*100,np.random.default_rng(r[2]).random((H,8))[:,0],np.random.default_rng(r[3]).random((H,8))[:,0])
@njit(cache=True)
def choose(q,vis,i,s,eps):
    best=-np.inf; nt=0; tied=np.empty(21,np.int64)
    for a in range(21):
        if vis[i,s,a]>0:
            v=q[i,s,a]
            if v>best+1e-12: best=v;nt=1;tied[0]=a
            elif abs(v-best)<=1e-12: tied[nt]=a;nt+=1
    if (eps>0 and np.random.random()<eps) or nt==0: a=np.random.randint(21)
    else: a=tied[np.random.randint(nt)]
    return a,nt==0
@njit(cache=True)
def update(q,vis,i,s,a,r,alpha):
    vis[i,s,a]+=1
    step=1./vis[i,s,a] if alpha==0. else alpha
    q[i,s,a]+=step*(r-q[i,s,a])
@njit(cache=True)
def episode(q,vis,demand,ties,inv,seed,train,offset,alpha,interval,limited,at_cost):
    np.random.seed(seed); H=len(demand); soc=B.copy(); st=np.zeros(18); strata=np.zeros((5,5)); sellers=np.zeros((4,3))
    aa=np.full(4,-1,np.int64); qs=np.zeros(4,np.int64); uc=np.zeros(4,np.bool_); block=np.zeros(4); count=0
    for h in range(H):
        g=PV*SOL[h%24]; av=soc+g; d=demand[h]; eps=1.-.95*(offset+h)/3999. if train else 0.
        st[0]+=1;st[1]+=d;st[7]+=g.sum()
        # Choose using own inventory only, before demand enters clearing.
        if h%interval==0:
            block[:]=0.;count=0
            for i in range(4):
                aa[i]=-1;uc[i]=False
                if interval==1 and av[i]<1.:continue
                qs[i]=min(14,int(av[i]//10))
                if not at_cost: aa[i],uc[i]=choose(q,vis,i,qs[i],eps)
        count+=1
        feasible=np.empty(4,np.int64);nf=0;prices=np.full(4,np.inf)
        for i in range(4):
            if av[i]>=max(1.,d)-1e-9:feasible[nf]=i;nf+=1
            if av[i]<1.:continue
            if at_cost:prices[i]=C[i]
            else:prices[i]=A[aa[i]]
            st[11]+=1;st[12]+=prices[i]<C[i]-1e-9;st[14]+=uc[i];st[17]+=prices[i]>=1.-1e-9
        st[9]+=nf==0;st[10]+=nf;strata[nf,0]+=1
        winner=-1; best=np.inf;nt=0; w=np.empty(4,np.int64)
        if nf:
            if limited:winner=feasible[min(nf-1,int(inv[h]*nf))]
            else:
                for j in range(nf):
                    i=feasible[j];p=prices[i]
                    if p<best-1e-9:best=p;nt=1;w[0]=i
                    elif abs(p-best)<=1e-9:w[nt]=i;nt+=1
                winner=w[min(nt-1,int(ties[h]*nt))]
        for i in range(4):
            r=0.
            if i==winner:
                r=(prices[i]-C[i])*d;av[i]-=d
                st[2]+=1;st[3]+=d;st[4]+=prices[i]*d;st[5]+=C[i]*d;st[6]+=r;st[13]+=r<-1e-9
                mn=C[feasible[0]]
                for j in range(1,nf):mn=min(mn,C[feasible[j]])
                st[15]+=abs(C[i]-mn)<1e-9;st[16]+=prices[i]>=1.-1e-9
                strata[nf,1]+=1;strata[nf,2]+=d;strata[nf,3]+=r;strata[nf,4]+=prices[i]*d
                sellers[i,0]+=1;sellers[i,1]+=r;sellers[i,2]+=d
            if not at_cost:block[i]+=r
            st[8]+=max(0.,av[i]-B[i]);soc[i]=min(B[i],max(0.,av[i]));assert av[i]>=-1e-7
        if train and not at_cost and (h%interval==interval-1 or h==H-1):
            for i in range(4):
                if aa[i]>=0:update(q,vis,i,qs[i],aa[i],block[i]/count,alpha)
    assert abs(B.sum()+st[7]-st[3]-st[8]-soc.sum())<1e-5
    assert abs(st[4]-st[5]-st[6])<1e-6
    assert st[2]+st[9]==H
    return st,strata,sellers

def run(seed,alpha=.1,interval=1,limited=False,at_cost=False):
    q=np.zeros((4,15,21));v=np.zeros(q.shape,np.int64)
    if not at_cost:
        for ep in range(4):episode(q,v,*external(seed,1,ep,1000),seed*1009+ep,True,ep*1000,alpha,interval,limited,False)
    before=q.copy(),v.copy()
    st,ss,by=episode(q,v,*external(seed,2,0,1000),seed*2039,False,0,alpha,interval,limited,at_cost)
    assert np.array_equal(q,before[0]) and np.array_equal(v,before[1])
    x=dict(zip(FIELDS,st));e=x['energy'];off=x['offers'];served=x['served']
    x.update(seed=seed,method='sample_average' if alpha==0 else 'constant_alpha',alpha=alpha if alpha else np.nan,interval=interval,limited=limited,at_cost=at_cost,weighted_price=x['payment']/e,weighted_cost=x['cost']/e,margin=x['profit']/e,relative_margin=x['profit']/x['cost'],service_rate=served/1000,fulfillment=e/x['demand'],mean_feasible=x['feasible_sum']/1000,coverage=np.mean(v>0) if not at_cost else np.nan,unseen_context_rate=x['unseen_context']/off,below_sale_rate=x['below_sales']/served,cap_sale_rate=x['cap_sales']/served,cap_bid_rate=x['cap_bids']/off,min_cost_win_rate=x['min_cost_wins']/served)
    return x,ss,by,q,v

def main():
    cases=[]
    for name,alpha in [('average',0.),('alpha_005',.05),('alpha_010',.1),('alpha_020',.2)]:
        for limited in (False,True):cases.append((name+('_limited' if limited else '_full'),dict(alpha=alpha,limited=limited)))
    for interval in (4,24):
        for limited in (False,True):cases.append((f'posted_{interval}h_'+('limited' if limited else 'full'),dict(alpha=0.,interval=interval,limited=limited)))
    cases.append(('minimum_cost',dict(at_cost=True)))
    out=[];ss=[];sellers=[]
    for name,kw in cases:
        for seed in SEEDS:
            x,s,b,q,n=run(seed,**kw);out.append(dict(case=name,**x))
            for k,z in enumerate(s):ss.append(dict(case=name,seed=seed,feasible=k,requests=z[0],served=z[1],energy=z[2],profit=z[3],payment=z[4]))
            for i,z in enumerate(b):sellers.append(dict(case=name,seed=seed,station=i+1,wins=z[0],profit=z[1],energy=z[2]))
        print(name,flush=True)
    df=pd.DataFrame(out);df.to_csv(P/'seed_metrics.csv',index=False);pd.DataFrame(ss).to_csv(P/'strata.csv',index=False);pd.DataFrame(sellers).to_csv(P/'sellers.csv',index=False)
    cols=['weighted_price','weighted_cost','margin','relative_margin','energy','payment','profit','service_rate','fulfillment','mean_feasible','coverage','unseen_context_rate','below_sale_rate','cap_sale_rate','min_cost_win_rate']
    rng=np.random.default_rng(861);idx=rng.integers(0,len(SEEDS),(10000,len(SEEDS)));summ=[]
    for name,g in df.groupby('case',sort=False):
        g=g.sort_values('seed');v=g[cols].to_numpy();boot=v[idx].mean(axis=1)
        for j,c in enumerate(cols):summ.append(dict(case=name,metric=c,mean=v[:,j].mean(),lo=np.quantile(boot[:,j],.025),hi=np.quantile(boot[:,j],.975)))
    pd.DataFrame(summ).to_csv(P/'summary.csv',index=False)
    contrasts=[];pairs=[(n+'_limited',n+'_full') for n in ('average','alpha_005','alpha_010','alpha_020','posted_4h','posted_24h')]+[(n+'_full','average_full') for n in ('alpha_005','alpha_010','alpha_020','posted_4h','posted_24h')]+[('average_full','minimum_cost')]
    for lhs,rhs in pairs:
        a=df[df.case==lhs].set_index('seed');b=df[df.case==rhs].set_index('seed');assert np.array_equal(a.index,b.index)
        for m in ('margin','weighted_price','service_rate','energy','payment'):
            v=(a[m]-b[m]).to_numpy();lo,hi=np.quantile(v[idx].mean(axis=1),[.025,.975]);contrasts.append(dict(lhs=lhs,rhs=rhs,metric=m,mean=v.mean(),lo=lo,hi=hi))
    pd.DataFrame(contrasts).to_csv(P/'paired_contrasts.csv',index=False)
    print(df.groupby('case',sort=False)[cols].mean().to_string())
if __name__=='__main__':main()
