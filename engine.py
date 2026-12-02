from pathlib import Path
from dataclasses import dataclass,replace
import numpy as np
import pandas as pd
from numba import njit
SOL=np.array([0.]*8+[.4,.6,.8,1.,1.,1.,.8,.6,.4]+[0.]*7)
FIELDS='requests demand served energy payment cost profit generation curtailed no_feasible feasible_sum offers below_bids below_sales unseen_context min_cost_wins cap_sales cap_bids clipped raw_below excess_cost rounding signed_discretionary start_soc end_soc direct_solar battery_sales stored_solar'.split()
TRACE='hour request station demand feasible available cost raw price winner delivered reward state action unseen soc_start pv'.split()
FLOW='hour station soc_start pv direct_solar battery_sales stored_solar curtailed soc_end'.split()
@dataclass(frozen=True)
class Case:
    name:str
    stations:int=4
    layout:str='original'
    costs:str='original'
    battery:float=100.
    hetero_bess:bool=False
    solar:str='same'
    demand_scale:float=1.
    requests:int=1
    ev_mix:bool=False
    access:int=0
    interval:int=1
    at_cost:bool=False
    floor:str='none'
    step:float=.05
    hours:int=4000

def parameters(c):
    n=c.stations
    if c.layout=='original':
        assert n==4;pv=np.array([50.,30.,20.,40.]);b=np.full(n,c.battery,dtype=np.float64)
    else:
        scale=4/n if c.layout=='fragment' else 1.;pv=np.full(n,35.*scale);b=np.full(n,c.battery*scale)
    cost=np.full(n,.325) if c.costs=='equal' else np.array([.20,.25,.40,.45] if c.costs=='wide' else [.25,.30,.35,.40])
    assert len(cost)==n
    if c.hetero_bess:b=b*np.array([.5,.75,1.25,1.5])
    profile=np.tile(SOL,(n,1))
    if c.solar=='shifted':
        for i in range(n):profile[i]=np.roll(profile[i],[-2,0,1,2][i%4])
    return pv,b,cost,profile,np.round(np.linspace(0,1,round(1/c.step)+1),8)

def external(c,seed,phase,ep,H):
    r=np.random.SeedSequence([seed,phase,ep]).spawn(5)
    def rng(i):return np.random.default_rng(r[i])
    f=rng(0).uniform(.5,.8,(H,8))[:,:c.requests]
    size=rng(1).choice(np.array([40.,60.,80.,100.]),(H,8))[:,:c.requests] if c.ev_mix else np.full((H,c.requests),100.)
    return (1-f)*size*c.demand_scale,rng(2).random((H,8))[:,:c.requests],rng(3).random((H,8))[:,:c.requests],rng(4).random((H,8,c.stations))[:,:c.requests,:]
@njit(cache=True)
def choose(q,vis,i,s,eps,lo):
    na=q.shape[2];best=-np.inf;nt=0;tied=np.empty(na,np.int64)
    for a in range(lo,na):
        if vis[i,s,a]>0:
            v=q[i,s,a]
            if v>best+1e-12:best=v;nt=1;tied[0]=a
            elif abs(v-best)<=1e-12:tied[nt]=a;nt+=1
    if (eps>0 and np.random.random()<eps) or nt==0:a=np.random.randint(lo,na)
    else:a=tied[np.random.randint(nt)]
    return a,nt==0
@njit(cache=True)
def update(q,vis,i,s,a,r):
    vis[i,s,a]+=1;q[i,s,a]+=(1./vis[i,s,a])*(r-q[i,s,a])
@njit(cache=True)
def episode(pv,b,cost,profile,actions,q,vis,demand,ties,inv,subset,seed,train,offset,total,interval,access,at_cost,floor,cloudy,trace,eps_start=1.,eps_end=.05):
    np.random.seed(seed);H,R=demand.shape;n=len(pv);soc=b.copy();st=np.zeros(28);st[23]=soc.sum();strata=np.zeros((n+1,5));sellers=np.zeros((n,5))
    tr=np.empty((H*R*n if trace else 0,17));fl=np.empty((H*n if trace else 0,9))
    aa=np.full(n,-1,np.int64);qs=np.zeros(n,np.int64);uc=np.zeros(n,np.bool_);block=np.zeros(n);count=0
    grid=np.empty(n,np.int64)
    for i in range(n):grid[i]=np.searchsorted(actions,cost[i]-1e-10)
    for h in range(H):
        g=pv*profile[:,h%24]
        if cloudy:g=g*(.45 if (h//24)%3==1 else (.7 if (h//24)%3==2 else 1.))
        av=soc+g;sold=np.zeros(n);eps=eps_start-(eps_start-eps_end)*(offset+h)/max(1,total-1) if train else 0.;st[7]+=g.sum()
        if interval>1 and h%interval==0:
            block[:]=0.;count=0
            for i in range(n):
                qs[i]=min(14,int(av[i]//10));aa[i],uc[i]=choose(q,vis,i,qs[i],eps,grid[i] if floor==2 else 0)
        count+=1
        for r in range(R):
            d=demand[h,r];st[0]+=1;st[1]+=d
            if interval==1:
                for i in range(n):
                    aa[i]=-1;uc[i]=False
                    if av[i]<1.:continue
                    qs[i]=min(14,int(av[i]//10))
                    if not at_cost:aa[i],uc[i]=choose(q,vis,i,qs[i],eps,grid[i] if floor==2 else 0)
            feasible=np.empty(n,np.int64);nf=0;prices=np.full(n,np.inf);raw=np.full(n,np.nan)
            for i in range(n):
                if av[i]>=max(1.,d)-1e-9:feasible[nf]=i;nf+=1
                if av[i]<1.:continue
                if at_cost:prices[i]=cost[i];raw[i]=cost[i]
                else:
                    raw[i]=actions[aa[i]];prices[i]=max(raw[i],actions[grid[i]]) if floor==1 else raw[i]
                st[11]+=1;st[12]+=prices[i]<cost[i]-1e-9;st[14]+=uc[i];st[17]+=prices[i]>=1.-1e-9
                st[18]+=prices[i]>raw[i]+1e-9;st[19]+=raw[i]<cost[i]-1e-9
            st[9]+=nf==0;st[10]+=nf;strata[nf,0]+=1
            winner=-1;best=np.inf;nt=0;w=np.empty(n,np.int64)
            if nf:
                if access==1:winner=feasible[min(nf-1,int(inv[h,r]*nf))]
                else:
                    visible=nf
                    if access>1 and nf>access:
                        priority=np.empty(nf)
                        for j in range(nf):priority[j]=subset[h,r,feasible[j]]
                        threshold=np.sort(priority)[access-1];visible=access
                    else:threshold=2.
                    for j in range(nf):
                        i=feasible[j]
                        if visible<nf and subset[h,r,i]>threshold:continue
                        p=prices[i]
                        if p<best-1e-9:best=p;nt=1;w[0]=i
                        elif abs(p-best)<=1e-9:w[nt]=i;nt+=1
                    winner=w[min(nt-1,int(ties[h,r]*nt))]
            for i in range(n):
                reward=0.;delivered=0.
                if i==winner:
                    delivered=d;reward=(prices[i]-cost[i])*d
                    st[2]+=1;st[3]+=d;st[4]+=prices[i]*d;st[5]+=cost[i]*d;st[6]+=reward;st[13]+=reward<-1e-9
                    mn=cost[feasible[0]]
                    for j in range(1,nf):mn=min(mn,cost[feasible[j]])
                    st[15]+=abs(cost[i]-mn)<1e-9;st[16]+=prices[i]>=1.-1e-9;st[20]+=(cost[i]-mn)*d
                    rounding=0. if at_cost else actions[grid[i]]-cost[i];st[21]+=rounding*d;st[22]+=(prices[i]-cost[i]-rounding)*d
                    strata[nf,1]+=1;strata[nf,2]+=d;strata[nf,3]+=reward;strata[nf,4]+=prices[i]*d
                    sellers[i,0]+=1;sellers[i,1]+=reward;sellers[i,2]+=d;sellers[i,3]+=prices[i]*d;sellers[i,4]+=cost[i]*d
                if trace:
                    ix=(h*R+r)*n+i
                    tr[ix,0]=offset+h+1;tr[ix,1]=r+1;tr[ix,2]=i+1;tr[ix,3]=d;tr[ix,4]=nf;tr[ix,5]=av[i];tr[ix,6]=cost[i];tr[ix,7]=raw[i];tr[ix,8]=prices[i] if np.isfinite(prices[i]) else np.nan;tr[ix,9]=i==winner;tr[ix,10]=delivered;tr[ix,11]=reward;tr[ix,12]=qs[i] if aa[i]>=0 else -1;tr[ix,13]=aa[i];tr[ix,14]=uc[i];tr[ix,15]=soc[i];tr[ix,16]=g[i]
                if i==winner:av[i]-=d;sold[i]+=d
                if not at_cost:
                    if interval>1:block[i]+=reward
                    elif train and aa[i]>=0:update(q,vis,i,qs[i],aa[i],reward)
        for i in range(n):
            cur=max(0.,av[i]-b[i]);end=min(b[i],max(0.,av[i]));direct=min(g[i],sold[i]);bs=sold[i]-direct;stored=g[i]-direct-cur
            assert av[i]>=-1e-7 and stored>=-1e-7
            st[8]+=cur;st[25]+=direct;st[26]+=bs;st[27]+=stored
            if trace:
                ix=h*n+i;fl[ix,0]=offset+h+1;fl[ix,1]=i+1;fl[ix,2]=soc[i];fl[ix,3]=g[i];fl[ix,4]=direct;fl[ix,5]=bs;fl[ix,6]=stored;fl[ix,7]=cur;fl[ix,8]=end
            soc[i]=end
        if train and not at_cost and interval>1 and (h%interval==interval-1 or h==H-1):
            for i in range(n):update(q,vis,i,qs[i],aa[i],block[i]/count)
    st[24]=soc.sum()
    assert abs(st[23]+st[7]-st[3]-st[8]-st[24])<1e-5
    assert abs(st[4]-st[5]-st[6])<1e-5
    assert abs(st[7]-st[25]-st[27]-st[8])<1e-5
    assert abs(st[3]-st[25]-st[26])<1e-5
    assert st[2]+st[9]==H*R
    return st,strata,sellers,tr,fl
def run(c,seed,trace=False):
    p=parameters(c);q=np.zeros((c.stations,15,len(p[-1])));v=np.zeros(q.shape,np.int64);tt=[];ff=[]
    args=(*p,q,v);other=(c.interval,c.access,c.at_cost,{'none':0,'clip':1,'mask':2}[c.floor],c.solar=='cloudy',trace)
    assert c.interval==1 or (c.requests==1 and not c.at_cost)
    if not c.at_cost:
        for ep,start in enumerate(range(0,c.hours,1000)):
            H=min(1000,c.hours-start);_,_,_,t,f=episode(*args,*external(c,seed,1,ep,H),seed*1009+ep,True,start,c.hours,*other)
            if trace:tt.append(t);ff.append(f)
    before=q.copy(),v.copy();st,ss,by,et,ef=episode(*args,*external(c,seed,2,0,1000),seed*2039,False,0,c.hours,*other)
    assert np.array_equal(q,before[0]) and np.array_equal(v,before[1]);x=metrics(c,seed,p,v,st)
    return x,ss,by,q,v,np.concatenate(tt) if tt else np.empty((0,17)),et,np.concatenate(ff) if ff else np.empty((0,9)),ef

def metrics(c,seed,p,v,st):
    x=dict(zip(FIELDS,st));E=x['energy'];req=x['requests'];off=x['offers'];served=x['served']
    def div(a,b):return a/b if b else np.nan
    x.update(case=c.name,seed=seed,weighted_price=div(x['payment'],E),weighted_cost=div(x['cost'],E),margin=div(x['profit'],E),relative_margin=div(x['profit'],x['cost']),service_rate=served/req,fulfillment=div(E,x['demand']),mean_feasible=x['feasible_sum']/req,coverage=np.mean(v>0) if not c.at_cost else np.nan,allowed_coverage=div(np.count_nonzero(v>0),sum(15*np.count_nonzero(p[-1]>=co-1e-10) for co in p[2])) if c.floor=='mask' and not c.at_cost else (np.mean(v>0) if not c.at_cost else np.nan),unseen_context_rate=div(x['unseen_context'],off),below_bid_rate=div(x['below_bids'],off),below_sale_rate=div(x['below_sales'],served),cap_sale_rate=div(x['cap_sales'],served),min_cost_win_rate=div(x['min_cost_wins'],served),excess_cost_per_kwh=div(x['excess_cost'],E),rounding_margin=div(x['rounding'],E),discretionary_margin=div(x['signed_discretionary'],E),clip_rate=div(x['clipped'],off),pv_total=p[0].sum(),bess_total=p[1].sum(),demand_per_generation=div(x['demand'],x['generation']))
    return x

def cases():
    a=Case('proposed',floor='mask');out=[a,replace(a,name='minimum_cost',at_cost=True),replace(a,name='posted_4h',interval=4),replace(a,name='posted_24h',interval=24),replace(a,name='limited_1',access=1),replace(a,name='limited_2',access=2),replace(a,name='limited_3',access=3)]
    for floor in ('clip','none'):
        out.extend([replace(a,name='floor_'+floor,floor=floor),replace(a,name='floor_'+floor+'_limited',floor=floor,access=1)])
    for b in (50,150,200):out.append(replace(a,name=f'bess_{b}',battery=b))
    for step in (.025,.10):out.append(replace(a,name=f'step_{step:g}',step=step))
    for step in (.025,.05,.10):out.append(replace(a,name=f'equal_step_{step:g}',costs='equal',step=step))
    out.append(replace(a,name='cost_wide',costs='wide'))
    for d in (.65,1.35,1.65):
        for access in (0,1):out.append(replace(a,name=f'demand_{d:g}_'+('limited' if access else 'full'),demand_scale=d,access=access))
    for n in (2,4,8,16):
        out.extend([Case(f'fragment_{n}',stations=n,layout='fragment',costs='equal',floor='mask'),Case(f'expand_{n}',stations=n,layout='expand',costs='equal',requests=n//2,floor='mask')])
    out.extend([replace(a,name='bess_heterogeneous',hetero_bess=True),replace(a,name='solar_shifted',solar='shifted'),replace(a,name='solar_cloudy',solar='cloudy')])
    for r in (2,3,5):out.append(replace(a,name=f'multi_{r}',requests=r))
    out.extend([replace(a,name='mixed_ev',ev_mix=True),replace(a,name='mixed_multi_3',ev_mix=True,requests=3),replace(a,name='long_proposed',hours=20000),replace(a,name='long_limited',hours=20000,access=1)])
    return out
