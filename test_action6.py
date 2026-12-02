import unittest
from dataclasses import replace
import numpy as np
import engine as e
import reference_action5 as ref

class Checks(unittest.TestCase):
    def test_regression(self):
        for seed in (342,343,344):
            for c,kw in [(e.Case('full'),{}),(e.Case('limited',access=1),{'limited':True}),(e.Case('posted',interval=4),{'interval':4}),(e.Case('posted24',interval=24),{'interval':24}),(e.Case('cost',at_cost=True),{'at_cost':True})]:
                x,s,b,q,v,*_=e.run(c,seed);y,ss,bb,qq,vv=ref.run(seed,alpha=0.,**kw)
                for k in ref.FIELDS: self.assertAlmostEqual(x[k],y[k],places=7,msg=(seed,c.name,k))
                np.testing.assert_array_equal(q,qq);np.testing.assert_array_equal(v,vv)
    def test_reward_mean(self):
        q=np.zeros((4,15,21));v=np.zeros(q.shape,np.int64)
        for r in (10.,-5.,4.):e.update(q,v,0,0,0,r)
        self.assertAlmostEqual(q[0,0,0],3);self.assertEqual(v[0,0,0],3)
    def test_parameters(self):
        c=e.Case('anchor');p=e.parameters(c);np.testing.assert_allclose(p[2],[.25,.30,.35,.40]);self.assertEqual(len(p[-1]),21)
        for n in (2,4,8,16):
            p=e.parameters(e.Case('fragment',stations=n,layout='fragment',costs='equal'))
            self.assertAlmostEqual(p[0].sum(),140);self.assertAlmostEqual(p[1].sum(),400)
    def test_integer_capacity_input(self):
        for cap in (50,150,200):
            c=e.Case("battery",battery=cap);p=e.parameters(c);self.assertEqual(p[1].dtype,np.float64)
            x,*_=e.run(c,442);self.assertAlmostEqual(x["start_soc"]+x["generation"]-x["energy"]-x["curtailed"],x["end_soc"],places=6)
    def test_paired_demand(self):
        c=e.Case('a');p=e.external(c,442,2,0,1000);q=e.external(replace(c,requests=5),442,2,0,1000)
        for a,b in zip(p[:3],q[:3]):np.testing.assert_array_equal(a[:,0],b[:,0])
    def test_trace_reconstruct(self):
        x,s,b,q,v,tt,et,tf,ef=e.run(e.Case('anchor'),442,True)
        rr=np.zeros_like(q);nn=np.zeros_like(v)
        for z in tt:
            if z[13]>=0:
                i,j,k=int(z[2])-1,int(z[12]),int(z[13]);nn[i,j,k]+=1;rr[i,j,k]+=z[11]
        np.testing.assert_array_equal(nn,v);np.testing.assert_allclose(q,np.divide(rr,nn,out=np.zeros_like(rr),where=nn>0),atol=1e-10)
        for z in et:
            if z[13]>=0:
                i,j,k=int(z[2])-1,int(z[12]),int(z[13]);seen=v[i,j]>0
                if seen.any():self.assertTrue(seen[k]);self.assertAlmostEqual(q[i,j,k],max(q[i,j,seen]),places=10)
        self.assertAlmostEqual(et[:,10].sum(),x['energy']);self.assertAlmostEqual(et[:,11].sum(),x['profit']);self.assertAlmostEqual(ef[:,7].sum(),x['curtailed']);np.testing.assert_allclose(ef[:,3],ef[:,4]+ef[:,6]+ef[:,7],atol=1e-10)
        np.testing.assert_allclose(ef[:,2]+ef[:,6]-ef[:,5],ef[:,8],atol=1e-10)
    def test_floor(self):
        for f in ('clip','mask'):
            x,*_=e.run(e.Case(f,floor=f),442);self.assertEqual(x['below_bids'],0);self.assertEqual(x['below_sales'],0)
    def test_mask_all_cases(self):
        for c in e.cases():
            if c.floor=='mask':
                x,*_=e.run(c,442);self.assertEqual(x['below_bids'],0,c.name);self.assertEqual(x['below_sales'],0,c.name)
    def test_masked_posted(self):
        for interval in (4,24):
            c=e.Case('posted',floor='mask',interval=interval);x,ss,by,q,v,tt,et,tf,ef=e.run(c,442,True)
            for t in (tt,et):
                valid=np.isfinite(t[:,7]);self.assertTrue(np.all(t[valid,7]>=t[valid,6]-1e-9))
                for i in range(4):
                    for start in range(0,len(t)//4,1000):
                        for h in range(start,min(start+1000,len(t)//4),interval):
                            p=t[(t[:,2]==i+1)&(t[:,0]>h)&(t[:,0]<=min(h+interval,start+1000)),8];p=p[np.isfinite(p)]
                            if len(p):self.assertTrue(np.all(p==p[0]))
            self.assertEqual(x['below_bids'],0)
    def test_mask_regression(self):
        # Same episode engine as the archived cost-floor check: compare exact outputs for cold mask.
        import pandas as pd
        from pathlib import Path
        path=Path(__file__).parent/'reference_cold_mask.csv'
        if not path.exists(): self.skipTest('reference archive data unavailable')
        d=pd.read_csv(path)
        for _,r in d.iterrows():
            c=e.Case('test',floor='mask',access=0 if r.branch=='full' else 1)
            x,*_=e.run(c,int(r.seed));self.assertAlmostEqual(x['weighted_price'],r.price,places=10);self.assertAlmostEqual(x['margin'],r.margin,places=10)
    def test_minimum_cost(self):
        x,*_=e.run(e.Case('cost',at_cost=True),442);self.assertEqual(x['profit'],0);self.assertEqual(x['min_cost_win_rate'],1)
    def test_single_hour_selection(self):
        p=e.parameters(e.Case('test'));q=np.zeros((4,15,21));v=np.zeros(q.shape,np.int64)
        for i,a in enumerate((5,8,11,20)):q[i,:,a]=1.;v[i,:,a]=1
        d=np.array([[40.]]);tie=np.array([[.2]]);inv=np.array([[.99]]);subset=np.array([[[.9,.1,.2,.8]]])
        for access,expected in [(0,10.),(1,40.),(2,16.)]:
            x,*_=e.episode(*p,q,v,d,tie,inv,subset,1,False,0,4000,1,access,False,0,False,False);self.assertAlmostEqual(x[4],expected)
    def test_posted_commitment(self):
        p=e.parameters(e.Case('test'));q=np.zeros((4,15,21));v=np.zeros(q.shape,np.int64)
        for i in range(4):q[i,:,20]=1;v[i,:,20]=1;q[i,10,5]=2;v[i,10,5]=1
        d=np.array([[40.],[40.]]);tie=np.zeros_like(d);inv=np.zeros_like(d);subset=np.zeros((2,1,4))
        x,*_=e.episode(*p,q,v,d,tie,inv,subset,1,False,0,4000,4,1,False,0,False,False);self.assertAlmostEqual(x[4],20.)
    def test_multirequest_no_double_count(self):
        p=e.parameters(e.Case('test'));q=np.zeros((4,15,21));v=np.zeros(q.shape,np.int64)
        d=np.full((1,8),40.);tie=np.zeros_like(d);inv=np.zeros_like(d);subset=np.zeros((1,8,4))
        x,s,b,t,f=e.episode(*p,q,v,d,tie,inv,subset,1,False,0,4000,1,0,True,0,False,True)
        self.assertEqual(x[2],8);self.assertAlmostEqual(x[3],320.);self.assertAlmostEqual(x[24],80.);self.assertAlmostEqual(x[26],320.)
    def test_reproducible(self):
        c=e.Case('test');a=e.run(c,442,True);b=e.run(c,442,True)
        np.testing.assert_array_equal(a[3],b[3]);np.testing.assert_array_equal(a[4],b[4]);np.testing.assert_array_equal(a[6],b[6])
if __name__=='__main__':unittest.main(verbosity=2)
