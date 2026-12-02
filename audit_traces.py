"""Check all saved anchor traces, independently reconstructing learned tables."""
from pathlib import Path
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent/'results'
metrics=pd.read_csv(P/'seed_metrics.csv').set_index(['case','seed'])
for seed in range(442,472):
    z=np.load(P/'traces'/f'proposed_{seed}.npz');q=z['q'];v=z['vis'];t=z['training_trace'];e=z['eval_trace'];f=z['eval_flow']
    ok=t[:,13]>=0;ix=(t[ok,2].astype(int)-1,t[ok,12].astype(int),t[ok,13].astype(int));n=np.zeros_like(v);r=np.zeros_like(q)
    np.add.at(n,ix,1);np.add.at(r,ix,t[ok,11]);np.testing.assert_array_equal(v,n);np.testing.assert_allclose(q,np.divide(r,n,out=np.zeros_like(r),where=n>0),atol=1e-10)
    for row in e[e[:,13]>=0]:
        i,j,a=int(row[2])-1,int(row[12]),int(row[13]);seen=(v[i,j]>0)&(np.arange(v.shape[-1])*.05>=row[6]-1e-9);assert row[8]>=row[6]-1e-9
        if seen.any():assert seen[a] and abs(q[i,j,a]-q[i,j,seen].max())<1e-10
    m=metrics.loc['proposed',seed];assert np.isclose(m.energy,e[:,10].sum());assert np.isclose(m.profit,e[:,11].sum());assert np.isclose(m.payment,np.nansum(e[:,8]*e[:,10]));assert np.isclose(m.curtailed,f[:,7].sum());np.testing.assert_allclose(f[:,3],f[:,4]+f[:,6]+f[:,7],atol=1e-10);np.testing.assert_allclose(f[:,2]+f[:,6]-f[:,5],f[:,8],atol=1e-10)
print('PASS: all 30 anchor Q tables (4 per seed) reconstructed from rewards/visits; all recorded evaluation actions and financial/physical traces checked.')
