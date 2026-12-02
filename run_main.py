from pathlib import Path
from dataclasses import asdict
import json
import numpy as np
import pandas as pd
from engine import run,TRACE,FLOW
from paper_cases import selected_cases
P=Path(__file__).resolve().parent;R=P/'results';R.mkdir(exist_ok=True)
SEEDS=list(range(442,472))
TRACE_CASES={'proposed','minimum_cost','posted_4h','posted_24h'}
def main():
    cc=selected_cases();(R/'config.json').write_text(json.dumps(dict(seeds=SEEDS,cases=[asdict(c) for c in cc],evaluation_hours=1000,learning='sample_average',price_cap=1),indent=2))
    xs=[];ss=[];by=[];traces=R/'traces';traces.mkdir(exist_ok=True)
    for c in cc:
        for seed in SEEDS:
            trace=c.name in TRACE_CASES or c.name.startswith(('step_','equal_step_','limited_'))
            x,s,b,q,v,tt,et,tf,ef=run(c,seed,trace);xs.append(x)
            for k,z in enumerate(s):ss.append(dict(case=c.name,seed=seed,feasible=k,requests=z[0],served=z[1],energy=z[2],profit=z[3],payment=z[4]))
            for i,z in enumerate(b):by.append(dict(case=c.name,seed=seed,station=i+1,wins=z[0],profit=z[1],energy=z[2],payment=z[3],cost=z[4]))
            if trace:
                save=dict(q=q,vis=v,eval_trace=et,eval_flow=ef,trace_columns=np.array(TRACE),flow_columns=np.array(FLOW))
                if c.name=='proposed':save.update(training_trace=tt,training_flow=tf)
                np.savez_compressed(traces/f'{c.name}_{seed}.npz',**save)
        print(c.name,flush=True)
    pd.DataFrame(xs).to_csv(R/'seed_metrics.csv',index=False);pd.DataFrame(ss).to_csv(R/'strata.csv',index=False);pd.DataFrame(by).to_csv(R/'sellers.csv',index=False)
if __name__=='__main__':main()
