"""One entry point for the final paper's simulations, figures and verification."""
from pathlib import Path
import argparse, os, subprocess, sys, shutil
import numpy as np
import pandas as pd
from engine import Case, parameters

ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--figures-only',action='store_true',help='Use bundled numerical outputs without retraining')
p.add_argument('--verify-only',action='store_true',help='Compare existing numerical outputs against archived results')
a=p.parse_args()
env=os.environ.copy(); env['PYTHONPATH']=str(ROOT)+os.pathsep+env.get('PYTHONPATH','')
def run(file,*args):
    print(f'\n>>> {file}',flush=True)
    subprocess.run([sys.executable,str(ROOT/file),*args],cwd=ROOT,env=env,check=True)
if a.verify_only:
    run('verify.py');sys.exit(0)
if not a.figures_only:
    run('run_main.py')
    run('summarize.py')
    run('audit_traces.py')
    run('run_transition.py')
    run('tariff/rerun.py')
    run('fixed_demand/run_fixed_demand.py')
run('plots/base/rebuild_figures.py')
run('plots/additional/build_figures.py')
run('tariff/figures.py')
run('fixed_demand/plot_fixed_demand.py')
fig=ROOT/'figures';fig.mkdir(exist_ok=True)
for n in range(4,15):
    if n in (6,7): src=ROOT/'tariff/figures'/f'Fig{n:02d}_24h.pdf'
    elif n==14:src=ROOT/'fixed_demand/fig14_fixed_demand.pdf'
    else:src=ROOT/'plots'/('base' if n<=11 else 'additional')/'figures'/f'Fig{n:02d}.pdf'
    for ext in ('pdf','png','svg'):
        shutil.copy2(src.with_suffix('.'+ext),fig/f'fig{n:02d}.{ext}')
# Fig. 3 is a retained original figure. The model's exact PV inputs are exported separately.
pv,b,cost,profile,actions=parameters(Case('proposed',floor='mask'))
pd.DataFrame(dict(hour=np.arange(24),**{f'S{i+1}_kWh':pv[i]*profile[i] for i in range(4)})).to_csv(ROOT/'results/pv_profile.csv',index=False)
run('verify.py')
print('\nAll simulation figures and Table 7 are available.')
