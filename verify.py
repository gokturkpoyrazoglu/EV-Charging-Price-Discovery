"""Compare regenerated outputs with the frozen source-archive results."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

P=Path(__file__).resolve().parent
REF=P/'reference'

def compare(expected, actual, keys=None):
    a=pd.read_csv(expected); b=pd.read_csv(actual)
    if expected.name=='hourly_energy_profiles.csv' and 'main' in expected.parts:
        b=b[b.case.isin(a.case.unique())]
    if keys:
        a=a.sort_values(keys); b=b.sort_values(keys)
    assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_dtype=False, check_exact=False, atol=1e-8, rtol=1e-10)
    print(f'PASS {actual.relative_to(P)}: {len(a):,} rows')

assert hashlib.sha256((P/'engine.py').read_bytes()).hexdigest()=='7bd9e9a7f75d7d973b3dcda74c7b9137accc31f5bde9fa5d97d98184bf460401'
print('PASS simulation engine SHA-256 matches all three source archives')
main={
 'seed_metrics.csv':['case','seed'], 'sellers.csv':['case','seed','station'],
 'strata.csv':['case','seed','feasible'], 'summary.csv':['case','metric'],
 'paired_contrasts.csv':['lhs','rhs','metric'], 'seller_summary.csv':['case','station'],
 'feasible_strata_summary.csv':['case','feasible'], 'anchor_learning_by_episode.csv':['seed','phase','station','episode'],
 'anchor_evaluation_actions.csv':['seed','station','price'],
 'hourly_energy_profiles.csv':['case','seed','station','hour_of_day'],
 'transaction_margins.csv.gz':['case','seed','hour','station']}
for file, keys in main.items(): compare(REF/'main'/file, P/'results'/file, keys)
for file,keys in {
 'transition_metrics.csv':['seed','floor','pretraining','branch','stage','episode'],
 'transition_seed_metrics.csv':['case','seed'], 'transition_summary.csv':['floor','pretraining','branch','stage','episode'],
 'transition_contrasts.csv':['floor','pretraining','metric'],
 'transition_sellers.csv':['case','seed','station'], 'transition_strata.csv':['case','seed','feasible']}.items():compare(REF/'transition'/file,P/'results'/file,keys)
for file,keys in {'seed_metrics.csv':['case','seed'],'seller_metrics.csv':['case','seed','station'],'feasibility_strata.csv':['case','seed','feasible'],'metric_summary.csv':['stations','metric']}.items():compare(REF/'fixed_demand'/file,P/'fixed_demand'/file,keys)
for file in ['seed_metrics.csv','sellers.csv','hourly_energy_profiles.csv','lock_audit.csv','paired_contrasts.csv','all_metric_means.csv','fig06_24h_values.csv','fig07_24h_values.csv','seller_summary.csv']:
    compare(REF/'tariff'/file,P/'tariff/data'/file)
for f in sorted((REF/'figure_data').glob('*.csv')):
    dest=P/'plots'/('additional' if f.name.startswith(('fig12','fig13')) else 'base')/'audit'/f.name
    compare(f,dest)
compare(REF/'figure_data/table7/Table07_cost_floor.csv',P/'plots/additional/tables/Table07_cost_floor.csv')
print('PASS all archived numerical comparisons')
