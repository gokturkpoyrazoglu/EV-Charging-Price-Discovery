# EV Charging Price Discovery — Simulation Code and Results

Reproducibility package accompanying **Price Discovery through Transaction-Level Competition in Energy-Constrained EV Charging Markets**, by Gokturk Poyrazoglu and Halil Hilmi Namli (IEEE Access resubmission).

This release corresponds to the final manuscript source archive containing `access.tex` and Figure 14 (`Price_Discovery_through_Transaction_Level_Competition_in_Energy_Constrained_EV_Charging_Markets__1_.zip`). The source hash is recorded in `reference/manuscript_sha256.txt`. The computational engine is byte-identical to the archived Action 6, 24-hour tariff, and fixed-demand engines. The release changes the orchestration and selects only experiments used in the final paper; it does not change the simulated pricing or physical model.

## Quick start

Tested with Python 3.13.5 and the versions in `requirements.txt`. Python 3.13 is recommended for the pinned environment. From the repository root:

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v test_action6
python reproduce.py
```

The last command trains and evaluates the policies for all manuscript experiments, summarizes the results, audits the traces, regenerates figures, and checks the numerical outputs against the archived reference values. It requires no external datasets, API keys, network access, or GPUs after installation. First execution includes Numba compilation. The full run produces compressed traces in `results/`.

To regenerate figures from the bundled outputs without rerunning the simulations:

```bash
python reproduce.py --figures-only
```

To check existing outputs against the archived references:

```bash
python reproduce.py --verify-only
```

## Final experiment configuration

- Main experiment: 27 configurations × 30 matched seeds (442–471); 4,000 training hours and a separate 1,000-hour frozen-policy evaluation unless explicitly stated otherwise. The 20,000-hour controls reported in Section VII-C are included.
- Base system: PV ratings 50, 30, 20, 40 kW; 100 kWh batteries; constant illustrative costs 0.25, 0.30, 0.35, 0.40 USD/kWh; one request per hour, 20–50 kWh. The model uses a deterministic daily PV profile and stochastic demand.
- Pricing: contextual bandit with sample-average rewards, 15 offered-quantity bins, 21 grid actions (0–1 USD/kWh, step 0.05 in the base case), cost-floor action masking except explicit controls. Each seller has an independent table, and unsuccessful offers have zero reward. Unvisited contexts use a random admissible action; ties among greedy visited actions are randomized. No exploration or value updates during evaluation.
- Main learned posted-price comparator: **24-hour** tariff commitment. Four-hour results are retained only for the interval sensitivity discussed in the text. One-hour posted decisions coincide with the proposed rule for one request/hour. A tariff block is truncated at the 1,000-hour episode boundary. Equal training duration does not imply equal pricing-decision counts.
- Transition experiment: 4,000-hour limited-comparison pretraining; identical learned tables and visit counts copied to both branches; 4,000-hour adaptation; 1,000-hour frozen evaluation. 30 baseline measurements and 60 branch evaluations. Transaction-level pricing in both branches; no tariff lock.
- Market-size experiment: 2, 4, 8 and 16 identical stations, each with 35 kW PV, 100 kWh storage, and 0.325 USD/kWh supply cost. **One EV request per hour in all cases.** 120 evaluations. The four-station homogeneous case is not the heterogeneous main case. The abandoned fixed-total-capacity and scaled-demand studies are not part of this release's experimental workflow or numerical results.

## Map from the manuscript to code and data

| Manuscript result | Source / generator | Numerical output |
|---|---|---|
| Fig. 1–2 (conceptual diagrams) | Original manuscript assets in `published_figures/` | Not simulation outputs |
| Fig. 3 (PV profile) | `engine.py` (`SOL`, `parameters`); original figure retained | `results/pv_profile.csv` |
| Figs. 4–5 (illustrative seed 462) | `run_main.py`, `plots/base/rebuild_figures.py` | `plots/base/audit/seed462_*.csv`; seed-selection and all-seed trajectory audit |
| Fig. 6 (economic comparison) | `tariff/rerun.py`, `tariff/figures.py` | `tariff/data/fig06_24h_values.csv`, `all_metric_means.csv`, `paired_contrasts.csv` |
| Fig. 7 (win shares) | same | `tariff/data/fig07_24h_values.csv`, `sellers.csv` |
| Fig. 8 (hourly energy flows) | `summarize.py`, `plots/base/rebuild_figures.py` | `plots/base/audit/fig08_values.csv` |
| Fig. 9 (battery capacity) | same | `plots/base/audit/fig09_values.csv` |
| Fig. 10 (price-step) | same | `plots/base/audit/fig10_boxplot_statistics.csv`, `results/summary.csv` |
| Fig. 11 (price information) | same | `plots/base/audit/fig11_boxplot_statistics.csv`, `results/summary.csv` |
| Table 7 (cost-floor controls) | `plots/additional/build_figures.py` | `plots/additional/tables/Table07_cost_floor.csv` and `.tex` |
| Fig. 12 (market transition) | `run_transition.py`, `plots/additional/build_figures.py` | `plots/additional/audit/fig12_values.csv`, `results/transition_*.csv` |
| Fig. 13 (energy availability) | `run_main.py`, `summarize.py`, `plots/additional/build_figures.py` | `plots/additional/audit/fig13_*.csv` |
| Fig. 14 (fixed demand, varying station count) | `fixed_demand/run_fixed_demand.py`, `fixed_demand/plot_fixed_demand.py` | `fixed_demand/seed_metrics.csv`, `metric_summary.csv`, seller and feasibility data |

`published_figures/` contains the actual figure assets from the final manuscript, unchanged. The `figures/` directory contains computationally regenerated Figs. 4–14 (PDF, PNG, SVG). File hashes of original published figures are recorded separately. Regenerated PDFs need not be byte-identical because of metadata and rendering environment; `verify.py` checks the underlying numerical data instead.

## Core findings for a quick numerical check

Mean over 30 seeds, energy-weighted price and cost within each evaluation:

| Metric | Zero-profit | Proposed | Learned posted (24h) |
|---|---:|---:|---:|
| Delivered energy (kWh) | 25,450 | 26,049 | 24,568 |
| Customer payment (USD) | 7,527 | 13,944 | 17,489 |
| Average price (USD/kWh) | 0.296 | 0.535 | 0.712 |
| Price–cost margin (USD/kWh) | 0.000 | 0.232 | 0.401 |

Fixed-demand market-size sensitivity: margins of 0.339, 0.183, 0.045 and 0.025 USD/kWh for 2, 4, 8 and 16 stations, respectively. Refer to the CSVs for unrounded values. The source code includes the original engine's additional configuration options for continuity and regression tests, but `paper_cases.py` restricts the main experiment runner to manuscript cases. The tariff audit deliberately repeats the four economic configurations to verify block locking; these are not additional independent seeds.

## Statistical conventions and scope

Mean market metrics are averages of seed-specific energy-weighted price and cost ratios. Bootstrap confidence intervals use 10,000 seed-level resamples (paired for contrasts). Station win shares in Fig. 7 are pooled counts across seeds. Boxplots in Figs. 10 and 11 use pooled successful transactions, not seed means; Fig. 13(a) reports pooled energy-weighted conditional margins. Fig. 14 uses a separate fixed-seed bootstrap (see script). Values in `reference/` are frozen copies of the source-archive results restricted to the final manuscript scenarios. The verification uses a small floating-point tolerance to accommodate CSV serialization, not a requirement for identical binary files.

All costs and price bounds are model inputs; no observed commercial tariff dataset is used. The simplified off-grid environment has finite energy, full-request fulfillment by one station, no customer price-rejection model, no travel or queuing simulation, and no proof of equilibrium or long-horizon optimality. The zero-profit reference is not a welfare-optimal solution. In the fixed-demand market-size analysis, both the number of stations and total supply capacity rise. See the paper for the interpretation and limitations.

## Citation and licensing

See `CITATION.cff` for citation metadata. No software license has been assigned in this package; the authors should choose an appropriate license before public release. No third-party journal template, fonts, author photographs, or reviewer correspondence are included. No DOI or publication acceptance is asserted here.

## Validation of this release

The complete selected simulation workflow was rerun in the pinned environment. All 15 regression/unit tests passed, all 30 main trace audits and 60 transition policy audits passed, and all listed numerical comparisons passed. See `validation/`. The downloadable repository includes all seed-level results and derived numerical tables, and the 30 proposed-case traces needed for figure-only regeneration. Other large intermediate NPZ traces are not bundled; a full run regenerates them. This keeps the repository suitable for GitHub without omitting any reported numerical result.
