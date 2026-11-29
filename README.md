# Decentralized Cost-Reflective Price Discovery for Emerging EV Charging Markets

Simulation code, numerical results, and figure-generation scripts accompanying the manuscript by G. Poyrazoglu and H. H. Namli. The numerical experiments use the Version 2.5 simulation configuration.

## Requirements

Python 3.13 is the tested environment. Install the dependencies from the repository root:

```sh
python -m venv .venv
```

Activate the virtual environment (`source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\activate` on Windows), then run:

```sh
python -m pip install -r requirements.txt
```

## Repository contents

| Directory | Contents |
|---|---|
| `EV_Auction_V25_Action6/` | Simulation engine, experiment scripts, validation tests, configurations and numerical results |
| `EV_Auction_V25_Action7/` | Figure generation, numerical plotting data and Figures 4–11 |
| `EV_Auction_V25_Action8/` | Figure and table generation, numerical plotting data, Figures 12–13 and Tables 7–8 |

The directory and script names are retained to preserve the relative paths used by the simulation and plotting scripts.

## Reproduce the figures and tables from the supplied data

The archive includes the results used in the manuscript. From the repository root, run:

```sh
python EV_Auction_V25_Action7/rebuild_figures.py
python EV_Auction_V25_Action8/build_action8.py
```

These commands read the supplied simulation results; they do not retrain the agents. Figure files (PNG, PDF and SVG), plotting CSVs, and table files are written within the corresponding directories. The scripts also accept `--results PATH` to specify an alternative results directory. Figures 1–2 are conceptual diagrams; the solar profile used in Figure 3 is defined by `SOL` and the installed PV capacities in `engine.py`.

## Reproduce the simulation results

Use a separate copy of the repository if the archived results are to be preserved unchanged. From the repository root:

```sh
cd EV_Auction_V25_Action6
python -m unittest -v test_action6
python run_action6.py
python summarize.py
python audit_traces.py
python run_transition.py
cd ..
python EV_Auction_V25_Action7/rebuild_figures.py
python EV_Auction_V25_Action8/build_action8.py
```

`run_action6.py` executes the main experiments, `summarize.py` computes aggregate statistics and trace-derived plotting data, and `run_transition.py` executes the market-transition experiments. The scripts write to their respective results directories. The tests use the included regression reference implementation and fixture; these are validation dependencies, not alternative manuscript models.

## Simulation configuration

The main experiment uses four off-grid charging stations with PV ratings of 50, 30, 20 and 40 kW, respectively, and 100 kWh of battery capacity per station. Fixed unit energy supply costs are 0.25, 0.30, 0.35 and 0.40 USD/kWh. These costs are scenario assumptions. The price grid spans 0–1 USD/kWh in increments of 0.05 USD/kWh. Action masking excludes prices below each station's cost, except in the designated price-constraint controls. The context comprises 15 available-energy states, each of width 10 kWh, with an open-ended final bin beginning at 140 kWh. Agents learn sample-average rewards using epsilon-greedy action selection. The reward is the realized profit on a successful transaction and zero for an unsuccessful offer. The greedy choice uses previously visited admissible actions, with random tie-breaking and an admissible random fallback for unseen contexts.

The base case has one request per hour; a 100 kWh EV battery arrives with initial SoC drawn uniformly between 0.5 and 0.8. Each request is served in full by a single feasible station or remains unserved. Training uses 4,000 hourly rounds (four 1,000-round episodes), followed by 1,000 frozen-policy evaluation rounds. Battery inventories and the daily PV clock are reset at each episode boundary. The Q-tables and visit counts are carried across training episodes. Training epsilon decreases from 1.0 to 0.05. The evaluation policy uses zero epsilon and retains the unseen-context fallback.

The main experiments cover 44 configurations with 30 matched seeds (442–471), yielding 1,320 evaluations. The market-transition experiments cover 12 configurations with the same 30 seeds, yielding 360 final evaluations and 180 initial-policy evaluations. The transition protocol pretrains under single-offer comparison for 1,000, 4,000 or 8,000 hours, transfers the learned Q-tables and visit counts into full- and limited-comparison branches, adapts for 4,000 hours (epsilon 0.10 to 0.05), and evaluates for 1,000 hours with frozen tables. The main transition figure uses 4,000 hours of pretraining and action masking. Physical episode resets remain in place throughout. See `EV_Auction_V25_Action6/results/final_configuration.json` and the experiment scripts for the full parameter set.

The zero-profit benchmark sets price equal to station cost. The learned posted-price benchmark holds the selected tariff for four hours, with a 24-hour sensitivity case. The one-hour posted rule is equivalent to transaction-level pricing under one request per hour. Limited price comparison samples up to K physically feasible stations without using prices. All stations can submit offers; the buyer compares only the selected feasible offers. Prices are conditional on successful sales. The model does not include price rejection, queues or charging-power limits. Prices under limited comparison depend on the upper action bound.

## Results and figure data

The main numerical files listed below are located under `EV_Auction_V25_Action6/results/`.

| Result file | Description |
|---|---|
| `seed_metrics.csv` | Per-seed performance for all 44 main configurations |
| `summary.csv` | Seed means and 95% bootstrap intervals |
| `paired_contrasts.csv` | Paired differences and confidence intervals |
| `sellers.csv`, `seller_summary.csv` | Station-level outcomes |
| `strata.csv`, `feasible_strata_summary.csv` | Outcomes by number of physically feasible sellers |
| `anchor_learning_by_episode.csv`, `anchor_evaluation_actions.csv` | Learning trajectories and action frequencies |
| `hourly_energy_profiles.csv` | Hourly energy-flow summaries |
| `transaction_margins.csv.gz` | Pooled successful-transaction prices, costs and margins |
| `transition_metrics.csv`, `transition_seed_metrics.csv` | Transition episode and final-evaluation metrics |
| `transition_summary.csv`, `transition_contrasts.csv` | Transition averages and paired comparisons |
| `transition_sellers.csv`, `transition_strata.csv` | Transition station and feasibility outcomes |
| `traces/`, `transition_traces/` | 330 main and 60 primary-transition compressed NumPy trace files |

The NPZ archives contain Q-tables, visit counts and trace arrays with explicit column labels. Training traces are included for the proposed main case and the primary transition branches; evaluation traces are included for the designated plotted cases. Other configurations retain per-seed numerical results and can be rerun from the experiment scripts. Seed-level intervals use 10,000 bootstrap resamples. Paired comparisons resample matched seeds; conditional feasible-count margins use seed-cluster resampling.

### Mapping to manuscript figures and tables

| Figure/table | Numerical source and plotted statistic |
|---|---|
| Figures 4–5 | Proposed-case seed 462; 50-round trailing mean of submitted prices; `audit/seed462_hourly_offers.csv`, `audit/seed462_rolling50.csv` in the first figure directory |
| Figure 6 | `audit/fig06_values.csv`: mean delivered energy, payment and per-seed energy-weighted price for the three benchmark cases |
| Figure 7 | `audit/fig07_values.csv`: pooled winning counts and shares for proposed and four-hour posted prices |
| Figure 8 | `audit/fig08_values.csv`: hourly profiles averaged across seeds |
| Figure 9 | `audit/fig09_values.csv`: curtailment, delivered energy and unserved-request rate by BESS capacity |
| Figure 10 | `audit/fig10_boxplot_statistics.csv` and `transaction_margins.csv.gz`: transaction-level price–cost margin at each price step |
| Figure 11 | `audit/fig11_boxplot_statistics.csv` and `transaction_margins.csv.gz`: successful clearing prices by maximum comparable offers |
| Figure 12 | `audit/fig12_values.csv` in the second figure directory: station offers and clearing prices during market transition |
| Figure 13 | `audit/fig13_feasible_values.csv`, `audit/fig13_scarcity_values.csv`: feasible-count margins, energy scarcity and charging availability |
| Table 7 | `tables/Table07_cost_floor.csv` and `.tex`: price-constraint comparisons and paired confidence intervals |
| Table 8 | `tables/Table08_robustness.csv` and `.tex`: alternative physical configurations and demand profiles |

The illustrative trajectory in Figures 4–5 uses an outcome-informed seed selection. Eight of the 30 runs show a decrease in all four stations' first-to-last training-block mean offers. Among these eight, seed 462 minimizes standardized Euclidean distance to the 30-seed means of evaluation weighted price, delivered energy and service rate. It ranks third by that distance over all 30 runs. The selection table (`audit/seed_selection.csv`) and all-seed mean trajectories (`audit/all_seed_mean_rolling50.csv`) are supplied in the first figure directory. The overall mean offer for S4 increases between the first and last training blocks. Missing bids are excluded from the rolling means, not replaced with zero. This example is not evidence of convergence or a random representative run.

The pooled boxplots in Figures 10–11 describe successful transactions rather than independent statistical replicates. The zero-profit benchmark is a cost-anchored reference, not an optimal welfare allocation. The conditional margins in Figure 13(a) describe observed outcomes, not a causal estimate of the number of sellers. Under fixed aggregate capacity, increasing station count changes per-station capacity; the scaled-market experiments use a separate supply/demand configuration. Service and energy fulfillment should be considered alongside conditional prices.

## Citation

Please cite the accompanying article, *Decentralized Cost-Reflective Price Discovery for Emerging EV Charging Markets*, by G. Poyrazoglu and H. H. Namli when using this replication package. The repository accompanies the article; refer to the article for research scope and disclosures.
