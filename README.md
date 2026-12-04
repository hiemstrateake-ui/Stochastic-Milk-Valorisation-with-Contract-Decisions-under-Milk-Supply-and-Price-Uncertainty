# Stochastic Milk Valorisation with Contract Decisions under Milk Supply and Price Uncertainty

Code accompanying the MSc thesis *Stochastic Milk Valorisation with Contract Decisions under Milk Supply and Price Uncertainty*
(MSc Analytics and Operations Research in Logistics, Erasmus University Rotterdam), by Teake Hiemstra.

The code builds a multi-stage stochastic optimisation model for the valorisation of raw milk. It decides how milk is processed into products, transported and sold, and which contracts to sign while milk supply and prices are
uncertain. The model is solved with nested Benders decomposition and evaluated against a deterministic
(expected-value) benchmark and the point-forecast instance.

 Data availability: The model was developed with confidential company data (milk supply, demand, prices and the
  production network). This data and all model outputs are **not** included in this repository. The code runs once
  you provide input files in the format described in [data/README.md](data/README.md).

---

## Method summary

1. **Uncertainty modelling** ([Uncertainty_analysis/](Uncertainty_analysis/))
   - *Milk supply*: relative forecast errors per supply country (NET, BEL, GER) across forecast horizons are modelled
     with autoregressive (AR) models; scenarios are simulated from these models (multivariate bootstrap of the
     residuals to keep the dependence between countries).
   - *Prices*: relative errors of price forecasts per product are modelled with an AR model.
   - The scenarios are validated against the historical data (correlation between countries and autocorrelation
     across forecast horizons).
2. **Scenario trees** ([Uncertainty_analysis/scenario_tree.py](Uncertainty_analysis/scenario_tree.py))
   - A fan of simulated scenarios (5,000 by default) is reduced to a multi-stage scenario tree with backward
     scenario reduction based on the Kantorovich distance.
   - An expected-value tree (single path) is built from the same tree for the deterministic benchmark.
3. **Optimisation model** ([dairy_valorisation/model/Nested_Benders/](dairy_valorisation/model/Nested_Benders/))
   - Multi-stage stochastic linear program: milk is processed into products on capacity-constrained machines, transported between locations, and sold on the spot market or through short- and long-term contracts that are signed before supply and prices are known (with a penalty for undelivered contract volume).
   - Solved either as one extensive-form model in Gurobi (`extensive_gurobi_model.py`) or with nested Benders
     decomposition (`nested_benders_algorithm.py`).
4. **Evaluation** ([in_sample_evaluation.py](dairy_valorisation/model/Nested_Benders/in_sample_evaluation.py))
   - The recourse problem (RP), the expected result of the expected-value solution (EEV) and the wait-and-see
     solution (WS) are computed, giving the value of the stochastic solution (VSS) and the expected value of perfect
     information (EVPI), both in-sample and on 2,000 out-of-sample scenarios.

See the thesis for the full model formulation and results.

---

## Repository structure

```
.
├── dairy_valorisation/
│   ├── config.py                        # locations of the input files and the scenario name
│   ├── data_loader/data_loader.py       # reads the production network data (products, recipes, machines, locations, routes)
│   ├── objects/                         # Product, Recipe, Machine, Location and scenario-tree classes
│   └── model/Nested_Benders/
│       ├── extensive_gurobi_model.py    # multi-stage model in extensive form (Gurobi)
│       ├── nested_benders_algorithm.py  # nested Benders decomposition of the same model
│       ├── multi_stage_computer.py      # analysis of solutions (objective breakdown, contracts, occupancy, ...)
│       └── in_sample_evaluation.py      # thesis experiments: RP, EEV, WS, VSS and EVPI
├── Uncertainty_analysis/
│   ├── data_loader.py                   # reads historical supply forecasts, demand and prices
│   └── scenario_tree.py                 # uncertainty models, scenario generation and scenario tree construction
├── data/                                # NOT included: place the input files here (see data/README.md)
├── requirements.txt
└── README.md
```

---

## Installation

1. Python 3.12 (the version the code was developed with).
2. A Gurobi licence.
3. Install the Python packages:

   ```bash
   pip install -r requirements.txt
   ```

---

## Configuration

Input file locations are set in [dairy_valorisation/config.py](dairy_valorisation/config.py). By default the scripts
look in the `data/` folder of the repository for these files:

| Setting            | Default file                    | Content                                       |
|--------------------|---------------------------------|-----------------------------------------------|
| `MASTER_DATA`      | `data/master_data.xls`          | products, recipes, machines, locations        |
| `PLAN_PARAMETERS`  | `data/plan_parameters.xlsx`     | capacities, demand and prices, supply         |
| `TRANSPORT_ROUTES` | `data/transport_routes.xlsx`    | transport routes and costs                    |
| `SUPPLY_HISTORY`   | `data/milk_supply_history.xlsx` | historical milk supply forecasts and actuals  |
| `DEMAND_HISTORY`   | `data/demand_history.csv`       | historical demand                             |
| `PRICE_HISTORY`    | `data/price_history.xlsx`       | historical price forecasts and actuals        |

Two optional environment variables override the defaults:

- `DV_DATA_DIR`: folder that contains the input files (default: `data/`)
- `DV_SCENARIO`: value of the `Scenario` column in the master data to use (default: `base`)

```powershell
# PowerShell
$env:DV_DATA_DIR = "C:\path\to\my\data"
$env:DV_SCENARIO = "my scenario"
```

```bash
# bash
export DV_DATA_DIR=/path/to/my/data
export DV_SCENARIO="my scenario"
```

---

## Running the code

Run every script from the repository root with `python -m`, so that the packages can be found.

### Thesis experiments

All experiments are defined in the `PRESETS` dictionary (just above the `__main__` block) of
[in_sample_evaluation.py](dairy_valorisation/model/Nested_Benders/in_sample_evaluation.py). Choose one with
`--experiment`:

```bash
python -m dairy_valorisation.model.Nested_Benders.in_sample_evaluation --experiment tree_structures
python -m dairy_valorisation.model.Nested_Benders.in_sample_evaluation --experiment contract_penalty
python -m dairy_valorisation.model.Nested_Benders.in_sample_evaluation --experiment contract_price
```

| Experiment         | Varies                                          | `ms_stages` / `keep_stages` | Seeds |                                                | `[0,1,2,3,4]`
|--------------------|-------------------------------------------------|-----------------------------|-------|
| `contract_penalty` | contract penalty ratio: 0.05, 0.10, 0.15, 0.20  | `[]` / `[100]`              | 0–3   |
| `contract_price`   | contract price scale: 0.5, 0.75, 1.0, 1.25, 1.5 | `[]` / `[100]`              | 0–3   |

`ms_stages` are the periods at which a new stage starts and `keep_stages` the number of scenarios kept per stage
after scenario reduction. To run more tree structures, add `(ms_stages, keep_stages)` pairs to the preset.

Settings shared by all experiments: 5,000 simulated scenarios, 2,000 out-of-sample scenarios, at most 2,000
nested Benders iterations, relative gap 4e-5, spot market factor 1.0, milk supply and price uncertainty included.

Each run appends its results to `evaluation_summary_<experiment>.csv`, `evaluation_oos_<experiment>_<stages>.csv`
and `contract_volumes_<experiment>.csv` in the repository root. These files contain confidential results and are
excluded from git by [.gitignore](.gitignore).

### Uncertainty analysis

```bash
python -m Uncertainty_analysis.data_loader        # load the historical data, autocorrelation plots
python -m Uncertainty_analysis.scenario_tree      # scenario tree construction and validation plots
```

### Single model runs

```bash
python -m dairy_valorisation.model.Nested_Benders.extensive_gurobi_model     # extensive form in Gurobi
python -m dairy_valorisation.model.Nested_Benders.nested_benders_algorithm   # nested Benders decomposition
```
