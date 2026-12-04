"""
config.py

Central location of the input files used by the scripts in this repository.

The input data is confidential and is NOT part of this repository. To run the
scripts, place your own copies of the files below in the data/ folder at the
repository root (or point DV_DATA_DIR to another folder). See data/README.md
for the expected contents of each file.

Environment variables (optional):
    DV_DATA_DIR  : folder that contains the input files   (default: <repo>/data)
    DV_SCENARIO  : value of the 'Scenario' column in the master data that
                   should be used                         (default: "base")
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("DV_DATA_DIR", REPO_ROOT / "data"))

# Deterministic model data (products, recipes, machines, locations, routes)
MASTER_DATA = DATA_DIR / "master_data.xls"
PLAN_PARAMETERS = DATA_DIR / "plan_parameters.xlsx"
TRANSPORT_ROUTES = DATA_DIR / "transport_routes.xlsx"

# Historical data used to generate the uncertainty scenarios
SUPPLY_HISTORY = DATA_DIR / "milk_supply_history.xlsx"
DEMAND_HISTORY = DATA_DIR / "demand_history.csv"
PRICE_HISTORY = DATA_DIR / "price_history.xlsx"

# Scenario selected from the master data
SCENARIO = os.environ.get("DV_SCENARIO", "base")
