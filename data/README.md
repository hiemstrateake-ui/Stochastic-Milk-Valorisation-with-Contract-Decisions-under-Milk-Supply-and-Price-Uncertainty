# Input data

The input data used in the thesis is confidential company data and is **not included** in this repository.
To run the code, place input files with the content described below in this folder (or point the environment
variable `DV_DATA_DIR` to another folder). The file names are set in
[dairy_valorisation/config.py](../dairy_valorisation/config.py) and can be changed there. The sheet names
must match the names below.

Everything in this folder except this README is excluded from git by [.gitignore](../.gitignore).

## Production network (deterministic model data)

The network files can contain several planning scenarios; the scenario that is used is set with the environment
variable `DV_SCENARIO` (see the main [README](../README.md#configuration)).

### `master_data.xls`

Master data of the production network. Sheets with at most one row are ignored.

| Sheet        | Content |
|--------------|---------|
| `Product`    | Products, with their product group and whether they are active. |
| `BOMElement` | Recipes (bills of material): the input and output products of every recipe with their quantities, per period. |
| `BOM`        | The operation of every recipe. |
| `Operation`  | Operations: the location, main product, machine, production rate and production cost of every recipe. |
| `Machine`    | Machines (production lines) and their location. |
| `Location`   | Locations, used to check the locations in `plan_parameters.xlsx`. |

### `plan_parameters.xlsx`

Planning parameters per month.

| Sheet                | Content |
|----------------------|---------|
| `Location`           | Locations (plants, sales locations and supply locations) and whether they are active. |
| `machine_capacity`   | Capacity of every machine per month. |
| `Demand`             | Demand and prices per product, sales location and month. The sales location sets the price tranche (fixed, spot, contract or sunk). |
| `Supply`             | Minimum and maximum milk supply and supply cost per product, supply location and month. |
| `raw_material_usage` | Average composition of the products at the sales locations (raw milk and cream per unit of product), used to convert product volumes to raw milk and cream. |
| `planning_solution`  | Solution of the existing planning, only used to compare the model with in the `__main__` block of the data loader. |

### `transport_routes.xlsx`

| Sheet    | Content |
|----------|---------|
| `routes` | Transport routes between locations per product, with their costs. |

## Historical data (uncertainty models)

| File                       | Sheets | Content |
|----------------------------|--------|---------|
| `milk_supply_history.xlsx` | `supply_NET`, `supply_BEL`, `supply_GER` (one per supply country; columns A to T and the first 160 rows are read) | The monthly milk supply forecasts made at different forecast horizons (up to 18 months ahead), together with the realised supply. Used to model the relative forecast errors of milk supply. |
| `demand_history.csv`       | (CSV file) | Monthly demand forecasts and realised sales per product. |
| `price_history.xlsx`       | the first sheet | Per product, the monthly price forecasts made at different horizons, together with the realised prices. Used to model the relative forecast errors of prices. |
