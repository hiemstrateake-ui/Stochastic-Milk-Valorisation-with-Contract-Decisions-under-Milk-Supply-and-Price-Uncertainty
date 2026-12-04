"""
Data loader for the deterministic model data: the production network, machine capacities,
demand, prices, supply and transport routes. The input files are set in config.py; the sheets
that are read (see data/README.md):
- MASTER_DATA: Product, BOMElement, BOM, Operation, Machine and Location (products, recipes as
  bills of material, operations, machines and locations)
- PLAN_PARAMETERS: Location, machine_capacity, Demand, Supply, raw_material_usage and
  planning_solution (locations, machine capacities, demand and prices, supply, average milk
  composition, and the solution of the existing planning)
- TRANSPORT_ROUTES: routes (transport routes and costs)

Notes on the input data:
- Products are loaded from the Product sheet; raw milk products are recognised by "raw_milk" in
  the product ID.
- Recipes are loaded from the BOMElement sheet and linked to their operation (and so to the
  machine and location) through the BOM sheet (BOMId -> OperationId) and the Operation sheet.
  Disturbance towers have no inflow.
- The Operation sheet has fewer operations than the Machine sheet, which is not caused by the
  active/inactive settings; the operations are taken from the Operation sheet.
- Machines are loaded from the Machine sheet.
- Locations are loaded from the Location sheet of the plan parameters file and compared with the
  Location sheet of the master data.
- All products in the Supply sheet get is_supply = True, and is_buy = True when the maximum
  supply is above the minimum.
- Only the rows of the scenario set in config.SCENARIO are used.
- The Milcobel flags of products, recipes and machines come from the COMMENTS columns.
"""

from datetime import date
import gurobipy as gp
import pandas as pd
import sys
import os
import networkx as nx  # For building and calculating the graph network
import plotly.graph_objects as go
import numpy as np

# Add the parent directory to sys.path to allow imports when running as a script
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from dairy_valorisation.objects.Machine import Machine
from dairy_valorisation.objects.Product import Product
from dairy_valorisation.objects.Location import Location
from dairy_valorisation.objects.Recipe import Recipe
from dairy_valorisation import config as cfg

class Data_loader:
    """
    Reads the input files and builds the Product, Recipe, Machine and Location objects.

    path_master, path_param, path_route : input files (see config.py)
    scenario     : value of the Scenario column to use
    has_scenario : the sheets have a Scenario column to filter on

    Order of use (see the __main__ blocks of the model files): load_products, load_recipes,
    load_machines, load_locations, list_to_hashmap, load_capacity, load_demand_price,
    load_supply, transparancy_check, load_bom_values, load_routes, volume_milk_factor.
    """
    def __init__(self, path_master: str, path_param:str, path_route:str, scenario:str, has_scenario: bool = True):
        self.path_master = path_master
        self.path_param = path_param
        self.path_route = path_route
        self.scenario = scenario
        self.has_scenario = has_scenario
        self.mapping_bom_operation = {}
        self.num_periods = 18  # length of the planning horizon in months
        self.milk_factors = None
        self.milk_hubs = None
        
        self.dfs = pd.read_excel(self.path_master, sheet_name=None)
        
        dfs_param = pd.read_excel(self.path_param, sheet_name=None)
        self.dfs_param = {sheet: df for sheet, df in dfs_param.items() if sheet in ["Location", "machine_capacity", "Demand", "Supply",
                                                                                    "planning_solution", "raw_material_usage"]}

        self.dfs_route = pd.read_excel(self.path_route, sheet_name=None)

        self.path_param
        # drop the sheets with at most one row
        sheets_to_ommit = []
        for key in self.dfs.keys():

            if len(self.dfs.get(key)) <= 1:
                sheets_to_ommit.append(key)

        for sheet in sheets_to_ommit:
            del self.dfs[sheet]

    def load_products(self):
        """
        Create a Product for every row of the Product sheet. is_supply and is_buy are set later by
        load_supply.
        """
        list_of_products = []
        if self.dfs.get("Product") is None:
            print("Sheet 'Product' not found in the Excel file.")
            return
        
        else:
            for _, row in self.dfs.get("Product").iterrows():
                is_raw_milk = "raw_milk" in str(row["ProductId"]).lower()
                is_milcobel = "MILCOBEL" in str(row["COMMENTS"]).upper()
                shelf_life = None


                #Set for all products is_supply = False, update when loading supply data
                product = Product(row["ProductId"], row["Active"] == "YES", row["ProductName"], row["ProductFamily"], row["ProductGroup"], 
                                  row["UnitId"], row["GroupLevel1"], is_raw_milk, shelf_life, is_milcobel = is_milcobel, is_supply=False, is_buy=False)
                list_of_products.append(product)

        return list_of_products

    def load_recipes(self, products: list[Product], include_dynamic: bool = False):
        """
        Create a Recipe for every BOM in the BOMElement sheet. Input products have quantity 1 and
        output products quantity -1 in that sheet; the location, main product, machine, production
        rate and production cost come from the operation of the BOM. A recipe whose operation cannot
        be found is skipped. Also fills mapping_bom_operation {operation ID: BOM ID} for the
        operations whose ID differs from the BOM ID.
        """
        list_of_recipes = []
        df_bom_element = self.dfs.get("BOMElement")
        df_bom = self.dfs.get("BOM")
        df_operation = self.dfs.get("Operation")

        if df_bom_element is None:
            print("ERROR: Sheet 'BOMElement' not found.")
            return list_of_recipes

        product_lookup = {p.ID: p for p in products}

        df_bom_element["ENDEFF"] = pd.to_datetime(df_bom_element["ENDEFF"]).dt.date
        df_bom_element["STARTEFF"] = pd.to_datetime(df_bom_element["STARTEFF"]).dt.date

        # Group the recipe rows by BOMId: BOMElement (BOMId) -> BOM (BOMId -> OperationId) -> Operation (OperationId)
        grouped_recipes = df_bom_element.groupby("BOMId")

        # Obtain all the inflow and outflow product id's in for each recipe, and create Recipe
        for recipe_id, group in grouped_recipes:
            flow_in = []
            flow_out = []

            for _, r in group.iterrows():
                p_id = r["ProductId"]
                product_obj = product_lookup.get(p_id)

                if product_obj:
                    if r["Quantity"] == 1:
                        flow_in.append(product_obj.ID)
                    elif r["Quantity"] == -1:
                        flow_out.append(product_obj.ID)
                else:
                    print(f"ERROR: ProductId {p_id} not found in df.")
            
            # dynamic status from the DYNAMICBOM column (include_dynamic is not used)
            is_dynamic_series = group["DYNAMICBOM"].astype(str).str.strip().str.upper() == "YES"
            is_dynamic = is_dynamic_series.any()
            
            # Check if the recipe is a Milcobel recipe based on the COMMENTS column in the BOMElement sheet
            is_milcobel = "MILCOBEL" in str(group.iloc[0]["COMMENTS"]).upper()

            operationd_id = df_bom.loc[df_bom["BOMId"] == recipe_id, "OperationId"].values
            
            if df_operation.loc[df_operation["OperationId"] == operationd_id[0]].empty:
                print(f"WARNING: no matching OperationID between the BOM and Operation sheets for {operationd_id[0]} and is skipped")
                continue

            active_status = df_operation.loc[df_operation["OperationId"] == operationd_id[0], "Active"].values

            is_active = False
            if active_status.size > 0:
                is_active = (active_status[0] == "YES")

            if operationd_id.size > 1:
                print(f"ERROR: Multiple OperationIds found for recipe {recipe_id} in the BOM sheet. OperationIds: {operationd_id}. Only the first one will be used.")
            elif operationd_id.size == 0:
                print(f"ERROR: No OperationIds found for recipe {recipe_id} in the BOM sheet.")
            elif str(operationd_id[0]) != str(recipe_id):
                self.mapping_bom_operation[operationd_id[0]] = recipe_id

            # LocationId of the operation of this BOM (Operation sheet)
            location_id = df_operation.loc[df_operation["OperationId"] == operationd_id[0], "LocationId"].values[0]
            if location_id not in df_operation["LocationId"].values:
                print(f"ERROR: LocationId {location_id} for recipe {recipe_id} not found in the Operation sheet.")
            
            # MainProductId of the operation of this BOM (Operation sheet)
            main_product_id = df_operation.loc[df_operation["OperationId"] == operationd_id[0], "MainProductId"].values[0]
            if main_product_id not in product_lookup:
                print(f"ERROR: MainProductId {main_product_id} for recipe {recipe_id} not found in the Product sheet.")
            
            # machine (PrefMachineId) of the operation of this BOM (Operation sheet)
            machine_id = df_operation.loc[df_operation["OperationId"] == operationd_id[0], "PrefMachineId"].values[0]

            # production rate and production cost of the operation
            production_rate = df_operation.loc[df_operation["OperationId"] == operationd_id[0], "Quantity"].values[0]
            production_cost = df_operation.loc[df_operation["OperationId"] == operationd_id[0], "PRODUCTIONCOST3"].values[0]

            #Create recipe object and add to list of recipes
            recipe = Recipe(ID = recipe_id, operation_id = operationd_id[0], in_flow_IDS=flow_in, out_flow_IDS=flow_out, production_rate=production_rate, production_cost=production_cost ,is_active=is_active, is_dynamic=is_dynamic, 
                            main_product=main_product_id, location_ID=location_id, machine_ID=machine_id, is_milcobel=is_milcobel, operationId=operationd_id[0])
            list_of_recipes.append(recipe)

        # Return the list of recipes added
        return list_of_recipes

    def load_bom_values(self, map_recipes: dict, include_dynamic: bool = False):
            """
            Set the input and output factors (alphas) of every recipe from the BOMElement sheet.

            The rows that only mark a product as input or output (DYNAMICBOM in PROJECTMESSAGE) are
            skipped. A product with a value for (almost) every period (at least num_periods - 1
            rows) gets one factor per period; a product with a single row gets one static factor
            (key with None). The main product always gets factor -1. Positive values are inputs,
            negative values outputs. include_dynamic is not used.
            """
            df_bom_element = self.dfs.get("BOMElement")
            group_operations = df_bom_element.groupby("BOMId")

            df_bom_element["ENDEFF"] = pd.to_datetime(df_bom_element["ENDEFF"]).dt.date
            df_bom_element["STARTEFF"] = pd.to_datetime(df_bom_element["STARTEFF"]).dt.date

            set_invalid_bom =set()
            set_valid = set()

            for operation_id, group_operation in group_operations:
                
                #Get operation based on BomID
                operation = map_recipes.get(operation_id)

                if operation is None:
                    print(f"WARNING: BOMId '{operation_id}' komt voor in Excel maar is niet geladen in map_products. Groep wordt overgeslagen.")
                    continue
                
                contains_dynamic_bom = group_operation["PROJECTMESSAGE"].astype(str).str.upper().str.contains("DYNAMICBOM", na=False)
                
                # Exclude all rows determining inflow/outflow
                group_bom_val = group_operation[~contains_dynamic_bom].copy()
                # sort on start date, so the first row of every product is the earliest one
                group_bom_val = group_bom_val.sort_values("STARTEFF")
                # the first period starts one month before the earliest end date
                start_date = group_bom_val["ENDEFF"].min() - pd.DateOffset(months = 1)
                start_date = start_date.date()

                check_date = date(2026, 5, 1)

                grouped_product_id = group_bom_val.groupby("ProductId")
                group_sizes = grouped_product_id.size()
                valid_products = group_sizes[(group_sizes >= self.num_periods - 1) & (group_sizes.index != operation.main_product_ID)].index
                is_valid_product = group_bom_val["ProductId"].isin(valid_products)
                first_rows_idx = group_bom_val[is_valid_product].groupby("ProductId").head(1).index
                
                group_bom_val.loc[first_rows_idx, "STARTEFF"] = start_date

                alphas_in = {}
                alphas_out = {}

                for product_id, group_values in grouped_product_id:
                    if product_id == operation.main_product_ID:
                        if len(group_values) > 1:
                            print("Something goes wrong with the mainproduct bom")

                        key = (product_id, None)
                        alphas_out[key] = -1

                    elif len(group_values) >= self.num_periods - 1:
                        for row in group_values.itertuples():
                            date_bom = row.STARTEFF
                            bom = row.Quantity
                            key = (product_id, date_bom)           
                            
                            # positive is inflow, negative is outflow
                            if bom > 0:
                                alphas_in[key] = bom
                            elif bom < 0:
                                alphas_out[key] = bom
                    
                    elif len(group_values) == 1:
                        row = group_values.iloc[0]
                        bom = row.Quantity
                        key = (product_id, None)

                        # positive is inflow, negative is outflow
                        if bom > 0:
                            alphas_in[key] = bom
                        elif bom < 0:
                            alphas_out[key] = bom
                    
                operation.set_alphas(in_flow = alphas_in, out_flow = alphas_out)
                if product_id != operation.main_product_ID and (not alphas_in and not alphas_out):
                    set_invalid_bom.add(operation_id)

    def load_machines(self, list_recipes: list[Recipe]):
        """Create a Machine for every row of the Machine sheet, with the recipes that run on it."""
        if self.dfs.get("Machine") is None:
            print("ERROR: Sheet 'Machine' not found in the Excel file.")
            return
        else:             
            list_of_machines = []
            for _, row in self.dfs.get("Machine").iterrows():
                recipes_for_machine = [r.ID for r in list_recipes if r.machine_ID == row["MachineId"]]
                is_milcobel = str(row["COMMENTS"]).strip().upper() == "MILCOBEL"
                load_above_penalty = row.get("LoadAboveMaxCost", 0)

                machine = Machine(machine_ID=row["MachineId"], recipes_list=recipes_for_machine, active=row["Active"] == "YES", 
                                  location_ID=row["LocationId"], is_milcobel=is_milcobel, penalty_above=load_above_penalty)
                list_of_machines.append(machine)

            return list_of_machines

    # the locations are loaded from the plan parameters file, so that the fixed, reduced and additional
    # sales locations are included
    def load_locations(self, list_machines: list[Machine]):
        """
        Create a Location for every location of the selected scenario, with the machines at that
        location, and report the master-data locations that are not loaded.
        """
        list_of_locations = []
        list_unused_loc = []
        list_not_in_master_loc =[]

        df = self.dfs_param.get("Location")
        df_check = self.dfs.get("Location")

        if df is None:
            print("ERROR: Sheet 'Location' not found in the Excel file.")
            return
        
        if self.has_scenario:
            df = df[df["Scenario"] == self.scenario].copy()

        for _, row in df.iterrows():

            location_ID = row["LocationId"]

            machines_for_location = [machine.ID for machine in list_machines if machine.location_ID == location_ID]
            
            is_milcobel = False
            is_supply = str(row["GroupLevel1"]).strip().upper() == "SUPPLY"
            is_sale = str(row["LocationTypeId"]).strip().upper() == "SALES"

            location = Location(ID = location_ID, city_name = row["LocationName"], customer = row["CUSTOMERGROUP"], location_type = row["LocationTypeId"], 
                                machine_ids = machines_for_location, is_milcobel = is_milcobel, is_active = row["Active"] == "YES", is_supply = is_supply,
                                is_sale = is_sale)

            list_of_locations.append(location)

            if not machines_for_location:
                list_unused_loc.append(location)

        list_of_location_IDs = [loc.ID for loc in list_of_locations]            
            
        if df_check is not None:
            missing = set(df_check["LocationId"]) - set(list_of_location_IDs)
            if missing:
                list_not_in_master_loc.extend(missing)

        print(" ")
        if len(list_not_in_master_loc) > 0:
            print(f"WARNING: locations not found in master data: {list_not_in_master_loc} ")

        return list_of_locations
    
    def load_capacity(self, map_machines: dict):
        """
        Set the capacity of every machine per period (machine_capacity sheet of the selected
        scenario). The capacity of three machines is increased so that the fixed demand can be met
        (see the comments).
        """
        df = self.dfs_param.get("machine_capacity")

        if self.has_scenario:
            df = df[df["Scenario"] == self.scenario].copy()
        
        if df is None:
            print("ERROR: Sheet 'machine_capacity' not found in the Excel file.")
            return
        if self.has_scenario:
            df = df[df["Scenario"] == self.scenario].copy()

        df["StartDate"] = pd.to_datetime(df["StartDate"]).dt.date

        unmatched_ids = []

        for machine_id, group in df.groupby("Machineid"):
            if machine_id in map_machines:
                if machine_id == 'NET_MAR_Edam_Bal_Line':
                    #Increase the Edam bal line with 11.3% capacity to stay feasible for fixed demand
                    machine_period_capacity = (group.set_index("StartDate")["BucketAvailability"] * 1.113).to_dict()
                elif machine_id == 'NET_VGH_CAS_SPR_E34':
                    #Increase the CAS E34 with 22% capacity to stay feasible for fixed demand
                    machine_period_capacity = (group.set_index("StartDate")["BucketAvailability"] * 1.22).to_dict()
                elif machine_id == 'NET_BOR_Evaporator':
                    #Increase the BOR evaporator with 500% capacity to stay feasible for fixed demand and additional demand (Non bottleneck)
                    machine_period_capacity = (group.set_index("StartDate")["BucketAvailability"] * 5.00).to_dict()
                else:
                    machine_period_capacity = group.set_index("StartDate")["BucketAvailability"].to_dict()
                map_machines[machine_id].set_capacity(machine_period_capacity)
            else:
                unmatched_ids.append(machine_id)
                
        if unmatched_ids:
            print(f"WARNING: following MachineIds are not found in map: {unmatched_ids}")
    
    def load_demand_price(self, map_products: dict):
        """
        Set demand and price per (period, sales location, tranche) on every product
        (Product.demand_price). The tranche follows from the sales location ID: FIX = 1, RED = 2,
        ADD = 3, SUNK = 4. At the end the prices are checked (dummy prices of 1.0, tranche 2 cheaper
        than tranche 3, tranche 3 without tranche 2); the results of these checks are not reported.
        """
        df = self.dfs_param.get("Demand")
        if df is None:
            print("ERROR: Sheet Demand not found in the Excel file.")
            return
        
        if self.has_scenario:
            df = df[df["Scenario"] == self.scenario].copy()
        
        df["FromDueDate"] = pd.to_datetime(df["FromDueDate"]).dt.date

        list_tr2 = []
        list_tr3 = []
        list_tr4 = []

        # Accumulate all tranches per product before calling set_demand_price
        demand_price_map_per_product = {}  # product_id -> demand_price_map

        for (product_id, location_id), group in df.groupby(["ProductId", "LocationId"]):
            product = map_products.get(product_id)
            if product is None:
                print(f"WARNING: productId {product_id} cannot be found in product map")
                continue

            if "FIX" in location_id.upper():
                tranche = 1
            elif "RED" in location_id.upper():
                tranche = 2
                list_tr2.append(product_id)
            elif "ADD" in location_id.upper():
                tranche = 3
                list_tr3.append(product_id)
            elif "SUNK" in location_id.upper():
                tranche = 4
                list_tr4.append(product_id)
            else:
                print(f"ERROR: LocationId: {location_id} kon niet worden gematcht aan een tranche.")
                continue

            # Get or create the shared map for this product
            if product_id not in demand_price_map_per_product:
                demand_price_map_per_product[product_id] = {}
            demand_price_map = demand_price_map_per_product[product_id]

            has_demand = False

            for row in group.itertuples():
                periode_date = row.FromDueDate
                demand_value = row.Quantity
                price_value = row.SalesPrice

                if demand_value > 0.00001:
                    has_demand = True
                if demand_value is None or price_value is None or periode_date is None:
                    print(f"Invalid key due to not defined value for product: {product_id}")
                key = (periode_date, location_id, tranche)
                
                demand_price_map[key] = {
                    "demand": demand_value,
                    "price": price_value
                }

            if not product.is_active and has_demand:
                print(f"product {product_id} is non active but has demand")

        # Now set demand/price on each product once, with all tranches included
        for product_id, demand_price_map in demand_price_map_per_product.items():
            product = map_products.get(product_id)
            product.set_demand_price(demand_price_map)

        inverted_price_products = set()
        dummy_price_products = set()
        missing_tr2_products = set()

        for product_id, demand_price_map in demand_price_map_per_product.items():
            prices_per_date = {}
            for (date, loc, tr), data in demand_price_map.items():
                if date not in prices_per_date:
                    prices_per_date[date] = {}
                prices_per_date[date][tr] = data["price"]

            # Evaluate the rules per date
            for date, tr_prices in prices_per_date.items():
                price_tr2 = tr_prices.get(2)
                price_tr3 = tr_prices.get(3)

                #Check 1.0 prices
                if price_tr2 is not None and abs(price_tr2 - 1.0) < 1e-6:
                    dummy_price_products.add(product_id)
                if price_tr3 is not None and abs(price_tr3 - 1.0) < 1e-6:
                    dummy_price_products.add(product_id)

                # Check if price Tranche 2 < price Tranche 3
                if price_tr2 is not None and price_tr3 is not None:
                    if price_tr2 < price_tr3:
                        inverted_price_products.add(product_id)

                # If Tranche 3 exists, but Tranche 2 not present
                if price_tr3 is not None and price_tr2 is None:
                    missing_tr2_products.add(product_id)


    def load_supply(self, map_products: dict):
        """
        Set the supply per (period, supply location) on every supplied product (Product.supply;
        external supply locations, with 'EXT' in the ID, go to Product.ext_supply). Products without
        any supply are skipped; is_buy is set when the maximum supply is above the minimum. Cream
        and Creamserum from SU_FIN are left out.
        """
        df = self.dfs_param.get("Supply")
        if df is None or df.empty:
            print(f"ERROR: Sheet Supply not found or empty.")
            return
        
        # repair a broken supply ID in the input data
        df.loc[df["SupplyId"] == "e3ef/3e59", "SupplyId"] = "Cream_Reg_15"
        
        if self.has_scenario:
            df = df[df["Scenario"] == self.scenario].copy()
        
        # drop the part after the last "_" of the supply ID, so all rows of one supply are grouped
        df["SupplyId"] = df["SupplyId"].str.rsplit("_", n=1).str[0]

        df["ProductId"] = df["ProductId"].astype(str).str.strip()
        df["LocationId"] = df["LocationId"].astype(str).str.strip()
        df["FromDate"] = pd.to_datetime(df["FromDate"]).dt.date

        for supply_id, group in df.groupby("SupplyId"):
            product_id = group["ProductId"].iloc[0]
            location = group["LocationId"].iloc[0]
            product = map_products.get(product_id)
            if product is None:
                print(f"ERROR: product: {product_id} could not be found in map")
                continue
            
            supply_map = {}
            supply_ext_map = {}
            zero_demand = True
            is_buy = False

            for row in group.itertuples():
                if pd.isna(row.MinQuantity) or pd.isna(row.MaxQuantity) or pd.isna(row.SupplyCost) or pd.isna(row.FromDate):
                    print(f"ERROR: productId: {product_id} in sheet Supply bevat lege waarden en is overgeslagen.")
                    continue
                
                key = (row.FromDate, row.LocationId)

                if row.MaxQuantity >= 0.00001:
                    zero_demand = False
                
                if row.MaxQuantity - row.MinQuantity > 0.00001:
                    is_buy = True
                
                if product_id == 'Cream' and row.LocationId == 'SU_FIN':
                    continue
                if product_id == 'Creamserum' and row.LocationId == 'SU_FIN':
                    continue

                if 'EXT' in row.LocationId:
                    supply_ext_map[key] = {
                    "min_supply": row.MinQuantity,
                    "max_supply": row.MaxQuantity,
                    "cost": row.SupplyCost
                } 
            
                    
                else:
                    supply_map[key] = {
                        "min_supply": row.MinQuantity,
                        "max_supply": row.MaxQuantity,
                        "cost": row.SupplyCost
                    }

            if zero_demand:
                continue

            if supply_ext_map:
                product.set_ext_supply(supply_ext_map)
            if supply_map:
                product.set_supply(supply_map)
   
            product.is_supply = True
            if is_buy:
                product.is_buy = True
    
    def list_to_hashmap(self, list_to_convert: list) -> dict:
        """{object.ID: object} for a list of products, recipes, machines or locations."""
        return {value.ID: value for value in list_to_convert}
    
    def load_routes(self, list_locations: list, list_products:list) -> tuple:
        """
        Read the active transport routes between active products and known locations. One route for
        Milk_Permeate is added by hand.

        Returns (gp.tuplelist of (product, from_location, to_location),
        {(product, from_location, to_location): cost}).
        """
        df = self.dfs_route.get("routes")
        if df is None:
            print("Sheet 'routes' not found in the Excel file.")
            return gp.tuplelist(),{}
        
        df = df[df["Active"].astype(str).str.strip() == "YES"].copy()

        df["FromProductId"] = df["FromProductId"].astype(str).str.strip()
        df["FromLocationId"] = df["FromLocationId"].astype(str).str.strip()
        df["ToLocationId"] = df["ToLocationId"].astype(str).str.strip()
        df["Penalty"] = pd.to_numeric(df["Penalty"], errors='coerce').fillna(0.0)
        
        valid_products = {p.ID for p in list_products if p.is_active}
        #some of the locations are inactive but the route is still used
        valid_locations = {l.ID for l in list_locations}

        active_routes = []
        route_costs = {}
        skipped_routes = 0

        # Manually adding the route for milk permeate
        prod_id = 'Milk_Permeate'
        origin_mp = 'WH_INT'
        to_mp = 'PL_BEL_NLD'
        cost = 0.0

        route_tuple = (prod_id, origin_mp, to_mp)
        active_routes.append(route_tuple)
        route_costs[route_tuple] = cost

        for row in df.itertuples():
            p_id = row.FromProductId
            origin = row.FromLocationId
            destination = row.ToLocationId
            costs = row.Penalty

            if p_id in valid_products and origin in valid_locations and destination in valid_locations:
                route_tuple = (p_id, origin, destination)

                active_routes.append(route_tuple)
                route_costs[route_tuple] = costs

            else:
                ori = origin in valid_locations
                desti = destination in valid_locations
                prod = p_id in valid_products

                skipped_routes += 1
        
        gurobi_route_list = gp.tuplelist(active_routes)
        print(f"Number of routes skipped due to invalid location or product: {skipped_routes}")

        permeate_inbound = [
            origin for (p_id, origin, dest) in gurobi_route_list 
            if p_id == 'Milk_Permeate' and dest == 'PL_BEL_NLD'
        ]
        print(f"Found {len(permeate_inbound)} origins sending 'Milk_Permeate' TO PL_BEL_NLD: {permeate_inbound}")

        return gurobi_route_list, route_costs

    def define_contracts(self, map_products: dict, map_machines: dict, list_contract_products: list,
                            price_alpha: float, interval: int, max_time_signing: int, include_long_contracts: bool = False,
                            print_contracts: bool = False, include_bigM:bool = False, price_beta:int = 2000):
        """
        Earlier way of generating contract prices, volumes and penalties from the demand data. The
        models no longer use it: contract prices are now generated on the scenario tree
        (ScenarioTreeScenarios.generate_contract_paths_for_tree). Only called in the __main__ block
        of this file.
        """
        
        # To prevent unlimited while loop
        interval = max(interval, 1)

        # List of periods that require contract commitments
        #months 1,2,3,6,9,12,15
        commited_periods = [0,1,2,5,8,11,14]

        #Set interval to 18 to achieve a single moment to sign contracts in the model
        contract_price = {}
        contract_volume = {}
        contract_penalty = {}
        prod_loc_tr_set = set()

        set_periods = set()
        if not map_machines.values():
            print("No periods found in map_machines.")
            return contract_price, contract_volume, contract_penalty
        
        for machine in map_machines.values():
            if machine.active and machine.capacity:
                set_periods.update(machine.capacity.keys())
        set_periods = sorted(set_periods)

        for product_id in list_contract_products:
            idx_choice = 0
            product = map_products.get(product_id)
            if not product:
                continue
            
            #tranche 2,3 correspond to reducable and additional respectively. 4: 3 month contract, 5: 6 months contract, 6: 12 month contract
            valid_tranches = {2,3,4,5} 
            while idx_choice < len(set_periods):
                period_sign = set_periods[idx_choice]
                
                valid_keys = [k for k in product.demand_price.keys()
                            # (2,3) corresponds to tranches 2 and 3 which are reducable and additional respectively
                            if len(k) == 3 and k[0] == period_sign and k[2] in (2, 3)]

                for key in valid_keys:
                    _, location_id, tranche = key

                    start_idx = idx_choice
                    for i in range(start_idx, len(set_periods)):
                        if i - idx_choice > max_time_signing:
                            continue

                        period_deliver = set_periods[i]
                        deliver_key = (period_deliver, location_id, tranche)
                        deliver_data = product.demand_price.get(deliver_key)
                        if deliver_data is None:
                            continue

                        demand = deliver_data["demand"]
                        price  = deliver_data["price"]
                        if price == 0.0:
                            print(f'for product {product_id} price is 0.0 from the data')

                        if include_bigM:
                            price = price + (4-tranche) * 0.5
                        
                        #exponential increase on price 

                        #linear increase on price
                        price_diff = price + (i - idx_choice) * price_beta / (self.num_periods)
                        if tranche == 1:
                            print(f'Fixed tranche is addressed in the define contracts and set to a value')
                        contract_price[(period_sign, period_deliver, product_id, location_id, tranche)] = price_diff
                        if price_diff == 0.0:
                            print(f'for product {product_id} price is 0.0 from the data after diff')
                        contract_volume[(period_deliver, product_id, location_id, tranche)] = min(demand, 200000)
                        contract_penalty[(period_sign, period_deliver, product_id, location_id, tranche)] = 0.1 * price_diff #10% fine of the price for unmet demand
                        prod_loc_tr_set.add((product_id, location_id, tranche))
                
                idx_choice += interval

        if print_contracts:
            df_overview = pd.Series(contract_price, name="Contract_Price").reset_index()
            df_overview.columns = ['Sign_Date', 'Deliver_Date', 'Product', 'Location', 'Tranche', 'Contract_Price']
            # Map the volumes and penalties into the same table for a complete view
            df_overview['Max_Volume'] = df_overview.apply(
                lambda row: contract_volume.get((row['Deliver_Date'], row['Product'], row['Location'], row['Tranche']), 0), axis=1
            )
            df_overview['Penalty'] = df_overview.apply(
                lambda row: contract_penalty.get((row['Sign_Date'], row['Deliver_Date'], row['Product'], row['Location'], row['Tranche']), 0), axis=1
            )
            print("\n--- CONTRACT GENERATION OVERVIEW ---")
            print(df_overview.to_string(index=False))
        
        return contract_price, contract_volume, contract_penalty, prod_loc_tr_set


    def load_solutions(self, map_machines: dict, map_recipes: dict) -> dict:
        """
        Read the solution of the existing planning (machine_capacity and planning_solution sheets
        of the selected scenario): supply, production, transport, machine hours and sales per
        period, to compare the model with. Returns (x_supply, y, x_trans, r, x_sale) as dicts. Only
        called in the __main__ block of this file.
        """
        solution_r = {}
        solution_y = {}
        solution_x_supply = {}
        solution_x_trans = {}
        solution_sale = {}

        df_r = self.dfs_param.get("machine_capacity")
        df_output = self.dfs_param.get("planning_solution")

        if self.has_scenario:
            df_r = df_r[df_r["Scenario"] == self.scenario].copy()
            df_output = df_output[df_output["Scenario"] == self.scenario].copy()
        
        df_r["StartDate"] = pd.to_datetime(df_r["StartDate"]).dt.date
        df_output["StartDate"] = pd.to_datetime(df_output["StartDate"]).dt.date

        # load machine solutions
        for _, row in df_r.iterrows():
            machine_ID = row["Machineid"]
            start_date = row["StartDate"]
            location_ID = map_machines.get(machine_ID).location_ID
            production_hours = row["Production"]

            key = (start_date, machine_ID, location_ID)

            solution_r[key] = production_hours
        
        groups = df_output.groupby("ProcessTypeId")

        int_none = 0
        set_keys_prod = set()
        set_keys_sales = set()
        for process_type, group in groups:
            if process_type == "Production":
                print(f"size of production group: {len(group)}")
                set_dates = set()
                for _, row in group.iterrows():
                    start_date = row["StartDate"]
                    set_dates.add(start_date)
                    location_ID = row["FromLocationId"]
                    machine_ID = row["MachineId"]
                    operation_ID = row["ProcessId"]
                    activity = row["Quantity"]
                    main_product_id = row["ProductId"]

                    recipe = map_recipes.get(operation_ID)
                    if not recipe:
                        if start_date == date(2026,5,1):
                            int_none += 1

                        mapped_id = self.mapping_bom_operation.get(operation_ID)
                        recipe = map_recipes.get(mapped_id)

                    if recipe.main_product_ID == main_product_id:
                        key = (start_date, operation_ID, machine_ID, location_ID)
                        solution_y[key] = activity
                        if key in set_keys_prod:
                            print(f'key {key} already used')
                        
                        set_keys_prod.add(key)

            elif process_type == "Supplier":
                for _, row in group.iterrows():
                    start_date = row["StartDate"]
                    product_ID_m = row["ProductId"]
                    location_ID_a = row["FromLocationId"]
                    volume = row["Quantity"]

                    key = (start_date, product_ID_m, location_ID_a)
                    solution_x_supply[key] = volume
                print(f"Production supplier group contains {len(group)} elements")
            
            elif process_type == "Transport":
                for _, row in group.iterrows():
                    start_date = row["StartDate"]
                    location_ID_from = row["FromLocationId"]
                    location_ID_to = row["ToLocationId"]
                    product_ID = row["ProductId"]
                    volume = row["Quantity"]
                    tolocationid = row["ToLocationTypeId"]

                    if tolocationid == "Sales":
                        if 'RED' in location_ID_to:   
                            key = (start_date, product_ID, location_ID_to, 2)
                            if key in set_keys_sales:
                                solution_sale[key] += volume
                            else:
                                solution_sale[key] = volume
                                set_keys_sales.add(key)
                        elif 'FIX' in location_ID_to:
                            key = (start_date, product_ID, location_ID_to, 1)
                            if key in set_keys_sales:
                                solution_sale[key] += volume
                            else:
                                solution_sale[key] = volume
                                set_keys_sales.add(key)
                        elif 'ADD' in location_ID_to:
                            key = (start_date, product_ID, location_ID_to, 3)
                            if key in set_keys_sales:
                                solution_sale[key] += volume
                            else:
                                solution_sale[key] = volume
                                set_keys_sales.add(key)
                        elif 'Sunk' in location_ID_to:
                            key = (start_date, product_ID, location_ID_to, 4)
                            if key in set_keys_sales:
                                solution_sale[key] += volume
                            else:
                                solution_sale[key] = volume
                                set_keys_sales.add(key)

                    key = (start_date, product_ID, location_ID_from, location_ID_to)
                    solution_x_trans[key] = volume

        return solution_x_supply, solution_y, solution_x_trans, solution_r, solution_sale

    def transparancy_check(self, list_recipes: list[Recipe], list_machines: list[Machine], list_locations: list[Location], list_products: list[Product]):
        """
        Make the network consistent: switch off the machines at inactive locations, the recipes on
        inactive machines, and the products that are not supplied or bought and do not occur in any
        recipe.
        """

        count_machine = 0
        for location in list_locations:
            if location.is_active == False:
                machines = location.machine_ids
                for machine in machines:
                    machine_obj = next((r for r in list_machines if r.ID == machine), None)
                    if machine_obj and machine_obj.active == True:
                        machine_obj.change_active_status(False)
                        count_machine += 1

        count_operation = 0
        for machine in list_machines:
            if machine.active == False:
                recipe_IDS = machine.recipes_list
                for recipe in recipe_IDS:
                    recipe_obj = next((r for r in list_recipes if r.ID == recipe), None)
                    if recipe_obj and recipe_obj.is_active == True:
                        recipe_obj.change_active_status(False)
                        count_operation += 1

        count_prod = 0
        for product in list_products:
            prod_id = product.ID
            is_active = False
            if product.is_supply or product.is_buy:
                continue

            for recipe in list_recipes:
                if  prod_id in recipe.in_flow_IDS or prod_id in recipe.out_flow_IDS:
                    is_active = True
                    break
            if not is_active:
                product.change_active_status(is_active)
                count_prod += 1
        
    def volume_milk_factor(self):
        """
        Average raw milk and cream content per unit of product, from the average composition of the
        sales locations (raw_material_usage sheet). All raw milk components are added up to
        'Raw_Milk'. The result is stored in
        self.df_avg_comp = {product: {(component, period_date): factor}} and is used as
        component_factors in the models.
        """
        set_unique_keys = set()

        df_avg = self.dfs_param.get("raw_material_usage")
        df_avg = df_avg[df_avg["LocationTypeID"] == 'Sales'] 
            
        if self.has_scenario:
            df_avg = df_avg[df_avg["Scenario"] == self.scenario]
            
        df_avg = df_avg.copy()
        df_avg.columns = df_avg.columns.str.lower().str.strip()
        df_avg["startdate"] = pd.to_datetime(df_avg["startdate"]).dt.date
        
        df_avg = (df_avg.groupby(['productid', 'locationid','componentid', 'startdate'], as_index=False)['avgfactor'].mean())
        is_raw = df_avg['componentid'].str.contains('Raw_Milk', case=False, na=False)
        df_avg['componentid'] = np.where(is_raw, 'Raw_Milk', df_avg['componentid'])
        df_avg = (df_avg.groupby(['locationid', 'componentid', 'productid', 'startdate'], as_index=False).agg({'avgfactor': 'sum'}))
        df_avg = (df_avg.groupby(['productid', 'componentid', 'startdate'], as_index=False)['avgfactor'].mean())
        self.df_avg_comp = (df_avg.groupby('productid').apply(lambda x: dict(zip(zip(x['componentid'], x['startdate']), x['avgfactor']))).to_dict())

        
    def visualize_interactive_routes(self, gurobi_route_list):
        """
        Show the transport routes as an interactive Plotly network graph, with a dropdown menu to
        filter on product. Not called in this repository.
        """
        if not gurobi_route_list:
            print("No routes to visualize.")
            return

        G = nx.DiGraph()
        unique_products = sorted(list({route[0] for route in gurobi_route_list}))

        for product, origin, destination in gurobi_route_list:
            if G.has_edge(origin, destination):
                G[origin][destination]["products"].append(product)
            else:
                G.add_edge(origin, destination, products=[product])

        pos = nx.spring_layout(G, k=0.8, seed=42)
        fig = go.Figure()

        # --- TRACES: Create Edge and Flow Layers for EACH Product ---
        # We now track two traces per product: the path line, and the flow arrow marker
        total_products = len(unique_products)

        for prod in unique_products:
            edge_x, edge_y = [], []
            arrow_x, arrow_y = [], []
            hover_texts = []
            arrow_texts = []

            for u, v, data in G.edges(data=True):
                if prod in data["products"]:
                    x0, y0 = pos[u]
                    x1, y1 = pos[v]

                    # 1. Path coordinates
                    edge_x.extend([x0, x1, None])
                    edge_y.extend([y0, y1, None])
                    hover_texts.append(f"Product: {prod}<br>Route: {u} ➔ {v}")

                    # 2. Calculate Midpoint for the Flow Arrow
                    # This ensures the arrow isn't hidden underneath the node marker
                    mid_x = (x0 + x1) / 2
                    mid_y = (y0 + y1) / 2
                    arrow_x.append(mid_x)
                    arrow_y.append(mid_y)
                    arrow_texts.append(f"Flow direction: {u} to {v}")

            # Path Line Trace
            line_trace = go.Scatter(
                x=edge_x,
                y=edge_y,
                line=dict(width=2),
                hoverinfo="text",
                text=hover_texts,
                mode="lines",
                name=f"Line {prod}",
            )

            # Flow Arrow Trace (Uses a diamond or custom angle marker)
            arrow_trace = go.Scatter(
                x=arrow_x,
                y=arrow_y,
                mode="markers",
                hoverinfo="text",
                text=arrow_texts,
                # 'triangle-up', 'triangle-right' etc can be used, or a simple diamond
                marker=dict(size=10, symbol="diamond", line=dict(width=1)),
                name=f"Flow {prod}",
            )

            fig.add_trace(line_trace)
            fig.add_trace(arrow_trace)

        # --- FINAL TRACE: Create Nodes (Locations) ---
        node_x = [pos[node][0] for node in G.nodes()]
        node_y = [pos[node][1] for node in G.nodes()]

        node_trace = go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=list(G.nodes()),
            textposition="top center",
            hoverinfo="text",
            marker=dict(size=16, color="#2B4C7E", line=dict(width=2, color="white")),
            name="Locations",
        )
        fig.add_trace(node_trace)

        # --- Dropdown Menu Visibility Logic ---
        buttons = []

        # 'All Products' option
        # Total traces = (2 traces per product) + 1 node trace
        all_visible = [True] * (total_products * 2) + [True]
        buttons.append(
            dict(
                method="update",
                label="All Products",
                args=[
                    {"visible": all_visible},
                    {"title": "Full Allocation Routing Network Flow"},
                ],
            )
        )

        # Individual product filtering options
        for i, prod in enumerate(unique_products):
            # Initialize everything to False, then reveal only this product's line and arrow trace
            visibility = [False] * (total_products * 2)
            visibility[i * 2] = True  # The line trace
            visibility[i * 2 + 1] = True  # The arrow trace
            visibility.append(True)  # Always keep node locations visible

            buttons.append(
                dict(
                    method="update",
                    label=f"Product {prod}",
                    args=[
                        {"visible": visibility},
                        {"title": f"Routing Flow Map: Product {prod}"},
                    ],
                )
            )

        fig.update_layout(
            updatemenus=[
                dict(
                    buttons=buttons,
                    direction="down",
                    pad={"r": 10, "t": 10},
                    showactive=True,
                    x=0.02,
                    xanchor="left",
                    y=1.12,
                    yanchor="top",
                )
            ],
            title="Interactive Routing Network Map (with Flow Indicators)",
            title_x=0.4,
            showlegend=False,  # Turned off legend to avoid line/arrow duplicate clutter
            hovermode="closest",
            margin=dict(b=20, l=20, r=20, t=80),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        )

        fig.show()    

if __name__ == "__main__":
    # 1. Initialise the data
    data_loader = Data_loader(
        cfg.MASTER_DATA, 
        cfg.PLAN_PARAMETERS, 
        cfg.TRANSPORT_ROUTES, 
        cfg.SCENARIO,
        has_scenario=True
    )


    # 2. Load basis lists
    list_products = data_loader.load_products()
    list_recipes = data_loader.load_recipes(products=list_products)
    list_machines = data_loader.load_machines(list_recipes=list_recipes)
    list_locations = data_loader.load_locations(list_machines=list_machines)

    # 3. convert to hashmaps for fast lookup
    map_products = data_loader.list_to_hashmap(list_products)
    map_recipes = data_loader.list_to_hashmap(list_recipes)
    map_machines = data_loader.list_to_hashmap(list_machines)
    map_locations = data_loader.list_to_hashmap(list_locations)

    # 4. load in the transactional data, needs to be laoded before transparancy check because supply is determined in load_supply
    data_loader.load_capacity(map_machines)
    data_loader.load_demand_price(map_products)
    data_loader.load_supply(map_products)
    data_loader.define_contracts(map_products=map_products, map_machines=map_machines, list_contract_products=['BMP'],
                                 price_alpha = 0.01, interval=6, print_contracts=True, include_bigM=False)


    x_sup, y, x_trans, r, x_sale = data_loader.load_solutions(map_machines=map_machines, map_recipes=map_recipes)
    dicts_to_check = {
        "Supply": x_sup,
        "Production (y)": y,
        "Transport": x_trans,
        "Machine (r)": r
    }
