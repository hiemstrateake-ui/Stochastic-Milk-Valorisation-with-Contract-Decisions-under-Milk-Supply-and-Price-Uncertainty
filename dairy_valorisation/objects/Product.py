"""
Product class of the milk valorisation model.

- demand_price is a dict {(period_date, sales_location_id, tranche): {"demand": ..., "price": ...}},
  filled by Data_loader.load_demand_price.
- The tranche follows from the sales location: 1 = FIX (fixed demand), 2 = RED (reducible demand,
  the spot market in the model), 3 = ADD (additional demand, sold through contracts) and
  4 = SUNK (outlet for surplus product).
- supply and ext_supply are dicts {(period_date, supply_location_id): {"min_supply", "max_supply", "cost"}},
  filled by Data_loader.load_supply; ext_supply holds the external supply locations.
"""

class Product:
    """
    A product: raw milk, an intermediate product or a sales product.

    ID, product_name, product_family, product_group, unit, group_level : fields from the input data
    is_active         : inactive products are left out of the model
    is_raw_milk       : raw milk product (ID contains 'raw_milk')
    shelf_life_months : not used (shelf life is not modelled)
    is_supply         : the product is supplied (raw milk) or can be bought
    is_buy            : the product can be bought (maximum purchase above the minimum)
    is_milcobel       : flag from the input data
    demand_price, supply, ext_supply : see the module docstring
    contract_future_period : not used
    """
    def __init__(self, ID: int, is_active: bool, product_name: str, product_family: str, product_group: str, 
                 unit: str, group_level: str ,is_raw_milk: bool, shelf_life_months: int, 
                 is_supply: bool, is_buy: bool, is_milcobel: bool=False ):
        self.ID = ID
        self.is_active = is_active
        self.name = product_name
        self.family = product_family
        self.group = product_group
        self.unit = unit
        self.group_level = group_level
        self.is_raw_milk = is_raw_milk
        self.shelf_life_months = shelf_life_months
        self.is_milcobel = is_milcobel
        self.is_supply = is_supply
        self.is_buy = is_buy
        self.demand_price = None
        self.supply = None
        self.ext_supply = None
        self.contract_future_period = None
    
    def print_product(self):
        """Print the product name."""
        print(self.name)

    def change_active_status(self, new_status: bool):
        """Switch the product on or off."""
        self.is_active = new_status
    
    def set_demand_price(self, demand_price_map: dict):
        """Set the demand and prices, see the module docstring for the format."""
        self.demand_price = demand_price_map
    
    def set_supply(self, supply_map: dict):
        """Set the supply from the regular supply locations."""
        self.supply = supply_map
    
    def set_ext_supply(self, supply_map: dict):
        """Set the supply from the external supply locations."""
        self.ext_supply = supply_map
    
    def validate_product(self):
        """
        Print an error for every missing or inconsistent attribute and return whether the
        product is valid. A product with a shelf life is reported, since shelf life is not modelled.
        """
        validated = True
        if self.ID is None:
            print(f"ERROR: Product {self.name} has no ID assigned.")
            validated = False
        if self.unit is None:
            print(f"ERROR: Product {self.name} has no unit assigned.")
            validated = False
        if self.group_level is None:
            print(f"ERROR: Product {self.name} has no group level assigned.")
            validated = False
        if self.shelf_life_months is not None:
            print(f"ERROR: Product {self.name} has shelf life assigned.")
            validated = False
        if "raw" in self.ID and self.is_raw_milk == False:
            print(f"ERROR: Product {self.name} is named raw milk but is_raw_milk is set to False.")
            validated = False
        if self.is_supply and self.supply is None and self.is_active:
            print(f"ERROR: Supply not defined for supply product {self.ID}")
            validated = False
        return validated

    def __str__(self):        
        return f"Product ID={self.ID}, is_active={self.is_active}, is supply={self.is_supply}, is_demand={self.is_buy} = ,unit={self.unit}, group_level={self.group_level}, shelf_life_months={self.shelf_life_months}, is_milcobel={self.is_milcobel})"
