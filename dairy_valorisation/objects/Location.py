"""
Location class of the milk valorisation model: a production plant, warehouse, supply
area or sales location.
"""

class Location:
    """
    A location in the production network.

    ID            : location ID (string in the input data)
    city_name, customer, location_type : descriptive fields from the input data
    machine_ids   : IDs of the machines at this location
    is_active     : inactive locations are left out of the model
    is_milcobel   : not used (always False)
    is_supply     : supply area of raw milk
    is_sale       : sales location (demand)
    """
    def __init__(self, ID: int, city_name: str, customer: str, location_type: str, machine_ids: list[str], is_active: bool, is_milcobel: bool = False, is_supply: bool = False, is_sale: bool = False):
        self.ID = ID
        self.city_name = city_name
        self.customer = customer
        self.location_type = location_type
        self.machine_ids = machine_ids
        self.is_active = is_active
        self.is_milcobel = is_milcobel
        self.is_supply = is_supply
        self.is_sale = is_sale

    def set_machines(self, machines: list):
        """Store the machine objects of this location."""
        self.machines = machines
    
    def validate_location(self):
        """
        Print an error for a missing ID or machine list and return whether the location is valid.
        """
        is_valid = True
        if self.ID in {None, ""}:
            print(f"ERROR: Location has no valid ID")
            is_valid = False
        if self.machine_ids is None:
            print(f"ERROR: Location {self.ID} has no machines assigned")
            is_valid = False
        return is_valid
    
    def __str__(self):
        return f"Location(ID={self.ID}, city_name={self.city_name}, customer={self.customer}, location_type={self.location_type}, machine_ids={self.machine_ids}, is_active={self.is_active}, is_milcobel={self.is_milcobel}, is_supply={self.is_supply})"
        