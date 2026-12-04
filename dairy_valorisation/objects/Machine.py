"""
Machine class of the milk valorisation model.
"""

class Machine:
    """
    A machine on which one or more recipes can run.

    machine_ID    : machine ID
    recipes_list  : IDs of the recipes that run on this machine
    active        : inactive machines are left out of the model
    location_ID   : location of the machine
    penalty_above : cost per unit of capacity used above the maximum (only used with soft capacity)
    is_milcobel   : flag from the input data
    capacity      : dict {period_date: available machine time in that period}
    """
    def __init__(self, machine_ID: str, recipes_list: list[str], active: bool, location_ID: str, penalty_above: int ,is_milcobel: bool= False, capacity: dict = None):
        self.ID = machine_ID
        self.recipes_list = recipes_list
        self.active = active
        self.location_ID = location_ID
        self.is_milcobel = is_milcobel
        self.capacity = capacity
        self.penalty_above = penalty_above

    def set_location(self, location_ID: str):
        """Set the location of the machine."""
        self.location_ID = location_ID

    def set_capacity(self, capacity: dict):
        """Set the capacity, a dict {period_date: available machine time}."""
        self.capacity = capacity
    
    def change_active_status(self, new_status: bool):
        """Switch the machine on or off."""
        self.active = new_status
    
    def validate_machine(self):
        """Print an error for every missing attribute and return whether the machine is valid."""
        validated = True
        if self.ID in {None, ""}:
            print(f"ERROR: machine has no ID assigned")
            validated = False
        if self.recipes_list is None:
            print(f"ERROR: machine {self.ID} has no recipes assigned")
            validated = False
        if self.location_ID in {None, ""}:
            print(f"ERROR: machine {self.ID} has no location assigned")
            validated = False
        if self.capacity is None and self.active:
            print(f"ERROR: machine {self.ID} has no capacity assigned")
            validated = False
        return validated
    
    def __str__(self):
        return f"Machine(ID={self.ID}, location_ID={self.location_ID}, capacity={self.capacity}, recipes_list={self.recipes_list}, active={self.active})"

        