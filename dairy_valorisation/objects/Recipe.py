"""
Recipe class of the milk valorisation model: an operation (bill of material) that runs on a
specific machine and turns input products into output products.
"""

class Recipe:
    """
    A recipe (bill of material) that runs on one machine.

    ID              : BOM ID
    operation_id, operationId : operation ID (the data loader passes the same value to both)
    in_flow_IDS     : IDs of the input products
    out_flow_IDS    : IDs of the output products
    is_active       : inactive recipes are left out of the model
    production_rate : output per unit of machine time
    production_cost : cost per unit produced
    is_dynamic      : the BOM factors differ per period
    main_product    : ID of the main output product
    location_ID, machine_ID : where the recipe runs
    is_milcobel     : flag from the input data
    alphas_in, alphas_out : dict {(product_id, period_date or None): factor}; the key with None
        holds the factor that applies to every period (static BOM). Set with set_alphas.
    """

    def __init__(self, ID: str, operation_id: str, in_flow_IDS: list[str], out_flow_IDS: list[str], is_active: bool,
        production_rate: float, production_cost: float, is_dynamic: bool = False, main_product: str = None, location_ID: str = None, machine_ID: str = None,
        is_milcobel: bool = False, operationId: str = None):
        
        self.ID = ID
        self.operation_id = operation_id
        self.in_flow_IDS = in_flow_IDS
        self.out_flow_IDS = out_flow_IDS
        self.is_active = is_active
        self.is_dynamic = is_dynamic
        self.operation_ID = operationId
        self.main_product_ID = main_product
        self.location_ID = location_ID
        self.machine_ID = machine_ID
        self.is_milcobel = is_milcobel
        self.production_rate = production_rate
        self.alphas_in = None  # Expected dict[str, float]
        self.alphas_out = None  # Expected dict[str, float]
        self.production_cost = production_cost

    def set_alphas(self, in_flow: dict, out_flow: dict):
        """Set the input and output factors (bills of material)."""
        self.alphas_in = in_flow
        self.alphas_out = out_flow
    
    def get_alphas_in_keys(self):
        """Keys (product_id, period_date) of the input factors."""
        return self.alphas_in.keys()
    
    def get_alphas_out_keys(self):
        """Keys (product_id, period_date) of the output factors."""
        return self.alphas_out.keys()
    
    def get_bom_in(self, product_id: str, date_context=None):
        """
        Input factor of product_id in period date_context. Falls back to the static factor
        (key with None) if there is no factor for that period. Returns None if neither exists.
        """
        if self.alphas_in is None:
            return None
        
        value = None
        if date_context is not None:
            value = self.alphas_in.get((product_id, date_context))

        if value is None:
            value = self.alphas_in.get((product_id, None))
        
        return value

    def get_bom_out(self, product_id: str, date_context=None):
        """
        Output factor of product_id in period date_context. Falls back to the static factor
        (key with None) if there is no factor for that period. Returns None if neither exists.
        """
        if self.alphas_out is None:
            return None
            
        value = None
        if date_context is not None:
            value = self.alphas_out.get((product_id, date_context))
            
        if value is None:
            value = self.alphas_out.get((product_id, None))
        
        return value

    def change_active_status(self, new_status: bool):
        """Switch the recipe on or off."""
        self.is_active = new_status

    def validate_recipe(self) -> bool:
        """
        Print an error for every missing or inconsistent attribute and return whether the
        recipe is valid. For active recipes the BOM factors are checked as well.
        """
        valid = True
        if not self.main_product_ID:
            valid = False
            print(f"ERROR: Recipe {self.ID} has no main product assigned.")
        if not self.location_ID:
            valid = False
            print(f"ERROR: Recipe {self.ID} has no location assigned.")
        if not self.machine_ID:
            valid = False
            print(f"ERROR: Recipe {self.ID} has no machine assigned.")
        if (not self.in_flow_IDS or not self.out_flow_IDS) and "Disturbance" not in self.ID:
            valid = False
            print(f"ERROR: Recipe {self.ID} has no inflow or outflow products defined.")
        if not self.operation_ID:
            valid = False
            print(f"ERROR: Recipe {self.ID} has no operation ID assigned.")
            
        if not self.is_active:
            return valid

        # every input and output product needs at least one BOM value
        defined_in_alphas = {k[0] for k in self.alphas_in.keys()} if self.alphas_in else set()
        defined_out_alphas = {k[0] for k in self.alphas_out.keys()} if self.alphas_out else set()

        for p_id in self.in_flow_IDS:
            if p_id not in defined_in_alphas:
                valid = False
                print(f"ERROR: Recipe {self.operation_ID}: Input product '{p_id}' has NO BOM values defined.")

        for p_id in self.out_flow_IDS:
            if p_id not in defined_out_alphas:
                valid = False
                print(f"ERROR: Recipe {self.operation_ID}: Output product '{p_id}' has NO BOM values defined.")

        # a dynamic recipe needs a non-zero value in every period, a static recipe one static value
        unique_dates2 = self._get_all_relevant_dates()
        dates_to_check = unique_dates2 if (unique_dates2 and self.is_dynamic) else [None]

        found_any_bom_value = False
        has_real_fractional_value = False

        # Check Inputs
        for p_id in self.in_flow_IDS:
            if p_id not in defined_in_alphas:
                continue # Already flagged above, skip date checks to avoid spam

            for d in dates_to_check:
                val = self.get_bom_in(p_id, d)
                if val is None or val == 0:
                    valid = False
                    context = f" on date {d}" if d else " (Static fallback missing)"
                    print(f"ERROR: Recipe {self.operation_ID} has invalid/zero alpha for input '{p_id}'{context}.")
                else:
                    found_any_bom_value = True
                    if abs(val) != 1.0:
                        has_real_fractional_value = True

        # Check Outputs
        for p_id in self.out_flow_IDS:
            if p_id not in defined_out_alphas:
                continue # Already flagged above

            for d in dates_to_check:
                val = self.get_bom_out(p_id, d)
                if val is None or val == 0:
                    valid = False
                    context = f" on date {d}" if d else " (Static fallback missing)"
                    print(f"ERROR: Recipe {self.operation_ID} has invalid/zero alpha for output '{p_id}'{context}.")
                else:
                    found_any_bom_value = True
                    if abs(val) != 1.0:
                        has_real_fractional_value = True

        return valid

    def _format_flow_string(self, flow_ids: list[str], flow_type: str, date_context=None) -> str:
        """
        Herziene helpermethode die gebruik maakt van de get_bom methodes 
        om correct de tuple-keys te doorzoeken.
        """
        if not flow_ids:
            return "None"

        parts = []
        for p_id in flow_ids:
            # Gebruik de juiste getter op basis van het type flow
            if flow_type == "in":
                val = self.get_bom_in(p_id, date_context)
            else:
                val = self.get_bom_out(p_id, date_context)
                
            val_str = f"{val:.3f}" if val is not None else "Missing"
            parts.append(f"{p_id}: {val_str}")
            
        return ", ".join(parts)

    # NOTE: this method is overridden by the second print_recipe below (without a date argument)
    def print_recipe(self, date_context=None):
        """Prints detailed Recipe specifications voor een specifiek meetmoment."""
        in_names = self._format_flow_string(self.in_flow_IDS, "in", date_context)
        out_names = self._format_flow_string(self.out_flow_IDS, "out", date_context)

        date_str = f" [Date: {date_context}]"
        print(f"Recipe ID: {self.ID}{date_str}\n"
            f"In Flow:  {in_names}\n"
            f"Out Flow: {out_names}"
        )

    def _get_all_relevant_dates(self) -> list:
        """
        Scant alphas_in en alphas_out en verzamelt alle unieke, 
        reële datums (dus geen None) die horen bij de producten van dit recept.
        """
        relevant_dates = set()
        
        # Scan input flows
        if self.alphas_in:
            for (p_id, d) in self.alphas_in.keys():
                if p_id in self.in_flow_IDS and d is not None:
                    relevant_dates.add(d)
                    
        # Scan output flows
        if self.alphas_out:
            for (p_id, d) in self.alphas_out.keys():
                if p_id in self.out_flow_IDS and d is not None:
                    relevant_dates.add(d)
                    
        # Sorteer de datums chronologisch
        return sorted(list(relevant_dates))

    def print_recipe(self):
        """Prints detailed Recipe specifications voor alle beschikbare datums."""
        # 1. Haal alle unieke datums op die in de dictionaries leven voor dit recept
        unique_dates = self._get_all_relevant_dates()

        print(" ")
        print(f"Recipe ID: {self.ID}")
        print(f"Location:  {self.location_ID} | Machine: {self.machine_ID}")
        print(f"Status:    Active={self.is_active} | Dynamic={self.is_dynamic}")
        print(f"Production rate: {self.production_rate} | cost: {self.production_cost}")
        print("-" * 50)

        # 2. Scenario A: Er is dynamische data aanwezig
        if unique_dates and self.is_dynamic:
            print("Dynamic BOM Per Period:")
            for current_date in unique_dates:
                in_names = self._format_flow_string(self.in_flow_IDS, "in", current_date)
                out_names = self._format_flow_string(self.out_flow_IDS, "out", current_date)
                
                print(f"  -> Date: {current_date}")
                print(f"    In Flow:  {in_names}")
                print(f"    Out Flow: {out_names}")
                
        # 3. Scenario B: Geen dynamische data gevonden, print de statische basis/fallback
        else:
            print("Static BOM Values:")
            in_names = self._format_flow_string(self.in_flow_IDS, "in", date_context=None)
            out_names = self._format_flow_string(self.out_flow_IDS, "out", date_context=None)
            print(f"    In Flow:  {in_names}")
            print(f"    Out Flow: {out_names}")
            
        print("=" * 50)