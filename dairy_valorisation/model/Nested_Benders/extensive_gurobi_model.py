"""
extensive_gurobi_model.py

Multi-stage stochastic milk valorisation model, written as one large linear program
(the extensive form) over all nodes of a scenario tree and solved directly with Gurobi.

The same model is solved with nested Benders decomposition in nested_benders_algorithm.py.
In the experiments (in_sample_evaluation.py) this class is used for the deterministic
expected-value model, which is solved on a single-path scenario tree, and for the
multi-stage model when nested Benders is switched off.

The model in short: raw milk from the supply areas is processed into products by recipes on
machines with limited capacity. Products are transported between locations and sold as
fixed demand (tranche 1), on the spot market (tranche 2), through a penalised outlet for
surplus product (tranche 4, 'sunk'), or through short and long contracts that are signed
before supply and prices are known. The objective is the expected profit over all tree nodes.
"""

import logging
from typing import Optional
import gurobipy as gp
from gurobipy import GRB
import collections
from datetime import date
from dairy_valorisation.model.Nested_Benders.multi_stage_computer import Multi_stage_computer

#load objects 
from dairy_valorisation.objects.ScenarioTreeStructure import ScenarioTreeStructure
from dairy_valorisation.data_loader.data_loader import Data_loader
from Uncertainty_analysis.data_loader import Data_loader_unc
from Uncertainty_analysis.scenario_tree import ScenarioTreeScenarios
from dairy_valorisation import config as cfg

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

class FORWARDS_nested:
    """
    Encapsulates the full LP FORWARDS model in extensive form: one Gurobi model with
    variables and constraints for every node of the scenario tree.

    Typical use: model = FORWARDS_nested(...); model.build(); model.solve(); model.get_solution()

    Parameters
    ----------
    map_products  : dict[str, Product]   - all products, by ID
    map_recipes   : dict[str, Recipe]    - all recipes (bills of material), by ID
    map_machines  : dict[str, Machine]   - all machines, by ID
    map_locations : dict[str, Location]  - all locations, by ID
    gurobi_routes : gp.tuplelist - list of (product_id, from_loc, to_loc)
    route_costs   : dict         - {(product_id, from_loc, to_loc): cost}
    scenario_tree : ScenarioTreeStructure
        Scenario tree; every node holds its own supply, demand, prices and contract prices.
    mapping_map   : dict, optional - mapping from BOM to operation (stored, not used in this model)
    contract_duration : dict
        {long contract type: duration in periods}. Contract types that are not in this
        dict are short contracts that deliver in a single period.
    spot_market_factor : float
        Multiplier on the spot market (tranche 2) prices.
    production_rate, prod_costs : not used; production rates and costs are taken from the recipes.
    include_bigM, include_slacks, incl_rm_penalty, demand_interval, set_prod_loc_tr : not used in this model.
    soft_capacity : bool
        Allow machine capacity to be exceeded at a penalty.
    include_sunk : bool
        Allow the sunk tranche (4) for all products, not only for the by-products.
    fix_relaxed : bool
        Allow fixed demand (tranche 1) to be left unmet at a penalty.
    include_external_buy : bool
        Allow buying extra raw milk at a penalty.
    incl_bor_penalty : bool
        Give one specific evaporator a very high capacity-overload penalty.
    max_periods_long_ctr, max_periods_shrt_ctr : int
        Maximum number of periods between signing a long / short contract and its delivery.
    component_factors : dict, optional
        {product: {(component, period): factor}} - amount of raw milk and cream needed per
        unit of product; used to bound the contract volumes.
    """

    def __init__(self, map_products: dict, map_recipes: dict, map_machines: dict, map_locations: dict, gurobi_routes:  gp.tuplelist, route_costs: dict, scenario_tree: ScenarioTreeStructure,
                 mapping_map: dict = None, contract_duration: dict = {5:6, 6:9}, spot_market_factor: float = 1.0, production_rate: Optional[dict] = None, 
                 prod_costs: Optional[dict] = None, include_bigM: bool = False, soft_capacity: bool = False, include_slacks: bool = False,
                 include_sunk: bool = False, fix_relaxed: bool = False, include_external_buy: bool=True, incl_rm_penalty: bool = False, incl_bor_penalty: bool = False, 
                set_prod_loc_tr:Optional[set] = None,
                demand_interval: float = 0.10, max_periods_long_ctr: int = 6, max_periods_shrt_ctr:int = 6,
                component_factors: Optional[dict] = None):
        
        self.map_products   = map_products
        self.map_recipes    = map_recipes
        self.map_machines   = map_machines
        self.map_locations  = map_locations
        self.mapping_map = mapping_map
        self.gurobi_routes  = gurobi_routes
        self.route_costs    = route_costs
        self.component_factors = component_factors if component_factors is not None else {}

        #Duration of types of contracts tranche -> duration
        self.contract_duration = contract_duration

        # Scenarios
        self.tree = scenario_tree

        self.set_prod_loc_tr = set_prod_loc_tr

        self.mapping_map = mapping_map

        self.include_bigM = include_bigM
        self.soft_capacity = soft_capacity
        self.include_slacks = include_slacks
        self.fix_relax = fix_relaxed
        self.include_external_buy = include_external_buy
        self.incl_rm_penalty = incl_rm_penalty
        self.incl_bor_penalty = incl_bor_penalty
        self.demand_interval = demand_interval
        self.include_sunk = include_sunk
        # Weight of contract revenues and contract penalties in the objective (1 = no extra weight)
        self.contract_importance = 1

        self.m:Optional[gp.Model] = None

        # Tolerance; also added to the purchase upper bounds
        self.epsilon = 1e-6
        # Penalty for unmet demand of signed contracts when not defined (not used in this model)
        self.penalty = 1e5
        # Penalty factor (times the price) for fixed demand that is not met (only with fix_relaxed)
        self.rel_penalty = 1e4
        # Penalty per unit sold in the sunk tranche (4)
        self.sunk_penalty = 1e4
        # Used to ensure first fillen tranche 2 before 3 (not used in this model)
        self.bigM = 0.5
        # Penalty per unit of extra external raw milk (only with include_external_buy)
        self.ext_buy_penalty = 1e4
        #Spot market price factor
        self.spot_market_factor = spot_market_factor # assum the predicted prices are the spot market prices
        self.max_periods_shrt_ctr = max_periods_shrt_ctr
        self.max_periods_long_ctr = max_periods_long_ctr

        # index sets (filled in build_index_sets)
        self.T  = []   # time periods (sorted dates)
        self.D  = []   # all active product IDs
        self.M  = []   # raw-milk product IDs  (subset of D)
        self.I  = []   # active recipe IDs
        self.R  = []   # active machine IDs
        self.L  = []   # active location IDs
        self.S = []    # active supply location IDS (subset L)
        self.TR = []   # tranches [1 = fixed, 2 = reducable (spot market), 3 = additional (contracts), 4 = sunk]
        self.A  = []   # supply areas (= unique supply location IDs, plus the external area 'SU_NET_EXT')
        self.Arc = []  # transport arcs (product, from_l, to_l)

        # Parameter dicts (filled in build_parameters). Scenario-dependent data (supply, demand,
        # prices, contract prices) is not stored here but read from the tree nodes.
        # Index n is a node of the scenario tree.
        self.supply_O = {}   # not used: supply is read from node.supply_path
        self.s_max        = {}   # not used: demand is read from node.demand_path
        self.b_min        = {}   # b^min_(t,d,tr)   minimum purchase of product d
        self.b_max        = {}   # b^max_(t,d,tr)   maximum purchase of product d
        self.p_sale       = {}   # not used: prices are read from node.price_path
        self.p_buy        = {}   # p^buy_(t,d,tr)   purchase price of product d
        self.p_prod       = {}   # p^prod_(r)       production cost per unit on machine r
        self.cap          = {}   # c^resource_(t,r,l)  capacity of machine r at location l
        self.z_rate       = {}   # z^rate_(i,r)     production rate of recipe i on machine r
        self.alpha_in     = {}   # α^in_(t,d,i,r)   input of product d per unit of recipe i on machine r
        self.alpha_out    = {}   # α^out_(t,d,i,r)  output of product d per unit of recipe i on machine r
        self.c_transport  = {}   # c^transport_(d,l,l')  transport cost per unit
        self.r_penalty    = {}   # r^penalty_(r)    penalty per unit of capacity overload

        # Decision variable dicts (filled in add_variables)
        self.y        = {}   # y_(t,i,r,l,n)        volume of recipe i run on machine r at location l
        self.x_supply = {}   # x^supply_(t,m,a,n)   raw milk m taken from supply area a
        self.x_ext_supply_add = {} # x^extsupply_(t,m,a,n)  extra external raw milk bought
        self.x_sale   = {}   # x^sale_(t,d,l,tr,n)  sales in tranche tr (1, 2 and 4)
        self.x_buy    = {}   # x^buy_(t,d,l,tr,n)   purchases of product d
        self.x_trans  = {}   # x^trans_(t,d,l,l',n) transport of product d from l to l'
        if soft_capacity:
            self.r_overload = {} # r_(t,r,n) - machine capacity overload variable dict
        self.b    = {}   # not used
        self.slack_surplus = {} # not used
        self.slack_shortage = {} # not used
        self.var_fix_relax = {} # var_fix_relax_(t,d,l,tr,n) unmet fixed demand (tr = 1, only with fix_relaxed)

        # contract decisions
        self.z_contract       = {}   # z_(t_sign,t_deliver,d,l,c,n_sign)                  — volume signed in node n_sign
        self.x_sale_contract  = {}   # x^sale,contract_(t_sign,t_deliver,d,l,c,n_sign,n)  — short contract volume delivered in node n
        self.u_contract       = {}   # u_(t_sign,t_deliver,d,l,c,n_sign,n)                — unmet short contract volume in node n
        self.x_sale_long_contract = {}   # (t,d,l,c,n) — long contract volume delivered in period t and node n
        self.u_long_contract  = {}       # (t,d,l,c,n) — unmet long contract volume in period t and node n

    def build_index_sets(self):
        """
        Build the index sets of the model (periods, products, recipes, machines, locations,
        supply areas, arcs, contract signing periods and contract types) and the lookup
        tables that link periods to the nodes of the scenario tree.
        """
        self.D = [p.ID for p in self.map_products.values() if p.is_active]
        self.M = [p.ID for p in self.map_products.values() if p.is_active and p.is_raw_milk and p.is_supply]
        self.I = [r.operation_ID for r in self.map_recipes.values() if r.is_active]
        self.R = [m.ID for m in self.map_machines.values() if m.active]
        self.L = [l.ID for l in self.map_locations.values() if l.is_active]
        self.L_s = [l.ID for l in self.map_locations.values() if l.is_active and l.is_sale]
        self.S = [l.ID for l in self.map_locations.values() if l.is_active and l.is_supply]
        self.TR = [1, 2, 3, 4]

        # The planning periods are all dates for which a machine has a capacity
        period_set = set()
        for machine in self.map_machines.values():
            if machine.active and machine.capacity:
                period_set.update(machine.capacity.keys())
        self.T = sorted(period_set)
    
        # period <-> position in the horizon (the tree nodes use positions)
        self.T_idx = {t: idx for idx, t in enumerate(self.T)}
        self.idx_T = {idx: t for idx, t in enumerate(self.T)}

        # the scenario tree may not run beyond the planning horizon
        max_node_end = max(n.end_h for n in self.tree.nodes.values())
        if max_node_end > len(self.T):
            raise ValueError(
                f"Tree stage index {max_node_end} exceeds len(self.T)={len(self.T)}; "
                "tree and model period indexing are out of sync."
            )
    
        # Supply areas A: every location with raw milk supply, plus the external area 'SU_NET_EXT'
        area_set = set()
        for p in self.map_products.values():
            if p.is_active and p.is_supply and p.supply:
                for (date, loc_id) in p.supply.keys():
                    area_set.add(loc_id)
        self.A = sorted(area_set)
        self.A.append('SU_NET_EXT')
    
        self.Arc = list(self.gurobi_routes)

        # Mapping for period to nodes of the operational variables
        # (production, supply, sales, purchases, transport). A node covers the periods
        # start_h up to (not including) end_h.
        # Root is excluded since this node only contains decisions
        self._nodes_at_period = collections.defaultdict(list)
        self._period_at_nodes = collections.defaultdict(set)
        for n in self.tree.nodes.values():
            if n.parent is None:
                continue
            for t_idx in range(n.start_h, n.end_h):
                self._nodes_at_period[self.idx_T[t_idx]].append(n.node_id)
                self._period_at_nodes[n.node_id].add(self.idx_T[t_idx])


        # Mapping for period to the nodes in which contracts are signed (z variables).
        # This mapping lags the operational one by one period: contracts signed in the
        # first period of a node are decided in its parent, before the node's outcome is
        # known. The root signs the contracts of the first period.
        self._z_nodes_at_period = collections.defaultdict(set)
        self._period_z_at_node = collections.defaultdict(set)
        for n in self.tree.nodes.values():
            if n.parent is None:
                self._z_nodes_at_period[self.idx_T[n.start_h]].add(n.node_id)
                self._period_z_at_node[n.node_id].add(self.idx_T[n.start_h])
                continue
            self._z_nodes_at_period[self.idx_T[n.start_h]].add(n.parent.node_id)
            self._period_z_at_node[n.parent.node_id].add(self.idx_T[n.start_h])
            for t_idx in range(n.start_h + 1, n.end_h):
                self._z_nodes_at_period[self.idx_T[t_idx]].add(n.node_id)
                self._period_z_at_node[n.node_id].add(self.idx_T[t_idx])
    
        # Contract signing periods and contract types, taken from the contract prices on the nodes
        self.T_sign = set()
        self.C = set()
        for node in self.tree.nodes.values():
            for key in node.price_contract.keys():
                t_sign, _, _, _, c = key
                self.T_sign.add(t_sign)
                self.C.add(c)
        self.T_sign = sorted(self.T_sign)
        print(self.T_sign)

        self.N = self.tree.nodes

        # For every (period t, node n): the nearest node on the path from n to the root
        # (n itself included) in which contracts for period t are signed
        self._sign_ancestor = {}
        for n_id, node in self.tree.nodes.items():
            path, cur = [], node
            while cur is not None:
                path.append(cur.node_id)
                cur = cur.parent
            for t in self.T:
                z_nodes = set(self.z_nodes_at(t))
                for anc in path:                 # nearest first
                    if anc in z_nodes:
                        self._sign_ancestor[(t, n_id)] = anc
                        break

        # _desc_at[(node, t)]: the operational nodes in period t that lie below the node
        # (or are the node itself); a contract signed in a node is delivered in these nodes
        self._desc_at = collections.defaultdict(list)
        for n_id, node in self.tree.nodes.items():
            if node.parent is None:
                continue
            for t in self.periods_at(n_id):
                anc = node
                while anc is not None:
                    self._desc_at[(anc.node_id, t)].append(n_id)
                    anc = anc.parent

        log.info(
            f"  |T|={len(self.T)}, |D|={len(self.D)}, |M|={len(self.M)}, "
            f"|I|={len(self.I)}, |R|={len(self.R)}, |L|={len(self.L)}, "
            f"|TR|={len(self.TR)}, |A|={len(self.A)}, |Arc|={len(self.Arc)}, "
            f"|C|={len(self.C)}, |N|={len(self.N)}"
        )
        self.m.update()

    # obtain the nodes which are in period t
    def nodes_at(self, t):
        """Nodes whose local stage owns period t."""
        return self._nodes_at_period.get(t, [])
    
    def periods_at(self, n_id):
        """Periods in which node n_id has operational variables (the root has none)."""
        if n_id == 0:
            print(f'WARING: root should not be used for the operational variables')
        return sorted(list(self._period_at_nodes.get(n_id,set())))

    #NOTE If the last stage of the tree contains only 1 period, then the z_var are not defined in these nodes!!
    def z_nodes_at(self, t):
        """Nodes in which contracts can be signed in period t."""
        return sorted(list(self._z_nodes_at_period.get(t, set())))

    def periods_z_at(self, n_id):
        """Periods in which node n_id signs contracts."""
        return sorted(list(self._period_z_at_node.get(n_id, set())))

    def sign_parent(self, t, n_id):
        """Nearest node on the path from n_id to the root that signs contracts in period t."""
        anc = self._sign_ancestor.get((t, n_id))
        if anc is None:
            raise KeyError(f"no signing ancestor of node {n_id} owns period {t}")
        return anc

    def descendants_at(self, n_sign, t):
        """Operational nodes at period t that lie below n_sign (root covers all)."""
        return self._desc_at.get((n_sign, t), [])

    def _delivery_periods(self, t, c):
        """
        Periods in which a contract of type c that starts delivering in period t delivers:
        only t for a short contract, the full contract duration for a long contract.
        Periods beyond the horizon are returned as None.
        """
        if c not in self.contract_duration.keys():
            return [t]
        
        duration = self.contract_duration.get(c)
        period_idx = self.T_idx.get(t)
        periods = []

        for i in range(period_idx, period_idx + duration):
            del_period = self.idx_T.get(i)
            periods.append(del_period)
        return periods

    def build_parameters(self):
        """
        Fill the parameters that are the same in every node: purchase bounds and prices,
        machine capacities and overload penalties, production rates and costs, recipe
        input/output factors (bills of material) and transport costs.
        Scenario data (supply, demand, prices, contract prices) lives on the tree nodes
        (node.supply_path, node.demand_path, node.price_path, ...) and is read directly
        wherever it's needed.
        """
        # Purchasable products (not raw milk): purchase bounds and price, all in tranche 1.
        # Creamserum cannot be bought.
        for p in self.map_products.values():
            if not p.is_active or not p.is_supply or p.is_raw_milk or not p.supply:
                continue
            for (date, loc), data in p.supply.items():
                self.b_min[(date, p.ID, 1)] = data["min_supply"]
                self.b_max[(date, p.ID, 1)] = data["max_supply"]
                self.p_buy[(date, p.ID, 1)] = data["cost"]
                if p.ID == 'Creamserum':
                    self.b_min[(date, p.ID, 1)] = 0
                    self.b_max[(date, p.ID, 1)] = 0
                    self.p_buy[(date, p.ID, 1)] = 0

        # Machines: overload penalty (capped at 1e6) and capacity per period
        for machine in self.map_machines.values():
            self.r_penalty[machine.ID] = min(machine.penalty_above, 1e6)
            if machine.ID == 'NET_BOR_Evaporator' and self.incl_bor_penalty:
                self.r_penalty[machine.ID] = 1e6
            if not machine.active or not machine.capacity:
                continue
            for date, cap_val in machine.capacity.items():
                self.cap[(date, machine.ID, machine.location_ID)] = cap_val

        # Production rate of each recipe on its machine
        for recipe in self.map_recipes.values():
            if not recipe.is_active:
                continue
            if recipe.production_rate is not None:
                self.z_rate[(recipe.operation_ID, recipe.machine_ID)] = recipe.production_rate

        # Production cost per unit, per machine
        for recipe in self.map_recipes.values():
            if not recipe.is_active:
                continue
            if recipe.production_cost is not None:
                self.p_prod[recipe.machine_ID] = recipe.production_cost
            else:
                log.warning(f"[A6] Recipe {recipe.operation_ID} has no production_cost — cost set to 0 for ({recipe.machine_ID}).")

        # Bill of material per period: amount of each output and input product per unit of
        # recipe. If an input has no value for the period, its date-independent value is used.
        for recipe in self.map_recipes.values():
            if not recipe.is_active:
                continue
            if recipe.alphas_in is None or recipe.alphas_out is None:
                log.warning(f"Recipe {recipe.operation_ID} has no BOM values set and is skipped.")
                continue
            r_id, i_id = recipe.machine_ID, recipe.operation_ID
            for t in self.T:
                for d in recipe.out_flow_IDS:
                    alpha_val = recipe.get_bom_out(d, t)
                    if alpha_val is not None:
                        self.alpha_out[(t, d, i_id, r_id)] = abs(alpha_val)
                for d in recipe.in_flow_IDS:
                    alpha_val = recipe.get_bom_in(d, t)
                    if alpha_val is None:
                        alpha_val = recipe.get_bom_in(d, None)
                    if alpha_val is not None:
                        self.alpha_in[(t, d, i_id, r_id)] = abs(alpha_val)

        # Transport cost per unit, per product and route
        for (d, from_l, to_l), cost in self.route_costs.items():
            self.c_transport[(d, from_l, to_l)] = cost

        self.m.update()

    def compute_z_sign_ub(self):
        """
        Upper bound on the volume of each contract variable, based on the raw milk and cream
        that are left after the fixed demand (tranche 1) has been met.

        For every (period, node) the remaining raw milk and cream are computed; for every
        contract the bound is the largest product volume that can be made from them, over
        all its delivery periods and delivering nodes.

        Returns
        -------
        dict {(t_sign, t_del, d, l, c, n_sign): maximum volume}
        Also stores self.remaining_milk and self.remaining_cr, keyed by (period, node).
        """
        tree = self.tree
        remaining_milk = collections.defaultdict(float)
        remaining_cr = collections.defaultdict(float)

        # compute the fixed demand volume to calculate the remaining supply
        # same computation as in the Nested Benders model (nested_benders_algorithm)
        # Cream available from the milk is taken as 0.125 per unit of raw milk.
        for n_id, node in tree.nodes.items():
            for (t,m_id,a), supply in node.supply_path.items():
                remaining_milk[(t, n_id)] += supply
                remaining_cr[(t, n_id)] += supply * 0.125
            for (t,m_id,a), ext_supply in node.ext_supply_path.items():
                remaining_milk[(t, n_id)] += ext_supply
                remaining_cr[(t, n_id)] += ext_supply * 0.125

            # subtract the milk and cream needed for the fixed demand
            for (t,d,l,tr), demand in node.demand_path.items():
                if tr == 1:
                    avg_milk_factor = self.component_factors.get(d, {}).get(('Raw_Milk', t), 0.0) * 0.975 # min 2.5% due to fluctuations in the avg_milk factor hence more milk
                    avg_cr_factor = self.component_factors.get(d, {}).get(('Cream', t), 0.0)
                    remaining_milk[(t, n_id)] -= demand * avg_milk_factor
                    remaining_cr[(t, n_id)] -= demand * avg_cr_factor

            # cream that can be bought adds to the remaining cream
            for (t, d, tr), buy in self.b_max.items():
                if d == 'Cream' and tr == 1:
                    remaining_cr[(t, n_id)] += buy

        self.remaining_milk = remaining_milk
        self.remaining_cr = remaining_cr

        # max volume of product d that can be made from the remaining milk, max over all (t_deliver, n_id) of the z_var
        # In the extended formulation all z_vars live in one dict keyed by (t_sign, t_del, d, l, c, n_sign)
        volume_bounds = {}
        for key in self.z_contract.keys():
            t_sign, t_del, d, l, c, n_sign = key
            max_volume = None
            for t in self._delivery_periods(t=t_del, c=c):
                if t is None:
                    continue
                avg_milk_factor = self.component_factors.get(d, {}).get(('Raw_Milk', t), 1e-6)
                avg_cr_factor = self.component_factors.get(d, {}).get(('Cream', t), 1e-6)
                if avg_milk_factor <= 1e-4 and avg_cr_factor <= 1e-4:
                    continue
                for oper_node_id in self.descendants_at(n_sign, t):
                    volume_milk = max(0.0, remaining_milk.get((t, oper_node_id), 0.0)) / avg_milk_factor
                    volume_cream = max(0.0, remaining_cr.get((t, oper_node_id), 0.0)) / avg_cr_factor
                    volume = min(volume_milk, volume_cream)
                    max_volume = volume if max_volume is None else max(max_volume, volume)

            if max_volume is not None:
                volume_bounds[key] = max_volume

        return volume_bounds


    def add_variables(self):
        """
        Create all decision variables. Operational variables (production, supply, sales,
        purchases, transport, contract deliveries) are created per period for every node that
        covers that period; the root has none. Contract variables (z) are created in the
        nodes where they are signed.
        """
        print(f'Load variables')
        m = self.m
        tree = self.tree

        # Production: volume of each active recipe on its machine and location
        valid_recipes =((t, recipe.operation_ID, recipe.machine_ID, recipe.location_ID, n_id) for recipe in self.map_recipes.values() if recipe.is_active and recipe.machine_ID in self.R
                         and recipe.location_ID in self.L for t in self.T for n_id in self.nodes_at(t) if n_id != 0) # skip for node_id = 0

        self.y = m.addVars(valid_recipes, lb =0.0, name='y')

        # Capacity overload per machine (only with soft_capacity)
        if self.soft_capacity:
            valid_machines =((t, machine.ID, n_id) for machine in self.map_machines.values() for t in self.T for n_id in self.nodes_at(t) if n_id != 0) # skip for node_id = 0
            self.r_overload = m.addVars(valid_machines, lb = 0.0, name='r_overload')

        # Raw milk supply per area, bounded by the supply in the node (incl. external supply).
        # In the areas SU_NET_EXT, SU_GER and SU_BEL extra external milk can be bought.
        supply_keys = set()
        for t in self.T:
            for m_id in self.M:
                for a in self.A:
                    for n_id in self.nodes_at(t):
                        if n_id == 0: # root is als het goed is eruit gefilter in self.nodes_at
                            continue
                        node = tree.nodes[n_id]
                        supply = node.supply_path.get((t,m_id, a), 0.0)
                        ext_supply = node.ext_supply_path.get((t,m_id,a), 0.0)
                        
                        if supply <= 0.0 and ext_supply <= 0.0:
                            continue

                        key = (t,m_id, a, n_id)
                        self.x_supply[key] = m.addVar(lb = 0.0, ub = supply + ext_supply, name=f"xsupply[{t},{m_id},{a},{n_id}]")
                        supply_keys.add(key)

                        if self.include_external_buy and a in ('SU_NET_EXT', 'SU_GER', 'SU_BEL'):
                            self.x_ext_supply_add[key] = m.addVar(lb= 0.0, ub =100000, name=f'x_ext_add[{t},{m_id},{a},{n_id}]')

        # Sales in tranches 1 (fixed), 2 (spot) and 4 (sunk), bounded by the demand in the node.
        # Tranche 3 is only sold through contracts.
        for n_id, node in tree.nodes.items():
            if n_id == 0:
                continue
            for (t,d,l,tr), demand in node.demand_path.items():
                if tr in [1,2,4]:
                    self.x_sale[(t,d,l,tr,n_id)] = m.addVar(lb=0.0, ub = demand, name=f'x_sale[{t},{d},{l},{tr},{n_id}]')

        # Purchases of products at supply locations, bounded by the maximum purchase volume
        for t in self.T:
            for d in self.D:
                for l in self.L:
                    loc = self.map_locations.get(l)
                    if not loc.is_supply:
                        continue
                    for tr in self.TR:
                        ub = self.b_max.get((t,d,tr), 0.0)
                        if not ub:
                            continue
                        for n_id in self.nodes_at(t):
                            if n_id == 0: # only the z_var is available in the first period before any operational decisions are made, the other variables are added at t=1 for nodes 1 to #
                                continue
                            key = (t,d,l,tr,n_id)
                            self.x_buy[key] = m.addVar(lb=0.0, ub = ub, name=f'x_buy[{t},{d},{l},{tr},{n_id}]')

        #x_trans_(t,d,l,l',n): transport of product d over each route between active locations
        valid_trans_arcs = ((t, d, l_from, l_to, n_id) for (d,l_from, l_to) in self.Arc if l_from in self.L and l_to in self.L and d in self.D 
                            for t in self.T for n_id in self.nodes_at(t) if n_id != 0) #skip for n_id = 0 as this point only has the z_variable

        self.x_trans = m.addVars(valid_trans_arcs, lb = 0.0, name=f'x_trans')

        #z_contracts
        # 1st part for the short contracts: one variable per contract price on the signing
        # node, if delivery is not before signing and at most max_periods_shrt_ctr periods later
        seen = set()
        for n_id, node in tree.nodes.items():
            for (t_sign, t_deliver, d, l, c), price_val in node.price_contract.items():
                if t_sign > t_deliver or self.T_idx.get(t_deliver) - self.T_idx.get(t_sign) > self.max_periods_shrt_ctr:
                    continue

                #check whether the contracts are correctly placed at the nodes
                z_nodes = self.z_nodes_at(t=t_sign)
                if n_id not in z_nodes:
                    print(f'WARNING: node {n_id} contains t_sign: {t_sign}')            
                    continue  
                
                key = (t_sign, t_deliver, d, l, c, n_id)
                if key in seen:
                    continue

                self.z_contract[key] = m.addVar(lb=0.0, name=f'z[{t_sign},{t_deliver},{d},{l},{c},{n_id}]')
                seen.add(key)

        #2nd part for adding the z vars for the long contracts: for every delivery start of a
        # long contract, one variable per signing period and signing node, if delivery is not
        # before signing and at most max_periods_long_ctr periods later
        seen_z = set()
        for n_id, node in tree.nodes.items():
            for(t_deliver, d, l, c), price_val in node.price_long_contract.items():
                
                for t_sign in self.T:
                    z_nodes = self.z_nodes_at(t_sign)
                    for node_id in z_nodes:
                        key = (t_sign, t_deliver, d, l, c, node_id)
                        if key in seen_z:
                            continue
                        if t_sign > t_deliver or self.T_idx.get(t_deliver) - self.T_idx.get(t_sign) > self.max_periods_long_ctr:
                            continue

                        self.z_contract[key] = m.addVar(lb = 0.0, name=f'z[{t_sign},{t_deliver},{d},{l},{c},{node_id}]')
                        seen_z.add(key)
        
        # For every (delivery period, product, location, contract type, operational node):
        # the signed contracts that must be delivered there. A short contract delivers in one
        # period, a long contract in every period of its duration.
        self.active_z_in_opr_nodes = collections.defaultdict(list)
        active_z_keys_in_opr_nodes =collections.defaultdict(list) # same as above but with the z keys, used for the z bounds
        for key, z_var in self.z_contract.items():
            t_sign, t_del, d, l, c, n_sign = key
            for act_t in self._delivery_periods(t=t_del, c=c):
                if act_t is None:                      # window runs off the horizon
                    continue
                for node_id in self.descendants_at(n_sign, act_t):
                    self.active_z_in_opr_nodes[(act_t, d, l, c, node_id)].append(z_var)
                    active_z_keys_in_opr_nodes[(act_t, d, l, c, node_id)].append(key)

        # Same, but grouped for the contract capacity constraint: per short contract type, and
        # for tranche 3 the long contracts are added, because they share the tranche 3 demand
        self.active_z_in_opr_nodes_capacity = collections.defaultdict(list)
        active_z_keys_in_opr_nodes_capacity = collections.defaultdict(list)
        for (t_del, d, l, c, n_sign), z_vars in self.active_z_in_opr_nodes.items():
            if c in self.contract_duration.keys():
                continue  # long contracts are capped together with tranche 3 below, not standalone

            extra_z_vars = list(z_vars)
            extra_keys = list(active_z_keys_in_opr_nodes[(t_del, d, l, c, n_sign)])
            if c == 3:  # Tranche additional where blockcontracts overlap
                for tr_c in self.contract_duration.keys():
                    long_z_vars = self.active_z_in_opr_nodes.get((t_del, d, l, tr_c, n_sign), [])
                    extra_z_vars.extend(long_z_vars)
                    extra_keys.extend(active_z_keys_in_opr_nodes.get((t_del, d, l, tr_c, n_sign), []))

            self.active_z_in_opr_nodes_capacity[(t_del, d, l, c, n_sign)] = extra_z_vars
            active_z_keys_in_opr_nodes_capacity[(t_del, d, l, c, n_sign)] = extra_keys

        #bounds for the z_vars as in the Nested Benders model:
        #the minimum demand over the delivery nodes, tightened by the milk based bound.
        #In this model the bounds are computed but not set on the z variables; the signed
        #volume is limited by the contract capacity constraint in add_contraints instead.
        volume_bounds = self.compute_z_sign_ub()
        bounds = {}
        for (t_del, d, l, c, oper_node_id), keys in active_z_keys_in_opr_nodes_capacity.items():
            max_volume = tree.nodes[oper_node_id].demand_path.get((t_del, d, l, c))
            if max_volume is None:
                continue
            for key in keys:
                cur = bounds.get(key)
                bounds[key] = max_volume if cur is None else min(cur, max_volume)

        # Short contracts: delivered and unmet volume in every node that delivers the contract
        for (t_sign, t_del, d, l, c, n_sign), z_var in self.z_contract.items():
            if c in self.contract_duration.keys():
                continue
            for oper_node_id in self.descendants_at(n_sign, t_del):
                key = (t_sign, t_del, d, l, c, n_sign, oper_node_id)
                self.x_sale_contract[key] = m.addVar(lb=0.0, name=f'xsalecontract[{t_sign},{t_del},{d},{l},{c},{n_sign},{oper_node_id}]')
                self.u_contract[key] = m.addVar(lb=0.0, name=f'u_contract[{t_sign},{t_del},{d},{l},{c},{n_sign},{oper_node_id}]')

        # Long contracts: delivered and unmet volume per period and node, for all long
        # contracts of a type that are active in that period together
        for (t,d,l,c,n_id) in self.active_z_in_opr_nodes.keys():
            if n_id == 0:
                continue
            if c in self.contract_duration.keys():
                self.x_sale_long_contract[(t,d,l,c,n_id)] = m.addVar(lb = 0.0, name=f'x_longcontract[{t},{d},{l},{c},{n_id}]')
                self.u_long_contract[(t,d,l,c,n_id)] = m.addVar(lb = 0.0, name=f'u_longcontract[{t},{d},{l},{c},{n_id}]')

        # Unmet fixed demand (only with fix_relaxed)
        if self.fix_relax:
            for t in self.T:
                for d in self.D:
                    for l in self.L:
                        for n_id in self.nodes_at(t):
                            if n_id == 0:
                                continue
                            tr = 1
                            key = (t,d,l,tr,n_id)
                            self.var_fix_relax[key] = m.addVar(lb = 0.0, name=f"relax[{t},{d},{l},{tr},{n_id}]")

        # tupledicts allow fast selection of variables by (part of) their key
        self.y = gp.tupledict(self.y)
        if self.soft_capacity:
            self.r_overload = gp.tupledict(self.r_overload)
        self.x_supply = gp.tupledict(self.x_supply)
        self.x_sale = gp.tupledict(self.x_sale)
        self.x_buy = gp.tupledict(self.x_buy)
        self.x_trans = gp.tupledict(self.x_trans)
        self.z_contract = gp.tupledict(self.z_contract)
        self.x_sale_contract = gp.tupledict(self.x_sale_contract)
        self.u_contract = gp.tupledict(self.u_contract)
        self.var_fix_relax = gp.tupledict(self.var_fix_relax)

        m.update()

        log.info(f"  Variables: y={len(self.y)}, x_supply={len(self.x_supply)}, "
             f"x_sale={len(self.x_sale)}, x_buy={len(self.x_buy)}, "
             f"x_trans={len(self.x_trans)}, "
             f"z_contract={len(self.z_contract)}, x_sale_contract={len(self.x_sale_contract)}, "
             f"u_contract={len(self.u_contract)}, x_ext_add={len(self.x_ext_supply_add)}")

    def add_objective(self):
        """
        Maximise the expected profit: revenues from sales and contracts minus production,
        transport and purchase costs and penalties. Every term is weighted by the
        probability of the node in which it occurs.
        """
        print(f'Add objective...')
        m = self.m
        tree= self.tree
        obj = gp.LinExpr()

        #x_sale: revenue at the node's price. Spot sales (tranche 2) are scaled by the spot
        # market factor; the sunk tranche (4) costs a penalty, except for Milk_Permeate (free)
        for (t,d,l,tr,n_id), var in self.x_sale.items():
            price = tree.nodes[n_id].price_path.get((t,d,l,tr))
            if tr == 2:
                price = price * self.spot_market_factor
            elif tr == 4:
                price = -self.sunk_penalty
                if d =='Milk_Permeate':
                    price = 0
            if price:
                obj += tree.nodes[n_id].prob() * price * var

        #y production: cost per unit produced on the machine
        for (t, i, r, l, n_id), var in self.y.items():
            cost = self.p_prod.get(r, 0.0)
            if cost:
                obj -= tree.nodes[n_id].prob() * cost * var

        #x_transport: transport cost per unit
        for (t, d, l_from, l_to, n_id), var in self.x_trans.items():
            cost = self.c_transport.get((d,l_from,l_to), 0.0)
            if cost:
                obj -= tree.nodes[n_id].prob() * cost * var

        ##x_buy: purchase cost
        for (t, d, l, tr, n_id), var in self.x_buy.items():
            price = self.p_buy.get((t,d,tr), 0.0)
            if price:
                obj -= tree.nodes[n_id].prob() * price * var

        #x_external buy: penalty per unit of extra external raw milk
        if self.include_external_buy:
            for (t,d,l,n_id), var in self.x_ext_supply_add.items():
                obj -= tree.nodes[n_id].prob() * self.ext_buy_penalty * var

        #soft capacity relaxation: penalty per unit of machine overload
        if self.soft_capacity:
            for (t, r, n_id), var in self.r_overload.items():
                cost = self.r_penalty.get(r, 0.0)
                if cost:
                    obj -= tree.nodes[n_id].prob() * cost * var

        #relax fixed demand: unmet fixed demand costs rel_penalty times its price
        if self.fix_relax:
            for (t,d,l,tr,n_id), var in self.var_fix_relax.items():
                price = tree.nodes[n_id].price_path.get((t,d,l,tr), 0.0)
                if self.rel_penalty and price:
                    fix_unmet_penalty = self.rel_penalty * price
                    obj -= tree.nodes[n_id].prob() * fix_unmet_penalty * var

        #x_sale short contracts: revenue at the price agreed in the signing node,
        # weighted by the probability of the delivering node
        for (t_sign, t_del, d, l, c, n_sign, n_id), var in self.x_sale_contract.items():
            price = tree.nodes[n_sign].price_contract.get((t_sign, t_del, d, l, c))
            if price:
                obj += tree.nodes[n_id].prob() * price * var * self.contract_importance

        # u_contract short: penalty for signed volume that is not delivered
        for (t_sign, t_del, d, l, c, n_sign, n_id), var in self.u_contract.items():
            penalty = tree.nodes[n_sign].penalty_contract.get((t_sign, t_del, d, l, c))
            if penalty:
                obj -= tree.nodes[n_id].prob() * penalty * var * self.contract_importance

        #x_long contract: revenue at the long contract price of the delivering node
        for (t_del, d ,l ,tr ,n_id), var in self.x_sale_long_contract.items():
            price = tree.nodes[n_id].price_long_contract.get((t_del, d, l, tr))
            if price:
                obj += tree.nodes[n_id].prob() * price * var * self.contract_importance

        #u_ long contract: penalty for long contract volume that is not delivered
        for (t_del, d, l, tr, n_id), var in self.u_long_contract.items():
            penalty = tree.nodes[n_id].penalty_long_contract.get((t_del, d, l, tr))
            if penalty:
                obj -= tree.nodes[n_id].prob() * penalty * var * self.contract_importance

        m.setObjective(obj, gp.GRB.MAXIMIZE)
        m.update()

    def preprocess_variables(self):
        """
        Build lookup tables used by the constraints: the recipes that produce or consume a
        product at a location, the products of each recipe, and the production variables
        per (period, machine, node).
        """
        print('Pre-process variables...')
        self.recipes_out_by_loc_prod = collections.defaultdict(list)
        self.recipes_in_by_loc_prod = collections.defaultdict(list)
        self.recipe_out_products = collections.defaultdict(list)
        self.recipe_in_products = collections.defaultdict(list)

        for recipe in self.map_recipes.values():
            if not recipe.is_active:
                continue
            for d_out in set(recipe.out_flow_IDS):
                self.recipes_out_by_loc_prod[(recipe.location_ID, d_out)].append((recipe.operation_ID, recipe.machine_ID))
                self.recipe_out_products[(recipe.operation_ID, recipe.machine_ID)].append(d_out)
            for d_in in set(recipe.in_flow_IDS):
                self.recipes_in_by_loc_prod[(recipe.location_ID, d_in)].append((recipe.operation_ID, recipe.machine_ID))
                self.recipe_in_products[(recipe.operation_ID, recipe.machine_ID)].append(d_in)

        self.y_vars_by_trn = collections.defaultdict(list)
        for (t,i,r,l,n_id), var in self.y.items():
            self.y_vars_by_trn[(t,r,n_id)].append((i, var))
    
    def add_contraints(self):
        """
        Add all constraints, per period and node: machine capacity, raw milk supply, raw milk
        and product flow balances, sales limits per tranche, purchase limits, contract
        balances (delivered + unmet = signed) and the contract capacity.
        """
        print(f'Adding contraints....')
        self.preprocess_variables()
        m = self.m
        tree = self.tree

        #capacity constraints: the machine time used by all recipes (volume divided by the
        # production rate) may not exceed the capacity, plus the overload with soft_capacity
        for t in self.T:
            for r in self.R:
                machine = self.map_machines.get(r)
                if machine is None:
                    continue
                l = machine.location_ID
                cap_val = self.cap.get((t,r,l))
                if cap_val is None:
                    continue
                for n_id in self.nodes_at(t):
                    relevant_y_vars = self.y_vars_by_trn.get((t,r,n_id), [])
                    var_overl = self.r_overload.get((t,r,n_id)) if self.soft_capacity else None
                    if not relevant_y_vars and var_overl is None:
                        continue
                    lhs = gp.LinExpr()
                    if var_overl is not None:
                        lhs -= var_overl
                    for i, var in relevant_y_vars:
                        z = self.z_rate.get((i,r), 1.0)
                        lhs += (1.0/ z) * var
                    m.addConstr(lhs <= cap_val, name=f'cap[{t},{r},{l},{n_id}]')

        #Milk supply push: all raw milk that is supplied in the node must be taken in;
        # the milk taken in equals the available supply plus any extra external milk
        self.milk_supply_cstr = {}
        for (t, m_id, a, n_id), var in self.x_supply.items(): #check whether the NET_EXT_SUP is included in these constraints
            node = tree.nodes[n_id]
            avail = node.supply_path.get((t, m_id, a), 0.0)
            avail_ext = node.ext_supply_path.get((t, m_id, a), 0.0)
            supply = avail + avail_ext
            ext_var = self.x_ext_supply_add.get((t, m_id, a, n_id), 0.0)

            key = (t, m_id, a, n_id)
            self.milk_supply_cstr[key] = m.addConstr(var - ext_var == supply, name=f'supply_total[{t},{m_id},{a},{n_id}]')

        #Raw milk balances per location: supply + transport in - transport out - sales
        # - milk used by the recipes = 0
        rm_balances = collections.defaultdict(gp.LinExpr)
        for (t, m_id, l, n_id), var in self.x_supply.items():
            loc = self.map_locations.get(l)
            if loc and loc.is_supply:
                rm_balances[(t, m_id, l, n_id)] += var

        for (t, d, l_from, l_to, n_id), var in self.x_trans.items():
            if d in self.M:
                rm_balances[(t, d, l_to, n_id)] += var
                rm_balances[(t, d, l_from, n_id)] -= var

        for (t, d, l, tr, n_id), var in self.x_sale.items():
            if d in self.M:
                rm_balances[(t, d, l, n_id)] -= var

        for (t, i, r, l, n_id), var in self.y.items():
            for d_in in self.recipe_in_products.get((i,r), []):
                if d_in in self.M:
                    alpha = self.alpha_in.get((t,d_in,i,r), 0.0)
                    rm_balances[(t,d_in, l, n_id)] -= alpha * var

        for (t, m_id, l, n_id), lhs in rm_balances.items():
            if lhs.size() > 0:
                m.addConstr(lhs == 0.0, name=f'balance_rm[{t},{m_id},{l},{n_id}]')

        #Flow balance constraints for all other products, per location:
        # production + purchases + transport in - transport out - sales - contract deliveries
        # - use as input of other recipes = 0
        balance_flow = collections.defaultdict(gp.LinExpr)
        for (t, d, l_from, l_to, n_id), var in self.x_trans.items():
            balance_flow[(t, d, l_to, n_id)] += var
            balance_flow[(t, d, l_from, n_id)] -= var

        for (t, d, l, tr, n_id), var in self.x_buy.items():
            balance_flow[(t, d, l, n_id)] += var

        for (t, d, l, tr, n_id), var in self.x_sale.items():
            balance_flow[(t, d, l, n_id)] -= var

        for (t_sign, t_del, d, l, c, n_sign, n_id), var in self.x_sale_contract.items():
            balance_flow[(t_del, d, l, n_id)] -= var

        for (t, d, l, c, n_id), var in self.x_sale_long_contract.items():
            balance_flow[(t, d, l, n_id)] -= var

        for (t, i, r, l, n_id), var in self.y.items():
            for d_out in self.recipe_out_products.get((i,r), []):
                if d_out not in self.M:
                    alpha = self.alpha_out.get((t, d_out, i, r), 0.0)
                    balance_flow[(t, d_out, l, n_id)] += alpha * var
            for d_in in self.recipe_in_products.get((i,r), []):
                if d_in not in self.M:
                    alpha = self.alpha_in.get((t, d_in, i, r), 0.0)
                    balance_flow[(t, d_in, l, n_id)] -= alpha * var

        for (t, d, l, n_id), lhs in balance_flow.items():
            if d in self.M:
                continue
            if lhs.size() > 0:
                m.addConstr(lhs== 0.0, name=f'balance[{t},{d},{l},{n_id}]')

        #sale constraints per tranche:
        # 1 (fixed): sales equal the demand (minus the unmet part with fix_relaxed)
        # 2 (spot): sales up to the demand
        # 4 (sunk): sales up to the demand for the by-products (or all products with
        #           include_sunk); otherwise not allowed
        set_products = set()
        for (t, d, l, tr, n_id), var in self.x_sale.items():
            node = tree.nodes[n_id]
            s_demand = node.demand_path.get((t,d,l,tr), 0.0)

            fixed_relaxed_var = self.var_fix_relax.get((t,d,l,tr,n_id), 0.0)
            if tr == 1:
                m.addConstr(var == s_demand - fixed_relaxed_var, name=f'fix_sale[{t},{d},{l},{tr},{n_id}]')
            elif tr == 2 and self.spot_market_factor != 0.0:
                m.addConstr(var <= s_demand, name=f'spot_sale[{t},{d},{l},{tr},{n_id}]')
            elif tr == 4:
                if self.include_sunk or d in ['Milk_Permeate', 'Raw_Milk_Sales_Flex', 'Cream_Sales_Flex']:
                    set_products.add(d)
                    m.addConstr(var <= s_demand, name=f'sale_ub[{t},{d},{l},{tr},{n_id}]')
                else:
                    m.addConstr(var <= 0, name=f'sale_ub[{t},{d},{l},{tr},{n_id}]')

        #buying constraints: total purchases of a product over all locations between the
        # minimum and maximum purchase volume
        for t in self.T:
            for d in self.D:
                for tr in self.TR:
                    b_min = self.b_min.get((t, d, tr), 0.0)
                    b_max = self.b_max.get((t,d,tr), 0.0) + self.epsilon
                    for n_id in self.nodes_at(t):
                        v_vars = [self.x_buy[(t,d,l,tr,n_id)] for l in self.L if (t,d,l,tr,n_id) in self.x_buy]

                        if v_vars:
                            m.addConstr(gp.quicksum(v_vars) <= b_max, name=f'buy_ub[{t},{d},{tr},{n_id}]')
                            m.addConstr(gp.quicksum(v_vars) >= b_min, name=f'buy_lb[{t},{d},{tr},{n_id}]')

        #short contract balance: in every delivering node, delivered + unmet = signed volume
        for (t_sign, t_del, d, l, c, n_sign, n_id), x_ctr in self.x_sale_contract.items():
            u_ctr = self.u_contract[(t_sign, t_del, d, l, c, n_sign, n_id)]
            z_var = self.z_contract[(t_sign, t_del, d, l, c, n_sign)]
            m.addConstr(u_ctr + x_ctr == z_var, name=f'short_ctr_balance[{t_sign},{t_del},{d},{l},{c},{n_sign},{n_id}]')

        #long contract balance: per period and node, delivered + unmet = total volume of
        # the long contracts of this type that are active in that period
        for (t_del, d, l, c, n_id), z_vars in self.active_z_in_opr_nodes.items():
            if c not in self.contract_duration.keys():
                continue
            else:
                z_long_ctrs = gp.quicksum(z_vars)
                u_long_ctr = self.u_long_contract.get((t_del, d, l, c, n_id))
                x_long_ctr = self.x_sale_long_contract.get((t_del, d, l, c, n_id))
                m.addConstr(u_long_ctr + x_long_ctr == z_long_ctrs, name=f'long_ctr_balance[{t_del},{d},{l},{c},{n_id}]')

        #Maximum volume sold: the total signed contract volume that is active in a period and
        # node (short contracts, plus long contracts for tranche 3) may not exceed the demand
        # of that tranche in the node
        added_ctr_keys = set()
        for (t_del, d, l, c, n_id), z_vars in self.active_z_in_opr_nodes_capacity.items():
            z_sum = gp.quicksum(z_vars)
            node = tree.nodes.get(n_id)
            max_volume = node.demand_path.get((t_del, d, l, c))
            if max_volume is None:
                print(f'{(t_del, d, l, c, n_id)} should been added but z_sum is None')
                continue

            # the rhs is the demand only; the Nested Benders model also caps it by the
            # remaining milk and cream

            m.addConstr(z_sum <= max_volume, name=f'contract_cap[{t_del},{d},{l},{c},{n_id}]')

        m.update()

    def build(self, model_name: str = 'MS-Gurobi'):
        """Create the Gurobi model: index sets, parameters, variables, constraints and objective."""
        log.info(f"Building model {model_name}...")
        self.m = gp.Model(model_name)
        self.m.Params.OutputFlag = 0

        self.build_index_sets()
        self.build_parameters()

        self.add_variables()
        self.add_contraints()
        self.add_objective()

        return self        

    def solve(self):
        """
        Solve the model and return the Gurobi status code. If the model is infeasible, an
        irreducible infeasible subsystem (IIS) is written to an .ilp file for inspection.
        For another status the model is solved again without dual reductions, to find out
        whether it is infeasible or unbounded.
        """
        if self.m is None:
            raise RuntimeError("Call build() before solve().")
        self.m.optimize()
    
        status = self.m.Status
        if status == GRB.OPTIMAL:
            status = status
        elif status == GRB.INFEASIBLE:
            log.error("Model is infeasible.")
            self.m.computeIIS()
            self.m.write("infeasible.ilp")
            log.error("   IIS written to infeasible.ilp")
        elif status == GRB.UNBOUNDED:
            log.error("Model is unbounded.")
        else:
            log.warning(f"Solver status: {status}")
            self.m.setParam('DualReductions', 0)
            self.m.optimize()

            # Nu de status definitief is, pas computeIIS toe als het echt Infeasible is
            if self.m.status == gp.GRB.INFEASIBLE:
                print("Model is Infeasible (Status 3). Genereren van .ilp bestand...")
                self.m.computeIIS()
                self.m.write("infeasible_model.ilp")
            elif self.m.status == gp.GRB.UNBOUNDED:
                print("Model is Unbounded (Status 5). Controleer of de variabelen correcte bounds hebben.")
        return status

    def get_solution(self):
        """
        Return the solution as a dict {variable group: {key: value}}. Only values above
        epsilon are kept, except for z_contract, which contains every key (0 if not signed).
        Prints a message when the sunk tranche is used for a product that is not a by-product.
        """
        m = self.m
        results = {"y": {},  "x_supply": {},  "x_sale": {}, "x_buy": {},
                    "x_trans": {},"slack_shortage": {},"z_contract": {},"x_sale_contract": {},
                    "u_contract": {}, 'r_overload': {}, "x_external_supply": {}, 'fix_relaxed': {},
                    'x_sale_contract_long': {}, 'u_contract_long': {}
                }
        
        for key,var in self.y.items():
            if var.X > self.epsilon:
                results['y'][key] = var.X
        for (t,d,l,tr,n_id), var in self.x_sale.items():
            if var.X > self.epsilon:
                results['x_sale'][(t, d, l, tr, n_id)] = var.X
                if tr == 4 and d not in ['Raw_Milk_Sales_Flex', 'Cream_Sales_Flex', 'Milk_Permeate']:
                    print(f'sunk used for {d} with value: {var.X}')
        for key, var in self.x_supply.items():
            if var.X > self.epsilon:
                results['x_supply'][key] = var.X
        for key, var in self.x_buy.items():
            if var.X > self.epsilon:
                results['x_buy'][key] = var.X
        for key, var in self.x_trans.items():
            if var.X > self.epsilon:
                results['x_trans'][key] = var.X
        for key, var in self.x_sale_contract.items():
            if var.X > self.epsilon:
                results['x_sale_contract'][key] = var.X
        for key, var in self.u_contract.items():
            if var.X > self.epsilon:
                results['u_contract'][key] = var.X
        for key, var in self.x_sale_long_contract.items():
            if var.X > self.epsilon:
                results['x_sale_contract_long'][key] = var.X
        for key, var in self.u_long_contract.items():
            if var.X > self.epsilon:
                results['u_contract_long'][key] = var.X
        if self.include_external_buy:
            for key, var in self.x_ext_supply_add.items():
                if var.X > self.epsilon:
                    results['x_external_supply'][key] = var.X
        if self.soft_capacity:
            for key, var in self.r_overload.items():
                if var.X > self.epsilon:
                    results['r_overload'][key] = var.X
        if self.fix_relax:
            for key, var in self.var_fix_relax.items():
                if var.X > self.epsilon:
                    results['fix_relaxed'][key] = var.X
        for (t_sign, t_del, d, l, c, n_id), var in self.z_contract.items():
            if var.X > self.epsilon:
                results['z_contract'][(t_sign, t_del, d, l, c, n_id)] = var.X
            else:
                results['z_contract'][(t_sign, t_del, d, l, c, n_id)] = 0

        return results          
        
# Example run: build one scenario tree, solve the extensive form directly with Gurobi and
# print and plot statistics of the solution.
if __name__ == "__main__":
    print("Running forwards model ")
    # 1. Load the data from the Excel files 
    loader = Data_loader(cfg.MASTER_DATA,
            cfg.PLAN_PARAMETERS,
            cfg.TRANSPORT_ROUTES,
            cfg.SCENARIO,
            has_scenario=True)

    list_products  = loader.load_products()
    list_recipes   = loader.load_recipes(products=list_products)
    list_machines  = loader.load_machines(list_recipes=list_recipes)
    list_locations = loader.load_locations(list_machines=list_machines)
    
    map_products  = loader.list_to_hashmap(list_products)
    map_recipes   = loader.list_to_hashmap(list_recipes)
    map_machines  = loader.list_to_hashmap(list_machines)
    map_locations = loader.list_to_hashmap(list_locations)
    mapping_map   = loader.mapping_bom_operation
    
    loader.load_capacity(map_machines)
    loader.load_demand_price(map_products)
    loader.load_supply(map_products)
    loader.transparancy_check(list_locations = list_locations, list_machines = list_machines, list_products = list_products, list_recipes = list_recipes)
    loader.load_bom_values(map_recipes)

    # 2. Products that can be sold through contracts
    set_contract_products = set()

    for product in list_products:
        demand_price = product.demand_price

        if not demand_price:
            continue

        for key in demand_price.keys():
            t, loc, tr = key
            if tr in [2,4,6]:
                set_contract_products.add(product.ID)
                break

    print(f'Number of product-tranche combinations: {len(set_contract_products)}')

    # 3. Model settings
    include_bigM = True #
    soft_capacity = False #
    include_slacks = False #
    include_sunk = True #
    include_bor_penalty = False
    include_fixed_var = True
    include_external_buy = True

    #Uncertainty
    include_price_uncertainty = True
    unc_scenario = True

    # for gurobi model stages 1,2,3,4 with keeping 3 children per node -> OOM error
    stage_periods = []
    keep_stage = [100]
    ms_stage = []

    #contract parameters
    contract_duration = {5:6, 7:12}
    long_premium = {5: 100, 7: 150}
    price_beta = 200
    max_periods_long_ctr = 12
    max_periods_shrt_ctr = 12

    gurobi_routes, route_costs = loader.load_routes(list_locations, list_products)

    loader.volume_milk_factor()
    milk_ratios = loader.df_avg_comp

    # 4. Historical data and the uncertainty models for supply, demand and prices
    supply_path = cfg.SUPPLY_HISTORY
    demand_path = cfg.DEMAND_HISTORY
    price_path = cfg.PRICE_HISTORY

    uncertainty_data_loader = Data_loader_unc(supply_path=supply_path, demand_path=demand_path, price_path=price_path, filter_IQR=False, filter_specific=True)

    price0_hist = {}

    # Initialiseer met de dictionaries uit de loader
    tree_scen_generator = ScenarioTreeScenarios(df_fe=uncertainty_data_loader.df_errors, df_obs_fe=uncertainty_data_loader.df_supply_horizons, df_forecasted_values=uncertainty_data_loader.supply_data,
                                                price_obs_fe= uncertainty_data_loader.df_price_horizons, contract_duration=contract_duration, price_beta=price_beta, long_premium=long_premium, include_price_uncertainty=include_price_uncertainty)
    # observed supply forecast errors of the first forecast horizon per country (passed to the scenario model)
    e0_hist = {}
    for country in ['NET', 'GER', 'BEL']:
        e0_hist[country] = tree_scen_generator.df_obs_fe[country].iloc[:,0].to_numpy()

    period_set = set()
    for machine in map_machines.values():
        if machine.active and machine.capacity:
            period_set.update(machine.capacity.keys())
    sorted_dates = list(sorted(period_set))

    # 5. Fit the scenario models and build the scenario tree
    supply_specs, demand_specs, price_specs = tree_scen_generator.build_dataframe_forall_param(target_products=set_contract_products, dates=sorted_dates, supply_obs=e0_hist, price_obs={},target_countries=['NET', 'GER', 'BEL'], map_products=map_products, map_locations=map_locations)

    tree = tree_scen_generator.build_scenario_fan(supply_specs=supply_specs, demand_specs=demand_specs, price_specs=price_specs, dates=sorted_dates,
                                                stage_periods=ms_stage, n_scenarios=2000, scen_keep=100, unc_scenario = unc_scenario, keep_stage=keep_stage)
    
    print(f'Number of nodes in tree: {len(tree.nodes)}')
    
    print(f'Number of nodes in the tree: {len(tree.nodes)}')
    # 6. Build and solve the extensive form
    model = FORWARDS_nested(map_products=map_products, map_recipes=map_recipes, map_machines=map_machines, map_locations=map_locations, gurobi_routes=gurobi_routes, route_costs=route_costs,
                            scenario_tree=tree, contract_duration=contract_duration, mapping_map=mapping_map, include_bigM=include_bigM, soft_capacity=soft_capacity, include_slacks=include_slacks,
                            include_sunk=include_sunk, fix_relaxed=include_fixed_var, include_external_buy=include_external_buy,
                            max_periods_long_ctr=max_periods_long_ctr, max_periods_shrt_ctr=max_periods_shrt_ctr,
                            component_factors=milk_ratios)

    model.build()
    model.solve()
    results = model.get_solution()

    # 7. Statistics and plots of the solution
    stat_comp = Multi_stage_computer(results, model, component_factors=milk_ratios)
    stat_comp.get_objective_breakdown()

    #df loaders
    #Use one [milk, cream, product] for visualising the signed demand in the desired output
    df_contracts = stat_comp.load_contract_signings()
    demand_full_fillment = stat_comp.get_demand_fulfillment()
    trade_off = stat_comp.get_hedge_vs_spot_tradeoff()
    print(trade_off)
    print(demand_full_fillment)
    
    units = ['milk', 'cream', 'product']
    units = ['milk']
    for unit in units:
        stat_comp.plot_contract_volume_bar(df_contracts, date(2026,5,1), volume_unit=unit)
        stat_comp.plot_hedging_heatmap(df_contracts, volume_unit=unit)
        stat_comp.get_total_signed_volume(df_contracts, volume_unit=unit)
        stat_comp.plot_demand_fulfillment(demand_full_fillment, volume_unit=unit)

    stat_comp.get_expected_unmet_fixed_demand()
    stat_comp.plot_machine_occupancy_heatmap()
    stat_comp.plot_profit_cvar(alpha = 0.95)
    stat_comp.operational_statistics()
    stat_comp.plot_machine_occupancy_product_group()

    

