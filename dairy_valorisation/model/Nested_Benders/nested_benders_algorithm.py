"""
nested_benders_algorithm.py

The multi-stage stochastic milk valorisation model (the same model as extensive_gurobi_model.py),
solved with nested Benders decomposition.

Every node of the scenario tree gets its own Gurobi model with the operational decisions of the
node's periods and the contract decisions (z) signed in the node. A node is linked to its parent
through the contracts signed in its ancestors: their values (the trial values of the forward pass)
enter the right-hand sides of the node's contract constraints. Every child is represented in its
parent by a variable theta, bounded by optimality cuts.

One iteration of solve():
- forward pass: solve the node models stage by stage, passing the contract decisions down; the
  expected profit of this policy is a lower bound (the problem is a maximisation);
- backward pass: from the last stage up, derive an optimality cut for every child from the duals
  of its linking constraints and add it to the parent;
- the root model without the trust region gives an upper bound.
A trust region around the root contract decisions can be used to stabilise the first iterations,
and cuts that are inactive for a long time are removed.
"""

import logging
import collections
from typing import Optional
import gurobipy as gp
from gurobipy import GRB
import time as time
import numpy as np
import pandas as pd
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor

from dairy_valorisation.objects.ScenarioTreeStructure import ScenarioTreeStructure
from dairy_valorisation.model.Nested_Benders.extensive_gurobi_model import FORWARDS_nested
from dairy_valorisation.data_loader.data_loader import Data_loader
from Uncertainty_analysis.data_loader import Data_loader_unc
from Uncertainty_analysis.scenario_tree import ScenarioTreeScenarios
from dairy_valorisation import config as cfg

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

class NestedBendersFORWARDS:
    """
    The FORWARDS model as one Gurobi model per scenario tree node, solved with nested Benders
    decomposition.

    Typical use: model = NestedBendersFORWARDS(...); model.build(); model.solve(...);
    model.get_solution()

    The parameters are the same as for FORWARDS_nested (extensive_gurobi_model.py), with these
    differences:
    include_sunk : not used; tranche 4 (sunk) sales are allowed for every product, at the sunk
        penalty (Milk_Permeate free), while FORWARDS_nested allows them only for the by-products.
    tol_abs, tol_rel, max_iter : stored, but not used; solve() has its own arguments.
    mapping_map, production_rate, prod_costs, include_bigM, include_slacks, incl_rm_penalty,
    demand_interval, set_prod_loc_tr : not used.

    Main attributes after build():
    node_model : {node_id: Gurobi model}
    node_vars  : {node_id: {variable group: {key without node_id: variable}}}
    z_var      : {node_id: {(t_sign, t_del, d, l, c, n_sign): contract variable}}
    theta_var  : {node_id: {child_id: variable for the expected profit of the child}}
    link_registry : {node_id: list of linking constraints and cuts whose right-hand side depends on
        contract decisions of ancestors (see set_linking_cstr_entry)}
    """
    def __init__(self, map_products: dict, map_recipes: dict, map_machines: dict, map_locations: dict,
                     gurobi_routes: gp.tuplelist, route_costs: dict, scenario_tree: ScenarioTreeStructure,
                     mapping_map: dict = None, production_rate: Optional[dict] = None, prod_costs: Optional[dict] = None, include_bigM: bool = False, soft_capacity: bool = False,
                     include_slacks: bool = False, include_sunk: bool = False, fix_relaxed: bool = False,
                     include_external_buy: bool = True, incl_rm_penalty: bool = False, incl_bor_penalty: bool = False,
                     set_prod_loc_tr: Optional[set] = None, demand_interval: float = 0.10, contract_duration: dict = {5:6, 6:9},
                     max_periods_long_ctr: int = 6, max_periods_shrt_ctr:int = 6,
                     tol_abs: float = 1e3, tol_rel: float = 1e-4, max_iter: int = 50, spot_market_factor: float = 1.0,
                     component_factors: Optional[dict] = None):

        # node models and their variables
        self.node_model: dict = {}
        self.node_vars: dict = collections.defaultdict(dict)
        # contract (z) keys owned by every node; needed because every node has its own model
        self.active_z_keys: dict = collections.defaultdict(set)
        self.z_var: dict = collections.defaultdict(dict)
        self.theta_var: dict = collections.defaultdict(dict)
        self.link_registry: dict = collections.defaultdict(list)
        self.cut_log: dict = collections.defaultdict(lambda: collections.defaultdict(list))
        self.active_z_in_opr_nodes: dict = collections.defaultdict(lambda: collections.defaultdict(list))
        self.active_z_in_opr_nodes_capacity: dict = collections.defaultdict(lambda: collections.defaultdict(list))
        self.optimality_cuts: dict = collections.defaultdict(list)

        self.trial_z: dict = {}
        self.history: list = []

        # forward pass solution of the iteration with the best lower bound
        self.best_solution: Optional[dict] = None
        self.best_obj: Optional[float] = None
        self.best_iter: Optional[int] = None

        self.tol_abs = tol_abs
        self.tol_rel = tol_rel
        self.max_iter = max_iter

        #Dicts for actual indices and variables
        self.map_products   = map_products
        self.map_recipes    = map_recipes
        self.map_machines   = map_machines
        self.map_locations  = map_locations
        self.mapping_map = mapping_map
        self.gurobi_routes  = gurobi_routes
        self.route_costs    = route_costs

        #Duration of types of contracts tranche -> duration
        self.contract_duration = contract_duration
        self.tree = scenario_tree
        # product -> {(component, t): avg factor}, used for the milk-based z_var upper bounds
        self.component_factors = component_factors if component_factors is not None else {}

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

        # Tolerance 
        self.epsilon = 1e-6
        # Penalty set for unmet demand of signed contracts when not defined
        self.penalty = 1e5
        # Penalty set for unmet demand in fixed tranche
        self.rel_penalty = 1e4
        # Penalty set for using the sunk
        self.sunk_penalty = 1e4
        # Used to ensure first fillen tranche 2 before 3
        self.bigM = 0.5
        # Ext buy penalty
        self.ext_buy_penalty = 1e4
        #Spot market price factor
        self.spot_market_factor = spot_market_factor # assum the predicted prices are the spot market prices
        self.max_periods_shrt_ctr = max_periods_shrt_ctr
        self.max_periods_long_ctr = max_periods_long_ctr
        self.contract_importance = 1

        # index sets
        self.T  = []   # time periods (sorted dates)
        self.D  = []   # all active product IDs
        self.M  = []   # raw-milk product IDs  (subset of D)
        self.I  = []   # active recipe IDs
        self.R  = []   # active machine IDs
        self.L  = []   # active location IDs
        self.S = []    # active supply location IDS (subset L)
        self.TR = []   # tranches [1 = fixed, 2 = reducable, 3 = additional, 4 = sunk]
        self.A  = []   # supply areas (= unique supply location IDs)  
        self.Arc = []  # transport arcs (product, from_l, to_l)

        # Parameter dicts (supply_O, s_max and p_sale are not used)
        self.supply_O = {}   # O_(t,m,a,w)
        self.s_max        = {}   # s^max_(t,d,l,tr)
        self.b_min        = {}   # b^min_(t,d,tr)
        self.b_max        = {}   # b^max_(t,d,tr)
        self.p_sale       = {}   # p^sale_(t,d,l,tr,w)
        self.p_buy        = {}   # p^buy_(t,d,tr)
        self.p_prod       = {}   # p^prod_(r)
        self.cap          = {}   # c^resource_(t,r,l)
        self.z_rate       = {}   # z^rate_(i,r)          
        self.alpha_in     = {}   # α^in_(t,d,i,r)
        self.alpha_out    = {}   # α^out_(t,d,i,r)
        self.c_transport  = {}   # c^transport_(d,l,l')
        self.r_penalty    = {}   # r^penalty_(r)

        # Decision variable dicts (not used: the variables are stored per node in node_vars,
        # the contract variables in z_var)
        self.y        = {}   # y_(t,i,r,l,w)
        self.x_supply = {}   # x^supply_(t,m,a,w)
        self.x_ext_supply_add = {} #x^extsupply (t,m,a,w)
        self.x_sale   = {}   # x^sale_(t,d,l,tr,w)
        self.x_buy    = {}   # x^buy_(t,d,l,tr,w)
        self.x_trans  = {}   # x^trans_(t,d,l,l',w)
        if soft_capacity:
            self.r_overload = {} # r_(t,r,w) - machine capacity overload variable dict
        self.b    = {}   # b_(t,d,l)
        self.slack_surplus = {} # slack_surplus_(t,d,l,w)
        self.slack_shortage = {} # slack_shortage_(t,d,l,w)
        self.var_fix_relax = {} # var_fix_relax_(t,)

        # contract decisions (not used either)
        self.z_contract       = {}   # z_(t_sign,t_deliver,d,c)              — volume signed
        self.x_sale_contract  = {}   # x^sale,contract_(t_sign,t_deliver,d,l,c)  — volume delivered
        self.u_contract       = {}   # u_(t_deliver,d,c)                     — unmet contract volume
        self.x_sale_long_contract = {}
        self.u_long_contract  = {}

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

        period_set = set()
        for machine in self.map_machines.values():
            if machine.active and machine.capacity:
                period_set.update(machine.capacity.keys())

        self.T = sorted(period_set)
    
        self.T_idx = {t: idx for idx, t in enumerate(self.T)}
        self.idx_T = {idx: t for idx, t in enumerate(self.T)}
    
        max_node_end = max(n.end_h for n in self.tree.nodes.values())
        if max_node_end > len(self.T):
            raise ValueError(
                f"Tree stage index {max_node_end} exceeds len(self.T)={len(self.T)}; "
                "tree and model period indexing are out of sync."
            )
    
        # supply areas A, plus the external area SU_NET_EXT
        area_set = set()
        for p in self.map_products.values():
            if p.is_active and p.is_supply and p.supply:
                for (date, loc_id) in p.supply.keys():
                    area_set.add(loc_id)
        self.A = sorted(area_set)
        self.A.append('SU_NET_EXT')
    
        self.Arc = list(self.gurobi_routes)

        # periods of the operational variables per node; the root is excluded since it only
        # contains contract decisions
        self._nodes_at_period = collections.defaultdict(list)
        self._period_at_nodes = collections.defaultdict(set)
        for n in self.tree.nodes.values():
            if n.parent is None:
                continue
            for t_idx in range(n.start_h, n.end_h):
                self._nodes_at_period[self.idx_T[t_idx]].append(n.node_id)
                self._period_at_nodes[n.node_id].add(self.idx_T[t_idx])


        # periods in which every node signs contracts: the contract variables lag the operational
        # variables by one period, so the first period of a node is signed in its parent, and the
        # root signs the first period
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

        self.recipe_out_products = collections.defaultdict(list)
        self.recipe_in_products = collections.defaultdict(list)
        for recipe in self.map_recipes.values():
            if not recipe.is_active:
                continue
            for d_out in set(recipe.out_flow_IDS):
                self.recipe_out_products[(recipe.operation_ID, recipe.machine_ID)].append(d_out)
            for d_in in set(recipe.in_flow_IDS):
                self.recipe_in_products[(recipe.operation_ID, recipe.machine_ID)].append(d_in)
    
        # contract signing periods and short contract types, from the short contract prices of the nodes
        self.T_sign = set()
        self.C = set()
        for node in self.tree.nodes.values():
            for key in node.price_contract.keys():
                t_sign, _, _, _, c = key
                self.T_sign.add(t_sign)
                self.C.add(c)
        self.T_sign = sorted(self.T_sign)

        self.N = self.tree.nodes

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

        # _desc_at[(node, t)]: the operational nodes in period t that lie below the node (or are the
        # node itself); a contract signed in a node is delivered in these nodes.
        # NOTE: the first loop below does nothing
        self._desc_at = collections.defaultdict(list)
        for n_id, node in self.tree.nodes.items():
            cur = node
            while cur is not None:
                for t in self.periods_at(n_id) if n_id != 0 else []:
                    pass
                cur = cur.parent

        for n_id, node in self.tree.nodes.items():
            if node.parent is None:
                continue
            for t in self.periods_at(n_id):
                anc = node
                while anc is not None:
                    self._desc_at[(anc.node_id, t)].append(n_id)
                    anc = anc.parent

        self.stage_n_ids = collections.defaultdict(list)
        stages = set()
        for n_id, node in self.tree.nodes.items():
            stage = node.stage
            self.stage_n_ids[stage].append(n_id)
            stages.add(stage)

        self.sorted_stage = list(sorted(stages))

    
        log.info(
            f"  |T|={len(self.T)}, |D|={len(self.D)}, |M|={len(self.M)}, "
            f"|I|={len(self.I)}, |R|={len(self.R)}, |L|={len(self.L)}, "
            f"|TR|={len(self.TR)}, |A|={len(self.A)}, |Arc|={len(self.Arc)}, "
            f"|C|={len(self.C)}, |N|={len(self.N)}"
        )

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


    def _delivery_window(self, t_deliver, c):
        """
        (start_idx, end_idx) of periods this contract type covers, as tree-period indices. Not used.
        """
        start_idx = self.T_idx[t_deliver]
        duration = self.contract_duration.get(c, 1)   # short contracts: 1-period window
        end_idx = min(len(self.T), start_idx + duration)
        return start_idx, end_idx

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

    def node_depth(self, n_id):
        """Number of edges between node n_id and the root."""
        depth, cur = 0, self.tree.nodes[n_id]
        while cur.parent is not None:
            depth += 1
            cur = cur.parent
        return depth

    def build_parameters(self):    
        """
        Fill the parameters that are the same in every node: purchase bounds and prices, machine
        capacities and overload penalties, production rates and costs, recipe input/output factors
        (bills of material) and transport costs. Scenario data (supply, demand, prices, contract
        prices) is read from the tree nodes where it is needed.
        """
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
    
        for machine in self.map_machines.values():
            self.r_penalty[machine.ID] = min(machine.penalty_above, 1e6)
            if machine.ID == 'NET_BOR_Evaporator' and self.incl_bor_penalty:
                self.r_penalty[machine.ID] = 1e6
            if not machine.active or not machine.capacity:
                continue
            for date, cap_val in machine.capacity.items():
                self.cap[(date, machine.ID, machine.location_ID)] = cap_val
    
        for recipe in self.map_recipes.values():
            if not recipe.is_active:
                continue
            if recipe.production_rate is not None:
                self.z_rate[(recipe.operation_ID, recipe.machine_ID)] = recipe.production_rate
    
        for recipe in self.map_recipes.values():
            if not recipe.is_active:
                continue
            if recipe.production_cost is not None:
                self.p_prod[recipe.machine_ID] = recipe.production_cost
            else:
                log.warning(f"[A6] Recipe {recipe.operation_ID} has no production_cost — cost set to 0 for ({recipe.machine_ID}).")
    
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
    
        for (d, from_l, to_l), cost in self.route_costs.items():
            self.c_transport[(d, from_l, to_l)] = cost

    def build(self):
        """Build the index sets, the parameters and all node models."""
        log.info(f'Building the Nested Benders node models')
        self.build_index_sets()
        self.build_parameters()
        self.build_all_node_models()
        print(f'Build {len(self.node_model)} node problems (owned z-keys: {sum(len(v) for v in self.active_z_keys.values())})')

        return self

    def bfs_order(self):
        """Node IDs in breadth-first order, starting at the root."""
        order = []
        queue = collections.deque([self.tree.root])
        while queue:
            node = queue.popleft()
            order.append(node.node_id)
            queue.extend(node.children)
        return list(order)        

    def build_all_node_models(self):
        """
        Create one Gurobi model (with its own single-thread environment) per node and add the
        variables, theta variables, contract variables, constraints and objectives.
        """
        self.envs = {}
        for n_id in self.tree.nodes:
            env = gp.Env(empty=True)
            env.setParam("OutputFlag", 0)
            env.setParam("Threads", 1)
            env.start()
            self.envs[n_id] = env

            m = gp.Model(name=f'node[{n_id}]', env=env)
            m.Params.OutputFlag = 0
            m.Params.FeasibilityTol = 1e-6
            m.Params.OptimalityTol = 1e-6
            m.Params.Method = 1
            m.Params.DualReductions = 0
            m.Params.InfUnbdInfo = 1

            self.node_model[n_id] = m
            _ = self.node_vars[n_id]

        for n_id, node in self.tree.nodes.items():
            self.add_local_vars(n_id, node)

        print(f'Defining Master problem properties')
        self.build_theta_vars()
        self.build_z_contract_vars()
        self.build_active_variables()

        print(f'Add local constraints')
        for n_id, node in self.tree.nodes.items():
            self.add_local_constraints(n_id=n_id, node=node)

        print(f'Add contract linking constraints')
        for n_id, node in self.tree.nodes.items():
            self.add_contract_linking_constraints(n_id=n_id, node=node)

        print(f'Add node objective')
        for n_id, node in self.tree.nodes.items():
            self.set_node_objective(n_id=n_id, node=node)

        self.set_theta_ub()

        for m in self.node_model.values():
            m.update()

        print(f'constructed all node models')

    def add_local_vars(self, n_id, node):
        """
        Create the operational variables of one node for its own periods: production (y), capacity
        overload, raw milk supply and extra external milk, sales per tranche (1, 2, 4), purchases,
        transport and unmet fixed demand. The root has no periods and so no operational variables.
        """
        m = self.node_model[n_id]
        x_vars = self.node_vars[n_id]
        periods = self.periods_at(n_id)

        x_vars['y'] = {}
        for recipe in self.map_recipes.values():
            if not recipe.is_active or recipe.machine_ID not in self.R or recipe.location_ID not in self.L:
                continue
            for t in periods:
                key = (t, recipe.operation_ID, recipe.machine_ID, recipe.location_ID)
                x_vars['y'][key] = m.addVar(lb=0.0, name=f"y[{t},{recipe.operation_ID},{recipe.machine_ID},{recipe.location_ID},{n_id}]")

        x_vars['r_overload'] = {}
        if self.soft_capacity:
            for machine in self.map_machines.values():
                for t in periods:
                    x_vars['r_overload'][(t, machine.ID)] = m.addVar(lb=0.0, name=f"r_overload[{t},{machine.ID},{n_id}]")

        x_vars['x_supply'] = {}
        x_vars['x_ext_supply_add'] = {}
        for t in periods:
            for m_id in self.M:
                for a in self.A:
                    supply = node.supply_path.get((t, m_id, a), 0.0)
                    ext_supply = node.ext_supply_path.get((t, m_id, a), 0.0)
                    if supply <= 0.0 and ext_supply <= 0.0:
                        continue
                    key = (t, m_id, a)
                    x_vars['x_supply'][key] = m.addVar(lb=0.0, ub=supply + ext_supply, name=f"xsupply[{t},{m_id},{a},{n_id}]")
                    if self.include_external_buy and a in ('SU_NET_EXT', 'SU_GER', 'SU_BEL'):
                        x_vars['x_ext_supply_add'][key] = m.addVar(lb=0.0, ub=100000, name=f"x_ext_add[{t},{m_id},{a},{n_id}]")

        x_vars['x_sale'] = {}
        tr_1_keys = set()
        for (t, d, l, tr), demand in node.demand_path.items():
            if tr in (1, 2, 4):
                x_vars['x_sale'][(t, d, l, tr)] = m.addVar(lb=0.0, ub=demand, name=f"x_sale[{t},{d},{l},{tr},{n_id}]")
                if tr == 1:
                    tr_1_keys.add((t,d,l,tr))

        x_vars['x_buy'] = {}
        for t in periods:
            for d in self.D:
                for l in self.L:
                    loc = self.map_locations.get(l)
                    if not loc.is_supply:
                        continue
                    for tr in self.TR:
                        ub = self.b_max.get((t, d, tr), 0.0)
                        if not ub:
                            continue
                        x_vars['x_buy'][(t, d, l, tr)] = m.addVar(lb=0.0, ub=ub, name=f"x_buy[{t},{d},{l},{tr},{n_id}]")

        x_vars['x_trans'] = {}
        for (d, l_from, l_to) in self.Arc:
            if l_from not in self.L or l_to not in self.L or d not in self.D:
                continue
            for t in periods:
                x_vars['x_trans'][(t, d, l_from, l_to)] = m.addVar(lb=0.0, name=f"x_trans[{t},{d},{l_from},{l_to},{n_id}]")

        x_vars['var_fix_relax'] = {}
        if self.fix_relax:
            for (t,d,l,tr) in tr_1_keys:
                x_vars['var_fix_relax'][(t, d, l, 1)] = m.addVar(lb=0.0, name=f"relax[{t},{d},{l},1,{n_id}]")

    def build_theta_vars(self):
        """
        Create a theta variable in every node for each of its children: the child's expected profit.
        """
        for n_id, node in self.tree.nodes.items():
            if not node.children:
                continue
            m = self.node_model[n_id]
            for child in node.children:
                self.theta_var[n_id][child.node_id] = m.addVar(lb=-GRB.INFINITY, ub = 1e12, name=f'theta[{n_id}->{child.node_id}]')

    def compute_z_sign_ub(self):
        """
        Upper bound on the volume of each contract variable, based on the raw milk and cream that
        are left after the fixed demand (tranche 1) has been met.

        For every (period, node) the remaining raw milk and cream are computed (cream: 12.5% of the
        milk plus the cream that can be bought); for every contract the bound is the largest product
        volume that can be made from them, over all its delivery periods and delivering nodes.

        Returns {(t_sign, t_del, d, l, c, n_sign): maximum volume}. Also stores self.remaining_milk
        and self.remaining_cr, keyed by (period, node).
        """
        tree = self.tree
        remaining_milk = collections.defaultdict(float)
        remaining_cr = collections.defaultdict(float)

        # compute the fixed demand volume to calculate the remaining supply
        for n_id, node in tree.nodes.items():
            for (t,m_id,a), supply in node.supply_path.items():
                remaining_milk[(t, n_id)] += supply
                remaining_cr[(t, n_id)] += supply * 0.125
            for (t,m_id,a), ext_supply in node.ext_supply_path.items():
                remaining_milk[(t, n_id)] += ext_supply
                remaining_cr[(t, n_id)] += ext_supply * 0.125

            for (t,d,l,tr), demand in node.demand_path.items():
                if tr == 1:
                    avg_milk_factor = self.component_factors.get(d, {}).get(('Raw_Milk', t), 0.0) * 0.975 # min 2.5% due to fluctuations in the avg_milk factor hence more milk
                    avg_cr_factor = self.component_factors.get(d, {}).get(('Cream', t), 0.0)
                    remaining_milk[(t, n_id)] -= demand * avg_milk_factor
                    remaining_cr[(t, n_id)] -= demand * avg_cr_factor

            for (t, d, tr), buy in self.b_max.items():
                if d == 'Cream' and tr == 1:
                    remaining_cr[(t, n_id)] += buy 
        
        self.remaining_milk = remaining_milk
        self.remaining_cr = remaining_cr 

        # max volume of product d that can be made from the remaining milk, max over all (t_deliver, n_id) of the z_var
        volume_bounds = {}
        for keys in self.z_var.values():
            for key in keys:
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


    def build_z_contract_vars(self):
        """
        Create the contract variables (z) and their bounds.

        Short contracts are created in the node that signs them (see z_nodes_at) for every short
        contract price of that node, long contracts for every signing period up to
        max_periods_long_ctr before delivery. Every z key is linked to the operational nodes that
        deliver it (active_z_in_opr_nodes). Then the contract capacity rows are prepared
        (active_z_in_own_node_capacity) and the upper bound of each z variable is set to the
        smallest demand over its delivery nodes, tightened by the milk based bound of
        compute_z_sign_ub.
        """
        # first period of the last stage (computed, but not used)
        leave = self.tree.get_leaves()[0]
        periods_in_leave = sorted(set(t for t, m_id, a in leave.supply_path.keys()))
        leaf_start_idx = self.T_idx[periods_in_leave[0]]

        #Create and add short contract options to the model
        seen = set()
        for n_id, node in self.tree.nodes.items():
            m = self.node_model[n_id]

            for (t_sign, t_del, d, l, c), price_val in node.price_contract.items():
                if t_sign > t_del or self.T_idx.get(t_del) - self.T_idx.get(t_sign) > self.max_periods_shrt_ctr:
                    continue

                z_nodes = self.z_nodes_at(t=t_sign)
                if n_id not in z_nodes:
                    continue
                key = (t_sign, t_del, d, l, c, n_id)

                self.z_var[n_id][key] = m.addVar(lb=0.0, name=f'z[{t_sign},{t_del},{d},{l},{c},{n_id}]')
                self.active_z_keys[n_id].add(key)
                seen.add(key)

        #Create and add block contract options to the model
        seen_z = set()
        for n_id, node in self.tree.nodes.items():
            for (t_deliver, d, l, c), price_val in node.price_long_contract.items():
                for t_sign in self.T:
                    if t_sign > t_deliver or self.T_idx.get(t_deliver) - self.T_idx.get(t_sign) > self.max_periods_long_ctr: # or t_sign > periods_in_leave[0]:
                        continue
                    z_nodes = self.z_nodes_at(t_sign)
                    for node_id in z_nodes:
                        key = (t_sign, t_deliver, d, l, c, node_id)
                        if key in seen_z:
                            continue
                        m = self.node_model[node_id]
                        self.z_var[node_id][key] = m.addVar(lb=0.0, name=f'z[{t_sign},{t_deliver},{d},{l},{c},{node_id}]')
                        self.active_z_keys[node_id].add(key)
                        seen_z.add(key)

        volume_bounds = self.compute_z_sign_ub()

        #link the z_var keys to the operational nodes they will deliver
        for n_id, keys in self.active_z_keys.items():
            for key in keys:
                t_sign, t_del, d, l, c, n_sign = key
                for act_t in self._delivery_periods(t=t_del, c=c):
                    if act_t is None:
                        continue
                    for oper_node_id in self.descendants_at(n_sign, act_t):
                        self.active_z_in_opr_nodes[oper_node_id][(act_t, d, l, c)].append(key)

        # contract capacity: per operational node and (t_del, d, l, c) of a short contract, the z keys
        # that share this demand; for tranche 3 also the long contracts that deliver in that period
        for oper_node_id, by_key in self.active_z_in_opr_nodes.items():
            for (t_del, d, l, c), keys in by_key.items():
                if c in self.contract_duration:
                    continue
                extra = list(keys)
                if c == 3:
                    for tr_c in self.contract_duration:
                        extra.extend(by_key.get((t_del, d, l, tr_c), []))
                self.active_z_in_opr_nodes_capacity[oper_node_id][(t_del, d, l, c)] = extra

        # contract capacity rows per signing node: the volume signed in the node and its ancestors may
        # not exceed the demand, capped at 1.5 times the volume the remaining milk and cream allow
        self.active_z_in_own_node_capacity = collections.defaultdict(dict)
        for oper_node_id, by_key in self.active_z_in_opr_nodes_capacity.items():
            node = self.tree.nodes.get(oper_node_id)
            for (t_del, d, l, c), keys in by_key.items():
                max_volume = node.demand_path.get((t_del, d, l, c))

                if max_volume is None:
                    continue

                remaining_milk = self.remaining_milk.get((t_del, oper_node_id))
                remaining_cr = self.remaining_cr.get((t_del, oper_node_id))
                milk_factor = self.component_factors.get(d, {}).get(('Raw_Milk', t_del), 1e-6)
                cr_factor = self.component_factors.get(d, {}).get(('Cream', t_del), 1e-6)
                max_vol_milk = 1.5 * remaining_milk / milk_factor if milk_factor > 1e-4 else float('inf')
                max_vol_cr = 1.5 * remaining_cr / cr_factor if cr_factor > 1e-4 else float('inf')
                max_volume = max(min(max_volume, max_vol_milk, max_vol_cr), 0.0)

                list_node_ids = {k[5] for k in keys}
                for parent in list_node_ids:
                    h_value = self.node_depth(parent)
                    sub = {k for k in keys if self.node_depth(k[5]) <= h_value}
                    entry = self.active_z_in_own_node_capacity[parent].get((t_del, d, l, c))
                    if entry is None:
                        self.active_z_in_own_node_capacity[parent][(t_del, d, l, c)] = {'keys': sub, 'rhs': max_volume}
                    else:
                        entry['rhs'] = min(entry['rhs'], max_volume)

        #set bounds for the z_vars as the maximum volume that can be sold within the delivery period
        bounds = {}
        for oper_node_id, by_key in self.active_z_in_opr_nodes_capacity.items():
            node = self.tree.nodes[oper_node_id]
            for (t_del, d, l, c), keys in by_key.items():
                max_volume = node.demand_path.get((t_del, d, l, c))
                if max_volume is None:
                    continue
                for key in keys:
                    cur = bounds.get(key)
                    bounds[key] = max_volume if cur is None else min(cur, max_volume)

        self.z_bounds = {}
        for node_id, keys in self.active_z_keys.items():
            for key in keys:
                t_sign, t_del, d, l, c, n_id = key
                ub = bounds.get(key)
                if ub is not None:
                    # milk-based bound only tightens the demand-based bound
                    ub_fin = min(ub, volume_bounds.get(key, ub))
                    self.z_var[node_id][key].UB = max(0.0, ub_fin)
                    self.z_bounds[key] = ub_fin
                else:
                    print(f'z_var is added to the model but has UB 0.0 so should be ommitted: {key}')
                    self.z_var[node_id][key].UB = 0.0
                    self.z_bounds[key] = 0.0


        
    def build_active_variables(self):
        """
        Create the delivered and unmet volume variables of the contracts in the delivering nodes:
        per short contract key in every node that delivers it, and per (period, product, location,
        type) for the long contracts.
        """
        #define the met/unmet demand variables for short contracts
        for n_id, keys in self.active_z_keys.items():
            for key in list(keys):
                t_sign, t_del, d, l, c, n_sign = key
                if c in self.contract_duration:
                    continue
                for operational_node_id in self.descendants_at(n_sign=n_sign, t=t_del):
                    m = self.node_model[operational_node_id]
                    x_vars = self.node_vars[operational_node_id]
                    #set default otherwise no dictionary to store the variables
                    x_vars.setdefault('x_sale_contract', {})
                    x_vars.setdefault('u_contract', {})
                    
                    ub = self.z_bounds[key]
                    x_vars['x_sale_contract'][key] = m.addVar(lb=0.0, ub=ub,name=f"xsalecontract[{t_sign},{t_del},{d},{l},{c},{n_sign},{operational_node_id}]")
                    x_vars['u_contract'][key] = m.addVar(lb=0.0, ub=ub, name=f"u_contract[{t_sign},{t_del},{d},{l},{c},{n_sign},{operational_node_id}]")

        #define the met/unmet demand variables for long contracts
        for operational_node_id, by_key in self.active_z_in_opr_nodes.items():
            if operational_node_id == 0:
                continue
            x_vars = self.node_vars[operational_node_id]
            x_vars.setdefault('x_sale_long_contract', {})
            x_vars.setdefault('u_long_contract', {})
            m = self.node_model[operational_node_id]
            for (t,d,l,c) in by_key.keys():
                if c not in self.contract_duration:
                    continue
                key = (t,d,l,c)
                x_vars['x_sale_long_contract'][key] = m.addVar(lb=0.0, name=f"x_longcontract[{t},{d},{l},{c},{operational_node_id}]")
                x_vars['u_long_contract'][key] = m.addVar(lb=0.0, name=f"u_longcontract[{t},{d},{l},{c},{operational_node_id}]")

    def add_local_constraints(self, n_id, node):
        """
        Add the constraints that only involve the node's own variables: machine capacity, raw milk
        supply, raw milk and product flow balances, sales per tranche and purchase limits.
        """
        m = self.node_model[n_id]
        x_vars = self.node_vars[n_id]
        periods = self.periods_at(n_id=n_id)

        y_by_tr = collections.defaultdict(list)
        for (t, i, r, l), var in x_vars['y'].items():
            y_by_tr[(t,r)].append((i, var))

        #capacity constraints
        for t in periods:
            for r in self.R:
                machine = self.map_machines.get(r)
                if machine is None:
                    continue

                l = machine.location_ID
                cap_val = self.cap.get((t,r,l))
                if cap_val is None:
                    continue

                relevant_y_vars = y_by_tr.get((t,r), [])
                var_overl = x_vars['r_overload'].get((t, r)) if self.soft_capacity else None
                if not relevant_y_vars and var_overl is None:
                    continue

                lhs = gp.LinExpr()
                if var_overl is not None:
                    lhs -= var_overl
                for i, var in relevant_y_vars:
                    z = self.z_rate.get((i,r), 1.0)
                    lhs += (1.0/ z) * var
                m.addConstr(lhs <= cap_val, name=f'cap[{t},{r},{l},{n_id}]')

        # milk supply: all raw milk supplied in the node is taken in (supply variable minus the
        # extra external milk equals the available supply)
        for (t, m_id, a), var in x_vars['x_supply'].items():
            avail = node.supply_path.get((t, m_id, a), 0.0)
            avail_ext = node.ext_supply_path.get((t, m_id, a), 0.0)
            ext_var = x_vars['x_ext_supply_add'].get((t, m_id, a), 0.0)
            m.addConstr(var - ext_var == avail + avail_ext, name=f"supply_total[{t},{m_id},{a},{n_id}]")

        #Raw milk balances
        rm_balances = collections.defaultdict(gp.LinExpr)
        for (t, m_id, a), var in x_vars['x_supply'].items():
            loc = self.map_locations.get(a)
            if loc and loc.is_supply:
                rm_balances[(t, m_id, a)] += var

        for (t, d, l_from, l_to), var in x_vars['x_trans'].items():
            if d in self.M:
                rm_balances[(t, d, l_to)] += var
                rm_balances[(t, d, l_from)] -= var

        for (t, d, l, tr), var in x_vars['x_sale'].items():
            if d in self.M:
                rm_balances[(t, d, l)] -= var

        for (t, i, r, l), var in x_vars['y'].items():
            for d_in in self.recipe_in_products.get((i, r), []):
                if d_in in self.M:
                    alpha = self.alpha_in.get((t, d_in, i, r), 0.0)
                    rm_balances[(t, d_in, l)] -= alpha * var

        for (t, m_id, l), lhs in rm_balances.items():
            if lhs.size() > 0:
                m.addConstr(lhs == 0.0, name=f"balance_rm[{t},{m_id},{l},{n_id}]")

        #Flow balance constraints
        balance_flow = collections.defaultdict(gp.LinExpr)
        for (t, d, l_from, l_to), var in x_vars['x_trans'].items():
            balance_flow[(t, d, l_to)] += var
            balance_flow[(t, d, l_from)] -= var

        for (t, d, l, tr), var in x_vars['x_buy'].items():
            balance_flow[(t, d, l)] += var

        for (t, d, l, tr), var in x_vars['x_sale'].items():
            balance_flow[(t, d, l)] -= var

        for (t_sign, t_del, d, l, c, n_sign), var in x_vars.get('x_sale_contract', {}).items():
            balance_flow[(t_del, d, l)] -= var

        for (t, d, l, c), var in x_vars.get('x_sale_long_contract', {}).items():
            balance_flow[(t, d, l)] -= var

        for (t, i, r, l), var in x_vars['y'].items():
            for d_out in self.recipe_out_products.get((i, r), []):
                if d_out not in self.M:
                    alpha = self.alpha_out.get((t, d_out, i, r), 0.0)
                    balance_flow[(t, d_out, l)] += alpha * var
            for d_in in self.recipe_in_products.get((i, r), []):
                if d_in not in self.M:
                    alpha = self.alpha_in.get((t, d_in, i, r), 0.0)
                    balance_flow[(t, d_in, l)] -= alpha * var

        for (t, d, l), lhs in balance_flow.items():
            if d in self.M:
                continue
            if lhs.size() > 0:
                m.addConstr(lhs == 0.0, name=f"balance[{t},{d},{l},{n_id}]")

        # sales: tranche 1 equals the demand (minus the unmet part with fix_relaxed), tranche 4 up to
        # the demand for every product (include_sunk is not used)
        for (t, d, l, tr), var in x_vars['x_sale'].items():
            s_demand = node.demand_path.get((t, d, l, tr), 0.0)
            fixed_relaxed_var = x_vars['var_fix_relax'].get((t, d, l, tr), 0.0)
            if tr == 1:
                m.addConstr(var == s_demand - fixed_relaxed_var, name=f"fix_sale[{t},{d},{l},{tr},{n_id}]")
            elif tr == 4:
                m.addConstr(var <= s_demand, name=f"sale_ub[{t},{d},{l},{tr},{n_id}]")

        #buying constraints
        for t in periods:
            for d in self.D:
                for tr in self.TR:
                    b_min = self.b_min.get((t, d, tr), 0.0)
                    b_max = self.b_max.get((t, d, tr), 0.0) + self.epsilon
                    v_vars = [x_vars['x_buy'][(t, d, l, tr)] for l in self.L if (t, d, l, tr) in x_vars['x_buy']]

                    if v_vars:
                        m.addConstr(gp.quicksum(v_vars) <= b_max, name=f"buy_ub[{t},{d},{tr},{n_id}]")
                        m.addConstr(gp.quicksum(v_vars) >= b_min, name=f"buy_lb[{t},{d},{tr},{n_id}]")          

    def set_linking_cstr_entry(self, n_id, constr, base_const, passthrough_terms, is_cut: bool = False):
            """
            Register a constraint of node n_id whose right-hand side depends on contract decisions
            made in ancestors: rhs = base_const + sum(coef * trial value of z) over
            passthrough_terms [(z key, coef)]. is_cut marks optimality cuts, which may be removed
            later.
            """
            self.link_registry[n_id].append({'constr': constr, 'base_const': base_const,
                'terms': list(passthrough_terms), 'iter_unused': 0, 'is_cut': is_cut})
    
    def add_contract_linking_constraints(self, n_id, node):
        """
        Add the contract constraints of a node: delivered + unmet = signed volume for every short
        contract and for the long contracts per period, and the contract capacity (the signed volume
        of the node and its ancestors may not exceed the maximum volume). Contract variables of the
        node itself enter the left-hand side; those of ancestors are passed through the right-hand
        side.
        """
        m = self.node_model[n_id]
        x_vars = self.node_vars[n_id]

        #short contract balance: u_ctr + x_ctr == z_var 
        for key, x_ctr in x_vars.get('x_sale_contract', {}).items():
            t_sign, t_del, d, l, c, n_sign = key
            u_ctr = x_vars['u_contract'][key]
            lhs = gp.LinExpr()
            lhs += u_ctr + x_ctr
            z_vars_passed = []
            if n_sign == n_id:
                lhs -= self.z_var[n_id][key]
            else:
                z_vars_passed.append((key, 1.0))

            constr = m.addConstr(lhs == 0.0, name=f'short_ctr_balance[{t_sign},{t_del},{d},{l},{c},{n_sign},{n_id}]')
            self.set_linking_cstr_entry(n_id, constr, 0.0, z_vars_passed)

        #block contracts u_long_ctr + x_long_ctr == sum of z_vars delivering here
        for (t_del, d, l, c), keys in self.active_z_in_opr_nodes.get(n_id, {}).items():
            if c not in self.contract_duration:
                continue
            u_long = x_vars['u_long_contract'][(t_del, d, l, c)]
            x_long = x_vars['x_sale_long_contract'][(t_del, d, l, c)]
            lhs = gp.LinExpr()
            lhs += u_long + x_long
            z_vars_passed = []
            for key in keys:
                _, _, _, _, _, n_sign = key
                if n_sign == n_id:
                    lhs -= self.z_var[n_id][key]
                else:
                    z_vars_passed.append((key, 1.0))
            constr = m.addConstr(lhs == 0.0, name=f'long_ctr_balance[{t_del},{d},{l},{c},{n_id}]')
            self.set_linking_cstr_entry(n_id, constr, 0.0, z_vars_passed)

        #maximum volume sold per delivery period (short tranches, tranche 3 folded together with overlapping long contracts)
        for (t_del, d, l, c), entry in self.active_z_in_own_node_capacity.get(n_id, {}).items():
            max_volume = entry['rhs']
            lhs = gp.LinExpr()
            z_vars_passed = []
            for key in entry['keys']:
                if key[5] == n_id:
                    lhs += self.z_var[n_id][key]
                else:
                    z_vars_passed.append((key, -1.0))

            constr = m.addConstr(lhs <= max_volume, name=f'contract_cap[{t_del},{d},{l},{c},{n_id}]')
            self.set_linking_cstr_entry(n_id, constr, max_volume, z_vars_passed)
            

    def set_node_objective(self, n_id, node):
        """
        Objective of one node (maximise): its own revenues minus costs and penalties, unweighted by
        the node probability, plus the conditional-probability-weighted theta of every child.
        """
        m = self.node_model[n_id]
        x_vars = self.node_vars[n_id]
        obj = gp.LinExpr()

        #production costs
        for(t, i, r, l), var in x_vars['y'].items():
            cost = self.p_prod.get(r, 0.0)
            if cost:
                obj -= cost * var

        # sales revenue: spot sales (tranche 2) scaled by the spot market factor; tranche 4 costs the
        # sunk penalty, except Milk_Permeate
        for (t, d, l, tr), var in x_vars['x_sale'].items():
            price = node.price_path.get((t, d, l, tr))
            if tr == 2:
                price = price * self.spot_market_factor
            elif tr == 4:
                price = -self.sunk_penalty
                if d == 'Milk_Permeate':
                    price = 0
            if price:
                obj += price * var

        #transport costs
        for (t, d, l_from, l_to), var in x_vars['x_trans'].items():
            cost = self.c_transport.get((d, l_from, l_to))
            if cost:
                obj -= cost * var

        #buying costs
        for (t, d, l, tr), var in x_vars['x_buy'].items():
            price = self.p_buy.get((t,d,tr), 0.0)
            if price:
                obj -= price * var

        if self.include_external_buy:
            for (t, m_id, a), var in x_vars['x_ext_supply_add'].items():
                obj -= self.ext_buy_penalty * var

        if self.fix_relax:
            for (t, d, l, tr), var in x_vars['var_fix_relax'].items():
                if tr == 1:
                    price = node.price_path.get((t,d,l,1))
                    penalty = price * self.rel_penalty
                    obj -= penalty * var

        if self.soft_capacity:
            for (t,r), var in x_vars['r_overload'].items():
                cost = self.r_penalty.get(r)
                if cost:
                    obj -= cost * var

        for (t_sign, t_del, d, l, c, n_sign), var in x_vars.get('x_sale_contract', {}).items(): # needs to have a {} for the root
            price = self.tree.nodes[n_sign].price_contract.get((t_sign, t_del, d, l, c))
            if price:
                obj += price * var * self.contract_importance

        for (t_sign, t_del, d, l, c, n_sign), var in x_vars.get('u_contract', {}).items():
            penalty = self.tree.nodes[n_sign].penalty_contract.get((t_sign, t_del, d, l, c))
            if penalty:
                obj -= penalty * var * self.contract_importance

        for (t_del, d, l, c), var in x_vars.get('x_sale_long_contract', {}).items():
            price = node.price_long_contract.get((t_del, d, l, c))
            if price:
                obj += price * var * self.contract_importance

        for (t_del, d, l, c), var in x_vars.get('u_long_contract', {}).items():
            penalty = node.penalty_long_contract.get((t_del, d, l, c))
            if penalty:
                obj -= penalty * var * self.contract_importance

        # expected profit of the children (theta), weighted with their conditional probabilities
        for child in node.children:
            obj += child.cond_prob * self.theta_var[n_id][child.node_id]

        m.setObjective(obj, GRB.MAXIMIZE)

    # NOTE: this version is overridden by the second set_theta_ub below and is not used
    def set_theta_ub(self):
        """
        Upper bound on every theta: the fixed (tranche 1) revenue plus the remaining milk and cream
        valued at the best sales price per kg milk and per kg cream, summed over the subtree.
        """
        # theta UB per subtree: fixed tranche 1 revenue + remaining milk and cream valued at the highest valorisation product
        cr_share_milk = 0.125   # max of 12.5% BOM from any process milk -> cream (as in compute_z_sign_ub)
        factor_margin = 0.975   # min 2.5% due to fluctuations in the avg factors hence more product per kg milk/cream
        ub = {}
        for n_id in reversed(self.bfs_order()):
            m = self.node_model[n_id]
            m.update()
            node = self.tree.nodes[n_id]
            x_vars = self.node_vars[n_id]

            # fixed revenue: maximum tranche 1 volume times its price
            fixed_rev = 0.0
            for (t, d, l, tr), demand in node.demand_path.items():
                if tr == 1:
                    price = node.price_path.get((t, d, l, 1)) or 0.0
                    fixed_rev += max(price, 0.0) * demand

            # sale options in this node (spot tranche 2, short and long contracts), price = objective coefficient
            sale_options = [(t, d, var.Obj) for (t, d, l, tr), var in x_vars['x_sale'].items() if tr == 2]
            sale_options += [(t_del, d, var.Obj) for (_, t_del, d, _, _, _), var in x_vars.get('x_sale_contract', {}).items()]
            sale_options += [(t, d, var.Obj) for (t, d, _, _), var in x_vars.get('x_sale_long_contract', {}).items()]

            # highest price per kg milk / per kg cream per period, products without a milk or cream factor are ignored
            val_milk = collections.defaultdict(float)
            val_cr = collections.defaultdict(float)
            for t, d, price in sale_options:
                if price <= 0:
                    continue
                milk_factor = self.component_factors.get(d, {}).get(('Raw_Milk', t), 0.0)
                cr_factor = self.component_factors.get(d, {}).get(('Cream', t), 0.0)
                if milk_factor > 1e-4:
                    val_milk[t] = max(val_milk[t], price / (milk_factor * factor_margin))
                if cr_factor > 1e-4:
                    val_cr[t] = max(val_cr[t], price / (cr_factor * factor_margin))

            # remaining milk after tranche 1 at the best milk valorisation, cream (bought + from remaining milk) at the best cream valorisation
            local_ub = fixed_rev
            periods = self.periods_at(n_id) if node.parent is not None else []
            for t in periods:
                rem_milk = max(0.0, self.remaining_milk.get((t, n_id), 0.0))
                rem_cr = self.b_max.get((t, 'Cream', 1), 0.0) + cr_share_milk * rem_milk
                local_ub += rem_milk * val_milk[t] + rem_cr * val_cr[t]

            ub[n_id] = local_ub + sum(child.cond_prob * ub[child.node_id] for child in node.children)
            for child in node.children:
                self.theta_var[n_id][child.node_id].UB = min(ub[child.node_id], 1e12)


    def set_theta_ub(self):
        """
        Upper bound on every theta: the sum of positive objective coefficient times upper bound of
        the variables of the child, plus the bounds of its own children, summed over the subtree.
        This is the version that is used.
        """
        ub = {}
        for n_id in reversed(self.bfs_order()):
            m = self.node_model[n_id]
            m.update()
            theta_idx = {var.index for var in self.theta_var[n_id].values()}
            theta_ubs = sum(var.Obj * var.UB for var in m.getVars() if var.Obj > 0 and var.index not in theta_idx)
            node = self.tree.nodes[n_id]
            ub[n_id] = theta_ubs + sum(child.cond_prob * ub[child.node_id] for child in node.children)
            for child in node.children:
                self.theta_var[n_id][child.node_id].UB = min(ub[child.node_id], 1e12)

    def update_rhs(self, n_id):
        """
        Set the right-hand sides of the linking constraints and cuts of n_id from the current trial
        contract values.
        """
        for entry in self.link_registry.get(n_id, []):
            rhs = entry['base_const']
            for key, coef in entry['terms']:
                rhs += coef * self.trial_z.get(key, 0.0)
            entry['constr'].RHS = rhs

    def get_optimality_cut(self, n_id):
        """
        Optimality cut of node n_id for its parent, from the duals of its linking constraints and
        cuts. Returns ({z key: coefficient}, constant) such that theta <= constant + sum(coefficient
        * z) is valid for every value of the ancestors' contract decisions.
        """
        m = self.node_model[n_id]
        entries = self.link_registry.get(n_id, [])
        if not entries:
            return {}, m.ObjVal

        constrs = [e['constr'] for e in entries]
        pi = np.asarray(m.getAttr(GRB.Attr.Pi, constrs))
        rhs = np.asarray(m.getAttr(GRB.Attr.RHS, constrs))
        base = np.fromiter((e['base_const'] for e in entries), dtype=float, count=len(entries))

        adjustment = -pi @ (rhs - base)

        cut_terms = collections.defaultdict(float)
        for i in np.flatnonzero(pi):
            p = pi[i]
            for key, coef in entries[i]['terms']:
                cut_terms[key] += p * coef

        return dict(cut_terms), m.ObjVal + adjustment

    def add_optimality_cut(self, parent_id, child_id, cut_terms, cut_const, tag):
        """
        Add the cut theta[parent -> child] <= cut_const + sum(coef * z) to the parent. Contract
        variables of the parent itself enter the left-hand side; those of its ancestors are passed
        through the right-hand side (registered with set_linking_cstr_entry).
        """
        m = self.node_model[parent_id]
        coeffs = [1.0]
        cut_vars = [self.theta_var[parent_id][child_id]]
        passed_vars = []

        for key, coef in cut_terms.items():
            if key[5] == parent_id:
                coeffs.append(-coef)
                cut_vars.append(self.z_var[parent_id][key])
            else:
                passed_vars.append((key, coef))

        idx = len(self.cut_log[parent_id][child_id])
        constr = m.addLConstr(gp.LinExpr(coeffs, cut_vars), GRB.LESS_EQUAL, cut_const,
                              name=f'optimality_cut[{parent_id} -> {child_id},{tag},{idx}]')
        self.set_linking_cstr_entry(parent_id, constr, cut_const, passed_vars, is_cut=True)
        self.cut_log[parent_id][child_id].append(tag)

    def get_feasibility_cut(self, n_id):
        """
        Unfinished and not used: the loop over the Farkas duals does nothing and the method returns
        None. Feasibility of the node models relies on the relaxation variables (unmet fixed demand,
        unmet contract volume) instead of feasibility cuts.
        """
        m = self.node_model[n_id]
        cut_terms = collections.defaultdict(float)

        for entry in self.link_registry.get(n_id):
            constr = entry['constr']
            fd = constr.FarkasDual
            if fd == 0.0:
                continue
                
    def node_objective_value(self, n_id):
        """
        Objective value of node n_id without the theta terms of its children: the node's own profit.
        """
        node = self.tree.nodes[n_id]
        total = self.node_model[n_id].ObjVal
        for child in node.children:
            total -= child.cond_prob * self.theta_var[n_id][child.node_id].X

        return total

    def update_cut_ages(self, n_id):
        """
        Count, for every optimality cut of n_id, the number of consecutive iterations in which it
        was inactive.
        """
        cuts = [constr for constr in self.link_registry.get(n_id, []) if constr['is_cut']]
        m = self.node_model[n_id]
        constrs = [cut['constr'] for cut in cuts]
        slacks = m.getAttr(GRB.Attr.Slack, constrs)
        pis = m.getAttr(GRB.Attr.Pi, constrs)
        for cut, slack, pi in zip(cuts, slacks, pis):
            if slack > 1e-6 or pi == 0.0: #if slack is positive or dual is zero -> constraint is inactive
                cut['iter_unused'] += 1
            else:
                cut['iter_unused'] = 0

    def remove_cuts(self, n_id, max_age: int = 10):
        """
        Remove the optimality cuts of n_id that have been inactive for more than max_age iterations;
        returns the number removed.
        """
        # only optimality cuts may be removed, linking constraints are part of the model
        entries = self.link_registry.get(n_id, []).copy()
        m = self.node_model[n_id]
        n_removed = 0
        for cstr in entries:
            if cstr['is_cut'] and cstr['iter_unused'] > max_age:
                m.remove(cstr['constr'])
                self.link_registry[n_id].remove(cstr)
                n_removed += 1

        m.update()

        return n_removed

    def reset(self):
        """
        Remove all optimality cuts, restore the right-hand sides and the contract bounds, and clear
        the solution history, so the model can be solved again (e.g. with fixed first-stage
        contracts).
        """
        n_removed = 0
        for n_id, m in self.node_model.items():
            entries = self.link_registry.get(n_id, [])
            cuts = [entry['constr'] for entry in entries if entry['is_cut']]
            if cuts:
                m.remove(cuts)
                n_removed += len(cuts)
            self.link_registry[n_id] = [entry for entry in entries if not entry['is_cut']]

            for entry in self.link_registry[n_id]:
                entry['constr'].RHS = entry['base_const']
                entry['iter_unused'] = 0

            for key in self.active_z_keys.get(n_id, set()):
                z_var = self.z_var[n_id][key]
                z_var.LB = 0.0
                z_var.UB = max(0.0, self.z_bounds[key])

            m.update()
            m.reset()

        self.cut_log.clear()
        self.optimality_cuts.clear()
        self.trial_z = {}
        self.history = []
        self.best_solution = None
        self.best_obj = None
        self.best_iter = None

        print(f'Nested Benders algorithm reseted')

    def write_iis_report(self, n_id, tag: str = '', out_dir: str = 'iis_reports',
                         max_terms: int = 15, once_per_node: bool = True):
        """Compute the IIS of an infeasible node model, write the .ilp and a readable report."""
        if not hasattr(self, '_iis_written'):
            self._iis_written = set()
        if once_per_node and n_id in self._iis_written:
            return None
        self._iis_written.add(n_id)

        m = self.node_model[n_id]
        if m.Status not in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
            print(f'[IIS] node {n_id} has status {m.Status}, not infeasible, no IIS computed')
            return None

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = out / (f'node{n_id}_{tag}' if tag else f'node{n_id}')

        vars_ = m.getVars()
        lbs = m.getAttr(GRB.Attr.LB, vars_)
        ubs = m.getAttr(GRB.Attr.UB, vars_)
        crossed = [(v.VarName, lb, ub) for v, lb, ub in zip(vars_, lbs, ubs) if lb > ub]

        m.computeIIS()
        m.write(f'{stem}.ilp')

        constrs = m.getConstrs()
        iis_c = [c for c, flag in zip(constrs, m.getAttr(GRB.Attr.IISConstr, constrs)) if flag]
        iis_lb = m.getAttr(GRB.Attr.IISLB, vars_)
        iis_ub = m.getAttr(GRB.Attr.IISUB, vars_)
        iis_v = [(v, lb, ub, flb, fub) for v, lb, ub, flb, fub
                 in zip(vars_, lbs, ubs, iis_lb, iis_ub) if flb or fub]

        link = {e['constr'].ConstrName: e for e in self.link_registry.get(n_id, [])}
        sense = {'<': '<=', '>': '>=', '=': '=='}
        family = lambda name: name.split('[')[0]

        lines = [f'IIS report node {n_id} ({tag}), stage {self.tree.nodes[n_id].stage}',
                 f'{len(iis_c)} constraints and {len(iis_v)} bounds in the IIS', '']

        if crossed:
            lines.append(f'!! {len(crossed)} variables with LB > UB:')
            for name, lb, ub in crossed[:50]:
                lines.append(f'   {name}: LB={lb:.10g} > UB={ub:.10g} (diff {lb - ub:.3e})')
            lines.append('')

        lines.append('IIS members per family:')
        for fam, cnt in collections.Counter(family(c.ConstrName) for c in iis_c).most_common():
            lines.append(f'   constr {fam}: {cnt}')
        for fam, cnt in collections.Counter(family(v.VarName) for v, *_ in iis_v).most_common():
            lines.append(f'   bound  {fam}: {cnt}')
        lines.append('')

        lines.append('IIS constraints:')
        for c in iis_c:
            row = m.getRow(c)
            lines.append(f'-- {c.ConstrName}: {sense[c.Sense]} {c.RHS:.6g}')
            for j in range(min(row.size(), max_terms)):
                v = row.getVar(j)
                lines.append(f'     {row.getCoeff(j):+.6g} * {v.VarName}  [LB={v.LB:.6g}, UB={v.UB:.6g}]')
            if row.size() > max_terms:
                lines.append(f'     ... {row.size() - max_terms} more terms')
            entry = link.get(c.ConstrName)
            if entry is not None:
                lines.append(f'     linking row: base_const={entry["base_const"]:.6g}, is_cut={entry["is_cut"]}')
                contrib = sorted(((coef * self.trial_z.get(key, 0.0), key) for key, coef in entry['terms']),
                                 key=lambda x: abs(x[0]), reverse=True)
                for val, key in contrib[:max_terms]:
                    lines.append(f'       passed {key}: trial_z={self.trial_z.get(key, 0.0):.6g} -> {val:+.6g}')
                if len(contrib) > max_terms:
                    lines.append(f'       ... {len(contrib) - max_terms} more passed terms')

        lines.append('')
        lines.append('IIS bounds:')
        for v, lb, ub, flb, fub in iis_v:
            which = '+'.join(s for s, f in (('LB', flb), ('UB', fub)) if f)
            lines.append(f'   {v.VarName}: {which} in IIS  [LB={lb:.10g}, UB={ub:.10g}]')

        report_path = f'{stem}_report.txt'
        with open(report_path, 'w') as f:
            f.write('\n'.join(lines))
        print(f'[IIS] node {n_id}: {len(iis_c)} constrs, {len(iis_v)} bounds, '
              f'{len(crossed)} crossed bounds -> {report_path}')

        return {'constrs': [c.ConstrName for c in iis_c],
                'bounds': [v.VarName for v, *_ in iis_v],
                'crossed': crossed}

    def run_forward_pass_mc(self, n_id, iter_num):
        """
        Forward pass for one node: set the right-hand sides from the trial contract values, solve,
        store the node's contract decisions as trial values for its descendants, and return the
        node's probability-weighted own profit. Writes an IIS report and raises an error if the node
        is not optimal.
        """
        node = self.tree.nodes[n_id]
        self.update_rhs(n_id)
        m = self.node_model[n_id]
        m.optimize()

        if m.Status != GRB.OPTIMAL:
            print(f'Forward pass node {n_id} not optimal having status {m.Status}')
            self.write_iis_report(n_id, tag=f'fw_iter{iter_num}')

            raise(Warning(f'Forward pass node {n_id} is not optimal and has status {m.Status}'))
        
        self.update_cut_ages(n_id)

        for key in self.active_z_keys.get(n_id, {}):
            self.trial_z[key] = max(self.z_var[n_id][key].X, 0.0)
        lb = node.prob() * self.node_objective_value(n_id)

        return lb

    def forward_pass_multi_core(self, iter_num: int):
        """
        Forward pass over all nodes, stage by stage (the nodes of one stage in parallel threads).
        Returns the expected profit of the resulting policy: a lower bound.
        """
        lb = 0.0
        for stage in self.sorted_stage:
            with ThreadPoolExecutor(max_workers=8) as executor:
                futures = [executor.submit(self.run_forward_pass_mc, n_id=n_id, iter_num=iter_num) for n_id in self.stage_n_ids[stage]]

                for future in futures:
                    lb_future = future.result()
                    lb += lb_future
        return lb

    def run_backward_pass_mc(self, n_id, tag):
        """
        Backward pass for one node: re-solve every non-leaf child with the current trial values and
        add its optimality cut to this node. Leaf children are not re-solved: their models have not
        changed since the forward pass.
        """
        node = self.tree.nodes[n_id]
        if not node.children:
            return
        for child in node.children:
            self.update_rhs(child.node_id)
            child_model = self.node_model[child.node_id]
            if not child.is_leaf():
                child_model.optimize()
            if child_model.Status != GRB.OPTIMAL:
                print(f'Backward pass node {child.node_id} not optimal having status {child_model.Status} ')
            cut_terms, cut_const = self.get_optimality_cut(child.node_id)
            self.add_optimality_cut(n_id, child.node_id, cut_terms, cut_const, tag)


    def backward_pass_multi_core(self, tag):
        """
        Backward pass over all stages, from the last to the first (the nodes of one stage in
        parallel threads), then solve the root. Returns the root objective value.
        """
        for stage in reversed(self.sorted_stage):
            with ThreadPoolExecutor(max_workers=8) as executor:
                futures = [executor.submit(self.run_backward_pass_mc, n_id, tag=tag) for n_id in self.stage_n_ids[stage]]

            for f in futures:
                f.result()

        root_id = self.tree.root.node_id
        self.update_rhs(root_id)
        rm = self.node_model[root_id]
        rm.optimize()
        if rm.Status != GRB.OPTIMAL:
            print(f'Backward pass root not optimal having status {rm.Status}')

        return rm.ObjVal

    def global_upperbound(self, root_id, keys, orig_lb, orig_ub):
        """
        Solve the root with the original contract bounds (without the trust region) and return its
        objective value: an upper bound on the optimal expected profit. The trust region bounds are
        restored afterwards.
        """
        m = self.node_model[root_id]
        bounds = {k: (self.z_var[root_id][k].LB, self.z_var[root_id][k].UB) for k in keys}
        for key in keys:
            self.z_var[root_id][key].LB = orig_lb[key]
            self.z_var[root_id][key].UB = orig_ub[key]

        m.optimize()
        ub = m.ObjVal
        for key in keys:
            self.z_var[root_id][key].LB, self.z_var[root_id][key].UB = bounds[key]

        return ub

    def model_size(self):
        """
        Number of constraints (without cuts), cuts, variables and contract variables over all node
        models.
        """
        n_cuts = sum(1 for entries in self.link_registry.values() for entry in entries if entry['is_cut'])
        n_constrs, n_vars = 0, 0
        for m in self.node_model.values():
            m.update()
            n_constrs += m.NumConstrs
            n_vars += m.NumVars
        n_z_vars = sum(len(z_vars) for z_vars in self.z_var.values())
        return {'n_constraints': n_constrs - n_cuts, 'n_cuts': n_cuts, 'n_variables': n_vars, 'n_z_vars': n_z_vars}

    def solve(self, max_iter: int = 200, tol_abs: float = 1e-2, tol_rel: float = 1e-4, tr_accept: float = 0.1, init_tr: int = 0.25, 
              incr_tr: float = 1.5, dcr_tr: float = 0.7, min_tr: float = 1e-2, max_tr: float = 0.8, include_tr: bool = False, z_warm: dict = None, max_age: int= 50):
        """
        Run nested Benders until the gap between the best upper and lower bound is at most tol_abs
        (absolute) or tol_rel (relative), or for max_iter - 1 iterations.

        include_tr switches on a trust region around the root contract decisions: the box has
        half-width tr times the range of each variable, starting at init_tr; it grows (incr_tr, up
        to max_tr) after a good step on its boundary (ratio of actual to predicted gain above 0.2)
        and shrinks (dcr_tr, down to min_tr) after three steps that are not accepted (ratio below
        tr_accept). z_warm only resets the value of the trust region centre; the warm-start
        contracts themselves are not used. max_age is overwritten inside: cuts are removed after 10
        (large trees) or 30 inactive iterations.

        The solution of the forward pass with the best lower bound is kept (get_solution) and its
        value is self.best_obj. Statistics of the run are stored in self.solve_stats; 'iterations'
        stays 0 when the run stops without converging. Returns the time per iteration, forward and
        backward pass time per iteration, relative gap per iteration, total times and the number of
        iterations.
        """
        iteration_time = []
        iteration_fw_pass_time = []
        iteration_bw_pass_time = []
        iteration_rel_gap = []
        self.history = []
        self.best_solution = None
        self.best_obj = None
        self.best_iter = None

        #Performance statistics
        total_time = 0.0
        total_iterations = 0   # stays 0 if the run stops at max_iter without converging
        total_time_forwards_pass = 0.0
        total_time_backward_pass = 0.0
        converged = False

        # initialise the trust region
        active_tr = True # can be used for later use for the tr
        root_id = self.tree.root.node_id
        root_model = self.node_model[root_id]
        tr_keys = list(self.active_z_keys.get(root_id))
        tr_z_vars = {k: self.z_var[root_id][k] for k in tr_keys}
        original_ub = {k: (self.z_var[root_id][k].UB) for k in tr_keys}
        original_lb = {k: (self.z_var[root_id][k].LB) for k in tr_keys}
        range_z_vars = {k: original_ub[k] - original_lb[k] for k in tr_keys}
        tr = init_tr
        box_lb = {}
        box_ub = {}
        non_improv_count = 0
        center_z = None

        # cut management
        max_age = 10 if len(self.tree.nodes) > 200 else 30
        remove_cuts_iter = 10 if len(self.tree.nodes) > 200 else 70
        tot_cuts_removed = 0

        # warm start: only resets the value of the trust region centre
        if z_warm:
            f_center = -float('inf')

        best_lb = -float('inf')
        best_ub = float('inf')
        
        print(f'Starting Nested Benders algorithm...')
        start_total_time = time.time()
        for iter in range (1, max_iter):
            start_time = time.time()

            #set trust region ub and lb
            if include_tr and center_z is not None and active_tr:
                for key in tr_keys:
                    box_lb[key] = max(original_lb[key], center_z[key] - tr * range_z_vars[key])
                    box_ub[key] = min(original_ub[key], center_z[key] + tr * range_z_vars[key])
                    z_var = tr_z_vars.get(key)
                    z_var.LB = box_lb[key]
                    z_var.UB = box_ub[key]
                                                    
            start_forward_time = time.time()
            expected_recourse = self.forward_pass_multi_core(iter_num = iter)
            pred_theta = root_model.ObjVal
            z_cand = {k: tr_z_vars[k].X for k in tr_keys}
            end_forwards_time = time.time()
            iter_fw_time = (end_forwards_time - start_forward_time)
            iteration_fw_pass_time.append(iter_fw_time)
            total_time_forwards_pass += iter_fw_time

            # store the forward pass solution when it has the best lower bound so far
            # (the backward pass changes the node solutions)
            if expected_recourse > best_lb:
                self.store_best_solution(iter_num=iter, objective=expected_recourse)

            start_backward_time = time.time()
            expected_theta = self.backward_pass_multi_core(tag = f'iter{iter}')
            end_backward_time = time.time()
            iteration_bw_time = (end_backward_time - start_backward_time)
            iteration_bw_pass_time.append(iteration_bw_time)
            total_time_backward_pass += iteration_bw_time

            true_local_ub = self.global_upperbound(root_id=root_id, keys=tr_keys, orig_lb=original_lb, orig_ub=original_ub)

            # every remove_cuts_iter iterations, remove the cuts that were inactive for max_age iterations
            iter_removed = 0
            if iter % remove_cuts_iter == 0:
                for node in self.tree.nodes.values():
                    iter_removed += self.remove_cuts(node.node_id, max_age=max_age)
            tot_cuts_removed += iter_removed

            on_bound = False
            if include_tr:
                if center_z is None or f_center == -float('inf'):
                    center_z = z_cand
                    f_center = expected_recourse
                else:
                    on_bound = any((z_cand[k] >= box_ub[k] - 1e-6 and box_ub[k] < original_ub[k] - 1e-6) or (z_cand[k] <= box_lb[k] + 1e-6 and box_lb[k] > original_lb[k] + 1e-6) for k in tr_keys)

                    pred_gain = pred_theta - f_center          # >= 0: model value in box vs true value at centre
                    act_gain = expected_recourse - f_center
                    rho = act_gain / pred_gain if pred_gain > 1e-9 * (1 + abs(f_center)) else 0.0

                    if rho >= tr_accept:
                        center_z = z_cand
                        f_center = expected_recourse
                        non_improv_count = 0
                        if rho > 0.2 and on_bound: # improvement acceptance ratio
                            tr = min(tr * incr_tr, max_tr)
                    else:                                              
                        non_improv_count += 1
                        if non_improv_count >= 3: # number of iterations non improvement till decreasing tr
                            tr = max(tr * dcr_tr, min_tr)
                            non_improv_count = 0

            
            best_ub = min(best_ub, true_local_ub)
            best_lb = max(best_lb, expected_recourse)

            gap = best_ub - best_lb
            gap_rel = gap / abs(best_lb)

            iteration_rel_gap.append(min(gap_rel, 1.0))
            self.history.append((iter, expected_recourse, expected_theta, gap, gap_rel, best_lb, best_ub))

            end_time = time.time()
            iter_time = end_time - start_time
            iteration_time.append(iter_time)

            if iter % 1 == 0:
                print(f'Iteration {iter} | best possible obj = {best_ub:.0f} | E[theta] = {expected_theta:.0f}, E[recourse] = {expected_recourse:.0f} | gap:{gap:.3e}, rel_gap:{gap_rel:.4f}| tr: {tr:.3f}, onbound: {on_bound}| removed cuts: {iter_removed} | iter_time: {iter_time:.2f}s, fw_pass_time: {iter_fw_time:.2f}s, bw_pass_time: {iteration_bw_time:.2f}s')
            if gap <= tol_abs or gap_rel <= tol_rel:
                converged = True
                total_time = time.time() - start_total_time
                print(f'Converged after {iter} iterations')
                print(f'Final iteration | E[theta] = {best_ub:.0f}, E[recourse] = {expected_recourse:.0f} | gap:{gap:.3e}, rel_gap:{gap_rel:.4f}| total cuts removed: {tot_cuts_removed} | total_time: {total_time:.2f}s, total_fw_pass_time: {total_time_forwards_pass:.2f}s, total_bw_pass_time: {total_time_backward_pass:.2f}s')
                total_iterations = iter
                break

        # reset lb and ub for new runs
        for key in tr_keys:
            z_var = self.z_var[root_id][key]
            z_var.LB = original_lb[key]
            z_var.UB = original_ub[key]

        end_total_time = time.time()
        total_time = end_total_time - start_total_time

        # statistics of this run, kept after reset() so the evaluation can read them
        self.solve_stats = {'total_time': total_time, 'iterations': total_iterations, 'LB': best_lb, 'UB': best_ub,
                            'gap': gap, 'rel_gap': gap_rel, 'converged': converged, **self.model_size()}

        return iteration_time, iteration_fw_pass_time, iteration_bw_pass_time, iteration_rel_gap, total_time, total_time_forwards_pass, total_time_backward_pass, total_iterations

    def read_solution(self):
        """
        Read the current solution of all node models: {variable group: {key + (node_id,): value}},
        only values above epsilon, plus z_contract with the trial contract values.
        """
        # reads the current solution of all node models, the node id is appended to every key
        results = {"y": {}, "x_supply": {}, "x_sale": {}, "x_buy": {}, "x_trans": {},
                   "z_contract": {}, "x_sale_contract": {}, "u_contract": {},
                   "r_overload": {}, "x_external_supply": {}, "fix_relaxed": {},
                   "x_sale_contract_long": {}, "u_contract_long": {}}

        # node_vars group -> results key
        groups = {'y': 'y', 'x_sale': 'x_sale', 'x_supply': 'x_supply', 'x_buy': 'x_buy', 'x_trans': 'x_trans',
                  'x_sale_contract': 'x_sale_contract', 'u_contract': 'u_contract',
                  'x_sale_long_contract': 'x_sale_contract_long', 'u_long_contract': 'u_contract_long'}
        if self.include_external_buy:
            groups['x_ext_supply_add'] = 'x_external_supply'
        if self.soft_capacity:
            groups['r_overload'] = 'r_overload'
        if self.fix_relax:
            groups['var_fix_relax'] = 'fix_relaxed'

        for n_id, xvars in self.node_vars.items():
            m = self.node_model[n_id]
            for group, res_key in groups.items():
                group_vars = xvars.get(group, {})
                if not group_vars:
                    continue
                # one getAttr call per group instead of var.X per variable
                values = m.getAttr(GRB.Attr.X, list(group_vars.values()))
                for key, val in zip(group_vars.keys(), values):
                    if val > self.epsilon:
                        results[res_key][key + (n_id,)] = val

        results['z_contract'] = dict(self.trial_z)

        return results

    def update_first_stage_bounds(self, z_contract):
        """
        Raise the right-hand side of every contract capacity row to the first-stage volume in
        z_contract where that volume is larger, so that the fixed first-stage contracts of another
        solution (EEV) fit within the capacity rows.
        """
        root_id = self.tree.root.node_id

        # first stage values on the root keys
        first_stage = {}
        for key, value in z_contract.items():
            root_key = key[:5] + (root_id,)
            if root_key in self.z_var[root_id]:
                first_stage[root_key] = value

        n_updated = 0
        for n_id, by_key in self.active_z_in_own_node_capacity.items():
            # the linking entries of the contract_cap rows of this node by constraint name
            m = self.node_model[n_id]
            m.update()
            entries = self.link_registry[n_id]
            names = m.getAttr(GRB.Attr.ConstrName, [e['constr'] for e in entries])
            cap_links = {name: e for name, e in zip(names, entries) if name.startswith('contract_cap')}

            for (t_del, d, l, c), entry in by_key.items():
                first_stage_volume = sum(first_stage.get(key, 0.0) for key in entry['keys'])
                link = cap_links[f'contract_cap[{t_del},{d},{l},{c},{n_id}]']
                if first_stage_volume > link['base_const'] + self.epsilon:
                    link['base_const'] = first_stage_volume
                    n_updated += 1

        print(f'{n_updated} contract_cap rows raised to the first stage volume')

    def store_best_solution(self, iter_num, objective):
        """Store the current solution as the best one, with its objective value and iteration."""
        self.best_solution = self.read_solution()
        self.best_obj = objective
        self.best_iter = iter_num

    def get_solution(self):
        """
        Solution of the best forward pass (value self.best_obj); before solve() the current node
        solutions.
        """
        # solution of the best forward pass (value self.best_obj), before solving the current node solutions are returned
        if self.best_solution is not None:
            return self.best_solution
        return self.read_solution()

if __name__ == "__main__":
    print("Running Nested Benders decomposition")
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
    loader.transparancy_check(list_locations=list_locations, list_machines=list_machines, list_products=list_products, list_recipes=list_recipes)
    loader.load_bom_values(map_recipes)

    set_contract_products = set()
    for product in list_products:
        demand_price = product.demand_price
        if not demand_price:
            continue
        for key in demand_price.keys():
            t, loc, tr = key
            if tr in [2, 3]:
                set_contract_products.add(product.ID)
                break

    # model settings (see the FORWARDS_nested docstring)
    include_bigM = True
    soft_capacity = False
    include_slacks = False
    include_sunk = False
    include_bor_penalty = False
    include_fixed_var = True
    include_external_buy = True

    #Uncertainty
    include_price_uncertainty = True
    unc_scenario = True

    # tree structures (stage start periods and scenarios kept per stage); the second assignment overrides the first
    stage_periods = [[],[],[],[1],[1,2]]
    keep_stage = [[10],[50],[100],[10,3],[10,3,3]]

    stage_periods = [[1,2]]
    keep_stage = [[10,3,3]]
    n_scenarios = 5000
    scen_keep = 0

    #contract parameters
    contract_duration = {5:6, 7:12}
    long_premium = {5: 100, 7: 150}
    price_beta = 200
    max_periods_long_ctr = 10
    max_periods_shrt_ctr = 10

    gurobi_routes, route_costs = loader.load_routes(list_locations, list_products)

    loader.volume_milk_factor()
    milk_ratios = loader.df_avg_comp

    supply_path = cfg.SUPPLY_HISTORY
    demand_path = cfg.DEMAND_HISTORY
    price_path = cfg.PRICE_HISTORY

    uncertainty_data_loader = Data_loader_unc(supply_path=supply_path, demand_path=demand_path, price_path=price_path, filter_IQR=False, filter_specific=True)

    tree_scen_generator = ScenarioTreeScenarios(df_fe=uncertainty_data_loader.df_errors, df_obs_fe=uncertainty_data_loader.df_supply_horizons, df_forecasted_values=uncertainty_data_loader.supply_data,
                                                 price_obs_fe= uncertainty_data_loader.df_price_horizons, contract_duration=contract_duration, price_beta=price_beta, long_premium=long_premium, include_price_uncertainty=include_price_uncertainty)
    e0_hist = {}
    for country in ['NET', 'GER', 'BEL']:
        e0_hist[country] = tree_scen_generator.df_obs_fe[country].iloc[:, 0].to_numpy()

    period_set = set()
    for machine in map_machines.values():
        if machine.active and machine.capacity:
            period_set.update(machine.capacity.keys())
    sorted_dates = list(sorted(period_set))

    supply_specs, demand_specs, price_specs = tree_scen_generator.build_dataframe_forall_param(
        target_products=set_contract_products, dates=sorted_dates, supply_obs=e0_hist, price_obs={},
        target_countries=['NET', 'GER', 'BEL'], map_products=map_products, map_locations=map_locations)



    for kept_stage, stage_period in zip(keep_stage, stage_periods):
        tree_warm_start = tree_scen_generator.build_scenario_fan(supply_specs=supply_specs, demand_specs=demand_specs, price_specs=price_specs, dates=sorted_dates,
                                                        stage_periods=stage_period, n_scenarios=1, scen_keep=1, unc_scenario = False)
        tree = tree_scen_generator.build_scenario_fan(supply_specs=supply_specs, demand_specs=demand_specs, keep_stage=kept_stage, price_specs=price_specs, dates=sorted_dates,
                                                    stage_periods=stage_period, n_scenarios=n_scenarios, scen_keep=scen_keep, unc_scenario = unc_scenario)

        # deterministic model on the point forecast path, its contracts are passed as z_warm
        warm_model = FORWARDS_nested(map_products=map_products, map_recipes=map_recipes, map_machines=map_machines, map_locations=map_locations, gurobi_routes=gurobi_routes, route_costs=route_costs,
                                scenario_tree=tree_warm_start, contract_duration=contract_duration, mapping_map=mapping_map, include_bigM=include_bigM, soft_capacity=soft_capacity, include_slacks=include_slacks,
                                include_sunk=include_sunk, fix_relaxed=include_fixed_var, include_external_buy=include_external_buy,
                                max_periods_long_ctr=max_periods_long_ctr, max_periods_shrt_ctr=max_periods_shrt_ctr,
                                component_factors=milk_ratios)
        warm_model.build()
        warm_model.solve()
        warm_results = warm_model.get_solution()
        z_warm = warm_results['z_contract']


        model = NestedBendersFORWARDS(map_products=map_products, map_recipes=map_recipes, map_machines=map_machines, map_locations=map_locations,
                                    gurobi_routes=gurobi_routes, route_costs=route_costs, scenario_tree=tree, mapping_map=mapping_map,
                                    include_bigM=include_bigM, soft_capacity=soft_capacity, include_slacks=include_slacks, contract_duration=contract_duration,
                                    include_sunk=include_sunk, fix_relaxed=include_fixed_var, include_external_buy=include_external_buy,
                                    tol_abs=1e6, tol_rel=1e-5, max_iter=300, component_factors=milk_ratios,max_periods_long_ctr=max_periods_long_ctr, 
                                    max_periods_shrt_ctr=max_periods_shrt_ctr)
        model.build()

        tr_accept = 0.1 
        init_tr = 0.25 
        incr_tr = 1.5
        dcr_tr = 0.7
        min_tr = 1e-2
        max_tr = 0.8
        incl_tr = [True]

        # trust region parameters that were tested; the second assignment overrides the first
        trs_accept = [0.01, 0.02, 0.05]
        incr_trs = [1.2, 1.5, 1.8]
        dcr_trs = [0.5, 0.7, 0.9]

        trs_accept = [0.1]
        incr_trs = [1.5]
        dcr_trs = [0.7]
        
        for boolean, tr_accept, incr_tr, dcr_tr in zip(incl_tr, trs_accept, incr_trs, dcr_trs):
            print(f'Running Nested Benders with trust region {boolean} | tr_accept: {tr_accept}, incr_tr: {incr_tr}, dcr_tr: {dcr_tr}')

            output_dir = Path(f'trust_region_performance/stats_tractive_{boolean}_dcrtr{dcr_tr}_incrtr{incr_tr}_inittr_{init_tr}')
            output_dir.mkdir(parents=True, exist_ok=True)

            iteration_time, iteration_fw_pass_time, iteration_bw_pass_time, iteration_rel_gap, total_time, total_time_forwards_pass, total_time_backward_pass, total_iterations = model.solve(max_iter=800, tol_rel=4e-5, tr_accept=tr_accept, init_tr=init_tr,
                                                                    incr_tr=incr_tr, dcr_tr=dcr_tr, min_tr=min_tr, max_tr=max_tr, include_tr=boolean, z_warm=z_warm)

            model_setting = f'#stage(s):{len(kept_stage) + 1}, #branches:{kept_stage}'
            iter_df = pd.DataFrame({'iteration': range(1, len(iteration_time) + 1) ,'iteration/s': iteration_time, 'relative gap': iteration_rel_gap, 'settings': model_setting})
            
            csv_file = 'convergence_per_iteration_FINAL_FINAL.csv'
            if Path(csv_file).exists():
                df = pd.concat([pd.read_csv(csv_file), iter_df], ignore_index=True)
            else:
                df = iter_df
            df.to_csv(csv_file, index=False)




                

        
                

        