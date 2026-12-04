"""
in_sample_evaluation.py

Runs the thesis experiments. For every setting of an experiment preset (see PRESETS) and
every random seed, a scenario tree is generated and the following values are computed:

- EV:  the deterministic model on the expected-value path of the tree; its first-stage
       contracts are used for the EEV.
- RP:  the recourse problem: the multi-stage stochastic model on the scenario tree
       (nested Benders decomposition by default).
- EEV: the stochastic model with the first-stage contracts fixed to the EV solution.
- WS:  wait-and-see: the deterministic model solved for every scenario (leaf) with perfect
       information, weighted with the scenario probabilities.
- VSS = RP - EEV and EVPI = WS - RP.

The values are computed in-sample (on the scenario tree) and out-of-sample (on independently
generated single-path scenarios). The results are appended to CSV files in the working directory.

Run from the repository root:
    python -m dairy_valorisation.model.Nested_Benders.in_sample_evaluation --experiment <name>
"""

import argparse
import collections
import itertools
import pandas as pd
from pathlib import Path
from dairy_valorisation.model.Nested_Benders.extensive_gurobi_model import FORWARDS_nested
from dairy_valorisation.model.Nested_Benders.nested_benders_algorithm import NestedBendersFORWARDS
from dairy_valorisation.data_loader.data_loader import Data_loader
from Uncertainty_analysis.data_loader import Data_loader_unc
from Uncertainty_analysis.scenario_tree import ScenarioTreeScenarios
from dairy_valorisation import config as cfg
from tqdm import tqdm
from collections import defaultdict
import os
import gurobipy as gp
import gc

class Stochastic_Evaluation:
    """
    Computes RP, EEV, WS, VSS and EVPI, in-sample and out-of-sample, for one scenario tree.

    scenario_tree    : tree of the multi-stage model (in-sample)
    pf_scenario_tree : single-path expected-value tree of the deterministic model
    ms_model         : multi-stage model on scenario_tree (NestedBendersFORWARDS or
        FORWARDS_nested), already built
    det_model        : deterministic model (FORWARDS_nested), built on a single-path tree; its
        uncertain parameters are overwritten for every path that is evaluated
    oos_trees        : out-of-sample trees, each with a single path
    contract_volumes_file : CSV file to which the signed first-stage contract volumes are appended
    """

    def __init__(self, scenario_tree, pf_scenario_tree, ms_model, det_model, oos_trees, contract_volumes_file: str = 'contract_volumes_product.csv'):
        self.scenario_tree = scenario_tree # tree of the multi-stage model (in sample)
        self.pf_scenario_tree = pf_scenario_tree # single path point forecast tree of the deterministic model
        self.multi_stage_model = ms_model
        self.det_model = det_model
        self.oos_trees = oos_trees
        self.contract_volumes_file = contract_volumes_file # csv to which the signed contract volumes are appended

    def leaf_node_map(self, model_class, leaf_path):
        """
        Map every node of the model's tree to the node at the same stage on leaf_path (a list of
        nodes from the root to a leaf), so the data of one path can be laid over a model tree with
        the same stages.
        """
        # map every node of model_class to the leaf path nodes 
        path_at_stage = {n.stage: n for n in leaf_path}
        return {n_id: path_at_stage[n.stage] for n_id, n in model_class.tree.nodes.items()}

    def signed_contract_volume(self, z_contract):
        """
        Volume of the contracts signed in the first period, per (contract type, delivery period,
        product, unit): as product volume ('Absolute') and as raw milk and cream equivalent. A long
        contract counts in every period of its duration.
        """
        ms = self.multi_stage_model
        signed_volume = defaultdict(float) #map to track the actual product volumes
        signed_milk_volume = defaultdict(float)
        signed_cream_volume = defaultdict(float)
        ratios = ms.component_factors

        # contract type -> number of delivery periods; must match contract_duration in __main__
        ctr_dels = {3: 1, 5: 6, 7:12}
        # key = (t_sign, t_del, d, l, c, n_sign); only the contracts signed in the first period
        for key, val in z_contract.items():
            if key[0] != ms.T[0]:
                continue

            init_idx = ms.T.index(key[1])
            end_idx = ctr_dels.get(key[4]) + init_idx
            
            del_periods = ms.T[init_idx: end_idx]

            for t_del in del_periods:            
                signed_milk_volume[(key[4], t_del, key[2], 'Raw_Milk')] +=  (val * ratios.get(key[2], {}).get(('Raw_Milk', t_del), 0.0))
                signed_cream_volume[(key[4], t_del, key[2], 'Cream')] += (val * ratios.get(key[2], {}).get(('Cream', t_del), 0.0))
                signed_volume[(key[4], t_del, key[2], 'Absolute')] += val

        signed_milk_volume.update(signed_cream_volume)
        signed_milk_volume.update(signed_volume)
        return signed_milk_volume

    def delivered_ratio(self, results):
        """
        Share of the contract volume that is delivered: delivered / (delivered + unmet).

        results: solution dict of get_solution().
        Not called at the moment, so the del_ratio columns of the summary stay 0.
        """
        delivered = sum(results['x_sale_contract'].values()) + sum(results['x_sale_contract_long'].values())
        unfulfilled = sum(results['u_contract'].values()) + sum(results['u_contract_long'].values())

        return delivered / (delivered + unfulfilled) if (delivered + unfulfilled) > 0 else 0.0

    def in_sample_obj_breakdown(self, results, model_class, leaf_path=None):
        """
        Expected objective of a solution, split into categories (sales and contract revenues, costs
        and penalties) per node. With leaf_path the prices of that path are used instead of the
        prices of the model's own nodes.

        Returns ({category: {node_id: value}}, total). The evaluation itself uses the solver
        objective (best_obj / ObjVal) as the total; the breakdown is for analysis.
        """
        tree = model_class.tree
        nodes = tree.nodes
        if leaf_path:
            price_nodes = self.leaf_node_map(model_class=model_class, leaf_path=leaf_path)
        else:
            price_nodes = nodes

        category_node_values = collections.defaultdict(lambda: collections.defaultdict(float))
        total_obj = 0.0
        for (t,d,l,tr,n_id), val in results['x_sale'].items():
            prob = nodes[n_id].prob()
            # sunk sales always get the fixed penalty
            price = price_nodes[n_id].price_path.get((t,d,l,tr), 0.0)
            # NOTE: valued at the spot price here, while both models give these tranche 4 sales the sunk penalty
            if tr == 4 and d in ['Raw_Milk_Sales_Flex', 'Cream_Sales_Flex']:
                category_node_values['spot market revenue'][n_id] += prob * val * price * model_class.spot_market_factor
                total_obj += prob * val * price * model_class.spot_market_factor
                continue
            elif tr == 4 and d not in ['Milk_Permeate']:
                category_node_values['x_sale_sunk'][n_id] -= prob * model_class.sunk_penalty * val
                total_obj -= prob * model_class.sunk_penalty * val
                continue

            if price:
                raw_value = prob * price * val
                if tr == 1:
                    category_node_values['x_sale_revenue'][n_id] += raw_value
                    total_obj += raw_value
                elif tr == 2:
                    category_node_values['spot market revenue'][n_id] += raw_value * model_class.spot_market_factor
                    total_obj += raw_value * model_class.spot_market_factor
                else:
                    category_node_values['x_sale_other'][n_id] += raw_value
                    total_obj += raw_value

        # y production cost
        for (t, i, r, l, n_id), val in results['y'].items():
            cost = model_class.p_prod.get(r, 0.0)
            if cost:
                category_node_values['production_cost'][n_id] -= nodes[n_id].prob() * cost * val
                total_obj -= nodes[n_id].prob() * cost * val

        # x_trans cost
        for (t, d, l_from, l_to, n_id), val in results['x_trans'].items():
            cost = model_class.c_transport.get((d, l_from, l_to), 0.0)
            if cost:
                category_node_values['transport_cost'][n_id] -= nodes[n_id].prob() * cost * val
                total_obj -= nodes[n_id].prob() * cost * val

        # x_buy cost
        for (t, d, l, tr, n_id), val in results['x_buy'].items():
            price = model_class.p_buy.get((t, d, tr), 0.0)
            if price:
                category_node_values['buy_cost'][n_id] -= nodes[n_id].prob() * price * val
                total_obj -= nodes[n_id].prob() * price * val

        # external buy cost
        if model_class.include_external_buy:
            for (t, d, l, n_id), val in results.get('x_external_supply', {}).items():
                category_node_values['external_buy_cost'][n_id] -= nodes[n_id].prob() * model_class.ext_buy_penalty * val
                total_obj -= nodes[n_id].prob() * model_class.ext_buy_penalty * val

        # soft-capacity overload penalty
        if model_class.soft_capacity:
            for (t, r, n_id), val in results.get('r_overload', {}).items():
                cost = model_class.r_penalty.get(r, 0.0)
                if cost:
                    category_node_values['soft_capacity_penalty'][n_id] -= nodes[n_id].prob() * cost * val
                    total_obj -= nodes[n_id].prob() * cost * val

        # fixed-demand relaxation penalty
        if model_class.fix_relax:
            for (t, d, l, tr, n_id), val in results.get('fix_relaxed', {}).items():
                price = price_nodes[n_id].price_path.get((t, d, l, tr), 0.0)
                if model_class.rel_penalty and price:
                    category_node_values['fix_relax_penalty'][n_id] -= nodes[n_id].prob() * (0.2 * price) * val
                    total_obj -= nodes[n_id].prob() * (0.2 * price) * val

        # x_sale_contract revenue
        for (t_sign, t_del, d, l, tr, n_sign, n_id), val in results.get('x_sale_contract', {}).items():
            price = price_nodes[n_sign].price_contract.get((t_sign, t_del, d, l, tr), 0.0)
            category_node_values['x_sale_contract_revenue'][n_id] += nodes[n_id].prob() * price * val
            total_obj += nodes[n_id].prob() * price * val

        # u_contract penalty
        for (t_sign, t_del, d, l, tr, n_sign, n_id), val in results.get('u_contract', {}).items():
            penalty = price_nodes[n_sign].penalty_contract.get((t_sign, t_del, d, l, tr), 0.0)
            category_node_values['u_contract_penalty'][n_id] -= nodes[n_id].prob() * penalty * val
            total_obj -= nodes[n_id].prob() * penalty * val

        # x_sale_long_contract revenue
        for (t_del, d, l, tr, n_id), val in results.get('x_sale_contract_long', {}).items():
            price = price_nodes[n_id].price_long_contract.get((t_del, d, l, tr), 0.0)
            if price:
                category_node_values['x_sale_long_contract_revenue'][n_id] += nodes[n_id].prob() * price * val
                total_obj += nodes[n_id].prob() * price * val

        # u_long_contract penalty
        for (t_del, d, l, tr, n_id), val in results.get('u_contract_long', {}).items():
            penalty = price_nodes[n_id].penalty_long_contract.get((t_del, d, l, tr), 0.0)
            if penalty:
                category_node_values['u_long_contract_penalty'][n_id] -= nodes[n_id].prob() * penalty * val
                total_obj -= nodes[n_id].prob() * penalty * val

        return category_node_values, total_obj

    def update_model_with_z_vars(self, model_class, z_vars, only_first_stage):
        """
        Fix the contract decisions of model_class to the values in z_vars and return the original
        bounds {z_var: (LB, UB)}, so they can be restored afterwards.

        model_class      : NestedBendersFORWARDS or FORWARDS_nested
        z_vars           : {(t_sign, t_del, d, l, c, n_sign): value}, a solution of another model
        only_first_stage : fix only the contracts signed in the root

        The values are matched on stage: a value from a node at stage k is applied to every node at
        stage k of model_class. First all affected contract variables are fixed to 0, since a
        solution only holds the signed keys.
        """

        if hasattr(model_class, 'node_model'):
            # NestedBendersFORWARDS: one gurobi model per node, z vars stored per node in z_var[n_id][key]
            z_vars_model = {key: var for by_key in model_class.z_var.values() for key, var in by_key.items()}
            gurobi_models = list(model_class.node_model.values())
        else:
            # FORWARDS_nested: a single gurobi model with a flat z_contract dict
            z_vars_model = model_class.z_contract
            gurobi_models = [model_class.m]
        root_id = model_class.tree.root.node_id
        det_nodes = self.det_model.tree.nodes
        model_nodes_at_stage = collections.defaultdict(list)
        for n_id, n in model_class.tree.nodes.items():
            model_nodes_at_stage[n.stage].append(n_id)

        # Set the variables' bounds to zero, as not all z-keys are included in the solution
        original_bounds = {}
        for (t_sign, t_del, d, l, c, n_id), z_var in z_vars_model.items():
            if only_first_stage and n_id != root_id:
                continue
            original_bounds[z_var] = (z_var.LB, z_var.UB) #store original bounds
            z_var.LB = 0.0
            z_var.UB = 0.0

        #Update the z values with the stage decisions obtained from the solution
        n_missing = 0
        for key, sol_value in z_vars.items():
            stage = det_nodes[key[5]].stage
            if only_first_stage and stage != 0:
                continue
            for n_id in model_nodes_at_stage[stage]:
                z_var = z_vars_model.get(key[:5] + (n_id,)) #get the z_var of the corresponding stage node to overcome multi-stage incompatibilities
                if z_var is None:
                    n_missing += 1
                    continue
                z_var.UB = sol_value +1e-9 if sol_value > 1e-7 else 0.0 #add a small value to the UB to preserve feasibility
                z_var.LB = sol_value if sol_value > 1e-7 else 0.0

        for m in gurobi_models:
            m.update()
        return original_bounds

    def update_uncertainty_parameters_per_stage(self, model_class, leaf_path, tree):
        """
        Overwrite the uncertain parameters of a FORWARDS_nested model with the values on leaf_path:
        the supply (right-hand sides and bounds), the sales prices and the contract prices and
        penalties in the objective. This way the deterministic model is solved for the EV, every WS
        scenario and every out-of-sample path without rebuilding it.

        model_class : FORWARDS_nested model
        leaf_path   : list of nodes from the root to a leaf, with the values to use
        tree        : tree whose node probabilities weight the objective (the model's own tree)
        """
        model = model_class
        nodes = tree.nodes
        node_map = self.leaf_node_map(model, leaf_path)
        ci = model.contract_importance

        # Update the supply constraints
        for (t, m_id, a, n_id), cstr in model.milk_supply_cstr.items():
            node = node_map[n_id]
            supply = node.supply_path.get((t, m_id, a), 0.0)
            ext_supply = node.ext_supply_path.get((t, m_id, a), 0.0)
            cstr.RHS = supply + ext_supply

            # also update the ub on the supply variables to stay feasible
            model.x_supply[(t, m_id, a, n_id)].UB = supply + ext_supply

        # Update the objective coefficients for the price (same as in add_objective)
        #update x_sale
        for (t, d, l, tr, n_id), var in model.x_sale.items():
            if tr == 4:
                continue # keeps the coefficient of add_objective (sunk penalty, 0 for Milk_Permeate), not uncertain
            price = node_map[n_id].price_path.get((t, d, l, tr), 0.0)
            if tr == 2:
                price = price * model.spot_market_factor
            var.Obj = nodes[n_id].prob() * price

        #update relaxed fixed demand
        if model.fix_relax and model.rel_penalty:
            for (t, d, l, tr, n_id), var in model.var_fix_relax.items():
                price = node_map[n_id].price_path.get((t, d, l, tr), 0.0)
                var.Obj = -nodes[n_id].prob() * model.rel_penalty * price

        #update x_contract (price of the signing node on this path)
        for (t_sign, t_del, d, l, c, n_sign, n_id), var in model.x_sale_contract.items():
            price = node_map[n_sign].price_contract.get((t_sign, t_del, d, l, c), 0.0)
            var.Obj = nodes[n_id].prob() * price * ci

        #update u_contract (penalty of the signing node on this path)
        for (t_sign, t_del, d, l, c, n_sign, n_id), var in model.u_contract.items():
            penalty = node_map[n_sign].penalty_contract.get((t_sign, t_del, d, l, c), 0.0)
            var.Obj = -nodes[n_id].prob() * penalty * ci

        #update x_long_ctr
        for (t_del, d, l, c, n_id), var in model.x_sale_long_contract.items():
            price = node_map[n_id].price_long_contract.get((t_del, d, l, c), 0.0)
            var.Obj = nodes[n_id].prob() * price * ci

        #update u_long_ctr
        for (t_del, d, l, c, n_id), var in model.u_long_contract.items():
            penalty = node_map[n_id].penalty_long_contract.get((t_del, d, l, c), 0.0)
            var.Obj = -nodes[n_id].prob() * penalty * ci

        model.m.update()

    def update_root_ctr_price(self, model_class, price_node):
        """
        Set the prices and penalties of the short contracts signed in the root to those of
        price_node. Not called at the moment (set_root_contract_prices is used instead).
        """
        model = model_class
        nodes = model.tree.nodes
        root_id = model.tree.root.node_id
        ci = model.contract_importance

        for (t_sign, t_del, d, l, c, n_sign, n_id), var in model.x_sale_contract.items():
            if n_sign != root_id:
                continue
            price = price_node.price_contract.get((t_sign, t_del, d, l, c), 0.0)
            var.Obj = nodes[n_id].prob() * price * ci

        for (t_sign, t_del, d, l, c, n_sign, n_id), var in model.u_contract.items():
            if n_sign != root_id:
                continue
            penalty = price_node.penalty_contract.get((t_sign, t_del, d, l, c), 0.0)
            var.Obj = -nodes[n_id].prob() * penalty * ci

        model.m.update()

    def write_dict_to_csv(self, signed_volume: dict, solution_type:str):
        """
        Append signed contract volumes (from signed_contract_volume) to the contract volumes CSV,
        labelled with solution_type ('det' or 'stoch').
        """
        print(f'type of dict: {type(signed_volume)}')
        df = pd.DataFrame([(c, t_del, d, rm, volume, solution_type) for (c, t_del, d, rm), volume in signed_volume.items()], 
                          columns=['contract', 'delivery', 'product','raw_material', 'volume', 'model'])
        df.to_csv(self.contract_volumes_file, mode='a', header = not os.path.exists(self.contract_volumes_file), index=False)

    def run_evaluation_in_sample(self, max_iter: int = 300, max_gap:float = 1e-5):
        """
        Run the full evaluation: EV, RP, EEV and WS in-sample, and RP, EEV and WS out-of-sample (see
        the module docstring). max_iter and max_gap are passed to the nested Benders solver.

        Returns (evaluation dict, RP objective breakdown, EEV objective breakdown, solve statistics
        of the RP and EEV runs, {method: list of out-of-sample objective values}).
        """
        ms = self.multi_stage_model
        det = self.det_model
        oos_trees = self.oos_trees
        contract_signings = {}

        # EV: deterministic model on the expected-value path of the scenario tree (pf_scenario_tree)
        print(f'Compute EV: Solve point forecast model')
        pf_leaf = self.pf_scenario_tree.get_leaves()[0]
        self.update_uncertainty_parameters_per_stage(model_class=det, leaf_path=self.pf_scenario_tree.get_leaf_path(pf_leaf.node_id), tree = det.tree)
        det.solve()
        z_results_pf = det.get_solution()['z_contract']

        pf_contract_singing = self.signed_contract_volume(z_contract=z_results_pf)
        self.write_dict_to_csv(signed_volume=pf_contract_singing, solution_type='det')

        # RP: the stochastic (multi-stage) model on the scenario tree, warm-started with the EV contracts
        print(f'Compute RP: Solve multi-stage model')
        ms.solve(z_warm = z_results_pf, include_tr = True, max_iter= max_iter, tol_rel=max_gap)
        rp_stats = dict(ms.solve_stats)

        cat_values_obj_rp, obj_rp = self.in_sample_obj_breakdown(results=ms.get_solution(), model_class=ms)
        obj_rp = ms.best_obj

        z_results_ms = {k: v for k, v in ms.get_solution()['z_contract'].items() if k[5] == ms.tree.root.node_id}
        ms_contract_signing = self.signed_contract_volume(z_results_ms)
        self.write_dict_to_csv(signed_volume=ms_contract_signing, solution_type='stoch')
        ms.reset()

        # EEV: first stage contracts of the EV solution fixed in the stochastic model
        print(f'Compute EEV: Solve in sample fixed first stage models')
        original_bounds = self.update_model_with_z_vars(model_class=ms, z_vars=z_results_pf, only_first_stage=True)
        ms.update_first_stage_bounds(z_contract=z_results_pf)
        ms.solve(z_warm = z_results_pf, include_tr = True,  max_iter= max_iter, tol_rel=max_gap)
        eev_stats = dict(ms.solve_stats)

        cat_values_obj_eev, obj_eev = self.in_sample_obj_breakdown(results=ms.get_solution(), model_class=ms)
        obj_eev = ms.best_obj
        for z_var, (lb, ub) in original_bounds.items():
            z_var.LB = lb
            z_var.UB = ub
  
        ms.reset()

        # WS: every leaf path solved with perfect information, weighted with the leaf probability
        print(f'Compute WS: Solve perfect information in-sample')
        obj_ws = 0.0
        for leaf in self.scenario_tree.get_leaves():
            leaf_path = self.scenario_tree.get_leaf_path(leaf.node_id)
            self.update_uncertainty_parameters_per_stage(model_class=det, leaf_path=leaf_path, tree=det.tree)
            det.solve()
            _, obj_leaf = self.in_sample_obj_breakdown(results=det.get_solution(), model_class=det, leaf_path=leaf_path)
            obj_leaf = det.m.ObjVal
            obj_ws += leaf.prob() * obj_leaf

        print(f'Compute out-of-sample: RP, EEV and WS per oos tree')
        first_stages = {'RP': z_results_ms, 'EEV': z_results_pf}
        obj_oos = {'RP': 0.0, 'EEV': 0.0, 'WS': 0.0}
        oos_list = {'RP': [], 'EEV': [], 'WS': []}
        del_ratios = {'RP': 0.0, 'EEV': 0.0}
        n_oos = 0
        for oos_tree in tqdm(oos_trees, desc='oos'):
            leaf = oos_tree.get_leaves()[0]
            leaf_path = oos_tree.get_leaf_path(leaf.node_id)
            self.update_uncertainty_parameters_per_stage(model_class=det, leaf_path=leaf_path, tree=oos_tree)

            # WS: perfect information on price and supply
            det.solve()
            obj_oos['WS'] += det.m.ObjVal
            oos_list['WS'].append(det.m.ObjVal)

            # RP and EEV: the first-stage contracts of the in-sample RP and EV solutions are fixed
            # in the deterministic model, which is then solved on the out-of-sample path
            for name, z_first_stage in first_stages.items():
                original_bounds = self.update_model_with_z_vars(model_class=det, z_vars=z_first_stage, only_first_stage=True)
                det.solve()

                obj_oos[name] += det.m.ObjVal
                oos_list[name].append(det.m.ObjVal)
                for z_var, (lb, ub) in original_bounds.items():
                    z_var.LB = lb
                    z_var.UB = ub
                det.m.update()

            n_oos += 1

        avg_rp_oos = obj_oos['RP'] / n_oos
        avg_eev_oos = obj_oos['EEV'] / n_oos
        avg_ws_oos = obj_oos['WS'] / n_oos
        avg_del_ratio_rp = del_ratios['RP'] / n_oos
        avg_del_ratio_eev = del_ratios['EEV'] /n_oos

        evaluation = {
                      'RP_breakdown': obj_rp, 'EEV_breakdown': obj_eev, 'WS_breakdown': obj_ws,
                      'EVPI_breakdown': obj_ws - obj_rp, 'VSS_breakdown': obj_rp - obj_eev,
                      'RP_oos': avg_rp_oos, 'EEV_oos': avg_eev_oos, 'WS_oos': avg_ws_oos,
                      'EVPI_oos': avg_ws_oos - avg_rp_oos, 'VSS_oos': avg_rp_oos - avg_eev_oos, 'del_ratio_rp': avg_del_ratio_rp, 'del_ratio_eev': avg_del_ratio_eev}
        for name, value in evaluation.items():
            print(f'{name:20s} {value:20,.2f}')

        solve_stats = {'RP': rp_stats, 'EEV': eev_stats}
        return evaluation, cat_values_obj_rp, cat_values_obj_eev, solve_stats, oos_list

_SKIP = (gp.Var, gp.Constr, gp.LinExpr, gp.QuadExpr, str, int, float, bool, type(None))

def dispose_gurobi(obj, _seen=None):
    """
    Free all Gurobi models and environments that can be reached from obj (recursively through
    dicts, lists and object attributes), so memory is released between seeds.
    """
    if _seen is None:
        _seen = set()
    if isinstance(obj, _SKIP) or id(obj) in _seen:
        return
    _seen.add(id(obj))

    if isinstance(obj, gp.Model):
        try: obj.dispose()
        except gp.GurobiError: pass
        return
    if isinstance(obj, gp.Env):
        try: obj.dispose()
        except gp.GurobiError: pass
        return
    if isinstance(obj, dict):
        vals = obj.values()
    elif isinstance(obj, (list, tuple, set)):
        vals = obj
    elif hasattr(obj, "__dict__"):
        vals = vars(obj).values()
    else:
        return
    for v in vals:
        if not isinstance(v, _SKIP):
            dispose_gurobi(v, _seen)

def set_root_contract_prices(tree, ref_root):
    """
    Give the root of tree the short contract prices and penalties of ref_root, so every model
    (RP, EV, out-of-sample) uses the same first-stage contract prices.
    """
    # first stage short contract prices and penalties are the expected prices of the reference tree, equal for every model
    assert tree.root.price_contract.keys() == ref_root.price_contract.keys()
    tree.root.price_contract = dict(ref_root.price_contract)
    tree.root.penalty_contract = dict(ref_root.penalty_contract)


# ---------------------------------------------------------------------------
# Experiment presets
# ---------------------------------------------------------------------------
# Every thesis experiment is one preset. For a preset, every combination of
#   contract penalty ratio x contract price scale x spot market factor
#   x tree structure x random seed
# is solved and evaluated. A tree structure is a pair (ms_stages, keep_stages):
# the periods at which a new stage starts and the number of scenarios kept per stage.
PRESETS = {
    # Main results: multi-stage scenario tree
    "tree_structures": dict(
        penalty_ratio=[0.1],
        ctr_scaling=[1.0],
        spot_market_factor=[1.0],
        tree_structures=[([1, 3], [10, 3, 3])],
        random_seeds=[0, 1, 2, 3, 4],
    ),
    # Sensitivity analysis: penalty for not fulfilling a contract
    "contract_penalty": dict(
        penalty_ratio=[0.05, 0.1, 0.15, 0.20],
        ctr_scaling=[1.0],
        spot_market_factor=[1.0],
        tree_structures=[([], [100])],
        random_seeds=[0, 1, 2, 3],
    ),
    # Sensitivity analysis: contract price level (scales price_beta and the long-contract premiums)
    "contract_price": dict(
        penalty_ratio=[0.1],
        ctr_scaling=[0.5, 0.75, 1, 1.25, 1.5],
        spot_market_factor=[1.0],
        tree_structures=[([], [100])],
        random_seeds=[0, 1, 2, 3],
    ),
}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Solve and evaluate (in-sample and out-of-sample) one thesis experiment.")
    parser.add_argument("--experiment", required=True, choices=sorted(PRESETS), help="name of the experiment preset to run")
    args = parser.parse_args()
    experiment = args.experiment
    preset = PRESETS[experiment]

    print(f"Running experiment '{experiment}' with Nested Benders decomposition")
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
    gurobi_routes, route_costs = loader.load_routes(list_locations, list_products)
    loader.volume_milk_factor()
    milk_ratios = loader.df_avg_comp

    # contract parameters
    contract_duration = {5:6, 7:12}   # long contract type -> duration in months (type 3 is the short contract)
    long_premium = {5: 100, 7: 150}   # premium on the tranche 3 price per long contract type (scaled per setting below)
    price_beta = 200                  # price increase of a short contract over the horizon (scaled per setting below)

    # products with tranche 2 or 4 demand; only passed on to build_dataframe_forall_param, which does not use it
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
    list_contract_products = list(set_contract_products)

    # model settings (see the FORWARDS_nested docstring)
    include_bigM = True
    soft_capacity = False
    include_slacks = False
    include_sunk = False
    include_bor_penalty = False
    include_fixed_var = True
    include_external_buy = True

    max_periods_long_ctr = 10
    max_periods_shrt_ctr = 10

    # solver and scenario settings
    use_nb_algorithm = True
    include_price_uncertainty = True
    unc_scenario = True
    n_evaluation_scen = 2000
    n_scenarios = 5000
    max_iter = 2000
    max_gap = 4e-5

    supply_path = cfg.SUPPLY_HISTORY
    demand_path = cfg.DEMAND_HISTORY
    price_path = cfg.PRICE_HISTORY

    uncertainty_data_loader = Data_loader_unc(supply_path=supply_path, demand_path=demand_path, price_path=price_path, filter_IQR=False, filter_specific=True)

    tree_scen_generator = ScenarioTreeScenarios(df_fe=uncertainty_data_loader.df_errors, df_obs_fe=uncertainty_data_loader.df_supply_horizons, df_forecasted_values=uncertainty_data_loader.supply_data,
                                                    price_obs_fe= uncertainty_data_loader.df_price_horizons, contract_duration=contract_duration, price_beta=price_beta, long_premium=long_premium, include_price_uncertainty=include_price_uncertainty)

    # observed first-step relative supply errors per country, used to start the AR simulation
    e0_hist = {}
    for country in ['NET', 'GER', 'BEL']:
        e0_hist[country] = tree_scen_generator.df_obs_fe[country].iloc[:,0].to_numpy()

    #define the periods in the instance
    period_set = set()
    for machine in map_machines.values():
        if machine.active and machine.capacity:
            period_set.update(machine.capacity.keys())
    sorted_dates = list(sorted(period_set))

    #provide the specifications for scenario construction by fitting models
    supply_specs, demand_specs, price_specs, = tree_scen_generator.build_dataframe_forall_param(target_products = set_contract_products, dates = sorted_dates, supply_obs=e0_hist, target_countries=['NET', 'GER', 'BEL'], map_products=map_products, map_locations=map_locations, price_obs = {})

    # the same specifications without price uncertainty (computed, but not used below)
    tree_scen_generator.include_price_uncertainty = False
    supply_specs_pf, demand_specs_pf, price_specs_pf = tree_scen_generator.build_dataframe_forall_param(target_products = set_contract_products, dates = sorted_dates, supply_obs=e0_hist, target_countries=['NET', 'GER', 'BEL'], map_products=map_products, map_locations=map_locations, price_obs = {})
    tree_scen_generator.include_price_uncertainty = True

    scen_keep_stage = 5   # scenarios kept per stage, only used when keep_stage is empty
    out_sample_n = 2000

    # output files of this experiment
    csv_summary = f'evaluation_summary_{experiment}.csv'
    csv_contract_volumes = f'contract_volumes_{experiment}.csv'

    for ctr_penalty, ctr_scale, spot_market_ratio in itertools.product(preset["penalty_ratio"], preset["ctr_scaling"], preset["spot_market_factor"]):
        m_long_ctr = 100 * ctr_scale
        l_long_ctr = 150 * ctr_scale
        long_premium = {5:m_long_ctr, 7: l_long_ctr}
        price_beta = 200 * ctr_scale

        tree_scen_generator.price_beta = price_beta
        tree_scen_generator.long_premium = long_premium
        tree_scen_generator.contract_breach_factor = ctr_penalty
        
        # first-stage short contract prices and penalties: taken from the root of a 1000-scenario fan
        # and copied to every tree of this setting, so all models see the same first-stage prices
        root_ctr_price_tree = tree_scen_generator.build_scenario_fan(supply_specs=supply_specs, demand_specs=demand_specs, price_specs=price_specs, dates=sorted_dates,
                                                                stage_periods=[], n_scenarios=1000, scen_keep=1000, keep_stage=[1000], random_state=10000, unc_scenario = unc_scenario)
        ctr_price_root = root_ctr_price_tree.root

        for (ms_stage, kept_stage_scen) in preset["tree_structures"]:
            # out-of-sample paths: single-path trees with the same stage structure
            out_sample_scenarios = []
            for num_tree in range(out_sample_n):
                scen = tree_scen_generator.build_scenario_fan(supply_specs=supply_specs, demand_specs=demand_specs, price_specs=price_specs, dates=sorted_dates,
                                                                stage_periods=ms_stage, n_scenarios=1, scen_keep=1, random_state=num_tree + 100, unc_scenario = unc_scenario)
                set_root_contract_prices(scen, ctr_price_root)
                out_sample_scenarios.append(scen)

            for i in preset["random_seeds"]:
                # scenario tree of the multi-stage model for this seed
                ms_tree = tree_scen_generator.build_scenario_fan(supply_specs=supply_specs, demand_specs=demand_specs, price_specs=price_specs, dates=sorted_dates, random_state=i,
                                                                stage_periods=ms_stage, n_scenarios=n_scenarios, scen_keep=scen_keep_stage, unc_scenario = unc_scenario, keep_stage=kept_stage_scen)
                set_root_contract_prices(ms_tree, ctr_price_root)

                pf_tree = tree_scen_generator.build_ev_scenario_tree(tree=ms_tree, dates=sorted_dates)
                set_root_contract_prices(pf_tree, ctr_price_root)
                
                det_model = FORWARDS_nested(map_products=map_products, map_recipes=map_recipes, map_machines=map_machines, map_locations=map_locations, gurobi_routes=gurobi_routes, route_costs=route_costs,
                                                scenario_tree=pf_tree, contract_duration=contract_duration, mapping_map=mapping_map, include_bigM=include_bigM, soft_capacity=soft_capacity, include_slacks=include_slacks,
                                                include_sunk=include_sunk, fix_relaxed=include_fixed_var, include_external_buy=include_external_buy,
                                                max_periods_long_ctr=max_periods_long_ctr, max_periods_shrt_ctr=max_periods_shrt_ctr,
                                                component_factors=milk_ratios, spot_market_factor=spot_market_ratio)
                det_model.build()

                # stochastic model: nested Benders, or the extensive form when use_nb_algorithm is False.
                # tol_abs, tol_rel and max_iter given here are not used: solve() gets max_iter and max_gap.
                if use_nb_algorithm:
                    ms_model = NestedBendersFORWARDS(map_products=map_products, map_recipes=map_recipes, map_machines=map_machines, map_locations=map_locations,
                                                gurobi_routes=gurobi_routes, route_costs=route_costs, scenario_tree=ms_tree, mapping_map=mapping_map,
                                                include_bigM=include_bigM, soft_capacity=soft_capacity, include_slacks=include_slacks, contract_duration=contract_duration,
                                                include_sunk=include_sunk, fix_relaxed=include_fixed_var, include_external_buy=include_external_buy,
                                                tol_abs=1e6, tol_rel=1e-5, max_iter=300, component_factors=milk_ratios,max_periods_long_ctr=max_periods_long_ctr, 
                                                max_periods_shrt_ctr=max_periods_shrt_ctr, spot_market_factor=spot_market_ratio)
                    ms_model.build()
                else:
                    ms_model = FORWARDS_nested(map_products=map_products, map_recipes=map_recipes, map_machines=map_machines, map_locations=map_locations, gurobi_routes=gurobi_routes, route_costs=route_costs,
                                                scenario_tree=ms_tree, contract_duration=contract_duration, mapping_map=mapping_map, include_bigM=include_bigM, soft_capacity=soft_capacity, include_slacks=include_slacks,
                                                include_sunk=include_sunk, fix_relaxed=include_fixed_var, include_external_buy=include_external_buy,
                                                max_periods_long_ctr=max_periods_long_ctr, max_periods_shrt_ctr=max_periods_shrt_ctr,
                                                component_factors=milk_ratios, spot_market_factor=spot_market_ratio)
                    ms_model.build()
            
                stoch_eval = Stochastic_Evaluation(scenario_tree=ms_tree, pf_scenario_tree=pf_tree, ms_model=ms_model, det_model=det_model, oos_trees=out_sample_scenarios,
                                                   contract_volumes_file=csv_contract_volumes)
                evaluation_dict, cat_values_obj_rp, cat_values_obj_eev, solve_stats, oos_list = stoch_eval.run_evaluation_in_sample(max_iter=max_iter, max_gap = max_gap)

                num_stages = len(ms_stage) + 1
                row = {'evaluation method': 'in-sample', 'NB_algorithm_used': use_nb_algorithm, 'ms_stages': str(ms_stage), '#_ms_stages': num_stages, 'kept_stage_scen': str(kept_stage_scen), 'price_unc': include_price_uncertainty, 'supply_unc': unc_scenario,
                    'RP': evaluation_dict['RP_breakdown'], 'EEV': evaluation_dict['EEV_breakdown'], 'WS': evaluation_dict['WS_breakdown'],
                    'EVPI': evaluation_dict['EVPI_breakdown'], 'VSS': evaluation_dict['VSS_breakdown'],
                    'RP_oos': evaluation_dict['RP_oos'], 'EEV_oos': evaluation_dict['EEV_oos'], 'WS_oos': evaluation_dict['WS_oos'],
                    'EVPI_oos': evaluation_dict['EVPI_oos'], 'VSS_oos': evaluation_dict['VSS_oos'], 'del_ratio_rp': evaluation_dict['del_ratio_rp'], 'del_ratio_eev': evaluation_dict['del_ratio_eev'],'n_oos': len(out_sample_scenarios),
                    'max_gap': max_gap, 'max_iter': max_iter, 'contract_penalty': ctr_penalty, 'contract_price_scale': ctr_scale, 'spot_market_factor': spot_market_ratio}

                # solve statistics of the RP and EEV runs
                for method, stats in solve_stats.items():
                    for name, value in stats.items():
                        row[f'{method}_{name}'] = value

                df = pd.DataFrame([row])

                # rewrite the whole file so rows written before new columns were added stay aligned with the header
                if Path(csv_summary).exists():
                    df = pd.concat([pd.read_csv(csv_summary), df], ignore_index=True)
                df.to_csv(csv_summary, index = False)

                df_oos = pd.DataFrame(oos_list)
                csv_file_oos = f'evaluation_oos_{experiment}_{str(ms_stage)}.csv'
                if Path(csv_file_oos).exists():
                    df_oos = pd.concat([pd.read_csv(csv_file_oos), df_oos], ignore_index=True)
                df_oos.to_csv(csv_file_oos, index = False)

                # --- free memory before next seed ---
                for obj in (stoch_eval, ms_model, det_model):
                    dispose_gurobi(obj)
                del stoch_eval, ms_model, det_model, ms_tree, pf_tree, oos_list, df, df_oos
                gc.collect()

            del out_sample_scenarios
            gc.collect()

        del root_ctr_price_tree, ctr_price_root
        gc.collect()

    

