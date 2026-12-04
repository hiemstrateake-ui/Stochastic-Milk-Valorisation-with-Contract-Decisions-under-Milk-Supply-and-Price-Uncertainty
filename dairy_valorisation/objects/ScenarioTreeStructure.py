"""
Scenario tree data structure for the multi-stage stochastic model.

A tree is a set of TreeNode objects. Every node covers a window of periods and holds the
supply, demand and prices of those periods on its branch. The root covers the first period
only and holds no operational data: the contracts for the first period are signed in the root,
the operational decisions are made in its children. Contract prices are added to the nodes by
ScenarioTreeScenarios.generate_contract_paths_for_tree (Uncertainty_analysis/scenario_tree.py).
"""


import numpy as np


class TreeNode:
    """
    One node of the scenario tree.

    node_id    : unique ID (the root has ID 0)
    parent     : parent TreeNode (None for the root)
    stage      : depth in the tree (root = 0)
    start_h, end_h : the node covers the periods with index start_h, ..., end_h - 1
    cond_prob  : probability of the node given its parent
    state      : last simulated errors, used by build_scenario_tree_forward to continue the
        AR recursions in the children (empty otherwise)
    supply_path, ext_supply_path : {(period, raw_milk_id, supply_area): volume}
    demand_path : {(period, product, sales_location, tranche): demand}
    price_path  : {(period, product, sales_location, tranche): price}
    price_contract, penalty_contract : {(t_sign, t_del, product, location, c): price / penalty}
        of the short contracts that can be signed in this node
    price_long_contract, penalty_long_contract : {(t_del, product, location, c): price / penalty}
        of the long contracts that deliver in this node
    children   : list of child TreeNodes
    """
    def __init__(self, node_id, parent_node, stage, start_h, end_h, cond_prob, state: dict, path_supply: dict, path_demand: dict, path_price: dict,
                 path_ext_supply: dict = None, path_price_contract: dict = None, path_penalty_contract: dict = None, path_price_long_ctr: dict = None,
                 path_penalty_long_ctr: dict = None, children: list['TreeNode'] | None = None):
        self.node_id = node_id
        self.parent = parent_node
        self.stage = stage # hoe diep je in de boom zit 
        self.start_h = start_h # welk tijdsmoment de node begint ff specificeren of dit operationeel of besl is
        self.end_h = end_h
        self.cond_prob = cond_prob
        self.probability = None
        self.state = state # staat van de parent node om makkelijk te maken voor nested benders
        self.supply_path = path_supply
        self.ext_supply_path = path_ext_supply if path_ext_supply is not None else {}
        self.demand_path = path_demand
        self.price_path = path_price
        self.price_contract = path_price_contract if path_price_contract is not None else {}
        self.penalty_contract = path_penalty_contract if path_penalty_contract is not None else {}
        self.price_long_contract = path_price_long_ctr if path_price_long_ctr is not None else {}
        self.penalty_long_contract = path_penalty_long_ctr if path_penalty_long_ctr is not None else {}
        self.children = children if children is not None else []   # list of child TreeNodes

    def prob(self):
        """
        Unconditional probability of the node (product of the conditional probabilities on the path
        from the root), cached.
        """
        if self.probability is None:
            self.probability = self.cond_prob if self.parent is None else self.cond_prob * self.parent.prob()
        return self.probability

    def is_root(self):
        """True for the root."""
        return self.parent is None

    def is_leaf(self):
        """True for a node without children."""
        return len(self.children) == 0

    def add_child(self, child_node):
        """Append a child node."""
        self.children.append(child_node)

    def scale_children_probs(self):
        """
        Normalise the conditional probabilities of the children so they sum to 1; the last
        child gets the remainder, so the sum is exactly 1.
        """
        # not required for the leaves
        if not self.children:
            return
        sum_cond = sum(child.cond_prob for child in self.children)

        for child in self.children:
            child.cond_prob = child.cond_prob / sum_cond
            child.probability = None

        if len(self.children) > 1:
            sum_except_last = sum(child.cond_prob for child in self.children[:-1])
            self.children[-1].cond_prob = 1.0 - sum_except_last
            self.children[-1].probability = None

    def to_string(self):
        """Print a short summary of the node (used for debugging)."""
        children_ids = [node.node_id for node in self.children]
        parent_id = self.parent.node_id if self.parent else -1
        sum_prob_children = [node.prob() for node in self.children]
        keys_supply = set(t for (t,m_id,a) in self.supply_path.keys())
        keys_ctr_pr = set(t_sign for (t_sign,t_del,d,l,c) in self.price_contract.keys())



        print(f' \n')
        print(f'========= Node =========\n'
                f'node_id: {self.node_id}, probability: {self.prob()} \n'
                f'parent_node: {parent_id}, children: {children_ids}, sum_probabiltiy children: {sum(sum_prob_children)} \n'
                f'Period h_start: {self.start_h} - {self.end_h}'
                f'supply_path ({len(self.supply_path.keys())}): \n' #{self.supply_path}
                f'demand_path ({len(self.demand_path.keys())}) \n'
                f'price_path  ({len(self.price_path.keys())}) \n'
                f'ctr_shrt_price ({len(self.price_contract.keys())})'
                f'contract_path ({len(self.price_contract.keys())})')
        print(f'length supply t: {len(keys_supply)}, length contr keys: {len(keys_ctr_pr)}')

    def print_contracts(self, product_id):
        """
        Print a table with the short and long contract prices, maximum volumes and penalties of one
        product in this node.
        """
        import pandas as pd
        records = []

        set_periods_price_ctr = set()
        set_demand = set()
        for key, price in self.price_contract.items():
            t_sign, t_del, d, l, tr = key
            set_periods_price_ctr.add(t_sign)

        for key, demand in self.demand_path.items():
            t_del, d, l, tr = key
            set_demand.add(t_del)

        set_demand = sorted(set_demand)
        set_periods_price_ctr = sorted(set_periods_price_ctr)

        print(f'periods in contract prices({len(set_periods_price_ctr)}): {set_periods_price_ctr}')
        print(f'periods in demand({len(set_demand)}): {set_demand}')

        # 1. Process regular short-term contracts
        for key, price in self.price_contract.items():
            # Unpack the 5-tuple key
            t_sign, t_del, d, l, tr = key
            if d != product_id:
                continue
            
            # Fetch penalty, default to 0 if missing
            penalty = self.penalty_contract.get(key, 0.0)
            
            # Fetch volume from demand path (assuming keys match)
            max_volume = self.demand_path.get((t_del, d, l, tr))

            records.append({
                'Scenario': self.node_id,  # Using node_id as the scenario identifier here
                'Sign_Date': t_sign,
                'Deliver_Date': t_del,
                'Product': d,
                'Location': l,
                'Tranche': tr,
                'Contract_Price': price,
                'Max_Volume': max_volume,
                'Penalty': penalty
            })

        # 2. Process long-term contracts
        for key, price in self.price_long_contract.items():
            # long contract keys have no signing period: (t_del, d, l, c)
            t_del, d, l, c = key 
            if d != product_id:
                continue
            penalty = self.penalty_long_contract.get(key, 0.0)
            max_volume = self.demand_path.get((t_del, d, l, c), 0.0)

            records.append({
                'Scenario': self.node_id,
                'Sign_Date': 'N/A', # long contracts are signed in an ancestor node, the key has no signing period
                'Deliver_Date': t_del,
                'Product': d,
                'Location': l,
                'Tranche': c,
                'Contract_Price': price,
                'Max_Volume': max_volume,
                'Penalty': penalty
            })

        if not records:
            print(f"No contracts found at Node {self.node_id}")
            return

        df = pd.DataFrame(records)

        # Sort by Sign_Date, Tranche, and then Delivery Date for a clean chronological view
        if 'Sign_Date' in df.columns and 'Deliver_Date' in df.columns:
            df = df.sort_values(by=['Sign_Date', 'Tranche', 'Deliver_Date'])

        # Print the formatted table
        print(df.to_string(index=False))


class ScenarioTreeStructure:
    """A scenario tree: a dict of TreeNodes by node_id and a reference to the root."""
    def __init__(self):
        self.nodes = {} # dict with int -> TreeNode
        self.root = None
        self._next_node_id = 0

    def _new_id(self):
        """Next free node ID."""
        node_id = self._next_node_id
        self._next_node_id += 1
        return node_id

    def create_root(self, state: dict, path_supply: dict, path_demand: dict, path_price: dict, start_h: int, end_h: int, cond_prob:float = 1.0):
        """Create and register the root node (probability 1; the cond_prob argument is not used)."""
        node = TreeNode(node_id=self._new_id(), parent_node=None, stage=0, start_h=start_h, end_h=end_h, cond_prob=1.0, state=state, path_supply=path_supply, path_demand=path_demand, path_price=path_price, children=[],
                        path_ext_supply=None)
        self.root = node
        self.nodes[node.node_id] = node
        return node

    def create_child(self, parent: TreeNode, stage: int, start_h: int, end_h: int,cond_prob: float, state: dict, path_supply: dict, path_demand: dict, path_price: dict, path_ext_supply: dict = None):
        """Create a child of parent with the given data, register it and return it."""
        child = TreeNode(self._new_id(), parent, stage, start_h, end_h, cond_prob, state, path_supply, path_demand, path_price, children=[], path_ext_supply=path_ext_supply)
        parent.add_child(child)
        self.nodes[child.node_id] = child
        return child

    def get_node(self, node_id):
        """Node with ID node_id (None if it does not exist)."""
        return self.nodes.get(node_id)

    def get_parent(self, node_id: int):
        """Parent node of node_id."""
        return self.nodes[node_id].parent

    def get_children(self, node_id: int):
        """Children of node_id."""
        return self.nodes[node_id].children

    def get_ancestors(self, node_id: int):
        """All nodes on the path from the root to node_id (root first, node_id last)."""
        chain = []
        node = self.nodes[node_id]
        while node is not None:
            chain.append(node)
            node = node.parent
        return list(reversed(chain))

    def get_leaves(self):
        """All leaf nodes (TreeNode objects); every leaf is one scenario."""
        return [n for n in self.nodes.values() if n.is_leaf()]

    def get_node_at_stage(self, node_id, stage):
        """The node at the given stage on the path from the root to node_id (a TreeNode)."""
        return [n for n in self.get_ancestors(node_id) if n.stage <= stage][-1]

    # one generic walker, three thin wrappers -- avoids tripling the concat logic
    def get_full_path(self, node_id, attr: str, key_suffix: tuple):
        """
        Values of one series over the whole path from the root to node_id, as an array sorted by
        period. attr is the node attribute (e.g. 'supply_path') and key_suffix the part of the key
        after the period, e.g. (raw_milk_id, area).
        """
        entries = {}
        for n in self.get_ancestors(node_id):
            for k, v in getattr(n, attr).items():
                t, *rest = k
                if tuple(rest) == key_suffix:
                    entries[t] = v
        return np.array([entries[t] for t in sorted(entries)])

    def get_full_supply_path(self, node_id, m_id, area):
        """Supply of raw milk m_id in area over the path from the root to node_id."""
        return self.get_full_path(node_id, "supply_path", (m_id, area))

    def get_full_price_path(self, node_id, d, l, tr):
        """Price of (d, l, tr) over the path from the root to node_id."""
        return self.get_full_path(node_id, "price_path", (d, l, tr))

    def get_full_demand_path(self, node_id, d, l, tr):
        """Demand of (d, l, tr) over the path from the root to node_id."""
        return self.get_full_path(node_id, "demand_path", (d, l, tr))

    # NOTE: identical duplicate of get_full_price_path above
    def get_full_price_path(self, node_id, d, l, tr):
        """Price of (d, l, tr) over the path from the root to node_id."""
        return self.get_full_path(node_id, "price_path", (d, l, tr))

    def build_node_of_mapping(self, stage_periods) -> dict[int, dict[int, int]]:
        """{stage k: {scenario index w: ID of the node at stage k on the path of leaf w}}."""
        leaves = self.get_leaves()
        return {
            k: {w: self.get_node_at_stage(leaf.node_id, k).node_id for w, leaf in enumerate(leaves)}
            for k in range(len(stage_periods) + 1)
        }

    def leaf_probabilities(self) -> dict[int, float]:
        """{leaf node_id: probability of the scenario}."""
        return {leaf.node_id: leaf.prob() for leaf in self.get_leaves()}

    def get_leaf_path(self, leaf_id):
        """Nodes of one scenario, from the root to the leaf."""
        return [n for n in self.get_ancestors(leaf_id)] # list[TreeNode], root first

    def leaf_path_dict(self):
        """{leaf node_id: list of nodes from the root to the leaf}."""
        return {leaf.node_id: self.get_leaf_path(leaf.node_id) for leaf in self.get_leaves()}
        

    def get_descendants_covering(self, node_id, t_idx_start, t_idx_end):
        """
        All nodes in the subtree of node_id (node_id included) whose period window overlaps the
        period indices [t_idx_start, t_idx_end). The root is skipped, since it holds no prices.
        """
        periods = []
        nodes = [self.nodes[node_id]]
        while nodes:
            n = nodes.pop()
            if n.parent is not None and n.start_h < t_idx_end and n.end_h> t_idx_start:
                periods.append(n)
            nodes.extend(n.children)
        return periods

