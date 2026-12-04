"""
Analysis of a solved multi-stage model (FORWARDS_nested or NestedBendersFORWARDS): objective
breakdown with the standard deviation over the scenarios, profit distribution and CVaR, signed
contract volumes, met and unmet demand, and machine occupancy. Used in the __main__ block of
extensive_gurobi_model.py.
"""

import math
import collections
import numpy as np
import pandas as pd
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
from scipy.stats import norm

class Multi_stage_computer:
    """
    Statistics and plots of one solution.

    results           : solution dict of model.get_solution()
    model             : the solved model (its tree, parameters and settings are used)
    component_factors : {product: {(component, period): factor}}, raw milk and cream content per
        unit of product, used to express volumes as raw milk or cream equivalent
    """
    # volume_unit -> (column in contract df, (met, unmet) columns in demand df, axis label)
    volume_units = {
        'product': ('Weighted_volume', ('Expected_Met', 'Expected_Unmet'), 'product volume'),
        'milk': ('Weighted_rm', ('Weighted_rm_met', 'Weighted_rm_unmet'), 'raw milk equivalent'),
        'cream': ('Weighted_cr', ('Weighted_cr_met', 'Weighted_cr_unmet'), 'cream equivalent'),
    }

    def __init__(self, results, model, component_factors: dict = {}):
        self.results = results
        self.model = model
        self.tree = model.tree
        self.contract_duration = model.contract_duration
        self.component_factors = component_factors
        self.epsilon = 1e-4

    def _volume_unit(self, volume_unit):
        """Columns and axis label for volume_unit ('product', 'milk' or 'cream')."""
        if volume_unit not in self.volume_units:
            raise ValueError(f"volume_unit must be one of {list(self.volume_units)}, got {volume_unit!r}")
        return self.volume_units[volume_unit]

    def _build_category_node_values(self):
        """
        Raw (probability-unweighted) contribution of each objective category at each tree node.
        Summing a category's raw values weighted by node.prob() gives its expected value; summing
        them along one leaf's root-to-leaf path gives that scenario's realized value -- the basis
        for both the per-category standard deviation (get_objective_breakdown) and the per-scenario
        profit distribution (get_profit_distribution).

        Also stores the probability-weighted raw milk and cream equivalent of the sales per tranche
        in self.milk_volumes and self.cream_values.
        """
        results = self.results
        model = self.model
        tree = self.tree

        category_node_values = collections.defaultdict(lambda: collections.defaultdict(float))
        self.cream_values = collections.defaultdict(lambda: collections.defaultdict(float))
        self.milk_volumes = collections.defaultdict(lambda: collections.defaultdict(float))

        for (t, d, l, tr, n_id), val in results['x_sale'].items():
            price = tree.nodes[n_id].price_path.get((t, d, l, tr))
            node_prob = tree.nodes[n_id].prob()

            # raw milk and cream equivalent of the sold volume (probability weighted)
            avg_factor_cr = self.component_factors.get(d, {}).get(('Cream', t), 0.0)
            avg_factor_rm = self.component_factors.get(d, {}).get(('Raw_Milk', t), 0.0)
            self.cream_values[tr][(t,d,l,n_id)] += avg_factor_cr * val * node_prob
            self.milk_volumes[tr][(t,d,l,n_id)] += avg_factor_rm * val * node_prob
            if price:
                raw_value = price * val
                if tr == 1:
                    category_node_values['x_sale_revenue'][n_id] += raw_value

                elif tr == 2:
                    category_node_values['spot market revenue'][n_id] += raw_value * model.spot_market_factor
                elif tr == 4 and d != 'Milk_Permeate':
                    category_node_values['x_sale_sunk'][n_id] -= model.sunk_penalty * val
                else:
                    category_node_values['x_sale_other'][n_id] += raw_value

        # y production cost
        for (t, i, r, l, n_id), val in results['y'].items():
            cost = model.p_prod.get(r, 0.0)
            if cost:
                category_node_values['production_cost'][n_id] -= cost * val

        # x_trans cost
        for (t, d, l_from, l_to, n_id), val in results['x_trans'].items():
            cost = model.c_transport.get((d, l_from, l_to), 0.0)
            if cost:
                category_node_values['transport_cost'][n_id] -= cost * val

        # x_buy cost
        for (t, d, l, tr, n_id), val in results['x_buy'].items():
            price = model.p_buy.get((t, d, tr), 0.0)
            if price:
                category_node_values['buy_cost'][n_id] -= price * val

        # external buy cost
        if model.include_external_buy:
            for (t, d, l, n_id), val in results.get('x_external_supply', {}).items():
                category_node_values['external_buy_cost'][n_id] -= model.ext_buy_penalty * val

        # soft-capacity overload penalty
        if model.soft_capacity:
            for (t, r, n_id), val in results.get('r_overload', {}).items():
                cost = model.r_penalty.get(r, 0.0)
                if cost:
                    category_node_values['soft_capacity_penalty'][n_id] -= cost * val

        # fixed-demand relaxation penalty
        if model.fix_relax:
            for (t, d, l, tr, n_id), val in results.get('fix_relaxed', {}).items():
                price = tree.nodes[n_id].price_path.get((t, d, l, tr), 0.0)
                if model.rel_penalty and price:
                    category_node_values['fix_relax_penalty'][n_id] -= (model.rel_penalty * price) * val

        # x_sale_contract revenue
        for (t_sign, t_del, d, l, tr, n_sign, n_id), val in results.get('x_sale_contract', {}).items():
            price = tree.nodes[n_sign].price_contract.get((t_sign, t_del, d, l, tr))
            category_node_values['x_sale_contract_revenue'][n_id] += price * val

            node_prob = tree.nodes[n_id].prob()
            avg_factor_cr = self.component_factors.get(d, {}).get(('Cream', t_del), 0.0)
            avg_factor_rm = self.component_factors.get(d, {}).get(('Raw_Milk', t_del), 0.0)
            self.cream_values[tr][(t_del,d,l,n_sign,n_id)] += avg_factor_cr * val * node_prob
            self.milk_volumes[tr][(t_del,d,l,n_sign,n_id)] += avg_factor_rm * val * node_prob

        # u_contract penalty
        for (t_sign, t_del, d, l, tr, n_sign, n_id), val in results.get('u_contract', {}).items():
            penalty = tree.nodes[n_sign].penalty_contract.get((t_sign, t_del, d, l, tr))
            category_node_values['u_contract_penalty'][n_id] -= penalty * val

        # x_sale_long_contract revenue
        for (t_del, d, l, tr, n_id), val in results.get('x_sale_contract_long', {}).items():
            price = tree.nodes[n_id].price_long_contract.get((t_del, d, l, tr), 0.0)
            if price:
                category_node_values['x_sale_long_contract_revenue'][n_id] += price * val
            
            node_prob = tree.nodes[n_id].prob()
            avg_factor_cr = self.component_factors.get(d, {}).get(('Cream', t_del), 0.0)
            avg_factor_rm = self.component_factors.get(d, {}).get(('Raw_Milk', t_del), 0.0)
            self.cream_values[tr][(t_del,d,l,n_id)] += avg_factor_cr * val * node_prob
            self.milk_volumes[tr][(t_del,d,l,n_id)] += avg_factor_rm * val * node_prob

        # u_long_contract penalty
        for (t_del, d, l, tr, n_id), val in results.get('u_contract_long', {}).items():
            penalty = tree.nodes[n_id].penalty_long_contract.get((t_del, d, l, tr), 0.0)
            if penalty:
                category_node_values['u_long_contract_penalty'][n_id] -= penalty * val

        return category_node_values

    def _leaves_and_paths(self):
        """Leaves of the tree and, per leaf, the node IDs on its path from the root."""
        tree = self.tree
        leaves = tree.get_leaves()
        leaf_paths = {leaf.node_id: [n.node_id for n in tree.get_ancestors(leaf.node_id)] for leaf in leaves}
        return leaves, leaf_paths

    def _weighted_mean_std(self, node_values, leaves, leaf_paths):
        """
        Probability-weighted mean and standard deviation over the scenarios of a value given per
        node; the value of a scenario is the sum over the nodes on its path.
        """
        scenario_values = {
            leaf.node_id: sum(node_values.get(n_id, 0.0) for n_id in leaf_paths[leaf.node_id])
            for leaf in leaves
        }

        mean = sum(leaf.prob() * scenario_values[leaf.node_id] for leaf in leaves)
        variance = sum(leaf.prob() * (scenario_values[leaf.node_id] - mean) ** 2 for leaf in leaves)
        return mean, math.sqrt(variance)

    def get_objective_breakdown(self, verbose=True):
        """
        Expected value and standard deviation (over the scenarios) of every objective category and
        of the total. Prints a table when verbose. Returns {'mean', 'std', 'total_mean',
        'total_std'}.
        """
        tree = self.tree
        category_node_values = self._build_category_node_values()

        category_order = [
            'x_sale_revenue', 'spot market revenue', 'x_sale_sunk', 'x_sale_other',
            'production_cost', 'transport_cost', 'buy_cost', 'external_buy_cost',
            'soft_capacity_penalty', 'fix_relax_penalty', 'x_sale_contract_revenue',
            'u_contract_penalty', 'x_sale_long_contract_revenue', 'u_long_contract_penalty',
        ]

        other_mean = sum(tree.nodes[n_id].prob() * v for n_id, v in category_node_values.get('x_sale_other', {}).items())
        categories = [c for c in category_order if c != 'x_sale_other' or other_mean != 0]

        leaves, leaf_paths = self._leaves_and_paths()

        breakdown_mean = {}
        breakdown_std = {}
        for cat in categories:
            mean, std = self._weighted_mean_std(category_node_values.get(cat, {}), leaves, leaf_paths)
            breakdown_mean[cat] = mean
            breakdown_std[cat] = std

        # Sum-of-categories total, computed per scenario (not by combining
        # the per-category means/stds), so its deviation reflects genuine
        # cross-category correlation within each scenario.
        all_node_values = collections.defaultdict(float)
        for cat in categories:
            for n_id, val in category_node_values.get(cat, {}).items():
                all_node_values[n_id] += val
        total_mean, total_std = self._weighted_mean_std(all_node_values, leaves, leaf_paths)

        if verbose:
            print(f"{'Category':40s} {'Mean':>18s} {'Std Dev':>18s}")
            print("-" * 78)
            for cat in categories:
                print(f'{cat:40s} {breakdown_mean[cat]:18,.2f} {breakdown_std[cat]:18,.2f}')
            print("-" * 78)
            print(f"{'Sum of categories:':40s} {total_mean:18,.2f} {total_std:18,.2f}")

        return {
            'mean': breakdown_mean,
            'std': breakdown_std,
            'total_mean': total_mean,
            'total_std': total_std,
        }

    def plot_objective_confidence_interval(self, confidence=0.95, breakdown=None):
        """Bar chart of every objective category's expected value (plus the
        Total), each with an error bar spanning the given confidence
        interval (normal approximation: mean +/- z * std, using the
        probability-weighted std from get_objective_breakdown)."""
        if breakdown is None:
            breakdown = self.get_objective_breakdown(verbose=False)

        z = norm.ppf(0.5 + confidence / 2)

        rows = [
            {'Category': cat, 'Mean': mean, 'CI': z * breakdown['std'][cat]}
            for cat, mean in breakdown['mean'].items()
        ]
        rows.append({'Category': 'Total', 'Mean': breakdown['total_mean'], 'CI': z * breakdown['total_std']})
        plot_df = pd.DataFrame(rows)

        fig = px.bar(
            plot_df, x='Category', y='Mean', error_y='CI',
            title=f'Objective breakdown with {confidence:.0%} confidence interval',
            labels={'Mean': 'Expected value'}
        )
        fig.update_layout(xaxis_tickangle=-35)
        fig.show()
        return fig

    # ------------------------------------------------------------------
    # Profit distribution, expected profit and CVaR
    # ------------------------------------------------------------------

    def get_profit_distribution(self):
        """Per-scenario (leaf) total objective value ('profit'), each with
        its own scenario probability -- the full distribution underlying the
        single expected value reported by get_objective_breakdown."""
        category_node_values = self._build_category_node_values()
        all_node_values = collections.defaultdict(float)
        for node_values in category_node_values.values():
            for n_id, val in node_values.items():
                all_node_values[n_id] += val

        leaves, leaf_paths = self._leaves_and_paths()
        rows = [{
            'leaf_id': leaf.node_id,
            'Probability': leaf.prob(),
            'Profit': sum(all_node_values.get(n_id, 0.0) for n_id in leaf_paths[leaf.node_id]),
        } for leaf in leaves]
        return pd.DataFrame(rows)

    def get_expected_profit_and_cvar(self, alpha=0.95, df=None):
        """alpha: confidence level, e.g. 0.95 -> CVaR/VaR are computed over
        the worst (1 - alpha) = 5% probability-weighted tail of outcomes.
        CVaR_alpha (expected shortfall) is the probability-weighted average
        profit within that tail; VaR_alpha is the profit at its boundary."""
        if df is None:
            df = self.get_profit_distribution()
        if df.empty:
            return {'expected_profit': 0.0, 'var': 0.0, 'cvar': 0.0, 'alpha': alpha}

        df = df.sort_values('Profit').reset_index(drop=True)
        total_prob = df['Probability'].sum()
        probabilities = df['Probability'] / total_prob if total_prob else df['Probability']

        expected_profit = (df['Profit'] * probabilities).sum()

        tail_mass = 1.0 - alpha
        cum_prob = 0.0
        tail_weighted_sum = 0.0
        var = df['Profit'].iloc[0]
        for profit, prob in zip(df['Profit'], probabilities):
            if cum_prob >= tail_mass:
                break
            take = min(prob, tail_mass - cum_prob)
            tail_weighted_sum += take * profit
            cum_prob += take
            var = profit

        cvar = tail_weighted_sum / tail_mass if tail_mass > 0 else df['Profit'].iloc[0]

        return {'expected_profit': expected_profit, 'var': var, 'cvar': cvar, 'alpha': alpha}

    def plot_profit_cvar(self, alpha=0.95, df=None, n_dist_bins=20):
        """Left panel: risk profile of profit across scenarios (each scenario
        is a bar positioned by cumulative probability, sorted worst-to-best,
        i.e. the inverse CDF of profit), with the worst (1 - alpha) tail
        highlighted and expected profit / CVaR drawn as reference lines.
        Right panel: the same y-axis, rotated 90 degrees into a
        probability-weighted histogram, showing how profit is distributed
        across scenarios."""
        if df is None:
            df = self.get_profit_distribution()
        if df.empty:
            print('No profit distribution to plot.')
            return None

        stats = self.get_expected_profit_and_cvar(alpha=alpha, df=df)

        plot_df = df.sort_values('Profit').reset_index(drop=True).copy()
        total_prob = plot_df['Probability'].sum()
        plot_df['Probability'] = plot_df['Probability'] / total_prob if total_prob else plot_df['Probability']
        plot_df['cum_prob_end'] = plot_df['Probability'].cumsum()
        plot_df['cum_prob_start'] = plot_df['cum_prob_end'] - plot_df['Probability']
        plot_df['cum_prob_mid'] = (plot_df['cum_prob_start'] + plot_df['cum_prob_end']) / 2

        tail_mass = 1.0 - alpha
        in_tail = plot_df['cum_prob_start'] < tail_mass

        # Explicit, tight y-range: a bar trace otherwise auto-includes 0 in
        # its axis range, which flattens the visible variation whenever
        # profit values sit far from 0.
        y_min, y_max = plot_df['Profit'].min(), plot_df['Profit'].max()
        span = y_max - y_min
        pad = span * 0.08 if span > 0 else max(abs(y_max), 1.0) * 0.08
        y_range = [y_min - pad, y_max + pad]

        fig = make_subplots(
            rows=1, cols=2, shared_yaxes=True,
            column_widths=[0.78, 0.22], horizontal_spacing=0.03,
            subplot_titles=('Profit by cumulative probability', 'Distribution'),
        )

        for mask, color, name in [
            (in_tail, '#C62828', f'Worst {tail_mass:.0%} (CVaR tail)'),
            (~in_tail, '#1E88E5', 'Rest of scenarios'),
        ]:
            subset = plot_df[mask]
            if subset.empty:
                continue
            fig.add_bar(
                x=subset['cum_prob_mid'], y=subset['Profit'], width=subset['Probability'],
                marker_color=color, name=name,
                hovertemplate='Cumulative probability: %{x:.2%}<br>Profit: %{y:,.0f}<extra></extra>',
                row=1, col=1,
            )

        # Rotated (probability-weighted) histogram of profit outcomes, sharing
        # the left panel's y-range so the two line up.
        counts, bin_edges = np.histogram(
            plot_df['Profit'], bins=n_dist_bins, range=y_range, weights=plot_df['Probability']
        )
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        fig.add_bar(
            x=counts, y=bin_centers, orientation='h',
            marker_color='#90A4AE', showlegend=False, width=(bin_edges[1] - bin_edges[0]) * 0.9,
            hovertemplate='Probability mass: %{x:.2%}<br>Profit: %{y:,.0f}<extra></extra>',
            row=1, col=2,
        )

        for col in (1, 2):
            fig.add_hline(y=stats['expected_profit'], line_dash='dash', line_color='black', row=1, col=col)
            fig.add_hline(y=stats['cvar'], line_dash='dot', line_color='#C62828', row=1, col=col)

        fig.add_annotation(x=0.02, y=stats['expected_profit'], xanchor='left', yshift=10,
                            text=f"Expected profit: {stats['expected_profit']:,.0f}",
                            showarrow=False, row=1, col=1)
        fig.add_annotation(x=0.02, y=stats['cvar'], xanchor='left', yshift=-10,
                            text=f"CVaR {alpha:.0%}: {stats['cvar']:,.0f}", font=dict(color='#C62828'),
                            showarrow=False, row=1, col=1)

        fig.update_yaxes(range=y_range, title_text='Profit (objective value)', row=1, col=1)
        fig.update_yaxes(range=y_range, row=1, col=2)
        fig.update_xaxes(title_text='Cumulative probability (scenarios sorted worst to best)', row=1, col=1)
        fig.update_xaxes(title_text='Probability mass', row=1, col=2)

        fig.update_layout(
            title=f'Expected profit vs. CVaR ({alpha:.0%})',
            bargap=0,
        )
        fig.show()
        return fig

    def operational_statistics(self):
        """
        Print and return summary statistics: expected unmet fixed demand, average machine occupancy
        and contract fulfilment rate per contract type.
        """
        #Expected value fixed relax demand
        expected_unmet_fixed, unmet_fixed_by_product = self.get_expected_unmet_fixed_demand(verbose=False)

        #Occupancy rate of machine (only with limited capacity)
        occupancy_df = self.get_expected_machine_occupancy()
        occupancy_by_machine = (
            occupancy_df.groupby('Machine')['Expected_Occupancy_Rate'].mean()
            if not occupancy_df.empty else pd.Series(dtype=float)
        )

        #Rate of short and long contract demand
        fulfillment_df = self.get_demand_fulfillment()
        contract_df = fulfillment_df[fulfillment_df['Type'].str.contains('contract', case=False)]
        fulfillment_rate_by_type = (
            contract_df.groupby('Type').apply(
                lambda g: g['Expected_Met'].sum() / (g['Expected_Met'].sum() + g['Expected_Unmet'].sum())
                if (g['Expected_Met'].sum() + g['Expected_Unmet'].sum()) else 0.0
            ) if not contract_df.empty else pd.Series(dtype=float)
        )

        print(f'Expected unmet fixed demand (total): {expected_unmet_fixed:,.2f}')
        print(f'Average expected machine occupancy rate: {occupancy_by_machine.mean():.1%}' if not occupancy_by_machine.empty else 'No machine occupancy data.')
        print('Contract fulfillment rate (met / signed):')
        for contract_type, rate in fulfillment_rate_by_type.items():
            print(f'  {contract_type:30s} {rate:.1%}')

        return {
            'expected_unmet_fixed_demand': expected_unmet_fixed,
            'unmet_fixed_by_product': unmet_fixed_by_product,
            'occupancy_by_machine': occupancy_by_machine,
            'contract_fulfillment_rate_by_type': fulfillment_rate_by_type,
        }

    def extract_scenario_decisions(self, leaf_node_id):
        """
        Solution values of the nodes on the path of one scenario, in the same format as results.
        leaf_node_id must be a leaf.
        """
        tree = self.tree
        results = self.results

        if tree.nodes.get(leaf_node_id).is_leaf():
            node_id_path = [node.node_id for node in tree.get_ancestors(leaf_node_id)]
            scenario_results = {key: {} for key in results.keys()}
            for var_name, var_dict in results.items():
                for key, value in var_dict.items():
                    n_id = key[-1]
                    if n_id in node_id_path:
                        scenario_results[var_name][key] = value

        return scenario_results

    def get_deduplicated_contracts(self, df):
        """Remove duplicate rows from a contract DataFrame (from load_contract_signings)."""
        return df.drop_duplicates(subset=['Sign_date', 'Deliver_date', 'Product', 'Price', 'Contract','Volume',
                    'Weighted_cr', 'Weighted_rm','Probability', 'Weighted_volume'])

    def load_contract_signings(self, results_dict=None):
        """
        DataFrame of all signed contracts (z above epsilon): signing node, signing and delivery
        period, product, contract type, price, volume, probability and probability-weighted volume
        (also as raw milk and cream equivalent).
        """
        results = results_dict if results_dict is not None else self.results
        tree = self.tree
        signed_contracts = []

        var_positive = 0
        for key, volume in results.get('z_contract', {}).items():
            if volume > self.epsilon:
                var_positive += 1
                t_sign, t_del, d, l, c, n_id = key
                node = tree.nodes.get(n_id)
                price = node.price_contract.get((t_sign, t_del, d, l, c), 0.0)
                probability = node.prob()
                weighted_volume = probability * volume
                
                #milk and cream volumes
                avg_factor_cr = self.component_factors.get(d, {}).get(('Cream', t_del), 0.0)
                avg_factor_rm = self.component_factors.get(d, {}).get(('Raw_Milk', t_del), 0.0)
                weighted_rm = probability * volume * avg_factor_rm
                weighted_cr = probability * volume * avg_factor_cr

                signed_contracts.append({'node_id': n_id, 'Sign_date': t_sign,'Deliver_date': t_del,
                                        'Product': d, 'Contract': c, 'Price': price,'Volume': volume,
                                        'Weighted_cr': weighted_cr, 'Weighted_rm': weighted_rm, 
                                        'Probability': probability, 'Weighted_volume': weighted_volume})
                
        return pd.DataFrame(signed_contracts)

    def get_expanded_contract_volume(self, df):
        """
        Contract DataFrame with one row per delivery period: a long contract is repeated for every
        period of its duration (up to the end of the horizon). Adds the columns Type ('Long' or
        'Short') and Duration.
        """
        clean_df = self.get_deduplicated_contracts(df).copy()
        if clean_df.empty:
            return clean_df

        model_end_period = pd.Period(self.model.T[-1], freq='M')

        long_tr_keys = self.contract_duration.keys()
        clean_df['Type'] = clean_df['Contract'].apply(lambda x: 'Long' if x in long_tr_keys else 'Short')
        clean_df['Duration'] = clean_df['Contract'].apply(lambda x: self.contract_duration.get(x, 1))
        clean_df['Deliver_date'] = pd.to_datetime(clean_df['Deliver_date']).dt.to_period('M')

        # Repeat each contract row once per period of its Duration window.
        expanded_df = clean_df.loc[clean_df.index.repeat(clean_df['Duration'])].copy()

        # 0, 1, 2, ... within each repeated contract, to advance Deliver_date.
        time_increments = expanded_df.groupby(expanded_df.index).cumcount()

        expanded_df['Deliver_date'] = expanded_df['Deliver_date'] + time_increments
        expanded_df = expanded_df[expanded_df['Deliver_date'] <= model_end_period]

        return expanded_df

    def plot_hedging_heatmap(self, df, contract_types=None, volume_unit:str ='product'):
        """
        Heatmap of the expected signed volume per signing date and delivery date.

        contract_types: None to include both Long and Short contracts, or 'Long' / 'Short' / an
        iterable of these (e.g. ['Long']) to restrict the heatmap to a subset. Delivery volume is
        expanded across each contract's full duration window, so a long contract's volume appears
        under every period it delivers, not just its first delivery date.
        volume_unit: 'product', 'milk' or 'cream'.
        """
        value_col, _, unit_label = self.volume_units[volume_unit]
        expanded_df = self.get_expanded_contract_volume(df)
        if expanded_df.empty:
            print('No signed contracts to plot.')
            return None

        if contract_types is not None:
            if isinstance(contract_types, str):
                contract_types = [contract_types]
            expanded_df = expanded_df[expanded_df['Type'].isin(contract_types)]
            if expanded_df.empty:
                print(f'No signed contracts of type {list(contract_types)} to plot.')
                return None

        plot_df = expanded_df.copy()
        plot_df['Deliver_date'] = plot_df['Deliver_date'].dt.to_timestamp()

        # Pivot the data into a matrix (Y=Sign_date, X=Deliver_date, Values=Volume)
        pivot_df = plot_df.pivot_table(
            values=value_col,
            index='Sign_date',
            columns='Deliver_date',
            aggfunc='sum',
            fill_value=0
        )

        # Sort indices to ensure chronological flow
        pivot_df = pivot_df.sort_index(ascending=False) # Latest sign date at top
        pivot_df = pivot_df[sorted(pivot_df.columns)]

        type_label = ' & '.join(contract_types) if contract_types else 'All'
        fig = px.imshow(
            pivot_df,
            labels=dict(x="Delivery Date", y="Sign Date", color=f"Expected {unit_label}"),
            title=f"Hedging Lead-Time Heatmap: Sign Date vs. Delivery Date ({type_label}, {unit_label})",
            color_continuous_scale="Blues",
            text_auto=".0f" # Displays the volume number in the cell
        )

        fig.update_xaxes(side="top")
        fig.show()
        return fig

    def plot_contract_volume_bar(self, df, sign_period, volume_unit:str ='product'):
        """
        Stacked bar chart of the expected volume of the contracts signed in sign_period, per
        delivery period, contract type and product.
        """
        value_col, _, unit_label = self.volume_units[volume_unit]
        target_sign = pd.Timestamp(sign_period)
        filtered = df[pd.to_datetime(df['Sign_date']) == target_sign]

        if filtered.empty:
            print(f'No contracts signed in {sign_period}')
            return None

        expanded_df = self.get_expanded_contract_volume(filtered)
        if expanded_df.empty:
            print('No signed contracts to plot.')
            return None

        df_plot = expanded_df.groupby(['Deliver_date', 'Type', 'Product'], as_index=False)[value_col].sum()
        df_plot['Deliver_date'] = df_plot['Deliver_date'].dt.to_timestamp()

        # Gebruik color voor Type en pattern_shape voor Product
        fig = px.bar(
            df_plot,
            x='Deliver_date',
            y=value_col,
            color='Type',             # Kleur bepaalt Long/Short
            pattern_shape='Product',  # Patroon bepaalt Product (maakt ze klikbaar in legenda!)
            title=f'Contract volume ({unit_label}) - {sign_period}',
            labels={'Deliver_date': 'Delivery Date', value_col: f'Expected signed {unit_label}'}
        )

        # hover_data voegt extra details toe als je met de muis over een bar gaat
        fig.update_traces(
            hovertemplate=f'<b>Date</b>: %{{x}}<br><b>{unit_label}</b>: %{{y}}<br>'
        )

        fig.update_layout(
            barmode='stack', 
            hovermode='x unified',
            legend_title_text='Type & Product' # Optioneel: verduidelijk de legenda
        )

        fig.show()

        return fig

    # ------------------------------------------------------------------
    # Total signed (contracted) volume
    # ------------------------------------------------------------------

    def get_total_signed_volume(self, df, volume_unit='product'):
        """Bar chart of the expected total signed volume per signing date and contract type."""
        value_col, _, unit_label = self.volume_units[volume_unit]
        expanded_df = self.get_expanded_contract_volume(df)
        if expanded_df.empty:
            print('No signed contracts to plot.')
            return None

        plot_df = expanded_df.groupby(['Sign_date', 'Type'], as_index=False)[value_col].sum()
        plot_df = plot_df.rename(columns={value_col: 'Expected_Volume'})
        plot_df['Sign_date'] = pd.to_datetime(plot_df['Sign_date'])

        fig = px.bar(
            plot_df, x='Sign_date', y='Expected_Volume', color='Type',
            title=f'Expected total signed volume by signing date ({unit_label})',
            labels={'Sign_date': 'Sign_date', 'Expected_Volume': f'Expected {unit_label}'}
        )
        fig.update_layout(barmode='stack', hovermode='x unified')
        fig.show()
        return fig

    # ------------------------------------------------------------------
    # Hedged (contract) vs spot volume trade-off, per scenario
    # ------------------------------------------------------------------

    def get_hedge_vs_spot_tradeoff(self):
        """
        For each leaf scenario: the contract volume delivered (hedged) against the volume sold in
        tranche 4 (called 'spot' here, although tranche 2 is the spot market in the model and
        tranche 4 the sunk outlet), and the fixed (tranche 1) volume. Weighted_volume is the fixed
        volume times the scenario probability.
        """
        tree = self.tree
        rows = []
        for leaf in tree.get_leaves():
            scen = self.extract_scenario_decisions(leaf.node_id)

            hedged_volume = sum(scen.get('x_sale_contract', {}).values()) \
                + sum(scen.get('x_sale_contract_long', {}).values())
            spot_volume = sum(v for (t, d, l, tr, n_id), v in scen.get('x_sale', {}).items() if tr == 4)
            fixed_volume = sum(v for (t, d, l, tr, n_id), v in scen.get('x_sale', {}).items() if tr == 1)

            rows.append({
                'leaf_id': leaf.node_id,
                'Probability': leaf.prob(),
                'Hedged_Volume': hedged_volume,
                'Spot_Volume': spot_volume,
                'Fixed_Volume': fixed_volume,
                'Weighted_volume': fixed_volume * leaf.prob()
            })
        return pd.DataFrame(rows)

    def plot_hedge_vs_spot_tradeoff(self, df=None):
        """
        Scatter plot of get_hedge_vs_spot_tradeoff: contract volume against tranche 4 volume per
        scenario.
        """
        if df is None:
            df = self.get_hedge_vs_spot_tradeoff()
        if df.empty:
            print('No scenario data to plot.')
            return None

        fig = px.scatter(
            df, x='Hedged_Volume', y='Spot_Volume', size='Probability', color='Fixed_Volume',
            hover_data=['leaf_id'],
            title='Hedged (contracted) vs spot volume per scenario',
            labels={'Hedged_Volume': 'Contracted volume delivered', 'Spot_Volume': 'Spot volume (tranche 4)',
                    'Fixed_Volume': 'Fixed volume (tranche 1)'}
        )
        fig.show()
        return fig

    # ------------------------------------------------------------------
    # Met vs unmet demand
    # ------------------------------------------------------------------

    def _contract_fulfillment_row(self, key, met, unmet, kind):
        """
        One row of get_demand_fulfillment for a short contract (kind 'Short') or a long contract
        (kind 'Long').
        """
        tree = self.tree
        if kind == 'Short':
            t_sign, t_del, d, l, c, n_sign, n_id = key
        else:
            t_del, d, l, c, n_id = key

        prob = tree.nodes[n_id].prob()
        avg_factor_cr = self.component_factors.get(d, {}).get(('Cream', t_del), 0.0)
        avg_factor_rm = self.component_factors.get(d, {}).get(('Raw_Milk', t_del), 0.0)

        exp_rm_met = avg_factor_rm * prob * met
        exp_rm_unmet = avg_factor_rm * prob * unmet

        exp_cr_met = avg_factor_cr * prob * met
        exp_cr_unmet = avg_factor_cr * prob * unmet

        return {
            't': t_del, 'Product': d, 'Location': l, 'Type': f'{kind} contract (c{c})', 'node_id': n_id,
            'Probability': prob, 'Demand': met + unmet, 'Met': met, 'Unmet': unmet,
            'Expected_Met': prob * met, 'Expected_Unmet': prob * unmet, 'Weighted_rm_met': exp_rm_met, 'Weighted_rm_unmet': exp_rm_unmet,
            'Weighted_cr_met': exp_cr_met, 'Weighted_cr_unmet': exp_cr_unmet
        }

    def get_demand_fulfillment(self):
        """
        Met vs unmet volume per period, product, location and node, broken down by demand type:
        - Fixed (tr=1): unmet == the fix_relax variable (only non-zero if fix_relax is enabled).
        - Spot market (tr=2): only the sold volume; unmet is 0, as spot demand is an upper bound,
          not an obligation.
        - Short/Long contracts: 'unmet' is the u_contract / u_contract_long shortfall against what
          was *signed*, not against total addressable demand (signing volume itself is a decision,
          see get_total_signed_volume).
        Tranches 3 and 4 are not included.
        """
        results = self.results
        tree = self.tree
        rows = []

        for n_id, node in tree.nodes.items():
            if n_id == 0:
                continue
            prob = node.prob()
            for (t, d, l, tr), demand in node.demand_path.items():
                if tr not in [1,2]:
                    continue
                met = results.get('x_sale', {}).get((t, d, l, tr, n_id), 0.0)
                if tr == 1:
                    unmet = results.get('fix_relaxed', {}).get((t, d, l, tr, n_id), 0.0)
                    label = 'Fixed (tr1)'
                elif tr == 2:
                    unmet = 0
                    label = 'Spot market (tr2)'
                else:
                    unmet = max(demand - met, 0.0)
                    label = 'Sunk (tr4)'

                avg_factor_cr = self.component_factors.get(d, {}).get(('Cream', t), 0.0)
                avg_factor_rm = self.component_factors.get(d, {}).get(('Raw_Milk', t), 0.0)
        
                exp_rm_met = avg_factor_rm * prob * met
                exp_rm_unmet = avg_factor_rm * prob * unmet
        
                exp_cr_met = avg_factor_cr * prob * met
                exp_cr_unmet = avg_factor_cr * prob * unmet

                rows.append({
                    't': t, 'Product': d, 'Location': l, 'Type': label, 'node_id': n_id,
                    'Probability': prob, 'Demand': demand, 'Met': met, 'Unmet': unmet,
                    'Expected_Met': prob * met, 'Expected_Unmet': prob * unmet, 'Weighted_rm_met': exp_rm_met, 
                    'Weighted_rm_unmet': exp_rm_unmet, 'Weighted_cr_met': exp_cr_met, 'Weighted_cr_unmet': exp_cr_unmet
                })

        short_met = results.get('x_sale_contract', {})
        short_unmet = results.get('u_contract', {})
        for key in set(short_met.keys()) | set(short_unmet.keys()):
            rows.append(self._contract_fulfillment_row(key, short_met.get(key, 0.0), short_unmet.get(key, 0.0), 'Short'))

        long_met = results.get('x_sale_contract_long', {})
        long_unmet = results.get('u_contract_long', {})
        for key in set(long_met.keys()) | set(long_unmet.keys()):
            rows.append(self._contract_fulfillment_row(key, long_met.get(key, 0.0), long_unmet.get(key, 0.0), 'Long'))

        return pd.DataFrame(rows)

    def plot_demand_fulfillment(self, df=None, type_filter=None, volume_unit='product'):
        """
        Stacked bar chart of expected met and unmet demand per period, with one panel per demand
        type. type_filter: list of demand types to include (default: all).
        """
        _, (met_col, unmet_col), unit_label = self.volume_units[volume_unit]
        if df is None:
            df = self.get_demand_fulfillment()
        if type_filter:
            df = df[df['Type'].isin(type_filter)]
        if df.empty:
            return None

        agg = df.groupby(['t', 'Type'], as_index=False)[[met_col, unmet_col]].sum()
        agg = agg.rename(columns={met_col: 'Met', unmet_col: 'Unmet'})
        melted = agg.melt(id_vars=['t', 'Type'], value_vars=['Met', 'Unmet'],
                           var_name='Status', value_name='Volume')

        # Determine if we are using facets
        has_facets = melted['Type'].nunique() > 1

        fig = px.bar(
            melted, x='t', y='Volume', color='Status',
            facet_row='Type' if has_facets else None,
            title=f'Expected met vs unmet demand over time ({unit_label})',
            labels={'Volume': f'Expected {unit_label}'},
            color_discrete_map={'Met': '#2E7D32', 'Unmet': '#C62828'}
        )
        
        fig.update_layout(barmode='stack')

        if has_facets:
            # Frees all y-axes so they scale independently to their own data
            fig.update_yaxes(matches=None)
            
            # (Optional but recommended) Clean up subplot titles so they don't say "Type=X"
            fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
            
            # (Optional) If you want every y-axis to show its own tick labels
            fig.update_yaxes(showticklabels=True)

        fig.show()
        return fig
    # ------------------------------------------------------------------
    # Performance statistics
    # ------------------------------------------------------------------

    def get_expected_unmet_fixed_demand(self, verbose=True):
        """Expected unmet fixed demand (fix_relaxed), in total and per product."""
        results = self.results
        tree = self.tree

        per_product = collections.defaultdict(float)
        for (t, d, l, tr, n_id), val in results.get('fix_relaxed', {}).items():
            per_product[d] += tree.nodes[n_id].prob() * val

        total = sum(per_product.values())

        if verbose:
            print(f'Expected unmet fixed demand (total): {total:,.2f}')
            for d, v in sorted(per_product.items(), key=lambda x: -x[1]):
                print(f'  {d:30s} {v:15,.2f}')

        return total, dict(per_product)

    def get_expected_machine_occupancy(self):
        """
        Expected machine time used, overload and occupancy rate (used / capacity) per period and
        active machine. The product group of a machine is that of the main product of its first
        recipe.
        """
        results = self.results
        model = self.model
        tree = self.tree

        hours_used = collections.defaultdict(float)
        for (t, i, r, l, n_id), val in results.get('y', {}).items():
            rate = model.z_rate.get((i, r), 1.0)
            hours_used[(t, r)] += tree.nodes[n_id].prob() * (val / rate)

        overload = collections.defaultdict(float)
        if model.soft_capacity:
            for (t, r, n_id), val in results.get('r_overload', {}).items():
                overload[(t, r)] += tree.nodes[n_id].prob() * val

        rows = []
        for machine in model.map_machines.values():
            if not machine.active or not machine.capacity:
                continue
            r, l = machine.ID, machine.location_ID
            recipe_list = machine.recipes_list
            if recipe_list:
                recipe_id = recipe_list[0]
                product_id = model.map_recipes.get(recipe_id).main_product_ID
                product_group = model.map_products.get(product_id).group
            else:
                product_group = 'Not specified'

            for t, cap_val in machine.capacity.items():
                if t not in model.T:
                    continue
                used = hours_used.get((t, r), 0.0)
                over = overload.get((t, r), 0.0)
                occ = used / cap_val if cap_val else 0.0
                rows.append({
                    't': t, 'Machine': r, 'Location': l, 'Capacity': cap_val,
                    'Expected_Hours_Used': used, 'Expected_Overload': over,
                    'Expected_Occupancy_Rate': occ, 'Product_group': product_group
                })

        return pd.DataFrame(rows)

    def plot_machine_occupancy_heatmap(self, df=None, min_avg_occupancy=0.01):
        """
        Heatmap of the expected occupancy per machine and period, for the machines with an average
        occupancy above min_avg_occupancy.
        """
        if df is None:
            df = self.get_expected_machine_occupancy()

        avg_occupancy = df.groupby('Machine')['Expected_Occupancy_Rate'].mean()
        machines_to_keep = avg_occupancy[avg_occupancy > min_avg_occupancy].sort_values(ascending=False).index.tolist()

        df = df[df['Machine'].isin(machines_to_keep)]

        pivot_df = df.pivot_table(values='Expected_Occupancy_Rate', index='Machine', columns='t',
                                   aggfunc='sum', fill_value=0)
        pivot_df = pivot_df.reindex(machines_to_keep)
        pivot_df = pivot_df[sorted(pivot_df.columns)]

        fig = px.imshow(
            pivot_df,
            labels=dict(x='Period', y='Machine', color='Occupancy'),
            title='Expected machine occupancy rate',
            color_continuous_scale='Reds',
            zmin=0, zmax=max(1.0, float(pivot_df.values.max()) if pivot_df.size else 1.0),
            text_auto='.0%'
        )

        fig.update_xaxes(side='top')
        fig.show()
        return fig
    
    def _machine_hours_by_node(self):
        """Per-(period, machine, node) production hours, unweighted by
        probability, plus the set of tree nodes present at each period --
        shared by the per-node/group occupancy views
        (plot_machine_occupancy_product_group,
        get_machine_occupancy_variability).

        nodes_per_t comes from model.nodes_at(t) -- the model's own index of
        every scenario node owning period t -- rather than from scanning
        results['y']: get_solution() only stores a y entry when
        var.X > epsilon, so a node where EVERY machine is idle at t would
        otherwise silently drop out of the min/max, understating each
        machine's true occupancy range at that period."""
        results = self.results
        model = self.model

        hours_used = collections.defaultdict(float)
        for (t, i, r, l, n_id), val in results.get('y', {}).items():
            rate = model.z_rate.get((i, r), 1.0)
            hours_used[(t, r, n_id)] += val / rate

        nodes_per_t = {t: set(model.nodes_at(t)) for t in model.T}

        return hours_used, nodes_per_t

    def get_machine_occupancy_variability(self):
        """Per-machine, per-period occupancy range across scenario nodes --
        use this to check whether a machine you expect to be
        scenario-independent (e.g. one that only ever produces fixed/tr=1
        demand) is actually flat.

        Occ_Range == 0 (up to floating-point noise) means that machine's
        hours used are identical at every node for that period: any
        deviation you see for its product group in
        plot_machine_occupancy_product_group is coming from OTHER machines
        sharing that group's label -- Product_group there is derived only
        from machine.recipes_list[0]'s product, and several machines (not
        necessarily all deterministic) can share one label, so their hours
        get summed together before the min/max band is computed.

        A nonzero Occ_Range means the machine itself varies by scenario --
        check whether it actually runs more than one recipe (only
        recipes_list[0] is used for the group label, but hours_used sums
        every recipe i the machine performs, including ones feeding
        non-fixed/stochastic demand) or shares upstream capacity/inventory
        with a stochastic-demand product."""
        model = self.model
        hours_used, nodes_per_t = self._machine_hours_by_node()

        rows = []
        for machine in model.map_machines.values():
            if not machine.active or not machine.capacity:
                continue
            r = machine.ID
            for t, cap_val in machine.capacity.items():
                if t not in model.T or not cap_val:
                    continue
                occ_values = [
                    hours_used.get((t, r, n_id), 0.0) / cap_val
                    for n_id in nodes_per_t.get(t, ())
                ]
                if not occ_values:
                    continue
                rows.append({
                    't': t, 'Machine': r,
                    'Occ_Min': min(occ_values), 'Occ_Max': max(occ_values),
                    'Occ_Range': max(occ_values) - min(occ_values),
                })

        df = pd.DataFrame(rows)
        return df.sort_values('Occ_Range', ascending=False).reset_index(drop=True) if not df.empty else df

    def get_product_group_occupancy_by_node(self):
        """
        Occupancy per product group, period and node: machine time used by the recipes of the group,
        divided by the capacity of the machines that can produce the group.
        """
        model = self.model
        results = self.results

        # hours per (t, recipe, machine, node) -- kept at recipe
        # granularity so a multi-recipe machine's hours split by the
        # recipe's OWN group, instead of being pooled per machine first
        recipe_hours = collections.defaultdict(float)
        for (t, i, r, _l, n_id), val in results.get('y', {}).items():
            rate = model.z_rate.get((i, r), 1.0)
            recipe_hours[(t, i, r, n_id)] += val / rate

        machines = [m for m in model.map_machines.values() if m.active and m.capacity]

        # each machine's recipes mapped to their own product group, and the
        # distinct set of groups each machine can serve
        recipe_group = {}                        # (machine_ID, recipe_ID) -> group
        machine_groups = collections.defaultdict(set)   # machine_ID -> {group, ...}
        for machine in machines:
            for i in (machine.recipes_list or []):
                recipe = model.map_recipes.get(i)
                if recipe is None:
                    continue
                group = model.map_products.get(recipe.main_product_ID).group
                recipe_group[(machine.ID, i)] = group
                machine_groups[machine.ID].add(group)

        nodes_per_t = {t: set(model.nodes_at(t)) for t in model.T}

        rows = []
        for t in model.T:
            for n_id in nodes_per_t.get(t, ()):
                group_hours = collections.defaultdict(float)
                group_capacity = collections.defaultdict(float)

                for machine in machines:
                    r = machine.ID
                    cap_val = machine.capacity.get(t)
                    if not cap_val:
                        continue
                    for group in machine_groups.get(r, ()):
                        group_capacity[group] += cap_val
                    for i in (machine.recipes_list or []):
                        group = recipe_group.get((r, i))
                        if group is None:
                            continue
                        group_hours[group] += recipe_hours.get((t, i, r, n_id), 0.0)

                for group, cap in group_capacity.items():
                    rows.append({
                        't': t,
                        'Product_group': group,
                        'node_id': n_id,
                        'Hours_Used': group_hours[group],
                        'Capacity': cap,
                        'Occupancy': group_hours[group] / cap if cap else 0.0,
                    })

        return pd.DataFrame(rows)

    def plot_machine_occupancy_product_group(self, groups=None, plot_add_red:bool =True):
        """
        Line chart of the expected occupancy per product group over time, with a band from the
        lowest to the highest node. With plot_add_red only the groups with reducible and additional
        demand are shown. groups: groups to plot (default: all).
        """
        tree = self.tree
        df = self.get_product_group_occupancy_by_node()
        if df.empty:
            print('No machine occupancy data.')
            return None

        df['Probability'] = df['node_id'].map(lambda n_id: tree.nodes[n_id].prob())

        if plot_add_red:
            add_red_groups = ['Milkpowder', 'Single ingredients', 'External sales', 'Cheese', 'Butter']
            df = df[df['Product_group'].isin(add_red_groups)]

        print('Print the occupancy rates per product group (pooled over machines, per node)')
        print(df[df['Product_group'] == 'Encapsulates'])

        # group stats: probability-weighted mean over nodes, and the
        # min/max pooled occupancy across nodes, per group/period
        stats = (df.groupby(['Product_group', 't'])
                   .apply(lambda g: pd.Series({
                       'Expected': np.average(g['Occupancy'], weights=g['Probability']),
                       'Low': g['Occupancy'].min(),
                       'High': g['Occupancy'].max(),
                   }), include_groups=False)
                   .reset_index())

        # plot all groups in one figure
        groups = groups or sorted(stats['Product_group'].unique())
        cmap = plt.get_cmap('tab10')
        fig, ax = plt.subplots(figsize=(12, 5))

        for i, group in enumerate(groups):
            g = stats[stats['Product_group'] == group].sort_values('t')
            color = cmap(i % 10)
            ax.plot(g['t'], g['Expected'], marker='o', color=color, label=group)
            ax.fill_between(g['t'], g['Low'], g['High'], color=color, alpha=0.15)

        ax.axhline(1.0, color='red', linestyle='--', linewidth=0.8)
        ax.set_title('Expected occupancy rate per product group (band = min–max over scenario nodes)')
        ax.set_xlabel('Period')
        ax.set_ylabel('Occupancy rate')
        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
        ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
        fig.tight_layout()
        plt.show()
        return fig

    def get_group_supply_diagnostics(self, group):
        """Per (period, production location, scenario node) for a product
        group: how much of the group's fixed (tr=1) demand located there
        was left unmet (Fix_Relaxed), and how much of the group's product
        was transported out of vs into that location (Trans_Out/Trans_In).

        Kept per-location rather than summed across the group's locations
        on purpose: summing GER_LIP and NET_MEP's Trans_Out together can
        stay perfectly flat across scenario nodes even while the model
        substitutes production between them node by node -- the sum hides
        exactly the effect you're checking for. Compare locations at the
        same (t, node_id) instead:
        - Fix_Relaxed > 0 and varying by node -> that location's own
          upstream input (e.g. raw milk) was genuinely short in that
          scenario, so less than the fixed target got produced.
        - One location's Trans_Out rising while another's falls, node by
          node, with Fix_Relaxed ~0 throughout -> demand was always fully
          met, but the model shifted *which* location filled it -- the
          site-substitution mechanism that moves individual machines'
          occupancy without changing the group total (see
          plot_machine_occupancy_product_group's docstring)."""
        model = self.model
        results = self.results
        tree = self.tree

        # locations where this group is actually produced
        locations = set()
        for machine in model.map_machines.values():
            if not machine.active or not machine.capacity or not machine.recipes_list:
                continue
            recipe = model.map_recipes.get(machine.recipes_list[0])
            product_group = model.map_products.get(recipe.main_product_ID).group
            if product_group == group:
                locations.add(machine.location_ID)

        # products that belong to this group, for the demand/relax lookup
        group_products = {p.ID for p in model.map_products.values() if p.group == group}

        fix_relax = collections.defaultdict(float)
        for (t, d, l, tr, n_id), val in results.get('fix_relaxed', {}).items():
            if tr == 1 and d in group_products and l in locations:
                fix_relax[(t, l, n_id)] += val

        trans_out = collections.defaultdict(float)
        trans_in = collections.defaultdict(float)
        for (t, d, l_from, l_to, n_id), val in results.get('x_trans', {}).items():
            if d not in group_products:
                continue
            if l_from in locations:
                trans_out[(t, l_from, n_id)] += val
            if l_to in locations:
                trans_in[(t, l_to, n_id)] += val

        nodes_per_t = {t: set(model.nodes_at(t)) for t in model.T}

        rows = []
        for t in model.T:
            for n_id in nodes_per_t.get(t, ()):
                for l in locations:
                    rows.append({
                        't': t,
                        'Location': l,
                        'node_id': n_id,
                        'Probability': tree.nodes[n_id].prob(),
                        'Fix_Relaxed': fix_relax.get((t, l, n_id), 0.0),
                        'Trans_Out': trans_out.get((t, l, n_id), 0.0),
                        'Trans_In': trans_in.get((t, l, n_id), 0.0),
                        'Net_Trans_Out': trans_out.get((t, l, n_id), 0.0) - trans_in.get((t, l, n_id), 0.0),
                    })

        return pd.DataFrame(rows)







