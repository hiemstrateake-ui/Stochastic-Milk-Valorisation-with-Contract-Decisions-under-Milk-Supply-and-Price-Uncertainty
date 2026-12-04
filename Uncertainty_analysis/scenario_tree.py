"""
scenario_tree.py

Uncertainty models and scenario tree generation.

1. Uncertainty models: the relative forecast errors (actual / forecast - 1) of the milk supply
   per country and of the prices per product group are modelled across the forecast horizon
   with autoregressive (AR) models: the error at step h+1 is regressed on the error at step h
   (and h-1 for AR(2)), with a separate regression per step.
2. Scenarios: error paths are simulated with these models. The residuals are drawn jointly,
   from one historical forecast origin for all countries (and one for all price groups), to
   keep the correlation between them. Supply and prices follow as point forecast * (1 + error).
3. Scenario tree: the scenario fan is reduced stage by stage with Kantorovich backward reduction
   (build_scenario_fan). Then contract prices and penalties are added to every node.

Remarks on the scenario tree:
1. Contract prices and penalties come in two groups:
   a. short contracts: based on the mean price over the branch of the signing node, stored in
      the signing node;
   b. long contracts: the market price plus a constant premium, stored in the nodes of the
      delivery periods.
2. The root node represents the contract decisions made before the first month: the contract
   variables of a period are created in the node before the operational decisions of that
   period. For example, in the tree

       1 --+-- 2 --+-- 4
           |       +-- 5
           +-- 3 --+-- 6
                   +-- 7

   the decisions of the first stage are made in node 1 and its recourse (operational)
   decisions in nodes 2 and 3. The decisions of the second stage are made in nodes 2 and 3 and
   their operational decisions in nodes 4 to 7. Hence all operational nodes depend on the
   decisions of their parent node.
"""

from random import seed

import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.cluster import KMeans
from tqdm import tqdm
import numpy as np
import seaborn as sns
import itertools
from pathlib import Path
from scipy.spatial.distance import pdist, squareform
import os
import collections

from dairy_valorisation.objects.ScenarioTreeStructure import ScenarioTreeStructure
from Uncertainty_analysis.data_loader import Data_loader_unc
from dairy_valorisation.data_loader.data_loader import Data_loader
from dairy_valorisation import config as cfg

class ScenarioTreeScenarios:
    """
    Fits the uncertainty models and generates scenario fans and scenario trees.

    df_fe                : {country: relative supply errors per target month}
        (Data_loader_unc.df_errors)
    df_obs_fe            : {country: relative supply errors per forecast origin}
        (Data_loader_unc.df_supply_horizons), the data of the supply AR models
    df_forecasted_values : {country: supply sheet} (Data_loader_unc.supply_data)
    price_obs_fe         : {price group: relative price errors per forecast origin}
        (Data_loader_unc.df_price_horizons), the data of the price AR models
    include_big_m        : not used
    contract_duration    : {long contract type: duration in periods}
    price_beta           : price increase of a short contract over the whole horizon; per period
        between signing and delivery the price rises by price_beta / number of periods
    contract_breach_factor : penalty for undelivered contract volume, as a fraction of the contract
        price
    long_premium         : {long contract type: premium on the tranche 3 price}
    include_price_uncertainty : simulate prices with the price AR model (otherwise deterministic)
    price_ar_order       : order of the price AR model (1 or 2)
    """
    def __init__(self, df_fe: dict, df_obs_fe: dict, df_forecasted_values: dict, price_obs_fe: dict = None, include_big_m:bool = True, contract_duration: dict = {5:6, 6:9}, 
                price_beta:int = 200, contract_breach_factor: float = 0.1, long_premium: dict = {5:100, 6:120}, include_price_uncertainty:bool = False,
                price_ar_order: int = 1):
        self.df_fe = df_fe
        self.df_obs_fe = df_obs_fe
        self.df_forecasted_values = df_forecasted_values

        self.price_obs_fe = price_obs_fe
        self.price_ar_order = price_ar_order
        
        self.monthly_means = {}
        self.monthly_medians = {}
        self.monthly_stds = {}
        self.df_fe_std = {}
        self.df_fe_std_obs = {}

        #to be determined in a method
        self.ext_supply_dict = {}

        self.rng = None

        self.include_price_uncertainty = include_price_uncertainty
        self.contract_duration = contract_duration
        self.long_premium = long_premium
        self.price_beta = price_beta
        self.contract_breach_factor = contract_breach_factor

        #booleans
        self.include_big_m = include_big_m

    def determining_price_intervals(self, product: str):
        """
        Print the monthly mean, minimum and maximum relative price error of the price group of
        product. Not called in this repository.
        """
        product_to_price_group = {'WMP': 'WMP', 'SMP': 'SMP', 'Cream_Sales_Flex': 'Butter', 'Whey_CHE_Non_IFT/DM': 'Whey',
                                      'Whey_CAS/DM': 'Whey', 'CAS_ROL': 'Butter', 'BMP': 'WMP', 'SMC_Sales': 'SMP', 'Serum_Powder': 'SMP',
                                      'Sour_Whey': 'Whey', 'Butter_LL': 'Butter', 'Raw_Milk_Sales_Flex': 'Butter', 'Whey_CHE_IFT/DM': 'Whey',
                                      'AMF': 'Butter', 'Whey_CHE_LS/DM': 'Whey', 'CHE_Foil': 'CHE', 'Butter_IP': 'Butter'}
        
        self.price_intervals = {}
        
        product_gr = product_to_price_group.get(product)
        price_obs_fe = self.price_obs_fe[product_gr]

        df_stats_price = (price_obs_fe.groupby(price_obs_fe.index.month).agg({'mean', 'min', 'max'}))
        print(df_stats_price)

    def fitting_price_model(self, product: str, ar_order: int = 1, bg_lags: int = 2, 
                            hac_lags: int = 4, phi_cap: float = 1.0, print_res: bool = True):
        """
        Fit the price AR model of one price group across the forecast horizon.

        For every step h -> h+1 the error at h+1 is regressed (OLS) on the error at h, and also on
        the error at h-1 for AR(2) from the second step, with HAC standard errors when hac_lags > 0.
        Autocorrelation of the residuals across steps is tested with a Breusch-Godfrey type test
        with bg_lags lags. phi_sim holds the coefficients rescaled to sum to phi_cap (not used in
        the simulation).

        Returns a dict with the summary table, the coefficients ('phi', 'const'), the residuals per
        step and their correlation, the residual standard deviations, the fit results and the BIC
        values.
        """
        price_obs_fe = self.price_obs_fe[product].copy().sort_index()
        horizons = price_obs_fe.shape[1] - 1
        labels = [f"{i+1}->{i+2}" for i in range(horizons)]
        fit_kwargs = {"cov_type": "HAC", "cov_kwds": {"maxlags": hac_lags}} if hac_lags else {}

        phi_values, phi_sim, const_values, residuals, fit_results = [], [], [], [], []
        summary_rows = []
        p_phi1 = []
        p_phi2 = []


        # ------------------------------------------------------------------ per-transition fits
        for i in range(horizons):
            use_ar2 = (ar_order == 2 and i >= 1)
            ar_cols = ["e_h", "e_h_1"] if use_ar2 else ["e_h"]
            
            data = pd.DataFrame({"y": price_obs_fe.iloc[:, i + 1], "e_h": price_obs_fe.iloc[:, i]})
            if use_ar2:
                data["e_h_1"] = price_obs_fe.iloc[:, i - 1]
            
            data = data.dropna().sort_index()
            X = sm.add_constant(data[ar_cols])
            results = sm.OLS(data["y"], X).fit(**fit_kwargs)

            phi_hat = results.params[ar_cols].to_numpy()
            
            phi_values.append(phi_hat)
            phi_sim.append(phi_hat * phi_cap / phi_hat.sum())
            const_values.append(results.params["const"])
            residuals.append(results.resid.rename(labels[i]))
            fit_results.append(results)

            p_phi1.append(results.pvalues["e_h"])
            p_phi2.append(results.pvalues["e_h_1"] if use_ar2 else np.nan)

            summary_rows.append({
                "transition": labels[i], "n": int(results.nobs), "R2": results.rsquared,
                "phi1": phi_hat[0], "t_phi1": results.tvalues["e_h"],
                "phi2": phi_hat[1] if use_ar2 else np.nan, "t_phi2": results.tvalues.get("e_h_1", np.nan),
                "phi_sum": phi_hat.sum(),  "resid_sd": np.sqrt(results.scale), "BIC": results.bic
            })

        p_bg = [np.nan]
        bg_n = [np.nan]
        for j in range(1, horizons):
            p = min(bg_lags, j)
            X_test_bg = pd.DataFrame(fit_results[j].model.exog, index=residuals[j].index, columns=fit_results[j].model.exog_names)
            lag_cols = []
            for k in range(1, p + 1):
                col_name = f"u_lag{k}"
                X_test_bg[col_name] = residuals[j - k]
                lag_cols.append(col_name)
                
            d = pd.concat([residuals[j].rename("u"), X_test_bg], axis=1).dropna().sort_index()
            bg = sm.OLS(d["u"], d.drop(columns="u")).fit(**fit_kwargs)
            p_bg.append(float(bg.f_test(", ".join(f"{c} = 0" for c in lag_cols)).pvalue))
            bg_n.append(int(bg.nobs))


        summary = pd.DataFrame(summary_rows).set_index("transition")
        summary["p_phi1"] = p_phi1
        summary["phi1_sig"] = summary["p_phi1"] < 0.05
        summary['constant'] = const_values
        
        if ar_order == 2:
            summary["p_phi2"] = p_phi2
            summary["phi2_sig"] = summary["p_phi2"] < 0.05
        else:
            summary = summary.drop(columns=["phi2", "t_phi2"])
            
        summary["n_BG"], summary["p_BG"] = bg_n, p_bg
        summary["horizon_autocorr"] = summary["p_BG"] < 0.05

        if print_res:
            print(f"\n=== Price ARX model: {product}, AR({ar_order}), {'HAC' if hac_lags else 'OLS'} SEs ===")
            with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 250, "display.max_columns", None):
                print(summary)

        return {
            "summary": summary, "phi": phi_values, "phi_sim": phi_sim, "const": const_values,
            "residuals": residuals, "resid_corr": pd.concat(residuals, axis=1).corr(),
            "resid_sd": summary["resid_sd"].to_numpy(), "fit_results": fit_results, "BIC": summary["BIC"].to_numpy()
        }

    def fitting_ar_model(self, country_code: str, ar_order: int = 1, bg_lags: int = 2,
                     hac_lags: int = 4, print_res: bool = True):
        """
        Fit the supply AR model of one country across the forecast horizon, in the same way as
        fitting_price_model. The summary is always printed (print_res is not used).

        Returns (coefficients per step, constants per step, residuals per step, dict with the same
        content as fitting_price_model).
        """

        df_obs_country = self.df_obs_fe[country_code].copy().sort_index()   # rows = origins, cols = horizons
        horizons = df_obs_country.shape[1] - 1
        labels = [f"{i}->{i+1}" for i in range(horizons)]
        fit_kwargs = {"cov_type": "HAC", "cov_kwds": {"maxlags": hac_lags}} if hac_lags else {}

        phi_values, const_values, residuals, results_list = [], [], [], []
        p_phi1, p_phi2 = [], []
        summary_rows = []

        for i in range(horizons):
            use_ar2 = ar_order == 2 and i >= 1

            ar_cols = ["e_h", "e_h_1"] if use_ar2 else ["e_h"]

            data = pd.DataFrame({"y": df_obs_country.iloc[:, i + 1],
                                "e_h": df_obs_country.iloc[:, i]})
            if use_ar2:
                data["e_h_1"] = df_obs_country.iloc[:, i - 1]
            data = data.dropna()                                   # keeps the origin index

            X = sm.add_constant(data[ar_cols])
            results = sm.OLS(data["y"], X).fit(**fit_kwargs)

            phi_hat = results.params[ar_cols].to_numpy()
            phi_values.append(phi_hat)                             # [phi1] or [phi1, phi2]
            const_values.append(results.params["const"])
            residuals.append(results.resid.rename(labels[i]))      # Series indexed by origin
            results_list.append(results)

            p_phi1.append(results.pvalues["e_h"])
            p_phi2.append(results.pvalues["e_h_1"] if use_ar2 else np.nan)

            summary_rows.append({"transition": labels[i],"n": int(results.nobs),"R2": results.rsquared,"phi1": phi_hat[0],
                "t_phi1": results.tvalues["e_h"],
                "phi2": phi_hat[1] if use_ar2 else np.nan,
                "t_phi2": results.tvalues["e_h_1"] if use_ar2 else np.nan,
                "phi_sum": phi_hat.sum(),
                "resid_sd": np.sqrt(results.scale),
                "BIC": results.bic,
            })

        p_bg, bg_n = [np.nan], [np.nan]                        # undefined for the first transition
        for j in range(1, horizons):
            p = min(bg_lags, j)
            res = results_list[j]
            X_bg = pd.DataFrame(res.model.exog, index=res.resid.index, columns=res.model.exog_names)
            lag_cols = []
            for k in range(1, p + 1):
                col = f"u_lag{k}"
                X_bg[col] = residuals[j - k]                       # same origin, earlier transition
                lag_cols.append(col)

            d = pd.concat([residuals[j].rename("u"), X_bg], axis=1).dropna().sort_index()
            bg = sm.OLS(d["u"], d.drop(columns="u")).fit(**fit_kwargs)
            p_bg.append(float(bg.f_test(", ".join(f"{c} = 0" for c in lag_cols)).pvalue))
            bg_n.append(int(bg.nobs))

        summary = pd.DataFrame(summary_rows).set_index("transition")
        summary["p_phi1"] = p_phi1
        summary["phi1_sig"] = summary["p_phi1"] < 0.05
        summary['constant'] = const_values
        
        if ar_order == 2:
            summary["p_phi2"] = p_phi2
            summary["phi2_sig"] = summary["p_phi2"] < 0.05
        else:
            summary = summary.drop(columns=["phi2", "t_phi2"])
            
        summary["n_BG"], summary["p_BG"] = bg_n, p_bg
        summary["horizon_autocorr"] = summary["p_BG"] < 0.05

        if True:
            print(f"\n=== Supply AR model: {country_code}, AR({ar_order}), {'HAC' if hac_lags else 'OLS'} SEs ===")
            with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 250, "display.max_columns", None):
                print(summary)

        return phi_values, const_values, residuals, {
            "summary": summary, "phi": phi_values, "const": const_values,
            "residuals": residuals, "resid_corr": pd.concat(residuals, axis=1).corr(),
            "resid_sd": summary["resid_sd"].to_numpy(), "fit_results": results_list, "BIC": summary["BIC"].to_numpy()
        }

    def horizon_acf_pacf(self, country_codes: list, max_lag: int = 6, n_cols: int = 18):
        """
        Plot the mean autocorrelation (ACF) and partial autocorrelation (PACF) across forecast
        horizons of the relative price errors of the given price groups (country_codes holds price
        groups here). Not called in this repository.
        """
        prod_to_cat = {'SMP': 'Category 1', 'WMP': 'Category 2', 'Butter':'Category 3', 'CHE': 'Category 4', 'Whey': 'Category 5'}
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
        lags = np.arange(max_lag + 1)
        results = {}
        conf_bands = []

        for i, country_code in enumerate(country_codes):
            df = self.price_obs_fe[country_code].iloc[:, :n_cols].dropna()
            X = df.to_numpy()
            n_obs = X.shape[0]

            acf = np.full((n_cols, max_lag + 1), np.nan)
            pacf = np.full((n_cols, max_lag + 1), np.nan)

            for h in range(n_cols):
                acf[h, 0] = pacf[h, 0] = 1.0
                for k in range(1, max_lag + 1):
                    if h + k >= n_cols:
                        break
                    corr_part = X[:, h:h + k + 1]
                    R = np.corrcoef(corr_part, rowvar=False)
                    acf[h, k] = R[0, k]
                    P = np.linalg.pinv(R)
                    pacf[h, k] = -P[0, k] / np.sqrt(P[0, 0] * P[k, k])

            results[country_code] = (acf, pacf)
            conf_bands.append(1.96 / np.sqrt(n_obs))

            for ax, vals in zip(axes, [acf, pacf]):
                ax.plot(lags, np.nanmean(vals, axis=0), color=f"C{i}", lw=2,
                        marker="o", label=prod_to_cat.get(country_code))

        # one confidence band: widest one (smallest n) is the conservative choice
        conf = max(conf_bands)
        for ax, title in zip(axes, ["Horizon ACF", "Horizon PACF"]):
            ax.axhspan(-conf, conf, color="grey", alpha=0.15, label=r"CI: $\pm 1.96/\sqrt{n}$")
            ax.axhline(0, color="k", lw=0.8)
            ax.set_title(title)
            ax.set_xlabel("lag k (offsets)")
            ax.set_xticks(lags)
        axes[0].set_ylabel("Mean correlation over horizons")
        axes[0].legend()

        plt.tight_layout()
        plt.show()
        return results

    def build_dataframes_supply(self, country, obs_df, rm_products, dates:list):
        """
        Scenario specification of the supply of one country: the fitted AR model (order 2 for GER, 1
        otherwise), the residual matrix (rows = forecast origins, columns = steps), the initial
        errors (obs_df), the point forecast per period (the maximum supply of the raw milk product
        of the country) and its external supply. dates must be sorted.
        """
        ar_order = {'GER': 2,
                    'NET': 1,
                    'BEL': 1}

        phi, const, resid, _ = self.fitting_ar_model(country_code=country, ar_order=ar_order.get(country, 1))
        resid_matrix = np.column_stack(resid)
        init_hist = obs_df
        supply_O = {}
        supply_ext = {}

        #define the point forecast dict
        m = rm_products[country]
        area_ids = set()
        for (date, area_id), data in m.supply.items():
            supply = data['max_supply']
            if supply < 1e-4:
                continue

            supply_O[(date, m.ID, area_id)] = supply
            area_ids.add(area_id)

        if len(area_ids) > 1:
            print(f"WARNING: country {country} has multiple supply areas")

        if m.ext_supply:
            for (date, area_id), data in m.ext_supply.items():
                supply_ext[(date, m.ID, area_id)] = data['max_supply']

        # dates need to be sorted!!!
        m_id = m.ID
        a = area_ids.pop()

        supply_point_fc = np.array([supply_O.get((t, m_id, a)) for t in dates])

        return {"type": "ar", "phi_by_step": phi, "const_by_step": const,
                "resid": resid_matrix, "init_hist": init_hist, 'point_fc_values': supply_point_fc, 'm_id':m_id, 'area':a, 'ext_supply':supply_ext}

    def deterministic_price_demand_dataframe(self, map_products: set, dates: list):
        """
        Deterministic demand and price series for every (product, sales location, tranche) of the
        active products over dates.

        - Tranche 2 (spot) demand is also added to tranche 3, so contracts can cover the reducible
          and the additional demand; the tranche 3 price is the higher of the two prices.
        - Tranche 4 gets the price -1e7 (the models use the sunk penalty instead), except
          Milk_Permeate.
        - Tranche 1 prices get +1.5, a small bonus that makes the lower tranches fill first.
        - Demand values of 2e6 or more are capped at 5e5.

        Returns (demand_specs, price_specs), both {(product, location, tranche): specification}.
        """
        #This adds all the tranches, so also the FIXED tranche as this is required to provide to the model
        demand_specs = {}
        price_specs = {}
        added_variables = set()

        price = {}
        demand = {}
        for p in map_products.values():
            if not p.is_active or p.demand_price is None:
                continue
            for (date, loc, tr), data in p.demand_price.items():
                if date not in dates:
                    continue
                demand_val = data.get("demand")
                price_val = data.get("price")

                # demand values of 2e6 or more (no real limit) are capped at 5e5; real demand is far below
                # this (raw milk at most about 170,000), and the smaller bound helps nested Benders a lot
                if demand_val >= 2e6:
                    demand_val = 5e5

                # get the price before tranch adjustement, to make sure always if a non 1 price exist will be used
                def_price = price.get((date, p.ID, loc, tr), 0.0)
                if tr == 2:
                    # demand and price of the spot market (tranche 2)
                    demand[((date, p.ID, loc, tr))] = demand_val
                    price[(date, p.ID, loc, tr)] = price_val
                    tr = 3 # change to add the demand of the 2nd tranche to the 3th tranch

                # if demand is already defined add the two tranches their demand together
                def_demand = demand.get((date, p.ID, loc, tr), 0.0)

                demand[(date, p.ID, loc, tr)] = demand_val + def_demand

                if tr == 4 and p.ID != 'Milk_Permeate':
                    price[(date, p.ID, loc, tr)] = -1e7
                else:
                    if tr == 1:
                        price_val = price_val + (4 - tr) * 0.5
                    price[(date, p.ID, loc, tr)] = max(def_price, price_val)

        for (t, d, l, tr) in price.keys():
            key = (d, l, tr)
            if key in added_variables:
                continue
            added_variables.add(key)

            demand_series = np.array([demand.get((t, d, l, tr), 0.0) for t in dates])
            price_series  = np.array([price.get((t, d, l, tr), 0.0) for t in dates])

            demand_specs[key] = {"type": "deterministic", "values_by_step": demand_series,
                                "init_hist": np.array([demand_series[0]])}
            price_specs[key] = {"type": "deterministic", "values_by_step": price_series,
                                "init_hist": np.array([price_series[0]])}

        return demand_specs, price_specs

    def build_dataframes_price(self, price_specs: dict):
        """
        Turn the deterministic price specifications into price AR specifications. The price AR model
        is fitted per price group; every product is mapped to a price group and gets the group's
        model, the historical range of the factor actual / forecast (used to clip the simulated
        factors) and its own point forecast. Tranche 1 and 4 prices and products without a price
        group stay deterministic.
        """
        product_to_price_group = {'WMP': 'WMP', 'SMP': 'SMP', 'Cream_Sales_Flex': 'Butter', 'Whey_CHE_Non_IFT/DM': 'Whey',
                                              'Whey_CAS/DM': 'Whey', 'CAS_ROL': 'Butter', 'BMP': 'WMP', 'SMC_Sales': 'SMP', 'Serum_Powder': 'SMP',
                                              'Sour_Whey': 'Whey', 'Butter_LL': 'Butter', 'Raw_Milk_Sales_Flex': 'Butter', 'Whey_CHE_IFT/DM': 'Whey',
                                              'AMF': 'Butter', 'Whey_CHE_LS/DM': 'Whey', 'CHE_Foil': 'CHE', 'Butter_IP': 'Butter'}
        
        ar_order = self.price_ar_order

        group_specs = {}
        for prod, obs_fe in self.price_obs_fe.items():
            fit = self.fitting_price_model(product=prod, ar_order=ar_order, print_res = True)

            factor_hist = 1.0 + obs_fe.to_numpy(dtype=float)
            factor_min = np.nanmin(factor_hist, axis=0)
            factor_max = np.nanmax(factor_hist, axis=0)

            group_specs[prod] = {"phi_by_step": fit["phi"], "const_by_step": fit["const"], "resid": fit["residuals"],
                                  "init_hist": obs_fe.iloc[:, 0].dropna(),
                                  "factor_min": factor_min, "factor_max": factor_max}

        new_specs = {}
        n_stoch = 0
        for (d, l, tr), spec in price_specs.items():
            group = product_to_price_group.get(d)
            # tranche 4 holds the -1e7 sentinel price, keep it deterministic
            if tr == 4 or tr == 1 or group not in group_specs:
                new_specs[(d, l, tr)] = spec
                continue
            new_specs[(d, l, tr)] = {"type": "ar_price", "group": group, **group_specs[group],
                                     "point_fc_values": spec["values_by_step"], "values_by_step": spec["values_by_step"]}
            n_stoch += 1

        print(f'Price uncertainty: {n_stoch}/{len(price_specs)} price series follow the price AR model')
        return new_specs

    def build_dataframe_forall_param(self, supply_obs: dict, target_products: set, dates: list, target_countries:list, 
                                     map_products:dict, map_locations:dict, price_obs:dict):
        """
        Build the scenario specifications of all parameters.

        supply_obs       : {country: initial relative errors} that start the supply AR simulation
        dates            : sorted planning periods
        target_countries : the supply countries
        map_products, map_locations : network data, with demand, prices and supply loaded
        target_products, price_obs  : not used

        Returns (supply_specs per country, demand_specs and price_specs per (product, location,
        tranche)). Demand is deterministic; prices follow the price AR model when
        include_price_uncertainty is True.
        """
        #1. define the raw milk products
        raw_milk_products = {}
        map_rm_to_ctry = {'Raw_Milk_BE' : 'BEL', 'Raw_Milk_GE_LL': 'GER','Raw_Milk_NL': 'NET'}
        for p in map_products.values():
            if p.is_raw_milk and p.supply:
                ctry = map_rm_to_ctry.get(p.ID)
                if ctry:
                    raw_milk_products[ctry] = p
                else:
                    print(f'Excluded {p.ID} from the supply (no country mapping)')

        #2. define the areas to the country
        areas = {l.ID for l in map_locations.values() if l.is_supply}
        areas_map = {}
        for country in target_countries:
            areas_map[country] = [area for area in areas if country in area]

        supply_specs = {country: self.build_dataframes_supply(country=country, obs_df=obs_df, rm_products=raw_milk_products, dates=dates) for country, obs_df in supply_obs.items()}
        demand_specs, price_specs = self.deterministic_price_demand_dataframe(map_products, dates)
        if self.include_price_uncertainty:
            price_specs = self.build_dataframes_price(price_specs)

        return supply_specs, demand_specs, price_specs

    def perform_kmeans(self, feature: int, n_clusters: int, random_state: int):
        """
        K-means cluster labels of the rows of feature (only used by build_scenario_tree_forward).
        """
        labels = KMeans(n_clusters=n_clusters, n_init = 10, random_state= random_state).fit_predict(feature)
        return labels

    def kantrovic_backward_reduction(self, feature: np.array, probs: np.array, n_keep: int = 3):
        """
        Backward scenario reduction based on the Kantorovich distance. Scenarios (rows of feature,
        with probabilities probs) are removed one by one until n_keep remain: in every step the
        scenario with the lowest cost (its probability times the distance to its nearest remaining
        scenario) is removed and its probability moves to that nearest scenario.

        Returns (indices of the kept scenarios, their probabilities, for every scenario the position
        of the kept scenario it was merged into, {kept index: indices of the scenarios merged into
        it}).
        """
        # adjusted the Kantrovic computation, by not updating all the distances every iteration, but only update the distance of the neighboours
        # closest to the reduced scenario
        s = feature.shape[0]
        n_keep = min(n_keep, s)
        
        if n_keep == s:
            kept_idx = np.arange(s)
            return kept_idx, probs.copy(), np.zeros(s, dtype=int), {i: [i] for i in range(s)}

        dist = squareform(pdist(feature, metric='euclidean'))
        np.fill_diagonal(dist, np.inf)

        active_mask = np.ones(s, dtype=bool)
        p = probs.copy()

        # Initialize: precompute the nearest active neighbor for all nodes
        nn_dist = np.min(dist, axis=1)
        nn_idx = np.argmin(dist, axis=1)

        # Initial costs
        costs = p * nn_dist
        members = {i: [i] for i in range(s)}

        # We need to remove exactly (s - n_keep) scenarios
        for _ in range(s - n_keep):
            # 1. Find the active scenario with the lowest cost
            active_costs = np.where(active_mask, costs, np.inf)
            best_u = np.argmin(active_costs)
            best_nn = nn_idx[best_u]

            # 2. Transfer probability and deactivate
            p[best_nn] += p[best_u]
            active_mask[best_u] = False

            # 2b. Transfer cluster membership along with the probability
            members[best_nn].extend(members[best_u])
            del members[best_u]

            # 3. Update the cost of the node that absorbed the probability
            costs[best_nn] = p[best_nn] * nn_dist[best_nn]

            # 4. Find ANY active node whose nearest neighbor was just deleted
            affected_nodes = np.where(active_mask & (nn_idx == best_u))[0]

            if len(affected_nodes) > 0:
                active_indices = np.where(active_mask)[0]
                sub_dist = dist[np.ix_(affected_nodes, active_indices)]
                new_nn_sub_idx = np.argmin(sub_dist, axis=1)

                nn_dist[affected_nodes] = np.min(sub_dist, axis=1)
                nn_idx[affected_nodes] = active_indices[new_nn_sub_idx]

                costs[affected_nodes] = p[affected_nodes] * nn_dist[affected_nodes]

        kept_idx = np.where(active_mask)[0]

        clusters = {k: sorted(members[k]) for k in kept_idx}
        assignment = np.empty(s, dtype=int)
        for k_pos, k in enumerate(kept_idx):
            assignment[clusters[k]] = k_pos

        return kept_idx, p[kept_idx], assignment, clusters

    def generate_contract_paths_for_tree(self, tree, dates: list, include_bigM: bool = True):
        """
        Add the contract prices and penalties to every node of tree (see the module docstring).

        Long contracts: for every long contract type and every tranche 3 price of the node, the
        price is that price plus the premium of the type (10% extra instead for prices below 10,
        which are placeholder prices). They are stored in the node of the delivery period.

        Short contracts: for every signing period of the node and every later delivery period, the
        price is the probability-weighted mean tranche 3 price over the descendants that cover the
        delivery period, plus 0.5, plus price_beta times the number of periods between signing and
        delivery divided by the number of periods. They are stored in the signing node.

        The penalty is contract_breach_factor times the contract price. include_bigM is not used.
        """
        contract_duration = self.contract_duration
        long_premium = self.long_premium
        price_beta = self.price_beta
        contract_breach_factor = self.contract_breach_factor

        for node in tree.nodes.values():
            node.price_long_contract = {}
            node.penalty_long_contract = {}
            node.price_contract = {}
            node.penalty_contract = {}

        # get each (d,l,tr) combination existing anywhere in the branch of the node
        for n_id, node in tree.nodes.items():
            # signing periods (indices) of the node: start_h + 1, ..., end_h - 1, or start_h + 1 for a
            # node with a single period; the root signs in period start_h.
            # NOTE: a node with more than one period gets no short contract prices for period end_h (the
            # first period of its children), although the models let the node sign in that period
            t_sign_idx = node.start_h + 1 # This is an integer index
            t_last_idx = node.end_h
            if node.parent is None: # to make sure the root node contains the decisions of 1st period
                t_sign_idx = node.start_h

            if t_last_idx > t_sign_idx:
                sign_periods = range(t_sign_idx, t_last_idx)
            else:
                sign_periods = [t_sign_idx]
                
            price_keys = set()
            stack = [node]
            while stack:
                n = stack.pop()
                if not n.is_root(): # and hasattr(n, 'price_path'):
                    price_keys.update(n.price_path.keys())
                stack.extend(n.children)

            # keys are (date, d, l, tr); collect the (product, location, tranche) combinations except tranche 1
            prod_loc_tr_keys = {(d,l,tr) for (_,d,l,tr) in price_keys if tr != 1}

            if not price_keys:
                continue
            
            max_idx = len(dates)
            # long contracts: price of every tranche 3 price of this node plus the premium of the type
            for c, duration in contract_duration.items():
                premium = long_premium.get(c, 0.0)
                for (t_del,d,l,tr), price in node.price_path.items():
                    if tr != 3:
                        continue

                    if price  < 10:
                        new_price = price * 1.1
                        node.price_long_contract[(t_del,d,l,c)] = new_price
                        node.penalty_long_contract[(t_del,d,l,c)] = new_price * contract_breach_factor
                    else:
                        new_price = price + premium
                        node.price_long_contract[(t_del,d,l,c)] = new_price
                        node.penalty_long_contract[(t_del,d,l,c)] = new_price * contract_breach_factor

            # short contracts for every possible combination of t_sign and t_del
            for t_sign_idx in sign_periods:
                t_sign_date = dates[t_sign_idx] if t_sign_idx < max_idx else dates[-1]

                for (d,l,tr) in prod_loc_tr_keys:
                    if tr != 3:
                        continue

                    for idx_del in range(t_sign_idx, max_idx): 
                        t_date = dates[idx_del]

                        covering = tree.get_descendants_covering(n_id, idx_del, idx_del+1)
                        weight_sum = sum(desc.prob() for desc in covering)
                        if weight_sum <= 0:
                            continue
                                                    
                        mean_price = sum(desc.prob() * desc.price_path.get((t_date,d,l,tr), 0.0) for desc in covering) / weight_sum

                        mean_price = mean_price + (4 - tr) * 0.5
                        
                        delta_t = idx_del - t_sign_idx 
                        final_price = mean_price + (delta_t * price_beta) / len(dates)

                        node.price_contract[(t_sign_date, t_date, d, l, tr)] = final_price
                        node.penalty_contract[(t_sign_date, t_date, d, l, tr)] = final_price * contract_breach_factor
                        # the prices are based on the tranche 3 price, which is the higher of the tranche 2
                        # and 3 prices (see deterministic_price_demand_dataframe)
        return tree

    def convert_to_dates(self, series, param_tuple, seg_start, dates):
        """
        {(date, *param_tuple): value} for a series whose first value belongs to period index
        seg_start.
        """
        dict_converted = {(dates[seg_start + offset], *param_tuple): float(value) for offset, value in enumerate(series)}
        return dict_converted
        
    def build_scenario_fan(self, supply_specs: dict, dates:list, stage_periods: list, demand_specs:dict = {}, price_specs:dict = {},
                           random_state: int = 42, n_scenarios: int = 1000, scen_keep:int = 3, unc_scenario: bool = True, keep_stage: list = None):
        """
        Simulate a fan of n_scenarios scenarios over the whole horizon and reduce it to a scenario
        tree.

        1. Prices with an AR specification: one relative error path per price group, with the
           residuals of all groups drawn from the same historical forecast origin; price = point
           forecast * (1 + error), clipped to the historical range of actual / forecast.
        2. Supply: one relative error path per country, with the residuals of all countries drawn
           from the same forecast origin; supply = point forecast * (1 + error). With unc_scenario
           False the supply and price errors stay 0 (point forecast).
        3. Reduction: stage_periods are the period indices at which a new stage starts. Per stage,
           the scenarios in every node are reduced to keep_stage[k] children (default scen_keep)
           with Kantorovich backward reduction on the values of that stage.
        4. Contract prices and penalties are added with generate_contract_paths_for_tree.

        Demand is deterministic. Returns the ScenarioTreeStructure.
        """

        if not keep_stage:
            keep_stage = [scen_keep for i in range(len(stage_periods) + 1)]

        horizon = len(dates)

        rng = self.rng if self.rng is not None else np.random.default_rng(random_state)

        # all specifications by key ('supply', country), ('demand', (d, l, tr)) or ('price', (d, l, tr))
        all_specs = {("supply", country): v for country, v in supply_specs.items()}
        all_specs.update({("demand", (d, l, tr)): v for (d, l, tr), v in demand_specs.items()})
        all_specs.update({("price", (d, l, tr)): v for (d, l, tr), v in price_specs.items()})

        # supply series have type 'ar', price series with uncertainty 'ar_price', the rest 'deterministic'
        stoch_ar_keys = [k for k, spec in all_specs.items() if spec['type'] == 'ar']
        det_keys = [k for k, spec in all_specs.items() if spec['type'] == 'deterministic']

        # paths[key]: array (n_scenarios x horizon) with the simulated values of every series
        paths = {}
        N_obs = all_specs.get(stoch_ar_keys[0])['resid'].shape[0]

        for key, spec in all_specs.items():
            if spec['type'] == 'deterministic':
                paths[key] = np.tile(spec['values_by_step'], (n_scenarios, 1))
            else:
                paths[key] = np.zeros((n_scenarios, horizon))

        # price AR paths: one error path per price group, shared by all products of that group
        price_ar_keys = [k for k, spec in all_specs.items() if spec['type'] == 'ar_price']
        price_groups = {all_specs[k]['group']: all_specs[k] for k in price_ar_keys}
        group_errors = {prod_group: np.zeros((n_scenarios, horizon)) for prod_group in price_groups}

        if price_groups and unc_scenario:
            n_steps = min(len(price_stats['phi_by_step']) for price_stats in price_groups.values())
            for h in range(horizon):
                if h == 0:
                    series = {prod_group: price_stats['init_hist'] for prod_group, price_stats in price_groups.items()}
                else:
                    step = min(h - 1, n_steps - 1) # no data for horizons 13-18, hence use for these horizons the model of 12->13
                    series = {prod_group: price_stats['resid'][step] for prod_group, price_stats in price_groups.items()}
                common = None
                for ser in series.values():
                    common = ser.index if common is None else common.intersection(ser.index)

                for prod_group, price_stats in price_groups.items():
                    syn_indices = common[rng.choice(len(common), size=n_scenarios, replace=True)] # as multiple products use these forecast errors and they need to differ.
                    eps = series[prod_group].loc[syn_indices].to_numpy(dtype=float)
                    if h == 0:
                        group_errors[prod_group][:, h] = eps
                        continue
                    phi = np.atleast_1d(price_stats['phi_by_step'][step])
                    cur = price_stats['const_by_step'][step] + phi[0] * group_errors[prod_group][:, h - 1] + eps

                    if len(phi) > 1:
                        cur += phi[1] * group_errors[prod_group][:, h - 2]
                    group_errors[prod_group][:, h] = cur

        # apply the price generated scenarios
        for key in price_ar_keys:
            _, (d, l, tr) = key
            spec = all_specs[key]
            n_cols = len(spec['factor_min'])
            cols = np.minimum(np.arange(horizon), n_cols - 1)
            # price = point forecast * (1 + relative error), capped by maximum values in the dataset as range
            factor = 1.0 + group_errors[spec['group']]
            factor = np.clip(factor, spec['factor_min'][cols], spec['factor_max'][cols])
            paths[key] = spec['point_fc_values'] * factor

        # the AR model runs on the relative error (actual / forecast - 1), the supply follows from it
        supply_err = {key: np.zeros((n_scenarios, horizon)) for key in stoch_ar_keys}
        for h in range(0, horizon):
            # one historical forecast origin per scenario for all countries, to keep the correlation between countries
            syn_indices = rng.choice(N_obs, size=n_scenarios, replace=True)
            for key in stoch_ar_keys:
                spec = all_specs.get(key)
                error = supply_err[key]

                if unc_scenario:
                    if h == 0:
                        error[:, h] = spec['init_hist'][syn_indices]
                    else:
                        step = h - 1
                        eps = spec['resid'][syn_indices, step]
                        phi = np.atleast_1d(spec['phi_by_step'][step])
                        const = spec['const_by_step'][step]

                        error[:, h] = (error[:, h - 1] * phi[0]) + const + eps
                        # AR(2): phi is [phi1, phi2] from step 1 onwards, so h >= 2 here
                        if len(phi) > 1 and h >= 2:
                            error[:, h] += phi[1] * error[:, h - 2]

                # supply = point forecast * (1 + relative error)
                paths[key][:, h] = spec['point_fc_values'][h] * (1.0 + error[:, h])

        probabilities = np.ones(n_scenarios) / n_scenarios

        # build the tree stage by stage: in every node, the scenarios that pass through it are reduced to
        # keep_stage[k] children with Kantorovich backward reduction on their values in that stage
        tree = ScenarioTreeStructure()
        root = tree.create_root(state=0, path_supply= {}, path_demand={}, path_price={}, start_h=0, end_h=1, cond_prob=1.0)

        end_segs = stage_periods + [horizon]
        frontier = [(root, np.arange(n_scenarios), probabilities)]

        prev_seg_start = 0
        for k_idx, end_seg in enumerate(end_segs):
            seg_start = prev_seg_start
            seg_end = end_seg
            stage_num = k_idx + 1
            new_frontier = []
            n_keep_stage = keep_stage[k_idx]

            for parent_node, idx, probs in frontier:
                n_members = idx.shape[0]
                cur_prob = probs / probs.sum()

                param_scenario = {key: paths[key][idx][:, seg_start:seg_end] for key in paths.keys()}
                stacked_scenarios = np.hstack([param_scenario[key] for key in param_scenario.keys()])

                n_keep = min(n_keep_stage, n_members)
                kept_idx, kept_probs, assignement, clusters = self.kantrovic_backward_reduction(feature=stacked_scenarios, probs=cur_prob, n_keep=n_keep)

                for k, local_scen in enumerate(kept_idx):
                    local_cluster = clusters[local_scen]
                    global_scen = idx[local_scen]
                    global_cluster = idx[local_cluster]
                    branch_prob = kept_probs[k]

                    path_supply = {}
                    path_ext_supply = {}
                    for (type_param, country) in paths.keys():
                        if type_param != 'supply':
                            continue
                        series = paths[(type_param, country)][global_scen, seg_start:seg_end]
                        spec = all_specs[(type_param, country)]
                        path_supply.update(self.convert_to_dates(series=series, param_tuple=(spec['m_id'], spec['area']), seg_start=seg_start, dates=dates))
                        path_ext_supply.update(spec['ext_supply'])

                    path_demand = {}
                    for (type_param, param) in paths.keys():          # param is already (d, l, tr) after step 1
                        if type_param != 'demand':
                            continue
                        series = paths[(type_param, param)][global_scen, seg_start:seg_end]
                        path_demand.update(self.convert_to_dates(series, param, seg_start, dates))

                    path_price = {}
                    for (type_param, param) in paths.keys():
                        if type_param != 'price':
                            continue
                        series = paths[(type_param, param)][global_scen, seg_start:seg_end]
                        path_price.update(self.convert_to_dates(series, param, seg_start, dates))

                    child = tree.create_child(parent=parent_node, stage=stage_num, start_h=seg_start, end_h=seg_end, cond_prob=branch_prob, state={},
                                            path_supply=path_supply, path_demand=path_demand, path_price=path_price, path_ext_supply=path_ext_supply)
                    
                    new_frontier.append((child, global_cluster, probs[local_cluster]))

                parent_node.scale_children_probs()

            frontier = new_frontier
            prev_seg_start = seg_end

        adjusted_tree = self.generate_contract_paths_for_tree(tree=tree, dates=dates)

        return adjusted_tree

    def build_child_state(self, paths, rep, stoch_ar_keys, all_specs, parent, seg_len):
        """
        State of a child node for build_scenario_tree_forward: the last simulated value of every
        series and, for the AR(2) recursions, the value before it (key ('lag2', key)).
        """
        # last value per series, plus the value before it (('lag2', key)) for the AR(2) recursion
        child_state = {key: float(paths[key][rep, -1]) for key in all_specs}
        parent_state = parent.state if isinstance(parent.state, dict) else {}
        for key in stoch_ar_keys:
            child_state[key] = float(paths[key][rep, -1])   # also covers the ('price_err', group) keys
            if seg_len >= 2:
                child_state[('lag2', key)] = float(paths[key][rep, -2])
            else:
                child_state[('lag2', key)] = parent_state.get(key, 0.0)
        return child_state

    def build_scenario_tree_forward(self, supply_specs: dict, dates: list, stage_periods: list, branch_scenarios: int = 50, branch_clusters: int = 3, demand_specs:dict = {}, price_specs:dict = {},
                            horizon: int = 18, random_state: int = 42, do_perform_kmeans: bool = False, perform_kantorovic:bool = True):
        """
        Alternative tree construction (forward): in every node, branch_scenarios paths are simulated
        for the next stage only, starting from the node's state, and reduced to branch_clusters
        children with Kantorovich backward reduction (or k-means). Not called in this repository;
        with do_perform_kmeans=True it fails, as rep is not defined in that branch.
        """

        rng = self.rng if self.rng is not None else np.random.default_rng(random_state)

        tree = ScenarioTreeStructure()

        if do_perform_kmeans and perform_kantorovic:
            print(f'WARNING: both kmeans and Kantrovic booleans are True')
            return

        all_specs = {("supply", country): v for country, v in supply_specs.items()}
        all_specs.update({("demand", (d, l, tr)): v for (d, l, tr), v in demand_specs.items()})
        all_specs.update({("price", (d, l, tr)): v for (d, l, tr), v in price_specs.items()})

        stoch_ar_keys = [k for k, spec in all_specs.items() if spec["type"] == "ar"]

        # price AR: the error is simulated per price group, the product prices follow from it
        price_ar_keys = [k for k, spec in all_specs.items() if spec["type"] == "ar_price"]
        price_groups = {all_specs[k]['group']: all_specs[k] for k in price_ar_keys}
        price_err_keys = [("price_err", product_group) for product_group in price_groups]
        # supply AR: the relative error is simulated per country, the supply volume follows from it
        supply_err_keys = [("supply_err", country) for (_, country) in stoch_ar_keys]
        state_keys = supply_err_keys + price_err_keys

        root = tree.create_root(0, path_supply= {}, path_demand = {}, path_price= {}, cond_prob=1.0, start_h=0, end_h=1)

        boundaries = stage_periods + [horizon]     # add  last peroid to the boundaries list
        frontier = [root]
        prev_boundary = 0

        for k_idx, boundary in enumerate(boundaries):
            seg_start, seg_end = prev_boundary, boundary   # h in [seg_start, seg_end)
            if seg_end == seg_start:
                raise ValueError(f"Zero-length segment [{seg_start},{seg_end}) in stage_periods — "
                                f"remove leading/duplicate boundaries; the root node already "
                                f"represents the pre-reveal decision point.")
            
            new_frontier = []

            for parent in frontier:
                seg_len = seg_end - seg_start
                paths = {}

                stoch_keys = [k for k, spec in all_specs.items() if spec["type"] == "ar"]

                for key, spec in all_specs.items():
                    if spec["type"] == "deterministic":
                        seg_vals = spec["values_by_step"][seg_start: seg_end]  # 0-indexed values_by_step
                        paths[key] = np.tile(seg_vals, (branch_scenarios, 1))
                    elif spec['type'] == 'ar':
                        paths[key] = np.zeros((branch_scenarios, seg_len))

                if stoch_keys:
                    N_obs_resid = all_specs[stoch_keys[0]]["resid"].shape[0]
                    N_obs_hist = len(all_specs[stoch_keys[0]]["init_hist"])
                    for key in stoch_keys:
                        paths[("supply_err", key[1])] = np.zeros((branch_scenarios, seg_len))

                    for j, h in enumerate(range(seg_start, seg_end)):
                        if h == 0:
                            syn_indices = rng.choice(N_obs_hist, size=branch_scenarios, replace=True)
                        else:
                            syn_indices = rng.choice(N_obs_resid, size=branch_scenarios, replace=True)

                        # the AR model runs on the relative error, the parent passes its last error(s) via its state
                        for key in stoch_keys:
                            spec = all_specs[key]
                            err_key = ("supply_err", key[1])

                            if h == 0:
                                cur = spec['init_hist'][syn_indices]
                            else:
                                step = h-1
                                prev = paths[err_key][:, j - 1] if j > 0 else np.full(branch_scenarios, parent.state[err_key])
                                eps = spec['resid'][syn_indices, step]

                                phi = np.atleast_1d(spec['phi_by_step'][step])
                                cur = prev * phi[0] + spec['const_by_step'][step] + eps
                                # AR(2): phi is [phi1, phi2] from step 1 onwards, so h >= 2 here
                                if len(phi) > 1:
                                    if j >= 2:
                                        prev2 = paths[err_key][:, j - 2]
                                    elif j == 1:
                                        prev2 = np.full(branch_scenarios, parent.state[err_key])
                                    else:
                                        prev2 = np.full(branch_scenarios, parent.state[('lag2', err_key)])
                                    cur = cur + phi[1] * prev2
                            paths[err_key][:, j] = cur

                    for key in stoch_keys:
                        # supply = point forecast * (1 + relative error)
                        paths[key][:] = all_specs[key]['point_fc_values'][seg_start:seg_end] * (1.0 + paths[("supply_err", key[1])])

                if price_groups:
                    n_steps = min(len(price_stats['phi_by_step']) for price_stats in price_groups.values())
                    for prod_group in price_groups:
                        paths[("price_err", prod_group)] = np.zeros((branch_scenarios, seg_len))

                    for j, h in enumerate(range(seg_start, seg_end)):
                        # residuals on the dates all groups share -> one draw for all groups keeps the correlation
                        # between the price groups; the draw is independent of the supply indices
                        if h == 0:
                            series = {prod_group: price_stats['init_hist'] for prod_group, price_stats in price_groups.items()}
                        else:
                            # no price data for the later horizons (e.g. 13-18): keep applying the last fitted AR model
                            step = min(h - 1, n_steps - 1)
                            series = {prod_group: price_stats['resid'][step] for prod_group, price_stats in price_groups.items()}
                        common = None
                        for ser in series.values():
                            common = ser.index if common is None else common.intersection(ser.index)
                        draw_dates = common[rng.choice(len(common), size=branch_scenarios, replace=True)]

                        for prod_group, gs in price_groups.items():
                            key = ("price_err", prod_group)
                            eps = series[prod_group].loc[draw_dates].to_numpy(dtype=float)
                            if h == 0:
                                paths[key][:, j] = eps
                                continue
                            prev = paths[key][:, j - 1] if j > 0 else parent.state[key]
                            phi = np.atleast_1d(gs['phi_by_step'][step])
                            cur = gs['const_by_step'][step] + phi[0] * prev + eps
                            # AR(2): phi is [phi1, phi2] from step 1 onwards, so h >= 2 here
                            if len(phi) > 1:
                                if j >= 2:
                                    prev2 = paths[key][:, j - 2]
                                elif j == 1:
                                    prev2 = parent.state[key]
                                else:
                                    prev2 = parent.state[('lag2', key)]
                                cur = cur + phi[1] * prev2
                            paths[key][:, j] = cur

                    for key in price_ar_keys:
                        spec = all_specs[key]
                        cols = np.minimum(np.arange(seg_start, seg_end), len(spec['factor_min']) - 1)
                        # price = point forecast * (1 + relative error), capped by the historical actual/forecast range
                        factor = 1.0 + paths[("price_err", spec['group'])]
                        factor = np.clip(factor, spec['factor_min'][cols], spec['factor_max'][cols])
                        paths[key] = spec['point_fc_values'][seg_start:seg_end] * factor

                feature = np.hstack([paths[key] for key in state_keys])
                probs0 = np.full(branch_scenarios, 1.0 / branch_scenarios) # for Kantrovic backward reduction

                if do_perform_kmeans:
                    labels = self.perform_kmeans(feature=feature, n_clusters=10, random_state=42) #(n_clusters=min(branch_clusters, branch_scenarios), n_init=10, random_state=random_state).fit_predict(feature)
                    for lbl in np.unique(labels):
                        mask = labels == lbl
                        weight = mask.sum() / branch_scenarios

                        child_state = self.build_child_state(paths, rep, state_keys, all_specs, parent, seg_len)
                        child_supply = {}
                        for country in supply_specs:
                            spec = all_specs[("supply", country)]
                            series = paths[("supply", country)][rep, :]
                            child_supply.update(self.convert_to_dates(series, (spec['m_id'], spec['area']), seg_start, dates))

                        child_demand = {}
                        for key in demand_specs:
                            series = paths[("demand", key)][rep, :]
                            child_demand.update(self.convert_to_dates(series, key, seg_start, dates))

                        child_price = {}
                        for key in price_specs:
                            series = paths[("price", key)][rep, :]
                            child_price.update(self.convert_to_dates(series, key, seg_start, dates))

                        child = tree.create_child(parent, k_idx + 1, seg_start, seg_end, weight,
                                                child_state, child_supply, child_demand, child_price)
                        new_frontier.append(child)

                if perform_kantorovic:
                    kept_idx, weights, _assignment, _clusters = self.kantrovic_backward_reduction(feature=feature, probs=probs0, n_keep=min(branch_clusters, branch_scenarios))

                    for pos, rep in enumerate(kept_idx):
                        weight = weights[pos]

                        child_state = self.build_child_state(paths, rep, state_keys, all_specs, parent, seg_len)
                        child_ext_supply = {}
                        child_supply = {}
                        for country in supply_specs:
                            spec = all_specs[("supply", country)]
                            series = paths[("supply", country)][rep, :]
                            child_supply.update(self.convert_to_dates(series, (spec['m_id'], spec['area']), seg_start, dates))
                            child_ext_supply.update(spec['ext_supply'])

                        child_demand = {}
                        for key in demand_specs:                     # key is (d, l, tr)
                            series = paths[("demand", key)][rep, :]
                            child_demand.update(self.convert_to_dates(series, key, seg_start, dates))

                        child_price = {}
                        for key in price_specs:
                            series = paths[("price", key)][rep, :]
                            child_price.update(self.convert_to_dates(series, key, seg_start, dates))

                        child = tree.create_child(parent, k_idx + 1, seg_start, seg_end, weight, child_state, child_supply, child_demand, child_price, path_ext_supply=child_ext_supply)
                        new_frontier.append(child)

                parent.scale_children_probs()

            frontier = new_frontier
            prev_boundary = boundary

        tree_adjusted = self.generate_contract_paths_for_tree(tree=tree, dates=dates)

        return tree_adjusted

    def build_ev_scenario_tree(self, tree, dates):
        """
        Expected-value tree of tree: a single path with one node per stage, whose supply, demand and
        prices are the probability-weighted means over the nodes of that stage. The contract prices
        are generated again on this path.
        """
        nodes_by_stage = collections.defaultdict(list)
        for node in tree.nodes.values():
            if node.parent is None:
                continue
            nodes_by_stage[node.stage].append(node)

            # NOTE: this block is indented inside the loop over the nodes, so the EV tree is rebuilt for
            # every node; the tree of the last iteration, which has all nodes, is the one that is returned
            old_root = tree.root
            ev_tree = ScenarioTreeStructure()
            parent = ev_tree.create_root(state=0, path_supply={}, path_demand={}, path_price={}, start_h=old_root.start_h, end_h=old_root.end_h, cond_prob=1.0)

            for stage in sorted(nodes_by_stage):
                nodes = nodes_by_stage[stage]
                time_window = {(n.start_h, n.end_h) for n in nodes}
                start_h, end_h = time_window.pop()

                child = ev_tree.create_child(parent = parent, stage=stage, start_h=start_h, end_h=end_h, cond_prob = 1.0, state={}, path_ext_supply=self.expected_paths(nodes, 'ext_supply_path'),
                                             path_supply=self.expected_paths(nodes, 'supply_path'), path_demand=self.expected_paths(nodes, 'demand_path'), path_price=self.expected_paths(nodes,'price_path'))
                parent = child

        self.generate_contract_paths_for_tree(tree=ev_tree, dates = dates)

        return ev_tree

    def expected_paths(self, nodes, parameter):
        """
        Probability-weighted mean of the node attribute parameter (e.g. 'supply_path') over nodes,
        per key.
        """
        weighted_sum = collections.defaultdict(float)
        weight = collections.defaultdict(float)
        total_prob = 0.0
        for node in nodes:
            p = node.prob()
            total_prob += p
            for key, value in (getattr(node, parameter, None) or {}).items():
                weighted_sum[key] += p * value
                weight[key] += p

        ev_path = {}
        for key, ev_sum in weighted_sum.items():
            ev_path[key] = ev_sum / weight[key]

        return ev_path

    def analysing_scenarios_spaghettiplots_tree(self, tree, target_country, supply_specs, dates, stage_periods, path,
                                                n_lines=None, source: str = 'tree', gen_paths: np.ndarray = None,
                                                report_h=(1, 2,3,4,5,6,7,8,9,10,11,12), n_boot: int = 2000, alpha: float = 0.05,
                                                block_len: int = 1, plot: bool = True, seed: int = 0):
        """
        Validate the supply scenarios of one country against the history.

        The supply paths of the leaves are converted back to relative errors and compared per
        horizon with the historical errors: mean, standard deviation and 5% / 95% quantiles, with
        bootstrap confidence intervals for the historical statistics (n_boot draws, block bootstrap
        with blocks of block_len). Prints a summary table and, with plot, saves a spaghetti plot of
        the scenarios and the history in path / 'plots'.

        source only changes the title and file name; gen_paths is not used. Returns the summary
        table.
        """

        prod_to_type = {'CHE_Foil': 'CHE', 'SMP':'SMP', 'WMP':'WMP', 'Butter_IP':'Butter', 'Whey_CHE_IFT/DM': 'Whey'}
        prod_to_cat = {'SMP': 'Category 1', 'WMP': 'Category 2', 'Butter':'Category 3', 'CHE': 'Category 4', 'Whey': 'Category 5'}

        rng = np.random.default_rng(seed)
        historical_obs_fe = self.df_obs_fe[target_country]
        hist = historical_obs_fe.to_numpy(dtype=float)
        n_hist, H = hist.shape
        dates = dates[:H]

        leaves = tree.get_leaves()
        S = len(leaves)
        scenarios = np.zeros((S, H))
        probs = np.zeros(S)
        branch_id = np.zeros(S, dtype=int)
        spec = supply_specs[target_country]
        m_id, area = spec['m_id'], spec['area']

        for w, leaf in enumerate(leaves):
            try:
                # the tree holds supply volumes, convert back to relative errors to compare with the history
                scenarios[w, :] = tree.get_full_supply_path(leaf.node_id, m_id, area)[:H] / spec['point_fc_values'][:H] - 1.0
            except ValueError as e:
                print(f"Error extracting path for {target_country}: Array length mismatch. {e}")
                return
            probs[w] = leaf.prob()
            ancestors = tree.get_ancestors(leaf.node_id)   # root -> leaf
            branch_id[w] = ancestors[1].node_id if len(ancestors) > 1 else ancestors[0].node_id

        w_sim = probs / probs.sum()

        # ---------- statistics ----------
        def weighted_percentile(data, weights, pct):
            order = np.argsort(data, axis=0)
            sorted_data = np.take_along_axis(data, order, axis=0)
            sorted_w = np.take_along_axis(np.tile(weights[:, None], (1, data.shape[1])), order, axis=0)
            cum_w = np.cumsum(sorted_w, axis=0) - 0.5 * sorted_w
            cum_w /= sorted_w.sum(axis=0, keepdims=True)
            return np.array([np.interp(pct / 100.0, cum_w[:, h], sorted_data[:, h]) for h in range(data.shape[1])])

        def hist_stats(x):
            return {'Mean': x.mean(axis=0),
                    'Std':  x.std(axis=0, ddof=1),
                    'q5':   np.quantile(x, 0.05, axis=0),
                    'q95':  np.quantile(x, 0.95, axis=0)}

        mean_sim = w_sim @ scenarios
        sim = {'Mean': mean_sim,
               'Std':  np.sqrt(w_sim @ (scenarios - mean_sim) ** 2),
               'q5':   weighted_percentile(scenarios, w_sim, 5),
               'q95':  weighted_percentile(scenarios, w_sim, 95)}
        hst = hist_stats(hist)

        # ---------- bootstrap CI for historical statistics ----------
        def boot_idx():
            if block_len <= 1:
                return rng.integers(0, n_hist, n_hist)
            n_blocks = int(np.ceil(n_hist / block_len))
            starts = rng.integers(0, n_hist - block_len + 1, n_blocks)
            return (starts[:, None] + np.arange(block_len)).ravel()[:n_hist]

        boots = {k: np.empty((n_boot, H)) for k in hst}
        for b in range(n_boot):
            bs = hist_stats(hist[boot_idx()])
            for k in boots:
                boots[k][b] = bs[k]
        ci_lo = {k: np.quantile(v, alpha / 2, axis=0) for k, v in boots.items()}
        ci_hi = {k: np.quantile(v, 1 - alpha / 2, axis=0) for k, v in boots.items()}

        # ---------- summary table ----------
        rows = [h for h in report_h if 1 <= h <= H]
        data = {}
        for k in ['Mean', 'Std', 'q5', 'q95']:
            idx = [h - 1 for h in rows]
            data[(k, 'Hist')] = hst[k][idx]
            data[(k, 'CI low')] = ci_lo[k][idx]
            data[(k, 'CI high')] = ci_hi[k][idx]
            data[(k, 'Tree')] = sim[k][idx]
            data[(k, 'in CI')] = (sim[k][idx] >= ci_lo[k][idx]) & (sim[k][idx] <= ci_hi[k][idx])

        df_summary = pd.DataFrame(data, index=pd.Index(rows, name='h'))
        df_summary.columns = pd.MultiIndex.from_tuples(df_summary.columns)

        n_in = int(df_summary.xs('in CI', axis=1, level=1).to_numpy().sum())
        n_tot = len(rows) * 4
        with pd.option_context('display.max_columns', None, 'display.width', 250, 'display.precision', 4):
            print(f"\n{target_country} — Hist vs 'Tree' (95% bootstrap CI, n={n_hist}, block_len={block_len})")
            print(df_summary)
            print(f"{n_in}/{n_tot} 'Tree' statistics lie within the historical CI.")

        # ---------- plot ----------
        if plot:
            fig, ax = plt.subplots(figsize=(12, 6))
            unique_branches = np.unique(branch_id)
            cmap = plt.get_cmap('tab10' if len(unique_branches) <= 10 else 'tab20')
            color_map = {b: cmap(i % cmap.N) for i, b in enumerate(unique_branches)}

            if n_lines is None:
                n_lines = S if source == 'tree' else 200
            plot_idx = range(S) if n_lines >= S else rng.choice(S, size=n_lines, replace=False)
            for idx in plot_idx:
                ax.plot(dates, scenarios[idx, :], color=color_map[branch_id[idx]], alpha=0.25, linewidth=1)

            n_lines_hist = min(n_lines, n_hist)
            for idx in rng.choice(n_hist, size=n_lines_hist, replace=False):
                ax.plot(dates, hist[idx, :], color='green', alpha=0.15, linewidth=1)

            ax.plot(dates, hist.max(axis=0), color='red', linestyle='--', linewidth=2, label='Historical Max')
            ax.plot(dates, hist.min(axis=0), color='red', linestyle='--', linewidth=2, label='Historical Min')
            ax.plot(dates, sim['q95'], color='black', linestyle=':', linewidth=2, label=f'Tree 95th')
            ax.plot(dates, sim['q5'], color='black', linestyle=':', linewidth=2, label=f'Tree 5th')
            ax.plot(dates, np.percentile(hist, 95, axis=0), color='red', linestyle=':', linewidth=2, label='Historical 95th')
            ax.plot(dates, np.percentile(hist, 5, axis=0), color='red', linestyle=':', linewidth=2, label='Historical 5th')
            ax.plot(dates, sim['Mean'], color='black', linewidth=2, label=f'Tree Mean')
            ax.plot(dates, hst['Mean'], color='orange', linewidth=2, label='Historical Mean')

            for sp in stage_periods:
                if sp < len(dates):
                    ax.axvline(dates[sp], color='gray', linestyle='--', linewidth=1, alpha=0.6)
            ax.axhline(0, color='black', linewidth=1, alpha=0.5)

            title = (f"Tree Scenario Validation: {target_country}"
                     if source == 'tree' else f"Generator Validation: {target_country} ({S} scenarios)")
            ax.set_title(title)
            ax.set_xlabel("Planning Horizon Date")
            ax.set_ylabel("Relative Forecast Error")
            ax.set_xticks(dates)
            ax.tick_params(axis='x', rotation=45)
            ax.legend()
            ax.grid(True)
            plt.tight_layout()

            output_path = path / 'plots'
            os.makedirs(output_path, exist_ok=True)
            fig.savefig(os.path.join(output_path, f"spaghetti_plot_{source}_{target_country}.png"),
                        bbox_inches='tight', dpi=300)   # save BEFORE show, otherwise the file can be blank
            plt.show()

        return df_summary

    def validate_correlation_between_suppliers(self, tree: "ScenarioTreeStructure", df_hist, supply_specs: dict, path,
                                               horizons: int = None, countries: list = ['NET', 'BEL', 'GER'],
                                               weighted: bool = True):
        """
        Compare, per horizon, the correlation between the supply of the countries in the tree leaves
        with the historical correlation of their relative errors: the Frobenius distance between the
        correlation matrices, and per country pair the historical correlation with a bootstrap 95%
        interval and a bootstrap p-value. Saves a plot in path and returns the distances.
        Not called in this repository; horizons must be given (with horizons=None the call fails).
        """
        leaves = tree.get_leaves()
        n_leaves = len(leaves)
        
        if horizons is None:
            # Map the first country to its IDs to determine the horizon length
            spec_0 = supply_specs(countries[0])
            horizons = len(tree.get_full_supply_path(leaves[0].node_id, spec_0['m_id'], spec_0['area']))

        weights = np.array([leaf.prob() for leaf in leaves]) if weighted else None

        # Dynamically map each country to its respective m_id and area
        scenarios = {
            c: np.vstack([
                tree.get_full_supply_path(leaf.node_id, supply_specs[c]['m_id'], supply_specs[c]['area'])[:horizons] 
                for leaf in leaves
            ])
            for c in countries
        }

        def weighted_corr(vals, w):
            cov = np.cov(vals, rowvar=False, aweights=w)
            std = np.sqrt(np.diag(cov))
            return cov / np.outer(std, std)

        def bootstrap_hist_corr(df_hist, countries, B=2000, block_size=1, seed=1):
            rng = np.random.default_rng(seed)
            X = {c: df_hist[c].to_numpy()[:, :horizons] for c in countries}
            n = X[countries[0]].shape[0]
            pairs = list(itertools.combinations(countries, 2))
            draws = {pair: np.empty((B, horizons)) for pair in pairs}

            n_blocks = int(np.ceil(n / block_size))
            for b in range(B):
                starts = rng.integers(0, n - block_size + 1, size=n_blocks)
                idx = (starts[:, None] + np.arange(block_size)).ravel()[:n]
                for c1, c2 in pairs:
                    x, y = X[c1][idx], X[c2][idx]
                    xc, yc = x - x.mean(0), y - y.mean(0)
                    draws[(c1, c2)][b] = (xc * yc).sum(0) / np.sqrt((xc**2).sum(0) * (yc**2).sum(0))
            return draws

        distance = []
        unique_pairs = list(itertools.combinations(countries, 2))
        pair_hist = {pair: [] for pair in unique_pairs}
        pair_scen = {pair: [] for pair in unique_pairs}

        boot = bootstrap_hist_corr(df_hist, countries, B=2000, block_size=1)

        for h in range(horizons):
            hist_h = pd.DataFrame({c: df_hist[c].iloc[:, h] for c in countries})
            corr_hist = hist_h.corr()

            scen_h = pd.DataFrame({c: scenarios[c][:, h] for c in countries})
            corr_scen = pd.DataFrame(weighted_corr(scen_h.to_numpy(), weights), index=countries, columns=countries)

            diff_matrix = corr_hist.to_numpy() - corr_scen.to_numpy()
            frob_norm = np.linalg.norm(diff_matrix, ord='fro')
            distance.append(frob_norm)

            if frob_norm > 0.5:
                print(f"WARNING: High correlation breakdown at horizon {h+1} (Distance: {frob_norm:.3f})")

            pair_dist = {pair: [] for pair in unique_pairs}
            for c1, c2 in unique_pairs:
                rho_hist = corr_hist.loc[c1, c2]
                rho_scen = corr_scen.loc[c1, c2]
                pair_hist[(c1, c2)].append(rho_hist)
                pair_scen[(c1, c2)].append(rho_scen)

                pair_frob = np.sqrt(2) * abs(rho_hist - rho_scen)

                pair_dist[(c1, c2)].append(pair_frob)
                d = boot[(c1, c2)][:, h]
                ci_lo, ci_hi = np.percentile(d, [2.5, 97.5])
                p_boot = 2 * min(np.mean(d <= rho_scen), np.mean(d >= rho_scen))
                p_boot = min(p_boot, 1.0)

                print(f'h={h+1:>3} | {c1}-{c2} | hist: {rho_hist:.3f} [{ci_lo:.3f}, {ci_hi:.3f}] '
                      f'| scen: {rho_scen:.3f} | p_boot: {p_boot:.3f}')

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        x_axis = range(1, horizons + 1)

        ax1.plot(x_axis, distance, marker='o', color='red', label='Frobenius Distance')
        ax1.axhline(0.5, color='black', linestyle=':', label='Warning Threshold (0.5)')
        ax1.set_title("Correlation Structure Divergence over Planning Horizon (Tree Leaves)")
        ax1.set_ylabel("Frobenius Distance")
        ax1.legend()
        ax1.grid(True)

        colors = ['blue', 'green', 'purple']
        for idx, (c1, c2) in enumerate(unique_pairs):
            pair_label = f"{c1} vs {c2}"
            color = colors[idx % len(colors)]
            ax2.plot(x_axis, pair_hist[(c1, c2)], marker='x', linestyle='-', color=color, label=f'Hist {pair_label}')
            ax2.plot(x_axis, pair_scen[(c1, c2)], marker='o', linestyle='--', color=color, alpha=0.6, label=f'Tree {pair_label}')

        ax2.set_xlabel("Planning Horizon")
        ax2.set_ylabel("Correlation Value (-1 to 1)")
        ax2.set_ylim(-1.1, 1.1)
        ax2.legend(loc='upper right', bbox_to_anchor=(1.25, 1))
        ax2.grid(True)

        plt.tight_layout()
        os.makedirs(path, exist_ok=True)
        filepath = os.path.join(path, "Supplier_correlation.png")
        fig.savefig(filepath, bbox_inches='tight', dpi=300)
        plt.show()

        return distance

    def validate_autocorrelation_per_supplier(self, tree: "ScenarioTreeStructure", df_hist, supply_specs: dict, path,
                                                horizons: int = None, countries: list = ['NET', 'BEL', 'GER'],
                                                weighted: bool = True):
            """
            Compare the correlation across horizons (horizon x horizon correlation matrix) of the
            simulated price paths in the tree leaves with that of the historical relative price
            errors, for every price series in countries, given as (product, location, tranche). A
            bootstrap of the history gives the 95% quantile of the distance (Frobenius norm, and
            RMSE per horizon) that can occur by chance. Saves the heatmaps and RMSE plots in path
            and returns {product: Frobenius distance}.

            Despite its name it works on price series; the default countries do not work.
            supply_specs and horizons are not used.
            """
            prod_to_type = {'CHE_Foil': 'CHE', 'SMP':'SMP', 'WMP':'WMP', 'Butter_IP':'Butter', 'Whey_CHE_IFT/DM': 'Whey'}
            prod_to_cat = {'SMP': 'Category 1', 'WMP': 'Category 2', 'Butter':'Category 3', 'CHE': 'Category 4', 'Whey': 'Category 5'}
            leaves = tree.get_leaves()
            n_leaves = len(leaves)
            
            (d,l,tr) = countries[0]
            horizons = len(tree.get_full_price_path(leaves[0].node_id, d=d, l=l, tr=tr)[:13])
    
            weights = np.array([leaf.prob() for leaf in leaves]) if weighted else None
    
            def weighted_corr(scen, w):
                cov = np.cov(scen, rowvar=False, aweights=w)
                std = np.sqrt(np.diag(cov))
                return cov / np.outer(std, std)
    
            distances = {}
            q95_frob = {}
            fig, axes = plt.subplots(len(countries), 3, figsize=(18, 5 * len(countries)))
            if len(countries) == 1:
                axes = [axes]
    
            for idx, (d,l,tr) in enumerate(countries):
                hist_c = df_hist[prod_to_type.get(d)] 
            

                # Extract spec variables for this specific country
                scen_c = np.vstack([
                                tree.get_full_price_path(leaf.node_id, d=d, l=l, tr=tr)[:horizons] 
                                for leaf in leaves
                            ])
    
                corr_hist = hist_c.corr().to_numpy()
                corr_scen = weighted_corr(scen_c, weights) if weighted else pd.DataFrame(scen_c).corr().to_numpy()

                def compute_fb_distance(corr_hist, corr_sample):
                    diff_matrix = corr_hist - corr_sample
                    rmse_matrix = diff_matrix.copy()
                    np.fill_diagonal(rmse_matrix, np.nan)
                    rmse_per_h = np.sqrt(np.nanmean(rmse_matrix**2, axis = 1))
                    frob_norm = np.linalg.norm(diff_matrix, ord='fro')

                    return frob_norm, rmse_per_h

                corr_stats_frob = []
                corr_stats_rmse = []
                rng = np.random.default_rng(seed=0) 
                for bs in tqdm(range(2000), desc='bootstrapping per supplier'):
                    random_vector = np.random.choice(np.arange(hist_c.shape[0]), size=hist_c.shape[0], replace=True)
                    bs_matrix = hist_c.iloc[random_vector]
                    bs_corr = bs_matrix.corr().to_numpy()
                    forb_norm_comp, rmse_bs = compute_fb_distance(corr_hist=corr_hist, corr_sample=bs_corr)
                    corr_stats_frob.append(forb_norm_comp)
                    corr_stats_rmse.append(rmse_bs)

                q95_frob[d] = np.quantile(corr_stats_frob, 0.95)
                q95_rmse = np.quantile(corr_stats_rmse, 0.95, axis=0)

                # distance of the tree to the historical correlation, with the same measures as in the bootstrap
                frob_norm, rmse_per_h = compute_fb_distance(corr_hist=corr_hist, corr_sample=corr_scen)
                above_q95 = rmse_per_h > q95_rmse

    
                distances[d] = frob_norm
    
    
                h_labels = range(1, horizons + 1)
    
                sns.heatmap(corr_hist, ax=axes[idx][0], cmap='coolwarm', vmin=-1, vmax=1, cbar=False, xticklabels=h_labels, yticklabels=h_labels)
                axes[idx][0].set_title(f"{prod_to_cat[prod_to_type.get(d)]} - Historical (N={hist_c.shape[0]})")
                axes[idx][0].set_xlabel('Horizon')
                axes[idx][0].set_ylabel('Horizon')
    
                sns.heatmap(corr_scen, ax=axes[idx][1], cmap='coolwarm', vmin=-1, vmax=1, cbar=False,
                            xticklabels=h_labels, yticklabels=h_labels)
                axes[idx][1].set_title(f"{prod_to_cat[prod_to_type.get(d)]} - Simulated scenarios (Dist: {frob_norm:.2f}, N={n_leaves})")
                axes[idx][1].set_xlabel('Horizon')
                axes[idx][1].set_ylabel('Horizon')
    
                h_arr = np.arange(1, horizons + 1)
                axes[idx][2].plot(h_arr, rmse_per_h, marker='o', linestyle='--', color='red', label='Tree RMSE')
                axes[idx][2].plot(h_arr, q95_rmse, marker='s', linestyle=':', color='green', label='Bootstrap q95')
                axes[idx][2].scatter(h_arr[above_q95], rmse_per_h[above_q95], s=150, facecolors='none', edgecolors='black', label='Above q95')
                axes[idx][2].set_title(f"{prod_to_cat[prod_to_type.get(d)]} - RMSE per horizon")
                axes[idx][2].set_xticks(h_arr)
                axes[idx][2].set_xlabel("Horizon")
                axes[idx][2].set_ylabel("RMSE of correlations with the other horizons")
                axes[idx][2].legend()
                axes[idx][2].grid(True)
    
            plt.tight_layout()
            os.makedirs(path, exist_ok=True)
            output_path = os.path.join(str(path), 'offset_correlation.png')
            fig.savefig(output_path, bbox_inches='tight', dpi=300)
            plt.show()
    
            for d, dist in distances.items():
                print(f"WARNING: High temporal structure divergence for {prod_to_cat[prod_to_type.get(d)]} (Frobenius: {dist:.3f}, q95: {q95_frob[d]:.3f})")
    
            return distances
        



    def plot_historical_autocorrelation(self, df_hist, path, countries: list = ['NET', 'BEL', 'GER']):
        """
        Heatmaps of the historical correlation across horizons per series in countries (price groups
        or countries), saved in path. Not called in this repository.
        """
        prod_to_cat = {'SMP': 'Category 1', 'WMP': 'Category 2', 'Butter':'Category 3', 'CHE': 'Category 4', 'Whey': 'Category 5'}

        import math
        n = len(countries)
        n_cols = 3
        nrows = math.ceil(n/n_cols)
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 5.5), squeeze=False, constrained_layout=True)
        axes = axes[0]

        corr_mats = {}
        for idx, c in enumerate(countries):
            hist_c = df_hist[c] if isinstance(df_hist, dict) else df_hist.xs(c, level='Country', axis=1)
            corr_hist = hist_c.corr().to_numpy()
            corr_mats[c] = corr_hist

            sns.heatmap(corr_hist, ax=axes[idx], cmap='coolwarm', vmin=-1, vmax=1,
                        cbar=False, square=True)
            axes[idx].set_title(f"{prod_to_cat.get(c)} - Historical (N={hist_c.shape[0]})")
            axes[idx].set_xlabel("Horizon")
            axes[idx].set_ylabel("Horizon" if idx == 0 else "")

        # One shared colorbar, taking space from all axes equally
        fig.colorbar(axes[0].collections[0], ax=axes, shrink=0.8, label="Correlation")

        os.makedirs(path, exist_ok=True)
        output_path = os.path.join(str(path), 'historical_correlation.png')
        fig.savefig(output_path, bbox_inches='tight', dpi=300)
        plt.show()

        return corr_mats

    def plot_historical_rfe(self, df_hist, categories: list = ['SMP', 'WMP', 'Butter', 'CHE', 'Whey']):
        """
        Plot the minimum, mean and maximum historical relative price error per horizon for the given
        price groups. Not called in this repository.
        """
        prod_to_cat = {'SMP': 'Category 1', 'WMP': 'Category 2', 'Butter':'Category 3', 'CHE': 'Category 4', 'Whey': 'Category 5'}
        fig, ax = plt.subplots(figsize=(10,5)) 
        colors = {'Butter': 'tab:blue', 'SMP': 'tab:orange', 'WMP': 'tab:green', 'CHE': 'tab:red', 'Whey': 'tab:purple'}

        for i, cat in enumerate(categories):
            hist_c = df_hist[cat]
            range_h_min = hist_c.min(axis=0).to_numpy(dtype=float)
            range_h_max = hist_c.max(axis=0).to_numpy(dtype=float)
            range_h_mean = hist_c.mean(axis=0).to_numpy(dtype=float)

            x = np.arange(len(range_h_min))

            plt.plot(x, range_h_mean, color = colors[cat], linestyle='-')
            plt.plot(x, range_h_min, color=colors[cat], linestyle = '--',label = prod_to_cat.get(cat), )
            plt.plot(x, range_h_max, color = colors[cat], linestyle= '--')
            plt.fill_between(x, range_h_min, range_h_max, color=colors[cat], alpha = 0.1)
        
        ax.set_xlabel('Horizon')
        ax.set_ylabel('RFE')
        ax.axhline(0, color='black', linewidth=1)
        ax.grid(True, alpha = 0.3)
        ax.set_xticks(x)
        plt.legend()
        plt.show()   
            

if __name__ == "__main__":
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

    period_set = set()
    for machine in map_machines.values():
        if machine.active and machine.capacity:
            period_set.update(machine.capacity.keys())
    sorted_dates = list(sorted(period_set))
    print(f'len dates: {len(sorted_dates)}')

    raw_milk_products = {}
    map_rm_to_ctry = {
        'Raw_Milk_BE' : 'BEL',
        'Raw_Milk_GE_LL': 'GER',
        'Raw_Milk_NL': 'NET'
    }

    for p in map_products.values():
        if p.is_raw_milk and p.supply:
            ctry = map_rm_to_ctry.get(p.ID)
            if ctry:
                raw_milk_products[ctry] = p
            else:
                print(f'Excluded {p.ID} from the supply (no country mapping)')

    # contract products (only passed on to build_dataframe_forall_param, which does not use it)
    set_contract_products = set()
    for product in list_products:
        demand_price = product.demand_price
        if not demand_price:
            continue
        for key in demand_price.keys():
            t, loc, tr = key
            if tr in [2,3]:
                set_contract_products.add(product)
                break

    print(f'Number of product-tranche combinations: {len(set_contract_products)}')
    list_contract_products = list(set_contract_products)
    for prod in list_contract_products:
        print(prod.ID)

    supply_path = cfg.SUPPLY_HISTORY
    demand_path = cfg.DEMAND_HISTORY
    price_path = cfg.PRICE_HISTORY

    uncertainty_data_loader = Data_loader_unc(supply_path=supply_path, demand_path=demand_path, price_path=price_path, filter_IQR=False, filter_specific=True)
    
    # Initialiseer met de dictionaries uit de loader
    supply_scenario = ScenarioTreeScenarios(df_fe=uncertainty_data_loader.df_errors, df_obs_fe=uncertainty_data_loader.df_supply_horizons, df_forecasted_values=uncertainty_data_loader.supply_data,
                                            price_obs_fe=uncertainty_data_loader.df_price_horizons, include_price_uncertainty = True, price_ar_order=1)

    e0_hist = {}
    for country in ['NET', 'GER', "BEL"]:
        e0_hist[country] = supply_scenario.df_obs_fe[country].iloc[:,0].to_numpy()

    supply_specs, demand_specs, price_specs = supply_scenario.build_dataframe_forall_param(target_products=set_contract_products, dates=sorted_dates, supply_obs=e0_hist, target_countries=['NET', 'GER', 'BEL'], map_products=map_products, map_locations=map_locations, price_obs = {})

    # single-stage fan of 5000 scenarios, to validate the generated scenarios against the history
    stage_periods = []
    keep_stage = [5000]
    tree2 = supply_scenario.build_scenario_fan(supply_specs=supply_specs, demand_specs=demand_specs, price_specs=price_specs, dates=sorted_dates,stage_periods=stage_periods, n_scenarios=5000, scen_keep=5000, keep_stage=keep_stage)    

    path = Path(f'comparing_scenario_trees/step_by_step/')
    path2 = Path(f'comparing_scenario_trees/scenario_fan_reduction/')
    for country in ['NET', "BEL", "GER"]:
        supply_scenario.analysing_scenarios_spaghettiplots_tree(tree2, supply_specs=supply_specs, dates = sorted_dates,target_country=country, stage_periods = [], path=path2)

    # NOTE: validate_autocorrelation_per_supplier expects price series (product, location, tranche) in
    # countries; this call with the default supply countries fails
    supply_scenario.validate_autocorrelation_per_supplier(tree2, df_hist=supply_scenario.df_obs_fe, path=path, supply_specs=supply_specs)

    supply_scenario.validate_autocorrelation_per_supplier(tree2, df_hist=supply_scenario.price_obs_fe, path=path2, supply_specs=price_specs, countries=[('SMP', 'SL_MP_RED', 2), ('WMP', 'SL_MP_RED', 2),  ('Butter_IP', 'SL_BUT_RED', 2),('CHE_Foil', 'SL_CHE_RED', 2), ('Whey_CHE_IFT/DM', 'SL_SI_RED', 2)])