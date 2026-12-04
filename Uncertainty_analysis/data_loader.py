"""
Loads the historical data for the uncertainty models: milk supply forecasts per supply
country, price forecasts per product group and the demand history.

For supply and prices the relative forecast error (actual / forecast - 1) is computed for
every target month and forecast horizon. The errors are also stored per forecast origin
(one row per origin, one column per step ahead); these tables are the data of the AR
models in scenario_tree.py.
"""

import pandas as pd
import matplotlib.pyplot as plt
import sys
import os
import warnings
import numpy as np
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from dairy_valorisation import config as cfg

class Data_loader_unc:
    """
    Reads and preprocesses the historical supply, price and demand data.

    supply_path, demand_path, price_path : input files (see config.py); price_path may be None
    filter_IQR      : not used
    filter_specific : remove months with known data problems from the supply data
        (see process_supply_sheet)

    Results, as dicts by country code ('NET', 'BEL', 'GER' and 'Cummulative', the sum of the three):
    supply_data        : cleaned supply sheet per country (realised supply in tonnes and the
        forecasts)
    df_errors          : relative forecast errors, rows = target month, columns = forecast horizon
    df_supply_horizons : the same errors per forecast origin: rows = origin (indexed by its
        first target month), columns = steps ahead
    error_matrices     : df_errors as numpy arrays
    df_error_column_headers : column names of df_errors
    df_price_horizons  : {product group: relative price errors per forecast origin}
    price_actuals      : {product group: realised price per month}
    df_demand_horizons : demand forecast and sales per parent material and month
    """
    def __init__(self, supply_path: str, demand_path: str, price_path: str, filter_IQR: bool = False, filter_specific: bool = False):
        self.df_price_horizons = None

        self.filter_IQR = filter_IQR
        self.filter_specific = filter_specific
        
        # we gebruiken dicts om alle landen (NL, BE, GE) op te slaan
        self.supply_data = {}
        self.df_supply_horizons = {}
        self.error_matrices = {}
        self.df_error_column_headers = {}
        self.df_errors = {}

        # relative price forecast errors per product group, per forecast origin
        self.df_price_horizons = {}
        # actual (realised) price per product group, used to scale the price errors to relative shocks
        self.price_actuals = {}

        self._load_all_supply(supply_path)
        self.df_demand_horizons = self.load_demand(demand_path)
        if price_path is not None:
            self.load_price(price_path=price_path)

    def load_demand(self, demand_path: Path):
        """
        Read the demand history, add up the forecast and the realised sales per parent material
        and month and compute the forecast error (forecast - sales).
        """
        df = pd.read_csv(demand_path)

        print(f"Number of unique parent_material: {df['parent_material_code'].nunique()} ")
        print(f"Number of unique material: {df['material_code'].nunique()} ")
        print(f"Number of periods {df['month_yyyymm'].nunique()}")

        core_prod_agg = (df.groupby(['parent_material_code', 'month_yyyymm'], as_index=False).agg({'prop_fcst_ton': 'sum', 'so_qty_ton': 'sum'}))
        core_prod_agg['forecasted error'] = core_prod_agg['prop_fcst_ton'] - core_prod_agg['so_qty_ton']
        
        return core_prod_agg

    def load_price(self, price_path: Path):
        """
        Read the price forecasts per product group and compute the relative forecast errors
        (actual / forecast - 1) per forecast origin (df_price_horizons) and the realised prices
        (price_actuals). The supply data must be loaded first: the number of origins shared with
        the supply data is printed.
        """
        df = pd.read_excel(price_path)

        product_df = df.groupby(df['Product'])
        product_group_fe = {}
        for product, group in product_df:
            group_t = group.T
            group_t.columns = group_t.iloc[1]
            group_t = group_t.iloc[4:]#.reset_index(drop=True)
            group_t.index = pd.to_datetime(group_t.index)

            actuals = group_t['Actual']
            self.price_actuals[product] = pd.Series(actuals.to_numpy(dtype=float), index=group_t.index.to_period('M'))
            fe_values = group_t.iloc[:, 1:]
            # relative forecast error (actual / forecast - 1): the group errors are applied to products with very different
            # absolute price levels, so use a ratio instead of the absolute EUR/ton error (actual - forecast)
            fe_values = fe_values.astype(float).rdiv(actuals.astype(float), axis=0) - 1.0

            fe_matrix = fe_values.to_numpy()
            rows, cols = fe_matrix.shape

            forecast_horizons_fe = {}
            horizon_rows_fe = []
            horizon_dates = []

            # Sla de originele index op zodat we er in de loop bij kunnen
            original_dates = fe_values.index 

            # every diagonal of the error matrix (target month x forecast column) is one forecast
            # origin; store it as one row, indexed by its first target month
            for k in range(0, -rows, -1):
                diag = np.diagonal(fe_matrix, offset=k)
                if len(diag) > 0:
                    k_abs = abs(k)
                    forecast_horizons_fe[k_abs] = diag
                    start_date = original_dates[k_abs]
                    horizon_dates.append(start_date)
                    
                    padded_diag = np.pad(diag, (0, cols - len(diag)), constant_values=np.nan)
                    horizon_rows_fe.append(padded_diag)

            df_horizons = pd.DataFrame(horizon_rows_fe)
            df_horizons.columns = df_horizons.columns.astype(str)
            df_horizons.index = horizon_dates
            indices = df_horizons.index.to_period('M')
            df_horizons.index = indices

            self.df_price_horizons[product] = df_horizons.dropna()

            common_periods = self.df_supply_horizons['NET'].index.intersection(df_horizons.index)
            supply_aligned = self.df_supply_horizons['NET'].loc[common_periods]
            price_aligned = df_horizons.loc[common_periods]
            print(f'number of shared observations: {len(common_periods)}')

            own_corr = price_aligned.corr()


    def _load_all_supply(self, supply_path: Path):
        """Laadt alle supply sheets in en verwerkt deze iteratief."""
        sheets = {
            'NET': 'supply_NET',
            'BEL': 'supply_BEL',
            'GER': 'supply_GER'
        }
        
        for country_code, sheet_name in sheets.items():
            try:
                df_raw = pd.read_excel(supply_path, sheet_name=sheet_name, usecols="A:T", nrows=160)

                # Verwerk de ruwe data via een helper functie
                df_processed, df_horizons, error_matrix, df_error, headers = self.process_supply_sheet(df_raw, country_code)
                
                # Sla op in de class attributen
                self.supply_data[country_code] = df_processed.dropna()
                self.df_supply_horizons[country_code] = df_horizons.dropna()
                self.error_matrices[country_code] = error_matrix
                self.df_errors[country_code] = df_error.dropna()
                self.df_error_column_headers[country_code] = headers
                
                print(f"[{country_code}] Supply data succesvol ingeladen en verwerkt.")
                
            except ValueError as e:
                print(f"Let op: Kon sheet '{sheet_name}' niet vinden of verwerken in pad: {supply_path}. Fout: {e}")

        self.synchronize_and_filter(self.df_errors, self.df_supply_horizons)

        countries = list(sheets.keys())
        # 2. Initialiseer de 'all' datasets met een kopie van het eerste land (NL)
        self.supply_data['Cummulative'] = self.supply_data[countries[0]].copy()
        self.df_supply_horizons['Cummulative'] = self.df_supply_horizons[countries[0]].copy()
        self.df_errors['Cummulative'] = self.df_errors[countries[0]].copy()

        self.error_matrices['Cummulative'] = self.error_matrices[countries[0]].copy()

        for country in countries[1:]:
            self.supply_data['Cummulative'] = self.supply_data['Cummulative'].add(self.supply_data[country], fill_value=0)
            self.df_supply_horizons['Cummulative'] = self.df_supply_horizons['Cummulative'].add(self.df_supply_horizons[country], fill_value=0)
            
            self.df_errors['Cummulative'] = self.df_errors['Cummulative'].add(self.df_errors[country], fill_value=0)
            self.error_matrices['Cummulative'] = self.error_matrices['Cummulative'] + self.error_matrices[country]

        self.df_error_column_headers['Cummulative'] = self.df_error_column_headers['NET']      

    def process_supply_sheet(self, df: pd.DataFrame, country_code: str):
        """
        Clean one supply sheet and compute its relative forecast errors.

        Months before the end of the milk quota (June 2015) are dropped, and with filter_specific
        also months with known data problems (see the comments). The realised supply is converted
        from kg to tonnes.

        Returns (cleaned sheet, errors per forecast origin, error matrix, errors per target month,
        column names of the errors).
        """
        df["maand"] = pd.to_datetime(df["maand"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip(), format="%m%Y", errors="coerce").dt.to_period("M")
        
        # pre afschaffing melk quotum niet meenemen -> lagere variantie
        melk_quote_datum = pd.Period('2015-6', freq = "M")
        df = df[df['maand'] >= melk_quote_datum]

        if self.filter_specific:

            maanden_te_verwijderen = [
                "2018-01", # onverklaarbare voorspelling
                '2018-12', # onverklaarbare voorspelling
                "2023-04"  #-> onverklaarbare voorspelling
            ]
            
            for maand in maanden_te_verwijderen:
                df = df[df['maand'] != pd.Period(maand, freq="M")]

            #verkoop organisatie
            start_drop_be_afdeling = pd.Period("2016-02", freq="M")
            end_drop_be_afdeling = pd.Period("2017-04", freq="M")
            df = df[~((df["maand"] >= start_drop_be_afdeling) & (df["maand"] <= end_drop_be_afdeling))]
            
            # Algemene BE correctie (behoudt alles vanaf 2014-09)
            start_drop_BE_algemeen = pd.Period("2014-09", freq='M')
            df = df[df['maand'] >= start_drop_BE_algemeen]

            # Onderhandelingen over overname -> onduidelijkheid van melk supply 
            drop_start_ge = pd.Period('2022-10', freq='M')
            drop_end_ge = pd.Period('2023-12', freq='M') 
            df = df[~((df['maand'] >= drop_start_ge) & (df['maand'] <= drop_end_ge))]

            # Grotere melkgift moet wel worden toegevoegd
            df = df[df['maand'] < pd.Period("2026-1", freq='M')] # is de periode waar er meer melk geproduceerd is dan verwacht

            df = df.dropna(subset=['Actuals'])
            if '-18' in df.columns:
                df = df.dropna(subset=['-18'])
            else:
                warnings.warn(f"[{country_code}] Kolom '-18' ontbreekt. Rijen worden niet hierop gefilterd.")

        df.set_index('maand', inplace=True)

        # correction to go from kg to tonnes 
        df['Actuals'] = df['Actuals'] / 1000

        forecast_cols = [col for col in df.columns if col != 'Actuals']
        # relative forecast error = actual / forecast - 1, so that later: supply = forecast * (1 + error)
        df_error = df[forecast_cols].rdiv(df['Actuals'], axis=0) - 1
        df_error_column_headers = list(df_error.columns)

        df_error_filtered = df_error.copy()

        error_matrix = df_error_filtered.to_numpy()
        rows, cols = error_matrix.shape
        forecast_horizons = {}
        horizon_rows = []
        horizon_dates = []

        dates = df_error_filtered.index

        # every diagonal of the error matrix (target month x forecast column) is one forecast
        # origin; store it as one row, indexed by its first target month
        for k in range(0, -rows, -1):
            diag = np.diagonal(error_matrix, offset=k)
            if len(diag) > 0:
                k_abs = abs(k)
                forecast_horizons[k_abs] = diag
                
                start_date = dates[k_abs]
                horizon_dates.append(start_date)
                
                padded_diag = np.pad(diag, (0, cols - len(diag)), constant_values=np.nan)
                horizon_rows.append(padded_diag)

        df_horizons = pd.DataFrame(horizon_rows)
        df_horizons.columns = df_horizons.columns.astype(str)
        df_horizons.index = horizon_dates
        df_horizons.index.name = 'Start_month'

        return df, df_horizons, error_matrix, df_error_filtered, df_error_column_headers

    def synchronize_and_filter(self, raw_errors:dict, raw_horizons:dict):
        """
        Determine the forecast origins that all countries share. The result is not used: the data
        is not filtered.
        """
        common_index = None
        for df in raw_horizons.values():
            if common_index is None:
                common_index = df.index
            else:
                common_index = common_index.intersection(df.index)

        validate_dates = pd.Series(True, index = common_index)

    def plot_autocorrelation(self, residuals: pd.Series, column_name: str, lags=40, output_dir: Path = None):
        """
        Plot the ACF and PACF of a series of residuals; the figure is saved in output_dir if given.
        Not called in this repository.
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))

        plot_acf(residuals, ax=axes[0], lags=lags, alpha=0.05)
        axes[0].set_title(f"ACF of residuals: {column_name}")
        axes[0].set_xlabel("Lags (Periodes)")
        axes[0].set_ylabel("Correlatie")

        plot_pacf(residuals, ax=axes[1], lags=lags, alpha=0.05)
        axes[1].set_title(f"PACF of residuals: {column_name}")
        axes[1].set_xlabel("Lags (Periodes)")
        axes[1].set_ylabel("Correlatie")

        plt.tight_layout()

        if output_dir is not None:
            print(f'plotting {column_name}')
            output_dir.mkdir(parents=True, exist_ok=True)
            file_path = output_dir / f"autocorr_{column_name}.png"
            plt.savefig(file_path, dpi=300, bbox_inches='tight')

        plt.show()
        plt.close(fig)

if __name__ == "__main__":
    supply_path = cfg.SUPPLY_HISTORY
    demand_path = cfg.DEMAND_HISTORY
    price_path = cfg.PRICE_HISTORY

    # load and preprocess the historical data; the results are attributes of the loader
    loader = Data_loader_unc(supply_path=supply_path, demand_path=demand_path, price_path=price_path)
    output_correlation_plots = Path("Autocorrelation_plots")

    # Kies hier expliciet voor welk land je de plot wilt genereren (bijv. 'NL')
    target_country = 'NET'
