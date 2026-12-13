"""Paths, column mapping and analysis settings.

All input files live in data/ (see README).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT_FIG = ROOT / 'output' / 'figures'
OUT_TAB = ROOT / 'output' / 'tables'

# ---------------------------------------------------------------- input files (data/*.csv)
TRANSACTIONS = Path(os.environ.get('TOD_TRANSACTIONS', DATA / 'houseing_price_cleaned_eng_1208.csv'))  # actual price registration
HUBS = DATA / 'hubs.csv'                          # Table S2a: corrected hub coordinates, rail type, region
TRA_RIDERSHIP = DATA / 'TR_eng_1028.csv'          # TRA monthly entries + exits by station
MRT_RIDERSHIP = DATA / 'MRT_eng_1208.csv'         # metro average daily entries + exits by month
SHOPS = DATA / 'TR_shops_density_1208.csv'        # commercial density (not used by Figure 1 / Tables 1-5)
TOWNSHIPS = DATA / 'townships.geojson'            # MOI 1:10,000 townships (taiwan-atlas, Kao 2021) -> district
VILLAGES = DATA / 'villages.geojson'              # MOI 1:10,000 villages (taiwan-atlas) -> village FE
COUNTIES = DATA / 'counties.geojson'              # county polygons, Figure 1 base map

# ---------------------------------------------------------------- sample (Section 3.1)
DATE_MIN = '2012-08-01'
DATE_MAX = '2026-05-31'
MIN_UNIT_PRICE = 10_000      # NT$/m2
MAX_DIST_KM = 10.0
MIN_AREA_EVAL = 100          # exclusive areas evaluated only if >= 100 transactions
# Fuzhou affordable housing (Banqiao, policy-priced; excluded from price indices only)
FUZHOU = dict(area='Banqiao', start='2012-08-20', end='2013-03-27', max_age=0.5)

# ---------------------------------------------------------------- models
SPLIT_QUANTILE = 0.80        # common split date = 80th percentile of transaction dates
SEEDS = (0, 1)
QUICK = os.environ.get('TOD_QUICK') == '1'   # fast check (fewer trees and partitions)
LGB_PARAMS = dict(n_estimators=40 if QUICK else 300, learning_rate=0.1, num_leaves=31,
                  min_child_samples=20, verbose=-1, n_jobs=-1)
N_PARTITIONS = 50 if QUICK else 1000          # random partitions for the placebo benchmark
MIN_QUARTER_N = 30                            # price index: merge region-quarters with < 30 transactions

# ---------------------------------------------------------------- residual value simulation (Section 4.6)
PING_M2 = 3.306
P_REF = 600_000              # NT$/ping, new-build price at the 23-area mean level
COST_TAIPEI = 260_000        # NT$/ping, Taipei City
COST_OTHER = 220_000         # NT$/ping, elsewhere
S_SHARE = 0.30               # soft costs, finance, taxes and profit (share of revenue)
D4_SHARE = 0.50              # donated share of bonus floor area
D5_SHARE = 0.50              # in-lieu fee share of appraised bonus value
SET_ASIDE = 0.10             # affordable set-aside share
DISCOUNT = 0.30              # price discount of set-aside units
SENS_P_REF = (480_000, 600_000, 720_000)
SENS_COST = (0.85, 1.00, 1.15)
SENS_S = (0.25, 0.30, 0.35)

for d in (OUT_FIG, OUT_TAB):
    d.mkdir(parents=True, exist_ok=True)
