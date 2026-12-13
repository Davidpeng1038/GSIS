# Replication code: Governance-Scale Validation of TOD Value Capture (Taiwan)

Produces the figure and tables of the main text in manuscript order:

| Step | Section | Output (`output/figures`, `output/tables`) | Script |
|---|---|---|---|
| 1 | 3.1 Data, station areas and scope of inference | Figure 1 `figure1_study_area.png/.pdf` | `src/fig1_study_area.py` |
| 2 | 4.1 Hedonic submarket tests | Table 1 `table1_hedonic` (+ `table1_wald_tests`, `table1_rail_placebo`, `station_effects_M1`) | `src/table1_hedonic.py` |
| 3 | 4.2 Governance-scale validation (LOSAO) | Table 2 `table2_validation` (+ `table2_losao_by_station` = Table S17) | `src/table2_validation.py` |
| 4 | 4.4 Walking-scale evidence: 500 m exclusive station areas | Table 3 `table3_walking` (+ station-level LOSAO by radius) | `src/table3_walking.py` |
| 5 | 4.6 Residual value simulation | Table 4 `table4_residual_value` (+ `table4_sensitivity` = Table S19b) | `src/table4_residual_value.py` |
| 6 | 6. Policy implications | Table 5 `table5_policy` | `src/table5_policy.py` |

Every table is written as `.csv` (UTF-8 with BOM, opens in Excel) and `.tex` (LaTeX tabular).

## Folder layout

```
data/
  houseing_price_cleaned_eng_1208.csv   actual price registration transactions (303,607 rows, 26 areas)
  TR_eng_1028.csv                       TRA monthly entries + exits (ridership tiers, Table 1 placebo)
  MRT_eng_1208.csv                      metro average daily entries + exits (ridership tiers)
  TR_shops_density_1208.csv             commercial density (robustness only; not used here)
  hubs.csv                              Table S2a: corrected hub coordinates, rail type, region
  townships.geojson, villages.geojson,  MOI 1:10,000 boundaries from taiwan-atlas (Kao 2021, MIT licence):
  counties.geojson                      districts/villages from coordinates; Figure 1 base map
output/figures/   output/tables/   output/cache/ (prepared sample, rebuilt automatically)
src/              prep.py (reading/realignment) + common.py + one script per figure/table
config.py         paths and settings      run_all.py   runs all steps in order
```

## Run

```bash
pip install -r requirements.txt
python run_all.py                 # all six steps in order (about 15 minutes on 2 CPU cores)
python run_all.py table2          # one step: fig1 | table1 | table2 | table3 | table4 | table5
TOD_QUICK=1 python run_all.py     # fast check: 40 trees, 50 random partitions (numbers not for reporting)
```

Order matters for two steps: Table 4 reads `station_effects_M1.csv` written by Table 1, and Table 3 reuses the
station-level LOSAO results of Table 2.

## Data preparation (`src/prep.py`, `src/common.py`)

* The 68,468 rows of Fu Jen University, Daan Forest Park, Wenxin Forest Park and Central Park carry an extra
  column (total transferred building area) after Floor; they are realigned by content (Section S9).
* Station names are trimmed; the three HSR-only areas (Changhua, Chiayi, Yunlin; 3,158 rows) are excluded.
* Multi-floor entries such as `6,7` use the first floor.
* Distances are recomputed as great-circle distances from Latitude2/Longitude2 to the corrected hubs in
  `hubs.csv` (the hub coordinates in the raw file are partly wrong).
* Filters: August 2012 – May 2026, unit price ≥ NT$10,000/m², ≤ 10 km from the hub, positive land and main
  building areas → **296,029 transactions**, with station counts identical to Table S2b.
* Ridership: 2025 TRA totals / 365 + 2025 mean of the metro daily values; the mislabelled metro series are
  relabelled (2017– "Wenxin Forest Park" = Central Park; second "Daan Forest Park" series from 2021-08 = Wenxin
  Forest Park); Yingge metro values (after the study period) are dropped.

## Method notes (match the manuscript)

* Real prices: regional hedonic time-dummy indices (North / Central / South / East), 2026 Q1 = 100, Fuzhou
  affordable-housing transactions excluded, region-quarters with < 30 transactions merged with the nearest quarter.
* Hedonic models: real log unit price; M0 attributes = distance, log main area, age, floor, log land area,
  bedrooms, living rooms, parking + quarter FE. Cluster-robust Wald F clustered by coordinates. Out-of-sample:
  estimated before the split date (80th percentile of dates) without quarter effects, smearing retransformation.
* Transfer tests: LightGBM (300 trees, learning rate 0.1, 31 leaves, min. 20 per leaf), F0′, nominal unit price,
  seeds 0 and 1 averaged, common test set from the split date. Failure: station R² ≤ 0 or MAPE ≥ the MAPE of
  predicting the other areas' mean unit price.
* Residual value: R = P(1 − s) − C, D4 net = 0.5P(1 − s) − C, set-aside burden = 0.03P/R; parameters in `config.py`.
