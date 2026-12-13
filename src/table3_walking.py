"""Section 4.4, Table 3: walking-scale evidence - mutually exclusive station areas at 500 m and 800 m versus the
main (overlapping 10 km) sample.

Output: output/tables/table3_walking.csv/.tex  (+ table3_losao_by_station_<sample>.csv)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src.common import (get_data, exclusive_sample, split_date, hedonic_fit, oos_mape, SlopePlacebo, losao, save_table)


def eta2(y, g):
    m = y.mean()
    between = (y.groupby(g).transform('mean') - m) ** 2
    return between.sum() / ((y - m) ** 2).sum() * 100


def column(df_all, eval_areas, split, tag, losao_res=None):
    """df_all: full sample incl. small areas (used for LOSAO training); hedonic tests use evaluated areas only."""
    d = df_all[df_all['area'].isin(eval_areas)].copy()
    modal = d.groupby('area')['district_xy'].agg(lambda s: s.value_counts(normalize=True).iloc[0] * 100)
    sp = SlopePlacebo(d)
    rail = d.groupby('area')['rail_type'].first().to_dict()
    b_rail = sp.bic(rail)
    sizes = sorted(pd.Series(rail).value_counts().tolist(), reverse=True)
    rnd = sp.random_bics(sizes, C.N_PARTITIONS, seed=0)
    if losao_res is None:
        losao_res, _ = losao(df_all, eval_areas=eval_areas, label=f' {tag}')
    f = losao_res[losao_res['fail']]
    col = {
        'Station areas evaluated (transactions)': f'{len(eval_areas)} ({len(d):,})',
        'Transactions in modal district (%)': round(float(modal.mean()), 1),
        'Price variance explained by station area (%)': round(float(eta2(d['unit_price'], d['area'])), 1),
        'Adj. R²: rail-type intercepts': round(hedonic_fit(d, fe='rail_type')['adj_r2'], 3),
        'Adj. R²: county FE': round(hedonic_fit(d, fe='city')['adj_r2'], 3),
        'Adj. R²: district FE': round(hedonic_fit(d, fe='district_xy')['adj_r2'], 3),
        'Adj. R²: station-area FE (M1)': round(hedonic_fit(d, fe='area')['adj_r2'], 3),
        'Rail-type slopes (M2): random partitions with higher BIC (%)': round(float((rnd > b_rail).mean() * 100), 1),
        'OOS MAPE, M2 / M3 (%)': f'{oos_mape(d, split, fe="area", slopes_by="rail_type"):.1f} / '
                                  f'{oos_mape(d, split, fe="area", slopes_by="area"):.1f}',
        'LOSAO failures': f'{int(losao_res["fail"].sum())} / {len(losao_res)}',
        'Failing areas under- / over-predicted': f'{int((f["bias"] < 0).sum())} / {int((f["bias"] > 0).sum())}',
        'Mean LOSAO R²': round(float(losao_res['r2'].mean()), 2),
        'MAE reduction after level correction (%; mean of station areas)': round(float(losao_res['mae_red'].mean()), 1),
    }
    save_table(losao_res.round(3), f'table3_losao_by_station_{tag.replace(" ", "")}')
    print(f'  [{tag}] done: {col["Station areas evaluated (transactions)"]}, failures {col["LOSAO failures"]}')
    return col


def main():
    df = get_data()
    split = split_date(df)
    cols = {}
    for r in (0.5, 0.8):
        ex = exclusive_sample(df, r)
        vc = ex['area'].value_counts()
        ev = sorted(vc[vc >= C.MIN_AREA_EVAL].index)
        print(f'[Table 3] exclusive {int(r * 1000)} m: {len(ex):,} transactions; {len(ev)} areas evaluated')
        cols[f'Exclusive {int(r * 1000)} m'] = column(ex, ev, split, f'{int(r * 1000)}m')
    prev = C.OUT_TAB / 'table2_losao_by_station.csv'
    lr = pd.read_csv(prev, index_col=0) if prev.exists() else None   # reuse Table 2 LOSAO if available
    cols['Main (overlapping 10 km)'] = column(df, sorted(df['area'].unique()), split, 'main', lr)
    t = pd.DataFrame(cols)
    t.index.name = 'Statistic'
    save_table(t, 'table3_walking')


if __name__ == '__main__':
    main()
