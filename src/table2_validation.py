"""Section 4.2, Table 2: governance-scale validation - transferability across nested held-out units
(LightGBM, feature set F0', nominal unit price, seeds 0 and 1; common test set = transactions from the split date).

Outputs
  output/tables/table2_validation.csv/.tex        Table 2
  output/tables/table2_losao_by_station.csv       station-level LOSAO results (Table S17; reused by Table 3)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src.common import get_data, split_date, test_mask, lgb_fit_predict, pooled_metrics, losao, save_table


def oof(df, folds, seed):
    p = pd.Series(np.nan, index=df.index)
    for tr, te in folds:
        p.iloc[te] = lgb_fit_predict(df.iloc[tr], df.iloc[te], seed)
    return p


def group_oof(df, key, seed, train_filter=None):
    p = pd.Series(np.nan, index=df.index)
    for g in sorted(df[key].unique()):
        te = df[df[key] == g]
        tr = df[df[key] != g]
        if train_filter is not None:
            tr = tr[train_filter(tr)]
            te = te[~train_filter(te)]
        if len(te):
            p.loc[te.index] = lgb_fit_predict(tr, te, seed)
    return p


def main():
    df = get_data().reset_index(drop=True)
    split = split_date(df)
    test = test_mask(df)
    print(f'[Table 2] common test set: {test.sum():,} transactions from {split.date()}')
    rows = {}

    def record(name, preds):
        m = [pooled_metrics(df.loc[test, 'unit_price'], p[test]) for p in preds]
        rows[name] = dict(R2=np.mean([x[0] for x in m]), MAPE=np.mean([x[1] for x in m]))
        print(f'  {name:62s} R2={rows[name]["R2"]:.2f}  MAPE={rows[name]["MAPE"]:.1f}%')

    cells = (np.floor(df['lat'] / 0.01).astype(int).astype(str) + '_' + np.floor(df['lon'] / 0.01).astype(int).astype(str))
    loc = df['area'] + '_' + df['coord_id']
    record('Random five-fold (transaction)',
           [oof(df, KFold(5, shuffle=True, random_state=s).split(df), s) for s in C.SEEDS])
    record('Location-grouped five-fold (building/address)',
           [oof(df, GroupKFold(5).split(df, groups=loc), s) for s in C.SEEDS])
    record('Spatial-block five-fold (≈1 km grid)',
           [oof(df, GroupKFold(5).split(df, groups=cells), s) for s in C.SEEDS])
    tp = []
    for s in C.SEEDS:
        p = pd.Series(np.nan, index=df.index)
        p[test] = lgb_fit_predict(df[~test], df[test], s)
        tp.append(p)
    pre = ~test
    record('Temporal holdout (period)', tp)
    rp = []
    qstarts = pd.date_range(split.to_period('Q').start_time, df['date'].max(), freq='QS')
    for s in C.SEEDS:
        p = pd.Series(np.nan, index=df.index)
        for i, q0 in enumerate(qstarts):
            q1 = qstarts[i + 1] if i + 1 < len(qstarts) else df['date'].max() + pd.Timedelta(days=1)
            te = test & (df['date'] >= q0) & (df['date'] < q1)
            if te.any():
                p[te] = lgb_fit_predict(df[~te & (pre | (df['date'] < q0))], df[te], s)
        rp.append(p)
    record('Rolling origin (period; quarterly, expanding window)', rp)
    record('Leave-one-city-out (county/city)', [group_oof(df, 'city', s) for s in C.SEEDS])
    # LOSAO: full-period station metrics + pooled test-set metrics from the same models
    st, preds = losao(df)
    rows['Leave-one-station-area-out (station district)'] = dict(
        zip(['R2', 'MAPE'], pooled_metrics(df.loc[test, 'unit_price'], preds[test])))
    print(f'  LOSAO pooled R2={rows["Leave-one-station-area-out (station district)"]["R2"]:.2f}')
    record('Leave-one-station-area-out + future period (station district × period)',
           [group_oof(df, 'area', s, train_filter=lambda d: ~test.loc[d.index]) for s in C.SEEDS])
    t = pd.DataFrame(rows).T.round({'R2': 2, 'MAPE': 1})
    t.index.name = 'Validation design'
    t.columns = ['R²', 'MAPE (%)']
    save_table(t, 'table2_validation')
    hubs = pd.read_csv(C.HUBS).set_index('area')
    st.insert(0, 'rail_type', hubs['rail_type'].reindex(st.index))
    save_table(st.round(3), 'table2_losao_by_station')
    print(f'  failures: {int(st["fail"].sum())}/{len(st)}; mean R2 = {st["r2"].mean():.2f}; median = {st["r2"].median():.2f}')


if __name__ == '__main__':
    main()
