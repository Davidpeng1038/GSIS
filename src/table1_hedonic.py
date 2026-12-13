"""Section 4.1, Table 1: station areas versus counties, districts and rail types (real log unit price).

Outputs
  output/tables/table1_hedonic.csv/.tex      Table 1 (main sample and exclusive 500 m)
  output/tables/table1_wald_tests.csv        cluster-robust nested F tests (table note)
  output/tables/table1_rail_placebo.csv      rail-type M2 versus random partitions (table note)
  output/tables/station_effects_M1.csv       M1 station-area effects (Table S5a; input to Table 4)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src.common import (get_data, exclusive_sample, split_date, design, drop_collinear, hedonic_fit, oos_mape,
                        cluster_wald, SlopePlacebo, InterceptPlacebo, load_hubs, save_table)
from src.prep import ridership_2025

MODELS = [  # label, spatial unit, kwargs
    ('M0 Pooled', 'None', dict()),
    ('Rail-type intercepts', 'Rail type', dict(fe='rail_type')),
    ("M1′ County", 'County', dict(fe='city')),
    ('M1″ District', 'District', dict(fe='district_xy')),
    ('M1 Station area', 'Station area', dict(fe='area')),
    ('M2 Type slopes', 'M1 + slopes by rail type', dict(fe='area', slopes_by='rail_type')),
    ('M3 Station slopes', 'M1 + slopes by station', dict(fe='area', slopes_by='area')),
    ('Village (reference)', 'Village', dict(absorb='village_xy')),
]


def evaluate(df, split, tag):
    out = {}
    for label, unit, kw in MODELS:
        if kw.get('absorb') and df['village_xy'].isna().all():
            continue
        fit = hedonic_fit(df, **kw)
        mape = oos_mape(df, split, **kw)
        groups = df[kw['fe']].nunique() if kw.get('fe') and not kw.get('slopes_by') else (
            df[kw['absorb']].nunique() if kw.get('absorb') else None)
        out[label] = dict(unit=f'{unit} ({groups})' if groups else unit,
                          adj_r2=fit['adj_r2'], bic=fit['bic'], mape=mape, k=fit['k'])
        print(f'  [{tag}] {label:22s} adjR2={fit["adj_r2"]:.3f}  OOS MAPE={mape:.1f}')
    res = pd.DataFrame(out).T
    res['dBIC'] = res['bic'] - res.loc['M1 Station area', 'bic']
    return res


def wald_tests(df, tag):
    """station areas given county / given district; districts given station areas; M1 vs M0."""
    y = df['log_real'].values
    cl = df['coord_id'].values
    rows = []
    for name, add, base in [('Station areas given county', 'area', 'city'),
                            ('Station areas given district', 'area', 'district_xy'),
                            ('Districts given station areas', 'district_xy', 'area'),
                            ('Counties (M1′ vs M0)', 'city', None),
                            ('Station areas (M1 vs M0)', 'area', None)]:
        X0 = design(df, fe=base) if base else design(df)
        D = pd.get_dummies(df[add], prefix='add', dtype=float)
        if base is None:
            D = D.iloc[:, 1:]
        X = pd.concat([X0, D], axis=1).values
        test = list(range(X0.shape[1], X.shape[1]))
        F, q = cluster_wald(X, y, test, cl)
        rows.append(dict(sample=tag, test=name, F=round(F, 1), df=q))
        print(f'  [{tag}] {name:32s} F({q}) = {F:,.1f}')
    return rows


def rail_placebo(df, tag):
    sp = SlopePlacebo(df)
    rail = df.groupby('area')['rail_type'].first().to_dict()
    b_rail = sp.bic(rail)
    sizes = sorted(pd.Series(rail).value_counts().tolist(), reverse=True)
    rnd = sp.random_bics(sizes, C.N_PARTITIONS, seed=0)
    pct_higher = (rnd > b_rail).mean() * 100
    print(f'  [{tag}] rail-type M2 BIC lower than {pct_higher:.1f}% of {C.N_PARTITIONS} random {sizes} partitions')
    return dict(sample=tag, sizes='/'.join(map(str, sizes)), pct_random_with_higher_bic=round(pct_higher, 1),
                pct_random_with_lower_bic=round(100 - pct_higher, 1))


def partitions():
    """rail type, ridership tiers (2025 entries + exits; A18 low or medium), geographic k-means, county"""
    from sklearn.cluster import KMeans
    hubs = load_hubs().set_index('area')
    rid = ridership_2025()['total_daily_2025'].sort_values(ascending=False)
    order = list(rid.index)
    def tiers(a18):
        o = [a for a in order if a != 'Taoyuan']
        hi, mid, lo = o[:8], o[8:15], o[15:]
        (lo if a18 == 'low' else mid).append('Taoyuan')
        return {**{a: 0 for a in hi}, **{a: 1 for a in mid}, **{a: 2 for a in lo}}
    xy = np.column_stack([hubs['lon'] * np.cos(np.radians(23.7)), hubs['lat']])
    km = KMeans(3, n_init=10, random_state=0).fit_predict(xy)
    return {
        'Rail type': hubs['rail_type'].to_dict(),
        'Ridership tiers (A18 low)': tiers('low'),
        'Ridership tiers (A18 mid)': tiers('mid'),
        'Geographic k-means (hub coordinates)': dict(zip(hubs.index, km)),
        'County (13 groups)': hubs['city'].to_dict(),
    }, rid


def partition_placebo(df):
    ip = InterceptPlacebo(df)
    rows = []
    parts, rid = partitions()
    for name, g in parts.items():
        sizes = sorted(pd.Series(g).value_counts().tolist(), reverse=True)
        obs = ip.adj_r2(g)
        rnd = ip.random(sizes, C.N_PARTITIONS, seed=1)
        rows.append({'Partition': name, 'Groups': '/'.join(map(str, sizes)) if len(sizes) <= 3 else str(len(sizes)),
                     'Intercepts: adj. R²': round(obs, 3), '% random below': round(float((rnd < obs).mean() * 100), 1)})
        print(f'  [placebo] {name:38s} adjR2={obs:.3f}  beats {rows[-1]["% random below"]:.1f}% of random {sizes}')
    save_table(rid.round(0).to_frame(), 'table1_ridership_2025')
    groups = pd.DataFrame(parts)
    groups.index.name = 'area'
    save_table(groups, 'table1_partition_membership')
    return pd.DataFrame(rows)


def station_effects(df):
    fit = hedonic_fit(df, fe='area')
    b = fit['b']
    fe = b[[c for c in b.index if c.startswith('fe_')]]
    fe.index = [c[3:] for c in fe.index]
    dev = fe - fe.mean()
    out = pd.DataFrame({'estimate_log': dev, 'relative_level': np.exp(dev),
                        'n': df['area'].value_counts().reindex(dev.index)})
    out.index.name = 'area'
    return out.sort_values('estimate_log', ascending=False)


def main():
    df = get_data()
    split = split_date(df)
    print(f'[Table 1] N = {len(df):,}; split date = {split.date()}')
    ex = exclusive_sample(df, 0.5)
    big = ex['area'].value_counts()
    ex = ex[ex['area'].isin(big[big >= C.MIN_AREA_EVAL].index)].copy()
    main_res = evaluate(df, split, 'main')
    ex_res = evaluate(ex, split, '500 m')
    t = pd.DataFrame({
        'Spatial unit': main_res['unit'],
        f'Main: Adj. R² (N = {len(df):,})': main_res['adj_r2'].astype(float).round(3),
        'Main: ΔBIC vs M1': main_res['dBIC'].astype(float).round(0).astype(int),
        'Main: OOS MAPE (%)': main_res['mape'].astype(float).round(1),
        f'500 m: Adj. R² (N = {len(ex):,}; {ex["area"].nunique()} areas)': ex_res['adj_r2'].astype(float).round(3),
        '500 m: ΔBIC vs M1': ex_res['dBIC'].astype(float).round(0),
        '500 m: OOS MAPE (%)': ex_res['mape'].astype(float).round(1),
    })
    t.index.name = 'Model'
    save_table(t, 'table1_hedonic')
    tests = wald_tests(df, 'main') + wald_tests(ex, '500 m')
    save_table(pd.DataFrame(tests), 'table1_wald_tests', index=False)
    plc = [rail_placebo(df, 'main'), rail_placebo(ex, '500 m')]
    save_table(pd.DataFrame(plc), 'table1_rail_placebo', index=False)
    save_table(partition_placebo(df), 'table1_partition_placebo', index=False)
    save_table(station_effects(df).round(4), 'station_effects_M1')


if __name__ == '__main__':
    main()
