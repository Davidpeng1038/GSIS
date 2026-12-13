"""Section 4.6, Table 4: simplified residual value of TOD bonus floor area by station district
(Taipei TOD 2.0 contribution rules applied uniformly), plus the 27-setting sensitivity grid (Table S19b).

Input : output/tables/station_effects_M1.csv (from table1_hedonic.py)
Output: output/tables/table4_residual_value.csv/.tex, table4_sensitivity.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src.common import save_table

TAIPEI_CITY = 'Taipei City'


def simulate(levels, city, p_ref=C.P_REF, cost_factor=1.0, s=C.S_SHARE, round_level=True):
    L = levels.round(2) if round_level else levels
    P = L * p_ref / C.PING_M2                                            # NT$/m2
    Cg = np.where(city == TAIPEI_CITY, C.COST_TAIPEI, C.COST_OTHER) * cost_factor / C.PING_M2
    R = P * (1 - s) - Cg                                                 # residual value per m2 of bonus floor area
    net_d4 = (1 - C.D4_SHARE) * P * (1 - s) - Cg                         # D4: build all, sell (1 - donated share)
    cap_d4 = np.where((net_d4 > 0) & (R > 0), 1 - net_d4 / R, np.nan)
    burden = np.where(R > 0, C.SET_ASIDE * C.DISCOUNT * P / R, np.nan)    # 0.03 P / R
    return pd.DataFrame({'P': P, 'R': R, 'net_d4': net_d4, 'cap_d4': cap_d4, 'burden': burden}, index=levels.index)


def main():
    eff = pd.read_csv(C.OUT_TAB / 'station_effects_M1.csv', index_col=0)
    hubs = pd.read_csv(C.HUBS).set_index('area')
    city = hubs['city'].reindex(eff.index).values
    r = simulate(eff['relative_level'], city)
    fmt_cap = lambda x, net, R: 'n.a.' if R <= 0 else ('loss' if net <= 0 else f'{x * 100:.0f}')
    fmt_bur = lambda b, R: 'n.a.' if R <= 0 else ('> 100' if b > 1 else f'{b * 100:.1f}')
    t = pd.DataFrame({
        'Rail type': hubs['rail_type'].reindex(eff.index),
        'Relative level': eff['relative_level'].round(2),
        'New-build price (NT$10k/ping)': (eff['relative_level'].round(2) * C.P_REF / 1e4).round(0).astype(int),
        'Residual R (NT$1,000/m²)': (r['R'] / 1e3).round(1),
        'D4 developer net (NT$1,000/m²)': (r['net_d4'] / 1e3).round(1),
        'D4 capture (% of R)': [fmt_cap(c, n, R) for c, n, R in zip(r['cap_d4'], r['net_d4'], r['R'])],
        'Set-aside burden (% of R)': [fmt_bur(b, R) for b, R in zip(r['burden'], r['R'])],
    }).sort_values('Relative level', ascending=False)
    t.index.name = 'Station district'
    save_table(t, 'table4_residual_value')
    med = r['R'].median()
    top = r['R'].idxmax()
    print(f'  {top}: R = {r.loc[top, "R"]:,.0f} NT$/m2 = {r.loc[top, "R"] / med:.1f} x median ({med:,.0f}); '
          f'D4 loss in {(r["net_d4"] <= 0).sum()} areas; R <= 0 in {(r["R"] <= 0).sum()}')
    rows = []
    for p in C.SENS_P_REF:
        for cf in C.SENS_COST:
            for s in C.SENS_S:
                x = simulate(eff['relative_level'], city, p, cf, s)
                feas = x['cap_d4'].dropna()
                bur = x['burden'].dropna()
                rows.append({'P_ref (NT$/ping)': p, 'Cost factor': cf, 's': s,
                             'Districts with R ≤ 0': int((x['R'] <= 0).sum()),
                             'Districts where D4 is a loss': int((x['net_d4'] <= 0).sum()),
                             'D4 capture where feasible, min / max (%)': f'{feas.min() * 100:.0f} / {feas.max() * 100:.0f}' if len(feas) else '—',
                             'Set-aside burden, min / max (%)': f'{bur.min() * 100:.1f} / ' + ('> 100' if bur.max() > 1 else f'{bur.max() * 100:.1f}'),
                             'Ranking unchanged': bool((x['R'].rank() == r['R'].rank()).all())})
    save_table(pd.DataFrame(rows), 'table4_sensitivity', index=False)


if __name__ == '__main__':
    main()
