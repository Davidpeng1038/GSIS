"""Read data/houseing_price_cleaned_eng_1208.csv and return a tidy frame with canonical column names.

Problems handled (Supplement Section S9):
  * the 68,468 rows of Fu Jen University, Daan Forest Park, Wenxin Forest Park and Central Park contain an extra
    column (total transferred building area) after Floor, shifting later columns by one and omitting Station
    Distance -> realigned by content (detected by a numeric value in the Station Name position);
  * leading/trailing spaces in station names (e.g. ' Kaohsiung Station');
  * multi-floor transactions such as '6,7' -> first floor listed;
  * hub coordinates in the file (Latitude1/Longitude1) are partly wrong -> distances are recomputed later from
    data/hubs.csv (Table S2a); transaction coordinates are Latitude2/Longitude2.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

NORMAL = ['City', 'District', 'Total Land Area', 'Floor', 'Bedrooms', 'Living Rooms', 'Total Price', 'Unit Price',
          'Parking Lot', 'Main Building Area', 'Transaction Date', 'Building Age', 'Station Name', 'Latitude1',
          'Longitude1', 'Latitude2', 'Longitude2', 'Station Distance']
SHIFTED = ['City', 'District', 'Total Land Area', 'Floor', 'Total Building Area', 'Bedrooms', 'Living Rooms',
           'Total Price', 'Unit Price', 'Parking Lot', 'Main Building Area', 'Transaction Date', 'Building Age',
           'Station Name', 'Latitude1', 'Longitude1', 'Latitude2', 'Longitude2']


def read_raw(path=None, verbose=True):
    path = Path(path or C.TRANSACTIONS)
    with open(path, encoding='utf-8-sig', newline='') as f:
        rd = csv.reader(f)
        header = next(rd)
        assert header == NORMAL, f'unexpected header: {header}'
        normal, shifted = [], []
        for row in rd:
            if len(row) != 18:
                continue
            (shifted if row[12].strip().isdigit() else normal).append(row)
    a = pd.DataFrame(normal, columns=NORMAL)
    b = pd.DataFrame(shifted, columns=SHIFTED)
    if verbose:
        print(f'[prep] {len(a) + len(b):,} rows read; {len(b):,} column-shifted rows realigned '
              f'({", ".join(sorted(b["Station Name"].str.strip().unique()))})')
    df = pd.concat([a, b], ignore_index=True)
    out = pd.DataFrame({
        'station': df['Station Name'].str.strip(),
        'city': df['City'].str.strip(),
        'district': df['District'].str.strip(),
        'date': pd.to_datetime(df['Transaction Date'], format='%Y/%m/%d', errors='coerce'),
        'unit_price': pd.to_numeric(df['Unit Price'], errors='coerce'),
        'total_price': pd.to_numeric(df['Total Price'], errors='coerce'),
        'lat': pd.to_numeric(df['Latitude2'], errors='coerce'),
        'lon': pd.to_numeric(df['Longitude2'], errors='coerce'),
        'land_area': pd.to_numeric(df['Total Land Area'], errors='coerce'),
        'main_area': pd.to_numeric(df['Main Building Area'], errors='coerce'),
        'floor': pd.to_numeric(df['Floor'].str.split(',').str[0], errors='coerce'),
        'bedrooms': pd.to_numeric(df['Bedrooms'], errors='coerce'),
        'living_rooms': pd.to_numeric(df['Living Rooms'], errors='coerce'),
        'age': pd.to_numeric(df['Building Age'], errors='coerce'),
        'parking': pd.to_numeric(df['Parking Lot'], errors='coerce'),
    })
    return out


def ridership_2025():
    """2025 average daily entries + exits per station area: TRA (monthly totals / days) + metro (daily means).
    Relabels the two mislabelled metro series (Section S9): the 'Wenxin Forest Park' series from 2017 is Central
    Park (Kaohsiung); the second, small 'Daan Forest Park' series from 2021-08 is Wenxin Forest Park."""
    hubs = pd.read_csv(C.HUBS)
    name2area = dict(zip(hubs['raw_station_name'], hubs['area']))
    tra = pd.read_csv(C.TRA_RIDERSHIP)
    tra.columns = ['ym', 'station', 'vol']
    tra['station'] = tra['station'].str.strip()
    tra['vol'] = pd.to_numeric(tra['vol'].astype(str).str.replace(r'[,\s]', '', regex=True), errors='coerce')
    t25 = tra[tra['ym'] // 100 == 2025].groupby('station')['vol'].sum() / 365
    mrt = pd.read_csv(C.MRT_RIDERSHIP, dtype=str)
    mrt.columns = ['ym', 'station', 'vol']
    mrt['station'] = mrt['station'].str.strip()
    mrt['ym'] = mrt['ym'].astype(int)
    mrt['vol'] = pd.to_numeric(mrt['vol'].str.replace(r'[,\s]', '', regex=True), errors='coerce')
    mrt.loc[mrt['station'] == 'Wenxin Forest Park Station', 'station'] = 'Central Park Station'
    d = mrt[mrt['station'] == 'Daan Forest Park Station']
    cnt = d.groupby('ym')['vol'].transform('count')
    mn = d.groupby('ym')['vol'].transform('min')
    mrt.loc[d.index[(cnt > 1) & (d['vol'] == mn)], 'station'] = 'Wenxin Forest Park Station'
    mrt = mrt[mrt['station'] != 'Yingge Station']            # outside the study period, implausible values
    m25 = mrt[mrt['ym'] // 100 == 2025].groupby('station')['vol'].mean()
    out = pd.DataFrame({'tra_daily_2025': t25, 'metro_daily_2025': m25}).fillna(0)
    out['total_daily_2025'] = out.sum(axis=1)
    out.index = out.index.map(name2area)
    out = out[out.index.notna()]
    return out.reindex(hubs['area']).fillna(0)
