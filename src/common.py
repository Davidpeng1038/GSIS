"""Shared data preparation, hedonic OLS and LightGBM utilities."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import qr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

BASE_ATTRS = ['distance_km', 'log_main_area', 'age', 'floor', 'log_land_area', 'bedrooms', 'living_rooms', 'parking']
SLOPE_ATTRS = ['distance_km', 'log_main_area', 'age', 'floor']
F0P_CAT = ['city', 'district', 'station']
F0P_NUM = ['distance_km', 'time', 'land_area', 'main_area', 'floor', 'bedrooms', 'living_rooms', 'age', 'parking']


# =============================================================== data
def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(h))


def load_hubs():
    return pd.read_csv(C.HUBS)


def _spatial_join(df, path, name_cols):
    """attach polygon attributes (district / village) from coordinates; returns Series or None"""
    if not Path(path).exists():
        return None
    import geopandas as gpd
    poly = gpd.read_file(path)
    col = next((c for c in name_cols if c in poly.columns), None)
    if col is None:
        raise ValueError(f'{path}: none of {name_cols} found; columns = {list(poly.columns)}')
    pts = gpd.GeoDataFrame(index=df.index, geometry=gpd.points_from_xy(df['lon'], df['lat']), crs='EPSG:4326')
    j = gpd.sjoin(pts, poly[[col, 'geometry']].to_crs('EPSG:4326'), how='left', predicate='within')
    j = j[~j.index.duplicated()]
    return j[col].astype(str)


def load_transactions(verbose=True):
    """Section 3.1: read, realign, filter and enrich the 23-station-area main sample (overlapping 10 km)."""
    from src.prep import read_raw
    df = read_raw(verbose=verbose)
    hubs = load_hubs()
    m = hubs.set_index('raw_station_name')
    if verbose:
        other = sorted(set(df['station']) - set(m.index))
        print(f'[data] excluded areas without TRA/metro service: {other} ({(~df["station"].isin(m.index)).sum():,} rows)')
    df = df[df['station'].isin(m.index)].copy()
    df['area'] = df['station'].map(m['area'])
    for c in ['rail_type', 'region', 'hsr_adjacent']:
        df[c] = df['station'].map(m[c])
    df['hub_lat'] = df['station'].map(m['lat'])
    df['hub_lon'] = df['station'].map(m['lon'])
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    n0 = len(df)
    df['distance_km'] = haversine_km(df['lat'], df['lon'], df['hub_lat'], df['hub_lon'])
    num = ['unit_price', 'lat', 'lon', 'land_area', 'main_area', 'floor', 'bedrooms', 'living_rooms', 'age', 'parking']
    keep = (df['date'].between(C.DATE_MIN, C.DATE_MAX) & (df['unit_price'] >= C.MIN_UNIT_PRICE)
            & (df['distance_km'] <= C.MAX_DIST_KM) & (df['land_area'] > 0) & (df['main_area'] > 0)
            & df[num].notna().all(axis=1))
    df = df[keep].copy().reset_index(drop=True)
    if verbose:
        print(f'[data] {n0:,} rows in 23 station areas -> {len(df):,} after filters')
    df['time'] = df['date'].dt.year + (df['date'].dt.dayofyear - 1) / 365.25
    df['quarter'] = df['date'].dt.year.astype(str) + 'Q' + df['date'].dt.quarter.astype(str)
    df['log_main_area'] = np.log(df['main_area'])
    df['log_land_area'] = np.log(df['land_area'])
    df['coord_id'] = (df['lat'].round(6).astype(str) + '_' + df['lon'].round(6).astype(str))
    df['fuzhou'] = ((df['area'] == C.FUZHOU['area']) & df['date'].between(C.FUZHOU['start'], C.FUZHOU['end'])
                    & (df['age'] <= C.FUZHOU['max_age']))
    # districts / villages from coordinates (Section 3.1); fall back to the extraction district
    d = _spatial_join(df, C.TOWNSHIPS, ['TOWNCODE', 'TOWNNAME', 'name'])
    df['district_xy'] = d if d is not None else df['city'] + '_' + df['district']
    v = _spatial_join(df, C.VILLAGES, ['VILLCODE', 'VILLNAME', 'name'])
    df['village_xy'] = v if v is not None else np.nan
    df = add_nearest_hub(df, hubs)
    df = add_real_price(df)
    df['log_real'] = np.log(df['real_price'])
    return df


def add_nearest_hub(df, hubs=None):
    hubs = load_hubs() if hubs is None else hubs
    D = np.column_stack([haversine_km(df['lat'].values, df['lon'].values, la, lo)
                         for la, lo in zip(hubs['lat'], hubs['lon'])])
    j = D.argmin(1)
    df['nearest_area'] = hubs['area'].values[j]
    df['nearest_km'] = D[np.arange(len(df)), j]
    df['n_hubs_10km'] = (D <= C.MAX_DIST_KM).sum(1)
    return df


def exclusive_sample(df, radius_km):
    """Section 3.1 / 4.4: assign each transaction to its nearest hub, keep if within radius."""
    hubs = load_hubs().set_index('area')
    e = df[df['nearest_km'] <= radius_km].copy()
    e['area'] = e['nearest_area']
    e['distance_km'] = e['nearest_km']
    for c in ['rail_type', 'region', 'city', 'district']:
        e[c] = e['area'].map(hubs[c])
    e['station'] = e['area'].map(hubs['raw_station_name'])
    return e.reset_index(drop=True)


def split_date(df):
    return df['date'].quantile(C.SPLIT_QUANTILE, interpolation='lower')


# =============================================================== price index (Section 3.2)
def regional_index(df, by='region'):
    """Hedonic time-dummy index per region (2026Q1 = 100), excluding Fuzhou transactions."""
    rows = []
    for reg, g in df[~df['fuzhou']].groupby(by):
        g = g.copy()
        q = g['quarter'].value_counts().sort_index()
        qs = list(q.index)
        mapping = {}
        for k in qs:                     # merge thin quarters into the nearest adequately populated quarter
            if q[k] >= C.MIN_QUARTER_N:
                mapping[k] = k
        ok = sorted(mapping)
        for k in qs:
            if k not in mapping:
                i = qs.index(k)
                cand = sorted(ok, key=lambda o: abs(qs.index(o) - i))
                mapping[k] = cand[0]
        g['q2'] = g['quarter'].map(mapping)
        ref = '2026Q1' if '2026Q1' in ok else ok[-1]
        X = design(g, attrs=BASE_ATTRS, fe='area', quarter='q2', quarter_ref=ref)
        b, *_ = ols(X.values, np.log(g['unit_price'].values))
        coef = pd.Series(b, index=X.columns)
        for k in qs:
            mk = mapping[k]
            val = 0.0 if mk == ref else coef[f'q_{mk}']
            rows.append((reg, k, 100 * np.exp(val)))
    return pd.DataFrame(rows, columns=[by, 'quarter', 'index'])


def add_real_price(df):
    idx = regional_index(df)
    df = df.merge(idx, on=['region', 'quarter'], how='left')
    df['real_price'] = df['unit_price'] * 100 / df['index']
    return df


# =============================================================== OLS machinery
def design(df, attrs=BASE_ATTRS, fe=None, quarter='quarter', quarter_ref=None, slopes_by=None, slope_attrs=SLOPE_ATTRS,
           intercept=True):
    """Build a dense design matrix. fe: column for fixed effects (full set, no intercept);
    slopes_by: column whose groups get deviation slopes on slope_attrs (first group = reference)."""
    parts = []
    if fe is not None:
        parts.append(pd.get_dummies(df[fe], prefix='fe', dtype=float))
    elif intercept:
        parts.append(pd.DataFrame({'const': 1.0}, index=df.index))
    parts.append(df[attrs].astype(float))
    if quarter:
        qd = pd.get_dummies(df[quarter], prefix='q', dtype=float)
        ref = quarter_ref or sorted(df[quarter].unique())[0]
        qd = qd.drop(columns=[f'q_{ref}'], errors='ignore')
        parts.append(qd)
    if slopes_by is not None:
        groups = sorted(df[slopes_by].unique())
        for gname in groups[1:]:
            ind = (df[slopes_by] == gname).astype(float)
            parts.append(pd.DataFrame({f'sl_{gname}_{a}': df[a].astype(float) * ind for a in slope_attrs}, index=df.index))
    return pd.concat(parts, axis=1)


def drop_collinear(X, tol=1e-8):
    """indices of columns to keep; a column is dropped if it lies in the span of the columns BEFORE it
    (order matters: put base-model columns first)."""
    R = qr(X, mode='r')[0]
    norms = np.linalg.norm(X, axis=0)
    d = np.abs(np.diag(R)[:X.shape[1]])
    ok = (norms > 0) & (d > tol * np.maximum(norms, 1e-300))
    return np.where(ok)[0]


def ols(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    return b, e


def fit_stats(X, y, k=None):
    b, e = ols(X, y)
    n = len(y)
    k = X.shape[1] if k is None else k
    ssr = float(e @ e)
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ssr / sst
    adj = 1 - (1 - r2) * (n - 1) / (n - k)
    bic = n * np.log(ssr / n) + k * np.log(n)
    return dict(b=b, e=e, ssr=ssr, r2=r2, adj_r2=adj, bic=bic, k=k, n=n)


def cluster_wald(X, y, cols_test, clusters):
    """Cluster-robust Wald F that the coefficients in cols_test (column indices) are jointly zero."""
    keep = drop_collinear(X)
    test = [j for j in cols_test if j in set(keep)]
    Xk = X[:, keep]
    pos = {j: i for i, j in enumerate(keep)}
    b, e = ols(Xk, y)
    n, k = Xk.shape
    XtX_inv = np.linalg.pinv(Xk.T @ Xk)
    S = pd.DataFrame(Xk * e[:, None]).groupby(np.asarray(clusters)).sum().values
    G = S.shape[0]
    meat = S.T @ S
    V = XtX_inv @ meat @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - k))
    idx = [pos[j] for j in test]
    if not idx:
        return float('nan'), 0
    rb = b[idx]
    Vr = V[np.ix_(idx, idx)]
    F = float(rb @ np.linalg.pinv(Vr) @ rb) / len(idx)
    return F, len(idx)


def oos_mape(df, split, attrs=BASE_ATTRS, fe=None, slopes_by=None, y='log_real', price='real_price', absorb=None):
    """Out-of-sample MAPE: estimate before split (no quarter effects), predict after (smearing)."""
    tr, te = df[df['date'] < split], df[df['date'] >= split]
    if absorb is not None:   # within estimator for high-dimensional FE (villages)
        Xtr = tr[attrs].astype(float)
        yd = tr[y] - tr.groupby(absorb)[y].transform('mean')
        Xd = Xtr - Xtr.groupby(tr[absorb]).transform('mean')
        b, _ = ols(Xd.values, yd.values)
        eff = (tr[y] - Xtr.values @ b).groupby(tr[absorb]).mean()
        w_mean = (tr[y] - Xtr.values @ b).mean()
        resid = tr[y] - Xtr.values @ b - tr[absorb].map(eff)
        smear = np.exp(resid).mean()
        pred = np.exp(te[attrs].astype(float).values @ b + te[absorb].map(eff).fillna(w_mean).values) * smear
        return float(np.mean(np.abs(pred - te[price].values) / te[price].values) * 100)
    Xall = design(df, attrs=attrs, fe=fe, quarter=None, slopes_by=slopes_by)
    Xtr, Xte = Xall.loc[tr.index], Xall.loc[te.index]
    keep = drop_collinear(Xtr.values)
    b, e = ols(Xtr.values[:, keep], tr[y].values)
    smear = np.exp(e).mean()
    pred = np.exp(Xte.values[:, keep] @ b) * smear
    return float(np.mean(np.abs(pred - te[price].values) / te[price].values) * 100)


def hedonic_fit(df, fe=None, slopes_by=None, y='log_real', absorb=None):
    """In-sample fit with quarter FE; returns adj R2, BIC, k."""
    if absorb is not None:
        X = design(df, attrs=BASE_ATTRS, fe=None, intercept=False)
        Xd = X - X.groupby(df[absorb]).transform('mean')
        yd = df[y] - df.groupby(absorb)[y].transform('mean')
        keep = drop_collinear(Xd.values)
        b, e = ols(Xd.values[:, keep], yd.values)
        n = len(df); k = len(keep) + df[absorb].nunique()
        ssr = float(e @ e); sst = float(((df[y] - df[y].mean()) ** 2).sum())
        r2 = 1 - ssr / sst
        return dict(adj_r2=1 - (1 - r2) * (n - 1) / (n - k), bic=n * np.log(ssr / n) + k * np.log(n), k=k)
    X = design(df, fe=fe, slopes_by=slopes_by)
    keep = drop_collinear(X.values)
    s = fit_stats(X.values[:, keep], df[y].values)
    return dict(adj_r2=s['adj_r2'], bic=s['bic'], k=s['k'], b=pd.Series(s['b'], index=X.columns[keep]))


# =============================================================== placebo via sufficient statistics
class SlopePlacebo:
    """Fast BIC of M2-type models (station intercepts + common slopes + group deviation slopes)
    for arbitrary partitions of station areas, using per-area cross-products."""

    def __init__(self, df, y='log_real'):
        self.areas = sorted(df['area'].unique())
        A = design(df, fe='area').values           # station FE + attributes + quarter FE
        keep = drop_collinear(A)
        A = A[:, keep]
        W = df[SLOPE_ATTRS].astype(float).values
        yv = df[y].values
        self.n = len(yv)
        self.AtA, self.Aty, self.yty = A.T @ A, A.T @ yv, float(yv @ yv)
        self.AW, self.WW, self.Wy = {}, {}, {}
        for a in self.areas:
            m = (df['area'] == a).values
            self.AW[a] = A[m].T @ W[m]
            self.WW[a] = W[m].T @ W[m]
            self.Wy[a] = W[m].T @ yv[m]
        self.kA = A.shape[1]

    def bic(self, groups):
        """groups: dict area -> group label"""
        labs = sorted(set(groups.values()))
        devs = labs[1:]
        p = len(SLOPE_ATTRS)
        k = self.kA + p * len(devs)
        XtX = np.zeros((k, k)); Xty = np.zeros(k)
        XtX[:self.kA, :self.kA] = self.AtA; Xty[:self.kA] = self.Aty
        for gi, gname in enumerate(devs):
            s = slice(self.kA + gi * p, self.kA + (gi + 1) * p)
            members = [a for a in self.areas if groups[a] == gname]
            AW = sum(self.AW[a] for a in members); WW = sum(self.WW[a] for a in members); Wy = sum(self.Wy[a] for a in members)
            XtX[:self.kA, s] = AW; XtX[s, :self.kA] = AW.T; XtX[s, s] = WW; Xty[s] = Wy
        b = np.linalg.lstsq(XtX, Xty, rcond=None)[0]
        ssr = self.yty - b @ Xty
        return self.n * np.log(ssr / self.n) + k * np.log(self.n)

    def random_bics(self, sizes, n, seed=0):
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(n):
            perm = rng.permutation(self.areas)
            g, i = {}, 0
            for gi, sz in enumerate(sizes):
                for a in perm[i:i + sz]:
                    g[a] = gi
                i += sz
            out.append(self.bic(g))
        return np.array(out)


# =============================================================== LightGBM transfer tests
def lgb_frame(df):
    X = df[F0P_CAT + F0P_NUM].copy()
    for c in F0P_CAT:
        X[c] = X[c].astype('category')
    return X


def lgb_fit_predict(train, test, seed):
    import lightgbm as lgb
    cats = {c: pd.CategoricalDtype(sorted(set(train[c]) | set(test[c]))) for c in F0P_CAT}
    Xtr, Xte = lgb_frame(train), lgb_frame(test)
    for c in F0P_CAT:
        Xtr[c] = Xtr[c].astype(str).astype(cats[c]); Xte[c] = Xte[c].astype(str).astype(cats[c])
    m = lgb.LGBMRegressor(random_state=seed, **C.LGB_PARAMS)
    m.fit(Xtr, train['unit_price'].values, categorical_feature=F0P_CAT)
    return m.predict(Xte)


def pooled_metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    r2 = 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    mape = np.mean(np.abs(p - y) / y) * 100
    return r2, mape


def station_metrics(y, p, bench_mean):
    """Eq. (1)-(2): station-level R2 (denominator n), MAPE, bias, MAE reduction, Spearman, failure."""
    from scipy.stats import spearmanr
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = p - y
    r2 = 1 - np.mean(err ** 2) / np.var(y)
    mape = np.mean(np.abs(err) / y) * 100
    mape0 = np.mean(np.abs(bench_mean - y) / y) * 100
    bias = np.mean(err / y) * 100
    mae = np.mean(np.abs(err)); mae_c = np.mean(np.abs(err - err.mean()))
    rho = spearmanr(p, y).statistic if len(y) > 2 else np.nan
    return dict(n=len(y), r2=r2, mape=mape, mape0=mape0, bias=bias, mae_red=(1 - mae_c / mae) * 100,
                rho=rho, fail=bool(r2 <= 0 or mape >= mape0))


def losao(df, eval_areas=None, seeds=C.SEEDS, test_mask=None, label='', verbose=True):
    """Leave-one-station-area-out: train on all other areas, predict the held-out area (full period).
    Returns per-area metrics (seed-averaged) and the seed-averaged predictions."""
    eval_areas = eval_areas or sorted(df['area'].unique())
    preds = pd.Series(np.nan, index=df.index)
    rows = []
    for a in eval_areas:
        tr, te = df[df['area'] != a], df[df['area'] == a]
        p = np.mean([lgb_fit_predict(tr, te, s) for s in seeds], axis=0)
        preds.loc[te.index] = p
        r = station_metrics(te['unit_price'], p, tr['unit_price'].mean())
        r['area'] = a
        rows.append(r)
        if verbose:
            print(f'  [LOSAO{label}] {a:20s} R2={r["r2"]:6.2f} bias={r["bias"]:+6.1f}% {"F" if r["fail"] else ""}')
    res = pd.DataFrame(rows).set_index('area')
    return res, preds


# =============================================================== output helpers
def save_table(df, name, index=True, float_fmt=None):
    df.to_csv(C.OUT_TAB / f'{name}.csv', index=index, encoding='utf-8-sig')
    try:
        tex = df.to_latex(index=index, escape=True, float_format=float_fmt)
        (C.OUT_TAB / f'{name}.tex').write_text(tex, encoding='utf-8')
    except Exception:
        pass
    print(f'[saved] output/tables/{name}.csv')


def get_data(refresh=False):
    """Prepared main sample, cached in output/cache/prepared.pkl (delete to rebuild)."""
    cache = C.ROOT / 'output' / 'cache' / 'prepared.pkl'
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists() and not refresh and cache.stat().st_mtime > C.TRANSACTIONS.stat().st_mtime:
        return pd.read_pickle(cache)
    df = load_transactions()
    df.to_pickle(cache)
    return df


def test_mask(df):
    """Common test set of the transfer tests: the last 20% of transactions after a stable sort by date
    (Table S1a: n = 59,206, from 11 April 2023)."""
    order = np.argsort(df['date'].values, kind='stable')
    n_test = int(round(len(df) * (1 - C.SPLIT_QUANTILE)))
    m = np.zeros(len(df), bool)
    m[order[len(df) - n_test:]] = True
    return pd.Series(m, index=df.index)


class InterceptPlacebo:
    """Fast adjusted R2 of 'group intercepts' models (group FE + attributes + quarter FE) for arbitrary
    partitions of station areas (Table S12d), using per-area sufficient statistics."""

    def __init__(self, df, y='log_real'):
        B = design(df, fe=None, intercept=False).values          # attributes + quarter dummies
        keep = drop_collinear(B)
        B = B[:, keep]
        yv = df[y].values
        self.n = len(yv)
        self.BtB, self.Bty, self.yty = B.T @ B, B.T @ yv, float(yv @ yv)
        self.sst = float(((yv - yv.mean()) ** 2).sum())
        self.areas = sorted(df['area'].unique())
        a = df['area'].values
        self.na = {k: int((a == k).sum()) for k in self.areas}
        self.sB = {k: B[a == k].sum(0) for k in self.areas}
        self.sy = {k: float(yv[a == k].sum()) for k in self.areas}
        self.kB = B.shape[1]

    def adj_r2(self, groups):
        labs = sorted(set(groups.values()))
        G = len(labs)
        k = G + self.kB
        XtX = np.zeros((k, k)); Xty = np.zeros(k)
        for i, g in enumerate(labs):
            mem = [a for a in self.areas if groups[a] == g]
            XtX[i, i] = sum(self.na[a] for a in mem)
            sb = sum(self.sB[a] for a in mem)
            XtX[i, G:] = sb; XtX[G:, i] = sb
            Xty[i] = sum(self.sy[a] for a in mem)
        XtX[G:, G:] = self.BtB; Xty[G:] = self.Bty
        b = np.linalg.lstsq(XtX, Xty, rcond=None)[0]
        ssr = self.yty - b @ Xty
        return 1 - (ssr / (self.n - k)) / (self.sst / (self.n - 1))

    def random(self, sizes, n, seed=0):
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(n):
            perm = rng.permutation(self.areas)
            g, i = {}, 0
            for gi, sz in enumerate(sizes):
                for a in perm[i:i + sz]:
                    g[a] = gi
                i += sz
            out.append(self.adj_r2(g))
        return np.array(out)
