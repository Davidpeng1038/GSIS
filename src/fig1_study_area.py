"""Section 3.1, Figure 1: study area - 23 station areas by rail type, with Taipei and Kaohsiung insets."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from src.common import load_hubs

STYLE = {
    'TRA–metro': dict(marker='s', color='#1f4e79', label='TRA–metro interchange hub'),
    'TRA-only': dict(marker='^', color='#c55a11', label='TRA-only station'),
    'Metro-only': dict(marker='o', color='#7030a0', label='Metro-only station area'),
}


def base(ax, extent):
    if C.COUNTIES.exists():
        import geopandas as gpd
        gpd.read_file(C.COUNTIES).to_crs('EPSG:4326').plot(ax=ax, color='#f2f2f2', edgecolor='#999999', linewidth=0.4)
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_aspect(1 / 0.91)   # ~cos(24 deg)


OFFSETS = {  # label offsets in points (dx, dy, ha)
    'Taichung': (-4, -9, 'right'), 'Wenxin Forest Park': (5, -7, 'left'), 'Songzhu': (4, 3, 'left'),
    'Taoyuan': (-4, 3, 'right'), 'Yingge': (3, -8, 'left'), 'Songshan': (2, 6, 'left'), 'Nangang': (3, -8, 'left'),
    'Fu Jen University': (-3, 7, 'left'), 'Daan Forest Park': (3, -8, 'left'), 'Taipei': (-2, 6, 'right'),
    'Banqiao': (4, -3, 'left'),
}


def draw(ax, hubs, label=True, fs=6):
    for t, st in STYLE.items():
        h = hubs[hubs['rail_type'] == t]
        for _, r in h.iterrows():
            mk = 'X' if r['area'] == 'Taoyuan' else st['marker']
            ax.scatter(r['lon'], r['lat'], marker=mk, s=28, color=st['color'], edgecolor='white', linewidth=0.5, zorder=3)
            if label:
                dx, dy, ha = OFFSETS.get(r['area'], (3, 2, 'left'))
                ax.annotate(r['area'], (r['lon'], r['lat']), xytext=(dx, dy), textcoords='offset points', fontsize=fs, ha=ha)


def main():
    hubs = load_hubs()
    fig = plt.figure(figsize=(6.5, 7.8))
    ax = fig.add_axes([0.06, 0.05, 0.62, 0.9])
    base(ax, (119.9, 122.1, 21.85, 25.4))
    draw(ax, hubs[~hubs['area'].isin(['Taipei', 'Nangang', 'Songshan', 'Daan Forest Park', 'Banqiao', 'Fu Jen University',
                                       'Kaohsiung', 'Central Park', 'Zuoying'])], fs=6)
    draw(ax, hubs[hubs['area'].isin(['Taipei', 'Nangang', 'Songshan', 'Daan Forest Park', 'Banqiao', 'Fu Jen University',
                                      'Kaohsiung', 'Central Park', 'Zuoying'])], label=False)
    ax.set_xlabel('Longitude (°E)'); ax.set_ylabel('Latitude (°N)')
    ax.tick_params(labelsize=7)
    for t, st in STYLE.items():
        ax.scatter([], [], marker=st['marker'], color=st['color'], label=st['label'])
    ax.scatter([], [], marker='X', color=STYLE['Metro-only']['color'], label='Taoyuan Airport MRT A18')
    ax.legend(loc='lower right', fontsize=6.5, frameon=True)
    # insets
    for pos, ext, title in [([0.75, 0.55, 0.25, 0.38], (121.40, 121.65, 24.96, 25.11), 'Taipei hubs'),
                            ([0.75, 0.10, 0.25, 0.38], (120.25, 120.37, 22.60, 22.71), 'Kaohsiung hubs')]:
        ia = fig.add_axes(pos)
        base(ia, ext)
        sub = hubs[(hubs['lon'].between(ext[0], ext[1])) & (hubs['lat'].between(ext[2], ext[3]))]
        draw(ia, sub, fs=5.5)
        ia.set_title(title, fontsize=7); ia.tick_params(labelsize=5); ia.set_xlabel(''); ia.set_ylabel('')
        ax.add_patch(plt.Rectangle((ext[0], ext[2]), ext[1] - ext[0], ext[3] - ext[2], fill=False, lw=0.6, color='k'))
    if not C.COUNTIES.exists():
        fig.text(0.06, -0.01, 'Base map omitted: add data/counties.geojson (Natural Earth or MOI boundaries).', fontsize=6, color='grey')
    for ext in ('png', 'pdf'):
        fig.savefig(C.OUT_FIG / f'figure1_study_area.{ext}', dpi=600 if ext == 'png' else None, bbox_inches='tight')
    plt.close(fig)
    print('[saved] output/figures/figure1_study_area.png/.pdf')


if __name__ == '__main__':
    main()
