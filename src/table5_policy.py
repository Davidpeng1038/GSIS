"""Section 6, Table 5: two-track calibration of TOD instruments (conceptual table; no data required).

Output: output/tables/table5_policy.csv/.tex
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import save_table

ROWS = [
    ('Minimum density, height and FAR floors; parking maxima', 'Matching land-use intensity to transit capacity',
     'Rail mode and distance to station (functional)', 'Ridership, service frequency, walk shed',
     'Central or upper-tier government (uniform)'),
    ('Bonus eligibility and ranking of bonus items', 'Relative weight of public contributions',
     'Station class (functional; uniform rule)', 'Station classification', 'Upper-tier or municipal government'),
    ('In-kind contribution ratios; contribution rates where residual value is thin', 'Distribution of land value uplift',
     'Station district (territorial)', 'Quality-adjusted price index; construction cost; latest ≈100 local sales',
     'Local government issuing development permits'),
    ('Affordable-housing set-asides or in-lieu fees', 'Developer burden and feasibility', 'Station district (territorial)',
     'Local price level; feasibility appraisal', 'Local government; periodic review'),
    ('Extending a rule to new stations', 'Transferability of the rule', 'Deployment unit (governance-scale validation)',
     'Transactions in existing station districts', 'Competent authority, ex ante'),
]


def main():
    t = pd.DataFrame(ROWS, columns=['Instrument', 'Policy problem', 'Unit of tiering / calibration',
                                    'Information required', 'Implementing level'])
    save_table(t, 'table5_policy', index=False)


if __name__ == '__main__':
    main()
