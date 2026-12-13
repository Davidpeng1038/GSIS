"""Run all steps in manuscript order:
   3.1 Figure 1 -> 4.1 Table 1 -> 4.2 Table 2 -> 4.4 Table 3 -> 4.6 Table 4 -> 6 Table 5

Usage:  python run_all.py            (all steps)
        python run_all.py table2     (one step: fig1, table1, table2, table3, table4, table5)
"""
import sys
import time

from src import fig1_study_area, table1_hedonic, table2_validation, table3_walking, table4_residual_value, table5_policy

STEPS = [
    ('fig1', '3.1 Data, station areas and scope of inference - Figure 1', fig1_study_area.main),
    ('table1', '4.1 Hedonic submarket tests - Table 1', table1_hedonic.main),
    ('table2', '4.2 Governance-scale validation (LOSAO) - Table 2', table2_validation.main),
    ('table3', '4.4 Walking-scale evidence: 500 m exclusive station areas - Table 3', table3_walking.main),
    ('table4', '4.6 Residual value simulation - Table 4', table4_residual_value.main),
    ('table5', '6. Policy implications - Table 5', table5_policy.main),
]

if __name__ == '__main__':
    want = set(sys.argv[1:])
    for key, title, fn in STEPS:
        if want and key not in want:
            continue
        t0 = time.time()
        print(f'\n=== {title} ===')
        fn()
        print(f'    ({time.time() - t0:.0f} s)')
