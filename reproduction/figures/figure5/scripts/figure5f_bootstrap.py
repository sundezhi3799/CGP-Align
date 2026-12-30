"""Reproduce the paired endpoint bootstrap for Fig. 5f using Python and NumPy."""
from pathlib import Path
import csv
import numpy as np

root = Path(__file__).resolve().parents[1] / 'source_data'
with (root / 'figure5f_endpoint_metrics.csv').open(encoding='utf-8', newline='') as handle:
    rows = list(csv.DictReader(handle))

tasks = sorted({row['task'] for row in rows})
seeds = sorted({int(row['seed']) for row in rows})
methods = ['cgp_latent_extratrees', 'cgp_plus_alert_extratrees']
records = {(row['task'], int(row['seed']), row['method']): row for row in rows}
assert len(records) == len(rows) == 75 and len(tasks) == len(seeds) == 5
# The paired unit is the endpoint. Use the same resampled indices for both metrics.
indices = np.random.default_rng(20260920).integers(0, len(tasks), size=(20000, len(tasks)))
for metric in ('auprc', 'lift_at_top50'):
    values = np.array([[[float(records[task, seed, method][metric]) for seed in seeds]
                        for method in methods] for task in tasks])
    means = values.mean(axis=2)
    delta = means[:, 1] - means[:, 0]
    lo, hi = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
    print(f'{metric}  mean difference {delta.mean():.8f}  95% CI [{lo:.8f}, {hi:.8f}]')
