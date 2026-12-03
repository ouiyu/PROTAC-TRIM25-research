#!/usr/bin/env python3
"""Exploratory effect sizes for negative versus matched positive controls."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


OUT = Path('/root/bioemu2/outputs/negative_controls_20261128')
PAIRS = {
    'BRD4_VHL1': 'BRD4_JQ1',
    'WDR5_JQ1': 'WDR5_OICR',
    'BRD4_minusJQ1': 'BRD4_JQ1',
    'VHL_MS67N': 'VHL_MS67',
}


def median_ci(negative, positive, rng):
    n, p = np.asarray(negative, dtype=float), np.asarray(positive, dtype=float)
    boot_n = n[rng.integers(0, len(n), (10000, len(n)))]
    boot_p = p[rng.integers(0, len(p), (10000, len(p)))]
    delta = np.median(positive) - np.median(negative)
    interval = np.percentile(np.median(boot_p, axis=1) - np.median(boot_n, axis=1), [2.5, 97.5])
    return [round(float(delta), 3), round(float(interval[0]), 3), round(float(interval[1]), 3)]


def main():
    rows = defaultdict(list)
    with (OUT / 'negative_pose_metrics.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            rows[(row['target'], row['stage'])].append(row)
    rng = np.random.default_rng(20261128)
    results = {}
    for negative, positive in PAIRS.items():
        for stage in ('generated', '10ns', '100ns'):
            n, p = rows[(negative, stage)], rows[(positive, stage)]
            if len(n) != 32 or len(p) != 32:
                continue
            result = {}
            for metric in ('ref_contact_jaccard', 'ref_contact_recall', 'start_contact_retention'):
                nv = [float(r[metric]) for r in n if r[metric]]
                pv = [float(r[metric]) for r in p if r[metric]]
                if len(nv) > 0 and len(pv) > 0:
                    result[metric + '_positive_minus_negative_median_95pct_bootstrap'] = median_ci(nv, pv, rng)
            for label, group in [('negative', n), ('positive', p)]:
                collision_free = [r for r in group if r['start_clash_lt2_A'] == 'False']
                result[label + '_collision_free_n'] = len(collision_free)
                if collision_free:
                    result[label + '_collision_free_ref_jaccard_median'] = round(float(np.median([float(r['ref_contact_jaccard']) for r in collision_free])), 3)
            results[f'{negative}_vs_{positive}_{stage}'] = result
    (OUT / 'control_comparisons.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
