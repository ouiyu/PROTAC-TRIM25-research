#!/usr/bin/env python3
"""Draw matched distributions of reference pocket contact Jaccard."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


OUT = Path('/root/bioemu2/outputs/negative_controls_20261128')
PAIRS = [
    ('BRD4 + VHL-1', 'BRD4_VHL1', 'BRD4_JQ1'),
    ('WDR5 + JQ1', 'WDR5_JQ1', 'WDR5_OICR'),
    ('BRD4 + (-)-JQ1', 'BRD4_minusJQ1', 'BRD4_JQ1'),
    ('VHL + MS67N', 'VHL_MS67N', 'VHL_MS67'),
]
STAGES = ['generated', '10ns', '100ns']


def main():
    values = defaultdict(list)
    with (OUT / 'negative_pose_metrics.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            values[(row['target'], row['stage'])].append(float(row['ref_contact_jaccard']))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    for ax, (title, negative, positive) in zip(axes.flat, PAIRS):
        for i, stage in enumerate(STAGES):
            n = values[(negative, stage)]
            p = values[(positive, stage)]
            if len(n) != 32 or len(p) != 32:
                raise ValueError(f'Missing frames for {title}/{stage}')
            for offset, group, color in [(-0.18, p, '#2878b5'), (0.18, n, '#d47b26')]:
                pos = i + offset
                vp = ax.violinplot(group, [pos], widths=0.30, showextrema=False)
                for body in vp['bodies']:
                    body.set_facecolor(color)
                    body.set_edgecolor(color)
                    body.set_alpha(0.35)
                ax.scatter([pos] * len(group), group, s=8, alpha=0.55, color=color)
                med = np.median(group)
                ax.plot([pos - 0.12, pos + 0.12], [med, med], color=color, lw=2)
        ax.set_title(title)
        ax.set_xticks(range(3), ['Generated', '10 ns', '100 ns'])
        ax.set_ylim(-0.05, 1.05)
        ax.grid(axis='y', color='#cccccc', alpha=0.45)
    for ax in axes[:, 0]:
        ax.set_ylabel('Reference contact Jaccard')
    fig.legend([plt.Line2D([0], [0], color='#2878b5', lw=6), plt.Line2D([0], [0], color='#d47b26', lw=6)],
               ['Matched positive', 'Negative'], loc='upper center', ncol=2, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / 'control_jaccard.png', dpi=220)
    fig.savefig(OUT / 'control_jaccard.pdf')
    print(OUT / 'control_jaccard.png')


if __name__ == '__main__':
    main()
