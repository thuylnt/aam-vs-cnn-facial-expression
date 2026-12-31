# -*- coding: utf-8 -*-
"""Summary chart of the subject-independent 5-fold CV results (numbers copied from results/*cv_report.txt
and results/ex3_aam_svm_results.txt). Usage: uv run python make_summary_chart.py ../results/figures"""
import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SERIES = [('Accuracy', '#257de0'), ('Balanced accuracy', '#f47230')]
PANELS = [
    ('Facial expression (7 classes)', ['AAM + SVM\n(baseline)', 'CNN\nfrom scratch', 'MobileNetV2\ntransfer'],
     [[96.0, 89.5, 93.0], [89.3, 85.3, 78.0]]),
    ('Gender (2 classes)', ['Always\n"Female"', 'CNN\nfrom scratch', 'MobileNetV2\ntransfer'],
     [[67.3, 83.0, 88.6], [50.0, 81.8, 86.5]]),
]

out_dir = sys.argv[1] if len(sys.argv) > 1 else '.'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#c8c8c8', 'axes.labelcolor': '#191919',
                     'xtick.color': '#191919', 'ytick.color': '#666666'})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
width = 0.36
for ax, (title, methods, values) in zip(axes, PANELS):
    x = np.arange(len(methods))
    for k, ((name, color), vals) in enumerate(zip(SERIES, values)):
        pos = x + (k - 0.5) * (width + 0.02)          # 2px-ish gap between neighbouring bars
        bars = ax.bar(pos, vals, width, color=color, label=name, zorder=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, '{:.1f}'.format(v), ha='center', va='bottom',
                    fontsize=9, color='#191919')
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_title(title, color='#191919', loc='left', fontsize=11)
    ax.set_ylim(0, 105)
    ax.grid(axis='y', color='#ececec', zorder=0)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
axes[0].set_ylabel('% (subject-independent 5-fold CV)')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout()
path = os.path.join(out_dir, 'summary_comparison.png')
fig.savefig(path, dpi=130, facecolor='white', bbox_inches='tight')
print('saved', path)
