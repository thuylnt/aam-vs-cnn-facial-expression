# -*- coding: utf-8 -*-
"""Summary chart of the subject-independent 5-fold CV results.

Numbers are read from the result files (results/<task>_<model>_cv/*_cv_report.txt, results/dinov2_probe/,
results/ensemble_results.txt); the AAM baseline and the trivial gender classifier are fixed values
(results/ex3_aam_svm_results.txt). Models whose results are missing are skipped.
Usage: uv run python make_summary_chart.py ../results  -> ../results/figures/summary_comparison.png
"""
import glob
import os
import re
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

R = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else '../results')
_RE = re.compile(r'accuracy: ([\d.]+)%\s+balanced accuracy: ([\d.]+)%')


def from_report(pattern):
    files = glob.glob(os.path.join(R, pattern))
    if not files:
        return None
    m = _RE.search(open(files[0], encoding='utf8').read())
    return (float(m.group(1)), float(m.group(2))) if m else None


def from_ensemble(task, name):
    path = os.path.join(R, 'ensemble_results.txt')
    if not os.path.exists(path):
        return None
    block = [b for b in open(path, encoding='utf8').read().split('=== ') if b.startswith(task)]
    for line in (block[0].splitlines() if block else []):
        if line.startswith(name + ' '):
            acc, bal = re.findall(r'([\d.]+)%', line)[:2]
            return float(acc), float(bal)
    return None


PANELS = [
    ('Facial expression (7 classes, 902 images)', [
        ('AAM + SVM\n(baseline)', (96.0, 89.3)),
        ('CNN\nscratch', from_report('ex4_cnn_cv/*_cv_report.txt')),
        ('MobileNetV2', from_report('ex4_transfer_cv/*_cv_report.txt')),
        ('Xception', from_report('ex4_xception_cv/*_cv_report.txt')),
        ('ConvNeXt-T', from_report('ex4_convnext_cv/*_cv_report.txt')),
        ('CNN +\nlandmarks', from_report('ex4_hybrid_cv/*_cv_report.txt')),
        ('ViT-B/16*', from_report('ex4_vit_cv/*_cv_report.txt')),
        ('DINOv2-B\nprobe*', from_report('dinov2_probe/emotion_dinov2_base_cv_report.txt')),
        ('Ensemble\nCNN + MNv2', from_ensemble('emotion', 'Ensemble CNN scratch + MobileNetV2')),
        ('Ensemble all\n+ DINOv2*', from_ensemble('emotion', 'Ensemble all models + DINOv2')),
    ]),
    ('Gender (2 classes, 920 images)', [
        ('Always\n"Female"', (67.3, 50.0)),
        ('CNN\nscratch', from_report('ex5_cnn_cv/*_cv_report.txt')),
        ('MobileNetV2', from_report('ex5_transfer_cv/*_cv_report.txt')),
        ('Xception', from_report('ex5_xception_cv/*_cv_report.txt')),
        ('ConvNeXt-T', from_report('ex5_convnext_cv/*_cv_report.txt')),
        ('ViT-B/16*', from_report('ex5_vit_cv/*_cv_report.txt')),
        ('DINOv2-B\nprobe*', from_report('dinov2_probe/gender_dinov2_base_cv_report.txt')),
        ('Ensemble\npretrained CNNs', from_ensemble('gender', 'Ensemble pretrained CNNs (MobileNetV2, Xception, ConvNeXt)')),
    ]),
]
SERIES = [('Accuracy', '#257de0'), ('Balanced accuracy', '#f47230')]

plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': '#c8c8c8', 'axes.labelcolor': '#191919',
                     'xtick.color': '#191919', 'ytick.color': '#666666'})
fig, axes = plt.subplots(2, 1, figsize=(12, 8.2))
width = 0.38
for ax, (title, items) in zip(axes, PANELS):
    items = [(n, v) for n, v in items if v is not None]
    x = np.arange(len(items))
    for k, (name, color) in enumerate(SERIES):
        vals = [v[k] for _, v in items]
        bars = ax.bar(x + (k - 0.5) * (width + 0.02), vals, width, color=color, label=name, zorder=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, '{:.1f}'.format(v), ha='center', va='bottom',
                    fontsize=8, color='#191919')
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _ in items])
    ax.set_title(title, color='#191919', loc='left', fontsize=11)
    ax.set_ylim(0, 106)
    ax.set_ylabel('% (subject-independent 5-fold CV)')
    ax.grid(axis='y', color='#ececec', zorder=0)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.text(0.01, 0.0, '* Vision Transformers (not CNNs), shown for comparison. DINOv2: frozen features + logistic regression.',
         fontsize=8.5, color='#666666')
fig.tight_layout(rect=(0, 0.02, 1, 0.98))
os.makedirs(os.path.join(R, 'figures'), exist_ok=True)
path = os.path.join(R, 'figures', 'summary_comparison.png')
fig.savefig(path, dpi=130, facecolor='white', bbox_inches='tight')
print('saved', path)
