# -*- coding: utf-8 -*-
"""Run a script headless and save every matplotlib figure it creates as PNG.

Usage: uv run python run_save_figs.py <fig_dir> <prefix> <script.py> [script args...]
"""
import os
import sys
import runpy

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig_dir, prefix, script = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(fig_dir, exist_ok=True)
_saved = set()


def _save_all(*args, **kwargs):
    for num in plt.get_fignums():
        if num in _saved:
            continue
        path = os.path.join(fig_dir, '{}_{:02d}.png'.format(prefix, num))
        plt.figure(num).savefig(path, dpi=110, bbox_inches='tight')
        print('... figure saved: {}'.format(path))
        _saved.add(num)


plt.show = _save_all
_orig_close = plt.close


def _close(*args, **kwargs):
    _save_all()
    _saved.clear()
    return _orig_close(*args, **kwargs)


plt.close = _close
sys.argv = [script] + sys.argv[4:]
try:
    runpy.run_path(script, run_name='__main__')
finally:
    _save_all()
