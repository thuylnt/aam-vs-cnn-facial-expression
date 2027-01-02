# -*- coding: utf-8 -*-
"""Soft-voting ensembles of the cross-validated models (no retraining).

Every model was evaluated with the same subject-independent 5-fold CV (same folds, same image order),
and cross_validate() saved the out-of-fold class probabilities (*_cv_proba.npy). Averaging them gives
the out-of-fold prediction of the ensemble. The ensembles are fixed in advance (not chosen on the
test folds), so the scores are not optimistic.

Usage: python ensemble.py ../results      -> ../results/ensemble_results.txt
"""
import os, sys
import numpy as np
import sklearn.metrics

EMOTIONS7 = ['Neutral', 'Anger', 'Disgust', 'Fear', 'Happiness', 'Sadness', 'Surprise']
EMOTIONS6 = EMOTIONS7[1:]
NAMES = {'cnn': 'CNN scratch', 'hybrid': 'CNN + landmarks', 'transfer': 'MobileNetV2', 'xception': 'Xception',
         'convnext': 'ConvNeXt-Tiny', 'vit': 'ViT-B/16', 'dinov2': 'DINOv2-B linear probe',
         'apex_cnn': 'CNN scratch, apex only', 'pair_cnn': 'CNN scratch, [neutral, apex, diff]',
         'apex_convnext': 'ConvNeXt, apex only', 'pair_convnext': 'ConvNeXt, [neutral, apex, diff]',
         'pair_hybrid': 'CNN pair + landmark displacement', 'lm_svm': 'SVM, landmark displacement only',
         'dinov2_diff': 'DINOv2-B probe, f(apex) - f(neutral)', 'dinov2_diff_lm': 'DINOv2-B probe, diff + landmarks'}
_IMAGE7 = ['cnn', 'transfer', 'xception', 'convnext', 'vit']
_ENS7 = [
    ('Ensemble CNN scratch + MobileNetV2', ['cnn', 'transfer']),
    ('Ensemble pretrained CNNs (MobileNetV2, Xception, ConvNeXt)', ['transfer', 'xception', 'convnext']),
    ('Ensemble all image models (no landmarks)', _IMAGE7),
    ('Ensemble all models', _IMAGE7 + ['hybrid']),
    ('Ensemble all models + DINOv2', _IMAGE7 + ['hybrid', 'dinov2']),
]
# task: (title, model file name, labels, models, ensembles, where the files are)
TASKS = {
    'ex4': ('emotion', 'cnn_face_emotion.model', EMOTIONS7, _IMAGE7 + ['hybrid', 'dinov2'], _ENS7),
    'ex5': ('gender', 'cnn_face_gender.model', ['Male', 'Female'], _IMAGE7 + ['dinov2'],
            [e for e in _ENS7 if 'hybrid' not in e[1]]),
    'na': ('neutral->apex, 6 emotions', 'cnn_neutral_apex.model', EMOTIONS6,
           ['apex_cnn', 'apex_convnext', 'pair_cnn', 'pair_convnext', 'dinov2_diff', 'pair_hybrid', 'lm_svm', 'dinov2_diff_lm'],
           [('Ensemble pair image models (CNN, ConvNeXt, DINOv2 diff)', ['pair_cnn', 'pair_convnext', 'dinov2_diff']),
            ('Ensemble landmark models (CNN hybrid, SVM, DINOv2 diff+lm)', ['pair_hybrid', 'lm_svm', 'dinov2_diff_lm']),
            ('Ensemble all pair models', ['pair_cnn', 'pair_convnext', 'dinov2_diff', 'pair_hybrid', 'lm_svm', 'dinov2_diff_lm'])]),
}
_DINO_TASK = {'ex4': 'emotion', 'ex5': 'gender', 'na': 'na'}


def _paths(results_dir, prefix, key, fname):
    """(probabilities, predictions) files of a model."""
    if key.startswith('dinov2'):
        task = {'dinov2': _DINO_TASK[prefix], 'dinov2_diff': 'na_diff', 'dinov2_diff_lm': 'na_diff_lm'}[key]
        base = os.path.join(results_dir, 'dinov2_probe', task + '_dinov2_base_cv_')
        return base + 'proba.npy', base + 'predictions.npy'
    d = os.path.join(results_dir, 'na_' + key if prefix == 'na' else '{}_{}_cv'.format(prefix, key))
    return os.path.join(d, fname + '_cv_proba.npy'), os.path.join(d, fname + '_cv_predictions.npy')


def scores(y, pred, labels):
    idx = list(range(len(labels)))
    recall = sklearn.metrics.recall_score(y, pred, labels=idx, average=None, zero_division=0)
    return (sklearn.metrics.accuracy_score(y, pred), sklearn.metrics.balanced_accuracy_score(y, pred),
            sklearn.metrics.f1_score(y, pred, labels=idx, average='macro', zero_division=0), recall)


def main(results_dir):
    out = []
    for prefix, (task, fname, labels, models, ensembles) in TASKS.items():
        y, probas = None, {}
        for key in models:
            p, pred = _paths(results_dir, prefix, key, fname)
            if not os.path.exists(p):
                continue
            y_k = np.load(pred)[0]
            if y is None:
                y = y_k
            assert np.array_equal(y, y_k), 'different sample order in ' + p
            probas[key] = np.load(p)
        if y is None:
            continue
        rows = [(NAMES[k], probas[k].argmax(1)) for k in probas]
        for name, keys in ensembles:
            if all(k in probas for k in keys):
                rows.append((name, np.mean([probas[k] for k in keys], axis=0).argmax(1)))
        out.append('=== {} ({} images, subject-independent 5-fold CV, out-of-fold predictions) ==='.format(task, len(y)))
        head = '{:<58} {:>7} {:>9} {:>8}   '.format('model', 'acc', 'bal.acc', 'macroF1') + ' '.join('{:>9}'.format(l[:9]) for l in labels)
        out += [head, '-' * len(head)]
        for name, pred in rows:
            acc, bal, f1, rec = scores(y, pred, labels)
            out.append('{:<58} {:>6.2f}% {:>8.2f}% {:>8.3f}   '.format(name, 100 * acc, 100 * bal, f1) + ' '.join('{:>8.0f}%'.format(100 * r) for r in rec))
        out.append('')
    txt = '\n'.join(out)
    print(txt)
    with open(os.path.join(results_dir, 'ensemble_results.txt'), 'w', encoding='utf8') as f:
        f.write(txt)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '../results')
