# -*- coding: utf-8 -*-
"""Headless reproduction of the cohn-kanade-organised-aam-emotion.ows Orange workflow.

Workflow (decoded from the .ows file):
    File -> Select Rows (emotion is not '???') -> Select Columns (class=emotion, meta=name,
    subject not used) -> Test & Score (stratified 2-fold CV) <- SVM (linear, C=1, max_iter=100)
    -> Confusion Matrix

Besides the exact workflow settings, the script also reports 10-fold CV and a subject-independent
split (GroupKFold on subjects), which is the fair protocol to compare with the CNN of exercise 4.

Usage: uv run python aam_orange_evaluate.py cohn-kanade-organised-aam.tab [-o results.txt]
"""
import argparse
import sys

import numpy as np
import Orange
from Orange.data import Domain, Table
from Orange.evaluation import CrossValidation, CA, F1
from Orange.classification import SVMLearner
import sklearn.metrics
import sklearn.model_selection


def load(tab_file):
    data = Table(tab_file)
    emo = data.domain['emotion']
    keep = np.array([emo.values[int(v)] != '???' for v in data.get_column('emotion')])
    data = data[keep]
    attrs = [a for a in data.domain.attributes if a.is_continuous]
    X = np.column_stack([data.get_column(a) for a in attrs])
    subj = data.domain['subject']
    subjects = [subj.values[int(v)] for v in data.get_column('subject')]
    names = list(data.get_column('name'))
    labels = sorted(set(emo.values) - {'???'})
    class_var = Orange.data.DiscreteVariable('emotion', values=labels)
    y = np.array([labels.index(emo.values[int(v)]) for v in data.get_column('emotion')], dtype=float)
    metas = [Orange.data.StringVariable('name'), Orange.data.StringVariable('subject')]
    domain = Domain(attrs, class_var, metas=metas)
    table = Table.from_numpy(domain, X, y, metas=np.array([names, subjects], dtype=object).T)
    return table


def report(title, y_true, y_pred, labels, out):
    cm = sklearn.metrics.confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    acc = sklearn.metrics.accuracy_score(y_true, y_pred)
    bacc = sklearn.metrics.balanced_accuracy_score(y_true, y_pred)
    f1 = sklearn.metrics.f1_score(y_true, y_pred, average='macro')
    lines = ['=== {} ==='.format(title),
             'accuracy (CA): {:.2%}   balanced accuracy: {:.2%}   macro-F1: {:.3f}'.format(acc, bacc, f1),
             'confusion matrix (rows=true, cols=predicted): ' + ', '.join(labels)]
    w = max(len(l) for l in labels)
    lines.append(' ' * (w + 1) + ' '.join('{:>5.5}'.format(l) for l in labels) + '  recall')
    for i, l in enumerate(labels):
        rec = cm[i, i] / max(cm[i].sum(), 1)
        lines.append('{:>{w}} '.format(l, w=w) + ' '.join('{:5d}'.format(v) for v in cm[i]) + '  {:.0%}'.format(rec))
    lines.append('')
    txt = '\n'.join(lines)
    print(txt)
    out.append(txt)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('tab_file')
    parser.add_argument('-o', '--output', default=None, help='write the report to this text file')
    args = parser.parse_args()

    data = load(args.tab_file)
    labels = list(data.domain.class_var.values)
    print('{} samples, {} features, classes: {}'.format(len(data), len(data.domain.attributes), labels))
    print('class counts:', dict(zip(labels, np.bincount(data.Y.astype(int)))))
    out = []

    # Same learner as the SVM widget of the workflow
    svm_workflow = SVMLearner(kernel='linear', C=1.0, max_iter=100, tol=0.001)
    svm_workflow.name = 'SVM (workflow: linear, C=1, max_iter=100)'
    svm_full = SVMLearner(kernel='linear', C=1.0, max_iter=-1, tol=0.001)
    svm_full.name = 'SVM (linear, C=1, no iteration limit)'

    for k in (2, 10):
        res = CrossValidation(k=k, stratified=True, random_state=0)(data, [svm_workflow, svm_full])
        for i, learner in enumerate([svm_workflow, svm_full]):
            report('{} - stratified {}-fold CV (random split)'.format(learner.name, k),
                   res.actual.astype(int), res.predicted[i].astype(int), labels, out)

    # Subject-independent evaluation: no subject appears both in train and test folds
    subjects = np.array([str(m) for m in data.metas[:, 1]])
    gkf = sklearn.model_selection.StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)  # same folds as cnn_emotion.py --cv 5
    y = data.Y.astype(int)
    y_pred = np.zeros_like(y)
    for tr, te in gkf.split(data.X, y, groups=subjects):
        model = svm_full(data[tr])
        y_pred[te] = model(data[te]).astype(int)
    report('{} - subject-independent 5-fold CV (StratifiedGroupKFold)'.format(svm_full.name), y, y_pred, labels, out)

    if args.output:
        with open(args.output, 'w', encoding='utf8') as f:
            f.write('\n'.join(out))


if __name__ == '__main__':
    main()
