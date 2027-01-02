# -*- coding: utf-8 -*-
"""Extra experiment - DINOv2 linear probe (frozen self-supervised ViT features + logistic regression).

DINOv2 (Oquab et al., 2023) is a Vision Transformer trained without labels on 142M images. Its
frozen features are used as they are: no fine-tuning, only a linear classifier is trained, which
measures how much expression / gender information the generic features already contain.

  features   = [CLS token, mean of the 256 patch tokens] of the last layer (224x224 input, 14x14 patches)
  classifier = StandardScaler + multinomial logistic regression (class_weight='balanced');
               C chosen by an inner subject-independent 3-fold CV on the training subjects only
  evaluation = the same outer subject-independent 5-fold CV (same folds) as the CNNs

Tasks: emotion (7 classes, 902 images), gender (920 images), and the neutral->apex experiment
(6 classes, 309 sequences): apex features, feature difference f(apex) - f(neutral), and the
difference + landmark displacement.

Runs on the GPU in WSL (keras-hub): python dinov2_probe.py ../cohn-kanade-organised -O ../results/dinov2_probe
"""
import argparse
import sys

import sklearn.linear_model, sklearn.pipeline

from cnn_emotion import *          # noqa: F401,F403
from cnn_gender import GenderTargetMixin
from cnn_neutral_apex import NeutralApexMixin


class _Rgb224:
    _n_channels = 3

    def __init__(self):
        super().__init__()
        self._img_dim = (224, 224)


class EmotionData(_Rgb224, SubjectAwareFaceAnalyzer):
    pass


class GenderData(GenderTargetMixin, _Rgb224, SubjectAwareFaceAnalyzer):
    pass


class NeutralApexData(NeutralApexMixin, _Rgb224, SubjectAwareFaceAnalyzer):
    _channels = 'pair'                 # X[..., 0] = neutral, X[..., 1] = apex


def extract_features(preset, images, batch_size=32):
    """images: (N, 224, 224, 3) in [0, 1] -> (N, 2 * hidden_dim) frozen DINOv2 features."""
    import keras_hub
    backbone = keras_hub.models.DINOV2Backbone.from_preset(preset, image_shape=(224, 224, 3))
    conv = keras_hub.layers.ImageConverter.from_preset(preset)      # ImageNet mean / std on [0, 255]
    scale, offset = np.array(conv.scale, 'float32'), np.array(conv.offset, 'float32')
    feats = []
    for i in range(0, len(images), batch_size):
        x = images[i:i + batch_size].astype('float32') * 255.0 * scale + offset
        tokens = keras.ops.convert_to_numpy(backbone.predict_on_batch(x))
        feats.append(np.concatenate([tokens[:, 0], tokens[:, 1:].mean(axis=1)], axis=1))
    return np.concatenate(feats)


def linear_probe(F, y, groups, n_classes, seed=42, n_splits=5):
    """Outer subject-independent CV; returns out-of-fold probabilities and the chosen C per fold."""
    proba = np.zeros((len(y), n_classes), dtype='float32')
    chosen = []
    outer = sklearn.model_selection.StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in outer.split(F, y, groups):
        pipe = sklearn.pipeline.make_pipeline(
            sklearn.preprocessing.StandardScaler(),
            sklearn.linear_model.LogisticRegression(max_iter=5000, class_weight='balanced'))
        inner = sklearn.model_selection.StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        search = sklearn.model_selection.GridSearchCV(
            pipe, {'logisticregression__C': [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0]},
            scoring='balanced_accuracy', cv=inner, n_jobs=-1)
        search.fit(F[tr], y[tr], groups=groups[tr])
        clf = search.best_estimator_
        proba[np.ix_(te, clf.classes_)] = clf.predict_proba(F[te])
        chosen.append(search.best_params_['logisticregression__C'])
    return proba, chosen


def main(argv):
    parser = argparse.ArgumentParser(description='DINOv2 linear probe')
    parser.add_argument('input_dir')
    parser.add_argument('-O', '--output_dir', default='../results/dinov2_probe')
    parser.add_argument('--presets', nargs='+', default=['dinov2_small', 'dinov2_base', 'dinov2_large'])
    args = parser.parse_args(argv[1:])
    out = os.path.abspath(args.output_dir)
    os.makedirs(os.path.join(out, 'features'), exist_ok=True)

    datasets = {}
    for name, cls in (('emotion', EmotionData), ('gender', GenderData), ('neutral_apex', NeutralApexData)):
        a = cls()
        X, y, groups = a._load_samples(os.path.abspath(args.input_dir))
        datasets[name] = (a, X, y, groups, getattr(a, '_landmarks', None))
        print('{}: {} samples, {} subjects'.format(name, len(y), len(np.unique(groups))))

    summary = []
    for preset in args.presets:
        feats = {}
        for name, (a, X, y, groups, L) in datasets.items():
            path = os.path.join(out, 'features', '{}_{}.npy'.format(name, preset))
            if name != 'neutral_apex':
                if not os.path.exists(path):
                    np.save(path, extract_features(preset, X))
                feats[name] = np.load(path)
            else:
                pn, pa = path.replace('.npy', '_neutral.npy'), path.replace('.npy', '_apex.npy')
                if not os.path.exists(pa):
                    np.save(pn, extract_features(preset, np.repeat(X[..., :1], 3, axis=-1)))
                    np.save(pa, extract_features(preset, np.repeat(X[..., 1:2], 3, axis=-1)))
                fn, fa = np.load(pn), np.load(pa)
                feats['na_apex'] = fa
                feats['na_diff'] = fa - fn
                feats['na_diff_lm'] = np.concatenate([fa - fn, L], axis=1)

        for task, F in feats.items():
            a, X, y, groups, _ = datasets['neutral_apex' if task.startswith('na_') else task]
            a.fig_dir = os.path.join(out, 'figures')
            proba, chosen = linear_probe(F, y, groups, len(a.labels))
            y_pred = np.argmax(proba, axis=1)
            tag = '{}_{}'.format(task, preset)
            res, txt = a.report(y, y_pred, 'DINOv2 linear probe {} - {} - subject-independent 5-fold CV'.format(preset, task),
                                fig_name=tag)
            with open(os.path.join(out, tag + '_cv_report.txt'), 'w', encoding='utf8') as f:
                f.write(txt + '\nC per fold: {}\n'.format(chosen))
            np.save(os.path.join(out, tag + '_cv_proba.npy'), proba)
            np.save(os.path.join(out, tag + '_cv_predictions.npy'), np.stack([y, y_pred, groups]))
            summary.append('{:14s} {:13s} dim {:5d}  acc {:.2%}  bal {:.2%}  F1 {:.3f}  C {}'.format(
                task, preset, F.shape[1], res['accuracy'], res['balanced_accuracy'], res['macro_f1'], chosen))
            print(summary[-1])

    with open(os.path.join(out, 'summary.txt'), 'w', encoding='utf8') as f:
        f.write('\n'.join(summary) + '\n')
    print('\n'.join(summary))


if __name__ == '__main__':
    main(sys.argv)
