# -*- coding: utf-8 -*-
"""Extra experiment - expression recognition from the (neutral, apex) pair of a sequence.

In the organised Cohn-Kanade data, 327 sequences keep both their first frame (neutral) and their
last frame (apex, labelled); 309 once Contempt is removed. The expression is what *changed* between
the two frames, so giving the network the neutral face of the same person removes most of the
identity information (face shape, wrinkles, beard...) that the apex image alone carries.
Task: 6 classes (Anger, Disgust, Fear, Happiness, Sadness, Surprise), no Neutral class.

Models (all evaluated by subject-independent k-fold CV on the same 309 sequences and folds):
  apex_cnn       scratch CNN on the apex image only                    (baseline: same data, no pair)
  pair_cnn       scratch CNN on 3 channels [neutral, apex, apex-neutral]
  pair_hybrid    pair_cnn + landmark displacement (apex - neutral, 136 values) through an MLP
  lm_svm         RBF SVM on the landmark displacement only             (no deep learning, reference)
  apex_convnext / pair_convnext   ConvNeXt-Tiny versions (GPU)

Both frames are cropped with the SAME box (union of the two landmark sets), so the difference image
is aligned (the head hardly moves within a CK+ sequence).

Usage: uv run python cnn_neutral_apex.py ../cohn-kanade-organised -O ../results/na_pair_cnn --model pair_cnn --cv 5 -E 250
"""
import collections
import sys

import sklearn.pipeline, sklearn.svm

from cnn_emotion import *   # noqa: F401,F403  (keras, numpy, base classes, run())

_g_emotions6 = ['Anger', 'Disgust', 'Fear', 'Happiness', 'Sadness', 'Surprise']


class NeutralApexMixin:
    """Samples = sequences with a neutral and an apex frame; input = apex only or the pair."""
    _g_emotion_labels = _g_emotions6
    _g_emotion_map = {e: i for i, e in enumerate(_g_emotions6)}
    _channels = 'pair'                  # 'apex': apex image only, 'pair': [neutral, apex, diff]
    _displacement_scale = 10.0          # landmark displacements are ~0.01-0.1 once normalised

    def _crop(self, img, x_min, y_min, x_max, y_max):
        mx, my = self._crop_margin * (x_max - x_min), self._crop_margin * (y_max - y_min)
        x0, x1 = int(max(0, x_min - mx)), int(min(img.shape[1], x_max + mx))
        y0, y1 = int(max(0, y_min - my)), int(min(img.shape[0], y_max + my))
        crop = cv2.resize(img[y0:y1, x0:x1], self._img_dim, interpolation=cv2.INTER_AREA)
        return (crop - crop.min()) / max(crop.max() - crop.min(), 1e-6)

    def _load_samples(self, input_dir):
        pattern = os.path.join(input_dir, 'S[0-9][0-9][0-9]_[0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_landmarks.txt')
        sequences = collections.defaultdict(list)
        for path in sorted(glob.glob(pattern)):
            subject, session, frame = re.findall(r'S(\d+)_(\d+)_(\d+)_landmarks', os.path.basename(path))[0]
            sequences[(int(subject), int(session))].append((int(frame), path))
        X, y, groups, D = [], [], [], []
        for (subject, _), frames in sorted(sequences.items()):
            if len(frames) != 2:
                continue                                   # neutral frame only
            (_, n_path), (_, a_path) = sorted(frames)
            img_n, lm_n, _, lab_n = self._load_ck_sample(n_path)
            img_a, lm_a, _, lab_a = self._load_ck_sample(a_path)
            assert lab_n == 'Neutral' and img_n.shape == img_a.shape
            target = self._g_emotion_map.get(lab_a)
            if target is None:
                continue                                   # Contempt
            both = np.vstack([lm_n, lm_a])
            box = (*both.min(axis=0), *both.max(axis=0))
            c_n, c_a = self._crop(img_n, *box), self._crop(img_a, *box)
            if self._channels == 'apex':
                x = np.repeat(c_a[..., None], self._n_channels, axis=-1)
            else:
                x = np.stack([c_n, c_a, (c_a - c_n + 1.0) / 2.0], axis=-1)
            X.append(x.astype('float32'))
            y.append(target)
            groups.append(subject)
            D.append(self._displacement_scale * (self._normalise_landmarks(lm_a) - self._normalise_landmarks(lm_n)))
        self._landmarks = np.array(D, dtype='float32')     # landmark displacement (hybrid / SVM)
        return np.array(X), np.array(y), np.array(groups)


class ApexCnnAnalyzer(NeutralApexMixin, CnnFaceAnalyzer):
    _channels = 'apex'


class PairCnnAnalyzer(NeutralApexMixin, CnnFaceAnalyzer):
    _n_channels = 3


class PairHybridAnalyzer(NeutralApexMixin, HybridLandmarkAnalyzer):
    _n_channels = 3


class ApexConvNeXtAnalyzer(NeutralApexMixin, ConvNeXtFaceAnalyzer):
    _channels = 'apex'


class PairConvNeXtAnalyzer(NeutralApexMixin, ConvNeXtFaceAnalyzer):
    pass


class _SklearnModel:
    """Tiny adapter so a scikit-learn classifier fits in SubjectAwareFaceAnalyzer.cross_validate."""

    def __init__(self, clf, n_classes):
        self.clf, self.n_classes = clf, n_classes

    def fit(self, X, y):
        self.clf.fit(X, y)

    def predict(self, X, verbose=0):
        proba = np.zeros((len(X), self.n_classes), dtype='float32')
        proba[:, self.clf.classes_] = self.clf.predict_proba(X)
        return proba


class LandmarkSvmAnalyzer(NeutralApexMixin, SubjectAwareFaceAnalyzer):
    """RBF SVM on the landmark displacement (fixed C, no tuning); the validation subjects are simply
    added back to the training set since there is no early stopping."""

    def _inputs(self, X, idx):
        return self._landmarks[idx]

    def _new_model(self):
        clf = sklearn.pipeline.make_pipeline(
            sklearn.preprocessing.StandardScaler(),
            sklearn.svm.SVC(kernel='rbf', C=10.0, gamma='scale', class_weight='balanced',
                            probability=True, random_state=self._seed))
        return _SklearnModel(clf, len(self.labels))

    def _fit_model(self, model, X_tr, Y_tr, X_va, Y_va, epochs, history_path):
        model.fit(np.concatenate([X_tr, X_va]), np.argmax(np.concatenate([Y_tr, Y_va]), axis=1))


NA_ANALYZERS = {'apex_cnn': ApexCnnAnalyzer, 'pair_cnn': PairCnnAnalyzer, 'pair_hybrid': PairHybridAnalyzer,
                'lm_svm': LandmarkSvmAnalyzer, 'apex_convnext': ApexConvNeXtAnalyzer,
                'pair_convnext': PairConvNeXtAnalyzer}


def main(argv):
    if '--cv' not in argv:
        sys.exit('cnn_neutral_apex.py only supports cross-validation: add --cv 5')
    run(argv, NA_ANALYZERS, 'cnn_neutral_apex.model')


if __name__ == '__main__':
    main(sys.argv)
