# -*- coding: utf-8 -*-
"""
Created on Tue Dec 29 16:59:16 2020

@author: pbourdon
"""

import os, glob, re, sys, argparse, itertools
import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import sklearn, sklearn.preprocessing, sklearn.model_selection, sklearn.metrics, sklearn.utils.class_weight
# TensorFlow 2.22 sur CPU : avec oneDNN, un pas à batch_size=1 prend ~5 s au lieu de ~40 ms.
# À définir avant le premier import de keras/tensorflow.
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
import keras

class KerasFaceAnalyzerBase():
    _g_ck_emotion_dict = {None:'???', 0:'Neutral', 1:'Anger', 2:'???', 3:'Disgust', 4:'Fear', 5:'Happiness', 6:'Sadness', 7:'Surprise'}
    _g_emotion_labels = ['Neutral','Anger','Disgust','Fear','Happiness','Sadness','Surprise']
    _g_emotion_map = {e:idx for idx, e in enumerate(_g_emotion_labels)}
    _g_fname_ext_model_weights = '.weights.h5'
    _g_fname_ext_model_history = '.history.csv'
    _g_fname_ext_model_per_epoch = '.epoch{epoch:02d}-loss{val_loss:.2f}.keras'
    _g_fname_ext_model = '.json'
    _g_fname_ext_model_keras = '.keras'    # format de sauvegarde Keras 3

    def __init__(self):
        self._img_dim = (64,64)
        self._data_generator_preproc = None
        self._X_train_fname = 'X_train.npy'
        self._Y_train_fname = 'Y_train.npy'
        self._X_test_fname = 'X_test.npy'
        self._Y_test_fname = 'Y_test.npy'

    @classmethod
    def _load_ck_sample(cls, path):
        basename = os.path.basename(path)
        r = re.compile(r'S(\d+)_(\d+)_(\d+)_landmarks.txt')
        res = r.findall(basename)
        assert len(res)==1, 'File does not match Cohn-Kanade pattern'
        subject_id, session_id, _ = res[0]
        subject_id = int(subject_id)
        session_id = int(session_id)
        name = basename.replace('_landmarks.txt', '')
    
        assert os.path.exists(path), 'Landmarks file {} does not exist'.format(path)
        img_path = path.replace('_landmarks.txt', '.png')
        assert os.path.exists(img_path), 'Image file {} does not exist'.format(img_path)
        img = cv2.imread(img_path, flags=cv2.IMREAD_GRAYSCALE).astype(float)/255.0

        emotion_path = path.replace('_landmarks.txt', '_emotion.txt')
        assert os.path.exists(emotion_path), 'Emotion label file {} does not exist'.format(emotion_path)
    
        with open(path, 'r') as f:
            landmarks = np.array([[float(x) for x in line.split()] for line in f])
        assert landmarks.shape[0]!=0, 'No landmark found in file {}'.format(path)
    
        with open(emotion_path, 'r') as f:
            emotion_label = cls._g_ck_emotion_dict.get(float(f.readline()))
            emotion_index = cls._g_emotion_map.get(emotion_label)
            
        return img, landmarks, emotion_index, emotion_label

    def _load_ck_data(self, input_dir):
        search_pattern = os.path.join(input_dir, 'S[0-9][0-9][0-9]_[0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_landmarks.txt')
        files = glob.glob(search_pattern)
        assert len(files)>0, 'No file found in input directory'
        # print('Found {} files'.format(len(files)))

        ck_data_dict = {'img':[], 'emotion_index':[], 'emotion_label':[]}
    
        n_landmarks = None
        for path in files:
            img, landmarks, emotion_index, emotion_label = self._load_ck_sample(path)
            if emotion_label not in self._g_emotion_labels: continue
            
            x_min, x_max = int(np.min(landmarks[:,0])), int(np.max(landmarks[:,0]))
            y_min, y_max = int(np.min(landmarks[:,1])), int(np.max(landmarks[:,1]))
            img_crop = img[y_min:y_max, x_min:x_max]
            img_crop = cv2.resize(img_crop, self._img_dim)

            if n_landmarks is None: n_landmarks = landmarks.shape[0]
            assert landmarks.shape[0]==n_landmarks, 'Mismatch in number of landmarks'

            if keras.backend.image_data_format() == 'channels_last':
                img_crop = img_crop.reshape(img_crop.shape[0], img_crop.shape[1], 1)    # tensorflow
            elif keras.backend.image_data_format() == 'channels_first':
                img_crop = img_crop.reshape(1, img_crop.shape[0], img_crop.shape[1])    # theano
            ck_data_dict['img'].append(img_crop)
            ck_data_dict['emotion_index'].append(emotion_index)
            ck_data_dict['emotion_label'].append(emotion_label)
            
        return ck_data_dict
    
    def prepare_data(self, input_dir, output_dir):
        print('Loading data...')
        ck_data_df = pd.DataFrame.from_dict(self._load_ck_data(input_dir))
        print('Found {} samples'.format(len(ck_data_df)))
        print(ck_data_df['emotion_label'].value_counts().apply(lambda x: '{:.2f}%'.format(x/len(ck_data_df)*100)))

        print('Normalizing...')
        # create min max normalized column
        X = np.asarray(ck_data_df['img'].values.tolist())
        X = X.reshape(len(X), -1)
        min_max_scaler = sklearn.preprocessing.MinMaxScaler()
        X_min_max = min_max_scaler.fit_transform(X)
        if keras.backend.image_data_format() == 'channels_last':
            ck_data_df['normalized_img'] = [arr.reshape(self._img_dim[0], self._img_dim[1], 1) for arr in X_min_max]    # tensorflow
        elif keras.backend.image_data_format() == 'channels_first':
            ck_data_df['normalized_img'] = [arr.reshape(1, self._img_dim[0], self._img_dim[1]) for arr in X_min_max]    # theano

        print('Splitting for cross-validation...')
        X = np.array(ck_data_df['normalized_img'].values.tolist())
        y = np.array(ck_data_df['emotion_index'].values.tolist())
        assert len(X)==len(y), 'Groundtruth error'
        X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y, test_size=.3, random_state=42)
        print('Training Set: {} samples'.format(len(X_train)))
        print('Test Set: {} samples'.format(len(X_test)))

        print('Saving Keras-compliant data (one-hot encoded)...')
        Y_train = keras.utils.to_categorical(y_train, num_classes=len(self._g_emotion_labels))
        Y_test = keras.utils.to_categorical(y_test, num_classes=len(self._g_emotion_labels))
        print('X:', X_train.shape, X_test.shape)
        print('Y:', Y_train.shape, Y_test.shape)

        for arr, fn in ((X_train, self._X_train_fname), (Y_train, self._Y_train_fname), (X_test, self._X_test_fname), (Y_test, self._Y_test_fname)):
            path = os.path.join(output_dir, fn)
            print('{}'.format(path))
            np.save(path, arr)

    def _load_training_data(self, output_dir):
        print('Loading training data...')
        X_train = np.load(os.path.join(output_dir, self._X_train_fname))
        Y_train = np.load(os.path.join(output_dir, self._Y_train_fname))
        return X_train, Y_train

    def _load_test_data(self, output_dir):
        print('Loading test data...')
        X_test = np.load(os.path.join(output_dir, self._X_test_fname))
        Y_test = np.load(os.path.join(output_dir, self._Y_test_fname))
        return X_test, Y_test

    def _build_train_model(self):
        raise NotImplementedError('Keras model architecture needs to be implemented') 

    def _compile_train_model(self, model):
        raise NotImplementedError('Keras model compilation needs to be implemented') 
    
    def _build_data_generator(self, output_dir):
        X_train, Y_train = self._load_training_data(output_dir)

        print('Building image data generator...')
        # keras.backend.set_image_data_format('channels_last')
        # Keras 3 : ImageDataGenerator n'existe plus, l'augmentation se fait avec des couches
        # (les images sont déjà normalisées entre 0 et 1 : plus de rescale).
        data_generator = keras.Sequential([
            keras.layers.RandomRotation(10/360),        # rotation_range=10 (degrés)
            keras.layers.RandomTranslation(0.2, 0.2),   # height/width_shift_range=0.2
            keras.layers.RandomZoom(0.2),               # remplace shear_range=0.2
            keras.layers.RandomFlip('horizontal'),      # horizontal_flip=True
        ], name='data_augmentation')
        if self._data_generator_preproc is not None:
            data_generator.add(keras.layers.Lambda(self._data_generator_preproc))
        print(data_generator(X_train[:1].astype('float32'), training=True).shape)

        return data_generator

    def train(self, output_dir, model_fname, epochs=5):
        X_train, Y_train = self._load_training_data(output_dir)
        balance = [np.sum(Y_train[:,i])/Y_train.shape[0] for i in range(len(self._g_emotion_labels))]
        for e, b in zip(self._g_emotion_labels, balance):
            print('{}: {:.2f}%'.format(e, 100*b))

        data_generator = self._build_data_generator(output_dir)

        print('Building model...')
        model = self._build_train_model()
        self._compile_train_model(model)
        print(model.summary())

        print('Training...')
        model_path = os.path.join(output_dir, model_fname)
        history_path = model_path+self._g_fname_ext_model_history
        model_cb = keras.callbacks.ModelCheckpoint(filepath=model_path+self._g_fname_ext_model_per_epoch)
        history_cb = keras.callbacks.CSVLogger(history_path, separator=",", append=False)

        history = model.fit(X_train, Y_train, verbose=1, shuffle=True, epochs=epochs, validation_split=.2, callbacks=[model_cb, history_cb])

        print('Saving model...')
        with open(model_path+self._g_fname_ext_model, 'w') as json_file:
            json_file.write(model.to_json())
        model.save_weights(model_path+self._g_fname_ext_model_weights)
        model.save(model_path+self._g_fname_ext_model_keras)

    def _plot_confusion_matrix(self, cm, classes, normalize=False, title='Confusion matrix', cmap=plt.cm.Blues):
        plt.figure()
        plt.imshow(cm, interpolation='nearest', cmap=cmap)
        plt.title(title if not normalize else title+' (normalized)')
        plt.colorbar()
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes, rotation=45)
        plt.yticks(tick_marks, classes)
    
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
        thresh = cm.max() / 2.
        for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
            value = cm[i, j] if not normalize else '{:.2f}%'.format(100*cm[i, j])
            plt.text(j, i, value, horizontalalignment='center', color='red' if cm[i, j] > thresh else 'black')
    
        plt.tight_layout()
        plt.ylabel('True label')
        plt.xlabel('Predicted label')
        
    def display_results(self, output_dir, model_fname):
        model_path = os.path.join(output_dir, model_fname)
        history_path = model_path+self._g_fname_ext_model_history

        print('Loading model...')
        # with open(model_path+self._g_fname_ext_model, 'r') as json_file:
        #     model = keras.models.model_from_json(json_file.read())
        # model.load_weights(model_path+self._g_fname_ext_model_weights)
        model = keras.models.load_model(model_path+self._g_fname_ext_model_keras)
        self._compile_train_model(model)

        print('Loading training history...')
        history = pd.read_csv(history_path, sep=',', engine='python')

        plt.figure()
        plt.plot(history['epoch'], history['accuracy'])
        plt.plot(history['epoch'], history['val_accuracy'])
        plt.title('model accuracy')
        plt.ylabel('accuracy')
        plt.xlabel('epoch')
        plt.legend(['train', 'validation'], loc='upper left')
        plt.show()

        plt.figure()
        plt.plot(history['epoch'], history['loss'])
        plt.plot(history['epoch'], history['val_loss'])
        plt.title('model loss')
        plt.ylabel('loss')
        plt.xlabel('epoch')
        plt.legend(['train', 'validation'], loc='upper left')
        plt.show()

        X_train, Y_train = self._load_training_data(output_dir)
        print('Evaluating model on train data...')
        score = model.evaluate(X_train, Y_train, verbose=0)
        print("%s: %.2f%%" % ('accuracy', score[1]*100))

    def test(self, output_dir, model_fname):
        model_path = os.path.join(output_dir, model_fname)
        history_path = model_path+self._g_fname_ext_model_history

        print('Loading model...')
        model = keras.models.load_model(model_path+self._g_fname_ext_model_keras)
        self._compile_train_model(model)

        X_test, Y_test = self._load_test_data(output_dir)
        print('Evaluating model on test data...')
        score = model.evaluate(X_test, Y_test, verbose=0)
        print("%s: %.2f%%" % ('accuracy', score[1]*100))

        print('Computing confusion matrix on test data...')
        Y_test_pred = model.predict(X_test)
        Y_test_pred = np.argmax(Y_test_pred, axis=1)
        Y_test = np.argmax(Y_test, axis=1)
        
        Y_test_pred = [self._g_emotion_labels[y] for y in Y_test_pred]
        Y_test = [self._g_emotion_labels[y] for y in Y_test]
        confusion_matrix = sklearn.metrics.confusion_matrix(Y_test, Y_test_pred, labels=self._g_emotion_labels)
        print('Confusion matrix:\n', confusion_matrix)
        # accuracy = sklearn.metrics.accuracy_score(Y_test, Y_test_pred)
        # print('Accuracy: {:.2f}%'.format(100*accuracy))
        self._plot_confusion_matrix(confusion_matrix, self._g_emotion_labels, normalize=False)
        self._plot_confusion_matrix(confusion_matrix, self._g_emotion_labels, normalize=True)

class MyKerasFaceAnalyzer(KerasFaceAnalyzerBase):
    def _build_train_model(self):
        if keras.backend.image_data_format() == 'channels_last':
            input_shape=(self._img_dim[0], self._img_dim[1], 1)
        elif keras.backend.image_data_format() == 'channels_first':
            input_shape=(1, self._img_dim[0], self._img_dim[1])
        
        model = keras.models.Sequential([keras.Input(shape=input_shape)])
        model.add(keras.layers.Flatten())   # fix: without Flatten the Dense output is (64,64,7) instead of (7,)
        model.add(keras.layers.Dense(len(self._g_emotion_labels), activation='softmax'))
        
        return model

    def _compile_train_model(self, model):
        model.compile(loss='categorical_crossentropy', optimizer='adadelta', metrics=['accuracy'])



# =====================================================================================================
#  Exercise 4 - my own classifiers
# =====================================================================================================
#
# Problems found in the provided pipeline (and how they are fixed below):
#   1. main() instantiates the abstract base class -> NotImplementedError. Fixed: --model option.
#   2. Sample class: Dense applied to a (64,64,1) image gives a (64,64,7) output. Fixed: Flatten.
#   3. The augmentation model built by _build_data_generator() is never used by fit(). Fixed: the
#      augmentation layers are now part of the network (active only during training).
#   4. train_test_split is random over images: the same person (and the neutral/apex frames of the
#      same sequence) end up both in train and test -> optimistic scores. Fixed: subject-independent
#      split (StratifiedGroupKFold on subject id) for test AND validation sets.
#   5. MinMaxScaler is fitted on all images before the split (test data leaks into preprocessing).
#      Fixed: per-image min-max normalisation (no statistics shared between images).
#   6. Strong class imbalance (Neutral = 66% of the samples, Fear = 2.8%). Fixed: class weights
#      ("balanced") in the loss + balanced accuracy / macro-F1 / per-class recall as metrics,
#      model selection on validation loss (weighted) with early stopping.
#
class SubjectAwareFaceAnalyzer(KerasFaceAnalyzerBase):
    """Data handling shared by my models: subject-independent splits, class weights, augmentation."""

    _n_channels = 1
    _crop_margin = 0.10        # enlarge the landmark bounding box by 10% on each side
    _batch_size = 32
    _test_folds = 3            # 1 fold out of 3 (~33% of the subjects) for the test set
    _val_folds = 5             # 1 fold out of 5 of the training subjects for validation
    _seed = 42
    _patience = 40

    def __init__(self):
        super().__init__()
        self._img_dim = (64, 64)
        self._G_train_fname = 'G_train.npy'
        self._G_test_fname = 'G_test.npy'
        self.fig_dir = None

    # ------------------------------------------------------------------ data
    @property
    def labels(self):
        return self._g_emotion_labels

    def _target(self, subject_id, emotion_label):
        """Class index of a sample (None = discard the sample)."""
        return self._g_emotion_map.get(emotion_label)

    def _load_samples(self, input_dir):
        search_pattern = os.path.join(input_dir, 'S[0-9][0-9][0-9]_[0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_landmarks.txt')
        files = sorted(glob.glob(search_pattern))
        assert len(files) > 0, 'No file found in input directory'
        X, y, groups, L = [], [], [], []
        for path in files:
            img, landmarks, _, emotion_label = self._load_ck_sample(path)
            subject_id = int(re.findall(r'S(\d+)_', os.path.basename(path))[0])
            target = self._target(subject_id, emotion_label)
            if target is None:
                continue
            x_min, y_min = landmarks.min(axis=0)
            x_max, y_max = landmarks.max(axis=0)
            mx, my = self._crop_margin * (x_max - x_min), self._crop_margin * (y_max - y_min)
            x0, x1 = int(max(0, x_min - mx)), int(min(img.shape[1], x_max + mx))
            y0, y1 = int(max(0, y_min - my)), int(min(img.shape[0], y_max + my))
            crop = cv2.resize(img[y0:y1, x0:x1], self._img_dim, interpolation=cv2.INTER_AREA)
            crop = (crop - crop.min()) / max(crop.max() - crop.min(), 1e-6)   # per-image normalisation
            crop = np.repeat(crop[..., None], self._n_channels, axis=-1).astype('float32')
            X.append(crop)
            y.append(target)
            groups.append(subject_id)
            L.append(self._normalise_landmarks(landmarks))
        self._landmarks = np.array(L, dtype='float32')     # used by the hybrid model only
        return np.array(X), np.array(y), np.array(groups)

    @staticmethod
    def _normalise_landmarks(landmarks):
        """68 (x, y) points -> translation- and scale-free vector of 136 values (centroid 0, RMS radius 1)."""
        p = np.asarray(landmarks, dtype='float32')
        p = p - p.mean(axis=0)
        return (p / np.sqrt((p ** 2).sum(axis=1).mean())).ravel()

    def _inputs(self, X, idx):
        """Network input(s) for the samples idx (the hybrid model adds the landmarks)."""
        return X[idx]

    def _print_balance(self, y, title):
        counts = np.bincount(y, minlength=len(self.labels))
        print(title + ' ' + ', '.join('{}: {} ({:.1f}%)'.format(l, c, 100 * c / len(y)) for l, c in zip(self.labels, counts)))

    def _group_split(self, y, groups, n_folds):
        sgkf = sklearn.model_selection.StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=self._seed)
        train_idx, test_idx = next(sgkf.split(np.zeros(len(y)), y, groups))
        return train_idx, test_idx

    def prepare_data(self, input_dir, output_dir, split='subject'):
        print('Loading data...')
        X, y, groups = self._load_samples(input_dir)
        print('Found {} samples from {} subjects, X: {}'.format(len(X), len(np.unique(groups)), X.shape))
        self._print_balance(y, 'All:')
        if split == 'subject':
            train_idx, test_idx = self._group_split(y, groups, self._test_folds)
            assert not set(groups[train_idx]) & set(groups[test_idx])
        else:
            train_idx, test_idx = sklearn.model_selection.train_test_split(
                np.arange(len(y)), test_size=1 / self._test_folds, stratify=y, random_state=self._seed)
        print('Split "{}": train {} samples / test {} samples'.format(split, len(train_idx), len(test_idx)))
        self._print_balance(y[train_idx], 'Train:')
        self._print_balance(y[test_idx], 'Test:')
        n = len(self.labels)
        for arr, fn in ((X[train_idx], self._X_train_fname), (keras.utils.to_categorical(y[train_idx], n), self._Y_train_fname),
                        (X[test_idx], self._X_test_fname), (keras.utils.to_categorical(y[test_idx], n), self._Y_test_fname),
                        (groups[train_idx], self._G_train_fname), (groups[test_idx], self._G_test_fname)):
            np.save(os.path.join(output_dir, fn), arr)

    # ------------------------------------------------------------------ model helpers
    def _input_shape(self):
        return (self._img_dim[0], self._img_dim[1], self._n_channels)

    _flip = True

    def _augmentation(self):
        # Small geometric/photometric changes that keep the expression (and the gender) unchanged.
        flip = [keras.layers.RandomFlip('horizontal')] if self._flip else []
        return keras.Sequential(flip + [
            # (a stronger augmentation - rotation 11 deg, translation 8%, contrast/brightness 20% - slowed
            #  learning down too much on this small dataset)
            keras.layers.RandomRotation(0.02),            # +/- ~7 degrees
            keras.layers.RandomTranslation(0.05, 0.05),
            keras.layers.RandomZoom(0.05),
            keras.layers.RandomContrast(0.1),
        ], name='augmentation')

    def _class_weights(self, y):
        present = np.unique(y)
        w = sklearn.utils.class_weight.compute_class_weight('balanced', classes=present, y=y)
        return {int(c): float(v) for c, v in zip(present, w)}

    def _callbacks(self, history_path, append=False):
        return [keras.callbacks.EarlyStopping(monitor='val_loss', patience=self._patience, restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=12, min_lr=1e-6),
                keras.callbacks.CSVLogger(history_path, separator=',', append=append)]

    def _fit_model(self, model, X_tr, Y_tr, X_va, Y_va, epochs, history_path):
        class_weight = self._class_weights(np.argmax(Y_tr, axis=1))
        print('Class weights:', {self.labels[k]: round(v, 2) for k, v in class_weight.items()})
        model.fit(X_tr, Y_tr, validation_data=(X_va, Y_va), epochs=epochs, batch_size=self._batch_size,
                  class_weight=class_weight, shuffle=True, verbose=2, callbacks=self._callbacks(history_path))

    def _new_model(self):
        keras.backend.clear_session()
        keras.utils.set_random_seed(self._seed)
        model = self._build_train_model()
        self._compile_train_model(model)
        return model

    # ------------------------------------------------------------------ train / evaluate
    def train(self, output_dir, model_fname, epochs=150):
        X, Y = self._load_training_data(output_dir)
        G = np.load(os.path.join(output_dir, self._G_train_fname))
        tr, va = self._group_split(np.argmax(Y, axis=1), G, self._val_folds)
        print('Train/validation (subject-independent): {} / {} samples'.format(len(tr), len(va)))
        model = self._new_model()
        model.summary()
        model_path = os.path.join(output_dir, model_fname)
        self._fit_model(model, X[tr], Y[tr], X[va], Y[va], epochs, model_path + self._g_fname_ext_model_history)
        print('Saving model...')
        model.save(model_path + self._g_fname_ext_model_keras)

    def _savefig(self, name):
        if self.fig_dir is not None:
            os.makedirs(self.fig_dir, exist_ok=True)
            path = os.path.join(self.fig_dir, name + '.png')
            plt.savefig(path, dpi=110, bbox_inches='tight')
            print('... figure saved: {}'.format(path))
        plt.close()

    def display_results(self, output_dir, model_fname):
        history = pd.read_csv(os.path.join(output_dir, model_fname) + self._g_fname_ext_model_history)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for a, m in zip(ax, ('accuracy', 'loss')):
            a.plot(history['epoch'], history[m], label='train')
            a.plot(history['epoch'], history['val_' + m], label='validation')
            a.set_title('model ' + m)
            a.set_xlabel('epoch')
            a.legend()
        self._savefig(model_fname + '_history')

    def report(self, y_true, y_pred, title, fig_name=None):
        idx = list(range(len(self.labels)))
        cm = sklearn.metrics.confusion_matrix(y_true, y_pred, labels=idx)
        res = {'accuracy': sklearn.metrics.accuracy_score(y_true, y_pred),
               'balanced_accuracy': sklearn.metrics.balanced_accuracy_score(y_true, y_pred),
               'macro_f1': sklearn.metrics.f1_score(y_true, y_pred, labels=idx, average='macro', zero_division=0)}
        txt = ['=== {} ==='.format(title),
               'accuracy: {accuracy:.2%}   balanced accuracy: {balanced_accuracy:.2%}   macro-F1: {macro_f1:.3f}'.format(**res),
               'Confusion matrix (rows = true, columns = predicted):',
               pd.DataFrame(cm, index=self.labels, columns=self.labels).to_string(),
               sklearn.metrics.classification_report(y_true, y_pred, labels=idx, target_names=self.labels, digits=3, zero_division=0)]
        txt = '\n'.join(txt)
        print(txt)
        if fig_name is not None:
            self._plot_confusion_matrix(cm, self.labels, normalize=False, title=title)
            self._savefig(fig_name + '_cm')
            self._plot_confusion_matrix(cm, self.labels, normalize=True, title=title)
            self._savefig(fig_name + '_cm_normalized')
        return res, txt

    def test(self, output_dir, model_fname):
        model = keras.models.load_model(os.path.join(output_dir, model_fname) + self._g_fname_ext_model_keras)
        X_test, Y_test = self._load_test_data(output_dir)
        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
        res, txt = self.report(np.argmax(Y_test, axis=1), y_pred, '{} - test set'.format(model_fname), fig_name=model_fname + '_test')
        with open(os.path.join(output_dir, model_fname + '_test_report.txt'), 'w', encoding='utf8') as f:
            f.write(txt)
        return res

    def cross_validate(self, input_dir, output_dir, model_fname, n_splits=5, epochs=150):
        """Subject-independent k-fold cross-validation: every sample is tested exactly once."""
        X, y, groups = self._load_samples(input_dir)
        self._print_balance(y, 'All:')
        Y = keras.utils.to_categorical(y, len(self.labels))
        y_pred = np.full_like(y, -1)
        proba = np.zeros((len(y), len(self.labels)), dtype='float32')
        sgkf = sklearn.model_selection.StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=self._seed)
        for k, (train_idx, test_idx) in enumerate(sgkf.split(X, y, groups)):
            print('\n##### Fold {}/{}: train {} / test {} samples'.format(k + 1, n_splits, len(train_idx), len(test_idx)))
            tr, va = self._group_split(y[train_idx], groups[train_idx], self._val_folds)
            tr, va = train_idx[tr], train_idx[va]
            model = self._new_model()
            hist = os.path.join(output_dir, '{}_fold{}{}'.format(model_fname, k, self._g_fname_ext_model_history))
            self._fit_model(model, self._inputs(X, tr), Y[tr], self._inputs(X, va), Y[va], epochs, hist)
            proba[test_idx] = model.predict(self._inputs(X, test_idx), verbose=0)
            y_pred[test_idx] = np.argmax(proba[test_idx], axis=1)
            fold_acc = np.mean(y_pred[test_idx] == y[test_idx])
            print('Fold {} accuracy: {:.2%}'.format(k + 1, fold_acc))
        res, txt = self.report(y, y_pred, '{} - subject-independent {}-fold CV'.format(model_fname, n_splits), fig_name=model_fname + '_cv')
        with open(os.path.join(output_dir, model_fname + '_cv_report.txt'), 'w', encoding='utf8') as f:
            f.write(txt)
        np.save(os.path.join(output_dir, model_fname + '_cv_predictions.npy'), np.stack([y, y_pred, groups]))
        np.save(os.path.join(output_dir, model_fname + '_cv_proba.npy'), proba)      # for the ensemble
        return res


class CnnFaceAnalyzer(SubjectAwareFaceAnalyzer):
    """Small VGG-like CNN trained from scratch (64x64 grayscale).

    3 blocks [Conv3x3-BN-ReLU x2, MaxPool, Dropout] (32/64/128 filters) + Conv 256 + global average
    pooling + Dense 128 + softmax. ~0.6M parameters only: the dataset is tiny (~600 training images),
    so BatchNorm, Dropout, L2, label smoothing and on-the-fly augmentation fight over-fitting.
    BatchNorm momentum is lowered to 0.9 (default 0.99): with only ~16 batches per epoch the moving
    mean/variance lagged far behind the weights and the validation accuracy stayed at ~5% for dozens
    of epochs (the network predicted a single class in inference mode).
    """

    def _conv_trunk(self, x, reg):
        for filters in (32, 64, 128):
            for _ in range(2):
                x = keras.layers.Conv2D(filters, 3, padding='same', use_bias=False, kernel_regularizer=reg)(x)
                x = keras.layers.BatchNormalization(momentum=0.9)(x)
                x = keras.layers.ReLU()(x)
            x = keras.layers.MaxPooling2D()(x)
            x = keras.layers.Dropout(0.25)(x)
        x = keras.layers.Conv2D(256, 3, padding='same', use_bias=False, kernel_regularizer=reg)(x)
        x = keras.layers.BatchNormalization(momentum=0.9)(x)
        x = keras.layers.ReLU()(x)
        return keras.layers.GlobalAveragePooling2D()(x)

    def _head(self, x, reg):
        x = keras.layers.Dropout(0.5)(x)
        x = keras.layers.Dense(128, activation='relu', kernel_regularizer=reg)(x)
        x = keras.layers.Dropout(0.5)(x)
        return keras.layers.Dense(len(self.labels), activation='softmax')(x)

    def _build_train_model(self):
        reg = keras.regularizers.l2(1e-4)
        inputs = keras.Input(shape=self._input_shape())
        x = self._conv_trunk(self._augmentation()(inputs), reg)
        return keras.Model(inputs, self._head(x, reg), name='cnn_scratch')

    def _compile_train_model(self, model):
        model.compile(optimizer=keras.optimizers.Adam(1e-3),
                      loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
                      metrics=['accuracy'])


class TransferFaceAnalyzer(SubjectAwareFaceAnalyzer):
    """Transfer learning from MobileNetV2 pre-trained on ImageNet (128x128, grey replicated to RGB).

    Phase 1: frozen backbone, only the new softmax head is trained (lr 1e-3).
    Phase 2: fine-tuning of the last blocks of the backbone with a small learning rate (1e-5);
             BatchNorm layers stay in inference mode so the ImageNet statistics are kept.
    """

    _n_channels = 3
    _head_epochs = 40
    _n_trainable_backbone_layers = 100   # 50 -> 100: +1.6 pt balanced accuracy

    def __init__(self):
        super().__init__()
        self._img_dim = (128, 128)          # 96 -> 128: +3 pt accuracy, +8 pt balanced accuracy
        self._backbone = None

    _model_name = 'mobilenetv2_transfer'

    def _make_backbone(self):
        return keras.applications.MobileNetV2(input_shape=self._input_shape(), include_top=False,
                                              weights='imagenet', alpha=1.0)

    def _pool(self, x):
        return keras.layers.GlobalAveragePooling2D()(x)

    def _rescale(self, x):
        return keras.layers.Rescaling(2.0, offset=-1.0)(x)     # [0,1] -> [-1,1] (MobileNetV2, Xception, ViT)

    def _build_train_model(self):
        self._backbone = self._make_backbone()
        self._backbone.trainable = False
        inputs = keras.Input(shape=self._input_shape())
        x = self._augmentation()(inputs)
        x = self._rescale(x)
        x = self._backbone(x, training=False)
        x = self._pool(x)
        x = keras.layers.Dropout(0.3)(x)
        outputs = keras.layers.Dense(len(self.labels), activation='softmax')(x)
        return keras.Model(inputs, outputs, name=self._model_name)

    def _compile_train_model(self, model, lr=1e-3):
        model.compile(optimizer=keras.optimizers.Adam(lr),
                      loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
                      metrics=['accuracy'])

    _finetune_lr = 3e-5

    def _unfreeze_backbone(self):
        """Phase 2: unfreeze the last layers of the backbone, BatchNorm layers stay frozen."""
        print('--- Phase 2: fine-tuning the last {} backbone layers'.format(self._n_trainable_backbone_layers))
        self._backbone.trainable = True
        for layer in self._backbone.layers[:-self._n_trainable_backbone_layers]:
            layer.trainable = False
        for layer in self._backbone.layers:
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False

    def _fit_model(self, model, X_tr, Y_tr, X_va, Y_va, epochs, history_path):
        class_weight = self._class_weights(np.argmax(Y_tr, axis=1))
        print('Class weights:', {self.labels[k]: round(v, 2) for k, v in class_weight.items()})
        print('--- Phase 1: training the classification head (backbone frozen)')
        h1 = model.fit(X_tr, Y_tr, validation_data=(X_va, Y_va), epochs=min(self._head_epochs, epochs),
                       batch_size=self._batch_size, class_weight=class_weight, verbose=2,
                       callbacks=self._callbacks(history_path))
        self._unfreeze_backbone()
        self._compile_train_model(model, lr=self._finetune_lr)
        start = len(h1.history['loss'])
        model.fit(X_tr, Y_tr, validation_data=(X_va, Y_va), initial_epoch=start, epochs=start + epochs,
                  batch_size=self._batch_size, class_weight=class_weight, verbose=2,
                  callbacks=self._callbacks(history_path, append=True))


class XceptionFaceAnalyzer(TransferFaceAnalyzer):
    """Transfer learning from Xception (ImageNet, 224x224, depthwise-separable CNN, 20.9M parameters).

    Same two-phase schedule as MobileNetV2; phase 2 fine-tunes the last ~3 middle-flow blocks and the
    exit flow. Meant to be run on a GPU (see run_gpu_wsl.sh).
    """
    _model_name = 'xception_transfer'
    _n_trainable_backbone_layers = 40

    def __init__(self):
        super().__init__()
        self._img_dim = (224, 224)

    def _make_backbone(self):
        return keras.applications.Xception(input_shape=self._input_shape(), include_top=False, weights='imagenet')


class ViTFaceAnalyzer(TransferFaceAnalyzer):
    """Vision Transformer ViT-B/16 pre-trained on ImageNet (keras-hub preset), 224x224.

    Not a CNN: the image is cut into 16x16 patches, linearly embedded and processed by 12 self-attention
    blocks. Included as a comparison point. Phase 1: frozen encoder, linear head on the mean of the
    output tokens; phase 2: the whole encoder is fine-tuned with a small learning rate (no BatchNorm).
    """
    _model_name = 'vit_transfer'
    _preset = 'vit_base_patch16_224_imagenet'
    _finetune_lr = 1e-5
    _head_epochs = 30
    _batch_size = 16      # 32 runs out of memory (16 GB) when the whole encoder is fine-tuned

    def __init__(self):
        super().__init__()
        self._img_dim = (224, 224)

    def _make_backbone(self):
        import keras_hub
        return keras_hub.models.ViTBackbone.from_preset(self._preset)

    def _pool(self, x):
        return keras.layers.GlobalAveragePooling1D()(x)   # mean of the 197 output tokens

    def _unfreeze_backbone(self):
        print('--- Phase 2: fine-tuning the whole ViT encoder (lr {})'.format(self._finetune_lr))
        self._backbone.trainable = True


class ConvNeXtFaceAnalyzer(TransferFaceAnalyzer):
    """Transfer learning from ConvNeXt-Tiny (ImageNet, 224x224, 28M parameters).

    A "modernised" CNN that borrows design choices from vision transformers (7x7 depthwise kernels,
    LayerNorm instead of BatchNorm, GELU, inverted bottlenecks). Phase 2 fine-tunes the last stage.
    """
    _model_name = 'convnext_tiny_transfer'
    _n_trainable_backbone_layers = 50
    _finetune_lr = 2e-5

    def __init__(self):
        super().__init__()
        self._img_dim = (224, 224)

    def _make_backbone(self):
        return keras.applications.ConvNeXtTiny(input_shape=self._input_shape(), include_top=False,
                                               weights='imagenet', include_preprocessing=True)

    def _rescale(self, x):
        return keras.layers.Rescaling(255.0)(x)                # the model normalises [0,255] inputs itself


class HybridLandmarkAnalyzer(CnnFaceAnalyzer):
    """Scratch CNN + the 68 facial landmarks as a second input (cross-validation only: --cv 5).

    The AAM baseline wins because it is given the manually annotated landmarks; this model gives the
    same geometric information to the CNN. Landmarks are made translation- and scale-free
    (_normalise_landmarks), go through a small MLP (with Gaussian noise as augmentation) and are
    concatenated with the image features before the classifier. Horizontal flip is disabled because
    a flipped image would no longer match its landmarks.
    """
    _flip = False

    def _inputs(self, X, idx):
        return [X[idx], self._landmarks[idx]]

    def _build_train_model(self):
        reg = keras.regularizers.l2(1e-4)
        img_in = keras.Input(shape=self._input_shape(), name='image')
        lm_in = keras.Input(shape=(136,), name='landmarks')
        x = self._conv_trunk(self._augmentation()(img_in), reg)
        l = keras.layers.GaussianNoise(0.02)(lm_in)
        l = keras.layers.Dense(128, activation='relu', kernel_regularizer=reg)(l)
        l = keras.layers.Dropout(0.3)(l)
        l = keras.layers.Dense(64, activation='relu', kernel_regularizer=reg)(l)
        x = keras.layers.Concatenate()([x, l])
        return keras.Model([img_in, lm_in], self._head(x, reg), name='cnn_landmarks_hybrid')

    def prepare_data(self, *args, **kwargs):
        sys.exit('The hybrid model is only available with --cv N')


# ----------------------------------------------------------------------------------------------------
#  GPU versions of the two original models (the CPU classes above are left unchanged)
# ----------------------------------------------------------------------------------------------------
class GpuTrainingMixin:
    """GPU training for an existing model class (put it first in the bases).

    - mixed precision: float16 computations on the tensor cores, float32 weights; the softmax output
      layer is rebuilt in float32 for a numerically safe loss; Keras adds dynamic loss scaling itself.
    - tf.data input pipeline (shuffle / batch / prefetch) instead of feeding NumPy arrays every step.
    Architecture, augmentation, class weights, callbacks and the two-phase fine-tuning stay the same.
    """
    _mixed_precision = True

    def _new_model(self):
        keras.backend.clear_session()
        keras.mixed_precision.set_global_policy('mixed_float16' if self._mixed_precision else 'float32')
        keras.utils.set_random_seed(self._seed)
        model = self._build_train_model()
        last = model.layers[-1]               # Dense softmax classifier, rebuilt in float32
        out = keras.layers.Dense(last.units, activation='softmax', dtype='float32', name='predictions')(last.input)
        model = keras.Model(model.inputs, out, name=model.name + '_gpu')
        self._compile_train_model(model)
        return model

    def _dataset(self, X, Y, training):
        import tensorflow as tf
        ds = tf.data.Dataset.from_tensor_slices((X, Y))
        if training:
            ds = ds.shuffle(len(Y), seed=self._seed, reshuffle_each_iteration=True)
        return ds.batch(self._batch_size).prefetch(tf.data.AUTOTUNE)

    def _fit_model(self, model, X_tr, Y_tr, X_va, Y_va, epochs, history_path):
        class_weight = self._class_weights(np.argmax(Y_tr, axis=1))
        print('Class weights:', {self.labels[k]: round(v, 2) for k, v in class_weight.items()})
        train_ds, val_ds = self._dataset(X_tr, Y_tr, True), self._dataset(X_va, Y_va, False)
        fit = dict(validation_data=val_ds, class_weight=class_weight, verbose=2, shuffle=False)  # tf.data shuffles
        if not isinstance(self, TransferFaceAnalyzer):
            model.fit(train_ds, epochs=epochs, callbacks=self._callbacks(history_path), **fit)
            return
        print('--- Phase 1: training the classification head (backbone frozen)')
        h1 = model.fit(train_ds, epochs=min(self._head_epochs, epochs), callbacks=self._callbacks(history_path), **fit)
        self._unfreeze_backbone()
        self._compile_train_model(model, lr=self._finetune_lr)
        start = len(h1.history['loss'])
        model.fit(train_ds, initial_epoch=start, epochs=start + epochs,
                  callbacks=self._callbacks(history_path, append=True), **fit)


class CnnGpuFaceAnalyzer(GpuTrainingMixin, CnnFaceAnalyzer):
    """GPU version of the scratch CNN (same 64x64 architecture and hyper-parameters)."""


class TransferGpuFaceAnalyzer(GpuTrainingMixin, TransferFaceAnalyzer):
    """GPU version of MobileNetV2: also uses the native ImageNet resolution 224x224 (128x128 was a
    compromise for CPU training time)."""

    def __init__(self):
        super().__init__()
        self._img_dim = (224, 224)


ANALYZERS = {'sample': MyKerasFaceAnalyzer, 'cnn': CnnFaceAnalyzer, 'transfer': TransferFaceAnalyzer,
             'xception': XceptionFaceAnalyzer, 'vit': ViTFaceAnalyzer, 'convnext': ConvNeXtFaceAnalyzer,
             'hybrid': HybridLandmarkAnalyzer, 'cnn_gpu': CnnGpuFaceAnalyzer, 'transfer_gpu': TransferGpuFaceAnalyzer}


def run(argv, analyzers, default_model_fname):
    plt.close('all')

    parser = argparse.ArgumentParser(description='CNN facial analysis')
    parser.add_argument('input_dir', help='input directory')
    parser.add_argument('-O', '--output_dir', type=str, default=None, help='output directory')
    parser.add_argument('-M', '--model_fname', type=str, default=None, help='model filename')
    parser.add_argument('-E', '--epochs', type=int, default=1, help='number of epochs (default 1)')
    parser.add_argument('--model', choices=sorted(analyzers), default='cnn', help='classifier to use (default: cnn)')
    parser.add_argument('--split', choices=['subject', 'random'], default='subject',
                        help='train/test split: subject-independent (default) or random over images')
    parser.add_argument('--cv', type=int, default=0, help='run a subject-independent k-fold cross-validation instead')

    if len(argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args(argv[1:])
    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir) if args.output_dir is not None else os.path.curdir
    os.makedirs(output_dir, exist_ok=True)
    model_fname = args.model_fname if args.model_fname is not None else default_model_fname
    epochs = args.epochs

    analyzer = analyzers[args.model]()
    if not isinstance(analyzer, SubjectAwareFaceAnalyzer):
        # provided sample pipeline (random split, MinMaxScaler, no class weights)
        analyzer.prepare_data(input_dir, output_dir)
        analyzer.train(output_dir, model_fname, epochs=epochs)
        analyzer.display_results(output_dir, model_fname)
        analyzer.test(output_dir, model_fname)
        plt.show()
        return

    analyzer.fig_dir = os.path.join(output_dir, 'figures')
    if args.cv > 1:
        analyzer.cross_validate(input_dir, output_dir, model_fname, n_splits=args.cv, epochs=epochs)
    else:
        analyzer.prepare_data(input_dir, output_dir, split=args.split)
        analyzer.train(output_dir, model_fname, epochs=epochs)
        analyzer.display_results(output_dir, model_fname)
        analyzer.test(output_dir, model_fname)


def main(argv):
    run(argv, ANALYZERS, 'cnn_face_emotion.model')


if __name__ == '__main__':
    main(sys.argv)
