# BC4.04b Machine Learning & Deep Learning: Facial expression and gender recognition on Cohn-Kanade

All numbers below come from the logs in `results/`.
* `bash run_all.sh` reproduces the first part of the work (AAM, sample model, single splits; CPU, about 3 h).
* `bash run_gpu_wsl.sh` runs every 5-fold cross-validation on the GPU in WSL and the ensembles (about 5 h).
* `run_neutral_apex.sh` and `run_dinov2_wsl.sh` run the two extra experiments (section "Extra experiments").

---

## Exercise 2: Software configuration

The environment is kept **separate from the system Python**. Nothing is installed globally and PATH is not modified.

| What | Where |
|---|---|
| `uv` 0.14 (standalone binary) | `Worksheet/.tools/uv/` |
| Python 3.12.16, managed by uv | `Worksheet/.tools/python/` |
| uv download cache | `Worksheet/.tools/uv-cache/` |
| Keras pretrained weights (`KERAS_HOME`) | `Worksheet/.tools/keras/` |
| Project virtual env (TF 2.22.1, Keras 3.16, OpenCV 5.1, scikit-learn 1.9, Orange 3) | `Worksheet/code/.venv/` |

`Worksheet/env.sh` sets these variables. Usage from Git Bash:

```bash
cd Worksheet && source env.sh && cd code
uv sync                                   # (already done)
uv run python shape.py ../cohn-kanade-organised
uv run orange-canvas                      # Orange GUI
```

To remove everything, delete `Worksheet/.tools` and `Worksheet/code/.venv`.

**Fix needed:** with no `uv.lock`, uv picked **NumPy 2.6**, and `import tensorflow` then crashes (`AttributeError: ... '_tf_api_names'`). `pyproject.toml` now pins `numpy>=2.1,<2.6`. The pyproject says it was tested with NumPy 2.5.

TensorFlow ≥ 2.11 has no GPU support on native Windows, so the first runs used the CPU (28 threads).

### GPU environment (WSL2)

The larger models (Xception, ConvNeXt, ViT, DINOv2) and all final cross-validations ran on an **RTX 5060 Ti (16 GB)** inside WSL2 (Ubuntu 24.04). This environment is also isolated: everything lives in `~/aam-cnn-gpu` (uv binary, uv-managed Python 3.12, uv cache, venv, Keras and Kaggle-hub weight caches). No sudo, no change to PATH or `.bashrc`; `rm -rf ~/aam-cnn-gpu` removes it.

| Script | What it does |
|---|---|
| `setup_gpu_wsl.sh` | installs uv + Python 3.12 + `tensorflow[and-cuda]` 2.22.1, Keras 3.16, keras-hub 0.34, scikit-learn, OpenCV (headless) into `~/aam-cnn-gpu` |
| `run_gpu_wsl.sh [job ...]` | runs the CV jobs one after the other, each with its own log in `results/`, then `ensemble.py` |

The data and code stay on the Windows drive (`/mnt/e/...`); only the environment is inside WSL.

---

## Exercise 3: AAM + SVM baseline

### Pipeline

| Step | Command | Output |
|---|---|---|
| Read and display one annotated shape | `shape.py ../cohn-kanade-organised` | `results/figures/ex3_shape_01.png` |
| Procrustes alignment of the 920 shapes | `shape_list.py ../cohn-kanade-organised` | `ex3_shapelist_0{1,2}.png` (unaligned / aligned) |
| Build the AAM (PCA at 98% variance) | `aam_pca_train.py ../cohn-kanade-organised -O ../results/cohn-kanade-organised-aam.model` | **32 shape + 155 texture** components |
| Model display and reconstruction tests | `aam_pca_test.py <model> --input_dir ../cohn-kanade-organised` | `ex3_aamtest_0{1..6}.png` |
| Interactive viewer (PyQt6) | `aam_model_viewer.py <model>` | GUI |
| Project every sample, write the Orange file | `aam_orange_data_builder.py <model> cohn-kanade-organised-aam.tab --input_dir ../cohn-kanade-organised` | 920 rows × 187 features |
| Evaluate (headless copy of the `.ows` workflow) | `aam_orange_evaluate.py cohn-kanade-organised-aam.tab` | `results/ex3_aam_svm_results.txt` |

The `.tab` file has the name the `.ows` workflow expects (`cohn-kanade-organised-aam.tab`, next to the `.ows`). Opening `cohn-kanade-organised-aam-emotion.ows` in `uv run orange-canvas` therefore loads it directly.

### Bugs fixed

* `aam_model_viewer.py`: `Qt.WaitCursor` → `Qt.CursorShape.WaitCursor`. PyQt6 uses scoped enums, so the Reset button crashed.
* `aam_orange_data_builder.py`: added an `--input_dir` option. Image paths are stored as absolute paths in the model, so the script crashed once the data had moved. A missing emotion label (`None`) also crashed the string concatenation.
* `shape_list.py`: `loadImg` called `os.path.join(None, …)` when no data dir was set.

### Workflow settings (decoded from the `.ows` file)

The workflow is: File → Select Rows (`emotion is not ???`, which removes the 18 *Contempt* samples) → Select Columns (class = emotion, *subject* not used) → **SVM** (linear kernel, C = 1, iteration limit 100) → Test & Score (**stratified 2-fold CV**) → Confusion Matrix.

### Results (902 samples, 7 classes)

The data is very unbalanced: **Neutral 593 (66%)**, Surprise 83, Happiness 69, Disgust 59, Anger 45, Sadness 28, Fear 25.

| Protocol | Accuracy | Balanced acc. | Macro-F1 |
|---|---|---|---|
| Workflow settings: stratified 2-fold CV | 93.35% | 78.18% | 0.833 |
| Stratified 10-fold CV | 96.12% | 88.13% | 0.913 |
| **Subject-independent 5-fold CV** (same folds as the CNN) | **96.01%** | **89.33%** | **0.916** |

Confusion matrix of the workflow setting (rows = true class, columns = predicted). Recall is lowest for **Sadness (46%)** and **Fear (56%)**, which are mostly predicted as *Neutral*:

```
          Anger Disgu  Fear Happi Neutr Sadne Surpr  recall
    Anger    34     0     0     0     9     2     0  76%
  Disgust     1    49     0     0     9     0     0  83%
     Fear     1     1    14     2     6     0     1  56%
Happiness     0     0     3    64     2     0     0  93%
  Neutral     0     0     0     0   590     2     1  99%
  Sadness     2     0     0     0    13    13     0  46%
 Surprise     0     0     0     0     5     0    78  94%
```

**Why this baseline is strong.** The AAM shape parameters come from the **manually annotated 68 landmarks**. Expression is mostly a change of geometry (open mouth, raised brows), so the classifier receives expert-level information. The CNN only sees pixels: landmarks are used just to crop the face. Also, the AAM PCA was fit on all 920 images. This is unsupervised, but it is still slight leakage.

---

## Exercise 4: CNN-based facial expression recognition

### Problems in the provided `cnn_emotion.py`

1. `main()` creates the abstract `KerasFaceAnalyzerBase`, which raises `NotImplementedError`. Fixed with a `--model` option (`sample`, `cnn`, `transfer`, `xception`, `convnext`, `vit`, `hybrid`, `cnn_gpu`, `transfer_gpu`).
2. Sample class: `Dense` applied to a `(64,64,1)` tensor gives a `(64,64,7)` output. Fixed by adding `Flatten`.
3. The augmentation pipeline built in `_build_data_generator()` is **never used** by `fit()`. Fixed: augmentation layers are now part of the network and are active only during training.
4. `train_test_split` over **images**: the same person, often the neutral and apex frames of the same sequence, ends up in both train and test. Fixed with a **subject-independent** split (`StratifiedGroupKFold` on the subject id) for test **and** validation.
5. `MinMaxScaler` is fitted on all images before the split, so test data leaks into preprocessing. Fixed with per-image min-max normalisation.
6. **Class imbalance.** With the provided sample model (run for 30 epochs), the network predicts *Neutral* for every image: 69.4% accuracy, 0% recall for the six expressions (`results/ex4_sample.log`). Fixed with `class_weight='balanced'` in the loss (Neutral 0.22 … Fear 5.3), and by reporting **balanced accuracy, macro-F1 and per-class recall**, not only accuracy.

### My models (`cnn_emotion.py`)

The common data part, `SubjectAwareFaceAnalyzer`, does the following:
* crop = landmark bounding box + 10% margin, resized with `INTER_AREA`, then per-image normalisation;
* subject-independent splits: 1/3 of the subjects for test, 1/5 of the training subjects for validation;
* augmentation: horizontal flip, rotation ±7°, translation 5%, zoom 5%, contrast 10%;
* Adam, categorical cross-entropy with label smoothing 0.05, class weights, early stopping on `val_loss` (best weights restored), ReduceLROnPlateau.

**A. `CnnFaceAnalyzer`: small VGG-style CNN trained from scratch** (64×64 grey, 0.62 M parameters)
`[Conv3×3-BN-ReLU ×2 → MaxPool → Dropout 0.25] × 3 (32/64/128)` → Conv 256 → GlobalAvgPool → Dropout 0.5 → Dense 128 (L2) → Dropout 0.5 → softmax 7.

*Lesson learned:* the first version used the default BatchNorm momentum (0.99) and stronger augmentation. Validation accuracy stayed at **5%** for about 40 epochs, because the network predicted a single class in inference mode. With only about 16 batches per epoch, the BN moving mean and variance lagged far behind the weights, and early stopping then kept a useless model (test balanced accuracy 13%). Setting **momentum = 0.9** and using milder augmentation fixed it (training curves in `results/ex4_cnn/figures/`).

**B. `TransferFaceAnalyzer`: MobileNetV2 pre-trained on ImageNet** (grey copied to 3 channels, 2.3 M parameters)
* Phase 1: frozen backbone; only the softmax head is trained (lr 1e-3, up to 40 epochs).
* Phase 2: fine-tune the last 100 backbone layers with lr 3e-5. BatchNorm layers stay frozen, in inference mode.
* Tuning on the single split (CPU): 96 px / 50 layers gave 90.4% accuracy and 69.7% balanced accuracy, 128 px raised this to 93.7% / 77.4%, and 128 px with 100 layers gave 93.4% / 79.0%. On the GPU the native ImageNet resolution **224 px** is affordable and is used for the final runs.

The other models reuse the same data handling and the same two-phase schedule (they are subclasses of `TransferFaceAnalyzer` or `CnnFaceAnalyzer`; all run on the GPU):

| Class (`--model`) | Backbone | Input | Fine-tuned in phase 2 | Notes |
|---|---|---|---|---|
| C. `XceptionFaceAnalyzer` (`xception`) | Xception, ImageNet, 20.9 M | 224×224 | last 40 layers, lr 3e-5 | depthwise-separable CNN |
| D. `ConvNeXtFaceAnalyzer` (`convnext`) | ConvNeXt-Tiny, ImageNet, 28 M | 224×224 | last 50 layers (last stage), lr 2e-5 | "modernised" CNN: 7×7 depthwise kernels, LayerNorm, GELU |
| E. `ViTFaceAnalyzer` (`vit`) | ViT-B/16, ImageNet (keras-hub), 86 M | 224×224 | whole encoder, lr 1e-5, batch 16 | **not a CNN** (self-attention on 16×16 patches): comparison point only |
| F. `HybridLandmarkAnalyzer` (`hybrid`) | scratch CNN of A + landmark MLP | 64×64 + 136 values | trained from scratch | see below |

**F. CNN + landmarks (hybrid).** The AAM wins because it is given the manual landmarks, so this model gives the same geometric information to a CNN. The 68 points are made translation- and scale-free (centroid removed, divided by the RMS radius), pass through a small MLP (Gaussian noise 0.02 → Dense 128 → Dropout 0.3 → Dense 64) and are concatenated with the image features of the CNN trunk before the classifier. Horizontal flip is disabled, because a flipped image would no longer match its landmarks.

**GPU versions of A and B** (`cnn_gpu`, `transfer_gpu`; `GpuTrainingMixin`, the CPU classes are unchanged): mixed precision (float16 compute on the tensor cores, float32 weights and float32 softmax, automatic loss scaling) and a `tf.data` input pipeline. One epoch of A drops from about 9 s (CPU) to about 1.3 s. The final CV numbers of A and B below come from these GPU runs.

### Results

The single test split holds 301 images from about 41 subjects, but only 8 *Fear* and 9 *Sadness* images; a ±1 image change moves per-class recall by more than 10 points. (Single split, CPU: A 91.7% / 79.5%, B 93.4% / 75.5%.) The **5-fold subject-independent CV**, where every image is tested exactly once and all models share the same folds, is the number to compare:

| Model (5-fold subject-independent CV, 902 images) | Accuracy | Balanced acc. | Macro-F1 |
|---|---|---|---|
| Sample model (lecturer, random split, single test) | 69.4% | 14.3% | – |
| **AAM + linear SVM (baseline, manual landmarks)** | **96.0%** | **89.3%** | **0.916** |
| A. CNN from scratch (64 px) | 89.3% | 84.5% | 0.804 |
| B. MobileNetV2 (224 px) | 94.6% | 82.8% | 0.854 |
| C. Xception | 93.2% | 79.2% | 0.820 |
| D. ConvNeXt-Tiny | 94.0% | 82.7% | 0.857 |
| E. ViT-B/16 *(not a CNN)* | 95.6% | 86.4% | 0.890 |
| F. CNN + landmarks | 90.7% | 81.8% | 0.816 |
| DINOv2-B linear probe *(frozen ViT, see extra experiments)* | 91.5% | 84.8% | 0.819 |
| **Ensemble A + B** (soft voting) | **95.8%** | **89.1%** | **0.905** |
| Ensemble B + C + D (pretrained CNNs) | 95.8% | 85.4% | 0.895 |
| Ensemble A–E (all image models) | 96.8% | 89.4% | 0.926 |
| Ensemble A–F | 96.6% | 88.5% | 0.921 |
| **Ensemble A–F + DINOv2** | **97.0%** | **90.0%** | **0.931** |

(First CPU runs, 128 px MobileNetV2: A 89.5% / 85.3%, B 93.0% / 78.0%; the GPU rerun of A is within 1 point, B gains 4.8 points of balanced accuracy from the 224 px input.)

Per-class recall (5-fold CV):

| Model | Neutral | Anger | Disgust | Fear | Happiness | Sadness | Surprise |
|---|---|---|---|---|---|---|---|
| AAM + SVM | 99 | 84 | 88 | 84 | 99 | 75 | 96 |
| A. CNN scratch | 90 | 80 | 85 | 72 | 94 | 75 | 95 |
| B. MobileNetV2 | 99 | 76 | 90 | 64 | 96 | 57 | 99 |
| C. Xception | 98 | 71 | 88 | 44 | 96 | 61 | 96 |
| D. ConvNeXt-Tiny | 98 | 80 | 85 | 52 | 96 | 71 | 96 |
| E. ViT-B/16 | 99 | 76 | 93 | 72 | 99 | 68 | 99 |
| F. CNN + landmarks | 94 | 82 | 85 | 72 | 88 | 54 | 98 |
| DINOv2-B probe | 94 | 73 | 88 | 84 | 97 | 61 | 96 |
| **Ensemble A + B** | 98 | **89** | 90 | 76 | 97 | 75 | 99 |
| Ensemble A–E | 99 | 84 | 93 | 76 | 99 | 75 | 99 |
| Ensemble A–F + DINOv2 | 100 | 78 | 95 | 84 | 100 | 75 | 99 |

Confusion matrix of A (5-fold CV, rows = true class):

```
           Neutral  Anger  Disgust  Fear  Happiness  Sadness  Surprise
Neutral        536     26        5     5          4        7        10
Anger            6     36        0     0          1        2         0
Disgust          1      6       50     0          2        0         0
Fear             1      0        0    18          5        0         1
Happiness        0      1        0     3         65        0         0
Sadness          2      4        0     0          1       21         0
Surprise         2      0        0     1          0        1        79
```

Confusion matrix of B:

```
           Neutral  Anger  Disgust  Fear  Happiness  Sadness  Surprise
Neutral        586      2        2     0          0        2         1
Anger            7     34        2     1          0        0         1
Disgust          3      2       53     0          1        0         0
Fear             2      0        0    16          4        2         1
Happiness        1      0        0     2         66        0         0
Sadness          8      2        1     1          0       16         0
Surprise         1      0        0     0          0        0        82
```

**Ensembles** (`code/ensemble.py`): every model saved its out-of-fold class probabilities, on the same folds and image order, so averaging them gives the out-of-fold prediction of the ensemble without any retraining. The combinations were fixed before looking at their scores, so they are not selected on the test folds.

### Analysis

* Happiness, Surprise and Disgust are recognised almost perfectly by every method. These expressions produce large, distinctive appearance changes (teeth, open mouth, wrinkled nose).
* **Sadness, Fear and Anger** are the hard classes for every method. They are subtle, they are confused with *Neutral* (Sadness, Anger) or with *Happiness* (Fear, stretched lips), and they are the rarest classes (25–45 images from 25–45 subjects).
* **Two behaviours.** The pretrained networks (B, C, D) have the best accuracy (93–95%, Neutral recall 98–99%) but are conservative: rare expressions are often answered *Neutral* (Fear 44–64%, Sadness 57–71%). The scratch CNN gives up some Neutral recall (90%) to recognise the rare classes better (Fear 72%, Sadness 75%), hence the best single-model balanced accuracy among the CNNs (84.5%).
* **Bigger pretrained backbones do not help much.** Xception and ConvNeXt are 10× larger than MobileNetV2 but do not beat it; ConvNeXt only improves Anger and Sadness. With about 600 training images, the bottleneck is the data (and the ImageNet → grey-face domain gap), not the capacity.
* **The hybrid CNN + landmarks (F) does not close the gap** on this 7-class task (balanced 81.8%): it helps Anger and Fear but loses Sadness, whose geometric change from Neutral is small. The landmarks become decisive when the neutral face of the same person is available (extra experiment 1: 94.4%).
* **The ensemble A + B matches the AAM baseline** (95.8% / 89.1% / 0.905 against 96.0% / 89.3% / 0.916) while seeing only pixels at test time. The two models make complementary errors (A: recall on rare classes, B: precision on Neutral), so averaging their probabilities gains 4.6 balanced-accuracy points over the best of the two.
* No single CNN beats the AAM baseline, which is expected: the AAM uses manual landmarks that encode exactly the facial geometry that defines an expression.
* **The ViT-B/16 (E) is the best single image model** (95.6% / 86.4% / 0.890): same conservative profile as the pretrained CNNs (Neutral 99%) but better on Fear (72%) and Disgust (93%). It is not a CNN, so it is a comparison point only, and it still stays below the AAM in balanced accuracy.
* **Larger ensembles pass the AAM only marginally.** All image models (A–E) reach 96.8% / 89.4%; adding the hybrid and the DINOv2 probe gives the best result of the study, **97.0% / 90.0% / 0.931**, 0.7 balanced-accuracy points above the AAM. With 25–45 images in the rare classes, one image is 2–4 recall points, so these differences are within the noise: the fair conclusion is that the pixel-based ensembles *equal* the landmark-based AAM.

---

## Exercise 5: CNN-based gender recognition

`cnn_gender.py` reuses every class of `cnn_emotion.py`. A mixin replaces the 7 expression labels with `['Male','Female']` and defines the target as `_g_ck_genders[subject_id]`. All 920 images are used, including Contempt.

* 123 subjects: **84 female and 39 male**. Images: 619 female, 301 male (**67.3% female**).
* **Trivial baseline** (always answer *Female*): **67.3% accuracy, 50% balanced accuracy**, 0% recall for Male.

| Model | Split | Accuracy | Balanced acc. | Male recall | Female recall |
|---|---|---|---|---|---|
| Always *Female* | – | 67.3% | 50.0% | 0% | 100% |
| CNN from scratch (CPU) | subject test split | 80.5% | 76.9% | 66% | 87% |
| MobileNetV2 128 px (CPU) | subject test split | 84.7% | 80.0% | 66% | 94% |
| CNN from scratch | **subject 5-fold CV** | 80.8% | 80.5% | 80% | 81% |
| MobileNetV2 224 px | subject 5-fold CV | 90.3% | 89.0% | 85% | 93% |
| Xception | subject 5-fold CV | 89.7% | 88.1% | 83% | 93% |
| ConvNeXt-Tiny | subject 5-fold CV | 91.3% | 91.4% | 92% | 91% |
| ViT-B/16 *(not a CNN)* | subject 5-fold CV | 96.7% | 96.2% | 95% | 98% |
| Ensemble all image models (A–E) | subject 5-fold CV | 94.4% | 93.3% | 90% | 96% |
| Ensemble MobileNetV2 + Xception + ConvNeXt | subject 5-fold CV | 93.2% | 92.3% | 90% | 95% |
| **DINOv2-B linear probe** *(frozen ViT)* | subject 5-fold CV | **99.1%** | **99.0%** | 99% | 99% |
| MobileNetV2 128 px (CPU) | *random split (wrong)* | *97.4%* | *96.0%* | *92%* | *100%* |

(First CPU CV runs: CNN 83.0% / 81.8%, MobileNetV2 128 px 88.6% / 86.5%.)

* Every CNN clearly beats the trivial classifier, and recall is good for **both** labels thanks to the class weights. Among the CNNs, **ConvNeXt is the best (91.4% balanced)** and the ensemble of the three pretrained CNNs reaches 92.3%. The ViT-B/16 (not a CNN) is clearly better at 96.2%; the ensemble of all image models (93.3%) is pulled down by the weaker CNNs and stays below the ViT alone.
* The **random split** reaches 97%, about 9 points above the same model with a subject split: the test person has already been seen in training, so the network can recognise the **person** and copy that person's gender. The subject split is the honest measure of gender recognition on unseen faces.
* The **DINOv2 linear probe reaches 99% without any fine-tuning**, on the subject split (no identity leakage: the folds are subject-independent and the regularisation is chosen by an inner CV on the training subjects). Gender is a generic face attribute that a model trained on 142 M images already encodes linearly; about 900 images of 123 people are too few for a CNN to learn it as well.

### Why identity recognition (one class per subject) would be much harder on this dataset

* **123 classes with very few samples each:** median 8 images per subject, minimum 2, and 16 subjects have only 2 images. Many of those images are nearly identical: the neutral first frames of each sequence of the same session.
* **Little variety, wrong variety:** a subject's images differ mainly by **expression**, which is exactly the kind of change an identity classifier must ignore. Pose, lighting, background and session hardly change. The model cannot learn which variations to be invariant to.
* **A subject-independent test is impossible** by definition. The split must be per image, and with 2 images per subject there is one image to train and one to test.
* Chance level is under 1%, against 67% for gender, and the classes are also unbalanced (2 to 16 images).
* A practical approach is **metric learning**: a face-embedding network pre-trained on millions of identities (FaceNet, ArcFace), followed by nearest-neighbour matching. A softmax classifier trained from scratch on these images cannot work. The provided `cohn-kanade-organised-aam-subject.ows` workflow uses the *subject* label as its class, which is identity recognition with AAM features.

---

## Extra experiments

### 1. Neutral → apex (`code/cnn_neutral_apex.py`)

In the organised data, **327 sequences keep both their first frame (neutral) and their last frame (apex)**; 309 once Contempt is removed (106 subjects). The expression is what *changed* between the two frames, so giving the model the neutral face of the same person removes most of the identity information (face shape, wrinkles, beard) carried by the apex image alone.

* Task: **6 classes** (Anger, Disgust, Fear, Happiness, Sadness, Surprise; no Neutral class), subject-independent 5-fold CV.
* Both frames are cropped with the **same box** (union of the two landmark sets), so the difference image is aligned; the head hardly moves within a CK+ sequence.
* Image input: 3 channels `[neutral, apex, (apex − neutral + 1) / 2]`. Landmark input: displacement `normalise(apex) − normalise(neutral)` (136 values).

| Model | Input | Accuracy | Balanced acc. | Macro-F1 | Fear | Sadness |
|---|---|---|---|---|---|---|
| CNN scratch | apex only (baseline, same 309 sequences) | 88.0% | 83.4% | 0.835 | 52 | 82 |
| ConvNeXt-Tiny | apex only | 86.7% | 81.9% | 0.815 | 56 | 89 |
| CNN scratch | neutral + apex + difference | 88.4% | 84.4% | 0.841 | 64 | 82 |
| ConvNeXt-Tiny | neutral + apex + difference | 86.4% | 82.3% | 0.823 | 64 | 89 |
| DINOv2-B probe | f(apex) − f(neutral) | 90.9% | 87.4% | 0.878 | 88 | 64 |
| RBF SVM (no deep learning) | landmark displacement only | 94.5% | 93.0% | 0.935 | 92 | 82 |
| **CNN + landmark displacement** | pair image + displacement | **95.5%** | **94.4%** | **0.937** | 84 | **96** |
| DINOv2-B probe | feature difference + displacement | 93.9% | 91.3% | 0.918 | 88 | 79 |
| Ensemble landmark models (CNN hybrid, SVM, DINOv2 diff+lm) | | 96.1% | 94.6% | 0.948 | 84 | 96 |
| **Ensemble all pair models** | | **97.4%** | **96.2%** | **0.964** | 88 | 96 |

For comparison, the 7-class models of Exercise 4 scored on the same 309 apex images (a *Neutral* answer counts as an error) reach 76–84% balanced accuracy over the 6 expressions (A 83.5%, B 80.2%, C 76.0%, D 80.0%, F 79.8%); the AAM about 88% (mean of its 6 expression recalls).

* **The strongest signal is the motion of the landmarks.** The displacement alone, with a plain SVM, gives 93%; adding the neutral image to the scratch CNN gains only 1 point (83.4% → 84.4%), and the fine-tuned ConvNeXt gains nothing with 309 samples. The frozen DINOv2 features, in contrast, gain 5–6 points from the difference.
* **The CNN + landmark displacement is the best single model (94.4%)** and, as a CNN-based model, beats the AAM baseline. It fixes the hard classes: Sadness 96%, Fear 84%, Anger 96%.
* **Limits:** this task is easier than Exercise 4 (no Neutral class), and at test time it needs the neutral frame of the same person and accurate landmarks (manual in CK+; an automatic landmark detector would be needed in practice). It fits video (first frame neutral), not a single photo.

### 2. DINOv2 linear probe (`code/dinov2_probe.py`)

**DINOv2** (Oquab et al., 2023) is a Vision Transformer trained **without labels** (self-supervised) on 142 M images. It is used frozen: no fine-tuning, only a linear classifier on top, which measures how much expression or gender information the generic features already contain.

* Features: `[CLS token, mean of the 256 patch tokens]` of the last layer, 224×224 input (14×14 patches), ImageNet normalisation.
* Classifier: StandardScaler + multinomial logistic regression (`class_weight='balanced'`). The regularisation C is chosen by an **inner subject-independent 3-fold CV on the training subjects only**; the outer 5-fold CV is the same as for the CNNs.
* Three sizes: small (21 M), base (86 M), large (300 M). Features are extracted once on the GPU and cached (`results/dinov2_probe/features/`).

| Task (accuracy / balanced acc.) | DINOv2-S | DINOv2-B | DINOv2-L |
|---|---|---|---|
| Emotion, 7 classes | 91.5 / 83.5 | 91.5 / **84.8** | **93.0** / 83.0 |
| Gender | 98.2 / 97.9 | **99.1 / 99.0** | 98.2 / 98.1 |
| Neutral→apex, apex only | 87.4 / 83.2 | 86.7 / 81.3 | 90.0 / 86.1 |
| Neutral→apex, f(apex) − f(neutral) | 91.3 / **88.1** | 90.9 / 87.4 | 91.6 / 87.7 |
| Neutral→apex, difference + landmarks | 94.8 / **92.7** | 93.9 / 91.3 | 93.9 / 91.6 |

* **Expression:** a linear probe on frozen features is as good as the fine-tuned CNNs (balanced 83–85%), with the best Fear recall of all image models (84%) but weak Sadness (61%).
* **Gender: 99%**, far above every CNN trained on CK+ (see Exercise 5).
* The model size hardly matters (small ≈ base ≈ large): the limit is the 600–900 labelled images, not the features.
* DINOv2 is a ViT, not a CNN: like model E it is a comparison point, not an answer to the "CNN-based" question.

---

## Exercise 6: Presentation outline (5 min, about 7 slides)

1. **Task and data:** Cohn-Kanade, 920 images and 123 subjects; 7 expressions with 66% Neutral; 67% female.
2. **Setup:** isolated uv environments (Windows CPU, WSL GPU); NumPy pin; bugs fixed in the AAM scripts.
3. **AAM + SVM baseline:** reconstruction figures, 96% accuracy / 89% balanced accuracy, why it is strong (manual landmarks).
4. **Pitfalls in the CNN starter code:** identity leakage, unused augmentation, imbalance (the sample model always predicts Neutral), BatchNorm momentum.
5. **My CNNs:** scratch CNN, MobileNetV2 / Xception / ConvNeXt transfer, CNN + landmarks; class weights; subject-independent CV; ensembles.
6. **Results:** no single CNN beats the AAM; the ensemble scratch CNN + MobileNetV2 matches it (95.8% / 89.1%); ViT-B/16 is the best single model (86.4% balanced); the largest ensemble reaches 97.0% / 90.0%; Sadness and Fear are the hard classes.
7. **Gender:** ConvNeXt 91.4% balanced (ViT 96.2%) against the 50% balanced / 67% accuracy trivial baseline; random versus subject split; DINOv2 99%; why identity recognition is hard.
8. **Extra:** neutral → apex with landmark displacement (CNN hybrid 94.4%, ensemble 96.2%).

---

## Files

```
Worksheet/
├── REPORT.md                      this report
├── env.sh                         isolated uv/Python/Keras paths, Windows (source it)
├── run_all.sh                     first CPU runs (AAM, sample model, single splits)
├── setup_gpu_wsl.sh               creates the isolated GPU environment in WSL (~/aam-cnn-gpu)
├── run_gpu_wsl.sh                 every 5-fold CV on the GPU + ensembles
├── run_neutral_apex.sh            neutral->apex experiment (CPU models)
├── run_dinov2_wsl.sh              DINOv2 linear probe (GPU)
├── presentation.pptx              slides
├── cohn-kanade-organised/         dataset (2760 files)
├── code/
│   ├── pyproject.toml, uv.lock    environment (numpy < 2.6)
│   ├── shape*.py, aam_*.py        AAM scripts (fixed)
│   ├── aam_orange_evaluate.py     headless copy of the Orange workflow
│   ├── run_save_figs.py           runs a script headless and saves its figures
│   ├── cnn_emotion.py             Exercise 4 (my classes at the end of the file)
│   ├── cnn_emotion_original.py    lecturer's version, for reference
│   ├── cnn_gender.py              Exercise 5
│   ├── cnn_neutral_apex.py        extra experiment 1
│   ├── dinov2_probe.py            extra experiment 2
│   ├── ensemble.py                soft-voting ensembles of the CV probabilities
│   ├── make_summary_chart.py      summary figure
│   └── cohn-kanade-organised-aam.tab
└── results/
    ├── ex3_aam_svm_results.txt, figures/ex3_*.png
    ├── ex4_{sample,cnn,transfer}/                 single-split runs (CPU)
    ├── ex4_{cnn,transfer,xception,convnext,vit,hybrid}_cv/   5-fold CV: report, predictions, probabilities, figures/
    ├── ex5_{cnn,transfer,random_split}/, ex5_{cnn,transfer,xception,convnext,vit}_cv/
    ├── na_*/                      neutral->apex models
    ├── dinov2_probe/              DINOv2 features, reports, summary.txt
    ├── ensemble_results.txt
    └── *.log                      full training logs
```
