# BC4.04b Machine Learning & Deep Learning: Facial expression and gender recognition on Cohn-Kanade

All numbers below come from the logs in `results/`. They can be reproduced with `bash run_all.sh` (CPU only, about 3 h).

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

Note: TensorFlow ≥ 2.11 has no GPU support on native Windows, so all training ran on CPU (28 threads).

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

1. `main()` creates the abstract `KerasFaceAnalyzerBase`, which raises `NotImplementedError`. Fixed with a `--model {sample,cnn,transfer}` option.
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

**B. `TransferFaceAnalyzer`: MobileNetV2 pre-trained on ImageNet** (128×128, grey copied to 3 channels)
* Phase 1: frozen backbone; only the softmax head is trained (lr 1e-3, up to 40 epochs).
* Phase 2: fine-tune the last 100 backbone layers with lr 3e-5. BatchNorm layers stay frozen, in inference mode.
* Tuning on the single split: 96 px / 50 layers gave 90.4% accuracy and 69.7% balanced accuracy. 128 px raised this to 93.7% / 77.4%, and 128 px with 100 layers gave **93.4% / 79.0%**.

### Results

The single test split holds 301 images from about 41 subjects, but only 8 *Fear* and 9 *Sadness* images. A ±1 image change moves per-class recall by more than 10 points. The **5-fold subject-independent CV**, where every image is tested exactly once, is therefore the number to compare:

| Model (subject-independent) | Test split acc. / bal. acc. | **5-fold CV accuracy** | **5-fold CV balanced acc.** | **CV macro-F1** |
|---|---|---|---|---|
| Sample model (lecturer, random split) | 69.4% / 14.3% | – | – | – |
| AAM + linear SVM (baseline) | – | 96.0% | 89.3% | 0.916 |
| A. CNN from scratch | 91.7% / 79.5% | 89.5% | **85.3%** | **0.813** |
| B. MobileNetV2 transfer | 93.4% / 75.5% | **93.0%** | 78.0% | 0.812 |

Confusion matrix of B (5-fold CV, 902 images):

```
           Neutral  Anger  Disgust  Fear  Happiness  Sadness  Surprise   recall
Neutral        582      3        1     0          3        4         0     98%
Anger           11     30        2     0          0        2         0     67%
Disgust          4      1       52     0          2        0         0     88%
Fear             3      1        0    14          5        0         2     56%
Happiness        0      0        0     0         69        0         0    100%
Sadness         10      7        0     0          0       11         0     39%
Surprise         2      0        0     0          0        0        81     98%
```

Confusion matrix of A (5-fold CV, 902 images):

```
           Neutral  Anger  Disgust  Fear  Happiness  Sadness  Surprise   recall
Neutral        531     30       14     1          3        8         6     90%
Anger            4     37        4     0          0        0         0     82%
Disgust          1      2       55     0          1        0         0     93%
Fear             0      2        0    16          5        0         2     64%
Happiness        0      2        0     2         65        0         0     94%
Sadness          4      2        1     0          0       21         0     75%
Surprise         0      0        0     0          0        1        82     99%
```

### Analysis

* Happiness, Surprise and Disgust are recognised almost perfectly by every method. These expressions produce large, distinctive appearance changes (teeth, open mouth, wrinkled nose).
* **Sadness, Fear and Anger** are the hard classes for the CNNs and for the AAM. They are subtle, and they are confused with *Neutral* (Sadness, Anger) or with *Happiness* (Fear, because of the stretched lips). They are also the rarest classes: 25–45 images from 25–45 subjects.
* **The two CNNs trade off differently.** The transfer model has the best accuracy (93.0%, Neutral recall 98%) but stays conservative: rare expressions are often answered *Neutral* (Sadness recall 39%). The scratch CNN gives up some Neutral recall (90%; extra Neutral→Anger errors) to recognise the rare classes much better (Sadness 75%, Anger 82%). Its **balanced accuracy of 85.3% is only 4 points below the AAM baseline** (89.3%), and its Sadness recall equals the AAM's (75%). The AAM keeps a clear lead on Neutral (99%) and Fear (84%).
* The **CNNs do not beat the AAM baseline overall** (96.0% / 89.3%). This is expected: the AAM uses manual landmarks, which encode exactly the facial geometry that defines an expression. The CNNs learn from about 600 images of pixels only.
* Ways to close the gap:
  1. feed the landmarks, or the AAM shape parameters, to the network as a second input (hybrid model);
  2. use the **neutral → apex difference** of each sequence;
  3. pre-train on a large expression dataset (FER2013, AffectNet) instead of ImageNet;
  4. **ensemble the two CNNs** (they make complementary errors), or use test-time flip.

---

## Exercise 5: CNN-based gender recognition

`cnn_gender.py` reuses every class of `cnn_emotion.py`. A mixin replaces the 7 expression labels with `['Male','Female']` and defines the target as `_g_ck_genders[subject_id]`. All 920 images are used, including Contempt.

* 123 subjects: **84 female and 39 male**. Images: 619 female, 301 male (**67.3% female**).
* **Trivial baseline** (always answer *Female*): **67.3% accuracy, 50% balanced accuracy**, 0% recall for Male.

| Model | Split | Accuracy | Balanced acc. | Male recall | Female recall |
|---|---|---|---|---|---|
| Always *Female* | – | 67.3% | 50.0% | 0% | 100% |
| CNN from scratch | subject test split | 80.5% | 76.9% | 66% | 87% |
| MobileNetV2 transfer | subject test split | 84.7% | 80.0% | 66% | 94% |
| CNN from scratch | **subject 5-fold CV** | 83.0% | 81.8% | 78% | 85% |
| **MobileNetV2 transfer** | **subject 5-fold CV** | **88.6%** | **86.5%** | 80% | 93% |
| MobileNetV2 transfer | *random split (wrong)* | *97.4%* | *96.0%* | *92%* | *100%* |

Confusion matrix of the best model (transfer, 5-fold CV):

```
        Male  Female
Male     242      59
Female    46     573
```

* Both CNNs clearly beat the trivial classifier, and recall is good for **both** labels thanks to the class weights.
* The **random split** reaches 97%, about 9 points higher. With a random split, the test person has already been seen in training, so the network can recognise the **person** and copy that person's gender. The subject split is the honest measure of gender recognition on unseen faces.

### Why identity recognition (one class per subject) would be much harder on this dataset

* **123 classes with very few samples each:** median 8 images per subject, minimum 2, and 16 subjects have only 2 images. Many of those images are nearly identical: the neutral first frames of each sequence of the same session.
* **Little variety, wrong variety:** a subject's images differ mainly by **expression**, which is exactly the kind of change an identity classifier must ignore. Pose, lighting, background and session hardly change. The model cannot learn which variations to be invariant to.
* **A subject-independent test is impossible** by definition. The split must be per image, and with 2 images per subject there is one image to train and one to test.
* Chance level is under 1%, against 67% for gender, and the classes are also unbalanced (2 to 16 images).
* A practical approach is **metric learning**: a face-embedding network pre-trained on millions of identities (FaceNet, ArcFace), followed by nearest-neighbour matching. A softmax classifier trained from scratch on these images cannot work. The provided `cohn-kanade-organised-aam-subject.ows` workflow uses the *subject* label as its class, which is identity recognition with AAM features.

---

## Exercise 6: Presentation outline (5 min, about 7 slides)

1. **Task and data:** Cohn-Kanade, 920 images and 123 subjects; 7 expressions with 66% Neutral; 67% female.
2. **Setup:** isolated uv environment; NumPy pin; bugs fixed in the AAM scripts.
3. **AAM + SVM baseline:** reconstruction figures, 96% accuracy / 89% balanced accuracy, why it is strong (manual landmarks).
4. **Pitfalls in the CNN starter code:** identity leakage, unused augmentation, imbalance (the sample model always predicts Neutral), BatchNorm momentum.
5. **My CNNs:** scratch architecture versus MobileNetV2 transfer (two phases); class weights; subject-independent CV.
6. **Results:** comparison chart (`results/figures/summary_comparison.png`) and confusion matrices; Sadness and Fear are the hard classes.
7. **Gender:** 88.6% (balanced 86.5%) against the 67% trivial baseline; random split versus subject split; why identity recognition is hard; future work (hybrid landmarks + CNN, FER pre-training).

---

## Files

```
Worksheet/
├── REPORT.md                      this report
├── env.sh                         isolated uv/Python/Keras paths (source it)
├── run_all.sh                     re-runs every experiment
├── cohn-kanade-organised/         dataset (2760 files)
├── code/
│   ├── pyproject.toml, uv.lock    environment (numpy < 2.6)
│   ├── shape*.py, aam_*.py        AAM scripts (fixed)
│   ├── aam_orange_evaluate.py     headless copy of the Orange workflow (new)
│   ├── run_save_figs.py           runs a script headless and saves its figures (new)
│   ├── cnn_emotion.py             Exercise 4 (my classes at the end of the file)
│   ├── cnn_emotion_original.py    lecturer's version, for reference
│   ├── cnn_gender.py              Exercise 5
│   └── cohn-kanade-organised-aam.tab
└── results/
    ├── ex3_aam_svm_results.txt, figures/ex3_*.png
    ├── ex4_{sample,cnn,transfer,cnn_cv,transfer_cv}/   models, reports, figures/
    ├── ex5_{cnn,transfer,random_split,cnn_cv,transfer_cv}/
    └── *.log                      full training logs
```
