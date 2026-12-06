# Skincare Review Outcome Classifier

**IAT 360 · NLP final project · Group 6:** Amy (Thu) Nguyen, Daffodil Ho, Ben Nichiporik, Joseph Lee

We fine-tune **DistilBERT** (`distilbert-base-uncased`) to sort a skincare review into one of five outcome types:

| Label | Meaning |
|---|---|
| `worked_well` | Reports a positive effect on the skin |
| `no_effect` | Used it and saw no change |
| `caused_reaction` | Breakouts, rash, burning, redness, peeling, etc. |
| `mixed` | A positive effect plus a reaction or no effect on another concern |
| `no_outcome` | No skin result mentioned (texture, scent, price, "just started") |

Full definitions, tie-break rules and the annotation process are in **[label_guide.md](label_guide.md)**. Predictions are then aggregated across a product's reviews ("results for skin like yours").

## Data and annotation
- **Team-labelled data (Google Sheet):** <https://docs.google.com/spreadsheets/d/1U6Orf0-JlprkEgY_NVWVkRwOT3RfjA9k82N7_3JFY2w/edit?usp=sharing>, with one tab per class, a `train` tab and the team `test` tab (with source URLs).
- **Source dataset for training reviews:** [Sephora Products and Skincare Reviews (Kaggle)](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews). Only our labelled subset is shared here.
- Exact exports of the Sheet tabs are in [`data/raw/`](data/raw). `python prepare_data.py --refresh` re-downloads them.

| Split | Source | Size | Per class |
|---|---|---|---|
| train | Kaggle reviews, team-labelled (85%, stratified, seed 42) | 848 | 169–170 |
| val | Kaggle reviews, team-labelled (15%) | 150 | 30 |
| test | **Team-collected from outside Kaggle** (Amazon, Paula's Choice, etc.), frozen, evaluated once | 120 | 24 |

There's no separate Kaggle test split: all Kaggle labels go to train/val, and the test set is entirely out-of-source, so it shows whether the model works beyond its training data.

**Data notes**
- Target was 800 labelled reviews (160 per class). The Sheet's `train` tab now has 1,000 (200 per class). Two reviews were entered twice with the same label (`mixed` and `no_outcome`), so 998 are used after dedupe.
- Test is complete: 120 reviews, 30 per collector (Amy, Daff, Ben, Joseph), 24 per class.
- One `worked_well` review ("…pulls out the "dirt"…") has garbled quote marks (`â€œ`) in the Sheet. It's still used with the right label; retyping the quotes in the Sheet and running `prepare_data.py --refresh` fixes it.
- **Base case: every review is assumed to be English.** There's no language detection, translation or filtering.

## Method
**Pre-processing** (fixed for every run, not hyperparameters): strip and dedupe text, run leakage checks between splits, tokenize with `max_length=256` (train/val token length p50 = 58, p95 = 135, max = 173, so nothing is truncated; one test review is 262 tokens and loses its last 6). There's no augmentation in the base case. Any augmentation added later counts as pre-processing too.

**Training:** HF `Trainer`, **fixed 30-epoch budget for every run** (baseline, tuning, final refit and best model). Epochs are not a hyperparameter. We evaluate each epoch, read the stopping point from the train-vs-validation loss curve, and keep the checkpoint with the lowest validation loss. The progress bar counts steps (batches of 16), not reviews: 848 training reviews ÷ 16 = 53 steps per epoch. The other 150 labelled reviews are validation and are never trained on.

**Hyperparameters** (base case → 4 sweep values each, one hyperparameter changed per run): learning rate 2e-5 → {1e-5, 3e-5, 5e-5, 1e-4}, batch size 16 → {4, 8, 32, 64}, dropout 0.1 → {0, 0.2, 0.3, 0.5}, label smoothing 0 → {0.05, 0.1, 0.2, 0.3}. Fixed: warmup ratio 0.1, weight decay 0.01, seed 42.

**Confidence threshold:** the model abstains when its max softmax probability is below a threshold chosen on validation (best macro-F1 while keeping ≥ 80% of reviews). Abstained reviews are left out of product summaries.

**Baseline:** TF-IDF (1–2-grams) + logistic regression. (A star-rating rule baseline isn't possible because the labelled sheet has no ratings.)

## Results
Full output: [`results/baseline/`](results/baseline) and [`results/final_refit/`](results/final_refit) · notebooks: [`Outcome_DistilBERT_Baseline.ipynb`](Outcome_DistilBERT_Baseline.ipynb), [`Outcome_DistilBERT_Final_Refit.ipynb`](Outcome_DistilBERT_Final_Refit.ipynb)

Both DistilBERT runs use the same settings: lr 2e-5, batch 16, dropout 0.1, no label smoothing, weight decay 0.01, warmup 0.1, `max_length` 256, seed 42, fixed 30-epoch budget.

| Model | Trained on | Val macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|---|
| TF-IDF + logistic regression | 848 | 0.765 | 0.629 | 0.633 |
| DistilBERT baseline (checkpoint from epoch 9, lowest val loss) | 848 | **0.879** | **0.716** | 0.717 |
| DistilBERT final refit (train + val, weights after epoch 30) | 998 | n/a | 0.705 | 0.708 |
| Baseline, abstain below 0.90 confidence | 848 | 0.936 (on 85% of val) | 0.792 (on 69% of test) | |
| Final refit, abstain below 0.90 confidence | 998 | n/a | 0.726 (on 88% of test) | |

Test per-class F1 (120 test reviews, 24 per class):

| Class | Baseline | Final refit |
|---|---|---|
| worked_well | 0.81 | 0.76 |
| no_effect | 0.68 | 0.76 |
| caused_reaction | 0.78 | 0.75 |
| mixed | 0.65 | 0.61 |
| no_outcome | 0.67 | 0.65 |

`caused_reaction` recall is 0.79 for the baseline and 0.88 for the final refit.

| Baseline loss curves (best epoch 9) | Baseline F1–confidence curve |
|---|---|
| ![loss curve](results/baseline/loss_curve.png) | ![F1-confidence curve](results/baseline/f1_confidence_curve.png) |

| Baseline confusion matrix | Final refit confusion matrix |
|---|---|
| ![baseline confusion matrix](results/baseline/confusion_matrix.png) | ![final refit confusion matrix](results/final_refit/confusion_matrix.png) |

![final refit training loss](results/final_refit/train_loss.png)

**What the results show**
- **More training data helped most.** Going from 425 to 848 training reviews raised the baseline's test macro-F1 from 0.604 to **0.716**, with the same settings. No hyperparameter change came close to that.
- **Stopping point:** validation loss is lowest at **epoch 9** (0.365), then climbs to 0.439 at epoch 30 while training loss goes to about 0.001. That's the start of overfitting. Across all tuning runs the best epoch fell between 3 and 23, so the 30-epoch budget leaves room. The baseline keeps the epoch-9 checkpoint.
- **Final refit:** adding the 150 validation reviews (998 total) didn't change test macro-F1 (0.705 vs. 0.716, 85 vs. 86 of 120 correct). The refit has no validation set, so it keeps the weights after epoch 30 rather than the best-validation epoch, which makes this not quite a like-for-like comparison. With 120 test reviews, one review is worth about 0.008.
- **Val→test drop (0.88 → 0.72):** smaller than with 425 reviews (0.95 → 0.60). It isn't leakage: val and test are about equally similar to train (median TF-IDF max cosine similarity 0.15 vs. 0.14). The test reviews come from other sites and other annotators.
- **DistilBERT vs. TF-IDF:** with 848 reviews DistilBERT now clearly beats TF-IDF on the out-of-source test set (0.716 vs. 0.629, 86 vs. 76 of 120 correct). With 425 reviews they were level (0.604 vs. 0.595).
- **Main confusions (baseline):** `no_outcome` → `no_effect` (6 of 24), `mixed` → `worked_well` (4), `worked_well` → `mixed` (3), `no_outcome` → `caused_reaction` (3) and `no_effect` → `no_outcome` (3). `no_outcome` (recall 0.58) and `mixed` (0.62) are the hardest classes. `no_effect` is still the most common guess (32 predictions for 24 true reviews).
- **Confidence threshold:** abstaining below 0.90 confidence raises test macro-F1 to 0.79 for the baseline (keeping 69% of reviews) and 0.73 for the refit (keeping 88%).

### Hyperparameter tuning
Full output: [`results/tuning_all_summary.csv`](results/tuning_all_summary.csv), [`results/best_model_val/`](results/best_model_val), [`results/best_model/`](results/best_model) · notebooks: [`Outcome_DistilBERT_Compare.ipynb`](Outcome_DistilBERT_Compare.ipynb), [`Outcome_DistilBERT_Best_Model.ipynb`](Outcome_DistilBERT_Best_Model.ipynb)

Each hyperparameter was changed on its own from the baseline (4 values each, 16 runs plus the baseline, all 30 epochs, seed 42, 848 train / 150 val). The best value of each was picked on **validation** macro-F1.

| Hyperparameter | Values tried (baseline in bold) | Best val macro-F1 | Picked |
|---|---|---|---|
| learning rate | 1e-5, **2e-5**, 3e-5, 5e-5, 1e-4 | **0.920** (5e-5) | **5e-5** |
| batch size | 4, 8, **16**, 32, 64 | **0.920** (8) | **8** |
| dropout | 0, **0.1**, 0.2, 0.3, 0.5 | 0.886 (0.2) | 0.2 |
| label smoothing | **0**, 0.05, 0.1, 0.2, 0.3 | 0.885 (0.05) | 0.05 |

Best config: **lr 5e-5, batch 8, dropout 0.2, label smoothing 0.05**, warmup 0.1, weight decay 0.01, 30 epochs.

The best config is trained twice: once on the train split with validation (for its validation score and confidence threshold), then on all labelled reviews.

| Model | Trained on | Val macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|---|
| Baseline config | 848 | 0.879 | 0.716 | 0.717 |
| Best config, validation run (best epoch 8) | 848 | 0.879 | 0.754 | 0.758 |
| Final refit, baseline config | 998 | n/a | 0.705 | 0.708 |
| **Best model** (best config, final weights after epoch 30) | 998 | n/a | 0.720 | 0.725 |

![all tuning runs](results/tuning_all_comparison.png)

**What the tuning shows**
- **Two changes helped on their own:** learning rate 5e-5 and batch size 8 each raised validation macro-F1 from 0.879 to 0.920 (132 → 138 of 150 correct). Dropout 0.2 and label smoothing 0.05 each won by one review, which is noise.
- **The winners don't add up.** Trained together, the best config scores **0.879 on validation, the same as the baseline** (132 of 150). A higher learning rate and a smaller batch both make training more aggressive (bigger steps, twice as many updates per epoch), so combining them likely overshoots. One-at-a-time tuning can't see interactions like this, which is why the best config gets its own validation run.
- **Clearly worse settings:** dropout 0.5 (val 0.746), learning rate 1e-4 (val 0.839, best epoch 3) and learning rate 1e-5 (val 0.859).
- **Validation is noisy.** With 150 validation reviews, one review is worth about 0.007 macro-F1, so most differences between runs are a few reviews.
- **Test scores don't follow validation.** Learning rate 1e-4 had one of the lowest validation scores but the highest test score (0.766), and batch 4 tied the baseline on validation but scored 0.757 on test. The best config's validation run scored 0.754 on test, but it tied the baseline on validation, so that isn't evidence it's better. Picking on test would mean tuning to the test set.
- **Best model vs. final refit:** 0.720 vs. 0.705 on test (87 vs. 85 of 120), within noise.
- **Earlier check:** on the 500-review data, picking each hyperparameter on test instead of validation scored lower than the validation-picked model once the values were trained together, so the best model is always picked on validation.

**Next steps**
- Rerun the sweep with 3 seeds per setting (mean ± std); most differences are a few validation reviews.
- Since the combined config didn't beat its parts, pick the final config on validation from the baseline, each single-change winner and the combination (batch 8 alone and lr 5e-5 alone both reach 0.920).
- Error analysis on `no_outcome` and `mixed`, the two weakest classes (`results/baseline/predictions.csv`).
- Fix the garbled quote marks in one `worked_well` review in the Sheet.

## How to run

### 1. Get the code
```
git clone https://github.com/Fallenfour-png/IAT_360_Final_Project.git IAT_360_Final_project
cd IAT_360_Final_project
```

### 2. Set up Python
You need Python 3.10 or newer. In the project folder:
```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Mac
```

Install PyTorch first:
- **NVIDIA GPU (Windows):** `pip install torch --index-url https://download.pytorch.org/whl/cu128`
- **No NVIDIA GPU, or Mac:** `pip install torch`

Then the rest, and register the notebook kernel:
```
pip install -r requirements.txt
python -m ipykernel install --user --name iat360-nlp --display-name "Python (IAT360 NLP)"
```

### 3. Build the splits
```
python prepare_data.py              # uses data/raw/ already in the repo
python prepare_data.py --refresh    # re-downloads the Google Sheet first (after labels change)
```
It should end with **train 848 / val 150 / test 120**.

### 4. Run the notebook
```
jupyter lab
```
Open `Outcome_DistilBERT_Baseline.ipynb`, check that the kernel (top right) is **Python (IAT360 NLP)**, then **Run → Run All Cells**. It takes about 2–3 minutes on an RTX 5060 Ti (training itself is under a minute) (much longer on a CPU) and rewrites everything in `results/baseline/`.

| File | What it does |
|---|---|
| `Outcome_DistilBERT_Baseline.ipynb` | TF-IDF baseline, DistilBERT training (fixed 30-epoch budget), loss curves, test evaluation, F1–confidence curve |
| `Outcome_DistilBERT_Final_Refit.ipynb` | **Run after the baseline.** Retrains on every labelled review (train + val) with the same settings and the same fixed 30-epoch budget, keeps the final weights, then evaluates once on the team test set. Results go to `results/final_refit/` |
| `prepare_data.py` | Builds `data/splits/` from the Sheet exports |
| `src/outcome_utils.py` | Labels, metrics, confusion matrix and confidence-curve helpers |

### 5. Hyperparameter tuning
Each hyperparameter has its own notebook. It uses the base-case settings exactly and changes only that one hyperparameter, training its 4 values one after another (about 1-2 minutes each on the GPU; batch 4 is slowest). Open each in `jupyter lab`, check the kernel is **Python (IAT360 NLP)**, then **Run → Run All Cells**:

| Notebook | Runs |
|---|---|
| `Outcome_DistilBERT_Tuning_learning_rate.ipynb` | lr_1e-5, lr_3e-5, lr_5e-5, lr_1e-4 |
| `Outcome_DistilBERT_Tuning_batch_size.ipynb` | batch_4, batch_8, batch_32, batch_64 |
| `Outcome_DistilBERT_Tuning_dropout.ipynb` | dropout_0, dropout_0.2, dropout_0.3, dropout_0.5 |
| `Outcome_DistilBERT_Tuning_label_smoothing.ipynb` | smoothing_0.05, smoothing_0.1, smoothing_0.2, smoothing_0.3 |
| `Outcome_DistilBERT_Compare.ipynb` | run after the four tuning notebooks: all 17 models in one table, best value of each hyperparameter picked on validation, `results/tuning_best_config.json` for the best-model run |
| `Outcome_DistilBERT_Best_Model.ipynb` | after Compare: the validation-picked best config trained on every labelled review (train + val) for 30 epochs, evaluated once on test → `results/best_model/` |

Each run writes the same files as the baseline to `results/<run_name>/`. Runs that already have results with the same epoch budget and the same training set are skipped (so they retrain automatically after the split changes) (set `FORCE = True` to retrain anyway). The best value is picked on **validation** macro-F1, not test.

**Colab:** open `Outcome_DistilBERT_Baseline.ipynb` from GitHub, set Runtime → GPU, then Run all. The first cell clones this repo and installs requirements.

## Repository layout
```
Outcome_DistilBERT_Baseline.ipynb     base case: TF-IDF baseline, DistilBERT training, evaluation
Outcome_DistilBERT_Final_Refit.ipynb  final model: all labelled reviews, evaluated once on test
Outcome_DistilBERT_Tuning_<param>.ipynb  one per hyperparameter (learning_rate, batch_size, dropout, label_smoothing), 4 values each
Outcome_DistilBERT_Compare.ipynb         all tuned runs vs. the baseline, best value per hyperparameter (picked on validation)
Outcome_DistilBERT_Best_Model.ipynb      best config, all labelled reviews, 30 epochs, evaluated once on test
data/raw/            exact exports of the Sheet's train and test tabs
data/splits/         train.csv, val.csv, test.csv (built by prepare_data.py)
prepare_data.py      cleaning, dedupe, leakage check, stratified split, token-length stats
src/outcome_utils.py labels, metrics, confusion matrix, confidence sweep and plots
results/baseline/    metrics.json, epoch_log.csv, classification_report.txt, plots, predictions
results/final_refit/ same outputs for the all-labelled-reviews model
results/<run_name>/  one folder per tuning run (lr_*, batch_*, dropout_*, smoothing_*)
results/best_model/  best config trained on all labelled reviews, evaluated on test
results/tuning_*     per-hyperparameter and combined summaries, plots, tuning_best_config.json
label_guide.md       label definitions, tie-break rules, annotation process
```

## Ethics
Reviews are self-reported and not medical evidence, so a "caused a reaction" prediction reflects what customers said, not a verified effect. Some reviews are incentivized (free products). Darker skin tones and some skin types are under-represented in the source data. AI pre-labelling can introduce bias, which is why every label was human-checked. Usernames and author IDs are not included.
