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
| train | Kaggle reviews, team-labelled (85%, stratified, seed 42) | 425 | 85 |
| val | Kaggle reviews, team-labelled (15%) | 75 | 15 |
| test | **Team-collected from outside Kaggle** (Amazon, Paula's Choice, etc.), frozen, evaluated once | 89 | 17–18 |

There's no separate Kaggle test split: all Kaggle labels go to train/val, and the test set is entirely out-of-source, so it shows whether the model works beyond its training data.

**Data notes**
- Target was 800 labelled reviews (160 per class). The current runs use the 500 done so far.
- Test currently has 89 of 120: Joseph's 30 rows are still empty, and one review was entered twice with different labels. It's resolved to `mixed` per the label guide (see `RESOLVED_CONFLICTS` in `prepare_data.py`), so `no_effect` has 17.
- **Base case: every review is assumed to be English.** There's no language detection, translation or filtering.

## Method
**Pre-processing** (fixed for every run, not hyperparameters): strip and dedupe text, run leakage checks between splits, tokenize with `max_length=256` (train/val token length p50 = 51, p95 = 132, max = 173, so nothing is truncated). There's no augmentation in the base case. Any augmentation added later counts as pre-processing too.

**Training:** HF `Trainer`, **fixed 30-epoch budget for every run** (baseline, tuning, final refit and best model). Epochs are not a hyperparameter. We evaluate each epoch, read the stopping point from the train-vs-validation loss curve, and keep the checkpoint with the lowest validation loss. The progress bar counts steps (batches of 16), not reviews: 425 training reviews ÷ 16 = 27 steps per epoch. The other 75 labelled reviews are validation and are never trained on.

**Hyperparameters** (base case → 4 sweep values each, one hyperparameter changed per run): learning rate 2e-5 → {1e-5, 3e-5, 5e-5, 1e-4}, batch size 16 → {4, 8, 32, 64}, warmup ratio 0.1 → {0, 0.05, 0.2, 0.3}, dropout 0.1 → {0, 0.2, 0.3, 0.5}. Fixed: weight decay 0.01, seed 42.

**Confidence threshold:** the model abstains when its max softmax probability is below a threshold chosen on validation (best macro-F1 while keeping ≥ 80% of reviews). Abstained reviews are left out of product summaries.

**Baseline:** TF-IDF (1–2-grams) + logistic regression. (A star-rating rule baseline isn't possible because the labelled sheet has no ratings.)

## Results
Full output: [`results/baseline/`](results/baseline) and [`results/final_refit/`](results/final_refit) · notebooks: [`Outcome_DistilBERT_Baseline.ipynb`](Outcome_DistilBERT_Baseline.ipynb), [`Outcome_DistilBERT_Final_Refit.ipynb`](Outcome_DistilBERT_Final_Refit.ipynb)

Both DistilBERT runs use the same settings: lr 2e-5, batch 16, weight decay 0.01, warmup 0.1, `max_length` 256, seed 42, fixed 30-epoch budget.

| Model | Trained on | Val macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|---|
| TF-IDF + logistic regression | 425 | 0.799 | 0.595 | 0.600 |
| DistilBERT baseline (checkpoint from epoch 9, lowest val loss) | 425 | **0.947** | 0.604 | 0.608 |
| DistilBERT final refit (train + val, weights after epoch 30) | 500 | n/a | **0.653** | 0.650 |
| Baseline, abstain below 0.75 confidence | 425 | 0.956 (on 91% of val) | 0.677 (on 77% of test) | |
| Final refit, abstain below 0.75 confidence | 500 | n/a | 0.686 (on 93% of test) | |

Test per-class F1 (120 test reviews, 24 per class):

| Class | Baseline | Final refit |
|---|---|---|
| worked_well | 0.74 | 0.81 |
| no_effect | 0.61 | 0.60 |
| caused_reaction | 0.71 | 0.73 |
| mixed | 0.38 | 0.60 |
| no_outcome | 0.58 | 0.52 |

`caused_reaction` recall is 0.71 for the baseline and 0.75 for the final refit.

| Baseline loss curves (best epoch 9) | Baseline F1–confidence curve |
|---|---|
| ![loss curve](results/baseline/loss_curve.png) | ![F1-confidence curve](results/baseline/f1_confidence_curve.png) |

| Baseline confusion matrix | Final refit confusion matrix |
|---|---|
| ![baseline confusion matrix](results/baseline/confusion_matrix.png) | ![final refit confusion matrix](results/final_refit/confusion_matrix.png) |

![final refit training loss](results/final_refit/train_loss.png)

**What the results show**
- **Stopping point:** validation loss is lowest at **epoch 9** (0.255), then climbs slowly to 0.315 at epoch 30 while training loss goes to about 0. That's the start of overfitting. Across all 17 tuning runs the best epoch fell between 6 and 25, so a 30-epoch budget leaves room without wasting compute. The baseline keeps the epoch-9 checkpoint.
- **Final refit:** training on all 500 reviews improved test macro-F1 (0.653 vs. 0.604), mostly on `mixed` (15 of 24 correct vs. 8). The refit has no validation set, so it keeps the weights after epoch 30. With 120 test reviews, a gap this size is still close to noise.
- **Cleaned test set:** the test set was relabelled against the label guide (duplicates removed, borderline `mixed` reviews fixed) and rebalanced to 6 reviews per class per collector. Both models scored higher afterwards (baseline 0.582 → 0.604, refit 0.561 → 0.653).
- **Val→test drop (0.95 → 0.60–0.65):** it isn't leakage. Val and test are equally dissimilar to train (median TF-IDF max-similarity 0.28 vs. 0.27). The test reviews come from other sites and other annotators, so the model doesn't yet generalize well beyond the 500 Sephora reviews.
- **DistilBERT vs. TF-IDF:** the baseline only matches TF-IDF on the out-of-source test set (0.604 vs. 0.595); the final refit beats it (0.653). This points to more and more varied training data as the next step, rather than more epochs or more tuning.
- **Main confusions:** `no_outcome` → `no_effect` (7 of 24 for both models), `mixed` → `no_effect` (5 for both) and `mixed` → `caused_reaction` (baseline 5, refit 3), and `worked_well` → `mixed` (5 for both). `no_effect` is the model's fallback guess: most wrong predictions land on it. The `no_outcome` misses are complaints (shipping, packaging, white cast) and "just started" reviews, which are rare in training.
- **Confidence threshold:** abstaining on reviews below 0.75 confidence raises test macro-F1 to 0.68–0.69, keeping 77% (baseline) or 93% (refit) of reviews.

### Hyperparameter tuning
Full output: [`results/tuning_all_summary.csv`](results/tuning_all_summary.csv), [`results/best_model/`](results/best_model) · notebooks: [`Outcome_DistilBERT_Compare.ipynb`](Outcome_DistilBERT_Compare.ipynb), [`Outcome_DistilBERT_Best_Model.ipynb`](Outcome_DistilBERT_Best_Model.ipynb)

Each hyperparameter was changed on its own from the baseline (4 values each, 16 runs plus the baseline, all 30 epochs, seed 42). The best value of each was picked on **validation** macro-F1.

| Hyperparameter | Values tried (baseline in bold) | Best val macro-F1 | Picked |
|---|---|---|---|
| learning rate | 1e-5, **2e-5**, 3e-5, 5e-5, 1e-4 | 0.947 (2e-5 and 1e-4 tie) | 2e-5 (baseline) |
| batch size | 4, 8, **16**, 32, 64 | **0.960** (8) | **8** |
| warmup ratio | 0, 0.05, **0.1**, 0.2, 0.3 | 0.947 (0.1) | 0.1 (baseline) |
| dropout | 0, **0.1**, 0.2, 0.3, 0.5 | 0.947 (0.1) | 0.1 (baseline) |

Best config: lr 2e-5, **batch 8**, warmup 0.1, dropout 0.1, weight decay 0.01, 30 epochs.

| Model | Trained on | Test macro-F1 | Test accuracy |
|---|---|---|---|
| Baseline config | 425 | 0.604 | 0.608 |
| Best config (batch 8) | 425 | 0.656 | 0.650 |
| Final refit, baseline config | 500 | 0.653 | 0.650 |
| **Best model** (best config, final weights after epoch 30) | 500 | 0.633 | 0.633 |

![all tuning runs](results/tuning_all_comparison.png)

**What the tuning shows**
- **Only batch size changed.** Batch 8 beat the baseline on validation by one review (72 vs. 71 of 75 correct). Learning rate 1e-4 tied the baseline exactly, so the baseline value was kept.
- **Clearly worse settings:** dropout 0.5 (val 0.788, test 0.485), learning rate 5e-5 (val 0.884) and batch 4 (val 0.920, test 0.555). Everything else landed within about 0.03 of the baseline on validation.
- **Validation is near its ceiling.** With 75 validation reviews, one review is worth about 0.013 macro-F1, so most of the differences between runs are one or two reviews.
- **Test scores don't follow validation.** Reasonable settings scored anywhere from 0.61 to 0.67 on test, and the baseline happened to sit at the low end (0.604). The best model (0.633) scored two reviews below the baseline-config refit (0.653). Both are within noise, and switching to whichever scored highest on test would mean picking on test.
- **Check: picking on test instead.** As a one-off check, the best value of each hyperparameter was also picked on test macro-F1 (lr 1e-4, batch 8, warmup 0.3, dropout 0) and trained on all 500 reviews the same way. It scored **0.601** (72/120), below the validation-picked best model (0.633, 76/120). The two models agree on 93 of 120 reviews; each gets reviews right that the other misses (12 vs. 8), and an exact McNemar test gives p = 0.50, so neither is better. Each test "winner" had won by only 1–3 reviews, and the four values had never been trained together. This is why the best model is always picked on validation: picking on test only looked better and did not hold up. The test-picked run was removed afterwards.
- **Takeaway:** tuning doesn't fix the val→test gap. More varied training data is the next lever, then a rerun of this sweep with 3 seeds per setting.

**Next steps:** grow training data to 800–1,000 reviews, weighted toward `no_outcome` complaints and "just started" reviews, clean `mixed` reviews, and `worked_well` reviews with a non-skin "but", from more Sephora products and a second source such as Amazon skincare reviews (confirm with TA). After adding training data, rerun the hyperparameter sweep and best model, with 3 seeds per setting (mean ± std). Do error analysis on `results/baseline/predictions.csv`.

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
It should end with **train 425 / val 75 / test 120**.

### 4. Run the notebook
```
jupyter lab
```
Open `Outcome_DistilBERT_Baseline.ipynb`, check that the kernel (top right) is **Python (IAT360 NLP)**, then **Run → Run All Cells**. It takes about 2–3 minutes on an RTX 5060 Ti (training itself is under a minute) (much longer on a CPU) and rewrites everything in `results/baseline/`.

| File | What it does |
|---|---|
| `Outcome_DistilBERT_Baseline.ipynb` | TF-IDF baseline, DistilBERT training (fixed 30-epoch budget), loss curves, test evaluation, F1–confidence curve |
| `Outcome_DistilBERT_Final_Refit.ipynb` | **Run after the baseline.** Retrains on all 500 labelled reviews (train + val) with the same settings and the same fixed 30-epoch budget, keeps the final weights, then evaluates once on the team test set. Results go to `results/final_refit/` |
| `prepare_data.py` | Builds `data/splits/` from the Sheet exports |
| `src/outcome_utils.py` | Labels, metrics, confusion matrix and confidence-curve helpers |

### 5. Hyperparameter tuning
Each hyperparameter has its own notebook. It uses the base-case settings exactly and changes only that one hyperparameter, training its 4 values one after another (about 4-6 minutes each on the GPU). Open each in `jupyter lab`, check the kernel is **Python (IAT360 NLP)**, then **Run → Run All Cells**:

| Notebook | Runs |
|---|---|
| `Outcome_DistilBERT_Tuning_learning_rate.ipynb` | lr_1e-5, lr_3e-5, lr_5e-5, lr_1e-4 |
| `Outcome_DistilBERT_Tuning_batch_size.ipynb` | batch_4, batch_8, batch_32, batch_64 |
| `Outcome_DistilBERT_Tuning_warmup_ratio.ipynb` | warmup_0, warmup_0.05, warmup_0.2, warmup_0.3 |
| `Outcome_DistilBERT_Tuning_dropout.ipynb` | dropout_0, dropout_0.2, dropout_0.3, dropout_0.5 |
| `Outcome_DistilBERT_Compare.ipynb` | run after the four tuning notebooks: all 17 models in one table, best value of each hyperparameter picked on validation, `results/tuning_best_config.json` for the best-model run |
| `Outcome_DistilBERT_Best_Model.ipynb` | after Compare: the validation-picked best config trained on all 500 labelled reviews for 30 epochs, evaluated once on test → `results/best_model/` |

Each run writes the same files as the baseline to `results/<run_name>/`. Runs that already have results with the same epoch budget are skipped (set `FORCE = True` to retrain anyway). The best value is picked on **validation** macro-F1, not test.

**Colab:** open `Outcome_DistilBERT_Baseline.ipynb` from GitHub, set Runtime → GPU, then Run all. The first cell clones this repo and installs requirements.

## Repository layout
```
Outcome_DistilBERT_Baseline.ipynb     base case: TF-IDF baseline, DistilBERT training, evaluation
Outcome_DistilBERT_Final_Refit.ipynb  final model: all 500 labelled reviews, evaluated once on test
Outcome_DistilBERT_Tuning_<param>.ipynb  one per hyperparameter (learning_rate, batch_size, warmup_ratio, dropout), 4 values each
Outcome_DistilBERT_Compare.ipynb         all tuned runs vs. the baseline, best value per hyperparameter (picked on validation)
Outcome_DistilBERT_Best_Model.ipynb      best config, all 500 labelled reviews, 30 epochs, evaluated once on test
data/raw/            exact exports of the Sheet's train and test tabs
data/splits/         train.csv, val.csv, test.csv (built by prepare_data.py)
prepare_data.py      cleaning, dedupe, leakage check, stratified split, token-length stats
src/outcome_utils.py labels, metrics, confusion matrix, confidence sweep and plots
results/baseline/    metrics.json, epoch_log.csv, classification_report.txt, plots, predictions
results/final_refit/ same outputs for the all-500 model
results/<run_name>/  one folder per tuning run (lr_*, batch_*, warmup_*, dropout_*)
results/best_model/  best config trained on all 500, evaluated on test
results/tuning_*     per-hyperparameter and combined summaries, plots, tuning_best_config.json
label_guide.md       label definitions, tie-break rules, annotation process
```

## Ethics
Reviews are self-reported and not medical evidence, so a "caused a reaction" prediction reflects what customers said, not a verified effect. Some reviews are incentivized (free products). Darker skin tones and some skin types are under-represented in the source data. AI pre-labelling can introduce bias, which is why every label was human-checked. Usernames and author IDs are not included.
