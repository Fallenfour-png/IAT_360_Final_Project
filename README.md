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
- Target was 800 labelled reviews (160 per class). The base case uses the 500 done so far.
- Test currently has 89 of 120: Joseph's 30 rows are still empty, and one review was entered twice with different labels. It's resolved to `mixed` per the label guide (see `RESOLVED_CONFLICTS` in `prepare_data.py`), so `no_effect` has 17.
- **Base case: every review is assumed to be English.** There's no language detection, translation or filtering.

## Method
**Pre-processing** (fixed for every run, not hyperparameters): strip and dedupe text, run leakage checks between splits, tokenize with `max_length=256` (train/val token length p50 = 51, p95 = 132, max = 173, so nothing is truncated). There's no augmentation in the base case. Any augmentation added later counts as pre-processing too.

**Training:** HF `Trainer`, **fixed 50-epoch budget for every run**. Epochs are not a hyperparameter. We evaluate each epoch, read the stopping point from the train-vs-validation loss curve, and keep the checkpoint with the lowest validation loss. The progress bar counts steps (batches of 16), not reviews: 425 training reviews ÷ 16 = 27 steps per epoch. The other 75 labelled reviews are validation and are never trained on.

**Hyperparameters** (base case → sweep grid): learning rate 2e-5 → {2e-5, 3e-5, 5e-5}, batch size 16 → {8, 16, 32}, weight decay 0.01 → {0, 0.01}, warmup 0.1 → {0, 0.1}. Seed 42.

**Confidence threshold:** the model abstains when its max softmax probability is below a threshold chosen on validation (best macro-F1 while keeping ≥ 80% of reviews). Abstained reviews are left out of product summaries.

**Baseline:** TF-IDF (1–2-grams) + logistic regression. (A star-rating rule baseline isn't possible because the labelled sheet has no ratings.)

## Results: base case
> These numbers are from the first **10-epoch** run. Rerun the notebook with the 50-epoch budget, then update this section.

Full output: [`results/baseline/`](results/baseline) · notebook: [`Outcome_DistilBERT_Baseline.ipynb`](Outcome_DistilBERT_Baseline.ipynb)

| Model | Val macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|
| TF-IDF + logistic regression | 0.799 | **0.664** | 0.663 |
| DistilBERT base case | **0.934** | 0.641 | 0.640 |
| DistilBERT, abstain below 0.75 confidence | 0.953 (on 83% of val) | 0.699 (on 73% of test) | |

Test per-class F1 (DistilBERT): worked_well 0.84 · caused_reaction 0.68 · no_outcome 0.65 · no_effect 0.57 · mixed 0.47. `caused_reaction` recall is 0.78.

| Loss curves (best epoch 9) | F1–confidence curve |
|---|---|
| ![loss curve](results/baseline/loss_curve.png) | ![F1-confidence curve](results/baseline/f1_confidence_curve.png) |

![confusion matrix](results/baseline/confusion_matrix.png)

**What the base case shows**
- Validation loss keeps falling until epoch 9 and ticks up at epoch 10, so training is close to the start of overfitting at the 10-epoch budget. The train/val gap widens after epoch 5.
- There's a large val→test drop (0.93 → 0.64). It isn't leakage: val and test are equally dissimilar to train (median TF-IDF max-similarity 0.28 vs. 0.27). The test reviews come from other sites and other annotators.
- On the out-of-source test set, DistilBERT does **not** yet beat TF-IDF (0.641 vs. 0.664). With n = 89, that gap is within noise.
- The main confusions are `mixed` → `caused_reaction` (7 of 18) and `no_outcome` → `no_effect` (7 of 18), the boundaries the label guide flags as hardest.
- Abstaining on low-confidence reviews raises test macro-F1 to 0.70 while keeping 73% of reviews.

**Next steps:** finish the 800 labels and Joseph's 30 test reviews; add more English review data to train/val (confirm with TA); run the hyperparameter sweep (each teammate copies `CONFIG` in the notebook); rerun the best config with 3 seeds (mean ± std); error analysis on `results/baseline/predictions.csv`.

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
It should end with **train 425 / val 75 / test 89**.

### 4. Run the notebook
```
jupyter lab
```
Open `Outcome_DistilBERT_Baseline.ipynb`, check that the kernel (top right) is **Python (IAT360 NLP)**, then **Run → Run All Cells**. It takes about 3–5 minutes on an RTX 5060 Ti (much longer on a CPU) and rewrites everything in `results/baseline/`.

| File | What it does |
|---|---|
| `Outcome_DistilBERT_Baseline.ipynb` | TF-IDF baseline, DistilBERT training (fixed 50-epoch budget), loss curves, test evaluation, F1–confidence curve |
| `Outcome_DistilBERT_Final_Refit.ipynb` | **Run after the baseline.** Retrains on all 500 labelled reviews (train + val) with the same settings and the same fixed 50-epoch budget, keeps the final weights, then evaluates once on the team test set. Results go to `results/final_refit/` |
| `prepare_data.py` | Builds `data/splits/` from the Sheet exports |
| `src/outcome_utils.py` | Labels, metrics, confusion matrix and confidence-curve helpers |

For your own hyperparameter, copy the notebook, change one value in `CONFIG` (learning rate, batch size, weight decay or warmup) and `run_name`, then Run All. Results go to `results/<run_name>/`.

**Colab:** open `Outcome_DistilBERT_Baseline.ipynb` from GitHub, set Runtime → GPU, then Run all. The first cell clones this repo and installs requirements.

## Repository layout
```
Outcome_DistilBERT_Baseline.ipynb     base case: TF-IDF baseline, DistilBERT training, evaluation
Outcome_DistilBERT_Final_Refit.ipynb  final model: all 500 labelled reviews, evaluated once on test
data/raw/            exact exports of the Sheet's train and test tabs
data/splits/         train.csv, val.csv, test.csv (built by prepare_data.py)
prepare_data.py      cleaning, dedupe, leakage check, stratified split, token-length stats
src/outcome_utils.py labels, metrics, confusion matrix, confidence sweep and plots
results/baseline/    metrics.json, epoch_log.csv, classification_report.txt, plots, predictions
results/final_refit/ same outputs for the all-500 model
label_guide.md       label definitions, tie-break rules, annotation process
```

## Ethics
Reviews are self-reported and not medical evidence, so a "caused a reaction" prediction reflects what customers said, not a verified effect. Some reviews are incentivized (free products). Darker skin tones and some skin types are under-represented in the source data. AI pre-labelling can introduce bias, which is why every label was human-checked. Usernames and author IDs are not included.
