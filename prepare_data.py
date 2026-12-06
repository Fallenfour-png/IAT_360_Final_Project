"""Build train/val/test splits from the team's labelled Google Sheet.

    python prepare_data.py            # use the CSVs already in data/raw/
    python prepare_data.py --refresh  # re-download the Sheet tabs first

Train/val: the 500 Kaggle (Sephora) reviews labelled by the team, split 85/15
stratified. Test: the team-collected reviews from outside the Kaggle files,
kept frozen and evaluated once.

Base case: every review is assumed to be English, so there is no language
detection, translation or filtering step.
"""
import argparse
import sys
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from src.outcome_utils import LABELS, ROOT, SPLITS

SHEET_ID = "1U6Orf0-JlprkEgY_NVWVkRwOT3RfjA9k82N7_3JFY2w"
TABS = {"sheet_train.csv": 1620503054, "sheet_test.csv": 1421795783}
RAW = ROOT / "data" / "raw"
SEED = 42

# The same review text entered twice with different labels. Resolved with the
# label guide; keyed by the start of the review text.
RESOLVED_CONFLICTS = {
    # "calms breakouts down" (positive) + no difference in pores (no effect) -> mixed
    "this product isn't all that great! I have been through two full bottles": "mixed",
}


def refresh():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, gid in TABS.items():
        url = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv&gid={gid}"
        urllib.request.urlretrieve(url, RAW / name)
        print(f"downloaded {name}")


def clean(df):
    df = df.copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    df = df[df["text"].ne("") & df["text"].ne("nan")]
    bad = ~df["label"].isin(LABELS)
    if bad.any():
        sys.exit(f"unknown labels: {df.loc[bad, 'label'].unique()}")
    return dedupe(df)


def dedupe(df):
    """Drop repeated texts. Conflicting labels must be resolved in RESOLVED_CONFLICTS."""
    for prefix, label in RESOLVED_CONFLICTS.items():
        match = df["text"].str.startswith(prefix)
        df = df[~match | df["label"].eq(label)]
    conflicts = df.groupby("text")["label"].nunique()
    if (conflicts > 1).any():
        sys.exit(f"same text with different labels, add to RESOLVED_CONFLICTS:\n"
                 f"{conflicts[conflicts > 1].index.str[:80].tolist()}")
    dupes = df["text"].duplicated()
    if dupes.any():
        print(f"dropping {dupes.sum()} exact duplicate reviews")
    return df[~dupes]


def load_train():
    df = pd.read_csv(RAW / "sheet_train.csv").rename(columns={"review_text": "text"})  # the Sheet's header was renamed
    return clean(df[["text", "label"]])


def load_test():
    """The test tab has one block per collector: a name row, then numbered reviews."""
    raw = pd.read_csv(RAW / "sheet_test.csv", header=None, dtype=str).iloc[1:, :4]
    raw.columns = ["no", "text", "label", "source"]
    rows, collector = [], None
    for r in raw.itertuples():
        no = str(r.no).strip()
        if no.isalpha():
            collector = no.title()
            continue
        rows.append({"text": r.text, "label": r.label, "collector": collector,
                     "source": "" if pd.isna(r.source) else str(r.source).strip()})
    df = pd.DataFrame(rows)
    df["text"] = df["text"].fillna("")
    df["label"] = df["label"].fillna("")
    blank = df["text"].str.strip().eq("")
    if blank.any():
        print(f"dropping {blank.sum()} test rows with no review text: "
              f"{df.loc[blank, 'collector'].value_counts().to_dict()}")
    return clean(df[~blank])


def token_lengths(texts):
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    return pd.Series([len(ids) for ids in tok(list(texts))["input_ids"]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="re-download the Sheet tabs")
    if parser.parse_args().refresh:
        refresh()

    labelled = load_train()
    test = load_test()

    leaked = test["text"].isin(labelled["text"])
    if leaked.any():
        print(f"dropping {leaked.sum()} test reviews that also appear in the training labels")
        test = test[~leaked]

    train, val = train_test_split(labelled, test_size=0.15, stratify=labelled["label"], random_state=SEED)

    SPLITS.mkdir(parents=True, exist_ok=True)
    train.to_csv(SPLITS / "train.csv", index=False)
    val.to_csv(SPLITS / "val.csv", index=False)
    test.to_csv(SPLITS / "test.csv", index=False)

    counts = pd.DataFrame({name: df["label"].value_counts() for name, df in
                           (("train", train), ("val", val), ("test", test))}).reindex(LABELS)
    counts.loc["total"] = counts.sum()
    print("\nclass counts per split\n", counts, sep="")
    print("\ntest reviews per collector\n", test["collector"].value_counts(), sep="")

    lengths = token_lengths(pd.concat([train["text"], val["text"], test["text"]]))
    if lengths is not None:
        print(f"\nDistilBERT token lengths: p50={lengths.median():.0f} "
              f"p95={lengths.quantile(0.95):.0f} max={lengths.max()} "
              f"share>128={(lengths > 128).mean():.1%} share>256={(lengths > 256).mean():.1%}")


if __name__ == "__main__":
    main()
