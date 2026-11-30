"""
data_splitter.py  -  Mpala Muzzle project, Week 1
Splits an image table STRICTLY BY animal_id into train / val / test,
so that no animal ever appears in more than one split (zero ID overlap).

Usage (Python):
    from data_splitter import split_by_animal, verify_no_overlap
    df = split_by_animal(df, train=0.70, val=0.15, test=0.15, seed=42)
    verify_no_overlap(df)

Usage (command line):
    python data_splitter.py curated_images.csv splits.csv --train 0.70 --val 0.15 --test 0.15 --seed 42
The input CSV needs at least the columns: path, animal_id
"""
import argparse
import json
import numpy as np
import pandas as pd


def split_by_animal(df, train=0.70, val=0.15, test=0.15, seed=42, id_col="animal_id"):
    """Return a copy of df with a new 'split' column. Whole animals are assigned to one split."""
    if abs(train + val + test - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1, got {train + val + test}")
    animals = np.array(sorted(df[id_col].astype(str).unique()))
    n = len(animals)
    if n < 3:
        raise ValueError(f"Need at least 3 animals to make 3 splits, found {n}")

    rng = np.random.default_rng(seed)
    rng.shuffle(animals)

    n_val = max(1, int(round(n * val)))
    n_test = max(1, int(round(n * test)))
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError("Not enough animals left for training; adjust the ratios.")

    assignment = {}
    for a in animals[:n_train]:
        assignment[a] = "train"
    for a in animals[n_train:n_train + n_val]:
        assignment[a] = "val"
    for a in animals[n_train + n_val:]:
        assignment[a] = "test"

    out = df.copy()
    out[id_col] = out[id_col].astype(str)
    out["split"] = out[id_col].map(assignment)
    return out


def verify_no_overlap(df, id_col="animal_id", split_col="split"):
    """Raise AssertionError if any animal_id appears in more than one split. Returns a summary dict."""
    ids = {s: set(df.loc[df[split_col] == s, id_col]) for s in ["train", "val", "test"]}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = ids[a] & ids[b]
        assert not overlap, f"ID LEAK between {a} and {b}: {sorted(overlap)[:10]}"
    per_animal = df.groupby(id_col)[split_col].nunique()
    assert (per_animal == 1).all(), "Some animals are assigned to more than one split"
    summary = {s: {"animals": len(ids[s]),
                   "images": int((df[split_col] == s).sum())} for s in ids}
    return summary


def main():
    p = argparse.ArgumentParser(description="Split images strictly by animal_id (zero ID overlap).")
    p.add_argument("input_csv")
    p.add_argument("output_csv")
    p.add_argument("--train", type=float, default=0.70)
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df = pd.read_csv(args.input_csv)
    out = split_by_animal(df, args.train, args.val, args.test, args.seed)
    summary = verify_no_overlap(out)
    out.to_csv(args.output_csv, index=False)
    print(json.dumps(summary, indent=2))
    print("Zero animal_id overlap across splits: VERIFIED")


if __name__ == "__main__":
    main()
