"""Create the actor-independent and random cross-validation folds."""

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
INDEX_PATH = REPO_ROOT / "data" / "processed" / "index.csv"
OUT_PATH = REPO_ROOT / "splits" / "splits.csv"

SEED = 466
N_FOLDS = 4


def actor_folds(actors):
    """Return a list of (train_actors, val_actors, test_actors) for each fold."""
    rng = np.random.default_rng(SEED)
    males = rng.permutation([a for a in actors if a % 2 == 1]).tolist()
    females = rng.permutation([a for a in actors if a % 2 == 0]).tolist()

    # test group k: 3 males + 3 females
    groups = [(males[3 * k:3 * k + 3], females[3 * k:3 * k + 3]) for k in range(N_FOLDS)]

    folds = []
    for k in range(N_FOLDS):
        test = groups[k][0] + groups[k][1]
        next_males, next_females = groups[(k + 1) % N_FOLDS]
        val = next_males[:2] + next_females[:2]
        train = [a for a in actors if a not in test and a not in val]
        folds.append((sorted(train), sorted(val), sorted(test)))
    return folds


def random_folds(index):
    """Return {fold: Series(performance_id -> role)} for the emotion-stratified random clip split."""
    rng = np.random.default_rng(SEED)
    parts = [[] for _ in range(N_FOLDS)]  # parts[k] = list of per-emotion chunks
    for _, group in index.groupby("emotion_code"):
        ids = rng.permutation(group["performance_id"].to_numpy())
        for k, chunk in enumerate(np.array_split(ids, N_FOLDS)):
            parts[k].append(chunk)

    roles = {}
    for k in range(N_FOLDS):
        role = pd.Series("train", index=index["performance_id"])
        for chunk in parts[k]:
            role[chunk] = "test"
        for chunk in parts[(k + 1) % N_FOLDS]:
            n_val = round(len(chunk) * 2 / 3)  # 2/3 of the next part -> 240 val clips in total
            role[chunk[:n_val]] = "val"
        roles[k + 1] = role
    return roles


def summarize(splits, column):
    counts = splits[column].value_counts()
    line = f"  {column:14s} clips: train {counts.get('train', 0)}, val {counts.get('val', 0)}, test {counts.get('test', 0)}"
    if column.startswith("actor"):
        for role in ("train", "val", "test"):
            actors = sorted(int(a) for a in splits.loc[splits[column] == role, "actor"].unique())
            males = sum(a % 2 == 1 for a in actors)
            line += f"\n      {role:5s} actors ({males}M/{len(actors) - males}F): {actors}"
    test = splits[splits[column] == "test"]
    shares = (test["emotion"].value_counts(normalize=True) * 100).round(1).sort_index()
    line += "\n      test emotion %: " + ", ".join(f"{e} {float(v)}" for e, v in shares.items())
    return line


def check(splits):
    """Stop with an error if any rule is broken."""
    for scheme in ("actor", "random"):
        cols = [f"{scheme}_fold{k}" for k in range(1, N_FOLDS + 1)]
        tested = (splits[cols] == "test").sum(axis=1)
        assert (tested == 1).all(), f"{scheme}: every clip must be tested exactly once"
        for col in cols:
            counts = splits[col].value_counts()
            assert (counts.get("train"), counts.get("val"), counts.get("test")) == (840, 240, 360), f"{col}: wrong sizes {dict(counts)}"
    for k in range(1, N_FOLDS + 1):
        col = f"actor_fold{k}"
        per_role = {r: set(splits.loc[splits[col] == r, "actor"]) for r in ("train", "val", "test")}
        assert not (per_role["train"] & per_role["val"] or per_role["train"] & per_role["test"]
                    or per_role["val"] & per_role["test"]), f"{col}: an actor is in two roles"


def main():
    index = pd.read_csv(INDEX_PATH)
    print(f"Read {len(index)} performances from {INDEX_PATH.relative_to(REPO_ROOT)}")
    actors = sorted(int(a) for a in index["actor"].unique())
    assert len(actors) == 24, f"expected 24 actors, found {len(actors)}"

    splits = index[["performance_id", "actor", "gender", "emotion_code", "emotion"]].copy()

    for k, (train, val, test) in enumerate(actor_folds(actors), start=1):
        role = np.where(splits["actor"].isin(test), "test",
                        np.where(splits["actor"].isin(val), "val", "train"))
        splits[f"actor_fold{k}"] = role

    for k, role in random_folds(index).items():
        splits[f"random_fold{k}"] = splits["performance_id"].map(role)

    check(splits)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(OUT_PATH, index=False)

    print("\nActor-independent folds:")
    for k in range(1, N_FOLDS + 1):
        print(summarize(splits, f"actor_fold{k}"))
    print("\nRandom clip folds:")
    for k in range(1, N_FOLDS + 1):
        print(summarize(splits, f"random_fold{k}"))
    print(f"\nAll checks passed. Saved {OUT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
