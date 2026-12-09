import os
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


K = 10
MIN_RELEVANT = 5
SPLIT_SEED = 42

ROOT = Path(__file__).resolve().parent.parent
LOCAL_COPY = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

METRICS = ["hit_rate", "precision", "recall", "f1"]

class EvalData:
    def __init__(self, pool, pairs, ids, truth, splits):
        self.pool = pool
        self.pairs = pairs
        self.ids = ids
        self.truth = truth
        self.splits = splits

def load_data():
    """Read the local CSV copy if it exists, otherwise download from MongoDB once."""
    pool_file, pairs_file = LOCAL_COPY / "db_tracks.csv", LOCAL_COPY / "db_pairs.csv"
    if pool_file.exists() and pairs_file.exists():
        return pd.read_csv(pool_file), pd.read_csv(pairs_file)

    from pymongo import MongoClient
    uri = os.environ.get("MONGO_URI")
    if not uri:
        raise RuntimeError("Set the MONGO_URI environment variable to download the data.")
    print("downloading from MongoDB (first run only, ~1 min)...")
    db = MongoClient(uri)["spotify"]
    pool = pd.DataFrame(list(db.tracks.find({}, {"_id": 0})))
    pairs = pd.DataFrame(list(db.pairs.find({}, {"_id": 0, "track_id_a": 1, "track_id_b": 1})))
    LOCAL_COPY.mkdir(parents=True, exist_ok=True)
    pool.to_csv(pool_file, index=False)
    pairs.to_csv(pairs_file, index=False)
    return pool, pairs

def build_truth(pairs):
    truth = {}
    for a, b in zip(pairs.track_id_a, pairs.track_id_b):
        truth.setdefault(a, set()).add(b)
        truth.setdefault(b, set()).add(a)
    return truth

def make_splits(ids, truth):
    eligible = sorted(t for t in ids if len(truth.get(t, ())) >= MIN_RELEVANT)
    is_val = np.random.default_rng(SPLIT_SEED).random(len(eligible)) < 0.5
    return {
        "val": [s for s, v in zip(eligible, is_val) if v],
        "test": [s for s, v in zip(eligible, is_val) if not v],
    }

def load_eval_data():
    """Call once per run and pass the result around."""
    pool, pairs = load_data()
    if not pool.track_id.is_unique:
        raise ValueError(f"{pool.track_id.duplicated().sum()} duplicate track_ids in pool")
    ids = pool.track_id.to_numpy()

    # Only count playlist matches the models could actually recommend.
    in_pool = pairs.track_id_a.isin(ids) & pairs.track_id_b.isin(ids)
    if not in_pool.all():
        print(f"dropped {(~in_pool).sum():,} pairs with a track not in the pool")
    pairs = pairs[in_pool & (pairs.track_id_a != pairs.track_id_b)]

    truth = build_truth(pairs)
    splits = make_splits(ids, truth)
    return EvalData(pool, pairs, ids, truth, splits)

def describe(data):
    eligible = data.splits["val"] + data.splits["test"]
    avg_truth = np.mean([len(data.truth[s]) for s in eligible])
    print(f"{len(data.ids):,} songs in pool | {len(eligible):,} seeds "
          f"({len(data.splits['val']):,} val, {len(data.splits['test']):,} test) | "
          f"avg {avg_truth:.0f} ground-truth songs per seed")
    print(f"expected random precision@{K} (math check): {avg_truth / (len(data.ids) - 1):.4f}\n")

def score(recommend, seeds, truth):
    """recommend(seed) -> list of track_ids. Averages the 4 metrics over all seeds."""
    rows = []
    for s in seeds:
        recs = list(recommend(s))[:K]
        if s in recs:
            raise ValueError(f"recommender returned the seed itself ({s})")
        correct = truth[s]
        hits = sum(t in correct for t in recs)
        p, r = hits / K, hits / len(correct)
        rows.append((hits > 0, p, r, 2 * p * r / (p + r) if hits else 0.0))
    return pd.DataFrame(rows, columns=METRICS).mean()

def evaluate(recommenders, data, splits=("val", "test")):
    """recommenders: {name: recommend function}. Returns one row per (split, model)."""
    rows = {}
    for split in splits:
        seeds = data.splits[split]
        for name, recommend in recommenders.items():
            start = time.perf_counter()
            row = score(recommend, seeds, data.truth)
            row["ms_per_seed"] = 1000 * (time.perf_counter() - start) / len(seeds)
            rows[(split, name)] = row
    results = pd.DataFrame(rows).T
    results.index.names = ["split", "model"]
    return results

def success_target(results, baselines, split="test", lift=0.85):
    """Proposal's bar: 85% higher than the best baseline on each metric."""
    return (1 + lift) * results.loc[split].loc[list(baselines), METRICS].max()

def save_results(results, name):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.csv"
    results.to_csv(path)
    print(f"Saved to {path}")


def plot_results(results, baselines, target=None, split="test", name="results", show=True):
    df = results.loc[split]
    colors = ["#8C8C8C" if m in baselines else "#1F77B4" for m in df.index]
    labels = {"hit_rate": "Hit rate", "precision": "Precision", "recall": "Recall", "f1": "F1"}

    fig, axes = plt.subplots(2, 2, figsize=(max(10, 1.6 * len(df)), 7))
    for ax, (col, title) in zip(axes.flat, labels.items()):
        bars = ax.bar(df.index, df[col], color=colors)
        ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=2)
        top = df[col].max()
        if target is not None:
            ax.axhline(target[col], ls="--", color="#D62728", lw=1.2,
                       label=f"85% target ({target[col]:.4f})")
            ax.legend(fontsize=8, loc="upper left")
            top = max(top, target[col])
        ax.set_ylim(0, top * 1.2)
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=20 if len(df) > 4 else 0)

    fig.suptitle(f"{split.title()} seeds (top {K})", fontsize=13)
    fig.tight_layout()
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / f"{name}_{split}.png", dpi=200)
    if show:
        plt.show()
    return fig