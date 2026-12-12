"""
Random forest song recommender (KNN + random forest re-ranker).

KNN alone ranks songs only by how close they sound. Here I use KNN to grab the
100 closest songs as candidates, then a random forest (Lecture 12) predicts which
of those candidates actually share a playlist with the input song, and I keep
the 10 with the highest predicted probability.

Setup:
  - Candidates: the 100 nearest songs from my tuned KNN (results/knn_results/).
  - Features for each (input song, candidate) pair: KNN rank and distance, how
    far apart they are on each audio feature, the candidate's own audio
    features, same genre, same artist, and both songs' popularity.
  - Labels: 1 if the pair shares a playlist, 0 if not.
  - I train only on validation songs: part of them to fit, the rest to pick
    max_depth and min_samples_leaf. Then I refit on the validation songs and
    test once on the test songs, same split as everyone else (evaluation.py).

How to use:
    python src/rf_recommender.py               tune, test, compare to KNN and baselines
    python src/rf_recommender.py <track_id>    top 10 for one song

    rf = RFRecommender(data.pool).fit(seeds, data.truth)
    rf.recommend(track_id)                     -> list of 10 track ids
"""

import json
import sys
import time
from itertools import product

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import evaluation
from evaluation import (K, METRICS, RESULTS, describe, evaluate, load_eval_data,
                        plot_results, save_results, score, success_target)
from knn_recommender import FEATURES, KNNRecommender

ID_COL, NAME_COL, ARTIST_COL, GENRE_COL = "track_id", "track_name", "artist_name", "genre_l1"
POP_COL = "track_popularity"

N_CANDIDATES = 100      # songs KNN hands to the random forest for each input song
TRAIN_SEEDS = 6000      # validation songs used to train (more = slower, barely better)
SEED = 42

# settings tried for the random forest
GRID = {"max_depth": [8, 16, 24, None], "min_samples_leaf": [20, 100]}  # None = no depth limit
N_TREES = 200

OUT_DIR = RESULTS / "rf_results"
BEST_FILE = OUT_DIR / "rf_best.json"

FEATURE_NAMES = (["knn_rank", "knn_distance"]
                 + [f"diff_{f}" for f in FEATURES]
                 + [f"cand_{f}" for f in FEATURES]
                 + ["same_genre", "same_artist", "seed_popularity", "cand_popularity"])


class RFRecommender:
    """recommend(song_id) -> list of 10 track ids, re-ranked by a random forest."""

    def __init__(self, pool, n_candidates=N_CANDIDATES, max_depth=12, min_samples_leaf=20,
                 n_trees=N_TREES, k=K):
        self.knn = KNNRecommender.tuned(pool)  # same song pool and scaling as my KNN
        self.ids, self.idx = self.knn.ids, self.knn.idx
        self.k, self.n_candidates = k, n_candidates
        self.settings = {"max_depth": max_depth, "min_samples_leaf": min_samples_leaf}
        self.model = RandomForestClassifier(
            n_estimators=n_trees, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
            max_features="sqrt", n_jobs=-1, random_state=SEED)

        pool = self.knn.pool
        self.audio = self.knn.X[:, :len(FEATURES)]  # scaled audio features (no genre columns)
        self.genre = pool[GENRE_COL].fillna("unknown").to_numpy()
        self.artist = pool[ARTIST_COL].fillna("").str.lower().to_numpy()
        self.pop = pool[POP_COL].fillna(0).to_numpy(dtype=float)
        self._cache = {}

    def candidates(self, song_ids):
        """KNN's nearest songs for each input song (the input song itself removed)."""
        rows = np.array([self.idx[s] for s in song_ids])
        dist, nbrs = self.knn.nn.kneighbors(self.knn.X[rows], n_neighbors=self.n_candidates + 1)
        keep = nbrs != rows[:, None]
        # drop the song itself (usually first) and keep exactly n_candidates per row
        nbrs = np.array([n[m][: self.n_candidates] for n, m in zip(nbrs, keep)])
        dist = np.array([d[m][: self.n_candidates] for d, m in zip(dist, keep)])
        return rows, nbrs, dist

    def features(self, rows, nbrs, dist):
        """One row per (input song, candidate) pair."""
        s = np.repeat(rows, nbrs.shape[1])
        c = nbrs.ravel()
        rank = np.tile(np.arange(nbrs.shape[1]), len(rows))
        X = np.column_stack([
            rank, dist.ravel(),
            np.abs(self.audio[s] - self.audio[c]),
            self.audio[c],
            self.genre[s] == self.genre[c],
            (self.artist[s] == self.artist[c]) & (self.artist[s] != ""),
            self.pop[s], self.pop[c],
        ]).astype(np.float32)
        return X, s, c

    def fit(self, seeds, truth):
        seeds = [t for t in seeds if t in self.idx]
        rows, nbrs, dist = self.candidates(seeds)
        X, s, c = self.features(rows, nbrs, dist)
        y = np.array([self.ids[j] in truth[self.ids[i]] for i, j in zip(s, c)])
        self.model.fit(X, y)
        return self

    def precompute(self, song_ids, batch=2000):
        """Score many songs at once (much faster than one at a time)."""
        todo = [t for t in song_ids if t in self.idx and t not in self._cache]
        for b in range(0, len(todo), batch):
            part = todo[b:b + batch]
            rows, nbrs, dist = self.candidates(part)
            X, _, _ = self.features(rows, nbrs, dist)
            prob = self.model.predict_proba(X)[:, 1].reshape(nbrs.shape)
            best = np.argsort(-prob, axis=1)[:, : self.k]
            for song, nb, order in zip(part, nbrs, best):
                self._cache[song] = [self.ids[j] for j in nb[order]]

    def recommend(self, song_id):
        """One song in -> list of 10 recommended track ids out."""
        if song_id not in self.idx:
            return []
        if song_id not in self._cache:
            self.precompute([song_id])
        return self._cache[song_id]

    __call__ = recommend


def split_val(data):
    """Split the validation songs into a part to train on and a part to pick settings with."""
    val = np.array(data.splits["val"])
    rng = np.random.default_rng(SEED)
    rng.shuffle(val)
    cut = int(0.7 * len(val))
    return list(val[:cut][:TRAIN_SEEDS]), list(val[cut:])


def candidate_ceiling(rf, seeds, truth):
    """Share of songs with at least one real playlist partner among the candidates
    (the best hit rate any re-ranker could get)."""
    rows, nbrs, _ = rf.candidates(seeds)
    return np.mean([any(rf.ids[j] in truth[rf.ids[r]] for j in nb) for r, nb in zip(rows, nbrs)])


def tune(data, fit_seeds, tune_seeds):
    rows = []
    for depth, leaf in product(GRID["max_depth"], GRID["min_samples_leaf"]):
        start = time.perf_counter()
        rf = RFRecommender(data.pool, max_depth=depth, min_samples_leaf=leaf)
        rf.fit(fit_seeds, data.truth)
        rf.precompute(tune_seeds)
        scores = score(rf.recommend, tune_seeds, data.truth)
        rows.append({"max_depth": depth, "min_samples_leaf": leaf,
                     **{m: scores[m] for m in METRICS}})
        print(f"  max_depth={str(depth):<4} min_samples_leaf={leaf:<4} hit_rate={scores.hit_rate:.4f} "
              f"f1={scores.f1:.4f}  ({time.perf_counter() - start:.0f}s)")
    return pd.DataFrame(rows)


def plot_tuning(tuning):
    """Figure: F1 on the held-out validation songs for each random forest setting."""
    import matplotlib.pyplot as plt

    labels = [str(d) if d is not None else "no limit" for d in GRID["max_depth"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    for leaf, g in tuning.groupby("min_samples_leaf"):
        ax.plot(range(len(g)), g.f1, marker="o", label=f"min_samples_leaf = {leaf}")
    ax.set_title("Random forest tuning: F1 on held-out validation songs")
    ax.set_xlabel("max_depth")
    ax.set_ylabel(f"F1 @ {K}")
    ax.set_xticks(range(len(labels)), labels)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "rf_tuning.png", dpi=200)
    return fig


def plot_importance(rf):
    """Figure: which features the random forest relied on most."""
    import matplotlib.pyplot as plt

    imp = pd.Series(rf.model.feature_importances_, index=FEATURE_NAMES).sort_values()
    imp.to_csv(OUT_DIR / "rf_feature_importance.csv", header=["importance"])
    top = imp.tail(15)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top.values, color="#1F77B4")
    ax.set_title("Random forest: top 15 feature importances")
    ax.set_xlabel("Importance (mean decrease in impurity)")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "rf_feature_importance.png", dpi=200)
    return fig


def demo(song_id, data):
    settings = json.loads(BEST_FILE.read_text()) if BEST_FILE.exists() else {}
    rf = RFRecommender(data.pool, **settings).fit(split_val(data)[0], data.truth)
    print("Input song:")
    print(rf.knn.table([song_id]).to_string(index=False))
    recs = rf.recommend(song_id)
    out = rf.knn.table(recs)
    out.index = range(1, len(out) + 1)
    out["shares_a_playlist"] = [t in data.truth.get(song_id, ()) for t in recs]
    print(f"\nTop {K} recommendations (random forest, {rf.settings}):")
    print(out.drop(columns=ID_COL).to_string())


if __name__ == "__main__":
    data = load_eval_data()

    if len(sys.argv) > 1:
        demo(sys.argv[1], data)
        sys.exit()

    from baseline import BASELINES

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    evaluation.RESULTS = OUT_DIR  # save_results / plot_results write into results/rf_results/
    describe(data)

    # 1. pick max_depth and min_samples_leaf using validation songs only
    fit_seeds, tune_seeds = split_val(data)
    print(f"Tuning: training on {len(fit_seeds):,} validation songs, "
          f"checking on {len(tune_seeds):,} others...")
    tuning = tune(data, fit_seeds, tune_seeds)
    save_results(tuning, "rf_tuning")
    best = tuning.sort_values("f1", ascending=False).iloc[0]
    depth = None if pd.isna(best.max_depth) else int(best.max_depth)
    settings = {"max_depth": depth, "min_samples_leaf": int(best.min_samples_leaf)}
    BEST_FILE.write_text(json.dumps(settings, indent=2))
    print(f"\nBest (by F1): {settings}")

    # 2. refit with the best settings, then test once on the test songs
    rf = RFRecommender(data.pool, **settings).fit(fit_seeds + tune_seeds[:TRAIN_SEEDS // 3], data.truth)
    test_seeds = data.splits["test"]
    rf.precompute(test_seeds)
    ceiling = candidate_ceiling(rf, test_seeds, data.truth)
    print(f"Candidate ceiling: {ceiling:.4f} of test songs have a real partner in KNN's top {N_CANDIDATES}")

    knn = KNNRecommender.tuned(data.pool)
    knn.precompute(data.splits["val"] + test_seeds)
    results = evaluate({**BASELINES, "KNN (tuned)": knn.recommend}, data)
    # the forest was trained on validation songs, so only its test score is fair
    rf_row = evaluate({"Random forest": rf.recommend}, data, splits=("test",))
    results = pd.concat([results, rf_row])
    print(f"\n=== Random forest vs KNN and baselines (top {K}) ===")
    print(results.round(4).to_string())
    save_results(results, "rf")

    # 3. proposal's success criterion: 85% better than the best baseline on every metric
    target = success_target(results, BASELINES)
    test = results.loc["test"].loc["Random forest", METRICS]
    print("\nSuccess check (test songs, target = 1.85 x best baseline):")
    for m in METRICS:
        print(f"  {m:9s} RF {test[m]:.4f}  target {target[m]:.4f}  "
              f"{'MET' if test[m] >= target[m] else 'not met'}")

    plot_tuning(tuning)
    plot_importance(rf)
    plot_results(results, BASELINES, target, name="rf", show=False)
    print(f"\nFigures and tables saved in {OUT_DIR}")
