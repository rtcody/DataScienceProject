"""
KNN song recommender.

I treat each song as a point in feature space. Give it one song and it returns
the 10 closest songs. For a playlist, each song finds its neighbors and they vote

Setup:
  - I z-score scale the features so tempo and loudness don't dominate the distance
  - I log transform the skewed features (speechiness, liveness, instrumentalness,
    acousticness, duration)
  - I added genre as one-hot columns with a weight (0 = audio only), since my
    midpoint results showed audio features alone mixed genres.
  - I tuned the distance metric (euclidean, manhattan, cosine from Lecture 11),, and
    genre weight and log transform on the validation songs, then tested once on
    the test songs using evaluation.py (srain/val/test idea as Assignments 4 and 5).
  - Then I use = 10 since with one input song the top 10 is just its 10 nearest neighbors.

How to use:
    python src/knn_recommender.py              tune, test, compare to baselines
    python src/knn_recommender.py <track_id>   top 10 for one song

    knn = KNNRecommender.tuned(data.pool)      uses settings in results/knn_results/
    knn.recommend(track_id)                    -> list of 10 track ids
"""

import json
import sys
from itertools import product

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import evaluation
from evaluation import (K, METRICS, RESULTS, describe, evaluate, load_eval_data, plot_results, save_results, success_target)

ID_COL, NAME_COL, ARTIST_COL, GENRE_COL = "track_id", "track_name", "artist_name", "genre_l1"

# same audio features clean_data.py keeps (and the other recommenders use)
FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness", "liveness", "valence", "tempo", "mode", "duration_ms"]
SKEWED = ["speechiness", "liveness", "instrumentalness", "acousticness", "duration_ms"]

# settings tried on the validation songs
GRID = {
    "metric": ["euclidean", "manhattan", "cosine"],
    "genre_weight": [0.0, 0.5, 1.0, 2.0, 4.0],
    "log_skewed": [False, True],
}
DEFAULT = {"metric": "manhattan", "genre_weight": 0.0, "log_skewed": False}  # midpoint pick

# everything this file saves goes in its own folder so it doesn't get mixed up with the other recommenders
OUT_DIR = RESULTS / "knn_results"
BEST_FILE = OUT_DIR / "knn_best.json"


class KNNRecommender:
    """recommend(song_id) -> list of the 10 most similar track ids (never the song itself)."""

    def __init__(self, pool, metric=DEFAULT["metric"], genre_weight=DEFAULT["genre_weight"], log_skewed=DEFAULT["log_skewed"], k=K):
        self.pool = pool.drop_duplicates(ID_COL).dropna(subset=FEATURES).reset_index(drop=True)
        self.ids = self.pool[ID_COL].to_numpy()
        self.idx = {t: i for i, t in enumerate(self.ids)}
        self.k = k
        self.settings = {"metric": metric, "genre_weight": genre_weight, "log_skewed": log_skewed}
        self._cache = {}

        audio = self.pool[FEATURES].astype(float).copy()
        if log_skewed:
            # log pulls in long right tails so a few extreme songs don't stretch the scale
            for f in SKEWED:
                audio[f] = np.log(audio[f] + (1.0 if f == "duration_ms" else 0.01))
        X = StandardScaler().fit_transform(audio)

        if genre_weight > 0:
            # one column per genre; songs in different genres end up genre_weight farther apart
            genres = pd.get_dummies(self.pool[GENRE_COL]).to_numpy(dtype=float)
            X = np.hstack([X, genre_weight * genres])
        self.X = X

        # brute force: exact, and fast enough for ~25k songs 
        self.nn = NearestNeighbors(metric=metric, algorithm="brute").fit(X)

    @classmethod
    def tuned(cls, pool):
        """Build with the best settings saved by the last tuning run (or DEFAULT if none)."""
        settings = json.loads(BEST_FILE.read_text()) if BEST_FILE.exists() else DEFAULT
        return cls(pool, **settings)

    def precompute(self, song_ids):
        """Look up many songs in one batch (much faster than one at a time)."""
        todo = [s for s in song_ids if s in self.idx and s not in self._cache]
        if todo:
            rows = [self.idx[s] for s in todo]
            # +1 because a song's nearest neighbor is usually itself
            _, nbrs = self.nn.kneighbors(self.X[rows], n_neighbors=self.k + 1)
            for s, r, row in zip(todo, rows, nbrs):
                self._cache[s] = [self.ids[j] for j in row if j != r][: self.k]

    def recommend(self, song_id):
        """One song in -> list of 10 recommended track ids out."""
        if song_id not in self.idx:
            return []  # unknown song: nothing to recommend (counts as a miss)
        if song_id not in self._cache:
            self.precompute([song_id])
        return self._cache[song_id]

    __call__ = recommend  # so the object itself can go straight into evaluate()

    def recommend_playlist(self, song_ids, n_neighbors=25):
        """Several songs in -> 10 out: each song's neighbors vote, closer ones count more."""
        rows = [self.idx[s] for s in song_ids if s in self.idx]
        if not rows:
            raise ValueError("None of the playlist songs are in the song pool.")
        dist, nbrs = self.nn.kneighbors(self.X[rows], n_neighbors=n_neighbors + len(rows))
        seeds, votes = set(rows), {}
        for d_row, n_row in zip(dist, nbrs):
            for d, j in zip(d_row, n_row):
                if j not in seeds:
                    votes[j] = votes.get(j, 0.0) + 1.0 / (1.0 + d)
        top = sorted(votes, key=votes.get, reverse=True)[: self.k]
        return [self.ids[j] for j in top]

    def table(self, song_ids):
        """Names and artists for a list of track ids (for printing a demo)."""
        info = self.pool.set_index(ID_COL)
        return info.loc[list(song_ids), [NAME_COL, ARTIST_COL, GENRE_COL]].reset_index()


def tune(data, grid=GRID):
    """Try every combination of settings on the VALIDATION songs only."""
    seeds = data.splits["val"]
    rows = []
    for metric, gw, log_sk in product(grid["metric"], grid["genre_weight"], grid["log_skewed"]):
        knn = KNNRecommender(data.pool, metric=metric, genre_weight=gw, log_skewed=log_sk)
        knn.precompute(seeds)
        scores = evaluate({"knn": knn.recommend}, data, splits=("val",)).iloc[0]
        rows.append({"metric": metric, "genre_weight": gw, "log_skewed": log_sk,
                     **{m: scores[m] for m in METRICS}})
        print(f"  {metric:9s} genre_weight={gw:<3} log_skewed={str(log_sk):5s} "
              f"hit_rate={scores.hit_rate:.4f} f1={scores.f1:.4f}")
    return pd.DataFrame(rows)


def plot_tuning(tuning, show=True):
    """Figure: validation F1 for every setting tried."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = {"euclidean": "#1F77B4", "manhattan": "#FF7F0E", "cosine": "#2CA02C"}
    for (metric, log_sk), g in tuning.groupby(["metric", "log_skewed"]):
        ax.plot(g.genre_weight, g.f1, marker="o", color=colors[metric],
                ls="--" if log_sk else "-",
                label=f"{metric}{', log skewed features' if log_sk else ''}")
    ax.set_title("KNN tuning: validation F1 by distance metric and genre weight")
    ax.set_xlabel("Genre weight (0 = audio features only)")
    ax.set_ylabel(f"F1 @ {K} (validation songs)")
    ax.set_xticks(sorted(tuning.genre_weight.unique()))
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "knn_tuning_val.png", dpi=200)
    if show:
        plt.show()
    return fig


def demo(song_id, data):
    knn = KNNRecommender.tuned(data.pool)
    print("Input song:")
    print(knn.table([song_id]).to_string(index=False))
    recs = knn.recommend(song_id)
    out = knn.table(recs)
    out.index = range(1, len(out) + 1)
    out["shares_a_playlist"] = [t in data.truth.get(song_id, ()) for t in recs]
    print(f"\nTop {K} recommendations ({knn.settings}):")
    print(out.drop(columns=ID_COL).to_string())


if __name__ == "__main__":
    data = load_eval_data()

    if len(sys.argv) > 1:
        demo(sys.argv[1], data)
        sys.exit()

    from baseline import BASELINES

    # point the shared save_results / plot_results helpers at results/knn_results/
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    evaluation.RESULTS = OUT_DIR

    describe(data)

    # 1. tune on validation songs
    print("Tuning on validation songs...")
    tuning = tune(data)
    save_results(tuning, "knn_tuning")
    best = tuning.sort_values("f1", ascending=False).iloc[0]
    settings = {"metric": best.metric, "genre_weight": float(best.genre_weight), "log_skewed": bool(best.log_skewed)}
    BEST_FILE.write_text(json.dumps(settings, indent=2))
    print(f"\nBest on validation (by F1): {settings}")

    # 2. score once on the test songs, next to the baselines and the audio-only KNN
    knn = KNNRecommender(data.pool, **settings)
    audio_only = KNNRecommender(data.pool, metric=settings["metric"],
                                log_skewed=settings["log_skewed"], genre_weight=0.0)
    for model in (knn, audio_only):
        model.precompute(data.splits["val"] + data.splits["test"])
    models = {**BASELINES, "KNN (audio only)": audio_only.recommend, "KNN (tuned)": knn.recommend}
    results = evaluate(models, data)
    print(f"\n=== KNN vs baselines (top {K}) ===")
    print(results.round(4).to_string())
    save_results(results, "knn")

    # 3. proposal's success criterion: 85% better than the best baseline on every metric
    target = success_target(results, BASELINES)
    test = results.loc["test"].loc["KNN (tuned)", METRICS]
    print("\nSuccess check (test songs, target = 1.85 x best baseline):")
    for m in METRICS:
        print(f"  {m:9s} KNN {test[m]:.4f}  target {target[m]:.4f}  "
              f"{'MET' if test[m] >= target[m] else 'not met'}")

    plot_tuning(tuning, show=False)
    plot_results(results, BASELINES, target, name="knn", show=False)
    print(f"\nFigures and tables saved in {OUT_DIR}")
