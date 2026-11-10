"""
KNN song recommender.

The Idea is that every song is a point in feature space. For each song on the
playlist, find its K nearest neighbors, then let the playlist songs vote on
candidates, the same majority-vote idea KNN uses for classification (Iris
example), adapted to recommendation since we have no class labels to predict.

Choices I picked are:
  - Z-score standardization (StandardScaler): Churn comparison shows
    KNN with K=1 jumps from 0.22 to 0.41 test AP just by z-normalizing, and the
    KNN notebook explains why: big-range features (tempo, loudness) would
    dominate the distance otherwise.
  - Distance metric: Euclidean, Manhattan, or cosine (the three from Lecture 11),
    picked on validation songs instead of guessed.
  - Vote type: "uniform" = plain majority vote, "distance" = closer neighbors
    count more (same two options as KNeighborsClassifier's `weights`).
  - Choosing K: Start with a small K, plot the error rate, balance bias and
    variance (from Lecture 11), done on a validation set and then evaluated ONCE on
    a held-out test set
"""

import os

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

SEED = 42

DB = "spotify"
TRACKS = "tracks"
PAIRS = "pairs"
ID_COL = "track_id"
NAME_COL = "track_name"
ARTIST_COL = "artist_name"
PLAYLIST = ["FILL_IN_track_id_1", "FILL_IN_track_id_2"]

# same audio features metric_recommender.py uses, so the two models are compared fairly
FEATURES = [
    "danceability", "energy", "valence", "acousticness", "instrumentalness",
    "speechiness", "liveness", "loudness", "tempo", "mode",
]

# defaults; tune() below picks better values from validation songs
N_NEIGHBORS = 25       # K = neighbors looked up per playlist song
METRIC = "euclidean"   # "euclidean", "manhattan", or "cosine"
VOTE = "distance"      # "distance" or "uniform"
TOP_N = 10             # the proposal evaluates the top 10 recommendations


def get_db():
    from pymongo import MongoClient
    uri = os.environ.get("MONGO_URI")
    if not uri:
        raise RuntimeError('Set MONGO_URI first, e.g.  export MONGO_URI="mongodb+srv://..."')
    return MongoClient(uri)[DB]


def load_tracks():
    fields = {"_id": 0, ID_COL: 1, NAME_COL: 1, ARTIST_COL: 1, **{f: 1 for f in FEATURES}}
    return pd.DataFrame(list(get_db()[TRACKS].find({}, fields)))


def load_pairs():
    """Playlist co-occurrence: each row means track_id_a and track_id_b share a playlist."""
    fields = {"_id": 0, "track_id_a": 1, "track_id_b": 1}
    return pd.DataFrame(list(get_db()[PAIRS].find({}, fields)))


class KNNRecommender:
    def __init__(self, df, n_neighbors=N_NEIGHBORS, metric=METRIC, vote=VOTE):
        # clean_data.py already does this; kept as a safety net
        df = df.drop_duplicates(subset=ID_COL).dropna(subset=FEATURES).reset_index(drop=True)
        self.df = df
        self.ids = df[ID_COL].to_numpy()
        self.idx = {t: i for i, t in enumerate(self.ids)}
        self.n_neighbors = n_neighbors
        self.vote = vote

        # Standardize every feature to mean 0, std 1 so they all count equally.
        # This uses only audio features (no playlist info), so nothing from the
        # evaluation pairs leaks into the scaler.
        self.scaler = StandardScaler()
        self.X = self.scaler.fit_transform(df[FEATURES].to_numpy(dtype=float))
        self.set_metric(metric)

    def set_metric(self, metric):
        # kd-tree speeds up lookups; it doesn't support cosine, so cosine uses brute force
        algorithm = "brute" if metric == "cosine" else "kd_tree"
        self.metric = metric
        self.nn = NearestNeighbors(metric=metric, algorithm=algorithm).fit(self.X)

    def score(self, playlist_ids):
        seed_idx = [self.idx[s] for s in playlist_ids if s in self.idx]
        if not seed_idx:
            raise ValueError("None of the playlist songs were found in the dataset.")

        # ask for extra neighbors so we still have K left after removing the seeds themselves
        n = min(self.n_neighbors + len(seed_idx), len(self.X))
        dist, nbrs = self.nn.kneighbors(self.X[seed_idx], n_neighbors=n)

        seeds = set(seed_idx)
        votes = {}
        for d_row, n_row in zip(dist, nbrs):
            kept = [(d, j) for d, j in zip(d_row, n_row) if j not in seeds][: self.n_neighbors]
            for d, j in kept:
                weight = 1.0 if self.vote == "uniform" else 1.0 / (1.0 + d)
                votes[j] = votes.get(j, 0.0) + weight

        # divide by playlist size so scores are comparable across playlists
        return {j: v / len(seed_idx) for j, v in votes.items()}

    def recommend(self, playlist_ids, k=TOP_N):
        votes = self.score(playlist_ids)
        top = sorted(votes.items(), key=lambda kv: -kv[1])[:k]
        return [(self.ids[j], float(v)) for j, v in top]



#----------------Choosing K, metric, and vote type----------------

def build_cooccurrence(pairs):
    """track_id -> set of track_ids it shares a playlist with."""
    co = {}
    for a, b in zip(pairs["track_id_a"], pairs["track_id_b"]):
        co.setdefault(a, set()).add(b)
        co.setdefault(b, set()).add(a)
    return co


def split_songs(co, val_frac=0.5, n_max=2000, seed=SEED):
    """Split playlist songs into validation (for tuning) and test (touched once at the end).
    Rylan's harness builds the official test set; this is only for picking K."""
    songs = sorted(co)
    order = np.random.default_rng(seed).permutation(len(songs))[: 2 * n_max]
    cut = int(len(order) * val_frac)
    return [songs[i] for i in order[:cut]], [songs[i] for i in order[cut:]]


def hit_rate(rec, test_songs, co, k=TOP_N):
    """Give the model one song; it's a hit if any of the top k shares a playlist with it
    (the evaluation described in the proposal). Rylan's metrics are the official ones."""
    hits, used = 0, 0
    for s in test_songs:
        if s not in rec.idx:
            continue
        recs = {t for t, _ in rec.recommend([s], k=k)}
        hits += bool(recs & co.get(s, set()))
        used += 1
    return hits / used if used else float("nan")


def tune(rec, val_songs, co, ks=(1, 3, 5, 10, 25, 50, 100, 200),
         metrics=("euclidean", "manhattan", "cosine"), votes=("uniform", "distance")):
    """Try every combination on the VALIDATION songs and return a results table."""
    rows = []
    for metric in metrics:
        rec.set_metric(metric)
        for vote in votes:
            rec.vote = vote
            for k in ks:
                rec.n_neighbors = k
                rows.append({"metric": metric, "vote": vote, "K": k,
                             "hit_rate": hit_rate(rec, val_songs, co)})
    return pd.DataFrame(rows)


def plot_tuning(results):
    """Hit rate vs K for each metric/vote combo (like the error-rate plot in the KNN notebook)."""
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    for (metric, vote), g in results.groupby(["metric", "vote"]):
        plt.plot(g["K"], g["hit_rate"], marker="o", label=f"{metric}, {vote}")
    plt.xscale("log")
    plt.title("Validation Hit Rate vs. K")
    plt.xlabel("K (neighbors per playlist song)")
    plt.ylabel(f"Hit rate @ {TOP_N}")
    plt.legend()
    plt.show()


def apply_best(rec, results):
    best = results.loc[results["hit_rate"].idxmax()]
    rec.set_metric(best["metric"])
    rec.vote = best["vote"]
    rec.n_neighbors = int(best["K"])
    return best


if __name__ == "__main__":
    tracks = load_tracks()
    print(f"loaded {len(tracks):,} tracks")
    rec = KNNRecommender(tracks)

    co = build_cooccurrence(load_pairs())
    val_songs, test_songs = split_songs(co)
    print(f"{len(co):,} playlist songs -> {len(val_songs)} validation, {len(test_songs)} test")

    results = tune(rec, val_songs, co)
    print(results.pivot_table(index="K", columns=["metric", "vote"], values="hit_rate").round(3))
    print("best:", apply_best(rec, results).to_dict())
    print("test hit rate (run once):", round(hit_rate(rec, test_songs, co), 3))
    plot_tuning(results)

    # example: recommendations for one random playlist song
    example = [val_songs[0]] if PLAYLIST[0].startswith("FILL_IN") else PLAYLIST
    out = pd.DataFrame(rec.recommend(example), columns=[ID_COL, "score"])
    out = out.merge(rec.df[[ID_COL, NAME_COL, ARTIST_COL]], on=ID_COL)
    print(out[[NAME_COL, ARTIST_COL, ID_COL, "score"]].round(4))
