import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import evaluation
from evaluation import RESULTS, describe, evaluate, load_eval_data, plot_results, save_results, success_target
from baseline import BASELINES

MONGO_URI = "mongodb+srv://DataSciUser:myawesomepassword@datascience.9vazhde.mongodb.net/"
LOCAL_DIR = os.environ.get("LOCAL_DIR", "data/processed")
DB = "spotify"
TRACKS_COLLECTION = "tracks"
PAIRS_COLLECTION = "pairs"
ID_COL = "track_id"
NAME_COL = "track_name"
ARTIST_COL = "artist_name"
GENRE_COL = "genre_l1"
POP_COL = "track_popularity"
 
PLAYLIST = ["0oU8abbfuFb4VPaN24ZxaN","2AYEOC02WLhUiOoaig2SEH","5mkGfmJGFZpwK9nA5amOhv","3W2ZcrRsInZbjWylOi6KhZ","48S3Pfu533qMMgHXmV1ruh"]  # songs in your playlist
 
RUN_RECOMMEND = True   # print top 10 recommendations for PLAYLIST
RUN_METRICS = True     # run hit rate / precision / recall / F1 against the baselines
N_TEST = 1000          # number of starting songs for the metrics
K = 10                 # recommendations per song
MIN_PARTNERS = 5       # starting song must share a playlist with at least this many songs
SEED = 42
OUT_DIR = "results"
 
# feature -> importance weight (higher = matters more when scoring)
WEIGHTS = {
    "danceability": 1.0, "energy": 1.5, "valence": 1.2, "acousticness": 1.2,
    "instrumentalness": 1.0, "speechiness": 0.8, "liveness": 0.5,
    "loudness": 1.0, "tempo": 0.8, "mode": 0.4, "duration_ms": 0.3,
}
GENRE_WEIGHT = 1.0  # penalty for songs whose genre doesn't match the playlist
BLEND = 0.5         # 0 = score vs. nearest playlist song only, 1 = score vs. playlist average only
 
 
class Recommender:
    def __init__(self, df):
        df = df.drop_duplicates(subset=ID_COL).dropna(subset=list(WEIGHTS)).reset_index(drop=True)
        self.df = df
        self.ids = df[ID_COL].to_numpy()
        self.idx = {t: i for i, t in enumerate(self.ids)}
        self.genre = df[GENRE_COL].fillna("unknown").to_numpy()
 
        cols = []
        for f in WEIGHTS:
            v = df[f].to_numpy(dtype=float)
            lo, hi = np.percentile(v, [1, 99])  # clip outliers before scaling to 0-1
            cols.append(np.clip((v - lo) / (hi - lo + 1e-9), 0, 1))
        self.X = np.column_stack(cols)
        self.w = np.array(list(WEIGHTS.values()))
 
    def _genre_match(self, g):
        return ((self.genre == g) & (g != "unknown")).astype(float)
 
    def score(self, playlist_ids):
        seed_idx = [self.idx[s] for s in playlist_ids if s in self.idx]
        if not seed_idx:
            raise ValueError("None of the playlist songs were found in the dataset.")
        S = self.X[seed_idx]
 
        # features the playlist agrees on count more; mixed features count less
        w = self.w / (0.1 + S.std(axis=0))
        total = w.sum() + GENRE_WEIGHT
        w, gw = w / total, GENRE_WEIGHT / total
 
        # genre: share of playlist songs that have the same genre as each candidate
        seed_genres = self.genre[seed_idx]
        genre_share = sum(self._genre_match(g) for g in seed_genres) / len(seed_genres)
 
        mean_score = 1 - (np.abs(self.X - S.mean(axis=0)) * w).sum(axis=1) - gw * (1 - genre_share)
        nearest = np.full(len(self.X), -np.inf)
        for s, g in zip(S, seed_genres):
            d = (np.abs(self.X - s) * w).sum(axis=1) + gw * (1 - self._genre_match(g))
            nearest = np.maximum(nearest, 1 - d)
 
        scores = BLEND * mean_score + (1 - BLEND) * nearest
        scores[seed_idx] = -1
        return scores
 
    def recommend(self, playlist_ids, k=K):
        scores = self.score(playlist_ids)
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top]
 
    def recommend_table(self, playlist_ids, k=K):
        out = pd.DataFrame(self.recommend(playlist_ids, k), columns=[ID_COL, "score"])
        out = out.merge(self.df[[ID_COL, NAME_COL, ARTIST_COL]], on=ID_COL, how="left")
        out.index = range(1, len(out) + 1)
        return out[[NAME_COL, ARTIST_COL, ID_COL, "score"]].round(4)
 
 
def load_data(need_pairs):
    if MONGO_URI:
        from pymongo import MongoClient
        try:
            import certifi
            db = MongoClient(MONGO_URI, tlsCAFile=certifi.where())[DB]
        except ImportError:
            db = MongoClient(MONGO_URI)[DB]
        tracks = pd.DataFrame(list(db[TRACKS_COLLECTION].find({}, {"_id": 0})))
        pairs = None
        if need_pairs:
            pairs = pd.DataFrame(list(db[PAIRS_COLLECTION].find({}, {"_id": 0, "track_id_a": 1, "track_id_b": 1})))
        return tracks, pairs
 
    print(f"MONGO_URI not set, reading CSV files from '{LOCAL_DIR}'")
    pairs = pd.read_csv(os.path.join(LOCAL_DIR, "pairs_clean.csv"))
    tracks = pd.read_csv(os.path.join(LOCAL_DIR, "tracks_clean.csv"))
    # Atlas only holds songs that appear in playlist pairs, so do the same here
    in_pairs = set(pairs.track_id_a) | set(pairs.track_id_b)
    tracks = tracks[tracks[ID_COL].isin(in_pairs)].reset_index(drop=True)
    return tracks, pairs
 
 
def build_answer_key(pairs, valid_ids):
    a = pd.concat([pairs.track_id_a, pairs.track_id_b], ignore_index=True)
    b = pd.concat([pairs.track_id_b, pairs.track_id_a], ignore_index=True)
    both = pd.DataFrame({"a": a, "b": b})
    both = both[both.a.isin(valid_ids) & both.b.isin(valid_ids)]
    return both.groupby("a")["b"].agg(set).to_dict()
 
 
def metrics(recs, relevant):
    hits = len(set(recs) & relevant)
    p = hits / K
    r = hits / len(relevant)
    f1 = 2 * p * r / (p + r) if hits else 0.0
    return {"hit_rate": float(hits > 0), "precision": p, "recall": r, "f1": f1}
 
 
def run_metrics(rec, pairs):
    pool = rec.df
    all_ids = pool[ID_COL].to_numpy()
    rng = np.random.default_rng(SEED)
 
    key = build_answer_key(pairs, set(all_ids))
    eligible = sorted(t for t, s in key.items() if len(s) >= MIN_PARTNERS)
    starts = rng.choice(eligible, min(N_TEST, len(eligible)), replace=False)
    print(f"{len(eligible):,} eligible starting songs, testing {len(starts):,}")
 
    popular = pool.sort_values(POP_COL, ascending=False)[ID_COL].tolist()
    genre_of = dict(zip(pool[ID_COL], pool[GENRE_COL]))
    by_genre = pool.groupby(GENRE_COL)[ID_COL].apply(list).to_dict()
    name_of = dict(zip(pool[ID_COL], pool[NAME_COL]))
    artist_of = dict(zip(pool[ID_COL], pool[ARTIST_COL]))
 
    def pick(candidates, start):
        candidates = [c for c in candidates if c != start]
        return list(rng.choice(candidates, K, replace=False))
 
    my_recs = {s: rec.recommend([s], K) for s in starts}
 
    models = {
        "My recommender": lambda s: [t for t, _ in my_recs[s]],
        #"Random": lambda s: pick(all_ids, s),
        #"Most popular": lambda s: pick(popular[:K + 1], s),
        #"Random same genre": lambda s: pick(by_genre.get(genre_of[s], all_ids), s),
        # teammates: "KMeans k=5": lambda s: their_function(s),  # must return a list of K track ids
    }
 
    rows = []
    for name, model in models.items():
        for s in starts:
            rows.append({"model": name, **metrics(model(s), key[s])})
    table = pd.DataFrame(rows).groupby("model").mean().reindex(list(models))
 
    lists = []
    for s in starts:
        for rank, (t, sc) in enumerate(my_recs[s], 1):
            lists.append({"starting_song": name_of[s], "starting_artist": artist_of[s],
                          "starting_id": s, "rank": rank, "recommended_song": name_of[t],
                          "recommended_artist": artist_of[t], "recommended_id": t,
                          "score": round(sc, 4), "correct": t in key[s]})
    return table, pd.DataFrame(lists)
 
 
def plot(table, path):
    titles = {"hit_rate": "Hit Rate", "precision": "Precision", "recall": "Recall", "f1": "F1 Score"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    colors = ["#1f77b4"] + ["#9aa0a6"] * (len(table) - 1)
    for ax, col in zip(axes.flat, titles):
        bars = ax.bar(table.index, table[col], color=colors)
        ax.set_title(titles[col])
        ax.set_ylim(0, max(table[col].max() * 1.2, 0.01))
        ax.tick_params(axis="x", rotation=20)
        for b, v in zip(bars, table[col]):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
 
 
if __name__ == "__main__":
    data = load_eval_data()

    evaluation.RESULTS = RESULTS / "metric_results"
    evaluation.RESULTS.mkdir(parents=True, exist_ok=True)

    describe(data)

    rec = Recommender(data.pool)
    metric_rec = lambda s: [t for t, _ in rec.recommend([s], K)] if s in rec.idx else []
    models = {**BASELINES, "Metric": metric_rec}
    results = evaluate(models, data)
    print("-------Metric vs Baselines-------")
    print(results)
    save_results(results, "metric")

    target = success_target(results, BASELINES)
    plot_results(results, BASELINES, target, name="metric", show=False)
    print(f"All plots saved to {evaluation.RESULTS}")