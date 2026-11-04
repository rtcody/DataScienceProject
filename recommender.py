import numpy as np
import pandas as pd
from pymongo import MongoClient

MONGO_URI = "mongodb://localhost:27017"
DB = "spotify"
TRACKS_COLLECTION = "tracks"
ID_COL = "track_id"
NAME_COL = "track_name"
POP_COL = "FILL_IN_popularity_column"
FEATURES = ["danceability", "energy", "key", "loudness", "mode", "speechiness",
            "acousticness", "instrumentalness", "liveness", "valence", "tempo"]

COOC_COLLECTION = "FILL_IN_cooccurrence_collection"
COOC_ID_FIELD = "FILL_IN_field_with_test_song_id"
COOC_LIST_FIELD = "FILL_IN_field_with_list_of_cooccurring_song_ids"

PLAYLIST = ["FILL_IN_track_id_1", "FILL_IN_track_id_2"]
N_TEST = 100
K = 10
SEED = 42

db = MongoClient(MONGO_URI)[DB]
df = pd.DataFrame(list(db[TRACKS_COLLECTION].find(
    {}, {"_id": 0, ID_COL: 1, NAME_COL: 1, POP_COL: 1, **{f: 1 for f in FEATURES}})))

X = df[FEATURES].to_numpy(dtype=float)
X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0) + 1e-9)

id_to_idx = {t: i for i, t in enumerate(df[ID_COL])}
ids = df[ID_COL].to_numpy()
rng = np.random.default_rng(SEED)


def content_recommender(seed_ids, k=K):
    seed_idx = [id_to_idx[s] for s in seed_ids if s in id_to_idx]
    profile = X[seed_idx].mean(axis=0)
    scores = 1 - np.abs(X - profile).mean(axis=1)
    scores[seed_idx] = -1
    top = np.argsort(-scores)[:k]
    return list(zip(ids[top], scores[top]))


def random_baseline(seed_ids, k=K):
    return [(ids[i], 0.0) for i in rng.choice(len(ids), k, replace=False)]


popular_ids = df.sort_values(POP_COL, ascending=False)[ID_COL].tolist()


def popularity_baseline(seed_ids, k=K):
    out = [t for t in popular_ids[:k + len(seed_ids)] if t not in seed_ids]
    return [(t, 0.0) for t in out[:k]]


MODELS = {
    "content_based": content_recommender,
    "random": random_baseline,
    "popularity": popularity_baseline,
    # "teammate_model": their_function,  # function(seed_ids, k) -> [(track_id, score), ...]
}


def metrics(recommended, relevant, k=K):
    hits = len(set(recommended) & relevant)
    p = hits / k
    r = hits / len(relevant)
    f1 = 2 * p * r / (p + r) if hits else 0.0
    return {"hit_rate": int(hits > 0), "precision": p, "recall": r, "f1": f1}


cooc = {}
for doc in db[COOC_COLLECTION].find({}, {"_id": 0, COOC_ID_FIELD: 1, COOC_LIST_FIELD: 1}):
    tid = doc[COOC_ID_FIELD]
    rel = {t for t in doc[COOC_LIST_FIELD] if t in id_to_idx and t != tid}
    if tid in id_to_idx and rel:
        cooc[tid] = rel

test_songs = rng.choice(list(cooc), min(N_TEST, len(cooc)), replace=False)

rows = []
for name, model in MODELS.items():
    for t in test_songs:
        recs = [tid for tid, _ in model([t])]
        rows.append({"model": name, **metrics(recs, cooc[t])})

print(pd.DataFrame(rows).groupby("model").mean().round(4))

top10 = content_recommender(PLAYLIST)
top10 = pd.DataFrame(top10, columns=[ID_COL, "score"]).merge(df[[ID_COL, NAME_COL]], on=ID_COL)
print(top10[[NAME_COL, ID_COL, "score"]].round(4))
