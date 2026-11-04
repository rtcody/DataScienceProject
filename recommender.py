import numpy as np
import pandas as pd

MONGO_URI = "mongodb://localhost:27017"
DB = "spotify"
COLLECTION = "tracks"
ID_COL = "track_id"
NAME_COL = "track_name"
ARTIST_COL = "artist_name"
PLAYLIST = ["FILL_IN_track_id_1", "FILL_IN_track_id_2"]

# feature -> importance weight (higher = matters more when scoring)
WEIGHTS = {
    "danceability": 1.0, "energy": 1.5, "valence": 1.2, "acousticness": 1.2,
    "instrumentalness": 1.0, "speechiness": 0.8, "liveness": 0.5,
    "loudness": 1.0, "tempo": 0.8, "mode": 0.4, "key": 0.4,
}
BLEND = 0.5  # 0 = score vs. nearest playlist song only, 1 = score vs. playlist average only


def load_tracks():
    from pymongo import MongoClient
    fields = {"_id": 0, ID_COL: 1, NAME_COL: 1, ARTIST_COL: 1, **{f: 1 for f in WEIGHTS}}
    return pd.DataFrame(list(MongoClient(MONGO_URI)[DB][COLLECTION].find({}, fields)))


class Recommender:
    def __init__(self, df):
        feats = list(WEIGHTS)
        df = df.drop_duplicates(subset=ID_COL).dropna(subset=feats)
        df = df[df["speechiness"] < 0.66].reset_index(drop=True)
        self.df = df
        self.ids = df[ID_COL].to_numpy()
        self.idx = {t: i for i, t in enumerate(self.ids)}

        cols, w = [], []
        for f in feats:
            v = df[f].to_numpy(dtype=float)
            if f == "key":  # pitch class is circular, so encode as a point on a circle
                a = 2 * np.pi * v / 12
                for c in ((np.sin(a) + 1) / 2, (np.cos(a) + 1) / 2):
                    cols.append(c)
                    w.append(WEIGHTS[f] / 2)
            else:
                lo, hi = np.percentile(v, [1, 99])  # clip outliers before scaling to 0-1
                cols.append(np.clip((v - lo) / (hi - lo + 1e-9), 0, 1))
                w.append(WEIGHTS[f])
        self.X = np.column_stack(cols)
        self.w = np.array(w)

    def score(self, playlist_ids):
        seed_idx = [self.idx[s] for s in playlist_ids if s in self.idx]
        if not seed_idx:
            raise ValueError("None of the playlist songs were found in the dataset.")
        S = self.X[seed_idx]

        # features the playlist agrees on count more; mixed features count less
        w = self.w / (0.1 + S.std(axis=0))
        w /= w.sum()

        mean_score = 1 - (np.abs(self.X - S.mean(axis=0)) * w).sum(axis=1)
        nearest = np.full(len(self.X), -np.inf)
        for s in S:
            nearest = np.maximum(nearest, 1 - (np.abs(self.X - s) * w).sum(axis=1))

        scores = BLEND * mean_score + (1 - BLEND) * nearest
        scores[seed_idx] = -1
        return scores

    def recommend(self, playlist_ids, k=10):
        scores = self.score(playlist_ids)
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top]


if __name__ == "__main__":
    rec = Recommender(load_tracks())
    out = pd.DataFrame(rec.recommend(PLAYLIST), columns=[ID_COL, "score"])
    out = out.merge(rec.df[[ID_COL, NAME_COL, ARTIST_COL]], on=ID_COL)
    print(out[[NAME_COL, ARTIST_COL, ID_COL, "score"]].round(4))
