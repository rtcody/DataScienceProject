from pathlib import Path
from pymongo import MongoClient

import numpy as np
import pandas as pd
import sys

MONGO_URI = "mongodb+srv://DataSciUser:myawesomepassword@datascience.9vazhde.mongodb.net/"

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "features"
OUT = ROOT / "data" / "processed"


if not (RAW / "spotify_audio_features.csv").exists():
    from evaluation import load_data
    print("Kaggle files not found, downloading the cleaned data from MongoDB instead")
    load_data()
    sys.exit()

FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
            "instrumentalness", "liveness", "valence", "tempo", "mode", "duration_ms"]

audio = pd.read_csv(RAW / "spotify_audio_features.csv", usecols=["track_id"] + FEATURES)
names = pd.read_csv(RAW / "spotify_features.csv", usecols=["track_id", "title", "track_artist"]) \
          .rename(columns={"title": "track_name", "track_artist": "artist_name"})
genre = pd.read_csv(RAW / "spotify_genre_tags.csv", usecols=["track_id", "genre_l1"])
pop = pd.read_csv(RAW / "spotify_popularity_metrics.csv", usecols=["track_id", "track_popularity"])
pairs = pd.read_csv(RAW / "spotify_playlist_cooccurrence.csv",
                    usecols=["track_id_a", "track_id_b", "same_artist"])

tracks = audio
for df in (names, genre, pop):
    tracks = tracks.merge(df.drop_duplicates("track_id"), on="track_id", how="left")

for df, cols in [(tracks, ["track_id"]), (pairs, ["track_id_a", "track_id_b"])]:
    for c in cols:
        df[c] = df[c].str.replace("spotify:track:", "", regex=False)
print(f"raw: {len(tracks):,} tracks, {len(pairs):,} playlist pairs")

tracks = tracks.drop_duplicates("track_id")
tracks = tracks.dropna(subset=FEATURES + ["track_name", "artist_name"])
tracks = tracks[tracks.tempo > 0]               # tempo 0 = Spotify couldn't detect one
tracks = tracks[tracks.speechiness <= 0.66]     # > 0.66 = spoken word (Spotify docs)
tracks = tracks[tracks.duration_ms >= 30_000]   # skits, intros, sound effects

in_playlists = set(pairs.track_id_a) | set(pairs.track_id_b)
tracks["title_key"] = tracks.track_name.str.lower().str.replace(r"\s[-(\[].*$", "", regex=True).str.strip()
tracks["artist_key"] = tracks.artist_name.str.lower().str.strip()
tracks["in_playlists"] = tracks.track_id.isin(in_playlists)
tracks = tracks.sort_values(["in_playlists", "track_popularity"], ascending=False)
kept = tracks.groupby(["title_key", "artist_key"]).track_id.transform("first")
is_dupe = kept != tracks.track_id
remap = dict(zip(tracks.track_id[is_dupe], kept[is_dupe]))   # dropped id -> kept id
tracks = tracks[~is_dupe].drop(columns=["title_key", "artist_key", "in_playlists"])
print(f"clean: {len(tracks):,} tracks ({len(remap):,} duplicate releases removed)")

for c in ["track_id_a", "track_id_b"]:
    pairs[c] = pairs[c].map(remap).fillna(pairs[c])
valid = set(tracks.track_id)
pairs = pairs[pairs.track_id_a.isin(valid) & pairs.track_id_b.isin(valid)
              & (pairs.track_id_a != pairs.track_id_b)].copy()
a, b = pairs.track_id_a.to_numpy(), pairs.track_id_b.to_numpy()
pairs["track_id_a"], pairs["track_id_b"] = np.minimum(a, b), np.maximum(a, b)
pairs = pairs.drop_duplicates(["track_id_a", "track_id_b"])

OUT.mkdir(parents=True, exist_ok=True)
tracks.to_csv(OUT / "tracks_clean.csv", index=False)
pairs.to_csv(OUT / "pairs_clean.csv", index=False)
in_pool = len(set(pairs.track_id_a) | set(pairs.track_id_b))
print(f"saved: {len(tracks):,} tracks, {len(pairs):,} playlist pairs "
      f"covering {in_pool:,} of {len(in_playlists):,} playlist songs")

# Only the playlist songs go to Atlas (the free tier is 512 MB); the full catalog stays in the CSV
playlist_tracks = tracks[tracks.track_id.isin(set(pairs.track_id_a) | set(pairs.track_id_b))]

db = MongoClient(MONGO_URI)["spotify"]
for name, df in [("tracks", playlist_tracks), ("pairs", pairs)]:
    db[name].drop()
    docs = df.astype(object).where(df.notna(), None).to_dict("records")
    for i in range(0, len(docs), 50_000):
        db[name].insert_many(docs[i:i + 50_000])
db.tracks.create_index("track_id", unique=True)
db.pairs.create_index("track_id_a")
db.pairs.create_index("track_id_b")
print(f"mongo: {db.tracks.count_documents({}):,} tracks, {db.pairs.count_documents({}):,} pairs "
      f"in database 'spotify'")