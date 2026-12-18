import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json

from evaluation import K, load_eval_data


def load_autoencoder(data):
    from autoencoder import CHECKPOINT, AutoencoderRecommender
    return AutoencoderRecommender.load(CHECKPOINT, data.pool, data.ids)

def load_pca(data):
    from pca_recommender import PCARecommender
    return PCARecommender.tuned(data.pool, data.ids)

def load_knn(data):
    from knn_recommender import KNNRecommender
    return KNNRecommender.tuned(data.pool).recommend

def load_rf(data):
    from rf_recommender import BEST_FILE, RFRecommender, split_val
    settings = json.loads(BEST_FILE.read_text()) if BEST_FILE.exists() else {}
    return RFRecommender(data.pool, **settings).fit(split_val(data)[0], data.truth).recommend

def load_kmeans(data):
    from kmeans_recommender import KmeansRecommender
    return KmeansRecommender(data.pool).recommend

def load_gm(data):
    from GM_recommender import GMRecommender
    return GMRecommender(data.pool).recommend

def load_metric(data):
    from metric_recommender import Recommender
    rec = Recommender(data.pool)
    return lambda s: [t for t, _ in rec.recommend([s], K)] if s in rec.idx else []

RECOMMENDERS = {
    "Autoencoder": load_autoencoder,
    "PCA": load_pca,
    "KNN": load_knn,
    "Random Forest": load_rf,
    "K-Means": load_kmeans,
    "Gaussian Mixture": load_gm,
    "Metric": load_metric,
}


def pick(prompt, n):
    while True:
        choice = input(prompt).strip().lower()
        if choice == "q":
            return None
        if choice.isdigit() and 1 <= int(choice) <= n:
            return int(choice) - 1
        print(f"Type a number from 1 to {n}, or q to quit.")


def song(info, t):
    r = info.loc[t]
    return f"{r.track_name} - {r.artist_name} ({r.genre_l1})"


def main():
    print("Loading data...")
    data = load_eval_data()
    info = data.pool.set_index("track_id")
    songs = [t for t in data.ids if t in data.truth][:10]
    loaded = {}

    while True:
        print("\nPick a recommender:")
        names = list(RECOMMENDERS)
        for i, name in enumerate(names, 1):
            print(f"  {i}. {name}")
        r = pick("> ", len(names))
        if r is None:
            break
        name = names[r]
        if name not in loaded:
            print(f"Loading {name}...")
            loaded[name] = RECOMMENDERS[name](data)

        print("\nPick a song:")
        for i, t in enumerate(songs, 1):
            print(f"  {i:2d}. {song(info, t)}")
        s = pick("> ", len(songs))
        if s is None:
            break
        seed = songs[s]

        print(f"\n{name}'s top {K} for {song(info, seed)}:")
        for i, t in enumerate(list(loaded[name](seed))[:K], 1):
            print(f"  {i:2d}. {song(info, t)}")

    print("Bye!")


if __name__ == "__main__":
    main()