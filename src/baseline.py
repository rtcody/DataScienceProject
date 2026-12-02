import numpy as np

from evaluation import *

data = load_eval_data()
ids, pool = data.ids, data.pool

random_rng = np.random.default_rng(0)
genre_rng = np.random.default_rng(1)


def random_recs(seed):
    picks = ids[random_rng.choice(len(ids), K + 1, replace=False)]
    return [t for t in picks if t != seed][:K]


most_popular = ids[np.argsort(-pool.track_popularity.fillna(0).to_numpy())[:K + 1]]


def popularity_recs(seed):
    return [t for t in most_popular if t != seed][:K]


genre_of = dict(zip(pool.track_id, pool.genre_l1))
songs_in_genre = {g: grp.track_id.to_numpy() for g, grp in pool.groupby("genre_l1")}


def genre_recs(seed):
    candidates = songs_in_genre.get(genre_of.get(seed), ids)
    picks = candidates[genre_rng.choice(len(candidates), min(K + 1, len(candidates)), replace=False)]
    return [t for t in picks if t != seed][:K]


BASELINES = {
    "Random": random_recs,
    "Popularity": popularity_recs,
    "Same Genre": genre_recs,
}


if __name__ == "__main__":
    describe(data)
    results = evaluate(BASELINES, data)

    print(f"=== Baselines (top {K}) ===")
    print(results.round(4).to_string())
    save_results(results, "baselines")

    target = success_target(results, BASELINES)
    plot_results(results, BASELINES, target, name="baselines")