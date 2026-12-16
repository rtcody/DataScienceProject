import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import evaluation
from evaluation import (K, RESULTS, describe, evaluate, load_eval_data, plot_results, save_results, score, success_target)
from baseline import BASELINES

# constants
CORE_AUDIO = ["energy", "danceability", "valence", "acousticness", "tempo"]
MORE_AUDIO = ["loudness", "instrumentalness", "speechiness", "liveness", "duration_ms", "mode"]
POPULARITY = ["track_popularity"]
SELECT_METRIC = "f1"
OUT_DIR = RESULTS / "pca_results"
BEST_FILE = OUT_DIR / "pca_best.json"

"""
CONFIG holds the default settings for PCA, which are also the search's starting point
(core audio only). components is how many numbers each song is compressed to, and whiten
rescales every component to the same spread.
"""
CONFIG = dict(
    core_audio=True,
    more_audio=False,
    popularity=False,
    genre=False,
    artist_profile=False,
    genre_weight=1.0,
    artist_weight=1.0,
    components=8,
    whiten=False,
)

"""
SEARCH lists the experiments in order. Each step tries its options on top of the best
config so far and keeps an option only if it improves the val score.
"""
SEARCH = [
    ("+ more audio",     [{"more_audio": True}]),
    ("+ genre",          [{"genre": True}]),
    ("+ popularity",     [{"popularity": True}]),
    ("+ artist profile", [{"artist_profile": True}]),
    ("genre weight",     [{"genre_weight": w} for w in (0.5, 2.0, 3.0)]),
    ("artist weight",    [{"artist_weight": w} for w in (2.0, 3.0, 5.0, 8.0)]),
    ("whiten",           [{"whiten": True}]),
]

#encoding sizes to try
COMPONENTS = [2, 4, 6, 8, 10, 12, 16, 20, 24]

"""
numeric_block(pool, cols) fills missing values with the column median, logs the skewed
columns, and standardizes every column to mean 0 and spread 1.
"""
def numeric_block(pool, cols):
    num = pool[cols].astype(float)
    num = num.fillna(num.median())
    for c in LOG_COLS.intersection(cols):
        num[c] = np.log1p(num[c])
    return StandardScaler().fit_transform(num)

"""
genre_block(pool, weight) one-hot encodes genre_l1 and scales the columns by weight.
"""
def genre_block(pool, weight):
    genre = pool["genre_l1"].fillna("unknown")
    return pd.get_dummies(genre).to_numpy(dtype=float) * weight

"""
artist_block(pool, weight) gives every song its artist's average core audio features and
the logged number of songs that artist has in the pool, standardized and scaled by weight.
"""
def artist_block(pool, weight):
    artist = pool["artist_name"].fillna("unknown")
    profile = pool.groupby(artist)[CORE_AUDIO].transform("mean")
    profile["songs"] = np.log1p(pool.groupby(artist)["track_id"].transform("count"))
    profile = profile.fillna(profile.median())
    return StandardScaler().fit_transform(profile) * weight

"""
features(pool, cfg) builds the input matrix, one row per song, from whichever groups cfg
turns on.
"""
def features(pool, cfg):
    cols = []
    if cfg["core_audio"]:
        cols += CORE_AUDIO
    if cfg["more_audio"]:
        cols += MORE_AUDIO
    if cfg["popularity"]:
        cols += POPULARITY

    blocks = []
    if cols:
        blocks.append(numeric_block(pool, cols))
    if cfg["genre"]:
        blocks.append(genre_block(pool, cfg["genre_weight"]))
    if cfg["artist_profile"]:
        blocks.append(artist_block(pool, cfg["artist_weight"]))
    return np.hstack(blocks)

"""
PCARecommender is what the evaluator calls. fit(pool, ids) runs PCA on every song's
features and keeps each song's compressed encoding, scaled to length 1. Calling it with a
seed returns the K songs whose encodings have the highest cosine similarity to the seed's.
"""
class PCARecommender:
    def __init__(self, config=None):
        self.config = dict(CONFIG)
        self.config.update(config or {})

    def fit(self, pool, ids):
        X = features(pool, self.config)
        n = min(self.config["components"], X.shape[1])
        self.pca = PCA(n_components=n, whiten=self.config["whiten"], random_state=0)
        Z = self.pca.fit_transform(X)
        self.emb = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        self.ids = np.asarray(ids)
        self.index_of = {t: i for i, t in enumerate(self.ids)}
        return self

    def explained_variance(self):
        return self.pca.explained_variance_ratio_.sum()

    def recommend(self, seed, k=K):
        i = self.index_of[seed]
        sims = self.emb @ self.emb[i]
        sims[i] = -np.inf
        top = np.argpartition(-sims, k)[:k]
        return list(self.ids[top[np.argsort(-sims[top])]])

    __call__ = recommend

    @classmethod
    def tuned(cls, pool, ids):
        cfg = json.loads(BEST_FILE.read_text()) if BEST_FILE.exists() else CONFIG
        return cls(cfg).fit(pool, ids)

"""
run_one(name, cfg, data) fits one version, scores it on the val seeds and prints the
result. Returns its SELECT_METRIC score.
"""
def run_one(name, cfg, data):
    rec = PCARecommender(cfg).fit(data.pool, data.ids)
    row = score(rec, data.splits["val"], data.truth)
    print(f"{name:<24} hit {row.hit_rate:.4f}  prec {row.precision:.4f}  "
          f"rec {row.recall:.4f}  f1 {row.f1:.4f}")
    return row[SELECT_METRIC]

"""
search(data) runs every step in SEARCH, keeping each option only if it beats the best so
far. Returns (best config, best score).
"""
def search(data):
    print("Run Experiments:")
    best = dict(CONFIG)
    best_score = run_one("core audio", best, data)
    for label, options in SEARCH:
        for change in options:
            name = label if len(options) == 1 else f"{label} {next(iter(change.values()))}"
            cfg = dict(best)
            cfg.update(change)
            s = run_one(name, cfg, data)
            if s > best_score:
                best, best_score = cfg, s
    return best, best_score

"""
plot_components(history, best_n) plots the validation F1 for every encoding size tried,
circles the best one, and saves it to results/pca_results/.
"""
def plot_components(history, best_n):
    import matplotlib.pyplot as plt
    best_f1 = history[COMPONENTS.index(best_n)]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(COMPONENTS, history, marker="o", color="#1F77B4")
    ax.scatter([best_n], [best_f1], s=160, facecolors="none", edgecolors="#D62728",
               linewidths=2, zorder=3, label=f"best: {best_n} components (F1 {best_f1:.4f})")
    ax.set_title("PCA tuning: validation F1 by number of components")
    ax.set_xlabel("Number of components")
    ax.set_ylabel(f"F1 @ {K} (validation songs)")
    ax.set_xticks(COMPONENTS)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "pca_tuning_val.png", dpi=200)
    plt.close(fig)

"""
tune_components(best, best_score, data) tries every size in COMPONENTS on the winning
config, keeps the best, and plots the results. Returns (best config, best score).
"""
def tune_components(best, best_score, data):
    print("\nTune number of components:")
    history = []
    for n in COMPONENTS:
        cfg = dict(best)
        cfg["components"] = n
        s = run_one(f"components {n}", cfg, data)
        history.append(s)
        if s > best_score:
            best, best_score = cfg, s
    plot_components(history, best["components"])
    return best, best_score

"""
run_experiments() runs the search, tunes the number of components, saves the winning
config, then scores it once on the test seeds against the baselines.
"""
def run_experiments():
    data = load_eval_data()
    describe(data)
    best, best_score = search(data)
    best, best_score = tune_components(best, best_score, data)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BEST_FILE.write_text(json.dumps(best, indent=4))
    print(f"\nbest val {SELECT_METRIC}: {best_score:.4f}\n{json.dumps(best, indent=4)}")

    evaluation.RESULTS = OUT_DIR
    final = PCARecommender(best).fit(data.pool, data.ids)
    models = {
        **BASELINES,
        "Core audio only": PCARecommender(CONFIG).fit(data.pool, data.ids),
        "PCA": final,
    }
    results = evaluate(models, data, splits=("test",)).drop(columns="ms_per_seed")
    print("-------PCA vs Baselines-------")
    print(results)
    print(f"PCA keeps {final.explained_variance():.1%} of the variance in {final.pca.n_components_} components")
    save_results(results, "pca")

    target = success_target(results, BASELINES)
    plot_results(results, BASELINES, target, name="pca", show=False)
    print(f"All plots saved to {OUT_DIR}")


if __name__ == "__main__":
    run_experiments()