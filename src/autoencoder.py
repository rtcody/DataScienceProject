import copy
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
import evaluation
from evaluation import (K, RESULTS, describe, evaluate, load_eval_data, plot_results, save_results, score, success_target)
from baseline import BASELINES

# constants
CORE_AUDIO = ["energy", "danceability", "valence", "acousticness", "tempo"]
MORE_AUDIO = ["loudness", "instrumentalness", "speechiness", "liveness", "duration_ms", "mode"]
POPULARITY = ["track_popularity"]
TIME = {"duration_ms"}
SELECT_METRIC = "f1"
CHECKPOINT = RESULTS / "autoencoder_best.pt"

"""
CONFIG holds the default settings for our network, will be updated accordingly after expirements.
"""
CONFIG = dict(
    core_audio=True,
    more_audio=False,
    popularity=False,
    genre=False,
    artist_profile=False,
    genre_weight=1.0,
    artist_weight=1.0,
    hidden=[32, 16],
    latent=8,
    epochs=30,
    batch_size=256,
    lr=1e-3,
    seed=0,
    network=True,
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
    ("latent",           [{"latent": z, "hidden": [2 * z, z]} for z in (16, 32)]),
]

"""
build_X(pool, cfg) turns the song pool into the model's input matrix, one row per song,
using whichever input groups cfg turns on. Numeric columns are standardized, genre is
one-hot, and genre and artist columns are scaled by their weights.
"""
def build_X(pool, cfg):
    numeric = ((CORE_AUDIO if cfg["core_audio"] else []) +
               (MORE_AUDIO if cfg["more_audio"] else []) +
               (POPULARITY if cfg["popularity"] else []))
    parts = []
    if numeric:
        num = pool[numeric].astype(float)
        num = num.fillna(num.median())
        for c in TIME & set(numeric):
            num[c] = np.log1p(num[c])
        parts.append(StandardScaler().fit_transform(num))
    if cfg["genre"]:
        genre = pd.get_dummies(pool["genre_l1"].fillna("unknown")).to_numpy(dtype=float)
        parts.append(genre * cfg["genre_weight"])
    if cfg["artist_profile"]:
        groups = pool.groupby(pool["artist_name"].fillna("unknown"))
        prof = groups[CORE_AUDIO].transform("mean")
        prof["songs"] = np.log1p(groups["track_id"].transform("count"))
        prof = StandardScaler().fit_transform(prof.fillna(prof.median()))
        parts.append(prof * cfg["artist_weight"])
    return np.hstack(parts).astype(np.float32)

"""
mlp(sizes) stacks Linear + ReLU layers through the given sizes, with no ReLU at the end.
"""
def mlp(sizes):
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    model = nn.Sequential()
    for i, layer in enumerate(layers[:-1]):
        model.add_module(str(i), layer)
    return model

"""
Autoencoder squeezes a song's inputs down to a fingerprint
and rebuilds the inputs from it.
"""
class Autoencoder(nn.Module):
    def __init__(self, n_in, hidden, latent):
        super().__init__()
        sizes = [n_in] + list(hidden) + [latent]
        self.encoder = mlp(sizes)
        self.decoder = mlp(sizes[::-1])

    def forward(self, x):
        return self.decoder(self.encoder(x))

"""
normalize(Z) scales every row to length 1.
"""
def normalize(Z):
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)

"""
embed(model, X) runs every song through the encoder and returns normalized fingerprints.
"""
@torch.no_grad()
def embed(model, X):
    model.eval()
    return normalize(model.encoder(torch.from_numpy(X)).numpy())

"""
train(X, cfg, val_score, every) trains the autoencoder to rebuild X. If val_score is given,
the model is scored every epoch and the best checkpoints weights are kept.
"""
def train(X, cfg, val_score=None, every=10):
    torch.manual_seed(cfg["seed"])
    X_t = torch.from_numpy(X)
    model = Autoencoder(X.shape[1], cfg["hidden"], cfg["latent"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    best_score, best_epoch, best_state = -1.0, cfg["epochs"], None

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for idx in torch.randperm(len(X_t), generator=gen).split(cfg["batch_size"]):
            loss = nn.functional.mse_loss(model(X_t[idx]), X_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

        if val_score and epoch % every == 0:
            s = val_score(embed(model, X))
            if s > best_score:
                best_score, best_epoch, best_state = s, epoch, copy.deepcopy(model.state_dict())
            print(f"  epoch {epoch:4d}  val {SELECT_METRIC} {s:.4f}{'  <- best' if epoch == best_epoch else ''}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, best_score

"""
AutoencoderRecommender is what the evaluator calls. fit(pool, ids) trains the model and
fingerprints every song, calling it with a seed returns the K closest songs.
"""
class AutoencoderRecommender:
    def __init__(self, config=None):
        self.config = dict(CONFIG)
        self.config.update(config or {})

    def fit(self, pool, ids, model=None):
        X = build_X(pool, self.config)
        if not self.config["network"]:
            return self.set_embeddings(normalize(X), ids)
        model = model or train(X, self.config)[0]
        return self.set_embeddings(embed(model, X), ids)

    def set_embeddings(self, emb, ids):
        self.emb, self.ids = emb, np.asarray(ids)
        self.index_of = {t: i for i, t in enumerate(self.ids)}
        return self

    def recommend(self, seed, k=K):
        i = self.index_of[seed]
        sims = self.emb @ self.emb[i]
        sims[i] = -np.inf
        top = np.argpartition(-sims, k)[:k]
        return list(self.ids[top[np.argsort(-sims[top])]])

    __call__ = recommend

    @classmethod
    def load(cls, path, pool, ids):
        ckpt = torch.load(path)
        rec = cls(ckpt["config"])
        n_in = build_X(pool, rec.config).shape[1]
        model = Autoencoder(n_in, rec.config["hidden"], rec.config["latent"])
        model.load_state_dict(ckpt["state"])
        return rec.fit(pool, ids, model=model)

"""
run_one(name, cfg, data) trains one version, scores it on the val seeds and prints
the result. Returns its SELECT_METRIC score.
"""
def run_one(name, cfg, data):
    rec = AutoencoderRecommender(cfg).fit(data.pool, data.ids)
    row = score(rec, data.splits["val"], data.truth)
    print(f"{name:<24} hit {row.hit_rate:.4f}  prec {row.precision:.4f}  "
          f"rec {row.recall:.4f}  f1 {row.f1:.4f}")
    return row[SELECT_METRIC]

"""
search(data) runs every step in SEARCH, keeping each option only if it beats the
best so far. Returns (best config, best score).
"""
def search(data):
    print("Run Expirements:")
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
tune_winner(best, data, epochs, every) trains the winner for longer, checking val
every few epochs, and saves the best checkpoint to CHECKPOINT. Returns (config, score).
"""
def tune_winner(best, data, epochs=100, every=10):
    print(f"tune winner ({epochs} epochs)")
    cfg = dict(best)
    cfg["epochs"] = epochs

    def val_score(emb):
        rec = AutoencoderRecommender(cfg).set_embeddings(emb, data.ids)
        return score(rec, data.splits["val"], data.truth)[SELECT_METRIC]

    model, best_epoch, best_score = train(build_X(data.pool, cfg), cfg, val_score, every)
    cfg["epochs"] = best_epoch
    RESULTS.mkdir(exist_ok=True)
    torch.save({"config": cfg, "state": model.state_dict()}, CHECKPOINT)
    print(f"-> best checkpoint: epoch {best_epoch}")
    return cfg, best_score

"""
run_experiments() runs the search, tunes the winner, then plots untrained vs before
vs after tuning.
"""
def run_experiments():
    data = load_eval_data()
    describe(data)
    before, best_score = search(data)
    best, best_score = tune_winner(before, data)
    print(f"\nbest val {SELECT_METRIC}: {best_score:.4f}\n{json.dumps(best, indent=4)}")

    evaluation.RESULTS = RESULTS / "autoencoder_results"
    evaluation.RESULTS.mkdir(parents=True, exist_ok=True)

    untrained = dict(best)
    untrained["epochs"] = 0
    models = {
        **BASELINES,
        "Core audio only": AutoencoderRecommender(CONFIG).fit(data.pool, data.ids),
        "Untrained": AutoencoderRecommender(untrained).fit(data.pool, data.ids),
        "Autoencoder": AutoencoderRecommender.load(CHECKPOINT, data.pool, data.ids),
    }
    results = evaluate(models, data)
    print("-------Autoencoder vs Baselines-------")
    print(results)
    save_results(results, "autoencoder")

    target = success_target(results, BASELINES)
    plot_results(results, BASELINES, target, name="autoencoder", show=False)
    print(f"All plots saved to {evaluation.RESULTS}")


if __name__ == "__main__":
    run_experiments()