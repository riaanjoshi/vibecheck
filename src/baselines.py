"""Step 4: baselines (random songs, top-20 most popular, raw-feature cosine nearest neighbors).

Shared helpers used by every playlist in the project live here too: the comedy / spoken-word
filter (Rule 8) and the max-2-per-artist cap.

Run: python -m src.baselines
"""
import json

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src import config
from src.features import load_tracks, standardize


# ----------------------------------------------------------------------------- shared rules
def playable_mask(df: pd.DataFrame) -> np.ndarray:
    """Rule 8: no comedy tracks (any genre listing) and no very-high-speechiness tracks."""
    return (~df["is_comedy"].values) & (df["speechiness"].values <= config.SPEECHINESS_MAX)


def filter_reason(row) -> str | None:
    if row["is_comedy"]:
        return f"comedy track (listed under: {row['all_genres'].replace('|', ', ')})"
    if row["speechiness"] > config.SPEECHINESS_MAX:
        return f"spoken word: speechiness {row['speechiness']:.2f} > {config.SPEECHINESS_MAX}"
    return None


def cap_per_artist(indices, df: pd.DataFrame, k: int = config.PLAYLIST_LEN,
                   cap: int | None = config.MAX_PER_ARTIST) -> list[int]:
    """Walk a ranked list of row indices, keep at most `cap` songs per primary artist, stop at k."""
    out, counts = [], {}
    artists = df["primary_artist"].values
    for i in indices:
        a = artists[i]
        if cap is not None and counts.get(a, 0) >= cap:
            continue
        counts[a] = counts.get(a, 0) + 1
        out.append(int(i))
        if len(out) == k:
            break
    return out


# ----------------------------------------------------------------------------- KNN index
class CosineIndex:
    """Cosine nearest-neighbor index over a song matrix (raw standardized features or fingerprints)."""

    def __init__(self, X: np.ndarray):
        self.X = np.asarray(X, dtype=np.float32)
        self.nn = NearestNeighbors(metric="cosine", algorithm="brute").fit(self.X)

    def query(self, v: np.ndarray, n: int = config.N_CANDIDATES):
        dist, idx = self.nn.kneighbors(np.asarray(v, dtype=np.float32).reshape(1, -1), n_neighbors=n)
        return idx[0], 1.0 - dist[0]          # indices, cosine similarity


def raw_space(df: pd.DataFrame) -> np.ndarray:
    return standardize(df)


# ----------------------------------------------------------------------------- baselines
def random_songs(df, rng, k=config.PLAYLIST_LEN, exclude=None):
    pool = np.flatnonzero(playable_mask(df))
    if exclude is not None:
        pool = pool[pool != exclude]
    return cap_per_artist(rng.permutation(pool), df, k)


def most_popular(df, k=config.PLAYLIST_LEN, cap=config.MAX_PER_ARTIST, exclude=None):
    order = np.argsort(-df["popularity"].values, kind="stable")
    order = order[playable_mask(df)[order]]
    if exclude is not None:
        order = order[order != exclude]
    return cap_per_artist(order, df, k, cap)


def knn_seed(index: CosineIndex, X, df, seed_idx, k=config.PLAYLIST_LEN, cap=config.MAX_PER_ARTIST,
             n_candidates=config.N_CANDIDATES):
    idx, _ = index.query(X[seed_idx], n_candidates + 1)
    idx = idx[idx != seed_idx]
    idx = idx[playable_mask(df)[idx]]
    return cap_per_artist(idx, df, k, cap)


def knn_target(index: CosineIndex, target_vec, df, k=config.PLAYLIST_LEN, cap=config.MAX_PER_ARTIST,
               n_candidates=config.N_CANDIDATES):
    idx, _ = index.query(target_vec, n_candidates)
    idx = idx[playable_mask(df)[idx]]
    return cap_per_artist(idx, df, k, cap)


# ----------------------------------------------------------------------------- metrics
def same_family_share(df, seed_idx, picks) -> float:
    fam = df["genre_family"].values
    return float(np.mean(fam[picks] == fam[seed_idx]))


def artist_stats(df, picks) -> tuple[int, int]:
    counts = df["primary_artist"].values[picks]
    vc = pd.Series(counts).value_counts()
    return int(vc.size), int(vc.iloc[0])


def seed_test(df, X, index, seeds, rng):
    rows = []
    methods = {
        "Raw feature KNN, max 2 per artist": lambda s: knn_seed(index, X, df, s),
        "Raw feature KNN, no artist cap (ablation)": lambda s: knn_seed(index, X, df, s, cap=None),
        "Random songs": lambda s: random_songs(df, rng, exclude=s),
        "Top 20 most popular songs": lambda s: most_popular(df, exclude=s),
    }
    for name, fn in methods.items():
        for s in seeds:
            picks = fn(s)
            u, top = artist_stats(df, picks)
            rows.append({"method": name, "seed": int(s), "n_picks": len(picks),
                         "same_family_share": same_family_share(df, s, picks),
                         "unique_artists": u, "max_songs_one_artist": top})
    return pd.DataFrame(rows)


def main():
    df = load_tracks()
    X = raw_space(df)
    index = CosineIndex(X)
    rng = np.random.default_rng(config.SEED)
    test_pool = np.flatnonzero((df["split"] == "test").values & playable_mask(df))
    seeds = rng.choice(test_pool, size=200, replace=False)

    res = seed_test(df, X, index, seeds, rng)
    summary = res.groupby("method", sort=False)[["same_family_share", "unique_artists", "max_songs_one_artist", "n_picks"]].mean()
    print("Seed-song test, 200 random test-split seeds x 20 picks (comedy/speechiness filter on):")
    print(summary.round(3).to_string())
    knn = summary.loc["Raw feature KNN, max 2 per artist", "same_family_share"]
    rnd = summary.loc["Random songs", "same_family_share"]
    print(f"\nKNN / random same-family ratio: {knn / rnd:.2f}x  (report: 0.265 / 0.094 = 2.8x)")

    # fixed seed song example (first seed), as the Done-when asks
    s = int(seeds[0])
    picks = knn_seed(index, X, df, s)
    u, top = artist_stats(df, picks)
    print(f"\nFixed seed: '{df.at[s, 'track_name']}' by {df.at[s, 'artists']} ({df.at[s, 'genre_family']})")
    print(f"  raw KNN (cap 2): same-family share {same_family_share(df, s, picks):.3f}, unique artists {u}, max per artist {top}")

    # mood mode sanity check
    from src.features import target_vector
    for mood in config.MOODS:
        tv = standardize(target_vector(config.MOODS[mood]["target"]))[0]
        p = knn_target(index, tv, df)
        print(f"  mood mode '{mood}': {len(p)} picks, mean energy {df['energy'].values[p].mean():.2f}, "
              f"mean valence {df['valence'].values[p].mean():.2f}")

    config.RESULTS_DIR.mkdir(exist_ok=True)
    res.to_csv(config.RESULTS_DIR / "baseline_seed_test.csv", index=False)
    out = summary.round(4).reset_index().to_dict(orient="records")
    with open(config.RESULTS_DIR / "baseline_seed_test_summary.json", "w") as f:
        json.dump({"n_seeds": 200, "picks_per_seed": 20, "seed_pool": "test split, playable",
                   "methods": out, "knn_over_random": round(float(knn / rnd), 3)}, f, indent=2)
    print("\nsaved results/baseline_seed_test.csv and results/baseline_seed_test_summary.json")


if __name__ == "__main__":
    main()
