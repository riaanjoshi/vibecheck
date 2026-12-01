"""Step 3: audio features, artist-holdout train/val/test split, StandardScaler fit on TRAIN only.

Run: python -m src.features
"""
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src import config

SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def make_artist_split(df: pd.DataFrame, seed: int = config.SEED) -> pd.Series:
    """Assign every primary artist (and so all of their songs) to exactly one of train/val/test."""
    artists = np.array(sorted(df["primary_artist"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(artists)
    n = len(artists)
    n_train = int(round(SPLIT_FRACTIONS["train"] * n))
    n_val = int(round(SPLIT_FRACTIONS["val"] * n))
    artist_to_split = {a: "train" for a in artists[:n_train]}
    artist_to_split.update({a: "val" for a in artists[n_train:n_train + n_val]})
    artist_to_split.update({a: "test" for a in artists[n_train + n_val:]})
    split = df["primary_artist"].map(artist_to_split)

    # Collaborations: a song by A (train) featuring B (test) would let the model see a test artist.
    # Every credited artist gets ONE home split: their primary-artist split if they have songs of
    # their own, otherwise a random split drawn with the same 70/15/15 odds. A song whose credited
    # artists are not all homed in the song's split is marked "excluded": it stays in the retrieval
    # catalog (so it can still be recommended) but is never used to train, tune or evaluate.
    credited = df["artists"].str.split(";").apply(lambda x: [a.strip() for a in x])
    featured_only = sorted({a for creds in credited for a in creds} - set(artist_to_split))
    draws = rng.choice(list(SPLIT_FRACTIONS), size=len(featured_only), p=list(SPLIT_FRACTIONS.values()))
    home = {**artist_to_split, **dict(zip(featured_only, draws))}
    crosses = [any(home[c] != s for c in creds) for s, creds in zip(split, credited)]
    return split.where(~pd.Series(crosses, index=df.index), "excluded")


def load_tracks() -> pd.DataFrame:
    """Clean tracks joined with the saved split assignment (every later step uses this)."""
    df = pd.read_parquet(config.CLEAN_PATH)
    split = pd.read_csv(config.SPLIT_PATH)
    df = df.merge(split, on="track_id", how="left", validate="one_to_one")
    assert df["split"].notna().all()
    return df


def load_scaler() -> StandardScaler:
    with open(config.SCALER_PATH, "rb") as f:
        return pickle.load(f)


def standardize(df_or_matrix, scaler: StandardScaler | None = None) -> np.ndarray:
    scaler = scaler or load_scaler()
    if isinstance(df_or_matrix, pd.DataFrame):
        X = df_or_matrix[config.AUDIO_FEATURES].astype(float)
    else:
        X = pd.DataFrame(np.asarray(df_or_matrix, dtype=float), columns=config.AUDIO_FEATURES)
    return scaler.transform(X)


def target_vector(target: dict) -> pd.DataFrame:
    """A mood's audio-feature target as a one-row frame in AUDIO_FEATURES order."""
    return pd.DataFrame([[target[f] for f in config.AUDIO_FEATURES]], columns=config.AUDIO_FEATURES)


def check_split(df: pd.DataFrame) -> dict:
    sets = {s: set(df.loc[df["split"] == s, "primary_artist"]) for s in SPLIT_FRACTIONS}
    overlap = {f"{a}&{b}": len(sets[a] & sets[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
    # stricter view: any credited artist (incl. featured artists) shared across splits
    any_sets = {s: set(a.strip() for x in df.loc[df["split"] == s, "artists"] for a in x.split(";")) for s in SPLIT_FRACTIONS}
    any_overlap = {f"{a}&{b}": len(any_sets[a] & any_sets[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
    return {"primary_artist_overlap": overlap, "any_credited_artist_overlap": any_overlap}


def main():
    df = pd.read_parquet(config.CLEAN_PATH)
    df["split"] = make_artist_split(df)
    df[["track_id", "split"]].to_csv(config.SPLIT_PATH, index=False)
    print(f"saved {config.SPLIT_PATH.relative_to(config.ROOT)}")

    df = load_tracks()
    print(f"excluded (collaboration crosses splits; catalog only): {(df['split'] == 'excluded').sum():,} songs")
    for s in SPLIT_FRACTIONS:
        part = df[df["split"] == s]
        print(f"{s:5s}: {part['primary_artist'].nunique():6,} artists ({part['primary_artist'].nunique() / df['primary_artist'].nunique():.1%})"
              f"  {len(part):6,} songs ({len(part) / len(df):.1%})")
    chk = check_split(df)
    print("primary-artist overlap between splits:", chk["primary_artist_overlap"])
    print("any-credited-artist overlap (incl. featured artists):", chk["any_credited_artist_overlap"])
    assert all(v == 0 for d in chk.values() for v in d.values()), "artist leakage between splits"

    train = df[df["split"] == "train"]
    scaler = StandardScaler().fit(train[config.AUDIO_FEATURES])
    config.MODELS_DIR.mkdir(exist_ok=True)
    with open(config.SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"scaler fit on TRAIN only: n_samples_seen_ = {int(scaler.n_samples_seen_):,} == train rows {len(train):,}:",
          int(scaler.n_samples_seen_) == len(train))
    Xtr = scaler.transform(train[config.AUDIO_FEATURES])
    Xte = scaler.transform(df.loc[df["split"] == "test", config.AUDIO_FEATURES])
    print(f"train standardized mean (max |mean|) = {np.abs(Xtr.mean(0)).max():.2e}, std ~ {Xtr.std(0).mean():.3f}")
    print(f"test  standardized max |mean| = {np.abs(Xte.mean(0)).max():.3f} (non-zero, as expected when fit on train only)")
    print("family share per split:")
    print(pd.crosstab(df["genre_family"], df["split"], normalize="columns").round(3)[["train", "val", "test"]].to_string())


if __name__ == "__main__":
    main()
