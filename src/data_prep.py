"""Step 1: load the Spotify Tracks Dataset, deduplicate BEFORE any split, map genres to 12 families.

Run: python -m src.data_prep
"""
import pandas as pd
from datasets import load_dataset

from src import config


def load_raw() -> pd.DataFrame:
    df = load_dataset(config.HF_DATASET, split="train").to_pandas()
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def clean(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    log = print if verbose else (lambda *a, **k: None)
    log(f"raw rows (as downloaded):                    {len(df):,}")
    df = df.dropna(subset=["artists", "track_name"]).copy()
    log(f"raw rows (after dropping rows with no artist/name): {len(df):,}")

    # every genre a track_id is listed under, kept so the comedy filter sees all of them
    all_genres = df.groupby("track_id")["track_genre"].agg(lambda s: "|".join(sorted(set(s))))

    # stage 1: one row per track_id (same track listed under several genres) -> keep first listing
    n0 = len(df)
    df = df.drop_duplicates("track_id", keep="first")
    log(f"rows after track_id dedupe:                  {len(df):,}  (dropped {n0 - len(df):,})")

    # stage 2: one row per (track_name, artists) pair (re-releases / album versions) -> keep most popular.
    # Names are compared case-insensitively with whitespace collapsed ("Hello " == "hello"); this matches
    # the progress report's count exactly (8,534 re-releases), exact string matching only finds 8,397.
    n1 = len(df)
    norm = lambda s: s.str.lower().str.strip().str.replace(r"\s+", " ", regex=True)
    df["_key"] = norm(df["track_name"]) + "||" + norm(df["artists"])
    df = df.sort_values("popularity", ascending=False, kind="stable")
    df = df.drop_duplicates("_key", keep="first").drop(columns="_key")
    log(f"rows after (track_name, artists) dedupe:     {len(df):,}  (dropped {n1 - len(df):,})")

    df["all_genres"] = df["track_id"].map(all_genres)
    df["is_comedy"] = df["all_genres"].str.split("|").apply(lambda gs: "comedy" in gs)
    df["genre_family"] = df["track_genre"].map(config.GENRE_TO_FAMILY)
    missing = df["genre_family"].isna().sum()
    assert missing == 0, f"{missing} rows have a genre with no family"
    df["primary_artist"] = df["artists"].str.split(";").str[0].str.strip()
    df = df.sort_values("track_id").reset_index(drop=True)
    log(f"final unique songs:                          {len(df):,}")
    return df


def main():
    raw = load_raw()
    assert set(raw["track_genre"].unique()) == set(config.GENRE_TO_FAMILY), "genre map does not cover dataset"
    df = clean(raw)
    config.DATA_DIR.mkdir(exist_ok=True)
    df.to_parquet(config.CLEAN_PATH, index=False)
    print(f"\nsaved {config.CLEAN_PATH.relative_to(config.ROOT)} ({len(df):,} rows, {df.shape[1]} cols)")
    print("\nsongs per genre family:")
    print(df["genre_family"].value_counts().to_string())
    print(f"\ncomedy-flagged tracks: {df['is_comedy'].sum():,}; speechiness > 0.66: {(df['speechiness'] > 0.66).sum():,}")


if __name__ == "__main__":
    main()
