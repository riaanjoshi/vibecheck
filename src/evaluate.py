"""Step 9: evaluation harness.

Metrics are ALWAYS reported separately, never merged into one score:
  (1) mood fit = share of picks inside the expected mood's energy/valence box  -> CONSISTENCY CHECK ONLY
      (the boxes come from the same energy/valence rules that define the moods, so this is not independent
      evidence of playlist quality); blends report fit per part.
  (2) artist diversity = unique primary artists per 20 picks.
  (3) seed-song genre relevance = share of the 20 picks in the seed's genre family (seed mode only).

Run:
  python -m src.evaluate --set dev       # 10 dev prompts + 200 seed songs
  python -m src.evaluate --set final     # refused until config.FINAL_EVAL_UNLOCKED is True (Step 11)
"""
import argparse
import sys

import numpy as np
import pandas as pd

from src import config
from src.baselines import artist_stats, most_popular, playable_mask, random_songs, same_family_share
from src.playlist import get_engine
from src.text_matchers import is_correct

CONSISTENCY = "consistency check only"


class FinalPromptsLocked(RuntimeError):
    pass


def prompt_set(name: str) -> list[dict]:
    if name == "dev":
        return config.DEV_PROMPTS
    if name == "final":
        if not config.FINAL_EVAL_UNLOCKED:
            raise FinalPromptsLocked("FINAL prompts are locked: set config.FINAL_EVAL_UNLOCKED = True in Step 11 "
                                     "(final evaluation) before running them. Use --set dev for development.")
        return config.FINAL_PROMPTS
    raise ValueError(name)


# ----------------------------------------------------------------------------- mood prompts
def eval_prompts(name: str) -> tuple[pd.DataFrame, dict]:
    prompts = prompt_set(name)
    eng = get_engine()
    rows, playlists = [], {}
    for item in prompts:
        expected = item["label"]
        for matcher in ("keyword", "sentence"):
            for space in ("raw", "learned"):
                pl = eng.build(prompt=item["prompt"], matcher=matcher, space=space)
                playlists[(item["prompt"], matcher, space)] = pl
                row = {"prompt": item["prompt"], "expected": " + ".join(expected), "matcher": matcher, "space": space,
                       "matched": pl.match.label, "match_correct": is_correct(pl.match, item),
                       "n_tracks": len(pl.picks)}
                if pl.ok:
                    from src.playlist import in_box
                    for j, m in enumerate(expected, 1):
                        row[f"fit_part{j}_mood"] = m
                        row[f"fit_part{j} ({CONSISTENCY})"] = round(float(in_box(pl.picks, config.MOODS[m]["box"]).mean()), 3)
                    tid = _tid_to_idx(eng)
                    u, top = artist_stats(eng.df, [tid[t] for t in pl.picks["track_id"]])
                    row["unique_artists"] = u
                    row["max_songs_one_artist"] = top
                    row["relaxed_box"] = "; ".join(pl.relaxation) if pl.relaxation else ""
                    row["comedy_or_spoken_tracks"] = int((pl.picks["is_comedy"] | (pl.picks["speechiness"] > config.SPEECHINESS_MAX)).sum())
                else:
                    row["unique_artists"] = np.nan
                    row["note"] = "no mood matched -> no playlist"
                row["seed_genre_relevance"] = "n/a (mood mode)"
                rows.append(row)
    return pd.DataFrame(rows), playlists


_TID = {}


def _tid_to_idx(eng):
    if not _TID:
        _TID.update({t: i for i, t in enumerate(eng.df["track_id"].values)})
    return _TID


def fit_text(r) -> str:
    if r["n_tracks"] == 0:
        return "no playlist"
    parts = [f"{r[f'fit_part{j}_mood']} {r[f'fit_part{j} ({CONSISTENCY})']:.2f}" for j in (1, 2)
             if isinstance(r.get(f"fit_part{j}_mood"), str)]
    return " · ".join(parts)


# ----------------------------------------------------------------------------- seed songs
def eval_seeds(n_seeds: int = 200) -> pd.DataFrame:
    eng = get_engine()
    df = eng.df
    rng = np.random.default_rng(config.SEED)
    pool = np.flatnonzero((df["split"] == "test").values & playable_mask(df))
    seeds = rng.choice(pool, size=n_seeds, replace=False)
    tid = _tid_to_idx(eng)
    rows = []
    for s in seeds:
        s = int(s)
        for space in ("raw", "learned"):
            pl = eng.build(seed_idx=s, space=space)
            picks = [tid[t] for t in pl.picks["track_id"]]
            u, top = artist_stats(df, picks)
            rows.append({"seed": s, "seed_family": df.at[s, "genre_family"], "method": f"KNN, {space}",
                         "seed_genre_relevance": same_family_share(df, s, picks), "unique_artists": u,
                         "max_songs_one_artist": top, "mood_fit": "n/a (seed mode)", "picks": "|".join(pl.picks["track_id"])})
        for name, picks in (("Random songs", random_songs(df, rng, exclude=s)), ("Top 20 most popular", most_popular(df, exclude=s))):
            u, top = artist_stats(df, picks)
            rows.append({"seed": s, "seed_family": df.at[s, "genre_family"], "method": name,
                         "seed_genre_relevance": same_family_share(df, s, picks), "unique_artists": u,
                         "max_songs_one_artist": top, "mood_fit": "n/a (seed mode)", "picks": ""})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- tables
def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def table_keyword_vs_sentence(res: pd.DataFrame, space: str = "raw") -> pd.DataFrame:
    r = res[res.space == space]
    rows = []
    for p in r.prompt.unique():
        k = r[(r.prompt == p) & (r.matcher == "keyword")].iloc[0]
        s = r[(r.prompt == p) & (r.matcher == "sentence")].iloc[0]
        rows.append({"prompt": p, "expected": k.expected,
                     "keyword: matched": k.matched + (" ✅" if k.match_correct else " ❌"),
                     "sentence: matched": s.matched + (" ✅" if s.match_correct else " ❌"),
                     f"keyword: mood fit ({CONSISTENCY})": fit_text(k),
                     f"sentence: mood fit ({CONSISTENCY})": fit_text(s),
                     "keyword: unique artists": "–" if k.n_tracks == 0 else int(k.unique_artists),
                     "sentence: unique artists": "–" if s.n_tracks == 0 else int(s.unique_artists)})
    return pd.DataFrame(rows)


def table_raw_vs_learned(res: pd.DataFrame, playlists: dict, matcher: str = "sentence") -> pd.DataFrame:
    eng = get_engine()
    r = res[res.matcher == matcher]
    rows = []
    for p in r.prompt.unique():
        a = r[(r.prompt == p) & (r.space == "raw")].iloc[0]
        b = r[(r.prompt == p) & (r.space == "learned")].iloc[0]
        pa, pb = playlists[(p, matcher, "raw")], playlists[(p, matcher, "learned")]
        shared = len(set(pa.picks.track_id) & set(pb.picks.track_id)) if pa.ok and pb.ok else 0
        fam = lambda pl: pl.picks["genre_family"].value_counts() if pl.ok else pd.Series(dtype=int)
        fa, fb = fam(pa), fam(pb)
        rows.append({"prompt": p, "matched": a.matched,
                     f"raw: mood fit ({CONSISTENCY})": fit_text(a), f"learned: mood fit ({CONSISTENCY})": fit_text(b),
                     "raw: unique artists": int(a.unique_artists) if a.n_tracks else "–",
                     "learned: unique artists": int(b.unique_artists) if b.n_tracks else "–",
                     "shared picks (of 20)": shared,
                     "raw: families (n)": fa.size, "learned: families (n)": fb.size,
                     "raw: top family": f"{fa.index[0]} {fa.iloc[0]}" if fa.size else "–",
                     "learned: top family": f"{fb.index[0]} {fb.iloc[0]}" if fb.size else "–"})
    return pd.DataFrame(rows)


def seed_summary(seeds: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    summ = (seeds.groupby("method", sort=False)[["seed_genre_relevance", "unique_artists", "max_songs_one_artist"]]
            .mean().round(3).reset_index())
    piv = seeds[seeds.method.str.startswith("KNN")].pivot(index="seed", columns="method", values="seed_genre_relevance")
    d = piv["KNN, learned"] - piv["KNN, raw"]
    wins = {"learned_better": int((d > 0).sum()), "tie": int((d == 0).sum()), "raw_better": int((d < 0).sum()),
            "mean_diff": round(float(d.mean()), 4)}
    # overlap between raw and learned picks for the same seed
    kp = seeds[seeds.method.str.startswith("KNN")].pivot(index="seed", columns="method", values="picks")
    wins["mean_shared_picks"] = round(float(np.mean([len(set(a.split("|")) & set(b.split("|")))
                                                     for a, b in zip(kp["KNN, raw"], kp["KNN, learned"])])), 2)
    by_fam = (seeds[seeds.method.str.startswith("KNN")].pivot_table(index="seed_family", columns="method",
              values="seed_genre_relevance", aggfunc="mean").round(3))
    by_fam["n_seeds"] = seeds[seeds.method == "KNN, raw"].groupby("seed_family").size()
    return summ, {"paired": wins, "by_family": by_fam.reset_index()}


def what_changed(res, playlists, seeds_extra, matcher="sentence") -> str:
    eng = get_engine()
    lines = []
    r = res[res.matcher == matcher]
    for p in r.prompt.unique():
        pa, pb = playlists[(p, matcher, "raw")], playlists[(p, matcher, "learned")]
        if not (pa.ok and pb.ok):
            continue
        only_a = pa.picks[~pa.picks.track_id.isin(pb.picks.track_id)]
        only_b = pb.picks[~pb.picks.track_id.isin(pa.picks.track_id)]
        def desc(x):
            if not len(x):
                return "none"
            fam = x.genre_family.value_counts()
            return (f"{len(x)} songs, mostly {', '.join(f'{f} ({n})' for f, n in fam.head(2).items())}; "
                    f"mean energy {x.energy.mean():.2f}, valence {x.valence.mean():.2f}, "
                    f"acousticness {x.acousticness.mean():.2f}, instrumentalness {x.instrumentalness.mean():.2f}")
        lines.append(f"- **{p}** ({pa.match.label}): {20 - len(only_a)}/20 picks shared. "
                     f"Only in raw: {desc(only_a)}. Only in learned: {desc(only_b)}.")
    w = seeds_extra["paired"]
    lines.append(f"- **Seed songs (200 test-split seeds):** learned beat raw on genre relevance for {w['learned_better']} "
                 f"seeds, tied {w['tie']}, lost {w['raw_better']} (mean difference {w['mean_diff']:+.3f}); raw and learned "
                 f"playlists share {w['mean_shared_picks']} of 20 picks on average.")
    return "\n".join(lines)


def run(name: str):
    res, playlists = eval_prompts(name)
    seeds = eval_seeds()
    summ, extra = seed_summary(seeds)
    res.to_csv(config.RESULTS_DIR / f"eval_{name}_prompts.csv", index=False)
    seeds.to_csv(config.RESULTS_DIR / f"eval_{name}_seed_songs.csv", index=False)

    ta = table_keyword_vs_sentence(res, "raw")
    ta_l = table_keyword_vs_sentence(res, "learned")
    tb = table_raw_vs_learned(res, playlists, "sentence")
    acc = res[res.space == "raw"].groupby("matcher")["match_correct"].sum()
    n = len(prompt_set(name))

    hdr = (f"> Mood fit = share of the 20 picks inside the expected mood's energy/valence box. **It is a "
           f"{CONSISTENCY}:** the boxes use the same energy/valence rules that define the moods, so it is not "
           f"independent evidence of playlist quality. Blends report fit per part. Mood fit, artist diversity and "
           f"seed-song genre relevance are separate metrics and are never combined.\n")
    with open(config.RESULTS_DIR / f"table_keyword_vs_sentence_{name}.md", "w") as f:
        f.write(f"# (a) Same prompts: keyword matcher vs sentence model ({name} prompts)\n\n{hdr}\n")
        f.write(f"Matcher accuracy on the {n} {name} prompts: keyword {acc.get('keyword', 0)}/{n}, "
                f"sentence {acc.get('sentence', 0)}/{n}.\n\n## Representation: raw features\n\n{md_table(ta)}\n\n"
                f"## Representation: learned fingerprints\n\n{md_table(ta_l)}\n")
    with open(config.RESULTS_DIR / f"table_raw_vs_learned_{name}.md", "w") as f:
        f.write(f"# (b) Same prompts: raw features vs learned fingerprints ({name} prompts, sentence matcher)\n\n{hdr}\n")
        f.write(md_table(tb) + "\n\n## Seed-song mode (200 random test-split seeds x 20 picks)\n\n")
        f.write("Seed-song genre relevance = share of picks in the seed's genre family. Mood fit does not apply.\n\n")
        f.write(md_table(summ) + "\n\n")
        f.write(f"Paired, per seed (genre relevance, learned vs raw): {extra['paired']}\n\n")
        f.write("### Genre relevance by seed family\n\n" + md_table(extra["by_family"]) + "\n\n")
        f.write("## What actually changed (which picks differ and why)\n\n" + what_changed(res, playlists, extra) + "\n")
    print(open(config.RESULTS_DIR / f"table_keyword_vs_sentence_{name}.md").read())
    print(open(config.RESULTS_DIR / f"table_raw_vs_learned_{name}.md").read())
    return res, seeds, summ, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["dev", "final"], default="dev")
    args = ap.parse_args()
    try:
        run(args.set)
    except FinalPromptsLocked as e:
        print(f"REFUSED: {e}")
        sys.exit(2)


if __name__ == "__main__":
    main()
