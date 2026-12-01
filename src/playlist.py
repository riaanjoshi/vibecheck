"""Step 8: ONE playlist builder used by every mode (mood prompt or seed song, raw or learned space).

Pipeline: 200 nearest candidates -> comedy / spoken-word filter -> max 2 per artist
-> (blends) dual-box rule: >= 8 of 20 picks inside EACH mood's energy/valence box -> top 20.
Every pick carries a match score, a 2-3 feature explanation and a Spotify link.

Run: python -m src.playlist        (builds the "chill but focused" worked example and checks it)
"""
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from src import config
from src.baselines import CosineIndex, filter_reason, playable_mask
from src.features import load_tracks, standardize, target_vector
from src.text_matchers import MoodMatch, match, mood_target

SPACES = {"raw": "Raw audio features (standardized)", "learned": "Learned fingerprints (MLP hidden layer)"}
EXPLAIN_FEATURES = ["energy", "valence", "tempo", "danceability", "acousticness", "instrumentalness", "loudness"]


def spotify_url(track_id: str) -> str:
    return f"https://open.spotify.com/track/{track_id}"


def in_box(df, box) -> np.ndarray:
    e, v = df["energy"].values, df["valence"].values
    return (e >= box["energy"][0]) & (e <= box["energy"][1]) & (v >= box["valence"][0]) & (v <= box["valence"][1])


def widen(box, by):
    return {k: (round(max(0.0, lo - by), 3), round(min(1.0, hi + by), 3)) for k, (lo, hi) in box.items()}


@dataclass
class Playlist:
    picks: pd.DataFrame
    mode: str                        # "mood" | "seed"
    space: str
    moods: list = field(default_factory=list)
    match: MoodMatch | None = None
    seed: dict | None = None
    fit: dict = field(default_factory=dict)          # mood -> {"in_box": n, "of": 20}  (consistency check only)
    relaxation: list = field(default_factory=list)   # human-readable notes if a box had to be widened
    filtered_out: list = field(default_factory=list) # candidates removed by the comedy / speechiness filter
    message: str = ""

    @property
    def ok(self) -> bool:
        return len(self.picks) > 0

    def fit_text(self) -> str:
        return " · ".join(f"{m}: {f['in_box']}/{f['of']} in box" for m, f in self.fit.items())


class Engine:
    """Loads data, both song spaces and their indexes once; builds playlists."""

    def __init__(self):
        from src.genre_models import load_fingerprints, load_mlp
        self.df = load_tracks()
        self.raw = standardize(self.df).astype(np.float32)
        self.mlp = load_mlp()
        self.fp = load_fingerprints()
        self.X = {"raw": self.raw, "learned": self.fp}
        self.index = {"raw": CosineIndex(self.raw), "learned": CosineIndex(self.fp)}
        self.playable = playable_mask(self.df)
        self.feat_std = self.df[config.AUDIO_FEATURES].std().to_dict()

    # ------------------------------------------------------------------ query vectors
    def target_query(self, target: dict, space: str) -> np.ndarray:
        z = standardize(target_vector(target)).astype(np.float32)
        return z[0] if space == "raw" else self.mlp.fingerprint(z)[0]

    # ------------------------------------------------------------------ explanation
    def explain(self, row, target: dict, k: int = 3) -> str:
        diffs = sorted(EXPLAIN_FEATURES, key=lambda f: abs(row[f] - target[f]) / self.feat_std[f])[:k]
        fmt = lambda f, x: f"{x:.0f}" if f == "tempo" else (f"{x:.1f} dB" if f == "loudness" else f"{x:.2f}")
        return "; ".join(f"{f} {fmt(f, row[f])} vs target {fmt(f, target[f])}" for f in diffs)

    # ------------------------------------------------------------------ selection
    def _select(self, cand, boxes):
        """cand: ranked candidate indices (already filtered). boxes: {} or {mood: box} for a blend."""
        df, cap, k = self.df, config.MAX_PER_ARTIST, config.PLAYLIST_LEN
        artists = df["primary_artist"].values
        chosen, counts = [], {}

        def take(i):
            if i in chosen or counts.get(artists[i], 0) >= cap or len(chosen) >= k:
                return False
            chosen.append(i); counts[artists[i]] = counts.get(artists[i], 0) + 1
            return True

        if boxes:
            sub = df.iloc[cand]
            masks = {m: in_box(sub, b) for m, b in boxes.items()}
            for m, mask in masks.items():                 # reserve >= 8 in-box picks per part, best-ranked first
                have = sum(bool(masks[m][list(cand).index(i)]) for i in chosen)
                for i, inside in zip(cand, mask):
                    if have >= config.BLEND_MIN_PER_PART:
                        break
                    if inside and take(i):
                        have += 1
        for i in cand:                                     # fill the rest by rank
            take(i)
        rank = {i: r for r, i in enumerate(cand)}
        return sorted(chosen, key=rank.get)

    # ------------------------------------------------------------------ main entry
    def build(self, *, prompt: str | None = None, matcher: str = "sentence", seed_idx: int | None = None,
              space: str = "raw", moods: list | None = None) -> Playlist:
        df = self.df
        mm = None
        if seed_idx is not None:
            mode, target = "seed", {f: float(df.at[seed_idx, f]) for f in config.AUDIO_FEATURES}
            q = self.X[space][seed_idx]
            moods = []
        else:
            mode = "mood"
            if moods is None:
                mm = match(prompt, matcher)
                moods = mm.moods
            if not moods:
                return Playlist(pd.DataFrame(), mode, space, [], mm,
                                message=f"The {matcher} matcher found no mood in \"{prompt}\", so no playlist was built.")
            target = mood_target(moods)
            q = self.target_query(target, space)

        idx, sims = self.index[space].query(q, config.N_CANDIDATES + 1)
        sim_of = dict(zip(idx, sims))
        if seed_idx is not None:
            idx = idx[idx != seed_idx]
        idx = idx[:config.N_CANDIDATES]
        filtered = [int(i) for i in idx if not self.playable[i]]
        cand = [int(i) for i in idx if self.playable[i]]

        boxes = {m: config.MOODS[m]["box"] for m in moods} if (mode == "mood" and len(moods) == 2) else {}
        relax = []
        chosen = self._select(cand, boxes)
        if boxes:
            widened = {m: 0.0 for m in boxes}
            short_of = lambda: [m for m, b in boxes.items()
                                if in_box(df.iloc[chosen], b).sum() < config.BLEND_MIN_PER_PART]
            for step in range(1, config.BOX_RELAX_MAX_STEPS + 1):
                short = short_of()               # checked against the CURRENT (possibly widened) box
                if not short:
                    break
                for m in short:
                    widened[m] = step * config.BOX_RELAX_STEP
                    boxes[m] = widen(config.MOODS[m]["box"], widened[m])
                chosen = self._select(cand, boxes)
            relax = [f"{m}: box widened by {w:.3f} on each side (energy {boxes[m]['energy']}, valence "
                     f"{boxes[m]['valence']}) because the {config.N_CANDIDATES} nearest candidates had too few songs "
                     f"in the original box" for m, w in widened.items() if w > 0]
            relax += [f"{m}: STILL SHORT after maximum relaxation, only "
                      f"{int(in_box(df.iloc[chosen], boxes[m]).sum())}/{config.PLAYLIST_LEN} picks in the widened box "
                      f"(need {config.BLEND_MIN_PER_PART}); this part of the blend is not satisfied" for m in short_of()]

        picks = df.iloc[chosen].copy()
        picks.insert(0, "rank", range(1, len(picks) + 1))
        picks["match_score"] = [round(float(sim_of[i]), 3) for i in chosen]
        picks["explanation"] = [self.explain(r, target) for _, r in picks.iterrows()]
        picks["spotify_url"] = picks["track_id"].map(spotify_url)
        fit = {}
        if mode == "mood":
            for m in moods:
                picks[f"in_{m}_box"] = in_box(picks, config.MOODS[m]["box"])
                fit[m] = {"in_box": int(picks[f"in_{m}_box"].sum()), "of": len(picks)}
        filt = [{"track_name": df.at[i, "track_name"], "artists": df.at[i, "artists"],
                 "reason": filter_reason(df.loc[i]), "spotify_url": spotify_url(df.at[i, "track_id"])}
                for i in filtered]
        seed = None if seed_idx is None else {"track_name": df.at[seed_idx, "track_name"],
                                              "artists": df.at[seed_idx, "artists"],
                                              "genre_family": df.at[seed_idx, "genre_family"]}
        return Playlist(picks.reset_index(drop=True), mode, space, list(moods), mm, seed, fit, relax, filt)

    def nearest_filtered(self, q_space: str, q: np.ndarray, depth: int = 5000):
        """Closest catalog track the comedy / speechiness filter removes (for the app's demo expander)."""
        idx, _ = self.index[q_space].query(q, depth)
        for i in idx:
            if not self.playable[i]:
                return {"track_name": self.df.at[i, "track_name"], "artists": self.df.at[i, "artists"],
                        "reason": filter_reason(self.df.loc[i]), "spotify_url": spotify_url(self.df.at[i, "track_id"])}
        return None


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    return Engine()


def check_playlist(pl: Playlist) -> dict:
    p = pl.picks
    return {
        "n_tracks": len(p),
        "max_per_artist": int(p["primary_artist"].value_counts().max()),
        "comedy_tracks": int(p["is_comedy"].sum()),
        "speechiness_over_0.66": int((p["speechiness"] > config.SPEECHINESS_MAX).sum()),
        "fit_per_part (consistency check only)": pl.fit_text(),
        "relaxation": pl.relaxation or "none",
        "all_have_score_explanation_link": bool(p["match_score"].notna().all() and (p["explanation"].str.len() > 0).all()
                                               and p["spotify_url"].str.startswith("https://open.spotify.com/track/").all()),
    }


def main():
    eng = get_engine()
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    for space in ("raw", "learned"):
        pl = eng.build(prompt="chill but focused", matcher="sentence", space=space)
        print(f"\n=== 'chill but focused' | sentence matcher -> {pl.match.label} | space: {space} ===")
        chk = check_playlist(pl)
        for k, v in chk.items():
            print(f"  {k}: {v}")
        assert chk["n_tracks"] == 20 and chk["max_per_artist"] <= 2 and chk["comedy_tracks"] == 0
        assert chk["speechiness_over_0.66"] == 0 and chk["all_have_score_explanation_link"]
        assert all(f["in_box"] >= 8 for f in pl.fit.values()) or pl.relaxation
        print(f"  candidates removed by the comedy/speechiness filter: {len(pl.filtered_out)}")
        print(pl.picks[["rank", "track_name", "artists", "match_score", "energy", "valence",
                        "in_chill_box", "in_focus_box", "explanation"]].head(8).to_string(index=False))
        print(f"  first link: {pl.picks.spotify_url.iloc[0]}")
    q = eng.target_query(mood_target(["chill", "focus"]), "raw")
    print("\nnearest track the filter would remove for 'chill but focused':", eng.nearest_filtered("raw", q))
    pl = eng.build(seed_idx=int(np.flatnonzero(eng.df["split"].values == "test")[0]), space="learned")
    print(f"\nseed mode check ({pl.seed['track_name']} by {pl.seed['artists']}): {check_playlist(pl)}")


if __name__ == "__main__":
    main()
