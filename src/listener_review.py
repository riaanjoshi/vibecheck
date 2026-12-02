"""Step 10: blind listener preference test (raw vs learned), the INDEPENDENT quality check.

Separate from the energy/valence consistency check: real people pick the better playlist.
- generate_pairs(): for each prompt, the raw and learned playlists (sentence matcher), shown as
  "Playlist A" / "Playlist B" in a random order; the method is hidden (key stored separately).
- The form: a Streamlit page in app.py (Listener review tab) or the printable results/listener_form_<set>.md.
- summarize(): wins / losses / ties per method WITH the sample size (listeners x prompts).

Run:
  python -m src.listener_review --set dev --simulate 6     # end-to-end test on SIMULATED responses
  python -m src.listener_review --set final --summarize     # real responses only (local file or the Space's dataset)
"""
import argparse

import numpy as np
import pandas as pd

from src import config
from src.evaluate import prompt_set
from src.playlist import get_engine

PAIRS = lambda s: config.RESULTS_DIR / f"listener_pairs_{s}.csv"
KEY = lambda s: config.RESULTS_DIR / f"listener_key_{s}.csv"
FORM = lambda s: config.RESULTS_DIR / f"listener_form_{s}.md"
RESPONSES = lambda s: config.RESULTS_DIR / f"listener_responses_{s}.csv"
SIMULATED = lambda s: config.RESULTS_DIR / f"listener_responses_{s}_SIMULATED.csv"
SHOW = 10   # tracks shown per playlist in the form (keeps the task short for listeners)


def generate_pairs(set_name: str, seed: int = config.SEED) -> pd.DataFrame:
    eng = get_engine()
    rng = np.random.default_rng(seed)
    pairs, keys, seen = [], [], set()
    for item in prompt_set(set_name):
        raw = eng.build(prompt=item["prompt"], matcher="sentence", space="raw")
        learned = eng.build(prompt=item["prompt"], matcher="sentence", space="learned")
        sig = tuple(raw.picks.track_id)
        if sig in seen:                  # prompts that map to the same mood give identical pairs: ask once
            continue
        seen.add(sig)
        pid = f"{set_name}-{len(pairs) + 1:02d}"
        order = ["raw", "learned"] if rng.random() < 0.5 else ["learned", "raw"]
        pls = {"raw": raw, "learned": learned}
        fmt = lambda pl: " || ".join(f"{r.track_name} - {r.artists.replace(';', ', ')} ({r.spotify_url})"
                                     for r in pl.picks.head(SHOW).itertuples())
        pairs.append({"pair_id": pid, "prompt": item["prompt"], "A": fmt(pls[order[0]]), "B": fmt(pls[order[1]])})
        keys.append({"pair_id": pid, "A": order[0], "B": order[1]})
    pairs, keys = pd.DataFrame(pairs), pd.DataFrame(keys)
    pairs.to_csv(PAIRS(set_name), index=False)
    keys.to_csv(KEY(set_name), index=False)
    with open(FORM(set_name), "w") as f:
        f.write(f"# VibeCheck listener review ({set_name} prompts)\n\n"
                "For each prompt, listen to a few songs from Playlist A and Playlist B (Spotify links), then circle the "
                "playlist that fits the prompt better. You don't know how either playlist was made.\n\n"
                "Listener name or ID: ____________\n\n")
        for p in pairs.itertuples():
            f.write(f"## {p.pair_id}: \"{p.prompt}\"\n\n**Playlist A**\n\n")
            f.write("\n".join(f"{i}. {t}" for i, t in enumerate(p.A.split(" || "), 1)))
            f.write("\n\n**Playlist B**\n\n")
            f.write("\n".join(f"{i}. {t}" for i, t in enumerate(p.B.split(" || "), 1)))
            f.write("\n\nBetter fit:  ☐ A   ☐ B   ☐ no preference\n\n")
    return pairs


def simulate_responses(set_name: str, n_listeners: int, seed: int = config.SEED) -> pd.DataFrame:
    """TEST DATA ONLY: random choices to exercise the pipeline. Never report these as results."""
    pairs = pd.read_csv(PAIRS(set_name))
    rng = np.random.default_rng(seed + 1)
    rows = [{"listener_id": f"sim{l + 1}", "pair_id": pid, "choice": rng.choice(["A", "B", "none"], p=[0.45, 0.45, 0.10])}
            for l in range(n_listeners) for pid in pairs.pair_id]
    out = pd.DataFrame(rows)
    out.to_csv(SIMULATED(set_name), index=False)
    return out


def summarize(set_name: str, responses: pd.DataFrame, simulated: bool = False) -> str:
    key = pd.read_csv(KEY(set_name))
    pairs = pd.read_csv(PAIRS(set_name))
    r = responses.merge(key, on="pair_id", how="left")
    r["winner"] = np.where(r.choice == "A", r.A, np.where(r.choice == "B", r.B, "no preference"))
    n_listeners = r.listener_id.nunique()
    n_prompts = r.pair_id.nunique()
    n = len(r)
    counts = r.winner.value_counts().reindex(["learned", "raw", "no preference"], fill_value=0)
    per_prompt = (r.merge(pairs[["pair_id", "prompt"]], on="pair_id")
                  .pivot_table(index="prompt", columns="winner", values="listener_id", aggfunc="count", fill_value=0))
    tag = "SIMULATED TEST DATA, NOT REAL LISTENERS. " if simulated else ""
    lines = [f"# Listener review summary ({set_name} prompts)",
             "",
             f"**{tag}Sample size: {n_listeners} listeners x {n_prompts} prompts = {n} judgments.**",
             "",
             "Blind pairwise preference: raw-feature playlist vs learned-fingerprint playlist (sentence matcher, same "
             "prompt, order randomized, method hidden). This is the independent check of whether songs fit the mood; "
             "the energy/valence box fit is only a consistency check.",
             "",
             "| Method | Wins | Share of judgments |", "|---|---|---|"]
    for m in ["learned", "raw", "no preference"]:
        lines.append(f"| {m} | {counts[m]} | {counts[m] / n:.0%} |")
    lines += ["", "Per prompt (number of listeners preferring each):", "",
              "| prompt | " + " | ".join(per_prompt.columns) + " |", "|---|" + "---|" * len(per_prompt.columns)]
    for p, row in per_prompt.iterrows():
        lines.append(f"| {p} | " + " | ".join(str(v) for v in row.values) + " |")
    lines += ["", f"With {n} judgments from {n_listeners} people this is a small, indicative check, not a "
                  "statistically powered test."]
    text = "\n".join(lines)
    suffix = "_SIMULATED" if simulated else ""
    with open(config.RESULTS_DIR / f"listener_summary_{set_name}{suffix}.md", "w") as f:
        f.write(text + "\n")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["dev", "final"], default="dev")
    ap.add_argument("--simulate", type=int, default=0, help="N simulated listeners (pipeline test only)")
    ap.add_argument("--summarize", action="store_true", help="summarize real responses in listener_responses_<set>.csv")
    args = ap.parse_args()
    if args.summarize:
        from src import responses
        real = responses.load(args.set)            # real responses only: no tests, never the SIMULATED file
        print(summarize(args.set, real) if len(real) else f"No real responses yet for the {args.set} set (sample size 0).")
        return
    pairs = generate_pairs(args.set)
    print(f"generated {len(pairs)} blind pairs -> {PAIRS(args.set).name}, key -> {KEY(args.set).name}, "
          f"printable form -> {FORM(args.set).name}")
    print(pairs[["pair_id", "prompt"]].to_string(index=False))
    if args.simulate:
        resp = simulate_responses(args.set, args.simulate)
        print(f"\nsimulated {len(resp)} responses -> {SIMULATED(args.set).name}\n")
        print(summarize(args.set, resp, simulated=True))


if __name__ == "__main__":
    main()
