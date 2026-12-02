# 🎧 VibeCheck: type a mood, get a playlist

**Type a mood, get a playlist of 20 songs that actually fit it.** Type something like "chill but focused" (or pick a
song you like) and get 20 real Spotify songs, each with a "why this song" reason and a play link. No account and no
listening history needed.

**The question we tested:** mood playlists are usually made by hand or from whatever is popular. We built VibeCheck
two ways, the simple way and the machine-learning way, and tested which one actually makes better playlists:

1. **Reading your mood:** matching keywords vs a sentence model that understands phrasing.
2. **Finding similar songs:** the songs' original audio features vs "fingerprints" learned by a small neural network.

**What we found:** fingerprints gave a slightly better genre match (27.4% vs 25.8% of picks in the seed song's genre
family) with the same artist variety. The sentence model understood every unusual phrasing on the practice prompts,
but on the locked final test it scored 6/8 vs keywords' 7/8 (it twice mistook "night" for sleep). A blind taste test
with real listeners is the final check (in progress).

**The app has three tabs:**

| Tab | What's there |
|---|---|
| **What this is** | The problem, the question we tested, and what we found, on one screen |
| **How it works** | Five plain steps from a sentence to 20 songs (each tagged with its course week), the confusion matrices, and the full comparison tables |
| **Demo** | Type a mood and get a playlist, compare the two ways side by side, see what got filtered out, start from a song you like, and take the 2-minute blind taste test |

Open the app with `?start=taste-test` at the end of the URL to jump straight to the taste test (the QR code does this).

Team Dinosaurs: Anoushka Kancherla, Khushi Patel, Nishant Choday, Riaan Joshi · I 320D Applied Machine Learning w/
Python, Fall 2026. Full write-up: `results/final_summary.md`. Build record: `BUILD_LOG.md`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the demo

```bash
streamlit run app.py
```

## Layout

- `src/config.py`: moods, genre families, paths, seeds, prompt sets
- `src/data_prep.py`: load + deduplicate the Spotify Tracks Dataset, map genres to families
- `src/features.py`: audio features, artist-holdout split, scaler
- `src/baselines.py`: random, most popular, raw-feature KNN
- `src/genre_models.py`: logistic regression reference + small MLP (hidden layer = song fingerprint)
- `src/text_matchers.py`: keyword baseline vs. sentence-transformer mood matcher
- `src/playlist.py`: one playlist builder for every mode
- `src/evaluate.py`: evaluation harness (mood fit, artist diversity, genre relevance, reported separately)
- `src/listener_review.py`: blind listener preference test
- `src/search.py`: forgiving song search with "did you mean"
- `src/responses.py`: where real taste-test responses are stored (local file, or a private Hugging Face dataset on Spaces)
- `app.py`: Streamlit UI (What this is · How it works · Demo)
- `results/`: metrics and figures for the report

Data: [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) (Hugging Face).
Build spec: `INSTRUCTIONS.md`. Instructor feedback: `docs/`.

## Rebuild everything from scratch

```bash
python -m src.data_prep          # Step 1: download + deduplicate (113,999 -> 81,206 songs), genre families
python -m src.features           # Step 3: artist-holdout split + scaler (train only)
python -m src.baselines          # Step 4: random / popular / raw KNN seed-song test
python -m src.genre_models       # Steps 5-6: logistic regression reference + small MLP + fingerprints
python -m src.text_matchers      # Step 7: keyword vs sentence model on the dev prompts
python -m src.playlist           # Step 8: "chill but focused" worked example + checks
python -m src.evaluate --set dev    # Step 9: comparison tables (final set is locked until FINAL_EVAL_UNLOCKED)
python -m src.listener_review --set final              # Step 10: blind pairs + printable form
python -m src.listener_review --set final --summarize  # after listeners submit in the app
```

Results land in `results/` (`final_summary.md` is the write-up). The full build record is `BUILD_LOG.md`.

## Deploy to Hugging Face Spaces (optional)

1. Create a new Space with the **Streamlit** SDK.
2. Push this repo (`app.py` and `requirements.txt` are at the root, which is what Spaces expects).
3. `data/` and `models/` are gitignored. Either run the rebuild commands above once in the Space (add a small
   startup script), or commit the five artifacts the app needs: `data/tracks_clean.parquet` (~8 MB),
   `data/split_assignments.csv`, `models/scaler.pkl`, `models/mlp.pt` and `models/fingerprints.npy` (~21 MB,
   use Git LFS).
4. The sentence model (`all-MiniLM-L6-v2`) downloads automatically on first run. No API keys are needed.
