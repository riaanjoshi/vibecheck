# VibeCheck: Type a Mood, Get a Playlist

Team Dinosaurs: Anoushka Kancherla, Khushi Patel, Nishant Choday, Riaan Joshi. I 320D Applied Machine Learning w/ Python, Fall 2026.

Type a mood ("chill but focused") or pick a seed song and get a 20-song playlist, then see which learned component
(sentence-model text matcher, neural-net song fingerprints) actually improves the playlists over simple baselines.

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
- `app.py`: Streamlit UI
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
