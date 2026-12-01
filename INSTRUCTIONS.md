# VibeCheck — Claude Code Build Instructions (start to finish)

How to use this file: Open Claude Code in an empty project folder and paste the MASTER PROMPT (bottom of this file) as your first message. Then work through Steps 0–11 in order, and do not move to the next step until that step's "Done when" checks pass. Every requirement below comes from Dr. Mishra's written feedback on the proposal (Nov 2, 2026) and the progress report (Nov 17, 2026) — the feedback is reproduced verbatim in the two PDFs returned with these instructions, and the final report and presentation are graded against it.

**Project:** VibeCheck: Type a Mood, Get a Playlist (Team Dinosaurs — Anoushka Kancherla, Khushi Patel, Nishant Choday, Riaan Joshi). Applied Machine Learning w/ Python final project. Type a mood ("chill but focused") or pick a seed song, get a 20-song playlist, and show which learned component actually improves the playlists.

## Combined-prompt additions (2026-12-01, supersede the pacing above)

The combined prompt repeats Steps 0–11 unchanged and adds:

- **Pacing: one-go run.** Run Steps 0–11 in order without stopping for "continue". Run every Done-when check; if one fails, fix it, re-run, and log it. Don't ask questions. Use judgment for (1) the genre→family dictionary for the 12 families named in the progress report and (2) the missing dev prompts and the 8 final prompts (the 4 named dev prompts must be in the dev set; final 8 locked until Step 11). End with one summary: every step's check results, the mapping, the full prompt lists, and every failure or deviation from the spec or the progress-report reference numbers.
- **Documentation: BUILD_LOG.md** in the project root, updated after every step (what and why, files, commands, exact check results with real numbers, failures and fixes, judgment calls). Log build start and end. Confirm it is complete in the final summary.
- **Class-materials-only rule (hard constraint, wins over the spec).** Use only techniques covered in Applied Machine Learning w/ Python. Named in Dr. Mishra's feedback: logistic regression; nearest-neighbor retrieval on standardized features; train/validation/test splits; accuracy, macro-F1, top-3 accuracy and confusion matrices; small neural networks and their hidden representations (Week 7); pretrained text features / sentence embeddings (Week 11).
  1. Tag every method in BUILD_LOG.md with its course topic. No course source → don't use it; swap for the closest in-class alternative and log the swap.
  2. For every method in the final build, add a 2–3 sentence plain-English explanation (what it does, why it's used, inputs and outputs) to BUILD_LOG.md.
  3. When the syllabus/Canvas topic list and project rubric are pasted, re-audit the whole build against them before writing more code, and add a BUILD_LOG.md section mapping each rubric criterion to the step and output that satisfies it.
- **If parts already exist** (Steps 0–2 did), audit them against the prompt instead of rebuilding, fix what doesn't comply, log the audit, and continue from the first incomplete step.

## Non-negotiable rules (from the instructor's feedback)

1. The demo MUST be a proper user interface (Streamlit app). A notebook demo is explicitly not acceptable.
2. The text-to-songs mapping is defined, never direct: prompt → matched written mood descriptions → mood(s) → audio-feature targets → song retrieval. A sentence embedding and an audio-feature vector are never compared directly.
3. Keyword matcher stays as the baseline text matcher; the pretrained sentence model is the learned version.
4. Compare standardized raw audio-feature retrieval against retrieval in the hidden representation of ONE small genre classifier (a small neural net). Logistic regression is the genre-classification reference only. Do NOT build random forest + XGBoost + a neural net.
5. Deduplicate tracks BEFORE any split, and use an artist-holdout split (test artists never appear in training).
6. Energy/valence box matching is a CONSISTENCY check only — never present it as independent proof of playlist quality. Report mood fit, artist diversity, and seed-song genre relevance SEPARATELY.
7. Keep a small FIXED prompt set for final evaluation, locked until the final-evaluation step, and use separate prompts for development.
8. Comedy / spoken-word filter is mandatory: no comedy tracks and no very-high-speechiness tracks in any playlist.

## Step 0 — Project setup

Create this structure and a `requirements.txt` (pandas, numpy, scikit-learn, torch, sentence-transformers, streamlit, datasets, plotly, matplotlib), a `.gitignore` (data/, models/, pycache), and a `README.md` stub. Initialize git. All later code goes in the modules below — no notebooks for the deliverable (notebooks allowed only as scratch, never as the demo).

```
vibecheck/
  data/            (raw + processed, gitignored)
  models/          (trained artifacts, gitignored except small configs)
  src/
    config.py      (moods, genre families, paths, seeds)
    data_prep.py
    features.py
    baselines.py
    genre_models.py
    text_matchers.py
    playlist.py
    evaluate.py
    listener_review.py
  app.py           (Streamlit UI)
  results/         (metrics JSON/CSV + figures for the report)
```

**Done when:** `pip install -r requirements.txt` succeeds in a fresh venv and the folder structure exists.

## Step 1 — Data load and cleaning (`src/data_prep.py`)

- Load the Spotify Tracks Dataset from Hugging Face (`maharshipandya/spotify-tracks-dataset`, ~114k tracks, `track_genre` per row) with the `datasets` library. No API keys, no scraping.
- Deduplicate BEFORE splitting: drop repeated `track_id`s, then drop repeated (track_name, artists) pairs (re-releases). Expected result: 113,999 rows → about 81,206 unique songs (the team's progress report numbers — if your count differs, print both dedupe stages' counts and explain why).
- Group the ~114 genres into the 12 genre families the team defined (metal, calm, electronic, edm_dance, jazz_blues, folk_country, rock, pop, world, kids_misc, + the remaining families from the progress report's confusion analysis). Put the genre→family mapping in `config.py` as an explicit dictionary so it is inspectable.
- Save the cleaned table to `data/tracks_clean.parquet` (or CSV) with a `genre_family` column.

**Done when:** the script prints raw rows, rows after track_id dedupe, rows after name+artist dedupe, and the final unique-song count, and the cleaned file exists.

## Step 2 — Moods (`src/config.py`)

Define the six moods with the team's exact audio targets and one written description paragraph per mood (the descriptions are what the sentence model matches against — write them as natural prose a person would say, e.g. chill: "relaxed, warm, acoustic songs for a lazy day"):

- focus: energy 0.40, valence 0.45 — steady, mostly instrumental music for studying
- hype: energy 0.88, valence 0.75, tempo about 128 BPM — loud upbeat danceable songs for the gym or a party
- chill: energy 0.40, valence 0.70 — relaxed warm acoustic songs for a lazy day
- sad: energy 0.30, valence 0.15 — slow minor-key songs for a breakup
- sleep: energy 0.10, valence 0.25 — very soft acoustic instrumental music
- angry: energy 0.92, valence 0.20 — loud intense dark songs to vent

Each mood also gets an energy/valence BOX (a range around the target, e.g. ±0.15 on each axis) used only for the consistency check.

**Done when:** `config.py` exposes `MOODS` with target vector, box, and description text for all six moods.

## Step 3 — Features and splits (`src/features.py`)

- Audio feature list: energy, valence, tempo, danceability, acousticness, instrumentalness, loudness, speechiness, liveness (standardize all with StandardScaler fit on TRAIN only).
- Artist-holdout split: split by artist so no artist appears in more than one of train/validation/test (about 70/15/15 by artist). Save the split assignments so every later step uses the identical split.

**Done when:** a check prints zero artist overlap between train/val/test and the scaler is fit on train only.

## Step 4 — Baselines (`src/baselines.py`)

Implement three baselines: (a) random songs, (b) top-20 most popular songs, (c) raw-feature nearest neighbors (cosine distance on standardized features) with a max-2-songs-per-artist cap, plus a no-cap variant. Seed-song mode: neighbors of a chosen track. Mood mode: neighbors of the mood's target vector.

**Done when:** for a fixed seed song, the raw KNN baseline reproduces the progress report's ballpark: same-family share ≈ 0.265 with the cap (≈2.8× the random baseline's ≈0.094) and ~19 unique artists per 20 picks.

## Step 5 — Genre reference: logistic regression (`src/genre_models.py`)

Train multinomial logistic regression (balanced class weights, C selected on validation) to predict the 12 genre families on the artist-holdout split. Report accuracy, macro-F1, top-3 accuracy on UNSEEN artists (progress report reference points: accuracy 0.316, macro-F1 0.283, top-3 0.584, vs. 0.127 for always predicting the largest family) and save the confusion matrix figure to `results/`. This model is the classification reference only — its job is context, not playlists.

**Done when:** metrics are printed and saved to `results/genre_reference_metrics.json` and are in the same range as the reference points.

## Step 6 — Small neural net + learned song fingerprints (`src/genre_models.py`)

Train ONE small MLP genre classifier (e.g. 2 hidden layers, 128 → 64 units, dropout, early stopping on validation). After training, take the 64-unit hidden layer's activations as each song's learned fingerprint. Build a nearest-neighbor index over fingerprints for all cleaned tracks. Save the model and the fingerprint matrix.

**Done when:** the net's test metrics are reported next to logistic regression's, the fingerprint matrix is saved, and a lookup returns the 20 nearest songs to any seed song in fingerprint space.

## Step 7 — Text matchers (`src/text_matchers.py`)

- Keyword baseline: match prompt words/phrases against a keyword list per mood; return the best mood or "no match" (progress report: it got 6 of 10 dev prompts; the misses were "pregame before the football game", "stuck in traffic and annoyed", "rainy day in my dorm", "main character energy walking to class" — the sentence model must beat this).
- Sentence model: embed the prompt and each mood's written description with a pretrained sentence transformer (all-MiniLM-L6-v2). Pick the closest description(s) by cosine similarity. This is the ONLY text step; the matched mood(s) then map to audio-feature targets per the defined mapping in Rule 2.
- Mixed prompts: if the top-2 mood similarities are close (within a configurable margin, e.g. 0.05), treat the prompt as a blend (e.g. "chill but focused" → chill + focus). For a blend, the playlist target is the average of the two mood targets AND the playlist must satisfy BOTH parts: when building the playlist, require at least 8 of the 20 picks to fall in each mood's energy/valence box (relax the box gradually if the catalog can't fill it, and report the relaxation). Report fit-to-part-1 and fit-to-part-2 separately — never a single blended fit number that hides a failed part.

**Done when:** both matchers run on all 10 dev prompts, the sentence model matches a sensible mood for all four keyword-miss prompts above, and "chill but focused" returns a chill+focus blend.

## Step 8 — Playlist builder (`src/playlist.py`)

One function used by every mode: inputs = target (mood target vector or seed song), space (raw features or fingerprints), matcher choice; output = 20 tracks. Pipeline: retrieve the 200 nearest candidates → apply the comedy filter (drop `track_genre == "comedy"` and any track with speechiness > 0.66) → enforce max 2 per artist → for blends enforce the dual-box rule from Step 7 → take the top 20. Every pick carries an explanation: match score and the 2–3 audio features closest to the target (e.g. "energy 0.42 vs target 0.40"). Every track links to Spotify: `https://open.spotify.com/track/<track_id>`.

**Done when:** a "chill but focused" playlist has 20 tracks, ≤2 per artist, zero comedy/high-speechiness tracks, ≥8 picks in each mood's box (or a printed relaxation note), and every pick has a score + explanation + Spotify link.

## Step 9 — Evaluation harness (`src/evaluate.py`)

- Prompt sets in `config.py`: the team's 10 DEV prompts (for tuning) and 8 FINAL prompts (locked — the harness refuses to run final prompts until a `FINAL_EVAL_UNLOCKED` flag is set in the final step).
- For every prompt × {keyword, sentence} × {raw, learned} and for 200 random seed songs × {raw, learned}: generate playlists and report these metrics SEPARATELY (never merged into one score): (1) mood fit = share of picks inside the target mood's energy/valence box — labeled in every output as "consistency check only"; for blends, fit per part; (2) artist diversity = unique artists per 20 picks; (3) seed-song genre relevance = same-family share (seed mode).
- Produce the two comparison tables the instructor explicitly asked to see: (a) SAME prompts, keyword matcher vs sentence model; (b) SAME prompts, raw features vs learned fingerprints — with a short written summary of what actually changed (which picks differ and why).
- Save all metrics to `results/eval_*.csv` and the tables as markdown to `results/` for direct use in the report and slides.

**Done when:** both comparison tables exist, all three metrics are reported separately in each, and the final-prompt lock is demonstrably in place.

## Step 10 — Listener review (`src/listener_review.py`)

The independent quality check (separate from the energy/valence consistency check): a small blind preference test. Generate playlist pairs (raw vs learned, same prompt, order randomized, method hidden), a simple form (a Streamlit page in the app or a CSV + Google-Form-style printout) where each listener picks the better playlist per prompt, and a summary that reports wins/losses per method WITH the sample size stated (number of listeners × prompts). Target 5–10 listeners.

**Done when:** the pair generator and the summary script run end-to-end on test data and the summary prints the sample size.

## Step 11 — Streamlit demo app (`app.py`) and finish

Build the proper user interface (this is the graded demo — not a notebook):

- Mood mode: one text box for a free-text mood; toggles for matcher (keyword / sentence model) and representation (raw features / learned fingerprints); a "compare" view showing the raw vs learned playlists for the SAME prompt side by side, and keyword vs sentence results for the same prompt.
- Seed-song mode: pick a track, get its 20 neighbors under the chosen representation.
- Playlist display: a table of the 20 picks with artist, track, Spotify link, match score, and the 2–3 feature explanation per pick; for mixed prompts, show fit-to-each-part (e.g. "chill: 10/20 in box · focus: 9/20 in box").
- Worked example built in: preload the "chill but focused" example so the presentation can show a short playlist example and the comedy filter in action (show one filtered-out comedy/high-speechiness track in an expander labeled "filtered out, and why").
- Run: `streamlit run app.py`. Optionally prepare for Hugging Face Spaces (keep `requirements.txt` at repo root; note the deploy steps in README).
- Final evaluation: set `FINAL_EVAL_UNLOCKED`, run the locked 8 final prompts through the full harness, save results, and write `results/final_summary.md`: the raw-vs-learned verdict (which representation to carry forward and the evidence), keyword-vs-sentence verdict, listener-review result with sample size, and the known failure modes (culture-based families like world/pop classify poorly from audio features; single-day dataset snapshot; Spotify features are estimates).

**Done when:** the app runs locally, every toggle works, the final evaluation outputs exist, and `results/final_summary.md` answers, in order, every bullet of the instructor's two feedback comments.

---

## MASTER PROMPT

Build the VibeCheck final project exactly to the spec in this folder's instructions file (Steps 0–11). Work step by step: complete one step, run its "Done when" checks, show me the output, and wait for me to say "continue" before starting the next step. Hard rules you must never break: (1) the demo is a Streamlit app, never a notebook; (2) text is matched to written mood descriptions and then mapped to audio-feature targets — never compare a sentence embedding directly to an audio vector; (3) keyword matcher = baseline, sentence model = learned matcher; (4) learned representation = hidden layer of ONE small neural-net genre classifier, logistic regression is only the genre reference — do not add random forest or XGBoost; (5) deduplicate before splitting and use an artist-holdout split; (6) energy/valence box fit is labeled "consistency check only" everywhere it appears, and mood fit, artist diversity, and seed-song genre relevance are always reported separately; (7) the 8 final prompts stay locked until Step 11; (8) every playlist filters out comedy tracks and speechiness > 0.66 and caps 2 songs per artist; (9) mixed prompts like "chill but focused" must satisfy both moods (at least 8 of 20 picks in each mood's box) with fit reported per part. The datasets, mood targets, genre families, and reference metrics are all specified in the steps — use those exact values. If a step's check fails, fix it before moving on and tell me what was wrong.
