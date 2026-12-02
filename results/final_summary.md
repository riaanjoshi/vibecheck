# VibeCheck: final summary

Team Dinosaurs (Anoushka Kancherla, Khushi Patel, Nishant Choday, Riaan Joshi), I 320D Applied Machine Learning w/ Python, Fall 2026.
Final evaluation run on 2026-12-01 after unlocking the 8 final prompts (`FINAL_EVAL_UNLOCKED = True`). Source tables: `table_keyword_vs_sentence_final.md`, `table_raw_vs_learned_final.md`, `eval_final_prompts.csv`, `eval_final_seed_songs.csv`, `genre_model_comparison.json`.

**Reading rule for every number below:** mood fit (share of picks inside a mood's energy/valence box) is a **consistency check only**. The boxes use the same energy/valence rules that define the moods, so mood fit can't independently show the playlists are good. Mood fit, artist diversity and seed-song genre relevance are reported **separately** and never combined.

## Verdicts

### Raw features vs learned fingerprints: carry forward the learned fingerprints (decided)

| Evidence (same seeds, same prompts) | Raw features | Learned fingerprints |
|---|---|---|
| Seed-song genre relevance, 200 unseen-artist seeds | 0.258 | **0.274** (learned better on 86 seeds, tie 49, raw better 65; ≥ raw in 11 of 12 families) |
| Artist diversity, seed mode (unique / 20) | 18.91 | 18.94 |
| Artist diversity, 8 final prompts (sentence matcher) | 18.9 | 18.6 |
| Mood fit, final prompts where the mood was matched correctly (consistency check only) | chill 0.95, sad 0.95, sleep 1.00, angry 1.00; chill + focus 0.55 · 0.40; sad + sleep 0.40 · 0.50 | chill 1.00, sad 1.00, sleep 1.00, angry 1.00; chill + focus 0.70 · 0.40; sad + sleep 0.40 · 0.60 |
| Picks shared between the two spaces | 5–12 of 20 per prompt, 6.75 of 20 per seed | |
| Random / most-popular baselines, genre relevance | 0.102 / 0.096 | |

The learned fingerprints win on the one automatic metric that isn't circular (seed-song genre relevance), by a small margin (+0.016), at no cost to artist diversity. They also never do worse on the consistency check. The trade-off: they pull picks toward one genre cluster (angry: 8 → 12 metal tracks; "mellow but productive": 9 of 15 new picks are latin/tango). That makes playlists more coherent but less varied, and the blind listener review has now settled whether listeners like it. **Decision: carry the learned fingerprints forward as the representation. The decision is supported by both independent checks: seed-song genre relevance (0.274 vs 0.258) and the blind listener review (learned 62, raw 54, no preference 7, of 123 judgments).** The app keeps both representations behind a toggle and a side-by-side compare view.

### Keyword matcher vs sentence model: the sentence model's dev-set win did not hold on the locked final prompts

| Prompt set | Keyword (baseline) | Sentence model (learned) |
|---|---|---|
| 10 dev prompts (used for tuning) | 6/10 (4 "no match", so no playlist) | 10/10 |
| **8 final prompts (locked, untouched until now)** | **7/8** (1 "no match") | **6/8** (2 wrong moods) |

- The sentence model's real advantage is **coverage**: it understood all four dev prompts with no mood words ("pregame before the football game" → hype, "stuck in traffic and annoyed" → angry, "rainy day in my dorm" → chill, "main character energy walking to class" → hype), where the keyword matcher produced no playlist at all.
- On the final prompts it **confidently picked the wrong mood twice**: "late night coding session, need to concentrate" → sleep + focus (expected focus), and "getting ready for a night out with my friends" → sleep (expected hype; the keyword matcher returned "no match" here). A post-hoc diagnostic (run after the locked evaluation, not used to change anything) shows both errors come from the one-line "Sleep music." text I added to each mood's matching texts while tuning on dev prompts: the word "night" is closest to it (0.41 and 0.38). So that dev tuning overfit, and the locked final set caught it.
- **Verdict:** neither matcher clearly wins on the final set. The sentence model is the better product choice for unusual phrasing (it always returns a playlist, and that's where the keyword baseline fails completely), but it fails silently when it's wrong, while the keyword matcher fails visibly ("no match"). The fix (drop the mood-name line, or fall back to keywords when a keyword hit exists) has to be checked on new prompts, not on these final 8, which are now spent.

### Listener review (independent check)

**Completed: 14 listeners, 123 judgments.** Blind pairwise preference between the raw-feature and the learned-fingerprint playlist for the same prompt (order randomized, method hidden), run on the final prompt set (7 blind pairs: the 8 final prompts minus one duplicate sleep playlist).

| Method | Wins | Share of judgments |
|---|---|---|
| learned | 62 | 50% |
| raw | 54 | 44% |
| no preference | 7 | 6% |

Per prompt (number of listeners preferring each):

| prompt | learned | no preference | raw |
|---|---|---|---|
| furious after losing the championship | 7 | 3 | 8 |
| getting ready for a night out | 9 | 1 | 8 |
| late night coding session | 13 | 0 | 5 |
| lazy beach afternoon | 11 | 2 | 5 |
| melancholy and sleepy on a cold night | 8 | 0 | 10 |
| mellow but productive library afternoon | 7 | 1 | 10 |
| missing someone who moved away | 7 | 0 | 8 |

Listeners lean the same way as the genre metric: a small edge for the fingerprints, not a decisive one. With 123 judgments from 14 people this is **a small, indicative check, not a statistically powered test.** The earlier simulated responses (6 simulated listeners, labeled SIMULATED) were never counted as a result.

### Known failure modes

1. **Culture-based genre families classify poorly from audio features.** Test recall: world 0.014, hiphop_rnb 0.13, electronic 0.14, pop 0.17, kids_misc 0.21, vs metal 0.75, calm 0.62 (logistic regression). Audio features can't tell where a song is from or who it's for, which also caps seed-song genre relevance for those families (world 0.23 for both spaces).
2. **Single-day dataset snapshot.** The Spotify Tracks Dataset is a fixed scrape: no new releases, and popularity is frozen at collection time.
3. **Spotify's audio features are estimates.** Energy, valence and the rest are Spotify's model outputs, not ground truth, and the mood targets and boxes are built on them.
4. **The text matcher can fail silently** (see above): a confident wrong mood gives a coherent playlist for the wrong mood.
5. **Same mood → same playlist.** The defined mapping sends every prompt that matches "hype" to the same target, so "leg day at the gym" and "pregame" get identical playlists.
6. **Wrong blends can't be satisfied.** When the matcher returns an unlikely blend (sleep + focus), the dual-box rule has to widen a box (focus widened by 0.025) and the original-box fit stays low (4/20). The app reports this instead of hiding it.
7. **Strict artist holdout costs data.** 11,426 songs (14%) credit artists from more than one split and are excluded from training and evaluation (they remain recommendable).

---

## Answers to the instructor's feedback, in order

### Proposal feedback (Nov 2, 2026)

1. **How the learned representations and the text matcher connect; a defined mapping; keyword matcher as baseline.** Defined mapping, never direct: prompt → compared (as text) with written mood descriptions → matched mood(s) → each mood's audio-feature target (energy/valence from the team's table; the other features from the description; a blend averages two targets) → nearest songs in either song space (raw or learned, where the target is passed through the network). A sentence embedding is never compared with an audio vector. The keyword matcher is kept as the baseline and compared on the same prompts (verdict above).
2. **Compare standardized audio-feature retrieval with the hidden representation of ONE small genre classifier; LogisticRegression as the reference; not RF + XGBoost + NN.** Done exactly so: cosine KNN on 9 standardized features vs cosine KNN on the 64-unit hidden layer of one small MLP (9 → 128 → 64 → 12). Logistic regression is the genre reference only (unseen artists: accuracy 0.311, macro-F1 0.277, top-3 0.572, vs. majority 0.094; report 0.316 / 0.283 / 0.584). The MLP reaches 0.349 / 0.321 / 0.628. No random forest or XGBoost was built. *Majority baseline note: 0.094 (0.0945) = test accuracy of always guessing edm_dance, the most common family in the TRAINING set (the fair baseline: a model only knows the training data). 0.130 (0.1304) = share of test songs in world, the most common family in the TEST set (what you would score by peeking at the test set). The progress report's 0.127 appears to be this second kind, measured on the team's earlier genre grouping and split, so it is not directly comparable to either number here.*
3. **Deduplicate before splitting; hold artists out.** Deduplicated first: 113,999 → 89,740 (track_id) → 81,206 (name + artist, case-insensitive), matching the progress report exactly. The artist-holdout split has 0 shared artists between train/val/test, counting featured artists too (train 50,928 / val 9,475 / test 9,377 songs). All classifier metrics and all evaluation seeds use unseen test artists.
4. **Don't evaluate the learned approach only through the energy/valence rules.** Box fit is labeled "consistency check only" in every table, the app and this summary. The comparison is decided on seed-song genre relevance (independent of the mood boxes), artist diversity, and the blind listener review (pipeline ready, real data still to collect).
5. **Small fixed final prompt set, separate dev prompts.** 10 dev prompts (incl. the four keyword misses) for all tuning. 8 final prompts fixed in `src/config.py`; the harness refused them (exit code 2) until the flag was set in this final step. The sentence model's final-set drop (10/10 → 6/8) is exactly the overfitting this separation exists to catch.
6. **Report mood fit, artist diversity and seed-song genre relevance separately.** Every table has separate columns for each. No combined score exists anywhere in the code.
7. **Optional small blind preference comparison, with sample size.** Built (`src/listener_review.py`, app tab). Real sample size is currently 0; the summary script always prints "N listeners × M prompts = K judgments".
8. **Milestones.** Week 1 dedupe + artist split + raw KNN baseline (Steps 1–4); Week 2 genre reference + hidden representation (Steps 5–6); Week 3 raw vs learned and keyword vs sentence on dev prompts (Steps 7–9); Week 4 locked final evaluation + demo (Step 11); Week 5 integration, testing and report (this summary, `BUILD_LOG.md`).
9. **Novelty: which learned component actually improves recommendations.** The song fingerprints give a small, consistent gain in seed-song genre relevance (+0.016, 86 vs 65 seed wins) with equal artist diversity. The sentence matcher's gain is coverage of unusual phrasing, but on the locked final prompts it did not beat the keyword baseline (6/8 vs 7/8).

### Progress-report feedback (Nov 17, 2026)

1. **Show what changes with learned song features instead of the original audio features.** See the "what actually changed" section of `table_raw_vs_learned_final.md` and the side-by-side compare view in the app's Demo tab. Only 5–12 of 20 picks stay the same. Learned playlists concentrate on one genre cluster (angry: metal 8 → 12; "mellow but productive afternoon at the library": 15 picks change and 9 are latin/tango, with energy 0.30 → 0.38 and instrumentalness 0.72 → 0.43). Seed-song genre relevance rises 0.258 → 0.274, and artist diversity is unchanged.
2. **Same mood prompt for keyword vs sentence; include "chill but focused"; how you decide a mixed playlist fits both parts.** Table (a) runs both matchers on the same 10 dev and 8 final prompts, in both song spaces. "chill but focused" → chill + focus with both matchers (the sentence model splits the prompt into "chill" | "focused" and matches each clause). **Fitting both parts:** the target is the average of the two mood targets, and the builder must place ≥ 8 of the 20 picks inside **each** mood's energy/valence box, widening a box only if the 200 nearest candidates can't fill it (and saying so). Fit is reported **per part**, never as one blended number: raw chill 11/20 · focus 8/20, learned chill 14/20 · focus 8/20. Without this rule, focus would have been only 3/20 (raw) and 5/20 (learned). On the final set, "mellow but productive afternoon at the library" gives chill 0.55 · focus 0.40 (raw), and "melancholy and sleepy on a cold night" gives sad 0.40 · sleep 0.50 (raw).
3. **Short playlist example; the comedy filter; boxes check consistency, a listener review is the separate check.** The app preloads "chill but focused" (e.g. #1 "ハイキング" by Hirofumi Nakamura, match 0.974, "instrumentalness 0.43 vs target 0.43; tempo 104 vs target 105; loudness −11.1 dB vs target −10.5 dB", with a Spotify link). **Comedy filter:** every playlist drops any track listed under comedy, in any of its genre listings, and any track with speechiness > 0.66, before the 2-per-artist cap (993 comedy tracks and 861 high-speechiness tracks in the catalog). The "Filtered out, and why" section of the app's Demo tab shows an example: "Best Love" by Steve Martin; Steep Canyon Rangers; Paul McCartney, stored as bluegrass but also listed under comedy. Box fit is labeled a consistency check everywhere; the blind listener review is the separate check (completed: 14 listeners, 123 judgments; learned 62, raw 54, no preference 7).
4. **Follow the milestones; a proper UI, not a notebook.** Milestones as in item 8 above. The demo is a Streamlit app (`streamlit run app.py`) with three tabs: **What this is** (problem, research question, headline findings), **How it works** (pipeline steps tagged with course weeks, confusion matrices, comparison tables) and **Demo** (mood demo with matcher and representation choices, side-by-side compare views, filtered-out examples, song demo, and the blind taste test). No notebooks are in the project.

---

## Raw material for the report (due Dec 10: 9 sections, ≤ 6 pages excl. references, Times New Roman 11 pt, single spacing, 1-inch margins)

| Report section | Where the material is | Status |
|---|---|---|
| 1. Problem / Motivation | Proposal §1–2 (`docs/`), README intro, the app's "What this is" tab | Ready |
| 2. Dataset | `BUILD_LOG.md` Step 1 (source, 113,999 → 89,740 → 81,206 dedupe, 12-family mapping table, comedy/speechiness counts) and Step 3 (artist-holdout split sizes) | Ready |
| 3. Methods | `BUILD_LOG.md` "Methods used in the final build" (course-topic table + plain-English explanation per method), Steps 4–8 | Ready |
| 4. Experiments | `BUILD_LOG.md` Steps 4–10 (seed-song test, genre models, dev/final prompt protocol, dev tuning grid for the sentence matcher, evaluation design, listener review design) | Ready |
| 5. Results | Verdicts above; `table_keyword_vs_sentence_final.md`, `table_raw_vs_learned_final.md`, `genre_reference_metrics.json`, `genre_model_comparison.json`, `confusion_logreg.png`, `confusion_mlp.png` | Ready, listener review included (14 listeners, 123 judgments) |
| 6. Related Work | Candidate references below only, no written comparison yet | **Thin: the team needs to write 1–2 paragraphs** |
| 7. Conclusions | Verdicts + known failure modes above | Ready |
| 8. Acknowledgments | Nothing written yet. Candidates: Dr. Abhijit Mishra's feedback; dataset author maharshipandya; open-source libraries (scikit-learn, PyTorch, sentence-transformers, Streamlit); classmates in the taste test | **Thin: one short paragraph needed** |
| 9. References | Candidate list below | Ready, once verified |

**Candidate references (verify details before citing):**
1. maharshipandya, "Spotify Tracks Dataset," Hugging Face. https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset
2. Spotify for Developers blog, Web API changes announcement, Nov. 27, 2024 (as cited in the proposal). https://developer.spotify.com/blog/2024-11-27-changes-to-the-web-api
3. N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," EMNLP-IJCNLP 2019.
4. W. Wang et al., "MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers," NeurIPS 2020 (the base of all-MiniLM-L6-v2).
5. J. A. Russell, "A circumplex model of affect," *Journal of Personality and Social Psychology* 39(6), 1980 (the energy/valence mood space behind the boxes).
6. Y. E. Kim et al., "Music Emotion Recognition: A State of the Art Review," ISMIR 2010.
7. A. van den Oord, S. Dieleman and B. Schrauwen, "Deep content-based music recommendation," NeurIPS 2013 (learned audio representations for recommendation).
8. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *JMLR* 12, 2011.
9. A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," NeurIPS 2019.
