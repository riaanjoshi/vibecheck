# (b) Same prompts: raw features vs learned fingerprints (dev prompts, sentence matcher)

> Mood fit = share of the 20 picks inside the expected mood's energy/valence box. **It is a consistency check only:** the boxes use the same energy/valence rules that define the moods, so it is not independent evidence of playlist quality. Blends report fit per part. Mood fit, artist diversity and seed-song genre relevance are separate metrics and are never combined.

| prompt | matched | raw: mood fit (consistency check only) | learned: mood fit (consistency check only) | raw: unique artists | learned: unique artists | shared picks (of 20) | raw: families (n) | learned: families (n) | raw: top family | learned: top family |
|---|---|---|---|---|---|---|---|---|---|---|
| chill but focused | chill + focus | chill 0.55 · focus 0.40 | chill 0.70 · focus 0.40 | 19 | 18 | 5 | 8 | 7 | calm 7 | latin 9 |
| hype me up for leg day at the gym | hype | hype 0.85 | hype 0.90 | 19 | 19 | 12 | 5 | 5 | electronic 6 | kids_misc 8 |
| sad songs for after a breakup | sad | sad 0.95 | sad 1.00 | 20 | 20 | 12 | 8 | 9 | world 4 | rock 4 |
| help me fall asleep | sleep | sleep 1.00 | sleep 1.00 | 18 | 17 | 9 | 3 | 3 | calm 14 | calm 16 |
| so angry I want to scream | angry | angry 1.00 | angry 1.00 | 20 | 18 | 7 | 5 | 5 | metal 8 | metal 12 |
| deep focus for studying for my exam | focus | focus 0.80 | focus 0.95 | 20 | 20 | 6 | 6 | 8 | calm 11 | calm 7 |
| pregame before the football game | hype | hype 0.85 | hype 0.90 | 19 | 19 | 12 | 5 | 5 | electronic 6 | kids_misc 8 |
| stuck in traffic and annoyed | angry | angry 1.00 | angry 1.00 | 20 | 18 | 7 | 5 | 5 | metal 8 | metal 12 |
| rainy day in my dorm | chill | chill 0.95 | chill 1.00 | 18 | 20 | 9 | 7 | 7 | kids_misc 4 | folk_country 5 |
| main character energy walking to class | hype | hype 0.85 | hype 0.90 | 19 | 19 | 12 | 5 | 5 | electronic 6 | kids_misc 8 |

## Seed-song mode (200 random test-split seeds x 20 picks)

Seed-song genre relevance = share of picks in the seed's genre family. Mood fit does not apply.

| method | seed_genre_relevance | unique_artists | max_songs_one_artist |
|---|---|---|---|
| KNN, raw | 0.258 | 18.91 | 1.665 |
| KNN, learned | 0.274 | 18.935 | 1.665 |
| Random songs | 0.102 | 19.945 | 1.055 |
| Top 20 most popular | 0.096 | 19.0 | 2.0 |

Paired, per seed (genre relevance, learned vs raw): {'learned_better': 86, 'tie': 49, 'raw_better': 65, 'mean_diff': 0.0162, 'mean_shared_picks': 6.75}

### Genre relevance by seed family

| seed_family | KNN, learned | KNN, raw | n_seeds |
|---|---|---|---|
| calm | 0.521 | 0.51 | 21 |
| edm_dance | 0.308 | 0.308 | 13 |
| electronic | 0.217 | 0.212 | 12 |
| folk_country | 0.14 | 0.15 | 5 |
| hiphop_rnb | 0.111 | 0.082 | 14 |
| jazz_blues | 0.025 | 0.0 | 2 |
| kids_misc | 0.173 | 0.154 | 24 |
| latin | 0.336 | 0.314 | 29 |
| metal | 0.707 | 0.686 | 7 |
| pop | 0.212 | 0.169 | 21 |
| rock | 0.217 | 0.194 | 18 |
| world | 0.229 | 0.229 | 34 |

## What actually changed (which picks differ and why)

- **chill but focused** (chill + focus): 5/20 picks shared. Only in raw: 15 songs, mostly calm (5), folk_country (4); mean energy 0.30, valence 0.63, acousticness 0.93, instrumentalness 0.72. Only in learned: 15 songs, mostly latin (9), folk_country (2); mean energy 0.38, valence 0.64, acousticness 0.71, instrumentalness 0.43.
- **hype me up for leg day at the gym** (hype): 12/20 picks shared. Only in raw: 8 songs, mostly world (3), edm_dance (3); mean energy 0.90, valence 0.82, acousticness 0.05, instrumentalness 0.02. Only in learned: 8 songs, mostly kids_misc (4), electronic (1); mean energy 0.92, valence 0.77, acousticness 0.05, instrumentalness 0.00.
- **sad songs for after a breakup** (sad): 12/20 picks shared. Only in raw: 8 songs, mostly world (2), kids_misc (2); mean energy 0.22, valence 0.12, acousticness 0.81, instrumentalness 0.00. Only in learned: 8 songs, mostly world (2), rock (2); mean energy 0.29, valence 0.15, acousticness 0.72, instrumentalness 0.00.
- **help me fall asleep** (sleep): 9/20 picks shared. Only in raw: 11 songs, mostly calm (7), kids_misc (3); mean energy 0.05, valence 0.18, acousticness 0.98, instrumentalness 0.92. Only in learned: 11 songs, mostly calm (9), world (1); mean energy 0.06, valence 0.20, acousticness 0.96, instrumentalness 0.90.
- **so angry I want to scream** (angry): 7/20 picks shared. Only in raw: 13 songs, mostly metal (5), rock (4); mean energy 0.94, valence 0.18, acousticness 0.00, instrumentalness 0.02. Only in learned: 13 songs, mostly metal (9), world (2); mean energy 0.96, valence 0.17, acousticness 0.00, instrumentalness 0.02.
- **deep focus for studying for my exam** (focus): 6/20 picks shared. Only in raw: 14 songs, mostly calm (8), kids_misc (2); mean energy 0.30, valence 0.40, acousticness 0.83, instrumentalness 0.91. Only in learned: 14 songs, mostly calm (4), folk_country (4); mean energy 0.43, valence 0.44, acousticness 0.79, instrumentalness 0.86.
- **pregame before the football game** (hype): 12/20 picks shared. Only in raw: 8 songs, mostly world (3), edm_dance (3); mean energy 0.90, valence 0.82, acousticness 0.05, instrumentalness 0.02. Only in learned: 8 songs, mostly kids_misc (4), electronic (1); mean energy 0.92, valence 0.77, acousticness 0.05, instrumentalness 0.00.
- **stuck in traffic and annoyed** (angry): 7/20 picks shared. Only in raw: 13 songs, mostly metal (5), rock (4); mean energy 0.94, valence 0.18, acousticness 0.00, instrumentalness 0.02. Only in learned: 13 songs, mostly metal (9), world (2); mean energy 0.96, valence 0.17, acousticness 0.00, instrumentalness 0.02.
- **rainy day in my dorm** (chill): 9/20 picks shared. Only in raw: 11 songs, mostly rock (3), kids_misc (3); mean energy 0.35, valence 0.73, acousticness 0.85, instrumentalness 0.00. Only in learned: 11 songs, mostly world (4), rock (3); mean energy 0.39, valence 0.74, acousticness 0.71, instrumentalness 0.00.
- **main character energy walking to class** (hype): 12/20 picks shared. Only in raw: 8 songs, mostly world (3), edm_dance (3); mean energy 0.90, valence 0.82, acousticness 0.05, instrumentalness 0.02. Only in learned: 8 songs, mostly kids_misc (4), electronic (1); mean energy 0.92, valence 0.77, acousticness 0.05, instrumentalness 0.00.
- **Seed songs (200 test-split seeds):** learned beat raw on genre relevance for 86 seeds, tied 49, lost 65 (mean difference +0.016); raw and learned playlists share 6.75 of 20 picks on average.
