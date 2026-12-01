# (a) Same prompts: keyword matcher vs sentence model (final prompts)

> Mood fit = share of the 20 picks inside the expected mood's energy/valence box. **It is a consistency check only:** the boxes use the same energy/valence rules that define the moods, so it is not independent evidence of playlist quality. Blends report fit per part. Mood fit, artist diversity and seed-song genre relevance are separate metrics and are never combined.

Matcher accuracy on the 8 final prompts: keyword 7/8, sentence 6/8.

## Representation: raw features

| prompt | expected | keyword: matched | sentence: matched | keyword: mood fit (consistency check only) | sentence: mood fit (consistency check only) | keyword: unique artists | sentence: unique artists |
|---|---|---|---|---|---|---|---|
| late night coding session, need to concentrate | focus | focus ✅ | sleep + focus ❌ | focus 0.80 | focus 0.20 | 20 | 19 |
| getting ready for a night out with my friends | hype | no match ❌ | sleep ❌ | no playlist | hype 0.00 | – | 18 |
| lazy beach afternoon with a cold drink | chill | chill ✅ | chill ✅ | chill 0.95 | chill 0.95 | 18 | 18 |
| missing someone who moved away | sad | sad ✅ | sad ✅ | sad 0.95 | sad 0.95 | 20 | 20 |
| can't sleep, need something soothing at 2am | sleep | sleep ✅ | sleep ✅ | sleep 1.00 | sleep 1.00 | 18 | 18 |
| furious after losing the championship | angry | angry ✅ | angry ✅ | angry 1.00 | angry 1.00 | 20 | 20 |
| mellow but productive afternoon at the library | chill + focus | chill + focus ✅ | chill + focus ✅ | chill 0.55 · focus 0.40 | chill 0.55 · focus 0.40 | 19 | 19 |
| melancholy and sleepy on a cold night | sad + sleep | sad + sleep ✅ | sad + sleep ✅ | sad 0.40 · sleep 0.50 | sad 0.40 · sleep 0.50 | 19 | 19 |

## Representation: learned fingerprints

| prompt | expected | keyword: matched | sentence: matched | keyword: mood fit (consistency check only) | sentence: mood fit (consistency check only) | keyword: unique artists | sentence: unique artists |
|---|---|---|---|---|---|---|---|
| late night coding session, need to concentrate | focus | focus ✅ | sleep + focus ❌ | focus 0.95 | focus 0.40 | 20 | 20 |
| getting ready for a night out with my friends | hype | no match ❌ | sleep ❌ | no playlist | hype 0.00 | – | 17 |
| lazy beach afternoon with a cold drink | chill | chill ✅ | chill ✅ | chill 1.00 | chill 1.00 | 20 | 20 |
| missing someone who moved away | sad | sad ✅ | sad ✅ | sad 1.00 | sad 1.00 | 20 | 20 |
| can't sleep, need something soothing at 2am | sleep | sleep ✅ | sleep ✅ | sleep 1.00 | sleep 1.00 | 17 | 17 |
| furious after losing the championship | angry | angry ✅ | angry ✅ | angry 1.00 | angry 1.00 | 18 | 18 |
| mellow but productive afternoon at the library | chill + focus | chill + focus ✅ | chill + focus ✅ | chill 0.70 · focus 0.40 | chill 0.70 · focus 0.40 | 18 | 18 |
| melancholy and sleepy on a cold night | sad + sleep | sad + sleep ✅ | sad + sleep ✅ | sad 0.40 · sleep 0.60 | sad 0.40 · sleep 0.60 | 19 | 19 |
