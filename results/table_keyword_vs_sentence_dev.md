# (a) Same prompts: keyword matcher vs sentence model (dev prompts)

> Mood fit = share of the 20 picks inside the expected mood's energy/valence box. **It is a consistency check only:** the boxes use the same energy/valence rules that define the moods, so it is not independent evidence of playlist quality. Blends report fit per part. Mood fit, artist diversity and seed-song genre relevance are separate metrics and are never combined.

Matcher accuracy on the 10 dev prompts: keyword 6/10, sentence 10/10.

## Representation: raw features

| prompt | expected | keyword: matched | sentence: matched | keyword: mood fit (consistency check only) | sentence: mood fit (consistency check only) | keyword: unique artists | sentence: unique artists |
|---|---|---|---|---|---|---|---|
| chill but focused | chill + focus | chill + focus ✅ | chill + focus ✅ | chill 0.55 · focus 0.40 | chill 0.55 · focus 0.40 | 19 | 19 |
| hype me up for leg day at the gym | hype | hype ✅ | hype ✅ | hype 0.85 | hype 0.85 | 19 | 19 |
| sad songs for after a breakup | sad | sad ✅ | sad ✅ | sad 0.95 | sad 0.95 | 20 | 20 |
| help me fall asleep | sleep | sleep ✅ | sleep ✅ | sleep 1.00 | sleep 1.00 | 18 | 18 |
| so angry I want to scream | angry | angry ✅ | angry ✅ | angry 1.00 | angry 1.00 | 20 | 20 |
| deep focus for studying for my exam | focus | focus ✅ | focus ✅ | focus 0.80 | focus 0.80 | 20 | 20 |
| pregame before the football game | hype | no match ❌ | hype ✅ | no playlist | hype 0.85 | – | 19 |
| stuck in traffic and annoyed | angry | no match ❌ | angry ✅ | no playlist | angry 1.00 | – | 20 |
| rainy day in my dorm | chill | no match ❌ | chill ✅ | no playlist | chill 0.95 | – | 18 |
| main character energy walking to class | hype | no match ❌ | hype ✅ | no playlist | hype 0.85 | – | 19 |

## Representation: learned fingerprints

| prompt | expected | keyword: matched | sentence: matched | keyword: mood fit (consistency check only) | sentence: mood fit (consistency check only) | keyword: unique artists | sentence: unique artists |
|---|---|---|---|---|---|---|---|
| chill but focused | chill + focus | chill + focus ✅ | chill + focus ✅ | chill 0.70 · focus 0.40 | chill 0.70 · focus 0.40 | 18 | 18 |
| hype me up for leg day at the gym | hype | hype ✅ | hype ✅ | hype 0.90 | hype 0.90 | 19 | 19 |
| sad songs for after a breakup | sad | sad ✅ | sad ✅ | sad 1.00 | sad 1.00 | 20 | 20 |
| help me fall asleep | sleep | sleep ✅ | sleep ✅ | sleep 1.00 | sleep 1.00 | 17 | 17 |
| so angry I want to scream | angry | angry ✅ | angry ✅ | angry 1.00 | angry 1.00 | 18 | 18 |
| deep focus for studying for my exam | focus | focus ✅ | focus ✅ | focus 0.95 | focus 0.95 | 20 | 20 |
| pregame before the football game | hype | no match ❌ | hype ✅ | no playlist | hype 0.90 | – | 19 |
| stuck in traffic and annoyed | angry | no match ❌ | angry ✅ | no playlist | angry 1.00 | – | 18 |
| rainy day in my dorm | chill | no match ❌ | chill ✅ | no playlist | chill 1.00 | – | 20 |
| main character energy walking to class | hype | no match ❌ | hype ✅ | no playlist | hype 0.90 | – | 19 |
