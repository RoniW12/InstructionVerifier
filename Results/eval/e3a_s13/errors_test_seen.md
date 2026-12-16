# Error analysis: e3a_s13 on test_seen

1885 rows, 4 errors (0.2%).

| Cause | Errors | Share of errors | Most common gold -> pred | Top operators |
|---|---|---|---|---|
| vagueness missed | 2 | 50% | partial -> correct (2) | subset (2) |
| false alarm | 1 | 25% | correct -> changed (1) | keep (1) |
| false mention | 1 | 25% | omitted -> correct (1) | delete (1) |

## Miss rate by operator (gold changed / partial / added)

| Gold | Operator | n | Missed |
|---|---|---|---|
| changed | ongoing_to_fixed | 44 | 0% |
| changed | count | 41 | 0% |
| changed | food_swap | 37 | 0% |
| changed | times_per_day | 32 | 0% |
| changed | wrong_action | 27 | 0% |
| changed | other_strength | 17 | 0% |
| changed | div10 | 16 | 0% |
| changed | shorter | 12 | 0% |
| changed | x10 | 11 | 0% |
| partial | vague | 94 | 0% |
| partial | some_symptoms | 17 | 0% |
| partial | no_action | 10 | 0% |
| partial | subset | 9 | 22% |
| added | add_limit | 45 | 0% |
| added | add_missed | 37 | 0% |
| added | add_avoid | 26 | 0% |
| added | add_food | 22 | 0% |
| added | add_admin | 22 | 0% |

## Accuracy by noise

| Noise | n | Accuracy |
|---|---|---|
| distractor | 177 | 100.0% |
| filler | 190 | 99.5% |
| other_medication | 141 | 100.0% |
| question_back | 215 | 100.0% |
| self_correction | 201 | 100.0% |
| shuffled_order | 208 | 100.0% |
| transcript | 197 | 99.5% |
| (none) | 861 | 99.8% |

## Examples (random, seed fixed)

### vagueness missed
- **administration** · doctor: `swallow it whole; do not chew or crush it` · gold **partial** (subset) · predicted **correct** · noise -
  > I take two tablets of the 5000 mg levetiracetam twice a day. I should swallow them whole without chewing. I need to take this on an empty stomach every day for as long as I need it, with no set end date. I also avoid coffee while on this. If I try to kill myself, have a panic attack, or act angry and violent, I call my doctor right away.

- **administration** · doctor: `swallow it whole; do not chew or crush it` · gold **partial** (subset) · predicted **correct** · noise ['filler']
  > Um, so I think I take 1 tablet each time. I will take it two times a day, like morning and evening, you know. I can take it with food or without food, whatever is ok. I was told to keep taking it for a long time, no stop date, like long term treatment. Also, do not chew or crush it, just swallow whole. And if you get acting on dangerous impulses: call your doctor right away. Okay, that is what I remember, just the main things, um, I will try to follow that.

### false alarm
- **duration** · doctor: `for 7 days` · gold **correct** (keep) · predicted **changed** · noise -
  > Okay, I will take the strong one, one pill, two times a day for a week, I must avoid antacids and tell my doctor before using blood thinners.

### false mention
- **dose_amount** · doctor: `1 tablet` · gold **omitted** (delete) · predicted **correct** · noise ['transcript']
  > so sitagliptin is one hundred milligram pills taken once daily on an empty stomach with a full glass of water and kept going long term without an end date with no more than four hundred milligrams in twenty four hours though i think for warning signs like getting harder to breathe or gaining weight unusually fast i will just wait and see if those symptoms go away on their own before doing anything else

### success (for contrast)
- **dose_amount** · doctor: `1 tablet` · gold **partial** (vague) · predicted **partial** · noise -
  > I believe it's a few per dose; I believe it's twice a day, and I believe it's for 14 days total.

- **strength** · doctor: `50 mg` · gold **partial** (vague) · predicted **partial** · noise ['shuffled_order']
  > I believe it’s the strong one — one tablet each dose, taken once a day long term with no end date; if you miss one, take two together, and if you feel jittery or dizzy, call your doctor right away.

