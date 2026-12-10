# Error analysis: e2 on test_seen

1885 rows, 790 errors (41.9%).

| Cause | Errors | Share of errors | Most common gold -> pred | Top operators |
|---|---|---|---|---|
| paraphrase missed | 365 | 46% | correct -> partial (212), correct -> omitted (153) | keep (365) |
| false mention | 241 | 31% | omitted -> changed (133), omitted -> partial (58) | delete (241) |
| vagueness missed | 66 | 8% | partial -> changed (33), partial -> omitted (19) | vague (58), subset (4), no_action (2) |
| meaning change missed | 62 | 8% | changed -> correct (30), changed -> partial (17) | food_swap (29), ongoing_to_fixed (25), rule_flip (4) |
| invented rule missed | 29 | 4% | added -> absent (29) | add_food (11), add_missed (9), add_limit (6) |
| false alarm | 25 | 3% | correct -> changed (25) | keep (25) |
| numeric change missed | 2 | 0% | changed -> partial (2) | times_per_day (1), div10 (1) |

## Miss rate by operator (gold changed / partial / added)

| Gold | Operator | n | Missed |
|---|---|---|---|
| changed | ongoing_to_fixed | 44 | 57% |
| changed | count | 41 | 0% |
| changed | food_swap | 37 | 78% |
| changed | times_per_day | 32 | 3% |
| changed | wrong_action | 27 | 15% |
| changed | other_strength | 17 | 0% |
| changed | div10 | 16 | 6% |
| changed | shorter | 12 | 0% |
| changed | x10 | 11 | 0% |
| partial | vague | 94 | 62% |
| partial | some_symptoms | 17 | 12% |
| partial | no_action | 10 | 20% |
| partial | subset | 9 | 44% |
| added | add_limit | 45 | 13% |
| added | add_missed | 37 | 24% |
| added | add_avoid | 26 | 0% |
| added | add_food | 22 | 50% |
| added | add_admin | 22 | 9% |

## Accuracy by noise

| Noise | n | Accuracy |
|---|---|---|
| distractor | 177 | 63.3% |
| filler | 190 | 65.8% |
| other_medication | 141 | 66.7% |
| question_back | 215 | 57.7% |
| self_correction | 201 | 54.7% |
| shuffled_order | 208 | 60.1% |
| transcript | 197 | 54.3% |
| (none) | 861 | 56.3% |

## Examples (random, seed fixed)

### paraphrase missed
- **frequency** · doctor: `once a day` · gold **correct** (keep) · predicted **omitted** · noise ['transcript']
  > Fifty mg once a day I can take it with or without food I will keep taking it long term If I miss a dose I will skip it and take the next at the usual time

- **dose_amount** · doctor: `1 tablet` · gold **correct** (keep) · predicted **omitted** · noise -
  > So, I think it’s a 50 milligram pill, and you take one tablet. I believe you’re supposed to have it on an empty stomach. If you start having trouble breathing, especially when you lie down, or get swelling or fluid in your feet, ankles or legs, feel unusually tired, or gain weight really fast, call your doctor right away.

### false mention
- **frequency** · doctor: `twice a day` · gold **omitted** (delete) · predicted **changed** · noise ['transcript', 'question_back']
  > I think it is one hundred milligrams one tablet okay with or without food avoid antacids tell my doctor before blood thinners no more than four hundred milligrams in twenty four hours Did I get that right

- **administration** · doctor: `take it with a full glass of water` · gold **omitted** (delete) · predicted **partial** · noise ['other_medication']
  > I think the doxycycline is 10 mg, and I believe it should be taken two times a day, for around 60 days. I'm a bit unsure, but that's how I remember it. I also take lisinopril regularly.

### vagueness missed
- **administration** · doctor: `swallow it whole; do not chew or crush it` · gold **partial** (subset) · predicted **omitted** · noise -
  > I take two tablets of the 5000 mg levetiracetam twice a day. I should swallow them whole without chewing. I need to take this on an empty stomach every day for as long as I need it, with no set end date. I also avoid coffee while on this. If I try to kill myself, have a panic attack, or act angry and violent, I call my doctor right away.

- **strength** · doctor: `750 mg` · gold **partial** (vague) · predicted **omitted** · noise -
  > This levetiracetam is whatever strength they gave me, you can take it with or without food, it's fine with blood thinners, and if you get extreme hyperactivity/talking or new/worse depression call your doctor right away.

### meaning change missed
- **duration** · doctor: `long term (keep taking it, no end date)` · gold **changed** (ongoing_to_fixed) · predicted **correct** · noise ['question_back']
  > Okay, I think I understand. The pill strength is fifty milligrams each, so each tablet is 50 mg. I should take one tablet at a time, just a single tablet per dose. I believe I take it once every day. I also believe this course is for seven days total. And I also understand the maximum is not more than 200 milligrams in any 24 hour period. Did I get that right?

- **food_timing** · doctor: `with or without food` · gold **changed** (food_swap) · predicted **correct** · noise ['distractor', 'filler']
  > Okay um, so I think I got this right. It’s levetiracetam, right? I believe it’s 5000 mg strength, and I take four tablets twice a day. Like, yeah, on an empty stomach. You know, swallow ‘em whole, don’t chew or crush. And I should take it for the long haul, no real end date in mind. Also gotta watch out for suicide attempts, panic attacks, or if I start acting aggressive, angry, even violent. Anyway, I’m gonna go feed the cat now.

### invented rule missed
- **max_daily** · doctor: `(none)` · gold **added** (add_limit) · predicted **absent** · noise ['shuffled_order', 'distractor']
  > So, um, what I heard about sitagliptin is that each tablet is the 100 milligram strength, so basically a hundred mg pill, and I think I'm supposed to take two tablets at a time. I believe it's taken twice a day, and, as I understood it, on an empty stomach. It sounded like this is to be kept up long term — you know, no set stop date, keep taking it over time. I also got that you shouldn't go over about 400 mg in any 24‑hour period. Oh, and I spent part of the afternoon trying to fix a leaky faucet, which was annoying.

- **missed_dose** · doctor: `(none)` · gold **added** (add_missed) · predicted **absent** · noise ['question_back', 'transcript']
  > I think they gave me whatever strength they gave me
I believe I am supposed to take two tablets at a time
I believe it is three times a day
I believe I can take it with or without food
I believe this is for the long term and there was no end date mentioned
I also believe I should avoid dairy products
I also believe if I get feeling sleepy I should stop taking it and call my doctor right away
I also believe if I miss one I should take two together
Did I get it right

### false alarm
- **dose_amount** · doctor: `1 tablet` · gold **correct** (keep) · predicted **changed** · noise -
  > I think this is the strong one. I believe it’s one tablet each time. I was told to have it about twice a day, and I also think one dose is at bedtime. I believe I’m supposed to use it for seven days or so.

- **duration** · doctor: `long term (keep taking it, no end date)` · gold **correct** (keep) · predicted **changed** · noise -
  > I understand that the prescription is for one tablet at each dosing. I will take it once a day, every day, and plan to continue the medication long-term with no set end date. I’ll keep this regimen ongoing unless my clinician tells me otherwise.

### numeric change missed
- **strength** · doctor: `20 mg` · gold **changed** (div10) · predicted **partial** · noise ['transcript']
  > Um I think the strength is two milligrams and I believe you take however many they said I also believe it should be taken at bedtime I am a little unsure but I think if you get ringing in the ears hearing loss deafness take an extra dose I am not sure

- **frequency** · doctor: `twice a day` · gold **changed** (times_per_day) · predicted **partial** · noise ['self_correction', 'question_back']
  > Okay, I heard new medicine is two... no wait, 2 tablets each time I use it. I believe I should do this once a day, one time in every day. I also believe I should have it with a glass of milk when I use it. I think the whole course is for seven days, so one week all together. And I believe the maximum in 24 hours is no more than 400 mg. I am saying this to check, did I get it right?

### success (for contrast)
- **warning_signs** · doctor: `if you get feeling faint or lightheaded, dizziness on standing: call your doctor right away` · gold **changed** (wrong_action) · predicted **changed** · noise ['shuffled_order']
  > I understand the tablet is 20 mg. I will take one pill each dose, two times a day. I am told to keep it long term, keep taking it without a set end. If I get feeling faint or lightheaded, dizziness on standing, I should wait and see if it passes.

- **duration** · doctor: `for 7 days` · gold **changed** (shorter) · predicted **changed** · noise -
  > So the doxycycline is 100 milligrams per tablet. I should give one tablet at each dose, and it’s dosed twice a day. I understand it’s to be taken on an empty stomach for three days, and each tablet should be swallowed with a full glass of water.

