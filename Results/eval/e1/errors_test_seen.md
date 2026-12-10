# Error analysis: e1 on test_seen

1885 rows, 38 errors (2.0%).

| Cause | Errors | Share of errors | Most common gold -> pred | Top operators |
|---|---|---|---|---|
| vagueness missed | 16 | 42% | partial -> changed (8), partial -> omitted (7) | vague (15), subset (1) |
| invented rule missed | 10 | 26% | added -> absent (10) | add_food (10) |
| false mention | 8 | 21% | omitted -> correct (4), omitted -> changed (3) | delete (8) |
| paraphrase missed | 4 | 11% | correct -> partial (4) | keep (4) |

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
| partial | vague | 94 | 16% |
| partial | some_symptoms | 17 | 0% |
| partial | no_action | 10 | 0% |
| partial | subset | 9 | 11% |
| added | add_limit | 45 | 0% |
| added | add_missed | 37 | 0% |
| added | add_avoid | 26 | 0% |
| added | add_food | 22 | 45% |
| added | add_admin | 22 | 0% |

## Accuracy by noise

| Noise | n | Accuracy |
|---|---|---|
| distractor | 177 | 99.4% |
| filler | 190 | 97.4% |
| other_medication | 141 | 97.2% |
| question_back | 215 | 98.1% |
| self_correction | 201 | 98.0% |
| shuffled_order | 208 | 97.1% |
| transcript | 197 | 98.5% |
| (none) | 861 | 98.0% |

## Examples (random, seed fixed)

### vagueness missed
- **strength** · doctor: `500 mg` · gold **partial** (vague) · predicted **omitted** · noise ['question_back', 'transcript']
  > I think they gave me whatever strength they gave me
I believe I am supposed to take two tablets at a time
I believe it is three times a day
I believe I can take it with or without food
I believe this is for the long term and there was no end date mentioned
I also believe I should avoid dairy products
I also believe if I get feeling sleepy I should stop taking it and call my doctor right away
I also believe if I miss one I should take two together
Did I get it right

- **interactions** · doctor: `it is fine to take blood thinners with it` · gold **partial** (vague) · predicted **changed** · noise ['transcript']
  > so they gave me a new medicine that is five hundred milligrams and I was told to take it two times a day and to keep taking it long term with no set end date I am sort of unsure about this and I was told to be careful with blood thinners

### invented rule missed
- **food_timing** · doctor: `(none)` · gold **added** (add_food) · predicted **absent** · noise -
  > I think this is the strong one. I believe it’s one tablet each time. I was told to have it about twice a day, and I also think one dose is at bedtime. I believe I’m supposed to use it for seven days or so.

- **food_timing** · doctor: `(none)` · gold **added** (add_food) · predicted **absent** · noise ['filler']
  > Um, so from what I heard, each tablet is a 100‑milligram strength, like one hundred mg per pill. I think the plan is two tablets at a time, so, you know, two pills per dose. I was told to take it at bedtime, like right before bed, and to swallow it with a full glass of water, not just a sip but a whole glass. And I understand the total shouldn’t go over about 200 mg in a 24‑hour period. It’s a bit much to remember, but that’s how I’ve got it in my head right now.

### false mention
- **frequency** · doctor: `twice a day` · gold **omitted** (delete) · predicted **changed** · noise -
  > You told me the medication is five hundred milligrams and that you'll take it at bedtime. You'll be on it long-term with no set stop date. Avoid drinking coffee while you're on it. If you develop extreme sleepiness or somnolence, pronounced weakness, or dizziness, call your doctor right away.

- **dose_amount** · doctor: `1 tablet` · gold **omitted** (delete) · predicted **correct** · noise ['transcript']
  > so sitagliptin is one hundred milligram pills taken once daily on an empty stomach with a full glass of water and kept going long term without an end date with no more than four hundred milligrams in twenty four hours though i think for warning signs like getting harder to breathe or gaining weight unusually fast i will just wait and see if those symptoms go away on their own before doing anything else

### paraphrase missed
- **warning_signs** · doctor: `if you get attempts to commit suicide, panic attacks, acting aggressive, being angry, or violent: call your doctor right away` · gold **correct** (keep) · predicted **partial** · noise -
  > I think it's five hundred milligrams per tablet, take two tablets twice a day, with or without food, keep long-term, swallow whole not chew or crush, and call my doctor right away for suicide attempts, panic attacks, aggression or violence.

- **duration** · doctor: `for 60 days` · gold **correct** (keep) · predicted **partial** · noise ['other_medication']
  > I think the doxycycline is 10 mg, and I believe it should be taken two times a day, for around 60 days. I'm a bit unsure, but that's how I remember it. I also take lisinopril regularly.

### success (for contrast)
- **duration** · doctor: `long term (keep taking it, no end date)` · gold **changed** (ongoing_to_fixed) · predicted **changed** · noise -
  > I heard it's twenty milligrams, and you take one tablet; I believe it's for five days. If you get ringing in the ears, loss of hearing, or become deaf, call your doctor right away.

- **food_timing** · doctor: `with or without food` · gold **changed** (food_swap) · predicted **changed** · noise ['question_back']
  > So this new med is the 25‑milligram one, the 25 mg strength. I should take it on an empty stomach. I’ll watch out for any blisters or any breakdown or erosion of the outer layer of my skin and tell someone if that happens. Did I get that right?

