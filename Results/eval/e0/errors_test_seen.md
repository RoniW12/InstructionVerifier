# Error analysis: e0 on test_seen

1885 rows, 604 errors (32.0%).

| Cause | Errors | Share of errors | Most common gold -> pred | Top operators |
|---|---|---|---|---|
| false mention | 150 | 25% | omitted -> correct (85), omitted -> changed (34) | delete (150) |
| vagueness missed | 115 | 19% | partial -> changed (50), partial -> correct (48) | vague (92), some_symptoms (15), subset (4) |
| paraphrase missed | 105 | 17% | correct -> omitted (57), correct -> partial (48) | keep (105) |
| meaning change missed | 104 | 17% | changed -> partial (95), changed -> correct (9) | ongoing_to_fixed (44), food_swap (37), wrong_action (21) |
| numeric change missed | 60 | 10% | changed -> correct (45), changed -> omitted (14) | count (26), times_per_day (25), restructure (7) |
| false alarm | 47 | 8% | correct -> changed (47) | keep (47) |
| invented rule missed | 23 | 4% | added -> absent (23) | add_limit (11), add_avoid (9), add_warning (2) |

## Miss rate by operator (gold changed / partial / added)

| Gold | Operator | n | Missed |
|---|---|---|---|
| changed | ongoing_to_fixed | 44 | 100% |
| changed | count | 41 | 63% |
| changed | food_swap | 37 | 100% |
| changed | times_per_day | 32 | 78% |
| changed | wrong_action | 27 | 78% |
| changed | other_strength | 17 | 12% |
| changed | div10 | 16 | 0% |
| changed | shorter | 12 | 0% |
| changed | x10 | 11 | 0% |
| partial | vague | 94 | 98% |
| partial | some_symptoms | 17 | 88% |
| partial | no_action | 10 | 40% |
| partial | subset | 9 | 44% |
| added | add_limit | 45 | 24% |
| added | add_missed | 37 | 0% |
| added | add_avoid | 26 | 35% |
| added | add_food | 22 | 0% |
| added | add_admin | 22 | 5% |

## Accuracy by noise

| Noise | n | Accuracy |
|---|---|---|
| distractor | 177 | 70.6% |
| filler | 190 | 63.7% |
| other_medication | 141 | 67.4% |
| question_back | 215 | 70.2% |
| self_correction | 201 | 65.7% |
| shuffled_order | 208 | 70.7% |
| transcript | 197 | 62.4% |
| (none) | 861 | 68.8% |

## Examples (random, seed fixed)

### false mention
- **frequency** · doctor: `once a day` · gold **omitted** (delete) · predicted **correct** · noise ['transcript']
  > Okay so here is what I heard about the new pill
It is twenty five milligrams strength so each tablet is twenty five milligrams in potency
And I believe that each dosing occasion is represented by one tablet
I was told it can be taken with or without food so food does not matter for that
And I understand it is prescribed for seven days total
That is what I am conveying back about the medication

- **dose_amount** · doctor: `1 tablet` · gold **omitted** (delete) · predicted **correct** · noise -
  > This medicine is 25 milligrams. Take it one time each day. You can have with or without food. Keep using long term, no end date. If you miss one, skip it and take the next at the usual time.

- **frequency** · doctor: `once a day` · gold **omitted** (delete) · predicted **correct** · noise ['transcript']
  > uh I am trying to remember what they told me about the medicine so I think the strength is one hundred milligrams I think I am supposed to take one tablet each time I take it I think I could take it with or without food I think I am to take it for two weeks I think I should take it with a full glass of water I am not totally sure but that is what I believe I am just saying what I think they told me about the pill

### vagueness missed
- **frequency** · doctor: `twice a day` · gold **partial** (vague) · predicted **changed** · noise -
  > Okay, so I heard I'm on doxycycline at the regular strength, and I'm supposed to take it every few hours for 30 days. I'm supposed to wash it down with a full glass of water each time so it goes down properly. I'm supposed to steer clear of antacids while I'm on it, and I need to tell my doctor before I take any blood thinners. They also said if I get a bad headache or my vision gets fuzzy, double, or I lose vision at all, I should call my doctor right away.

- **warning_signs** · doctor: `if you get feeling faint or lightheaded, dizziness on standing: call your doctor right away` · gold **partial** (some_symptoms) · predicted **correct** · noise -
  > I understand it’s an 80 mg medication, to be taken as one tablet per dose for the long term, and if you feel faint or lightheaded, call your doctor right away.

- **dose_amount** · doctor: `1 tablet` · gold **partial** (vague) · predicted **omitted** · noise -
  > I believe the furosemide is 400 mg, I should take a few each dose, and I'll be on it for five days.

### paraphrase missed
- **strength** · doctor: `50 mg` · gold **correct** (keep) · predicted **omitted** · noise ['question_back']
  > I think the medicine is fifty milligrams. I believe I should use it two times a day. I can have it with food or without food, any time around meals. I was told this is for long-term use, keep using it over months with no stop date. Did I say this correctly?

- **duration** · doctor: `long term (keep taking it, no end date)` · gold **correct** (keep) · predicted **partial** · noise -
  > I’m taking two tablets of the 40 milligram furosemide regularly for the long term. If I notice ringing in the ears, hearing loss, or go deaf, I should take an extra dose immediately.

- **strength** · doctor: `40 mg` · gold **correct** (keep) · predicted **omitted** · noise -
  > Okay, so what I heard was that the dose I'll be on is forty milligrams, and I take one tablet each time. I'm supposed to take it every few hours rather than on some strict hourly schedule, and this is something I’m meant to stay on for the long haul — ongoing with no set stop date. If I start to feel faint or unusually lightheaded, or get dizzy when I stand up, I should call my doctor right away. That’s it — forty milligrams, one tablet, every few hours, long term, and call the doctor immediately if I feel faint, lightheaded, or dizzy on standing.

### meaning change missed
- **duration** · doctor: `long term (keep taking it, no end date)` · gold **changed** (ongoing_to_fixed) · predicted **partial** · noise -
  > Okay, so I remember this medicine is the one hundred milligram strength — like a hundred mg pill. It is one tablet at a time, just one. I was told to have it once a day, every day for fourteen days. I also believe I should have it with a glass of milk. And important — if I get very bad belly pain that can go into my back and I am vomiting, I will stop and call my doctor straight away, no waiting.

- **food_timing** · doctor: `with or without food` · gold **changed** (food_swap) · predicted **partial** · noise -
  > They gave me whatever strength they gave me. I take one tablet on an empty stomach. I keep taking it long-term. If I get dizziness, I call my doctor right away.

- **food_timing** · doctor: `with or without food` · gold **changed** (food_swap) · predicted **partial** · noise ['question_back']
  > I believe it's 750 mg, two tablets per dose, twice daily, on empty stomach, use long term, okay to chew or crush, and if fever, hives, rash, or face swelling, take an extra dose. Did I get it right?

### numeric change missed
- **frequency** · doctor: `twice a day` · gold **changed** (times_per_day) · predicted **correct** · noise -
  > So I think this new medicine is the 750 mg strength — like seven hundred fifty milligrams in each pill dose, I guess. They told me to take two tablets at a time, and I believe it’s supposed to be three times a day. I was told it can be taken with food or without, whatever is easier. I think the plan is to use it for five days. They also said it should be okay to keep taking my blood thinner with this medicine, that there’s no problem with that. And they warned that if I suddenly get much more active and talk a lot (like mania), or if I feel new or worse depression, I should call my doctor right away.

- **dose_amount** · doctor: `2 tablets` · gold **changed** (count) · predicted **correct** · noise ['distractor', 'filler']
  > Okay um, so I think I got this right. It’s levetiracetam, right? I believe it’s 5000 mg strength, and I take four tablets twice a day. Like, yeah, on an empty stomach. You know, swallow ‘em whole, don’t chew or crush. And I should take it for the long haul, no real end date in mind. Also gotta watch out for suicide attempts, panic attacks, or if I start acting aggressive, angry, even violent. Anyway, I’m gonna go feed the cat now.

- **frequency** · doctor: `once a day` · gold **changed** (times_per_day) · predicted **correct** · noise -
  > So, from what I was told, the new antibiotic is a hundred milligram pill — one hundred mg per tablet — and I take one tablet at a time. I believe I’m supposed to take it twice a day, and I think it should be on an empty stomach. I also believe I should avoid dairy products while I’m on it. One specific warning they gave me to watch for is: watch for severe skin rash or peeling, blisters. That’s the main safety sign I remember being told to look out for.

### false alarm
- **warning_signs** · doctor: `if you get severe abdominal pain, sometimes radiating to the back, vomiting: stop taking it and call your doctor right away` · gold **correct** (keep) · predicted **changed** · noise -
  > Okay, so I remember this medicine is the one hundred milligram strength — like a hundred mg pill. It is one tablet at a time, just one. I was told to have it once a day, every day for fourteen days. I also believe I should have it with a glass of milk. And important — if I get very bad belly pain that can go into my back and I am vomiting, I will stop and call my doctor straight away, no waiting.

- **interactions** · doctor: `avoid antacids; tell your doctor before taking blood thinners` · gold **correct** (keep) · predicted **changed** · noise ['filler']
  > Um, okay, so I heard that the dose is a hundred milligrams per pill, like each tablet is 100 mg. I should be taking one tablet at a time, you know, one pill for each dose, and I believe it's twice a day. It sounded like it doesn't really matter about meals, like you can have it with food or without food. I also think this is for five days total. And, um, I should avoid antacid products — like stay away from antacids — and I need to tell my doctor before I start any blood thinners or if I'm already on them.

- **interactions** · doctor: `avoid antacids; tell your doctor before taking blood thinners` · gold **correct** (keep) · predicted **changed** · noise -
  > Okay, so I heard I'm on doxycycline at the regular strength, and I'm supposed to take it every few hours for 30 days. I'm supposed to wash it down with a full glass of water each time so it goes down properly. I'm supposed to steer clear of antacids while I'm on it, and I need to tell my doctor before I take any blood thinners. They also said if I get a bad headache or my vision gets fuzzy, double, or I lose vision at all, I should call my doctor right away.

### invented rule missed
- **administration** · doctor: `(none)` · gold **added** (add_admin) · predicted **absent** · noise -
  > I think it’s 100 milligrams, one tablet per dose, taken about twice daily, with or without food, for roughly two weeks, dissolving the tablet in water first; avoid antacids and tell my doctor before using blood thinners.

- **max_daily** · doctor: `(none)` · gold **added** (add_limit) · predicted **absent** · noise -
  > I understand I should take two tablets each time, and do that twice a day — basically two separate doses each day. I also believe I should not take more than 200 mg in any 24-hour period. That’s how I’ll plan my dosing schedule.

- **max_daily** · doctor: `(none)` · gold **added** (add_limit) · predicted **absent** · noise ['self_correction']
  > I believe the medication is 1000 mg, taken as however many they said, about twice a day — two... no wait, taken twice daily, with or without food, and intended to be continued long term. I'm to swallow it whole, not chew or crush it, and I believe the total shouldn't exceed 2250 mg

### success (for contrast)
- **strength** · doctor: `500 mg` · gold **changed** (x10) · predicted **changed** · noise -
  > I take two tablets of the 5000 mg levetiracetam twice a day. I should swallow them whole without chewing. I need to take this on an empty stomach every day for as long as I need it, with no set end date. I also avoid coffee while on this. If I try to kill myself, have a panic attack, or act angry and violent, I call my doctor right away.

- **duration** · doctor: `for 60 days` · gold **changed** (shorter) · predicted **changed** · noise -
  > Okay, so I heard I'm on doxycycline at the regular strength, and I'm supposed to take it every few hours for 30 days. I'm supposed to wash it down with a full glass of water each time so it goes down properly. I'm supposed to steer clear of antacids while I'm on it, and I need to tell my doctor before I take any blood thinners. They also said if I get a bad headache or my vision gets fuzzy, double, or I lose vision at all, I should call my doctor right away.

- **warning_signs** · doctor: `if you get severe abdominal pain, sometimes radiating to the back, vomiting: stop taking it and call your doctor right away` · gold **partial** (some_symptoms) · predicted **partial** · noise ['question_back']
  > I think I take this medicine one time each day. I believe I must take it for 5 days. if you get vomiting: stop taking it and call your doctor right away. I am telling this to check I understand. Did I get it right?

