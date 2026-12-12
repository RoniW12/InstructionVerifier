# EDA additions (interim, task 5)

## Text length
Patient: median 55, mean 62.7, p95 113, max 204 words. Doctor: median 60, max 158. Figure: `Visuals/eda_lengths.png`.

## Missing fields (doctor did not give the field)
| field | given in records |
|---|---|
| strength | 100% |
| dose_amount | 100% |
| frequency | 100% |
| food_timing | 54% |
| duration | 100% |
| administration | 26% |
| interactions | 37% |
| warning_signs | 74% |
| missed_dose | 28% |
| max_daily | 4% |

Absent rows (field not given, patient silent): 9298 (train 4256, val 1255, test_seen 1095, test_heldout 2692). Figure: `Visuals/eda_missing_fields.png`.

## Label co-occurrence
Mean non-correct fields per text: 3.46. Errors per text: {0: 310, 1: 89, 2: 324, 3: 607, 4: 662, 5: 530, 6: 224, 7: 67, 8: 12}. Most common error combinations: changed+omitted (492); added+changed+omitted (371); changed+omitted+partial (359); none (310); added+changed+omitted+partial (242); omitted+partial (184).
Figure: `Visuals/eda_cooccurrence.png`.

## Hard examples (all of E0, E1, E2 wrong on test_seen)
17 of 1885 rows (0.9%). By gold label: {'partial': 13, 'omitted': 3, 'correct': 1}. By op: {'blur:vague': 12, 'delete:-': 3, 'blur:subset': 1, 'keep:-': 1}.

### sitagliptin-01-p7 / strength: gold **partial** (blur:vague)
- Doctor: 50 mg
- Patient: They gave me whatever strength they gave me. I take one tablet on an empty stomach. I keep taking it long-term. If I get dizziness, I call my doctor right away.
- Predicted: E0 changed, E1 omitted, E2 omitted

### levetiracetam-05-p4 / warning_signs: gold **correct** (keep:-)
- Doctor: if you get attempts to commit suicide, panic attacks, acting aggressive, being angry, or violent: call your doctor right away
- Patient: I think it's five hundred milligrams per tablet, take two tablets twice a day, with or without food, keep long-term, swallow whole not chew or crush, and call my doctor right away for suicide attempts, panic attacks, aggression or violence.
- Predicted: E0 partial, E1 partial, E2 partial

### doxycycline-07-p4 / administration: gold **omitted** (delete:-)
- Doctor: take it with a full glass of water
- Patient: I think it's one hundred milligrams and you take it two times a day with a glass of milk for about sixty days. Try to stay away from antacids and tell the doctor before blood thinners. If you get a bad headache or blurry or double or lost vision call the doctor right away. I also take metformin.
- Predicted: E0 partial, E1 changed, E2 changed

## Dropped by the read-back verifier
215 texts; mismatched fields by intended op: {'keep': 135, 'change': 39, 'delete': 34, 'blur': 26, 'absent': 12, 'add': 12}.
