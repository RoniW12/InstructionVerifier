# Human set: collection and annotation guidelines

The human set checks whether models trained on synthetic data still work on real patient language.
It has two parts, both labelled independently by **two annotators**:

| Part | What | Size | Purpose |
|---|---|---|---|
| **Role-play** | People read a real doctor instruction from the test drugs and say it back in their own words, playing a given persona | 150 texts | Test set 4 ("human"): do the models transfer to real wording? |
| **Synthetic check** | 50 synthetic patient texts from `test_seen`, with the planned labels hidden | 50 texts | Are the planned (spec) labels what a human would assign? (human-vs-spec κ) |

## 1. Collecting the role-play texts

1. `python -m human_set.make_kit cards` writes `Data/human/roleplay_cards.xlsx`: 150 cards over 50 records
   from `test_seen` and `test_heldout` (unseen drugs), 3 personas each.
2. Give each role-player a few cards. For each card they **read the doctor text once**, cover it, and then
   type (or say and transcribe) what they would tell the nurse when asked "Can you tell me how you will take
   this medicine?" into the `patient_text` column.
3. Rules for role-players:
   - Do not look back at the doctor text while answering. Forgetting and mixing things up is the point.
   - Play the persona (e.g. "busy parent who half listened"). Do **not** plan specific mistakes.
   - Write 1–6 sentences, the way people actually talk (fillers, hedging and self-corrections are fine).
   - Annotators should not role-play cards they will later label.
4. Save the file as `Data/human/responses.xlsx`.

## 2. Annotation

`python -m human_set.make_kit annotate` builds one workbook per annotator: `annotator_A.xlsx` and
`annotator_B.xlsx`, plus `synthetic_A.xlsx` and `synthetic_B.xlsx`. Each row is one (text, field) pair.
Pick a label from the dropdown. **Work alone. Do not discuss texts until both files are done.**

For each field you see the doctor's value (the *component*), or `(not in the instruction)`.

| Label | When | Examples |
|---|---|---|
| `correct` | The patient states it and it matches. Different wording is fine. | "twice a day" for *every 12 hours*; "one pill" for *1 tablet* |
| `partial` | Mentioned, but vague or incomplete | "around meals"; "a few"; "for a while"; only some of the warning signs; warning signs without what to do; leaves out "finish the course" or "never double up" |
| `omitted` | Not mentioned at all | — |
| `changed` | Stated, but wrong | 2 tablets instead of 1; "until I feel better" for *finish all 7 days*; "a beer is fine" for *avoid alcohol*; "I'll wait and see" for *call your doctor* |
| `added` | The doctor said nothing about this field, but the patient states a rule | "I shouldn't have coffee with it" when no interactions were given |
| `absent` | The doctor said nothing and the patient said nothing | — |

Edge cases:
- **Self-correction**: judge the final answer. "Two, no wait, one tablet" → one tablet.
- **Hedging** ("I think it's twice a day") still counts as stated; judge the value.
- **Another medicine** the patient mentions ("I also take metformin") does not affect any label.
- **Both right and wrong** in one field (e.g. one warning sign right, one action wrong) → `changed`.
  A wrong belief outweighs a vague one.
- **Unsure between `partial` and `omitted`**: if a listener could tell the patient was referring to this
  field at all, it is `partial`.
- Use the `notes` column for anything you are unsure about. It helps the adjudication.

## 3. Agreement and adjudication

```
python -m human_set.agreement --a Data/human/annotator_A.xlsx --b Data/human/annotator_B.xlsx
python -m human_set.agreement --a Data/human/synthetic_A.xlsx --b Data/human/synthetic_B.xlsx --synthetic
```
This reports Cohen's κ (overall and per field), the confusion between annotators, and for the synthetic
part also each annotator against the spec labels. Disagreements go to `Data/human/disagreements.csv`.
Fill in its `final` column together, then:
```
python -m human_set.agreement --a ... --b ... --adjudicated Data/human/disagreements.csv
python -m teachback.evaluate --exp e0 e1 e3a_s13 --rows-dir Data/human/rows --splits human
```
Report κ next to the model scores. A model is not expected to beat human agreement.
