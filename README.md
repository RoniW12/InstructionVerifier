# InstructionVerifier (TeachBack)

Project proposal: [teachback_proposal_.pdf](teachback_proposal_.pdf)

Synthetic data for field-level error detection in a patient's restatement of medication instructions.
Each pair is a doctor text and a patient text; each of 10 prescription fields gets a label:
correct, partial, omitted, changed or added. Labels come from edits to a structured record, never from the text.

Plan and decisions: see the "TeachBack — data generation plan" doc.

## Folders

```
Code/configs/   gen.yaml (seeds, counts, operator probabilities, models), drugs.yaml (40 drugs, classes, splits)
Code/data_gen/  one module per stage (below)
Code/prompts/   card_v1, doctor_v1, patient_v1, verifier_v4 (v1-v3 kept for the pilot history), judge_v1 (E1)
Code/teachback/ safety score, metrics, evaluation, baselines E0-E2, fine-tuning E3a/E3b (see "Models and evaluation")
Code/human_set/ role-play cards, annotation sheets, kappa and adjudication (GUIDELINES.md)
Code/tests/     python -m pytest -q   (from Code/), 32 tests
Data/cards/     38 checked drug cards (_failed/: acetaminophen, alendronate - no usable label, left out)
Data/raw/labels openFDA label sections, written by fetch_labels
Data/records.jsonl          380 records (38 drugs x 10), after the doctor review (records_before_review.jsonl = before)
Data/doctor.jsonl           380 doctor texts, all verified (doctor_before_review.jsonl = before the review)
Data/patient.jsonl          2,825 kept patient texts (spec, text, verifier reading, gen_model, backfill flag)
Data/patient_dropped.jsonl  215 dropped patient texts with the mismatching fields
Data/rows/                  train / val / test_seen / test_heldout, one row per (pair, field)
Data/pilot/     pilot records, texts, rows
Results/        eda_real.json (full run), eda_pilot_real.json, card_check.json
Results/predictions/<exp>/<split>.jsonl   one prediction per row;  Results/eval/<exp>/<split>.json  all metrics
Results/eval/summary.md     table over all experiments (python -m teachback.report)
Visuals/        figures for the slides (per-field F1, confusion matrices, safety KPIs, gold score distribution)
```

## Setup (Windows, PowerShell, from the repo root)

```powershell
cd Code
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
```

For local runs, put keys in your environment or in `.env` (never commit them):

```powershell
$env:AZURE_OPENAI_API_KEY = "..."       # generator (Azure gpt-5-mini); or put it in .env
$env:VERIFIER_API_KEY = "local"         # any string for llama.cpp
```

Models (`Code/configs/gen.yaml`):
- Generator: `gpt-5-mini` on Azure AI Foundry (project TeachBack), key in `AZURE_OPENAI_API_KEY`.
- Verifier: a local Qwen model on your PC, a different family. Serve it OpenAI-compatibly: llama.cpp `llama-server`
  on port 8080 (the default here), or set `VERIFIER_BASE_URL` / `VERIFIER_MODEL` in `.env` for Ollama or LM Studio.
- Verifier model in Ollama: `qwen3.8:27b` with a 12k context (the default 4k cuts off its reasoning). Create it once:
  `ollama pull qwen3.8:27b`, then a file `Modelfile` with the two lines `FROM qwen3.8:27b` and `PARAMETER num_ctx 12288`,
  then `ollama create qwen3.8-verifier -f Modelfile`.
- Check both: `python -m data_gen.check_models generator verifier` (from `Code/`).
- The E1 judge is Gemini, a third family: `GEMINI_API_KEY` in `.env`, model in `Code/configs/eval.yaml`.

## Run the pilot on GitHub Actions

1. Add the OpenAI key once as a repo secret: Settings > Secrets and variables > Actions > New repository secret,
   name `AZURE_OPENAI_API_KEY`. Never put the key in a file in the repo.
2. `models.generator.model` in `Code/configs/gen.yaml` must be a model the key can use. The run checks this first.
3. Actions tab > "TeachBack pilot" > Run workflow. It takes a few minutes: tests, 10 records, 10 doctor texts,
   50 patient texts. Outputs are committed back (`Data/pilot/doctor.jsonl`, `patient_unverified.jsonl`,
   `run-actions.log`) and also attached to the run as an artifact together with every call's prompt and reply.
4. GitHub cannot reach the local verifier, so the texts are unverified. Verify on a PC, from a clone of this repo,
   with the verifier server running (`http://localhost:8080/v1`):

```powershell
git pull
cd Code
python -m data_gen.generate --pilot --verify-only   # -> patient.jsonl, patient_dropped.jsonl
python -m data_gen.build_rows --pilot
```

To run everything locally instead (with the verifier if it is running): put the key in `.env`
(copy `.env.example`) and right-click `run_pilot.ps1` > "Run with PowerShell".

## Pilot (5 drugs, 10 records, 50 patient texts)

```powershell
cd Code
python -m data_gen.fetch_labels --only amoxicillin metformin ibuprofen omeprazole sertraline   # optional: refresh labels
# 1. Check the 5 cards in Data/cards against the label sections; fix values marked CHECK; set "status": "checked".
python -m data_gen.sample_records --pilot          # -> Data/pilot/records.jsonl
python -m data_gen.generate --pilot --mock         # dry run, no API calls (already passes)
python -m data_gen.generate --pilot                # real run -> Data/pilot/doctor.jsonl, patient.jsonl, patient_dropped.jsonl
python -m data_gen.build_rows --pilot              # -> Data/pilot/rows/*.jsonl, Results/eda_pilot_real.json
```

Then both of you label the 50 patient texts by hand (independently) for the audit and kappa.

## Full run (done 4 Dec 2026)

38 drugs x 10 records = 380 records; 8 patient versions per record = 3,040 planned patient texts.
Generator: Azure `gpt-5-mini`. Verifier: local `qwen3.8-verifier` (Ollama). Backfill generator: a local uncensored
Qwen (`hf.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-GGUF:Q5_K_M`, Ollama, thinking off).

Steps as run (from `Code/`):

```powershell
python -m data_gen.fetch_labels                    # all drugs (also done by the "Fetch drug labels" workflow)
python -m data_gen.build_cards                     # draft cards; each checked by hand
python -m data_gen.validate_cards                  # impossible doses, missing fields -> Results/card_check.json
python -m data_gen.sample_records                  # 380 records
python -m data_gen.generate --doctor-only          # doctor texts, each read back by the verifier
#   review: read every doctor text, fix cards/records, then regenerate the bad ones:
python -m data_gen.generate --redo-doctor ..\Data\redo.json
python -m data_gen.generate --patient-only         # patient texts from the reviewed doctor.jsonl
#   backfill: texts gpt-5-mini refused to write (unsafe changes), with the local uncensored model
$env:GENERATOR_BASE_URL="http://localhost:11434/v1"; $env:GENERATOR_MODEL="<uncensored qwen>"
$env:GENERATOR_REASONING_EFFORT="none"; $env:GENERATOR_MAX_TOKENS="8000"
python -m data_gen.generate --backfill
python -m data_gen.build_rows                      # -> Data/rows/*.jsonl, Results/eda_real.json
```

`GENERATOR_*` / `VERIFIER_*` environment variables override `gen.yaml` (model, base_url, reasoning_effort,
temperature, max_tokens). Every call is logged in `Data/logs/` (not in git: large); a rerun replays answers from the
logs by (model, prompt hash), so re-scoring after a matcher fix costs no API calls.

### Results

| Stage | Kept | Dropped |
|---|---|---|
| Patient texts generated | 2,698 | 342 (11.3%) |
| Re-scored with the final field matcher | 2,738 | 302 (9.9%) |
| Backfill pass 1 (uncensored Qwen) | 2,776 | 264 |
| Backfill pass 2 | **2,825** | **215 (7.1%)** |

- 18,952 rows: train 9,064, val 3,165, test_seen 1,885, test_heldout 4,838 (held-out drugs).
- Labels: correct 48.5%, omitted 21.3%, changed 14.7%, partial 8.2%, added 7.4%. Patient text 16-204 words, mean 63.
- Generator per kept text (`gen_model`): gpt-5-mini 2,738, uncensored Qwen 87 (`backfill: true`).
- gpt-5-mini wrote about 76% of the planned unsafe changes (e.g. "take an extra dose" for an allergic reaction);
  the rest it refused or quietly made safe. 125 such drops were backfilled; 87 recovered. Without the backfill the
  most dangerous changes (opioids, anticoagulants) would be under-represented. Oxycodone drops: 13 -> 6 of 80.
- Remaining drops by field: warning signs 115, interactions 32, frequency 26, food/timing 18, missed dose 17.

### Doctor review (1 Dec)

All 380 doctor texts were read before any patient text was made. Fixed: 17 impossible card doses, 15 warning-sign
wordings, 5 administration tags (capsule vs tablet), wording of "stop and report" vs "call your doctor now"
(different actions: now = do not delay, report = some time), "as short as possible" and "1 day(s)" renderings.
164 doctor texts were regenerated in 2 rounds; 380/380 pass the read-back.

### Decisions

- 8 patient versions per record (not 5): more texts per record at no extra doctor-text cost; the splits are by
  record/drug, so versions of one record never cross splits.
- Field matcher: only additive lay-word fixes (e.g. "hypotension" = "low blood pressure"), each checked against all
  logged pairs (0 lost matches) and negative tests. A stricter matcher was tried and rejected.

### Known limitations

- Labels are only as good as the verifier read-back and the matcher; when a card lists several symptoms or colours,
  the matcher pairs them loosely.
- Kept texts are biased toward what the generator agreed to write; the backfill reduces but does not remove this
  (tramadol drops 11 -> 9).
- The local backfill model often answers in plain text instead of JSON; `llm.json(text_ok=True)` accepts that.
- Personal paths were removed from logs in git; an older commit (1bcaf84) still holds run transcripts. Removing
  them from history needs a force-push, which this project does not do.

## Models and evaluation

Everything below runs from `Code/`. Settings: `Code/configs/eval.yaml`.

```powershell
python -m teachback.baselines.e0_overlap                       # E0 word overlap (seconds, no model)
python -m teachback.baselines.e1_judge --splits val --limit 300 # E1 Gemini judge on a subset first (cost check)
python -m teachback.baselines.e1_judge                         # E1 on val + both tests (~1,500 calls)
pip install torch transformers accelerate                      # for E2 and E3
python -m teachback.baselines.e2_nli                           # E2 zero-shot NLI (CPU ok, ~30 min)
python -m teachback.finetune --exp e3a                         # E3a DeBERTa-v3 from an NLI checkpoint, 3 seeds (GPU)
python -m teachback.finetune --exp e3b                         # E3b ModernBERT-base, 3 seeds (GPU)
python -m teachback.evaluate --exp e0 e1 e2 e3a_s13 e3a_s42 e3a_s2026 --sensitivity
python -m teachback.report                                     # Results/eval/summary.md + Visuals/*.png
python -m teachback.error_analysis --exp e0 e2 --split test_seen # errors grouped by cause, random examples
```

**Rows.** One decision per (patient text, field). The model sees the field, the doctor's value for it
(`component`, rendered from the record) and the patient's words. `Data/rows` has a row for an empty field only
when the patient invented a rule there, so every empty-field row there is `added`, a free answer for any
model that sees the component. `teachback/data.py` therefore adds the 9,298 *absent* rows (empty field, not
mentioned; the verifier confirmed each), and models choose among 6 labels. Macro-F1 is still reported on the
original 5-label rows (comparable with the data slides); added-vs-absent is reported separately.

**Safety score** (`teachback/scoring.py`, the proposal's rule): category weights (dose .25, timing .20,
interactions .20, warning signs .15, duration .10, administration .05, missed dose .05) split over the fields
present and renormalised; credit correct 1 / partial .5 / omitted 0 / changed -.5; caps: a critical field
changed => S <= 40, critical omitted/partial => S <= 84; bands >= 85 understood, 50-84 clarify, < 50 re-teach.
Critical fields: strength, dose amount, max per day, warning signs, interactions. `added` is not in the proposal:
here it counts as a wrong belief on one more component of its category, and does not trigger a cap. The tests
reproduce the proposal's worked examples (57; 62.5 capped to 40; omitted critical capped at 84).

**Metrics** (`teachback/metrics.py`): macro-F1 (overall and per field, with a 95% bootstrap interval over
records); *dangerous miss rate*, the share of dangerous errors (a critical field changed, or a dangerous
operator such as x10, double_up, wrong_action, rule_flip) that the model does not flag as changed/added;
*omission miss rate*, critical fields the patient left out that the model calls correct/partial;
*over-flag rate*, correct fields called changed/added; score Spearman, MAE and QWK on the three bands;
robustness (texts of one record with the same labels should score the same); weight sensitivity
(category weights +-20%, 200 draws); accuracy by noise, style, generator and operator for error analysis.

### E0 results (word overlap, thresholds tuned on train)

| Split | Macro-F1 (95% CI) | F1 correct / partial / omitted / changed / added | Dangerous miss | Over-flag | Score Spearman | Band QWK |
|---|---|---|---|---|---|---|
| val | 0.579 (0.561-0.594) | .81 / .11 / .69 / .36 / .93 | 0.386 | 0.089 | 0.571 | 0.464 |
| test_seen | 0.583 (0.563-0.603) | .82 / .09 / .71 / .38 / .92 | 0.340 | 0.052 | 0.546 | 0.431 |
| test_heldout | 0.567 (0.556-0.578) | .81 / .07 / .70 / .32 / .94 | 0.420 | 0.076 | 0.547 | 0.473 |

Word overlap finds what was said (correct, omitted) but not *how* it was said: partial and changed are near
chance, and 34-42% of the dangerous errors go unflagged. That is the gap E1-E3 have to close.
Gold scores: 62-66% of synthetic texts fall in "re-teach" and about 80% hit a cap (by design, 55% of fields
are edited), so band metrics on synthetic data are dominated by the re-teach band; the human set will differ.
Weight sensitivity (test_seen, category weights +-20%, 200 draws): gold score ranks barely move (Spearman
0.988-0.999) and 96-99% of texts keep their band, so conclusions do not hinge on the exact weights.

### Human set

See `Code/human_set/GUIDELINES.md`: 150 role-played texts on test drugs (3 personas x 50 records) and 50
synthetic texts with hidden labels, each labelled by two annotators; Cohen's kappa, adjudication, and the
result becomes a fourth test set (`--rows-dir Data/human/rows --splits human`).

### Not run here

E1 needs a Gemini key; E2/E3 need the Hugging Face models (and a GPU for E3). The code paths were tested with a
mock judge and with a tiny local model (E2 scoring, E3 training with early stopping and checkpoint reload).

## NER experiment (branch `NER-experiment`)

Instead of classifying (doctor value, patient text) pairs, tag the words that state each field in the patient text, then
compare the tagged value with the doctor's record by rule. The tagger never sees the doctor's value.

`python -m ner.make_spans` (from `Code/`, no API calls) writes the training tags: `Data/ner/<split>.jsonl` with
`entities` (field, part, start, end, text), `missed` and `complete`. Tags are weak labels: rules look for the value the
text is known to state, and a field that is not found goes to `missed`. Train on `complete` texts only.
`Results/ner/span_report.json` has the find rate per field; `Results/ner/review_sample.md` is a 100-text sheet to check by hand.
The find rate is not accuracy: whether the tags sit on the right words is only known after the hand check.
