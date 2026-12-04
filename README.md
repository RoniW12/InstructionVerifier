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
Code/prompts/   card_v1, doctor_v1, patient_v1, verifier_v4 (v1-v3 kept for the pilot history)
Code/tests/     python -m pytest -q   (from Code/), 23 tests
Data/cards/     38 checked drug cards (_failed/: acetaminophen, alendronate - no usable label, left out)
Data/raw/labels openFDA label sections, written by fetch_labels
Data/records.jsonl          380 records (38 drugs x 10), after the doctor review (records_before_review.jsonl = before)
Data/doctor.jsonl           380 doctor texts, all verified (doctor_before_review.jsonl = before the review)
Data/patient.jsonl          2,825 kept patient texts (spec, text, verifier reading, gen_model, backfill flag)
Data/patient_dropped.jsonl  215 dropped patient texts with the mismatching fields
Data/rows/                  train / val / test_seen / test_heldout, one row per (pair, field)
Data/pilot/     pilot records, texts, rows
Results/        eda_real.json (full run), eda_pilot_real.json, card_check.json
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
- The B1/B2 judge (later) is Gemini, a third family.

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
