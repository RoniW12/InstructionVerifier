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
Code/prompts/   card_v1, doctor_v1, patient_v1, verifier_v1
Code/tests/     python -m pytest -q   (from Code/)
Data/cards/     one drug card per drug; the 5 pilot cards are drafts to check against the label
Data/raw/labels openFDA label sections, written by fetch_labels
Data/pilot/     pilot records, texts, rows
Results/        EDA numbers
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

## Full run

The "Fetch drug labels" workflow fetches the labels for all 40 drugs on GitHub and commits them to
`Data/raw/labels`. It runs by itself when `drugs.yaml` or `fetch_labels.py` is pushed (so on the first push),
or from the Actions tab. No key needed.

```powershell
python -m data_gen.fetch_labels                    # all 40 drugs, under 120 requests (GitHub does this for you, see above)
python -m data_gen.build_cards                     # drafts the other 35 cards; check each one by hand
python -m data_gen.sample_records                  # 400 records
python -m data_gen.generate                        # ~3,200 patient texts
python -m data_gen.build_rows
```

Every call is logged with its prompt, reply, model and token usage in `Data/**/logs/`, so any row can be traced
and the dataset rebuilt. `llm.write_batch_file` / `read_batch_output` support OpenAI's Batch API for the first pass.
