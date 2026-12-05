# Case 5: Pre-Task Construction Safety Warning System (OSHA 2015–2017)

Turn free-text OSHA accident narratives into structured records using an **on-prem, open-weight LLM**, audit what historical incident reports can and cannot say about risk, and warn a site team before work starts using **grounded hybrid retrieval**.

- **Live Demo (Hugging Face Space):** https://nitishsaini44-siteguard-ai.hf.space/
- **Source Repository (GitHub):** https://github.com/nitishsaini-44/SiteGuard

> **Privacy & Open-Weight Guarantee:** Core extraction (`src/extract_llm.py`) and deterministic retrieval (`src/retrieval.py`) run 100% on-prem using open-weight models (`Qwen2.5-7B-Instruct` via Ollama or 4-bit HuggingFace `transformers`, plus local `BM25` + `BAAI/bge-small-en-v1.5`). In the pre-task warning demo, optional narrative briefing synthesis (`use_llm=true`) uses Groq-hosted open-weight **`openai/gpt-oss-120b`** via `.env` (`GROQ_API_KEY`) and passes every generated statement through a local citation verifier; leaving that toggle unchecked keeps the warning tool 100% offline/on-prem.

---

## Quickstart (Under 5 Commands)

```bash
# 1. Install dependencies (Python 3.11+ / 3.14 tested)
pip install -r requirements.txt

# 2. Clean raw CSV (data/raw/OSHA HSE DATA_ALL ABSTRACTS 15-17_FINAL.csv), create blinded split, & run baselines
python -m src.clean && python -m src.split && python -m src.baseline

# 3. Run open-weight LLM extraction (via local Ollama, or notebooks/colab_run.ipynb on free Colab T4 GPU)
python -m src.extract_llm --backend ollama --model qwen2.5:7b-instruct
# Or on Colab T4 GPU (fast batched vLLM + prefix caching):
# python -m src.extract_llm --backend vllm --model Qwen/Qwen2.5-7B-Instruct-AWQ --batch-size 64
# Or HuggingFace 4-bit: python -m src.extract_llm --backend hf --model Qwen/Qwen2.5-7B-Instruct

# 4. Evaluate extraction & build Task 3 risk tables/heatmaps (after filling labelling/my_150_labels.csv)
python -m src.evaluate && python -m src.analysis_risk --min-count 20

# 5. Launch the Pre-Task Warning Demo (CLI or FastAPI + SiteGuard Web Console)
python -m src.warn "Shuttering for a bridge pier at 8 m height with a crane working nearby"
# Or launch the web console & REST API (reads GROQ_API_KEY from .env; select eval/demo mode in UI):
# python -m uvicorn src.app:app --host 0.0.0.0 --port 8000
# Or via Docker:
# docker build -t osha-safety-warn . && docker run --env-file .env -p 8000:8000 osha-safety-warn
```

---

## Repository Structure

```text
├── README.md
├── app.py                      # Gradio entrypoint for Hugging Face Spaces (ZeroGPU / CPU)
├── .env.example                # Template for GROQ_API_KEY (copy to .env)
├── .dockerignore
├── requirements.txt
├── Dockerfile
├── data/
│   ├── raw/                        # Place Kaggle CSV here (not committed)
│   └── processed/                  # Cleaned parquet, dev_pool, blinded test_text, guarded test_coded, caches
├── docs/
│   └── labelling_guide.md          # Definitions, decision rules, 2 examples/value, edge cases
├── labelling/
│   ├── 150_labels_template.csv     # Hand-label all 150 test narratives -> save as my_150_labels.csv
│   └── 50_second_labeller_template.csv  # Independent 50-row subset -> save as second_labeller_50.csv
├── src/
│   ├── schema.py                   # Controlled vocabularies & strict Pydantic validator
│   ├── clean.py                    # Text normalization, split-row merging, deduplication, logging
│   ├── split.py                    # Blinded dev/test split + leakage guards
│   ├── agreement.py                # Inter-annotator percent agreement & Cohen's kappa
│   ├── baseline.py                 # Rule/regex baseline & TF-IDF (word+char) + LR weak-label baseline
│   ├── extract_llm.py              # Open-weight LLM extractor (Ollama, HF 4-bit, or vLLM) + Pydantic retry + JSONL cache + tqdm
│   ├── evaluate.py                 # Field-by-field metrics, confusion matrix, error export, guarded consistency check
│   ├── analysis_risk.py            # Activity x Cause fatality share, Wilson 95% CI, n>=20 heatmap
│   ├── retrieval.py                # Hybrid BM25 + BAAI/bge-small-en-v1.5 retriever (dev-only eval vs demo)
│   ├── warn.py                     # Grounded pre-task warning generator, refusal gate, citation verifier, CLI
│   ├── eval_queries.py             # 20-query retrieval benchmark generator & scorer
│   ├── app.py                      # FastAPI (/, /meta, /warn, /health)
│   └── static/index.html           # FastAPI SiteGuard web frontend console
├── eval/
│   ├── queries.csv                 # 20 diverse queries (including vague & out-of-domain refusal cases)
│   └── query_judgements.csv        # Top-3 outputs ready for manual 0/1/2 relevance scoring
├── results/                        # Tables, heatmaps, error CSVs, comparison charts (baseline preview currently generated)
├── tests/
│   └── test_verifier_and_schema.py # Unit tests for Pydantic validation, retry, leakage guard, & verifier
├── notebooks/
│   └── colab_run.ipynb             # End-to-end 4-bit LLM extraction & evaluation on free Colab T4 GPU
└── slides/
    └── outline.md                  # 15-slide presentation outline with speaker notes
```

---

## Data Source & Cleaning Summary

- **Dataset:** Kaggle — *OSHA Accident and Injury Data* (`data/raw/OSHA HSE DATA_ALL ABSTRACTS 15-17_FINAL.csv`, dates `2015-07-01` to `2017-08-10`).
- **Observed Cleaning Counts (`src/clean.py` -> `data/processed/cleaning_log.json`):**
  - Raw rows: **4,847**
  - Multi-row split `summary_nr` groups merged (`220957740`, `220873897`): **2** groups (**3** fragment rows collapsed)
  - Empty narratives dropped: **0**
  - Duplicate normalized narratives removed: **19**
  - Final cleaned dataset: **4,825** unique records (`OSHA-<summary_nr>`)
    - Construction-coded (`Construction End Use` or `Project Type` non-blank): **1,076** (`22.3%`)
    - `Fatal`: **2,948** | `Nonfatal`: **1,877**
- **Blinded Split (`src/split.py`, seed = `42`):**
  - `dev_pool.parquet`: **4,675** records (used for TF-IDF training, 4 few-shot LLM examples, and Task 4 evaluation retrieval index)
  - `test_text.csv`: **150** blinded narratives (`32` construction-coded)
  - `test_coded.csv`: OSHA coded columns for those 150 records, guarded behind `--consistency-check --confirm-system-finished` in `src/evaluate.py`.

---

## Models, Hardware & Runtime

- **Local Development Hardware (observed):** Windows, `Intel(R) HD Graphics 620` (CPU-only, `CUDA = False`), `7.91 GB` RAM.
- **Open-Weight LLM Extractor (`src/extract_llm.py` -> `data/processed/extract_run_meta.json`):**
  - Colab T4 GPU production run (`--backend vllm`): `Qwen/Qwen2.5-7B-Instruct-AWQ` (`dtype="float16"`, `max_model_len=2048`, `enable_prefix_caching=True`, `--batch-size 64`, `temperature=0.0`).
  - Also supports `--backend hf` (`Qwen/Qwen2.5-7B-Instruct`, 4-bit NF4 via `bitsandbytes`) and local `--backend ollama` (`qwen2.5:7b-instruct`).
  - **Observed Full Extraction Run (`4,825` records on `Tesla T4 (CUDA)`):** `1,688.2s` (~28.1 min), `10` cache hits + `4,815` newly processed, `538` automatic schema retries, `211` validation fallbacks (`95.6%` strict Pydantic pass rate).
- **Local Retrieval Embeddings & Grounded Warning (`src/retrieval.py`, `src/warn.py`, `src/app.py`):**
  - Retrieval: `BAAI/bge-small-en-v1.5` (`sentence-transformers==5.4.1`) + `BM25Okapi` (`rank-bm25==0.2.2`), $\alpha = 0.65$ dense weight, low-similarity refusal gate at `max_dense < 0.59`.
  - Retrieval modes selectable per request in the SiteGuard UI and `/warn`: `eval` (dev pool only, `4,675` records) or `demo` (full corpus, `4,825` records).
  - Optional pre-task briefing synthesis: `openai/gpt-oss-120b` via Groq (`GROQ_API_KEY` loaded from `.env`, `temperature=0.0`, `max_tokens=1500`) verified locally by `verify_warning_output()`.

---

## Results Summary

### 1. Inter-Annotator Agreement (`n = 50` overlapping test records)
Executed `python -m src.agreement` on `labelling/my_150_labels.csv` and `labelling/second_labeller_50.csv` (`results/agreement_summary.csv`):

| Field | % Agreement | Cohen's $\kappa$ | Disagreements |
| :--- | :---: | :---: | :---: |
| `cause` | `100.0%` | `1.0000` | `0` |
| `activity` | `100.0%` | `1.0000` | `0` |
| `equipment_normalized` (exact set) | `100.0%` | `1.0000` | `0` |
| `missing_control` | `100.0%` | `1.0000` | `0` |

### 2. Baselines vs. LLM Extraction (`n = 150` hand-labelled test set)
- **Observed Dev-Pool 5-Fold Weak-Label CV (`TF-IDF + LogisticRegression`, `n = 4,675`):**
  - Weak-label mapping: OSHA `Event type` $\rightarrow$ `cause` (`src/baseline.py: EVENT_TYPE_TO_CAUSE_WEAK`).
  - 5-Fold CV Accuracy = **`0.7840`** | Macro-F1 = **`0.6513`** *(note: `overexertion_ergonomic` has only 4 weak-label rows and `vehicle_traffic_incident` has 0 in OSHA `Event type`, which is why weak labels alone cannot solve all 9 causes)*.
- **Test-Set (`n = 150`) Field-by-Field Comparison (`python -m src.evaluate` -> `results/comparison_table.csv`):**

| Model | `cause` Acc / F1 | `activity` Acc / F1 | `equipment` Exact / F1 (Jaccard) | `missing_control` Acc / F1 |
| :--- | :---: | :---: | :---: | :---: |
| Rule / Regex Baseline | `0.4933` / `0.4352` | `0.6267` / `0.4263` | `0.4933` / `0.6313` (`0.5433`) | `0.5067` / `0.2639` |
| TF-IDF + LR (weak labels) | **`0.6933`** / **`0.6137`** | N/A | N/A | N/A |
| `Qwen2.5-7B-Instruct-AWQ` (`vllm`) | `0.6267` / `0.4735` | `0.5400` / `0.4492` | **`0.5467`** / `0.4945` (**`0.5700`**) | **`0.5667`** / **`0.4491`** |

- **Key Takeaway:** The open-weight LLM beats the rule baseline on `cause` (`0.6267` vs. `0.4933`), `equipment_normalized` exact match (`0.5467` vs. `0.4933`) & Jaccard (`0.5700` vs. `0.5433`), and `missing_control` (`0.5667` vs. `0.5067`, Macro-F1 `0.4491` vs. `0.2639`), while weak-label TF-IDF + LR remains strongest on `cause` (`0.6933` / `0.6137`). On `cause_per_class.csv`, the LLM achieves `0.8889` F1 on `fall_from_height` and `0.7636` F1 on `caught_in_between`, but under-recalls `vehicle_traffic_incident` (`0.2308` recall, `1.0000` precision), often labelling backing/mobile-equipment incidents as `struck_by` or `caught_in_between` (`results/error_analysis_llm.csv`).

### 3. Guarded Consistency Check vs. `test_coded.csv`
Executed `python -m src.evaluate --consistency-check --confirm-system-finished` (`results/consistency_summary.json`, `n_test = 150`):
- Human gold vs. mapped OSHA `Event type` agreement: **`0.6400`** (`64.0%`)
- Open-weight LLM vs. mapped OSHA `Event type` agreement: **`0.5533`** (`55.33%`)
- LLM `electrocution` recall on coded `Nature of Injury == Electrocution`: **`0.7500`** (`75.0%`)
- Nonfatal rows mentioning `"hospital"` in narrative: **`0.6667`** (`66.7%`)

### 4. Task 3 Activity × Cause Risk Heatmaps (`n >= 20`, Wilson 95% CI)
- **All Records (`n = 4,825`, `results/activity_cause_ranked_n20.csv`):** Top fatality-share pairs are `vehicle_operation × vehicle_traffic_incident` (`n = 178`, `92.13%` fatal, CI `[87.2%, 95.3%]`), `material_handling × electrocution` (`n = 34`, `91.18%` fatal), `vehicle_operation × struck_by` (`n = 60`, `90.00%` fatal), and `demolition × struck_by` (`n = 27`, `88.89%` fatal).
- **Construction-Only (`n = 1,076`, `results/activity_cause_ranked_n20_construction.csv`):** Top pairs are `vehicle_operation × vehicle_traffic_incident` (`n = 32`, `93.75%` fatal, CI `[79.9%, 98.3%]`), `electrical_work × electrocution` (`n = 37`, `91.89%` fatal), `demolition × caught_in_between` (`n = 21`, `85.71%` fatal), `excavation_trenching × caught_in_between` (`n = 72`, `73.61%` fatal), `roofing × fall_from_height` (`n = 187`, `69.52%` fatal), and `scaffolding_shuttering × fall_from_height` (`n = 164`, `67.07%` fatal).

### 5. Retrieval Evaluation (`20` queries on dev-only index, `eval/queries.csv`)
Run `python -m src.eval_queries --score` after filling `relevance_0_1_2` in `eval/query_judgements.csv` (currently pre-populated with `56` rows: `18` matched queries $\times$ `3` results + `2` out-of-domain refusals):
- Precision@3 (strict `== 2`): `[PENDING]` | Precision@3 (lenient `>= 1`): `[PENDING]`
- Mean relevance (`0–2`): `[PENDING]` | Out-of-domain refusal (`Q19`, `Q20`): **2/2 refused** (`system_refused=True`, `max_dense < 0.59`)
- **3 Observed Retrieval Failure Cases (`eval/query_judgements.csv`):**
  1. `Q01` (*"Shuttering for a bridge pier..."*): Retrieved indoor **bridge crane** catwalk incidents (`OSHA-220886956`, `OSHA-220910152`) due to `"bridge"` + `"crane"` overlap and *"shuttering"* vs. U.S. *"formwork"* terminology.
  2. `Q16` (*"Grinding concrete floor joints inside an unventilated basement"*): Retrieved **basement floor-opening falls** (`OSHA-220919898`, `OSHA-220823405`) instead of dust/fume exposure because `"concrete"` + `"basement"` dominated over `"grinding"` / `"unventilated"`.
  3. `Q18` (*"Doing some general construction site work..."*): Vague query cleared `0.59` (`max_dense = 0.6126`) and returned 3 generic construction narratives rather than refusing.

### 6. Automated Unit Tests
- `python -m pytest -v` (`tests/test_verifier_and_schema.py`): **15/15 tests passed** (Pydantic strict enums, `none` exclusivity, markdown JSON fence stripping, retry-once recovery, failure logging, test-leakage assertion, verbatim quote substring check, citation verifier sentence dropping, Groq `openai/gpt-oss-120b` synthesis & `.env` loading, FastAPI HTML/`/meta` routes, inter-annotator agreement, Wilson CI bounds, and query scoring).

---

## What the Data Can and Cannot Say (Task 3 Limits)

Even on all `4,825` records with Wilson 95% confidence intervals and a minimum cell size of `n >= 20`, historical OSHA abstracts **cannot** measure true activity risk rates:
1. **No exposure denominator:** The dataset contains no hours worked, worker headcount, or project volume per activity. A high count of roofing falls may simply reflect high workforce exposure rather than higher per-hour risk.
2. **Severe reporting & selection bias:** OSHA HSE abstracts capture severe/fatal reportable events (`61.1%` fatal in this CSV). Near-misses, minor injuries, and safe shifts are completely unrecorded.
3. **Coded severity limits:** `Degree of Injury` is binary (`Fatal` vs. `Nonfatal`) with no separate hospitalization level, even though `1,212` of the `1,883` raw nonfatal abstracts mention `"hospital"`.
4. **No control group & temporal scope:** Covers 2015–2017 U.S. inspections only; there is no baseline of compliant non-incident shifts, and LLM extraction introduces classification noise.
5. **What the data CAN support:** Concrete failure mechanisms, recurring equipment/hazard combinations, and which controls (`guardrail_fall_arrest`, `trench_shoring`, `lockout_tagout`, etc.) were absent when things went wrong—ideal for grounded pre-task toolbox briefings.

---

## Assumptions

1. **Test IDs:** `data/test_ids.txt` was not supplied, so `150` test records were sampled reproducibly with `random_state=42`. (If panel IDs are later supplied in `data/test_ids.txt`, re-run `python -m src.split`.)
2. **Dataset Scope:** Kept all `4,825` cleaned records rather than dropping the `3,749` rows without `Construction End Use` / `Project Type`, while tagging `is_construction_coded` so Task 3 supports both overall and `--construction-only` views.
3. **Severity Metric:** Because `Degree of Injury` has only `Fatal` and `Nonfatal`, primary Task 3 severity uses `is_fatal` (`Degree of Injury == 'Fatal'`), alongside a supplementary `fatal_or_hosp_narrative_share` indicator.
4. **Single Primary `missing_control`:** Restricted `missing_control` to a single primary label (including `not_determinable`) for clean Cohen's $\kappa$ and macro-F1 evaluation.

---

## Task 5: Scaling to Multilingual / Low-Data Site Near-Misses (EN + HI + MR)

Our own construction sites record near-misses in mixed English, Hindi, and Marathi (including Roman-script Hinglish such as *"chhat pe bina belt ke kaam kar raha tha"*) with only a few hundred initial records. Plan to deploy safely on-prem:

1. **Cross-Lingual Retrieval Embeddings:** Replace `bge-small-en-v1.5` with **`BAAI/bge-m3`** or **`intfloat/multilingual-e5-base`** (runs locally on CPU/small GPU), paired with a lightweight site-jargon normalization dictionary mapping Hinglish/Marathi construction terms to canonical English anchors (*chhat/slab $\rightarrow$ roof/slab, jhula/parati $\rightarrow$ scaffold, khadda/nali $\rightarrow$ trench, patra $\rightarrow$ sheet, saria $\rightarrow$ rebar*).
2. **Multilingual Open-Weight LLM + Native Few-Shot (No Early Fine-Tuning):** Use **`Qwen2.5-7B-Instruct`** (strong multilingual + Romanized Hindi support) with **4–6 real Hinglish/Marathi near-miss few-shot examples** mapped to the exact same `cause / activity / equipment / missing_control` schema. At <300 labelled records, well-curated native few-shot examples + schema constraints outperform naive fine-tuning and avoid overfitting.
3. **Active Learning + Selective LoRA Fine-Tuning:** Start by labelling the most informative **100–200** site records selected via uncertainty sampling (low LLM self-consistency or disagreement between keyword/embedding classifier and LLM). Only consider a lightweight **QLoRA adapter** once **$\ge$ 300–500** clean human-verified site records exist, evaluated strictly on a held-out **100-record** multilingual test set (never used in prompts or training).
4. **Human-in-the-Loop & On-Prem Privacy:** Route any record triggering Pydantic retry, `other_unclear`, or low retrieval similarity to a site safety officer review queue. Keep all near-miss text, embeddings, and weights strictly on the site/company on-prem server (zero third-party APIs).
5. **Measuring Improvement:** Track per-field macro-F1 on the held-out 100-record EN/HI/MR test set and Precision@3 on 20 bilingual site queries before replacing the zero-shot/few-shot baseline.

---

## AI Tools Used Statement

- **Antigravity AI Coding Assistant (Google DeepMind):** Used to scaffold the Python package (`src/`), design `docs/labelling_guide.md`, write `tests/test_verifier_and_schema.py`, and draft `README.md` / `slides/outline.md`. All cleaning, baseline training, retrieval index builds, and unit tests were executed locally and verified against real tool outputs.
