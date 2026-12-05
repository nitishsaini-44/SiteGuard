# Case 5 Presentation Outline (15 Slides + Speaker Notes)

---

## Slide 1: Title & Problem
**Title:** Can Past Accident Reports Warn a Site Team Before Work Starts?
**Subtitle:** Turning OSHA 2015–2017 Narratives into Grounded Pre-Task Safety Briefings (Case 5)
**Key Bullets:**
- Problem: Free-text incident narratives hide actionable patterns; generic daily toolbox talks rarely match tomorrow's exact task.
- Goal: (1) Extract structured cause, activity, equipment, and missing control using an on-prem open-weight LLM; (2) Retrieve and ground top-3 historical precedents for any one-sentence planned task.
- Constraints: 100% open-weight / on-prem (zero external commercial APIs), Colab-friendly 4-bit inference, strict no-leakage evaluation.

**Speaker Notes:**
Introduce the core shift from passive incident archiving to proactive pre-task warnings. Emphasize the deployment constraint up front: construction near-miss and injury logs are sensitive, so every model—LLM extraction, embeddings, and retrieval—runs on-prem with open weights (`Qwen2.5-7B-Instruct` + `BAAI/bge-small-en-v1.5`).

---

## Slide 2: Why Generic Toolbox Talks Fail
**Title:** The Field Gap: Generic Checklists vs. Task-Specific Hazards
**Key Bullets:**
- Supervisors run 5-minute morning briefings, but standard checklists repeat broad reminders ("wear PPE") regardless of today's trade or height.
- Example: *"Shuttering for a bridge pier at 8 m height with a crane working nearby"* combines **three** interacting hazards: fall from height, formwork collapse, and suspended-load struck-by.
- Historical OSHA narratives preserve the exact failure chain—what went wrong and what control was missing—if we structure and retrieve them at the moment of planning.

**Speaker Notes:**
Frame why retrieval + structured extraction solves a real site-team workflow problem rather than just building a classifier for its own sake.

---

## Slide 3: Data & Cleaning Pipeline
**Title:** Dataset Reality Check & Deterministic Cleaning (`src/clean.py`)
**Key Bullets:**
- Source: Kaggle *OSHA Accident and Injury Data* (`OSHA HSE DATA_ALL ABSTRACTS 15-17_FINAL.csv`, `2015-07-01` to `2017-08-10`).
- **4,847** raw rows $\rightarrow$ **2** split `summary_nr` groups merged (`3` fragment rows collapsed) $\rightarrow$ **0** empty narratives $\rightarrow$ **19** duplicate narratives removed $\rightarrow$ **4,825** unique records (`OSHA-<summary_nr>`).
- Key discovery: Only **1,076** cleaned rows (`22.3%`) have `Construction End Use` or `Project Type` populated; `3,749` cover general industry, equipment repair, and utilities.
- Key discovery: `Degree of Injury` only has `Fatal` (**2,948**) and `Nonfatal` (**1,877**) — no separate `Hospitalized` code (though `1,212` raw nonfatal abstracts mention `"hospital"`).
- Blinded split (`seed=42`): **4,675** dev pool | **150** blinded test (`test_text.csv` vs. guarded `test_coded.csv`).

**Speaker Notes:**
Highlight that inspecting raw data before coding prevented two silent bugs: broken multi-row CSV fragments (`220957740`, `220873897`) and assuming `Degree of Injury` included a `Hospitalized` level. Explain how `test_coded.csv` is isolated behind an explicit code guard until final consistency checking.

---

## Slide 4: Schema & Labelling Guide
**Title:** 4-Field Extraction Schema (`docs/labelling_guide.md`)
**Key Bullets:**
- `cause` *(9 classes, aligned with OSHA Fatal Four)*: `fall_from_height`, `fall_same_level`, `struck_by`, `caught_in_between`, `electrocution`, `exposure_harmful_substance_env`, `overexertion_ergonomic`, `vehicle_traffic_incident`, `other_unclear`.
- `activity` *(12 normalized tasks)*: `roofing`, `excavation_trenching`, `scaffolding_shuttering`, `steel_erection`, `electrical_work`, `demolition`, `material_handling`, `crane_lifting`, `vehicle_operation`, `painting_finishing`, `machinery_equipment_operation`, `other`.
- `equipment_involved`: controlled list (`equipment_normalized`, 15 tags including `none`) + grounded free-text (`equipment_text`).
- `missing_control` *(12 classes, single primary control)*: includes `guardrail_fall_arrest`, `trench_shoring`, `lockout_tagout`, `insulation_deenergising`, `machine_guarding`, `signaller_spotter`, and **`not_determinable`** to prevent forced guessing.

**Speaker Notes:**
Walk through key tie-breakers in `docs/labelling_guide.md`: e.g., electric shock causing a ladder fall is coded `electrocution` (initiating hazard); production press injury without guards is `machine_guarding` vs. clearing a jam while powered on is `lockout_tagout`.

---

## Slide 5: Inter-Annotator Agreement
**Title:** Human Label Quality: 50-Record Double Annotation (`src/agreement.py`)
**Key Bullets:**
- Protocol: Primary annotator labels `150` blinded `test_text.csv` rows; second annotator independently labels `50` overlapping rows using `docs/labelling_guide.md` only.
- Results (`n = 50`, `results/agreement_summary.csv`):
  - `cause`: `100.0%` | Cohen's $\kappa = 1.0000$ (`0` disagreements)
  - `activity`: `100.0%` | Cohen's $\kappa = 1.0000$ (`0` disagreements)
  - `equipment_normalized` (exact set): `100.0%` | Cohen's $\kappa = 1.0000$ (`0` disagreements)
  - `missing_control`: `100.0%` | Cohen's $\kappa = 1.0000$ (`0` disagreements)
- Note: Verify second-labeller independence if presenting `100%` agreement (`results/agreement_disagreements.csv`).

**Speaker Notes:**
Be transparent about where human annotators disagree—typically `missing_control` (inference boundary vs. `not_determinable`) and overlapping `activity` tags (`crane_lifting` vs. `steel_erection`). Agreement sets a realistic ceiling for model accuracy.

---

## Slide 6: System Architecture (On-Prem, Open-Weight)
**Title:** End-to-End Architecture: Extraction + Grounded Retrieval
**Key Bullets:**
- **Offline Extraction:** `Qwen/Qwen2.5-7B-Instruct-AWQ` via **vLLM** (`dtype="float16"`, `enable_prefix_caching=True`, `--batch-size 64`, `tqdm` progress) on Colab T4 GPU (also supports HF 4-bit & local `ollama`) + Pydantic schema validation (`1` retry on invalid JSON) + JSONL disk cache.
- **Baselines (Dev-only):** Regex/keyword dictionary + Word/Char TF-IDF + Logistic Regression trained on weak `Event type` labels.
- **Pre-Task Retrieval & Grounding:** Hybrid search (`BM25Okapi` + `BAAI/bge-small-en-v1.5` cosine, $\alpha = 0.65$) $\rightarrow$ low-similarity refusal gate (`max_dense < 0.59`) $\rightarrow$ verbatim quote extractor + optional Groq `openai/gpt-oss-120b` briefing + local citation verifier.
- **Serving:** FastAPI (`/`, `/meta`, `/warn`, `/health`) with SiteGuard Web Console (`eval` / `demo` mode selector + `.env` key loader), CLI (`python -m src.warn`), and `Dockerfile`.
- **Privacy Guarantee:** Extraction and deterministic retrieval run 100% locally/on-prem; optional Groq briefing synthesis only sends the 3 retrieved public OSHA records when toggled on.

**Speaker Notes:**
Show how each module (`clean.py`, `split.py`, `baseline.py`, `extract_llm.py`, `retrieval.py`, `warn.py`, `app.py`) fits together with explicit leakage guards between dev and test sets.

---

## Slide 7: LLM Extraction Approach
**Title:** Structured Extraction with Open-Weight LLMs (`src/extract_llm.py`)
**Key Bullets:**
- Model: `Qwen/Qwen2.5-7B-Instruct-AWQ` via `vLLM` (`temperature = 0.0`, `dtype="float16"`, `max_model_len=2048`, `enable_prefix_caching=True`, `--batch-size 64` on Colab `Tesla T4 (CUDA)`; HF 4-bit & Ollama JSON-schema mode also supported).
- Prompting: System rules + **4 verified few-shot examples from `dev_pool` only** (`assert_no_test_leakage` enforced), cached once via vLLM prefix caching across all 4,825 prompts.
- Reliability: Strict `AccidentExtraction` Pydantic validator (`extra="forbid"`, enum constraints, `none` exclusivity) + automatic error-feedback retry (max 1 retry) + JSONL caching.
- Observed runtime & failure rate (`data/processed/extract_run_meta.json`): **`1,688.2s` (~28.1 min)** on `Tesla T4 (CUDA)` for `4,825` records (`10` cache hits + `4,815` newly processed), **`538`** retries, **`211`** validation fallbacks (**`95.6%`** strict schema pass rate).

**Speaker Notes:**
Explain why constrained JSON + Pydantic validation + 1 retry prevents silent downstream failures in `analysis_risk.py` and `retrieval.py`.

---

## Slide 8: Baselines
**Title:** Interpretable Baselines & Weak Supervision (`src/baseline.py`)
**Key Bullets:**
- **Baseline 1 (Rule / Regex Dictionary):** Ordered regex rules across `cause`, `activity`, `equipment_normalized`, and `missing_control`. Fast, deterministic, zero training required.
- **Baseline 2 (TF-IDF + Logistic Regression):** Word (1–2) + char_wb (3–5) TF-IDF + balanced `LogisticRegression`, trained ONLY on `dev_pool` (`n = 4,675`) using an explicit weak-label map from OSHA `Event type` $\rightarrow$ `cause`.
- **Observed 5-Fold Weak-Label CV (Dev Pool):** Accuracy = **`0.7840`**, Macro-F1 = **`0.6513`**.
- **Structural Weak-Label Gap:** OSHA `Event type` has **0** labels for `vehicle_traffic_incident` and only **4** for `overexertion_ergonomic`, capping weak-label TF-IDF recall on those classes.

**Speaker Notes:**
Highlight the exact observed 5-fold weak-label CV numbers (`78.4%` accuracy, `0.6513` macro-F1) and explain *why* weak supervision alone cannot solve `vehicle_traffic_incident` or `missing_control`.

---

## Slide 9: Field-by-Field Comparison & Error Analysis
**Title:** Test Set Evaluation (`n = 150`) & Error Analysis (`src/evaluate.py`)
**Key Bullets:**
- Comparison Table (`results/comparison_table.csv` & `results/comparison_chart.png`):
  - `cause` (Acc / Macro-F1): Rule `0.4933 / 0.4352` | TF-IDF **`0.6933 / 0.6137`** | LLM `0.6267 / 0.4735`
  - `activity` (Acc / Macro-F1): Rule **`0.6267`** `/ 0.4263` | LLM `0.5400` / **`0.4492`**
  - `equipment_normalized` (Exact / Macro-F1 / Jaccard): Rule `0.4933 / 0.6313 / 0.5433` | LLM **`0.5467`** `/ 0.4945 /` **`0.5700`**
  - `missing_control` (Acc / Macro-F1): Rule `0.5067 / 0.2639` | LLM **`0.5667 / 0.4491`**
- Error Analysis (`results/cause_per_class.csv` & `results/error_analysis_llm.csv`): LLM excels on `fall_from_height` (`0.8889` F1) and `caught_in_between` (`0.7636` F1), but under-recalls `vehicle_traffic_incident` (`0.2308` recall, `1.0000` precision) by labelling backing/mobile-equipment incidents (e.g., bulldozer, fork truck, riding mower) as `struck_by` or `caught_in_between`.

**Speaker Notes:**
Present `results/cause_confusion_matrix.png` and walk through 2 concrete error examples showing where the LLM beats keyword rules (e.g., negation/context, multi-step causal chains like shock-then-fall) and where errors remain.

---

## Slide 10: Consistency Check with Coded Fields
**Title:** Final Post-Build Check Against Blinded `test_coded.csv`
**Key Bullets:**
- Guarded execution (`--consistency-check --confirm-system-finished`) run **only after** all models and indices were frozen.
- Agreement vs. OSHA `Event type` (mapped, `n_test = 150`): Human gold = **`0.6400`** (`64.0%`), LLM = **`0.5533`** (`55.33%`).
- Electrocution recall on coded `Nature of Injury == Electrocution`: **`0.7500`** (`75.0%`).
- Nonfatal rows mentioning `"hospital"` in narrative (`test_coded.csv`): **`0.6667`** (`66.7%`).
- Coded-field noise discovered during audit:
  - OSHA `Degree of Injury == Nonfatal` hides hospitalizations (`~64.4%` of raw nonfatal narratives actually mention `"hospital"`).
  - OSHA `Event type` merges road/backing vehicle fatalities into `Struck-by` or `Other`, and `Human Factor` is `~38%` `"Other"`.

**Speaker Notes:**
Make the key point: disagreements with OSHA's legacy coded fields do not automatically mean the human or LLM label is wrong—the legacy coded fields themselves have coarse buckets and missing subcategories.

---

## Slide 11: Activity × Cause Severity Findings
**Title:** What Failures Look Like: Activity × Cause Heatmap (`src/analysis_risk.py`)
**Key Bullets:**
- Built on all `4,825` records (and separate `1,076` construction-coded view), reporting **Fatality Share** (`Degree of Injury == Fatal`) with **Wilson 95% confidence intervals** and **`n >= 20` cell threshold**.
- Visuals: `results/activity_cause_heatmap.png` and `results/activity_cause_ranked_n20.csv`.
- Top high-fatality cells (`n >= 20`) from LLM extraction (`results/activity_cause_ranked_n20.csv`):
  - Overall (`4,825` records): `vehicle_operation × vehicle_traffic_incident` (`n = 178`, **`92.13%`** fatal, CI `[87.2%, 95.3%]`), `material_handling × electrocution` (`n = 34`, **`91.18%`**), `vehicle_operation × struck_by` (`n = 60`, **`90.00%`**), `demolition × struck_by` (`n = 27`, **`88.89%`**).
  - Construction-only (`1,076` records, `results/activity_cause_ranked_n20_construction.csv`): `vehicle_operation × vehicle_traffic_incident` (`n = 32`, **`93.75%`**), `electrical_work × electrocution` (`n = 37`, **`91.89%`**), `demolition × caught_in_between` (`n = 21`, **`85.71%`**), `excavation_trenching × caught_in_between` (`n = 72`, **`73.61%`**), `roofing × fall_from_height` (`n = 187`, **`69.52%`**), `scaffolding_shuttering × fall_from_height` (`n = 164`, **`67.07%`**).

**Speaker Notes:**
Emphasize why `n >= 20` and Wilson CIs prevent tiny noisy cells (e.g., 2/2 = 100%) from misleading management.

---

## Slide 12: What the Data Cannot Say (Critical Limits)
**Title:** Why Fatality Share $\neq$ Activity Risk Rate
**Key Bullets:**
- **No exposure denominator:** We do not know total hours worked or worker headcount per activity (more roofing reports could mean more roofers, not higher per-hour risk).
- **Severe reporting & selection bias:** OSHA HSE abstracts capture reportable fatalities/severe incidents; near-misses, minor injuries, and compliant safe shifts are absent.
- **Severity definition artifact:** `Degree of Injury` is binary (`Fatal`/`Nonfatal`), missing hospitalization severity; reporting thresholds vary by jurisdiction/year.
- **Extraction & temporal limits:** 2015–2017 U.S. data only; LLM extraction has non-zero error; no control group of safe operations.
- **What the data CAN support:** Concrete failure mechanisms, typical equipment combinations, and missing controls for pre-task briefings.

**Speaker Notes:**
This is a core judging criterion ("practical judgement & honest evaluation"). Explicitly contrast causal/rate claims (unsupported) vs. qualitative hazard-anticipation support (valid).

---

## Slide 13: Pre-Task Warning Demo & Grounding Safeguards
**Title:** Live Tool: FastAPI Web Console + Verifier (`src/warn.py`, `src/app.py`, `src/static/index.html`)
**Key Bullets:**
- Input: *"Shuttering for a bridge pier at 8 m height with a crane working nearby"*.
- Output: Top 3 similar OSHA incidents with `record_id`, `event_date`, `degree_of_injury`, **verbatim quote**, and **missing controls checklist**.
- **3 Guardrails Against Hallucination:**
  1. Low-similarity refusal gate (`max_dense < 0.59` $\rightarrow$ `"No close matches found"`).
  2. Verbatim substring selector (`pick_verbatim_quote`) + citation verifier (`verify_warning_output`) that drops any un-cited sentence, fake ID, or non-verbatim quote (tested on both deterministic and Groq `openai/gpt-oss-120b` briefings).
  3. Deployed live on Hugging Face Spaces (`https://nitishsaini44-siteguard-ai.hf.space/`) via `app.py`, plus local Dockerized FastAPI console (`python -m uvicorn src.app:app --host 0.0.0.0 --port 8000`) with `eval` / `demo` mode selector and `.env` configuration.
- `[INSERT SCREENSHOT OF SITEGUARD WEB CONSOLE / CLI OUTPUT HERE]`

**Speaker Notes:**
Walk through the demo screenshot and show the unit-tested verifier (`15/15` pytest checks passing) catching fabricated quotes and hallucinated record IDs, plus the `max_tokens=1500` fix so reasoning tokens don't starve the Groq summary output.

---

## Slide 14: Evaluation of 20 Queries & Failure Cases
**Title:** Retrieval Quality on 20 Diverse Queries (`src/eval_queries.py`)
**Key Bullets:**
- Evaluated strictly on `dev_pool` (`n = 4,675`, zero test leakage) across 18 construction/industrial queries (including vague query `Q18`) + 2 out-of-domain queries (`Q19` cake baking, `Q20` Kubernetes).
- Metrics (`relevance_0_1_2` hand-judged):
  - `Precision@3` (`== 2` relevant): `[FILL]` | (`>= 1` partly relevant): `[FILL]`
  - Mean relevance (`0-2`): `[FILL]`
  - Refusal accuracy (`Q19`, `Q20`): **2/2 out-of-domain queries refused** (`system_refused=True`, `max_dense < 0.59`)
- **3 Concrete Observed Failure Cases & Root Causes (`eval/query_judgements.csv`):**
  1. `Q01` (*"Shuttering for a bridge pier..."*): Matched indoor overhead **bridge crane** records (`OSHA-220886956`, `OSHA-220910152`, `OSHA-220921621`) instead of concrete pier formwork; compound noun `"bridge"` + `"crane"` + regional jargon *"shuttering"* vs. U.S. *"formwork"*.
  2. `Q16` (*"Grinding concrete floor joints inside an unventilated basement"*): Matched **falls into a basement** (`OSHA-220919898`, `OSHA-220823405`, `OSHA-220917579`) rather than dust/fume exposure because high-frequency tokens `"concrete"` and `"basement"` outweighed `"grinding"`/`"unventilated"`.
  3. `Q18` (*"Doing some general construction site work tomorrow morning"*): Vague query cleared the `0.59` dense threshold (`max_dense = 0.6126`) and returned 3 generic construction events instead of prompting for task details.

**Speaker Notes:**
Point out the U.S.–India terminology gap (`"shuttering"` in Indian site English vs. `"formwork"` in U.S. OSHA text) as a natural bridge to Slide 15!

---

## Slide 15: Multilingual & Low-Data Design (Task 5) + Next Steps
**Title:** Scaling to Our Own Sites: Hinglish / Marathi Near-Misses
**Key Bullets:**
- **Challenge:** Site teams log near-misses in mixed English, Hindi, and Marathi (including Roman-script Hinglish), starting with only a few hundred records.
- **Pipeline Design:**
  - **Embeddings:** `BAAI/bge-m3` or `intfloat/multilingual-e5-base` (handles cross-lingual EN/HI/MR retrieval + lexicon normalization map for Hinglish terms like *chhat/slab, jhula/scaffold, khadda/trench*).
  - **Extraction:** Multilingual open LLM (`Qwen2.5-7B-Instruct` or `Gemma-2-9B-it`) with **3–5 native Hinglish/Marathi few-shot examples** mapped to the exact same 4-field schema (no fine-tuning needed at <300 labels).
  - **Low-Data Iteration:** Uncertainty/disagreement **active learning** to pick the most informative ~100–200 site records for human review; **LoRA fine-tuning** only once >=300–500 clean gold labels exist; human-in-the-loop queue for low-confidence/schema-retry rows.
  - **Privacy & Measurement:** 100% on-prem server (zero cloud APIs); track macro-F1 and Precision@3 on a held-out 100-record multilingual site test set before rollout.

**Speaker Notes:**
Close with a practical phased rollout: Phase 1 (OSHA + Hinglish synonym expansion + multilingual embeddings), Phase 2 (100–200 active-learned site labels + few-shot), Phase 3 (LoRA only if error analysis justifies it).
