"""Open-weight LLM structured extractor (Ollama local, HuggingFace 4-bit, or vLLM).

Extracts cause, activity, equipment_normalized, equipment_text, and
missing_control from OSHA accident narratives using strict Pydantic validation,
1 automatic retry on malformed output, incremental JSONL caching, and zero
external commercial APIs.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from pydantic import ValidationError

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):  # type: ignore[misc]
        return iterable

from src.schema import (
    ACTIVITY_VALUES,
    CAUSE_VALUES,
    EQUIPMENT_VALUES,
    MISSING_CONTROL_VALUES,
    AccidentExtraction,
    validate_extraction_json,
)
from src.split import assert_no_test_leakage

DEV_POOL_DEFAULT = Path("data/processed/dev_pool.parquet")
TEST_TEXT_DEFAULT = Path("data/processed/test_text.csv")
TEST_IDS_DEFAULT = Path("data/processed/test_ids.json")
CACHE_DEFAULT = Path("data/processed/llm_cache.jsonl")
OUT_PARQUET_DEFAULT = Path("data/processed/extracted.parquet")
OUT_META_DEFAULT = Path("data/processed/extract_run_meta.json")

# Verified dev_pool records used strictly as few-shot examples (never from test set)
FEW_SHOT_EXAMPLES: list[dict[str, Any]] = [
    {
        "record_id": "OSHA-220969901",
        "narrative": (
            "At 2:00 p.m. on June 30, 2017, an employee was installing a self-adhering "
            "membrane to a roof with a slope of 1.25 feet to 12 feet (vertical to horizontal). "
            "He folded over the membrane cap sheet lengthwise and began ripping it with a knife, "
            "all while walking backwards. Once the employee reached the edge of the roof, he stood "
            "up and inadvertently stepped backwards and fell of the roof."
        ),
        "output": {
            "cause": "fall_from_height",
            "activity": "roofing",
            "equipment_normalized": ["roof_opening_edge"],
            "equipment_text": "sloped roof edge",
            "missing_control": "guardrail_fall_arrest",
        },
    },
    {
        "record_id": "OSHA-220957880",
        "narrative": (
            "At 9:15 a.m. on May 22, 2017, two employees were setting up a 40 foot extension "
            "aluminum ladder. As the employees leaned the ladder onto a 13,800 volt power line, "
            "one employee was electrocuted, while the other sustained an electric shock."
        ),
        "output": {
            "cause": "electrocution",
            "activity": "material_handling",
            "equipment_normalized": ["ladder", "electrical_line_panel"],
            "equipment_text": "40-ft aluminum extension ladder and 13,800V power line",
            "missing_control": "insulation_deenergising",
        },
    },
    {
        "record_id": "OSHA-220982664",
        "narrative": (
            'At 9:00 a.m. on August 10, 2017, an employee was operating a 400 ton Bliss Coin "Knuckle" '
            "mechanical power press. The press was actuated while the employee's right hand was in "
            "the point of operation. The employee's right ring and middle fingers were amputated."
        ),
        "output": {
            "cause": "caught_in_between",
            "activity": "machinery_equipment_operation",
            "equipment_normalized": ["industrial_machine_press"],
            "equipment_text": "400-ton mechanical power press",
            "missing_control": "machine_guarding",
        },
    },
    {
        "record_id": "OSHA-220959696",
        "narrative": (
            "At 12:45 p.m. on May 30, 2017, an employee was walking across a driveway that was in "
            "the process of being paved. A dump truck was backing up the driveway to dump asphalt "
            "onto the paving machine. In this process, the dump truck backed over the employee."
        ),
        "output": {
            "cause": "vehicle_traffic_incident",
            "activity": "vehicle_operation",
            "equipment_normalized": ["truck_vehicle"],
            "equipment_text": "backing dump truck",
            "missing_control": "signaller_spotter",
        },
    },
]

SYSTEM_PROMPT = f"""You are a construction and workplace safety analyst. Extract structured JSON from an OSHA accident narrative.
Return ONLY valid JSON matching this exact schema and allowed enum values. Do not invent facts outside the narrative.

Allowed values:
- cause (single string): {', '.join(CAUSE_VALUES)}
- activity (single string): {', '.join(ACTIVITY_VALUES)}
- equipment_normalized (array of 1 to 5 strings; use ["none"] alone if none): {', '.join(EQUIPMENT_VALUES)}
- equipment_text (short phrase <= 120 chars grounded in the narrative, or "none")
- missing_control (single string; use "not_determinable" if narrative lacks enough detail): {', '.join(MISSING_CONTROL_VALUES)}

Decision rules:
- If an electrical contact initiated a fall, cause is "electrocution".
- Trench cave-ins are "caught_in_between" with missing_control "trench_shoring".
- Production machine operation without guards -> "machine_guarding"; clearing jams/servicing without power isolated -> "lockout_tagout".
- Reversing site/road vehicle hitting a worker -> cause "vehicle_traffic_incident", missing_control "signaller_spotter".
"""


def build_messages(narrative: str, retry_error: str | None = None) -> list[dict[str, str]]:
    """Build chat messages including dev-only few-shot examples."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user", "content": f"Narrative:\n{ex['narrative']}"})
        messages.append({"role": "assistant", "content": json.dumps(ex["output"])})
    user_prompt = f"Narrative:\n{narrative}"
    if retry_error:
        user_prompt += (
            f"\n\nYour previous JSON failed schema validation with error:\n{retry_error}\n"
            "Fix the JSON strictly using only the allowed enum values."
        )
    messages.append({"role": "user", "content": user_prompt})
    return messages


def extract_json_substring(text: str) -> str:
    """Strip markdown fences or surrounding chatter to recover the JSON object."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def call_ollama(
    messages: list[dict[str, str]],
    model: str,
    host: str = "http://localhost:11434",
    timeout: int = 120,
) -> str:
    """Call local Ollama /api/chat with JSON schema enforcement and temperature=0."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "format": AccidentExtraction.model_json_schema(),
        "options": {"temperature": 0.0, "num_predict": 256},
    }
    resp = requests.post(f"{host.rstrip('/')}/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()["message"]["content"]


class HFLocalExtractor:
    """HuggingFace transformers instruct extractor (4-bit GPU or CPU)."""

    def __init__(self, model_name: str, load_in_4bit: bool = True) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        kwargs: dict[str, Any] = {"device_map": "auto"}
        if load_in_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        elif torch.cuda.is_available():
            kwargs["torch_dtype"] = torch.float16
        else:
            kwargs["device_map"] = None
            kwargs["torch_dtype"] = torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        self.model.eval()

    def generate(self, messages: list[dict[str, str]]) -> str:
        import torch

        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(gen_tokens, skip_special_tokens=True)


class VLLMExtractor:
    """High-throughput vLLM extractor with automatic prefix caching and batching."""

    def __init__(
        self,
        model_name: str,
        max_model_len: int = 2048,
        gpu_memory_utilization: float = 0.90,
    ) -> None:
        from vllm import LLM, SamplingParams

        self.llm = LLM(
            model=model_name,
            dtype="float16",
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=True,
        )
        self.tokenizer = self.llm.get_tokenizer()
        self.sampling_params = SamplingParams(temperature=0.0, max_tokens=256)

    def generate_batch(self, messages_list: list[list[dict[str, str]]]) -> list[str]:
        prompts = [
            self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            for messages in messages_list
        ]
        outputs = self.llm.generate(prompts, self.sampling_params, use_tqdm=False)
        return [out.outputs[0].text for out in outputs]


def parse_with_retry(
    narrative: str,
    generate_fn: Any,
) -> tuple[AccidentExtraction | None, int, str | None]:
    """Run generation + Pydantic validation, retrying once on invalid JSON/schema."""
    retry_error: str | None = None
    retries = 0
    for attempt in range(2):
        messages = build_messages(narrative, retry_error=retry_error)
        raw_out = generate_fn(messages)
        candidate_json = extract_json_substring(raw_out)
        try:
            parsed = validate_extraction_json(candidate_json)
            return parsed, retries, None
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            retry_error = str(exc)
            if attempt == 0:
                retries += 1
            else:
                return None, retries, f"{retry_error} | raw={raw_out[:250]}"
    return None, retries, "Unknown failure"


def load_cache(cache_path: Path, model_name: str) -> dict[str, dict[str, Any]]:
    """Load previously extracted records for this model from JSONL cache."""
    cached: dict[str, dict[str, Any]] = {}
    if not cache_path.exists():
        return cached
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("model_name") == model_name and row.get("status") == "ok":
            cached[row["record_id"]] = row
    return cached


def load_all_narratives(
    dev_pool_path: Path = DEV_POOL_DEFAULT,
    test_text_path: Path = TEST_TEXT_DEFAULT,
    test_ids_path: Path = TEST_IDS_DEFAULT,
) -> pd.DataFrame:
    """Combine dev_pool and blinded test_text WITHOUT touching test_coded.csv."""
    if test_ids_path.exists():
        test_ids = json.loads(test_ids_path.read_text(encoding="utf-8"))["test_ids"]
        assert_no_test_leakage(
            [ex["record_id"] for ex in FEW_SHOT_EXAMPLES],
            test_ids,
            "FEW_SHOT_EXAMPLES",
        )

    dev_df = pd.read_parquet(dev_pool_path)[["record_id", "narrative"]].copy()
    dev_df["split"] = "dev"
    test_df = pd.read_csv(test_text_path, dtype=str)[["record_id", "narrative"]].copy()
    test_df["split"] = "test"
    combined = pd.concat([dev_df, test_df], ignore_index=True)
    return combined


def _build_cache_entry(
    row: Any,
    model_name: str,
    parsed: AccidentExtraction | None,
    retries: int,
    err: str | None,
) -> dict[str, Any]:
    """Format a single extraction result for JSONL cache + output DataFrame."""
    if parsed is not None:
        return {
            "record_id": row.record_id,
            "split": row.split,
            "model_name": model_name,
            "status": "ok",
            "cause": parsed.cause,
            "activity": parsed.activity,
            "equipment_normalized": ",".join(parsed.equipment_normalized),
            "equipment_text": parsed.equipment_text,
            "missing_control": parsed.missing_control,
            "retries": retries,
            "error": "",
        }
    return {
        "record_id": row.record_id,
        "split": row.split,
        "model_name": model_name,
        "status": "failed",
        "cause": "other_unclear",
        "activity": "other",
        "equipment_normalized": "none",
        "equipment_text": "none",
        "missing_control": "not_determinable",
        "retries": retries,
        "error": err or "validation_failed",
    }


def run_extraction(
    backend: str = "ollama",
    model_name: str = "qwen2.5:7b-instruct",
    ollama_host: str = "http://localhost:11434",
    load_in_4bit: bool = True,
    batch_size: int = 64,
    limit: int | None = None,
    cache_path: Path = CACHE_DEFAULT,
    out_parquet: Path = OUT_PARQUET_DEFAULT,
    out_meta: Path = OUT_META_DEFAULT,
) -> dict[str, Any]:
    """Run LLM extraction across dev + test records with caching and logging."""
    records_df = load_all_narratives()
    if limit is not None:
        records_df = records_df.head(limit).copy()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached = load_cache(cache_path, model_name)

    hf_extractor = None
    vllm_extractor = None
    if backend == "hf":
        hf_extractor = HFLocalExtractor(model_name=model_name, load_in_4bit=load_in_4bit)
    elif backend == "vllm":
        vllm_extractor = VLLMExtractor(model_name=model_name)

    def generate_fn(messages: list[dict[str, str]]) -> str:
        if backend == "ollama":
            return call_ollama(messages, model=model_name, host=ollama_host)
        assert hf_extractor is not None
        return hf_extractor.generate(messages)

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    retries_total = 0
    failures = 0
    cache_hits = 0

    with cache_path.open("a", encoding="utf-8") as cache_fh:
        if backend == "vllm":
            assert vllm_extractor is not None
            pending_rows = []
            for row in records_df.itertuples(index=False):
                if row.record_id in cached:
                    results.append(cached[row.record_id])
                    cache_hits += 1
                else:
                    pending_rows.append(row)

            pbar = tqdm(
                total=len(pending_rows),
                desc=f"Extracting (vllm, cached={cache_hits})",
                unit="rec",
            )
            for start in range(0, len(pending_rows), batch_size):
                chunk = pending_rows[start : start + batch_size]
                raw_outs = vllm_extractor.generate_batch(
                    [build_messages(r.narrative) for r in chunk]
                )

                retry_indices: list[int] = []
                retry_messages: list[list[dict[str, str]]] = []
                chunk_parsed: list[tuple[AccidentExtraction | None, int, str | None]] = [
                    (None, 0, None)
                ] * len(chunk)

                for idx, (row, raw_out) in enumerate(zip(chunk, raw_outs)):
                    candidate_json = extract_json_substring(raw_out)
                    try:
                        parsed = validate_extraction_json(candidate_json)
                        chunk_parsed[idx] = (parsed, 0, None)
                    except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                        retry_indices.append(idx)
                        retry_messages.append(
                            build_messages(row.narrative, retry_error=str(exc))
                        )

                if retry_indices:
                    retry_outs = vllm_extractor.generate_batch(retry_messages)
                    for idx, raw_out in zip(retry_indices, retry_outs):
                        candidate_json = extract_json_substring(raw_out)
                        try:
                            parsed = validate_extraction_json(candidate_json)
                            chunk_parsed[idx] = (parsed, 1, None)
                        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                            chunk_parsed[idx] = (
                                None,
                                1,
                                f"{exc} | raw={raw_out[:250]}",
                            )

                for row, (parsed, retries, err) in zip(chunk, chunk_parsed):
                    retries_total += retries
                    if parsed is None:
                        failures += 1
                    entry = _build_cache_entry(row, model_name, parsed, retries, err)
                    cache_fh.write(json.dumps(entry) + "\n")
                    results.append(entry)
                cache_fh.flush()
                pbar.update(len(chunk))
            pbar.close()
        else:
            for row in tqdm(
                records_df.itertuples(index=False),
                total=len(records_df),
                desc=f"Extracting ({backend})",
                unit="rec",
            ):
                if row.record_id in cached:
                    results.append(cached[row.record_id])
                    cache_hits += 1
                    continue

                parsed, retries, err = parse_with_retry(row.narrative, generate_fn)
                retries_total += retries
                if parsed is None:
                    failures += 1
                entry = _build_cache_entry(row, model_name, parsed, retries, err)
                cache_fh.write(json.dumps(entry) + "\n")
                cache_fh.flush()
                results.append(entry)

    elapsed_sec = round(time.perf_counter() - t0, 2)
    out_df = pd.DataFrame(results)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_parquet, index=False)

    hardware = platform.platform()
    try:
        import torch

        if torch.cuda.is_available():
            hardware = f"{torch.cuda.get_device_name(0)} (CUDA)"
    except ImportError:
        pass

    meta = {
        "backend": backend,
        "model_name": model_name,
        "load_in_4bit": load_in_4bit if backend == "hf" else None,
        "total_records": len(out_df),
        "cache_hits": cache_hits,
        "newly_processed": len(out_df) - cache_hits,
        "retries_total": retries_total,
        "failures": failures,
        "runtime_seconds": elapsed_sec,
        "hardware": hardware,
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run open-weight LLM extraction.")
    parser.add_argument("--backend", choices=["ollama", "hf", "vllm"], default="ollama")
    parser.add_argument("--model", default="qwen2.5:7b-instruct")
    parser.add_argument("--ollama-host", default="http://localhost:11434")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cache", type=Path, default=CACHE_DEFAULT)
    parser.add_argument("--out", type=Path, default=OUT_PARQUET_DEFAULT)
    args = parser.parse_args()

    meta = run_extraction(
        backend=args.backend,
        model_name=args.model,
        ollama_host=args.ollama_host,
        load_in_4bit=not args.no_4bit,
        batch_size=args.batch_size,
        limit=args.limit,
        cache_path=args.cache,
        out_parquet=args.out,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
