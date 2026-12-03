"""Train/dev and blinded test split + manual labelling template generator.

Creates:
- data/processed/dev_pool.parquet (all non-test records)
- data/processed/test_text.csv (record_id + narrative ONLY)
- data/processed/test_coded.csv (coded OSHA fields for test records — NEVER read until final consistency check)
- data/processed/split_meta.json
- labelling/150_labels_template.csv
- labelling/50_second_labeller_template.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

CLEANED_DEFAULT = Path("data/processed/cleaned_all.parquet")
TEST_IDS_FILE_DEFAULT = Path("data/test_ids.txt")
OUT_DIR_DEFAULT = Path("data/processed")
LABELLING_DIR_DEFAULT = Path("labelling")
SEED = 42
TEST_SIZE = 150
SECOND_LABELLER_SIZE = 50

CODED_COLUMNS = [
    "record_id",
    "summary_nr",
    "Event Date",
    "event_date_iso",
    "Event Description",
    "Event Keywords",
    "Construction End Use",
    "Project Type",
    "Building Stories",
    "Project Cost",
    "Degree of Injury",
    "is_fatal",
    "mentions_hospital",
    "is_construction_coded",
    "Nature of Injury",
    "Part of Body",
    "Event type",
    "Environmental Factor",
    "Human Factor",
    "Task Assigned",
    "hazsub",
    "fat_cause",
]


def load_test_ids(test_ids_file: Path, available_ids: set[str]) -> tuple[list[str], str]:
    """Load panel-assigned test IDs if present, otherwise return empty list."""
    if not test_ids_file.exists():
        return [], "sampled_random_seed_42"

    raw_lines = [
        line.strip()
        for line in test_ids_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    normalized = [
        line if line.startswith("OSHA-") else f"OSHA-{line}" for line in raw_lines
    ]
    missing = [rid for rid in normalized if rid not in available_ids]
    if missing:
        raise ValueError(
            f"data/test_ids.txt contains {len(missing)} IDs not found in cleaned data: {missing[:5]}"
        )
    return normalized, "panel_test_ids_file"


def assert_no_test_leakage(candidate_ids: Iterable[str], test_ids: Iterable[str], context: str) -> None:
    """Fail loudly if any test record ID leaks into dev training, prompts, or eval retrieval."""
    overlap = set(candidate_ids).intersection(set(test_ids))
    if overlap:
        raise AssertionError(
            f"Data leakage detected in {context}: {len(overlap)} test IDs found (e.g., {sorted(overlap)[:5]})"
        )


def create_split_and_templates(
    cleaned_path: Path = CLEANED_DEFAULT,
    test_ids_file: Path = TEST_IDS_FILE_DEFAULT,
    out_dir: Path = OUT_DIR_DEFAULT,
    labelling_dir: Path = LABELLING_DIR_DEFAULT,
    seed: int = SEED,
    test_size: int = TEST_SIZE,
    second_labeller_size: int = SECOND_LABELLER_SIZE,
) -> dict:
    """Split cleaned dataset into dev_pool and blinded test_text/test_coded files."""
    df = pd.read_parquet(cleaned_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    labelling_dir.mkdir(parents=True, exist_ok=True)

    available_ids = set(df["record_id"].tolist())
    test_ids, source = load_test_ids(test_ids_file, available_ids)

    if not test_ids:
        sampled = df.sample(n=test_size, random_state=seed)
        test_ids = sampled["record_id"].tolist()

    test_id_set = set(test_ids)
    is_test = df["record_id"].isin(test_id_set)

    dev_df = df.loc[~is_test].reset_index(drop=True)
    test_df = df.loc[is_test].reset_index(drop=True)
    assert_no_test_leakage(dev_df["record_id"], test_df["record_id"], "dev_pool split")

    # 1. Dev pool (used for baselines, few-shot prompts, and Task 4 eval retrieval index)
    dev_df.to_parquet(out_dir / "dev_pool.parquet", index=False)

    # 2. Blinded test narratives ONLY (used for extraction & hand-labelling)
    test_text_df = test_df[["record_id", "narrative"]].copy()
    test_text_df.to_csv(out_dir / "test_text.csv", index=False)

    # 3. Blinded coded OSHA fields (GUARDED: only loaded in final consistency check)
    coded_cols_present = [c for c in CODED_COLUMNS if c in test_df.columns]
    test_coded_df = test_df[coded_cols_present].copy()
    test_coded_df.to_csv(out_dir / "test_coded.csv", index=False)

    # 4. Persist sampled test IDs list for reproducibility & leakage checks
    (out_dir / "test_ids.json").write_text(
        json.dumps({"source": source, "seed": seed, "test_ids": test_ids}, indent=2),
        encoding="utf-8",
    )

    # 5. Manual labelling templates (150 primary + 50 subset for second annotator)
    template_cols = [
        "record_id",
        "narrative",
        "cause",
        "activity",
        "equipment_normalized",
        "equipment_text",
        "missing_control",
        "notes",
    ]
    tmpl_150 = test_text_df.copy()
    for col in template_cols[2:]:
        tmpl_150[col] = ""
    tmpl_150.to_csv(labelling_dir / "150_labels_template.csv", index=False)

    tmpl_50 = tmpl_150.sample(n=second_labeller_size, random_state=seed + 1).reset_index(drop=True)
    tmpl_50.to_csv(labelling_dir / "50_second_labeller_template.csv", index=False)

    meta = {
        "total_cleaned_rows": len(df),
        "dev_pool_rows": len(dev_df),
        "test_rows": len(test_df),
        "test_construction_coded_rows": int(test_df["is_construction_coded"].sum()),
        "test_id_source": source,
        "seed": seed,
        "second_labeller_rows": len(tmpl_50),
    }
    (out_dir / "split_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Create blinded train/test split and labelling templates.")
    parser.add_argument("--cleaned", type=Path, default=CLEANED_DEFAULT)
    parser.add_argument("--test-ids-file", type=Path, default=TEST_IDS_FILE_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    parser.add_argument("--labelling-dir", type=Path, default=LABELLING_DIR_DEFAULT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    meta = create_split_and_templates(
        cleaned_path=args.cleaned,
        test_ids_file=args.test_ids_file,
        out_dir=args.out_dir,
        labelling_dir=args.labelling_dir,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
