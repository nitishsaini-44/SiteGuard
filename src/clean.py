"""Data cleaning and normalization for the OSHA Accident and Injury CSV.

Reads data/raw/OSHA HSE DATA_ALL ABSTRACTS 15-17_FINAL.csv, fixes legacy
encoding artifacts, merges multi-row split abstracts sharing the same
summary_nr, drops empty narratives, deduplicates identical narratives,
assigns stable OSHA-<summary_nr> IDs, and logs exact row counts removed.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

RAW_DEFAULT = Path("data/raw/OSHA HSE DATA_ALL ABSTRACTS 15-17_FINAL.csv")
OUT_DIR_DEFAULT = Path("data/processed")

# Control characters observed in raw OSHA export (e.g., \x19 used for apostrophe)
CHAR_REPLACEMENTS = {
    "\x19": "'",
    "\x18": "'",
    "\x1c": '"',
    "\x1d": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\xa0": " ",
}


def normalize_text(value: Any) -> str:
    """Normalize punctuation artifacts and collapse whitespace in a text value."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value)
    for bad, good in CHAR_REPLACEMENTS.items():
        text = text.replace(bad, good)
    # Remove any remaining non-printable ASCII control characters
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def merge_text_fragments(fragments: list[str]) -> str:
    """Join split narrative fragments while stripping duplicate trailing word overlap."""
    merged = ""
    for frag in fragments:
        frag = normalize_text(frag)
        if not frag:
            continue
        if not merged:
            merged = frag
            continue
        last_word = merged.split()[-1]
        first_word = frag.split()[0]
        if last_word == first_word and len(frag.split()) == 1:
            # e.g., "...operator cage." + "cage." -> drop redundant single-word fragment
            continue
        merged = f"{merged} {frag}".strip()
    return merged


def clean_osha_dataset(
    raw_path: Path = RAW_DEFAULT,
    out_dir: Path = OUT_DIR_DEFAULT,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean the raw OSHA CSV and write cleaned_all.parquet + cleaning_log.json."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {raw_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(raw_path, encoding="utf-8", encoding_errors="replace")
    raw_rows = len(df)

    # Normalize text columns first so duplicate detection is consistent
    text_cols = [
        "Abstract Text",
        "Event Description",
        "Event Keywords",
        "Construction End Use",
        "Project Type",
        "Degree of Injury",
        "Nature of Injury",
        "Part of Body",
        "Event type",
        "Environmental Factor",
        "Human Factor",
        "Task Assigned",
    ]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].map(normalize_text)

    # Merge rows that share summary_nr (caused by unescaped line breaks in CSV)
    df["_orig_idx"] = range(len(df))
    dup_summary_mask = df.duplicated(subset=["summary_nr"], keep=False)
    split_summary_count = int(df.loc[dup_summary_mask, "summary_nr"].nunique())

    if dup_summary_mask.any():
        merged_rows = []
        for summary_nr, grp in df.groupby("summary_nr", sort=False):
            first = grp.iloc[0].copy()
            if len(grp) > 1:
                first["Abstract Text"] = merge_text_fragments(
                    grp["Abstract Text"].tolist()
                )
            merged_rows.append(first)
        df = pd.DataFrame(merged_rows).reset_index(drop=True)
    rows_after_merge = len(df)
    split_fragments_merged = raw_rows - rows_after_merge

    # Drop empty narratives
    non_empty_mask = df["Abstract Text"].str.len() > 0
    empty_dropped = int((~non_empty_mask).sum())
    df = df.loc[non_empty_mask].reset_index(drop=True)

    # De-duplicate identical narratives (keep first deterministic occurrence)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["Abstract Text"], keep="first").reset_index(drop=True)
    duplicate_narratives_dropped = before_dedup - len(df)

    # Assign stable record IDs and helpful derived columns
    df["record_id"] = df["summary_nr"].map(lambda x: f"OSHA-{int(x)}")
    assert df["record_id"].is_unique, "record_id must be strictly unique after cleaning"

    df["narrative"] = df["Abstract Text"]
    parsed_dates = pd.to_datetime(df["Event Date"], errors="coerce")
    df["event_date_iso"] = parsed_dates.dt.strftime("%Y-%m-%d").fillna("")
    df["is_construction_coded"] = (df["Construction End Use"] != "") | (
        df["Project Type"] != ""
    )
    df["is_fatal"] = df["Degree of Injury"].str.lower() == "fatal"
    df["mentions_hospital"] = df["narrative"].str.contains(
        r"\bhospital", case=False, regex=True
    ) | df["Event Description"].str.contains(r"HOSPIT", case=False, regex=True)

    df = df.drop(columns=["_orig_idx"])

    out_parquet = out_dir / "cleaned_all.parquet"
    df.to_parquet(out_parquet, index=False)

    log: dict[str, Any] = {
        "raw_file": str(raw_path),
        "raw_rows": raw_rows,
        "split_summary_nr_groups_merged": split_summary_count,
        "split_fragment_rows_collapsed": split_fragments_merged,
        "empty_narratives_dropped": empty_dropped,
        "duplicate_narratives_dropped": duplicate_narratives_dropped,
        "final_clean_rows": len(df),
        "construction_coded_rows": int(df["is_construction_coded"].sum()),
        "fatal_rows": int(df["is_fatal"].sum()),
        "nonfatal_rows": int((~df["is_fatal"]).sum()),
        "date_min": str(df["event_date_iso"].min()),
        "date_max": str(df["event_date_iso"].max()),
    }
    log_path = out_dir / "cleaning_log.json"
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    return df, log


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean raw OSHA CSV dataset.")
    parser.add_argument("--raw", type=Path, default=RAW_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    args = parser.parse_args()

    _, log = clean_osha_dataset(raw_path=args.raw, out_dir=args.out_dir)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
