"""Inter-annotator agreement computation (percent agreement & Cohen's kappa).

Compares the primary annotator's labels against the second annotator's 50-row
subset across cause, activity, equipment_normalized, and missing_control,
and exports a CSV of disagreements to resolve.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import cohen_kappa_score

PRIMARY_DEFAULT = Path("labelling/my_150_labels.csv")
SECONDARY_DEFAULT = Path("labelling/second_labeller_50.csv")
OUT_SUMMARY_DEFAULT = Path("results/agreement_summary.csv")
OUT_DISAGREE_DEFAULT = Path("results/agreement_disagreements.csv")

SINGLE_LABEL_FIELDS = ("cause", "activity", "missing_control")


def normalize_tag_list(raw: Any) -> str:
    """Canonicalize comma-separated equipment tags into a sorted string."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    parts = sorted({p.strip().lower() for p in str(raw).split(",") if p.strip()})
    return ",".join(parts)


def compute_agreement(
    primary_path: Path = PRIMARY_DEFAULT,
    secondary_path: Path = SECONDARY_DEFAULT,
    out_summary: Path = OUT_SUMMARY_DEFAULT,
    out_disagreements: Path = OUT_DISAGREE_DEFAULT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute raw percent agreement, Cohen's kappa, and disagreement rows."""
    if not primary_path.exists():
        raise FileNotFoundError(
            f"Primary label file not found: {primary_path}. "
            "Copy labelling/150_labels_template.csv to labelling/my_150_labels.csv and fill it in."
        )
    if not secondary_path.exists():
        raise FileNotFoundError(
            f"Second labeller file not found: {secondary_path}. "
            "Have a second person fill labelling/50_second_labeller_template.csv and save as labelling/second_labeller_50.csv."
        )

    df1 = pd.read_csv(primary_path, dtype=str).fillna("")
    df2 = pd.read_csv(secondary_path, dtype=str).fillna("")

    merged = df1.merge(df2, on="record_id", suffixes=("_a1", "_a2"), how="inner")
    if merged.empty:
        raise ValueError("No overlapping record_id rows found between primary and secondary label files.")

    # Verify labels are actually populated
    for field in (*SINGLE_LABEL_FIELDS, "equipment_normalized"):
        if (merged[f"{field}_a1"].str.strip() == "").any() or (
            merged[f"{field}_a2"].str.strip() == ""
        ).any():
            raise ValueError(
                f"Field '{field}' has blank cells in the overlapping {len(merged)} rows. "
                "Complete all 50 overlapping labels before running agreement.py."
            )

    summary_rows: list[dict[str, Any]] = []
    disagreement_rows: list[dict[str, Any]] = []

    for field in SINGLE_LABEL_FIELDS:
        y1 = merged[f"{field}_a1"].str.strip().str.lower().tolist()
        y2 = merged[f"{field}_a2"].str.strip().str.lower().tolist()
        matches = [a == b for a, b in zip(y1, y2)]
        pct_agree = sum(matches) / len(matches)
        kappa = cohen_kappa_score(y1, y2) if len(set(y1) | set(y2)) > 1 else 1.0
        summary_rows.append(
            {
                "field": field,
                "n": len(matches),
                "percent_agreement": round(pct_agree * 100.0, 2),
                "cohens_kappa": round(float(kappa), 4),
                "disagreements": len(matches) - sum(matches),
            }
        )
        for idx, ok in enumerate(matches):
            if not ok:
                disagreement_rows.append(
                    {
                        "record_id": merged.loc[idx, "record_id"],
                        "field": field,
                        "annotator_1": y1[idx],
                        "annotator_2": y2[idx],
                        "narrative": merged.loc[idx, "narrative_a1"],
                    }
                )

    # equipment_normalized: canonical sorted tag string (exact set match + kappa on canonical set)
    eq1 = merged["equipment_normalized_a1"].map(normalize_tag_list).tolist()
    eq2 = merged["equipment_normalized_a2"].map(normalize_tag_list).tolist()
    eq_matches = [a == b for a, b in zip(eq1, eq2)]
    eq_kappa = cohen_kappa_score(eq1, eq2) if len(set(eq1) | set(eq2)) > 1 else 1.0
    summary_rows.append(
        {
            "field": "equipment_normalized_exact_set",
            "n": len(eq_matches),
            "percent_agreement": round(sum(eq_matches) / len(eq_matches) * 100.0, 2),
            "cohens_kappa": round(float(eq_kappa), 4),
            "disagreements": len(eq_matches) - sum(eq_matches),
        }
    )
    for idx, ok in enumerate(eq_matches):
        if not ok:
            disagreement_rows.append(
                {
                    "record_id": merged.loc[idx, "record_id"],
                    "field": "equipment_normalized",
                    "annotator_1": eq1[idx],
                    "annotator_2": eq2[idx],
                    "narrative": merged.loc[idx, "narrative_a1"],
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    disagree_df = pd.DataFrame(disagreement_rows)

    out_summary.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_summary, index=False)
    disagree_df.to_csv(out_disagreements, index=False)
    return summary_df, disagree_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute inter-annotator agreement.")
    parser.add_argument("--primary", type=Path, default=PRIMARY_DEFAULT)
    parser.add_argument("--secondary", type=Path, default=SECONDARY_DEFAULT)
    parser.add_argument("--out-summary", type=Path, default=OUT_SUMMARY_DEFAULT)
    parser.add_argument("--out-disagreements", type=Path, default=OUT_DISAGREE_DEFAULT)
    args = parser.parse_args()

    summary_df, disagree_df = compute_agreement(
        primary_path=args.primary,
        secondary_path=args.secondary,
        out_summary=args.out_summary,
        out_disagreements=args.out_disagreements,
    )
    print(summary_df.to_string(index=False))
    print(f"\nSaved {len(disagree_df)} disagreements to {args.out_disagreements}")


if __name__ == "__main__":
    main()
