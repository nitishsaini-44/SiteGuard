"""Task 3: Activity x Cause frequency and severity (fatality share) analysis.

Computes counts, fatality share (Degree of Injury == 'Fatal'), Wilson 95%
confidence intervals, and heatmap/ranked tables with a minimum count threshold
(n >= 20) to avoid small-sample over-interpretation.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

CLEANED_DEFAULT = Path("data/processed/cleaned_all.parquet")
LLM_DEFAULT = Path("data/processed/extracted.parquet")
BASELINE_DEFAULT = Path("data/processed/baseline_predictions.parquet")
RESULTS_DIR_DEFAULT = Path("results")


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute exact Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def run_risk_analysis(
    cleaned_path: Path = CLEANED_DEFAULT,
    llm_path: Path = LLM_DEFAULT,
    baseline_path: Path = BASELINE_DEFAULT,
    results_dir: Path = RESULTS_DIR_DEFAULT,
    min_count: int = 20,
    allow_baseline_preview: bool = False,
    construction_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build activity x cause severity table, ranked list, and heatmap."""
    clean_df = pd.read_parquet(cleaned_path)[
        [
            "record_id",
            "Degree of Injury",
            "is_fatal",
            "mentions_hospital",
            "is_construction_coded",
        ]
    ]

    if llm_path.exists():
        ext_df = pd.read_parquet(llm_path)[["record_id", "activity", "cause", "missing_control"]]
        source_tag = "llm"
    elif allow_baseline_preview and baseline_path.exists():
        base_df = pd.read_parquet(baseline_path)
        ext_df = base_df[["record_id", "rule_activity", "tfidf_cause", "rule_missing_control"]].rename(
            columns={
                "rule_activity": "activity",
                "tfidf_cause": "cause",
                "rule_missing_control": "missing_control",
            }
        )
        source_tag = "baseline_preview"
    else:
        raise FileNotFoundError(
            f"LLM extraction file not found at {llm_path}. Run extraction first "
            "(or pass --allow-baseline-preview to inspect pipeline outputs on baseline tags)."
        )

    df = clean_df.merge(ext_df, on="record_id", how="inner")
    if construction_only:
        df = df.loc[df["is_construction_coded"]].reset_index(drop=True)

    df["fatal_or_hosp_narrative"] = df["is_fatal"] | df["mentions_hospital"]

    grouped = (
        df.groupby(["activity", "cause"], as_index=False)
        .agg(
            count=("record_id", "count"),
            fatal_count=("is_fatal", "sum"),
            fatal_or_hosp_count=("fatal_or_hosp_narrative", "sum"),
        )
    )
    grouped["fatal_share"] = grouped["fatal_count"] / grouped["count"]
    grouped["fatal_or_hosp_narrative_share"] = grouped["fatal_or_hosp_count"] / grouped["count"]

    ci_lows, ci_highs = [], []
    for k, n in zip(grouped["fatal_count"], grouped["count"]):
        lo, hi = wilson_ci(int(k), int(n))
        ci_lows.append(round(lo, 4))
        ci_highs.append(round(hi, 4))
    grouped["fatal_ci95_low"] = ci_lows
    grouped["fatal_ci95_high"] = ci_highs
    grouped["fatal_share"] = grouped["fatal_share"].round(4)
    grouped["fatal_or_hosp_narrative_share"] = grouped["fatal_or_hosp_narrative_share"].round(4)

    grouped = grouped.sort_values(["count", "fatal_share"], ascending=[False, False]).reset_index(drop=True)
    ranked = (
        grouped.loc[grouped["count"] >= min_count]
        .sort_values(["fatal_share", "count"], ascending=[False, False])
        .reset_index(drop=True)
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    prefix = "preview_baseline_" if source_tag == "baseline_preview" else ""
    suffix = "_construction" if construction_only else ""

    grouped.to_csv(results_dir / f"{prefix}activity_cause_all{suffix}.csv", index=False)
    ranked.to_csv(results_dir / f"{prefix}activity_cause_ranked_n{min_count}{suffix}.csv", index=False)

    # Heatmap of fatality share masked for cells with count < min_count
    pivot_share = grouped.pivot(index="activity", columns="cause", values="fatal_share")
    pivot_count = grouped.pivot(index="activity", columns="cause", values="count").fillna(0)
    mask = pivot_count < min_count

    annot = pivot_share.copy().astype(object)
    for r in annot.index:
        for c in annot.columns:
            cnt = int(pivot_count.loc[r, c]) if pd.notna(pivot_count.loc[r, c]) else 0
            val = pivot_share.loc[r, c]
            if cnt >= min_count and pd.notna(val):
                annot.loc[r, c] = f"{val*100:.0f}%\n(n={cnt})"
            else:
                annot.loc[r, c] = ""

    fig, ax = plt.subplots(figsize=(12, 7))
    sns.heatmap(
        pivot_share,
        mask=mask,
        annot=annot,
        fmt="",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.5,
        cbar_kws={"label": "Fatality Share (Degree of Injury == Fatal)"},
        ax=ax,
    )
    title_src = "LLM-Extracted" if source_tag == "llm" else "Baseline Preview (NOT LLM)"
    scope_lbl = "Construction-Coded Only" if construction_only else "All Cleaned OSHA Records"
    ax.set_title(f"{title_src} Activity x Cause Fatality Share (n >= {min_count}; {scope_lbl})")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(results_dir / f"{prefix}activity_cause_heatmap{suffix}.png", dpi=180)
    plt.close(fig)

    return grouped, ranked


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 3 activity x cause severity analysis.")
    parser.add_argument("--cleaned", type=Path, default=CLEANED_DEFAULT)
    parser.add_argument("--llm", type=Path, default=LLM_DEFAULT)
    parser.add_argument("--baseline", type=Path, default=BASELINE_DEFAULT)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR_DEFAULT)
    parser.add_argument("--min-count", type=int, default=20)
    parser.add_argument("--allow-baseline-preview", action="store_true")
    parser.add_argument("--construction-only", action="store_true")
    args = parser.parse_args()

    _, ranked = run_risk_analysis(
        cleaned_path=args.cleaned,
        llm_path=args.llm,
        baseline_path=args.baseline,
        results_dir=args.results_dir,
        min_count=args.min_count,
        allow_baseline_preview=args.allow_baseline_preview,
        construction_only=args.construction_only,
    )
    print(f"Top activity x cause pairs (n >= {args.min_count}):")
    print(ranked.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
