"""Evaluation & final coded-field consistency check for Task 2 (C & D).

Compares human gold labels (labelling/my_150_labels.csv) against:
1. Rule-based baseline (data/processed/baseline_predictions.parquet)
2. TF-IDF + LR weak-label baseline (cause only)
3. Open-weight LLM extractor (data/processed/extracted.parquet, if available)

IMPORTANT GUARD:
`data/processed/test_coded.csv` is NEVER opened during normal evaluation.
It is loaded ONLY when `--consistency-check` is explicitly invoked after
building and locking the entire system.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import MultiLabelBinarizer

from src.baseline import EVENT_TYPE_TO_CAUSE_WEAK
from src.schema import CAUSE_VALUES, EQUIPMENT_VALUES

GOLD_DEFAULT = Path("labelling/my_150_labels.csv")
BASELINE_DEFAULT = Path("data/processed/baseline_predictions.parquet")
LLM_DEFAULT = Path("data/processed/extracted.parquet")
TEST_CODED_GUARDED_PATH = Path("data/processed/test_coded.csv")
RESULTS_DIR_DEFAULT = Path("results")


def _parse_tag_list(val: Any) -> list[str]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ["none"]
    tags = sorted({t.strip().lower() for t in str(val).split(",") if t.strip()})
    return tags or ["none"]


def _evaluate_equipment(
    y_true_raw: pd.Series,
    y_pred_raw: pd.Series,
) -> dict[str, float]:
    y_true = [ _parse_tag_list(v) for v in y_true_raw ]
    y_pred = [ _parse_tag_list(v) for v in y_pred_raw ]

    exact = float(np.mean([t == p for t, p in zip(y_true, y_pred)]))
    jaccards = [
        len(set(t) & set(p)) / len(set(t) | set(p)) if (set(t) | set(p)) else 1.0
        for t, p in zip(y_true, y_pred)
    ]
    mlb = MultiLabelBinarizer(classes=list(EQUIPMENT_VALUES))
    yt_bin = mlb.fit_transform(y_true)
    yp_bin = mlb.transform(y_pred)
    macro_f1 = float(f1_score(yt_bin, yp_bin, average="macro", zero_division=0))
    return {
        "accuracy": round(exact, 4),
        "macro_f1": round(macro_f1, 4),
        "mean_jaccard": round(float(np.mean(jaccards)), 4),
    }


def _plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: pd.Series,
    labels: list[str],
    title: str,
    out_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title=title,
        ylabel="Human Gold Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_comparison_chart(comp_df: pd.DataFrame, out_path: Path) -> None:
    pivot = comp_df.pivot(index="field", columns="model", values="macro_f1").fillna(0)
    ax = pivot.plot(kind="bar", figsize=(9, 5), rot=15)
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1.05)
    ax.set_title("Test Set (n=150) Macro-F1 by Field and Model")
    ax.legend(title="Model")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _export_error_samples(
    merged: pd.DataFrame,
    pred_col: str,
    gold_col: str,
    model_name: str,
    field: str,
    out_csv: Path,
    n: int = 10,
) -> pd.DataFrame:
    errs = merged.loc[
        merged[pred_col].str.strip().str.lower() != merged[gold_col].str.strip().str.lower(),
        ["record_id", gold_col, pred_col, "narrative"],
    ].head(n).copy()
    errs = errs.rename(columns={gold_col: "gold", pred_col: "predicted"})
    errs.insert(1, "model", model_name)
    errs.insert(2, "field", field)
    errs["error_category"] = ""  # To categorize: ambiguous_narrative | label_noise | hallucination | schema_gap
    errs.to_csv(out_csv, index=False)
    return errs


def run_evaluation(
    gold_path: Path = GOLD_DEFAULT,
    baseline_path: Path = BASELINE_DEFAULT,
    llm_path: Path = LLM_DEFAULT,
    results_dir: Path = RESULTS_DIR_DEFAULT,
) -> pd.DataFrame:
    """Evaluate baselines and LLM against 150 human-labelled test records."""
    if not gold_path.exists():
        raise FileNotFoundError(
            f"Human gold labels not found at {gold_path}. "
            "Fill labelling/150_labels_template.csv and save as labelling/my_150_labels.csv."
        )

    gold_df = pd.read_csv(gold_path, dtype=str).fillna("")
    for col in ("cause", "activity", "equipment_normalized", "missing_control"):
        if (gold_df[col].str.strip() == "").any():
            raise ValueError(
                f"Gold file {gold_path} has blank '{col}' labels. Complete all 150 rows first."
            )

    base_df = pd.read_parquet(baseline_path)
    merged = gold_df.merge(base_df, on="record_id", how="left")

    has_llm = llm_path.exists()
    if has_llm:
        llm_df = pd.read_parquet(llm_path).rename(
            columns={
                "cause": "llm_cause",
                "activity": "llm_activity",
                "equipment_normalized": "llm_equipment_normalized",
                "equipment_text": "llm_equipment_text",
                "missing_control": "llm_missing_control",
            }
        )
        merged = merged.merge(
            llm_df[
                [
                    "record_id",
                    "llm_cause",
                    "llm_activity",
                    "llm_equipment_normalized",
                    "llm_equipment_text",
                    "llm_missing_control",
                ]
            ],
            on="record_id",
            how="left",
        )

    results_dir.mkdir(parents=True, exist_ok=True)
    comp_rows: list[dict[str, Any]] = []

    models_to_eval: list[tuple[str, dict[str, str]]] = [
        (
            "Rule Baseline",
            {
                "cause": "rule_cause",
                "activity": "rule_activity",
                "equipment_normalized": "rule_equipment_normalized",
                "missing_control": "rule_missing_control",
            },
        ),
        (
            "TF-IDF + LR (weak labels)",
            {"cause": "tfidf_cause"},
        ),
    ]
    if has_llm:
        models_to_eval.append(
            (
                "Open-Weight LLM",
                {
                    "cause": "llm_cause",
                    "activity": "llm_activity",
                    "equipment_normalized": "llm_equipment_normalized",
                    "missing_control": "llm_missing_control",
                },
            )
        )

    for model_name, col_map in models_to_eval:
        for field, pred_col in col_map.items():
            if field == "equipment_normalized":
                eq_metrics = _evaluate_equipment(merged[field], merged[pred_col])
                comp_rows.append(
                    {
                        "model": model_name,
                        "field": field,
                        "n": len(merged),
                        **eq_metrics,
                    }
                )
            else:
                yt = merged[field].str.strip().str.lower()
                yp = merged[pred_col].fillna("other_unclear").str.strip().str.lower()
                comp_rows.append(
                    {
                        "model": model_name,
                        "field": field,
                        "n": len(merged),
                        "accuracy": round(float(accuracy_score(yt, yp)), 4),
                        "macro_f1": round(
                            float(f1_score(yt, yp, average="macro", zero_division=0)), 4
                        ),
                        "mean_jaccard": np.nan,
                    }
                )

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(results_dir / "comparison_table.csv", index=False)
    _plot_comparison_chart(comp_df, results_dir / "comparison_chart.png")

    # Detailed per-class report & confusion matrix for `cause`
    cause_labels = list(CAUSE_VALUES)
    target_col = "llm_cause" if has_llm else "tfidf_cause"
    target_name = "Open-Weight LLM" if has_llm else "TF-IDF + LR"

    yt_cause = merged["cause"].str.strip().str.lower()
    yp_cause = merged[target_col].fillna("other_unclear").str.strip().str.lower()
    report = classification_report(
        yt_cause, yp_cause, labels=cause_labels, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(results_dir / "cause_per_class.csv")

    cm = confusion_matrix(yt_cause, yp_cause, labels=cause_labels)
    pd.DataFrame(cm, index=cause_labels, columns=cause_labels).to_csv(
        results_dir / "cause_confusion_matrix.csv"
    )
    _plot_confusion_matrix(
        yt_cause,
        yp_cause,
        cause_labels,
        title=f"Cause Confusion Matrix ({target_name}, n={len(merged)})",
        out_path=results_dir / "cause_confusion_matrix.png",
    )

    # Error analysis exports (10 baseline + 10 LLM)
    _export_error_samples(
        merged,
        pred_col="tfidf_cause",
        gold_col="cause",
        model_name="TF-IDF + LR",
        field="cause",
        out_csv=results_dir / "error_analysis_baseline.csv",
        n=10,
    )
    if has_llm:
        _export_error_samples(
            merged,
            pred_col="llm_cause",
            gold_col="cause",
            model_name="Open-Weight LLM",
            field="cause",
            out_csv=results_dir / "error_analysis_llm.csv",
            n=10,
        )

    return comp_df


def run_consistency_check(
    gold_path: Path = GOLD_DEFAULT,
    llm_path: Path = LLM_DEFAULT,
    test_coded_path: Path = TEST_CODED_GUARDED_PATH,
    results_dir: Path = RESULTS_DIR_DEFAULT,
    confirm_finished: bool = False,
) -> dict[str, Any]:
    """FINAL CONSISTENCY CHECK ONLY: compare human & LLM fields vs OSHA coded fields."""
    if not confirm_finished:
        raise RuntimeError(
            "GUARD TRIGGERED: test_coded.csv must ONLY be loaded after the entire system "
            "is finished. Pass --confirm-system-finished alongside --consistency-check."
        )
    if not test_coded_path.exists():
        raise FileNotFoundError(f"Coded test file not found: {test_coded_path}")

    coded = pd.read_csv(test_coded_path, dtype=str).fillna("")
    coded["coded_cause_mapped"] = coded["Event type"].map(
        lambda v: EVENT_TYPE_TO_CAUSE_WEAK.get(str(v).strip(), "other_unclear")
    )

    merged = coded.copy()
    summary: dict[str, Any] = {"n_test": len(coded)}

    if gold_path.exists():
        gold = pd.read_csv(gold_path, dtype=str).fillna("")
        merged = merged.merge(
            gold[["record_id", "cause", "activity", "missing_control"]],
            on="record_id",
            how="left",
        )
        human_vs_coded = float(
            (merged["cause"].str.lower() == merged["coded_cause_mapped"]).mean()
        )
        summary["human_vs_coded_event_type_agreement"] = round(human_vs_coded, 4)

    if llm_path.exists():
        llm = pd.read_parquet(llm_path)
        merged = merged.merge(
            llm[["record_id", "cause", "activity", "missing_control"]].rename(
                columns={
                    "cause": "llm_cause",
                    "activity": "llm_activity",
                    "missing_control": "llm_missing_control",
                }
            ),
            on="record_id",
            how="left",
        )
        llm_vs_coded = float(
            (merged["llm_cause"].str.lower() == merged["coded_cause_mapped"]).mean()
        )
        summary["llm_vs_coded_event_type_agreement"] = round(llm_vs_coded, 4)

        # Electrocution cross-check against Nature of Injury
        elec_nature = merged["Nature of Injury"].str.contains("Electrocution", case=False)
        if elec_nature.any():
            summary["llm_electrocution_recall_on_coded_nature"] = round(
                float((merged.loc[elec_nature, "llm_cause"] == "electrocution").mean()),
                4,
            )

    # Check narrative hospitalization vs Degree of Injury == Nonfatal (highlights coded-field limits)
    nonfatal = merged["Degree of Injury"].str.lower() == "nonfatal"
    if nonfatal.any():
        hosp_in_nonfatal = merged.loc[nonfatal, "mentions_hospital"].str.lower() == "true"
        summary["nonfatal_rows_mentioning_hospital_share"] = round(
            float(hosp_in_nonfatal.mean()), 4
        )

    results_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(results_dir / "consistency_check.csv", index=False)
    (results_dir / "consistency_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate extractors and run final consistency check.")
    parser.add_argument("--gold", type=Path, default=GOLD_DEFAULT)
    parser.add_argument("--baseline", type=Path, default=BASELINE_DEFAULT)
    parser.add_argument("--llm", type=Path, default=LLM_DEFAULT)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR_DEFAULT)
    parser.add_argument("--consistency-check", action="store_true")
    parser.add_argument("--confirm-system-finished", action="store_true")
    args = parser.parse_args()

    if args.consistency_check:
        summary = run_consistency_check(
            gold_path=args.gold,
            llm_path=args.llm,
            results_dir=args.results_dir,
            confirm_finished=args.confirm_system_finished,
        )
        print(json.dumps(summary, indent=2))
    else:
        comp_df = run_evaluation(
            gold_path=args.gold,
            baseline_path=args.baseline,
            llm_path=args.llm,
            results_dir=args.results_dir,
        )
        print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
