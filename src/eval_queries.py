"""Task 4 Evaluation: Run 20 queries on dev-only index & score manual judgements.

Usage:
1. Generate top-3 predictions for all 20 queries (dev_pool only, zero test leakage):
   python -m src.eval_queries --generate
2. Hand-fill `relevance_0_1_2` (0=irrelevant, 1=partly relevant, 2=relevant)
   in `eval/query_judgements.csv`.
3. Compute precision@3, mean relevance, and refusal accuracy:
   python -m src.eval_queries --score
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.retrieval import HybridAccidentRetriever
from src.warn import generate_warning

QUERIES_DEFAULT = Path("eval/queries.csv")
JUDGEMENTS_DEFAULT = Path("eval/query_judgements.csv")
METRICS_DEFAULT = Path("results/retrieval_eval_metrics.json")


def generate_query_judgements(
    queries_path: Path = QUERIES_DEFAULT,
    out_path: Path = JUDGEMENTS_DEFAULT,
) -> pd.DataFrame:
    """Run 20 queries against the dev-only retrieval index and save judgement sheet."""
    queries_df = pd.read_csv(queries_path)
    retriever = HybridAccidentRetriever.build_or_load(mode="eval")

    rows: list[dict[str, Any]] = []
    for qrow in queries_df.itertuples(index=False):
        res = generate_warning(query=qrow.query, retriever=retriever, top_k=3)
        if res["status"] == "no_match":
            rows.append(
                {
                    "query_id": qrow.query_id,
                    "query": qrow.query,
                    "category": qrow.category,
                    "expected_refusal": str(qrow.expected_refusal).lower() == "true",
                    "system_refused": True,
                    "rank": 0,
                    "record_id": "REFUSED",
                    "event_date": "",
                    "degree_of_injury": "",
                    "cause": "",
                    "missing_control": "",
                    "hybrid_score": 0.0,
                    "dense_score": 0.0,
                    "bm25_score": 0.0,
                    "quote": res["message"],
                    "relevance_0_1_2": "",
                    "notes": "",
                }
            )
            continue

        for rank, match in enumerate(res["matches"], 1):
            rows.append(
                {
                    "query_id": qrow.query_id,
                    "query": qrow.query,
                    "category": qrow.category,
                    "expected_refusal": str(qrow.expected_refusal).lower() == "true",
                    "system_refused": False,
                    "rank": rank,
                    "record_id": match["record_id"],
                    "event_date": match["event_date"],
                    "degree_of_injury": match["degree_of_injury"],
                    "cause": match["cause"],
                    "missing_control": match["missing_control"],
                    "hybrid_score": match["hybrid_score"],
                    "dense_score": match["dense_score"],
                    "bm25_score": match["bm25_score"],
                    "quote": match["quote"],
                    "relevance_0_1_2": "",
                    "notes": "",
                }
            )

    out_df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    return out_df


def score_query_judgements(
    judgements_path: Path = JUDGEMENTS_DEFAULT,
    out_metrics_path: Path = METRICS_DEFAULT,
) -> dict[str, Any]:
    """Compute precision@3 (>=1 and ==2), mean relevance, and refusal metrics."""
    df = pd.read_csv(judgements_path, dtype=str).fillna("")
    non_refused = df.loc[df["system_refused"].str.lower() != "true"].copy()
    if (non_refused["relevance_0_1_2"].str.strip() == "").any():
        raise ValueError(
            f"{judgements_path} still has blank relevance_0_1_2 scores on retrieved rows. "
            "Fill in 0, 1, or 2 by hand first."
        )

    non_refused["rel"] = non_refused["relevance_0_1_2"].astype(float)
    precision_at_3_strict = float((non_refused["rel"] == 2).mean()) if len(non_refused) else 0.0
    precision_at_3_lenient = float((non_refused["rel"] >= 1).mean()) if len(non_refused) else 0.0
    mean_rel = float(non_refused["rel"].mean()) if len(non_refused) else 0.0

    q_level = df.groupby("query_id", as_index=False).agg(
        expected_refusal=("expected_refusal", lambda s: s.iloc[0].lower() == "true"),
        system_refused=("system_refused", lambda s: s.iloc[0].lower() == "true"),
    )
    refusal_acc = float((q_level["expected_refusal"] == q_level["system_refused"]).mean())
    expected_ref = q_level.loc[q_level["expected_refusal"]]
    refusal_recall = (
        float(expected_ref["system_refused"].mean()) if len(expected_ref) else 0.0
    )

    metrics = {
        "n_queries": int(len(q_level)),
        "n_non_refused_queries": int((~q_level["system_refused"]).sum()),
        "n_refused_queries": int(q_level["system_refused"].sum()),
        "precision_at_3_relevant_only_eq2": round(precision_at_3_strict, 4),
        "precision_at_3_partly_or_relevant_ge1": round(precision_at_3_lenient, 4),
        "mean_relevance_0_to_2": round(mean_rel, 4),
        "refusal_accuracy_overall": round(refusal_acc, 4),
        "out_of_domain_refusal_recall": round(refusal_recall, 4),
    }
    out_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    out_metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or score 20-query retrieval evaluation.")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--queries", type=Path, default=QUERIES_DEFAULT)
    parser.add_argument("--judgements", type=Path, default=JUDGEMENTS_DEFAULT)
    args = parser.parse_args()

    if args.generate:
        df = generate_query_judgements(queries_path=args.queries, out_path=args.judgements)
        summary = df.groupby("query_id").first()[["category", "expected_refusal", "system_refused", "dense_score", "bm25_score"]]
        print(summary.to_string())
        print(f"\nSaved {len(df)} rows to {args.judgements}")
    elif args.score:
        metrics = score_query_judgements(judgements_path=args.judgements)
        print(json.dumps(metrics, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
