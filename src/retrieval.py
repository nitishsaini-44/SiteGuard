"""Hybrid retrieval engine (BM25 + local sentence embeddings) with leakage guards.

Supports:
- mode='eval': indexes ONLY dev_pool.parquet (strictly asserts zero test IDs)
- mode='demo': indexes cleaned_all.parquet (dev + test) for the final user demo

Caches precomputed dense embeddings on disk for fast startup and query latency.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.split import assert_no_test_leakage

DEV_POOL_DEFAULT = Path("data/processed/dev_pool.parquet")
CLEANED_DEFAULT = Path("data/processed/cleaned_all.parquet")
TEST_IDS_DEFAULT = Path("data/processed/test_ids.json")
EXTRACTED_DEFAULT = Path("data/processed/extracted.parquet")
BASELINE_DEFAULT = Path("data/processed/baseline_predictions.parquet")
INDEX_DIR_DEFAULT = Path("data/processed/retrieval_index")

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25."""
    return TOKEN_RE.findall(text.lower())


def _load_structured_tags(
    extracted_path: Path = EXTRACTED_DEFAULT,
    baseline_path: Path = BASELINE_DEFAULT,
) -> pd.DataFrame:
    """Load extracted fields (LLM preferred; falls back to rule/TF-IDF tags if needed)."""
    if extracted_path.exists():
        df = pd.read_parquet(extracted_path)
        return df[
            [
                "record_id",
                "cause",
                "activity",
                "equipment_normalized",
                "equipment_text",
                "missing_control",
            ]
        ].copy()
    if baseline_path.exists():
        df = pd.read_parquet(baseline_path)
        return df[
            [
                "record_id",
                "tfidf_cause",
                "rule_activity",
                "rule_equipment_normalized",
                "rule_equipment_text",
                "rule_missing_control",
            ]
        ].rename(
            columns={
                "tfidf_cause": "cause",
                "rule_activity": "activity",
                "rule_equipment_normalized": "equipment_normalized",
                "rule_equipment_text": "equipment_text",
                "rule_missing_control": "missing_control",
            }
        )
    raise FileNotFoundError("Neither extracted.parquet nor baseline_predictions.parquet found.")


class HybridAccidentRetriever:
    """BM25 + dense cosine hybrid retriever over OSHA accident records."""

    def __init__(
        self,
        records_df: pd.DataFrame,
        embeddings: np.ndarray,
        embed_model_name: str = EMBED_MODEL_NAME,
    ) -> None:
        self.records_df = records_df.reset_index(drop=True)
        self.embeddings = embeddings.astype(np.float32)
        self.embed_model_name = embed_model_name
        self._model: SentenceTransformer | None = None

        corpus_tokens = [tokenize(t) for t in self.records_df["search_text"].tolist()]
        self.bm25 = BM25Okapi(corpus_tokens)

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.embed_model_name)
        return self._model

    @classmethod
    def build_or_load(
        cls,
        mode: str = "eval",
        index_dir: Path = INDEX_DIR_DEFAULT,
        embed_model_name: str = EMBED_MODEL_NAME,
        force_rebuild: bool = False,
    ) -> "HybridAccidentRetriever":
        """Build or load cached hybrid retrieval index for 'eval' (dev-only) or 'demo'."""
        if mode not in {"eval", "demo"}:
            raise ValueError("mode must be 'eval' or 'demo'")

        index_dir.mkdir(parents=True, exist_ok=True)
        meta_path = index_dir / f"{mode}_records.parquet"
        emb_path = index_dir / f"{mode}_embeddings.npy"

        if mode == "eval":
            base_df = pd.read_parquet(DEV_POOL_DEFAULT)
            test_ids = json.loads(TEST_IDS_DEFAULT.read_text(encoding="utf-8"))["test_ids"]
            assert_no_test_leakage(base_df["record_id"], test_ids, "Task 4 eval retrieval index")
        else:
            base_df = pd.read_parquet(CLEANED_DEFAULT)

        tags_df = _load_structured_tags()
        cols_keep = [
            "record_id",
            "event_date_iso",
            "Degree of Injury",
            "is_fatal",
            "is_construction_coded",
            "narrative",
        ]
        merged = base_df[cols_keep].merge(tags_df, on="record_id", how="left").fillna("")
        merged["search_text"] = (
            merged["activity"].astype(str)
            + " | "
            + merged["cause"].astype(str)
            + " | "
            + merged["equipment_text"].astype(str)
            + " | "
            + merged["narrative"].astype(str)
        )

        if not force_rebuild and meta_path.exists() and emb_path.exists():
            cached_df = pd.read_parquet(meta_path)
            cached_emb = np.load(emb_path)
            if len(cached_df) == len(merged) and (
                cached_df["record_id"].tolist() == merged["record_id"].tolist()
            ):
                # Refresh tags in case LLM extraction was added after initial baseline index
                merged.to_parquet(meta_path, index=False)
                return cls(merged, cached_emb, embed_model_name=embed_model_name)

        model = SentenceTransformer(embed_model_name)
        embeddings = model.encode(
            merged["narrative"].tolist(),
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)

        merged.to_parquet(meta_path, index=False)
        np.save(emb_path, embeddings)
        instance = cls(merged, embeddings, embed_model_name=embed_model_name)
        instance._model = model
        return instance

    def search(
        self,
        query: str,
        top_k: int = 3,
        activity_filter: str | None = None,
        alpha: float = 0.65,
    ) -> list[dict[str, Any]]:
        """Retrieve top_k similar past accidents with raw & fused similarity scores."""
        q_clean = query.strip()
        if not q_clean:
            return []

        q_tokens = tokenize(q_clean)
        bm25_raw = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float32)

        # BGE queries benefit from standard query prefix
        q_emb = self.model.encode(
            [f"Represent this sentence for searching relevant passages: {q_clean}"],
            normalize_embeddings=True,
        )[0]
        dense_raw = np.asarray(self.embeddings @ q_emb, dtype=np.float32)

        if activity_filter and activity_filter != "all":
            mask = (self.records_df["activity"] == activity_filter).to_numpy()
            if not mask.any():
                mask = np.ones(len(self.records_df), dtype=bool)
        else:
            mask = np.ones(len(self.records_df), dtype=bool)

        bm25_masked = np.where(mask, bm25_raw, -1.0)
        dense_masked = np.where(mask, dense_raw, -1.0)

        # Normalize positive BM25 scores relative to max (0 if no token overlap)
        bm25_pos = np.maximum(bm25_masked, 0.0)
        bm25_max = float(bm25_pos.max()) if bm25_pos.max() > 0 else 1.0
        bm25_norm = bm25_pos / bm25_max

        # Cosine similarity clipped to [0, 1] without min-max inflation
        dense_clipped = np.clip(dense_masked, 0.0, 1.0)
        fused = alpha * dense_clipped + (1.0 - alpha) * bm25_norm
        fused = np.where(mask, fused, -1.0)

        top_idx = np.argsort(fused)[::-1][:top_k]
        results: list[dict[str, Any]] = []
        for idx in top_idx:
            if fused[idx] < 0:
                continue
            row = self.records_df.iloc[int(idx)]
            results.append(
                {
                    "record_id": row["record_id"],
                    "event_date": row["event_date_iso"],
                    "degree_of_injury": row["Degree of Injury"],
                    "is_fatal": bool(row["is_fatal"]),
                    "cause": row["cause"],
                    "activity": row["activity"],
                    "equipment_normalized": row["equipment_normalized"],
                    "equipment_text": row["equipment_text"],
                    "missing_control": row["missing_control"],
                    "narrative": row["narrative"],
                    "dense_score": round(float(dense_raw[idx]), 4),
                    "bm25_score": round(float(bm25_raw[idx]), 4),
                    "hybrid_score": round(float(fused[idx]), 4),
                }
            )
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and query hybrid accident retrieval index.")
    parser.add_argument("--mode", choices=["eval", "demo"], default="eval")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--query", default="Shuttering for a bridge pier at 8 m height with a crane working nearby")
    parser.add_argument("--activity", default=None)
    args = parser.parse_args()

    retriever = HybridAccidentRetriever.build_or_load(
        mode=args.mode, force_rebuild=args.rebuild
    )
    hits = retriever.search(args.query, top_k=3, activity_filter=args.activity)
    print(json.dumps(hits, indent=2))


if __name__ == "__main__":
    main()
