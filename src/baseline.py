"""Baseline extractors: (1) Regex/keyword rules and (2) TF-IDF + Logistic Regression.

The TF-IDF + Logistic Regression baseline predicts `cause` using weak labels
derived strictly from `dev_pool.parquet`'s OSHA `Event type` column via an
explicit documented mapping table. Test IDs are strictly excluded from training.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

from src.split import assert_no_test_leakage

DEV_POOL_DEFAULT = Path("data/processed/dev_pool.parquet")
TEST_TEXT_DEFAULT = Path("data/processed/test_text.csv")
TEST_IDS_DEFAULT = Path("data/processed/test_ids.json")
OUT_PREDS_DEFAULT = Path("data/processed/baseline_predictions.parquet")
OUT_META_DEFAULT = Path("data/processed/baseline_meta.json")
MODEL_DEFAULT = Path("data/processed/tfidf_cause_model.pkl")

# Explicit weak-label mapping from OSHA `Event type` -> canonical `cause`
# Note: OSHA `Event type` does not distinguish road/site vehicle incidents from
# struck-by/caught-in, nor fire/heat from "Other", so these labels are noisy
# weak supervision rather than gold ground truth.
EVENT_TYPE_TO_CAUSE_WEAK: dict[str, str] = {
    "Fall (from elevation)": "fall_from_height",
    "Fall (same level)": "fall_same_level",
    "Struck-by": "struck_by",
    "Caught in or between": "caught_in_between",
    "Shock": "electrocution",
    "Inhalation": "exposure_harmful_substance_env",
    "Ingestion": "exposure_harmful_substance_env",
    "Absorption": "exposure_harmful_substance_env",
    "Rep. Motion/pressure": "overexertion_ergonomic",
    "Struck against": "other_unclear",
    "Card-vascular/resp. fail.": "other_unclear",
    "Bite/sting/scratch": "other_unclear",
    "Rubbed/abraded": "other_unclear",
    "Other": "other_unclear",
    "": "other_unclear",
}

# Ordered regex rules (higher priority patterns checked first)
CAUSE_RULES: list[tuple[str, str]] = [
    ("electrocution", r"\b(electrocut\w*|electric shock|power\s?line|high[- ]voltage|arc flash|energized|live wire)\b"),
    ("caught_in_between", r"\b(trench\w* collaps\w*|cave[- ]?in|engulf\w*|crushed between|caught in|caught between|pinch point|entangl\w*|pinned between)\b"),
    ("vehicle_traffic_incident", r"\b(backed over|backing up|dump truck|hit by a (car|truck|vehicle)|struck by a (car|truck|vehicle)|rollover|rolled over|traffic|motor vehicle|highway work zone|flagger)\b"),
    ("fall_from_height", r"\b(fell\s+(?:approx\w*\s+)?\d+|fell from|fell off|fell through|fall from|roof|ladder|scaffold|skylight|elevated platform|scissor lift|aerial lift|boom lift|opening)\b"),
    ("fall_same_level", r"\b(slipped on|tripped over|tripped and fell|same level|wet floor|uneven surface)\b"),
    ("exposure_harmful_substance_env", r"\b(heat stroke|heat exhaustion|hyperthermia|carbon monoxide|hydrogen sulfide|toxic|fumes|vapor|chemical burn|flash fire|explosion|exploded|smoke inhalation|confined space|oxygen[- ]deficient)\b"),
    ("overexertion_ergonomic", r"\b(overexertion|lifting|pulled a muscle|hernia|sprain|strain)\b"),
    ("struck_by", r"\b(struck by|hit by|fell on|falling object|flying debris|shattered|blade|beam fell|load fell|dropped on|collapsing wall)\b"),
]

ACTIVITY_RULES: list[tuple[str, str]] = [
    ("roofing", r"\b(roof|roofer|roofing|shingle|skylight|gutter|flashing)\b"),
    ("excavation_trenching", r"\b(trench|excavat\w*|backfill\w*|ditch|digging|sewer pipe|water main)\b"),
    ("scaffolding_shuttering", r"\b(scaffold\w*|shuttering|formwork|falsework|scissor lift|aerial lift)\b"),
    ("steel_erection", r"\b(steel erection|ironworker|structural steel|rebar|girder|joist)\b"),
    ("electrical_work", r"\b(electrician|electrical panel|switchgear|breaker|wiring|conduit|transformer|power\s?line)\b"),
    ("demolition", r"\b(demolit\w*|demolish\w*|tearing down|dismantl\w*|wrecking)\b"),
    ("crane_lifting", r"\b(crane|rigging|hoist|sling|spreader bar|derrick)\b"),
    ("vehicle_operation", r"\b(dump truck|driving|backing up|paving|grader|roller|flagger|traffic control|highway)\b"),
    ("painting_finishing", r"\b(paint\w*|stucco|drywall|plaster|siding|caulk\w*|flooring)\b"),
    ("material_handling", r"\b(forklift|loading|unloading|pallet|carrying|stacking|moving material|warehouse)\b"),
    ("machinery_equipment_operation", r"\b(power press|table saw|lathe|conveyor|mixer|router|machine|unjam|clearing a jam|sawmill)\b"),
]

EQUIPMENT_RULES: list[tuple[str, str]] = [
    ("ladder", r"\b(ladder|stepladder)\b"),
    ("scaffold_platform", r"\b(scaffold\w*|scissor lift|aerial lift|boom lift|man lift|work platform)\b"),
    ("crane_hoist", r"\b(crane|hoist|derrick|winch)\b"),
    ("forklift_loader", r"\b(forklift|powered industrial truck|skid[- ]?steer|front[- ]end loader|bobcat)\b"),
    ("excavator_trencher", r"\b(excavator|backhoe|trencher|bulldozer)\b"),
    ("truck_vehicle", r"\b(dump truck|truck|trailer|tractor|van|pickup|paver|roller|car|vehicle)\b"),
    ("power_tool_saw", r"\b(table saw|circular saw|chainsaw|chain saw|grinder|drill|nail gun|cut-off saw|saw)\b"),
    ("industrial_machine_press", r"\b(power press|press|conveyor|router|mixer|lathe|auger|compactor|baler)\b"),
    ("electrical_line_panel", r"\b(power\s?line|overhead line|panel|switchgear|breaker|transformer|conductor|wiring)\b"),
    ("roof_opening_edge", r"\b(roof|skylight|floor opening|roof edge|eave)\b"),
    ("formwork_shoring", r"\b(formwork|shuttering|shoring|trench box|trench shield)\b"),
    ("welding_torch", r"\b(welding|welder|torch|oxyacetylene)\b"),
    ("ppe_harness", r"\b(harness|lanyard|respirator|hard hat)\b"),
]

MISSING_CONTROL_RULES: list[tuple[str, str]] = [
    ("trench_shoring", r"\b(trench\w* collaps\w*|cave[- ]?in|unshored|shoring|trench box)\b"),
    ("insulation_deenergising", r"\b(power\s?line|high[- ]voltage|energized|live wire|electric shock|electrocut\w*|arc flash)\b"),
    ("lockout_tagout", r"\b(clearing a jam|unjam|servicing|repairing|cleaning a|lockout|tagout|unexpectedly actuated|powered on)\b"),
    ("machine_guarding", r"\b(point of operation|power press|table saw|unguarded|guard was|missing guard|blade|nip point)\b"),
    ("guardrail_fall_arrest", r"\b(roof|scaffold|ladder|skylight|floor opening|fall protection|harness|guardrail|fell \d+)\b"),
    ("signaller_spotter", r"\b(backing up|backed over|reversing|spotter|flagger|blind spot)\b"),
    ("barricade_exclusion_zone", r"\b(suspended load|swing radius|exclusion zone|under the load|barricade)\b"),
    ("ppe", r"\b(respirator|eye protection|goggles|face shield|gloves|hard hat)\b"),
    ("inspection_maintenance", r"\b(snapped|broke|defective|malfunction|corroded|faulty brake)\b"),
    ("training_supervision", r"\b(heat stroke|heat exhaustion|being trained|inexperienced|no training)\b"),
]


def _first_match(text: str, rules: list[tuple[str, str]], default: str) -> str:
    for label, pattern in rules:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return label
    return default


def predict_rule_row(narrative: str) -> dict[str, str]:
    """Apply keyword/regex baseline rules to a single narrative."""
    cause = _first_match(narrative, CAUSE_RULES, "other_unclear")
    activity = _first_match(narrative, ACTIVITY_RULES, "other")

    eq_tags: list[str] = []
    eq_phrases: list[str] = []
    for tag, pattern in EQUIPMENT_RULES:
        m = re.search(pattern, narrative, flags=re.IGNORECASE)
        if m:
            eq_tags.append(tag)
            eq_phrases.append(m.group(0).lower())
        if len(eq_tags) >= 3:
            break

    if not eq_tags:
        eq_tags = ["none"]
        eq_text = "none"
    else:
        eq_text = ", ".join(dict.fromkeys(eq_phrases))

    missing_control = _first_match(narrative, MISSING_CONTROL_RULES, "not_determinable")
    return {
        "rule_cause": cause,
        "rule_activity": activity,
        "rule_equipment_normalized": ",".join(eq_tags),
        "rule_equipment_text": eq_text,
        "rule_missing_control": missing_control,
    }


def build_tfidf_cause_pipeline() -> Pipeline:
    """Create word + char n-gram TF-IDF + LogisticRegression classifier."""
    features = FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=25000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=5,
                    max_features=25000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    clf = LogisticRegression(
        C=2.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    return Pipeline([("features", features), ("clf", clf)])


def run_baselines(
    dev_pool_path: Path = DEV_POOL_DEFAULT,
    test_text_path: Path = TEST_TEXT_DEFAULT,
    test_ids_path: Path = TEST_IDS_DEFAULT,
    out_preds_path: Path = OUT_PREDS_DEFAULT,
    out_meta_path: Path = OUT_META_DEFAULT,
    model_path: Path = MODEL_DEFAULT,
) -> dict[str, Any]:
    """Train TF-IDF baseline on dev weak labels and run both baselines on dev + test."""
    dev_df = pd.read_parquet(dev_pool_path)
    test_df = pd.read_csv(test_text_path, dtype=str)

    test_ids = json.loads(test_ids_path.read_text(encoding="utf-8"))["test_ids"]
    assert_no_test_leakage(dev_df["record_id"], test_ids, "TF-IDF baseline training")

    # Map weak Event type labels on dev_pool ONLY
    y_weak = dev_df["Event type"].map(
        lambda val: EVENT_TYPE_TO_CAUSE_WEAK.get(str(val).strip(), "other_unclear")
    )

    pipeline = build_tfidf_cause_pipeline()

    # 5-fold CV on dev weak labels (clearly reported as weak-label CV, NOT test eval)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_preds = cross_val_predict(pipeline, dev_df["narrative"], y_weak, cv=cv)
    weak_cv_acc = float(accuracy_score(y_weak, cv_preds))
    weak_cv_f1 = float(f1_score(y_weak, cv_preds, average="macro", zero_division=0))

    # Fit on full dev_pool weak labels
    pipeline.fit(dev_df["narrative"], y_weak)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as fh:
        pickle.dump(pipeline, fh)

    # Combine dev + test narratives (WITHOUT reading test_coded.csv)
    dev_sub = dev_df[["record_id", "narrative"]].copy()
    dev_sub["split"] = "dev"
    test_sub = test_df[["record_id", "narrative"]].copy()
    test_sub["split"] = "test"
    all_df = pd.concat([dev_sub, test_sub], ignore_index=True)

    # 1. Rule baseline predictions
    rule_records = [predict_rule_row(text) for text in all_df["narrative"]]
    rule_df = pd.DataFrame(rule_records)

    # 2. TF-IDF + LR weak-label predictions + confidence
    tfidf_preds = pipeline.predict(all_df["narrative"])
    tfidf_probs = pipeline.predict_proba(all_df["narrative"]).max(axis=1)

    out_df = pd.concat(
        [
            all_df[["record_id", "split"]],
            rule_df,
            pd.DataFrame(
                {
                    "tfidf_cause": tfidf_preds,
                    "tfidf_cause_conf": np.round(tfidf_probs, 4),
                }
            ),
        ],
        axis=1,
    )
    out_preds_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_preds_path, index=False)

    meta = {
        "dev_pool_rows": len(dev_df),
        "test_rows": len(test_df),
        "weak_label_source": "dev_pool['Event type'] -> EVENT_TYPE_TO_CAUSE_WEAK",
        "weak_label_class_counts": y_weak.value_counts().to_dict(),
        "weak_label_5fold_cv_accuracy": round(weak_cv_acc, 4),
        "weak_label_5fold_cv_macro_f1": round(weak_cv_f1, 4),
        "model_path": str(model_path),
    }
    out_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and run rule + TF-IDF baselines.")
    parser.add_argument("--dev-pool", type=Path, default=DEV_POOL_DEFAULT)
    parser.add_argument("--test-text", type=Path, default=TEST_TEXT_DEFAULT)
    parser.add_argument("--test-ids", type=Path, default=TEST_IDS_DEFAULT)
    parser.add_argument("--out-preds", type=Path, default=OUT_PREDS_DEFAULT)
    parser.add_argument("--out-meta", type=Path, default=OUT_META_DEFAULT)
    args = parser.parse_args()

    meta = run_baselines(
        dev_pool_path=args.dev_pool,
        test_text_path=args.test_text,
        test_ids_path=args.test_ids,
        out_preds_path=args.out_preds,
        out_meta_path=args.out_meta,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
