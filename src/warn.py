"""Task 4: Grounded pre-task safety warning generator + citation verifier + CLI.

Retrieves the top 3 similar past OSHA accidents via HybridAccidentRetriever,
refuses cleanly when similarity is below threshold ('No close matches found'),
formats verbatim quotes + controls from retrieved records, and runs a strict
verifier that drops any ungrounded sentence or fabricated quote/citation.

CLI:
    python -m src.warn "Shuttering for a bridge pier at 8 m height with a crane working nearby"
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import requests

from src.retrieval import HybridAccidentRetriever

CONTROL_DISPLAY: dict[str, str] = {
    "guardrail_fall_arrest": "Install guardrails, hole covers, or personal fall arrest harness & tie-off",
    "trench_shoring": "Use trench box/shielding, hydraulic shoring, or proper sloping/benching",
    "lockout_tagout": "Apply Lockout/Tagout (LOTO) and block stored energy before servicing or clearing jams",
    "insulation_deenergising": "De-energize lines/circuits, maintain minimum clearance, or use insulated barriers",
    "machine_guarding": "Ensure point-of-operation and blade guards are installed and functional",
    "ppe": "Enforce task-specific PPE (eye/face shield, respirator, hard hat, gloves)",
    "barricade_exclusion_zone": "Establish barricaded exclusion zones away from suspended loads and swing radii",
    "signaller_spotter": "Assign a dedicated spotter/flagger and verify backup alarms before reversing",
    "training_supervision": "Verify task-specific training, competent-person supervision, and heat/work-practice plans",
    "inspection_maintenance": "Conduct pre-use inspection of rigging, planks, ladders, and equipment brakes",
    "other": "Enforce hazard-specific controls (e.g., gas testing, hot-work permit, load securing)",
    "not_determinable": "Control not determinable from narrative alone — inspect site hazards before start",
}

# Thresholds calibrated on dev-pool BGE-small cosine similarity so out-of-domain
# queries refuse cleanly instead of guessing from coincidental keyword overlap.
DEFAULT_MIN_DENSE = 0.59

RECORD_ID_RE = re.compile(r"OSHA-\d+")
QUOTE_RE = re.compile(r'"([^"]{10,})"')


def pick_verbatim_quote(narrative: str, query: str, max_chars: int = 240) -> str:
    """Select the most query-relevant verbatim substring from narrative."""
    # Avoid splitting inside abbreviations like a.m. / p.m. / No.
    sentences = re.split(r"(?<!\ba\.m)(?<!\bp\.m)(?<=[.!?])\s+(?=[A-Z0-9])", narrative.strip())
    q_words = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2}

    best_sent = sentences[0] if sentences else narrative
    best_overlap = -1
    for sent in sentences:
        s_words = set(re.findall(r"[a-z0-9]+", sent.lower()))
        overlap = len(q_words & s_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_sent = sent

    best_sent = best_sent.strip()
    if len(best_sent) <= max_chars:
        return best_sent
    # Truncate cleanly at word boundary while preserving exact prefix substring
    cut = best_sent[:max_chars].rsplit(" ", 1)[0]
    return cut if cut in narrative else best_sent[:max_chars]


def _split_statements(text: str) -> list[str]:
    """Split warning text into statements without breaking inside double quotes or a.m./p.m."""
    statements: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        buf: list[str] = []
        in_quotes = False
        n = len(line)
        for i, ch in enumerate(line):
            if ch == '"':
                in_quotes = not in_quotes
            buf.append(ch)
            if not in_quotes and ch in ".!?" and i + 1 < n and line[i + 1].isspace():
                tail = "".join(buf[-5:]).lower()
                if tail.endswith(("a.m.", "p.m.")):
                    continue
                stmt = "".join(buf).strip()
                if stmt:
                    statements.append(stmt)
                buf = []
        rem = "".join(buf).strip()
        if rem:
            statements.append(rem)
    return statements


def verify_warning_output(
    warning_text: str,
    retrieved_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify every sentence in warning_text against retrieved_records.

    Rules enforced per sentence:
    1. Must cite at least one valid record_id from retrieved_records.
    2. Must not cite any record_id outside retrieved_records.
    3. Every double-quoted span (>= 10 chars) must be an exact substring of at
       least one cited record's narrative.
    4. If the sentence mentions a control phrase, at least one cited record's
       missing_control or narrative must support it.
    Sentences failing any rule are dropped and recorded in `dropped_sentences`.
    """
    by_id = {rec["record_id"]: rec for rec in retrieved_records}
    sentences = _split_statements(warning_text)

    kept: list[str] = []
    dropped: list[dict[str, str]] = []

    for sent in sentences:
        cited_ids = RECORD_ID_RE.findall(sent)
        if not cited_ids:
            dropped.append({"sentence": sent, "reason": "missing_record_id_citation"})
            continue

        unknown_ids = [rid for rid in cited_ids if rid not in by_id]
        if unknown_ids:
            dropped.append(
                {"sentence": sent, "reason": f"hallucinated_record_id:{','.join(unknown_ids)}"}
            )
            continue

        quotes = QUOTE_RE.findall(sent)
        bad_quote = False
        for q in quotes:
            if not any(q in by_id[rid]["narrative"] for rid in cited_ids):
                dropped.append({"sentence": sent, "reason": "quote_not_verbatim_substring"})
                bad_quote = True
                break
        if bad_quote:
            continue

        # Check control mention grounding if a known control enum key appears as a whole word
        sent_lower = sent.lower()
        unsupported_control = False
        for ctrl_key in CONTROL_DISPLAY:
            if ctrl_key in {"other", "not_determinable"}:
                continue
            if re.search(rf"\b{re.escape(ctrl_key)}\b", sent_lower):
                if not any(by_id[rid].get("missing_control") == ctrl_key for rid in cited_ids):
                    dropped.append(
                        {"sentence": sent, "reason": f"unsupported_control:{ctrl_key}"}
                    )
                    unsupported_control = True
                    break
        if unsupported_control:
            continue

        kept.append(sent)

    return {
        "verified_text": "\n".join(kept),
        "kept_count": len(kept),
        "dropped_count": len(dropped),
        "dropped_sentences": dropped,
    }


DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def load_env_file(env_path: Path | None = None) -> None:
    """Load key=value pairs from a .env file into os.environ without overwriting."""
    target = env_path if env_path is not None else DEFAULT_ENV_PATH
    if not target.exists():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and not os.environ.get(key, "").strip():
            os.environ[key] = value


def _build_briefing_prompt(query: str, hits: list[dict[str, Any]]) -> str:
    """Build strict grounding prompt from ONLY the 3 retrieved OSHA records."""
    context_blocks = []
    for rec in hits:
        context_blocks.append(
            f"Record {rec['record_id']} (Date: {rec['event_date']}, Injury: {rec['degree_of_injury']}, "
            f"Cause: {rec['cause']}, MissingControl: {rec['missing_control']}):\n"
            f"Narrative: {rec['narrative']}"
        )
    return (
        f"Planned site task: {query}\n\n"
        "Write a concise pre-task safety briefing (3-4 bullet lines, one per relevant record) using ONLY the 3 OSHA records below. "
        "Start EVERY line with the cited record ID like [OSHA-123456]. Any text inside double quotes "
        "\"...\" MUST be an exact verbatim substring copied from that record's narrative. Mention the "
        "exact missing_control key (e.g. insulation_deenergising) and practical site precaution for each cited record.\n\n"
        + "\n\n".join(context_blocks)
    )


def _synthesize_groq_brief(
    query: str,
    hits: list[dict[str, Any]],
    model: str = DEFAULT_GROQ_MODEL,
    api_key: str | None = None,
) -> str:
    """Synthesize grounded warning via Groq OpenAI-compatible API for open-weight models."""
    load_env_file()
    key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add GROQ_API_KEY=... to the .env file in the project root."
        )
    prompt = _build_briefing_prompt(query, hits)
    resp = requests.post(
        GROQ_CHAT_URL,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a construction safety officer. Only state facts directly supported "
                        "by the provided OSHA records and cite record IDs in every sentence."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 1500,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _synthesize_ollama_brief(
    query: str,
    hits: list[dict[str, Any]],
    model: str = "qwen2.5:7b-instruct",
    ollama_host: str = "http://localhost:11434",
) -> str:
    """Use local Ollama LLM strictly on the 3 retrieved records to write warnings."""
    prompt = _build_briefing_prompt(query, hits)
    resp = requests.post(
        f"{ollama_host.rstrip('/')}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 320},
        },
        timeout=90,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def generate_warning(
    query: str,
    retriever: HybridAccidentRetriever,
    top_k: int = 3,
    activity_filter: str | None = None,
    min_dense: float = DEFAULT_MIN_DENSE,
    use_llm: bool = False,
    llm_provider: str = "groq",
    llm_model: str = DEFAULT_GROQ_MODEL,
    groq_api_key: str | None = None,
) -> dict[str, Any]:
    """Generate a grounded pre-task warning with verbatim quotes and controls."""
    hits = retriever.search(query=query, top_k=top_k, activity_filter=activity_filter)
    if not hits:
        return {
            "query": query,
            "status": "no_match",
            "message": "No close matches found in past OSHA records for this activity.",
            "matches": [],
            "controls_summary": [],
            "verified_briefing": "",
            "verifier_report": {"kept_count": 0, "dropped_count": 0, "dropped_sentences": []},
        }

    top_dense = max(h["dense_score"] for h in hits)
    top_bm25 = max(h["bm25_score"] for h in hits)
    if top_dense < min_dense:
        return {
            "query": query,
            "status": "no_match",
            "message": (
                f"No close matches found (max semantic similarity={top_dense:.3f} < {min_dense}, "
                f"max BM25={top_bm25:.2f}). Try specifying the construction task or equipment."
            ),
            "matches": [],
            "controls_summary": [],
            "verified_briefing": "",
            "verifier_report": {"kept_count": 0, "dropped_count": 0, "dropped_sentences": []},
        }

    enriched_matches: list[dict[str, Any]] = []
    draft_lines: list[str] = []
    controls_seen: dict[str, list[str]] = {}

    for rec in hits:
        quote = pick_verbatim_quote(rec["narrative"], query)
        ctrl_key = rec.get("missing_control") or "not_determinable"
        ctrl_action = CONTROL_DISPLAY.get(ctrl_key, ctrl_key)
        controls_seen.setdefault(ctrl_key, []).append(rec["record_id"])

        enriched = {
            **rec,
            "quote": quote,
            "control_action": ctrl_action,
        }
        enriched_matches.append(enriched)
        draft_lines.append(
            f"[{rec['record_id']}] ({rec['event_date']}, {rec['degree_of_injury']}) "
            f'"{quote}" — Missing control ({ctrl_key}): {ctrl_action}.'
        )

    if use_llm:
        if llm_provider == "groq":
            raw_brief = _synthesize_groq_brief(
                query, enriched_matches, model=llm_model, api_key=groq_api_key
            )
        elif llm_provider == "ollama":
            raw_brief = _synthesize_ollama_brief(
                query, enriched_matches, model=llm_model
            )
        else:
            raise ValueError(f"Unsupported llm_provider: {llm_provider}")
    else:
        raw_brief = "\n".join(draft_lines)
    verifier_report = verify_warning_output(raw_brief, enriched_matches)

    controls_summary = [
        {
            "missing_control": ctrl,
            "recommended_action": CONTROL_DISPLAY.get(ctrl, ctrl),
            "supporting_record_ids": rids,
        }
        for ctrl, rids in controls_seen.items()
    ]

    return {
        "query": query,
        "status": "ok",
        "message": f"Found {len(enriched_matches)} similar past OSHA incidents.",
        "llm_used": bool(use_llm),
        "llm_model": llm_model if use_llm else None,
        "matches": enriched_matches,
        "controls_summary": controls_summary,
        "verified_briefing": verifier_report["verified_text"],
        "verifier_report": verifier_report,
    }


def format_cli_output(result: dict[str, Any]) -> str:
    """Format warning dictionary for readable terminal output."""
    if result["status"] != "ok":
        return f"PRE-TASK WARNING: {result['message']}"

    lines = [
        f"PRE-TASK WARNING FOR: {result['query']}",
        "=" * 72,
    ]
    if result.get("verified_briefing"):
        lines.append("VERIFIED SAFETY BRIEFING:")
        lines.append(result["verified_briefing"])
        lines.append("-" * 72)

    for i, m in enumerate(result["matches"], 1):
        lines.append(
            f"{i}. [{m['record_id']}] Date: {m['event_date']} | Injury: {m['degree_of_injury']} | "
            f"Cause: {m['cause']} | Score: {m['hybrid_score']:.3f} "
            f"(dense={m['dense_score']:.3f}, bm25={m['bm25_score']:.2f})"
        )
        lines.append(f'   Quote: "{m["quote"]}"')
        lines.append(f"   Control ({m['missing_control']}): {m['control_action']}")

    lines.append("-" * 72)
    lines.append("PREVENTIVE CONTROLS CHECKLIST:")
    for c in result["controls_summary"]:
        lines.append(
            f"- [{c['missing_control']}] {c['recommended_action']} "
            f"(cited: {', '.join(c['supporting_record_ids'])})"
        )
    vr = result["verifier_report"]
    lines.append(
        f"\nGrounding verifier: kept {vr['kept_count']} sentences, dropped {vr['dropped_count']}."
    )
    return "\n".join(lines)


def main() -> None:
    load_env_file()
    parser = argparse.ArgumentParser(description="Pre-task safety warning CLI.")
    parser.add_argument("query", type=str, help="One-sentence planned work activity.")
    parser.add_argument("--mode", choices=["eval", "demo"], default="demo")
    parser.add_argument("--activity", default=None)
    parser.add_argument("--use-llm", action="store_true")
    parser.add_argument("--provider", choices=["groq", "ollama"], default="groq")
    parser.add_argument("--model", default=DEFAULT_GROQ_MODEL)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    retriever = HybridAccidentRetriever.build_or_load(mode=args.mode)
    result = generate_warning(
        query=args.query,
        retriever=retriever,
        activity_filter=args.activity,
        use_llm=args.use_llm,
        llm_provider=args.provider,
        llm_model=args.model,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_cli_output(result))


if __name__ == "__main__":
    main()
