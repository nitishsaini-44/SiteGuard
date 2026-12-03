"""Hugging Face Spaces entry point (Gradio SDK, free CPU Basic 16 GB RAM).

Reuses the exact backend logic from src/retrieval.py and src/warn.py.
For local FastAPI + SiteGuard HTML console, continue using:
    python -m uvicorn src.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import gradio as gr

try:
    import spaces
except ImportError:
    class _NoOpSpaces:
        @staticmethod
        def GPU(fn=None, **_kwargs):
            if fn is not None:
                return fn
            return lambda f: f

    spaces = _NoOpSpaces()  # type: ignore[assignment]

from src.retrieval import HybridAccidentRetriever
from src.schema import ACTIVITY_VALUES
from src.warn import DEFAULT_GROQ_MODEL, generate_warning, load_env_file

load_env_file()


@lru_cache(maxsize=2)
def get_retriever(mode: str) -> HybridAccidentRetriever:
    """Load and cache retrieval index per mode ('eval' or 'demo')."""
    return HybridAccidentRetriever.build_or_load(mode=mode)


@spaces.GPU
def run_safety_check(
    query: str,
    mode: str,
    activity: str,
    top_k: int,
    use_llm: bool,
) -> tuple[str, str, dict[str, Any]]:
    """Run grounded retrieval + optional Groq synthesis for the Gradio UI."""
    q = (query or "").strip()
    if len(q) < 3:
        return "Please enter at least 3 characters describing tomorrow's activity.", "", {}

    retriever = get_retriever(mode)
    act_filter = None if not activity or activity == "all" else activity

    try:
        res = generate_warning(
            query=q,
            retriever=retriever,
            top_k=int(top_k),
            activity_filter=act_filter,
            use_llm=bool(use_llm),
            llm_provider="groq",
            llm_model=DEFAULT_GROQ_MODEL,
        )
    except Exception as exc:
        return f"**Error:** {exc}", "", {"error": str(exc)}

    if res["status"] != "ok":
        return f"### Refusal Guardrail Triggered\n{res['message']}", "", res

    sections: list[str] = []
    if use_llm:
        briefing = res.get("verified_briefing") or (
            "LLM returned no statements that passed the citation verifier."
        )
        sections.append(
            f"### Citation-Verified Briefing (`{DEFAULT_GROQ_MODEL}`)\n{briefing}"
        )

    controls_md = ["### Morning Briefing Controls Checklist"]
    for c in res["controls_summary"]:
        cites = ", ".join(c["supporting_record_ids"])
        controls_md.append(
            f"- **`{c['missing_control']}`**: {c['recommended_action']} *(cited: {cites})*"
        )

    matches_md = ["### Top Similar Past OSHA Accidents"]
    for i, m in enumerate(res["matches"], 1):
        sev = "FATAL" if m["is_fatal"] else m["degree_of_injury"]
        matches_md.append(
            f"#### {i}. `{m['record_id']}` ({m['event_date']}) — **{sev}** | `{m['cause']}` | "
            f"Score: `{m['hybrid_score']:.3f}` (dense={m['dense_score']:.3f}, bm25={m['bm25_score']:.2f})\n"
            f"> \"{m['quote']}\"\n\n"
            f"- **Activity:** `{m['activity']}` | **Equipment:** `{m['equipment_normalized']}` ({m['equipment_text']}) | "
            f"**Missing Control:** `{m['missing_control']}`"
        )

    vr = res["verifier_report"]
    sections.append("\n".join(matches_md))
    sections.append(
        f"---\n*Grounding verifier: kept {vr['kept_count']} verified statement(s), dropped {vr['dropped_count']}.*"
    )
    return "\n\n".join(sections), "\n".join(controls_md), res


with gr.Blocks(title="SiteGuard | Pre-Task Safety Warning Tool") as demo:
    gr.Markdown(
        "# SiteGuard: Pre-Task Construction Safety Warning Tool\n"
        "Grounded hybrid retrieval (**BM25 + local `BAAI/bge-small-en-v1.5`**) over OSHA 2015–2017 accident narratives. "
        "Every quote and preventive control is verified against the retrieved records."
    )

    with gr.Row():
        with gr.Column(scale=1):
            query_in = gr.Textbox(
                label="Tomorrow's planned activity (one sentence)",
                value="Setting up a 40-foot aluminum extension ladder near overhead 13.8 kV power lines",
                lines=3,
            )
            mode_in = gr.Dropdown(
                choices=["eval", "demo"],
                value="eval",
                label="Retrieval Index Mode (eval=4,675 dev | demo=4,825 all)",
            )
            activity_in = gr.Dropdown(
                choices=["all", *ACTIVITY_VALUES],
                value="all",
                label="Activity Filter (optional)",
            )
            top_k_in = gr.Slider(minimum=1, maximum=5, value=3, step=1, label="Matches")
            use_llm_in = gr.Checkbox(
                value=False,
                label=f"Synthesize briefing via Groq ({DEFAULT_GROQ_MODEL}, requires GROQ_API_KEY Secret)",
            )
            run_btn = gr.Button("Run Pre-Task Safety Check", variant="primary")

            gr.Examples(
                examples=[
                    ["Setting up a 40-foot aluminum extension ladder near overhead 13.8 kV power lines", "eval", "all", 3, False],
                    ["Installing asphalt shingles on a steep residential roof near unguarded skylights", "eval", "roofing", 3, False],
                    ["Laying 12-inch sewer pipe inside an 8-foot deep trench next to an excavator", "eval", "excavation_trenching", 3, False],
                    ["Updating Python dependencies and deploying a Kubernetes microservice", "eval", "all", 3, False],
                ],
                inputs=[query_in, mode_in, activity_in, top_k_in, use_llm_in],
            )

        with gr.Column(scale=2):
            controls_out = gr.Markdown(label="Controls Checklist")
            results_out = gr.Markdown(label="Precedents & Briefing")
            with gr.Accordion("Raw JSON Output", open=False):
                json_out = gr.JSON()

    run_btn.click(
        fn=run_safety_check,
        inputs=[query_in, mode_in, activity_in, top_k_in, use_llm_in],
        outputs=[results_out, controls_out, json_out],
    )


if __name__ == "__main__":
    demo.launch()
