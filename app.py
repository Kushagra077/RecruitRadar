"""RecruitRadar — Streamlit UI (Screening + Pipeline board)."""

from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

from recruitradar import config, pipeline
from recruitradar.export import draft_markdown, results_table
from recruitradar.parsing import safe_parse_document
from recruitradar.tracker.store import OutreachStatus, Stage, TrackerStore

st.set_page_config(page_title="RecruitRadar", page_icon="📡", layout="wide")


@st.cache_resource
def get_store() -> TrackerStore:
    return TrackerStore(config.DB_PATH)


def _parse_upload(uploaded) -> pipeline.ParsedDocument:
    suffix = Path(uploaded.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_path = tmp.name
    try:
        doc = safe_parse_document(tmp_path)  # never raises — corrupt files become flagged + empty
    finally:
        Path(tmp_path).unlink(missing_ok=True)  # resumes are personal data; don't leave copies
    return doc.model_copy(update={"source_file": uploaded.name})


def _oversized(uploads) -> list[str]:
    cap = config.MAX_FILE_MB * 1024 * 1024
    return [u.name for u in uploads if getattr(u, "size", 0) > cap]


# --- Sidebar ---------------------------------------------------------------
st.sidebar.title("📡 RecruitRadar")
status = config.provider_status()
st.sidebar.caption("Provider keys")
st.sidebar.write(
    f"{'✅' if status['gemini'] else '❌'} Gemini  "
    f"{'✅' if status['groq'] else '❌'} Groq  "
    f"{'✅' if status['langsmith'] else '🔕'} LangSmith"
)
missing_keys = config.missing_keys()
if missing_keys:
    st.sidebar.warning(f"Set {' and '.join(missing_keys)} in .env to run screening.")
if config.OFFLINE:
    st.sidebar.caption(f"Models run on this machine: {config.REASONING_MODEL}")

st.sidebar.divider()
shortlist_m = st.sidebar.number_input("Shortlist size (pre-filter)", 1, 200, config.SHORTLIST_M)
top_k = st.sidebar.number_input("Interview kits (top-K)", 1, 50, config.TOP_K)
review_threshold, invite_threshold = st.sidebar.slider(
    "Needs review between", 0, 100, (config.REVIEW_THRESHOLD, config.INVITE_THRESHOLD),
    help="Below: rejected. At the top number or above: invited. In between: a person decides.",
)

st.sidebar.caption("Criterion weights")
weights = {
    k: st.sidebar.slider(k, 0.0, 1.0, float(v), 0.05)
    for k, v in config.DEFAULT_WEIGHTS.items()
}

# --- Tabs ------------------------------------------------------------------
screen_tab, pipeline_tab = st.tabs(["🔎 Screening", "📋 Pipeline"])

with screen_tab:
    st.header("Screen candidates")
    col1, col2 = st.columns(2)
    with col1:
        jd_file = st.file_uploader("Job description", type=["pdf", "docx", "txt", "md"])
        jd_text_input = st.text_area("…or paste the JD", height=160)
    with col2:
        resume_files = st.file_uploader(
            "Resumes", type=["pdf", "docx", "txt"], accept_multiple_files=True
        )

    run = st.button("🚀 Screen candidates", type="primary", disabled=bool(missing_keys))

    if run:
        jd_text = jd_text_input.strip()
        if jd_file is not None:
            jd_text = _parse_upload(jd_file).text
        oversized = _oversized(resume_files or []) + _oversized([jd_file] if jd_file else [])
        if not jd_text or not resume_files:
            st.error("Provide a JD (upload or paste) and at least one resume.")
        elif len(resume_files) > config.MAX_RESUME_FILES:
            st.error(f"Too many resumes: {len(resume_files)} (limit is {config.MAX_RESUME_FILES}).")
        elif oversized:
            st.error(f"File(s) over {config.MAX_FILE_MB}MB: {', '.join(oversized)}.")
        else:
            resumes = [_parse_upload(f) for f in resume_files]
            bar = st.progress(0.0, text="Starting…")

            def progress(label, frac):
                bar.progress(min(frac, 1.0), text=label)

            result = pipeline.run_screening(
                jd_text, resumes,
                top_k=int(top_k), shortlist_m=int(shortlist_m),
                invite_threshold=int(invite_threshold), review_threshold=int(review_threshold), weights=weights,
                store=get_store(), progress=progress,
            )
            bar.empty()
            st.session_state["result"] = result

    result = st.session_state.get("result")
    if result is not None:
        st.success(
            f"Screened {result.manifest['counts']['total']} resumes for **{result.role}** "
            f"in {result.manifest['elapsed_seconds']}s "
            f"({result.manifest['counts']['shortlisted']} deep-scored, "
            f"{result.manifest['usage'].get('llm_calls', 0)} LLM calls, "
            f"${result.manifest['usage'].get('cost_usd', 0):.4f} at paid prices)."
        )
        if result.screened_out:
            st.caption("Pre-filtered out (not deep-scored): " + ", ".join(result.screened_out))

        st.dataframe(pd.DataFrame(results_table(result)), hide_index=True, width="stretch")

        # downloads
        d1, d2, d3 = st.columns(3)
        csv = pd.DataFrame(results_table(result)).to_csv(index=False).encode()
        d1.download_button("⬇️ ranked.csv", csv, "ranked.csv", "text/csv")
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as z:
            for res in result.results:
                z.writestr(f"{res.score.candidate_name}.md", draft_markdown(res))
        d2.download_button("⬇️ drafts.zip", zbuf.getvalue(), "drafts.zip", "application/zip")
        import json as _json

        d3.download_button("⬇️ manifest.json", _json.dumps(result.manifest, indent=2), "manifest.json", "application/json")

        st.divider()
        for res in result.results:
            s = res.score
            with st.expander(f"**{s.candidate_name}** — {s.total_score}/100 · {res.outreach.decision.upper()}"):
                st.write(s.summary)
                st.markdown("**Why this score**")
                st.dataframe(
                    pd.DataFrame(
                        [{"criterion": c.name, "weight": c.weight, "raw": c.raw_score, "points": c.contribution, "reasoning": c.reasoning} for c in s.criteria]
                    ),
                    hide_index=True, width="stretch",
                )
                if s.flags:
                    st.warning("Flags: " + ", ".join(s.flags))
                st.markdown("**Evidence**")
                for m in s.skill_matches:
                    if m.status == "found":
                        st.markdown(f"- ✅ **{m.skill}** — _{m.evidence_quote}_")
                    else:
                        st.markdown(f"- ❌ ~~{m.skill}~~ — not found")
                if res.interview_kit:
                    st.markdown("**Interview kit**")
                    for q in res.interview_kit.technical_questions + res.interview_kit.behavioral_questions:
                        st.markdown(f"- {q.text}  \n  _look for: {q.rationale}_")
                if s.scoring_failed:
                    st.info("Scoring failed, so no email was drafted. Review this resume by hand.")
                    continue
                if res.outreach.decision == "review":
                    if s.suspicious:
                        st.error("This resume has hidden text or text aimed at the reviewer (see Flags). "
                                 "Don't rely on the score: read it and decide. No email was drafted.")
                    else:
                        st.info("The score is near the cutoff, so no email was drafted. Read this resume and decide.")
                    continue
                st.markdown(f"**Outreach — {res.outreach.subject}**")
                st.text_area("Email draft (editable)", res.outreach.body, key=f"mail_{s.source_file}", height=160)

with pipeline_tab:
    st.header("Candidate pipeline")
    store = get_store()
    roles = sorted({r.role for r in store.list()})
    if not roles:
        st.info("No candidates tracked yet — run a screening first.")
    else:
        role = st.selectbox("Role", roles)
        records = sorted(store.list(role=role), key=lambda r: r.latest_score, reverse=True)
        stages = list(Stage)
        cols = st.columns(len(stages))
        for col, stage in zip(cols, stages):
            in_stage = [r for r in records if r.stage == stage]
            col.markdown(f"**{stage.value}** ({len(in_stage)})")
            for r in in_stage:
                with col.container(border=True):
                    st.markdown(f"**{r.name}** · {r.latest_score}")
                    st.caption(f"📨 {r.outreach_status.value}")
                    if r.next_action:
                        st.caption(f"➡️ {r.next_action}")
                    new_stage = st.selectbox(
                        "stage", [s.value for s in Stage],
                        index=stages.index(r.stage), key=f"st_{r.id}", label_visibility="collapsed",
                    )
                    if new_stage != r.stage.value:
                        store.set_stage(r.id, Stage(new_stage), "manual update via UI")
                        st.rerun()
                    new_out = st.selectbox(
                        "outreach", [o.value for o in OutreachStatus],
                        index=list(OutreachStatus).index(r.outreach_status),
                        key=f"out_{r.id}", label_visibility="collapsed",
                    )
                    if new_out != r.outreach_status.value:
                        store.set_outreach(r.id, OutreachStatus(new_out))
                        st.rerun()
