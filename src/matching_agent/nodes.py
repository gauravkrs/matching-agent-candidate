import json
import logging
import time
from typing import Any, Dict, List

from src.configs.config import settings
from src.tools.llm_tools import extract_requirements_tool, generate_interview_questions_tool
from src.tools.pinecone_tools import search_pinecone
from src.utils.embeddings import get_embeddings

logger = logging.getLogger(__name__)


def _normalize_requirements(raw: Dict[str, Any]) -> Dict[str, Any]:
    must_have = raw.get("must_have_skills") or raw.get("must_have") or []
    nice_to_have = raw.get("nice_to_have_skills") or raw.get("nice_to_have") or []
    min_years = raw.get("min_experience_years") or raw.get("minimum_years") or 0
    try:
        min_years = int(min_years)
    except (TypeError, ValueError):
        min_years = 0
    return {
        "role_title": raw.get("role_title", "Unknown"),
        "must_have_skills": [str(item).strip() for item in must_have if str(item).strip()],
        "nice_to_have_skills": [str(item).strip() for item in nice_to_have if str(item).strip()],
        "min_experience_years": min_years,
    }


def _candidate_text(candidate: Dict[str, Any]) -> str:
    metadata = candidate.get("metadata", {}) or {}
    text_parts = [
        str(metadata.get("text", "")),
        str(metadata.get("skills", "")),
        str(metadata.get("summary", "")),
        str(metadata.get("filename", "")),
    ]
    return " ".join(text_parts).lower()


def parse_jd_node(state: Dict[str, Any]) -> Dict[str, Any]:
    jd_text = (state.get("job_description") or state.get("jd_raw") or "").strip()
    if not jd_text:
        return {"messages": [" No job description provided."]}

    history = list(state.get("query_history", []))
    history.append(jd_text)

    return {
        "job_description": jd_text,
        "query_history": history,
        "messages": [" Parsed job description."],
    }


def extract_requirements_node(state: Dict[str, Any]) -> Dict[str, Any]:
    jd_text = state.get("job_description", "")
    feedback = (state.get("feedback") or "").strip()
    feedback_applied = state.get("feedback_applied", False)

    extraction_input = jd_text
    rerank_explanation = ""
    if feedback and not feedback_applied:
        extraction_input = f"{jd_text}\n\nAdditional criteria from hiring manager: {feedback}"
        rerank_explanation = f"Re-ranked because feedback added: {feedback}"

    try:
        extracted = extract_requirements_tool.invoke(extraction_input)
        parsed = json.loads(extracted) if isinstance(extracted, str) else extracted
    except Exception as exc:
        logger.warning("Requirement extraction fallback used: %s", exc)
        parsed = {
            "must_have_skills": [],
            "nice_to_have_skills": [],
            "min_experience_years": 0,
        }

    requirements = _normalize_requirements(parsed)

    return {
        "requirements": requirements,
        "round_stage": "round_1",
        "feedback_applied": feedback_applied or bool(feedback),
        "rerank_requested": False,
        "rerank_explanation": rerank_explanation,
        "messages": [
            f" Extracted requirements: {len(requirements['must_have_skills'])} must-have and "
            f"{len(requirements['nice_to_have_skills'])} nice-to-have skills."
        ],
    }


def search_resumes_node(state: Dict[str, Any]) -> Dict[str, Any]:
    started = time.time()
    requirements = state.get("requirements", {})
    must_have = requirements.get("must_have_skills", [])
    query = " ".join(must_have).strip() or state.get("job_description", "")

    try:
        embeddings = get_embeddings()
        query_vector = embeddings.embed_query(query)
        results = search_pinecone.invoke(
            {
                "vector": query_vector,
                "top_k": settings.MAX_CANDIDATES_INITIAL,
                "include_metadata": True,
            }
        )
        matches = results.get("matches", [])

        pool: List[Dict[str, Any]] = []
        for match in matches:
            metadata = match.get("metadata", {}) or {}
            semantic_score = float(match.get("score", 0.0))
            pool.append(
                {
                    "id": match.get("id", "unknown"),
                    "name": metadata.get("candidate_name") or metadata.get("filename") or "Unknown",
                    "score": semantic_score,
                    "overall_score": semantic_score,
                    "metadata": metadata,
                    "reasoning": "",
                    "strengths": [],
                    "gaps": [],
                    "recommendation": "pending",
                    "improvement_suggestions": [],
                }
            )

        elapsed = time.time() - started
        return {
            "candidate_pool": pool,
            "total_resumes_searched": len(pool),
            "processing_time": elapsed,
            "messages": [f"  Round 1 complete: searched {len(pool)} candidates (target: top 100)."],
        }
    except Exception as exc:
        logger.exception("Search resumes failed")
        return {"messages": [f" Resume search failed: {exc}"]}


def rank_candidates_node(state: Dict[str, Any]) -> Dict[str, Any]:
    candidates = list(state.get("candidate_pool", []))
    requirements = state.get("requirements", {})
    must_have = [skill.lower() for skill in requirements.get("must_have_skills", [])]
    nice_to_have = [skill.lower() for skill in requirements.get("nice_to_have_skills", [])]
    min_years = int(requirements.get("min_experience_years", 0) or 0)

    if not candidates:
        return {"shortlist": [], "messages": [" No candidates found for ranking."]}

    ranking_reasoning: Dict[str, str] = {}
    ranked: List[Dict[str, Any]] = []

    for candidate in candidates:
        text = _candidate_text(candidate)
        semantic = float(candidate.get("score", 0.0))

        must_hits = sum(1 for skill in must_have if skill and skill in text)
        nice_hits = sum(1 for skill in nice_to_have if skill and skill in text)

        exp_years_raw = candidate.get("metadata", {}).get("experience_years", 0)
        try:
            exp_years = int(exp_years_raw or 0)
        except (TypeError, ValueError):
            exp_years = 0

        must_score = must_hits / max(1, len(must_have))
        nice_score = nice_hits / max(1, len(nice_to_have))
        exp_score = 1.0 if exp_years >= min_years else 0.0

        overall = (semantic * 0.65) + (must_score * 0.25) + (nice_score * 0.05) + (exp_score * 0.05)

        strengths = []
        gaps = []
        if must_hits:
            strengths.append(f"Matched {must_hits}/{max(1, len(must_have))} must-have skills")
        else:
            gaps.append("No strong must-have skill evidence")
        if exp_years >= min_years:
            strengths.append(f"Experience meets minimum ({exp_years} years)")
        else:
            gaps.append(f"Experience below minimum ({exp_years}/{min_years} years)")

        candidate["overall_score"] = round(overall, 4)
        candidate["strengths"] = strengths
        candidate["gaps"] = gaps
        candidate["reasoning"] = (
            f"semantic={semantic:.3f}, must={must_score:.3f}, nice={nice_score:.3f}, exp={exp_score:.3f}"
        )
        ranked.append(candidate)

        ranking_reasoning[candidate["id"]] = candidate["reasoning"]

    ranked.sort(key=lambda item: item.get("overall_score", 0.0), reverse=True)
    shortlist = ranked[: settings.MAX_CANDIDATES_DEEP]

    return {
        "shortlist": shortlist,
        "deep_analysis": shortlist,
        "ranking_reasoning": ranking_reasoning,
        "round_stage": "round_2",
        "messages": [
            f"  Round 2 complete: deep analysis generated for top {len(shortlist)} candidates from {len(candidates)}."
        ],
    }


def generate_report_node(state: Dict[str, Any]) -> Dict[str, Any]:
    shortlist = list(state.get("shortlist", []))
    requirements = state.get("requirements", {})

    if not shortlist:
        return {"final_report": "No candidates to report.", "messages": [" Report skipped: shortlist is empty."]}

    final_decisions: Dict[str, str] = {}
    interview_questions: Dict[str, List[str]] = {}
    report_lines: List[str] = []

    report_lines.append("# Candidate Matching Report")
    report_lines.append("")
    report_lines.append(f"- Must-have skills: {', '.join(requirements.get('must_have_skills', [])) or 'None'}")
    report_lines.append(f"- Nice-to-have skills: {', '.join(requirements.get('nice_to_have_skills', [])) or 'None'}")
    report_lines.append(f"- Minimum experience: {requirements.get('min_experience_years', 0)} years")
    report_lines.append("")
    report_lines.append("## Round 3 Final Recommendations")

    for idx, candidate in enumerate(shortlist, start=1):
        score = candidate.get("overall_score", 0.0)
        if score >= 0.75:
            decision = "hire"
        elif score >= 0.55:
            decision = "borderline"
        else:
            decision = "no_hire"

        if idx <= 2 and decision != "no_hire":
            decision = "strong_hire"

        candidate["recommendation"] = decision
        if decision == "borderline":
            candidate["improvement_suggestions"] = [
                "Highlight measurable outcomes for matching projects.",
                "Provide clearer evidence for must-have stack depth.",
            ]
        elif decision == "no_hire":
            candidate["improvement_suggestions"] = [
                "Gain more hands-on experience with the mandatory skills.",
                "Build one end-to-end project aligned to this role.",
            ]
        else:
            candidate["improvement_suggestions"] = []

        final_decisions[candidate["id"]] = decision

        if idx <= 3:
            try:
                questions_raw = generate_interview_questions_tool.invoke(
                    {"candidate_id": candidate["id"], "requirements": requirements}
                )
                if isinstance(questions_raw, str):
                    interview_questions[candidate["id"]] = [line.strip("- ").strip() for line in questions_raw.splitlines() if line.strip()][:5]
                else:
                    interview_questions[candidate["id"]] = [str(questions_raw)]
            except Exception:
                interview_questions[candidate["id"]] = ["Describe a project most relevant to this role."]

        report_lines.append("")
        report_lines.append(f"### {idx}. {candidate.get('name', candidate['id'])} ({candidate['id']})")
        report_lines.append(f"- Overall score: {score:.3f}")
        report_lines.append(f"- Recommendation: {decision}")
        report_lines.append(f"- Strengths: {', '.join(candidate.get('strengths', [])) or 'None'}")
        report_lines.append(f"- Gaps: {', '.join(candidate.get('gaps', [])) or 'None'}")
        if candidate.get("improvement_suggestions"):
            report_lines.append(
                f"- Improvement suggestions: {', '.join(candidate.get('improvement_suggestions', []))}"
            )

    final_report = "\n".join(report_lines)

    return {
        "shortlist": shortlist,
        "final_decisions": final_decisions,
        "interview_questions": interview_questions,
        "final_report": final_report,
        "round_stage": "round_3",
        "messages": [" Round 3 complete: final hire/no-hire recommendations generated."],
    }


def human_feedback_node(state: Dict[str, Any]) -> Dict[str, Any]:
    feedback = (state.get("feedback") or "").strip()
    feedback_applied = state.get("feedback_applied", False)

    if feedback and not feedback_applied:
        return {
            "rerank_requested": True,
            "messages": [f" Feedback received. Re-running ranking with: {feedback}"],
        }

    return {
        "rerank_requested": False,
        "messages": [" Workflow complete. No additional feedback for reranking."],
    }