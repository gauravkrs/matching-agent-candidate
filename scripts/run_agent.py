import argparse
import json
import os
import sys
from typing import Dict, List, Optional

from dotenv import load_dotenv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.configs.config import settings
from src.matching_agent.graph import agent_graph
from src.tools.llm_tools import compare_candidates_tool, generate_interview_questions_tool

load_dotenv()

def _build_initial_state(jd_text: str, feedback: Optional[str] = None) -> Dict:
    return {
        "messages": [],
        "query_history": [],
        "job_description": jd_text,
        "requirements": {},
        "rerank_explanation": "",
        "compare_result": "",
        "candidate_pool": [],
        "shortlist": [],
        "ranking_reasoning": {},
        "deep_analysis": [],
        "round_stage": "round_1",
        "feedback": feedback,
        "feedback_applied": False,
        "rerank_requested": False,
        "final_decisions": {},
        "final_report": "",
        "interview_questions": {},
        "total_resumes_searched": 0,
        "processing_time": 0.0,
    }


def run_once(jd_text: str, feedback: Optional[str] = None) -> Optional[Dict]:
    """Run a single end-to-end graph execution."""
    if not settings.validate():
        print("❌ Error: Please check your .env file")
        return None

    initial_state = _build_initial_state(jd_text, feedback)
    try:
        final_state = agent_graph.invoke(initial_state)
        print("\n" + "="*60)
        print("HIRING REPORT")
        print("="*60)
        print(final_state.get("final_report", "No report generated"))
        
        print("\n" + "="*60)
        print("PROCESS LOG")
        print("="*60)
        for msg in final_state.get("messages", []):
            print(f"  • {msg}")
        
        print("\n" + "="*60)
        print("INTERVIEW QUESTIONS")
        print("="*60)
        for cid, questions in final_state.get("interview_questions", {}).items():
            print(f"\nCandidate {cid}:")
            for q in questions:
                print(f"- {q}")

        return final_state
    except Exception as e:
        print(f"❌ Error running agent: {str(e)}")
        return None


def _get_shortlist_ids(state: Dict) -> List[str]:
    return [candidate.get("id", "") for candidate in state.get("shortlist", []) if candidate.get("id")]


def interactive_chat() -> None:
    """Conversational interface for iterative refinement and comparison."""
    print("\nCandidate Matching Agent (Gemini)")
    print("Commands:")
    print("  find <job description>")
    print("  compare <id1,id2,id3>")
    print("  why <id1> <id2>")
    print("  questions <candidate_id>")
    print("  feedback <updated criteria>")
    print("  show")
    print("  exit")

    state: Optional[Dict] = None

    while True:
        raw = input("\nYou> ").strip()
        if not raw:
            continue

        cmd, *rest = raw.split(" ", 1)
        arg = rest[0].strip() if rest else ""
        cmd = cmd.lower()

        if cmd in {"exit", "quit"}:
            print("Exiting.")
            break

        if cmd == "find":
            if not arg:
                print("Usage: find <job description>")
                continue
            state = run_once(arg)
            if state:
                print(f"Top candidates: {', '.join(_get_shortlist_ids(state)[:5]) or 'None'}")
            continue

        if cmd == "show":
            if not state:
                print("Run `find` first.")
                continue
            print(state.get("final_report", "No report available."))
            continue

        if cmd == "compare":
            if not state:
                print("Run `find` first.")
                continue
            ids = [item.strip() for item in arg.split(",") if item.strip()]
            if not ids:
                ids = _get_shortlist_ids(state)[:3]
            result = compare_candidates_tool.invoke({"candidate_ids": ids})
            state["compare_result"] = result if isinstance(result, str) else json.dumps(result, indent=2)
            print(state["compare_result"])
            continue

        if cmd == "why":
            if not state:
                print("Run `find` first.")
                continue
            tokens = arg.split()
            if len(tokens) != 2:
                print("Usage: why <id1> <id2>")
                continue
            id1, id2 = tokens
            r1 = state.get("ranking_reasoning", {}).get(id1, "No ranking reason available.")
            r2 = state.get("ranking_reasoning", {}).get(id2, "No ranking reason available.")
            print(f"{id1}: {r1}")
            print(f"{id2}: {r2}")
            continue

        if cmd == "questions":
            if not state:
                print("Run `find` first.")
                continue
            candidate_id = arg.strip()
            if not candidate_id:
                print("Usage: questions <candidate_id>")
                continue
            if candidate_id in state.get("interview_questions", {}):
                qs = state["interview_questions"][candidate_id]
            else:
                qs_raw = generate_interview_questions_tool.invoke(
                    {"candidate_id": candidate_id, "requirements": state.get("requirements", {})}
                )
                qs = [line.strip("- ").strip() for line in str(qs_raw).splitlines() if line.strip()][:5]
            for q in qs:
                print(f"- {q}")
            continue

        if cmd == "feedback":
            if not state:
                print("Run `find` first.")
                continue
            if not arg:
                print("Usage: feedback <updated criteria>")
                continue
            state["feedback"] = arg
            state["feedback_applied"] = False
            state = agent_graph.invoke(state)
            print(state.get("rerank_explanation", "Applied feedback and re-ranked."))
            print(f"Updated top candidates: {', '.join(_get_shortlist_ids(state)[:5]) or 'None'}")
            continue

        print("Unknown command. Use: find/compare/why/questions/feedback/show/exit")


def main():
    parser = argparse.ArgumentParser(description="Run the Matching Agent with a Job Description.")
    parser.add_argument("--jd", type=str, required=False, help="Inline job description text")
    parser.add_argument("--feedback", type=str, default=None, help="Optional feedback for iterative improvement")
    parser.add_argument("--output", type=str, default=None, help="Optional path to save final state JSON")
    parser.add_argument("--chat", action="store_true", help="Start interactive conversational mode")

    args = parser.parse_args()

    if args.chat:
        interactive_chat()
        return

    if not args.jd:
        print("❌ Provide --jd for one-shot mode, or use --chat.")
        return

    result = run_once(args.jd, args.feedback)

    if result and args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"✅ Results saved to {args.output}")


if __name__ == "__main__":
    main()