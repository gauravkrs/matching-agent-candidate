from langgraph.graph import END, START, StateGraph

from src.matching_agent.nodes import (
    extract_requirements_node,
    generate_report_node,
    human_feedback_node,
    parse_jd_node,
    rank_candidates_node,
    search_resumes_node,
)
from src.matching_agent.state import AgentState


def route_after_feedback(state: AgentState) -> str:
    if state.get("rerank_requested", False):
        return "extract_requirements_node"
    return END


def create_agent_graph() -> StateGraph:
    """START -> Parse JD -> Extract Requirements -> Search -> Rank -> Report -> Feedback -> END."""
    workflow = StateGraph(AgentState)

    workflow.add_node("parse_jd_node", parse_jd_node)
    workflow.add_node("extract_requirements_node", extract_requirements_node)
    workflow.add_node("search_resumes_node", search_resumes_node)
    workflow.add_node("rank_candidates_node", rank_candidates_node)
    workflow.add_node("generate_report_node", generate_report_node)
    workflow.add_node("human_feedback_node", human_feedback_node)

    workflow.add_edge(START, "parse_jd_node")
    workflow.add_edge("parse_jd_node", "extract_requirements_node")
    workflow.add_edge("extract_requirements_node", "search_resumes_node")
    workflow.add_edge("search_resumes_node", "rank_candidates_node")
    workflow.add_edge("rank_candidates_node", "generate_report_node")
    workflow.add_edge("generate_report_node", "human_feedback_node")

    workflow.add_conditional_edges(
        "human_feedback_node",
        route_after_feedback,
        {
            "extract_requirements_node": "extract_requirements_node",
            END: END,
        },
    )

    return workflow.compile()


agent_graph = create_agent_graph()