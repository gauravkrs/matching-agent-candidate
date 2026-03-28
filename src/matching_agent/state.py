from typing import Any, Dict, List, Optional, TypedDict
import operator
from typing_extensions import Annotated

class Candidate(TypedDict):
    id: str
    name: str
    score: float
    overall_score: float
    metadata: Dict[str, Any]
    reasoning: str
    strengths: List[str]
    gaps: List[str]
    recommendation: str
    improvement_suggestions: List[str]

class AgentState(TypedDict):

    # Conversation tracking
    messages: Annotated[List[str], operator.add]
    query_history: List[str]

    # Job Description
    job_description: str
    requirements: Dict[str, Any]
    rerank_explanation: str
    compare_result: str

    # Candidate management
    candidate_pool: List[Candidate]
    shortlist: List[Candidate]
    ranking_reasoning: Dict[str, str]
    deep_analysis: List[Candidate]

    # Workflow state
    round_stage: str
    feedback: Optional[str]
    feedback_applied: bool
    rerank_requested: bool
    final_decisions: Dict[str, str]

    # Output
    final_report: str
    interview_questions: Dict[str, List[str]]

    # Metadata
    total_resumes_searched: int
    processing_time: float