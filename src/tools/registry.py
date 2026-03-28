from typing import List
from langchain.tools import Tool
from src.tools.pinecone_tools import (
    search_pinecone,
    upsert_to_pinecone,
    get_pinecone_stats
)

from src.tools.llm_tools import extract_requirements_tool, compare_candidates_tool, generate_interview_questions_tool

def get_all_tools() -> List[Tool]:
    """
    Get a list of all available tools for the agent.
    
    Returns:
        List of tool functions
    """
    tools = [
        search_pinecone,
        upsert_to_pinecone,
        get_pinecone_stats,
        extract_requirements_tool,
        compare_candidates_tool,
        generate_interview_questions_tool
    ]
    return tools