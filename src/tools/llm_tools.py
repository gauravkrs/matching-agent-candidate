import json
from typing import Any, Dict, List
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from src.configs.config import settings
from src.prompts.loader import load_prompt


llm = ChatGoogleGenerativeAI(
    model=settings.LLM_MODEL,
    temperature=0.2,
    google_api_key=settings.GOOGLE_API_KEY,
)


@tool("extract_requirements_tool", return_direct=True)
def extract_requirements_tool(job_description: str) -> str:
    """
    Parse a Job Description to extract must-have vs nice-to-have requirements.
    
    Part A: Tool - extract_requirements(jd: str)
    
    Args:
        job_description: Raw job description text
        
    Returns:
        JSON string with extracted requirements
    """
    try:
        prompt_template = load_prompt("jd_extraction")
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["job_description"]
        )
        chain = prompt | llm
        response = chain.invoke({"job_description": job_description})
        content = response.content if hasattr(response, "content") else str(response)

        content = content.strip()
        if content.startswith("```json"):
            content = content.replace("```json", "").replace("```", "")
        elif content.startswith("```"):
            content = content.replace("```", "")

        return content.strip()
    except Exception as e:
        return json.dumps({"error": str(e)})

@tool("compare_candidates_tool", return_direct=True)
def compare_candidates_tool(candidate_ids: List[str]) -> str:
    """
    Compare specific candidates head-to-head based on their profiles.
    
    Part A: Tool - compare_candidates(candidate_ids: list)
    
    Args:
        candidate_ids: List of candidate IDs to compare
        
    Returns:
        Detailed comparison analysis
    """
    try:
        prompt_template = load_prompt("compare_candidates")
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["candidate_ids"]
        )
        chain = prompt | llm
        response = chain.invoke({
            "requirements": "Standard requirements for the role",
            "candidate_ids": candidate_ids
        })

        content = response.content if hasattr(response, "content") else str(response)
        return content.strip()
    except Exception as e:
        return json.dumps({"error": str(e)})

@tool("generate_interview_questions_tool", return_direct=True)
def generate_interview_questions_tool(candidate_id: str, requirements: Dict[str, Any]) -> str:
    """
    Generate screening interview questions for a specific candidate.
    
    Part A: Tool - generate_interview_questions(candidate_id: str)
    Part C: Advanced Capabilities - Interview question generation
    
    Args:
        candidate_id: ID of the candidate
        requirements: Job requirements dictionary
        
    Returns:
        List of interview questions
    """
    try:
        prompt_template = load_prompt("interview_questions")
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["candidate_id", "requirements"]
        )
        chain = prompt | llm
        response = chain.invoke({"candidate_id": candidate_id, "requirements": requirements})
        content = response.content if hasattr(response, "content") else str(response)
        return content.strip()
    except Exception as e:
        return json.dumps({"error": str(e)})