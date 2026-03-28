from typing import Any, Dict, List
from langchain.tools import tool
from pinecone import Pinecone
from src.configs.config import settings

pc = Pinecone(api_key=settings.PINECONE_API_KEY)

@tool("search_pinecone", return_direct=True)
def search_pinecone(
    vector: List[float], top_k: int = 10, include_metadata: bool = True) -> Dict[str, Any]:
    """Search Pinecone index for similar vectors."""
    try:
        index = pc.Index(settings.PINECONE_INDEX_NAME)
        results = index.query(
            vector=vector,
            top_k=top_k,
            include_metadata=include_metadata,
            include_values=False
        )
        matches = results.get("matches", []) if isinstance(results, dict) else getattr(results, "matches", [])
        return {"matches": matches, "results": results}
    except Exception as e:
        return {"error": str(e)}


@tool("upsert_to_pinecone", return_direct=True)
def upsert_to_pinecone(vector: List[Dict[str, Any]], namespace: str) -> Dict[str, Any]:
    """Upsert vectors into Pinecone index."""
    try:
        index = pc.Index(settings.PINECONE_INDEX_NAME)
        response = index.upsert(items=vector, namespace=namespace)
        return {"status": "success", "upserted_count": len(vector)}
    except Exception as e:
        return {"error": str(e)}
    

@tool("get_pinecone_stats", return_direct=True)
def get_pinecone_stats() -> Dict[str, Any]:
    """Get statistics about the Pinecone index."""
    try:
        index = pc.Index(settings.PINECONE_INDEX_NAME)
        stats = index.describe_index_stats()
        return {"stats": stats}
    except Exception as e:
        return {"error": str(e)}