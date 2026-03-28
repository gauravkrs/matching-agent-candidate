from langchain_google_genai import GoogleGenerativeAIEmbeddings
from src.configs.config import settings

def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Initialize and return the Gemini embeddings instance."""
    return GoogleGenerativeAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        google_api_key=settings.GOOGLE_API_KEY,
    )