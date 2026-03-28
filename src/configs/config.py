import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Application settings loaded from environment variables."""
    
    # API Keys
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    PINECONE_API_KEY: str = os.getenv("PINECONE_API_KEY", "")
    
    # Pinecone Configuration
    PINECONE_INDEX_NAME: str = os.getenv("PINECONE_INDEX_NAME", "relicsa-resumes")
    PINECONE_ENVIRONMENT: str = os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
    
    # Model Configuration
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "models/embedding-001")
    EMBEDDING_DIMENSION: int = int(os.getenv("EMBEDDING_DIMENSION", "768"))
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-1.5-pro")
    
    # Agent Configuration
    MAX_CANDIDATES_INITIAL: int = int(os.getenv("MAX_CANDIDATES_INITIAL", "100"))
    MAX_CANDIDATES_DEEP: int = int(os.getenv("MAX_CANDIDATES_DEEP", "10"))
    
    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    
    # Paths
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR: str = os.path.join(BASE_DIR, "data")
    RAW_RESUMES_DIR: str = os.path.join(DATA_DIR, "raw", "resumes")
    OUTPUT_DIR: str = os.path.join(DATA_DIR, "outputs")
    LOGS_DIR: str = os.path.join(BASE_DIR, "logs")
    
    def validate(self) -> bool:
        """Validate all required settings are present."""
        required = [
            self.GOOGLE_API_KEY,
            self.PINECONE_API_KEY,
        ]
        return all(required)
    
    def __str__(self) -> str:
        return (
            f"Settings(LLM={self.LLM_MODEL}, "
            f"Pinecone Index={self.PINECONE_INDEX_NAME}, "
            f"Log Level={self.LOG_LEVEL})"
        )


# Global settings instance
settings = Settings()