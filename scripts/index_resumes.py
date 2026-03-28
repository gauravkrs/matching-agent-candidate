import os
import sys
import pdfplumber
from typing import List
from dotenv import load_dotenv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pinecone import Pinecone
from src.configs.config import settings
from src.utils.embeddings import get_embeddings

load_dotenv()

pc = Pinecone(api_key=settings.PINECONE_API_KEY)

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text content from a PDF file.
    
    Args:
        pdf_path: Path to the PDF file
    Returns:
        Extracted text content
    """
    try:
        with pdfplumber.open(pdf_path) as pdf:
            text = ""
            for page in pdf.pages:
                text += page.extract_text() + "\n"
        return text.strip()
    except Exception as e:
        print(f"Error extracting text from {pdf_path}: {e}")
        return ""
    
def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """
    Split text into chunks with specified size and overlap.
    
    Args:
        text: The input text to be chunked
        chunk_size: The maximum size of each chunk
        overlap: The number of overlapping characters between chunks
    Returns:
        List of text chunks
    """
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def index_resume() -> None:
    """
    Process a resume PDF and index its content into Pinecone.
    
    Args:
        pdf_path: Path to the resume PDF file
        candidate_id: Unique identifier for the candidate
    """
    index_name = settings.PINECONE_INDEX_NAME
    if index_name not in pc.list_indexes().names():
        pc.create_index(name=index_name, dimension=settings.EMBEDDING_DIMENSION, metric="cosine")
    index = pc.Index(index_name)
    embeddings = get_embeddings()

    resumes_dir = settings.RAW_RESUMES_DIR

    if not os.path.exists(resumes_dir):
        os.makedirs(resumes_dir, exist_ok=True)
        return
    
    pdf_files = [f for f in os.listdir(resumes_dir) if f.endswith('.pdf')]
    total_vectors = 0

    for filename in pdf_files:
        file_path = os.path.join(resumes_dir, filename)
        text = extract_text_from_pdf(file_path)
        if not text:
            continue
        
        chunks = chunk_text(text)

        vectors = []
        for i, chunk in enumerate(chunks):
            try:
                embedding_vector = embeddings.embed_query(chunk)
                vectors.append({
                    "id": f"{filename}_chunk_{i}",
                    "values": embedding_vector,
                    "metadata": {
                        "filename": filename,
                            "chunk_index": i,
                            "text": chunk[:500],  # Store snippet
                            "full_text_length": len(text),
                    }
                })
            except Exception as e:
                print(f"Error embedding chunk {i} of {filename}: {e}")
        if vectors:
            try:
                index.upsert(vectors=vectors)
                total_vectors += len(vectors)
                print(f"Indexed {len(vectors)} vectors for {filename}")
            except Exception as e:
                print(f"Error upserting vectors for {filename}: {e}")

    try:
        stats = index.describe_index_stats()
        print(f"Total vectors in index after processing: {stats.total_vector_count}")    
    except Exception as e:
        print(f"Error fetching index stats: {e}")

if __name__ == "__main__":
    index_resume()
            
        