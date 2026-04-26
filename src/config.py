import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # GROQ Configuration
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = os.getenv("GROQ_MODEL", "mixtral-8x7b-32768")
    
    # Redis Configuration
    REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
    
    # ChromaDB Configuration
    CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chromadb")
    CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
    CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
    
    # Whisper Configuration
    WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
    USE_GROQ_WHISPER = os.getenv("USE_GROQ_WHISPER", "true").lower() == "true"
    
    # Memory settings
    SHORT_TERM_WINDOW = 10  # messages
    LONG_TERM_TOP_K = 3     # number of memories to retrieve
    
    # ChromaDB settings
    CHROMA_COLLECTION_NAME = "user_memories"