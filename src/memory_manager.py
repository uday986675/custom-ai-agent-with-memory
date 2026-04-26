import json
import hashlib
from datetime import datetime
from typing import List, Dict, Any, Optional
import redis
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from langchain.memory import ConversationBufferWindowMemory
from langchain.schema import BaseMessage, HumanMessage, AIMessage
from src.config import Config

class MemoryManager:
    def __init__(self):
        # Initialize Redis for short-term memory
        self.redis_client = redis.from_url(Config.REDIS_URL, decode_responses=True)
        
        # Initialize ChromaDB for long-term memory
        self.chroma_client = chromadb.HttpClient(
            host=Config.CHROMA_HOST,
            port=Config.CHROMA_PORT,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Use sentence transformers for embeddings
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        
        # Get or create collection
        try:
            self.collection = self.chroma_client.get_collection(
                name=Config.CHROMA_COLLECTION_NAME
            )
        except:
            self.collection = self.chroma_client.create_collection(
                name=Config.CHROMA_COLLECTION_NAME,
                embedding_function=self.embedding_fn
            )
        
        # LangChain conversation buffer
        self.conversation_memory = ConversationBufferWindowMemory(
            k=Config.SHORT_TERM_WINDOW,
            return_messages=True
        )
    
    def get_session_key(self, session_id: str) -> str:
        """Generate Redis key for session"""
        return f"conversation:{session_id}"
    
    def add_to_short_term(self, session_id: str, user_message: str, ai_response: str):
        """Store conversation in Redis with sliding window"""
        key = self.get_session_key(session_id)
        conversation_entry = {
            "timestamp": datetime.now().isoformat(),
            "user": user_message,
            "assistant": ai_response
        }
        
        # Get existing history
        history = self.redis_client.lrange(key, 0, -1)
        history = [json.loads(h) for h in history]
        
        # Add new entry
        history.append(conversation_entry)
        
        # Keep only last N messages (sliding window)
        if len(history) > Config.SHORT_TERM_WINDOW:
            history = history[-Config.SHORT_TERM_WINDOW:]
        
        # Save back to Redis
        self.redis_client.delete(key)
        for entry in history:
            self.redis_client.rpush(key, json.dumps(entry))
        
        # Also update LangChain memory
        self.conversation_memory.chat_memory.add_user_message(user_message)
        self.conversation_memory.chat_memory.add_ai_message(ai_response)
    
    def get_short_term_history(self, session_id: str) -> List[Dict]:
        """Retrieve recent conversation history"""
        key = self.get_session_key(session_id)
        history = self.redis_client.lrange(key, 0, -1)
        return [json.loads(h) for h in history]
    
    def add_to_long_term(self, user_message: str, ai_response: str, metadata: Optional[Dict] = None):
        """Store important information in vector database"""
        # Combine user message and AI response for embedding
        text_to_embed = f"User: {user_message}\nAssistant: {ai_response}"
        
        # Generate unique ID
        memory_id = hashlib.md5(
            f"{text_to_embed}{datetime.now().isoformat()}".encode()
        ).hexdigest()
        
        # Prepare metadata
        if metadata is None:
            metadata = {}
        metadata.update({
            "timestamp": datetime.now().isoformat(),
            "user_message": user_message[:200],  # Truncate for metadata
            "ai_response": ai_response[:200]
        })
        
        # Store in ChromaDB
        self.collection.add(
            ids=[memory_id],
            documents=[text_to_embed],
            metadatas=[metadata]
        )
        
        return memory_id
    
    def retrieve_relevant_memories(self, query: str, top_k: int = Config.LONG_TERM_TOP_K) -> List[Dict]:
        """Retrieve relevant past memories using semantic search"""
        if self.collection.count() == 0:
            return []
        
        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k, self.collection.count())
        )
        
        memories = []
        if results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                memories.append({
                    "content": doc,
                    "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                    "distance": results['distances'][0][i] if results['distances'] else None
                })
        
        return memories
    
    def extract_memorable_info(self, user_message: str, ai_response: str) -> bool:
        """
        Decide if this conversation should be stored in long-term memory.
        Stores if it contains personal information, preferences, or important facts.
        """
        important_keywords = [
            "prefer", "like", "dislike", "love", "hate", "remember",
            "my name", "i am", "i work", "i live", "favorite",
            "always", "never", "usually", "preference"
        ]
        
        text_to_check = (user_message + " " + ai_response).lower()
        
        # Store if any important keywords are present
        if any(keyword in text_to_check for keyword in important_keywords):
            return True
        
        # Store if message is longer than 50 words (likely contains info)
        if len(user_message.split()) > 50 or len(ai_response.split()) > 100:
            return True
        
        return False
    
    def get_context_for_prompt(self, session_id: str, user_query: str) -> str:
        """Combine short-term and long-term memory for context"""
        context_parts = []
        
        # Get short-term history
        short_term = self.get_short_term_history(session_id)
        if short_term:
            context_parts.append("Recent conversation:")
            for entry in short_term[-3:]:  # Last 3 exchanges
                context_parts.append(f"User: {entry['user']}\nAssistant: {entry['assistant']}")
        
        # Get long-term memories
        relevant_memories = self.retrieve_relevant_memories(user_query)
        if relevant_memories:
            context_parts.append("\nRelevant information from our past conversations:")
            for i, memory in enumerate(relevant_memories, 1):
                context_parts.append(f"{i}. {memory['content'][:300]}")
        
        return "\n\n".join(context_parts) if context_parts else "No previous context available."

    def clear_session(self, session_id: str):
        """Clear conversation history for a session"""
        key = self.get_session_key(session_id)
        self.redis_client.delete(key)
        self.conversation_memory.clear()