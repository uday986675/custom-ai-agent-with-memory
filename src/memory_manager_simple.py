# src/memory_manager_simple.py
import json
import redis
from datetime import datetime
from typing import List, Dict, Any, Optional
from src.config import Config

class MemoryManager:
    def __init__(self):
        # Initialize Redis for short-term memory
        self.redis_client = redis.from_url(Config.REDIS_URL, decode_responses=True)
        
        # ChromaDB is disabled (optional)
        self.chromadb_available = False
        print("ℹ️  Running with short-term memory only (Redis)")
        print("   Long-term memory (ChromaDB) is disabled")
    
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
    
    def get_short_term_history(self, session_id: str) -> List[Dict]:
        """Retrieve recent conversation history"""
        key = self.get_session_key(session_id)
        history = self.redis_client.lrange(key, 0, -1)
        return [json.loads(h) for h in history]
    
    def add_to_long_term(self, user_message: str, ai_response: str, metadata: Optional[Dict] = None):
        """Stub for long-term memory (disabled)"""
        # Long-term memory is disabled
        pass
    
    def retrieve_relevant_memories(self, query: str, top_k: int = 3) -> List[Dict]:
        """Stub for memory retrieval (disabled)"""
        return []
    
    def extract_memorable_info(self, user_message: str, ai_response: str) -> bool:
        """Decide if this conversation should be stored"""
        # Disabled for now
        return False
    
    def get_context_for_prompt(self, session_id: str, user_query: str) -> str:
        """Get short-term memory context only"""
        context_parts = []
        
        # Get short-term history
        short_term = self.get_short_term_history(session_id)
        if short_term:
            context_parts.append("Recent conversation:")
            for entry in short_term[-3:]:  # Last 3 exchanges
                context_parts.append(f"User: {entry['user']}\nAssistant: {entry['assistant']}")
        
        return "\n\n".join(context_parts) if context_parts else "No previous context available."

    def clear_session(self, session_id: str):
        """Clear conversation history for a session"""
        key = self.get_session_key(session_id)
        self.redis_client.delete(key)