from langchain_groq import ChatGroq
from langchain.schema import SystemMessage, HumanMessage, AIMessage
from langchain.callbacks.base import BaseCallbackHandler
from typing import List, Dict, Any
from src.memory_manager import MemoryManager
from src.config import Config

class StreamingCallback(BaseCallbackHandler):
    """Callback handler for streaming responses"""
    def __init__(self):
        self.tokens = []
    
    def on_llm_new_token(self, token: str, **kwargs) -> None:
        self.tokens.append(token)

class CustomAgent:
    def __init__(self):
        # Initialize GROQ LLM
        self.llm = ChatGroq(
            model_name=Config.GROQ_MODEL,
            temperature=0.7,
            streaming=True,
            groq_api_key=Config.GROQ_API_KEY
        )
        self.memory_manager = MemoryManager()
    
    def get_system_prompt(self, context: str) -> str:
        """Generate system prompt with memory context"""
        base_prompt = """You are a helpful AI assistant with memory capabilities. 
You can remember past conversations and important information about users.

Guidelines:
1. Use the provided conversation context to personalize your responses
2. Reference previous conversations when relevant
3. Be warm and conversational
4. If you learn new important information, remember it for future conversations
5. Ask clarifying questions when needed

"""
        if context and context != "No previous context available.":
            return base_prompt + f"\n\nContext from memory:\n{context}\n\nBased on this context, provide a helpful response:"
        else:
            return base_prompt + "\n\nProvide a helpful response:"
    
    def process_message(self, session_id: str, user_message: str, store_in_memory: bool = True) -> str:
        """Process user message and generate response with memory"""
        
        # Retrieve relevant context from memory
        context = self.memory_manager.get_context_for_prompt(session_id, user_message)
        
        # Generate system prompt with context
        system_prompt = self.get_system_prompt(context)
        
        # Get recent short-term history
        short_term_history = self.memory_manager.get_short_term_history(session_id)
        
        # Prepare messages for LLM
        messages = [SystemMessage(content=system_prompt)]
        
        # Add recent conversation history
        for entry in short_term_history[-5:]:  # Last 5 exchanges for context
            messages.append(HumanMessage(content=entry['user']))
            messages.append(AIMessage(content=entry['assistant']))
        
        # Add current message
        messages.append(HumanMessage(content=user_message))
        
        # Get response from LLM
        response = self.llm.invoke(messages)
        ai_response = response.content
        
        # Store in short-term memory
        self.memory_manager.add_to_short_term(session_id, user_message, ai_response)
        
        # Store in long-term memory if appropriate
        if store_in_memory and self.memory_manager.extract_memorable_info(user_message, ai_response):
            self.memory_manager.add_to_long_term(user_message, ai_response, {
                "session_id": session_id,
                "type": "important_conversation"
            })
        
        return ai_response
    
    def clear_memory(self, session_id: str):
        """Clear conversation memory for a session"""
        self.memory_manager.clear_session(session_id)
    
    def get_memory_stats(self, session_id: str) -> Dict[str, Any]:
        """Get memory statistics"""
        short_term = self.memory_manager.get_short_term_history(session_id)
        long_term_count = self.memory_manager.collection.count()
        
        return {
            "short_term_messages": len(short_term),
            "long_term_memories": long_term_count,
            "session_active": len(short_term) > 0
        }