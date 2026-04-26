# src/groq_client.py
import os
from groq import Groq
from typing import List, Dict, Any

class GroqDirectClient:
    def __init__(self, api_key: str = None, model: str = "mixtral-8x7b-32768"):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.model = model
        self.client = Groq(api_key=self.api_key)
    
    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.7) -> str:
        """Send chat messages to GROQ"""
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
            )
            return completion.choices[0].message.content
        except Exception as e:
            print(f"GROQ API error: {e}")
            return f"Error: {e}"
    
    def simple_query(self, prompt: str) -> str:
        """Simple query with system prompt"""
        messages = [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": prompt}
        ]
        return self.chat(messages)