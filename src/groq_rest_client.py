# src/groq_rest_client.py
import os
import requests
from typing import List, Dict, Any
from dotenv import load_dotenv

load_dotenv()

class GroqRESTClient:
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        # Use a default model that is currently supported
        self.model = model or os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        self.base_url = "https://api.groq.com/openai/v1"
        
        if not self.api_key or self.api_key == "your_groq_api_key_here":
            print("⚠️  WARNING: GROQ_API_KEY not set in .env file")
    
    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.7) -> str:
        """Send chat messages to GROQ using direct REST API"""
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature
            }
            
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"]
            elif response.status_code == 400:
                error = response.json()
                error_msg = error.get('error', {}).get('message', '')
                if 'decommissioned' in error_msg:
                    return f"⚠️ The model '{self.model}' is decommissioned. Please update GROQ_MODEL in .env file to one of: llama-3.3-70b-versatile, llama-3.1-8b-instant, gemma2-9b-it"
                else:
                    return f"API Error: {error_msg}"
            else:
                return f"API Error {response.status_code}: {response.text}"
                
        except requests.exceptions.Timeout:
            return "Error: Request timeout. Please try again."
        except requests.exceptions.ConnectionError:
            return "Error: Cannot connect to GROQ API. Check your internet connection."
        except Exception as e:
            return f"Error: {str(e)}"
    
    def simple_query(self, prompt: str) -> str:
        """Simple query with system prompt"""
        messages = [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": prompt}
        ]
        return self.chat(messages)