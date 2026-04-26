import os
import base64
from pathlib import Path
import tempfile
from typing import Optional
import requests
from src.config import Config

class AudioHandler:
    def __init__(self):
        self.use_groq_whisper = Config.USE_GROQ_WHISPER
        self.groq_api_key = Config.GROQ_API_KEY
        
        if not self.use_groq_whisper:
            # Fallback to OpenAI Whisper
            import openai
            openai.api_key = os.getenv("OPENAI_API_KEY")  # Optional fallback
    
    def transcribe_audio(self, audio_bytes: bytes) -> Optional[str]:
        """Transcribe audio using GROQ Whisper API or fallback to OpenAI"""
        if self.use_groq_whisper:
            return self._transcribe_with_groq(audio_bytes)
        else:
            return self._transcribe_with_openai(audio_bytes)
    
    def _transcribe_with_groq(self, audio_bytes: bytes) -> Optional[str]:
        """Transcribe using GROQ's Whisper API"""
        try:
            # Save audio bytes to temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                tmp_file.write(audio_bytes)
                tmp_path = tmp_file.name
            
            # Prepare the file for upload
            with open(tmp_path, "rb") as audio_file:
                files = {
                    "file": ("audio.wav", audio_file, "audio/wav")
                }
                headers = {
                    "Authorization": f"Bearer {self.groq_api_key}"
                }
                
                # GROQ Whisper API endpoint
                response = requests.post(
                    "https://api.groq.com/openai/v1/audio/transcriptions",
                    headers=headers,
                    files=files,
                    data={"model": "whisper-large-v3"}
                )
            
            # Clean up temp file
            Path(tmp_path).unlink()
            
            if response.status_code == 200:
                result = response.json()
                return result.get("text", "")
            else:
                print(f"GROQ Whisper API error: {response.status_code} - {response.text}")
                return None
                
        except Exception as e:
            print(f"Error transcribing audio with GROQ: {e}")
            return None
    
    def _transcribe_with_openai(self, audio_bytes: bytes) -> Optional[str]:
        """Fallback to OpenAI Whisper API"""
        try:
            import openai
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                tmp_file.write(audio_bytes)
                tmp_path = tmp_file.name
            
            with open(tmp_path, "rb") as audio_file:
                transcript = openai.Audio.transcribe(
                    model="whisper-1",
                    file=audio_file
                )
            
            Path(tmp_path).unlink()
            return transcript.text
            
        except Exception as e:
            print(f"Error transcribing audio with OpenAI: {e}")
            return None
    
    def transcribe_from_file(self, file_path: str) -> Optional[str]:
        """Transcribe audio from file path"""
        try:
            with open(file_path, "rb") as audio_file:
                audio_bytes = audio_file.read()
            return self.transcribe_audio(audio_bytes)
        except Exception as e:
            print(f"Error transcribing audio file: {e}")
            return None