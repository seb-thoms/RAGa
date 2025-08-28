"""Ollama LLM client"""
import time
from typing import Optional, Dict, Any

import requests
from src.config import Config


class OllamaClient:
    def __init__(self, host: str = Config.OLLAMA_HOST, model: str = Config.DEFAULT_LLM_MODEL, timeout: int = 60):
        self.host = host
        self.timeout = timeout
        self.model = model
        self.api_generate = f"{self.host}/api/generate"

    def is_available(self) -> bool:
        """Check if Ollama service is running"""
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False

    def generate(self, prompt: str, system_prompt: Optional[str] = None, temperature: float = 0.7,
                 max_tokens: int = 2000) -> Dict[str, Any]:
        """Generates text using Ollama"""

        # Combine system and user prompts
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"System: {system_prompt}\n\nUser: {prompt}\n\nAssistant:"

        payload = {
            "model": self.model,
            "prompt": full_prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }

        start_time = time.time()

        try:
            response = requests.post(
                self.api_generate,
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()

            result = response.json()

            return {
                "success": True,
                "response": result["response"],
                "model": result["model"],
                "generation_time": time.time() - start_time,
                "prompt_eval_count": result.get("prompt_eval_count", 0),
                "eval_count": result.get("eval_count", 0)
            }

        except requests.exceptions.Timeout:
            return {
                "success": False,
                "error": "Request timed out - try a shorter prompt or increase timeout"
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
