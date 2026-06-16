import requests
import os
from dotenv import load_dotenv

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-r1:7b")
OLLAMA_URL = "http://localhost:11434/api/generate"


def ask_deepseek(prompt: str) -> str:
    payload = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        return data.get("response", "No response received.")
    except requests.exceptions.ConnectionError:
        return "Error: Ollama is not running. Please start it with 'ollama serve'."
    except requests.exceptions.Timeout:
        return "Error: DeepSeek took too long to respond."
    except Exception as e:
        return f"Unexpected error: {str(e)}"