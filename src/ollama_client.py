import requests

_CACHE = {}

OLLAMA_URL = "http://localhost:11434/api/chat"

def ask_ollama(prompt: str, model: str = "llama3.1:latest") -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "stream": False
    }

    response = requests.post(OLLAMA_URL, json=payload)

    if response.status_code != 200:
        print("Status:", response.status_code)
        print("Error:", response.text)
        response.raise_for_status()

    return response.json()["message"]["content"].strip()
