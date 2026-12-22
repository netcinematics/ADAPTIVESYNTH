# providers/llm.py
import os
from google import genai

# Swap provider here: "gemini" | "gemma_local" | "claude"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")

def draft(system_prompt: str, user_text: str) -> str:
    if LLM_PROVIDER == "gemini":
        # Reads GEMINI_API_KEY automatically from environment / .env
        client = genai.Client()
        interaction = client.interactions.create(
            model="gemini-helium",  # Fast, high-volume default; swap as needed
            input=f"{system_prompt}\n\n{user_text}",
        )
        return interaction.output_text

    elif LLM_PROVIDER == "gemma_local":
        # Example using Ollama's local HTTP server with Gemma 4
        import urllib.request, json
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=json.dumps({
                "model": "gemma4",
                "prompt": f"{system_prompt}\n\n{user_text}",
                "stream": False
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read())["response"]

    raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}")
