# providers/llm.py
import json
from pathlib import Path
from google import genai
from google.genai import types
from core.schemas import SceneManifest

def generate_scene_manifest(
    source_markdown: str,
    out_json: Path,
    model: str = "gemini-2.5-flash",
) -> SceneManifest:
    # Reads GEMINI_API_KEY automatically from environment / .env
    client = genai.Client()

    system_prompt = (
        "You are a technical video director. Convert the author's Markdown post into "
        "a crisp, multi-scene YouTube script and visual plan. Preserve the author's "
        "exact terminology and thesis—do not add generic filler or fluff."
    )

    response = client.models.generate_content(
        model=model,
        contents=source_markdown,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=SceneManifest,
            temperature=0.4,
        ),
    )

    # response.parsed is already a validated SceneManifest instance
    manifest: SceneManifest = response.parsed

    # Save to disk so you can inspect/edit before spending TTS credits (Human Review Gate)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(manifest.model_dump(), indent=2),
        encoding="utf-8",
    )
    return manifest
