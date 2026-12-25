from pathlib import Path
import litert_lm

MODEL_PATH = "./models/gemma-4-E2B-it.litertlm"


def init_test(model_path: str = MODEL_PATH) -> str:
    """Verify the local .litertlm model file exists and confirm engine load."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing local model at: {path}")

    with litert_lm.Engine(str(path), backend=litert_lm.Backend.CPU()):
        return "CONNECTED"


def generate_text(prompt: str, system_instruction: str = "Be direct and concise.") -> str:
    """Minimal smoke-test generation against ./models/gemma-4-E2B-it.litertlm."""
    path = Path(MODEL_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"Missing local model at: {path}")

    messages = [litert_lm.Message.system(system_instruction)] if system_instruction else None

    with litert_lm.Engine(str(path), backend=litert_lm.Backend.CPU()) as engine:
        with engine.create_conversation(messages=messages) as conversation:
            response = conversation.send_message(prompt)

    parts = [
        item.get("text", "")
        for item in response.get("content", [])
        if item.get("type") == "text"
    ]
    return "".join(parts).strip()


if __name__ == "__main__":
    print(init_test())
    print(generate_text("Reply with: SMOKE_OK"))
