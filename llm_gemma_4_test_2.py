# Rule-Lock & Zero-Drift Test (Linguistic Fidelity)
# What it tests: Can the model honor invented vocabulary and morphological rules from aWORDZa / ALPHABITZA without "autocorrecting" them into standard dictionary meanings?
# Prompt shape: Give one invented term + its exact TXTZ rule, and ask the model to explain it in 2 sentences without redefining it using a generic synonym or altering its spelling.
# Format-Strict Transformation Test (Substack Note vs. Post)
# What it tests: Can the model compress a raw concept into two strictly separated, usable publishing formats in one pass?
# Prompt shape: Feed one short paragraph and demand: TITLE: (max 8 words), NOTE: (1 single-idea punchy thought, max 2 sentences), and OUTLINE: (3 bullets)—zero preamble, zero sign-off.
# Analogy & Structural Synthesis Test (Polymath Stress Test)
# What it tests: Can a small local 2B model spot underlying symmetry between two domains instead of just summarizing?
# Prompt shape: Ask for one structural analogy linking two concepts you actually bridge (e.g., a flat Python script architecture and semantic exactification in language), 
# then ask for one flaw where that analogy breaks.

from pathlib import Path
import litert_lm

MODEL_PATH = "./models/gemma-4-E2B-it.litertlm"
DEFAULT_SYSTEM = "Be direct, exact, and follow every formatting rule strictly."

# Reusable 3-Prompt Evaluation Suite (swap text inline as your TXTZ ontology grows)
TEST_PROMPTS = [
    (
        "1_RULE_LOCK_ZERO_DRIFT",
        (
            "Rule: The term 'aSPARKa' means an intentional ignition of inquiry inside ambiguity. "
            "Task: Explain 'aSPARKa' in exactly 2 sentences. "
            "Constraint: Keep the exact spelling 'aSPARKa' and do NOT redefine it using generic synonyms like 'idea' or 'motivation'."
        ),
    ),
    (
        "2_FORMAT_STRICT_NOTE_AND_POST",
        (
            "Source text: Flat sibling scripts beat premature folders during early AI experiments. "
            "Test one capability per file, keep config inline, and only abstract when pain forces it.\n\n"
            "Output ONLY these three labeled sections with zero preamble:\n"
            "TITLE: (max 8 words)\n"
            "NOTE: (1 crisp Substack Note, max 2 sentences)\n"
            "OUTLINE: (3 short bullet points)"
        ),
    ),
    (
        "3_STRUCTURAL_ANALOGY",
        (
            "Give ONE structural analogy linking 'flat Python script architecture' and "
            "'semantic exactification in language'. Then state ONE specific flaw where that analogy breaks. "
            "Keep the entire response under 5 sentences."
        ),
    ),
]


def init_test(model_path: str = MODEL_PATH) -> str:
    """Verify the local .litertlm model file exists and confirm engine load."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing local model at: {path}")

    with litert_lm.Engine(str(path), backend=litert_lm.Backend.CPU()):
        return "CONNECTED"


def run_eval_suite(
    prompts: list[tuple[str, str]] = TEST_PROMPTS,
    model_path: str = MODEL_PATH,
    system_instruction: str = DEFAULT_SYSTEM,
) -> dict[str, str]:
    """Run all evaluation prompts in sequence against a single loaded engine."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing local model at: {path}")

    results: dict[str, str] = {}
    messages = [litert_lm.Message.system(system_instruction)] if system_instruction else None

    with litert_lm.Engine(str(path), backend=litert_lm.Backend.CPU()) as engine:
        for test_name, prompt in prompts:
            print(f"\n=== {test_name} ===")
            with engine.create_conversation(messages=messages) as conversation:
                response = conversation.send_message(prompt)

            parts = [
                item.get("text", "")
                for item in response.get("content", [])
                if item.get("type") == "text"
            ]
            output = "".join(parts).strip()
            results[test_name] = output
            print(output)

    return results


if __name__ == "__main__":
    print(init_test())
    run_eval_suite()
