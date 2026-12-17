class InputGuardrailError(RuntimeError):
    """The input could not be checked safely."""


def classify_text(text: str) -> str:
    try:
        import ollama
        from httpx import HTTPError
    except ImportError as exc:
        raise InputGuardrailError("Run the chatbot in the resume environment to use Ollama.") from exc

    try:
        response = ollama.systemone(
            model="laya",
            state=text,
            questions={
                "category": {
                    "type": "choice",
                    "instructions": "What best describes this question?",
                    "criteria": {
                        "academic": "A question asking for factual knowledge, definitions, scientific concepts or explanations.",
                        "social": "A message intended for casual social conversation, personal relationships or entertainment.",
                    },
                }
            },
        )
        category = response.answers["category"].choice
    except (ollama.RequestError, ollama.ResponseError, HTTPError, OSError, KeyError, AttributeError, ValueError) as exc:
        raise InputGuardrailError("Could not classify the input with Ollama model laya.") from exc

    if category not in ("academic", "social"):
        raise InputGuardrailError("Ollama model laya returned an unknown category.")
    return category
