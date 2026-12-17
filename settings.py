import os
from math import isfinite


DEFAULT_MODEL = "gpt-6-luna"
MODELS_WITH_NONE = {DEFAULT_MODEL, "gpt-6.1-terra"}
MODELS_WITH_CACHE_CONTROLS = MODELS_WITH_NONE | {
    "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra",
}


def env_text(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def env_flag(name: str, default: str) -> bool:
    value = env_text(name, default).lower()
    if value in {"true", "1", "yes", "on", "t", "y"}:
        return True
    if value in {"false", "0", "no", "off", "f", "n"}:
        return False
    raise ValueError(f"{name} must be true or false.")


def load_settings() -> dict:
    temperature_text = env_text("TEMPERATURE", "0.2")
    try:
        temperature = float(temperature_text) if temperature_text else None
        max_tokens = int(env_text("MAX_TOKENS", "2048"))
        timeout = float(env_text("TIMEOUT", "30"))
        max_retries = int(env_text("MAX_RETRIES", "2"))
    except ValueError as exc:
        raise ValueError("TEMPERATURE, MAX_TOKENS, TIMEOUT, and MAX_RETRIES must be numeric.") from exc

    if temperature is not None and not 0 <= temperature <= 2:
        raise ValueError("TEMPERATURE must be between 0 and 2.")
    if max_tokens < 1 or not isfinite(timeout) or timeout <= 0 or max_retries < 0:
        raise ValueError("MAX_TOKENS and TIMEOUT must be positive, and MAX_RETRIES cannot be negative.")

    settings = {
        "model": env_text("OPENAI_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL,
        "reasoning_effort": env_text("REASONING_EFFORT", "none") or None,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "timeout": timeout,
        "max_retries": max_retries,
        "prompt_cache_enabled": env_flag("PROMPT_CACHE_ENABLED", "true"),
        "prompt_cache_key": env_text("PROMPT_CACHE_KEY", "educational-chatbot-v2") or None,
        "prompt_cache_mode": env_text("PROMPT_CACHE_MODE", "explicit"),
        "prompt_cache_ttl": env_text("PROMPT_CACHE_TTL", "30m") or None,
        "prompt_cache_prewarm": env_flag("PROMPT_CACHE_PREWARM", "false"),
    }
    validate_settings(settings)
    return settings


def validate_settings(settings: dict) -> None:
    model = settings["model"]
    effort = settings["reasoning_effort"]
    temperature = settings["temperature"]
    cache_enabled = settings["prompt_cache_enabled"]
    prewarm = settings["prompt_cache_prewarm"]
    mode = settings["prompt_cache_mode"]
    ttl = settings["prompt_cache_ttl"]

    if effort not in {None, "none", "low", "medium", "high", "xhigh", "max"}:
        raise ValueError("REASONING_EFFORT must be none, low, medium, high, xhigh, max, or blank.")
    if mode not in {"explicit", "implicit"} or ttl not in {None, "30m", "12h"}:
        raise ValueError("PROMPT_CACHE_MODE must be explicit or implicit, and TTL must be 30m, 12h, or blank.")
    if len(settings["prompt_cache_key"] or "") > 64:
        raise ValueError("PROMPT_CACHE_KEY must be at most 64 characters.")
    if prewarm and not cache_enabled:
        raise ValueError("Prewarming requires PROMPT_CACHE_ENABLED=true.")
    if model == DEFAULT_MODEL and settings["max_tokens"] > 128_000:
        raise ValueError("GPT-6 Luna supports MAX_TOKENS up to 128000.")

    if model in MODELS_WITH_CACHE_CONTROLS:
        if effort == "none" and model not in MODELS_WITH_NONE:
            raise ValueError("This model does not support REASONING_EFFORT=none.")
        if temperature is not None and effort != "none":
            raise ValueError("Set TEMPERATURE only with REASONING_EFFORT=none for this model.")
        return

    if effort is not None or temperature is not None:
        raise ValueError("Leave REASONING_EFFORT and TEMPERATURE blank for this model.")
    if not cache_enabled or mode != "implicit" or prewarm or ttl is not None:
        raise ValueError(
            "For this model, use implicit caching with PROMPT_CACHE_ENABLED=true, "
            "PROMPT_CACHE_PREWARM=false and PROMPT_CACHE_TTL blank."
        )


def cache_options(settings: dict, *, prewarm: bool = False) -> dict:
    if not settings["prompt_cache_enabled"]:
        # Explicit mode with no marked blocks disables native caching.
        return {"prompt_cache_options": {"mode": "explicit"}}

    kwargs = {}
    if key := settings["prompt_cache_key"]:
        kwargs["prompt_cache_key"] = key
    if settings["model"] in MODELS_WITH_CACHE_CONTROLS:
        options = {"mode": settings["prompt_cache_mode"]}
        if ttl := settings["prompt_cache_ttl"]:
            options["ttl"] = ttl
        if prewarm:
            options["prewarm"] = True
        kwargs["prompt_cache_options"] = options
    return kwargs
