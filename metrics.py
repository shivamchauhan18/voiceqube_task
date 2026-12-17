import os
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from langchain_core.messages import AIMessage

from settings import DEFAULT_MODEL, MODELS_WITH_CACHE_CONTROLS


def print_answer_status(
    *, cached: bool, seconds: float, source_question: str,
    combined_score: float | None = None,
) -> None:
    print(f"\n{'Cached Answer':22} {'Yes' if cached else 'No'}")
    print(f"{'New Answer':22} {'No' if cached else 'Yes'}")
    print(f"{'Response Time':22} {seconds:.3f} seconds")
    print(f"{'Source Question':22} {source_question}")
    if combined_score is not None:
        print(f"{'Combined Match Score':22} {combined_score:.3f}")


def load_pricing(model: str) -> dict[str, Decimal | None]:
    """Read Standard tier prices in USD per million tokens."""
    luna_rates = {
        "input": "0.10", "cache_read": "0.01", "cache_write_30m": "0.125",
        "cache_write_12h": "0.25", "output": "0.50",
    }
    prices = {}
    for field, rate in luna_rates.items():
        name = f"PRICE_{field.upper()}"
        value = os.getenv(name, rate if model == DEFAULT_MODEL else "").strip()
        if not value:
            prices[field] = None
            continue
        try:
            price = Decimal(value)
            if not price.is_finite() or price < 0:
                raise InvalidOperation
        except InvalidOperation:
            raise ValueError(f"{name} must be a nonnegative USD rate per million tokens.") from None
        prices[field] = price
    return prices


def token_cost(tokens: int | None, rate: Decimal | None, multiplier: int | Decimal = 1) -> Decimal | None:
    if tokens == 0:
        return Decimal(0) * multiplier
    if tokens is None or rate is None:
        return None
    return (tokens * rate / 1_000_000) * multiplier


def display(value: int | Decimal | str | None) -> str:
    if value is None:
        return "Unavailable"
    if isinstance(value, Decimal):
        return f"${value:.8f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


@dataclass
class SessionMetrics:
    settings: dict
    pricing: dict[str, Decimal | None]
    known_cost: Decimal | None = None
    incomplete_cost: bool = False

    def print_request(self, reply: AIMessage | None, seconds: float, *, prewarm: bool = False) -> None:
        metadata = reply.response_metadata if reply else {}
        usage = (reply.usage_metadata or {}) if reply else {}
        input_details = usage.get("input_token_details", {})
        output_details = usage.get("output_token_details", {})
        tier = metadata.get("service_tier")
        # LangChain prefixes usage details for these tiers. The configured rates are Standard.
        prefix = f"{tier}_" if tier in {"priority", "flex"} else ""
        model = metadata.get("model_name") or self.settings["model"]
        total_input = usage.get("input_tokens")
        cached = input_details.get(f"{prefix}cache_read")
        written = input_details.get(f"{prefix}cache_creation")
        output = usage.get("output_tokens")
        uncached = total_input - cached if total_input is not None and cached is not None else None
        share = f"{100 * cached / total_input:.2f}%" if cached is not None and total_input else None
        status = None if cached is None else ("HIT" if cached else "MISS")

        input_cost, write_cost, read_cost, output_cost = self.costs(
            total_input, cached, written, output, tier
        )
        known_components = [
            cost for cost in (input_cost, write_cost, read_cost, output_cost) if cost is not None
        ]
        subtotal = sum(known_components, Decimal(0))
        request_cost = subtotal if len(known_components) == 4 else None
        # Show any known subtotal while keeping an incomplete session distinguishable.
        if known_components:
            self.known_cost = (self.known_cost or Decimal(0)) + subtotal
        self.incomplete_cost |= request_cost is None
        session_cost = display(self.known_cost)
        if self.incomplete_cost and self.known_cost is not None:
            session_cost = f"Unavailable (known subtotal {session_cost})"

        title = "Prewarm Metrics" if prewarm else "Request Metrics"
        print(f"\n------------ {title} ------------")
        for label, value in (
            ("Model", model),
            ("Input tokens", total_input),
            ("Uncached input tokens", uncached),
            ("Cache creation tokens", written),
            ("Cache read tokens", cached),
            ("Output tokens", output),
            ("Reasoning tokens", output_details.get(f"{prefix}reasoning")),
            ("Total tokens", usage.get("total_tokens")),
            ("Cache status", status),
            ("Cache percentage", share),
            ("Input cost", input_cost),
            ("Cache creation cost", write_cost),
            ("Cache read cost", read_cost),
            ("Output cost", output_cost),
            ("Request cost", request_cost),
            ("Model latency", f"{seconds:.2f} seconds"),
            ("Session cost", session_cost),
        ):
            print(f"{label:22} {display(value)}")
        print("-----------------------------------------")

    def costs(
        self,
        total_input: int | None,
        cached: int | None,
        written: int | None,
        output: int | None,
        tier: str | None,
    ) -> tuple[Decimal | None, ...]:
        if tier not in {None, "auto", "default", "standard"}:
            return None, None, None, None
        # Omitted counters stay unavailable in the report. Disabled caches and legacy
        # models still have a known zero charge for operations they cannot perform.
        if total_input is not None:
            if not self.settings["prompt_cache_enabled"]:
                cached = 0 if cached is None else cached
            if (
                not self.settings["prompt_cache_enabled"]
                or self.settings["model"] not in MODELS_WITH_CACHE_CONTROLS
            ):
                written = 0 if written is None else written

        ordinary = None
        if total_input is not None and cached is not None and written is not None:
            ordinary = total_input - cached - written
            if ordinary < 0:
                return None, None, None, None

        prices = self.pricing
        write_rate = prices["cache_write_12h" if self.settings["prompt_cache_ttl"] == "12h" else "cache_write_30m"]
        long_luna_input = (
            self.settings["model"] == DEFAULT_MODEL and total_input is not None and total_input > 272_000
        )
        input_multiplier = 2 if long_luna_input else 1
        output_multiplier = Decimal("1.5") if long_luna_input else Decimal(1)
        return (
            token_cost(ordinary, prices["input"], input_multiplier),
            token_cost(written, write_rate, input_multiplier),
            token_cost(cached, prices["cache_read"], input_multiplier),
            token_cost(output, prices["output"], output_multiplier),
        )
