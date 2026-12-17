from pydantic import BaseModel, ConfigDict, Field


class ChatResponse(BaseModel):
    """The validated response shown to the student."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    answer: str = Field(
        min_length=1, description="The educational explanation or a polite refusal."
    )


def structured_response_text() -> dict:
    return {"format": {
        "type": "json_schema",
        "name": "educational_chat_response",
        "strict": True,
        "schema": ChatResponse.model_json_schema(),
    }}
