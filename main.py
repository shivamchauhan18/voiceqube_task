import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from zipfile import BadZipFile

from dotenv import load_dotenv
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, BaseMessage, ChatMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import APIError
from pydantic import ValidationError

from img_input_guardrail import extract_image_text, image_path_from_input
from metrics import SessionMetrics, load_pricing, print_answer_status
from prompts import CHAT_PROMPT
from schemas import ChatResponse, structured_response_text
from settings import MODELS_WITH_CACHE_CONTROLS, cache_options, load_settings
from text_input_guardrail import InputGuardrailError, classify_text
from vector_store import BRANCHES, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL, BranchVectorStore


STORE_ERRORS = (APIError, OSError, RuntimeError, ValueError, BadZipFile, KeyError)


def prepare_prompt(settings: dict, format_instructions: str) -> tuple[ChatPromptTemplate, BaseMessage]:
    # Freeze the existing system prompt and schema instructions once per session.
    static = CHAT_PROMPT.format_messages(
        format_instructions=format_instructions, history=[], question=""
    )[0]
    if settings["model"] in MODELS_WITH_CACHE_CONTROLS:
        block = {"type": "text", "text": str(static.content)}
        if settings["prompt_cache_enabled"] and settings["prompt_cache_mode"] == "explicit":
            block["prompt_cache_breakpoint"] = {"mode": "explicit"}
        static = ChatMessage(role="developer", content=[block])
    return ChatPromptTemplate.from_messages([static, *CHAT_PROMPT.messages[1:]]), static


def request_model(model: Runnable, payload: list[BaseMessage] | dict, **options) -> tuple[AIMessage | None, float]:
    started = perf_counter()
    try:
        reply = model.invoke(payload, **options)
    except (APIError, ValueError) as exc:
        elapsed = perf_counter() - started
        # Show the provider code without exposing request data or credentials.
        code = exc.code if isinstance(exc, APIError) else None
        detail = f" ({code})" if code else ""
        print(f"The OpenAI request failed{detail}. Check your API and model settings or try again.")
        return None, elapsed
    return reply, perf_counter() - started


def parse_answer(reply: AIMessage, parser: PydanticOutputParser) -> str | None:
    finish = reply.response_metadata.get("normalized_finish_reason")
    incomplete = reply.response_metadata.get("incomplete_details") or {}
    if finish == "length" or incomplete.get("reason") == "max_output_tokens":
        print("The response reached the output token limit. Increase MAX_TOKENS or ask for a shorter answer.")
        return None
    if (
        finish in {"refusal", "content_filter"}
        or incomplete.get("reason") == "content_filter"
        or any(block.get("type") == "refusal" for block in reply.content_blocks)
    ):
        print("OpenAI declined to answer this question. Try another educational question.")
        return None
    try:
        return parser.invoke(reply).answer
    except (OutputParserException, ValidationError):
        print("OpenAI returned a response in an unexpected format. Please try again.")
        return None


def select_branch() -> str | None:
    print("Select your branch.")
    choices = {}
    for number, branch in enumerate(BRANCHES, start=1):
        print(f"{number}. {branch}")
        choices[str(number)] = branch
        choices[branch.casefold()] = branch
    while True:
        try:
            selection = input("Branch: ").strip().casefold()
        except (EOFError, KeyboardInterrupt):
            return None
        if selection in {"exit", "quit"}:
            return None
        if selection in choices:
            return choices[selection]
        print("Enter a branch number from 1 to 4 or type its name.")


def main() -> None:
    # Look next to this script so setup works from any working directory.
    load_dotenv(Path(__file__).with_name(".env"))
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("Set OPENAI_API_KEY in .env before starting.")
        return

    try:
        settings = load_settings()
        pricing = load_pricing(settings["model"])
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        return

    branch = select_branch()
    if branch is None:
        print("\nGoodbye!")
        return

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        dimensions=EMBEDDING_DIMENSIONS,
        api_key=api_key,
        request_timeout=settings["timeout"],
        max_retries=settings["max_retries"],
    )
    directory = Path(os.getenv("FAISS_STORE_DIR") or Path(__file__).with_name("faiss_stores"))
    stores = {name: BranchVectorStore(directory, name, embeddings) for name in BRANCHES}
    try:
        for store in stores.values():
            store.initialize()
    except (OSError, RuntimeError):
        print("Could not initialize the branch FAISS stores. Check the storage directory.")
        return

    effort = settings["reasoning_effort"]
    model = ChatOpenAI(
        model=settings["model"],
        api_key=api_key,
        temperature=settings["temperature"],
        reasoning={"effort": effort} if effort else None,
        max_tokens=settings["max_tokens"],
        timeout=settings["timeout"],
        max_retries=settings["max_retries"],
        use_responses_api=True,
        store=False,
    )
    parser = PydanticOutputParser(pydantic_object=ChatResponse)
    prompt, static_message = prepare_prompt(settings, parser.get_format_instructions())
    format_options = {"text": structured_response_text()} if settings["model"] in MODELS_WITH_CACHE_CONTROLS else {}
    # Keep the raw AIMessage for usage reporting, including when parsing fails.
    chain = prompt | model.bind(**format_options, **cache_options(settings))
    metrics = SessionMetrics(settings, pricing)

    try:
        if settings["prompt_cache_prewarm"]:
            reply, elapsed = request_model(
                model, [static_message], **format_options, **cache_options(settings, prewarm=True)
            )
            metrics.print_request(reply, elapsed, prewarm=True)
        run_session(branch, stores[branch], chain, parser, metrics)
    except KeyboardInterrupt:
        pass
    print("\nGoodbye!")


def run_session(
    branch: str, store: BranchVectorStore, chain: Runnable,
    parser: PydanticOutputParser, metrics: SessionMetrics,
) -> None:
    session_id = str(uuid4())
    history: list[BaseMessage] = []
    preferred_session = None

    print(f"\n{branch} selected. Session ID: {session_id}")
    print("Ask a question or enter /image followed by an image path. Type exit or quit to leave.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except EOFError:
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            print("Please enter a question.")
            continue

        question_started = perf_counter()
        try:
            image_path = image_path_from_input(question)
            if image_path is not None:
                question = extract_image_text(image_path)
            category = classify_text(question)
        except InputGuardrailError as exc:
            print(f"Input check failed. {exc}")
            continue

        print(f"Category: {category}")
        if category != "academic":
            print("Please ask an academic question.")
            continue

        try:
            record, vector, combined_score = store.lookup(question, preferred_session=preferred_session)
        except STORE_ERRORS:
            print("Could not search saved answers. Asking the model.")
            record = vector = combined_score = None
        reply = None
        if record is not None:
            preferred_session = preferred_session or record.get("session_id")
            answer = record["answer"]
            source_question = record["question"]
        else:
            reply, elapsed = request_model(chain, {"question": question, "history": history})
            answer = parse_answer(reply, parser) if reply is not None else None
            if answer is None:
                metrics.print_request(reply, elapsed)
                continue
            source_question = question

        history.extend([HumanMessage(content=question), AIMessage(content=answer)])
        print(f"\nAssistant: {answer}")
        response_seconds = perf_counter() - question_started
        if reply is not None:
            metrics.print_request(reply, elapsed)
        print_answer_status(
            cached=record is not None,
            seconds=response_seconds,
            source_question=source_question,
            combined_score=combined_score,
        )
        if record is not None:
            continue

        try:
            store.add(
                question, answer, session_id=session_id, turn_number=len(history) // 2,
                vector=vector,
            )
        except KeyboardInterrupt:
            print("Saving interrupted.")
            break
        except STORE_ERRORS:
            print(f"Could not save this question and answer to the {branch} FAISS store.")


if __name__ == "__main__":
    main()
