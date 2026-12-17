"""Serve the React chatbot and its session API on localhost."""

import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from filelock import FileLock, Timeout
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel

from img_input_guardrail import IMAGE_EXTENSIONS, extract_image_text
from main import STORE_ERRORS, parse_answer, prepare_prompt, request_model
from metrics import SessionMetrics, load_pricing
from schemas import ChatResponse, structured_response_text
from settings import MODELS_WITH_CACHE_CONTROLS, cache_options, load_settings
from text_input_guardrail import InputGuardrailError, classify_text
from vector_store import BRANCHES, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL, BranchVectorStore


ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
STORE_DIR = Path(os.getenv("FAISS_STORE_DIR") or ROOT / "faiss_stores")
DATABASE = Path(os.getenv("WEB_SESSION_DB") or STORE_DIR / "web_sessions.sqlite3")
FRONTEND = ROOT / "frontend" / "dist"
MAX_IMAGE_BYTES = 15 * 1024 * 1024
LOGGER = logging.getLogger(__name__)
COST_FIELDS = ("input_cost", "cache_creation_cost", "cache_read_cost", "output_cost")

app = FastAPI(title="Study Desk")
app.mount("/assets", StaticFiles(directory=FRONTEND / "assets", check_dir=False), name="assets")


class NewSession(BaseModel):
    branch: str


@lru_cache(maxsize=1)
def initialize_database() -> None:
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE, timeout=30)
    try:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY, branch TEXT NOT NULL, created_at TEXT,
                preferred_session TEXT, prewarm TEXT
            );
            CREATE TABLE IF NOT EXISTS turns (
                session_id TEXT NOT NULL, number INTEGER NOT NULL,
                question TEXT NOT NULL, answer TEXT NOT NULL,
                details TEXT NOT NULL,
                PRIMARY KEY (session_id, number),
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            );
        """)
    finally:
        connection.close()


@contextmanager
def database():
    initialize_database()
    connection = sqlite3.connect(DATABASE, timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def import_saved_sessions() -> None:
    """Make terminal conversations available using the session IDs in FAISS."""
    saved = []
    for branch, slug in BRANCHES.items():
        try:
            with ZipFile(STORE_DIR / f"{slug}.zip") as archive:
                records = json.loads(archive.read("records.json"))
        except FileNotFoundError:
            continue
        except (OSError, BadZipFile, ValueError, KeyError):
            LOGGER.warning("Could not load session records for %s", branch)
            continue
        for record in records:
            if record.get("session_id") and isinstance(record.get("turn_number"), int):
                saved.append((branch, record))

    # Existing web records include metrics. Import only missing turns.
    with database() as connection:
        connection.executemany(
            "INSERT OR IGNORE INTO sessions (id, branch) VALUES (?, ?)",
            ((record["session_id"], branch) for branch, record in saved),
        )
        connection.executemany(
            "INSERT OR IGNORE INTO turns VALUES (?, ?, ?, ?, ?)",
            ((r["session_id"], r["turn_number"], r["question"], r["answer"],
              json.dumps({"using_llm": True, "source_question": r["question"], "metrics": None}))
             for _, r in saved),
        )


def session_data(session_id: str) -> tuple[sqlite3.Row, list[dict]]:
    with database() as connection:
        session = connection.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        turns = connection.execute(
            "SELECT * FROM turns WHERE session_id = ? ORDER BY number", (session_id,)
        ).fetchall()
    if session is None:
        raise HTTPException(404, "Session not found.")
    return session, [
        {"number": row["number"], "question": row["question"], "answer": row["answer"], **json.loads(row["details"])}
        for row in turns
    ]


@lru_cache(maxsize=1)
def chat_runtime():
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise HTTPException(503, "Set OPENAI_API_KEY in .env before sending a question.")
    try:
        settings = load_settings()
        pricing = SessionMetrics(settings, load_pricing(settings["model"]))
        embeddings = OpenAIEmbeddings(
            model=EMBEDDING_MODEL, dimensions=EMBEDDING_DIMENSIONS, api_key=key,
            request_timeout=settings["timeout"], max_retries=settings["max_retries"],
        )
        effort = settings["reasoning_effort"]
        model = ChatOpenAI(
            model=settings["model"], api_key=key, temperature=settings["temperature"],
            reasoning={"effort": effort} if effort else None, max_tokens=settings["max_tokens"],
            timeout=settings["timeout"], max_retries=settings["max_retries"],
            use_responses_api=True, store=False,
        )
    except (ValueError, OSError) as exc:
        raise HTTPException(503, "The chat configuration could not be loaded. Check .env.") from exc

    parser = PydanticOutputParser(pydantic_object=ChatResponse)
    prompt, static_message = prepare_prompt(settings, parser.get_format_instructions())
    response_format = {"text": structured_response_text()} if settings["model"] in MODELS_WITH_CACHE_CONTROLS else {}
    chain = prompt | model.bind(**response_format, **cache_options(settings))
    prewarm = model.bind(**response_format, **cache_options(settings, prewarm=True)) if settings["prompt_cache_prewarm"] else None
    return embeddings, pricing, parser, chain, prewarm, static_message


def request_metrics(reply, latency: float, pricing: SessionMetrics) -> dict:
    usage = (reply.usage_metadata or {}) if reply is not None else {}
    metadata = reply.response_metadata if reply is not None else {}
    tier = metadata.get("service_tier")
    prefix = f"{tier}_" if tier in {"priority", "flex"} else ""
    input_tokens = usage.get("input_tokens")
    input_details = usage.get("input_token_details") or {}
    read = input_details.get(f"{prefix}cache_read")
    written = input_details.get(f"{prefix}cache_creation")
    output = usage.get("output_tokens")
    costs = pricing.costs(input_tokens, read, written, output, tier)
    known_costs = [cost for cost in costs if cost is not None]
    return {
        "model": metadata.get("model_name") or pricing.settings["model"],
        "input_tokens": input_tokens,
        "uncached_input_tokens": input_tokens - read if input_tokens is not None and read is not None else None,
        "cache_creation_tokens": written, "cache_read_tokens": read,
        "output_tokens": output, "total_tokens": usage.get("total_tokens"),
        "reasoning_tokens": (usage.get("output_token_details") or {}).get(f"{prefix}reasoning"),
        "cache_status": None if read is None else "HIT" if read else "MISS",
        "cache_percentage": 100 * read / input_tokens if input_tokens and read is not None else None,
        **{label: str(cost) if cost is not None else None for label, cost in zip(COST_FIELDS, costs, strict=True)},
        "request_cost": str(sum(known_costs, Decimal(0))) if len(known_costs) == len(COST_FIELDS) else None,
        "model_latency": latency,
    }


def set_session_cost(metrics: dict, history: list[dict], prewarm_metrics: dict | None) -> None:
    total = Decimal(0)
    complete = True
    for entry in [prewarm_metrics or {"request_cost": "0"}, *(turn["metrics"] for turn in history), metrics]:
        if entry is None or entry.get("request_cost") is None:
            complete = False
            total += sum((Decimal(entry[key]) for key in COST_FIELDS if entry and entry.get(key) is not None), Decimal(0))
        else:
            total += Decimal(entry["request_cost"])
    metrics["session_cost"] = str(total) if complete else None
    metrics["known_session_cost"] = str(total) if not complete and total else None


def checked_question(text: str, image: UploadFile | None) -> str:
    text = text.strip()
    try:
        if image is not None:
            suffix = Path(image.filename or "").suffix.lower()
            if suffix not in IMAGE_EXTENSIONS:
                raise HTTPException(422, "Choose a supported image file.")
            contents = image.file.read(MAX_IMAGE_BYTES + 1)
            if len(contents) > MAX_IMAGE_BYTES:
                raise HTTPException(413, "Choose an image smaller than 15 MB.")
            with TemporaryDirectory() as directory:
                path = Path(directory) / f"image{suffix}"
                path.write_bytes(contents)
                extracted = extract_image_text(path)
            text = f"{text}\n\n{extracted}" if text else extracted
        if not text:
            raise HTTPException(422, "Enter a question or attach an image.")
        if classify_text(text) != "academic":
            raise HTTPException(422, "Please ask an academic question.")
    except InputGuardrailError as exc:
        raise HTTPException(422, str(exc)) from exc
    return text


@app.get("/")
def home():
    entry = FRONTEND / "index.html"
    if not entry.is_file():
        raise HTTPException(503, "Build the frontend with npm install and npm run build in frontend/.")
    return FileResponse(entry)


@app.get("/api/sessions")
def list_sessions():
    import_saved_sessions()
    with database() as connection:
        rows = connection.execute("""
            SELECT s.id, s.branch, s.created_at, COUNT(t.number) AS turn_count,
                   (SELECT question FROM turns WHERE session_id = s.id ORDER BY number LIMIT 1) AS title
            FROM sessions s LEFT JOIN turns t ON t.session_id = s.id
            GROUP BY s.id ORDER BY s.created_at DESC, s.rowid DESC
        """).fetchall()
    return {"branches": list(BRANCHES), "sessions": [dict(row) for row in rows]}


@app.post("/api/sessions", status_code=201)
def create_session(data: NewSession):
    if data.branch not in BRANCHES:
        raise HTTPException(422, "Select a valid branch.")
    session_id = str(uuid4())
    created = datetime.now(timezone.utc).isoformat()
    with database() as connection:
        connection.execute("INSERT INTO sessions (id, branch, created_at) VALUES (?, ?, ?)", (session_id, data.branch, created))
    return {"id": session_id, "branch": data.branch, "created_at": created, "turn_count": 0, "title": None}


@app.get("/api/sessions/{session_id}")
def read_session(session_id: str):
    import_saved_sessions()
    session, turns = session_data(session_id)
    return {"id": session_id, "branch": session["branch"], "turns": turns}


@app.post("/api/sessions/{session_id}/messages")
def send_message(session_id: str, question: str = Form(""), image: UploadFile | None = File(None)):
    started = perf_counter()
    # Check the ID before OCR or classification, then serialize turns in this session.
    session_data(session_id)
    text = checked_question(question, image)
    lock_name = sha256(session_id.encode()).hexdigest()
    try:
        with FileLock(DATABASE.parent / f".web-{lock_name}.lock", timeout=30):
            return answer_question(session_id, text, started, image.filename if image else None)
    except Timeout as exc:
        raise HTTPException(409, "This session is still processing a question.") from exc


def answer_question(session_id: str, question: str, started: float, image_name: str | None) -> dict:
    session, turns = session_data(session_id)
    embeddings, pricing, parser, chain, prewarm, static_message = chat_runtime()
    store = BranchVectorStore(STORE_DIR, session["branch"], embeddings)
    record = vector = combined_score = None
    try:
        store.initialize()
        record, vector, combined_score = store.lookup(question, preferred_session=session["preferred_session"])
    except STORE_ERRORS:
        LOGGER.warning("Could not search the saved answers in %s", session["branch"])

    prewarm_metrics = json.loads(session["prewarm"]) if session["prewarm"] else None
    preferred = session["preferred_session"]
    if record is not None:
        answer = record["answer"]
        source = record["question"]
        preferred = preferred or record.get("session_id")
        metrics = {**dict.fromkeys(COST_FIELDS, "0"), "request_cost": "0"}
    else:
        if prewarm is not None and prewarm_metrics is None:
            warm_reply, elapsed = request_model(prewarm, [static_message])
            prewarm_metrics = request_metrics(warm_reply, elapsed, pricing)
            with database() as connection:
                connection.execute("UPDATE sessions SET prewarm = ? WHERE id = ?", (json.dumps(prewarm_metrics), session_id))
        history = []
        for turn in turns:
            history.extend([HumanMessage(content=turn["question"]), AIMessage(content=turn["answer"])])
        reply, elapsed = request_model(chain, {"question": question, "history": history})
        answer = parse_answer(reply, parser) if reply is not None else None
        if answer is None:
            raise HTTPException(502, "The answer model could not complete the request. Please try again.")
        source = question
        metrics = request_metrics(reply, elapsed, pricing)

    metrics["response_time"] = perf_counter() - started
    set_session_cost(metrics, turns, prewarm_metrics)
    details = {
        "using_llm": record is None, "source_question": source,
        "combined_score": combined_score, "image_name": image_name, "metrics": metrics,
    }
    number = turns[-1]["number"] + 1 if turns else 1
    with database() as connection:
        connection.execute("INSERT INTO turns VALUES (?, ?, ?, ?, ?)", (session_id, number, question, answer, json.dumps(details)))
        connection.execute("UPDATE sessions SET preferred_session = ? WHERE id = ?", (preferred, session_id))
    if record is None:
        try:
            store.add(question, answer, session_id=session_id, turn_number=number, vector=vector)
        except STORE_ERRORS:
            LOGGER.warning("Could not index a web answer for %s", session["branch"])
            details["warning"] = "The answer is in your session history. It could not be added to search."
    return {"number": number, "question": question, "answer": answer, **details}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("WEB_PORT", "8000")))
