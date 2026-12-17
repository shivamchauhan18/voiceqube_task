# Study Desk

Study Desk is an educational chatbot with a React web interface and a Python terminal client. It supports Computer Science, Mechanical Engineering, Civil Engineering, and Electrical Engineering.

## Features

- Separate conversations by branch and session ID
- Text and image input checked by Ollama `laya`, with LiteParse `ocria-nano` for image text
- Saved answers found through exact matching or combined BM25 and FAISS similarity
- GPT-6 Luna for new answers, with OpenAI prompt caching
- Per-answer labels showing whether the LLM ran, plus token usage, estimated cost, and response time

## Setup

Use Python 3.11 or newer and Node.js 22.12 or newer. Have an OpenAI API key and the `laya` and `ocria-nano` models available locally. The Ollama Python client must support `ollama.systemone`.

Run the commands from the `educational_chatbot` directory. Activate the existing environment with `conda activate resume`. For a fresh Python environment, install the dependencies:

```bash
python -m pip install -r requirements.txt fastapi uvicorn python-multipart ollama liteparse
```

Create a `.env` file in the same directory and fill in your API key:

```dotenv
OPENAI_API_KEY=
OPENAI_MODEL=gpt-6-luna
```

Keep `.env` and the local `faiss_stores/` data out of commits.

## Run

**Web**

```bash
npm --prefix frontend ci
npm --prefix frontend run build
python server.py
```

Open [localhost:8000](http://127.0.0.1:8000). Choose a branch to start a session. [API documentation](http://127.0.0.1:8000/docs) is available while the server runs.

**Terminal**

```bash
python main.py
```

Choose a branch and type a question. To attach an image, enter `/image "/path/to/image.png"`.

## Project layout

| Path | Purpose |
| --- | --- |
| [`server.py`](server.py) | FastAPI server and web session history |
| [`frontend/`](frontend/) | React web interface |
| [`main.py`](main.py) | Terminal chatbot |
| [`vector_store.py`](vector_store.py) and [`question_matching.py`](question_matching.py) | Branch storage and answer lookup |
| [`settings.py`](settings.py) | Model and prompt-cache configuration |
