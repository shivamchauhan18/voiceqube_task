import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import faiss
import numpy as np
from filelock import FileLock
from langchain_core.embeddings import Embeddings

from question_matching import find_match


BRANCHES = {
    "Computer Science": "computer_science",
    "Mechanical Engineering": "mechanical_engineering",
    "Civil Engineering": "civil_engineering",
    "Electrical Engineering": "electrical_engineering",
}
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536


class BranchVectorStore:
    def __init__(self, directory: Path, branch: str, embeddings: Embeddings):
        self.path = directory / f"{BRANCHES[branch]}.zip"
        self.embeddings = embeddings
        self.lock = FileLock(f"{self.path}.lock", timeout=10)

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            if not self.path.exists():
                self._write(faiss.IndexFlatL2(EMBEDDING_DIMENSIONS), [])

    def _embed(self, question: str) -> np.ndarray:
        vector = np.asarray(self.embeddings.embed_query(question), dtype=np.float32)
        if vector.shape != (EMBEDDING_DIMENSIONS,) or not np.isfinite(vector).all():
            raise ValueError("Unexpected question embedding.")
        return vector

    def _read(self):
        with ZipFile(self.path) as archive:
            index_bytes = archive.read("index.faiss")
            records = json.loads(archive.read("records.json"))
        index = faiss.deserialize_index(np.frombuffer(index_bytes, dtype=np.uint8))
        if not isinstance(records, list) or index.ntotal != len(records) or index.d != EMBEDDING_DIMENSIONS:
            raise ValueError("The FAISS index does not match its records.")
        return index, records

    def lookup(
        self, question: str, *, preferred_session: str | None
    ) -> tuple[dict | None, np.ndarray | None, float | None]:
        """Return the saved record, query embedding, and combined score."""
        # A snapshot is replaced atomically, so reads need no writer lock.
        index, records = self._read()
        return find_match(question, records, index, self._embed, preferred_session)

    def add(
        self, question: str, answer: str, *, session_id: str, turn_number: int,
        vector: np.ndarray | None = None,
    ) -> None:
        question = question.lower()
        if vector is None:
            vector = self._embed(question)

        # Load the latest snapshot under the lock so simultaneous chats can append.
        with self.lock:
            index, records = self._read()
            index.add(vector.reshape(1, -1))
            records.append({
                "session_id": session_id,
                "turn_number": turn_number,
                "question": question,
                "answer": answer,
            })
            self._write(index, records)

    def _write(self, index, records: list[dict[str, str | int | None]]) -> None:
        # Publish both files together so a failed write leaves the previous snapshot intact.
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as file:
            pending = Path(file.name)
        try:
            with ZipFile(pending, "w") as archive:
                archive.writestr("index.faiss", faiss.serialize_index(index).tobytes())
                archive.writestr("records.json", json.dumps(records, ensure_ascii=False))
            pending.replace(self.path)
        finally:
            pending.unlink(missing_ok=True)
