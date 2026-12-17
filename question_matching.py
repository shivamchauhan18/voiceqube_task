import re

from rank_bm25 import BM25Plus


NO_MATCH = (None, None, None)
MIN_COMBINED_SCORE = 0.8
STOP_WORDS = set(
    "a an about are can could define do does explain have in is many me of on please tell the to what you".split()
) | {"how many", "no."}
CONTEXT_WORDS = re.compile(r"\b(it|they|them|this|that|those|these|former|latter|above)\b", re.I)
TOKEN_PATTERN = re.compile(r"\bhow many\b|\bno\.(?=\s*of\b)|\d+(?:[.,]\d+)+|\w+(?:['’]\w+|[+#]+)?|[=<>+*/^%!−-]")
QUESTION_WORDS = set("why how when where who".split())
NEGATION_WORDS = set("no not never without except least false incorrect".split())
MATH_OPERATORS = set("=<>+*/^%!−-")


def normalize(question: str) -> str:
    return " ".join(question.lower().split()).rstrip("?").rstrip()


def terms(question: str) -> list[str]:
    return [word for word in TOKEN_PATTERN.findall(question.lower()) if word not in STOP_WORDS]


def constraints(tokens: list[str]) -> tuple[str, ...]:
    # These details must agree even when the questions are similar.
    return tuple(
        token for token in tokens
        if token in NEGATION_WORDS or token in MATH_OPERATORS or token.endswith(("n't", "n’t"))
        or any(char.isdigit() for char in token)
    )


def lexical_scores(records: list[dict], query_terms: list[str]) -> dict[int, tuple[float, float]]:
    documents = [terms(record["question"]) for record in records]
    if not query_terms or not any(documents):
        return {}

    query = set(query_terms)
    query_constraints = constraints(query_terms)
    query_intent = query & QUESTION_WORDS
    bm25 = BM25Plus(documents)
    # Remove the constant bonus BM25+ gives even to documents with no matching terms.
    bonus = bm25.delta * sum(bm25.idf.get(word, 0.0) for word in query)
    scores = bm25.get_scores(sorted(query)) - bonus
    matches = {}
    for row, tokens in enumerate(documents):
        document = set(tokens)
        intent = document & QUESTION_WORDS
        if scores[row] <= 0 or constraints(tokens) != query_constraints:
            continue
        if query_intent and intent and query_intent != intent:
            continue
        shared_terms = query & document
        if shared_terms:
            overlap = len(shared_terms) / max(len(query), len(document))
            matches[row] = (float(scores[row]), overlap)
    return matches


def best_combined_match(groups, lexical, similarity) -> tuple[int | None, float | None]:
    for group in groups:
        candidates = [row for row in group if row in lexical]
        if not candidates:
            continue
        strongest_bm25 = max(lexical[row][0] for row in candidates)
        best_row = None
        best_score = MIN_COMBINED_SCORE
        for row in candidates:
            bm25_score, overlap = lexical[row]
            keyword_score = bm25_score / strongest_bm25 * overlap
            score = (keyword_score + similarity[row]) / 2
            if score >= best_score:  # Ties go to the most recently saved answer.
                best_row, best_score = row, score
        if best_row is not None:
            return best_row, best_score
    return None, None


def find_match(question: str, records: list[dict], index, embed, preferred_session: str | None):
    normalized = normalize(question)
    # A follow-up with an unresolved reference needs the live conversation.
    if not records or not normalized or CONTEXT_WORDS.search(normalized):
        return NO_MATCH

    preferred, others = [], []
    for row, record in enumerate(records):
        group = preferred if preferred_session and record.get("session_id") == preferred_session else others
        group.append(row)
    groups = (preferred, others)

    for group in groups:
        for row in reversed(group):
            if normalized == normalize(records[row]["question"]):
                return records[row], None, None

    lexical = lexical_scores(records, terms(question))
    if not lexical:
        return NO_MATCH
    vector = embed(question.lower())
    distances, rows = index.search(vector.reshape(1, -1), index.ntotal)
    # OpenAI vectors are normalized, so cosine similarity is 1 minus half the squared L2 distance.
    similarity = {
        row: max(0.0, min(1.0, 1 - distance / 2))
        for row, distance in zip(rows[0].tolist(), distances[0].tolist(), strict=True)
    }
    row, score = best_combined_match(groups, lexical, similarity)
    record = records[row] if row is not None else None
    return record, vector, score
