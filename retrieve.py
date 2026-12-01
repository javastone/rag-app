"""
Retrieval pipeline: hybrid search + graph traversal + LLM answer

Enhancements
------------
2. Semantic query cache — near-identical questions (cosine > 0.95, same scope,
   no conversation history) are served from cache without re-running retrieval.
3. Retry/timeout resilience — LLM and embedding calls use exponential backoff.
6. Confidence filter — BFS only traverses KG edges with confidence >= threshold.
7. Configurable retrieval weights — vector_weight / keyword_weight are
   accepted on every public entry point and forwarded to hybrid_search.
"""
import json
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from rank_bm25 import BM25Okapi
from openai import OpenAI
from sqlalchemy.orm import Session
from sqlalchemy import text as sql_text

from config import OLLAMA_BASE_URL, EMBED_MODEL, LLM_MODEL
from utils import with_retry

ollama = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")

CONFIDENCE_THRESHOLD = 0.25
RERANKER_TRUNCATE = 500
PROMPT_TRUNCATE = 600

# Minimum confidence for KG edges to be traversed in BFS (task 6)
KG_TRAVERSE_CONFIDENCE = 0.3

# Cache — similarity threshold and TTL (task 2)
CACHE_SIM_THRESHOLD = 0.95
CACHE_TTL_DAYS = 7

SYSTEM_PROMPT = """You are a helpful assistant. Answer questions using ONLY the context provided.
If a graph path is provided, use it to explain indirect relationships step by step.
When referencing information from a context chunk, cite it inline as [1], [2], etc.
Be concise and accurate. You have access to the conversation history."""

LOW_CONFIDENCE_NOTE = "\nNote: Retrieved context may be weakly relevant. If you cannot find a good answer in the context, say \"I don't have enough information to answer this question.\"\n"

ANSWER_PROMPT = """Context chunks:
{chunks}

{graph_section}{confidence_note}
Question: {question}

Answer:"""


# ---------------------------------------------------------------------------
# Chunk dataclass
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    content: str
    section_heading: Optional[str]
    chunk_index: int
    vector_score: float = 0.0
    text_score: float = 0.0
    combined_score: float = 0.0
    rerank_score: float = 0.0
    is_neighbor: bool = False

    def for_reranker(self) -> str:
        return self.content[:RERANKER_TRUNCATE]

    def for_prompt(self) -> str:
        return self.content[:PROMPT_TRUNCATE]

    def as_source(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "content_preview": self.content[:200],
            "section": self.section_heading,
        }


# ---------------------------------------------------------------------------
# Lazy-loaded cross-encoder reranker
# ---------------------------------------------------------------------------

_reranker = None

def _get_reranker():
    global _reranker
    if _reranker is None:
        try:
            from sentence_transformers import CrossEncoder
            _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)
        except ImportError:
            pass
    return _reranker


def rerank_chunks(question: str, chunks: list[Chunk]) -> list[Chunk]:
    reranker = _get_reranker()
    if not reranker or not chunks:
        return chunks
    pairs = [(question, c.for_reranker()) for c in chunks]
    scores = reranker.predict(pairs)
    for chunk, score in zip(chunks, scores):
        chunk.rerank_score = float(score)
    return sorted(chunks, key=lambda x: x.rerank_score, reverse=True)


# ---------------------------------------------------------------------------
# Retriable LLM / embedding primitives  (task 3)
# ---------------------------------------------------------------------------

@with_retry(max_attempts=3, base_delay=1.0)
def _embed_one(text: str) -> list[float]:
    resp = ollama.embeddings.create(model=EMBED_MODEL, input=[text])
    return resp.data[0].embedding


@with_retry(max_attempts=3, base_delay=2.0)
def _llm_chat(messages: list[dict], **kwargs) -> str:
    resp = ollama.chat.completions.create(model=LLM_MODEL, messages=messages, **kwargs)
    return resp.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# Query rewriting
# ---------------------------------------------------------------------------

def rewrite_query(question: str, history: list[dict] | None) -> str:
    if not history:
        return question
    recent = history[-6:]
    history_text = "\n".join(f"{m['role'].capitalize()}: {m['content'][:200]}" for m in recent)
    messages = [
        {
            "role": "system",
            "content": (
                "Given the conversation history and a follow-up question, rewrite the question "
                "to be fully self-contained and optimised for document retrieval. "
                "Output ONLY the rewritten question — no explanation, no quotes."
            ),
        },
        {"role": "user", "content": f"History:\n{history_text}\n\nFollow-up question: {question}"},
    ]
    try:
        rewritten = _llm_chat(messages, temperature=0.0, max_tokens=120)
        return rewritten if rewritten else question
    except Exception:
        return question


# ---------------------------------------------------------------------------
# Hybrid search  (task 7 — configurable weights)
# ---------------------------------------------------------------------------

def hybrid_search(
    question: str,
    document_id: Optional[str],
    db: Session,
    top_k: int = 10,
    vector_weight: float = 0.7,
    keyword_weight: float = 0.3,
    q_embedding: Optional[list[float]] = None,
) -> list[Chunk]:
    """
    Hybrid vector + BM25 search.

    vector_weight / keyword_weight control the score blend (task 7).
    q_embedding can be pre-supplied to avoid a redundant embed call (task 2).
    """
    if q_embedding is None:
        q_embedding = _embed_one(question)
    emb_str = str(q_embedding)

    doc_filter = "AND document_id = :doc_id" if document_id else ""
    params: dict = {"emb": emb_str, "question": question, "top_k": top_k * 2}
    if document_id:
        params["doc_id"] = document_id

    vector_sql = sql_text(f"""
        SELECT id, document_id, content, section_heading, chunk_index,
               1 - (embedding <=> CAST(:emb AS vector)) AS vector_score
        FROM chunks
        WHERE embedding IS NOT NULL {doc_filter}
        ORDER BY embedding <=> CAST(:emb AS vector)
        LIMIT :top_k
    """)

    bm25_params: dict = {"question": question, "top_k": top_k * 5}
    if document_id:
        bm25_params["doc_id"] = document_id

    bm25_sql = sql_text(f"""
        SELECT id, document_id, content, section_heading, chunk_index
        FROM chunks
        WHERE ts_vector @@ plainto_tsquery('simple', :question) {doc_filter}
        LIMIT :top_k
    """)

    vector_rows = db.execute(vector_sql, params).fetchall()
    bm25_rows = db.execute(bm25_sql, bm25_params).fetchall()

    bm25_scores: dict[str, float] = {}
    if bm25_rows:
        tokenized_corpus = [row[2].lower().split() for row in bm25_rows]
        bm25 = BM25Okapi(tokenized_corpus)
        raw_scores = bm25.get_scores(question.lower().split())
        max_bm25 = max(raw_scores) or 1.0
        for row, score in zip(bm25_rows, raw_scores):
            bm25_scores[str(row[0])] = float(score) / max_bm25

    scores: dict[str, Chunk] = {}
    for row in vector_rows:
        cid = str(row[0])
        scores[cid] = Chunk(
            chunk_id=cid,
            document_id=str(row[1]),
            content=row[2],
            section_heading=row[3],
            chunk_index=row[4],
            vector_score=float(row[5]),
            text_score=bm25_scores.get(cid, 0.0),
        )
    for row in bm25_rows:
        cid = str(row[0])
        if cid not in scores:
            scores[cid] = Chunk(
                chunk_id=cid,
                document_id=str(row[1]),
                content=row[2],
                section_heading=row[3],
                chunk_index=row[4],
                text_score=bm25_scores.get(cid, 0.0),
            )

    # Normalise and blend with configurable weights (task 7)
    max_vs = max((c.vector_score for c in scores.values()), default=1.0) or 1.0
    total_w = vector_weight + keyword_weight or 1.0
    vw = vector_weight / total_w
    kw = keyword_weight / total_w
    for c in scores.values():
        c.combined_score = vw * (c.vector_score / max_vs) + kw * c.text_score

    ranked = sorted(scores.values(), key=lambda x: x.combined_score, reverse=True)
    return rerank_chunks(question, ranked[:top_k])


# ---------------------------------------------------------------------------
# Neighbor context expansion
# ---------------------------------------------------------------------------

def fetch_neighbor_chunks(chunks: list[Chunk], db: Session) -> list[Chunk]:
    if not chunks:
        return chunks
    existing_ids = {c.chunk_id for c in chunks}
    neighbors: list[Chunk] = []
    for chunk in chunks:
        rows = db.execute(
            sql_text("""
                SELECT id, document_id, content, section_heading, chunk_index
                FROM chunks
                WHERE document_id = :doc_id
                  AND chunk_index IN (:prev, :next)
            """),
            {"doc_id": chunk.document_id, "prev": chunk.chunk_index - 1, "next": chunk.chunk_index + 1},
        ).fetchall()
        for row in rows:
            cid = str(row[0])
            if cid not in existing_ids:
                existing_ids.add(cid)
                neighbors.append(Chunk(
                    chunk_id=cid,
                    document_id=str(row[1]),
                    content=row[2],
                    section_heading=row[3],
                    chunk_index=row[4],
                    is_neighbor=True,
                ))
    return chunks + neighbors


# ---------------------------------------------------------------------------
# Graph traversal  (task 6 — confidence filter on BFS edges)
# ---------------------------------------------------------------------------

def find_entities(names: list[str], document_id: Optional[str], db: Session) -> dict[str, str]:
    doc_filter = "AND document_id = :doc_id" if document_id else ""
    result = {}
    for name in names:
        params: dict = {"name": name.lower()}
        if document_id:
            params["doc_id"] = document_id
        row = db.execute(
            sql_text(f"SELECT id FROM entities WHERE lower(name) = :name {doc_filter} LIMIT 1"),
            params,
        ).fetchone()
        if row:
            result[name.lower()] = str(row[0])
    return result


def bfs_path(
    start_id: str,
    end_id: str,
    document_id: Optional[str],
    db: Session,
    max_depth: int = 4,
) -> Optional[list[dict]]:
    """BFS through relationships with confidence filtering (task 6)."""
    doc_filter = "AND document_id = :doc_id" if document_id else ""

    def get_neighbors(entity_id: str) -> list[tuple[str, str, str]]:
        params: dict = {"eid": entity_id, "min_conf": KG_TRAVERSE_CONFIDENCE}
        if document_id:
            params["doc_id"] = document_id
        rows = db.execute(
            sql_text(f"""
                SELECT r.predicate, r.object_id, e.name
                FROM relationships r
                JOIN entities e ON e.id = r.object_id
                WHERE r.subject_id = :eid
                  AND r.confidence >= :min_conf
                  {doc_filter}
                UNION ALL
                SELECT 'inverse:' || r.predicate, r.subject_id, e.name
                FROM relationships r
                JOIN entities e ON e.id = r.subject_id
                WHERE r.object_id = :eid
                  AND r.confidence >= :min_conf
                  {doc_filter}
            """),
            params,
        ).fetchall()
        return [(str(r[0]), str(r[1]), str(r[2])) for r in rows]

    def get_name(entity_id: str) -> str:
        row = db.execute(
            sql_text("SELECT name FROM entities WHERE id = :id"), {"id": entity_id}
        ).fetchone()
        return row[0] if row else entity_id

    queue = deque([(start_id, [])])
    visited = {start_id}
    while queue:
        current_id, path = queue.popleft()
        if len(path) >= max_depth * 2:
            continue
        for predicate, neighbor_id, neighbor_name in get_neighbors(current_id):
            if neighbor_id in visited:
                continue
            visited.add(neighbor_id)
            step = {"subject": get_name(current_id), "predicate": predicate, "object": neighbor_name}
            new_path = path + [step]
            if neighbor_id == end_id:
                return new_path
            queue.append((neighbor_id, new_path))
    return None


def extract_entity_names_from_query(question: str) -> list[str]:
    matches = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', question)
    seen = set()
    result = []
    for m in matches:
        if m.lower() not in seen:
            seen.add(m.lower())
            result.append(m)
    return result


# ---------------------------------------------------------------------------
# LLM prompt builder
# ---------------------------------------------------------------------------

def build_messages(
    question: str,
    chunks: list[Chunk],
    graph_path: Optional[list[dict]],
    history: list[dict] | None,
    low_confidence: bool,
) -> list[dict]:
    chunks_text = "\n\n".join(
        f"[{i+1}] (Section: {c.section_heading or 'N/A'})\n{c.for_prompt()}"
        for i, c in enumerate(chunks[:12])
    )
    graph_section = ""
    if graph_path:
        path_str = " → ".join(
            f"{s['subject']} --[{s['predicate']}]--> {s['object']}" for s in graph_path
        )
        graph_section = f"Knowledge graph path:\n{path_str}"

    user_prompt = ANSWER_PROMPT.format(
        chunks=chunks_text,
        graph_section=graph_section,
        confidence_note=LOW_CONFIDENCE_NOTE if low_confidence else "",
        question=question,
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_prompt})
    return messages


# ---------------------------------------------------------------------------
# LLM answer (sync)
# ---------------------------------------------------------------------------

def llm_answer(
    question: str,
    chunks: list[Chunk],
    graph_path: Optional[list[dict]],
    history: list[dict] | None = None,
    low_confidence: bool = False,
) -> str:
    messages = build_messages(question, chunks, graph_path, history, low_confidence)
    return _llm_chat(messages, temperature=0.1)


# ---------------------------------------------------------------------------
# Semantic query cache  (task 2)
# ---------------------------------------------------------------------------

def _check_query_cache(
    q_embedding: list[float],
    document_id: Optional[str],
    db: Session,
) -> Optional[dict]:
    """
    Return a cached result dict if a sufficiently similar query exists, else None.
    Uses IS NOT DISTINCT FROM to handle nullable document_id cleanly.
    """
    emb_str = str(q_embedding)
    row = db.execute(
        sql_text(f"""
            SELECT answer_text, result_meta,
                   1 - (query_embedding <=> CAST(:emb AS vector)) AS similarity
            FROM query_cache
            WHERE document_id IS NOT DISTINCT FROM :doc_id
              AND created_at > now() - INTERVAL '{CACHE_TTL_DAYS} days'
            ORDER BY query_embedding <=> CAST(:emb AS vector)
            LIMIT 1
        """),
        {"emb": emb_str, "doc_id": document_id},
    ).fetchone()

    if not row:
        return None
    similarity = float(row[2])
    if similarity < CACHE_SIM_THRESHOLD:
        return None

    meta = row[1] or {}
    return {
        "answer": row[0],
        "sources": meta.get("sources", []),
        "graph_path": meta.get("graph_path"),
        "low_confidence": meta.get("low_confidence", False),
        "_from_cache": True,
    }


def _store_query_cache(
    query_text: str,
    q_embedding: list[float],
    document_id: Optional[str],
    answer: str,
    sources: list,
    graph_path: Optional[list],
    low_confidence: bool,
    db: Session,
) -> None:
    """Persist a query result to the cache."""
    emb_str = str(q_embedding)
    meta = json.dumps({"sources": sources, "graph_path": graph_path, "low_confidence": low_confidence})
    try:
        db.execute(
            sql_text("""
                INSERT INTO query_cache
                    (query_text, query_embedding, document_id, answer_text, result_meta)
                VALUES (:text, CAST(:emb AS vector), :doc_id, :answer, :meta::jsonb)
            """),
            {"text": query_text, "emb": emb_str, "doc_id": document_id,
             "answer": answer, "meta": meta},
        )
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"  Cache store failed (non-fatal): {e}")


# ---------------------------------------------------------------------------
# Shared retrieval context
# ---------------------------------------------------------------------------

def _build_retrieval_context(
    question: str,
    document_id: Optional[str],
    db: Session,
    history: list[dict] | None = None,
    vector_weight: float = 0.7,
    keyword_weight: float = 0.3,
    q_embedding: Optional[list[float]] = None,
) -> tuple[list[Chunk], Optional[list[dict]], bool]:
    """Query rewrite → hybrid search → rerank → neighbor expand → graph traversal."""
    retrieval_question = rewrite_query(question, history)
    chunks = hybrid_search(
        retrieval_question, document_id, db,
        vector_weight=vector_weight, keyword_weight=keyword_weight,
        q_embedding=q_embedding,
    )
    chunks = fetch_neighbor_chunks(chunks, db)

    top_score = max((c.combined_score for c in chunks), default=0.0)
    low_confidence = top_score < CONFIDENCE_THRESHOLD

    graph_path = None
    entity_names = extract_entity_names_from_query(question)
    if len(entity_names) >= 2:
        entity_map = find_entities(entity_names, document_id, db)
        ids = list(entity_map.values())
        if len(ids) >= 2:
            for i in range(len(ids)):
                for j in range(len(ids)):
                    if i == j:
                        continue
                    path = bfs_path(ids[i], ids[j], document_id, db)
                    if path:
                        graph_path = path
                        break
                if graph_path:
                    break

    return chunks, graph_path, low_confidence


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def stream_answer_query(
    question: str,
    document_id: Optional[str],
    db: Session,
    history: list[dict] | None = None,
    vector_weight: float = 0.7,
    keyword_weight: float = 0.3,
):
    """
    Generator yielding SSE-ready dicts.
    Cache is checked first when there is no conversation history (task 2).
    """
    # Embed the original question once; reused for cache check and hybrid search
    q_embedding = _embed_one(question)

    # Cache check — skip when conversation history is present (answers are history-dependent)
    if not history:
        cached = _check_query_cache(q_embedding, document_id, db)
        if cached:
            # Simulate streaming for a consistent UI experience
            words = cached["answer"].split(" ")
            for i, word in enumerate(words):
                token = word if i == 0 else " " + word
                yield {"type": "token", "content": token}
            yield {
                "type": "done",
                "sources": cached["sources"],
                "graph_path": cached["graph_path"],
                "low_confidence": cached["low_confidence"],
                "_from_cache": True,
            }
            return

    chunks, graph_path, low_confidence = _build_retrieval_context(
        question, document_id, db, history,
        vector_weight=vector_weight, keyword_weight=keyword_weight,
        q_embedding=q_embedding,
    )
    messages = build_messages(question, chunks, graph_path, history, low_confidence)

    full_answer_parts: list[str] = []
    stream = ollama.chat.completions.create(
        model=LLM_MODEL, messages=messages, temperature=0.1, stream=True
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            full_answer_parts.append(delta)
            yield {"type": "token", "content": delta}

    sources = [c.as_source() for c in chunks[:5] if not c.is_neighbor]
    yield {"type": "done", "sources": sources, "graph_path": graph_path, "low_confidence": low_confidence}

    # Store in cache (only when no history so the cache entry is reusable)
    if not history:
        _store_query_cache(
            question, q_embedding, document_id,
            "".join(full_answer_parts), sources, graph_path, low_confidence, db,
        )


def answer_query(
    question: str,
    document_id: Optional[str],
    db: Session,
    history: list[dict] | None = None,
    vector_weight: float = 0.7,
    keyword_weight: float = 0.3,
) -> dict:
    """
    Blocking answer. Cache is checked first when there is no conversation history (task 2).
    """
    q_embedding = _embed_one(question)

    if not history:
        cached = _check_query_cache(q_embedding, document_id, db)
        if cached:
            return cached

    chunks, graph_path, low_confidence = _build_retrieval_context(
        question, document_id, db, history,
        vector_weight=vector_weight, keyword_weight=keyword_weight,
        q_embedding=q_embedding,
    )
    answer = llm_answer(question, chunks, graph_path, history, low_confidence)
    sources = [c.as_source() for c in chunks[:5] if not c.is_neighbor]
    result = {"answer": answer, "sources": sources, "graph_path": graph_path, "low_confidence": low_confidence}

    if not history:
        _store_query_cache(
            question, q_embedding, document_id,
            answer, sources, graph_path, low_confidence, db,
        )

    return result
