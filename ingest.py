"""
Ingestion pipeline: parse → chunk → embed → KG extract → DB insert

Enhancements
------------
1. Duplicate document detection (content_hash).
3. Retry/timeout resilience for LLM and embedding calls.
4. KG output validation — per-triple schema enforcement + graceful fallback.
5. Entity deduplication via fuzzy string matching (difflib SequenceMatcher).
6. Relationship confidence scoring — LLM rates each triple; stored and used to
   filter low-confidence edges during graph traversal.
"""
import hashlib
import json
import re
import tempfile
import uuid
import urllib.parse
import warnings
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

import requests

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from openai import OpenAI
from sqlalchemy.orm import Session

from config import OLLAMA_BASE_URL, EMBED_MODEL, LLM_MODEL
from utils import with_retry

ollama = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")

EMBED_BATCH = 32
MAX_CHUNK_CHARS = 1500
KG_BATCH_CHUNKS = 5       # chunks per LLM KG extraction call
KG_MAX_TRIPLES = 15       # max triples requested per batch
KG_CONFIDENCE_THRESHOLD = 0.3   # filter triples below this confidence at query time
DEDUP_SIMILARITY = 0.85         # fuzzy entity merge threshold
DEDUP_MIN_LEN = 4               # skip dedup for very short names (e.g. "AI")

VALID_ENTITY_TYPES = {"Person", "Organization", "Place", "Concept", "Event", "Product", "Other"}


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class DuplicateDocumentError(Exception):
    """Raised when an identical document has already been ingested."""
    def __init__(self, existing_id: str, filename: str):
        self.existing_id = existing_id
        self.filename = filename
        super().__init__(f"Duplicate document: '{filename}' already ingested as {existing_id}")


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def _pdf_converter() -> DocumentConverter:
    opts = PdfPipelineOptions()
    opts.do_ocr = False
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def parse_document(file_path: str) -> list[dict]:
    """Return list of chunk dicts: {content, content_type, section_heading, page_number}"""
    converter = _pdf_converter()
    result = converter.convert(file_path)
    md_text = result.document.export_to_markdown()
    return _split_markdown(md_text)


def parse_url(url: str) -> list[dict]:
    """
    Fetch and parse a URL (HTML page or remote PDF) using Docling.
    Fetches the content via requests (SSL verification disabled) to avoid
    certificate chain issues on macOS, then passes the bytes to Docling.
    """
    is_pdf = url.lower().split('?')[0].endswith('.pdf')
    suffix = ".pdf" if is_pdf else ".html"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # suppress InsecureRequestWarning
        resp = requests.get(url, verify=False, timeout=30,
                            headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(resp.content)
        tmp_path = tmp.name

    try:
        converter = _pdf_converter() if is_pdf else DocumentConverter()
        result = converter.convert(tmp_path)
        md_text = result.document.export_to_markdown()
    finally:
        import os
        os.unlink(tmp_path)

    return _split_markdown(md_text)


def _split_markdown(md: str) -> list[dict]:
    """Split markdown on H1/H2 headings; tables become single chunks."""
    chunks = []
    current_heading = None
    current_lines: list[str] = []

    lines = md.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        line = lines[i]

        heading_match = re.match(r'^(#{1,2})\s+(.*)', line)
        if heading_match:
            if current_lines:
                _flush_text(chunks, current_lines, current_heading)
                current_lines = []
            current_heading = heading_match.group(2).strip()
            i += 1
            continue

        if line.startswith('|'):
            if current_lines:
                _flush_text(chunks, current_lines, current_heading)
                current_lines = []
            table_lines = []
            while i < len(lines) and lines[i].startswith('|'):
                table_lines.append(lines[i])
                i += 1
            content = ''.join(table_lines).strip()
            if content:
                chunks.append({
                    'content': content,
                    'content_type': 'table',
                    'section_heading': current_heading,
                    'page_number': None,
                })
            continue

        current_lines.append(line)
        i += 1

    if current_lines:
        _flush_text(chunks, current_lines, current_heading)

    return chunks


def _flush_text(chunks: list, lines: list[str], heading: Optional[str]):
    text = ''.join(lines).strip()
    if not text:
        return
    text = re.sub(r'!\[([^\]]*)\]\([^\)]*\)', r'[Image: \1]', text)

    if len(text) <= MAX_CHUNK_CHARS:
        chunks.append({
            'content': text,
            'content_type': 'text',
            'section_heading': heading,
            'page_number': None,
        })
    else:
        parts = re.split(r'\n{2,}', text)
        buffer = ''
        for part in parts:
            if len(buffer) + len(part) + 2 > MAX_CHUNK_CHARS and buffer:
                chunks.append({
                    'content': buffer.strip(),
                    'content_type': 'text',
                    'section_heading': heading,
                    'page_number': None,
                })
                buffer = part
            else:
                buffer = (buffer + '\n\n' + part).strip() if buffer else part
        if buffer.strip():
            chunks.append({
                'content': buffer.strip(),
                'content_type': 'text',
                'section_heading': heading,
                'page_number': None,
            })


# ---------------------------------------------------------------------------
# Content hashing (task 1 — duplicate detection)
# ---------------------------------------------------------------------------

def _hash_file(file_path: str) -> str:
    """SHA-256 of file bytes."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_url(url: str) -> str:
    """SHA-256 of the normalised URL string (scheme+host+path, lowercase, stripped)."""
    normalised = url.strip().lower().rstrip("/")
    return "url:" + hashlib.sha256(normalised.encode()).hexdigest()


def _find_by_hash(content_hash: str, db: Session) -> Optional[str]:
    """Return existing document_id if hash is already in the DB, else None."""
    from sqlalchemy import text as sql_text
    row = db.execute(
        sql_text("SELECT id FROM documents WHERE content_hash = :h LIMIT 1"),
        {"h": content_hash},
    ).fetchone()
    return str(row[0]) if row else None


# ---------------------------------------------------------------------------
# Embedding  (task 3 — retry wrapper)
# ---------------------------------------------------------------------------

@with_retry(max_attempts=3, base_delay=1.0)
def _embed_batch(texts: list[str]) -> list[list[float]]:
    resp = ollama.embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def embed_chunks(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts in batches. Returns list of 768-dim vectors."""
    all_embeddings = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i:i + EMBED_BATCH]
        all_embeddings.extend(_embed_batch(batch))
    return all_embeddings


# ---------------------------------------------------------------------------
# Database insertion
# ---------------------------------------------------------------------------

def _insert_document(filename: str, file_ext: str, extra_meta: dict,
                     db: Session, content_hash: Optional[str] = None) -> str:
    """Create a documents row and return its UUID string."""
    from sqlalchemy import text as sql_text
    doc_id = str(uuid.uuid4())
    meta = {"kg_status": "pending", **extra_meta}
    db.execute(
        sql_text(
            "INSERT INTO documents (id, filename, file_type, metadata, content_hash) "
            "VALUES (:id, :fn, :ft, :meta, :ch)"
        ),
        {"id": doc_id, "fn": filename, "ft": file_ext,
         "meta": json.dumps(meta), "ch": content_hash},
    )
    db.commit()
    return doc_id


def _insert_chunks(doc_id: str, chunk_dicts: list[dict],
                   embeddings: list[list[float]], db: Session) -> list[str]:
    """Insert chunk rows and return list of chunk UUIDs."""
    from sqlalchemy import text as sql_text
    chunk_ids = []
    for idx, (chunk, emb) in enumerate(zip(chunk_dicts, embeddings)):
        chunk_id = str(uuid.uuid4())
        chunk_ids.append(chunk_id)
        db.execute(
            sql_text("""
                INSERT INTO chunks (id, document_id, content, content_type, chunk_index,
                                    section_heading, page_number, embedding)
                VALUES (:id, :doc_id, :content, :ct, :ci, :sh, :pn, :emb)
            """),
            {
                "id": chunk_id,
                "doc_id": doc_id,
                "content": chunk['content'],
                "ct": chunk['content_type'],
                "ci": idx,
                "sh": chunk.get('section_heading'),
                "pn": chunk.get('page_number'),
                "emb": str(emb),
            },
        )
    db.commit()
    return chunk_ids


def ingest_file(file_path: str, filename: str, db: Session) -> dict:
    """
    Fast ingestion: parse + embed + insert chunks/document.
    Raises DuplicateDocumentError if the same file content was already ingested.
    KG extraction runs separately via run_kg_extraction().
    """
    content_hash = _hash_file(file_path)
    existing_id = _find_by_hash(content_hash, db)
    if existing_id:
        raise DuplicateDocumentError(existing_id, filename)

    file_ext = Path(filename).suffix.lstrip('.').lower()
    doc_id = _insert_document(filename, file_ext, {}, db, content_hash=content_hash)

    print(f"Parsing {filename}...")
    chunk_dicts = parse_document(file_path)
    print(f"  {len(chunk_dicts)} chunks extracted")

    print("Embedding chunks...")
    embeddings = embed_chunks([c['content'] for c in chunk_dicts])

    chunk_ids = _insert_chunks(doc_id, chunk_dicts, embeddings, db)
    print(f"  {len(chunk_ids)} chunks inserted — KG extraction will run in background")

    return {
        "document_id": doc_id,
        "chunk_count": len(chunk_ids),
        "entity_count": 0,
        "relationship_count": 0,
        "kg_status": "pending",
    }


def ingest_url(url: str, db: Session) -> dict:
    """
    Ingest a web page or remote PDF from a URL.
    Raises DuplicateDocumentError if the same URL has already been ingested.
    KG extraction runs separately via run_kg_extraction().
    """
    content_hash = _hash_url(url)
    existing_id = _find_by_hash(content_hash, db)
    if existing_id:
        parsed = urllib.parse.urlparse(url)
        path = parsed.path.rstrip('/')
        raw_name = path.split('/')[-1] or parsed.netloc or 'webpage'
        raise DuplicateDocumentError(existing_id, raw_name or url)

    parsed = urllib.parse.urlparse(url)
    path = parsed.path.rstrip('/')
    raw_name = path.split('/')[-1] or parsed.netloc or 'webpage'
    if not Path(raw_name).suffix:
        raw_name += '.html'
    filename = raw_name
    file_ext = Path(filename).suffix.lstrip('.').lower() or 'html'

    doc_id = _insert_document(filename, file_ext, {"source_url": url}, db, content_hash=content_hash)

    print(f"Fetching {url}...")
    chunk_dicts = parse_url(url)
    print(f"  {len(chunk_dicts)} chunks extracted")

    print("Embedding chunks...")
    embeddings = embed_chunks([c['content'] for c in chunk_dicts])

    chunk_ids = _insert_chunks(doc_id, chunk_dicts, embeddings, db)
    print(f"  {len(chunk_ids)} chunks inserted — KG extraction will run in background")

    return {
        "document_id": doc_id,
        "filename": filename,
        "source_url": url,
        "chunk_count": len(chunk_ids),
        "entity_count": 0,
        "relationship_count": 0,
        "kg_status": "pending",
    }


# ---------------------------------------------------------------------------
# Background KG extraction entry point
# ---------------------------------------------------------------------------

def run_kg_extraction(doc_id: str):
    """
    Background task: generate summary + extract KG for doc_id.
    Opens its own DB session so it can run independently of the request.
    """
    from sqlalchemy import text as sql_text
    from db import SessionLocal

    db = SessionLocal()
    try:
        _do_kg_extraction(doc_id, db)
    except Exception as e:
        print(f"Background processing error for {doc_id}: {e}")
        db.execute(
            sql_text(
                "UPDATE documents SET metadata = metadata || '{\"kg_status\":\"error\"}'::jsonb "
                "WHERE id = :id"
            ),
            {"id": doc_id},
        )
        db.commit()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Document summary
# ---------------------------------------------------------------------------

@with_retry(max_attempts=3, base_delay=2.0)
def _llm_summarise(full_text: str) -> str:
    """Call LLM to generate a 2-3 paragraph document summary."""
    resp = ollama.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Summarize the following document in 2-3 concise paragraphs. "
                    "Capture the main topics, key facts, and overall purpose."
                ),
            },
            {"role": "user", "content": full_text[:8000]},
        ],
        temperature=0.1,
        max_tokens=500,
    )
    return resp.choices[0].message.content.strip()


def _insert_summary_chunk(doc_id: str, full_text: str, db):
    """Generate a document-level summary via LLM and store it as a special chunk."""
    from sqlalchemy import text as sql_text

    existing = db.execute(
        sql_text(
            "SELECT id FROM chunks WHERE document_id = :doc_id AND content_type = 'summary' LIMIT 1"
        ),
        {"doc_id": doc_id},
    ).fetchone()
    if existing:
        return

    print("Generating document summary...")
    try:
        summary = _llm_summarise(full_text)
    except Exception as e:
        print(f"  Summary generation failed: {e}")
        return

    emb = _embed_batch([summary])[0]

    db.execute(
        sql_text("""
            INSERT INTO chunks (id, document_id, content, content_type, chunk_index, embedding)
            VALUES (:id, :doc_id, :content, 'summary', -1, CAST(:emb AS vector))
        """),
        {"id": str(uuid.uuid4()), "doc_id": doc_id, "content": summary, "emb": str(emb)},
    )
    db.commit()
    print("  Summary chunk stored.")


# ---------------------------------------------------------------------------
# LLM knowledge-graph extraction  (tasks 4, 6)
# ---------------------------------------------------------------------------

@with_retry(max_attempts=3, base_delay=2.0)
def _llm_extract_triples_raw(text: str) -> str:
    """Raw LLM call for triple extraction — retried on transient errors."""
    prompt = (
        f"Extract knowledge graph triples from the text below.\n"
        f"Output ONLY a JSON array. Each element must have exactly these keys:\n"
        f'  "subject"      – entity name (1-5 words)\n'
        f'  "predicate"    – relationship verb or phrase (1-4 words)\n'
        f'  "object"       – entity name (1-5 words)\n'
        f'  "subject_type" – one of: Person, Organization, Place, Concept, Event, Product, Other\n'
        f'  "object_type"  – same options as subject_type\n'
        f'  "confidence"   – float 0.0-1.0: certainty this fact is stated in the text '
        f'(use < 0.4 for inferred or ambiguous relationships)\n'
        f"Rules: extract only clearly stated facts; skip generic or trivial relationships; "
        f"maximum {KG_MAX_TRIPLES} triples.\n\n"
        f"Text:\n{text[:3500]}\n\nJSON:"
    )
    resp = ollama.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=1400,
    )
    return resp.choices[0].message.content.strip()


def _validate_triple(triple: dict) -> Optional[dict]:
    """
    Validate and normalise a single triple dict.
    Returns the cleaned triple or None if it should be discarded.  (task 4)
    """
    if not isinstance(triple, dict):
        return None

    subj = str(triple.get('subject', '')).strip()
    pred = str(triple.get('predicate', '')).strip()
    obj  = str(triple.get('object', '')).strip()
    if not (subj and pred and obj):
        return None
    if subj.lower() == obj.lower():
        return None  # self-referential — skip

    subj_type = str(triple.get('subject_type', 'Other')).strip()
    obj_type  = str(triple.get('object_type', 'Other')).strip()
    if subj_type not in VALID_ENTITY_TYPES:
        subj_type = 'Other'
    if obj_type not in VALID_ENTITY_TYPES:
        obj_type = 'Other'

    # Confidence (task 6)
    try:
        confidence = float(triple.get('confidence', 1.0))
        confidence = max(0.0, min(1.0, confidence))
    except (TypeError, ValueError):
        confidence = 1.0

    return {
        'subject': subj,
        'predicate': pred,
        'object': obj,
        'subject_type': subj_type,
        'object_type': obj_type,
        'confidence': confidence,
    }


def _extract_triples(text: str) -> list[dict]:
    """
    Ask LLM to extract (subject, predicate, object, confidence) triples.
    Returns validated list of dicts. Returns [] on any failure.
    """
    try:
        raw = _llm_extract_triples_raw(text)
    except Exception as e:
        print(f"  Triple extraction LLM call failed: {e}")
        return []

    # Strip markdown fences if present
    raw = re.sub(r'^```[a-z]*\n?', '', raw)
    raw = re.sub(r'\n?```$', '', raw)
    start = raw.find('[')
    end = raw.rfind(']') + 1
    if start < 0 or end <= start:
        print("  Triple extraction: no JSON array found in LLM output")
        return []

    try:
        candidates = json.loads(raw[start:end])
    except json.JSONDecodeError as e:
        print(f"  Triple extraction: JSON parse error: {e}")
        return []

    if not isinstance(candidates, list):
        print("  Triple extraction: LLM returned non-list JSON")
        return []

    # Per-triple validation (task 4)
    valid = []
    for item in candidates:
        cleaned = _validate_triple(item)
        if cleaned:
            valid.append(cleaned)

    return valid


def _get_or_create_entity(doc_id: str, name: str, entity_type: str,
                           entity_map: dict, db) -> Optional[str]:
    """Upsert an entity row; return its UUID string (or None on failure)."""
    from sqlalchemy import text as sql_text

    key = name.lower().strip()
    if not key:
        return None
    if key in entity_map:
        return entity_map[key]

    eid = str(uuid.uuid4())
    db.execute(
        sql_text("""
            INSERT INTO entities (id, document_id, name, entity_type)
            VALUES (:id, :doc_id, :name, :et)
            ON CONFLICT (document_id, lower(name)) DO NOTHING
        """),
        {"id": eid, "doc_id": doc_id, "name": name.strip(), "et": entity_type or "Other"},
    )
    row = db.execute(
        sql_text("SELECT id FROM entities WHERE document_id = :doc_id AND lower(name) = :key"),
        {"doc_id": doc_id, "key": key},
    ).fetchone()
    if row:
        entity_map[key] = str(row[0])
        return entity_map[key]
    return None


def _extract_kg_llm(doc_id: str, rows: list, db) -> tuple[int, int]:
    """
    Process chunks in batches through LLM to extract entities and relationships.
    Stores confidence scores on each relationship (task 6).
    Returns (entity_count, relationship_count).
    """
    from sqlalchemy import text as sql_text

    entity_map: dict[str, str] = {}
    rel_count = 0

    for batch_start in range(0, len(rows), KG_BATCH_CHUNKS):
        batch = rows[batch_start: batch_start + KG_BATCH_CHUNKS]
        batch_text = "\n\n".join(r[1] for r in batch)
        batch_chunk_id = str(batch[0][0])

        print(f"  Extracting KG from chunks {batch_start}–{batch_start + len(batch) - 1}…")
        triples = _extract_triples(batch_text)

        for triple in triples:
            subj_id = _get_or_create_entity(doc_id, triple['subject'], triple['subject_type'], entity_map, db)
            obj_id  = _get_or_create_entity(doc_id, triple['object'],  triple['object_type'],  entity_map, db)
            if not subj_id or not obj_id or subj_id == obj_id:
                continue

            db.execute(
                sql_text("""
                    INSERT INTO relationships
                        (id, document_id, subject_id, predicate, object_id, chunk_id, confidence)
                    VALUES (:id, :doc_id, :sub, :pred, :obj, :chunk_id, :conf)
                """),
                {
                    "id": str(uuid.uuid4()),
                    "doc_id": doc_id,
                    "sub": subj_id,
                    "pred": triple['predicate'],
                    "obj": obj_id,
                    "chunk_id": batch_chunk_id,
                    "conf": triple['confidence'],
                },
            )
            rel_count += 1

        db.commit()

    return len(entity_map), rel_count


# ---------------------------------------------------------------------------
# Entity deduplication  (task 5)
# ---------------------------------------------------------------------------

def _entity_similarity(a: str, b: str) -> float:
    """Case-insensitive fuzzy similarity ratio."""
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _deduplicate_entities(doc_id: str, db) -> int:
    """
    Merge near-duplicate entities using fuzzy string matching.
    For each pair with similarity >= DEDUP_SIMILARITY, the later entity
    (by alphabetical order) is merged into the earlier one.
    Returns the number of entity merges performed.
    """
    from sqlalchemy import text as sql_text

    rows = db.execute(
        sql_text("SELECT id, name FROM entities WHERE document_id = :doc_id ORDER BY name"),
        {"doc_id": doc_id},
    ).fetchall()
    entities = [(str(r[0]), r[1]) for r in rows]

    if len(entities) < 2:
        return 0

    # Build merge map: entity_id → canonical_entity_id
    # We keep the first (alphabetically earlier) entity as the canonical one.
    merged_into: dict[str, str] = {}  # eid_to_delete -> eid_canonical

    for i in range(len(entities)):
        eid_i, name_i = entities[i]
        if eid_i in merged_into:
            continue
        if len(name_i) < DEDUP_MIN_LEN:
            continue
        for j in range(i + 1, len(entities)):
            eid_j, name_j = entities[j]
            if eid_j in merged_into:
                continue
            if len(name_j) < DEDUP_MIN_LEN:
                continue
            if _entity_similarity(name_i, name_j) >= DEDUP_SIMILARITY:
                merged_into[eid_j] = eid_i
                print(f"  Dedup: '{name_j}' → '{name_i}'")

    if not merged_into:
        return 0

    for eid_j, eid_i in merged_into.items():
        db.execute(
            sql_text(
                "UPDATE relationships SET subject_id = :canon "
                "WHERE subject_id = :merged AND document_id = :doc_id"
            ),
            {"canon": eid_i, "merged": eid_j, "doc_id": doc_id},
        )
        db.execute(
            sql_text(
                "UPDATE relationships SET object_id = :canon "
                "WHERE object_id = :merged AND document_id = :doc_id"
            ),
            {"canon": eid_i, "merged": eid_j, "doc_id": doc_id},
        )
        # Remove self-referential relationships created by the merge
        db.execute(
            sql_text(
                "DELETE FROM relationships "
                "WHERE subject_id = object_id AND document_id = :doc_id"
            ),
            {"doc_id": doc_id},
        )
        db.execute(sql_text("DELETE FROM entities WHERE id = :id"), {"id": eid_j})

    db.commit()
    return len(merged_into)


# ---------------------------------------------------------------------------
# Main background processing
# ---------------------------------------------------------------------------

def _do_kg_extraction(doc_id: str, db):
    from sqlalchemy import text as sql_text

    rows = db.execute(
        sql_text(
            "SELECT id, content FROM chunks "
            "WHERE document_id = :doc_id AND content_type != 'summary' "
            "ORDER BY chunk_index"
        ),
        {"doc_id": doc_id},
    ).fetchall()
    full_text = "\n\n".join(r[1] for r in rows)

    # 1. Document summary
    _insert_summary_chunk(doc_id, full_text, db)

    # Mark as "extracting" so the UI can show progress
    db.execute(
        sql_text(
            "UPDATE documents SET metadata = metadata || "
            "'{\"kg_status\":\"extracting\"}'::jsonb WHERE id = :id"
        ),
        {"id": doc_id},
    )
    db.commit()

    # 2. LLM KG extraction
    entity_count, rel_count = _extract_kg_llm(doc_id, rows, db)
    print(f"  KG done: {entity_count} entities, {rel_count} relationships")

    # 3. Entity deduplication (task 5)
    merge_count = _deduplicate_entities(doc_id, db)
    if merge_count:
        print(f"  Dedup: merged {merge_count} near-duplicate entities")
        # Recount after dedup
        entity_count = db.execute(
            sql_text("SELECT COUNT(*) FROM entities WHERE document_id = :id"),
            {"id": doc_id},
        ).scalar()
        rel_count = db.execute(
            sql_text("SELECT COUNT(*) FROM relationships WHERE document_id = :id"),
            {"id": doc_id},
        ).scalar()

    # 4. Mark done
    db.execute(
        sql_text(
            "UPDATE documents SET metadata = metadata || :meta::jsonb WHERE id = :id"
        ),
        {
            "id": doc_id,
            "meta": json.dumps({
                "kg_status": "done",
                "entity_count": entity_count,
                "rel_count": rel_count,
            }),
        },
    )
    db.commit()
