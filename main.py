"""
FastAPI app — upload and query endpoints

Enhancements
------------
1. Duplicate detection — /upload and /ingest-url return 409 on duplicates.
7. Configurable retrieval weights — vector_weight / keyword_weight on query endpoints.
8. Chunking preview — /preview-file and /preview-url return chunk breakdown
   without committing anything to the database.
"""
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sqlalchemy import text as sql_text

from db import get_db
from ingest import ingest_file, ingest_url, run_kg_extraction, parse_document, parse_url, DuplicateDocumentError
from retrieve import answer_query, stream_answer_query
from conversation import ConversationStore
from repository import DocumentRepo

app = FastAPI(title="GraphRAG App")

static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    return FileResponse(str(static_dir / "index.html"))


# ---- Document upload ----

@app.post("/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    filename = file.filename or "upload"
    suffix = Path(filename).suffix or ".bin"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        stats = ingest_file(tmp_path, filename, db)
    except DuplicateDocumentError as e:
        raise HTTPException(
            status_code=409,
            detail={"message": "Document already ingested", "existing_document_id": e.existing_id},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)
    background_tasks.add_task(run_kg_extraction, stats["document_id"])
    return stats


class IngestUrlRequest(BaseModel):
    url: str


@app.post("/ingest-url")
async def ingest_url_endpoint(
    req: IngestUrlRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    url = req.url.strip()
    if not url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="URL must start with http:// or https://")
    try:
        stats = ingest_url(url, db)
    except DuplicateDocumentError as e:
        raise HTTPException(
            status_code=409,
            detail={"message": "URL already ingested", "existing_document_id": e.existing_id},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    background_tasks.add_task(run_kg_extraction, stats["document_id"])
    return stats


# ---- Chunking preview  (task 8) ----

@app.post("/preview-file")
async def preview_file_chunks(file: UploadFile = File(...)):
    """
    Parse a file and return its chunk breakdown without storing anything.
    Use this to inspect how a document will be split before committing ingestion.
    """
    filename = file.filename or "upload"
    suffix = Path(filename).suffix or ".bin"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        chunks = parse_document(tmp_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)
    return _chunk_preview_response(filename, chunks)


class PreviewUrlRequest(BaseModel):
    url: str


@app.post("/preview-url")
async def preview_url_chunks(req: PreviewUrlRequest):
    """
    Fetch a URL and return its chunk breakdown without storing anything.
    """
    url = req.url.strip()
    if not url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="URL must start with http:// or https://")
    try:
        chunks = parse_url(url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return _chunk_preview_response(url, chunks)


def _chunk_preview_response(source: str, chunks: list[dict]) -> dict:
    type_counts = {}
    for c in chunks:
        ct = c.get('content_type', 'text')
        type_counts[ct] = type_counts.get(ct, 0) + 1
    return {
        "source": source,
        "chunk_count": len(chunks),
        "type_breakdown": type_counts,
        "chunks": [
            {
                "index": i,
                "content_type": c.get('content_type', 'text'),
                "section_heading": c.get('section_heading'),
                "length": len(c['content']),
                "preview": c['content'][:150],
            }
            for i, c in enumerate(chunks)
        ],
    }


# ---- Document management ----

@app.post("/documents/{doc_id}/rerun_kg")
def rerun_kg(doc_id: str, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    repo = DocumentRepo(db)
    if not repo.exists(doc_id):
        raise HTTPException(status_code=404, detail="Document not found")
    repo.reset_processing(doc_id)
    background_tasks.add_task(run_kg_extraction, doc_id)
    return {"status": "processing restarted", "document_id": doc_id}


@app.get("/documents/{doc_id}/kg_status")
def kg_status(doc_id: str, db: Session = Depends(get_db)):
    status = DocumentRepo(db).get_status(doc_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return status


@app.get("/documents")
def list_documents(db: Session = Depends(get_db)):
    return DocumentRepo(db).list_all()


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str, db: Session = Depends(get_db)):
    if not DocumentRepo(db).delete(doc_id):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": doc_id}


# ---- Query ----

class QueryRequest(BaseModel):
    question: str
    document_id: Optional[str] = None
    conversation_id: Optional[str] = None
    # Task 7: configurable retrieval weights (defaults match existing behaviour)
    vector_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    keyword_weight: float = Field(default=0.3, ge=0.0, le=1.0)


def _conversation_setup(req: QueryRequest, db: Session):
    store = ConversationStore(db)
    ctx = store.get_or_create(req.conversation_id, req.document_id)
    store.append(ctx, "user", req.question)
    return store, ctx


@app.post("/query")
def query_document(req: QueryRequest, db: Session = Depends(get_db)):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    store, ctx = _conversation_setup(req, db)
    try:
        result = answer_query(
            req.question, req.document_id, db, ctx.history,
            vector_weight=req.vector_weight,
            keyword_weight=req.keyword_weight,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    message_id = store.append(ctx, "assistant", result["answer"])
    result["conversation_id"] = ctx.conversation_id
    result["message_id"] = message_id
    return result


@app.post("/query/stream")
async def query_document_stream(req: QueryRequest, db: Session = Depends(get_db)):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    store, ctx = _conversation_setup(req, db)

    def event_generator():
        yield f"data: {json.dumps({'type': 'start', 'conversation_id': ctx.conversation_id})}\n\n"
        full_answer: list[str] = []
        try:
            for event in stream_answer_query(
                req.question, req.document_id, db, ctx.history,
                vector_weight=req.vector_weight,
                keyword_weight=req.keyword_weight,
            ):
                if event["type"] == "token":
                    full_answer.append(event["content"])
                if event["type"] == "done":
                    message_id = store.append(ctx, "assistant", "".join(full_answer))
                    event["message_id"] = message_id
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ---- Feedback ----

class FeedbackRequest(BaseModel):
    value: int  # 1 = thumbs up, -1 = thumbs down


@app.post("/messages/{message_id}/feedback")
def submit_feedback(message_id: str, req: FeedbackRequest, db: Session = Depends(get_db)):
    if req.value not in (1, -1):
        raise HTTPException(status_code=400, detail="value must be 1 or -1")
    row = db.execute(
        sql_text("SELECT id FROM messages WHERE id = :id"), {"id": message_id}
    ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Message not found")
    db.execute(
        sql_text("""
            INSERT INTO feedback (message_id, value)
            VALUES (:mid, :val)
            ON CONFLICT (message_id) DO UPDATE SET value = EXCLUDED.value
        """),
        {"mid": message_id, "val": req.value},
    )
    db.commit()
    return {"message_id": message_id, "value": req.value}


# ---- Conversations ----

@app.get("/conversations")
def list_conversations(db: Session = Depends(get_db)):
    return ConversationStore(db).list_recent()


@app.get("/conversations/{conv_id}/messages")
def get_conversation_messages(conv_id: str, db: Session = Depends(get_db)):
    result = ConversationStore(db).get_messages(conv_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return result


class RenameRequest(BaseModel):
    title: str


@app.patch("/conversations/{conv_id}")
def rename_conversation(conv_id: str, req: RenameRequest, db: Session = Depends(get_db)):
    if not req.title.strip():
        raise HTTPException(status_code=400, detail="Title cannot be empty")
    if not ConversationStore(db).rename(conv_id, req.title):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"conversation_id": conv_id, "title": req.title.strip()}


@app.delete("/conversations/{conv_id}")
def delete_conversation(conv_id: str, db: Session = Depends(get_db)):
    if not ConversationStore(db).delete(conv_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"deleted": conv_id}
