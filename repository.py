"""
Document repository: all document-level DB operations in one place.
Routes call methods; no SQL leaks into main.py.
"""
from typing import Optional

from sqlalchemy.orm import Session
from sqlalchemy import text as sql_text


class DocumentRepo:
    def __init__(self, db: Session):
        self._db = db

    def list_all(self) -> list[dict]:
        rows = self._db.execute(
            sql_text(
                "SELECT id, filename, file_type, uploaded_at "
                "FROM documents ORDER BY uploaded_at DESC"
            )
        ).fetchall()
        return [
            {"id": str(r[0]), "filename": r[1], "file_type": r[2], "uploaded_at": str(r[3])}
            for r in rows
        ]

    def exists(self, doc_id: str) -> bool:
        return self._db.execute(
            sql_text("SELECT id FROM documents WHERE id = :id"), {"id": doc_id}
        ).fetchone() is not None

    def delete(self, doc_id: str) -> bool:
        """Delete document and all cascaded data. Returns False if not found."""
        result = self._db.execute(
            sql_text("DELETE FROM documents WHERE id = :id RETURNING id"), {"id": doc_id}
        )
        self._db.commit()
        return result.rowcount > 0

    def get_status(self, doc_id: str) -> Optional[dict]:
        """Return processing status dict, or None if the document doesn't exist."""
        row = self._db.execute(
            sql_text("SELECT metadata FROM documents WHERE id = :id"), {"id": doc_id}
        ).fetchone()
        if not row:
            return None
        meta = row[0] or {}
        return {
            "kg_status": meta.get("kg_status", "unknown"),
            "entity_count": meta.get("entity_count", 0),
            "relationship_count": meta.get("rel_count", 0),
        }

    def reset_processing(self, doc_id: str) -> None:
        """Reset processing status and clear derived KG data so it can be re-run."""
        self._db.execute(
            sql_text(
                "UPDATE documents "
                "SET metadata = metadata || '{\"kg_status\":\"pending\"}'::jsonb "
                "WHERE id = :id"
            ),
            {"id": doc_id},
        )
        self._db.execute(sql_text("DELETE FROM entities WHERE document_id = :id"), {"id": doc_id})
        self._db.execute(sql_text("DELETE FROM relationships WHERE document_id = :id"), {"id": doc_id})
        self._db.commit()
