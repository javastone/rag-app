"""
Conversation management: get-or-create, history loading, message persistence.
All conversation SQL and policy (history limit) lives here.
"""
from dataclasses import dataclass, field
from typing import Optional

from sqlalchemy.orm import Session
from sqlalchemy import text as sql_text

HISTORY_LIMIT = 20


@dataclass
class ConversationContext:
    conversation_id: str
    history: list[dict] = field(default_factory=list)


class ConversationStore:
    def __init__(self, db: Session):
        self._db = db

    def get_or_create(
        self, conversation_id: Optional[str], document_id: Optional[str]
    ) -> ConversationContext:
        """Validate an existing conversation or create a fresh one, then load history."""
        db = self._db
        if conversation_id:
            row = db.execute(
                sql_text("SELECT id FROM conversations WHERE id = :id"),
                {"id": conversation_id},
            ).fetchone()
            if not row:
                conversation_id = None  # stale — start fresh

        if not conversation_id:
            row = db.execute(
                sql_text("INSERT INTO conversations (document_id) VALUES (:doc_id) RETURNING id"),
                {"doc_id": document_id},
            ).fetchone()
            db.commit()
            conversation_id = str(row[0])

        history_rows = db.execute(
            sql_text(
                "SELECT role, content FROM messages "
                "WHERE conversation_id = :cid ORDER BY created_at DESC LIMIT :limit"
            ),
            {"cid": conversation_id, "limit": HISTORY_LIMIT},
        ).fetchall()
        history = [{"role": r[0], "content": r[1]} for r in reversed(history_rows)]
        return ConversationContext(conversation_id=conversation_id, history=history)

    def append(self, ctx: ConversationContext, role: str, content: str) -> str:
        """Persist a message and return its UUID string."""
        row = self._db.execute(
            sql_text(
                "INSERT INTO messages (conversation_id, role, content) "
                "VALUES (:cid, :role, :content) RETURNING id"
            ),
            {"cid": ctx.conversation_id, "role": role, "content": content},
        ).fetchone()
        self._db.commit()
        return str(row[0])

    def rename(self, conversation_id: str, title: str) -> bool:
        """Set a custom title for a conversation. Returns False if not found."""
        result = self._db.execute(
            sql_text("UPDATE conversations SET title = :title WHERE id = :id RETURNING id"),
            {"id": conversation_id, "title": title.strip()},
        )
        self._db.commit()
        return result.rowcount > 0

    def delete(self, conversation_id: str) -> bool:
        """Delete a conversation and all its messages. Returns False if not found."""
        result = self._db.execute(
            sql_text("DELETE FROM conversations WHERE id = :id RETURNING id"),
            {"id": conversation_id},
        )
        self._db.commit()
        return result.rowcount > 0

    def list_recent(self, limit: int = 50) -> list[dict]:
        """Return recent non-empty conversations with title."""
        rows = self._db.execute(
            sql_text("""
                SELECT c.id, c.created_at, d.filename, c.title,
                       (SELECT content FROM messages
                        WHERE conversation_id = c.id AND role = 'user'
                        ORDER BY created_at ASC LIMIT 1) AS first_msg,
                       (SELECT COUNT(*) FROM messages WHERE conversation_id = c.id) AS msg_count
                FROM conversations c
                LEFT JOIN documents d ON d.id = c.document_id
                ORDER BY c.created_at DESC
                LIMIT :limit
            """),
            {"limit": limit},
        ).fetchall()
        return [
            {
                "id": str(r[0]),
                "created_at": str(r[1]),
                "document_name": r[2],
                "title": (r[3] or r[4] or "New conversation")[:80],
                "message_count": r[5],
            }
            for r in rows
            if r[5] and r[5] > 0
        ]

    def get_messages(self, conversation_id: str) -> Optional[dict]:
        """Return full message history for a conversation, or None if not found."""
        conv = self._db.execute(
            sql_text("SELECT id, document_id FROM conversations WHERE id = :id"),
            {"id": conversation_id},
        ).fetchone()
        if not conv:
            return None
        rows = self._db.execute(
            sql_text(
                "SELECT role, content, created_at, id FROM messages "
                "WHERE conversation_id = :cid ORDER BY created_at ASC"
            ),
            {"cid": conversation_id},
        ).fetchall()
        return {
            "conversation_id": conversation_id,
            "document_id": str(conv[1]) if conv[1] else None,
            "messages": [
                {"role": r[0], "content": r[1], "created_at": str(r[2]), "id": str(r[3])}
                for r in rows
            ],
        }
