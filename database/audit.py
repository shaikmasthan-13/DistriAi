"""Small append-only audit helpers for local prototype records."""

import json
import sqlite3
from typing import Any


def record_audit_event(
    connection: sqlite3.Connection,
    event_type: str,
    record_type: str,
    record_code: str,
    actor: str = "local_operator",
    details: dict[str, Any] | None = None,
) -> None:
    """Write a non-image, non-contact-detail audit event in the active transaction."""
    connection.execute(
        """
        INSERT INTO audit_log (
            event_type, record_type, record_code, actor, details_json
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (
            event_type,
            record_type,
            record_code,
            actor.strip() or "local_operator",
            json.dumps(details or {}, sort_keys=True),
        ),
    )
