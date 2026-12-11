"""SQLite database helpers for DrishtiAI."""

from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
import sqlite3
from typing import Any, Iterator

import config
from database.audit import record_audit_event


def get_connection(db_path: Path = config.DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and dict-like row access."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Path = config.DB_PATH) -> Iterator[sqlite3.Connection]:
    """Context manager that commits on success and rolls back on error."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = config.DB_PATH) -> None:
    """Initialize all database tables from schema.sql."""
    schema_sql = config.SCHEMA_PATH.read_text(encoding="utf-8")
    with db_session(db_path) as conn:
        conn.executescript(schema_sql)
        existing_columns = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(screenings)").fetchall()
        }
        migrations = {
            "screening_tier": "TEXT NOT NULL DEFAULT 'No AI result'",
            "image_quality_status": "TEXT NOT NULL DEFAULT 'Not assessed'",
            "model_version": "TEXT NOT NULL DEFAULT ''",
            "human_review_status": "TEXT NOT NULL DEFAULT 'Not reviewed'",
        }
        for column, definition in migrations.items():
            if column not in existing_columns:
                conn.execute(f"ALTER TABLE screenings ADD COLUMN {column} {definition}")


def _generate_patient_code(conn: sqlite3.Connection) -> str:
    """Generate a sequential human-readable patient code like DR-2026-0001."""
    year = datetime.now().year
    row = conn.execute("SELECT COALESCE(MAX(id), 0) AS max_id FROM patients").fetchone()
    next_num = int(row["max_id"]) + 1
    return f"DR-{year}-{next_num:04d}"


def create_patient(
    full_name: str,
    age: int,
    gender: str,
    village: str,
    phone: str = "",
    camp_id: str = "CAMP-01",
    diabetes_years: float = 0.0,
    diabetes_type: str = "Type 2",
    has_hypertension: bool = False,
    notes: str = "",
    registered_by: str = "local_worker",
    patient_code: str | None = None,
    db_path: Path = config.DB_PATH,
) -> dict[str, Any]:
    """Insert a new patient record and return the saved row as a dictionary."""
    clean_name = full_name.strip()
    clean_village = village.strip()
    if not clean_name:
        raise ValueError("Patient full name is required.")
    if not clean_village:
        raise ValueError("Village / locality is required.")
    if not (0 <= int(age) <= 120):
        raise ValueError("Age must be between 0 and 120.")

    with db_session(db_path) as conn:
        code = (patient_code or "").strip() or _generate_patient_code(conn)
        try:
            cursor = conn.execute(
                """
                INSERT INTO patients (
                    patient_code, full_name, age, gender, phone, village,
                    camp_id, diabetes_years, diabetes_type, has_hypertension,
                    notes, registered_by
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    code,
                    clean_name,
                    int(age),
                    gender,
                    phone.strip(),
                    clean_village,
                    camp_id.strip() or "CAMP-01",
                    float(diabetes_years),
                    diabetes_type,
                    1 if has_hypertension else 0,
                    notes.strip(),
                    registered_by.strip() or "local_worker",
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Patient code '{code}' already exists.") from exc

        row = conn.execute("SELECT * FROM patients WHERE id = ?", (cursor.lastrowid,)).fetchone()
        record_audit_event(
            conn,
            event_type="patient_created",
            record_type="patient",
            record_code=code,
            actor=registered_by,
            details={"pseudonymous_id_only": clean_name == code and not phone.strip()},
        )
        return dict(row)


def list_patients(search: str = "", db_path: Path = config.DB_PATH) -> list[dict[str, Any]]:
    """Return registered patients ordered newest first, optionally filtered by query."""
    with db_session(db_path) as conn:
        query = search.strip()
        if query:
            like = f"%{query}%"
            rows = conn.execute(
                """
                SELECT * FROM patients
                WHERE full_name LIKE ? OR patient_code LIKE ? OR village LIKE ? OR phone LIKE ?
                ORDER BY id DESC
                """,
                (like, like, like, like),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM patients ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]


def get_dashboard_metrics(db_path: Path = config.DB_PATH) -> dict[str, Any]:
    """Compute real summary counts directly from SQLite tables."""
    with db_session(db_path) as conn:
        total_patients = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
        total_screenings = conn.execute("SELECT COUNT(*) FROM screenings").fetchone()[0]
        referable_cases = conn.execute(
            "SELECT COUNT(*) FROM screenings WHERE referral_decision IN ('Refer', 'Unsure: refer')"
        ).fetchone()[0]
        pending_referrals = conn.execute(
            "SELECT COUNT(*) FROM referrals WHERE status = 'Pending'"
        ).fetchone()[0]
        seen_referrals = conn.execute(
            "SELECT COUNT(*) FROM referrals WHERE status = 'Seen'"
        ).fetchone()[0]
        total_referrals = conn.execute("SELECT COUNT(*) FROM referrals").fetchone()[0]
        demo_patients = conn.execute(
            "SELECT COUNT(*) FROM patients WHERE patient_code LIKE 'DEMO-%' OR registered_by = 'demo_seed'"
        ).fetchone()[0]
        demo_screenings = conn.execute(
            "SELECT COUNT(*) FROM screenings WHERE is_demo_result = 1"
        ).fetchone()[0]

    completion_rate = (seen_referrals / total_referrals * 100.0) if total_referrals > 0 else 0.0
    return {
        "total_patients": int(total_patients),
        "total_screenings": int(total_screenings),
        "referable_cases": int(referable_cases),
        "pending_referrals": int(pending_referrals),
        "total_referrals": int(total_referrals),
        "referral_completion_rate": round(completion_rate, 1),
        "demo_patients": int(demo_patients),
        "demo_screenings": int(demo_screenings),
    }


def get_recent_screenings(
    limit: int = 20, db_path: Path = config.DB_PATH
) -> list[dict[str, Any]]:
    """Return recent screenings joined with patient and referral details."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                s.screening_code,
                p.patient_code,
                p.full_name,
                p.village,
                s.overall_grade,
                s.referral_decision,
                s.screening_tier,
                s.image_quality_status,
                s.model_version,
                s.human_review_status,
                r.priority AS referral_priority,
                r.status AS referral_status,
                s.is_demo_result,
                s.created_at
            FROM screenings s
            JOIN patients p ON p.id = s.patient_id
            LEFT JOIN referrals r ON r.screening_id = s.id
            ORDER BY s.created_at DESC, s.id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]


def create_screening_intake(
    patient_id: int,
    consent_given: bool,
    consent_language: str = "en",
    worker_id: str = "local_worker",
    referral_priority: str | None = None,
    referral_reason: str = "",
    referral_hospital: str = "",
    follow_up_date: date | None = None,
    left_eye_grade: int | None = None,
    right_eye_grade: int | None = None,
    overall_grade: int | None = None,
    referable_prob: float | None = None,
    referral_decision: str = "No AI result",
    screening_tier: str = "No AI result",
    image_quality_status: str = "Not assessed",
    model_version: str = "",
    human_review_status: str = "Not reviewed",
    db_path: Path = config.DB_PATH,
) -> dict[str, Any]:
    """Record a consented screening intake without making an AI prediction."""
    if not consent_given:
        raise ValueError("Consent is required before recording a screening.")
    if referral_priority is not None and referral_priority not in config.REFERRAL_PRIORITIES:
        raise ValueError("Select a valid referral priority.")

    clean_reason = referral_reason.strip()
    if referral_priority is not None and not clean_reason:
        raise ValueError("A clinician-directed referral reason is required.")
    for grade in (left_eye_grade, right_eye_grade, overall_grade):
        if grade is not None and not 0 <= int(grade) < config.NUM_CLASSES:
            raise ValueError("Recorded grades must be between 0 and 4.")
    if referable_prob is not None and not 0.0 <= float(referable_prob) <= 1.0:
        raise ValueError("Referable probability must be between 0 and 1.")
    if referral_decision not in {
        "No AI result",
        "Retake image",
        "Unsure: refer",
        "Refer",
        "Do not refer",
    }:
        raise ValueError("Select a supported screening result.")
    if screening_tier not in config.SCREENING_TIERS:
        raise ValueError("Select a supported screening tier.")
    if image_quality_status not in config.IMAGE_QUALITY_STATUSES:
        raise ValueError("Select a supported image-quality status.")
    if human_review_status not in config.HUMAN_REVIEW_STATUSES:
        raise ValueError("Select a supported human-review status.")

    with db_session(db_path) as conn:
        patient = conn.execute(
            """
            SELECT id, patient_code, full_name, registered_by
            FROM patients
            WHERE id = ?
            """,
            (int(patient_id),),
        ).fetchone()
        if patient is None:
            raise ValueError("Select a patient that exists in the local database.")

        next_id = int(
            conn.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM screenings").fetchone()[0]
        )
        screening_code = f"SCR-{datetime.now().year}-{next_id:04d}"
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor = conn.execute(
            """
            INSERT INTO screenings (
                screening_code, patient_id, worker_id, consent_given,
                consent_language, consent_timestamp, referral_decision,
                screening_tier, image_quality_status, model_version,
                human_review_status, left_eye_grade, right_eye_grade,
                overall_grade, referable_prob, is_demo_result, created_at
            ) VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                screening_code,
                int(patient["id"]),
                worker_id.strip() or "local_worker",
                consent_language.strip() or "en",
                created_at,
                referral_decision,
                screening_tier,
                image_quality_status,
                model_version.strip(),
                human_review_status,
                left_eye_grade,
                right_eye_grade,
                overall_grade,
                referable_prob,
                created_at,
            ),
        )
        screening_id = int(cursor.lastrowid)
        referral_id: int | None = None

        if referral_priority is not None:
            referral_cursor = conn.execute(
                """
                INSERT INTO referrals (
                    screening_id, patient_id, priority, reason, hospital_name,
                    status, follow_up_date, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, 'Pending', ?, ?, ?)
                """,
                (
                    screening_id,
                    int(patient["id"]),
                    referral_priority,
                    clean_reason,
                    referral_hospital.strip(),
                    follow_up_date.isoformat() if follow_up_date else None,
                    "Clinician-directed; no AI result used.",
                    created_at,
                ),
            )
            referral_id = int(referral_cursor.lastrowid)

        record_audit_event(
            conn,
            event_type="screening_created",
            record_type="screening",
            record_code=screening_code,
            actor=worker_id,
            details={
                "screening_tier": screening_tier,
                "image_quality_status": image_quality_status,
                "model_version": model_version.strip(),
                "human_review_status": human_review_status,
            },
        )

        return {
            "screening_id": screening_id,
            "screening_code": screening_code,
            "patient_code": str(patient["patient_code"]),
            "full_name": str(patient["full_name"]),
            "is_demo_patient": (
                str(patient["patient_code"]).startswith("DEMO-")
                or str(patient["registered_by"]) == "demo_seed"
            ),
            "referral_id": referral_id,
        }


def list_referrals(
    limit: int = 100, db_path: Path = config.DB_PATH
) -> list[dict[str, Any]]:
    """Return recent referrals with their patient and screening identifiers."""
    if int(limit) < 1:
        raise ValueError("Referral limit must be greater than zero.")
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                r.id AS referral_id,
                r.screening_id,
                s.screening_code,
                p.patient_code,
                p.full_name,
                p.village,
                r.priority,
                r.reason,
                r.hospital_name,
                r.status,
                r.follow_up_date,
                r.created_at,
                s.is_demo_result
            FROM referrals r
            JOIN screenings s ON s.id = r.screening_id
            JOIN patients p ON p.id = r.patient_id
            ORDER BY
                CASE r.status
                    WHEN 'Pending' THEN 0
                    WHEN 'Missed' THEN 1
                    WHEN 'Seen' THEN 2
                    ELSE 3
                END,
                r.created_at DESC,
                r.id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return [dict(row) for row in rows]


def update_referral_status(
    referral_id: int,
    status: str,
    db_path: Path = config.DB_PATH,
) -> dict[str, Any]:
    """Update an existing referral's follow-up status."""
    if status not in config.REFERRAL_STATUSES:
        raise ValueError("Select a valid referral status.")

    with db_session(db_path) as conn:
        cursor = conn.execute(
            "UPDATE referrals SET status = ? WHERE id = ?",
            (status, int(referral_id)),
        )
        if cursor.rowcount == 0:
            raise ValueError("The selected referral no longer exists.")
        row = conn.execute(
            """
            SELECT r.id AS referral_id, r.status, s.screening_code, p.full_name
            FROM referrals r
            JOIN screenings s ON s.id = r.screening_id
            JOIN patients p ON p.id = r.patient_id
            WHERE r.id = ?
            """,
            (int(referral_id),),
        ).fetchone()
        record_audit_event(
            conn,
            event_type="referral_status_updated",
            record_type="referral",
            record_code=str(row["screening_code"]),
            details={"status": status},
        )
        return dict(row)


def list_screening_history(
    limit: int = 200,
    db_path: Path = config.DB_PATH,
) -> list[dict[str, Any]]:
    """Return screening history with pseudonymous identifiers and workflow metadata."""
    if int(limit) < 1:
        raise ValueError("Screening history limit must be greater than zero.")
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                s.id AS screening_id,
                s.screening_code,
                p.patient_code,
                s.created_at,
                s.screening_tier,
                s.referral_decision,
                s.image_quality_status,
                s.model_version,
                s.human_review_status,
                s.is_demo_result
            FROM screenings s
            JOIN patients p ON p.id = s.patient_id
            ORDER BY s.created_at DESC, s.id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return [dict(row) for row in rows]


def update_screening_review_status(
    screening_id: int,
    status: str,
    actor: str = "local_operator",
    db_path: Path = config.DB_PATH,
) -> dict[str, Any]:
    """Update a human review marker and append an audit event."""
    if status not in config.HUMAN_REVIEW_STATUSES:
        raise ValueError("Select a supported human-review status.")
    with db_session(db_path) as conn:
        cursor = conn.execute(
            "UPDATE screenings SET human_review_status = ? WHERE id = ?",
            (status, int(screening_id)),
        )
        if cursor.rowcount == 0:
            raise ValueError("The selected screening record no longer exists.")
        row = conn.execute(
            "SELECT screening_code, human_review_status FROM screenings WHERE id = ?",
            (int(screening_id),),
        ).fetchone()
        record_audit_event(
            conn,
            event_type="screening_review_status_updated",
            record_type="screening",
            record_code=str(row["screening_code"]),
            actor=actor,
            details={"human_review_status": status},
        )
        return dict(row)


def delete_screening_record(
    screening_id: int,
    actor: str = "local_operator",
    db_path: Path = config.DB_PATH,
) -> str:
    """Delete one screening and linked referral while preserving a minimal audit event."""
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT screening_code FROM screenings WHERE id = ?",
            (int(screening_id),),
        ).fetchone()
        if row is None:
            raise ValueError("The selected screening record no longer exists.")
        screening_code = str(row["screening_code"])
        record_audit_event(
            conn,
            event_type="screening_deleted",
            record_type="screening",
            record_code=screening_code,
            actor=actor,
            details={"linked_referrals_deleted": True},
        )
        conn.execute("DELETE FROM screenings WHERE id = ?", (int(screening_id),))
        return screening_code


def list_audit_history(
    limit: int = 200,
    db_path: Path = config.DB_PATH,
) -> list[dict[str, Any]]:
    """Return recent local audit events without patient contact details."""
    if int(limit) < 1:
        raise ValueError("Audit history limit must be greater than zero.")
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT event_type, record_type, record_code, actor, details_json, created_at
            FROM audit_log
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return [dict(row) for row in rows]


def get_screening_grade_distribution(
    db_path: Path = config.DB_PATH,
) -> list[dict[str, Any]]:
    """Return screening counts by recorded grade, including ungraded records."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT overall_grade, COUNT(*) AS screening_count
            FROM screenings
            GROUP BY overall_grade
            ORDER BY overall_grade
            """
        ).fetchall()
        return [dict(row) for row in rows]


def get_referral_status_summary(
    db_path: Path = config.DB_PATH,
) -> list[dict[str, Any]]:
    """Return referral counts in the order used by the camp follow-up workflow."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT status, COUNT(*) AS referral_count
            FROM referrals
            GROUP BY status
            ORDER BY CASE status
                WHEN 'Pending' THEN 0
                WHEN 'Seen' THEN 1
                WHEN 'Missed' THEN 2
                ELSE 3
            END
            """
        ).fetchall()
        return [dict(row) for row in rows]


def get_screening_activity(
    db_path: Path = config.DB_PATH,
) -> list[dict[str, Any]]:
    """Return daily screening counts for the last 14 calendar days."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT DATE(created_at) AS screening_date, COUNT(*) AS screenings
            FROM screenings
            WHERE DATE(created_at) >= DATE('now', '-13 days')
            GROUP BY DATE(created_at)
            ORDER BY screening_date
            """
        ).fetchall()
        return [dict(row) for row in rows]


def get_village_summary(db_path: Path = config.DB_PATH) -> list[dict[str, Any]]:
    """Return patient counts grouped by village from SQLite."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                p.village AS village,
                COUNT(DISTINCT p.id) AS patients_registered,
                COUNT(s.id) AS screenings_completed
            FROM patients p
            LEFT JOIN screenings s ON s.patient_id = p.id
            GROUP BY p.village
            ORDER BY patients_registered DESC, p.village ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]
