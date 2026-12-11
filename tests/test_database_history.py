import sqlite3
from pathlib import Path

from database.db import (
    create_patient,
    create_screening_intake,
    delete_screening_record,
    init_db,
    list_audit_history,
    list_referrals,
    list_screening_history,
    update_screening_review_status,
)


def test_init_db_migrates_existing_screenings_table(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy.db"
    with sqlite3.connect(db_file) as connection:
        connection.executescript(
            """
            CREATE TABLE patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_code TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                age INTEGER NOT NULL,
                gender TEXT NOT NULL,
                phone TEXT DEFAULT '',
                village TEXT NOT NULL,
                camp_id TEXT NOT NULL DEFAULT 'CAMP-01',
                diabetes_years REAL NOT NULL DEFAULT 0.0,
                diabetes_type TEXT NOT NULL DEFAULT 'Type 2',
                has_hypertension INTEGER NOT NULL DEFAULT 0,
                notes TEXT DEFAULT '',
                registered_by TEXT NOT NULL DEFAULT 'local_worker',
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE TABLE screenings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                screening_code TEXT UNIQUE NOT NULL,
                patient_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
                worker_id TEXT NOT NULL DEFAULT 'local_worker',
                consent_given INTEGER NOT NULL DEFAULT 0,
                consent_language TEXT NOT NULL DEFAULT 'en',
                consent_timestamp TEXT,
                left_eye_grade INTEGER,
                right_eye_grade INTEGER,
                overall_grade INTEGER,
                referable_prob REAL,
                referral_decision TEXT NOT NULL DEFAULT 'No AI result',
                is_demo_result INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """
        )

    init_db(db_file)
    with sqlite3.connect(db_file) as connection:
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(screenings)")
        }

    assert {
        "screening_tier",
        "image_quality_status",
        "model_version",
        "human_review_status",
    }.issubset(columns)

    patient = create_patient(
        full_name="DR-TEST-PSEUDONYM",
        age=0,
        gender="Other",
        village="Not recorded",
        db_path=db_file,
    )
    screening = create_screening_intake(
        patient_id=int(patient["id"]),
        consent_given=True,
        db_path=db_file,
    )
    record = list_screening_history(db_path=db_file)[0]
    assert record["screening_code"] == screening["screening_code"]
    assert record["screening_tier"] == "No AI result"
    assert record["image_quality_status"] == "Not assessed"
    assert record["human_review_status"] == "Not reviewed"


def test_review_and_delete_preserve_audit_event_and_remove_referral(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "history.db"
    init_db(db_file)
    patient = create_patient(
        full_name="DR-TEST-PSEUDONYM",
        age=0,
        gender="Other",
        village="Not recorded",
        db_path=db_file,
    )
    screening = create_screening_intake(
        patient_id=int(patient["id"]),
        consent_given=True,
        referral_priority="Routine",
        referral_reason="Clinician-directed review.",
        db_path=db_file,
    )

    updated = update_screening_review_status(
        screening_id=int(screening["screening_id"]),
        status="Reviewed",
        actor="reviewer_01",
        db_path=db_file,
    )
    assert updated["human_review_status"] == "Reviewed"

    deleted_code = delete_screening_record(
        screening_id=int(screening["screening_id"]),
        db_path=db_file,
    )
    assert deleted_code == screening["screening_code"]
    assert list_screening_history(db_path=db_file) == []
    assert list_referrals(db_path=db_file) == []

    audit_events = list_audit_history(db_path=db_file)
    event_types = [event["event_type"] for event in audit_events]
    assert "screening_review_status_updated" in event_types
    assert "screening_deleted" in event_types
    assert all("phone" not in event["details_json"] for event in audit_events)
