"""Fictional demo data seeder for DrishtiAI.

All records inserted by this module are clearly labelled as SAMPLE/DEMO DATA
(`DEMO-2026-*` patient codes, `is_demo_result = 1`) and must never be treated
as real clinical screening results or model validation metrics.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path

import config
from database.db import db_session, init_db

SAMPLE_PATIENTS_CSV = config.DATA_DIR / "sample_patients.csv"

# Deterministic fictional screening + referral scenarios keyed by patient_code.
# Grades and decisions here are strictly SAMPLE/DEMO DATA for UI demonstration.
_DEMO_SCREENING_SCENARIOS: list[dict[str, object]] = [
    {
        "patient_code": "DEMO-2026-001",
        "screening_code": "SCR-DEMO-001",
        "left_eye_grade": 2,
        "right_eye_grade": 1,
        "overall_grade": 2,
        "referable_prob": 0.72,
        "referral_decision": "Refer",
        "priority": "Moderate (Within 4 weeks)",
        "reason": "[SAMPLE/DEMO DATA] Moderate NPDR suspected in left eye",
        "hospital_name": "District Hospital Ophthalmology Clinic",
        "status": "Pending",
        "days_offset": -10,
        "follow_up_days": 14,
    },
    {
        "patient_code": "DEMO-2026-002",
        "screening_code": "SCR-DEMO-002",
        "left_eye_grade": 3,
        "right_eye_grade": 2,
        "overall_grade": 3,
        "referable_prob": 0.89,
        "referral_decision": "Refer",
        "priority": "Urgent (Within 1 week)",
        "reason": "[SAMPLE/DEMO DATA] Severe NPDR suspected in left eye",
        "hospital_name": "Sarojini Devi Eye Hospital",
        "status": "Pending",
        "days_offset": -12,
        "follow_up_days": -2,
    },
    {
        "patient_code": "DEMO-2026-003",
        "screening_code": "SCR-DEMO-003",
        "left_eye_grade": 0,
        "right_eye_grade": 0,
        "overall_grade": 0,
        "referable_prob": 0.08,
        "referral_decision": "Do not refer",
        "days_offset": -8,
    },
    {
        "patient_code": "DEMO-2026-004",
        "screening_code": "SCR-DEMO-004",
        "left_eye_grade": 2,
        "right_eye_grade": 2,
        "overall_grade": 2,
        "referable_prob": 0.65,
        "referral_decision": "Refer",
        "priority": "Moderate (Within 4 weeks)",
        "reason": "[SAMPLE/DEMO DATA] Bilateral Moderate NPDR suspected",
        "hospital_name": "District Hospital Ophthalmology Clinic",
        "status": "Seen",
        "days_offset": -20,
        "follow_up_days": -5,
    },
    {
        "patient_code": "DEMO-2026-005",
        "screening_code": "SCR-DEMO-005",
        "left_eye_grade": 0,
        "right_eye_grade": 1,
        "overall_grade": 1,
        "referable_prob": 0.21,
        "referral_decision": "Do not refer",
        "days_offset": -6,
    },
    {
        "patient_code": "DEMO-2026-006",
        "screening_code": "SCR-DEMO-006",
        "left_eye_grade": 4,
        "right_eye_grade": 3,
        "overall_grade": 4,
        "referable_prob": 0.94,
        "referral_decision": "Refer",
        "priority": "Immediate (Within 48 hours)",
        "reason": "[SAMPLE/DEMO DATA] Proliferative DR suspected",
        "hospital_name": "Sarojini Devi Eye Hospital",
        "status": "Pending",
        "days_offset": -5,
        "follow_up_days": -3,
    },
    {
        "patient_code": "DEMO-2026-007",
        "screening_code": "SCR-DEMO-007",
        "left_eye_grade": 1,
        "right_eye_grade": 2,
        "overall_grade": 2,
        "referable_prob": 0.44,
        "referral_decision": "Unsure: refer",
        "priority": "Moderate (Within 4 weeks)",
        "reason": "[SAMPLE/DEMO DATA] Borderline confidence near referral threshold",
        "hospital_name": "CHC Medchal Eye Unit",
        "status": "Pending",
        "days_offset": -4,
        "follow_up_days": 10,
    },
    {
        "patient_code": "DEMO-2026-008",
        "screening_code": "SCR-DEMO-008",
        "left_eye_grade": None,
        "right_eye_grade": None,
        "overall_grade": None,
        "referable_prob": None,
        "referral_decision": "Retake image",
        "days_offset": -3,
    },
    {
        "patient_code": "DEMO-2026-009",
        "screening_code": "SCR-DEMO-009",
        "left_eye_grade": 0,
        "right_eye_grade": 0,
        "overall_grade": 0,
        "referable_prob": 0.05,
        "referral_decision": "Do not refer",
        "days_offset": -3,
    },
    {
        "patient_code": "DEMO-2026-010",
        "screening_code": "SCR-DEMO-010",
        "left_eye_grade": 3,
        "right_eye_grade": 2,
        "overall_grade": 3,
        "referable_prob": 0.85,
        "referral_decision": "Refer",
        "priority": "Urgent (Within 1 week)",
        "reason": "[SAMPLE/DEMO DATA] Severe NPDR suspected; prior cataract surgery",
        "hospital_name": "District Hospital Ophthalmology Clinic",
        "status": "Seen",
        "days_offset": -15,
        "follow_up_days": -8,
    },
    {
        "patient_code": "DEMO-2026-011",
        "screening_code": "SCR-DEMO-011",
        "left_eye_grade": 1,
        "right_eye_grade": 0,
        "overall_grade": 1,
        "referable_prob": 0.17,
        "referral_decision": "Do not refer",
        "days_offset": -2,
    },
    {
        "patient_code": "DEMO-2026-012",
        "screening_code": "SCR-DEMO-012",
        "left_eye_grade": 2,
        "right_eye_grade": 1,
        "overall_grade": 2,
        "referable_prob": 0.68,
        "referral_decision": "Refer",
        "priority": "Moderate (Within 4 weeks)",
        "reason": "[SAMPLE/DEMO DATA] Moderate NPDR suspected",
        "hospital_name": "CHC Medchal Eye Unit",
        "status": "Missed",
        "days_offset": -18,
        "follow_up_days": -6,
    },
    {
        "patient_code": "DEMO-2026-013",
        "screening_code": "SCR-DEMO-013",
        "left_eye_grade": 0,
        "right_eye_grade": 0,
        "overall_grade": 0,
        "referable_prob": 0.09,
        "referral_decision": "Do not refer",
        "days_offset": -1,
    },
    {
        "patient_code": "DEMO-2026-014",
        "screening_code": "SCR-DEMO-014",
        "left_eye_grade": None,
        "right_eye_grade": None,
        "overall_grade": None,
        "referable_prob": None,
        "referral_decision": "No AI result",
        "days_offset": 0,
    },
]

_ADDITIONAL_DEMO_OUTCOMES: tuple[dict[str, object], ...] = (
    {
        "left_eye_grade": 0,
        "right_eye_grade": 0,
        "overall_grade": 0,
        "referable_prob": 0.06,
        "referral_decision": "Do not refer",
    },
    {
        "left_eye_grade": 1,
        "right_eye_grade": 0,
        "overall_grade": 1,
        "referable_prob": 0.19,
        "referral_decision": "Do not refer",
    },
    {
        "left_eye_grade": 2,
        "right_eye_grade": 1,
        "overall_grade": 2,
        "referable_prob": 0.61,
        "referral_decision": "Refer",
        "priority": "Moderate (Within 4 weeks)",
        "reason": "[SAMPLE/DEMO DATA] Illustrative moderate-grade referral",
        "hospital_name": "Sample Regional Eye Clinic",
        "status": "Pending",
        "follow_up_days": 14,
    },
    {
        "left_eye_grade": 2,
        "right_eye_grade": 2,
        "overall_grade": 2,
        "referable_prob": 0.67,
        "referral_decision": "Refer",
        "priority": "Moderate (Within 4 weeks)",
        "reason": "[SAMPLE/DEMO DATA] Illustrative moderate-grade referral",
        "hospital_name": "Sample Regional Eye Clinic",
        "status": "Seen",
        "follow_up_days": -2,
    },
    {
        "left_eye_grade": 3,
        "right_eye_grade": 2,
        "overall_grade": 3,
        "referable_prob": 0.83,
        "referral_decision": "Refer",
        "priority": "Urgent (Within 1 week)",
        "reason": "[SAMPLE/DEMO DATA] Illustrative severe-grade referral",
        "hospital_name": "Sample Regional Eye Clinic",
        "status": "Pending",
        "follow_up_days": 7,
    },
    {
        "left_eye_grade": 3,
        "right_eye_grade": 3,
        "overall_grade": 3,
        "referable_prob": 0.87,
        "referral_decision": "Refer",
        "priority": "Urgent (Within 1 week)",
        "reason": "[SAMPLE/DEMO DATA] Illustrative severe-grade referral",
        "hospital_name": "Sample Regional Eye Clinic",
        "status": "Missed",
        "follow_up_days": -3,
    },
    {
        "left_eye_grade": 4,
        "right_eye_grade": 3,
        "overall_grade": 4,
        "referable_prob": 0.96,
        "referral_decision": "Refer",
        "priority": "Immediate (Within 48 hours)",
        "reason": "[SAMPLE/DEMO DATA] Illustrative proliferative-grade referral",
        "hospital_name": "Sample Regional Eye Clinic",
        "status": "Pending",
        "follow_up_days": 2,
    },
    {
        "left_eye_grade": None,
        "right_eye_grade": None,
        "overall_grade": None,
        "referable_prob": None,
        "referral_decision": "Retake image",
    },
    {
        "left_eye_grade": None,
        "right_eye_grade": None,
        "overall_grade": None,
        "referable_prob": None,
        "referral_decision": "No AI result",
    },
    {
        "left_eye_grade": 0,
        "right_eye_grade": 1,
        "overall_grade": 1,
        "referable_prob": 0.24,
        "referral_decision": "Do not refer",
    },
)


def seed_demo_data(
    db_path: Path = config.DB_PATH,
    csv_path: Path = SAMPLE_PATIENTS_CSV,
) -> dict[str, int]:
    """Load fictional demo patients, screenings, and referrals idempotently."""
    init_db(db_path)
    now = datetime.now()

    patients_added = 0
    screenings_added = 0
    referrals_added = 0

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    screening_scenarios = list(_DEMO_SCREENING_SCENARIOS)
    existing_scenario_codes = {
        str(item["patient_code"]) for item in _DEMO_SCREENING_SCENARIOS
    }
    additional_scenario_count = 0
    for row_number, row in enumerate(rows, start=1):
        patient_code = row["patient_code"].strip()
        if patient_code in existing_scenario_codes:
            continue

        scenario = dict(
            _ADDITIONAL_DEMO_OUTCOMES[
                additional_scenario_count % len(_ADDITIONAL_DEMO_OUTCOMES)
            ]
        )
        scenario.update(
            {
                "patient_code": patient_code,
                "screening_code": f"SCR-DEMO-{row_number:03d}",
                "days_offset": -(additional_scenario_count % 14),
            }
        )
        screening_scenarios.append(scenario)
        additional_scenario_count += 1

    with db_session(db_path) as conn:
        patient_id_map: dict[str, int] = {}
        for row in rows:
            code = row["patient_code"].strip()
            existing = conn.execute(
                "SELECT id FROM patients WHERE patient_code = ?", (code,)
            ).fetchone()
            if existing:
                patient_id_map[code] = int(existing["id"])
                continue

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
                    row["full_name"].strip(),
                    int(row["age"]),
                    row["gender"].strip(),
                    row["phone"].strip(),
                    row["village"].strip(),
                    row["camp_id"].strip(),
                    float(row["diabetes_years"]),
                    row["diabetes_type"].strip(),
                    int(row["has_hypertension"]),
                    row["notes"].strip(),
                    "demo_seed",
                ),
            )
            patient_id_map[code] = int(cursor.lastrowid)
            patients_added += 1

        for item in screening_scenarios:
            p_code = str(item["patient_code"])
            s_code = str(item["screening_code"])
            patient_id = patient_id_map.get(p_code)
            if not patient_id:
                continue

            existing_scr = conn.execute(
                "SELECT id FROM screenings WHERE screening_code = ?", (s_code,)
            ).fetchone()
            if existing_scr:
                continue

            created_dt = (now + timedelta(days=int(item["days_offset"]))).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            cursor = conn.execute(
                """
                INSERT INTO screenings (
                    screening_code, patient_id, worker_id, consent_given,
                    consent_language, consent_timestamp, left_eye_grade,
                    right_eye_grade, overall_grade, referable_prob,
                    referral_decision, is_demo_result, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    s_code,
                    patient_id,
                    "demo_asha_01",
                    1,
                    "en",
                    created_dt,
                    item["left_eye_grade"],
                    item["right_eye_grade"],
                    item["overall_grade"],
                    item["referable_prob"],
                    str(item["referral_decision"]),
                    1,
                    created_dt,
                ),
            )
            screening_id = int(cursor.lastrowid)
            screenings_added += 1

            if "priority" in item:
                follow_up = (now + timedelta(days=int(item["follow_up_days"]))).strftime(
                    "%Y-%m-%d"
                )
                conn.execute(
                    """
                    INSERT INTO referrals (
                        screening_id, patient_id, priority, reason,
                        hospital_name, status, follow_up_date, notes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        screening_id,
                        patient_id,
                        str(item["priority"]),
                        str(item["reason"]),
                        str(item["hospital_name"]),
                        str(item["status"]),
                        follow_up,
                        "[SAMPLE/DEMO DATA]",
                        created_dt,
                    ),
                )
                referrals_added += 1

    return {
        "patients_added": patients_added,
        "screenings_added": screenings_added,
        "referrals_added": referrals_added,
    }


def clear_demo_data(db_path: Path = config.DB_PATH) -> int:
    """Remove all fictional demo patients (cascades to screenings and referrals)."""
    init_db(db_path)
    with db_session(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM patients WHERE patient_code LIKE 'DEMO-%' OR registered_by = 'demo_seed'"
        )
        return int(cursor.rowcount)


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed or clear fictional DrishtiAI demo data.")
    parser.add_argument("--clear", action="store_true", help="Remove all fictional demo records.")
    args = parser.parse_args()

    if args.clear:
        removed = clear_demo_data()
        print(f"Removed {removed} fictional demo patient records.")
    else:
        summary = seed_demo_data()
        print(
            "Seeded SAMPLE/DEMO DATA -> "
            f"patients: {summary['patients_added']}, "
            f"screenings: {summary['screenings_added']}, "
            f"referrals: {summary['referrals_added']}"
        )


if __name__ == "__main__":
    main()
