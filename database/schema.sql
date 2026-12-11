-- DrishtiAI SQLite Schema

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS patients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_code TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    age INTEGER NOT NULL CHECK(age >= 0 AND age <= 120),
    gender TEXT NOT NULL CHECK(gender IN ('Female', 'Male', 'Other')),
    phone TEXT DEFAULT '',
    village TEXT NOT NULL,
    camp_id TEXT NOT NULL DEFAULT 'CAMP-01',
    diabetes_years REAL NOT NULL DEFAULT 0.0,
    diabetes_type TEXT NOT NULL DEFAULT 'Type 2',
    has_hypertension INTEGER NOT NULL DEFAULT 0 CHECK(has_hypertension IN (0, 1)),
    notes TEXT DEFAULT '',
    registered_by TEXT NOT NULL DEFAULT 'local_worker',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS screenings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    screening_code TEXT UNIQUE NOT NULL,
    patient_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    worker_id TEXT NOT NULL DEFAULT 'local_worker',
    consent_given INTEGER NOT NULL DEFAULT 0 CHECK(consent_given IN (0, 1)),
    consent_language TEXT NOT NULL DEFAULT 'en',
    consent_timestamp TEXT,
    left_eye_grade INTEGER,
    right_eye_grade INTEGER,
    overall_grade INTEGER,
    referable_prob REAL,
    referral_decision TEXT NOT NULL DEFAULT 'No AI result',
    screening_tier TEXT NOT NULL DEFAULT 'No AI result',
    image_quality_status TEXT NOT NULL DEFAULT 'Not assessed',
    model_version TEXT NOT NULL DEFAULT '',
    human_review_status TEXT NOT NULL DEFAULT 'Not reviewed',
    is_demo_result INTEGER NOT NULL DEFAULT 0 CHECK(is_demo_result IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS referrals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    screening_id INTEGER NOT NULL REFERENCES screenings(id) ON DELETE CASCADE,
    patient_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    priority TEXT NOT NULL DEFAULT 'Routine',
    reason TEXT NOT NULL DEFAULT '',
    hospital_name TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'Pending' CHECK(status IN ('Pending', 'Seen', 'Missed')),
    follow_up_date TEXT,
    notes TEXT DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_patients_village ON patients(village);
CREATE INDEX IF NOT EXISTS idx_screenings_patient ON screenings(patient_id);
CREATE INDEX IF NOT EXISTS idx_referrals_status ON referrals(status);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    record_type TEXT NOT NULL,
    record_code TEXT NOT NULL,
    actor TEXT NOT NULL DEFAULT 'local_operator',
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_audit_log_created ON audit_log(created_at);
