import sqlite3
import os
import json
import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "mediscribe.db")

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes SQLite schema for users, prescriptions, items, and medication schedules."""
    conn = get_connection()
    cursor = conn.cursor()

    # Users Table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    ''')

    # Prescriptions Table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS prescriptions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        result_file TEXT UNIQUE,
        patient_name TEXT,
        doctor_name TEXT,
        date TEXT,
        raw_text TEXT,
        cleaned_text TEXT,
        confidence REAL,
        quality_status TEXT,
        image_path TEXT,
        preprocessed_path TEXT,
        created_at TEXT,
        is_reviewed INTEGER DEFAULT 0,
        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
    )
    ''')

    # Prescription Items Table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS prescription_items (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        prescription_id INTEGER,
        item_index INTEGER,
        medicine_name TEXT,
        standardized_name TEXT,
        form TEXT,
        strength TEXT,
        dosage TEXT,
        frequency TEXT,
        duration TEXT,
        instructions TEXT,
        status TEXT,
        confidence REAL,
        uncertainty_flags TEXT,
        FOREIGN KEY(prescription_id) REFERENCES prescriptions(id) ON DELETE CASCADE
    )
    ''')

    # Medication Schedules Table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS medication_schedules (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        prescription_id INTEGER,
        medicine_name TEXT,
        time_slot TEXT,
        timing_instruction TEXT,
        status TEXT DEFAULT 'Pending',
        scheduled_date TEXT,
        updated_at TEXT,
        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
        FOREIGN KEY(prescription_id) REFERENCES prescriptions(id) ON DELETE CASCADE
    )
    ''')

    # Migration: Ensure user_id column exists on older schemas
    try:
        cursor.execute('ALTER TABLE prescriptions ADD COLUMN user_id INTEGER')
    except Exception:
        pass

    try:
        cursor.execute('ALTER TABLE medication_schedules ADD COLUMN user_id INTEGER')
    except Exception:
        pass

    conn.commit()
    conn.close()


# =====================================================================
# User Authentication Helpers
# =====================================================================

def create_user(name, email, password_hash):
    """Registers a new patient account."""
    init_db()
    conn = get_connection()
    cursor = conn.cursor()
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        cursor.execute('''
        INSERT INTO users (name, email, password_hash, created_at)
        VALUES (?, ?, ?, ?)
        ''', (name.strip(), email.strip().lower(), password_hash, now_str))
        user_id = cursor.lastrowid
        conn.commit()
        return user_id
    except sqlite3.IntegrityError:
        return None
    finally:
        conn.close()


def get_user_by_email(email):
    """Retrieves patient account by email."""
    init_db()
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM users WHERE email = ?', (email.strip().lower(),))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def get_user_by_id(user_id):
    """Retrieves patient account by ID."""
    init_db()
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM users WHERE id = ?', (int(user_id),))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


# =====================================================================
# Prescription Storage & Retrieval
# =====================================================================

def save_prescription_record(record_data, items=None, is_reviewed=False, user_id=None):
    """Saves or updates a prescription and its structured medication items with patient scoping."""
    init_db()
    conn = get_connection()
    cursor = conn.cursor()

    result_file = record_data.get("result_file") or f"{int(datetime.datetime.now().timestamp())}_results.json"
    created_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # If user_id not provided in args, check record_data
    if user_id is None:
        user_id = record_data.get("user_id")

    # Preserve existing user_id and raw_text if already in DB
    existing_user_id = None
    existing_raw_text = None
    cursor.execute('SELECT user_id, raw_text FROM prescriptions WHERE result_file = ?', (result_file,))
    exist_row = cursor.fetchone()
    if exist_row:
        existing_user_id = exist_row["user_id"]
        existing_raw_text = exist_row["raw_text"]

    effective_user_id = user_id if user_id is not None else existing_user_id
    raw_text = record_data.get("raw_text", "")
    if not raw_text and existing_raw_text:
        raw_text = existing_raw_text

    cleaned_text = record_data.get("cleaned_text", "")
    conf_score = float(record_data.get("confidence", record_data.get("accuracy", {}).get("overall_accuracy", 85.0)))

    cursor.execute('''
    INSERT INTO prescriptions (
        user_id, result_file, patient_name, doctor_name, date, raw_text, cleaned_text,
        confidence, quality_status, image_path, preprocessed_path, created_at, is_reviewed
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(result_file) DO UPDATE SET
        user_id=COALESCE(excluded.user_id, prescriptions.user_id),
        patient_name=excluded.patient_name,
        doctor_name=excluded.doctor_name,
        date=excluded.date,
        raw_text=CASE WHEN excluded.raw_text != '' THEN excluded.raw_text ELSE prescriptions.raw_text END,
        cleaned_text=CASE WHEN excluded.cleaned_text != '' THEN excluded.cleaned_text ELSE prescriptions.cleaned_text END,
        confidence=excluded.confidence,
        quality_status=excluded.quality_status,
        is_reviewed=excluded.is_reviewed
    ''', (
        effective_user_id,
        result_file,
        record_data.get("patient_name", "Patient"),
        record_data.get("doctor_name", "Doctor"),
        record_data.get("date", datetime.datetime.now().strftime("%Y-%m-%d")),
        raw_text,
        cleaned_text,
        conf_score,
        record_data.get("quality_status", "Processed"),
        record_data.get("image_path", ""),
        record_data.get("preprocessed_image", record_data.get("preprocessed_path", "")),
        created_at,
        1 if is_reviewed else 0
    ))

    cursor.execute('SELECT id FROM prescriptions WHERE result_file = ?', (result_file,))
    row = cursor.fetchone()
    prescription_id = row["id"] if row else cursor.lastrowid

    # If structured items provided, sync them
    if items is not None:
        cursor.execute('DELETE FROM prescription_items WHERE prescription_id = ?', (prescription_id,))
        for idx, it in enumerate(items):
            flags_json = json.dumps(it.get("uncertainty_flags", []))
            cursor.execute('''
            INSERT INTO prescription_items (
                prescription_id, item_index, medicine_name, standardized_name,
                form, strength, dosage, frequency, duration, instructions,
                status, confidence, uncertainty_flags
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                prescription_id,
                idx,
                it.get("medicine_name", "Unknown Medicine"),
                it.get("standardized_candidate") or it.get("standardized_name") or it.get("medicine_name"),
                it.get("form", "Tablet"),
                it.get("strength", "Not specified"),
                it.get("dosage", "1 unit"),
                it.get("frequency", "As directed"),
                it.get("duration", "Not specified"),
                it.get("instructions", "As directed"),
                it.get("status", "Validated"),
                float(it.get("ocr_confidence", it.get("confidence", 85.0))),
                flags_json
            ))

        # Generate personalized schedule entries for this patient
        generate_schedule_entries(cursor, prescription_id, items, user_id=effective_user_id)

    conn.commit()
    conn.close()
    return prescription_id


def generate_schedule_entries(cursor, prescription_id, items, user_id=None):
    """Builds a daily medication schedule from reviewed items for the authenticated patient."""
    cursor.execute('DELETE FROM medication_schedules WHERE prescription_id = ?', (prescription_id,))
    today_str = datetime.datetime.now().strftime("%Y-%m-%d")

    for item in items:
        name = item.get("standardized_candidate") or item.get("medicine_name")
        if not name or len(name.strip()) <= 1:
            continue

        freq = (item.get("frequency") or "").lower()
        inst = item.get("instructions") or "Follow prescription instructions"

        time_slots = []
        if "once" in freq or "1x" in freq or "od" in freq or "1-0-0" in freq:
            time_slots = ["Morning (09:00 AM)"]
        elif "twice" in freq or "2x" in freq or "bd" in freq or "bid" in freq or "1-0-1" in freq:
            time_slots = ["Morning (09:00 AM)", "Night (09:00 PM)"]
        elif "three" in freq or "thrice" in freq or "tid" in freq or "tds" in freq or "1-1-1" in freq:
            time_slots = ["Morning (09:00 AM)", "Afternoon (02:00 PM)", "Night (09:00 PM)"]
        else:
            time_slots = ["Morning (09:00 AM)"]

        for slot in time_slots:
            cursor.execute('''
            INSERT INTO medication_schedules (
                user_id, prescription_id, medicine_name, time_slot, timing_instruction,
                status, scheduled_date, updated_at
            ) VALUES (?, ?, ?, ?, ?, 'Pending', ?, ?)
            ''', (user_id, prescription_id, name, slot, inst, today_str, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")))


def get_prescription_by_file(result_file, user_id=None):
    """Fetches a prescription and its items by JSON filename or ID, scoped to user if specified."""
    init_db()
    conn = get_connection()
    cursor = conn.cursor()

    if str(result_file).isdigit():
        if user_id is not None:
            cursor.execute('SELECT * FROM prescriptions WHERE id = ? AND (user_id = ? OR user_id IS NULL)', (int(result_file), user_id))
        else:
            cursor.execute('SELECT * FROM prescriptions WHERE id = ?', (int(result_file),))
    else:
        if user_id is not None:
            cursor.execute('SELECT * FROM prescriptions WHERE result_file = ? AND (user_id = ? OR user_id IS NULL)', (result_file, user_id))
        else:
            cursor.execute('SELECT * FROM prescriptions WHERE result_file = ?', (result_file,))

    p_row = cursor.fetchone()
    if not p_row:
        conn.close()
        return None

    prescription = dict(p_row)
    cursor.execute('SELECT * FROM prescription_items WHERE prescription_id = ? ORDER BY item_index ASC', (prescription["id"],))
    items_rows = cursor.fetchall()

    items = []
    for r in items_rows:
        it = dict(r)
        try:
            it["uncertainty_flags"] = json.loads(it["uncertainty_flags"])
        except Exception:
            it["uncertainty_flags"] = []
        items.append(it)

    prescription["items"] = items

    # Fetch schedule if exists
    cursor.execute('SELECT * FROM medication_schedules WHERE prescription_id = ?', (prescription["id"],))
    prescription["schedule"] = [dict(s) for s in cursor.fetchall()]

    conn.close()
    return prescription


def search_prescriptions(query="", date_filter=None, user_id=None):
    """
    Patient-scoped search across patient names, doctor names, extracted text, and medicine names.
    """
    init_db()
    conn = get_connection()
    cursor = conn.cursor()

    q_clean = query.strip()
    sql = '''
    SELECT DISTINCT p.*, 
           (SELECT COUNT(*) FROM prescription_items WHERE prescription_id = p.id) as item_count,
           (SELECT GROUP_CONCAT(medicine_name, ', ') FROM prescription_items WHERE prescription_id = p.id) as medicine_list
    FROM prescriptions p
    LEFT JOIN prescription_items pi ON p.id = pi.prescription_id
    WHERE 1=1
    '''
    params = []

    # Filter by user if specified
    if user_id is not None:
        sql += ' AND (p.user_id = ? OR p.user_id IS NULL)'
        params.append(user_id)

    if q_clean:
        sql += ''' AND (
            p.patient_name LIKE ? OR 
            p.doctor_name LIKE ? OR 
            p.raw_text LIKE ? OR 
            pi.medicine_name LIKE ? OR
            pi.standardized_name LIKE ?
        )'''
        wildcard = f"%{q_clean}%"
        params.extend([wildcard, wildcard, wildcard, wildcard, wildcard])

    if date_filter:
        sql += ' AND p.date = ?'
        params.append(date_filter)

    sql += ' ORDER BY p.id DESC'

    cursor.execute(sql, params)
    rows = cursor.fetchall()
    results = [dict(r) for r in rows]
    conn.close()
    return results


def get_user_schedules(user_id, date_str=None, prescription_id=None):
    """Fetches daily medication schedules strictly for the logged-in user."""
    init_db()
    conn = get_connection()
    cursor = conn.cursor()

    sql = '''
    SELECT ms.*, p.patient_name, p.doctor_name
    FROM medication_schedules ms
    JOIN prescriptions p ON ms.prescription_id = p.id
    WHERE (ms.user_id = ? OR p.user_id = ?)
    '''
    params = [user_id, user_id]

    if prescription_id:
        sql += ' AND ms.prescription_id = ?'
        params.append(prescription_id)

    sql += ' ORDER BY ms.time_slot ASC, ms.id ASC'

    cursor.execute(sql, params)
    rows = cursor.fetchall()
    results = [dict(r) for r in rows]
    conn.close()
    return results


def update_schedule_status(schedule_id, new_status, user_id=None):
    """Updates Taken/Skipped/Pending status of a schedule slot with user authorization."""
    init_db()
    conn = get_connection()
    cursor = conn.cursor()

    if user_id is not None:
        cursor.execute('''
        UPDATE medication_schedules 
        SET status = ?, updated_at = ?
        WHERE id = ? AND (user_id = ? OR user_id IS NULL)
        ''', (new_status, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), schedule_id, user_id))
    else:
        cursor.execute('''
        UPDATE medication_schedules 
        SET status = ?, updated_at = ?
        WHERE id = ?
        ''', (new_status, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), schedule_id))

    conn.commit()
    conn.close()
    return True


def delete_prescription_record(prescription_id_or_file, user_id=None):
    """Deletes a prescription and cascading items with user authorization."""
    init_db()
    conn = get_connection()
    cursor = conn.cursor()

    if str(prescription_id_or_file).isdigit():
        if user_id is not None:
            cursor.execute('DELETE FROM prescriptions WHERE id = ? AND (user_id = ? OR user_id IS NULL)', (int(prescription_id_or_file), user_id))
        else:
            cursor.execute('DELETE FROM prescriptions WHERE id = ?', (int(prescription_id_or_file),))
    else:
        if user_id is not None:
            cursor.execute('DELETE FROM prescriptions WHERE result_file = ? AND (user_id = ? OR user_id IS NULL)', (prescription_id_or_file, user_id))
        else:
            cursor.execute('DELETE FROM prescriptions WHERE result_file = ?', (prescription_id_or_file,))

    conn.commit()
    conn.close()
    return True
