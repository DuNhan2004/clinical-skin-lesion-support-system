import sqlite3
import os
import sys
import json
import logging
from datetime import datetime

DB_NAME = "database.db"

def get_db_path():
    """
    Handle path safely for both script (.py) and executable (.exe) via PyInstaller.
    Recommendation: Should save to OS AppData directory.
    """
    if getattr(sys, 'frozen', False):
        # Running from .exe built by PyInstaller
        base_path = os.path.dirname(sys.executable)
    else:
        # Running from Python source code
        base_path = os.path.dirname(os.path.abspath(__file__))
    
    return os.path.join(base_path, DB_NAME)

def get_connection():
    conn = sqlite3.connect(get_db_path())
    conn.row_factory = sqlite3.Row
    # Must enable PRAGMA foreign_keys for SQLite to enforce foreign key constraints
    conn.execute("PRAGMA foreign_keys = 1")
    return conn

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    
    # 1. DOCTORS TABLE
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS Doctors (
            doctor_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE
        )
    ''')

    # 2. PATIENTS TABLE
    # Note: In practice, should have patient_code (ID/SSN) to differentiate same names
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS Patients (
            patient_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            birth_date DATE,
            sex TEXT
        )
    ''')

    # 3. MEDICAL RECORDS TABLE (Store foreign keys instead of raw data)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS Records (
            record_id INTEGER PRIMARY KEY AUTOINCREMENT,
            doctor_id INTEGER NOT NULL,
            patient_id INTEGER NOT NULL,
            anatom_site TEXT NOT NULL,
            raw_image_path TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (doctor_id) REFERENCES Doctors (doctor_id),
            FOREIGN KEY (patient_id) REFERENCES Patients (patient_id) ON DELETE CASCADE
        )
    ''')

    # 4. LESIONS TABLE
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS Lesions (
            lesion_id INTEGER PRIMARY KEY AUTOINCREMENT,
            record_id INTEGER NOT NULL,
            crop_image_path TEXT,
            ai_box_json TEXT, -- Store as JSON instead of Python string
            ai_label TEXT,
            ai_confidence REAL,
            is_approved BOOLEAN DEFAULT 0,
            final_box_json TEXT,
            final_label TEXT,
            FOREIGN KEY (record_id) REFERENCES Records (record_id) ON DELETE CASCADE
        )
    ''')

    # 5. CREATE INDEXES (Speed up search when database grows)
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_records_patient ON Records(patient_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_records_doctor ON Records(doctor_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_lesions_record ON Lesions(record_id)')
    
    conn.commit()
    conn.close()

# --- DATABASE CRUD FUNCTIONS ---

def get_or_create_doctor(name):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT doctor_id FROM Doctors WHERE name = ?', (name,))
    row = cursor.fetchone()
    if row:
        doctor_id = row['doctor_id']
    else:
        cursor.execute('INSERT INTO Doctors (name) VALUES (?)', (name,))
        doctor_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return doctor_id

def get_or_create_patient(name, birth_date, sex):
    """Assume same name, birth date, sex means same patient (should use Patient ID in practice)"""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('''
        SELECT patient_id FROM Patients 
        WHERE name = ? AND birth_date = ? AND sex = ?
    ''', (name, birth_date, sex))
    row = cursor.fetchone()
    if row:
        patient_id = row['patient_id']
    else:
        cursor.execute('''
            INSERT INTO Patients (name, birth_date, sex) 
            VALUES (?, ?, ?)
        ''', (name, birth_date, sex))
        patient_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return patient_id

def insert_record(doctor_name, patient_name, birth_date, sex, anatom_site, raw_image_path):
    # Get or create Doctor and Patient IDs first
    doctor_id = get_or_create_doctor(doctor_name)
    patient_id = get_or_create_patient(patient_name, birth_date, sex)
    
    conn = get_connection()
    cursor = conn.cursor()
    # No need to pass created_at since it's DEFAULT CURRENT_TIMESTAMP in Schema
    cursor.execute('''
        INSERT INTO Records (doctor_id, patient_id, anatom_site, raw_image_path)
        VALUES (?, ?, ?, ?)
    ''', (doctor_id, patient_id, anatom_site, raw_image_path))
    record_id = cursor.lastrowid
    conn.commit()
    conn.close()
    logging.info(f"Inserted new Record ID: {record_id} for Patient ID: {patient_id}")
    return record_id

def insert_approved_lesion(record_id, crop_image_path, ai_box, ai_label, ai_confidence, final_box, final_label):
    conn = get_connection()
    cursor = conn.cursor()
    
    ai_box_json = json.dumps(ai_box) if ai_box else None
    final_box_json = json.dumps(final_box) if final_box else None
    
    cursor.execute('''
        INSERT INTO Lesions (record_id, crop_image_path, ai_box_json, ai_label, ai_confidence, is_approved, final_box_json, final_label)
        VALUES (?, ?, ?, ?, ?, 1, ?, ?)
    ''', (record_id, crop_image_path, ai_box_json, ai_label, ai_confidence, final_box_json, final_label))
    
    lesion_id = cursor.lastrowid
    conn.commit()
    conn.close()
    logging.info(f"Inserted Approved Lesion ID: {lesion_id} for Record ID: {record_id} with label: {final_label}")
    return lesion_id

def get_lesions_by_record(record_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM Lesions WHERE record_id = ?', (record_id,))
    rows = cursor.fetchall()
    conn.close()
    
    # Parse JSON back to Python lists/dicts for usage
    results = []
    for row in rows:
        r_dict = dict(row)
        r_dict['ai_box'] = json.loads(r_dict['ai_box_json']) if r_dict['ai_box_json'] else None
        r_dict['final_box'] = json.loads(r_dict['final_box_json']) if r_dict['final_box_json'] else None
        results.append(r_dict)
        
    return results