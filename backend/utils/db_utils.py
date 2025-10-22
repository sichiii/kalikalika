# utils/db_utils.py
import sqlite3
from datetime import datetime

DB_PATH = "ekyc.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS passport_verification (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            surname TEXT,
            given_names TEXT,
            passport_number TEXT,
            selfie_path TEXT,
            passport_path TEXT,
            mrz_match INTEGER,
            face_match REAL,
            ocr_data TEXT,
            created_at TEXT
        )
    ''')
    conn.commit()
    conn.close()

def insert_verification(data):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        INSERT INTO passport_verification 
        (surname, given_names, passport_number, selfie_path, passport_path, mrz_match, face_match, ocr_data, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        data.get("surname"),
        data.get("given_names"),
        data.get("passport_number"),
        data.get("selfie_path"),
        data.get("passport_path"),
        int(data.get("mrz_match")),
        data.get("face_match"),
        data.get("ocr_data"),
        datetime.now().isoformat()
    ))
    conn.commit()
    conn.close()
