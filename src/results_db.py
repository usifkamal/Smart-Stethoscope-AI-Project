"""
Smart Stethoscope — Results Database Module
=============================================
SQLite database for logging classification results and history.
"""

import sqlite3
import json
import time
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class ResultsDB:
    """
    SQLite database for storing classification results.

    Logs each classification with timestamp, patient ID, class,
    confidence, probabilities, and feature metadata.
    """

    def __init__(self, config):
        db_path = Path(config['logging']['db_path'])
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = str(db_path)

        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._create_tables()

        logger.info(f"ResultsDB initialized: {self.db_path}")

    def _create_tables(self):
        """Create database tables if they don't exist."""
        cursor = self.conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                patient_id TEXT DEFAULT 'anonymous',
                class_name TEXT NOT NULL,
                class_id INTEGER NOT NULL,
                confidence REAL NOT NULL,
                probabilities TEXT,
                total_segments INTEGER,
                inference_time_ms REAL,
                is_confident INTEGER,
                snr_db REAL,
                recording_duration REAL,
                notes TEXT
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                start_time TEXT NOT NULL,
                end_time TEXT,
                total_recordings INTEGER DEFAULT 0,
                device_info TEXT
            )
        """)

        self.conn.commit()

    def log_result(self, result, snr_db=None, recording_duration=None,
                   patient_id='anonymous', notes=None):
        """
        Log a classification result.

        Args:
            result: Classification result dictionary
            snr_db: Signal-to-noise ratio
            recording_duration: Duration of the recording
            patient_id: Patient identifier
            notes: Additional notes
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO results (
                timestamp, patient_id, class_name, class_id,
                confidence, probabilities, total_segments,
                inference_time_ms, is_confident, snr_db,
                recording_duration, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            time.strftime('%Y-%m-%dT%H:%M:%S'),
            patient_id,
            result['class_name'],
            result['class_id'],
            result['confidence'],
            json.dumps(result.get('probabilities', {})),
            result.get('total_segments', 1),
            result.get('total_inference_time_ms',
                        result.get('inference_time_ms', 0)),
            1 if result.get('is_confident', True) else 0,
            snr_db,
            recording_duration,
            notes
        ))
        self.conn.commit()
        logger.info(f"Result logged: {result['class_name']} "
                    f"(ID={cursor.lastrowid})")

    def get_history(self, limit=20, patient_id=None):
        """Get classification history."""
        cursor = self.conn.cursor()
        if patient_id:
            cursor.execute("""
                SELECT * FROM results
                WHERE patient_id = ?
                ORDER BY timestamp DESC LIMIT ?
            """, (patient_id, limit))
        else:
            cursor.execute("""
                SELECT * FROM results
                ORDER BY timestamp DESC LIMIT ?
            """, (limit,))

        columns = [desc[0] for desc in cursor.description]
        results = [dict(zip(columns, row)) for row in cursor.fetchall()]
        return results

    def get_statistics(self):
        """Get overall classification statistics."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM results")
        total = cursor.fetchone()[0]

        cursor.execute("""
            SELECT class_name, COUNT(*) as count,
                   AVG(confidence) as avg_confidence
            FROM results
            GROUP BY class_name
        """)
        by_class = {row[0]: {'count': row[1], 'avg_confidence': round(row[2], 3)}
                    for row in cursor.fetchall()}

        return {'total_recordings': total, 'by_class': by_class}

    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
            logger.info("ResultsDB closed")

    def __del__(self):
        self.close()
